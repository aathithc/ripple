"""Experiment 7a: accuracy of airport delay forecasts 1, 3 and 6 hours ahead.

Usage (from the repo root, after the pipeline and build_days.py):
    python CODE/experiments/accuracy.py [--days-per-month 10] [--workers 8]

Setup (see forecast.py for the models):
  * days: a seeded random sample of N days per month; 2023 days train the
    regression baseline and tune Fleurquin's alpha, 2024 days are the
    held-out test set (edge weights were also learned on 2023 only).
  * forecast times T = 09:00, 12:00, 15:00, 18:00 ET; horizons h = 1, 3, 6:
    target = mean departure delay of each airport's departures scheduled in
    [T + h - 1 h, T + h), airports with >= 3 such departures.
  * models: persistence, regression (gradient-boosted trees on airport and
    network delay-state features, after Rebollo & Balakrishnan 2014),
    Fleurquin-style simulation, ours (cascade + local), cascade only.
  * plus "regression + cascade": the regression with our cascade forecasts as
    extra features (does the propagation model add information?).
  * MAE overall and for the 30 busiest airports, plus a paired bootstrap over
    test days for MAE(model) - MAE(best baseline).

Outputs (CODE/experiments/results/): accuracy_mae.csv, accuracy_bootstrap.csv,
accuracy_model_selection.csv, accuracy_mae.png
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "pipeline"))
sys.path.insert(0, str(HERE.parents[1] / "simulator"))
from common import DERIVED, RESULTS, months  # noqa: E402
from forecast import airport_state, airport_targets, forecast, prepare  # noqa: E402

T_LIST = [9 * 60, 12 * 60, 15 * 60, 18 * 60]
HORIZONS = [1, 3, 6]
ALPHAS = [0.0, 0.01, 0.03, 0.1, 0.3]
# Our model's variants (combine rule, local shrinkage k); one is selected on 2023.
OURS_VARIANTS = {f"ours_{cb}_k{k}": (cb, k) for cb in ("add", "max") for k in (0, 3, 10, 30)}
OURS_VARIANTS["cascade_only"] = ("none", 0)
MODELS = ["persistence", "regression", "fleurquin", "ours", "regression_plus_cascade"]
LABELS = {"persistence": "Persistence", "regression": "Regression (R&B-style)",
          "fleurquin": "Fleurquin-style sim.", "ours": "Ripple cascade (selected variant)",
          "regression_plus_cascade": "Regression + Ripple cascade features"}


def sample_days(year: int, per_month: int, seed: int = 42):
    con = duckdb.connect()
    days = con.execute(f"""SELECT DISTINCT FlightDate FROM '{(DERIVED / 'legs.parquet').as_posix()}'
                           WHERE year(FlightDate) = {year} ORDER BY 1""").df().FlightDate
    rng = np.random.default_rng(seed + year)
    out = []
    for ym in months(f"{year}-01", f"{year}-12"):
        m = [d for d in days if d.strftime("%Y-%m") == ym]
        out += sorted(rng.choice(m, size=min(per_month, len(m)), replace=False).tolist())
    return [str(pd.Timestamp(d).date()) for d in out]


def rows_for_day(args):
    """All (airport, T, h) rows for one day: features, actual, model predictions."""
    day_str, specs = args   # specs: {column: (model, alpha, combine)}
    from schedule import build_day
    day = build_day(day_str)
    prep = prepare(day)
    codes = day["airports"]
    rows = []
    for T in T_LIST:
        m1, m3, sysd = airport_state(day, T)
        preds = {col: forecast(day, prep, T, T + 360, mdl, alpha=al, seed=T, combine=cb, local_k=k)
                 for col, (mdl, al, cb, k) in specs.items()}
        for h in HORIZONS:
            s, e = T + 60 * (h - 1), T + 60 * h
            actual, cnt = airport_targets(day, s, e)
            # inbound network state: current delay at the origins of flights
            # scheduled to arrive at each airport in [T, T + h)
            inb = {}
            for i, t in enumerate(day["arr"]):
                if T <= t < e:
                    inb.setdefault(day["d"][i], []).append(m1.get(day["o"][i], sysd))
            pm = {k: airport_targets(day, s, e, values=v)[0] for k, v in preds.items()}
            for a, y in actual.items():
                r = {"date": day_str, "T": T, "h": h, "airport": codes[a], "actual": y,
                     "cur1": m1.get(a, np.nan), "cur3": m3.get(a, np.nan), "sys": sysd,
                     "inb": float(np.mean(inb[a])) if a in inb else np.nan,
                     "n_target": cnt[a], "hour_target": s // 60}
                r["persistence"] = m1.get(a, m3.get(a, sysd))
                for k, v in pm.items():
                    r[k] = v.get(a, np.nan)
                rows.append(r)
    return rows


def run(days, specs, workers):
    with Pool(workers) as pool:
        out = pool.map(rows_for_day, [(d, specs) for d in days], chunksize=1)
    return pd.DataFrame([r for rows in out for r in rows])


def add_static(df: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect()
    st = con.execute(f"""SELECT origin AS airport, avg(dep_delay) AS ap_prior,
                                count(*) / 365.0 AS ap_size
                         FROM '{(DERIVED / 'legs.parquet').as_posix()}'
                         WHERE year(FlightDate) = 2023 GROUP BY 1""").df()
    df = df.merge(st, on="airport", how="left")
    d = pd.to_datetime(df.date)
    return df.assign(dow=d.dt.day_of_week, month=d.dt.month)


FEATS = ["cur1", "cur3", "sys", "inb", "n_target", "hour_target", "T", "dow", "month",
         "ap_prior", "ap_size"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days-per-month", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    from sklearn.ensemble import HistGradientBoostingRegressor
    RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    train_days = sample_days(2023, a.days_per_month)
    test_days = sample_days(2024, a.days_per_month)

    # 1) model selection on 2 train days per month (2023 only, all horizons):
    #    (a) which way to combine carried and local delay for our model,
    #    (b) Fleurquin's alpha, using the same local treatment as (a).
    tune_days = train_days[:: max(1, a.days_per_month // 2)]
    tune = run(tune_days, {c: ("ours", 0.0, cb, k) for c, (cb, k) in OURS_VARIANTS.items()}, a.workers)
    sel = pd.DataFrame([{"setting": f"ours combine={cb} local_k={k}", "column": c, "combine": cb, "local_k": k,
                         "mae_train": (tune[c] - tune.actual).abs().mean()} for c, (cb, k) in OURS_VARIANTS.items()])
    best_var = sel.sort_values("mae_train").column.iloc[0]
    combine, local_k = OURS_VARIANTS[best_var]
    ftune = run(tune_days, {f"fleurquin_{al}": ("fleurquin", al, combine, local_k) for al in ALPHAS}, a.workers)
    sel = pd.concat([sel, pd.DataFrame([{"setting": f"fleurquin alpha={al} combine={combine} local_k={local_k}",
                                         "column": f"fleurquin_{al}", "combine": combine, "local_k": local_k,
                                         "mae_train": (ftune[f"fleurquin_{al}"] - ftune.actual).abs().mean()}
                                        for al in ALPHAS])], ignore_index=True)
    best_alpha = float(sel[sel.column.str.startswith("fleurquin")].sort_values("mae_train")
                       .column.iloc[0].split("_")[1])
    sel["mae_train"] = sel.mae_train.round(3)
    sel["train_days"] = len(tune_days)
    sel.to_csv(RESULTS / "accuracy_model_selection.csv", index=False)
    print(sel.to_string(index=False))
    print(f"selected: ours = {best_var} (combine={combine}, local_k={local_k}); Fleurquin alpha = {best_alpha} "
          f"({time.time() - t0:.0f} s)")

    # 2) training rows for the regression models (features + cascade forecasts).
    train = add_static(run(train_days, {c: ("ours", 0.0, cb, k) for c, (cb, k) in OURS_VARIANTS.items()},
                           a.workers))
    # 3) test rows with every model.
    specs = {c: ("ours", 0.0, cb, k) for c, (cb, k) in OURS_VARIANTS.items()}
    specs["fleurquin"] = ("fleurquin", best_alpha, combine, local_k)
    test = add_static(run(test_days, specs, a.workers))
    test["ours"] = test[best_var]
    print(f"train rows {len(train):,}, test rows {len(test):,} ({time.time() - t0:.0f} s)")

    for h in HORIZONS:
        tr, te = train[train.h == h], test.h == h
        reg = HistGradientBoostingRegressor(loss="absolute_error", max_iter=300,
                                            learning_rate=0.05, random_state=0)
        reg.fit(tr[FEATS], tr.actual)
        test.loc[te, "regression"] = reg.predict(test.loc[te, FEATS])
        # Does the cascade add information? Same model + cascade forecasts as features.
        f2 = FEATS + list(OURS_VARIANTS)
        reg2 = HistGradientBoostingRegressor(loss="absolute_error", max_iter=300,
                                             learning_rate=0.05, random_state=0)
        reg2.fit(tr[f2], tr.actual)
        test.loc[te, "regression_plus_cascade"] = reg2.predict(test.loc[te, f2])

    top30 = set(test.groupby("airport").ap_size.first().nlargest(30).index)
    res = []
    for h in HORIZONS:
        for scope, mask in (("all airports", test.h == h), ("30 busiest", (test.h == h) & test.airport.isin(top30))):
            sub = test[mask]
            for m in MODELS + list(OURS_VARIANTS):
                ok = sub[m].notna()
                res.append({"horizon_h": h, "scope": scope, "model": m,
                            "mae_min": round((sub.loc[ok, m] - sub.loc[ok, "actual"]).abs().mean(), 3),
                            "rows": int(ok.sum()), "coverage": round(ok.mean(), 4)})
    res = pd.DataFrame(res)
    res.to_csv(RESULTS / "accuracy_mae.csv", index=False)
    print(res.pivot_table(index=["scope", "horizon_h"], columns="model", values="mae_min")
          [MODELS + list(OURS_VARIANTS)].round(2).to_string())

    # Paired bootstrap over test days: MAE(ours) - MAE(best baseline) per horizon.
    rng = np.random.default_rng(0)
    boots = []
    for h in HORIZONS:
        sub = test[(test.h == h)].dropna(subset=MODELS)
        assert len(sub) > 0.95 * (test.h == h).sum(), "too many rows without a prediction"
        base = (res[(res.horizon_h == h) & (res.scope == "all airports")
                    & res.model.isin(["persistence", "regression", "fleurquin"])]
                .sort_values("mae_min").model.iloc[0])
        for ours_col in ("ours", "regression_plus_cascade"):
          if ours_col == base:
            continue
          per_day = sub.assign(e_ours=(sub[ours_col] - sub.actual).abs(), e_base=(sub[base] - sub.actual).abs()) \
                     .groupby("date")[["e_ours", "e_base"]].agg(["sum", "count"])
          s_o, s_b, n = per_day[("e_ours", "sum")].values, per_day[("e_base", "sum")].values, per_day[("e_ours", "count")].values
          diffs = []
          for _ in range(2000):
              k = rng.integers(0, len(n), len(n))
              diffs.append(s_o[k].sum() / n[k].sum() - s_b[k].sum() / n[k].sum())
          lo, hi = np.percentile(diffs, [2.5, 97.5])
          boots.append({"horizon_h": h, "model": ours_col, "best_baseline": base,
                        "mae_diff_model_minus_baseline": round(s_o.sum() / n.sum() - s_b.sum() / n.sum(), 3),
                        "ci95_lo": round(lo, 3), "ci95_hi": round(hi, 3), "test_days": len(n)})
    boots = pd.DataFrame(boots)
    boots.to_csv(RESULTS / "accuracy_bootstrap.csv", index=False)
    print(boots.to_string(index=False))
    test.to_parquet(DERIVED / "accuracy_rows.parquet", index=False)
    plot(res)
    print(f"done in {time.time() - t0:.0f} s")


def plot(res):
    from plotstyle import INK2, SERIES, plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, scope in zip(axes, ["all airports", "30 busiest"]):
        sub = res[res.scope == scope]
        w = 0.16
        for k, m in enumerate(MODELS):
            v = [sub[(sub.horizon_h == h) & (sub.model == m)].mae_min.iloc[0] for h in HORIZONS]
            x = np.arange(len(HORIZONS)) + (k - 2) * w
            ax.bar(x, v, width=w * 0.88, color=SERIES[k], label=LABELS[m])
        ax.set_xticks(range(len(HORIZONS)), [f"{h} h ahead" for h in HORIZONS])
        ax.set_title(f"Held-out 2024 - {scope}")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("MAE of airport mean departure delay (min)", color=INK2)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(RESULTS / "accuracy_mae.png")


if __name__ == "__main__":
    main()
