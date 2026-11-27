"""Experiment 7b: ground-truth replay of historical disruption days.

Usage (from the repo root, after the pipeline and build_days.py):
    python CODE/experiments/replay.py [--n-days 8] [--cutoff 11]

1. Pick disruption days from the HELD-OUT year (2024): rank days by
   system-wide mean departure delay; take the worst, skipping any day adjacent
   to one already picked (so one multi-day event is counted once).
2. For each day, everything before the cutoff (default 11:00 ET) is known;
   each model forecasts every later departure that day (forecast.py):
     cascade_only   rotation cascade with learned 2023 weights, no local term
                    (what "the cascade marks late" means literally)
     ours           cascade + local term (the variant selected in 7a)
     persistence    an airport late at the cutoff stays late
3. Airport "late" = mean departure delay >= 15 min over its departures after
   the cutoff (airports with >= 10 such departures). Precision / recall / F1
   of the predicted late set against the actual late set.

Outputs: CODE/experiments/results/replay_days.csv, replay_metrics.csv,
replay_pr.png; CODE/app/data/days/<date>.json and
CODE/app/data/replay/<date>.json for the app's replay view.
"""
import argparse
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "pipeline"))
sys.path.insert(0, str(HERE.parents[1] / "simulator"))
from common import APP_DATA, DERIVED, RESULTS, TEST  # noqa: E402
from forecast import airport_state, airport_targets, forecast, prepare  # noqa: E402
from schedule import build_day, save_day  # noqa: E402

LATE, MIN_DEPS, END = 15.0, 10, 27 * 60   # forecast until 03:00 ET next day
MODELS = ["cascade_only", "ours", "persistence"]
LABELS = {"cascade_only": "Cascade only", "ours": "Cascade + local", "persistence": "Persistence"}


def pick_days(n: int) -> pd.DataFrame:
    df = duckdb.connect().execute(f"""
        SELECT FlightDate, avg(dep_delay) AS mean_dep_delay, count(*) AS flights,
               avg((dep_delay >= 15)::INT) AS share_late15
        FROM '{(DERIVED / 'legs.parquet').as_posix()}'
        WHERE strftime(FlightDate, '%Y-%m') BETWEEN '{TEST[0]}' AND '{TEST[1]}'
        GROUP BY 1 ORDER BY 2 DESC""").df()
    chosen = []
    for r in df.itertuples():
        if all(abs((r.FlightDate - c.FlightDate).days) > 1 for c in chosen):
            chosen.append(r)
        if len(chosen) == n:
            break
    out = pd.DataFrame(chosen).drop(columns="Index")
    out["system_rank"] = [int(df.index[df.FlightDate == d][0]) + 1 for d in out.FlightDate]
    return out


def prf(pred: set, act: set):
    tp = len(pred & act)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(act) if act else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0), tp


def chain_to(day, prep, pred, T, airport_idx):
    """Flights that carry predicted delay to the worst predicted departure at
    an airport, back to the last flight that had already departed by T."""
    cands = [i for i in pred if day["o"][i] == airport_idx]
    if not cands:
        return []
    i = max(cands, key=lambda k: pred[k])
    chain = []
    while i >= 0:
        known = day["dep"][i] + day["dd"][i] <= T
        chain.append({"carrier": day["carriers"][day["c"][i]], "flight": day["f"][i], "tail": day["t"][i],
                      "from": day["airports"][day["o"][i]], "to": day["airports"][day["d"][i]],
                      "schedDepEt": day["dep"][i], "actualDep": day["dd"][i],
                      "predDep": None if known else round(pred.get(i, 0.0), 1), "known": known,
                      "waiting": (not known) and day["dep"][i] < T})
        if known:
            break
        i = prep["prev"][i]
    return chain[::-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-days", type=int, default=8)
    ap.add_argument("--cutoff", type=int, default=11, help="hour ET")
    a = ap.parse_args()
    sel = pd.read_csv(RESULTS / "accuracy_model_selection.csv")
    best = sel[~sel.column.str.startswith("fleurquin")].sort_values("mae_train").iloc[0]
    combine, local_k = str(best["combine"]), float(best["local_k"])
    print(f"our model as selected on 2023 in 7a: combine={combine}, local_k={local_k}")
    T = a.cutoff * 60
    days = pick_days(a.n_days)
    days.to_csv(RESULTS / "replay_days.csv", index=False)
    print(days.to_string(index=False))

    rows, index = [], []
    (APP_DATA / "replay").mkdir(parents=True, exist_ok=True)
    for d in days.FlightDate:
        ds = str(pd.Timestamp(d).date())
        day = build_day(ds)
        save_day(day, APP_DATA / "days" / f"{ds}.json")
        prep = prepare(day)
        preds = {"cascade_only": forecast(day, prep, T, END, "ours", combine="none"),
                 "ours": forecast(day, prep, T, END, "ours", combine=combine, local_k=local_k)}
        actual, _ = airport_targets(day, T, END, min_flights=MIN_DEPS)
        act_late = {k for k, v in actual.items() if v >= LATE}
        m1, m3, sysd = airport_state(day, T)
        pred_sets = {m: {k for k, v in airport_targets(day, T, END, values=preds[m], min_flights=1)[0].items()
                         if v >= LATE and k in actual} for m in preds}
        pred_sets["persistence"] = {k for k in actual if m1.get(k, m3.get(k, sysd)) >= LATE}
        for m in MODELS:
            p, r, f, tp = prf(pred_sets[m], act_late)
            rows.append({"date": ds, "model": m, "precision": round(p, 3), "recall": round(r, 3),
                         "f1": round(f, 3), "true_pos": tp, "pred_late": len(pred_sets[m]),
                         "actual_late": len(act_late), "airports_evaluated": len(actual)})
        # app payload: hourly actual vs predicted mean departure delay per airport
        hourly = {}
        for h in range(4, 27):
            act_h, _ = airport_targets(day, h * 60, h * 60 + 60, min_flights=2)
            prd_h = airport_targets(day, h * 60, h * 60 + 60, values=preds["ours"], min_flights=2)[0] \
                if h >= a.cutoff else {}
            for k, v in act_h.items():
                hourly.setdefault(day["airports"][k], {})[h] = [round(v, 1), None if k not in prd_h else round(prd_h[k], 1)]
        traces = {day["airports"][k]: chain_to(day, prep, preds["ours"], T, k)
                  for k in actual if k in pred_sets["ours"] or k in act_late}
        payload = {"date": ds, "cutoffEt": T, "late": LATE, "combine": combine, "localK": local_k,
                   "hourly": hourly, "traces": traces,
                   "actualLate": sorted(day["airports"][k] for k in act_late),
                   "predLate": {m: sorted(day["airports"][k] for k in pred_sets[m]) for m in MODELS},
                   "metrics": [r for r in rows if r["date"] == ds]}
        (APP_DATA / "replay" / f"{ds}.json").write_text(json.dumps(payload, separators=(",", ":")))
        index.append({"date": ds, "meanDepDelay": round(float(days.set_index("FlightDate").loc[d, "mean_dep_delay"]), 1)})

    met = pd.DataFrame(rows)
    tot = met.groupby("model")[["true_pos", "pred_late", "actual_late"]].sum()
    for m, r in tot.iterrows():
        p, rc = r.true_pos / max(r.pred_late, 1), r.true_pos / max(r.actual_late, 1)
        met = pd.concat([met, pd.DataFrame([{"date": "ALL (pooled)", "model": m, "precision": round(p, 3),
                                              "recall": round(rc, 3), "f1": round(2 * p * rc / max(p + rc, 1e-9), 3),
                                              "true_pos": r.true_pos, "pred_late": r.pred_late,
                                              "actual_late": r.actual_late}])], ignore_index=True)
    met.to_csv(RESULTS / "replay_metrics.csv", index=False)
    print(met.pivot_table(index="date", columns="model", values=["precision", "recall"]).round(2).to_string())

    sys.path.insert(0, str(HERE.parents[1] / "simulator"))
    from build_days import update_index
    update_index(index, "replay")
    plot(met)


def plot(met):
    from plotstyle import SERIES, plt
    pooled = met[met.date == "ALL (pooled)"].set_index("model")
    per = met[met.date != "ALL (pooled)"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, metric in zip(axes, ["precision", "recall"]):
        dates = sorted(per.date.unique())
        w = 0.26
        for k, m in enumerate(MODELS):
            v = [per[(per.date == d) & (per.model == m)][metric].iloc[0] for d in dates]
            ax.bar(np.arange(len(dates)) + (k - 1) * w, v, width=w * 0.88, color=SERIES[k],
                   label=f"{LABELS[m]} (pooled {pooled.loc[m, metric]:.2f})")
        ax.set_xticks(range(len(dates)), [d[5:] for d in dates], rotation=0)
        ax.set_title(f"{metric.capitalize()} of late airports after 11:00 ET")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="x", visible=False)
    axes[0].set_xlabel("2024 disruption day (MM-DD)")
    axes[1].set_xlabel("2024 disruption day (MM-DD)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, [x.split(" (")[0] for x in l], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.savefig(RESULTS / "replay_pr.png")


if __name__ == "__main__":
    main()
