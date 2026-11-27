"""Step 4: contagion ranking - which airports spread delay furthest?

Usage (from the repo root, after CODE/simulator/build_days.py):
    python CODE/pipeline/contagion_rank.py [--runs 200]

Standard shock: every departure from the airport in a one-hour window gets a
60-minute delay. For each airport x local start hour (0-23) x season, the
cascade simulator (200 Monte Carlo runs, on the season's representative
schedule) gives:
  downstream_minutes  expected delay-minutes on flights OTHER than the shocked
                      ones (the delay that spread)  <- the contagion score
  per_seed            downstream_minutes / number of shocked departures
                      (how contagious one delayed departure is, size-free)
  exp_late_airports   expected number of other airports that get a cascaded
                      arrival >= 15 min late
Also, for comparison, weighted PageRank on the season graph (edge weight =
w60 x flights/day), a cheap schedule-free alternative.

Outputs
-------
CODE/experiments/results/contagion_rank_hourly.csv   every airport/hour/season
CODE/experiments/results/contagion_rank_daily.csv    summed over hours + PageRank
CODE/experiments/results/contagion_heatmap_<season>.png
CODE/app/data/rank.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "simulator"))
sys.path.insert(0, str(HERE.parents[1] / "experiments"))
from cascade import as_arrays, simulate  # noqa: E402
from common import APP_DATA, DERIVED, RESULTS  # noqa: E402
from schedule import load_day  # noqa: E402

SHOCK_MIN, WINDOW = 60, 60


def rank_day(day: dict, runs: int) -> pd.DataFrame:
    a = as_arrays(day)
    o = np.asarray(day["o"])
    rows = []
    for ai, code in enumerate(day["airports"]):
        hours = np.unique(np.asarray(day["depl"])[o == ai] // 60)
        for h in hours:
            r = simulate(day, code, SHOCK_MIN, int(h) * 60, WINDOW, runs=runs, seed=int(h), arrays=a)
            if not r["n_seeds"]:
                continue
            others = sum(p for k, p in r["p_late"].items() if k != code)
            rows.append({"airport": code, "hour": int(h), "n_seeds": r["n_seeds"],
                         "downstream_minutes": r["downstream_minutes"],
                         "per_seed": r["downstream_minutes"] / r["n_seeds"],
                         "exp_late_airports": others})
    return pd.DataFrame(rows)


def heatmap(hourly: pd.DataFrame, season: str, daily: pd.DataFrame, path: Path) -> None:
    from plotstyle import INK2, SEQ, plt
    top = daily[daily.season == season].nlargest(20, "downstream_minutes").airport.tolist()
    m = (hourly[(hourly.season == season) & hourly.airport.isin(top)]
         .pivot(index="airport", columns="hour", values="downstream_minutes")
         .reindex(index=top, columns=range(24)).fillna(0))
    fig, ax = plt.subplots(figsize=(8, 5.2))
    im = ax.imshow(m.values, aspect="auto", cmap=SEQ)
    ax.grid(False)
    ax.set_yticks(range(len(top)), top)
    ax.set_xticks(range(0, 24, 2), [f"{h:02d}" for h in range(0, 24, 2)])
    ax.set_xlabel("local hour of the 60-minute shock")
    ax.set_title(f"Downstream delay-minutes from a 1-hour, 60-min shock - {season} "
                 "(top 20 airports)")
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("expected downstream delay-minutes", color=INK2)
    cb.outline.set_visible(False)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=200)
    args = ap.parse_args()
    idx = json.loads((APP_DATA / "days" / "index.json").read_text())
    hourly = []
    for e in idx["whatif"]:
        t0 = time.time()
        day = load_day(APP_DATA / "days" / f"{e['date']}.json")
        df = rank_day(day, args.runs).assign(season=e["season"], date=e["date"])
        print(f"{e['season']:6s} {e['date']}: {len(df):,} scenarios in {time.time() - t0:.1f} s "
              f"({1000 * (time.time() - t0) / max(len(df), 1):.1f} ms each)")
        hourly.append(df)
    hourly = pd.concat(hourly, ignore_index=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    hourly.round(3).to_csv(RESULTS / "contagion_rank_hourly.csv", index=False)

    daily = (hourly.groupby(["season", "airport"])
             .agg(downstream_minutes=("downstream_minutes", "sum"), n_seeds=("n_seeds", "sum"),
                  exp_late_airports_peak=("exp_late_airports", "max"),
                  peak_hour=("downstream_minutes", lambda s: int(hourly.loc[s.idxmax(), "hour"])))
             .reset_index())
    daily["per_seed"] = daily.downstream_minutes / daily.n_seeds
    pr_rows = []
    for s in daily.season.unique():
        g = nx.node_link_graph(json.loads((DERIVED / f"graph_{s}.json").read_text()), edges="links")
        pr = nx.pagerank(g, weight="weight")
        pr_rows += [{"season": s, "airport": k, "pagerank": v} for k, v in pr.items()]
    daily = daily.merge(pd.DataFrame(pr_rows), on=["season", "airport"], how="left")
    daily["rank"] = daily.groupby("season").downstream_minutes.rank(ascending=False, method="min")
    daily["rank_per_seed_min50"] = (daily[daily.n_seeds >= 50].groupby("season").per_seed
                                    .rank(ascending=False, method="min"))
    daily = daily.sort_values(["season", "rank"])
    daily.round(4).to_csv(RESULTS / "contagion_rank_daily.csv", index=False)

    for s in daily.season.unique():
        heatmap(hourly, s, daily, RESULTS / f"contagion_heatmap_{s}.png")
        d = daily[daily.season == s]
        rho = d[["downstream_minutes", "pagerank"]].corr(method="spearman").iloc[0, 1]
        print(f"\n{s}: top 10 by total downstream minutes (Spearman vs PageRank = {rho:.2f})")
        print(d.head(10)[["airport", "downstream_minutes", "n_seeds", "per_seed", "peak_hour"]]
              .round(1).to_string(index=False))
        print("top 5 per seeded departure (>= 50 departures/day):")
        print(d[d.n_seeds >= 50].nlargest(5, "per_seed")[["airport", "per_seed", "n_seeds"]]
              .round(1).to_string(index=False))

    out = {}
    for (s, a), g in hourly.groupby(["season", "airport"]):
        arr = [0.0] * 24
        for r in g.itertuples():
            arr[r.hour] = round(r.downstream_minutes, 1)
        out.setdefault(s, {})[a] = arr
    (APP_DATA / "rank.json").write_text(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
