"""Experiment 7c: scalability.

Usage (from the repo root; needs Node.js >= 18 for the browser timing):
    python CODE/experiments/scalability.py [--scenarios 500]

(a) Graph build time vs number of flights: rebuild rotations + propagation
    graph from 1, 2, 3, 6, 12 and 24 months (best of 2 runs, wall clock,
    written to a temporary folder so the real outputs are untouched).
(b) Simulator response time per what-if scenario: random airport (uniform
    over airports with departures), start hour 5-22, delay 30-180 min, 200
    Monte Carlo runs, on each season's representative day - in Python and in
    the browser code (CODE/app/js/cascade.js) run under Node.js.

Outputs: CODE/experiments/results/scalability_build.csv,
scalability_simulator.csv, scalability_build.png, scalability_simulator.png
"""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "pipeline"))
sys.path.insert(0, str(HERE.parents[1] / "simulator"))
from build_graph import build_edges  # noqa: E402
from build_rotations import build  # noqa: E402
from cascade import as_arrays, simulate  # noqa: E402
from common import APP_DATA, RESULTS, ROOT  # noqa: E402
from schedule import load_day  # noqa: E402

RANGES = [("2023-01", "2023-01"), ("2023-01", "2023-02"), ("2023-01", "2023-03"),
          ("2023-01", "2023-06"), ("2023-01", "2023-12"), ("2023-01", "2024-12")]

NODE = r"""
import { readFileSync } from 'fs';
import { simulate } from '%s';
const day = JSON.parse(readFileSync(process.argv[2]));
const scen = JSON.parse(process.argv[3]);
simulate(day, scen[0][0], scen[0][1], scen[0][2], { runs: 200 });   // warm-up
const out = [];
for (const [ap, d, t] of scen) {
  const t0 = performance.now();
  const r = simulate(day, ap, d, t, { runs: 200, seed: 1 });
  out.push([performance.now() - t0, r.flights.length]);
}
console.log(JSON.stringify(out));
"""


def build_times() -> pd.DataFrame:
    rows = []
    for start, end in RANGES:
        best = None
        for _ in range(2):
            tmp = Path(tempfile.mkdtemp(dir=ROOT / "data"))
            con = duckdb.connect()
            t0 = time.perf_counter()
            stats = build(con, start, end, tmp, mtt_range=(start, end), quiet=True)
            t1 = time.perf_counter()
            build_edges(con, (tmp / "pairs.parquet").as_posix(), (tmp / "legs.parquet").as_posix(), start, end)
            t2 = time.perf_counter()
            shutil.rmtree(tmp)
            if best is None or t2 - t0 < best[0]:
                best = (t2 - t0, t1 - t0, t2 - t1, stats)
        total, rot, gr, stats = best
        rows.append({"months": f"{start}..{end}", "flights": stats["legs"],
                     "rotations_s": round(rot, 2), "graph_s": round(gr, 2), "total_s": round(total, 2)})
        print(rows[-1])
    return pd.DataFrame(rows)


def sim_times(n: int) -> pd.DataFrame:
    idx = json.loads((APP_DATA / "days" / "index.json").read_text())
    rows = []
    rng = np.random.default_rng(0)
    for e in idx["whatif"]:
        path = APP_DATA / "days" / f"{e['date']}.json"
        day = load_day(path)
        a = as_arrays(day)
        o = np.asarray(day["o"])
        aps = [day["airports"][i] for i in np.unique(o)]
        scen = [[str(rng.choice(aps)), int(rng.integers(30, 181)), int(rng.integers(5, 23)) * 60] for _ in range(n)]
        simulate(day, *scen[0], runs=200, arrays=a)
        for ap_, d, t in scen:
            t0 = time.perf_counter()
            r = simulate(day, ap_, d, t, runs=200, seed=1, arrays=a)
            rows.append({"season": e["season"], "engine": "python", "ms": 1000 * (time.perf_counter() - t0),
                         "flights_reached": len(r["flights"])})
        script = ROOT / "data" / "tmp_scal.mjs"
        script.write_text(NODE % (ROOT / "CODE/app/js/cascade.js").as_uri())
        proc = subprocess.run(["node", str(script), str(path), json.dumps(scen)], capture_output=True, text=True)
        script.unlink()
        if proc.returncode:
            sys.exit(proc.stderr)
        for ms, nf in json.loads(proc.stdout):
            rows.append({"season": e["season"], "engine": "javascript (node)", "ms": ms, "flights_reached": nf})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", type=int, default=500)
    a = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    machine = f"{platform.machine()} {platform.system()} {os.cpu_count()} cores"
    print("machine:", machine)
    b = build_times().assign(machine=machine)
    b.to_csv(RESULTS / "scalability_build.csv", index=False)
    s = sim_times(a.scenarios)
    summ = (s.groupby("engine").ms.describe(percentiles=[0.5, 0.95, 0.99])
            [["count", "mean", "50%", "95%", "99%", "max"]].round(3))
    summ["share_under_1s"] = s.groupby("engine").ms.apply(lambda x: (x < 1000).mean())
    summ = summ.reset_index().assign(machine=machine)
    summ.to_csv(RESULTS / "scalability_simulator.csv", index=False)
    print(summ.to_string(index=False))
    plot(b, s)


def plot(b, s):
    from plotstyle import INK2, SERIES, plt
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    x = b.flights / 1e6
    ax.plot(x, b.total_s, "o-", color=SERIES[0], label="total")
    ax.plot(x, b.rotations_s, "s-", color=SERIES[1], label="rotations")
    ax.plot(x, b.graph_s, "^-", color=SERIES[2], label="graph")
    ax.set_xlabel("operated flights (millions)")
    ax.set_ylabel("wall-clock seconds", color=INK2)
    ax.set_title("Graph build time vs. number of flights")
    ax.set_ylim(bottom=0)
    ax.legend()
    fig.savefig(RESULTS / "scalability_build.png")

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for k, (eng, g) in enumerate(s.groupby("engine")):
        ax.scatter(g.flights_reached, g.ms, s=10, alpha=0.5, color=SERIES[k], label=eng, edgecolors="none")
    ax.set_xlabel("flights reached by the cascade")
    ax.set_ylabel("ms per scenario (200 Monte Carlo runs)", color=INK2)
    ax.set_title("Simulator response time per what-if scenario")
    ax.legend(markerscale=2)
    fig.savefig(RESULTS / "scalability_simulator.png")


if __name__ == "__main__":
    main()
