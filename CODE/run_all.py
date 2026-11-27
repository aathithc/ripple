"""Run the whole Ripple pipeline in order (from the repo root):

    python CODE/run_all.py                  # everything, including the ~35-min download
    python CODE/run_all.py --skip-download  # data/raw/*.zip already present
    python CODE/run_all.py --only-app       # rebuild only what the app needs (no experiments)

Each step is a separate script that can also be run on its own; see README.txt.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

DOWNLOAD = [["CODE/data/download_bts.py", "--start", "2023-01", "--end", "2024-12"]]
PIPELINE = [
    ["CODE/data/build_parquet.py"],
    ["CODE/data/download_airports.py"],
    ["CODE/data/data_quality.py"],
    ["CODE/pipeline/build_rotations.py"],
    ["CODE/pipeline/build_graph.py"],
    ["CODE/pipeline/bundle_routes.py"],
    ["CODE/simulator/build_days.py"],
    ["CODE/pipeline/contagion_rank.py"],
]
EXPERIMENTS = [
    ["CODE/experiments/mtt_comparison.py"],
    ["CODE/experiments/accuracy.py"],
    ["CODE/experiments/replay.py"],       # needs accuracy.py (model selection); also writes app replay data
    ["CODE/experiments/replay_context.py"],
    ["CODE/experiments/scalability.py"],
    ["CODE/simulator/test_parity.py"],    # needs Node.js
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--only-app", action="store_true")
    a = ap.parse_args()
    steps = ([] if a.skip_download else DOWNLOAD) + PIPELINE
    if a.only_app:
        if not (ROOT / "CODE/experiments/results/accuracy_model_selection.csv").exists():
            steps += [["CODE/experiments/accuracy.py"]]
        steps += [["CODE/experiments/replay.py"]]
    else:
        steps += EXPERIMENTS
    t_all = time.time()
    for s in steps:
        t0 = time.time()
        print(f"\n=== {' '.join(s)}", flush=True)
        r = subprocess.run([PY] + s, cwd=ROOT)
        if r.returncode:
            sys.exit(f"FAILED: {' '.join(s)} (exit {r.returncode})")
        print(f"=== done in {time.time() - t0:.0f} s", flush=True)
    print(f"\nAll steps finished in {(time.time() - t_all) / 60:.1f} min.")
    print("Start the app:  cd CODE/app && python -m http.server 8000  ->  http://localhost:8000")


if __name__ == "__main__":
    main()
