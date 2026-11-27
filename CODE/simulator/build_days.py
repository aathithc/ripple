"""Export the four representative what-if days (one per season, 2023) as JSON
for the simulator and the browser app.

Usage (from the repo root, after build_graph.py):
    python CODE/simulator/build_days.py

Writes CODE/app/data/days/<date>.json and CODE/app/data/days/index.json.
(Replay days are added by CODE/experiments/replay.py.)
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from common import APP_DATA  # noqa: E402
from schedule import build_day, representative_dates, save_day  # noqa: E402

DAYS = APP_DATA / "days"


def update_index(entries: list, kind: str) -> None:
    DAYS.mkdir(parents=True, exist_ok=True)
    path = DAYS / "index.json"
    idx = json.loads(path.read_text()) if path.exists() else {}
    idx[kind] = entries
    path.write_text(json.dumps(idx, indent=1))


def main() -> None:
    reps = representative_dates()
    entries = []
    for season, day in sorted(reps.items()):
        t0 = time.time()
        obj = build_day(day)
        save_day(obj, DAYS / f"{day}.json")
        size = (DAYS / f"{day}.json").stat().st_size / 1e6
        print(f"{season:6s} {day}: {len(obj['o']):,} flights, {size:.1f} MB, {time.time()-t0:.1f}s")
        entries.append({"season": season, "date": day})
    update_index(entries, "whatif")


if __name__ == "__main__":
    main()
