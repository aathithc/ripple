"""Describe each replay day from the data (to check against news reports of
its cause, which are listed with sources in DOC/design_notes.md).

Usage (from the repo root, after replay.py):
    python CODE/experiments/replay_context.py

Writes CODE/experiments/results/replay_day_context.csv: per day, BTS
cancellations, the airports and airlines with the highest mean departure
delay (>= 100 / >= 300 operated departures), and the airline with the most
cancellations.
"""
import sys
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from common import DERIVED, PARQUET, RESULTS  # noqa: E402


def main() -> None:
    days = pd.read_csv(RESULTS / "replay_days.csv").FlightDate.astype(str)
    con = duckdb.connect()
    legs = (DERIVED / "legs.parquet").as_posix()
    raw = (PARQUET / "*.parquet").as_posix()
    rows = []
    for d in days:
        canc, total = con.execute(f"""SELECT count(*) FILTER (Cancelled = 1), count(*)
                                      FROM '{raw}' WHERE FlightDate = DATE '{d}'""").fetchone()
        ap = con.execute(f"""SELECT origin, round(avg(dep_delay)) FROM '{legs}' WHERE FlightDate = DATE '{d}'
                             GROUP BY 1 HAVING count(*) >= 100 ORDER BY 2 DESC LIMIT 3""").fetchall()
        cr = con.execute(f"""SELECT carrier, round(avg(dep_delay)) FROM '{legs}' WHERE FlightDate = DATE '{d}'
                             GROUP BY 1 HAVING count(*) >= 300 ORDER BY 2 DESC LIMIT 3""").fetchall()
        cc = con.execute(f"""SELECT Reporting_Airline, count(*) FROM '{raw}' WHERE FlightDate = DATE '{d}'
                             AND Cancelled = 1 GROUP BY 1 ORDER BY 2 DESC LIMIT 1""").fetchone()
        rows.append({"date": d, "scheduled": total, "cancelled": canc,
                     "cancelled_pct": round(100 * canc / total, 1),
                     "worst_airports_mean_dep_delay": "; ".join(f"{a} {int(m)}" for a, m in ap),
                     "worst_airlines_mean_dep_delay": "; ".join(f"{a} {int(m)}" for a, m in cr),
                     "most_cancellations": f"{cc[0]} {cc[1]}"})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "replay_day_context.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
