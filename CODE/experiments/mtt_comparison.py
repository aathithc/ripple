"""Design check: which minimum-turn-time (MTT) estimator should we use?

Usage (from the repo root, after build_rotations.py):
    python CODE/experiments/mtt_comparison.py

Both estimators are fit on 2023 and evaluated on held-out 2024 pairs:
  all_turns   5th percentile of all actual turn times per (airline, airport)
              (what build_rotations.py uses)
  pressured   5th percentile only over turns where the inbound was >= 15 min
              late and the next departure left late (turns done "as fast as
              possible")
Writes CODE/experiments/results/mtt_comparison.csv.
"""
import sys
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from common import DERIVED, RESULTS  # noqa: E402

ESTIMATORS = {"all_turns": "TRUE",
              "pressured": "in_arr_delay >= 15 AND out_dep_delay > 0"}


def main() -> None:
    con = duckdb.connect()
    pairs = (DERIVED / "pairs.parquet").as_posix()
    con.execute(f"CREATE VIEW P AS SELECT * FROM '{pairs}' WHERE year(FlightDate) = 2023")
    rows = []
    for name, cond in ESTIMATORS.items():
        con.execute(f"""
        CREATE OR REPLACE TEMP TABLE m AS
        WITH base AS (SELECT carrier, airport, actual_turn FROM P WHERE {cond}),
             ap AS (SELECT carrier, airport, count(*) n,
                           quantile_cont(actual_turn, 0.05) q FROM base GROUP BY 1, 2),
             cr AS (SELECT carrier, quantile_cont(actual_turn, 0.05) qc FROM base GROUP BY 1)
        SELECT carrier, airport, CASE WHEN n >= 100 THEN q ELSE qc END AS mtt
        FROM ap JOIN cr USING (carrier)""")
        r = con.execute(f"""
        WITH t AS (SELECT p.*, greatest(0, in_arr_delay - (sched_gap - m.mtt)) AS c,
                          sched_gap - m.mtt AS buf
                   FROM '{pairs}' p JOIN m USING (carrier, airport)
                   WHERE year(FlightDate) = 2024)
        SELECT corr(c, out_late_aircraft) FILTER (out_late_aircraft IS NOT NULL),
               avg((buf < 0)::INT),
               avg(abs(c - greatest(0, out_dep_delay))) FILTER (in_arr_delay >= 15),
               count(*)
        FROM t""").fetchone()
        med = con.execute("SELECT median(mtt) FROM m").fetchone()[0]
        rows.append({"estimator": name, "corr_carry_lateaircraft_2024": round(r[0], 4),
                     "share_negative_buffer_2024": round(r[1], 4),
                     "mae_carry_vs_next_dep_delay_2024": round(r[2], 2),
                     "median_mtt_min": med, "test_pairs": r[3]})
    df = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / "mtt_comparison.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
