"""Data-quality report for the ingested BTS data (numbers go into the final report).

Usage (from the repo root, after build_parquet.py and download_airports.py):
    python CODE/data/data_quality.py

Writes:
    CODE/experiments/results/data_quality.csv           overall counts
    CODE/experiments/results/data_quality_by_month.csv  same counts per month

Definitions
-----------
missing tail     Tail_Number empty/NULL (flight cannot be placed in a rotation).
no airport tz    Origin or Dest not in data/ref/airports.csv (no UTC conversion).
operated leg     not cancelled, not diverted, has tail, both airports known,
                 has CRSElapsedTime. Only operated legs are chained.
multi-carrier    a (tail, day) flown under more than one Reporting_Airline:
tail-day         likely a tail number shared/reused across carriers.
consecutive pair two legs of the same tail on the same FlightDate, adjacent
                 when ordered by scheduled departure in UTC.
broken chain     pair where next.Origin != previous.Dest (a leg is missing).
overlap          pair at the same airport where next scheduled departure is
                 before previous scheduled arrival. Checked on Jan-Mar 2023:
                 ~98% of these are consistent in ACTUAL times (plane landed
                 before the next flight left) and the next flight was already
                 very late: they are aircraft swaps (airline gave an already
                 delayed flight a different plane), not reused tails. Split into
                 swap_pairs (actual times consistent) and
                 impossible_pairs (inconsistent even in actual times: suspected
                 reused tail / bad record).
usable pair      same airport and non-negative scheduled gap; these feed step 2.
                 Swap pairs are excluded there: the delay ran the other way.
"""
from pathlib import Path

import duckdb

PARQUET = "data/parquet/*.parquet"
AIRPORTS = "data/ref/airports.csv"
RESULTS = Path("CODE/experiments/results")

# Legs with UTC scheduled times. hhmm -> minutes after local midnight.
LEGS_SQL = f"""
CREATE OR REPLACE TEMP TABLE legs AS
SELECT f.*,
       strftime(f.FlightDate, '%Y-%m') AS month,
       (f.Tail_Number IS NULL OR f.Tail_Number = '') AS missing_tail,
       (ao.tz IS NULL OR ad.tz IS NULL) AS no_tz,
       CASE WHEN ao.tz IS NOT NULL THEN
         timezone(ao.tz, f.FlightDate::TIMESTAMP
                  + to_minutes((f.CRSDepTime // 100) * 60 + f.CRSDepTime % 100))
       END AS sched_dep_utc
FROM '{PARQUET}' f
LEFT JOIN '{AIRPORTS}' ao ON ao.code = f.Origin
LEFT JOIN '{AIRPORTS}' ad ON ad.code = f.Dest;

CREATE OR REPLACE TEMP TABLE ops AS
SELECT *, sched_dep_utc + to_minutes(CRSElapsedTime::INTEGER) AS sched_arr_utc
FROM legs
WHERE Cancelled = 0 AND Diverted = 0 AND NOT missing_tail AND NOT no_tz
  AND CRSElapsedTime IS NOT NULL AND CRSDepTime IS NOT NULL;

CREATE OR REPLACE TEMP TABLE pairs AS
SELECT month, Origin <> prev_dest AS broken,
       Origin = prev_dest AND sched_dep_utc < prev_arr AS overlap,
       Origin = prev_dest AND sched_dep_utc < prev_arr
         AND sched_dep_utc + to_minutes(coalesce(DepDelay, 0)::INTEGER)
             < prev_arr + to_minutes(coalesce(prev_arr_delay, 0)::INTEGER) AS impossible
FROM (SELECT month, Origin, sched_dep_utc, DepDelay,
             lag(Dest) OVER w AS prev_dest, lag(sched_arr_utc) OVER w AS prev_arr,
             lag(ArrDelay) OVER w AS prev_arr_delay
      FROM ops
      WINDOW w AS (PARTITION BY Tail_Number, FlightDate
                   ORDER BY sched_dep_utc, CRSDepTime, CRSElapsedTime, Flight_Number_Reporting_Airline, Origin))
WHERE prev_dest IS NOT NULL;

CREATE OR REPLACE TEMP TABLE tailday AS
SELECT strftime(FlightDate, '%Y-%m') AS month,
       count(DISTINCT Reporting_Airline) > 1 AS multi
FROM legs WHERE NOT missing_tail
GROUP BY Tail_Number, FlightDate, month;
"""


def counts(con, where: str = "TRUE", group: str = "") -> "duckdb.DuckDBPyRelation":
    sel = f"{group}," if group else ""
    by = f"GROUP BY {group} ORDER BY {group}" if group else ""
    j = f"USING ({group})" if group else "ON TRUE"
    return con.sql(f"""
    WITH l AS (SELECT {sel}
                 count(*) AS total_flights,
                 count(*) FILTER (Cancelled = 1) AS cancelled,
                 count(*) FILTER (Diverted = 1) AS diverted,
                 count(*) FILTER (missing_tail) AS missing_tail,
                 count(*) FILTER (no_tz) AS no_airport_tz
               FROM legs {by}),
         o AS (SELECT {sel} count(*) AS operated_legs FROM ops {by}),
         t AS (SELECT {sel} count(*) AS tail_days,
                 count(*) FILTER (multi) AS multi_carrier_tail_days FROM tailday {by}),
         p AS (SELECT {sel} count(*) AS consecutive_pairs,
                 count(*) FILTER (broken) AS broken_chain_pairs,
                 count(*) FILTER (overlap) AS overlap_pairs,
                 count(*) FILTER (overlap AND NOT impossible) AS swap_pairs,
                 count(*) FILTER (impossible) AS impossible_pairs,
                 count(*) FILTER (NOT broken AND NOT overlap) AS usable_pairs
               FROM pairs {by})
    SELECT * FROM l JOIN o {j} JOIN t {j} JOIN p {j}
    """)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(LEGS_SQL)

    overall = counts(con).df().T.reset_index()
    overall.columns = ["metric", "value"]
    base = {"cancelled": "total_flights", "diverted": "total_flights",
            "missing_tail": "total_flights", "no_airport_tz": "total_flights",
            "operated_legs": "total_flights",
            "multi_carrier_tail_days": "tail_days",
            "broken_chain_pairs": "consecutive_pairs", "overlap_pairs": "consecutive_pairs",
            "swap_pairs": "consecutive_pairs", "impossible_pairs": "consecutive_pairs",
            "usable_pairs": "consecutive_pairs"}
    vals = dict(zip(overall.metric, overall.value))
    overall["pct_of"] = overall.metric.map(base)
    overall["pct"] = [round(100 * v / vals[b], 3) if isinstance(b, str) else None
                      for v, b in zip(overall.value, overall.pct_of)]
    overall.to_csv(RESULTS / "data_quality.csv", index=False)
    counts(con, group="month").df().to_csv(RESULTS / "data_quality_by_month.csv", index=False)
    print(overall.to_string(index=False))

    # Placeholder-looking tails among the most frequent values (for inspection).
    print("\nMost frequent tail numbers (check for placeholders):")
    print(con.sql("""SELECT Tail_Number, count(*) n FROM legs WHERE NOT missing_tail
                     GROUP BY 1 ORDER BY 2 DESC LIMIT 8""").df().to_string(index=False))


if __name__ == "__main__":
    main()
