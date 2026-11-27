"""Step 2: rebuild aircraft rotations and measure delay pass-through.

Usage (from the repo root):
    python CODE/pipeline/build_rotations.py                 # all 24 months
    python CODE/pipeline/build_rotations.py --months 2023-01:2023-03

What it does, in plain terms
----------------------------
1. legs: every operated flight (not cancelled/diverted, has a tail number) with
   scheduled and actual times converted to UTC, ordered within each aircraft's
   day (leg_idx = 1, 2, 3 ...).
2. pairs: each inbound leg joined to the SAME aircraft's next leg that day.
   Pairs are classified:
     broken  next origin != inbound destination (a leg is missing)
     swap    next scheduled departure before inbound scheduled arrival (the
             airline gave an already-late flight this plane; delay ran the
             other way)
     bad     actual next departure before actual inbound arrival (bad record)
     usable  everything else; only usable pairs are used to learn weights.
3. Minimum turn time (MTT) per (airline, airport): the 5th percentile of the
   ACTUAL turn time (next actual departure - inbound actual arrival) on usable
   TRAIN pairs. It is the fastest turn the airline realistically achieves
   there. Fallback: airline-wide 5th percentile when an airport has < 100
   pairs for that airline.
4. For each usable pair:
     buffer = scheduled gap - MTT          (minutes of slack)
     carry  = max(0, inbound arrival delay - buffer)
              (delay the buffer could NOT absorb: what the model expects to
              pass to the next departure)
     obs    = max(0, next departure delay)
   plus LateAircraftDelay of the next leg (the airline's own attribution of
   delay to the late inbound aircraft), which we use to validate carry.

Outputs
-------
data/derived/legs.parquet, data/derived/pairs.parquet, data/derived/mtt.csv
CODE/experiments/results/rotation_summary.csv        pair classification counts
CODE/experiments/results/carry_validation.csv/.png   carry vs observed delay
"""
import argparse
import sys
import time
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import AIRPORTS, DERIVED, RESULTS, TRAIN, parquet_list, parse_range, season_sql  # noqa: E402

MTT_MIN_PAIRS = 100
MTT_PCTL = 0.05


def build(con, start: str, end: str, out_dir: Path, mtt_range=TRAIN, quiet=False) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = parquet_list(start, end)
    t0 = time.time()
    con.execute(f"""
    CREATE OR REPLACE TABLE legs AS
    WITH f AS (
      SELECT f.*, ao.tz AS otz,
             timezone(ao.tz, f.FlightDate::TIMESTAMP
                      + to_minutes((CRSDepTime // 100) * 60 + CRSDepTime % 100)) AS sched_dep_utc
      FROM read_parquet({files}) f
      JOIN '{AIRPORTS.as_posix()}' ao ON ao.code = f.Origin
      JOIN '{AIRPORTS.as_posix()}' ad ON ad.code = f.Dest
      WHERE Cancelled = 0 AND Diverted = 0 AND Tail_Number IS NOT NULL
        AND CRSElapsedTime IS NOT NULL AND DepDelay IS NOT NULL AND ArrDelay IS NOT NULL)
    SELECT FlightDate, Reporting_Airline AS carrier, Tail_Number AS tail,
           Flight_Number_Reporting_Airline AS flight, Origin AS origin, Dest AS dest,
           CRSDepTime // 100 AS dep_hour_local,
           {season_sql('FlightDate')} AS season,
           sched_dep_utc,
           sched_dep_utc + to_minutes(CRSElapsedTime::INTEGER) AS sched_arr_utc,
           DepDelay AS dep_delay, ArrDelay AS arr_delay,
           LateAircraftDelay AS late_aircraft_delay,
           Distance AS distance,
           row_number() OVER (PARTITION BY Tail_Number, FlightDate
                              ORDER BY sched_dep_utc, CRSDepTime, CRSElapsedTime, Flight_Number_Reporting_Airline, Origin) AS leg_idx
    FROM f
    """)
    con.execute(f"""
    CREATE OR REPLACE TABLE pairs_all AS
    SELECT a.FlightDate, a.tail, a.carrier, a.dest AS airport, a.origin AS prev_origin,
           b.dest AS next_dest, a.dep_hour_local AS in_dep_hour, b.dep_hour_local AS out_dep_hour,
           b.season, a.leg_idx AS in_idx, a.flight AS in_flight, b.flight AS out_flight,
           a.dep_delay AS in_dep_delay,
           a.sched_arr_utc AS in_sched_arr, b.sched_dep_utc AS out_sched_dep,
           date_diff('minute', a.sched_arr_utc, b.sched_dep_utc) AS sched_gap,
           date_diff('minute', a.sched_arr_utc + to_minutes(a.arr_delay::INTEGER),
                     b.sched_dep_utc + to_minutes(b.dep_delay::INTEGER)) AS actual_turn,
           a.arr_delay AS in_arr_delay, b.dep_delay AS out_dep_delay,
           b.late_aircraft_delay AS out_late_aircraft,
           CASE WHEN b.origin <> a.dest THEN 'broken'
                WHEN b.sched_dep_utc < a.sched_arr_utc THEN 'swap'
                WHEN b.sched_dep_utc + to_minutes(b.dep_delay::INTEGER)
                     < a.sched_arr_utc + to_minutes(a.arr_delay::INTEGER) THEN 'bad'
                ELSE 'usable' END AS kind
    FROM legs a JOIN legs b
      ON a.tail = b.tail AND a.FlightDate = b.FlightDate AND b.leg_idx = a.leg_idx + 1
    """)
    # Minimum turn time from usable TRAIN pairs (or from whatever is loaded if
    # the requested range has no train months, e.g. a quick test run).
    mt0, mt1 = mtt_range
    has_train = con.execute(f"""SELECT count(*) FROM pairs_all WHERE kind='usable'
        AND strftime(FlightDate, '%Y-%m') BETWEEN '{mt0}' AND '{mt1}'""").fetchone()[0]
    mwhere = (f"strftime(FlightDate, '%Y-%m') BETWEEN '{mt0}' AND '{mt1}'"
              if has_train else "TRUE")
    con.execute(f"""
    CREATE OR REPLACE TABLE mtt AS
    WITH base AS (SELECT carrier, airport, actual_turn FROM pairs_all
                  WHERE kind = 'usable' AND {mwhere}),
         ap AS (SELECT carrier, airport, count(*) n,
                       quantile_cont(actual_turn, {MTT_PCTL}) q FROM base GROUP BY 1, 2),
         cr AS (SELECT carrier, quantile_cont(actual_turn, {MTT_PCTL}) qc FROM base GROUP BY 1)
    SELECT ap.carrier, ap.airport, ap.n,
           CASE WHEN ap.n >= {MTT_MIN_PAIRS} THEN ap.q ELSE cr.qc END AS mtt,
           ap.n >= {MTT_MIN_PAIRS} AS own_estimate
    FROM ap JOIN cr USING (carrier)
    """)
    con.execute("""
    CREATE OR REPLACE TABLE pairs AS
    SELECT p.* EXCLUDE (kind), coalesce(m.mtt, c.qc) AS mtt,
           p.sched_gap - coalesce(m.mtt, c.qc) AS buffer,
           greatest(0, p.in_arr_delay - (p.sched_gap - coalesce(m.mtt, c.qc))) AS carry,
           greatest(0, p.out_dep_delay) AS obs
    FROM pairs_all p
    LEFT JOIN mtt m USING (carrier, airport)
    LEFT JOIN (SELECT carrier, median(mtt) qc FROM mtt GROUP BY 1) c USING (carrier)
    WHERE p.kind = 'usable'
    """)
    for name in ("legs", "pairs"):
        con.execute(f"COPY {name} TO '{(out_dir / (name + '.parquet')).as_posix()}' "
                    "(FORMAT PARQUET, COMPRESSION ZSTD)")
    con.execute(f"COPY mtt TO '{(out_dir / 'mtt.csv').as_posix()}' (HEADER)")
    stats = dict(zip(*[[r[0] for r in con.execute(
        "SELECT kind, count(*) FROM pairs_all GROUP BY 1 ORDER BY 1").fetchall()],
        [r[1] for r in con.execute("SELECT kind, count(*) FROM pairs_all GROUP BY 1 ORDER BY 1").fetchall()]]))
    stats["legs"] = con.execute("SELECT count(*) FROM legs").fetchone()[0]
    stats["seconds"] = round(time.time() - t0, 2)
    if not quiet:
        print(f"legs={stats['legs']:,}  pairs by kind={ {k: v for k, v in stats.items() if k not in ('legs', 'seconds')} }"
              f"  ({stats['seconds']} s)")
    return stats


def validate(con) -> None:
    """How well does the buffer model's 'carry' match what really happened?"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    RESULTS.mkdir(parents=True, exist_ok=True)
    df = con.execute("""
    SELECT CASE WHEN carry = 0 THEN '0'
                WHEN carry < 15 THEN '1-14' WHEN carry < 30 THEN '15-29'
                WHEN carry < 60 THEN '30-59' WHEN carry < 120 THEN '60-119'
                ELSE '120+' END AS carry_bin,
           min(carry) AS lo, count(*) AS pairs,
           avg(carry) AS mean_carry, avg(obs) AS mean_next_dep_delay,
           avg(coalesce(out_late_aircraft, 0)) AS mean_late_aircraft_delay,
           avg(CASE WHEN out_dep_delay >= 15 THEN 1 ELSE 0 END) AS share_next_late15
    FROM pairs GROUP BY 1 ORDER BY lo""").df().drop(columns="lo")
    df.to_csv(RESULTS / "carry_validation.csv", index=False)
    corr = con.execute("""SELECT corr(carry, out_late_aircraft), count(*)
        FROM pairs WHERE out_late_aircraft IS NOT NULL""").fetchone()
    mtt = con.execute("""SELECT count(*), avg(mtt), quantile_cont(mtt, [0.1, 0.5, 0.9]),
        avg(own_estimate::INT) FROM mtt""").fetchone()
    print(df.to_string(index=False))
    print(f"corr(carry, LateAircraftDelay) = {corr[0]:.3f} over {corr[1]:,} pairs "
          "(where BTS reports delay causes, i.e. next arrival >= 15 min late)")
    print(f"MTT: {mtt[0]} airline-airport cells, mean {mtt[1]:.1f} min, "
          f"p10/p50/p90 {[round(x, 1) for x in mtt[2]]}, own estimate {100*mtt[3]:.0f}%")

    fig, ax = plt.subplots(figsize=(6.4, 4))
    x = range(len(df))
    ax.plot(x, df.mean_carry, "o-", label="model carry (expected)")
    ax.plot(x, df.mean_next_dep_delay, "s-", label="observed next departure delay")
    ax.plot(x, df.mean_late_aircraft_delay, "^-", label="BTS LateAircraftDelay")
    ax.set_xticks(list(x), df.carry_bin)
    ax.set_xlabel("carry bin (minutes the buffer could not absorb)")
    ax.set_ylabel("mean minutes")
    ax.set_title("Turnaround buffer model vs. observed delay, 2023-2024")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "carry_validation.png", dpi=150)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--months", default="2023-01:2024-12", help="YYYY-MM or YYYY-MM:YYYY-MM")
    a = p.parse_args()
    start, end = parse_range(a.months)
    con = duckdb.connect()
    con.execute("SET preserve_insertion_order = false")
    stats = build(con, start, end, DERIVED)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "rotation_summary.csv", "w") as f:
        f.write("metric,value\n")
        for k, v in stats.items():
            f.write(f"{k},{v}\n")
    validate(con)


if __name__ == "__main__":
    main()
