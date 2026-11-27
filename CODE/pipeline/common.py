"""Shared paths and settings for every Ripple script.

Train / test split (a design decision, used everywhere):
    TRAIN = 2023-01 .. 2023-12   (learn minimum turn times and edge weights)
    TEST  = 2024-01 .. 2024-12   (held out: accuracy and replay experiments only)
Seasons are meteorological: winter = Dec-Feb, spring = Mar-May,
summer = Jun-Aug, fall = Sep-Nov.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "CODE"
DATA = ROOT / "data"
PARQUET = DATA / "parquet"
DERIVED = DATA / "derived"
AIRPORTS = DATA / "ref" / "airports.csv"
RESULTS = CODE / "experiments" / "results"
APP_DATA = CODE / "app" / "data"

TRAIN = ("2023-01", "2023-12")
TEST = ("2024-01", "2024-12")
SEASONS = ["winter", "spring", "summer", "fall"]

# SQL expression mapping a DATE column to a season name.
def season_sql(col: str) -> str:
    return (f"CASE WHEN month({col}) IN (12, 1, 2) THEN 'winter' "
            f"WHEN month({col}) IN (3, 4, 5) THEN 'spring' "
            f"WHEN month({col}) IN (6, 7, 8) THEN 'summer' ELSE 'fall' END")


def season_of_month(m: int) -> str:
    return SEASONS[(m % 12) // 3]


def months(start: str, end: str):
    y, m = map(int, start.split("-"))
    ey, em = map(int, end.split("-"))
    while (y, m) <= (ey, em):
        yield f"{y}-{m:02d}"
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def parquet_list(start: str, end: str) -> str:
    """DuckDB list literal of the monthly Parquet files in [start, end]."""
    files = [PARQUET / f"ontime_{ym.replace('-', '_')}.parquet" for ym in months(start, end)]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        sys.exit(f"Missing Parquet files: {missing}. Run CODE/data/build_parquet.py first.")
    return "[" + ", ".join(f"'{f.as_posix()}'" for f in files) + "]"


def parse_range(spec: str):
    """'2023-01:2023-12' -> ('2023-01', '2023-12'); '2023-03' -> ('2023-03', '2023-03')."""
    a, _, b = spec.partition(":")
    return a, (b or a)
