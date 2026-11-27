"""Convert downloaded BTS zips into one Parquet file per month, keeping only
the columns Ripple needs, and print basic data-quality counts.

Usage:
    python CODE/data/build_parquet.py

Reads data/raw/*.zip and writes data/parquet/ontime_YYYY_MM.parquet.
Query all months together with DuckDB:
    SELECT ... FROM 'data/parquet/*.parquet'
"""
import zipfile
from pathlib import Path

import duckdb

RAW = Path("data/raw")
OUT = Path("data/parquet")

COLUMNS = [
    "FlightDate", "Reporting_Airline", "Tail_Number",
    "Flight_Number_Reporting_Airline", "Origin", "Dest",
    "CRSDepTime", "DepTime", "DepDelay",
    "CRSArrTime", "ArrTime", "ArrDelay",
    "Cancelled", "Diverted", "CRSElapsedTime", "Distance",
    "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay",
    "LateAircraftDelay",
]


def convert(zpath: Path, con: duckdb.DuckDBPyConnection) -> None:
    out = OUT / zpath.with_suffix(".parquet").name
    if out.exists():
        print(f"skip {out.name} (exists)")
        return
    with zipfile.ZipFile(zpath) as z:
        csv_name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        tmp_csv = OUT / csv_name
        z.extract(csv_name, OUT)
    cols = ", ".join(f'"{c}"' for c in COLUMNS)
    con.execute(f"""
        COPY (SELECT {cols} FROM read_csv_auto('{tmp_csv.as_posix()}',
                                               all_varchar=false, header=true))
        TO '{out.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    tmp_csv.unlink()
    n, cancelled, no_tail = con.execute(f"""
        SELECT count(*),
               sum(CASE WHEN Cancelled = 1 THEN 1 ELSE 0 END),
               sum(CASE WHEN Tail_Number IS NULL OR Tail_Number = '' THEN 1 ELSE 0 END)
        FROM '{out.as_posix()}'
    """).fetchone()
    print(f"{out.name}: {n:,} flights, {cancelled:,} cancelled, {no_tail:,} missing tail")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    for zpath in sorted(RAW.glob("ontime_*.zip")):
        convert(zpath, con)


if __name__ == "__main__":
    main()
