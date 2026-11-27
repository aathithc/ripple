"""Convert downloaded BTS zips into one Parquet file per month, keeping only
the columns Ripple needs, with explicit types.

Usage (from the repo root):
    python CODE/data/build_parquet.py

Reads data/raw/ontime_YYYY_MM.zip and writes data/parquet/ontime_YYYY_MM.parquet.
Months that already have a Parquet file are skipped. Query all months with DuckDB:
    SELECT ... FROM 'data/parquet/*.parquet'

Data-quality counts (cancelled, diverted, tail-number problems, broken
rotation chains) are produced separately by CODE/data/data_quality.py.
"""
import shutil
import time
import zipfile
from pathlib import Path

import duckdb

RAW = Path("data/raw")
OUT = Path("data/parquet")
TMP = Path("data/tmp")

# Column -> SQL type. Times (CRSDepTime etc.) are local clock times in hhmm
# form (e.g. 1435 = 2:35 pm); delays are minutes.
COLUMNS = {
    "FlightDate": "DATE",
    "Reporting_Airline": "VARCHAR",
    "Tail_Number": "VARCHAR",
    "Flight_Number_Reporting_Airline": "INTEGER",
    "Origin": "VARCHAR",
    "Dest": "VARCHAR",
    "CRSDepTime": "SMALLINT",
    "DepTime": "SMALLINT",
    "DepDelay": "DOUBLE",
    "CRSArrTime": "SMALLINT",
    "ArrTime": "SMALLINT",
    "ArrDelay": "DOUBLE",
    "Cancelled": "DOUBLE",
    "Diverted": "DOUBLE",
    "CRSElapsedTime": "DOUBLE",   # needed for UTC scheduled arrival
    "Distance": "DOUBLE",
    "CarrierDelay": "DOUBLE",
    "WeatherDelay": "DOUBLE",
    "NASDelay": "DOUBLE",
    "SecurityDelay": "DOUBLE",
    "LateAircraftDelay": "DOUBLE",
}


def extract_csv(zpath: Path) -> Path:
    """Stream the CSV inside the zip to a fixed temp path (never trust the
    member name as a filesystem path)."""
    TMP.mkdir(parents=True, exist_ok=True)
    tmp_csv = TMP / (zpath.stem + ".csv")
    with zipfile.ZipFile(zpath) as z:
        member = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        with z.open(member) as src, open(tmp_csv, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
    return tmp_csv


def convert(zpath: Path, con: duckdb.DuckDBPyConnection) -> None:
    out = OUT / zpath.with_suffix(".parquet").name
    if out.exists():
        print(f"skip {out.name} (exists)")
        return
    t0 = time.time()
    tmp_csv = extract_csv(zpath)
    # Read the needed columns as text, then cast, so no column is mistyped by
    # DuckDB's sniffer. Booleans/flags arrive as "0.00"/"1.00".
    select = ", ".join(
        f'TRY_CAST(NULLIF(trim("{c}"), \'\') AS {t}) AS "{c}"' for c, t in COLUMNS.items()
    )
    part = out.with_suffix(".parquet.part")
    con.execute(f"""
        COPY (SELECT {select}
              FROM read_csv('{tmp_csv.as_posix()}', header=true, all_varchar=true))
        TO '{part.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    part.rename(out)
    tmp_csv.unlink()
    n = con.execute(f"SELECT count(*) FROM '{out.as_posix()}'").fetchone()[0]
    print(f"{out.name}: {n:,} rows, {out.stat().st_size/1e6:.1f} MB, {time.time()-t0:.1f}s")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    zips = sorted(RAW.glob("ontime_*.zip"))
    if not zips:
        raise SystemExit("No zips in data/raw/. Run CODE/data/download_bts.py first.")
    for zpath in zips:
        convert(zpath, con)
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
