"""Download OpenFlights airports.dat and write data/ref/airports.csv with the
coordinates and time zone of every airport that appears in the BTS data.

Usage (from the repo root, after build_parquet.py):
    python CODE/data/download_airports.py

airports.dat columns (no header): id, name, city, country, IATA, ICAO,
latitude, longitude, altitude, utc_offset, dst, tz_database, type, source.
We keep IATA, name, city, lat, lon and the tz-database zone (e.g.
America/New_York), which is used to convert BTS local times to UTC.
"""
from pathlib import Path

import duckdb
import pandas as pd
import requests

URL = "https://raw.githubusercontent.com/jpatokal/openflights/master/data/airports.dat"
REF = Path("data/ref")
COLS = ["id", "name", "city", "country", "iata", "icao", "lat", "lon", "alt",
        "utc_offset", "dst", "tz", "type", "source"]


def main() -> None:
    REF.mkdir(parents=True, exist_ok=True)
    raw = REF / "airports.dat"
    if not raw.exists():
        r = requests.get(URL, timeout=60)
        r.raise_for_status()
        raw.write_bytes(r.content)
    ap = pd.read_csv(raw, header=None, names=COLS, na_values=["\\N"],
                     keep_default_na=False)
    ap = ap[ap["iata"].str.len() == 3].drop_duplicates("iata")

    bts = duckdb.sql("""
        SELECT code, count(*) AS flights FROM (
            SELECT Origin AS code FROM 'data/parquet/*.parquet'
            UNION ALL SELECT Dest FROM 'data/parquet/*.parquet')
        GROUP BY code""").df()
    m = bts.merge(ap[["iata", "name", "city", "country", "lat", "lon", "tz"]],
                  left_on="code", right_on="iata", how="left").drop(columns="iata")
    missing = m[m["lat"].isna() | m["tz"].isna()]
    m.dropna(subset=["lat", "tz"]).drop(columns="flights").to_csv(
        REF / "airports.csv", index=False)
    print(f"BTS airports: {len(m)}; with coordinates+tz: {len(m) - len(missing)}")
    if len(missing):
        print("Missing from OpenFlights (flights touching them are dropped from rotations):")
        print(missing[["code", "flights"]].to_string(index=False))


if __name__ == "__main__":
    main()
