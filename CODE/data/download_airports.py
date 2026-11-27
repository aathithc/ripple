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
# Fallback for airports OpenFlights lacks (newer airports): coordinates from
# OurAirports (public domain). It has no time-zone column, so zones are set by
# hand here from the airport's location.
OURAIRPORTS_URL = "https://davidmegginson.github.io/ourairports-data/airports.csv"
MANUAL_TZ = {
    "BIH": "America/Los_Angeles",  # Bishop, CA (Pacific)
    "XWA": "America/Chicago",      # Williston, ND (Williams County is Central)
    "EAR": "America/Chicago",      # Kearney, NE (Central)
}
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
    gap = m["lat"].isna() | m["tz"].isna()
    if gap.any():
        oa_path = REF / "ourairports.csv"
        if not oa_path.exists():
            r = requests.get(OURAIRPORTS_URL, timeout=120)
            r.raise_for_status()
            oa_path.write_bytes(r.content)
        oa = pd.read_csv(oa_path, usecols=["iata_code", "name", "municipality",
                                           "iso_country", "latitude_deg", "longitude_deg"])
        oa = oa.dropna(subset=["iata_code"]).drop_duplicates("iata_code").set_index("iata_code")
        for i in m.index[gap]:
            code = m.at[i, "code"]
            if code in oa.index and code in MANUAL_TZ:
                row = oa.loc[code]
                m.loc[i, ["name", "city", "country", "lat", "lon", "tz"]] = [
                    row["name"], row["municipality"], row["iso_country"],
                    row["latitude_deg"], row["longitude_deg"], MANUAL_TZ[code]]
                print(f"filled {code} from OurAirports: {row['name']} "
                      f"({row['latitude_deg']:.4f}, {row['longitude_deg']:.4f}) tz={MANUAL_TZ[code]}")
    missing = m[m["lat"].isna() | m["tz"].isna()]
    m.dropna(subset=["lat", "tz"]).drop(columns="flights").to_csv(
        REF / "airports.csv", index=False)
    print(f"BTS airports: {len(m)}; with coordinates+tz: {len(m) - len(missing)}")
    if len(missing):
        print("Missing from OpenFlights (flights touching them are dropped from rotations):")
        print(missing[["code", "flights"]].to_string(index=False))


if __name__ == "__main__":
    main()
