"""Download monthly BTS Reporting Carrier On-Time Performance zips.

Usage:
    python CODE/data/download_bts.py --start 2023-01 --end 2024-12

Files go to data/raw/. Months already downloaded are skipped, so the script
can be re-run after an interruption.
"""
import argparse
from pathlib import Path

import requests
from tqdm import tqdm

URL = ("https://transtats.bts.gov/PREZIP/"
       "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{y}_{m}.zip")
RAW = Path("data/raw")


def months(start: str, end: str):
    y, m = map(int, start.split("-"))
    ey, em = map(int, end.split("-"))
    while (y, m) <= (ey, em):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def download(y: int, m: int) -> None:
    out = RAW / f"ontime_{y}_{m:02d}.zip"
    if out.exists() and out.stat().st_size > 0:
        print(f"skip {out.name} (exists)")
        return
    tmp = out.with_suffix(".part")
    with requests.get(URL.format(y=y, m=m), stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True,
                                        desc=out.name) as bar:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.rename(out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--start", required=True, help="YYYY-MM")
    p.add_argument("--end", required=True, help="YYYY-MM")
    a = p.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    for y, m in months(a.start, a.end):
        download(y, m)


if __name__ == "__main__":
    main()
