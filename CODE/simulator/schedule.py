"""Build a one-day flight schedule with per-flight cascade parameters.

A "day" is every operated flight on one FlightDate, ordered by aircraft
rotation, with:
  dep, arr   scheduled departure / arrival, minutes after 00:00 US Eastern
             on that date (one clock for the whole country, for display)
  depl       scheduled departure in the ORIGIN's local minutes (for shocks)
  nx         index of the same aircraft's next leg (-1 if none, or if the
             chain is broken / an aircraft swap)
  buf        buffer before that next leg = scheduled gap - minimum turn time
  p, b, r    learned edge weights of this flight's edge (origin, dest,
             local departure hour, season): activation probability,
             pass-through fraction, en-route recovery (TRAIN year only)
  dd, ad     what actually happened (departure / arrival delay, minutes)

Edge weights always come from data/derived/edges.parquet (learned on 2023),
so a 2024 day is simulated with no information from 2024 except its schedule.
"""
import json
import sys
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from common import AIRPORTS, DERIVED, TRAIN, season_of_month  # noqa: E402

ET = ZoneInfo("America/New_York")
_cache = {}


def _params():
    if "params" in _cache:
        return _cache["params"]
    e = pd.read_parquet(DERIVED / "edges.parquet")
    e["fw"] = e.n_flights
    # Fallbacks for an edge never seen in 2023 at that hour.
    route = (e.groupby(["a", "b", "s"])
             .apply(lambda g: pd.Series({k: np.average(g[k], weights=g.fw) for k in ("p", "beta", "rec")}),
                    include_groups=False).reset_index())
    dest = (e.groupby(["b", "s"])
            .apply(lambda g: pd.Series({k: np.average(g[k], weights=g.fw) for k in ("p", "beta", "rec")}),
                   include_groups=False).reset_index())
    glob = (e.groupby("s")
            .apply(lambda g: pd.Series({k: np.average(g[k], weights=g.fw) for k in ("p", "beta", "rec")}),
                   include_groups=False).reset_index())
    mtt = pd.read_csv(DERIVED / "mtt.csv")
    _cache["params"] = (e[["a", "b", "h", "s", "p", "beta", "rec"]], route, dest, glob, mtt)
    return _cache["params"]


def representative_dates(con=None) -> dict:
    """Per season: the TRAIN-year Tue-Thu whose flight count is the median."""
    con = con or duckdb.connect()
    df = con.execute(f"""
        SELECT FlightDate, season, count(*) n FROM '{(DERIVED / 'legs.parquet').as_posix()}'
        WHERE strftime(FlightDate, '%Y-%m') BETWEEN '{TRAIN[0]}' AND '{TRAIN[1]}'
          AND dayofweek(FlightDate) IN (2, 3, 4)
        GROUP BY 1, 2""").df()
    out = {}
    for s, g in df.groupby("season"):
        med = g.n.median()
        g = g.assign(dist=(g.n - med).abs()).sort_values(["dist", "FlightDate"])
        out[s] = str(g.FlightDate.iloc[0].date())
    return out


def build_day(day: str, con=None) -> dict:
    con = con or duckdb.connect()
    edges, route, dest, glob, mtt = _params()
    d = date.fromisoformat(day)
    season = season_of_month(d.month)
    legs = con.execute(f"""
        SELECT * FROM '{(DERIVED / 'legs.parquet').as_posix()}'
        WHERE FlightDate = DATE '{day}' ORDER BY tail, leg_idx""").df()
    if legs.empty:
        raise ValueError(f"no flights on {day}")
    ap = pd.read_csv(AIRPORTS).set_index("code")
    midnight_et = datetime(d.year, d.month, d.day, tzinfo=ET)

    # Minutes since 00:00 ET; the UTC timestamps from DuckDB carry tz info.
    def et_minutes(ts):
        ts = pd.to_datetime(ts, utc=True)
        return ((ts - pd.Timestamp(midnight_et)).dt.total_seconds() // 60).astype(int).to_numpy()

    dep = et_minutes(legs.sched_dep_utc)
    arr = et_minutes(legs.sched_arr_utc)
    codes = sorted(set(legs.origin) | set(legs.dest))
    idx = {c: i for i, c in enumerate(codes)}
    noon = datetime(d.year, d.month, d.day, 12, tzinfo=ET)
    off = {c: int((noon.astimezone(ZoneInfo(ap.at[c, "tz"])).utcoffset()
                   - noon.utcoffset()).total_seconds() // 60) for c in codes}
    depl = dep + legs.origin.map(off).to_numpy()

    # Next leg of the same aircraft, only if it really continues the chain.
    same_tail = (legs["tail"].shift(-1) == legs["tail"]).to_numpy()
    cont = same_tail & (legs.origin.shift(-1) == legs.dest).to_numpy()
    nxt_dep = np.roll(dep, -1)
    cont &= nxt_dep >= arr
    nx_ = np.where(cont, np.arange(len(legs)) + 1, -1)

    m = legs[["carrier", "dest"]].merge(mtt.rename(columns={"airport": "dest"}),
                                        on=["carrier", "dest"], how="left")["mtt"]
    carrier_med = mtt.groupby("carrier").mtt.median()
    m = m.fillna(legs.carrier.map(carrier_med)).fillna(mtt.mtt.median()).to_numpy()
    buf = np.where(cont, nxt_dep - arr - m, 0.0)

    key = pd.DataFrame({"a": legs.origin, "b": legs.dest, "h": legs.dep_hour_local, "s": season})
    pr = key.merge(edges, on=["a", "b", "h", "s"], how="left")
    for k in ("p", "beta", "rec"):
        fb = (key.merge(route, on=["a", "b", "s"], how="left")[k]
              .fillna(key.merge(dest, on=["b", "s"], how="left")[k])
              .fillna(float(glob.set_index("s").at[season, k])))
        pr[k] = pr[k].fillna(fb)

    carriers = sorted(legs.carrier.unique())
    cidx = {c: i for i, c in enumerate(carriers)}
    return {
        "date": day, "season": season,
        "airports": codes, "offset": [off[c] for c in codes],
        "carriers": carriers,
        "o": legs.origin.map(idx).tolist(), "d": legs.dest.map(idx).tolist(),
        "dep": dep.tolist(), "arr": arr.tolist(), "depl": depl.tolist(),
        "nx": nx_.tolist(), "buf": np.round(buf, 1).tolist(),
        "p": np.round(pr.p.to_numpy(), 4).tolist(),
        "b": np.round(pr.beta.to_numpy(), 4).tolist(),
        "r": np.round(pr.rec.to_numpy(), 2).tolist(),
        "c": legs.carrier.map(cidx).tolist(), "f": legs.flight.fillna(0).astype(int).tolist(),  # 1 raw F9 record lacks a number
        "t": legs["tail"].tolist(),
        "dd": legs.dep_delay.round().astype(int).tolist(),
        "ad": legs.arr_delay.round().astype(int).tolist(),
    }


def save_day(day_obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(day_obj, f, separators=(",", ":"))


def load_day(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)
