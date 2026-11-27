"""Time-aware delay cascade: independent cascade (Kempe et al. 2003) extended so
edges pass delay MINUTES along real aircraft rotations.

The same algorithm is ported line by line to CODE/app/js/cascade.js; the
parity test (CODE/simulator/test_parity.py) checks both give identical
results in mean-field mode.

Scenario: (airport, delay minutes D, local start minute t, window W).
  1. Seeds: every departure from the airport scheduled in [t, t + W) local
     time starts with departure delay D.
  2. A flight with departure delay x arrives late by  a = max(0, x + rec).
  3. At its destination the aircraft's next leg has buffer `buf`:
         carry = max(0, a - max(0, buf))
     A negative buffer (scheduled turn shorter than the minimum turn time)
     means no slack: the extra delay passes in full, but the tight schedule
     itself does not create new delay in a what-if scenario. (Forecasting
     from real delay states, CODE/experiments/accuracy.py, uses raw buf.)
  4. Independent cascade step: with probability p the edge activates and the
     next departure is delayed by beta * carry; otherwise by 0.
     (mean-field mode, used for forecasts: always p * beta * carry.)
  5. Repeat along the rotation until less than 1 minute is passed.
Monte Carlo over `runs` independent runs gives, per flight, the mean delay
and the probability of being >= 15 min late, and per airport the
probability that at least one cascaded arrival there is >= 15 min late.
"""
import numpy as np

LATE = 15.0
MIN_PASS = 1.0


def shocked_flights(day: dict, airport: str, start_local: int, window: int = 60):
    ai = day["airports"].index(airport)
    o, depl = np.asarray(day["o"]), np.asarray(day["depl"])
    return np.flatnonzero((o == ai) & (depl >= start_local) & (depl < start_local + window))


def simulate(day: dict, airport: str, delay: float, start_local: int, window: int = 60,
             runs: int = 200, seed: int = 0, mean_field: bool = False, arrays=None):
    """Return dict with per-flight results and per-airport summary."""
    a = arrays or as_arrays(day)
    seeds = shocked_flights(day, airport, start_local, window)
    K = 1 if mean_field else runs
    rng = np.random.default_rng(seed)
    dep_delay = {}          # flight -> array(K) departure delay
    seed_set = set(seeds.tolist())
    for f0 in seeds:
        f = int(f0)
        if f in dep_delay:  # already reached by an earlier seed on this aircraft
            continue
        x = np.full(K, float(delay))
        while True:
            if f in seed_set:
                x = np.maximum(x, delay)
            if f in dep_delay:
                x = np.maximum(x, dep_delay[f])
            dep_delay[f] = x
            arr = np.maximum(0.0, x + a["r"][f])
            nxt = a["nx"][f]
            if nxt < 0:
                break
            carry = np.maximum(0.0, arr - max(0.0, a["buf"][f]))
            if mean_field:
                x = a["p"][f] * a["b"][f] * carry
            else:
                x = np.where(rng.random(K) < a["p"][f], a["b"][f] * carry, 0.0)
            if x.max() < MIN_PASS:
                break
            f = int(nxt)
    return summarize(day, a, dep_delay, seed_set, K)


def as_arrays(day: dict) -> dict:
    return {k: np.asarray(day[k]) for k in ("o", "d", "dep", "arr", "nx", "buf", "p", "b", "r")}


def summarize(day, a, dep_delay, seed_set, K):
    flights = sorted(dep_delay)
    n_ap = len(day["airports"])
    ap_late_any = np.zeros((n_ap, K), dtype=bool)
    ap = {}
    rows = []
    downstream = 0.0
    for f in flights:
        x = dep_delay[f]
        arr = np.maximum(0.0, x + a["r"][f])
        mx, ma = float(x.mean()), float(arr.mean())
        if f not in seed_set:
            downstream += mx
        dest = int(a["d"][f])
        ap_late_any[dest] |= arr >= LATE
        rows.append({"flight": f, "dep_delay": mx, "arr_delay": ma,
                     "p_late": float((arr >= LATE).mean()), "seed": f in seed_set})
        if ma >= LATE:
            s = ap.setdefault(dest, {"first_late": 1e9, "minutes": 0.0, "flights": 0,
                                     "worst": None, "worst_delay": -1})
            t = a["arr"][f] + ma
            s["first_late"] = min(s["first_late"], float(t))
            s["minutes"] += ma
            s["flights"] += 1
            if ma > s["worst_delay"]:
                s["worst"], s["worst_delay"] = f, ma
    for i, s in ap.items():
        s["p_late"] = float(ap_late_any[i].mean())
    return {"flights": rows, "airports": {day["airports"][i]: s for i, s in ap.items()},
            "p_late": {day["airports"][i]: float(ap_late_any[i].mean())
                       for i in range(n_ap) if ap_late_any[i].any()},
            "downstream_minutes": downstream, "n_seeds": len(seed_set)}


def trace(day: dict, result: dict, airport: str):
    """Chain of flights that carried the delay to `airport` (seed first)."""
    s = result["airports"].get(airport)
    if not s:
        return []
    delays = {r["flight"]: r for r in result["flights"]}
    prev = {}
    for f in delays:
        n = day["nx"][f]
        if n >= 0:
            prev[n] = f
    chain, f = [], s["worst"]
    while f is not None:
        r = delays[f]
        chain.append({"carrier": day["carriers"][day["c"][f]], "flight": day["f"][f],
                      "tail": day["t"][f], "from": day["airports"][day["o"][f]],
                      "to": day["airports"][day["d"][f]], "sched_dep_et": day["dep"][f],
                      "dep_delay": round(r["dep_delay"], 1), "arr_delay": round(r["arr_delay"], 1),
                      "seed": r["seed"]})
        if r["seed"]:
            break
        f = prev.get(f) if prev.get(f) in delays else None
    return chain[::-1]
