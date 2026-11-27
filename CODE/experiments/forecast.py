"""Shared forecasting engine for the accuracy (7a) and replay (7b) experiments.

Given one real day (CODE/simulator/schedule.build_day) and a forecast time T
(minutes after 00:00 ET), predict the departure delay of every flight that
has not left by T, using only what is known at T:
  * flights that departed by T: actual departure delay known; arrival delay
    known if landed by T, otherwise predicted as departure delay + rec;
  * a flight past its scheduled departure that has not left is at least
    (T - scheduled departure) late.

Models (all mean-field / expected values):
  ours        d_i = max(lb_i, carry_i + local_a)      (combine="add")
           or d_i = max(lb_i, carry_i, local_a)       (combine="max": a flight
              leaves when the aircraft is ready AND the local constraint has
              cleared, so the two causes overlap instead of stacking)
              The variant is chosen on 2023 training days (accuracy.py).
              carry_i = p_j * beta_j * max(0, arr_j - buf_j) from the same
              aircraft's inbound leg j (learned 2023 weights, raw buffers),
              local_a = mean over departures from airport a in the last hour of
              (actual delay - carry explained by their inbound aircraft): the
              part of delay with local causes, assumed to persist.
  cascade     same without local_a (ablation: rotation propagation only).
  fleurquin   simulation after Fleurquin et al. (2013): full pass-through
              (p = beta = 1, rec = 0), plus passenger/crew connections - each
              departure also waits for a random fraction alpha of flights
              arriving at the same airport 30-180 min before it - plus the same
              local_a, so it differs from `ours` only in how delay propagates.
Persistence and regression baselines are built from `airport_state`.
"""
import bisect
import random

import numpy as np

CONN_LO, CONN_HI = 30, 180


def prepare(day: dict) -> dict:
    n = len(day["o"])
    prev = [-1] * n
    for i, j in enumerate(day["nx"]):
        if j >= 0:
            prev[j] = i
    order = sorted(range(n), key=lambda i: day["dep"][i])
    by_ap_arr = {}
    for i in sorted(range(n), key=lambda i: day["arr"][i]):
        by_ap_arr.setdefault(day["d"][i], ([], []))
        by_ap_arr[day["d"][i]][0].append(day["arr"][i])
        by_ap_arr[day["d"][i]][1].append(i)
    return {"prev": prev, "order": order, "by_ap_arr": by_ap_arr, "n": n}


def known_state(day: dict, T: int):
    dep, arr, dd, ad, r = day["dep"], day["arr"], day["dd"], day["ad"], day["r"]
    departed = [dep[i] + dd[i] <= T for i in range(len(dep))]
    landed = [arr[i] + ad[i] <= T for i in range(len(dep))]
    return departed, landed


def local_component(day, prep, T, departed, landed, use_weights=True, combine="add", k=0.0):
    """Per-airport local (non-aircraft) delay level from departures in the last hour.
    combine="add": mean of (actual delay - carry explained by the inbound aircraft).
    combine="max": mean actual delay of departures whose aircraft was ready
    (carry == 0), i.e. delay that was purely local; falls back to the "add"
    estimate when an airport had fewer than 3 such departures.
    k: shrinkage pseudo-count - each airport's estimate is pulled toward the
    network-wide level as if k extra departures at that level had been seen,
    so one very late flight at a small airport cannot set its local level."""
    dep, dd, ad, buf = day["dep"], day["dd"], day["ad"], day["buf"]
    p, b, r = day["p"], day["b"], day["r"]
    sums, cnts, rs, rc = {}, {}, {}, {}
    for i in range(prep["n"]):
        t_act = dep[i] + dd[i]
        if not departed[i] or t_act < T - 60:
            continue
        j = prep["prev"][i]
        c = 0.0
        if j >= 0:
            aj = ad[j] if landed[j] else dd[j] + r[j]
            c = max(0.0, aj - buf[j]) * ((p[j] * b[j]) if use_weights else 1.0)
        a = day["o"][i]
        sums[a] = sums.get(a, 0.0) + dd[i] - c
        cnts[a] = cnts.get(a, 0) + 1
        if c <= 0:
            rs[a] = rs.get(a, 0.0) + dd[i]
            rc[a] = rc.get(a, 0) + 1
    if combine == "max":
        glob = sum(rs.values()) / max(1, sum(rc.values()))
        return {a: ((rs[a] + k * glob) / (rc[a] + k) if rc.get(a, 0) >= 3
                    else (sums[a] + k * glob) / (cnts[a] + k)) for a in sums}, glob
    glob = sum(sums.values()) / max(1, sum(cnts.values()))
    return {a: (sums[a] + k * glob) / (cnts[a] + k) for a in sums}, glob


def forecast(day, prep, T, horizon_end, model="ours", alpha=0.0, seed=0, combine="add", local_k=0.0):
    """combine: "add" | "max" | "none" (no local term; model "cascade" == ours with "none")."""
    if model == "cascade":
        model, combine = "ours", "none"
    """Predicted departure delay for every flight with T <= sched dep < horizon_end
    (plus not-yet-departed late flights). Returns dict flight -> delay."""
    departed, landed = known_state(day, T)
    full = model == "fleurquin"
    local, glob = ({}, 0.0) if combine == "none" else local_component(
        day, prep, T, departed, landed, use_weights=not full, combine=combine, k=local_k)
    dep, arr, dd, ad, buf = day["dep"], day["arr"], day["dd"], day["ad"], day["buf"]
    p, b, r, o = day["p"], day["b"], day["r"], day["o"]
    prev = prep["prev"]
    n = prep["n"]
    rng = random.Random(seed)
    # predicted arrival delay for every flight (known where possible)
    arr_pred = [0.0] * n
    pred = {}
    for i in prep["order"]:
        if departed[i]:
            rec = 0.0 if full else r[i]
            arr_pred[i] = ad[i] if landed[i] else dd[i] + rec
            if T <= dep[i] < horizon_end:   # left early: delay already known
                pred[i] = float(dd[i])
            continue
        if dep[i] >= horizon_end:
            continue
        lb = max(0.0, T - dep[i])
        j = prev[i]
        c = 0.0
        if j >= 0:
            c = max(0.0, arr_pred[j] - buf[j])
            if not full:
                c *= p[j] * b[j]
        if full and alpha > 0:
            times, idxs = prep["by_ap_arr"].get(o[i], ([], []))
            lo = bisect.bisect_left(times, dep[i] - CONN_HI)
            hi = bisect.bisect_right(times, dep[i] - CONN_LO)
            m = hi - lo
            if m:
                k = np.random.default_rng(rng.getrandbits(32)).binomial(m, alpha) if m > 30 else \
                    sum(rng.random() < alpha for _ in range(m))
                for q in (rng.sample(range(lo, hi), k) if k else ()):
                    jj = idxs[q]
                    slack = dep[i] - times[q] - CONN_LO
                    c = max(c, arr_pred[jj] - slack)
        if combine == "none":
            d = max(lb, c)
        else:
            loc = local.get(o[i], glob)
            d = max(lb, c, loc) if combine == "max" else max(lb, c + loc)
        pred[i] = d
        arr_pred[i] = d + (0.0 if full else r[i])
    return pred


def airport_state(day, T):
    """Persistence-style features at T: per airport, mean 'known' delay of
    flights scheduled in [T-60, T) and [T-180, T) (departed: actual delay;
    not departed: lower bound T - scheduled)."""
    out1, out3 = {}, {}
    dep, dd, o = day["dep"], day["dd"], day["o"]
    for i in range(len(dep)):
        if T - 180 <= dep[i] < T:
            known = dd[i] if dep[i] + dd[i] <= T else T - dep[i]
            out3.setdefault(o[i], []).append(known)
            if dep[i] >= T - 60:
                out1.setdefault(o[i], []).append(known)
    m1 = {a: float(np.mean(v)) for a, v in out1.items()}
    m3 = {a: float(np.mean(v)) for a, v in out3.items()}
    allv = [x for v in out1.values() for x in v]
    return m1, m3, (float(np.mean(allv)) if allv else 0.0)


def airport_targets(day, start, end, values=None, min_flights=3):
    """Mean departure delay per airport over flights scheduled in [start, end).
    values: dict flight -> predicted delay (default: actual delays)."""
    sums, cnts = {}, {}
    for i, t in enumerate(day["dep"]):
        if start <= t < end:
            v = day["dd"][i] if values is None else values.get(i)
            if v is None:
                continue
            a = day["o"][i]
            sums[a] = sums.get(a, 0.0) + v
            cnts[a] = cnts.get(a, 0) + 1
    return {a: sums[a] / cnts[a] for a in sums if cnts[a] >= min_flights}, cnts
