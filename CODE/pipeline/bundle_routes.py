"""Force-directed edge bundling of the route map, precomputed for the app.

Usage (from the repo root, after build_graph.py):
    python CODE/pipeline/bundle_routes.py

Method: Holten & van Wijk (2009), "Force-Directed Edge Bundling for Graph
Visualization". Each route is split into points; points of compatible routes
(similar angle, length and position) attract each other while a spring keeps
each route smooth, so parallel routes merge into visual "highways".

* Routes are undirected (A-B and B-A merged) and kept if they average >= 1
  flight/day over the four seasons; only lower-48 airports are bundled (the
  app draws Alaska / Hawaii / territory routes as straight lines between the
  insets).
* Bundling happens in the same Albers conic plane d3.geoAlbersUsa uses for the
  lower 48, then points go back to lon/lat so the browser projection lines up.

Writes CODE/app/data/bundles.json: [{"a","b","f": flights/day, "pts": [[lon,lat],...]}]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import APP_DATA  # noqa: E402

MIN_FLIGHTS = 1.0
K = 0.1             # spring constant
CYCLES = 6
S0, I0 = 0.04, 50   # initial step (fraction of map size), iterations
COMPAT = 0.6        # compatibility threshold

# d3.geoConicEqualArea with parallels 29.5/45.5 and rotate 96 (as geoAlbers)
PHI0, PHI1, ROT = np.radians(29.5), np.radians(45.5), 96.0
_n = (np.sin(PHI0) + np.sin(PHI1)) / 2
_c = 1 + np.sin(PHI0) * (2 * _n - np.sin(PHI0))
_r0 = np.sqrt(_c) / _n


def forward(lon, lat):
    lam, phi = np.radians(np.asarray(lon) + ROT), np.radians(np.asarray(lat))
    r = np.sqrt(_c - 2 * _n * np.sin(phi)) / _n
    return np.stack([r * np.sin(lam * _n), _r0 - r * np.cos(lam * _n)], -1)


def inverse(xy):
    x, y = xy[..., 0], xy[..., 1]
    r0y = _r0 - y
    lam = np.arctan2(x, np.abs(r0y)) * np.sign(r0y)
    phi = np.arcsin(np.clip((_c - (x * x + r0y * r0y) * _n * _n) / (2 * _n), -1, 1))
    return np.stack([np.degrees(lam / _n) - ROT, np.degrees(phi)], -1)


def compatibility(P, Q):
    """Edge compatibility C = Ca * Cs * Cp * Cv for all pairs (Holten & van Wijk)."""
    v = Q - P
    L = np.linalg.norm(v, axis=1)
    u = v / L[:, None]
    ca = np.abs(u @ u.T)
    lavg = (L[:, None] + L[None, :]) / 2
    cs = 2 / (lavg / np.minimum(L[:, None], L[None, :]) + np.maximum(L[:, None], L[None, :]) / lavg)
    mid = (P + Q) / 2
    dm = np.linalg.norm(mid[:, None] - mid[None, :], axis=2)
    cp = lavg / (lavg + dm)

    def vis(i_side):  # visibility of edge q from edge p (vectorized over pairs)
        p0, p1 = P[:, None, :], Q[:, None, :]
        q0, q1 = (P[None, :, :], Q[None, :, :])
        d = p1 - p0
        dd = (d ** 2).sum(-1, keepdims=True)
        t0 = ((q0 - p0) * d).sum(-1, keepdims=True) / dd
        t1 = ((q1 - p0) * d).sum(-1, keepdims=True) / dd
        i0, i1 = p0 + t0 * d, p0 + t1 * d
        im = (i0 + i1) / 2
        pm = (p0 + p1) / 2
        den = np.linalg.norm(i0 - i1, axis=-1)
        return np.clip(1 - 2 * np.linalg.norm(pm - im, axis=-1) / np.maximum(den, 1e-9), 0, 1)

    cv = np.minimum(vis(0), vis(1).T)
    C = ca * cs * cp * cv
    np.fill_diagonal(C, 0)
    return C


def bundle(P, Q):
    E = len(P)
    C = compatibility(P, Q)
    ei, ej = np.nonzero(C >= COMPAT)
    print(f"  {E} routes, {len(ei):,} compatible pairs")
    L = np.linalg.norm(Q - P, axis=1)
    span = max(np.ptp(np.r_[P, Q][:, 0]), np.ptp(np.r_[P, Q][:, 1]))
    pts = np.stack([P, Q], 1)            # [E, 2, 2] incl. endpoints
    S, I, n_int = S0 * span, I0, 1
    for cycle in range(CYCLES):
        # subdivide: insert midpoints (internal points 1 -> 3 -> 7 ...)
        if cycle == 0:
            pts = np.stack([P, (P + Q) / 2, Q], 1)
        else:
            mid = (pts[:, :-1] + pts[:, 1:]) / 2
            new = np.empty((E, pts.shape[1] * 2 - 1, 2))
            new[:, 0::2], new[:, 1::2] = pts, mid
            pts = new
        n_int = pts.shape[1] - 2
        kp = K / (L * (n_int + 1))
        for _ in range(int(I)):
            inner = pts[:, 1:-1]
            fs = kp[:, None, None] * (pts[:, :-2] + pts[:, 2:] - 2 * inner)
            diff = inner[ej] - inner[ei]                    # [pairs, n, 2]
            dist = np.linalg.norm(diff, axis=-1, keepdims=True)
            fe_pair = np.where(dist > 1e-9, diff / np.maximum(dist, 1e-9) ** 2, 0.0)
            fe = np.zeros_like(inner)
            np.add.at(fe, ei, fe_pair)
            f = fs + fe * 1e-3 * span
            # cap the move per step to S
            norm = np.linalg.norm(f, axis=-1, keepdims=True)
            pts[:, 1:-1] = inner + f * np.minimum(1, S / np.maximum(norm, 1e-12))
        S, I = S / 2, I * 2 / 3
    return pts


def smooth(pts, passes=2):
    for _ in range(passes):
        pts = pts.copy()
        pts[:, 1:-1] = (pts[:, :-2] + 2 * pts[:, 1:-1] + pts[:, 2:]) / 4
    return pts


def main() -> None:
    t0 = time.time()
    airports = {a["code"]: a for a in json.loads((APP_DATA / "airports.json").read_text())}
    routes = json.loads((APP_DATA / "routes.json").read_text())
    und = {}
    for r in routes:
        f = np.mean([v[0] for v in r["s"].values()]) * len(r["s"]) / 4  # mean over 4 seasons
        key = tuple(sorted((r["a"], r["b"])))
        und[key] = und.get(key, 0.0) + f

    def lower48(c):
        a = airports[c]
        return 24 <= a["lat"] <= 50 and -125 <= a["lon"] <= -66

    keep = [(k, f) for k, f in und.items() if f >= MIN_FLIGHTS]
    bund = [(k, f) for k, f in keep if lower48(k[0]) and lower48(k[1])]
    straight = [(k, f) for k, f in keep if not (lower48(k[0]) and lower48(k[1]))]
    P = forward([airports[a]["lon"] for (a, _), _ in bund], [airports[a]["lat"] for (a, _), _ in bund])
    Q = forward([airports[b]["lon"] for (_, b), _ in bund], [airports[b]["lat"] for (_, b), _ in bund])
    pts = smooth(bundle(P, Q))
    ll = inverse(pts)
    out = [{"a": a, "b": b, "f": round(f, 2), "pts": np.round(ll[i], 3).tolist()}
           for i, ((a, b), f) in enumerate(bund)]
    out += [{"a": a, "b": b, "f": round(f, 2), "pts": None} for (a, b), f in straight]
    (APP_DATA / "bundles.json").write_text(json.dumps(out, separators=(",", ":")))
    print(f"bundled {len(bund)} routes, {len(straight)} drawn straight, "
          f"{(APP_DATA / 'bundles.json').stat().st_size / 1e6:.1f} MB, {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
