"""Check that the browser simulator (CODE/app/js/cascade.js) matches the Python
one, and time both.

Usage (from the repo root; needs Node.js >= 18):
    python CODE/simulator/test_parity.py

Mean-field mode is deterministic, so Python and JS must agree to rounding
error on every airport. Monte Carlo mode uses different random generators,
so with 2000 runs the per-airport late probabilities should agree within a few
percentage points.
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cascade import as_arrays, simulate  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DAYS = ROOT / "CODE/app/data/days"
SCENARIOS = [("ATL", 90, 8 * 60), ("ORD", 120, 14 * 60), ("DEN", 60, 6 * 60), ("JFK", 180, 17 * 60)]

NODE = r"""
import { readFileSync } from 'fs';
import { simulate } from '%s';
const [dayPath, scen] = [process.argv[2], JSON.parse(process.argv[3])];
const day = JSON.parse(readFileSync(dayPath));
const out = [];
for (const [ap, d, t] of scen) {
  const mf = simulate(day, ap, d, t, { meanField: true });
  const mc = simulate(day, ap, d, t, { runs: 2000, seed: 7 });
  const t0 = performance.now();
  for (let i = 0; i < 10; i++) simulate(day, ap, d, t, { runs: 200, seed: i });
  const ms = (performance.now() - t0) / 10;
  out.push({ mf: Object.fromEntries(Object.entries(mf.airports).map(([k, v]) => [k, v.minutes])),
             mfDown: mf.downstreamMinutes, mc: mc.pLate, ms });
}
console.log(JSON.stringify(out));
"""


def main() -> None:
    idx = json.loads((DAYS / "index.json").read_text())
    worst_mf, worst_mc, ok = 0.0, 0.0, True
    for e in idx["whatif"]:
        path = DAYS / f"{e['date']}.json"
        day = json.loads(path.read_text())
        a = as_arrays(day)
        script = ROOT / "data" / "tmp_parity.mjs"
        script.parent.mkdir(exist_ok=True)
        script.write_text(NODE % (ROOT / "CODE/app/js/cascade.js").as_uri())
        proc = subprocess.run(["node", str(script), str(path), json.dumps(SCENARIOS)],
                              capture_output=True, text=True)
        script.unlink()
        if proc.returncode:
            sys.exit(proc.stderr)
        js = json.loads(proc.stdout)
        for (ap, d, t), j in zip(SCENARIOS, js):
            mf = simulate(day, ap, d, t, mean_field=True, arrays=a)
            mc = simulate(day, ap, d, t, runs=2000, seed=7, arrays=a)
            py_mf = {k: v["minutes"] for k, v in mf["airports"].items()}
            if set(py_mf) != set(j["mf"]):
                ok = False
                print("  airport sets differ", ap, set(py_mf) ^ set(j["mf"]))
            diff = max([abs(py_mf[k] - j["mf"].get(k, 0)) for k in py_mf] + [abs(mf["downstream_minutes"] - j["mfDown"])])
            mcd = max(abs(mc["p_late"].get(k, 0) - j["mc"].get(k, 0)) for k in set(mc["p_late"]) | set(j["mc"]))
            worst_mf, worst_mc = max(worst_mf, diff), max(worst_mc, mcd)
            print(f"{e['season']:6s} {ap} {d:3d} min @{t // 60:02d}:00  late airports={len(py_mf):3d}  "
                  f"mean-field max diff={diff:.2e} min  MC max |dP|={mcd:.3f}  JS 200 runs={j['ms']:.1f} ms")
    print(f"\nworst mean-field diff {worst_mf:.2e} min, worst MC probability diff {worst_mc:.3f}")
    if not ok or worst_mf > 1e-6 or worst_mc > 0.06:
        sys.exit("PARITY FAILED")
    print("PARITY OK")


if __name__ == "__main__":
    main()
