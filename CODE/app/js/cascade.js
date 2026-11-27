// Time-aware delay cascade: browser port of CODE/simulator/cascade.py.
// Same algorithm, step for step (see that file for the full explanation):
//   seeds   = departures from `airport` in [start, start + window) local time
//   arrival = max(0, depDelay + rec)
//   carry   = max(0, arrival - max(0, buffer))
//   next    = (random < p) ? beta * carry : 0     (mean-field: p * beta * carry)
// Works in the browser and in Node (used by the parity/speed tests).

export const LATE = 15;
const MIN_PASS = 1;

// Small seeded PRNG so a scenario gives the same answer every time.
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function shockedFlights(day, airport, startLocal, window = 60) {
  const ai = day.airports.indexOf(airport);
  const out = [];
  for (let i = 0; i < day.o.length; i++) {
    if (day.o[i] === ai && day.depl[i] >= startLocal && day.depl[i] < startLocal + window) out.push(i);
  }
  return out;
}

export function simulate(day, airport, delay, startLocal, { window = 60, runs = 200, seed = 0, meanField = false } = {}) {
  const seeds = shockedFlights(day, airport, startLocal, window);
  const K = meanField ? 1 : runs;
  const rand = mulberry32(seed + 1);
  const seedSet = new Set(seeds);
  const depDelay = new Map(); // flight -> Float64Array(K)
  for (const f0 of seeds) {
    if (depDelay.has(f0)) continue;
    let f = f0;
    let x = new Float64Array(K).fill(delay);
    for (;;) {
      if (seedSet.has(f)) for (let k = 0; k < K; k++) x[k] = Math.max(x[k], delay);
      const prev = depDelay.get(f);
      if (prev) for (let k = 0; k < K; k++) x[k] = Math.max(x[k], prev[k]);
      depDelay.set(f, x);
      const nxt = day.nx[f];
      if (nxt < 0) break;
      const r = day.r[f], buf = Math.max(0, day.buf[f]), p = day.p[f], b = day.b[f];
      const y = new Float64Array(K);
      let mx = 0;
      for (let k = 0; k < K; k++) {
        const carry = Math.max(0, Math.max(0, x[k] + r) - buf);
        y[k] = meanField ? p * b * carry : (rand() < p ? b * carry : 0);
        if (y[k] > mx) mx = y[k];
      }
      if (mx < MIN_PASS) break;
      x = y;
      f = nxt;
    }
  }
  return summarize(day, depDelay, seedSet, K);
}

function summarize(day, depDelay, seedSet, K) {
  const flights = [...depDelay.keys()].sort((a, b) => a - b);
  const nAp = day.airports.length;
  const lateAny = new Map(); // airport index -> Uint8Array(K)
  const ap = new Map();
  const rows = [];
  let downstream = 0;
  for (const f of flights) {
    const x = depDelay.get(f);
    let sx = 0, sa = 0, nl = 0;
    const dest = day.d[f];
    let la = lateAny.get(dest);
    for (let k = 0; k < K; k++) {
      const arr = Math.max(0, x[k] + day.r[f]);
      sx += x[k]; sa += arr;
      if (arr >= LATE) { nl++; if (!la) { la = new Uint8Array(K); lateAny.set(dest, la); } la[k] = 1; }
    }
    const mx = sx / K, ma = sa / K;
    const isSeed = seedSet.has(f);
    if (!isSeed) downstream += mx;
    rows.push({ flight: f, depDelay: mx, arrDelay: ma, pLate: nl / K, seed: isSeed });
    if (ma >= LATE) {
      let s = ap.get(dest);
      if (!s) { s = { firstLate: 1e9, minutes: 0, flights: 0, worst: null, worstDelay: -1 }; ap.set(dest, s); }
      s.firstLate = Math.min(s.firstLate, day.arr[f] + ma);
      s.minutes += ma; s.flights += 1;
      if (ma > s.worstDelay) { s.worst = f; s.worstDelay = ma; }
    }
  }
  const airports = {}, pLate = {};
  for (const [i, la] of lateAny) {
    let n = 0; for (let k = 0; k < K; k++) n += la[k];
    pLate[day.airports[i]] = n / K;
  }
  for (const [i, s] of ap) { s.pLate = pLate[day.airports[i]]; airports[day.airports[i]] = s; }
  void nAp;
  return { flights: rows, airports, pLate, downstreamMinutes: downstream, nSeeds: seedSet.size };
}

// Chain of flights (seed first) that carried the delay to `airport`.
export function trace(day, result, airport) {
  const s = result.airports[airport];
  if (!s) return [];
  const byF = new Map(result.flights.map((r) => [r.flight, r]));
  const prev = new Map();
  for (const f of byF.keys()) if (day.nx[f] >= 0) prev.set(day.nx[f], f);
  const chain = [];
  let f = s.worst;
  while (f !== null && f !== undefined) {
    const r = byF.get(f);
    chain.push({
      carrier: day.carriers[day.c[f]], flight: day.f[f], tail: day.t[f],
      from: day.airports[day.o[f]], to: day.airports[day.d[f]], schedDepEt: day.dep[f],
      depDelay: r.depDelay, arrDelay: r.arrDelay, seed: r.seed, index: f,
    });
    if (r.seed) break;
    const p = prev.get(f);
    f = p !== undefined && byF.has(p) ? p : null;
  }
  return chain.reverse();
}
