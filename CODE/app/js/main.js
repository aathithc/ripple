// Ripple app: what-if simulator, replay vs. prediction, explainable trace.
// All data is precomputed by the Python pipeline into ../data/*.json;
// the cascade itself runs live in the browser (cascade.js).
import { simulate, trace, LATE } from './cascade.js';

const d3 = window.d3;
const topojson = window.topojson;
const W = 975, H = 610;
const projection = d3.geoAlbersUsa().scale(1300).translate([487.5, 305]);
const DELAY_COLORS = ['#fde9dc', '#fbc6a3', '#f79a66', '#f47230', '#d4561a', '#a63f0f', '#6e2708'];
const delayColor = d3.scaleQuantize().domain([0, 210]).range(DELAY_COLORS);
const SEASON_NAMES = { winter: 'Winter', spring: 'Spring', summer: 'Summer', fall: 'Fall' };

const state = {
  mode: 'whatif', season: 'summer', airport: 'ATL', delay: 90, start: 8, window: 60,
  day: null, result: null, clock: 0, playing: false, traceAirport: null,
  replay: { date: null, payload: null, day: null, hour: 11, airport: null },
};
const $ = (id) => document.getElementById(id);
const cache = new Map();
async function getJSON(url) {
  if (!cache.has(url)) cache.set(url, fetch(url).then((r) => { if (!r.ok) throw new Error(url); return r.json(); }));
  return cache.get(url);
}

// ---------- formatting ----------
function fmtTime(m) {
  const t = Math.floor(m);
  const day = Math.floor(t / 1440);
  const r = ((t % 1440) + 1440) % 1440;
  const s = `${String(Math.floor(r / 60)).padStart(2, '0')}:${String(r % 60).padStart(2, '0')}`;
  return day > 0 ? `${s} (+1 day)` : day < 0 ? `${s} (−1 day)` : s;
}
const fmtMin = (x) => `${Math.round(x)} min`;
const fmtInt = d3.format(',');

// ---------- static data ----------
let airports, apByCode, bundles, bundleByKey, rank, dayIndex, states;
const insetPos = new Map();

function pos(code) {
  if (insetPos.has(code)) return insetPos.get(code);
  const a = apByCode.get(code);
  const p = a && projection([a.lon, a.lat]);
  return p || null;
}

async function loadStatic() {
  [airports, bundles, rank, dayIndex, states] = await Promise.all([
    getJSON('data/airports.json'), getJSON('data/bundles.json'), getJSON('data/rank.json'),
    getJSON('data/days/index.json'), getJSON('lib/states-albers-10m.json'),
  ]);
  apByCode = new Map(airports.map((a) => [a.code, a]));
  // Airports outside the Albers USA projection (Puerto Rico, Virgin Islands,
  // Guam, Saipan) go in a labelled box at the bottom right.
  const off = airports.filter((a) => !projection([a.lon, a.lat])).sort((a, b) => a.lon - b.lon);
  // two columns in the Atlantic, east of the Carolinas
  off.forEach((a, i) => insetPos.set(a.code, [918 + (i % 2) * 32, 398 + Math.floor(i / 2) * 26]));
  bundleByKey = new Map();
  for (const b of bundles) {
    let pts;
    if (b.pts) pts = b.pts.map((p) => projection(p)).filter(Boolean);
    if (!pts || pts.length < 2) pts = [pos(b.a), pos(b.b)].filter(Boolean);
    bundleByKey.set(`${b.a}|${b.b}`, { ...b, xy: pts });
  }
}

// Greedy label placement: skip a label whose box would overlap one already placed.
function placeLabels(codes, radius) {
  const boxes = [];
  return codes.filter((c) => {
    const [x, y] = pos(c);
    const b = [x + radius(c) + 2, y - 8, x + radius(c) + 28, y + 5];
    if (boxes.some((o) => b[0] < o[2] && b[2] > o[0] && b[1] < o[3] && b[3] > o[1])) return false;
    boxes.push(b);
    return true;
  });
}

const lineGen = d3.line().curve(d3.curveBasis);
function routePath(o, d) {
  const key = o < d ? `${o}|${d}` : `${d}|${o}`;
  const b = bundleByKey.get(key);
  let xy = b ? b.xy : [pos(o), pos(d)];
  if (!xy[0] || !xy[xy.length - 1]) return null;
  if (b && o > d) xy = [...xy].reverse();
  return lineGen(xy);
}

// ---------- map scaffolding ----------
function makeMap(container) {
  const svg = d3.select(container).append('svg').attr('viewBox', `0 0 ${W} ${H}`)
    .attr('preserveAspectRatio', 'xMidYMid meet').attr('role', 'img');
  svg.append('path').datum(topojson.mesh(states, states.objects.nation))
    .attr('d', d3.geoPath()).attr('fill', '#f2f3f5').attr('stroke', '#d5d8dd');
  svg.append('path').datum(topojson.mesh(states, states.objects.states, (a, b) => a !== b))
    .attr('d', d3.geoPath()).attr('fill', 'none').attr('stroke', '#ffffff').attr('stroke-width', 1);
  if (insetPos.size) {
    const xs = [...insetPos.values()];
    const x0 = d3.min(xs, (p) => p[0]) - 16, y0 = d3.min(xs, (p) => p[1]) - 30;
    const y1 = d3.max(xs, (p) => p[1]) + 14;
    svg.append('rect').attr('x', x0).attr('y', y0).attr('width', W - x0 - 4).attr('height', y1 - y0)
      .attr('fill', '#ffffff').attr('stroke', '#d5d8dd').attr('rx', 6);
    svg.append('text').attr('class', 'inset-label').attr('x', x0 + 5).attr('y', y0 + 12).text('PR · VI');
    svg.append('text').attr('class', 'inset-label').attr('x', x0 + 5).attr('y', y0 + 24).text('GU · MP');
  }
  return {
    svg,
    routes: svg.append('g').attr('fill', 'none'),
    flights: svg.append('g').attr('fill', 'none'),
    chain: svg.append('g').attr('fill', 'none'),
    dots: svg.append('g'),
    airports: svg.append('g'),
    labels: svg.append('g'),
  };
}

const tooltip = $('tooltip');
function showTip(ev, html) {
  tooltip.innerHTML = html;
  tooltip.hidden = false;
  const r = tooltip.getBoundingClientRect();
  let x = ev.clientX + 14, y = ev.clientY + 14;
  if (x + r.width > window.innerWidth - 8) x = ev.clientX - r.width - 14;
  if (y + r.height > window.innerHeight - 8) y = ev.clientY - r.height - 14;
  tooltip.style.left = `${x}px`; tooltip.style.top = `${y}px`;
}
const hideTip = () => { tooltip.hidden = true; };

function legend(items) {
  const el = d3.select('#legend').html('');
  const ramp = el.append('span').attr('class', 'item');
  ramp.append('span').text('Delay:');
  const svg = ramp.append('svg').attr('width', 226).attr('height', 26);
  const x = d3.scaleLinear().domain([0, 210]).range([4, 186]);
  svg.selectAll('rect').data(DELAY_COLORS).join('rect')
    .attr('x', (d, i) => x(i * 30)).attr('y', 2).attr('width', x(30) - x(0) - 1).attr('height', 9)
    .attr('rx', 2).attr('fill', (d) => d);
  svg.selectAll('text').data([0, 60, 120, 180]).join('text')
    .attr('x', (d) => x(d)).attr('y', 24).attr('font-size', 10).attr('fill', '#666')
    .text((d) => (d === 180 ? '180+ min' : d));
  for (const it of items) {
    const s = el.append('span').attr('class', 'item');
    s.append('span').attr('class', 'swatch').style('background', it.fill).style('border-color', it.stroke || '#666')
      .style('border-width', it.sw || '1px').style('border-style', 'solid');
    s.append('span').text(it.label);
  }
}

// =====================================================================
// What-if simulator
// =====================================================================
let wm; // what-if map layers
let depCount = new Map();

async function loadWhatifDay() {
  const e = dayIndex.whatif.find((d) => d.season === state.season);
  state.day = await getJSON(`data/days/${e.date}.json`);
  depCount = d3.rollup(state.day.o, (v) => v.length, (i) => state.day.airports[i]);
  const sel = $('airport');
  const codes = [...depCount.keys()].filter((c) => apByCode.has(c)).sort((a, b) => depCount.get(b) - depCount.get(a));
  sel.innerHTML = codes.map((c) => `<option value="${c}">${c} — ${apByCode.get(c).city} (${depCount.get(c)} departures)</option>`).join('');
  if (!depCount.has(state.airport)) state.airport = codes[0];
  sel.value = state.airport;
  drawWhatifBase();
}

function drawWhatifBase() {
  const maxF = d3.max(bundles, (b) => b.f);
  const w = d3.scaleSqrt().domain([1, maxF]).range([0.25, 2.2]);
  wm.routes.selectAll('path').data(bundles.filter((b) => routePath(b.a, b.b)), (b) => b.a + b.b).join('path')
    .attr('d', (b) => routePath(b.a, b.b)).attr('stroke', '#9aa7b8').attr('stroke-opacity', 0.28)
    .attr('stroke-width', (b) => w(b.f));
  const r = d3.scaleSqrt().domain([0, d3.max(depCount.values())]).range([1.6, 9]);
  const data = [...depCount.keys()].filter((c) => pos(c)).sort((a, b) => depCount.get(b) - depCount.get(a));
  wm.airports.selectAll('circle').data(data, (c) => c).join('circle')
    .attr('class', 'airport').attr('cx', (c) => pos(c)[0]).attr('cy', (c) => pos(c)[1])
    .attr('r', (c) => r(depCount.get(c)))
    .on('click', (ev, c) => {
      if (state.result && state.result.airports[c] && c !== state.airport) { setTrace(c); return; }
      state.airport = c; $('airport').value = c; runWhatif();
    })
    .on('mousemove', (ev, c) => showTip(ev, airportTip(c)))
    .on('mouseleave', hideTip);
  const top = placeLabels(data.slice(0, 30), (c) => r(depCount.get(c)));
  wm.labels.selectAll('text').data(top, (c) => c).join('text').attr('class', 'ap-label')
    .attr('x', (c) => pos(c)[0] + r(depCount.get(c)) + 2).attr('y', (c) => pos(c)[1] + 3).text((c) => c);
}

function airportTip(c) {
  const a = apByCode.get(c);
  let html = `<b>${c}</b> ${a ? a.name : ''}<br>${depCount.get(c) || 0} departures on this schedule`;
  const s = state.result && state.result.airports[c];
  if (c === state.airport && state.result) html += `<br><b>Shocked airport:</b> ${state.result.nSeeds} departures delayed ${state.delay} min`;
  if (s) {
    html += `<br>First late arrival: <b>${fmtTime(s.firstLate)} ET</b><br>${s.flights} late arrivals, avg ${fmtMin(s.minutes / s.flights)}`;
    html += `<br>P(late) over 200 runs: ${Math.round(100 * s.pLate)}%<br><i>Click to trace the chain</i>`;
  } else if (state.result && state.result.pLate[c]) {
    html += `<br>Late in ${Math.round(100 * state.result.pLate[c])}% of runs (below 15 min on average)`;
  }
  return html;
}

function runWhatif() {
  const day = state.day;
  const off = day.offset[day.airports.indexOf(state.airport)] || 0;
  const t0 = performance.now();
  const res = simulate(day, state.airport, state.delay, state.start * 60, { window: state.window, runs: 200, seed: 1 });
  res.ms = performance.now() - t0;
  state.result = res;
  state.traceAirport = null;
  // flights to draw (delay >= 1 min), with real departure / arrival times (ET)
  res.drawn = res.flights.filter((f) => f.depDelay >= 1).map((f) => ({
    ...f, o: day.airports[day.o[f.flight]], d: day.airports[day.d[f.flight]],
    tDep: day.dep[f.flight] + f.depDelay, tArr: day.arr[f.flight] + f.arrDelay,
  })).filter((f) => routePath(f.o, f.d));
  const startEt = state.start * 60 - off;
  const end = Math.max(startEt + state.window + 60, d3.max(res.drawn, (f) => f.tArr) || 0) + 30;
  const clock = $('clock');
  clock.min = startEt; clock.max = Math.ceil(end); clock.value = startEt;
  state.clock = startEt;
  drawWhatifResult();
  renderWhatifPanel();
  play(true);
}

function drawWhatifResult() {
  const res = state.result;
  wm.flights.selectAll('path').data(res.drawn, (f) => f.flight).join('path')
    .attr('d', (f) => routePath(f.o, f.d)).attr('stroke', (f) => delayColor(f.depDelay))
    .attr('stroke-width', (f) => (f.seed ? 1.2 : 1.8)).attr('stroke-linecap', 'round');
  wm.dots.selectAll('circle').data(res.drawn, (f) => f.flight).join('circle')
    .attr('r', 2.6).attr('fill', (f) => delayColor(f.depDelay)).attr('stroke', '#fff').attr('stroke-width', 0.8);
  wm.chain.selectAll('*').remove();
  frame();
}

function frame() {
  const t = state.clock;
  $('clock-label').textContent = `${fmtTime(t)} ET`;
  if (state.mode !== 'whatif' || !state.result) return;
  const res = state.result;
  const paths = wm.flights.selectAll('path');
  paths.attr('stroke-opacity', (f) => (t >= f.tDep ? (t >= f.tArr ? 0.55 : 0.95) : 0));
  const nodes = new Map();
  paths.each(function (f) { nodes.set(f.flight, this); });
  wm.dots.selectAll('circle').each(function (f) {
    const el = d3.select(this);
    if (t < f.tDep || t > f.tArr) { el.attr('display', 'none'); return; }
    const p = nodes.get(f.flight);
    const len = p.getTotalLength();
    const pt = p.getPointAtLength(len * Math.min(1, (t - f.tDep) / Math.max(1, f.tArr - f.tDep)));
    el.attr('display', null).attr('cx', pt.x).attr('cy', pt.y);
  });
  wm.airports.selectAll('circle')
    .attr('fill', (c) => {
      const s = res.airports[c];
      if (s && t >= s.firstLate) return delayColor(s.minutes / s.flights);
      return '#ffffff';
    })
    .attr('stroke', (c) => (c === state.airport ? '#191919' : c === state.traceAirport ? '#257de0' : '#7d8794'))
    .attr('stroke-width', (c) => (c === state.airport || c === state.traceAirport ? 2.4 : 0.8));
}

function renderWhatifPanel() {
  const res = state.result;
  const late = Object.entries(res.airports).filter(([c]) => c !== state.airport);
  $('tiles').innerHTML = [
    [res.nSeeds, `departures from ${state.airport} delayed ${state.delay} min`],
    [res.flights.filter((f) => !f.seed && f.depDelay >= 1).length, 'later flights delayed (≥ 1 min, avg.)'],
    [late.length, 'other airports with a ≥ 15 min late arrival'],
    [fmtInt(Math.round(res.downstreamMinutes)), 'downstream delay-minutes (expected)'],
  ].map(([v, l]) => `<div class="tile"><b>${v}</b><span>${l}</span></div>`).join('')
    + `<p class="hint" style="grid-column: 1 / -1">Computed in ${res.ms < 0.1 ? '< 0.1' : res.ms.toFixed(1)} ms in your browser (200 Monte Carlo runs).</p>`;
  if (!res.nSeeds) {
    $('tiles').innerHTML += '<p class="hint" style="grid-column: 1 / -1"><b>No departures from this airport in that window</b> — try another time.</p>';
  }
  const rows = late.sort((a, b) => b[1].minutes - a[1].minutes);
  const show = rows.slice(0, 15);
  $('late-list').innerHTML = '<tr><th>Airport</th><th>First late (ET)</th><th class="num">Late arr.</th><th class="num">Delay-min</th><th class="num">P(late)</th></tr>'
    + show.map(([c, s]) => `<tr class="click${c === state.traceAirport ? ' sel' : ''}" data-c="${c}"><td>${c}</td><td>${fmtTime(s.firstLate)}</td><td class="num">${s.flights}</td><td class="num">${Math.round(s.minutes)}</td><td class="num">${Math.round(100 * s.pLate)}%</td></tr>`).join('')
    + (rows.length > show.length ? `<tr><td colspan="5" class="hint">…and ${rows.length - show.length} more airports</td></tr>` : '')
    + (rows.length ? '' : '<tr><td colspan="5" class="hint">No other airport gets a ≥ 15 min late arrival.</td></tr>');
  document.querySelectorAll('#late-list tr.click').forEach((tr) => tr.addEventListener('click', () => setTrace(tr.dataset.c)));
  renderTrace();
  renderRank();
}

function setTrace(c) {
  state.traceAirport = c;
  renderWhatifPanel();
  const chain = trace(state.day, state.result, c);
  wm.chain.selectAll('path').data(chain).join('path')
    .attr('d', (l) => routePath(l.from, l.to)).attr('stroke', '#191919').attr('stroke-width', 3.2)
    .attr('stroke-opacity', 0.85).attr('stroke-dasharray', '6 3');
  frame();
}

function renderTrace() {
  const c = state.traceAirport;
  $('trace-title').textContent = c ? `How the delay reached ${c}` : 'Trace';
  if (!c) { $('trace').innerHTML = '<li class="hint">Click a late airport on the map or in the list.</li>'; return; }
  const chain = trace(state.day, state.result, c);
  $('trace').innerHTML = chain.map((l) => `<li><b>${l.carrier} ${l.flight}</b> ${l.from} → ${l.to}
    <span class="meta">· aircraft ${l.tail} · sched. dep ${fmtTime(l.schedDepEt)} ET</span><br>
    ${l.seed ? `<b>shocked:</b> leaves ${fmtMin(l.depDelay)} late` : `leaves ${fmtMin(l.depDelay)} late`}, arrives ${fmtMin(l.arrDelay)} late</li>`).join('')
    + '<li class="hint" style="list-style:none">One aircraft, leg by leg. At each turnaround the scheduled buffer absorbs part of the delay; the learned edge weights decide how much passes on.</li>';
}

function renderRank() {
  const s = rank[state.season];
  const h = state.start;
  const rows = Object.entries(s).map(([c, v]) => [c, v[h]]).filter((r) => r[1] > 0).sort((a, b) => b[1] - a[1]).slice(0, 10);
  $('rank-hint').textContent = `${SEASON_NAMES[state.season]} schedule, a 60-min delay on every departure in the hour starting ${String(h).padStart(2, '0')}:00 local. Score = expected delay-minutes it causes on later flights.`;
  $('rank-list').innerHTML = '<tr><th>#</th><th>Airport</th><th class="num">Downstream delay-min</th></tr>'
    + rows.map(([c, v], i) => `<tr class="click${c === state.airport ? ' sel' : ''}" data-c="${c}"><td>${i + 1}</td><td>${c} <span class="meta hint">${apByCode.get(c)?.city ?? ''}</span></td><td class="num">${fmtInt(Math.round(v))}</td></tr>`).join('');
  document.querySelectorAll('#rank-list tr.click').forEach((tr) => tr.addEventListener('click', () => {
    state.airport = tr.dataset.c; $('airport').value = state.airport; runWhatif();
  }));
}

// =====================================================================
// Replay vs. prediction
// =====================================================================
let ra, rp; // replay maps (actual, predicted)
let replayRadius;

async function loadReplay() {
  const date = state.replay.date;
  const [payload, day] = await Promise.all([getJSON(`data/replay/${date}.json`), getJSON(`data/days/${date}.json`)]);
  Object.assign(state.replay, { payload, day });
  const dc = d3.rollup(day.o, (v) => v.length, (i) => day.airports[i]);
  replayRadius = (c) => d3.scaleSqrt().domain([0, d3.max(dc.values())]).range([1.6, 9])(dc.get(c) || 0);
  state.replay.dep = dc;
  $('cutoff-label').textContent = `${fmtTime(payload.cutoffEt)} ET`;
  $('pred-caption').textContent = `Model prediction (knows only what happened before ${fmtTime(payload.cutoffEt)} ET)`;
  const clock = $('clock');
  clock.min = 4 * 60; clock.max = 26 * 60 + 59; clock.value = payload.cutoffEt;
  state.clock = payload.cutoffEt;
  const LABELS = { cascade_only: 'Cascade only', ours: 'Cascade + local', persistence: 'Persistence (baseline)' };
  $('replay-metrics').innerHTML = '<tr><th>Model</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">Marked late</th></tr>'
    + payload.metrics.map((m) => `<tr><td>${LABELS[m.model]}</td><td class="num">${m.precision.toFixed(2)}</td><td class="num">${m.recall.toFixed(2)}</td><td class="num">${m.pred_late} / ${m.actual_late} actual</td></tr>`).join('');
  for (const m of [ra, rp]) {
    const codes = Object.keys(payload.hourly).filter((c) => pos(c)).sort((a, b) => (dc.get(b) || 0) - (dc.get(a) || 0));
    m.airports.selectAll('circle').data(codes, (c) => c).join('circle').attr('class', 'airport')
      .attr('cx', (c) => pos(c)[0]).attr('cy', (c) => pos(c)[1]).attr('r', (c) => replayRadius(c))
      .on('click', (ev, c) => { state.replay.airport = c; replayDetail(); replayFrame(); })
      .on('mousemove', (ev, c) => showTip(ev, replayTip(c, m === rp)))
      .on('mouseleave', hideTip);
    m.labels.selectAll('text').data(placeLabels(codes.slice(0, 22), replayRadius), (c) => c).join('text').attr('class', 'ap-label')
      .attr('x', (c) => pos(c)[0] + replayRadius(c) + 2).attr('y', (c) => pos(c)[1] + 3).text((c) => c);
  }
  // start with the busiest airport that was actually late (or predicted late)
  const pick = (list) => [...list].sort((a, b) => (dc.get(b) || 0) - (dc.get(a) || 0))[0];
  state.replay.airport = pick(payload.actualLate) || pick(payload.predLate.ours) || null;
  replayDetail();
  replayFrame();
}

function hourOf(t) { return Math.floor(t / 60); }
function replayValue(c, predicted) {
  const p = state.replay.payload;
  const v = p.hourly[c] && p.hourly[c][hourOf(state.clock)];
  if (!v) return null;
  if (!predicted || hourOf(state.clock) * 60 < p.cutoffEt) return v[0];
  return v[1];
}
function replayTip(c, predicted) {
  const a = apByCode.get(c);
  const p = state.replay.payload;
  const h = hourOf(state.clock);
  const v = p.hourly[c] && p.hourly[c][h];
  let html = `<b>${c}</b> ${a ? a.name : ''}<br>${fmtTime(h * 60)}–${fmtTime(h * 60 + 60)} ET`;
  if (v) {
    html += `<br>Actual mean departure delay: <b>${fmtMin(v[0])}</b>`;
    if (h * 60 >= p.cutoffEt && v[1] !== null) html += `<br>Predicted: <b>${fmtMin(v[1])}</b>`;
  } else html += '<br>Fewer than 2 departures this hour';
  html += `<br>Rest of day: actually ${p.actualLate.includes(c) ? '<b>late</b>' : 'not late'}, predicted ${p.predLate.ours.includes(c) ? '<b>late</b>' : 'not late'}`;
  return html + '<br><i>Click for detail</i>';
}

function replayFrame() {
  if (state.mode !== 'replay' || !state.replay.payload) return;
  $('clock-label').textContent = `${fmtTime(state.clock)} ET`;
  const p = state.replay.payload;
  const before = hourOf(state.clock) * 60 < p.cutoffEt;
  for (const [m, predicted] of [[ra, false], [rp, true]]) {
    m.airports.selectAll('circle')
      .attr('fill', (c) => { const v = replayValue(c, predicted); return v === null ? '#ffffff' : v < 5 ? '#f4f5f7' : delayColor(v); })
      .attr('fill-opacity', predicted && before ? 0.55 : 1)
      .attr('stroke', (c) => (c === state.replay.airport ? '#257de0' : '#7d8794'))
      .attr('stroke-width', (c) => (c === state.replay.airport ? 2.6 : 0.8));
  }
  $('pred-caption').textContent = before
    ? `Before ${fmtTime(p.cutoffEt)} ET: observed (the model's input)`
    : `Model prediction (knows only what happened before ${fmtTime(p.cutoffEt)} ET)`;
}

function replayDetail() {
  const c = state.replay.airport;
  const p = state.replay.payload;
  if (!c) return;
  $('replay-ap-title').textContent = `${c} — ${apByCode.get(c)?.name ?? ''}`;
  const hours = Object.entries(p.hourly[c] || {}).map(([h, v]) => ({ h: +h, a: v[0], p: v[1] })).sort((a, b) => a.h - b.h);
  const w = 340, h = 160, m = { l: 34, r: 8, t: 10, b: 24 };
  const x = d3.scaleLinear().domain([4, 27]).range([m.l, w - m.r]);
  const y = d3.scaleLinear().domain([Math.min(0, d3.min(hours, (d) => Math.min(d.a, d.p ?? d.a)) ?? 0),
    Math.max(30, d3.max(hours, (d) => Math.max(d.a, d.p ?? 0)) ?? 30)]).nice().range([h - m.b, m.t]);
  const el = d3.select('#replay-chart').html('');
  const svg = el.append('svg').attr('viewBox', `0 0 ${w} ${h}`).attr('width', '100%');
  svg.append('g').attr('transform', `translate(0,${h - m.b})`).call(d3.axisBottom(x).ticks(6).tickFormat((d) => `${d % 24}:00`)).call((g) => g.selectAll('text').attr('fill', '#666'));
  svg.append('g').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(4)).call((g) => g.selectAll('text').attr('fill', '#666'));
  svg.append('line').attr('x1', x(p.cutoffEt / 60)).attr('x2', x(p.cutoffEt / 60)).attr('y1', m.t).attr('y2', h - m.b).attr('stroke', '#c2c2c2').attr('stroke-dasharray', '3 3');
  svg.append('line').attr('x1', m.l).attr('x2', w - m.r).attr('y1', y(LATE)).attr('y2', y(LATE)).attr('stroke', '#e7e7e7');
  svg.append('text').attr('x', w - m.r).attr('y', y(LATE) - 3).attr('text-anchor', 'end').attr('font-size', 9).attr('fill', '#666').text('15 min');
  const line = (key) => d3.line().defined((d) => d[key] !== null).x((d) => x(d.h + 0.5)).y((d) => y(d[key]));
  svg.append('path').datum(hours).attr('d', line('a')).attr('fill', 'none').attr('stroke', '#257de0').attr('stroke-width', 2);
  svg.append('path').datum(hours.filter((d) => d.p !== null)).attr('d', line('p')).attr('fill', 'none').attr('stroke', '#f47230').attr('stroke-width', 2).attr('stroke-dasharray', '5 3');
  el.append('p').attr('class', 'hint').html('<span style="color:#257de0">━</span> actual &nbsp; <span style="color:#f47230">┅</span> predicted (from the cutoff) — mean departure delay per hour, minutes');
  const chain = p.traces[c] || [];
  $('replay-trace').innerHTML = chain.length ? chain.map((l) => `<li><b>${l.carrier} ${l.flight}</b> ${l.from} → ${l.to}
      <span class="meta">· aircraft ${l.tail} · sched. ${fmtTime(l.schedDepEt)} ET</span><br>
      ${l.known ? `<b>known at cutoff:</b> left ${fmtMin(l.actualDep)} late`
        : l.waiting ? `<b>still waiting at the cutoff</b> → predicted ${fmtMin(l.predDep)} late · actually ${fmtMin(l.actualDep)}`
        : `predicted ${fmtMin(l.predDep)} late · actually ${fmtMin(l.actualDep)}`}</li>`).join('')
    + '<li class="hint" style="list-style:none">The aircraft chain behind the airport\'s most-delayed predicted departure, back to the last flight already observed at the cutoff.</li>'
    : '<li class="hint">No predicted departures for this airport after the cutoff.</li>';
}

// =====================================================================
// time control, tabs, wiring
// =====================================================================
let timer = null;
function play(on) {
  state.playing = on;
  $('play').textContent = on ? '⏸' : '▶';
  $('play').setAttribute('aria-label', on ? 'Pause' : 'Play');
  if (timer) { timer.stop(); timer = null; }
  if (!on) return;
  const clock = $('clock');
  const span = clock.max - clock.min;
  const speed = span / (state.mode === 'whatif' ? 14000 : 16000); // minutes per ms
  let last = null;
  timer = d3.timer((el) => {
    const dt = last === null ? 0 : el - last;
    last = el;
    state.clock = Math.min(+clock.max, state.clock + dt * speed);
    clock.value = state.clock;
    state.mode === 'whatif' ? frame() : replayFrame();
    if (state.clock >= +clock.max) play(false);
  });
}

function setMode(mode) {
  play(false);
  state.mode = mode;
  $('tab-whatif').setAttribute('aria-selected', mode === 'whatif');
  $('tab-replay').setAttribute('aria-selected', mode === 'replay');
  $('map-whatif').hidden = mode !== 'whatif';
  $('map-replay').hidden = mode !== 'replay';
  $('panel-whatif').hidden = mode !== 'whatif';
  $('panel-replay').hidden = mode !== 'replay';
  if (mode === 'whatif') {
    legend([{ fill: '#fff', stroke: '#191919', sw: '2px', label: 'shocked airport' },
            { fill: '#fff', stroke: '#257de0', sw: '2px', label: 'traced airport' }]);
    runWhatif();
  } else {
    legend([{ fill: '#f4f5f7', label: '< 5 min' }, { fill: '#fff', label: 'too few departures that hour' }]);
    loadReplay();
  }
}

async function main() {
  await loadStatic();
  wm = makeMap('#map-whatif');
  ra = makeMap('#map-actual');
  rp = makeMap('#map-pred');
  const seasons = dayIndex.whatif.map((d) => d.season);
  state.season = seasons.includes('summer') ? 'summer' : seasons[0];
  $('season').innerHTML = ['winter', 'spring', 'summer', 'fall'].filter((s) => seasons.includes(s))
    .map((s) => { const d = dayIndex.whatif.find((e) => e.season === s).date; return `<option value="${s}">${SEASON_NAMES[s]} — typical day (${d})</option>`; }).join('');
  $('season').value = state.season;
  $('replay-day').innerHTML = dayIndex.replay.map((d) => `<option value="${d.date}">${d.date} · mean delay ${d.meanDepDelay} min</option>`).join('');
  state.replay.date = dayIndex.replay[0].date;

  const syncOut = () => {
    $('delay-out').textContent = `${state.delay} min`;
    $('start-out').textContent = `${String(state.start).padStart(2, '0')}:00`;
  };
  syncOut();
  $('season').addEventListener('change', async (e) => { state.season = e.target.value; await loadWhatifDay(); runWhatif(); });
  $('airport').addEventListener('change', (e) => { state.airport = e.target.value; runWhatif(); });
  $('delay').addEventListener('input', (e) => { state.delay = +e.target.value; syncOut(); runWhatif(); });
  $('start').addEventListener('input', (e) => { state.start = +e.target.value; syncOut(); runWhatif(); });
  $('window').addEventListener('change', (e) => { state.window = +e.target.value; runWhatif(); });
  $('replay-day').addEventListener('change', (e) => { play(false); state.replay.date = e.target.value; loadReplay(); });
  $('clock').addEventListener('input', (e) => { play(false); state.clock = +e.target.value; state.mode === 'whatif' ? frame() : replayFrame(); });
  $('play').addEventListener('click', () => {
    const c = $('clock');
    if (!state.playing && +c.value >= +c.max) { state.clock = +c.min; c.value = c.min; }
    play(!state.playing);
  });
  $('tab-whatif').addEventListener('click', () => setMode('whatif'));
  $('tab-replay').addEventListener('click', () => setMode('replay'));

  await loadWhatifDay();
  // Deep links (handy for demos): #replay, #replay=2024-01-15, #airport=ORD, #trace=DEN
  const hash = new URLSearchParams(location.hash.slice(1));
  if (hash.has('airport')) { state.airport = hash.get('airport'); $('airport').value = state.airport; }
  if (hash.has('replay')) {
    if (hash.get('replay') && dayIndex.replay.some((d) => d.date === hash.get('replay'))) {
      state.replay.date = hash.get('replay'); $('replay-day').value = state.replay.date;
    }
    setMode('replay');
  } else {
    setMode('whatif');
    if (hash.has('trace')) setTrace(hash.get('trace'));
  }
}

main().catch((err) => {
  document.body.insertAdjacentHTML('afterbegin', `<p style="color:#b00;padding:12px">Failed to load data: ${err.message}. Serve this folder with <code>python -m http.server</code> from CODE/app and run the pipeline first (see README.txt).</p>`);
  console.error(err);
});
