/* Tbilisi Smart Router: the map and the side panel.
 * The algorithms themselves live in ./core and have no DOM code, so the same files run in
 * the browser, in Node tests and as the reference for the Python and Rust versions. */
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import './styles.css';

import DATA from './data/places.json';
import STREETS from './data/streets.json';
import { I18N } from './i18n.js';
import { km2 } from './core/geo.js';
import NEURAL from './data/neural-heuristic.json';
import { buildSimplified, buildStreets, nearestNode, START_PLACE, GOAL_PLACE, TARGET_MINUTES } from './core/graph.js';
import { ALGORITHMS as ALGS, search, run, edgeCost } from './core/search.js';
import { attachNeural } from './core/neural.js';
import { coverage, coverageStats, bestNewStation } from './core/coverage.js';
import { greedyPlan, optimalPlan } from './core/dispatch.js';
import { loadWasmEngine } from './engines/wasm.js';

const P = DATA.places;
const AL = { bfs: 'BFS', dfs: 'DFS', ucs: 'UCS', greedy: 'Greedy', astar: 'A*', alt: 'ALT', bidir: 'Bi-A*', neural: 'Neural A*' };
const LETTER = { bfs: 'B', dfs: 'D', ucs: 'U', greedy: 'G', astar: 'A*', alt: 'L', bidir: 'Bi', neural: 'N' };
const MAXINC = 4;
const ICOL = ['#e4572e', '#7b4fd0', '#1d8a4a', '#c2328a']; // emergency colours

/* ---------- state ---------- */
let mode = 'route'; // 'route' or 'emerg'
let rush = false; // rush hour on
let blk = false; // clicking the map blocks roads
let end = 'a'; // which end a map click moves
let focus = null; // algorithm shown alone, or null
let show = 'best'; // 'best' (A* route only), 'run' (race in progress), 'all' (race finished)
let step = Infinity; // race progress: nodes expanded so far
let timer = null;
let RS = {}; // route results per algorithm
let plan = 'opt'; // emergency plan shown: 'opt' or 'greedy'
let EM = null; // emergency results
let full = false; // tried to add a fifth emergency
let amb = null; // ambulance animation
let demoRun = 0;
let capKey = null;
let AW = 1; // A* weight: 0 acts like UCS, 1 is A*, larger leans towards Greedy
let cov = false; // coverage map on
let covT = null; // minutes from the nearest station to every junction
let sug = null; // best new station found: {node, before, after, key}
let optRun = null; // station search in progress: {done, total, best}
let engine = 'js';
const ENGINES = { js: search };
let lastMs = null;

const $ = (id) => document.getElementById(id);
let lang = 'ka';
try {
  if (localStorage.getItem('lang') == 'en') lang = 'en';
} catch (_) {}
const T = (k) => I18N[lang][k];
const fmt = (s, v = {}) => s.replace(/\{(\w+)\}/g, (_, k) => v[k]);
const algName = (a) => (a == 'astar' && AW != 1 ? `A* ×${AW}` : AL[a]);
const still = () => matchMedia('(prefers-reduced-motion:reduce)').matches;

/* ---------- graphs ---------- */
const SG = attachNeural(buildSimplified(DATA), NEURAL);
const SGR = attachNeural(buildStreets(STREETS, DATA), NEURAL);
let G = SGR;

const opts = () => ({ rush, weight: AW });
const runAlg = (a, from, to) => run(G, a, from, to, opts(), ENGINES[engine]);
const cost = (e) => edgeCost(e, rush);
const isJam = (e) => rush && e.jam;

// Georgian national romanisation, for streets without an English name
const ROM = 'a b g d e v z t i k’ l m n o p’ zh r s t’ u p k gh q’ sh ch ts dz ts’ ch’ kh j h'.split(' ');
const romanise = (x) =>
  x.replace(/[ა-ჰ]+/g, (w) => {
    const r = [...w].map((c) => ROM[c.charCodeAt(0) - 0x10d0]).join('');
    return r[0].toUpperCase() + r.slice(1);
  });
const placeName = (i) => (lang == 'en' ? P[i].en : P[i].ka);
// street names at each junction, built once per graph
function streetsAt(g, n) {
  if (!g.nn) {
    g.nn = new Map();
    for (const e of g.edges)
      if (e.name)
        for (const v of [e.a, e.b]) {
          const l = g.nn.get(v);
          l ? l.push(e.name) : g.nn.set(v, [e.name]);
        }
  }
  return g.nn.get(n) || [];
}
// display name of a node: a named place, else a street through it
function nm(n) {
  if (G.pidx.has(n)) return placeName(G.pidx.get(n));
  for (const id of streetsAt(G, n)) {
    const [ka, en] = STREETS.names[id];
    const x = lang == 'en' ? en || romanise(ka) : ka || en;
    if (x) return x;
  }
  return T('point');
}

/* ---------- emergencies ---------- */
function emerg() {
  EM = null;
  const incs = G.incs;
  if (!incs.length) return;
  const M = incs.map((i) => {
    const row = {};
    for (const st of G.st) row[st] = runAlg('astar', st, i);
    return row;
  });
  EM = { M, greedy: greedyPlan(M, G.st), opt: optimalPlan(M, G.st) };
  if (incs.length == 1) {
    const inc = incs[0];
    const list = G.st
      .map((st) => ({ st, r: M[0][st] }))
      .filter((x) => x.r.ok)
      .sort((a, b) => a.r.min - b.r.min);
    const d = (n) => km2(G.pos[n], G.pos[inc]);
    EM.single = list.length ? { L: list, best: list[0], near: G.st.slice().sort((a, b) => d(a) - d(b))[0] } : null;
  }
}

/* ---------- map ---------- */
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const lm = L.map('map', { zoomSnap: 0.25, preferCanvas: true, zoomAnimation: false });
const fit = () =>
  lm.fitBounds(
    P.map((p) => [p.lat, p.lon]),
    { padding: lm.getSize().x < 500 ? [16, 16] : [55, 35] },
  );
fit();
lm.attributionControl
  .setPrefix(false)
  .addAttribution('&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap</a> contributors');
// OpenStreetMap only serves background tiles to pages opened from a web server
if (location.protocol != 'file:')
  L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
    maxZoom: 19,
    opacity: 0.65,
    referrerPolicy: 'strict-origin-when-cross-origin',
  }).addTo(lm);
const base = {};
for (const c of ['rd', 'jam', 'blk']) base[c] = L.polyline([], { interactive: false }).addTo(lm);
const marks = L.layerGroup().addTo(lm);
const heads = L.layerGroup().addTo(lm);

// Two canvases above the streets: search trails, then routes. Drawn in screen pixels so
// that algorithms sharing a road can run side by side.
const pane = lm.createPane('search');
pane.style.zIndex = 450;
pane.style.pointerEvents = 'none';
const trailCv = L.DomUtil.create('canvas', '', pane);
const routeCv = L.DomUtil.create('canvas', '', pane);
let drawn = {};
function sizeCanvas(cv) {
  const s = lm.getSize();
  const d = window.devicePixelRatio || 1;
  cv.width = s.x * d;
  cv.height = s.y * d;
  cv.style.width = s.x + 'px';
  cv.style.height = s.y + 'px';
  cv.style.position = 'absolute';
  L.DomUtil.setPosition(cv, lm.containerPointToLayerPoint([0, 0]));
  cv.getContext('2d').setTransform(d, 0, 0, d, 0, 0);
}
// screen points of a run of roads, dropping points closer than 3 px so offsets stay smooth
function screen(list) {
  const p = [];
  for (const [e, from] of list) {
    const geom = e.a == from ? e.geom : e.geom.slice().reverse();
    geom.forEach((q, i) => {
      const c = lm.latLngToContainerPoint(q);
      const l = p[p.length - 1];
      if (!l || Math.hypot(c.x - l.x, c.y - l.y) >= 3) p.push(c);
      else if (i == geom.length - 1 && p.length > 1) p[p.length - 1] = c;
    });
  }
  return p;
}
// a polyline shifted sideways by `off` pixels
function trace(ctx, p, off) {
  for (let i = 0; i < p.length; i++) {
    const a = p[Math.max(0, i - 1)];
    const b = p[Math.min(p.length - 1, i + 1)];
    const len = Math.hypot(b.x - a.x, b.y - a.y) || 1;
    const x = p[i].x - ((b.y - a.y) / len) * off;
    const y = p[i].y + ((b.x - a.x) / len) * off;
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  }
}
// list of [road, node it is entered from]; a route is drawn as one continuous line
function paint(cv, list, color, width, off = 0, alpha = 1, joined = false) {
  const ctx = cv.getContext('2d');
  ctx.beginPath();
  if (joined) trace(ctx, screen(list), off);
  else for (const r of list) trace(ctx, screen([r]), off);
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.globalAlpha = alpha;
  ctx.lineCap = ctx.lineJoin = 'round';
  ctx.stroke();
  ctx.globalAlpha = 1;
}
// the roads by which expanded nodes number `from` .. `to`-1 were reached
function trailSlice(r, from, to) {
  const o = [];
  for (let i = from; i < to; i++) {
    const v = r.order[i];
    const u = r.prevNode[v];
    if (u >= 0) o.push([G.edges[r.prevEdge[v]], u]);
  }
  return o;
}
const visible = () => (focus ? [focus] : ALGS);
const lane = (a, gap) => (focus ? 0 : (ALGS.indexOf(a) - (ALGS.length - 1) / 2) * gap);
const done = (a) => show != 'run' || step >= RS[a].order.length;
function drawTrails() {
  if (mode != 'route' || (show == 'best' && !focus)) return;
  const gap = G.real ? 1.7 : 4;
  for (const a of visible()) {
    const r = RS[a];
    const k = Math.min(step, r.order.length);
    const from = drawn[a] || 0;
    if (k <= from) continue;
    paint(
      trailCv,
      trailSlice(r, from, k),
      css('--s-' + a),
      focus ? (G.real ? 2.6 : 5) : G.real ? 1.6 : 3.5,
      lane(a, gap),
      show == 'all' && !focus ? 0.25 : 0.85,
    );
    drawn[a] = k;
  }
}
function drawRoutes() {
  sizeCanvas(routeCv);
  if (mode == 'emerg') {
    if (!EM) return;
    if (G.incs.length == 1) {
      if (EM.single) paint(routeCv, EM.single.best.r.way, ICOL[0], 6, 0, 1, true);
      return;
    }
    const pick = EM[plan].pick;
    pick.forEach((st, k) => {
      if (st != null) paint(routeCv, EM.M[k][st].way, ICOL[k], 4.5, (k - (pick.length - 1) / 2) * 3.5, 1, true);
    });
    return;
  }
  if (show == 'best' && !focus) {
    if (RS.astar.ok) paint(routeCv, RS.astar.way, css('--accent'), 6, 0, 1, true);
    return;
  }
  for (const a of visible()) if (done(a) && RS[a].ok) paint(routeCv, RS[a].way, css('--s-' + a), focus ? 6 : 3.4, lane(a, 3.4), 1, true);
}
function drawSearch() {
  sizeCanvas(trailCv);
  drawn = {};
  drawTrails();
  drawRoutes();
  drawHeads();
}
// a lettered marker at the node each algorithm is expanding during a race
const headM = {};
function drawHeads() {
  for (const a of ALGS) {
    const r = RS[a];
    const on = mode == 'route' && show == 'run' && visible().includes(a) && !done(a) && step;
    if (!on) {
      if (headM[a]) {
        heads.removeLayer(headM[a]);
        delete headM[a];
      }
      continue;
    }
    const ll = G.pos[r.order[step - 1]];
    if (headM[a]) headM[a].setLatLng(ll);
    else
      headM[a] = L.marker(ll, {
        icon: L.divIcon({ className: 'head', html: `<span style="background:var(--s-${a})">${LETTER[a]}</span>`, iconSize: [22, 22] }),
        interactive: false,
        zIndexOffset: 2000,
      }).addTo(heads);
  }
}
// coverage colours: 0-4, 4-8, 8-12, 12-16 and 16+ minutes from the nearest ambulance
const COV_BINS = [4, 8, 12, 16];
const covL = COV_BINS.concat([Infinity]).map(() => L.polyline([], { interactive: false }).addTo(lm));
const covBin = (m) => {
  let i = 0;
  while (i < COV_BINS.length && m > COV_BINS[i]) i++;
  return i;
};
const showCov = () => mode == 'emerg' && cov && covT;
function drawStreets() {
  const E = G.edges;
  const g = (list) => list.map((e) => e.geom);
  const covOn = showCov();
  base.rd.setStyle({ color: css('--street'), weight: G.real ? 1.6 : 3, opacity: 1 }).setLatLngs(covOn ? [] : g(E.filter((e) => !isJam(e))));
  base.jam.setStyle({ color: css('--jam'), weight: G.real ? 2.4 : 4, opacity: 1 }).setLatLngs(covOn ? [] : g(E.filter(isJam)));
  covL.forEach((pl, i) =>
    pl
      .setStyle({ color: css('--cov' + (i + 1)), weight: G.real ? 2.4 : 5, opacity: 1 })
      .setLatLngs(covOn ? g(E.filter((e) => covBin(Math.max(covT[e.a], covT[e.b])) == i)) : []),
  );
  base.blk
    .setStyle({ color: css('--block'), weight: 6, opacity: 1, dashArray: '5 8' })
    .setLatLngs(g(E.filter((e) => e.x)))
    .bringToFront();
}
function pin(n, cls, text, size, o = {}) {
  return L.marker(G.pos[n], {
    icon: L.divIcon({
      className: `mk n${n} ${o.key || ''}`,
      html: `<span class="${cls}" style="${o.style || ''}">${text}</span>`,
      iconSize: [size, size],
    }),
    keyboard: false,
    zIndexOffset: o.z || 0,
    draggable: !!o.drag,
  }).addTo(marks);
}
function label(m, text, always, n) {
  const boxed = always === 'box';
  const left = !boxed && !G.real && (n == 5 || n == 7); // two crowded simplified labels go left
  m.bindTooltip(text, {
    permanent: !!always,
    direction: boxed ? 'auto' : left ? 'left' : 'right',
    offset: [boxed ? 0 : left ? -6 : 6, 0],
    className: G.real || boxed ? '' : 'plain',
  });
}
const incM = [];
function drawMarkers() {
  marks.clearLayers();
  incM.length = 0;
  const em = mode == 'emerg';
  const taken = new Set(em ? G.incs : [G.s, G.t]);
  const zoomed = lm.getZoom() >= 13;
  for (const n of G.places) {
    if (taken.has(n)) continue;
    const station = em && G.st.includes(n);
    const m = station ? pin(n, 'station', '+', 22, { z: 500 }) : pin(n, 'dot', '', 12);
    label(m, nm(n), !G.real || zoomed, n);
    m.on('click', (ev) => (blk ? onMapClick(ev) : clickNode(n)));
  }
  if (em) {
    // stations that are not named places (added by the user)
    for (const n of G.st)
      if (!G.pidx.has(n) && !taken.has(n)) {
        const m = pin(n, 'station', '+', 22, { z: 500 });
        label(m, T('newSt') + ': ' + nm(n), zoomed);
      }
    const cand = sug ? sug.node : optRun && optRun.best != null ? optRun.best : null;
    if (cand != null && !G.st.includes(cand)) {
      const m = pin(cand, 'sug' + (sug ? '' : ' busy'), '★', 28, { z: 1200 });
      if (sug) label(m, T('bestSpot') + ': ' + nm(cand), 'box');
    }
  } else if (focus == 'alt')
    G.landmarks.forEach((n, k) => {
      const m = pin(n, 'lm', 'L' + (k + 1), 22, { z: 400 });
      label(m, T('landmark') + ' ' + (k + 1), false);
    });
  if (em)
    G.incs.forEach((n, k) => {
      const m = (incM[k] = pin(n, 'inc', amb && amb.arr.has(k) ? '✓' : G.incs.length > 1 ? k + 1 : '!', 26, {
        style: 'background:' + ICOL[k],
        z: 1000,
      }));
      label(m, nm(n), 'box');
      m.on('click', () => clickNode(n));
    });
  else
    [
      ['a', G.s],
      ['b', G.t],
    ].forEach(([k, n]) => {
      const m = pin(n, 'end ' + k + (end == k ? ' on' : ''), k.toUpperCase(), 28, { z: 1000, drag: true, key: 'pin-' + k });
      label(m, nm(n), 'box');
      m.on('click', () => {
        end = k;
        render();
      });
      m.on('dragend', () => {
        const q = m.getLatLng();
        setEnd(k, nearestNode(G, [q.lat, q.lng]));
      });
    });
}
// distance in pixels from a click to a road, and the direction of its closest piece
function near(e, pt) {
  let d = Infinity;
  let dir = 0;
  let a = lm.latLngToContainerPoint(e.geom[0]);
  for (let i = 1; i < e.geom.length; i++) {
    const b = lm.latLngToContainerPoint(e.geom[i]);
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const L2 = dx * dx + dy * dy;
    const k = L2 ? Math.max(0, Math.min(1, ((pt.x - a.x) * dx + (pt.y - a.y) * dy) / L2)) : 0;
    const h = Math.hypot(pt.x - a.x - k * dx, pt.y - a.y - k * dy);
    if (h < d) {
      d = h;
      dir = Math.atan2(dy, dx);
    }
    a = b;
  }
  return { e, d, dir };
}
// Both directions of a wide road are only a pixel apart when zoomed out, so one click takes
// every road of the same name running alongside. A road on a shown route wins.
function blockAt(pt) {
  const c = G.edges
    .map((e) => near(e, pt))
    .filter((x) => x.d < 12)
    .sort((a, b) => a.d - b.d);
  if (!c.length) return;
  const close = c.filter((x) => x.d < Math.max(4, c[0].d + 0.5));
  let group = close.filter((x) => x.e.x);
  if (!group.length) {
    const shownRoutes =
      mode == 'emerg'
        ? EM
          ? G.incs.length == 1
            ? [EM.single && EM.single.best.r]
            : EM[plan].pick.map((st, k) => st != null && EM.M[k][st])
          : []
        : [RS[focus || 'astar']];
    const main = close.find((x) => shownRoutes.some((r) => r && r.onRoute.has(x.e.i))) || c[0];
    group = G.real
      ? [main, ...close.filter((x) => x !== main && x.e.name == main.e.name && Math.abs(Math.cos(x.dir - main.dir)) > 0.9)]
      : [main];
  }
  const v = !group[0].e.x;
  group.forEach((x) => (x.e.x = v));
  refresh();
}
function onMapClick(ev) {
  const pt = ev.containerPoint || lm.latLngToContainerPoint(ev.latlng);
  if (blk) {
    blockAt(pt);
    return;
  }
  const n = G.real ? nearestNode(G, [ev.latlng.lat, ev.latlng.lng]) : nearestNode(SG, [ev.latlng.lat, ev.latlng.lng]);
  if (lm.latLngToContainerPoint(G.pos[n]).distanceTo(pt) < 45) clickNode(n);
}
lm.on('click', onMapClick);
lm.on('moveend resize', drawSearch);
lm.on('zoomend', drawMarkers);

/* ---------- panel ---------- */
function fillSelect(el, n) {
  const custom = !G.pidx.has(n);
  el.innerHTML =
    (custom ? `<option value="c" selected>${nm(n)}</option>` : '') +
    P.map((_, i) => [placeName(i), i])
      .sort((a, b) => a[0].localeCompare(b[0], lang))
      .map(([x, i]) => `<option value="${i}"${G.places[i] == n ? ' selected' : ''}>${x}</option>`)
      .join('');
}
function table() {
  const ok = ALGS.filter((a) => RS[a].ok);
  const finished = show != 'run';
  const mx = Math.max(...ALGS.map((a) => RS[a].order.length));
  const minT = Math.min(...ok.map((a) => RS[a].min));
  const minS = Math.min(...ok.map((a) => RS[a].order.length));
  $('tbl').innerHTML =
    `<tr><th>${T('alg')}</th><th>${T('seen')}</th><th>${T('km')}</th><th>${T('min')}</th></tr>` +
    ALGS.map((a) => {
      const r = RS[a];
      const d = done(a);
      const tags =
        finished && r.ok
          ? (r.min - minT < 0.05 ? `<em class="good">${T('fastest')}</em>` : '') + (r.order.length == minS ? `<em>${T('fewest')}</em>` : '')
          : '';
      const seen = Math.min(step, r.order.length);
      return (
        `<tr data-a="${a}" class="${focus == a ? 'sel' : focus ? 'dim' : ''}"><td><button class="alg" aria-pressed="${focus == a}"><i style="background:var(--s-${a})"></i>${algName(a)}</button>${tags}</td><td class="sn" style="--c:var(--s-${a});--p:${((seen / mx) * 100).toFixed(1)}%">${seen}</td>` +
        (!d
          ? '<td>…</td><td>…</td>'
          : r.ok
            ? `<td>${r.km.toFixed(1)}</td><td><b>${r.min.toFixed(1)}</b></td>`
            : `<td colspan="2" class="bad">${T('noPath')}</td>`) +
        '</tr>'
      );
    }).join('');
  $('thint').innerHTML = focus ? `<button class="link" id="all">${T('showAll')}</button>` : T('tapAlg');
}
function routePanel() {
  fillSelect($('sA'), G.s);
  fillSelect($('sB'), G.t);
  for (const [id, k] of [
    ['pA', 'a'],
    ['pB', 'b'],
  ])
    $(id).classList.toggle('on', end == k);
  $('go').textContent = T(show == 'run' ? 'skip' : 'race');
  $('aw').value = AW;
  $('wv').textContent = AW.toFixed(1);
  $('engRow').hidden = !ENGINES.wasm;
  for (const [id, k] of [
    ['eJS', 'js'],
    ['eWasm', 'wasm'],
  ]) {
    $(id).classList.toggle('on', engine == k);
    $(id).setAttribute('aria-pressed', engine == k);
  }
  $('perf').textContent =
    lastMs == null
      ? ''
      : fmt(T('perf'), { n: ALGS.length, ms: lastMs.toFixed(lastMs < 10 ? 2 : 1) }) + (engine == 'wasm' ? ' · ' + T('engNote') : '');
  table();
}
const x = (n) => `<button class="x" data-x="${n}" aria-label="${T('remove')}" title="${T('remove')}">×</button>`;
const ordinal = (k) => {
  if (lang == 'ka') return 'მე-' + k;
  const s = ['th', 'st', 'nd', 'rd'];
  const v = k % 100;
  return k + (s[(v - 20) % 10] || s[v] || s[0]);
};
// coverage map, its numbers, and the search for a new station
function covPanel() {
  const st = cov && covT ? coverageStats(covT) : null;
  const box3 = (label, value) => `<div class="result"><small>${label}</small><strong>${value}</strong></div>`;
  let h = `<div class="bar"><button id="covBtn" class="${cov ? 'on' : ''}" aria-pressed="${cov}">${T('cov')}</button></div>`;
  if (st)
    h +=
      `<div class="stats">` +
      box3(T('covMean'), `${st.mean.toFixed(1)} ${T('min')}`) +
      box3(fmt(T('covWithin'), { m: TARGET_MINUTES }), `${Math.round(st.within * 100)}%`) +
      box3(T('covWorst'), `${covT[st.worst].toFixed(1)} ${T('min')}`) +
      `</div><p class="hint">${T('covWorst')}: ${nm(st.worst)}</p>`;
  if (optRun)
    h += `<div class="prog"><i style="width:${((optRun.done / optRun.total) * 100).toFixed(1)}%"></i></div><p class="hint">${fmt(T('checking'), { i: optRun.done.toLocaleString(), n: optRun.total.toLocaleString() })}</p>`;
  else if (sug) {
    const [b, a] = [sug.before, sug.after];
    h +=
      `<div class="result"><small>${T('bestSpot')}</small><strong>★ ${nm(sug.node)}</strong>` +
      `<span>${T('covMean')}: <b>${b.mean.toFixed(1)} → ${a.mean.toFixed(1)} ${T('min')}</b></span><br>` +
      `<span>${fmt(T('covWithin'), { m: TARGET_MINUTES })}: <b>${Math.round(b.within * 100)}% → ${Math.round(a.within * 100)}%</b></span></div>` +
      `<p class="hint">${fmt(T('checkedAll'), { n: G.n.toLocaleString() })}</p>` +
      `<button id="addSt" class="primary">${T('addSt')}</button>`;
  } else h += `<button id="optBtn" class="primary">${fmt(T('place'), { k: ordinal(G.st.length + 1) })}</button>`;
  return `<div class="cov">${h}</div>`;
}
function emPanel() {
  emIncidents();
  $('emUI').insertAdjacentHTML('afterbegin', covPanel());
  const lg = $('legend');
  lg.hidden = !showCov();
  if (!lg.hidden)
    lg.innerHTML =
      `<b>${T('covTitle')}</b>` +
      COV_BINS.concat([Infinity])
        .map((hi, i) => {
          const lo = i ? COV_BINS[i - 1] : 0;
          return `<span><i style="background:var(--cov${i + 1})"></i>${hi == Infinity ? lo + '+' : lo + '–' + hi} ${T('min')}</span>`;
        })
        .join('');
}
function emIncidents() {
  const box = $('emUI');
  const incs = G.incs;
  if (!incs.length) {
    box.innerHTML = `<p class="lead">${T('addInc')}</p>`;
    return;
  }
  const warn = full ? `<p class="bad">${T('full')}</p>` : '';
  const foot = `<div class="bar"><button id="disp" class="on">${T(amb && !amb.done ? 'dispStop' : 'disp')}</button><button id="clr">${T('clear')}</button></div>`;
  if (incs.length == 1) {
    const s = EM.single;
    const head = `<div class="item"><i class="dot" style="background:${ICOL[0]}">!</i><span>${nm(incs[0])}</span>${x(incs[0])}</div>`;
    if (!s) {
      box.innerHTML = head + `<p class="lead bad">${T('noStation')}</p>` + foot;
      return;
    }
    const b = s.best;
    box.innerHTML =
      head +
      `<div class="result"><small>${T('send')}</small><strong>${nm(b.st)}</strong><span><b>${b.r.min.toFixed(1)} ${T('min')}</b> · ${b.r.km.toFixed(1)} ${T('km')}</span></div>` +
      (s.near !== b.st ? `<p class="note">${T('nearA')} ${nm(s.near)}${T('nearB')}</p>` : '') +
      `<table><tr><th>${T('station')}</th><th>${T('km')}</th><th>${T('min')}</th></tr>` +
      s.L.map((y) => `<tr><td>${nm(y.st)}</td><td>${y.r.km.toFixed(1)}</td><td>${y.r.min.toFixed(1)}</td></tr>`).join('') +
      '</table>' +
      foot;
    return;
  }
  const p = EM[plan];
  const g = EM.greedy;
  const o = EM.opt;
  const diff = g.total - o.total;
  const verdict = g.served < o.served ? T('moreServed') : diff > 0.05 ? `${T('saves')} ${diff.toFixed(1)} ${T('min')}` : T('same');
  const opt = (k, y) =>
    `<button data-p="${k}" class="${plan == k ? 'on' : ''}" aria-pressed="${plan == k}">${T(k == 'opt' ? 'opt' : 'order')}<b>${y.total.toFixed(1)} ${T('min')}</b>${y.served < incs.length ? `<small class="bad">${y.served}/${incs.length}</small>` : ''}</button>`;
  box.innerHTML =
    `<div class="seg plans">${opt('opt', o)}${opt('greedy', g)}</div><p class="good">${verdict}</p>` +
    incs
      .map((n, k) => {
        const st = p.pick[k];
        return `<div class="item"><i class="dot" style="background:${ICOL[k]}">${k + 1}</i><span>${nm(n)}<small>${st == null ? T('unreached') : '← ' + nm(st) + ' · ' + EM.M[k][st].min.toFixed(1) + ' ' + T('min')}</small></span>${x(n)}</div>`;
      })
      .join('') +
    warn +
    foot;
}
function panel() {
  mode == 'route' ? routePanel() : emPanel();
  $('routeUI').hidden = mode != 'route';
  $('emUI').hidden = mode != 'emerg';
  for (const [id, on] of [
    ['tR', mode == 'route'],
    ['tE', mode == 'emerg'],
    ['vR', G.real],
    ['vS', !G.real],
    ['rush', rush],
    ['block', blk],
  ]) {
    $(id).classList.toggle('on', on);
    $(id).setAttribute('aria-pressed', on);
  }
  $('banner').hidden = !blk;
  if (mode != 'emerg') $('legend').hidden = true;
  const n = G.edges.filter((e) => e.x).length;
  $('unblock').textContent = T('unblock');
  $('unblock').hidden = !n;
  $('map').classList.toggle('blocking', blk);
}
function render() {
  panel();
  drawStreets();
  drawMarkers();
  drawSearch();
}

/* ---------- actions ---------- */
function stop() {
  clearInterval(timer);
  timer = null;
  stopAmb();
}
function runAll() {
  const t0 = performance.now();
  RS = {};
  for (const a of ALGS) RS[a] = runAlg(a, G.s, G.t);
  lastMs = performance.now() - t0;
}
// recalculate the visible tab after anything changes
function refresh() {
  stop();
  show = 'best';
  step = Infinity;
  if (mode == 'route') runAll();
  else emerg();
  updateCoverage();
  render();
  syncHash();
}
// the situation a coverage result belongs to; a result from another one is dropped
const covKey = () =>
  [
    G.real,
    rush,
    G.st.join('.'),
    G.edges
      .filter((e) => e.x)
      .map((e) => e.i)
      .join('.'),
  ].join('|');
function updateCoverage() {
  if (optRun && (optKey != covKey() || mode != 'emerg')) cancelPlace();
  covT = mode == 'emerg' && cov ? coverage(G, G.st, { rush }) : null;
  if (sug && sug.key != covKey()) sug = null;
}
// Try a new station at every junction, a few dozen per frame so the page stays responsive.
let optToken = 0;
let optKey = null;
function cancelPlace() {
  optToken++;
  optRun = null;
}
function placeStation() {
  if (optRun) return;
  sug = null;
  const it = bestNewStation(G, G.st, { rush });
  const token = ++optToken;
  optKey = covKey();
  optRun = { done: 0, total: G.n, best: null };
  panel();
  const step = () => {
    if (token !== optToken) return; // cancelled
    const t0 = performance.now();
    let r;
    do r = it.next();
    while (!r.done && performance.now() - t0 < 25);
    if (r.done) {
      optRun = null;
      sug = { ...r.value, key: optKey };
      cov = true;
      updateCoverage();
      render();
      syncHash();
      return;
    }
    optRun = r.value;
    panel();
    drawMarkers();
    setTimeout(step, 0);
  };
  setTimeout(step, 30);
}
function finish() {
  stop();
  show = 'all';
  step = Infinity;
  panel();
  drawSearch();
}
function race() {
  if (timer) {
    finish();
    return;
  }
  refresh();
  show = 'run';
  step = 0;
  if (still()) {
    finish();
    return;
  }
  const last = Math.max(...ALGS.map((a) => RS[a].order.length));
  const jump = G.real ? Math.max(1, Math.ceil(last / 160)) : 1;
  panel();
  drawSearch();
  timer = setInterval(
    () => {
      const before = ALGS.filter(done).length;
      step += jump;
      if (ALGS.every(done)) {
        finish();
        return;
      }
      drawTrails();
      if (ALGS.filter(done).length != before) drawRoutes();
      drawHeads();
      table();
    },
    G.real ? 50 : 400,
  );
}
function setEnd(k, n) {
  const other = k == 'a' ? 't' : 's';
  const own = k == 'a' ? 's' : 't';
  if (G[other] == n) G[other] = G[own];
  G[own] = n;
  focus = null;
  refresh();
}
function clickNode(n) {
  if (mode == 'emerg') {
    const k = G.incs.indexOf(n);
    full = false;
    if (k >= 0) G.incs.splice(k, 1);
    else if (G.incs.length < MAXINC) G.incs.push(n);
    else full = true;
    refresh();
    return;
  }
  const k = end;
  end = k == 'a' ? 'b' : 'a';
  setEnd(k, n);
}
function setMode(m) {
  mode = m;
  full = false;
  focus = null;
  refresh();
}
function setGraph(g) {
  G = g;
  full = false;
  focus = null;
  end = 'a';
  refresh();
}
function reset() {
  for (const g of [SG, SGR]) {
    g.edges.forEach((e) => (e.x = false));
    g.s = g.places[START_PLACE];
    g.t = g.places[GOAL_PLACE];
    g.incs = [];
    g.st = DATA.stations.map((i) => g.places[i]);
  }
  cancelPlace();
  sug = null;
  cov = false;
  rush = blk = full = false;
  AW = 1;
  end = 'a';
  focus = null;
  plan = 'opt';
  fit();
  refresh();
}
function setLang(l) {
  lang = l;
  try {
    localStorage.setItem('lang', l);
  } catch (_) {}
  document.documentElement.lang = l;
  document.title = T('title');
  document.querySelectorAll('[data-i]').forEach((el) => (el.textContent = T(el.dataset.i)));
  for (const [id, k] of [
    ['swap', 'swap'],
    ['sA', 'from'],
    ['sB', 'to'],
    ['pA', 'from'],
    ['pB', 'to'],
  ]) {
    $(id).title = T(k);
    $(id).setAttribute('aria-label', T(k));
  }
  $('link').title = T('link');
  $('link').setAttribute('aria-label', T('link'));
  demoLabel();
  themeLabel();
  if (capKey) caption(...capKey);
  for (const [id, v] of [
    ['lKa', 'ka'],
    ['lEn', 'en'],
  ]) {
    $(id).classList.toggle('on', l == v);
    $(id).setAttribute('aria-pressed', l == v);
  }
  render();
}
function setEngine(k) {
  if (!ENGINES[k] || engine == k) return;
  engine = k;
  refresh();
}
$('lKa').onclick = () => setLang('ka');
$('lEn').onclick = () => setLang('en');
$('tR').onclick = () => setMode('route');
$('tE').onclick = () => setMode('emerg');
$('vR').onclick = () => setGraph(SGR);
$('vS').onclick = () => setGraph(SG);
$('rush').onclick = () => {
  rush = !rush;
  refresh();
};
$('block').onclick = () => {
  blk = !blk;
  panel();
};
$('unblock').onclick = () => {
  G.edges.forEach((e) => (e.x = false));
  refresh();
};
$('reset').onclick = reset;
$('go').onclick = race;
$('pA').onclick = () => {
  end = 'a';
  panel();
  drawMarkers();
};
$('pB').onclick = () => {
  end = 'b';
  panel();
  drawMarkers();
};
$('sA').onchange = (e) => {
  if (e.target.value != 'c') setEnd('a', G.places[+e.target.value]);
};
$('sB').onchange = (e) => {
  if (e.target.value != 'c') setEnd('b', G.places[+e.target.value]);
};
$('swap').onclick = () => {
  [G.s, G.t] = [G.t, G.s];
  focus = null;
  refresh();
};
$('eJS').onclick = () => setEngine('js');
$('eWasm').onclick = () => setEngine('wasm');
$('routeUI').addEventListener('click', (e) => {
  if (e.target.closest('#all')) focus = null;
  else {
    const r = e.target.closest('tr[data-a]');
    if (!r) return;
    focus = focus == r.dataset.a ? null : r.dataset.a;
  }
  table();
  drawSearch();
  drawMarkers();
});
$('emUI').onclick = (e) => {
  const del = e.target.closest('[data-x]');
  const p = e.target.closest('[data-p]');
  if (del) clickNode(+del.dataset.x);
  else if (p) {
    plan = p.dataset.p;
    stopAmb();
    panel();
    drawMarkers();
    drawRoutes();
    syncHash();
  } else if (e.target.closest('#covBtn')) {
    cov = !cov;
    updateCoverage();
    render();
    syncHash();
  } else if (e.target.closest('#optBtn')) placeStation();
  else if (e.target.closest('#addSt') && sug) {
    G.st = [...G.st, sug.node];
    refresh();
  } else if (e.target.closest('#disp')) ambulate();
  else if (e.target.closest('#clr')) {
    G.incs = [];
    full = false;
    refresh();
  }
};

/* ---------- ambulance animation ---------- */
const ambL = L.layerGroup().addTo(lm);
const SEC_PER_MIN = 1.2; // real seconds per simulated minute
// the route as points with the minute at which an ambulance passes each one
function ambPath(r) {
  const pts = [];
  const cum = [];
  let t = 0;
  for (const [e, from] of r.way) {
    const geom = e.a == from ? e.geom : e.geom.slice().reverse();
    const c = cost(e);
    const seg = [];
    let len = 0;
    for (let i = 1; i < geom.length; i++) {
      const l = km2(geom[i - 1], geom[i]);
      seg.push(l);
      len += l;
    }
    if (!pts.length) {
      pts.push(geom[0]);
      cum.push(t);
    }
    let along = 0;
    for (let i = 1; i < geom.length; i++) {
      along += seg[i - 1];
      pts.push(geom[i]);
      cum.push(t + (len ? (c * along) / len : c));
    }
    t += c;
  }
  return { pts, cum, total: t };
}
function ambAt(p, m) {
  const n = p.pts.length;
  if (m >= p.total || n < 2) return p.pts[n - 1];
  let i = 1;
  while (i < n - 1 && p.cum[i] < m) i++;
  const t0 = p.cum[i - 1];
  const t1 = p.cum[i];
  const f = t1 > t0 ? (m - t0) / (t1 - t0) : 1;
  const a = p.pts[i - 1];
  const b = p.pts[i];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
}
const ambRuns = () =>
  !EM
    ? []
    : G.incs.length == 1
      ? EM.single
        ? [{ k: 0, r: EM.single.best.r }]
        : []
      : EM[plan].pick.map((st, k) => (st != null ? { k, r: EM.M[k][st] } : null)).filter(Boolean);
const clockText = (m) => `${Math.floor(m)}:${String(Math.floor((m % 1) * 60)).padStart(2, '0')}`;
function tick(k) {
  const el = incM[k] && incM[k].getElement();
  if (el && el.firstChild) el.firstChild.textContent = '✓';
}
function stopAmb() {
  if (!amb) return;
  cancelAnimationFrame(amb.raf);
  amb = null;
  ambL.clearLayers();
  $('clock').hidden = true;
  if (mode == 'emerg') drawMarkers();
}
function ambulate() {
  if (amb && !amb.done) {
    stopAmb();
    panel();
    return;
  }
  stopAmb();
  const runs = ambRuns();
  if (!runs.length) return;
  const paths = runs.map((x) => ({ k: x.k, p: ambPath(x.r) }));
  const total = Math.max(...paths.map((x) => x.p.total));
  amb = { raf: 0, done: false, arr: new Set() };
  const vans = paths.map((x) =>
    L.marker(x.p.pts[0], {
      icon: L.divIcon({ className: 'mk amb', html: `<span style="background:${ICOL[x.k]}">✚</span>`, iconSize: [24, 24] }),
      interactive: false,
      zIndexOffset: 1500,
    }).addTo(ambL),
  );
  $('clock').hidden = false;
  const t0 = performance.now();
  const me = amb;
  const frame = (now) => {
    if (amb !== me) return;
    const m = still() ? total : Math.min(total, (now - t0) / 1000 / SEC_PER_MIN);
    paths.forEach((x, i) => {
      vans[i].setLatLng(ambAt(x.p, m));
      if (m >= x.p.total && !me.arr.has(x.k)) {
        me.arr.add(x.k);
        tick(x.k);
      }
    });
    $('clock').textContent = clockText(m);
    if (m >= total) {
      me.done = true;
      panel();
      return;
    }
    me.raf = requestAnimationFrame(frame);
  };
  panel();
  me.raf = requestAnimationFrame(frame);
}

/* ---------- share link ---------- */
function syncHash() {
  try {
    const p = new URLSearchParams();
    p.set('g', G.real ? 'r' : 's');
    if (mode == 'emerg') p.set('m', 'e');
    p.set('s', G.s);
    p.set('t', G.t);
    if (rush) p.set('ru', '1');
    const b = [];
    G.edges.forEach((e, i) => {
      if (e.x) b.push(i);
    });
    if (b.length) p.set('b', b.join('.'));
    if (G.incs.length) p.set('i', G.incs.join('.'));
    if (plan != 'opt') p.set('p', plan);
    if (AW != 1) p.set('w', AW);
    if (G.st.length > DATA.stations.length) p.set('ns', G.st.slice(DATA.stations.length).join('.'));
    if (cov) p.set('cv', '1');
    p.set('l', lang);
    history.replaceState(null, '', '#' + p);
  } catch (_) {}
}
// values from a link are checked before use
function applyHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  if (!p.has('g')) return;
  const int = (v, n) => (/^\d+$/.test(v || '') && +v < n ? +v : null);
  G = p.get('g') == 's' ? SG : SGR;
  if (p.get('m') == 'e') mode = 'emerg';
  const s = int(p.get('s'), G.n);
  const t = int(p.get('t'), G.n);
  if (s != null && t != null && s != t) {
    G.s = s;
    G.t = t;
  }
  rush = p.get('ru') == '1';
  (p.get('b') || '').split('.').forEach((v) => {
    const i = int(v, G.edges.length);
    if (i != null) G.edges[i].x = true;
  });
  G.incs = [
    ...new Set(
      (p.get('i') || '')
        .split('.')
        .map((v) => int(v, G.n))
        .filter((v) => v != null),
    ),
  ].slice(0, MAXINC);
  if (p.get('p') == 'greedy') plan = 'greedy';
  const w = parseFloat(p.get('w'));
  if (w >= 0 && w <= 5) AW = Math.round(w * 2) / 2;
  if (['ka', 'en'].includes(p.get('l'))) lang = p.get('l');
  for (const v of (p.get('ns') || '').split('.')) {
    const i = int(v, G.n);
    if (i != null && !G.st.includes(i) && G.st.length < DATA.stations.length + 6) G.st = [...G.st, i];
  }
  cov = p.get('cv') == '1';
}
let toastT = 0;
function toast(msg) {
  const el = $('toast');
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(toastT);
  toastT = setTimeout(() => (el.hidden = true), 2200);
}
$('link').onclick = async () => {
  syncHash();
  const u = location.href;
  try {
    await navigator.clipboard.writeText(u);
  } catch (_) {
    const ta = document.createElement('textarea');
    ta.value = u;
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand('copy');
    } catch (__) {}
    ta.remove();
  }
  toast(T('copied'));
};

/* ---------- theme ---------- */
const THEME_ICON = { auto: '🌓', light: '☀️', dark: '🌙' };
const THEMES = ['auto', 'light', 'dark'];
let theme = 'auto';
try {
  const t = localStorage.getItem('theme');
  if (THEMES.includes(t)) theme = t;
} catch (_) {}
function setTheme(t) {
  theme = t;
  try {
    localStorage.setItem('theme', t);
  } catch (_) {}
  if (t == 'auto') document.documentElement.removeAttribute('data-theme');
  else document.documentElement.dataset.theme = t;
  themeLabel();
}
function themeLabel() {
  const b = $('theme');
  b.textContent = THEME_ICON[theme];
  b.title = T('theme');
  b.setAttribute('aria-label', T('theme'));
}
$('theme').onclick = () => setTheme(THEMES[(THEMES.indexOf(theme) + 1) % 3]);

/* ---------- guided demo ---------- */
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
function caption(k, v) {
  capKey = [k, v];
  $('capT').textContent = fmt(T(k), v);
  $('cap').hidden = false;
}
function demoLabel() {
  const b = $('demo');
  b.textContent = T(demoRun ? 'demoStop' : 'demo');
  b.classList.toggle('on', !!demoRun);
  $('capX').textContent = T('demoStop');
}
function endDemo() {
  demoRun = 0;
  capKey = null;
  document.body.classList.remove('demo');
  $('cap').hidden = true;
  demoLabel();
}
async function demo() {
  if (demoRun) {
    endDemo();
    return;
  }
  const id = ++demoRun;
  const live = () => demoRun == id;
  const wait = async (ms) => {
    const t = Date.now();
    while (live() && Date.now() - t < ms) await sleep(80);
    if (!live()) throw 0;
  };
  const until = async (f) => {
    while (live() && f()) await sleep(80);
    if (!live()) throw 0;
  };
  const f1 = (v) => v.toFixed(1);
  const place = (name) => G.places[P.findIndex((p) => p.en == name)];
  document.body.classList.add('demo');
  demoLabel();
  try {
    setMode('route');
    setGraph(SGR);
    reset();
    caption('c1');
    await wait(2200);
    race();
    await until(() => timer);
    const ucs = RS.ucs;
    const as = RS.astar;
    const gr = RS.greedy;
    caption('c2', { min: f1(as.min), pct: Math.round((1 - as.order.length / ucs.order.length) * 100) });
    await wait(5000);
    focus = 'greedy';
    table();
    drawSearch();
    caption('c3', { gs: gr.order.length, gmin: f1(gr.min) });
    await wait(5000);
    focus = null;
    const before = as.min;
    rush = true;
    refresh();
    caption('c4', { a: f1(before), b: f1(RS.astar.min) });
    await wait(5000);
    // block a long road on the route that still leaves a detour
    const t0 = RS.astar.min;
    let cut = null;
    for (const e of RS.astar.edges
      .slice()
      .sort((a, b) => b.km - a.km)
      .slice(0, 12)) {
      e.x = true;
      const r = runAlg('astar', G.s, G.t);
      e.x = false;
      if (r.ok && r.min > t0 + 0.3 && (!cut || r.min < cut.min)) cut = { e, min: r.min };
      if (cut && cut.min < t0 * 1.8) break;
    }
    if (cut) {
      cut.e.x = true;
      refresh();
      caption('c5', { b: f1(RS.astar.min) });
    } else caption('c5x');
    await wait(5000);
    G.edges.forEach((e) => (e.x = false));
    rush = false;
    setMode('emerg');
    G.incs = [place('Vera'), place('Rustaveli')];
    plan = 'greedy';
    refresh();
    caption('c6', { g: f1(EM.greedy.total) });
    await wait(5000);
    plan = 'opt';
    stopAmb();
    panel();
    drawMarkers();
    drawRoutes();
    syncHash();
    caption('c7', { o: f1(EM.opt.total) });
    await wait(4000);
    caption('c8');
    ambulate();
    await until(() => amb && !amb.done);
    await wait(2500);
  } catch (_) {
  } finally {
    if (demoRun == id) endDemo();
  }
}
$('demo').onclick = demo;
$('capX').onclick = endDemo;
addEventListener('keydown', (e) => {
  if (e.key == 'Escape' && demoRun) endDemo();
});
$('aw').oninput = (e) => {
  AW = +e.target.value;
  refresh();
};

// redraw when the colour theme changes
matchMedia('(prefers-color-scheme:dark)').addEventListener('change', render);
new MutationObserver(render).observe(document.documentElement, { attributeFilter: ['data-theme'] });
applyHash();
setTheme(theme);
if (mode == 'route') runAll();
else emerg();
updateCoverage();
setLang(lang);

// The Rust engine loads in the background; the JS engine works until it is ready.
loadWasmEngine([SG, SGR]).then((wasm) => {
  if (!wasm) return;
  ENGINES.wasm = wasm;
  if (mode == 'route') panel();
});
