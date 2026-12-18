// The search algorithms. The uninformed ones (BFS, DFS) share one loop, and the
// priority-queue ones share another, so UCS, Greedy and the A* family differ only in the
// key a node is queued with:
//   UCS     f(v) = g(v)                           time so far
//   Greedy  f(v) = h(v)                           straight-line km to the goal
//   A*      f(v) = g(v) + w * h(v) / vmax         w = 1 is classic A*; w = 0 is UCS
//   ALT     f(v) = g(v) + max(h / vmax, landmark bound)
//   Neural  f(v) = g(v) + a trained network's guess (src/core/neural.js)
// h / vmax is the time to drive the straight line at the fastest speed in the graph, so it
// never overstates the real time: A* with w <= 1 and ALT always find the fastest route.
// The neural guess can overstate it, so it searches less but may miss the fastest route.
// Bidirectional A* (Bi-A*) searches from both ends at once; see bidirectional() below.
import { EARTH_DIAMETER_KM, rad } from './geo.js';
import { RUSH_FACTOR } from './constants.js';
import { altFromSource, altToTarget } from './landmarks.js';
import { MinHeap } from './heap.js';
import { neuralEstimate } from './neural.js';

export const ALGORITHMS = ['bfs', 'dfs', 'ucs', 'greedy', 'astar', 'alt', 'bidir', 'neural'];
/** The algorithms that always find the fastest route. */
export const OPTIMAL = ['ucs', 'astar', 'alt', 'bidir'];

/** Minutes to drive a road, with rush hour applied to central roads. */
export const edgeCost = (e, rush) => e.t * (rush && e.jam ? RUSH_FACTOR : 1);

/**
 * Search from s to t.
 * @returns {{order:number[], pn:Int32Array, pe:Int32Array}}
 *   order: nodes in the order they were expanded (the last one is t if a route exists)
 *   pn[v], pe[v]: the node and road v was reached from (-1 if never reached)
 */
export function search(g, alg, s, t, { rush = false, weight = 1 } = {}) {
  if (alg === 'bidir') return bidirectional(g, s, t, { rush });
  if (alg === 'neural' && !g.neural) throw new Error('no neural model attached to this graph');
  const { n, off, to, ed, edges, tm, jam } = g;
  const pn = new Int32Array(n).fill(-1);
  const pe = new Int32Array(n).fill(-1);
  const order = [];

  if (alg === 'bfs' || alg === 'dfs') {
    // BFS uses the buffer as a queue, DFS as a stack. BFS marks nodes when they are
    // queued, DFS when they are expanded, so DFS follows the most recent branch.
    const bfs = alg === 'bfs';
    const q = g.q;
    const seen = g.cl.fill(0);
    let head = 0;
    let tail = 0;
    q[tail++] = s;
    if (bfs) seen[s] = 1;
    while (bfs ? head < tail : tail) {
      const u = bfs ? q[head++] : q[--tail];
      if (!bfs) {
        if (seen[u]) continue;
        seen[u] = 1;
      }
      order.push(u);
      if (u === t) break;
      for (let k = off[u], z = off[u + 1]; k < z; k++) {
        const v = to[k];
        if (edges[ed[k]].x || seen[v]) continue;
        if (bfs) seen[v] = 1;
        pn[v] = u;
        pe[v] = ed[k];
        q[tail++] = v;
      }
    }
    return { order, pn, pe };
  }

  const d = g.d.fill(Infinity); // best known minutes from s
  const closed = g.cl.fill(0);
  const hCache = g.h.fill(-1);
  const { hk, hs, hv, vmax, lat, lon, cosl } = g;
  const tLat = lat[t];
  const tLon = lon[t];
  const tCos = cosl[t];

  // straight-line km from v to the goal, computed once per node
  const dist = (v) => {
    let h = hCache[v];
    if (h < 0) {
      const dl = rad(tLat - lat[v]);
      const dn = rad(tLon - lon[v]);
      h = hCache[v] = EARTH_DIAMETER_KM * Math.asin(Math.sqrt(Math.sin(dl / 2) ** 2 + cosl[v] * tCos * Math.sin(dn / 2) ** 2));
    }
    return h;
  };
  // ALT's bound and the neural guess, computed once per node
  const est = g.h2.fill(-1);
  const lower = (v) => {
    const a = (dist(v) / vmax) * 60;
    const b = altToTarget(g, v, t);
    return a > b ? a : b;
  };
  const cached = (f) => (v) => {
    let h = est[v];
    if (h < 0) h = est[v] = f(v);
    return h;
  };
  const altH = cached(lower);
  const neuralH = cached((v) => neuralEstimate(g, v, t, dist(v), g.neural.landmarks ? lower(v) : (dist(v) / vmax) * 60));
  const key =
    alg === 'ucs'
      ? (v) => d[v]
      : alg === 'greedy'
        ? dist
        : alg === 'alt'
          ? (v) => d[v] + altH(v)
          : alg === 'neural'
            ? (v) => d[v] + neuralH(v)
            : (v) => d[v] + ((weight * dist(v)) / vmax) * 60;

  // Binary min-heap on (key, insertion number): equal keys come out first-in, first-out,
  // which keeps results identical across the JS, Python and Rust versions.
  let size = 0;
  let seq = 0;
  const push = (k, v) => {
    let i = size++;
    while (i) {
      const p = (i - 1) >> 1;
      if (!(k < hk[p])) break;
      hk[i] = hk[p];
      hs[i] = hs[p];
      hv[i] = hv[p];
      i = p;
    }
    hk[i] = k;
    hs[i] = seq++;
    hv[i] = v;
  };
  const pop = () => {
    const top = hv[0];
    size--;
    if (size) {
      const lk = hk[size];
      const ls = hs[size];
      const lv = hv[size];
      let i = 0;
      for (;;) {
        let c = 2 * i + 1;
        if (c >= size) break;
        if (c + 1 < size && (hk[c + 1] < hk[c] || (hk[c + 1] === hk[c] && hs[c + 1] < hs[c]))) c++;
        if (!(hk[c] < lk || (hk[c] === lk && hs[c] < ls))) break;
        hk[i] = hk[c];
        hs[i] = hs[c];
        hv[i] = hv[c];
        i = c;
      }
      hk[i] = lk;
      hs[i] = ls;
      hv[i] = lv;
    }
    return top;
  };

  d[s] = 0;
  push(key(s), s);
  while (size) {
    const u = pop();
    if (closed[u]) continue; // a stale queue entry
    closed[u] = 1;
    order.push(u);
    if (u === t) break;
    for (let k = off[u], z = off[u + 1]; k < z; k++) {
      const v = to[k];
      const i = ed[k];
      if (edges[i].x || closed[v]) continue;
      const nd = d[u] + tm[i] * (rush && jam[i] ? RUSH_FACTOR : 1);
      if (alg === 'greedy') {
        // Greedy never revisits a node: the first way it finds stays.
        if (d[v] === Infinity) {
          d[v] = nd;
          pn[v] = u;
          pe[v] = i;
          push(key(v), v);
        }
      } else if (nd < d[v]) {
        d[v] = nd;
        pn[v] = u;
        pe[v] = i;
        push(key(v), v);
      }
    }
  }
  return { order, pn, pe };
}

/**
 * Bidirectional A*: one search grows from s, one grows backwards from t, and they stop when
 * no shorter route through their meeting point can exist.
 *
 * Both use the same "average" potential p(v) = (hT(v) - hS(v)) / 2, where hT and hS are
 * lower bounds on the time to t and from s (straight line and landmarks). With it, both
 * searches see the same non-negative reduced road costs, so the classic stopping rule holds:
 * stop once  topKey(forward) + topKey(backward) >= best route found so far.
 *
 * Returns the usual {order, pn, pe} for drawing (each node keeps the road its own search
 * reached it by) plus `route`: the roads from s to t as [road, node entered from] pairs.
 */
export function bidirectional(g, s, t, { rush = false } = {}) {
  const { n, off, to, ed, rOff, rTo, rEd, edges, tm, jam, lat, lon, cosl, vmax } = g;
  const order = [];
  const pn = new Int32Array(n).fill(-1);
  const pe = new Int32Array(n).fill(-1);
  if (s === t) return { order: [s], pn, pe, ok: true, route: [] };

  const geo = (v, o) => {
    const dl = rad(lat[o] - lat[v]);
    const dn = rad(lon[o] - lon[v]);
    return EARTH_DIAMETER_KM * Math.asin(Math.sqrt(Math.sin(dl / 2) ** 2 + cosl[v] * cosl[o] * Math.sin(dn / 2) ** 2));
  };
  const pot = new Float64Array(n).fill(NaN);
  const p = (v) => {
    let x = pot[v];
    if (x !== x) {
      const gt = (geo(v, t) / vmax) * 60;
      const at = altToTarget(g, v, t);
      const gs = (geo(v, s) / vmax) * 60;
      const as = altFromSource(g, s, v);
      x = pot[v] = ((gt > at ? gt : at) - (gs > as ? gs : as)) / 2;
    }
    return x;
  };

  const dF = new Float64Array(n).fill(Infinity);
  const dB = new Float64Array(n).fill(Infinity);
  const doneF = new Uint8Array(n);
  const doneB = new Uint8Array(n);
  const pnF = new Int32Array(n).fill(-1);
  const peF = new Int32Array(n).fill(-1);
  const pnB = new Int32Array(n).fill(-1); // next node towards t
  const peB = new Int32Array(n).fill(-1);
  const F = new MinHeap();
  const B = new MinHeap();
  dF[s] = 0;
  dB[t] = 0;
  F.push(p(s), s);
  B.push(-p(t), t);
  let best = Infinity;
  let meet = -1;
  const cost = (i) => tm[i] * (rush && jam[i] ? RUSH_FACTOR : 1);

  for (;;) {
    while (F.size && doneF[F.topValue()]) F.pop();
    while (B.size && doneB[B.topValue()]) B.pop();
    if (!F.size || !B.size || F.topKey() + B.topKey() >= best) break;
    if (F.topKey() <= B.topKey()) {
      const u = F.pop();
      doneF[u] = 1;
      order.push(u);
      pn[u] = pnF[u];
      pe[u] = peF[u];
      for (let k = off[u], z = off[u + 1]; k < z; k++) {
        const v = to[k];
        const i = ed[k];
        if (edges[i].x || doneF[v]) continue;
        const nd = dF[u] + cost(i);
        if (nd < dF[v]) {
          dF[v] = nd;
          pnF[v] = u;
          peF[v] = i;
          F.push(nd + p(v), v);
          if (nd + dB[v] < best) {
            best = nd + dB[v];
            meet = v;
          }
        }
      }
    } else {
      const u = B.pop();
      doneB[u] = 1;
      order.push(u);
      pn[u] = pnB[u];
      pe[u] = peB[u];
      for (let k = rOff[u], z = rOff[u + 1]; k < z; k++) {
        const v = rTo[k];
        const i = rEd[k];
        if (edges[i].x || doneB[v]) continue;
        const nd = dB[u] + cost(i);
        if (nd < dB[v]) {
          dB[v] = nd;
          pnB[v] = u;
          peB[v] = i;
          B.push(nd - p(v), v);
          if (nd + dF[v] < best) {
            best = nd + dF[v];
            meet = v;
          }
        }
      }
    }
  }

  if (meet < 0) return { order, pn, pe, ok: false, route: [] };
  const route = [];
  for (let v = meet; v !== s; v = pnF[v]) route.unshift([peF[v], pnF[v]]);
  for (let v = meet; v !== t; v = pnB[v]) route.push([peB[v], v]);
  return { order, pn, pe, ok: true, route };
}

/**
 * Search and walk back the route.
 * @param engine  a function with the same signature and result as `search` (JS or WASM)
 * @returns {{order, prevNode, prevEdge, ok:boolean, edges:object[], way:Array<[object, number]>,
 *            onRoute:Set<number>, km:number, min:number}}
 *   way: each route road with the node it is entered from
 */
export function run(g, alg, from, to, opts = {}, engine = search) {
  const res = engine(g, alg, from, to, opts);
  const { order, pn, pe } = res;
  const r = {
    order,
    prevNode: pn,
    prevEdge: pe,
    ok: order[order.length - 1] === to,
    edges: [],
    way: [],
    onRoute: new Set(),
    km: 0,
    min: 0,
  };
  if (res.route) {
    // bidirectional: the route comes back whole, from s to t
    r.ok = res.ok;
    for (const [i, u] of res.route) {
      const e = g.edges[i];
      r.edges.push(e);
      r.way.push([e, u]);
      r.onRoute.add(i);
      r.km += e.km;
      r.min += edgeCost(e, opts.rush);
    }
  } else if (r.ok) {
    let c = to;
    while (c !== from) {
      const u = pn[c];
      const e = g.edges[pe[c]];
      r.edges.unshift(e);
      r.way.unshift([e, u]);
      r.onRoute.add(e.i);
      r.km += e.km;
      r.min += edgeCost(e, opts.rush);
      c = u;
    }
  }
  return r;
}
