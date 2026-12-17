// The five search algorithms. They share one loop each for the uninformed (BFS, DFS) and
// the priority-queue (UCS, Greedy, A*) families, so the only difference between UCS,
// Greedy and A* is the key a node is queued with:
//   UCS     f(v) = g(v)                       time so far
//   Greedy  f(v) = h(v)                       straight-line km to the goal
//   A*      f(v) = g(v) + w * h(v) / vmax     w = 1 is classic A*; w = 0 is UCS
// h / vmax is the time to drive the straight line at the fastest speed in the graph, so it
// never overstates the real time: A* with w <= 1 always finds the fastest route.
import { EARTH_DIAMETER_KM, rad } from './geo.js';
import { RUSH_FACTOR } from './graph.js';

export const ALGORITHMS = ['bfs', 'dfs', 'ucs', 'greedy', 'astar'];

/** Minutes to drive a road, with rush hour applied to central roads. */
export const edgeCost = (e, rush) => e.t * (rush && e.jam ? RUSH_FACTOR : 1);

/**
 * Search from s to t.
 * @returns {{order:number[], pn:Int32Array, pe:Int32Array}}
 *   order: nodes in the order they were expanded (the last one is t if a route exists)
 *   pn[v], pe[v]: the node and road v was reached from (-1 if never reached)
 */
export function search(g, alg, s, t, { rush = false, weight = 1 } = {}) {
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
  const key = alg === 'ucs' ? (v) => d[v] : alg === 'greedy' ? dist : (v) => d[v] + ((weight * dist(v)) / vmax) * 60;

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
 * Search and walk back the route.
 * @param engine  a function with the same signature and result as `search` (JS or WASM)
 * @returns {{order, prevNode, prevEdge, ok:boolean, edges:object[], way:Array<[object, number]>,
 *            onRoute:Set<number>, km:number, min:number}}
 *   way: each route road with the node it is entered from
 */
export function run(g, alg, from, to, opts = {}, engine = search) {
  const { order, pn, pe } = engine(g, alg, from, to, opts);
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
  if (r.ok) {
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
