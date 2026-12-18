// Shortest-time trees and ALT landmarks.
//
// ALT ("A*, Landmarks, Triangle inequality") picks a few far-apart junctions and stores the
// fastest time from and to each of them. For any landmark L the triangle inequality gives
//   time(v → t) >= time(L → t) - time(L → v)   and   time(v → t) >= time(v → L) - time(t → L)
// so the largest of these is a lower bound A* can use. It knows about rivers, hills and
// one-way streets, which the straight-line estimate does not, so A* searches far less.
//
// The tables are built once, with normal (no rush hour, nothing blocked) times. Rush hour and
// blocked roads only make trips slower, so the bounds stay valid lower bounds.
import { MinHeap } from './heap.js';
import { RUSH_FACTOR } from './constants.js';

/**
 * Fastest time in minutes from any of `sources` to every node (or, with reverse, from every
 * node to the nearest source). Unreachable nodes get Infinity.
 */
export function dijkstra(g, sources, { reverse = false, rush = false, blocks = true } = {}) {
  const n = g.n;
  const d = new Float64Array(n).fill(Infinity);
  const done = new Uint8Array(n);
  const off = reverse ? g.rOff : g.off;
  const to = reverse ? g.rTo : g.to;
  const ed = reverse ? g.rEd : g.ed;
  const { tm, jam, edges } = g;
  const heap = new MinHeap();
  for (const s of sources) {
    d[s] = 0;
    heap.push(0, s);
  }
  while (heap.size) {
    const u = heap.pop();
    if (done[u]) continue;
    done[u] = 1;
    const du = d[u];
    for (let k = off[u], z = off[u + 1]; k < z; k++) {
      const i = ed[k];
      if (blocks && edges[i].x) continue;
      const v = to[k];
      const nd = du + tm[i] * (rush && jam[i] ? RUSH_FACTOR : 1);
      if (nd < d[v]) {
        d[v] = nd;
        heap.push(nd, v);
      }
    }
  }
  return d;
}

/**
 * Choose `k` landmarks far apart from each other ("farthest point" selection, starting from
 * node 0) and store, per landmark L, time(L → v) in g.lmFrom and time(v → L) in g.lmTo.
 */
export function prepareLandmarks(g, k) {
  const n = g.n;
  k = Math.min(k, n);
  g.lmK = k;
  g.landmarks = [];
  g.lmFrom = new Float64Array(k * n);
  g.lmTo = new Float64Array(k * n);
  const opts = { blocks: false };
  const nearest = new Float64Array(n).fill(Infinity); // time from the closest chosen landmark
  let next = argmax(dijkstra(g, [0], opts));
  for (let j = 0; j < k; j++) {
    const L = next;
    g.landmarks.push(L);
    const from = dijkstra(g, [L], opts);
    g.lmFrom.set(from, j * n);
    g.lmTo.set(dijkstra(g, [L], { ...opts, reverse: true }), j * n);
    for (let v = 0; v < n; v++) if (from[v] < nearest[v]) nearest[v] = from[v];
    next = argmax(nearest);
  }
  return g;
}

// index of the largest finite value (the first one on ties)
function argmax(a) {
  let best = 0;
  let bv = -1;
  for (let i = 0; i < a.length; i++)
    if (a[i] > bv && a[i] < Infinity) {
      bv = a[i];
      best = i;
    }
  return best;
}

/** Landmark lower bound on the minutes from v to t. */
export function altToTarget(g, v, t) {
  const { lmK, lmFrom, lmTo, n } = g;
  let h = 0;
  for (let j = 0, o = 0; j < lmK; j++, o += n) {
    const a = lmFrom[o + t] - lmFrom[o + v];
    const b = lmTo[o + v] - lmTo[o + t];
    if (a > h) h = a;
    if (b > h) h = b;
  }
  return h;
}

/** Landmark lower bound on the minutes from s to v. */
export function altFromSource(g, s, v) {
  const { lmK, lmFrom, lmTo, n } = g;
  let h = 0;
  for (let j = 0, o = 0; j < lmK; j++, o += n) {
    const a = lmFrom[o + v] - lmFrom[o + s];
    const b = lmTo[o + s] - lmTo[o + v];
    if (a > h) h = a;
    if (b > h) h = b;
  }
  return h;
}
