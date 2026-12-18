// Road graphs in compressed sparse row (CSR) form, so searches touch flat typed arrays
// instead of objects.
import { km2, rad } from './geo.js';
import { prepareLandmarks } from './landmarks.js';
import { RUSH_CENTRE_PLACE, RUSH_RADIUS_KM, SIMPLE_DETOUR, START_PLACE, GOAL_PLACE } from './constants.js';

export * from './constants.js';

/**
 * Build a graph from node positions and roads.
 * @param {boolean} real  true for the OpenStreetMap streets, false for the simplified graph
 * @param {Array<[number, number]>} pos  [lat, lon] of every node
 * @param {Array<{a:number,b:number,km:number,v:number,one:boolean,geom:Array,jam:boolean,name?:number}>} edges
 *   roads; `v` is the speed in km/h, `one` marks a one-way road from a to b
 */
export function makeGraph(real, pos, edges) {
  const n = pos.length;
  const g = { real, pos, edges, n, vmax: Math.max(...edges.map((e) => e.v)), incs: [] };

  // The roads leaving node u are off[u] .. off[u+1]-1, in road order.
  const off = new Int32Array(n + 1);
  edges.forEach((e, i) => {
    e.i = i;
    e.t = (e.km / e.v) * 60; // minutes
    e.x = false; // blocked by the user
    off[e.a + 1]++;
    if (!e.one) off[e.b + 1]++;
  });
  for (let i = 0; i < n; i++) off[i + 1] += off[i];

  const fill = off.slice(0, n);
  const to = new Int32Array(off[n]);
  const ed = new Int32Array(off[n]);
  edges.forEach((e, i) => {
    let k = fill[e.a]++;
    to[k] = e.b;
    ed[k] = i;
    if (!e.one) {
      k = fill[e.b]++;
      to[k] = e.a;
      ed[k] = i;
    }
  });
  g.off = off;
  g.to = to;
  g.ed = ed;

  // The same roads seen backwards: the roads arriving at v are rOff[v] .. rOff[v+1]-1,
  // and rTo holds where each comes from. Backward searches (bidirectional A*, landmark
  // distances) walk these.
  const rOff = new Int32Array(n + 1);
  edges.forEach((e) => {
    rOff[e.b + 1]++;
    if (!e.one) rOff[e.a + 1]++;
  });
  for (let i = 0; i < n; i++) rOff[i + 1] += rOff[i];
  const rFill = rOff.slice(0, n);
  const rTo = new Int32Array(rOff[n]);
  const rEd = new Int32Array(rOff[n]);
  edges.forEach((e, i) => {
    let k = rFill[e.b]++;
    rTo[k] = e.a;
    rEd[k] = i;
    if (!e.one) {
      k = rFill[e.a]++;
      rTo[k] = e.b;
      rEd[k] = i;
    }
  });
  g.rOff = rOff;
  g.rTo = rTo;
  g.rEd = rEd;

  g.tm = Float64Array.from(edges, (e) => e.t);
  g.jam = Uint8Array.from(edges, (e) => (e.jam ? 1 : 0));
  g.lat = Float64Array.from(pos, (p) => p[0]);
  g.lon = Float64Array.from(pos, (p) => p[1]);
  g.cosl = Float64Array.from(pos, (p) => Math.cos(rad(p[0])));

  // Scratch space shared by searches, so a search allocates almost nothing.
  g.d = new Float64Array(n);
  g.cl = new Uint8Array(n);
  g.h = new Float64Array(n);
  g.h2 = new Float64Array(n);
  g.hk = new Float64Array(to.length + 2);
  g.hs = new Float64Array(to.length + 2);
  g.hv = new Int32Array(to.length + 2);
  g.q = new Int32Array(to.length + 2);
  return g;
}

/** Closest node to a [lat, lon] point (flat-earth distance, fine at city scale). */
export function nearestNode(g, p) {
  let best = 0;
  let bd = Infinity;
  const c = Math.cos(rad(p[0]));
  g.pos.forEach((q, i) => {
    const d = (q[0] - p[0]) ** 2 + ((q[1] - p[1]) * c) ** 2;
    if (d < bd) {
      bd = d;
      best = i;
    }
  });
  return best;
}

/** The 21-place teaching graph. `data` is src/data/places.json. */
export function buildSimplified(data) {
  const P = data.places;
  const core = new Set(data.core);
  const g = makeGraph(
    false,
    P.map((p) => [p.lat, p.lon]),
    data.roads.map(([a, b, k]) => {
      const geom = [
        [P[a].lat, P[a].lon],
        [P[b].lat, P[b].lon],
      ];
      return { a, b, km: km2(geom[0], geom[1]) * SIMPLE_DETOUR, v: data.speeds[k], one: false, geom, jam: core.has(a) && core.has(b) };
    }),
  );
  return attachPlaces(g, data);
}

/**
 * Real streets from the compact OpenStreetMap export (src/data/streets.json):
 *   n:     flat [lat*1e5, lon*1e5, ...] per node
 *   e:     [a, b, metres, km/h, oneway, nameId, dLat, dLon, dLat, dLon, ...]
 *          where the deltas (in 1e-5 degrees) trace the road's shape between a and b
 *   names: [[Georgian, English], ...] indexed by nameId
 * Rush hour slows every road whose midpoint is within 2.5 km of Freedom Square.
 */
export function buildStreets(streets, data) {
  const pos = [];
  for (let i = 0; i < streets.n.length; i += 2) pos.push([streets.n[i] / 1e5, streets.n[i + 1] / 1e5]);
  const c = data.places[RUSH_CENTRE_PLACE];
  const centre = [c.lat, c.lon];
  const g = makeGraph(
    true,
    pos,
    streets.e.map((r) => {
      const [a, b, m, v, one, name] = r;
      const geom = [pos[a]];
      let la = Math.round(pos[a][0] * 1e5);
      let lo = Math.round(pos[a][1] * 1e5);
      for (let i = 6; i < r.length; i += 2) {
        la += r[i];
        lo += r[i + 1];
        geom.push([la / 1e5, lo / 1e5]);
      }
      geom.push(pos[b]);
      const mid = [(pos[a][0] + pos[b][0]) / 2, (pos[a][1] + pos[b][1]) / 2];
      return { a, b, km: m / 1000, v, one: !!one, geom, name, jam: km2(mid, centre) < RUSH_RADIUS_KM };
    }),
  );
  g.names = streets.names;
  return attachPlaces(g, data);
}

// Named places, ambulance stations and the default trip, as node ids of this graph.
function attachPlaces(g, data) {
  g.places = data.places.map((p, i) => (g.real ? nearestNode(g, [p.lat, p.lon]) : i));
  g.pidx = new Map(g.places.map((n, i) => [n, i]));
  g.st = data.stations.map((i) => g.places[i]);
  g.s = g.places[START_PLACE];
  g.t = g.places[GOAL_PLACE];
  prepareLandmarks(g, g.real ? 8 : 4);
  return g;
}
