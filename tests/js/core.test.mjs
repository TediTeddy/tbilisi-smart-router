import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { loadGraphs, fnv } from '../../scripts/data.mjs';
import { ALGORITHMS, OPTIMAL, run } from '../../src/core/search.js';
import { dijkstra, altToTarget } from '../../src/core/landmarks.js';
import { greedyPlan, optimalPlan } from '../../src/core/dispatch.js';

const graphs = loadGraphs();
const fixture = JSON.parse(readFileSync(new URL('../fixtures/parity.json', import.meta.url), 'utf8'));

function withBlocked(g, blocked, f) {
  for (const i of blocked) g.edges[i].x = true;
  try {
    return f();
  } finally {
    for (const i of blocked) g.edges[i].x = false;
  }
}

test('the JS core still matches the recorded fixture', () => {
  for (const c of fixture.cases) {
    const g = graphs[c.graph];
    const r = withBlocked(g, c.blocked, () => run(g, c.alg, c.s, c.t, { rush: c.rush, weight: c.weight }));
    assert.equal(r.order.length, c.expanded, `${c.graph} ${c.alg} ${c.s}->${c.t}`);
    assert.equal(fnv(r.order), c.order_fnv);
    assert.equal(r.ok, c.ok);
    assert.equal(r.min, c.min);
  }
});

test('UCS, A* (weight <= 1), ALT and Bi-A* always find equally fast routes', () => {
  for (const c of fixture.cases.filter((c) => c.alg === 'ucs')) {
    const twins = fixture.cases.filter(
      (d) =>
        OPTIMAL.includes(d.alg) &&
        d.graph === c.graph &&
        d.s === c.s &&
        d.t === c.t &&
        d.rush === c.rush &&
        String(d.blocked) === String(c.blocked) &&
        (d.alg !== 'astar' || d.weight <= 1),
    );
    assert.ok(twins.length >= 3);
    for (const d of twins) {
      assert.equal(d.ok, c.ok);
      assert.ok(Math.abs(d.min - c.min) < 1e-9, `${d.alg} ${c.s}->${c.t}`);
    }
  }
});

test('the landmark bound never overstates the real time', () => {
  const g = graphs.real;
  for (const t of [g.t, 5, 900, 2000]) {
    const truth = dijkstra(g, [t], { reverse: true });
    for (let v = 0; v < g.n; v++) assert.ok(altToTarget(g, v, t) <= truth[v] + 1e-9);
  }
});

test('ALT and Bi-A* search far less than plain A*', () => {
  const g = graphs.real;
  const n = (alg) => run(g, alg, g.s, g.t).order.length;
  assert.ok(n('alt') < n('astar') / 2);
  assert.ok(n('bidir') < n('astar') / 2);
});

test('A* with weight 0 expands exactly what UCS expands', () => {
  const g = graphs.real;
  const a = run(g, 'astar', g.s, g.t, { weight: 0 });
  const u = run(g, 'ucs', g.s, g.t);
  assert.deepEqual(a.order, u.order);
});

test('every algorithm returns a connected route from s to t', () => {
  const g = graphs.real;
  for (const alg of ALGORITHMS) {
    const r = run(g, alg, g.s, g.t);
    assert.ok(r.ok);
    let at = g.s;
    for (const [e, from] of r.way) {
      assert.equal(from, at);
      assert.ok(e.a === from || (!e.one && e.b === from), 'one-way road driven backwards');
      at = e.a === from ? e.b : e.a;
    }
    assert.equal(at, g.t);
  }
});

test('the optimal dispatch plan is never worse than click order', () => {
  for (const d of fixture.dispatch) {
    assert.ok(d.opt.served >= d.greedy.served);
    if (d.opt.served === d.greedy.served) assert.ok(d.opt.total <= d.greedy.total + 1e-9);
  }
  const g = graphs.real;
  const incs = [g.places[17], g.places[6], g.places[12]];
  const M = incs.map((i) => Object.fromEntries(g.st.map((st) => [st, run(g, 'astar', st, i)])));
  assert.ok(optimalPlan(M, g.st).total <= greedyPlan(M, g.st).total + 1e-9);
});
