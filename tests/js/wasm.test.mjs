// The compiled Rust engine, driven through the same glue the browser uses, must reproduce
// the JavaScript engine exactly. Skipped when public/search.wasm has not been built.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { loadGraphs } from '../../scripts/data.mjs';
import { ALGORITHMS, search, run } from '../../src/core/search.js';
import { createWasmEngine } from '../../src/engines/wasm.js';

const wasmFile = new URL('../../public/search.wasm', import.meta.url);
const skip = !existsSync(wasmFile) && 'run `npm run build:wasm` first';

test('the Rust engine matches the JS engine on every fixture trip', { skip }, async () => {
  const graphs = loadGraphs();
  const engine = await createWasmEngine(readFileSync(wasmFile), Object.values(graphs));
  const fixture = JSON.parse(readFileSync(new URL('../fixtures/parity.json', import.meta.url), 'utf8'));
  for (const c of fixture.cases) {
    const g = graphs[c.graph];
    for (const i of c.blocked) g.edges[i].x = true;
    const opts = { rush: c.rush, weight: c.weight };
    const js = search(g, c.alg, c.s, c.t, opts);
    const rs = engine(g, c.alg, c.s, c.t, opts);
    for (const i of c.blocked) g.edges[i].x = false;
    assert.deepEqual(rs.order, js.order, `${c.graph} ${c.alg} ${c.s}->${c.t}`);
    assert.deepEqual(rs.pn, js.pn);
    assert.deepEqual(rs.pe, js.pe);
  }
});

test('routes from the Rust engine are identical, including total minutes', { skip }, async () => {
  const graphs = loadGraphs();
  const engine = await createWasmEngine(readFileSync(wasmFile), Object.values(graphs));
  const g = graphs.real;
  for (const alg of ALGORITHMS) {
    for (const rush of [false, true]) {
      const a = run(g, alg, g.s, g.t, { rush });
      const b = run(g, alg, g.s, g.t, { rush }, engine);
      assert.equal(b.min, a.min);
      assert.equal(b.km, a.km);
      assert.deepEqual(
        b.edges.map((e) => e.i),
        a.edges.map((e) => e.i),
      );
    }
  }
});
