// The "Rust · WASM" engine: wasm-core/src/lib.rs compiled to WebAssembly.
// It has the same signature and gives the same results as search() in src/core/search.js.
//
// Each graph's arrays are copied into WASM memory once. Before a search only the blocked
// flags are refreshed; afterwards the expansion order and route links are copied back out.
// Views on WASM memory are made fresh after every call, because memory can grow.

import { search } from '../core/search.js';

// The Rust engine has the five classic algorithms; ALT, Bi-A* and Neural A* run in JavaScript.
const ALG = { bfs: 0, dfs: 1, ucs: 2, greedy: 3, astar: 4 };
export const WASM_ALGORITHMS = Object.keys(ALG);
const FIELD = { off: 0, to: 1, ed: 2, tm: 3, jam: 4, blocked: 5, lat: 6, lon: 7, cosl: 8 };

/** Build a search engine from the module's bytes and upload the given graphs. */
export async function createWasmEngine(bytes, graphs) {
  // Rust calls back into JavaScript's own Math.sin and Math.asin, so the A* estimate is
  // bit-for-bit the JS one and equal keys break ties the same way.
  const { instance } = await WebAssembly.instantiate(bytes, { env: { js_sin: Math.sin, js_asin: Math.asin } });
  const ex = instance.exports;
  const mem = ex.memory;
  const ids = new Map();

  for (const g of graphs) {
    const id = ex.graph_new(g.n, g.to.length, g.edges.length);
    const put = (field, Type, src) => new Type(mem.buffer, ex.graph_field(id, FIELD[field]), src.length).set(src);
    put('off', Int32Array, g.off);
    put('to', Int32Array, g.to);
    put('ed', Int32Array, g.ed);
    put('tm', Float64Array, g.tm);
    put('jam', Uint8Array, g.jam);
    put('lat', Float64Array, g.lat);
    put('lon', Float64Array, g.lon);
    put('cosl', Float64Array, g.cosl);
    ex.graph_set_vmax(id, g.vmax);
    ids.set(g, id);
  }

  return function wasmSearch(g, alg, s, t, { rush = false, weight = 1 } = {}) {
    if (!(alg in ALG)) return search(g, alg, s, t, { rush, weight });
    const id = ids.get(g);
    if (id === undefined) throw new Error('graph was not uploaded to the WASM engine');
    const blocked = new Uint8Array(mem.buffer, ex.graph_field(id, FIELD.blocked), g.edges.length);
    for (let i = 0; i < blocked.length; i++) blocked[i] = g.edges[i].x ? 1 : 0;
    const len = ex.run_search(id, ALG[alg], s, t, rush ? 1 : 0, weight);
    return {
      order: Array.from(new Int32Array(mem.buffer, ex.result_field(id, 0), len)),
      pn: new Int32Array(mem.buffer, ex.result_field(id, 1), g.n).slice(),
      pe: new Int32Array(mem.buffer, ex.result_field(id, 2), g.n).slice(),
    };
  };
}

/** In the browser: fetch search.wasm next to the page. Resolves to null if it is missing. */
export async function loadWasmEngine(graphs) {
  try {
    const base = (import.meta.env && import.meta.env.BASE_URL) || './';
    const res = await fetch(new URL(base + 'search.wasm', document.baseURI));
    if (!res.ok) return null;
    return await createWasmEngine(await res.arrayBuffer(), graphs);
  } catch (err) {
    console.info('Rust engine not available, using JavaScript only:', err.message);
    return null;
  }
}
