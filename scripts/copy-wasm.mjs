// Copy the compiled Rust engine to public/, where Vite serves it as ./search.wasm.
import { copyFileSync, mkdirSync, statSync } from 'node:fs';

const from = new URL('../wasm-core/target/wasm32-unknown-unknown/release/tbilisi_router_core.wasm', import.meta.url);
const to = new URL('../public/search.wasm', import.meta.url);
mkdirSync(new URL('../public/', import.meta.url), { recursive: true });
copyFileSync(from, to);
console.log(`public/search.wasm (${(statSync(to).size / 1024).toFixed(1)} KB)`);
