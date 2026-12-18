// Load the app's data and build both graphs outside the browser.
import { readFileSync } from 'node:fs';
import { buildSimplified, buildStreets } from '../src/core/graph.js';
import { attachNeural } from '../src/core/neural.js';

const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), 'utf8'));

export const DATA = read('../src/data/places.json');
export const STREETS = read('../src/data/streets.json');
export const NEURAL = read('../src/data/neural-heuristic.json');

export function loadGraphs() {
  return { simple: attachNeural(buildSimplified(DATA), NEURAL), real: attachNeural(buildStreets(STREETS, DATA), NEURAL) };
}

/** FNV-1a over 32-bit integers: a short fingerprint of a node sequence, easy to repeat in Python and Rust. */
export function fnv(list) {
  let h = 2166136261;
  for (const v of list) h = Math.imul(h ^ v, 16777619) >>> 0;
  return h;
}

/** Small seeded random generator (mulberry32), so fixture trips are the same on every run. */
export function rng(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
