// Ambulance coverage: how many minutes the nearest ambulance needs to reach every junction,
// and where one more station would help most.
import { dijkstra } from './landmarks.js';
import { TARGET_MINUTES } from './constants.js';

/** Minutes from the nearest station to every junction (Infinity if none can reach it). */
export function coverage(g, stations, { rush = false } = {}) {
  return dijkstra(g, stations, { rush });
}

/** Average minutes, share reached within the target time, and the worst-served junction. */
export function coverageStats(times, target = TARGET_MINUTES) {
  let sum = 0;
  let n = 0;
  let within = 0;
  let worst = -1;
  for (let v = 0; v < times.length; v++) {
    const x = times[v];
    if (x === Infinity) continue;
    sum += x;
    n++;
    if (x <= target) within++;
    if (worst < 0 || x > times[worst]) worst = v;
  }
  return { mean: n ? sum / n : Infinity, within: n ? within / times.length : 0, worst, reached: n };
}

/**
 * Try a new station at every junction and keep the one that lowers the average response time
 * the most (exhaustive: no guessing, every junction is checked). A generator, so the page can
 * show progress between chunks: it yields {done, total, best} and returns the final result.
 */
export function* bestNewStation(g, stations, { rush = false, chunk = 60 } = {}) {
  const now = coverage(g, stations, { rush });
  const before = coverageStats(now);
  let best = null;
  for (let c = 0; c < g.n; c++) {
    if (stations.includes(c)) continue;
    const d = dijkstra(g, [c], { rush });
    let sum = 0;
    let n = 0;
    for (let v = 0; v < g.n; v++) {
      const x = d[v] < now[v] ? d[v] : now[v];
      if (x < Infinity) {
        sum += x;
        n++;
      }
    }
    // more junctions reached first, then the lower average
    if (!best || n > best.n || (n === best.n && sum < best.sum - 1e-9)) best = { node: c, n, sum };
    if (c % chunk === chunk - 1) yield { done: c + 1, total: g.n, best: best.node };
  }
  const after = coverage(g, [...stations, best.node], { rush });
  return { node: best.node, before, after: coverageStats(after), times: after };
}
