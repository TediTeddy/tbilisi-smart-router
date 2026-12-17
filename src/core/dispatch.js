// Ambulance dispatch: each emergency gets at most one station and each station sends one
// ambulance. M[k][st] is the A* route from station st to emergency k.
// A plan is better if it reaches more emergencies, then if its total time is smaller.

export const better = (a, b) => !b || a.served > b.served || (a.served === b.served && a.total < b.total - 1e-9);

export function score(pick, M) {
  let served = 0;
  let total = 0;
  pick.forEach((st, k) => {
    if (st != null) {
      served++;
      total += M[k][st].min;
    }
  });
  return { pick: pick.slice(), served, total };
}

/** Answer emergencies in click order, each with the fastest station still free. */
export function greedyPlan(M, stations) {
  const used = new Set();
  const pick = M.map((row) => {
    let b = null;
    for (const st of stations) if (!used.has(st) && row[st].ok && (b == null || row[st].min < row[b].min)) b = st;
    if (b != null) used.add(b);
    return b;
  });
  return score(pick, M);
}

/** Try every assignment (at most 4 emergencies × 6 stations, so a few thousand plans). */
export function optimalPlan(M, stations) {
  let best = null;
  const cur = [];
  const used = new Set();
  (function go(k) {
    if (k === M.length) {
      const c = score(cur, M);
      if (better(c, best)) best = c;
      return;
    }
    for (const st of stations) {
      if (used.has(st) || !M[k][st].ok) continue;
      used.add(st);
      cur.push(st);
      go(k + 1);
      cur.pop();
      used.delete(st);
    }
    cur.push(null); // leave this emergency unanswered
    go(k + 1);
    cur.pop();
  })(0);
  return best;
}
