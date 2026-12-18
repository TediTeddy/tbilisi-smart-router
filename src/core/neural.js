// A learned A* estimate. A small neural network (trained by analysis/train_heuristic.py)
// looks at a junction and the goal and guesses how many minutes the trip really takes.
//
// It starts from a guaranteed lower bound (the straight line at top speed) and adds the extra
// time it expects, learned from the junctions' coordinates alone: it has to discover the
// river, the hills and the one-way streets by itself. A guess can come out too high, so
// "Neural A*" may miss the fastest route: it trades a little route quality for much less
// searching, like A* with a weight above 1, but learned. See analysis/train_heuristic.py.

/** Attach a model loaded from src/data/neural-heuristic.json to a graph. */
export function attachNeural(g, model) {
  g.neural = {
    mean: Float64Array.from(model.mean),
    std: Float64Array.from(model.std),
    layers: model.layers.map((l) => ({ W: l.W.map((row) => Float64Array.from(row)), b: Float64Array.from(l.b) })),
    scale: model.output_scale,
    landmarks: model.base === 'landmarks', // which lower bound the network was trained on top of
    x: new Float64Array(model.mean.length),
  };
  return g;
}

/**
 * The network's guess, in minutes, for the trip from v to t.
 * @param km     straight-line km from v to t
 * @param lower  the guaranteed lower bound the model was trained on top of, in minutes
 */
export function neuralEstimate(g, v, t, km, lower) {
  const m = g.neural;
  const x = m.x;
  // features, in the order the training script uses
  x[0] = km;
  x[1] = lower;
  x[2] = g.lat[v];
  x[3] = g.lon[v];
  x[4] = g.lat[t];
  x[5] = g.lon[t];
  let a = new Float64Array(x.length);
  for (let i = 0; i < x.length; i++) a[i] = (x[i] - m.mean[i]) / m.std[i];
  for (let l = 0; l < m.layers.length; l++) {
    const { W, b } = m.layers[l];
    const out = new Float64Array(b.length);
    const last = l === m.layers.length - 1;
    for (let j = 0; j < b.length; j++) {
      const row = W[j];
      let s = b[j];
      for (let i = 0; i < row.length; i++) s += row[i] * a[i];
      out[j] = last || s > 0 ? s : 0; // ReLU on hidden layers
    }
    a = out;
  }
  const extra = a[0] * m.scale;
  return lower + (extra > 0 ? extra : 0);
}
