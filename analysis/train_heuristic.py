"""Train the neural A* estimate and write src/data/neural-heuristic.json.

    python analysis/train_heuristic.py            # about a minute on a laptop

The network sees six numbers about a junction v and the goal t:
    straight-line km, the straight-line time at top speed (a guaranteed lower bound),
    and the latitude and longitude of both
and predicts how many minutes the real fastest trip takes *on top of* that lower bound. It
never sees the landmark tables: the point is to see how much of the city's shape (the river,
the hills, one-way streets) it can learn from coordinates alone.
Training data is exact: one backwards Dijkstra from each training goal gives the true time
from every junction, so 600 goals give 1.4 million examples.

The loss is a pinball (quantile) loss at QUANTILE: with 0.5 the network guesses the median
extra time; lower values make it guess low more often, so A* misses the fastest route less
often. On unseen goals (12 epochs, 32x32): 0.1 searched 284 junctions and found the exact
fastest route 71% of the time; 0.35 searched 302 and found it 49% of the time.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tbilisi_router import load_graphs, run  # noqa: E402
from tbilisi_router.geo import EARTH_DIAMETER_KM  # noqa: E402
from tbilisi_router.landmarks import dijkstra  # noqa: E402

OUT = ROOT / "src" / "data" / "neural-heuristic.json"
HIDDEN = (32, 32)
QUANTILE = 0.1
# Feed the landmark bound in as well? Tried: ALT's bound is already so tight on Tbilisi that
# the network's corrections only add noise (it searched slightly more than plain ALT). So the
# network gets coordinates only, and has to learn the city's shape by itself.
USE_LANDMARKS = False


def features(g, t: int, nodes: np.ndarray) -> np.ndarray:
    """The six inputs for every junction in `nodes` towards goal t (same maths as neural.js)."""
    lat = np.asarray(g.lat)
    lon = np.asarray(g.lon)
    cosl = np.asarray(g.cosl)
    dl = np.radians(lat[t] - lat[nodes])
    dn = np.radians(lon[t] - lon[nodes])
    km = EARTH_DIAMETER_KM * np.arcsin(np.sqrt(np.sin(dl / 2) ** 2 + cosl[nodes] * cosl[t] * np.sin(dn / 2) ** 2))
    geo_min = km / g.vmax * 60
    frm = np.asarray(g.lm_from)
    to = np.asarray(g.lm_to)
    with np.errstate(invalid="ignore"):
        alt = np.nanmax(np.concatenate([frm[:, [t]] - frm[:, nodes], to[:, nodes] - to[:, [t]]]), axis=0)
    lower = np.maximum(np.maximum(geo_min, np.nan_to_num(alt, nan=0.0)), 0)
    base = lower if USE_LANDMARKS else geo_min
    return np.stack([km, base, lat[nodes], lon[nodes], np.full(len(nodes), lat[t]), np.full(len(nodes), lon[t])], axis=1)


def dataset(g, goals):
    X, Y = [], []
    nodes = np.arange(g.n)
    for t in goals:
        true = np.asarray(dijkstra(g, [t], reverse=True, blocks=False))
        x = features(g, t, nodes)
        ok = np.isfinite(true)
        X.append(x[ok])
        Y.append(true[ok] - x[ok, 1])  # extra minutes above the lower bound
    return np.concatenate(X), np.concatenate(Y)


class MLP:
    def __init__(self, sizes, rng):
        self.W = [rng.normal(0, np.sqrt(2 / a), (b, a)) for a, b in zip(sizes[:-1], sizes[1:], strict=True)]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.m = [np.zeros_like(p) for p in self.W + self.b]
        self.v = [np.zeros_like(p) for p in self.W + self.b]
        self.step = 0

    def forward(self, x):
        acts = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b, strict=True)):
            z = acts[-1] @ W.T + b
            acts.append(z if i == len(self.W) - 1 else np.maximum(z, 0))
        return acts

    def train_step(self, x, y, lr):
        acts = self.forward(x)
        pred = acts[-1][:, 0]
        err = y - pred
        # pinball loss gradient: -q where we guessed low, (1-q) where we guessed high
        grad = np.where(err > 0, -QUANTILE, 1 - QUANTILE)[:, None] / len(y)
        gW, gb = [], []
        for i in reversed(range(len(self.W))):
            gW.insert(0, grad.T @ acts[i])
            gb.insert(0, grad.sum(0))
            if i:
                grad = (grad @ self.W[i]) * (acts[i] > 0)
        self.step += 1
        for j, (p, gp) in enumerate(zip(self.W + self.b, gW + gb, strict=True)):  # Adam
            self.m[j] = 0.9 * self.m[j] + 0.1 * gp
            self.v[j] = 0.999 * self.v[j] + 0.001 * gp * gp
            mh = self.m[j] / (1 - 0.9**self.step)
            vh = self.v[j] / (1 - 0.999**self.step)
            p -= lr * mh / (np.sqrt(vh) + 1e-8)
        return float(np.mean(np.maximum(QUANTILE * err, (QUANTILE - 1) * err)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--goals", type=int, default=600, help="training goals (each gives every junction as an example)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)

    g = load_graphs(neural=False)["real"]
    rnd = random.Random(args.seed)
    goals = rnd.sample(range(g.n), args.goals + 150)
    train_goals, test_goals = goals[: args.goals], goals[args.goals :]
    t0 = time.time()
    X, Y = dataset(g, train_goals)
    Xt, Yt = dataset(g, test_goals)
    print(f"{len(X):,} training examples, {len(Xt):,} test examples ({time.time() - t0:.0f} s)")

    mean, std = X.mean(0), X.std(0)
    scale = float(Y.std())
    norm = lambda a: (a - mean) / std  # noqa: E731
    rng = np.random.default_rng(args.seed)
    net = MLP((X.shape[1], *HIDDEN, 1), rng)
    for epoch in range(args.epochs):
        lr = 2e-3 * (0.75**epoch)
        idx = rng.permutation(len(X))
        losses = [net.train_step(norm(X[b]), Y[b] / scale, lr) for b in np.array_split(idx, len(idx) // 1024)]
        pred = np.maximum(net.forward(norm(Xt))[-1][:, 0] * scale, 0)
        print(f"epoch {epoch + 1:2d}  loss {np.mean(losses):.4f}  test: mean error {np.mean(np.abs(pred - Yt)):.2f} min, guesses too high {np.mean(pred > Yt + 1e-9):.0%}")

    model = {
        "about": "Neural A* estimate for Tbilisi Smart Router. Generated by analysis/train_heuristic.py; see src/core/neural.js.",
        "inputs": ["km", "lower_bound_min", "lat_v", "lon_v", "lat_t", "lon_t"],
        "quantile": QUANTILE,
        "base": "landmarks" if USE_LANDMARKS else "straight_line",
        "mean": [round(float(x), 9) for x in mean],
        "std": [round(float(x), 9) for x in std],
        "layers": [{"W": [[round(float(w), 7) for w in row] for row in W], "b": [round(float(x), 7) for x in b]} for W, b in zip(net.W, net.b, strict=True)],
        "output_scale": round(scale, 7),
    }
    OUT.write_text(json.dumps(model, separators=(",", ":")) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.1f} KB)")

    # how it searches, on trips towards goals it never trained on
    g.neural = model
    trips = [(rnd.randrange(g.n), t) for t in test_goals]
    exp_n = exp_a = exp_l = 0
    exact = 0
    extra = []
    for s, t in trips:
        u = run(g, "ucs", s, t)
        nr = run(g, "neural", s, t)
        exp_n += nr.expanded
        exp_a += run(g, "astar", s, t).expanded
        exp_l += run(g, "alt", s, t).expanded
        exact += abs(nr.min - u.min) < 1e-9
        extra.append((nr.min / u.min - 1) * 100 if u.min else 0)
    k = len(trips)
    print(
        f"unseen goals: A* {exp_a / k:.0f}, ALT {exp_l / k:.0f}, Neural A* {exp_n / k:.0f} junctions searched; "
        f"Neural found the fastest route {exact / k:.0%} of the time, {np.mean(extra):.2f}% slower on average"
    )


if __name__ == "__main__":
    main()
