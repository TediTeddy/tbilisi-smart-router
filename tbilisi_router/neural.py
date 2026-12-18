"""The learned A* estimate, ported from src/core/neural.js (same arithmetic, same order)."""

from __future__ import annotations

import json
from pathlib import Path

from .graph import DATA_DIR, Graph

MODEL_PATH = DATA_DIR / "neural-heuristic.json"


def load_model(path: Path | None = None) -> dict:
    return json.loads((path or MODEL_PATH).read_text(encoding="utf-8"))


def attach_neural(g: Graph, model: dict) -> Graph:
    g.neural = model
    return g


def neural_estimate(g: Graph, v: int, t: int, km: float, lower: float) -> float:
    m = g.neural
    x = (km, lower, g.lat[v], g.lon[v], g.lat[t], g.lon[t])
    a = [(xi - mu) / sd for xi, mu, sd in zip(x, m["mean"], m["std"], strict=True)]
    layers = m["layers"]
    for li, layer in enumerate(layers):
        last = li == len(layers) - 1
        out = []
        for row, bj in zip(layer["W"], layer["b"], strict=True):
            s = bj
            for w, ai in zip(row, a, strict=True):
                s += w * ai
            out.append(s if last or s > 0 else 0.0)
        a = out
    extra = a[0] * m["output_scale"]
    return lower + (extra if extra > 0 else 0.0)
