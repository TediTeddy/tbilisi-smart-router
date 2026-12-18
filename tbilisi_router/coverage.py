"""Ambulance coverage and best new station, ported from src/core/coverage.js."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .graph import Graph
from .landmarks import dijkstra

TARGET_MINUTES = 8


@dataclass
class Coverage:
    mean: float
    within: float  # share of all junctions reached within TARGET_MINUTES
    worst: int
    reached: int


def coverage(g: Graph, stations, rush: bool = False) -> list[float]:
    """Minutes from the nearest station to every junction."""
    return dijkstra(g, stations, rush=rush)


def coverage_stats(times: list[float], target: float = TARGET_MINUTES) -> Coverage:
    finite = [(x, v) for v, x in enumerate(times) if x < math.inf]
    if not finite:
        return Coverage(math.inf, 0.0, -1, 0)
    worst = max(finite, key=lambda p: (p[0], -p[1]))[1]
    return Coverage(sum(x for x, _ in finite) / len(finite), sum(x <= target for x, _ in finite) / len(times), worst, len(finite))


def best_new_station(g: Graph, stations, rush: bool = False):
    """Try a new station at every junction; returns (node, before, after, times_after)."""
    now = coverage(g, stations, rush)
    best = None
    for c in range(g.n):
        if c in stations:
            continue
        d = dijkstra(g, [c], rush=rush)
        total, n = 0.0, 0
        for x, y in zip(d, now, strict=True):
            m = x if x < y else y
            if m < math.inf:
                total += m
                n += 1
        if best is None or n > best[1] or (n == best[1] and total < best[2] - 1e-9):
            best = (c, n, total)
    after = coverage(g, [*stations, best[0]], rush)
    return best[0], coverage_stats(now), coverage_stats(after), after
