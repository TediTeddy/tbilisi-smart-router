"""Shortest-time trees and ALT landmarks, ported from src/core/landmarks.js.

For any landmark L the triangle inequality gives
    time(v -> t) >= time(L -> t) - time(L -> v)   and   time(v -> t) >= time(v -> L) - time(t -> L)
and the largest of these is a lower bound A* can use. The tables use normal times; rush
hour and blocked roads only make trips slower, so the bounds stay valid.
"""

from __future__ import annotations

import heapq
import math

from .graph import RUSH_FACTOR, Graph


def dijkstra(g: Graph, sources, reverse: bool = False, rush: bool = False, blocks: bool = True) -> list[float]:
    """Fastest minutes from any source to every node (or, reversed, from every node to the nearest source)."""
    d = [math.inf] * g.n
    done = [False] * g.n
    off, to, ed = (g.r_off, g.r_to, g.r_ed) if reverse else (g.off, g.to, g.ed)
    edges = g.edges
    heap: list[tuple[float, int, int]] = []
    seq = 0
    for s in sources:
        d[s] = 0.0
        heapq.heappush(heap, (0.0, seq, s))
        seq += 1
    while heap:
        u = heapq.heappop(heap)[2]
        if done[u]:
            continue
        done[u] = True
        du = d[u]
        for k in range(off[u], off[u + 1]):
            i = ed[k]
            e = edges[i]
            if blocks and e.blocked:
                continue
            v = to[k]
            nd = du + e.t * (RUSH_FACTOR if rush and e.jam else 1)
            if nd < d[v]:
                d[v] = nd
                heapq.heappush(heap, (nd, seq, v))
                seq += 1
    return d


def _argmax(a: list[float]) -> int:
    best, bv = 0, -1.0
    for i, x in enumerate(a):
        if x > bv and x < math.inf:
            bv, best = x, i
    return best


def prepare_landmarks(g: Graph, k: int) -> Graph:
    """Farthest-point landmarks from node 0; stores time(L -> v) and time(v -> L) per landmark."""
    k = min(k, g.n)
    g.landmarks, g.lm_from, g.lm_to = [], [], []
    nearest = [math.inf] * g.n
    nxt = _argmax(dijkstra(g, [0], blocks=False))
    for _ in range(k):
        L = nxt
        g.landmarks.append(L)
        frm = dijkstra(g, [L], blocks=False)
        g.lm_from.append(frm)
        g.lm_to.append(dijkstra(g, [L], reverse=True, blocks=False))
        nearest = [min(a, b) for a, b in zip(nearest, frm, strict=True)]
        nxt = _argmax(nearest)
    return g


def _gt(a: float, h: float) -> bool:
    return a > h  # NaN (inf - inf) compares false, as in JS


def alt_to_target(g: Graph, v: int, t: int) -> float:
    h = 0.0
    for frm, to in zip(g.lm_from, g.lm_to, strict=True):
        a = frm[t] - frm[v] if not (math.isinf(frm[t]) and math.isinf(frm[v])) else math.nan
        b = to[v] - to[t] if not (math.isinf(to[v]) and math.isinf(to[t])) else math.nan
        if _gt(a, h):
            h = a
        if _gt(b, h):
            h = b
    return h


def alt_from_source(g: Graph, s: int, v: int) -> float:
    h = 0.0
    for frm, to in zip(g.lm_from, g.lm_to, strict=True):
        a = frm[v] - frm[s] if not (math.isinf(frm[v]) and math.isinf(frm[s])) else math.nan
        b = to[s] - to[v] if not (math.isinf(to[s]) and math.isinf(to[v])) else math.nan
        if _gt(a, h):
            h = a
        if _gt(b, h):
            h = b
    return h
