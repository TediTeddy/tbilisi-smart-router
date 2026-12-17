"""The five search algorithms, a line-for-line port of src/core/search.js.

UCS, Greedy and A* share one priority-queue loop and differ only in the key a node is
queued with:
    UCS     f(v) = g(v)                    minutes so far
    Greedy  f(v) = h(v)                    straight-line km to the goal
    A*      f(v) = g(v) + w * h(v) / vmax  (minutes at the fastest speed in the graph)
Ties are broken first-in, first-out, as in the JS heap, so both versions expand nodes in
exactly the same order.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

from .geo import EARTH_DIAMETER_KM, rad
from .graph import RUSH_FACTOR, Edge, Graph

ALGORITHMS = ("bfs", "dfs", "ucs", "greedy", "astar")


def edge_cost(e: Edge, rush: bool = False) -> float:
    """Minutes to drive a road, with rush hour applied to central roads."""
    return e.t * (RUSH_FACTOR if rush and e.jam else 1)


def search(g: Graph, alg: str, s: int, t: int, rush: bool = False, weight: float = 1.0):
    """Returns (order, prev_node, prev_edge): the nodes in expansion order, and for every
    reached node the node and road it was reached from (-1 if never reached)."""
    if alg not in ALGORITHMS:
        raise ValueError(f"unknown algorithm {alg!r}")
    off, to, ed, edges = g.off, g.to, g.ed, g.edges
    pn = [-1] * g.n
    pe = [-1] * g.n
    order: list[int] = []

    if alg in ("bfs", "dfs"):
        bfs = alg == "bfs"
        seen = [False] * g.n
        q = [s]
        head = 0
        if bfs:
            seen[s] = True
        while (head < len(q)) if bfs else q:
            if bfs:
                u = q[head]
                head += 1
            else:
                u = q.pop()
                if seen[u]:
                    continue
                seen[u] = True
            order.append(u)
            if u == t:
                break
            for k in range(off[u], off[u + 1]):
                v = to[k]
                if edges[ed[k]].blocked or seen[v]:
                    continue
                if bfs:
                    seen[v] = True
                pn[v] = u
                pe[v] = ed[k]
                q.append(v)
        return order, pn, pe

    tm = [e.t for e in edges]
    jam = [e.jam for e in edges]
    d = [math.inf] * g.n
    closed = [False] * g.n
    h_cache = [-1.0] * g.n
    lat, lon, cosl, vmax = g.lat, g.lon, g.cosl, g.vmax
    t_lat, t_lon, t_cos = lat[t], lon[t], cosl[t]

    def dist(v: int) -> float:
        h = h_cache[v]
        if h < 0:
            dl = rad(t_lat - lat[v])
            dn = rad(t_lon - lon[v])
            h = h_cache[v] = EARTH_DIAMETER_KM * math.asin(math.sqrt(math.sin(dl / 2) ** 2 + cosl[v] * t_cos * math.sin(dn / 2) ** 2))
        return h

    if alg == "ucs":
        key = lambda v: d[v]  # noqa: E731
    elif alg == "greedy":
        key = dist
    else:
        key = lambda v: d[v] + weight * dist(v) / vmax * 60  # noqa: E731

    heap: list[tuple[float, int, int]] = []
    seq = 0
    d[s] = 0
    heapq.heappush(heap, (key(s), seq, s))
    seq += 1
    greedy = alg == "greedy"
    while heap:
        u = heapq.heappop(heap)[2]
        if closed[u]:
            continue
        closed[u] = True
        order.append(u)
        if u == t:
            break
        du = d[u]
        for k in range(off[u], off[u + 1]):
            v = to[k]
            i = ed[k]
            if edges[i].blocked or closed[v]:
                continue
            nd = du + tm[i] * (RUSH_FACTOR if rush and jam[i] else 1)
            if greedy:
                if d[v] == math.inf:
                    d[v], pn[v], pe[v] = nd, u, i
                    heapq.heappush(heap, (key(v), seq, v))
                    seq += 1
            elif nd < d[v]:
                d[v], pn[v], pe[v] = nd, u, i
                heapq.heappush(heap, (key(v), seq, v))
                seq += 1
    return order, pn, pe


@dataclass
class Route:
    order: list[int]
    prev_node: list[int]
    prev_edge: list[int]
    ok: bool
    edges: list[Edge] = field(default_factory=list)
    nodes: list[int] = field(default_factory=list)
    km: float = 0.0
    min: float = 0.0

    @property
    def expanded(self) -> int:
        return len(self.order)


def run(g: Graph, alg: str, s: int, t: int, rush: bool = False, weight: float = 1.0) -> Route:
    """Search, then walk the route back from t (summing in the same order as the JS)."""
    order, pn, pe = search(g, alg, s, t, rush, weight)
    r = Route(order, pn, pe, bool(order) and order[-1] == t)
    if r.ok:
        c = t
        nodes = [t]
        while c != s:
            e = g.edges[pe[c]]
            r.edges.append(e)
            r.km += e.km
            r.min += edge_cost(e, rush)
            c = pn[c]
            nodes.append(c)
        r.edges.reverse()
        r.nodes = nodes[::-1]
    return r
