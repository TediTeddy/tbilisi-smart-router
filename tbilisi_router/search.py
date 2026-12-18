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
from .landmarks import alt_from_source, alt_to_target
from .neural import neural_estimate

ALGORITHMS = ("bfs", "dfs", "ucs", "greedy", "astar", "alt", "bidir", "neural")
OPTIMAL = ("ucs", "astar", "alt", "bidir")  # always find the fastest route


def edge_cost(e: Edge, rush: bool = False) -> float:
    """Minutes to drive a road, with rush hour applied to central roads."""
    return e.t * (RUSH_FACTOR if rush and e.jam else 1)


def search(g: Graph, alg: str, s: int, t: int, rush: bool = False, weight: float = 1.0):
    """Returns (order, prev_node, prev_edge): the nodes in expansion order, and for every
    reached node the node and road it was reached from (-1 if never reached)."""
    if alg not in ALGORITHMS:
        raise ValueError(f"unknown algorithm {alg!r}")
    if alg == "bidir":
        return bidirectional(g, s, t, rush)
    if alg == "neural" and not g.neural:
        raise ValueError("no neural model attached to this graph")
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

    est = [-1.0] * g.n

    def lower(v: int) -> float:
        a = dist(v) / vmax * 60
        b = alt_to_target(g, v, t)
        return a if a > b else b

    def cached(f):
        def h(v: int) -> float:
            x = est[v]
            if x < 0:
                x = est[v] = f(v)
            return x

        return h

    alt_h = cached(lower)
    neural_h = cached(lambda v: neural_estimate(g, v, t, dist(v), lower(v) if g.neural.get("base") == "landmarks" else dist(v) / vmax * 60))
    if alg == "ucs":
        key = lambda v: d[v]  # noqa: E731
    elif alg == "greedy":
        key = dist
    elif alg == "alt":
        key = lambda v: d[v] + alt_h(v)  # noqa: E731
    elif alg == "neural":
        key = lambda v: d[v] + neural_h(v)  # noqa: E731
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


def bidirectional(g: Graph, s: int, t: int, rush: bool = False):
    """Bidirectional A* with the average potential p(v) = (hT(v) - hS(v)) / 2; see search.js.

    Returns (order, prev_node, prev_edge, route) where route lists (edge index, node entered
    from) from s to t, or None if t cannot be reached."""
    n, edges = g.n, g.edges
    order: list[int] = []
    pn = [-1] * n
    pe = [-1] * n
    if s == t:
        return [s], pn, pe, []
    lat, lon, cosl, vmax = g.lat, g.lon, g.cosl, g.vmax

    def geo(v: int, o: int) -> float:
        dl = rad(lat[o] - lat[v])
        dn = rad(lon[o] - lon[v])
        return EARTH_DIAMETER_KM * math.asin(math.sqrt(math.sin(dl / 2) ** 2 + cosl[v] * cosl[o] * math.sin(dn / 2) ** 2))

    pot: dict[int, float] = {}

    def p(v: int) -> float:
        x = pot.get(v)
        if x is None:
            gt = geo(v, t) / vmax * 60
            at = alt_to_target(g, v, t)
            gs = geo(v, s) / vmax * 60
            a_s = alt_from_source(g, s, v)
            x = pot[v] = ((gt if gt > at else at) - (gs if gs > a_s else a_s)) / 2
        return x

    def cost(e: Edge) -> float:
        return e.t * (RUSH_FACTOR if rush and e.jam else 1)

    dF = [math.inf] * n
    dB = [math.inf] * n
    doneF = [False] * n
    doneB = [False] * n
    pnF, peF, pnB, peB = [-1] * n, [-1] * n, [-1] * n, [-1] * n
    F: list[tuple[float, int, int]] = []
    B: list[tuple[float, int, int]] = []
    seq = [0, 0]

    def push(h, side, key, v):
        heapq.heappush(h, (key, seq[side], v))
        seq[side] += 1

    dF[s] = 0.0
    dB[t] = 0.0
    push(F, 0, p(s), s)
    push(B, 1, -p(t), t)
    best, meet = math.inf, -1
    while True:
        while F and doneF[F[0][2]]:
            heapq.heappop(F)
        while B and doneB[B[0][2]]:
            heapq.heappop(B)
        if not F or not B or F[0][0] + B[0][0] >= best:
            break
        if F[0][0] <= B[0][0]:
            u = heapq.heappop(F)[2]
            doneF[u] = True
            order.append(u)
            pn[u], pe[u] = pnF[u], peF[u]
            for k in range(g.off[u], g.off[u + 1]):
                v, i = g.to[k], g.ed[k]
                if edges[i].blocked or doneF[v]:
                    continue
                nd = dF[u] + cost(edges[i])
                if nd < dF[v]:
                    dF[v], pnF[v], peF[v] = nd, u, i
                    push(F, 0, nd + p(v), v)
                    if nd + dB[v] < best:
                        best, meet = nd + dB[v], v
        else:
            u = heapq.heappop(B)[2]
            doneB[u] = True
            order.append(u)
            pn[u], pe[u] = pnB[u], peB[u]
            for k in range(g.r_off[u], g.r_off[u + 1]):
                v, i = g.r_to[k], g.r_ed[k]
                if edges[i].blocked or doneB[v]:
                    continue
                nd = dB[u] + cost(edges[i])
                if nd < dB[v]:
                    dB[v], pnB[v], peB[v] = nd, u, i
                    push(B, 1, nd - p(v), v)
                    if nd + dF[v] < best:
                        best, meet = nd + dF[v], v
    if meet < 0:
        return order, pn, pe, None
    route: list[tuple[int, int]] = []
    v = meet
    while v != s:
        route.insert(0, (peF[v], pnF[v]))
        v = pnF[v]
    v = meet
    while v != t:
        route.append((peB[v], v))
        v = pnB[v]
    return order, pn, pe, route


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
    res = search(g, alg, s, t, rush, weight)
    order, pn, pe = res[:3]
    if len(res) == 4:  # bidirectional: the route comes back whole, from s to t
        route = res[3]
        r = Route(order, pn, pe, route is not None)
        if route is not None:
            r.nodes = [s]
            for i, u in route:
                e = g.edges[i]
                r.edges.append(e)
                r.km += e.km
                r.min += edge_cost(e, rush)
                r.nodes.append(e.b if e.a == u else e.a)
        return r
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
