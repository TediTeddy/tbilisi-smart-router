"""Correctness against NetworkX, which knows nothing about our code."""

import itertools
import math
import random

import networkx as nx
import pytest

from tbilisi_router import ALGORITHMS, OPTIMAL, edge_cost, greedy_plan, optimal_plan, run, search
from tbilisi_router.geo import km2
from tbilisi_router.landmarks import alt_to_target


def to_networkx(g, rush=False):
    """Directed graph with travel minutes as weights, skipping blocked roads."""
    G = nx.DiGraph()
    G.add_nodes_from(range(g.n))
    for e in g.edges:
        if e.blocked:
            continue
        w = edge_cost(e, rush)
        for a, b in ((e.a, e.b),) if e.one else ((e.a, e.b), (e.b, e.a)):
            if not G.has_edge(a, b) or G[a][b]["weight"] > w:
                G.add_edge(a, b, weight=w)
    return G


def trips_of(g, count, seed):
    return trips(g, count, seed)


def trips(g, count, seed):
    rnd = random.Random(seed)
    for _ in range(count):
        s, t = rnd.randrange(g.n), rnd.randrange(g.n)
        if s != t:
            yield s, t


@pytest.mark.parametrize("rush", [False, True])
def test_optimal_algorithms_match_dijkstra(graphs, rush):
    g = graphs["real"]
    G = to_networkx(g, rush)
    for s, t in trips(g, 40, seed=1 if rush else 2):
        best = nx.dijkstra_path_length(G, s, t)
        for alg in OPTIMAL:
            assert run(g, alg, s, t, rush).min == pytest.approx(best, rel=1e-9), (alg, s, t)


def test_bfs_finds_the_fewest_roads(graphs):
    g = graphs["real"]
    G = to_networkx(g)
    for s, t in trips(g, 40, seed=3):
        assert len(run(g, "bfs", s, t).edges) == nx.shortest_path_length(G, s, t)


def test_blocked_roads_are_avoided(graphs, blocked):
    g = graphs["real"]
    route = run(g, "astar", g.s, g.t)
    cut = [e.i for e in route.edges[5:8]]
    blocked(g, cut)
    best = nx.dijkstra_path_length(to_networkx(g), g.s, g.t)
    for alg in OPTIMAL:
        detour = run(g, alg, g.s, g.t)
        assert detour.ok and not {e.i for e in detour.edges} & set(cut), alg
        assert detour.min >= route.min
        assert detour.min == pytest.approx(best, rel=1e-9), alg


def test_no_route_when_the_goal_is_cut_off(graphs, blocked):
    g = graphs["real"]
    blocked(g, [e.i for e in g.edges if g.t in (e.a, e.b)])
    for alg in ALGORITHMS:
        assert not run(g, alg, g.s, g.t).ok


@pytest.mark.parametrize("alg", ALGORITHMS)
def test_routes_follow_real_roads_legally(graphs, alg):
    """Consecutive, never a one-way road backwards, and the minutes add up."""
    g = graphs["real"]
    for s, t in trips(g, 15, seed=4):
        r = run(g, alg, s, t)
        assert r.ok and r.nodes[0] == s and r.nodes[-1] == t
        for e, a, b in zip(r.edges, r.nodes, r.nodes[1:], strict=False):
            assert (e.a, e.b) == (a, b) or (not e.one and (e.b, e.a) == (a, b))
        assert r.min == pytest.approx(sum(e.t for e in r.edges))


def test_heuristic_never_overestimates(graphs):
    """A*'s estimate (straight line at top speed) must be <= the true fastest time."""
    g = graphs["real"]
    G = to_networkx(g)
    for t in random.Random(5).sample(range(g.n), 5):
        true = nx.single_source_dijkstra_path_length(G.reverse(copy=False), t)
        for v, minutes in true.items():
            estimate = km2(g.pos[v], g.pos[t]) / g.vmax * 60
            assert estimate <= minutes + 1e-9


def test_landmark_bound_never_overestimates(graphs):
    g = graphs["real"]
    G = to_networkx(g)
    for t in random.Random(8).sample(range(g.n), 5):
        true = nx.single_source_dijkstra_path_length(G.reverse(copy=False), t)
        for v, minutes in true.items():
            assert alt_to_target(g, v, t) <= minutes + 1e-9


def test_neural_astar_is_close_and_searches_less(graphs):
    g = graphs["real"]
    trips = list(trips_of(g, 60, seed=9))
    neural = [run(g, "neural", s, t) for s, t in trips]
    ucs = [run(g, "ucs", s, t) for s, t in trips]
    astar = [run(g, "astar", s, t) for s, t in trips]
    assert all(n.ok for n in neural)
    assert sum(n.expanded for n in neural) < sum(a.expanded for a in astar) / 2
    assert sum(n.min for n in neural) / sum(u.min for u in ucs) < 1.03  # under 3% slower overall


def test_astar_weight_zero_is_ucs(graphs):
    g = graphs["real"]
    assert search(g, "astar", g.s, g.t, weight=0)[0] == search(g, "ucs", g.s, g.t)[0]


def test_heavier_astar_weight_searches_less(graphs):
    g = graphs["real"]
    expanded = [run(g, "astar", g.s, g.t, weight=w).expanded for w in (0, 1, 3)]
    assert expanded[0] >= expanded[1] >= expanded[2]


def test_optimal_dispatch_matches_brute_force(graphs):
    g = graphs["real"]
    rnd = random.Random(6)
    for _ in range(10):
        incs = rnd.sample(range(g.n), 3)
        M = [{st: run(g, "astar", st, i) for st in g.stations} for i in incs]
        opt = optimal_plan(M, g.stations)
        best = math.inf
        for perm in itertools.permutations(g.stations, len(incs)):
            if all(M[k][st].ok for k, st in enumerate(perm)):
                best = min(best, sum(M[k][st].min for k, st in enumerate(perm)))
        assert opt.served == len(incs)
        assert opt.total == pytest.approx(best)
        assert opt.total <= greedy_plan(M, g.stations).total + 1e-9
