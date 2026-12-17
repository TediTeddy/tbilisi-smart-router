"""The Python port must make the same decisions as the JavaScript app.

tests/fixtures/parity.json was recorded from the JS core (npm run fixtures). For every trip
the Python search must expand the same nodes in the same order and return the same route.
Times may differ in the last digit: Python and browsers round sin/asin differently.
"""

import pytest

from tbilisi_router import greedy_plan, optimal_plan, run


def fnv(nodes):
    h = 2166136261
    for v in nodes:
        h = ((h ^ v) * 16777619) & 0xFFFFFFFF
    return h


def test_every_search_matches_javascript(graphs, fixture, blocked):
    for c in fixture["cases"]:
        g = graphs[c["graph"]]
        g.unblock_all()
        blocked(g, c["blocked"])
        r = run(g, c["alg"], c["s"], c["t"], c["rush"], c["weight"])
        where = f"{c['graph']} {c['alg']} {c['s']}->{c['t']} rush={c['rush']} w={c['weight']}"
        assert r.expanded == c["expanded"], where
        assert fnv(r.order) == c["order_fnv"], where
        assert r.ok == c["ok"], where
        assert r.nodes == c["path"], where
        assert r.min == pytest.approx(c["min"], abs=1e-9), where


def test_dispatch_plans_match_javascript(graphs, fixture):
    for d in fixture["dispatch"]:
        g = graphs[d["graph"]]
        g.unblock_all()
        M = [{st: run(g, "astar", st, i, d["rush"]) for st in g.stations} for i in d["incs"]]
        for name, plan in (("greedy", greedy_plan(M, g.stations)), ("opt", optimal_plan(M, g.stations))):
            assert plan.pick == d[name]["pick"], name
            assert plan.served == d[name]["served"]
            assert plan.total == pytest.approx(d[name]["total"], abs=1e-9)
