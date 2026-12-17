"""The OpenStreetMap pipeline, tested offline.

The app's current street data is turned back into the kind of graph OSMnx downloads (both
directions of two-way roads, shapes, tags), pushed through the pipeline, and must come out
as a road network with the same trips and the same fastest times.
"""

import random
import sys
from pathlib import Path

import networkx as nx
import pytest

pytest.importorskip("shapely")
from shapely.geometry import LineString, Point  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipeline"))
import build_graph as bg  # noqa: E402

from tbilisi_router import build_streets, load_places, load_streets, run  # noqa: E402
from tbilisi_router.graph import nearest_node  # noqa: E402


def as_osmnx(streets, data):
    """Current app data -> an OSMnx-style MultiDiGraph (lon/lat as x/y, OSM-like tags)."""
    g = build_streets(streets, data)
    G = nx.MultiDiGraph(crs="epsg:4326")
    for i, (lat, lon) in enumerate(g.pos):
        G.add_node(1000 + i, y=lat, x=lon)
    for e in g.edges:
        ka, en = streets["names"][e.name]
        tags = {"highway": "secondary", "maxspeed": str(e.v), "length": e.km * 1000, "oneway": e.one}
        if ka:
            tags["name"] = ka
        if en:
            tags["name:en"] = en
        line = LineString([(lon, lat) for lat, lon in e.geom])
        G.add_edge(1000 + e.a, 1000 + e.b, geometry=line, reversed=False, **tags)
        if not e.one:
            G.add_edge(1000 + e.b, 1000 + e.a, geometry=line.reverse(), reversed=True, **tags)
    return g, G


@pytest.fixture(scope="module")
def round_trip():
    data = load_places()
    old, G = as_osmnx(load_streets(), data)
    new_streets = bg.convert(G, date="2026-01-01")
    return data, old, new_streets, build_streets(new_streets, data)


def test_speeds_are_parsed_from_tags():
    assert bg.parse_speed("60") == 60
    assert bg.parse_speed(["50", "70"]) == 50
    assert bg.parse_speed("30 mph") == 48
    assert bg.parse_speed("GE:urban") is None
    assert bg.road_speed({"highway": "primary"}) == bg.DEFAULT_SPEED["primary"]
    assert bg.road_speed({"highway": ["tertiary", "primary"], "maxspeed": "none"}) == bg.DEFAULT_SPEED["tertiary"]
    assert bg.road_speed({"highway": "service"}) == bg.FALLBACK_SPEED


def test_round_trip_keeps_the_network(round_trip):
    _, old, streets, new = round_trip
    assert new.n == old.n
    assert len(new.edges) == len(old.edges)
    assert sum(e.one for e in new.edges) == sum(e.one for e in old.edges)
    assert sum(e.km for e in new.edges) == pytest.approx(sum(e.km for e in old.edges), rel=1e-4)
    assert streets["date"] == "2026-01-01"
    assert not bg.check(streets)


def test_round_trip_keeps_every_fastest_time(round_trip):
    _, old, _, new = round_trip
    rnd = random.Random(7)
    for _ in range(25):
        s, t = rnd.randrange(old.n), rnd.randrange(old.n)
        ns = nearest_node(new, old.pos[s])
        nt = nearest_node(new, old.pos[t])
        a, b = run(old, "ucs", s, t), run(new, "ucs", ns, nt)
        assert a.ok == b.ok
        assert a.min == pytest.approx(b.min, rel=1e-3)


def test_shapes_stay_within_a_few_metres(round_trip):
    _, old, _, new = round_trip
    from tbilisi_router.geo import km2

    def ends(geom):
        return frozenset((round(p[0], 5), round(p[1], 5)) for p in (geom[0], geom[-1]))

    by_ends = {}
    for e in old.edges:
        by_ends.setdefault(ends(e.geom), []).append(LineString([(lon, lat) for lat, lon in e.geom]))

    def off_by_km(point, line):
        p = line.interpolate(line.project(Point(point[1], point[0])))
        return km2(point, (p.y, p.x))

    checked = 0
    for e in new.edges:
        twins = by_ends.get(ends(e.geom), [])
        # parallel roads share both ends, so the shape must sit on one of them
        assert twins and min(max(off_by_km(p, line) for p in e.geom) for line in twins) < 0.005
        checked += 1
    assert checked == len(new.edges)


def test_unreachable_junctions_are_dropped():
    G = nx.MultiDiGraph(crs="epsg:4326")
    for i, (y, x) in enumerate([(41.7, 44.8), (41.701, 44.8), (41.702, 44.8), (41.75, 44.9)]):
        G.add_node(i, y=y, x=x)
    for u, v in [(0, 1), (1, 0), (1, 2), (2, 1)]:
        G.add_edge(u, v, length=111.0, highway="primary", oneway=False, reversed=u > v)
    G.add_edge(2, 3, length=5000.0, highway="primary", oneway=True, reversed=False)  # a dead end
    out = bg.convert(G, date="2026-01-01")
    assert len(out["n"]) == 6  # three junctions
    assert len(out["e"]) == 2  # the two two-way roads, once each
    assert all(e[4] == 0 for e in out["e"])
