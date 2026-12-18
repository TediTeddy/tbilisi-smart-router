"""Road graphs, built from the web app's data files the same way src/core/graph.js does."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from .geo import km2, rad

DATA_DIR = Path(__file__).resolve().parent.parent / "src" / "data"

START_PLACE = 0  # Dighomi
GOAL_PLACE = 13  # Airport
RUSH_CENTRE_PLACE = 7  # Freedom Square
RUSH_RADIUS_KM = 2.5
RUSH_FACTOR = 2.5
SIMPLE_DETOUR = 1.25


@dataclass(eq=False)
class Edge:
    """A road. `v` is the speed in km/h; `one` marks a one-way road from a to b."""

    a: int
    b: int
    km: float
    v: float
    one: bool
    geom: list[tuple[float, float]]
    jam: bool
    name: int = 0
    i: int = 0
    t: float = 0.0  # minutes to drive it
    blocked: bool = False


@dataclass(eq=False)
class Graph:
    real: bool
    pos: list[tuple[float, float]]
    edges: list[Edge]
    n: int = 0
    vmax: float = 0.0
    # compressed sparse row adjacency: roads leaving u are off[u] .. off[u+1]-1
    off: list[int] = field(default_factory=list)
    to: list[int] = field(default_factory=list)
    ed: list[int] = field(default_factory=list)
    lat: list[float] = field(default_factory=list)
    lon: list[float] = field(default_factory=list)
    cosl: list[float] = field(default_factory=list)
    places: list[int] = field(default_factory=list)
    stations: list[int] = field(default_factory=list)
    s: int = 0
    t: int = 0
    names: list[list[str]] = field(default_factory=list)
    # reverse adjacency: roads arriving at v are r_off[v] .. r_off[v+1]-1, coming from r_to
    r_off: list[int] = field(default_factory=list)
    r_to: list[int] = field(default_factory=list)
    r_ed: list[int] = field(default_factory=list)
    # ALT landmarks (tbilisi_router/landmarks.py) and an optional neural model
    landmarks: list[int] = field(default_factory=list)
    lm_from: list[list[float]] = field(default_factory=list)
    lm_to: list[list[float]] = field(default_factory=list)
    neural: dict | None = None

    def neighbours(self, u: int):
        """(node, edge index) for every road leaving u, in road order."""
        for k in range(self.off[u], self.off[u + 1]):
            yield self.to[k], self.ed[k]

    def unblock_all(self) -> None:
        for e in self.edges:
            e.blocked = False


def make_graph(real: bool, pos: list[tuple[float, float]], edges: list[Edge]) -> Graph:
    n = len(pos)
    g = Graph(real=real, pos=pos, edges=edges, n=n, vmax=max(e.v for e in edges))
    off = [0] * (n + 1)
    for i, e in enumerate(edges):
        e.i = i
        e.t = e.km / e.v * 60
        e.blocked = False
        off[e.a + 1] += 1
        if not e.one:
            off[e.b + 1] += 1
    for i in range(n):
        off[i + 1] += off[i]
    fill = off[:n]
    to = [0] * off[n]
    ed = [0] * off[n]
    for i, e in enumerate(edges):
        k = fill[e.a]
        fill[e.a] += 1
        to[k], ed[k] = e.b, i
        if not e.one:
            k = fill[e.b]
            fill[e.b] += 1
            to[k], ed[k] = e.a, i
    g.off, g.to, g.ed = off, to, ed

    r_off = [0] * (n + 1)
    for e in edges:
        r_off[e.b + 1] += 1
        if not e.one:
            r_off[e.a + 1] += 1
    for i in range(n):
        r_off[i + 1] += r_off[i]
    r_fill = r_off[:n]
    r_to = [0] * r_off[n]
    r_ed = [0] * r_off[n]
    for i, e in enumerate(edges):
        k = r_fill[e.b]
        r_fill[e.b] += 1
        r_to[k], r_ed[k] = e.a, i
        if not e.one:
            k = r_fill[e.a]
            r_fill[e.a] += 1
            r_to[k], r_ed[k] = e.b, i
    g.r_off, g.r_to, g.r_ed = r_off, r_to, r_ed
    g.lat = [p[0] for p in pos]
    g.lon = [p[1] for p in pos]
    g.cosl = [math.cos(rad(p[0])) for p in pos]
    return g


def _js_round(x: float) -> int:
    """JavaScript's Math.round (halves go up), unlike Python's round (halves go to even)."""
    return math.floor(x + 0.5)


def nearest_node(g: Graph, p: tuple[float, float]) -> int:
    best, bd = 0, math.inf
    c = math.cos(rad(p[0]))
    for i, q in enumerate(g.pos):
        d = (q[0] - p[0]) ** 2 + ((q[1] - p[1]) * c) ** 2
        if d < bd:
            bd, best = d, i
    return best


def _attach_places(g: Graph, data: dict) -> Graph:
    P = data["places"]
    g.places = [nearest_node(g, (p["lat"], p["lon"])) if g.real else i for i, p in enumerate(P)]
    g.stations = [g.places[i] for i in data["stations"]]
    g.s = g.places[START_PLACE]
    g.t = g.places[GOAL_PLACE]
    from .landmarks import prepare_landmarks

    prepare_landmarks(g, 8 if g.real else 4)
    return g


def build_simplified(data: dict) -> Graph:
    P = data["places"]
    core = set(data["core"])
    edges = []
    for a, b, kind in data["roads"]:
        geom = [(P[a]["lat"], P[a]["lon"]), (P[b]["lat"], P[b]["lon"])]
        edges.append(Edge(a, b, km2(geom[0], geom[1]) * SIMPLE_DETOUR, data["speeds"][kind], False, geom, a in core and b in core))
    return _attach_places(make_graph(False, [(p["lat"], p["lon"]) for p in P], edges), data)


def build_streets(streets: dict, data: dict) -> Graph:
    """Decode src/data/streets.json (format described in src/core/graph.js)."""
    flat = streets["n"]
    pos = [(flat[i] / 1e5, flat[i + 1] / 1e5) for i in range(0, len(flat), 2)]
    c = data["places"][RUSH_CENTRE_PLACE]
    centre = (c["lat"], c["lon"])
    edges = []
    for r in streets["e"]:
        a, b, m, v, one, name = r[:6]
        geom = [pos[a]]
        la, lo = _js_round(pos[a][0] * 1e5), _js_round(pos[a][1] * 1e5)
        for i in range(6, len(r), 2):
            la += r[i]
            lo += r[i + 1]
            geom.append((la / 1e5, lo / 1e5))
        geom.append(pos[b])
        mid = ((pos[a][0] + pos[b][0]) / 2, (pos[a][1] + pos[b][1]) / 2)
        edges.append(Edge(a, b, m / 1000, v, bool(one), geom, km2(mid, centre) < RUSH_RADIUS_KM, name))
    g = make_graph(True, pos, edges)
    g.names = streets["names"]
    return _attach_places(g, data)


def load_places(path: Path | None = None) -> dict:
    return json.loads((path or DATA_DIR / "places.json").read_text(encoding="utf-8"))


def load_streets(path: Path | None = None) -> dict:
    return json.loads((path or DATA_DIR / "streets.json").read_text(encoding="utf-8"))


def load_graphs(streets_path: Path | None = None, neural: bool = True) -> dict[str, Graph]:
    """Both graphs the app shows: {'real': ..., 'simple': ...}, with the neural model attached if present."""
    data = load_places()
    graphs = {"real": build_streets(load_streets(streets_path), data), "simple": build_simplified(data)}
    model_path = DATA_DIR / "neural-heuristic.json"
    if neural and model_path.exists():
        model = json.loads(model_path.read_text(encoding="utf-8"))
        for g in graphs.values():
            g.neural = model
    return graphs
