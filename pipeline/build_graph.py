"""Download Tbilisi's main roads from OpenStreetMap and write the app's street data.

    python pipeline/build_graph.py                       # download, write src/data/streets.json
    python pipeline/build_graph.py --save-raw raw.graphml   # also keep the download
    python pipeline/build_graph.py --graphml raw.graphml    # rebuild offline from a saved download
    python pipeline/build_graph.py --check                  # build, compare, write nothing

Steps:
  1. download every driveable main road inside the bounding box (OSMnx + Overpass API)
  2. keep the largest strongly connected part, so every junction can reach every other one
  3. give each road a speed: its maxspeed tag, or a default for its road type
  4. merge the two directions of each two-way road into one record
  5. renumber junctions, thin out road shapes (Douglas-Peucker, about 2 m) and write the
     compact format that src/core/graph.js reads

Output format (src/data/streets.json):
  n:     flat [lat*1e5, lon*1e5, ...] per junction
  e:     [a, b, metres, km/h, oneway, nameId, dLat, dLon, ...]; deltas in 1e-5 degrees
         trace the road's shape from junction a to junction b
  names: [[Georgian, English], ...]; nameId 0 is the unnamed road
  date:  day of the download
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# (west, south, east, north): Tbilisi from Dighomi to the airport
BBOX = (44.715, 41.640, 44.995, 41.805)

ROAD_TYPES = [
    "motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link",
    "secondary", "secondary_link", "tertiary", "tertiary_link",
]  # fmt: skip

# km/h when a road has no usable maxspeed tag
DEFAULT_SPEED = {
    "motorway": 80, "trunk": 70, "primary": 60, "secondary": 50, "tertiary": 40,
    "motorway_link": 50, "trunk_link": 40, "primary_link": 40, "secondary_link": 30, "tertiary_link": 30,
}  # fmt: skip
FALLBACK_SPEED = 30

SHAPE_TOLERANCE_DEG = 2e-5  # ~2 m; road shapes are simplified to within this
MAX_PLACE_SNAP_KM = 1.0  # every named place must have a junction this close


def first(value):
    """OSMnx stores merged tags as lists; use the first one."""
    if isinstance(value, list):
        return value[0] if value else None
    return value


def parse_speed(maxspeed) -> int | None:
    """'60', ['50', '60'], '40 mph' -> km/h; zone codes such as 'GE:urban' -> None."""
    values = maxspeed if isinstance(maxspeed, list) else [maxspeed]
    speeds = []
    for v in values:
        m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(mph)?\s*", str(v)) if v is not None else None
        if m:
            speeds.append(float(m.group(1)) * (1.609344 if m.group(2) else 1))
    return round(min(speeds)) if speeds else None


def road_speed(data: dict) -> int:
    speed = parse_speed(data.get("maxspeed"))
    if speed and 5 <= speed <= 130:
        return speed
    hwy = first(data.get("highway"))
    return DEFAULT_SPEED.get(hwy, FALLBACK_SPEED)


def is_oneway(data: dict) -> bool:
    v = first(data.get("oneway"))
    return v is True or str(v).lower() in ("true", "yes", "1", "-1")


def download(save_raw: Path | None = None):
    import osmnx as ox

    ox.settings.useful_tags_way = sorted(set(ox.settings.useful_tags_way) | {"name:en"})
    ox.settings.log_console = True
    road_filter = f'["highway"~"^({"|".join(ROAD_TYPES)})$"]["access"!~"private|no"]'
    G = ox.graph_from_bbox(BBOX, network_type="drive", custom_filter=road_filter, simplify=True, truncate_by_edge=True)
    if save_raw:
        ox.save_graphml(G, save_raw)
    return G


def convert(G, date: str | None = None) -> dict:
    """OSMnx MultiDiGraph -> the app's compact street format."""
    import networkx as nx
    from shapely.geometry import LineString

    # 2. every junction must reach every other one, or some trips would have no route
    largest = max(nx.strongly_connected_components(G), key=len)
    G = G.subgraph(largest).copy()

    # 4. one record per road: a two-way road appears in OSMnx once per direction
    roads, seen = [], set()
    for u, v, data in G.edges(data=True):
        if u == v:
            continue
        one = is_oneway(data)
        coords = list(data["geometry"].coords) if "geometry" in data else [(G.nodes[u]["x"], G.nodes[u]["y"]), (G.nodes[v]["x"], G.nodes[v]["y"])]
        if not one:
            # the reverse copy has the same shape backwards
            key = (min(u, v), max(u, v), round(float(first(data.get("length")) or 0), 1))
            if key in seen:
                continue
            seen.add(key)
        roads.append((u, v, one, coords, data))

    # 5. junctions numbered by position, so the output is stable between runs
    used = sorted({x for r in roads for x in r[:2]}, key=lambda n: (round(G.nodes[n]["y"], 5), round(G.nodes[n]["x"], 5), n))
    index = {n: i for i, n in enumerate(used)}
    q = lambda deg: math.floor(deg * 1e5 + 0.5)  # noqa: E731  (JS Math.round)
    flat = []
    for n in used:
        flat += [q(G.nodes[n]["y"]), q(G.nodes[n]["x"])]

    names: list[list[str]] = [["", ""]]
    name_id: dict[tuple[str, str], int] = {("", ""): 0}
    out_edges = []
    for u, v, one, coords, data in sorted(roads, key=lambda r: (index[r[0]], index[r[1]], r[2])):
        ka = str(first(data.get("name")) or "")
        en = str(first(data.get("name:en")) or "")
        if (ka, en) not in name_id:
            name_id[(ka, en)] = len(names)
            names.append([ka, en])
        line = LineString(coords).simplify(SHAPE_TOLERANCE_DEG, preserve_topology=False)
        inner = list(line.coords)[1:-1]
        metres = max(1, round(float(first(data.get("length")) or 0)))
        rec = [index[u], index[v], metres, road_speed(data), 1 if one else 0, name_id[(ka, en)]]
        la, lo = q(G.nodes[u]["y"]), q(G.nodes[u]["x"])
        for x, y in inner:
            nla, nlo = q(y), q(x)
            rec += [nla - la, nlo - lo]
            la, lo = nla, nlo
        out_edges.append(rec)

    return {"n": flat, "e": out_edges, "names": names, "date": date or dt.date.today().isoformat()}


def check(streets: dict) -> list[str]:
    """Problems that would break the app; an empty list means the data is fine."""
    from tbilisi_router import build_streets, load_places, run
    from tbilisi_router.geo import km2

    problems = []
    places = load_places()
    g = build_streets(streets, places)
    for p, node in zip(places["places"], g.places, strict=True):
        d = km2((p["lat"], p["lon"]), g.pos[node])
        if d > MAX_PLACE_SNAP_KM:
            problems.append(f"{p['en']} is {d:.1f} km from the nearest road")
    for alg in ("ucs", "astar"):
        if not run(g, alg, g.s, g.t).ok:
            problems.append(f"{alg} finds no route from Dighomi to the airport")
    if any(e.km <= 0 or e.v <= 0 for e in g.edges):
        problems.append("a road has no length or no speed")
    return problems


def summary(streets: dict, label: str) -> str:
    size = len(json.dumps(streets, ensure_ascii=False, separators=(",", ":")).encode())
    oneway = sum(1 for e in streets["e"] if e[4])
    return f"{label}: {len(streets['n']) // 2} junctions, {len(streets['e'])} roads ({oneway} one-way), {len(streets['names']) - 1} street names, {size / 1024:.0f} KB"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--graphml", type=Path, help="build from a saved OSMnx download instead of downloading")
    ap.add_argument("--save-raw", type=Path, help="also save the download as GraphML")
    ap.add_argument("--out", type=Path, default=ROOT / "src" / "data" / "streets.json")
    ap.add_argument("--check", action="store_true", help="build and validate but write nothing")
    args = ap.parse_args(argv)

    if args.graphml:
        import osmnx as ox

        G = ox.load_graphml(args.graphml)
    else:
        G = download(args.save_raw)
    streets = convert(G)

    problems = check(streets)
    print(summary(streets, "new"))
    if args.out.exists():
        print(summary(json.loads(args.out.read_text(encoding="utf-8")), "old"))
    for p in problems:
        print("problem:", p, file=sys.stderr)
    if problems:
        return 1
    if args.out.exists():
        old = json.loads(args.out.read_text(encoding="utf-8"))
        if all(old.get(k) == streets[k] for k in ("n", "e", "names")):
            print("roads unchanged since", old.get("date"))
            return 0
    if not args.check:
        args.out.write_text(json.dumps(streets, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
        print("wrote", args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
