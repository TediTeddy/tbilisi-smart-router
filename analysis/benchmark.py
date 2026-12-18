"""Benchmark the five search algorithms on thousands of random trips across Tbilisi.

    python analysis/benchmark.py              # 2000 trips, about half a minute
    python analysis/benchmark.py --trips 300  # quick run

Writes analysis/results/: four charts (PNG), results.md (tables) and summary.json.
Every run with the same --seed gives the same numbers.

Questions it answers:
  1. How many junctions does each algorithm search, and how good is the route it returns?
  2. What does the A* weight trade: search effort against route quality?
  3. How much slower are trips in rush hour, and does A* still help?
  4. When does dispatching ambulances optimally beat answering in click order?
  5. Where would a 7th ambulance station help most?
"""

from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tbilisi_router import ALGORITHMS, greedy_plan, load_graphs, optimal_plan, run  # noqa: E402
from tbilisi_router.coverage import TARGET_MINUTES, best_new_station, coverage  # noqa: E402

OUT = ROOT / "analysis" / "results"
NAMES = {"bfs": "BFS", "dfs": "DFS", "ucs": "UCS", "greedy": "Greedy", "astar": "A*", "alt": "ALT", "bidir": "Bi-A*", "neural": "Neural A*"}
# the app's own algorithm colours (validated categorical palette, light mode)
COLOURS = {
    "bfs": "#257de0",
    "dfs": "#f47230",
    "ucs": "#00b894",
    "greedy": "#f2a600",
    "astar": "#ee7fac",
    "alt": "#008a17",
    "bidir": "#6a4ce2",
    "neural": "#ec4647",
}
COVERAGE = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # 0-4, 4-8, 8-12, 12-16, 16+ min (blue 100-700)
INK, INK_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
WEIGHTS = [0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5]


def pct(values, q):
    values = sorted(values)
    k = (len(values) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def random_trips(g, count, rnd):
    trips = []
    while len(trips) < count:
        s, t = rnd.randrange(g.n), rnd.randrange(g.n)
        if s != t:
            trips.append((s, t))
    return trips


def compare_algorithms(g, trips, rush=False):
    """Per algorithm: junctions searched, extra minutes over the fastest route, run time."""
    rows = {a: {"expanded": [], "extra_pct": [], "ms": []} for a in ALGORITHMS}
    for s, t in trips:
        best = None
        results = {}
        for a in ALGORITHMS:
            t0 = time.perf_counter()
            r = run(g, a, s, t, rush)
            ms = (time.perf_counter() - t0) * 1000
            results[a] = r
            rows[a]["expanded"].append(r.expanded)
            rows[a]["ms"].append(ms)
        best = results["ucs"].min
        for a in ALGORITHMS:
            rows[a]["extra_pct"].append((results[a].min / best - 1) * 100 if best > 0 else 0.0)
    out = {}
    for a, r in rows.items():
        out[a] = {
            "expanded_median": st.median(r["expanded"]),
            "expanded_p25": pct(r["expanded"], 0.25),
            "expanded_p75": pct(r["expanded"], 0.75),
            "extra_pct_median": st.median(r["extra_pct"]),
            "extra_pct_mean": st.fmean(r["extra_pct"]),
            "optimal_share": sum(x < 1e-6 for x in r["extra_pct"]) / len(r["extra_pct"]),
            "ms_median": st.median(r["ms"]),
        }
    return out


def weight_sweep(g, trips):
    out = []
    ucs = {tr: run(g, "ucs", *tr) for tr in trips}
    for w in WEIGHTS:
        ratio, extra = [], []
        for tr in trips:
            r = run(g, "astar", *tr, weight=w)
            ratio.append(r.expanded / ucs[tr].expanded * 100)
            extra.append((r.min / ucs[tr].min - 1) * 100)
        out.append({"weight": w, "searched_pct_of_ucs": st.median(ratio), "extra_pct_mean": st.fmean(extra), "optimal_share": sum(x < 1e-6 for x in extra) / len(extra)})
    return out


def rush_hour(g, trips):
    slower, astar_saving = [], []
    for s, t in trips:
        calm, rush = run(g, "astar", s, t), run(g, "astar", s, t, rush=True)
        slower.append((rush.min / calm.min - 1) * 100)
        astar_saving.append((1 - rush.expanded / run(g, "ucs", s, t, rush=True).expanded) * 100)
    return {
        "trips_slower_share": sum(x > 1e-6 for x in slower) / len(slower),
        "extra_pct_median_when_slower": st.median([x for x in slower if x > 1e-6] or [0]),
        "extra_pct_max": max(slower),
        "astar_searches_less_than_ucs_pct_median": st.median(astar_saving),
    }


def dispatch(g, rnd, sets_per_size):
    out = []
    for k in (2, 3, 4):
        saved, beats = [], 0
        for _ in range(sets_per_size):
            incs = rnd.sample(range(g.n), k)
            M = [{s: run(g, "astar", s, i) for s in g.stations} for i in incs]
            greedy, opt = greedy_plan(M, g.stations), optimal_plan(M, g.stations)
            gain = greedy.total - opt.total if greedy.served == opt.served else None
            if opt.served > greedy.served or (gain is not None and gain > 0.05):
                beats += 1
            if gain is not None:
                saved.append(gain)
        winners = [x for x in saved if x > 0.05]
        out.append(
            {
                "emergencies": k,
                "optimal_better_share": beats / sets_per_size,
                "minutes_saved_median_when_better": st.median(winners) if winners else 0.0,
                "minutes_saved_max": max(saved, default=0.0),
            }
        )
    return out


# ---------------------------------------------------------------- charts


def style(plt):
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.size": 11, "text.color": INK, "axes.labelcolor": INK_2, "axes.edgecolor": GRID,
        "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 13,
        "axes.titlelocation": "left", "axes.axisbelow": True,
    })  # fmt: skip


def title(fig, ax, head, sub):
    ax.set_title(head, pad=26, color=INK)
    ax.text(0, 1.02, sub, transform=ax.transAxes, color=INK_2, fontsize=10)


def plain_log_axis(ax):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    ax.xaxis.set_major_locator(FixedLocator([20, 50, 100, 200, 500, 1000, 2000, 5000]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.xaxis.set_minor_formatter(NullFormatter())


def chart_tradeoff(plt, res, path, trips):
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    for a in ALGORITHMS:
        r = res[a]
        x, y = r["expanded_median"], r["optimal_share"] * 100
        ax.plot([r["expanded_p25"], r["expanded_p75"]], [y, y], color=COLOURS[a], lw=2, solid_capstyle="round", zorder=2)
        ax.scatter([x], [y], s=110, color=COLOURS[a], edgecolor=SURFACE, linewidth=2, zorder=3)
        extra = "always fastest" if r["extra_pct_mean"] < 1e-6 else f"+{r['extra_pct_mean']:,.0f}% time on average"
        # several algorithms share the 100% line: alternate their labels above and below
        dy = {"alt": -12, "ucs": -12, "neural": -12}.get(a, 9)
        ax.annotate(f"{NAMES[a]}: {extra}", (x, y), xytext=(0, dy), textcoords="offset points", ha="center", va="bottom" if dy > 0 else "top", color=INK, fontsize=9.5)
    ax.set_xscale("log")
    ax.set_xlabel("junctions searched per trip (dot = median, bar = middle half of trips, log scale)")
    ax.set_ylabel("trips where it found the fastest route (%)")
    ax.set_xlim(left=min(res[a]["expanded_p25"] for a in ALGORITHMS) * 0.5, right=max(res[a]["expanded_p75"] for a in ALGORITHMS) * 2)
    ax.set_ylim(-6, 122)
    plain_log_axis(ax)
    title(fig, ax, "Search effort vs route quality", f"{trips} random trips on Tbilisi's real streets; top left is best")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_weight(plt, sweep, path, trips):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8), dpi=150, sharex=True)
    w = [r["weight"] for r in sweep]
    c = COLOURS["astar"]
    a1.plot(w, [r["searched_pct_of_ucs"] for r in sweep], color=c, lw=2, marker="o", ms=7, mec=SURFACE, mew=1.5)
    a1.set_ylabel("junctions searched (% of UCS, median)")
    a1.set_ylim(0, 105)
    a2.plot(w, [r["extra_pct_mean"] for r in sweep], color=c, lw=2, marker="o", ms=7, mec=SURFACE, mew=1.5)
    a2.set_ylabel("extra travel time (mean %)")
    a2.set_ylim(bottom=0)
    for ax in (a1, a2):
        ax.set_xlabel("A* weight  (0 = UCS, 1 = A*)")
        ax.axvline(1, color=INK_2, lw=1, ls=(0, (3, 3)))
    a1.set_title("Heavier A* searches less…", color=INK)
    a2.set_title("…but stops guaranteeing the fastest route", color=INK)
    fig.text(0.01, 0.005, f"{trips} random trips. Up to weight 1 the route is always the fastest; above it, A* gambles.", color=INK_2, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def chart_dispatch(plt, disp, path, sets):
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
    ks = [d["emergencies"] for d in disp]
    shares = [d["optimal_better_share"] * 100 for d in disp]
    bars = ax.bar([str(k) for k in ks], shares, width=0.5, color="#257de0", zorder=2)
    for b, d in zip(bars, disp, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{d['optimal_better_share']:.0%}  ·  saves {d['minutes_saved_median_when_better']:.1f} min", ha="center", color=INK, fontsize=10)
    ax.set_ylim(0, max(shares) * 1.3 + 5)
    ax.set_xlabel("emergencies at once")
    ax.set_ylabel("cases where optimal wins (%)")
    ax.grid(axis="x", visible=False)
    title(fig, ax, "Optimal dispatch vs first-come first-served", f"{sets} random sets per size, 6 stations; label = median minutes saved when it wins")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_effort(plt, res, path, trips):
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    order = sorted(ALGORITHMS, key=lambda a: res[a]["expanded_median"])
    for y, a in enumerate(order):
        r = res[a]
        ax.plot([r["expanded_p25"], r["expanded_p75"]], [y, y], color=COLOURS[a], lw=6, solid_capstyle="round", alpha=0.35)
        ax.scatter([r["expanded_median"]], [y], s=90, color=COLOURS[a], edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.text(r["expanded_p75"] * 1.08, y, f"{r['expanded_median']:,.0f}", va="center", color=INK, fontsize=10)
    ax.set_yticks(range(len(order)), [NAMES[a] for a in order])
    ax.set_xscale("log")
    ax.set_xlabel("junctions searched per trip (dot = median, band = middle half, log scale)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(right=max(res[a]["expanded_p75"] for a in ALGORITHMS) * 2)
    plain_log_axis(ax)
    title(fig, ax, "How much of the city each algorithm looks at", f"{trips} random trips, out of 2,353 junctions in total")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_coverage(plt, g, before, after, new_node, stats, path):
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), dpi=150)
    bins = [4, 8, 12, 16]

    def colour(m):
        return COVERAGE[sum(m > b for b in bins)]

    for ax, times, label, cs in zip(axes, (before, after), ("6 stations today", "with a 7th station at the best spot"), (stats[0], stats[1]), strict=True):
        segs = [[(lon, lat) for lat, lon in e.geom] for e in g.edges]
        cols = [colour(max(times[e.a], times[e.b])) for e in g.edges]
        ax.add_collection(LineCollection(segs, colors=cols, linewidths=1.1))
        ax.autoscale()
        ax.set_aspect(1 / 0.745)  # cos(41.7 deg): keeps the map's proportions
        ax.axis("off")
        sx = [g.lon[s] for s in g.stations]
        sy = [g.lat[s] for s in g.stations]
        ax.scatter(sx, sy, marker="P", s=90, color="#b3261e", edgecolor=SURFACE, linewidth=1, zorder=3)
        if times is after:
            ax.scatter([g.lon[new_node]], [g.lat[new_node]], marker="*", s=320, color="#f2a600", edgecolor=INK, linewidth=0.8, zorder=4)
        ax.set_title(label, color=INK, fontsize=12)
        ax.text(0.5, -0.03, f"average {cs.mean:.1f} min  ·  {cs.within:.0%} within {TARGET_MINUTES} min", transform=ax.transAxes, ha="center", color=INK, fontsize=10)
    handles = [Line2D([0], [0], color=c, lw=3) for c in COVERAGE]
    handles += [
        Line2D([0], [0], marker="P", color="w", markerfacecolor="#b3261e", markersize=10),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#f2a600", markeredgecolor=INK, markersize=14),
    ]
    fig.legend(
        handles,
        ["0-4 min", "4-8 min", "8-12 min", "12-16 min", "16+ min", "station", "new station"],
        loc="lower center",
        ncol=7,
        frameon=False,
        fontsize=9.5,
    )
    fig.suptitle("Where a 7th ambulance station helps most", x=0.02, ha="left", fontweight="bold", fontsize=13, color=INK)
    fig.text(0.02, 0.905, f"Minutes for the nearest ambulance to reach each road; every one of the {g.n:,} junctions was tried as the new site", color=INK_2, fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.89))
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- report


def markdown(meta, res, res_rush, sweep, rush, disp, station):
    L = [
        "# Benchmark results",
        "",
        f"_{meta['trips']} random trips on the real street graph ({meta['junctions']:,} junctions, {meta['roads']:,} roads), seed {meta['seed']}. "
        "Generated by `analysis/benchmark.py`; numbers change only if the code or the data does._",
        "",
        "## Algorithms",
        "",
        "| Algorithm | Junctions searched (median) | Fastest route found | Extra time (mean) | Extra time in rush hour (mean) | Python time (median) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for a in ALGORITHMS:
        r, rr = res[a], res_rush[a]
        L.append(f"| {NAMES[a]} | {r['expanded_median']:,.0f} | {r['optimal_share']:.0%} | {r['extra_pct_mean']:.1f}% | {rr['extra_pct_mean']:.1f}% | {r['ms_median']:.2f} ms |")
    L += ["", "## A* weight", "", "| Weight | Junctions searched (% of UCS) | Fastest route found | Extra time (mean) |", "|---:|---:|---:|---:|"]
    for r in sweep:
        L.append(f"| {r['weight']:g} | {r['searched_pct_of_ucs']:.0f}% | {r['optimal_share']:.0%} | {r['extra_pct_mean']:.2f}% |")
    L += [
        "",
        "## Rush hour",
        "",
        f"- {rush['trips_slower_share']:.0%} of trips get slower; those that do take a median {rush['extra_pct_median_when_slower']:.0f}% longer (worst {rush['extra_pct_max']:.0f}%).",
        f"- In rush hour A* still searches a median {rush['astar_searches_less_than_ucs_pct_median']:.0f}% fewer junctions than UCS.",
        "",
        "## Ambulance dispatch",
        "",
        "| Emergencies | Optimal beats click order | Minutes saved when it does (median) | Most saved |",
        "|---:|---:|---:|---:|",
    ]
    for d in disp:
        L.append(f"| {d['emergencies']} | {d['optimal_better_share']:.0%} | {d['minutes_saved_median_when_better']:.1f} | {d['minutes_saved_max']:.1f} |")
    L += [
        "",
        "## A 7th ambulance station",
        "",
        f"Every junction was tried as the site of a new station. The best one is junction {station['node']} ({station['street']}).",
        "",
        "| | Average response | Within 8 min | Slowest junction |",
        "|---|---:|---:|---:|",
        f"| 6 stations | {station['before']['mean']:.2f} min | {station['before']['within']:.1%} | {station['before']['worst_min']:.1f} min |",
        f"| with the 7th | {station['after']['mean']:.2f} min | {station['after']['within']:.1%} | {station['after']['worst_min']:.1f} min |",
    ]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--trips", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--dispatch-sets", type=int, default=150, help="random emergency sets per size")
    ap.add_argument("--no-charts", action="store_true")
    args = ap.parse_args(argv)

    g = load_graphs()["real"]
    rnd = random.Random(args.seed)
    trips = random_trips(g, args.trips, rnd)
    sub = trips[: max(50, args.trips // 4)]
    t0 = time.time()
    print(f"{len(trips)} trips on {g.n} junctions ...")
    res = compare_algorithms(g, trips)
    print("  algorithms done")
    res_rush = compare_algorithms(g, sub, rush=True)
    sweep = weight_sweep(g, sub)
    print("  A* weights done")
    rush = rush_hour(g, sub)
    disp = dispatch(g, rnd, args.dispatch_sets)
    print(f"  dispatch done ({time.time() - t0:.0f} s)")
    new_node, before, after, after_times = best_new_station(g, g.stations)
    street = next((n[1] or n[0] for e in g.edges if new_node in (e.a, e.b) for n in [g.names[e.name]] if e.name), "a junction")
    pack = lambda c, times: {"mean": c.mean, "within": c.within, "worst_min": times[c.worst]}  # noqa: E731
    before_times = coverage(g, g.stations)
    station = {"node": new_node, "street": street, "before": pack(before, before_times), "after": pack(after, after_times)}
    print(f"  station placement done ({time.time() - t0:.0f} s)")

    OUT.mkdir(parents=True, exist_ok=True)
    meta = {"trips": len(trips), "seed": args.seed, "junctions": g.n, "roads": len(g.edges), "subset_trips": len(sub), "dispatch_sets_per_size": args.dispatch_sets}
    # run times depend on the machine, so they go in results.md but not in summary.json
    stable = lambda r: {a: {k: v for k, v in x.items() if k != "ms_median"} for a, x in r.items()}  # noqa: E731
    summary = {
        "meta": meta,
        "algorithms": stable(res),
        "algorithms_rush": stable(res_rush),
        "astar_weight": sweep,
        "rush_hour": rush,
        "dispatch": disp,
        "new_station": station,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT / "results.md").write_text(markdown(meta, res, res_rush, sweep, rush, disp, station))

    if not args.no_charts:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        style(plt)
        chart_tradeoff(plt, res, OUT / "tradeoff.png", len(trips))
        chart_effort(plt, res, OUT / "effort.png", len(trips))
        chart_weight(plt, sweep, OUT / "astar-weight.png", len(sub))
        chart_dispatch(plt, disp, OUT / "dispatch.png", args.dispatch_sets)
        chart_coverage(plt, g, before_times, after_times, new_node, (before, after), OUT / "coverage.png")
    print((OUT / "results.md").read_text())


if __name__ == "__main__":
    main()
