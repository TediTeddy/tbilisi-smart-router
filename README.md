# Tbilisi Smart Router

[![CI](https://github.com/tediteddy/tbilisi-smart-router/actions/workflows/ci.yml/badge.svg)](https://github.com/tediteddy/tbilisi-smart-router/actions/workflows/ci.yml)

**[▶ Live app](https://tediteddy.github.io/tbilisi-smart-router/)**

Eight search algorithms race each other across Tbilisi's real road network (OpenStreetMap): BFS, DFS, UCS, Greedy and A*, plus three faster ones: **ALT** (A* with landmarks), **bidirectional A\***, and **Neural A\***, which uses an estimate learned by a small neural network. There's also rush hour, road blocking, ambulance dispatch, and an **ambulance coverage map** that finds where a new station would help most.

The search core is written in JavaScript and Python, and the five classic algorithms also in Rust (compiled to WebAssembly). The versions are tested against each other and make identical decisions, node for node.

By Teodore Janashia for the GTU AI Club.

## What's inside

| Part | Language | What it does |
|---|---|---|
| [`src/`](src) | JavaScript | The web app: Leaflet map, live algorithm race, guided demo, Georgian and English |
| [`src/core/`](src/core) | JavaScript | The algorithms on their own, with no DOM code: graph, search, landmarks, neural estimate, dispatch, coverage |
| [`wasm-core/`](wasm-core) | Rust → WebAssembly | The five classic algorithms, switchable in the app with **Engine: JS / Rust · WASM** |
| [`tbilisi_router/`](tbilisi_router) | Python | A port of the core, used by the pipeline, the benchmark and the tests |
| [`pipeline/`](pipeline) | Python | Downloads the roads from OpenStreetMap with OSMnx and builds `src/data/streets.json` |
| [`analysis/`](analysis) | Python | Benchmarks every algorithm on 2,000 random trips and draws the charts below; trains the neural estimate |
| [`tests/`](tests) | all three | Correctness checks against NetworkX, plus a cross-language parity suite |

## Results

From [`analysis/benchmark.py`](analysis/benchmark.py): 2,000 random trips on 2,353 junctions. Full tables are in [`analysis/results/results.md`](analysis/results/results.md).

![Search effort vs route quality](analysis/results/tradeoff.png)

- **A\* finds the fastest route every time while searching about half as many junctions as UCS** (median 627 vs 1,199).
- **ALT and bidirectional A\* are about 6× better than A\* again** (median 109 and 97 junctions), and they still always find the fastest route. See below for how.
- **Neural A\* searches 3× less than A\*** (194) but finds the exact fastest route in only 69% of trips. When it misses, the route is barely slower: 0.6% on average.
- **Greedy is fast but unreliable.** It looks at only 69 junctions, but its routes take 42% longer on average.
- **BFS minimises roads, not minutes.** Its routes take 29% longer on average.
- **DFS wanders.** It finds the fastest route in just 1% of trips.

### How ALT and bidirectional A\* do it

Plain A\* estimates the time left as "the straight line at top speed". That never overestimates, but it knows nothing about the river, the hills or one-way streets. **ALT** (A\*, Landmarks, Triangle inequality) picks 8 far-apart junctions as *landmarks* and stores the fastest time from and to each of them. For any landmark L, the triangle inequality gives `time(v → goal) ≥ time(L → goal) − time(L → v)`. That is a guaranteed lower bound that *does* know the road network, so A\* wastes far less effort. Select ALT in the app to see its landmarks on the map.

**Bidirectional A\*** searches from both ends at once with these landmark estimates. It stops when the two searches can no longer find anything shorter than the best meeting point so far. Both are standard techniques that real map apps build on.

### Can a neural network learn the city?

[`analysis/train_heuristic.py`](analysis/train_heuristic.py) trains a 14 KB network (6 → 32 → 32 → 1) on 1.4 million exact travel times. It gets only the coordinates of the junction and the goal, never the landmark tables, so it has to learn the city's shape by itself. It does: Neural A\* searches about 3× less than A\*. It still loses to ALT, though, because ALT's estimate is *guaranteed* while the network's guess is sometimes too high. Feeding the network ALT's bound as well didn't help either: on Tbilisi's roads that bound is already so tight that the network only added noise. The training uses a pinball loss whose quantile sets how cautious the guesses are; 0.1 gave the best balance.

![A* weight trade-off](analysis/results/astar-weight.png)

The weight slider in the app scales A*'s estimate. Up to 1, the estimate never overstates the remaining time, so the route is guaranteed to be the fastest. Above 1, A* gambles: at weight 2 it searches 21% of what UCS does but finds the fastest route in only 54% of trips.

![Optimal dispatch vs first-come first-served](analysis/results/dispatch.png)

With four emergencies at once, assigning ambulances optimally beats answering in click order in 36% of cases.

![Where a 7th ambulance station helps most](analysis/results/coverage.png)

The **coverage map** in the Ambulance tab colours every road by how long the nearest ambulance takes to get there. **"Where should the 7th station go?"** then tries a new station at every one of the 2,353 junctions (it takes about half a second) and keeps the one that lowers the average response time the most. The answer is Kaloubani Street: the average drops from 4.8 to 4.2 minutes, and the share of junctions reached within 8 minutes rises from 88% to 92%.

The search also turned up something odd about the app's station placement. The Samgori station sits on a junction whose only exit is a one-way road. Its ambulance needs 4 minutes to reach a spot 670 m away, and the best new site is right next to it.

**Rush hour** (central roads 2.5× slower) slows 58% of trips, by a median of 45%. A* still searches 36% fewer junctions than UCS.

**JS vs Rust.** Surprisingly close. Measured over 1,500 trips in Node 22, UCS is about 15% faster in WebAssembly and A* is about even. BFS, DFS and Greedy are slower in WebAssembly, by up to a third. V8 already compiles this typed-array JavaScript well, and copying each result out of WASM memory costs about as much as the faster loop saves, most of all for the quick searches. The app shows the time for each engine so you can compare them on your own device.

## Same answers in three languages

`npm run fixtures` records what the JavaScript core does on 728 searches (both graphs, all eight algorithms, rush hour, blocked roads, different A* weights) into [`tests/fixtures/parity.json`](tests/fixtures/parity.json). Then:

- **Python** (`pytest`) replays every search, ALT, Bi-A\* and Neural A\* included. It must expand the same junctions in the same order and return the same route.
- **Rust** (`cargo test`) does the same for the five classic algorithms.
- **The compiled WebAssembly** is loaded through the app's own glue code (`npm test`) and must return identical arrays.

A few details make this exact. The priority queue breaks ties first-in, first-out in every version. In the browser, the Rust code calls JavaScript's own `Math.sin` and `Math.asin`, so the A* estimate matches bit for bit. Python's maths library can round the last digit differently, so its total minutes are compared to within 1e-9.

## Run it

**Web app** (Node 22):

```sh
npm install
npm run dev          # http://localhost:5173
npm test             # JS tests (the WASM ones run once search.wasm is built)
npm run build        # static site in dist/
```

**Rust engine** (optional; without it the app uses JS only):

```sh
rustup target add wasm32-unknown-unknown
npm run build:wasm   # wasm-core → public/search.wasm
cargo test --release --manifest-path wasm-core/Cargo.toml
```

**Python** (3.10+):

```sh
pip install -e ".[test,pipeline,analysis]"
pytest                               # 26 tests: parity, NetworkX checks, pipeline
python analysis/benchmark.py         # regenerates analysis/results/
python analysis/train_heuristic.py   # retrains the neural estimate (about 20 seconds)
python pipeline/build_graph.py       # downloads fresh roads from OpenStreetMap
```

## Automation

- **[`ci.yml`](.github/workflows/ci.yml)** runs on every push. It tests the Rust engine and builds the WASM, tests the Python side (including a benchmark smoke run), tests and builds the web app, and on `main` deploys the site to GitHub Pages.
- **[`refresh-data.yml`](.github/workflows/refresh-data.yml)** runs monthly. It downloads the roads again, and if they changed it regenerates the fixture and the charts and opens a pull request for review.

## Data

Road data © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, available under the Open Database License (ODbL). Map tiles from OpenStreetMap. Map library: [Leaflet](https://leafletjs.com).
