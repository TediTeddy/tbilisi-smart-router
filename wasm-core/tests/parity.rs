//! The Rust engine must make the same decisions as the JavaScript app: for every trip in
//! tests/fixtures/parity.json (recorded from the JS core) it must expand the same nodes in
//! the same order and return the same route.

use serde_json::Value;
use std::fs;
use tbilisi_router_core::{search, Graph, ASTAR, BFS, DFS, GREEDY, RUSH_FACTOR, UCS};

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/..");

fn read(path: &str) -> Value {
    serde_json::from_str(&fs::read_to_string(format!("{ROOT}/{path}")).unwrap()).unwrap()
}

fn rad(d: f64) -> f64 {
    d * std::f64::consts::PI / 180.0
}

fn km2(a: (f64, f64), b: (f64, f64)) -> f64 {
    let (dl, dn) = (rad(b.0 - a.0), rad(b.1 - a.1));
    let x = (dl / 2.0).sin().powi(2) + rad(a.0).cos() * rad(b.0).cos() * (dn / 2.0).sin().powi(2);
    12742.0 * x.sqrt().asin()
}

struct Road {
    a: usize,
    b: usize,
    km: f64,
    v: f64,
    one: bool,
    jam: bool,
}

/// Same construction as src/core/graph.js makeGraph.
fn make_graph(pos: &[(f64, f64)], roads: &[Road]) -> Graph {
    let n = pos.len();
    let slots: usize = roads.iter().map(|r| if r.one { 1 } else { 2 }).sum();
    let mut g = Graph::with_size(n, slots, roads.len());
    for r in roads {
        g.off[r.a + 1] += 1;
        if !r.one {
            g.off[r.b + 1] += 1;
        }
    }
    for i in 0..n {
        g.off[i + 1] += g.off[i];
    }
    let mut fill: Vec<i32> = g.off[..n].to_vec();
    for (i, r) in roads.iter().enumerate() {
        let k = fill[r.a] as usize;
        fill[r.a] += 1;
        g.to[k] = r.b as i32;
        g.ed[k] = i as i32;
        if !r.one {
            let k = fill[r.b] as usize;
            fill[r.b] += 1;
            g.to[k] = r.a as i32;
            g.ed[k] = i as i32;
        }
        g.tm[i] = r.km / r.v * 60.0;
        g.jam[i] = r.jam as u8;
    }
    for (i, p) in pos.iter().enumerate() {
        g.lat[i] = p.0;
        g.lon[i] = p.1;
        g.cosl[i] = rad(p.0).cos();
    }
    g.vmax = roads.iter().map(|r| r.v).fold(f64::MIN, f64::max);
    g
}

fn graphs() -> (Graph, Graph) {
    let places = read("src/data/places.json");
    let p = places["places"].as_array().unwrap();
    let ll = |i: usize| (p[i]["lat"].as_f64().unwrap(), p[i]["lon"].as_f64().unwrap());

    // real streets
    let streets = read("src/data/streets.json");
    let flat: Vec<f64> = streets["n"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect();
    let pos: Vec<(f64, f64)> = flat.chunks(2).map(|c| (c[0] / 1e5, c[1] / 1e5)).collect();
    let centre = ll(7);
    let roads: Vec<Road> = streets["e"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| {
            let f = |i: usize| e[i].as_f64().unwrap();
            let (a, b) = (f(0) as usize, f(1) as usize);
            let mid = ((pos[a].0 + pos[b].0) / 2.0, (pos[a].1 + pos[b].1) / 2.0);
            Road {
                a,
                b,
                km: f(2) / 1000.0,
                v: f(3),
                one: f(4) != 0.0,
                jam: km2(mid, centre) < 2.5,
            }
        })
        .collect();
    let real = make_graph(&pos, &roads);

    // simplified graph
    let core: Vec<u64> = places["core"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap())
        .collect();
    let roads: Vec<Road> = places["roads"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let (a, b) = (
                r[0].as_u64().unwrap() as usize,
                r[1].as_u64().unwrap() as usize,
            );
            let v = places["speeds"][r[2].as_str().unwrap()].as_f64().unwrap();
            let jam = core.contains(&(a as u64)) && core.contains(&(b as u64));
            Road {
                a,
                b,
                km: km2(ll(a), ll(b)) * 1.25,
                v,
                one: false,
                jam,
            }
        })
        .collect();
    let simple = make_graph(&(0..p.len()).map(ll).collect::<Vec<_>>(), &roads);
    (real, simple)
}

fn fnv(list: &[i32]) -> u64 {
    let mut h: u32 = 2166136261;
    for &v in list {
        h = (h ^ v as u32).wrapping_mul(16777619);
    }
    h as u64
}

#[test]
fn every_search_matches_javascript() {
    let (mut real, mut simple) = graphs();
    let fixture = read("tests/fixtures/parity.json");
    let cases = fixture["cases"].as_array().unwrap();
    let classic = ["bfs", "dfs", "ucs", "greedy", "astar"];
    let mut checked = 0;
    for c in cases {
        // ALT, Bi-A* and Neural A* run in JavaScript only
        if !classic.contains(&c["alg"].as_str().unwrap()) {
            continue;
        }
        checked += 1;
        let g = if c["graph"] == "real" {
            &mut real
        } else {
            &mut simple
        };
        g.blocked.iter_mut().for_each(|x| *x = 0);
        for b in c["blocked"].as_array().unwrap() {
            g.blocked[b.as_u64().unwrap() as usize] = 1;
        }
        let alg = match c["alg"].as_str().unwrap() {
            "bfs" => BFS,
            "dfs" => DFS,
            "ucs" => UCS,
            "greedy" => GREEDY,
            _ => ASTAR,
        };
        let (s, t) = (
            c["s"].as_u64().unwrap() as usize,
            c["t"].as_u64().unwrap() as usize,
        );
        let rush = c["rush"].as_bool().unwrap();
        let expanded = search(g, alg, s, t, rush, c["weight"].as_f64().unwrap());
        let what = format!("{} {} {s}->{t} rush={rush}", c["graph"], c["alg"]);

        assert_eq!(expanded as u64, c["expanded"].as_u64().unwrap(), "{what}");
        assert_eq!(fnv(&g.order), c["order_fnv"].as_u64().unwrap(), "{what}");
        let ok = g.order.last() == Some(&(t as i32));
        assert_eq!(ok, c["ok"].as_bool().unwrap(), "{what}");
        if ok {
            // walk back from t, adding minutes in the same order as the JS
            let (mut at, mut min, mut path) = (t, 0.0, vec![t as u64]);
            while at != s {
                let e = g.pe[at] as usize;
                min += g.tm[e]
                    * if rush && g.jam[e] != 0 {
                        RUSH_FACTOR
                    } else {
                        1.0
                    };
                at = g.pn[at] as usize;
                path.push(at as u64);
            }
            path.reverse();
            let want: Vec<u64> = c["path"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap())
                .collect();
            assert_eq!(path, want, "{what}");
            assert!((min - c["min"].as_f64().unwrap()).abs() < 1e-9, "{what}");
        }
    }
    assert!(checked > 400);
}

#[test]
fn astar_weight_zero_expands_like_ucs() {
    let (mut g, _) = graphs();
    let (s, t) = (100, 2000);
    search(&mut g, UCS, s, t, false, 1.0);
    let ucs = g.order.clone();
    search(&mut g, ASTAR, s, t, false, 0.0);
    assert_eq!(g.order, ucs);
}
