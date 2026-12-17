//! The Tbilisi Smart Router search algorithms in Rust.
//!
//! A port of `src/core/search.js`: the same five algorithms over the same compressed sparse
//! row (CSR) graph, expanding nodes in exactly the same order. Compiled to WebAssembly, it is
//! the app's "Rust · WASM" engine; compiled natively, `cargo test` checks it against results
//! recorded from the JavaScript version.
//!
//! The browser talks to it through a small C-style interface (see the bottom of this file and
//! `src/engines/wasm.js`): JS writes a graph's arrays straight into WASM memory once, then
//! each search returns the expansion order and the route links in WASM memory for JS to read.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

pub const BFS: u32 = 0;
pub const DFS: u32 = 1;
pub const UCS: u32 = 2;
pub const GREEDY: u32 = 3;
pub const ASTAR: u32 = 4;

pub const RUSH_FACTOR: f64 = 2.5;
const EARTH_DIAMETER_KM: f64 = 12742.0;

/// sin and asin. In the browser these are JavaScript's own Math.sin and Math.asin, so the
/// A* estimate is bit-for-bit the one the JS engine computes and ties break identically.
#[cfg(target_arch = "wasm32")]
mod math {
    #[link(wasm_import_module = "env")]
    extern "C" {
        fn js_sin(x: f64) -> f64;
        fn js_asin(x: f64) -> f64;
    }
    #[inline]
    pub fn sin(x: f64) -> f64 {
        unsafe { js_sin(x) }
    }
    #[inline]
    pub fn asin(x: f64) -> f64 {
        unsafe { js_asin(x) }
    }
}
#[cfg(not(target_arch = "wasm32"))]
mod math {
    #[inline]
    pub fn sin(x: f64) -> f64 {
        x.sin()
    }
    #[inline]
    pub fn asin(x: f64) -> f64 {
        x.asin()
    }
}

#[inline]
fn rad(deg: f64) -> f64 {
    deg * std::f64::consts::PI / 180.0
}

/// A road graph plus the scratch space and results of the last search.
#[derive(Default)]
pub struct Graph {
    pub n: usize,
    /// roads leaving node u are off[u] .. off[u+1]-1; `to` is where each goes, `ed` which road it is
    pub off: Vec<i32>,
    pub to: Vec<i32>,
    pub ed: Vec<i32>,
    /// per road: minutes to drive it, whether rush hour slows it, whether the user blocked it
    pub tm: Vec<f64>,
    pub jam: Vec<u8>,
    pub blocked: Vec<u8>,
    /// per node: latitude, longitude, cos(latitude)
    pub lat: Vec<f64>,
    pub lon: Vec<f64>,
    pub cosl: Vec<f64>,
    /// fastest speed in the graph, km/h
    pub vmax: f64,
    /// results: nodes in expansion order; the node and road each node was reached from
    pub order: Vec<i32>,
    pub pn: Vec<i32>,
    pub pe: Vec<i32>,
    d: Vec<f64>,
    closed: Vec<u8>,
    h: Vec<f64>,
    stack: Vec<i32>,
}

impl Graph {
    /// An empty graph with room for `n` nodes, `slots` directed adjacency entries and `edges` roads.
    pub fn with_size(n: usize, slots: usize, edges: usize) -> Graph {
        Graph {
            n,
            off: vec![0; n + 1],
            to: vec![0; slots],
            ed: vec![0; slots],
            tm: vec![0.0; edges],
            jam: vec![0; edges],
            blocked: vec![0; edges],
            lat: vec![0.0; n],
            lon: vec![0.0; n],
            cosl: vec![0.0; n],
            pn: vec![-1; n],
            pe: vec![-1; n],
            d: vec![0.0; n],
            closed: vec![0; n],
            h: vec![0.0; n],
            ..Graph::default()
        }
    }
}

/// A queue entry ordered by (key, insertion number), smallest first: equal keys leave
/// first-in, first-out, exactly like the JS heap.
struct Entry {
    key: f64,
    seq: u32,
    node: i32,
}
impl PartialEq for Entry {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Entry {}
impl PartialOrd for Entry {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Entry {
    // reversed, because BinaryHeap pops the largest
    fn cmp(&self, o: &Self) -> Ordering {
        o.key
            .total_cmp(&self.key)
            .then_with(|| o.seq.cmp(&self.seq))
    }
}

/// Search from s to t. Fills g.order, g.pn and g.pe and returns how many nodes were expanded.
pub fn search(g: &mut Graph, alg: u32, s: usize, t: usize, rush: bool, weight: f64) -> usize {
    let n = g.n;
    g.order.clear();
    g.pn.iter_mut().for_each(|x| *x = -1);
    g.pe.iter_mut().for_each(|x| *x = -1);
    let (off, to, ed, blocked) = (&g.off, &g.to, &g.ed, &g.blocked);

    if alg == BFS || alg == DFS {
        let bfs = alg == BFS;
        let seen = &mut g.closed;
        seen.iter_mut().for_each(|x| *x = 0);
        let q = &mut g.stack;
        q.clear();
        q.push(s as i32);
        let mut head = 0;
        if bfs {
            seen[s] = 1;
        }
        loop {
            let u = if bfs {
                if head >= q.len() {
                    break;
                }
                head += 1;
                q[head - 1] as usize
            } else {
                match q.pop() {
                    None => break,
                    Some(u) => {
                        let u = u as usize;
                        if seen[u] != 0 {
                            continue;
                        }
                        seen[u] = 1;
                        u
                    }
                }
            };
            g.order.push(u as i32);
            if u == t {
                break;
            }
            for k in off[u] as usize..off[u + 1] as usize {
                let v = to[k] as usize;
                if blocked[ed[k] as usize] != 0 || seen[v] != 0 {
                    continue;
                }
                if bfs {
                    seen[v] = 1;
                }
                g.pn[v] = u as i32;
                g.pe[v] = ed[k];
                q.push(v as i32);
            }
        }
        return g.order.len();
    }

    let d = &mut g.d;
    let closed = &mut g.closed;
    let h = &mut g.h;
    d.iter_mut().for_each(|x| *x = f64::INFINITY);
    closed.iter_mut().for_each(|x| *x = 0);
    h.iter_mut().for_each(|x| *x = -1.0);
    let (lat, lon, cosl, tm, jam, vmax) = (&g.lat, &g.lon, &g.cosl, &g.tm, &g.jam, g.vmax);
    let (t_lat, t_lon, t_cos) = (lat[t], lon[t], cosl[t]);

    // straight-line km from v to the goal, computed once per node
    let mut dist = |v: usize| -> f64 {
        if h[v] < 0.0 {
            let dl = rad(t_lat - lat[v]);
            let dn = rad(t_lon - lon[v]);
            let a = math::sin(dl / 2.0);
            let b = math::sin(dn / 2.0);
            h[v] = EARTH_DIAMETER_KM * math::asin((a * a + cosl[v] * t_cos * (b * b)).sqrt());
        }
        h[v]
    };
    let mut key = |d: &Vec<f64>, v: usize| -> f64 {
        match alg {
            UCS => d[v],
            GREEDY => dist(v),
            _ => d[v] + weight * dist(v) / vmax * 60.0,
        }
    };

    let mut heap = BinaryHeap::with_capacity(n);
    let mut seq = 0u32;
    d[s] = 0.0;
    heap.push(Entry {
        key: key(d, s),
        seq,
        node: s as i32,
    });
    seq += 1;
    while let Some(Entry { node, .. }) = heap.pop() {
        let u = node as usize;
        if closed[u] != 0 {
            continue;
        }
        closed[u] = 1;
        g.order.push(node);
        if u == t {
            break;
        }
        for k in off[u] as usize..off[u + 1] as usize {
            let v = to[k] as usize;
            let i = ed[k] as usize;
            if blocked[i] != 0 || closed[v] != 0 {
                continue;
            }
            let nd = d[u]
                + tm[i]
                    * if rush && jam[i] != 0 {
                        RUSH_FACTOR
                    } else {
                        1.0
                    };
            let improve = if alg == GREEDY {
                d[v] == f64::INFINITY
            } else {
                nd < d[v]
            };
            if improve {
                d[v] = nd;
                g.pn[v] = u as i32;
                g.pe[v] = i as i32;
                heap.push(Entry {
                    key: key(d, v),
                    seq,
                    node: v as i32,
                });
                seq += 1;
            }
        }
    }
    g.order.len()
}

// ---------------------------------------------------------------------------------------
// WebAssembly interface. The page is single-threaded, so one global list of graphs is safe.

static mut GRAPHS: Vec<Graph> = Vec::new();

fn graphs() -> &'static mut Vec<Graph> {
    // SAFETY: WebAssembly in the browser runs on one thread and these calls never nest.
    unsafe { &mut *std::ptr::addr_of_mut!(GRAPHS) }
}

/// Make room for a graph; returns its id. JS then fills its arrays via `graph_field`.
#[no_mangle]
pub extern "C" fn graph_new(n: u32, slots: u32, edges: u32) -> u32 {
    graphs().push(Graph::with_size(n as usize, slots as usize, edges as usize));
    graphs().len() as u32 - 1
}

/// Address of one of a graph's arrays:
/// 0 off, 1 to, 2 ed (i32) · 3 tm (f64) · 4 jam, 5 blocked (u8) · 6 lat, 7 lon, 8 cosl (f64)
#[no_mangle]
pub extern "C" fn graph_field(id: u32, field: u32) -> *mut u8 {
    let g = &mut graphs()[id as usize];
    match field {
        0 => g.off.as_mut_ptr() as *mut u8,
        1 => g.to.as_mut_ptr() as *mut u8,
        2 => g.ed.as_mut_ptr() as *mut u8,
        3 => g.tm.as_mut_ptr() as *mut u8,
        4 => g.jam.as_mut_ptr(),
        5 => g.blocked.as_mut_ptr(),
        6 => g.lat.as_mut_ptr() as *mut u8,
        7 => g.lon.as_mut_ptr() as *mut u8,
        8 => g.cosl.as_mut_ptr() as *mut u8,
        _ => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "C" fn graph_set_vmax(id: u32, vmax: f64) {
    graphs()[id as usize].vmax = vmax;
}

/// Run one search; returns the number of nodes expanded.
#[no_mangle]
pub extern "C" fn run_search(id: u32, alg: u32, s: u32, t: u32, rush: u32, weight: f64) -> u32 {
    search(
        &mut graphs()[id as usize],
        alg,
        s as usize,
        t as usize,
        rush != 0,
        weight,
    ) as u32
}

/// Address of the last search's results: 0 order (expanded count long), 1 pn, 2 pe (n long).
#[no_mangle]
pub extern "C" fn result_field(id: u32, field: u32) -> *const i32 {
    let g = &graphs()[id as usize];
    match field {
        0 => g.order.as_ptr(),
        1 => g.pn.as_ptr(),
        2 => g.pe.as_ptr(),
        _ => std::ptr::null(),
    }
}
