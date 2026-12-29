//! The layout with the most predicted layers, found for certain, and the next best ones.
//! crate::theory climbs from one layout to better ones and stops where no single step helps; this solves the same objective (LpEval's permanent + temporary
//! layers + prep_positional, the bond weights included) exactly.
//!
//! The formula sees only who stands where relative to a few operators: the one in front of a holder (a trait handed over, a cap raised, a positional prep trait), the
//! one behind it (佩佩, some prep traits), those around it (Mon3tr). So
//!   1. a relation set = for every such holder its front / behind partner or nobody, for every Mon3tr which operators are next to her. Its value is a sum over the
//!      operators, each depending only on who reaches it and on its own partners: read from LpEval with that operator and its neighbours alone on an empty field.
//!   2. best first (A*): the bound of a partly decided set = its value + for every open decision the most it can add in any company. The first complete set that the
//!      map can hold is the optimum; going on gives the second, the third … A set counts what it names at least: a relation that comes about by chance only adds
//!      layers, and the set that names it too was looked at before.
//!      That bound is loose where several holders want the same company, so a set that comes up after the first WARM steps gets the best completion without the map
//!      in its place (`tight`): every front holder reaches one operator, so the holders left are shared out among the operators by a dynamic program
//!      over their subsets (operators × 3^holders additions), each operator's layers read for the whole group that reaches it.
//!   3. does the map hold it: the operators tied together are placed tile by tile (their classes: melee / high, facings), the others are matched to the free tiles.
//!      Of the ways to place it, one that moves few operators.
//! Limits: the formula's own (average triggers, no enemies, no LP). A trait with another range than those above → Err, the climb goes on doing it.
use crate::lpfeat::LpEval;
use crate::theory::{prep_positional, read, truthy_str, Read, Tab, Tile, DIRS, VEC};
use serde_json::{json, Value};
use std::cell::Cell;
use std::collections::{BinaryHeap, HashMap, HashSet};

const NO: usize = usize::MAX;
const EPS: f64 = 1e-9;
/// a relation: (holder, partner, FRONT | BEHIND | AROUND | AHEAD: two tiles in front, elite 铃兰's second), indices into the movable operators
type Rel = (usize, usize, u8);
const FRONT: u8 = 0; const BEHIND: u8 = 1; const AROUND: u8 = 2; const AHEAD: u8 = 3;

/// one layout: `v` its weighted value, `sum` its layers, `by` them per bond (battle, permanent + prep), `rels` the relations it was made for, `named` their
/// value alone (as `v`, else something not named adds to it)
pub struct Sol { pub plan: Vec<(i64, Tile, usize)>, pub v: f64, pub sum: f64, pub by: Vec<(String, f64)>, pub rels: Vec<(i64, i64, u8)>, pub moved: usize, pub named: f64 }
/// `v0`: the board as it stands; `sure`: the search ended by itself (else it hit `pops`: the first solution is the optimum all the same)
pub struct Out { pub sols: Vec<Sol>, pub v0: f64, pub pops: usize, pub evals: usize, pub ms: f64, pub sure: bool, pub skipped: Option<&'static str> }
impl Sol { pub fn plan_json(&self) -> Value { Value::Array(self.plan.iter().map(|(u, t, d)| json!([u, format!("{},{}", t.0, t.1), DIRS[*d]])).collect()) } }
impl Out {
    pub fn json(&self) -> Value {
        json!({ "v0": self.v0, "pops": self.pops, "evals": self.evals, "ms": self.ms, "sure": self.sure, "skipped": self.skipped, "sols": self.sols.iter().map(|s| json!({ "plan": s.plan_json(), "v": s.v, "sum": s.sum,
            "by": Value::Object(s.by.iter().map(|(b, v)| (b.clone(), json!(v))).collect()), "rels": s.rels, "moved": s.moved, "named": s.named })).collect::<Vec<_>>() })
    }
}
/// `want` layouts at most, each differing by `tol` layers or more in some bond from every better one and not beaten by one in all bonds; at most `pops` steps after the first
pub struct Cfg { pub want: usize, pub tol: f64, pub pops: usize }
/// ECON_LAYER_SOLVE=1: crate::theory::best takes this in the climb's place
pub fn on() -> bool { static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *C.get_or_init(|| std::env::var("ECON_LAYER_SOLVE").map(|s| !matches!(s.trim(), "" | "0")).unwrap_or(false)) }
/// the steps after which `best` gives up before it has a layout (the climb goes on), and those it looks for an equal one that moves fewer
const MOST: usize = 20000; const TIES: usize = 200;
/// `tight` from this step on (most boards are done before), for at most so many holders left
const WARM: usize = 8; const LEFT: usize = 8;

/// the values: every operator's layers by who reaches it, from the formula itself
struct Vals<'a, 'b> { ev: LpEval<'a>, n: usize, inf: &'b [(usize, u8)], memo: Vec<f64>, evals: usize, behind: &'b [bool] }
impl Vals<'_, '_> {
    /// the layers of operator j with the holders of `mask` (indices into inf) reaching it and operator b behind it (NO: nobody); −∞: no such places around it
    fn at(&mut self, j: usize, mask: u32, b: usize) -> f64 {
        let key = (j * (self.n + 1) + b.min(self.n)) << self.inf.len() | mask as usize;   // (a table of all of them: NaN = not asked yet)
        if !self.memo[key].is_nan() { return self.memo[key]; }
        for k in 0..self.n { self.ev.set(k, 1000 + 10 * k as i32, 1000, 1); }
        self.ev.set(j, 0, 0, 1);
        let mut orth = vec![(-1, 0), (1, 0), (0, 1), (0, -1)]; let mut diag = vec![(1, 1), (1, -1), (-1, 1), (-1, -1)];
        let to = |c: (i32, i32)| VEC.iter().position(|x| *x == (-c.0, -c.1)).unwrap();
        let has = |k: usize, how: u8| (0..self.inf.len()).any(|i| mask >> i & 1 == 1 && self.inf[i] == (k, how));
        let mut ok = true;
        // the tile behind goes to b; with nobody behind it stays empty where that matters, else it is the last one taken
        let c = orth.pop().unwrap();
        if b == NO { if !self.behind[j] { orth.insert(0, c); } } else { self.ev.set(b, c.0, c.1, if has(b, FRONT) { to(c) } else { 0 }); }
        for how in [FRONT, AROUND] { for i in 0..self.inf.len() {
            let (k, h) = self.inf[i];
            if mask >> i & 1 == 0 || h != how || k == b { continue; }
            if k == j || (how == AROUND && has(k, FRONT)) { ok &= k != j; continue; }
            match if how == AROUND { diag.pop().or_else(|| orth.pop()) } else { orth.pop() } { Some(c) => self.ev.set(k, c.0, c.1, if how == FRONT { to(c) } else { 0 }), None => ok = false }
        } }
        let v = if ok { self.evals += 1; self.ev.one(j) } else { f64::NEG_INFINITY };
        self.memo[key] = v;
        v
    }
}

/// the map: which relation sets it holds, and how
/// `n`: the steps of `place` since fit() began; past `lim` it ends when `have` (a way is known already: only a nearer one is looked for)
struct Map { near: Option<Near>, tiles: Vec<Tile>, ok: Vec<Vec<bool>>, base: Vec<(Tile, usize)>, seen: HashMap<Vec<Rel>, bool>, n: Cell<usize>, lim: usize, have: Cell<bool> }
/// the map in bits (128 tiles at most), for `alone`: per operator the tiles it may stand on; per tile the ones next to it, all eight and the four of VEC
struct Near { ok: Vec<u128>, eight: Vec<u128>, four: Vec<u128>, to: Vec<[u8; 4]>, two: Vec<u128>, to2: Vec<[u8; 4]> }
impl Near {
    fn new(tiles: &[Tile], ok: &[Vec<bool>]) -> Option<Near> {
        if tiles.len() > 128 { return None; }
        let set = |f: &dyn Fn(usize) -> bool| (0..tiles.len()).filter(|&t| f(t)).fold(0u128, |m, t| m | 1 << t);
        let d = |a: usize, b: usize| (tiles[b].0 - tiles[a].0, tiles[b].1 - tiles[a].1);
        Some(Near { ok: ok.iter().map(|o| set(&|t| o[t])).collect(),
            eight: (0..tiles.len()).map(|a| set(&|b| a != b && d(a, b).0.abs() <= 1 && d(a, b).1.abs() <= 1)).collect(),
            four: (0..tiles.len()).map(|a| set(&|b| VEC.contains(&d(a, b)))).collect(),
            to: (0..tiles.len()).map(|a| [0, 1, 2, 3].map(|q| (0..tiles.len()).find(|&b| d(a, b) == VEC[q]).unwrap_or(255) as u8)).collect(),
            two: (0..tiles.len()).map(|a| set(&|b| VEC.iter().any(|v| d(a, b) == (2 * v.0, 2 * v.1)))).collect(),
            to2: (0..tiles.len()).map(|a| [0, 1, 2, 3].map(|q| (0..tiles.len()).find(|&b| d(a, b) == (2 * VEC[q].0, 2 * VEC[q].1)).unwrap_or(255) as u8)).collect() })
    }
    /// is there a place for g[k..]? `pos` / `dir`: tile and facing of those placed (255: none). The same question as Map::place with an `f` that stops at once
    fn any(&self, g: &[usize], k: usize, rels: &[Rel], pos: &mut [u8], dir: &mut [u8], used: u128) -> bool {
        if k == g.len() { return true; }
        let u = g[k]; let mut c = self.ok[u] & !used;
        for x in rels { let v = if x.0 == u { x.1 } else if x.1 == u { x.0 } else { continue }; if pos[v] != 255 { c &= match x.2 { AROUND => self.eight[pos[v] as usize], AHEAD => self.two[pos[v] as usize], _ => self.four[pos[v] as usize] }; } }
        while c != 0 {
            let t = c.trailing_zeros() as u8; c &= c - 1; pos[u] = t;
            let mut set = [(0usize, 0u8); 16]; let mut ns = 0; let mut fits = true;   // (the facings this step gives)
            for x in rels {
                if x.2 == AROUND || (x.0 != u && x.1 != u) || pos[x.0] == 255 || pos[x.1] == 255 { continue; }
                // the holder faces the one in front of it, turns its back on the one behind
                let need = if x.2 == AHEAD { self.to2[pos[x.0] as usize].iter().position(|&b| b == pos[x.1]) } else if x.2 == FRONT { self.to[pos[x.0] as usize].iter().position(|&b| b == pos[x.1]) } else { self.to[pos[x.1] as usize].iter().position(|&b| b == pos[x.0]) }.unwrap() as u8;
                if dir[x.0] == 255 { dir[x.0] = need; set[ns] = (x.0, need); ns += 1; } else if dir[x.0] != need { fits = false; break; }
            }
            if fits && self.any(g, k + 1, rels, pos, dir, used | 1 << t) { return true; }
            for z in &set[..ns] { dir[z.0] = 255; }
            pos[u] = 255;
        }
        false
    }
}
impl Map {
    /// the groups of operators tied together, each in an order in which every operator is tied to an earlier one
    fn groups(n: usize, rels: &[Rel]) -> Vec<Vec<usize>> {
        let mut done = vec![false; n]; let mut out = vec![];
        let deg = |u: usize| rels.iter().filter(|x| x.0 == u || x.1 == u).count();
        let mut by: Vec<usize> = (0..n).filter(|&u| deg(u) > 0).collect(); by.sort_by_key(|&u| std::cmp::Reverse(deg(u)));
        for u in by {
            if done[u] { continue; }
            done[u] = true; let mut g = vec![u]; let mut i = 0;
            while i < g.len() { let a = g[i]; i += 1; for x in rels { for (p, q) in [(x.0, x.1), (x.1, x.0)] { if p == a && !done[q] { done[q] = true; g.push(q); } } } }
            out.push(g);
        }
        out
    }
    /// every way to place `g[k..]` (rels: all of the group's); `f` returns true to stop
    fn place(&self, g: &[usize], k: usize, rels: &[Rel], pos: &mut Vec<Option<Tile>>, dir: &mut Vec<Option<usize>>, used: &mut HashSet<Tile>, f: &mut dyn FnMut(&mut Vec<Option<Tile>>, &mut Vec<Option<usize>>, &mut HashSet<Tile>) -> bool) -> bool {
        if k == g.len() { return f(pos, dir, used); }
        self.n.set(self.n.get() + 1);
        if self.have.get() && self.n.get() > self.lim { return true; }
        let u = g[k];
        let tied = |x: &&Rel| (x.0 == u && pos[x.1].is_some()) || (x.1 == u && pos[x.0].is_some());
        let near: Option<(Tile, i32)> = rels.iter().find(tied).map(|x| (pos[if x.0 == u { x.1 } else { x.0 }].unwrap(), if x.2 == AHEAD { 2 } else { 1 }));
        // the tile it stands on first: few moves
        let mut c: Vec<usize> = (0..self.tiles.len()).filter(|&t| self.ok[u][t] && !used.contains(&self.tiles[t]) && near.map(|(p, k)| (p.0 - self.tiles[t].0).abs() <= k && (p.1 - self.tiles[t].1).abs() <= k).unwrap_or(true)).collect();
        c.sort_by_key(|&t| self.tiles[t] != self.base[u].0);
        for t in c {
            let t = self.tiles[t]; let old = dir.clone(); pos[u] = Some(t);
            let fits = rels.iter().filter(|x| x.0 == u || x.1 == u).all(|x| {
                let (a, b) = match (pos[x.0], pos[x.1]) { (Some(a), Some(b)) => (a, b), _ => return true };
                let d = (b.0 - a.0, b.1 - a.1);
                if x.2 == AROUND { return d.0.abs() <= 1 && d.1.abs() <= 1; }
                let need = match VEC.iter().position(|v| if x.2 == AHEAD { (2 * v.0, 2 * v.1) == d } else { *v == if x.2 == FRONT { d } else { (-d.0, -d.1) } }) { Some(q) => q, None => return false };
                match dir[x.0] { Some(q) => q == need, None => { dir[x.0] = Some(need); true } }
            });
            if fits { used.insert(t); let stop = self.place(g, k + 1, rels, pos, dir, used, f); used.remove(&t); if stop { pos[u] = None; *dir = old; return true; } }
            pos[u] = None; *dir = old;
        }
        false
    }
    /// can the group of the relations tied to `u` stand anywhere on the map, alone?
    fn alone(&mut self, rels: &[Rel], u: usize) -> bool {
        let n = self.base.len();
        let g = match Self::groups(n, rels).into_iter().find(|g| g.contains(&u)) { Some(g) => g, None => return true };
        let mut rs: Vec<Rel> = rels.iter().filter(|x| g.contains(&x.0)).copied().collect(); rs.sort();
        if let Some(v) = self.seen.get(&rs) { return *v; }
        if let Some(m) = &self.near { let v = m.any(&g, 0, &rs, &mut vec![255; n], &mut vec![255; n], 0); self.seen.insert(rs, v); return v; }
        self.have.set(false);
        let v = self.place(&g, 0, &rs, &mut vec![None; n], &mut vec![None; n], &mut HashSet::new(), &mut |_, _, _| true);
        self.seen.insert(rs, v); v
    }
    /// the operators without a relation on the tiles left: where they stand if they can, else moved along a chain of free places (None: no room)
    fn rest(&self, pos: &[Option<Tile>], used: &HashSet<Tile>) -> Option<Vec<Tile>> {
        let n = pos.len(); let mut at: HashMap<Tile, usize> = HashMap::new(); let mut out: Vec<Option<Tile>> = pos.to_vec();
        for u in 0..n { if out[u].is_none() && !used.contains(&self.base[u].0) { out[u] = Some(self.base[u].0); at.insert(self.base[u].0, u); } }
        for u in 0..n {
            if out[u].is_some() { continue; }
            let mut from: HashMap<Tile, usize> = HashMap::new(); let mut q = vec![u]; let mut i = 0; let mut end = None;
            'a: while i < q.len() { let a = q[i]; i += 1; for (k, t) in self.tiles.iter().enumerate() {
                if !self.ok[a][k] || used.contains(t) || from.contains_key(t) { continue; }
                from.insert(*t, a);
                match at.get(t) { None => { end = Some(*t); break 'a; } Some(&o) => q.push(o) }
            } }
            let mut t = end?;
            loop { let a = from[&t]; let was = out[a]; out[a] = Some(t); at.insert(t, a); if a == u { break; } t = was.unwrap(); }
        }
        Some(out.into_iter().map(|x| x.unwrap()).collect())
    }
    /// the relation set on the map, moving few operators (of the first `tries` ways to place it), fewer than `below`: (tile, facing) per operator
    fn fit(&self, rels: &[Rel], tries: usize, below: usize) -> Option<(Vec<(Tile, usize)>, usize)> {
        self.n.set(0); self.have.set(below != NO);
        let n = self.base.len(); let gs = Self::groups(n, rels); let mut best: Option<(Vec<(Tile, usize)>, usize)> = None; let mut left = tries;
        fn go(m: &Map, gs: &[Vec<usize>], rels: &[Rel], pos: &mut Vec<Option<Tile>>, dir: &mut Vec<Option<usize>>, used: &mut HashSet<Tile>, best: &mut Option<(Vec<(Tile, usize)>, usize)>, left: &mut usize, below: usize) -> bool {
            let mv = (0..pos.len()).filter(|&u| pos[u].map(|t| (t, dir[u].unwrap_or(m.base[u].1)) != m.base[u]).unwrap_or(false)).count();
            if mv >= best.as_ref().map(|b| b.1).unwrap_or(below) { return false; }
            if let Some(g) = gs.first() {
                let rs: Vec<Rel> = rels.iter().filter(|x| g.contains(&x.0)).copied().collect();
                return m.place(g, 0, &rs, pos, dir, used, &mut |p, d, s| go(m, &gs[1..], rels, p, d, s, best, left, below));
            }
            if let Some(t) = m.rest(pos, used) {
                let w: Vec<(Tile, usize)> = t.iter().enumerate().map(|(u, t)| (*t, dir[u].unwrap_or(m.base[u].1))).collect();
                let mv = w.iter().zip(&m.base).filter(|(a, b)| a != b).count();
                if mv < best.as_ref().map(|b| b.1).unwrap_or(below) { *best = Some((w, mv)); m.have.set(true); }
                *left = left.saturating_sub(1);
            }
            *left == 0 && best.is_some()
        }
        go(self, &gs, rels, &mut vec![None; n], &mut vec![None; n], &mut HashSet::new(), &mut best, &mut left, below);
        best
    }
}

/// the layers of a layout: (permanent, temporary, per bond: permanent + prep)
fn by_bond(tab: &Tab, r: &Read, pcs: &[&Value], ev: &mut LpEval, w: &[(Tile, usize)]) -> (f64, f64, Vec<(String, f64)>) {
    for (k, x) in w.iter().enumerate() { ev.set(k, x.0 .0, x.0 .1, x.1); }
    let (t, m, mut by) = ev.full();
    if !r.posh.is_empty() { let at: Vec<_> = pcs.iter().zip(w).map(|(p, x)| (*p, x.0, x.1)).collect(); for b in &r.active {
        let only: HashMap<String, f64> = r.active.iter().map(|x| (x.clone(), if x == b { 1.0 } else { 0.0 })).collect();
        let p = prep_positional(tab, &r.active, &at, Some(&only), r.pt.as_ref()); if p != 0.0 { match by.iter_mut().find(|x| x.0 == *b) { Some(x) => x.1 += p, None => by.push((b.clone(), p)) } }
    } }
    (t, m, by)
}
/// by_bond of a state's layout (its `start`, else the board as it stands)
pub fn layers(tab: &Tab, st: &Value) -> Result<Vec<(String, f64)>, String> {
    let r = read(tab, st)?; let pcs = pieces(&r, st); let w: Vec<(Tile, usize)> = r.mov.iter().map(|&i| r.w[i]).collect();
    let at0: Vec<(i32, i32, usize)> = w.iter().map(|x| (x.0 .0, x.0 .1, x.1)).collect();
    let mut ev = LpEval::new(&tab.lp, &r.units, &at0, st.get("bonds"), r.round, r.kind); ev.set_rate_kind(r.rk.clone());
    Ok(by_bond(tab, &r, &pcs, &mut ev, &w).2)
}
/// the records of the movable operators
fn pieces<'v>(r: &Read, st: &'v Value) -> Vec<&'v Value> { r.mov.iter().map(|&i| st["pieces"].as_array().unwrap().iter().rev().find(|p| p["uid"].as_i64() == Some(r.order[i])).unwrap()).collect() }

/// a decision: a holder's (front, behind, two in front) partners and the most they add, or whether operator t is next to Mon3tr m
enum Dec { Of(usize, Vec<(usize, usize, usize, f64)>), Next(usize, usize, f64) }
struct Node { ub: f64, k: usize, a: Vec<u16>, tight: bool }
impl PartialEq for Node { fn eq(&self, o: &Self) -> bool { self.cmp(o) == std::cmp::Ordering::Equal } }
impl Eq for Node {}
impl PartialOrd for Node { fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> { Some(self.cmp(o)) } }
/// (bounds that differ by the rounding of their sums are equal: of those the set with the most decisions goes first)
fn step(v: f64) -> f64 { (v * 1e8).round() }
impl Ord for Node { fn cmp(&self, o: &Self) -> std::cmp::Ordering { step(self.ub).total_cmp(&step(o.ub)).then(self.k.cmp(&o.k)).then_with(|| o.a.cmp(&self.a)) } }

/// the optimum as crate::theory::opt_state_w gives its layout: the board itself when no layout has more, else of the equal ones looked at (TIES) the one that moves
/// the fewest operators. Err: a trait this does not cover, or no layout within MOST steps
pub fn best(tab: &Tab, st: &Value, bw: Option<&HashMap<String, f64>>) -> Result<crate::theory::Out, String> {
    let t0 = std::time::Instant::now();
    let o = run(tab, st, bw, &Cfg { want: 1, tol: 0.0, pops: TIES }, true)?;
    let r = read(tab, st)?; let pcs = pieces(&r, st);
    let (plan, moved) = match o.sols.into_iter().next() { Some(s) => (s.plan, s.moved), None if o.sure => (r.order.iter().zip(&r.w).map(|(u, x)| (*u, x.0, x.1)).collect::<Vec<_>>(), 0), None => return Err(format!("no layout in {} steps", o.pops)) };
    let w: Vec<(Tile, usize)> = r.mov.iter().map(|&i| (plan[i].1, plan[i].2)).collect();
    let at: Vec<(i32, i32, usize)> = w.iter().map(|x| (x.0 .0, x.0 .1, x.1)).collect();
    let mut ev = LpEval::new(&tab.lp, &r.units, &at, st.get("bonds"), r.round, r.kind); ev.set_rate_kind(r.rk.clone()); ev.bw = bw;
    let (total, temp, perm) = ev.full();
    let pos = if r.posh.is_empty() { 0.0 } else { prep_positional(tab, &r.active, &pcs.iter().zip(&w).map(|(p, x)| (*p, x.0, x.1)).collect::<Vec<_>>(), bw, r.pt.as_ref()) };
    Ok(crate::theory::Out { plan, perm, total, temp, pos, sum: total + temp + pos, moved, evals: o.evals, ms: t0.elapsed().as_secs_f64() * 1000.0, skipped: o.skipped })
}
/// the value alone of the best layout (the layers, weighted by `bw`), no layout made
pub fn value(tab: &Tab, st: &Value, bw: Option<&HashMap<String, f64>>) -> Result<f64, String> {
    let o = run(tab, st, bw, &Cfg { want: 1, tol: 0.0, pops: 0 }, true)?;
    if let Some(s) = o.skipped { return Err(s.into()); }
    match o.sols.first() { Some(s) => Ok(s.v), None if o.sure => Ok(o.v0), None => Err(format!("no layout in {} steps", o.pops)) }
}
pub fn solve(tab: &Tab, st: &Value, bw: Option<&HashMap<String, f64>>, cfg: &Cfg) -> Result<Out, String> { run(tab, st, bw, cfg, false) }
/// `one`: for `best` — nothing found and `sure`: the board as it stands is the optimum
fn run(tab: &Tab, st: &Value, bw: Option<&HashMap<String, f64>>, cfg: &Cfg, one: bool) -> Result<Out, String> {
    let t0 = std::time::Instant::now();
    let r = read(tab, st)?; let n = r.mov.len();
    let mut out = Out { sols: vec![], v0: 0.0, pops: 0, evals: 0, ms: 0.0, sure: true, skipped: None };
    let pcs = pieces(&r, st);
    let base: Vec<(Tile, usize)> = r.mov.iter().map(|&i| r.w[i]).collect();
    let at0: Vec<(i32, i32, usize)> = base.iter().map(|x| (x.0 .0, x.0 .1, x.1)).collect();
    let new = || { let mut ev = LpEval::new(&tab.lp, &r.units, &at0, st.get("bonds"), r.round, r.kind); ev.set_rate_kind(r.rk.clone()); ev.bw = bw; ev };
    let mut whole = new();
    let prep = |w: &[(Tile, usize)], bw: Option<&HashMap<String, f64>>| if r.posh.is_empty() { 0.0 } else { prep_positional(tab, &r.active, &pcs.iter().zip(w).map(|(p, x)| (*p, x.0, x.1)).collect::<Vec<_>>(), bw, r.pt.as_ref()) };
    let mut value = |w: &[(Tile, usize)]| { for (k, x) in w.iter().enumerate() { whole.set(k, x.0 .0, x.0 .1, x.1); } let (t, m) = whole.sums(); t + m + prep(w, bw) };
    out.v0 = value(&base);
    if r.tokens { out.skipped = Some("tokens"); } else if !r.legal_base { out.skipped = Some("illegal"); }
    if out.skipped.is_some() { return Ok(out); }

    // who reaches whom
    let (mut inf, mut front, mut behind): (Vec<(usize, u8)>, Vec<bool>, Vec<bool>) = (vec![], vec![false; n], vec![false; n]);
    for k in 0..n {
        let (f, b, a) = tab.lp.reach(&r.units[k].form)?;
        if f { inf.push((k, FRONT)); front[k] = true; }
        if a { inf.push((k, AROUND)); }
        behind[k] = b;
    }
    if inf.len() > 12 { return Err(format!("{} holders", inf.len())); }
    let (nb, full) = (behind.clone(), (1u32 << inf.len()) - 1);
    let mut va = Vals { ev: new(), n, inf: &inf, memo: vec![f64::NAN; (n * (n + 1)) << inf.len()], evals: 0, behind: &nb };
    let bs = |t: usize| -> Vec<usize> { if nb[t] { (0..n).filter(|&b| b != t).chain([NO]).collect() } else { vec![NO] } };
    // the most a holder adds to an operator, in any company
    let add = |va: &mut Vals, i: usize, t: usize| -> f64 {
        let mut g = 0f64;
        if inf[i].0 != t { for b in bs(t) { for m in 0..=full { if m >> i & 1 == 0 { let (x, y) = (va.at(t, m, b), va.at(t, m | 1 << i, b)); if x.is_finite() && y.is_finite() { g = g.max(y - x); } } } } }
        g
    };
    let far: Vec<(Tile, usize)> = (0..n).map(|k| ((1000 + 10 * k as i32, 1000), 1)).collect();
    let p0 = prep(&far, bw);
    let mut dec: Vec<Dec> = vec![];
    let gain: Vec<Vec<f64>> = (0..inf.len()).map(|i| (0..n).map(|t| add(&mut va, i, t)).collect()).collect();
    // the prep layers of a holder with these partners (its own share is in p0)
    let pv = |x: usize, f: usize, b: usize, s: usize| -> f64 { let mut w = far.clone(); w[x] = ((0, 0), 1); if f != NO { w[f] = ((0, 1), 0); } if s != NO { w[s] = ((0, 2), 0); } if b != NO { w[b] = ((0, -1), 0); } prep(&w, bw) - p0 };
    // (the holders whose prep trait reaches two tiles ahead)
    let far2: Vec<bool> = (0..n).map(|x| r.pt.as_ref().map(|p| p.slot(r.order[r.mov[x]], 2)).unwrap_or(false)).collect();
    let mut tabs: Vec<HashMap<(usize, usize, usize), f64>> = vec![HashMap::new(); n];
    for x in 0..n {
        let pos = r.posh.contains(&r.mov[x]);
        if !front[x] && !behind[x] && !pos { continue; }
        let fi = inf.iter().position(|i| *i == (x, FRONT));
        let mut gb = vec![0f64; n];
        if nb[x] { for t in 0..n { if t != x { for m in 0..=full { let (a, b) = (va.at(x, m, NO), va.at(x, m, t)); if a.is_finite() && b.is_finite() { gb[t] = gb[t].max(b - a); } } } } }
        let one: Vec<(f64, f64)> = (0..n).map(|t| if t == x || !pos { (0.0, 0.0) } else { (pv(x, t, NO, NO), pv(x, NO, t, NO)) }).collect();
        let ahead: Vec<f64> = (0..n).map(|t| if t == x || !far2[x] { 0.0 } else { pv(x, NO, NO, t) }).collect();
        let mut opts = vec![];
        for f in (0..n).chain([NO]) { for b in (0..n).chain([NO]) {
            if f == x || b == x || (f == b && f != NO) { continue; }
            let two = f != NO && b != NO;
            let p = if !pos { 0.0 } else if two { pv(x, f, b, NO) } else if f != NO { one[f].0 } else if b != NO { one[b].1 } else { 0.0 };
            let (gf, gn) = (if f == NO { 0.0 } else { fi.map(|i| gain[i][f]).unwrap_or(0.0) }, if b == NO { 0.0 } else { gb[b] });
            // a partner that adds nothing is nobody
            if f != NO && gf <= EPS && p <= (if b == NO { 0.0 } else { one[b].1 }) + EPS { continue; }
            if b != NO && gn <= EPS && p <= (if f == NO { 0.0 } else { one[f].0 }) + EPS { continue; }
            if pos { tabs[x].insert((f, b, NO), p); }
            opts.push((f, b, NO, p + gf + gn));
            for s in 0..n { if ahead[s] > EPS && s != f && s != b { tabs[x].insert((f, b, s), p + ahead[s]); opts.push((f, b, s, p + ahead[s] + gf + gn)); } }
        } }
        opts.sort_by(|a, b| b.3.total_cmp(&a.3));
        if opts.len() > 1 { dec.push(Dec::Of(x, opts)); }
    }
    dec.sort_by(|a, b| match (a, b) { (Dec::Of(_, a), Dec::Of(_, b)) => b[0].3.total_cmp(&a[0].3), _ => std::cmp::Ordering::Equal });
    for (i, &(m, how)) in inf.iter().enumerate() { if how == AROUND { for t in 0..n { if gain[i][t] > EPS { dec.push(Dec::Next(m, t, gain[i][t])); } } } }
    // the most the open decisions add
    let mut open = vec![0f64; dec.len() + 1];
    for k in (0..dec.len()).rev() { open[k] = open[k + 1] + match &dec[k] { Dec::Of(_, o) => o[0].3, Dec::Next(_, _, g) => *g }; }

    let rels_of = |a: &[u16]| -> (Vec<Rel>, f64) {
        let (mut rs, mut p) = (vec![], 0.0);
        for (d, &c) in dec.iter().zip(a) { match d {
            Dec::Of(x, o) => { let (f, b, s, _) = o[c as usize]; if f != NO { rs.push((*x, f, FRONT)); } if b != NO { rs.push((*x, b, BEHIND)); } if s != NO { rs.push((*x, s, AHEAD)); } p += tabs[*x].get(&(f, b, s)).copied().unwrap_or(0.0); }
            Dec::Next(m, t, _) => if c == 0 { rs.push((*m, *t, AROUND)); },
        } }
        (rs, p)
    };
    // a set as the formula sees it: per operator who reaches it (bits of inf), who is behind it
    let at_inf: Vec<[Option<usize>; 3]> = (0..n).map(|x| [FRONT, BEHIND, AROUND].map(|h| inf.iter().position(|i| *i == (x, h)))).collect();
    let seen_as = |rs: &[Rel]| -> (Vec<u32>, Vec<usize>) {
        let (mut mask, mut b) = (vec![0u32; n], vec![NO; n]);
        for x in rs { if x.2 == AHEAD { } else if x.2 == BEHIND { if nb[x.0] { b[x.0] = x.1; } } else if let Some(i) = at_inf[x.0][x.2 as usize] { mask[x.1] |= 1 << i; } }
        (mask, b)
    };
    // what an option of a decision adds to the prep layers
    let popt: Vec<Vec<f64>> = dec.iter().map(|d| match d { Dec::Of(x, o) => o.iter().map(|&(f, b, s, _)| tabs[*x].get(&(f, b, s)).copied().unwrap_or(0.0)).collect(), Dec::Next(..) => vec![] }).collect();
    let taken: HashSet<Tile> = (0..r.order.len()).filter(|i| !r.mov.contains(i)).map(|i| r.w[i].0).collect();
    let tiles: Vec<Tile> = r.tiles.iter().copied().filter(|t| !taken.contains(t)).collect();
    let ok: Vec<Vec<bool>> = r.mov.iter().map(|&i| tiles.iter().map(|t| r.okt(i, *t)).collect()).collect();
    let mut map = Map { near: Near::new(&tiles, &ok), tiles, ok, base: base.clone(), seen: HashMap::new(), n: Cell::new(0), lim: 1500, have: Cell::new(false) };

    // for `tight`, per holder decision: the prep layers by the operator in front (n: nobody; −∞: not an option), by the one behind, and the most of all
    struct Hold { x: usize, bit: Option<usize>, by_f: Vec<f64>, by_b: Vec<f64>, most: f64 }
    let hold: Vec<Hold> = dec.iter().zip(&popt).filter_map(|(d, ps)| match d { Dec::Of(x, o) => {
        let (mut by_f, mut by_b, mut most) = (vec![f64::NEG_INFINITY; n + 1], vec![f64::NEG_INFINITY; n + 1], f64::NEG_INFINITY);
        for (&(f, b, _, _), &p) in o.iter().zip(ps) { let (f, b) = (f.min(n), b.min(n)); by_f[f] = by_f[f].max(p); by_b[b] = by_b[b].max(p); most = most.max(p); }
        Some(Hold { x: *x, bit: at_inf[*x][FRONT as usize], by_f, by_b, most }) } Dec::Next(..) => None }).collect();
    // the most a set can reach with its open decisions taken in the best way, the map left aside (None: too many holders left)
    let tight = |va: &mut Vals, k: usize, p: f64, mask: &[u32], bh: &[usize]| -> Option<f64> {
        let left = &hold[k.min(hold.len())..];
        let rs: Vec<&Hold> = left.iter().filter(|h| h.bit.is_some()).collect(); let m = rs.len();
        if m > LEFT { return None; }
        let mut sum = p0 + p; let mut around = vec![0u32; n]; let mut back: Vec<Option<&Hold>> = vec![None; n];
        for h in left { if nb[h.x] { back[h.x] = Some(h); } else if h.bit.is_none() { sum += h.most; } }
        for d in &dec[k..] { if let Dec::Next(a, t, _) = d { around[*t] |= 1 << at_inf[*a][AROUND as usize].unwrap(); } }
        // operator j with the group `ms` in front of it
        let most = |va: &mut Vals, j: usize, ms: u32| -> f64 {
            let mut g = f64::NEG_INFINITY; let mut sub = around[j];
            loop {
                match back[j] { None => g = g.max(va.at(j, ms | sub, bh[j])),
                    Some(h) => for (b, &pb) in h.by_b.iter().enumerate() { if pb > f64::NEG_INFINITY { g = g.max(va.at(j, ms | sub, if b == n { NO } else { b }) + if h.bit.is_some() { 0.0 } else { pb }); } } }
                if sub == 0 { return g; } sub = (sub - 1) & around[j];
            }
        };
        let full = 1usize << m; let mut best = vec![f64::NEG_INFINITY; full];
        for t in 0..full { best[t] = (0..m).filter(|i| t >> i & 1 == 1).map(|i| rs[i].by_f[n]).sum(); }   // (those that reach nobody)
        let mut own = vec![0f64; full]; let mut next = vec![0f64; full];
        for j in 0..n {
            let can = (0..m).filter(|&i| rs[i].by_f[j] > f64::NEG_INFINITY).fold(0usize, |a, i| a | 1 << i);
            own[0] = most(va, j, mask[j]);
            if can == 0 { sum += own[0]; continue; }
            let mut s = can; while s != 0 {
                let (mut ms, mut q) = (mask[j], 0.0); for i in 0..m { if s >> i & 1 == 1 { ms |= 1 << rs[i].bit.unwrap(); q += rs[i].by_f[j]; } }
                own[s] = most(va, j, ms) + q; s = (s - 1) & can;
            }
            for t in 0..full { let c = t & can; let mut g = best[t] + own[0]; let mut s = c; while s != 0 { let v = best[t ^ s] + own[s]; if v > g { g = v; } s = (s - 1) & c; } next[t] = g; }
            std::mem::swap(&mut best, &mut next);
        }
        Some(sum + best[full - 1])
    };

    // best first
    let root = p0 + 0.0 + (0..n).map(|j| va.at(j, 0, NO)).sum::<f64>();
    let mut heap = BinaryHeap::from([Node { ub: root + open[0], k: 0, a: vec![], tight: false }]);
    let mut val = vec![0f64; n];
    let mut last: Option<(f64, Vec<Rel>)> = None;
    let mut first = 0usize;   // `one`: the steps when the first layout was found
    while let Some(nd) = heap.pop() {
        if one {
            match out.sols.first() {
                Some(s) => if nd.ub < s.v - EPS || out.pops >= first + cfg.pops || s.moved <= 1 { break; },
                None => { if nd.ub <= out.v0 + EPS { break; } if out.pops >= MOST { out.sure = false; break; } }   // nothing has more than the board itself
            }
        } else if !out.sols.is_empty() && out.pops >= cfg.pops { out.sure = false; break; }
        let (rs, p) = rels_of(&nd.a);
        if !nd.tight && nd.k < dec.len() && out.pops >= WARM {
            let (mask, bh) = seen_as(&rs);
            if let Some(u) = tight(&mut va, nd.k, p, &mask, &bh) {
                let u = u + 1e-10;   // (added up in another order)
                if !u.is_finite() { continue; }
                if u < nd.ub - EPS { heap.push(Node { ub: u, tight: true, ..nd }); continue; }
            }
        }
        out.pops += 1;
        if nd.k > 0 {   // the newest relations must fit on the map by themselves
            let u = match &dec[nd.k - 1] { Dec::Of(x, _) => *x, Dec::Next(m, _, _) => *m };
            if !map.alone(&rs, u) { continue; }
        }
        if nd.k < dec.len() {
            let (mut mask, mut bh) = seen_as(&rs);
            for j in 0..n { val[j] = va.at(j, mask[j], bh[j]); }
            // (the operator reached by the newest relation, the holder with the operator behind it)
            let c = match &dec[nd.k] { Dec::Of(_, o) => o.len(), Dec::Next(..) => 2 };
            for i in 0..c {
                let (hit, own, p) = match &dec[nd.k] {
                    Dec::Of(x, o) => { let (f, b, _, _) = o[i]; (if f != NO { at_inf[*x][FRONT as usize].map(|q| (f, 1u32 << q)) } else { None }, if b != NO && nb[*x] { Some((*x, b)) } else { None }, p + popt[nd.k][i]) }
                    Dec::Next(m, t, _) => (if i == 0 { at_inf[*m][AROUND as usize].map(|q| (*t, 1u32 << q)) } else { None }, None, p),
                };
                let (mut m0, mut b0) = (0, NO);
                if let Some((f, bit)) = hit { m0 = mask[f]; mask[f] |= bit; }
                if let Some((x, b)) = own { b0 = bh[x]; bh[x] = b; }
                let (u, w) = (hit.map(|h| h.0).unwrap_or(NO), own.map(|o| o.0).unwrap_or(NO));
                let (vu, vw) = (if u != NO { va.at(u, mask[u], bh[u]) } else { 0.0 }, if w != NO { va.at(w, mask[w], bh[w]) } else { 0.0 });
                let v = p0 + p + (0..n).map(|j| if j == u { vu } else if j == w { vw } else { val[j] }).sum::<f64>();
                if let Some((f, _)) = hit { mask[f] = m0; }
                if let Some((x, _)) = own { bh[x] = b0; }
                if v.is_finite() { let mut a = Vec::with_capacity(nd.k + 1); a.extend_from_slice(&nd.a); a.push(i as u16); heap.push(Node { ub: v + open[nd.k + 1], k: nd.k + 1, a, tight: false }); }
            }
            continue;
        }
        let mut key = rs.clone(); key.sort();
        if last.as_ref().map(|l| l.0 == nd.ub && l.1 == key).unwrap_or(false) { continue; }
        last = Some((nd.ub, key));
        if one {
            {
                // the pairs of a relation that does not stand on the board now: of each somebody moves
                let below = out.sols.first().map(|s| s.moved).unwrap_or(NO);
                let mut hit: Vec<usize> = vec![];
                for x in &rs { let (a, b) = (base[x.0], base[x.1]); let d = (b.0 .0 - a.0 .0, b.0 .1 - a.0 .1);
                    let stands = match x.2 { AROUND => d.0.abs() <= 1 && d.1.abs() <= 1, FRONT => VEC[a.1] == d, AHEAD => (2 * VEC[a.1].0, 2 * VEC[a.1].1) == d, _ => VEC[a.1] == (-d.0, -d.1) };
                    if !stands && !hit.contains(&x.0) && !hit.contains(&x.1) { hit.push(x.0); hit.push(x.1); } }
                if below != NO && hit.len() / 2 >= below { continue; }
            if let Some((w, moved)) = map.fit(&rs, if cfg.pops == 0 { 1 } else { 200 }, below) {
                if out.sols.is_empty() { first = out.pops; }
                let mut plan: Vec<(i64, Tile, usize)> = r.order.iter().enumerate().map(|(i, u)| (*u, r.w[i].0, r.w[i].1)).collect();
                for (k, &i) in r.mov.iter().enumerate() { plan[i].1 = w[k].0; plan[i].2 = w[k].1; }
                out.sols = vec![Sol { plan, v: nd.ub, sum: 0.0, by: vec![], rels: vec![], moved, named: nd.ub }];
            } }
            continue;
        }
        let get = |s: &[(String, f64)], b: &str| s.iter().find(|x| x.0 == b).map(|x| x.1).unwrap_or(0.0);
        let new = |by: &[(String, f64)]| out.sols.iter().all(|s| by.iter().chain(&s.by).any(|x| (get(by, &x.0) - get(&s.by, &x.0)).abs() >= cfg.tol) && by.iter().any(|x| x.1 > get(&s.by, &x.0) + 1e-6));
        // any way to place it first; the one that moves few only for a layout that is kept (and stays another one: a relation that comes about by chance)
        let mut got = None;
        for tries in [1, 200] {
            let (w, moved) = match map.fit(&rs, tries, NO) { Some(x) => x, None => break };
            let (t, m, by) = by_bond(tab, &r, &pcs, &mut va.ev, &w);
            if !new(&by) { break; }
            got = Some((w, moved, t, m, by));
        }
        let (w, moved, t, m, by) = match got { Some(x) => x, None => continue };
        let v = value(&w);
        let mut plan: Vec<(i64, Tile, usize)> = r.order.iter().enumerate().map(|(i, u)| (*u, r.w[i].0, r.w[i].1)).collect();
        for (k, &i) in r.mov.iter().enumerate() { plan[i].1 = w[k].0; plan[i].2 = w[k].1; }
        let uid = |k: usize| r.order[r.mov[k]];
        out.sols.push(Sol { plan, v, sum: t + m + prep(&w, None), by, rels: rs.iter().map(|x| (uid(x.0), uid(x.1), x.2)).collect(), moved, named: nd.ub });
        if out.sols.len() >= cfg.want { break; }
    }
    out.evals = va.evals; out.ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(out)
}

/// the best value over every layout there is, tried one by one (the check of `solve` on small boards): None above `most` layouts
pub fn brute(tab: &Tab, st: &Value, bw: Option<&HashMap<String, f64>>, most: f64) -> Result<Option<(f64, usize)>, String> {
    let r = read(tab, st)?; let n = r.mov.len();
    let pcs = pieces(&r, st);
    if st["pieces"].as_array().unwrap().iter().any(|p| truthy_str(p.get("at")) && truthy_str(p.get("kind"))) { return Ok(None); }
    let faces: Vec<bool> = (0..n).map(|k| r.posh.contains(&r.mov[k]) || matches!(tab.lp.hk(&r.units[k].form), 1 | 2)).collect();
    let size: f64 = (0..n).map(|k| (r.tiles.len() - k.min(r.tiles.len())) as f64 * if faces[k] { 4.0 } else { 1.0 }).product();
    if size > most { return Ok(None); }
    let at0: Vec<(i32, i32, usize)> = r.mov.iter().map(|&i| (r.w[i].0 .0, r.w[i].0 .1, r.w[i].1)).collect();
    let mut ev = LpEval::new(&tab.lp, &r.units, &at0, st.get("bonds"), r.round, r.kind); ev.set_rate_kind(r.rk.clone()); ev.bw = bw;
    let mut w: Vec<(Tile, usize)> = vec![((0, 0), 1); n]; let (mut best, mut cnt) = (f64::NEG_INFINITY, 0usize);
    fn go(k: usize, r: &Read, faces: &[bool], w: &mut Vec<(Tile, usize)>, f: &mut dyn FnMut(&[(Tile, usize)])) {
        if k == w.len() { return f(w); }
        for t in &r.tiles { if !r.okt(r.mov[k], *t) || w[..k].iter().any(|x| x.0 == *t) { continue; } for d in 0..if faces[k] { 4 } else { 1 } { w[k] = (*t, d); go(k + 1, r, faces, w, f); } }
    }
    go(0, &r, &faces, &mut w, &mut |w| {
        cnt += 1; for (k, x) in w.iter().enumerate() { ev.set(k, x.0 .0, x.0 .1, x.1); }
        let (t, m) = ev.sums(); let p = if r.posh.is_empty() { 0.0 } else { prep_positional(tab, &r.active, &pcs.iter().zip(w).map(|(p, x)| (*p, x.0, x.1)).collect::<Vec<_>>(), bw, r.pt.as_ref()) };
        best = best.max(t + m + p);
    });
    Ok(if cnt > 0 { Some((best, cnt)) } else { None })
}
