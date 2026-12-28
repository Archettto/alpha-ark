//! The theoretical optimum of the predicted bond layers, computed in the engine from the frozen layer table ECON_STAKE_TAB names.
//! Used by the battle-free rounds of ECON_STAKE (crate::stake), the layer plans (crate::laychoice) and the swap hints
//! (crate::swapchoice).
//!
//! The value of a layout = the permanent + temporary battle layers (crate::lpfeat::LpEval) + the positional prep layers
//! (prep_positional). Steepest ascent over whole layouts from the board as it stands: an operator to a free legal tile, two
//! operators swapped, a holder (front / behind trait or a positional prep trait) turned, and the link in one step; the best
//! improving neighbour (ties to fewer moved operators, stable sort) is taken while the time cap lasts; at the end every move the
//! value does not need is undone. A board with a summon on it is left as it is.
use crate::lpfeat::{LpEval, LpTab, LpUnit};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};

pub(crate) const DIRS: [&str; 4] = ["UP", "RIGHT", "DOWN", "LEFT"];
pub(crate) const VEC: [(i32, i32); 4] = [(1, 0), (0, 1), (-1, 0), (0, -1)];
fn dir_ix(s: &str) -> Option<usize> { DIRS.iter().position(|d| *d == s) }

struct PGar { k: String, et: String, count: f64, multi: f64, behind: bool, bond: Vec<String> }
struct PChess { sell: f64, g: Vec<String>, bonds: Vec<String> }
pub struct Tab { pub lp: LpTab, gar: HashMap<String, PGar>, chess: HashMap<String, PChess>, posk: Vec<String>, place_c: HashMap<String, String>, place_t: HashMap<String, String> }

fn strs(v: Option<&Value>) -> Vec<String> { v.and_then(|x| x.as_array()).map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default() }

impl Tab {
    pub fn from_json(v: &Value) -> Result<Tab, String> {
        let lp = LpTab::from_json(v.get("lp").ok_or("stake tab: lp")?)?;
        let p = v.get("prep").ok_or("stake tab: prep")?;
        let gar = p.get("gar").and_then(|x| x.as_object()).ok_or("stake tab: prep.gar")?.iter().map(|(k, g)| (k.clone(), PGar {
            k: g.get("k").and_then(|x| x.as_str()).unwrap_or("").to_string(), et: g.get("et").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            count: g.get("count").and_then(|x| x.as_f64()).unwrap_or(0.0), multi: g.get("multi").and_then(|x| x.as_f64()).unwrap_or(1.0),
            behind: g.get("dir").and_then(|x| x.as_str()) == Some("behind"), bond: strs(g.get("bond")) })).collect();
        let chess = p.get("chess").and_then(|x| x.as_object()).ok_or("stake tab: prep.chess")?.iter().map(|(k, c)| (k.clone(), PChess {
            sell: c.get("sell").and_then(|x| x.as_f64()).unwrap_or(1.0), g: strs(c.get("g")), bonds: strs(c.get("bonds")) })).collect();
        let posk = strs(p.get("posk"));
        let pl = v.get("place").ok_or("stake tab: place")?;
        let m = |k: &str| pl.get(k).and_then(|x| x.as_object()).map(|o| o.iter().map(|(a, b)| (a.clone(), b.as_str().unwrap_or("all").to_string())).collect()).unwrap_or_default();
        Ok(Tab { lp, gar, chess, posk, place_c: m("chess"), place_t: m("tokens") })
    }
    pub fn load(path: &str) -> Result<Tab, String> {
        let s = std::fs::read_to_string(path).map_err(|e| format!("{}: {}", path, e))?;
        let v: Value = serde_json::from_str(&s).map_err(|e| format!("{}: {}", path, e))?;
        Tab::from_json(&v)
    }
}

/// ECON_STAKE_TAB's table (None: unset — the layer servers are used)
pub fn tab() -> Option<&'static Tab> {
    static T: std::sync::OnceLock<Option<Tab>> = std::sync::OnceLock::new();
    T.get_or_init(|| std::env::var("ECON_STAKE_TAB").ok().filter(|s| !s.is_empty()).map(|p| Tab::load(&p).unwrap_or_else(|e| panic!("ECON_STAKE_TAB: {}", e)))).as_ref()
}

pub(crate) type Tile = (i32, i32);
fn tile_of(v: &Value) -> Option<Tile> {
    let s = v.as_str()?;
    let mut it = s.split(',').map(|x| x.trim().parse::<i32>());
    let r = it.next()?.ok()?; let c = it.next()?.ok()?;
    if it.next().is_some() { return None; }
    Some((r, c))
}
pub(crate) fn truthy_str(v: Option<&Value>) -> bool { match v { None | Some(Value::Null) => false, Some(Value::String(s)) => !s.is_empty(), Some(Value::Bool(b)) => *b, Some(Value::Number(n)) => n.as_f64().map(|x| x != 0.0).unwrap_or(false), _ => true } }
/// Python `p.get('rec')` truthy: a non-empty object
fn rec_of(p: &Value) -> Option<&Value> { p.get("rec").filter(|r| r.as_object().map(|o| !o.is_empty()).unwrap_or(false)) }

/// the result (stake_tab.py ref's fields)
pub struct Out { pub plan: Vec<(i64, Tile, usize)>, pub perm: Vec<(String, f64)>, pub total: f64, pub temp: f64, pub pos: f64, pub sum: f64, pub moved: usize, pub evals: usize, pub ms: f64, pub skipped: Option<&'static str> }
impl Out {
    pub fn plan_json(&self) -> Value { Value::Array(self.plan.iter().map(|(u, t, d)| json!([u, format!("{},{}", t.0, t.1), DIRS[*d]])).collect()) }
    pub fn json(&self) -> Value {
        json!({ "plan": self.plan_json(), "perm": Value::Object(self.perm.iter().map(|(b, v)| (b.clone(), json!(v))).collect()), "total": self.total, "temp": self.temp,
                "pos": self.pos, "sum": self.sum, "moved": self.moved, "evals": self.evals, "ms": self.ms, "skipped": self.skipped })
    }
}

/// ECON_STAKE_BOND_W=<bondId>:<w>,… (e.g. visiShip:1.5): the hill climb's value of one permanent or
/// prep layer of that bond (1 for the others; temporary layers count 1). It only decides between layouts: the reported sums and the
/// layers a round adds are the unweighted prediction. Unset: the plain total.
pub(crate) fn bond_w(tab: &Tab) -> Option<&'static HashMap<String, f64>> {
    static W: std::sync::OnceLock<Option<HashMap<String, f64>>> = std::sync::OnceLock::new();
    W.get_or_init(|| {
        let s = std::env::var("ECON_STAKE_BOND_W").ok().filter(|s| !s.trim().is_empty())?;
        Some(s.split(',').filter(|x| !x.trim().is_empty()).map(|x| {
            let (b, w) = x.trim().split_once(':').unwrap_or_else(|| panic!("ECON_STAKE_BOND_W: {:?}: expected bondId:weight", x));
            let w: f64 = w.parse().ok().filter(|w: &f64| w.is_finite() && *w >= 0.0).unwrap_or_else(|| panic!("ECON_STAKE_BOND_W: bad weight {:?}", x));
            if !tab.chess.values().any(|c| c.bonds.iter().any(|y| y == b)) { panic!("ECON_STAKE_BOND_W: no bond {:?}", b); }
            (b.to_string(), w)
        }).collect())
    }).as_ref()
}

/// ECON_PREP_SIM: a state's own table of the prep layers that depend on places (crate::prepsim::table): per holder (slot, partner, layers per bond); slot 0: alone, 1 / 2: the
/// partner so many tiles in front, -1: behind
pub(crate) struct Prep(HashMap<i64, Vec<(i32, i64, Vec<(String, f64)>)>>);
impl Prep {
    pub fn of(st: &Value) -> Option<Prep> {
        let mut m: HashMap<i64, Vec<(i32, i64, Vec<(String, f64)>)>> = HashMap::new();
        for e in st.get("prep")?.as_array()? {
            let by = e[3].as_object()?.iter().map(|(b, v)| (b.clone(), v.as_f64().unwrap_or(0.0))).collect();
            m.entry(e[0].as_i64()?).or_default().push((e[1].as_i64()? as i32, e[2].as_i64()?, by));
        }
        Some(Prep(m))
    }
    /// does the operator's prep trait look at another one (in this slot)
    pub fn holds(&self, u: i64) -> bool { self.0.get(&u).map(|v| v.iter().any(|x| x.0 != 0)).unwrap_or(false) }
    pub fn slot(&self, u: i64, s: i32) -> bool { self.0.get(&u).map(|v| v.iter().any(|x| x.0 == s)).unwrap_or(false) }
    fn sum(&self, at: &[(&Value, Tile, usize)], wt: &dyn Fn(&String) -> f64) -> f64 {
        let mut n = 0.0;
        for x in at {
            let es = match x.0["uid"].as_i64().and_then(|u| self.0.get(&u)) { Some(v) => v, None => continue };
            let v = VEC[x.2];
            for s in [0, 1, 2, -1] {
                if !es.iter().any(|e| e.0 == s) { continue; }
                let t = (x.1 .0 + v.0 * s, x.1 .1 + v.1 * s);
                let u = match at.iter().rev().find(|o| o.1 == t).and_then(|o| o.0["uid"].as_i64()) { Some(u) => u, None => continue };
                for e in es.iter().filter(|e| e.0 == s && e.1 == u) { n += e.2.iter().map(|(b, l)| wt(b) * l).sum::<f64>(); }
            }
        }
        n
    }
}

/// common.prep_positional for the chess pieces at `at` (plan order: (piece, tile, dir)); `bw`: a layer of bond b counts bw[b]; `pt`: by the state's own table instead
pub(crate) fn prep_positional(tab: &Tab, active: &HashSet<String>, at: &[(&Value, Tile, usize)], bw: Option<&HashMap<String, f64>>, pt: Option<&Prep>) -> f64 {
    let wt = |b: &String| bw.and_then(|m| m.get(b)).copied().unwrap_or(1.0);
    if let Some(p) = pt { return p.sum(at, &wt); }
    let bonds_of = |p: &Value| -> f64 {
        let b: Vec<String> = match rec_of(p) { Some(r) => strs(r.get("bonds")), None => tab.chess.get(p["id"].as_str().unwrap_or("")).map(|c| c.bonds.clone()).unwrap_or_default() };
        b.iter().filter(|x| active.contains(*x)).map(wt).sum::<f64>()
    };
    let gars = |p: &Value| -> Vec<&PGar> { tab.chess.get(p["id"].as_str().unwrap_or("")).map(|c| c.g.iter().filter_map(|g| tab.gar.get(g)).collect()).unwrap_or_default() };
    // the Python dict: tile → the last entry on it, iterated in first-insertion order
    let mut keys: Vec<Tile> = vec![];
    for x in at { if !keys.contains(&x.1) { keys.push(x.1); } }
    let get = |t: Tile| at.iter().rev().find(|x| x.1 == t);
    let front = |x: &(&Value, Tile, usize), k: i32| { let (fr, fc) = VEC[x.2]; get((x.1 .0 + fr * k, x.1 .1 + fc * k)) };
    let add_bond = |g: &PGar| g.bond.iter().filter(|b| active.contains(*b)).map(wt).sum::<f64>() * g.count;
    let position = |x: &(&Value, Tile, usize), g: &PGar, amount: f64| -> f64 {
        let mut n = bonds_of(x.0) * amount;
        if let Some(o) = front(x, if g.behind { -1 } else { 1 }) { if o.0["uid"] != x.0["uid"] { n += bonds_of(o.0) * amount; } }
        n
    };
    let mut total = 0.0;
    for t in keys {
        let x = get(t).unwrap();
        for g in gars(x.0) {
            match g.k.as_str() {
                "SERVER_ADD_BOND_POSITION" => total += position(x, g, g.count),
                "SERVER_ADD_BOND_POSITION_COUNT_SELL_PRICE" => { let sell = tab.chess.get(x.0["id"].as_str().unwrap_or("")).map(|c| c.sell).unwrap_or(1.0); total += position(x, g, sell * g.multi); }
                "SERVER_FRONT_SAME_EFFECT_PREP_FIN" | "SERVER_FRONT_SAME_EFFECT_PREP_START" => {
                    let ev = if g.k.ends_with("FIN") { "SERVER_PREP_FIN" } else { "SERVER_PREP_START" };
                    let o = match front(x, 1) { Some(o) => o, None => continue };
                    for h in gars(o.0) {
                        if h.et != ev { continue; }
                        if h.k == "SERVER_ADD_BOND" { total += add_bond(h); } else if h.k == "SERVER_ADD_BOND_POSITION" { total += position(x, h, h.count); }
                    }
                }
                "SERVER_TRIGGER_ANOTHER" => {
                    let o = match front(x, 1) { Some(o) => o, None => continue };
                    for h in gars(o.0) { if h.et == "SERVER_GAIN" && h.k == "SERVER_ADD_BOND" { total += add_bond(h); } }
                }
                _ => {}
            }
        }
    }
    total
}

/// the prep layers by places of the board as it stands, as the search over layouts counts them (a check against crate::prepsim::by_bond)
pub fn prep_now(tab: &Tab, st: &Value) -> Option<f64> {
    let r = read(tab, st).ok()?;
    let at: Vec<(&Value, Tile, usize)> = r.mov.iter().filter_map(|&i| st["pieces"].as_array()?.iter().rev().find(|p| p["uid"].as_i64() == Some(r.order[i])).map(|p| (p, r.w[i].0, r.w[i].1))).collect();
    Some(prep_positional(tab, &r.active, &at, None, r.pt.as_ref()))
}
/// the rates' row of a state
fn round_kind(st: &Value) -> &'static str { if truthy_str(st.get("hidden")) { "hidden" } else if truthy_str(st.get("boss")) { "final" } else { "normal" } }
/// a relation that brings layers: (holder uid, partner uid, the partner's offsets that do, in the holder's frame: (n tiles ahead, n tiles to its right))
pub type Link = (u32, u32, Vec<(i32, i32)>);
/// the relations between two operators of the board as it stands that bring layers (the chosen layer plan fixes these relative places, the
/// placement model does the rest): with everybody else far away, is the pair worth more in its present relation than apart? Then every relation worth as much counts
pub fn links(tab: &Tab, st: &Value) -> Vec<Link> {
    let none: Vec<Value> = vec![];
    let ps: Vec<&Value> = st.get("pieces").and_then(|x| x.as_array()).unwrap_or(&none).iter().filter(|p| truthy_str(p.get("at")) && !truthy_str(p.get("kind"))).collect();
    let at: Vec<(Tile, usize)> = ps.iter().map(|p| (tile_of(&p["at"]).unwrap_or((0, 0)), p.get("d").and_then(|x| x.as_str()).and_then(dir_ix).unwrap_or(1))).collect();
    let units: Vec<LpUnit> = ps.iter().map(|p| LpUnit { form: p["id"].as_str().unwrap_or("").to_string(), t: p.get("t").and_then(|x| x.as_f64()).filter(|x| *x != 0.0), items: strs(p.get("it")), rec_bonds: rec_of(p).map(|r| strs(r.get("bonds"))) }).collect();
    let round = st.get("round").and_then(|x| x.as_i64()).filter(|x| *x != 0).unwrap_or(1);
    let far = |i: usize| (1000 + 10 * i as i32, 1000);
    let at0: Vec<(i32, i32, usize)> = (0..ps.len()).map(|i| (far(i).0, far(i).1, 1)).collect();
    let kind = round_kind(st); let pt = Prep::of(st);
    let mut ev = LpEval::new(&tab.lp, &units, &at0, st.get("bonds"), round, kind);
    ev.set_rate_kind(tab.lp.rate_kind(kind, st.get("wave").and_then(|w| w.get("enemies")).and_then(|e| e.as_object()).into_iter().flat_map(|o| o.keys().map(|k| k.as_str()))));
    let active: HashSet<String> = st.get("bonds").and_then(|x| x.as_object()).map(|o| o.iter().filter(|(_, v)| v.as_array().map(|a| a.get(1).and_then(|y| y.as_f64()).map(|t| t > 0.0).unwrap_or(false)).unwrap_or(false)).map(|(k, _)| k.clone()).collect()).unwrap_or_default();
    // the pair i, j alone together: i at (0, 0) facing right, j at `o` (None: far) facing across, so that j's own front and behind miss i
    let mut val = |i: usize, j: usize, o: Option<(i32, i32)>| -> f64 {
        let mut w: Vec<(Tile, usize)> = (0..ps.len()).map(|k| (far(k), 1)).collect();
        w[i] = ((0, 0), 1);
        if let Some((a, b)) = o { w[j] = ((VEC[1].0 * a + VEC[2].0 * b, VEC[1].1 * a + VEC[2].1 * b), if b == 0 { 0 } else { 1 }); }
        for (k, x) in w.iter().enumerate() { ev.set(k, x.0 .0, x.0 .1, x.1); }
        let (t, m) = ev.sums();
        let l: Vec<(&Value, Tile, usize)> = ps.iter().zip(&w).map(|(p, x)| (*p, x.0, x.1)).collect();
        t + m + prep_positional(tab, &active, &l, None, pt.as_ref())
    };
    let mut out: Vec<Link> = vec![];
    let mut once: Vec<(&str, usize)> = vec![];   // (the trait, its taker): two 华法琳 of one form facing one operator are one relation, not two
    for i in 0..ps.len() { for j in 0..ps.len() {
        if i == j { continue; }
        let (dr, dc) = (at[j].0 .0 - at[i].0 .0, at[j].0 .1 - at[i].0 .1);
        if dr.abs() > 2 || dc.abs() > 2 { continue; }
        let (f, r) = (VEC[at[i].1], VEC[(at[i].1 + 1) % 4]);
        let o = (dr * f.0 + dc * f.1, dr * r.0 + dc * r.1);
        let (v0, v) = (val(i, j, None), val(i, j, Some(o)));
        if v <= v0 + 0.01 { continue; }
        if let Some(g) = tab.lp.once(&units[i].form) { if once.contains(&(g, j)) { continue; } once.push((g, j)); }
        let mut off = vec![];
        for a in -2..=2 { for b in -2..=2 { if (a, b) != (0, 0) && val(i, j, Some((a, b))) >= v - 1e-6 { off.push((a, b)); } } }
        if let (Some(ui), Some(uj)) = (ps[i]["uid"].as_u64(), ps[j]["uid"].as_u64()) { out.push((ui as u32, uj as u32, off)); }
    } }
    out
}

/// a teach::state_of state read for a search over its layouts: the pieces on the board in plan order (`order`: uid, `w`: tile and facing), `mov`: the operators
/// among them (indices), `units` theirs in that order, `places`: melee | high | all, `dm`: tile → melee, `posh`: operators with a positional prep trait
pub(crate) struct Read { pub order: Vec<i64>, pub w: Vec<(Tile, usize)>, pub dm: HashMap<Tile, bool>, pub tiles: Vec<Tile>, pub mov: Vec<usize>, pub places: Vec<String>, pub tokens: bool,
    pub legal_base: bool, pub units: Vec<LpUnit>, pub round: i64, pub kind: &'static str, pub rk: String, pub active: HashSet<String>, pub posh: HashSet<usize>, pub pt: Option<Prep> }
impl Read {
    pub fn okt(&self, i: usize, t: Tile) -> bool { match self.dm.get(&t) { None => false, Some(&m) => match self.places[i].as_str() { "melee" => m, "high" => !m, _ => true } } }
}
pub(crate) fn read(tab: &Tab, st: &Value) -> Result<Read, String> {
    let pieces = st.get("pieces").and_then(|x| x.as_array()).ok_or("state: pieces")?;
    let on_board: Vec<&Value> = pieces.iter().filter(|p| truthy_str(p.get("at"))).collect();
    let by = |u: i64| on_board.iter().rev().find(|p| p["uid"].as_i64() == Some(u)).copied();
    let by_all = |u: i64| pieces.iter().rev().find(|p| p["uid"].as_i64() == Some(u));
    // the base plan
    let mut base: Vec<(i64, Tile, Option<usize>)> = vec![];
    let start = st.get("start").and_then(|x| x.as_array()).filter(|a| !a.is_empty());
    let mut bad = false;
    match start {
        Some(a) => for e in a {
            let u = e[0].as_i64().ok_or("start: uid")?; let t = tile_of(&e[1]).ok_or("start: tile")?;
            let d = match e.get(2).and_then(|x| x.as_str()).filter(|s| !s.is_empty()) { Some(s) => dir_ix(s), None => Some(1) };
            if d.is_none() { bad = true; }
            base.push((u, t, d));
        },
        None => for p in &on_board {
            let u = p["uid"].as_i64().ok_or("piece: uid")?; let t = tile_of(&p["at"]).ok_or("piece: at")?;
            let d = match p.get("d").and_then(|x| x.as_str()).filter(|s| !s.is_empty()) { Some(s) => dir_ix(s), None => Some(1) };
            if d.is_none() { bad = true; }
            base.push((u, t, d));
        },
    }
    // the Python dict b0.where: one entry per uid (the last), in first-insertion order
    let mut order: Vec<i64> = vec![]; let mut w: Vec<(Tile, usize)> = vec![];
    for (u, t, d) in &base {
        let d = d.unwrap_or(1);
        match order.iter().position(|x| x == u) { Some(i) => w[i] = (*t, d), None => { order.push(*u); w.push((*t, d)); } }
    }
    let dm: HashMap<Tile, bool> = st.get("deployMap").and_then(|x| x.as_array()).map(|a| a.iter().filter_map(|e| Some((tile_of(&e[0])?, e[1].as_str() == Some("melee")))).collect()).unwrap_or_default();
    let mut tiles: Vec<Tile> = dm.keys().copied().collect(); tiles.sort();
    let kind_of = |p: &Value| p.get("kind").and_then(|x| x.as_str()).filter(|s| !s.is_empty()).map(|s| s.to_string());
    let mov: Vec<usize> = (0..order.len()).filter(|&i| by(order[i]).map(|p| kind_of(p).is_none()).unwrap_or(false)).collect();
    let movset: HashSet<usize> = mov.iter().copied().collect();
    let place = |p: &Value| -> String {
        if kind_of(p).as_deref() == Some("token") { return tab.place_t.get(p["id"].as_str().unwrap_or("")).cloned().unwrap_or_else(|| "all".into()); }
        if let Some(r) = p.get("rec").filter(|r| !r.is_null()) {
            let melee = r.get("position").and_then(|x| x.as_str()).unwrap_or("ALL").to_uppercase() == "MELEE" && r.get("placeOnRanged") != Some(&Value::Bool(true));
            return if melee { "melee".into() } else { "all".into() };
        }
        tab.place_c.get(p["id"].as_str().unwrap_or("")).cloned().unwrap_or_else(|| "all".into())
    };
    let places: Vec<String> = order.iter().map(|u| by(*u).map(place).unwrap_or_else(|| "all".into())).collect();
    let okt = |i: usize, t: Tile| -> bool { match dm.get(&t) { None => false, Some(&m) => match places[i].as_str() { "melee" => m, "high" => !m, _ => true } } };
    // online.plan_legal on the base (every board piece once, tiles once, valid dirs, the place classes)
    let tokens = on_board.iter().any(|p| kind_of(p).as_deref() == Some("token"));
    let legal_base = !bad && {
        let set: HashSet<i64> = order.iter().copied().collect();
        let bset: HashSet<i64> = on_board.iter().filter_map(|p| p["uid"].as_i64()).collect();
        let uniq_u = base.iter().map(|x| x.0).collect::<HashSet<_>>().len() == base.len();
        let uniq_t = base.iter().map(|x| x.1).collect::<HashSet<_>>().len() == base.len();
        set == bset && uniq_u && uniq_t && (0..order.len()).all(|i| {
            let p = match by(order[i]) { Some(p) => p, None => return false };
            match kind_of(p).as_deref() { Some(k) if k != "token" => true, _ => okt(i, w[i].0) }
        })
    };
    // the lineup
    let units: Vec<LpUnit> = mov.iter().map(|&i| {
        let p = by_all(order[i]).unwrap();
        LpUnit { form: p["id"].as_str().unwrap_or("").to_string(), t: p.get("t").and_then(|x| x.as_f64()).filter(|x| *x != 0.0),
            items: strs(p.get("it")), rec_bonds: rec_of(p).map(|r| strs(r.get("bonds"))) }
    }).collect();
    let round = st.get("round").and_then(|x| x.as_i64()).filter(|x| *x != 0).unwrap_or(1);
    let kind = round_kind(st);
    // a table with the event-cap switch: against a wave whose enemies all fly, the row without stun / freeze gains
    let rk = tab.lp.rate_kind(kind, st.get("wave").and_then(|w| w.get("enemies")).and_then(|e| e.as_object()).into_iter().flat_map(|o| o.keys().map(|k| k.as_str())));
    let active: HashSet<String> = st.get("bonds").and_then(|x| x.as_object()).map(|o| o.iter().filter(|(_, v)| v.as_array().map(|a| !a.is_empty() && a.get(1).and_then(|y| y.as_f64()).map(|t| t > 0.0).unwrap_or(false)).unwrap_or(false)).map(|(k, _)| k.clone()).collect()).unwrap_or_default();
    let pt = Prep::of(st);
    let posh: HashSet<usize> = mov.iter().copied().filter(|&i| if let Some(p) = &pt { p.holds(order[i]) } else { tab.chess.get(by(order[i]).unwrap()["id"].as_str().unwrap_or("")).map(|c| c.g.iter().any(|g| tab.gar.get(g).map(|r| tab.posk.contains(&r.k)).unwrap_or(false))).unwrap_or(false) }).collect();
    Ok(Read { order, w, dm, tiles, mov, places, tokens, legal_base, units, round, kind, rk, active, posh, pt })
}

/// a change of the layout: (index into the plan order, tile, dir), at most three
type Ch = Vec<(usize, Tile, usize)>;

/// theory.theory_opt(state, base, cap) on a teach::state_of state (its `start` or, without one, the board as it stands); the
/// hill climb's bond weights from ECON_STAKE_BOND_W
pub fn opt_state(tab: &Tab, st: &Value, cap: f64) -> Result<Out, String> { opt_state_w(tab, st, cap, usize::MAX, bond_w(tab)) }

/// the layout with the most predicted layers for a caller that may take either way: solved (crate::exact, ECON_LAYER_SOLVE=1; a board it does not cover goes to the
/// climb) or climbed, with at most `iters` steps and `cap` seconds
pub fn best(tab: &Tab, st: &Value, cap: f64, iters: usize, bw: Option<&HashMap<String, f64>>) -> Result<Out, String> {
    if crate::exact::on() { match crate::exact::best(tab, st, bw) { Ok(o) => { SOLVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed); return Ok(o); } Err(_) => { UNSOLVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed); } } }
    opt_state_w(tab, st, cap, iters, bw)
}
static SOLVED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static UNSOLVED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// the boards crate::exact solved so far, and those it left to the climb
pub fn solved() -> usize { SOLVED.load(std::sync::atomic::Ordering::Relaxed) }
pub fn unsolved() -> usize { UNSOLVED.load(std::sync::atomic::Ordering::Relaxed) }

/// opt_state with the bond weights as an argument (None: every layer counts 1; crate::laychoice weighs one bond at a
/// time) and at most `iters` improving steps besides the time cap (`iters` 0: the board as it stands is only evaluated; a
/// finite `iters` with `cap` = ∞ makes the result independent of the machine's speed)
pub fn opt_state_w(tab: &Tab, st: &Value, cap: f64, iters: usize, bw: Option<&HashMap<String, f64>>) -> Result<Out, String> {
    let t0 = std::time::Instant::now();
    let b = read(tab, st)?;
    let on_board: Vec<&Value> = st["pieces"].as_array().unwrap().iter().filter(|p| truthy_str(p.get("at"))).collect();
    let by = |u: i64| on_board.iter().rev().find(|p| p["uid"].as_i64() == Some(u)).copied();
    let by_all = |u: i64| st["pieces"].as_array().unwrap().iter().rev().find(|p| p["uid"].as_i64() == Some(u));
    let okt = |i: usize, t: Tile| b.okt(i, t);
    let (order, w, dm, tiles, mov, active, posh, tokens, legal_base) = (&b.order, &b.w, &b.dm, &b.tiles, &b.mov, &b.active, &b.posh, b.tokens, b.legal_base);
    let movset: HashSet<usize> = mov.iter().copied().collect();
    let at0: Vec<(i32, i32, usize)> = mov.iter().map(|&i| (w[i].0 .0, w[i].0 .1, w[i].1)).collect();
    let mut ev = LpEval::new(&tab.lp, &b.units, &at0, st.get("bonds"), b.round, b.kind);
    ev.set_rate_kind(b.rk.clone());
    ev.bw = bw;
    let hk: HashMap<usize, u8> = mov.iter().map(|&i| (i, tab.lp.hk(by(order[i]).unwrap()["id"].as_str().unwrap_or("")))).collect();
    let faces: HashSet<usize> = mov.iter().copied().filter(|i| matches!(hk[i], 1 | 2) || posh.contains(i)).collect();
    let base_w = w.clone();
    let mut cache: HashMap<Vec<(i32, i32, u8)>, f64> = HashMap::new();
    let mut nev = 0usize;
    let chess_at = |w: &[(Tile, usize)]| -> Vec<(&Value, Tile, usize)> { mov.iter().map(|&i| (by_all(order[i]).unwrap(), w[i].0, w[i].1)).collect() };
    let mut parts = |ev: &mut LpEval, w: &[(Tile, usize)]| -> (f64, f64, f64) {
        for (j, &i) in mov.iter().enumerate() { ev.set(j, w[i].0 .0, w[i].0 .1, w[i].1); }
        let (t, m) = ev.sums();
        (t, m, if posh.is_empty() { 0.0 } else { prep_positional(tab, active, &chess_at(w), bw, b.pt.as_ref()) })
    };
    let mut val = |ev: &mut LpEval, w: &[(Tile, usize)], cache: &mut HashMap<Vec<(i32, i32, u8)>, f64>, nev: &mut usize| -> f64 {
        let key: Vec<(i32, i32, u8)> = mov.iter().map(|&i| (w[i].0 .0, w[i].0 .1, if faces.contains(&i) { w[i].1 as u8 } else { 255 })).collect();
        if let Some(v) = cache.get(&key) { return *v; }
        *nev += 1;
        let (t, m, p) = parts(ev, w);
        let v = 0.0 + t + m + p;
        cache.insert(key, v);
        v
    };
    let nmoved = |w: &[(Tile, usize)]| mov.iter().filter(|&&i| w[i] != base_w[i]).count();
    let apply = |w: &[(Tile, usize)], ch: &Ch| -> Vec<(Tile, usize)> { let mut w2 = w.to_vec(); for &(i, t, d) in ch { w2[i] = (t, d); } w2 };
    let nbrs = |w: &[(Tile, usize)]| -> Vec<Ch> {
        let mut at: HashMap<Tile, usize> = HashMap::new();
        for (i, x) in w.iter().enumerate() { at.insert(x.0, i); }
        let mut out: Vec<Ch> = vec![];
        for &u in mov {
            let (t, d) = w[u];
            let face = faces.contains(&u);
            let dirs: Vec<usize> = if face { vec![0, 1, 2, 3] } else { vec![d] };
            if face { for d2 in 0..4 { if d2 != d { out.push(vec![(u, t, d2)]); } } }
            for &t2 in tiles {
                if t2 == t || !okt(u, t2) { continue; }
                match at.get(&t2) {
                    None => { for &d2 in &dirs { out.push(vec![(u, t2, d2)]); } }
                    Some(&occ) => if movset.contains(&occ) && okt(occ, t) { for &d2 in &dirs { out.push(vec![(u, t2, d2), (occ, t, w[occ].1)]); } },
                }
            }
            if face {
                let sign = if hk[&u] == 2 { -1 } else { 1 };
                for d2 in 0..4 {
                    let x = (t.0 + VEC[d2].0 * sign, t.1 + VEC[d2].1 * sign);
                    if !dm.contains_key(&x) { continue; }
                    let occ = at.get(&x).copied();
                    if let Some(o) = occ { if !movset.contains(&o) { continue; } }
                    for &w2 in mov {
                        if w2 == u || Some(w2) == occ || !okt(w2, x) { continue; }
                        let (tw, dw) = w[w2];
                        let mut ch: Ch = vec![(u, t, d2), (w2, x, dw)];
                        if let Some(o) = occ { if !okt(o, tw) { continue; } ch.push((o, tw, w[o].1)); }
                        out.push(ch);
                    }
                }
            }
        }
        out
    };
    let mut skipped = None;
    let mut w = base_w.clone();
    let v_end;
    if tokens { skipped = Some("tokens"); v_end = val(&mut ev, &w, &mut cache, &mut nev); }
    else if !legal_base { skipped = Some("illegal"); v_end = val(&mut ev, &w, &mut cache, &mut nev); }
    else {
        let mut cur = val(&mut ev, &w, &mut cache, &mut nev);
        let mut steps = 0usize;
        while steps < iters && t0.elapsed().as_secs_f64() < cap {
            steps += 1;
            let mut cands: Vec<(f64, usize, Vec<(Tile, usize)>)> = vec![];
            for ch in nbrs(&w) {
                let w2 = apply(&w, &ch);
                let v = val(&mut ev, &w2, &mut cache, &mut nev);
                if v > cur + 1e-9 { let nm = nmoved(&w2); cands.push((v, nm, w2)); }
            }
            if cands.is_empty() { break; }
            cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
            let (v, _, w2) = cands.swap_remove(0);
            w = w2; cur = v;
        }
        v_end = cur;
        // stay close to the base: undo every move the value does not need
        let mut again = true;
        while again {
            again = false;
            for &u in mov {
                if w[u] == base_w[u] { continue; }
                let ((tb, db), (tu, du)) = (base_w[u], w[u]);
                let mut at: HashMap<Tile, usize> = HashMap::new();
                for (i, x) in w.iter().enumerate() { at.insert(x.0, i); }
                let mut trials: Vec<Ch> = vec![];
                match at.get(&tb).copied() {
                    None => trials.push(vec![(u, tb, db)]),
                    Some(o) if o == u => trials.push(vec![(u, tb, db)]),
                    Some(o) => if movset.contains(&o) && okt(o, tu) { trials.push(vec![(u, tb, db), (o, tu, w[o].1)]); },
                }
                if du != db { trials.push(vec![(u, tu, db)]); }
                for ch in trials {
                    let w2 = apply(&w, &ch);
                    if nmoved(&w2) < nmoved(&w) && val(&mut ev, &w2, &mut cache, &mut nev) >= v_end - 1e-9 { w = w2; again = true; break; }
                }
            }
        }
    }
    let _ = v_end;
    for (j, &i) in mov.iter().enumerate() { ev.set(j, w[i].0 .0, w[i].0 .1, w[i].1); }
    let (total, temp, perm) = ev.full();
    let pos = if posh.is_empty() { 0.0 } else { prep_positional(tab, active, &chess_at(&w), None, b.pt.as_ref()) };
    let plan: Vec<(i64, Tile, usize)> = order.iter().enumerate().map(|(i, u)| (*u, w[i].0, w[i].1)).collect();
    Ok(Out { plan, perm, total, temp, pos, sum: total + temp + pos, moved: nmoved(&w), evals: nev, ms: t0.elapsed().as_secs_f64() * 1000.0, skipped })
}
