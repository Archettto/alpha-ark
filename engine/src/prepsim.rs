//! The prep's layers that depend on who stands where, asked of the match itself. The formulas (teach / theory::prep_positional, laychoice::pos_by_bond) know one
//! trait to hand over: a flat "bond +n layers". 铃兰 (at the next prep's start the "gained" traits of the one in front happen again, elite: of the two in front) and
//! 塞雷娅 (she has the "prep end" trait of the one in front) reach many more: 哈洛德 / 忍冬 / 锏, 截云, 夏栎 / 星源, 维娜, 隐德来希 …, and elite 铃兰 counts as nothing at
//! all there. Here the traits themselves run on a copy, so every one of them counts what it brings now.
//!
//! ECON_PREP_SIM=1 switches it on (unset: the formulas, matches as before). Two forms:
//!   by_bond   the board as it stands: every trait that looks at places runs, the layers it brings per bond, at this prep's end and at the next prep's start
//!   table     for the search over layouts (crate::theory, crate::exact): what each such operator brings alone and with each other operator in front of it, two in front, or behind it
//!             (state "prep": [[holder uid, slot (0 alone, 1, 2, -1), partner uid, {bond: layers}]…]; slots 1, 2, -1: beyond "alone")
//! At the Hidden Core nothing comes after the battle: the next prep's start brings nothing.
//! Not in the table: 罗比菈塔's own row (by_bond counts it), 塞雷娅 in front of 塞雷娅; 罗比菈塔 in front of 塞雷娅 counts a row of two.
//!
//! ECON_FACE_GEAR=1: 铃兰 in front of whom no layers are to be had is worth something all the same where her partner gives equipment or free refreshes, 塞雷娅 where it gives funds: `gear`
//! names such a pair as one more relation for the placement model to keep (crate::laychoice::place), never at the cost of layers.
use crate::data::{Data, Garrison};
use crate::game::{Dir, Game, Key, Kind, Piece};
use crate::econ::cands::BONDS;
use crate::laychoice::{layers_now, NB};
use serde_json::{json, Value};

fn flag(k: &str) -> bool { std::env::var(k).map(|v| v == "1").unwrap_or(false) }
pub fn on() -> bool { static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *C.get_or_init(|| flag("ECON_PREP_SIM")) }
pub fn gear_on() -> bool { static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *C.get_or_init(|| flag("ECON_FACE_GEAR")) }

fn text<'a>(g: &'a Garrison, k: &str) -> &'a str { g.raw.get("bbStr").and_then(|s| s.get(k)).and_then(|x| x.as_str()).unwrap_or("") }
fn event(g: &Garrison) -> &str { g.raw.get("eventType").and_then(|v| v.as_str()).unwrap_or("") }
fn traits<'d>(d: &'d Data, p: &Piece) -> Vec<&'d Garrison> { d.ch(p.id).garrisons.iter().filter_map(|g| d.garrison(g)).collect() }
/// the slots a trait looks at: 1 / 2 tiles ahead, -1 behind; [] none (another trait), Some row: the operators of its row
fn slots(g: &Garrison) -> (&'static [i8], bool) {
    match g.effect_key.as_str() {
        "SERVER_ADD_BOND_POSITION" | "SERVER_ADD_BOND_POSITION_COUNT_SELL_PRICE" => (if text(g, "dir") == "behind" { &[-1] } else { &[1] }, false),
        "SERVER_FRONT_SAME_EFFECT_PREP_FIN" => (&[1], false),
        "SERVER_TRIGGER_ANOTHER" if text(g, "scope") == "front" => (&[1], false),
        "SERVER_TRIGGER_FRONT_COUNT" => (if crate::jsv::to_number(g.bb.get("count")) >= 2.0 { &[1, 2] } else { &[1] }, false),
        "SERVER_ADD_BOND_METHOD" if text(g, "add_method") == "same_row" => (&[], true),
        _ => (&[], false),
    }
}
/// the places the prep traits of `id` look at, as `slots` has them, the nearest first
pub fn reach(d: &Data, id: crate::data::CId) -> Vec<i32> {
    let mut o: Vec<i32> = d.ch(id).garrisons.iter().filter_map(|g| d.garrison(g)).filter(|h| EVENTS.contains(&event(h))).flat_map(|h| slots(h).0.iter().map(|&x| x as i32)).collect();
    o.sort_by_key(|x| (x.abs(), *x)); o.dedup(); o
}
const EVENTS: [&str; 2] = ["SERVER_PREP_FIN", "SERVER_PREP_START"];
/// the hidden round's battle is the last: no prep after it
fn last_round(g: &Game) -> bool { Some(g.round) == g.d.hidden_round() }
/// the layers per bond that the traits of `u` for `ev` bring on this board (the board stays changed by them)
fn run(g: &mut Game, u: u32, ev: &str) -> [f64; NB] {
    let a = layers_now(g);
    g.trigger_garrisons(u, ev, None);
    let mut b = layers_now(g);
    for i in 0..NB { b[i] -= a[i]; }
    b
}
/// what the traits that look at places bring on the board as it stands: (at this prep's end, at the next prep's start)
pub fn by_bond(g: &Game) -> ([f64; NB], [f64; NB]) {
    let (mut fin, mut start) = ([0.0; NB], [0.0; NB]);
    let hs: Vec<(u32, usize)> = g.board.v.iter().filter(|x| x.1.kind == Kind::Chess).flat_map(|x| {
        let t = traits(g.d, &x.1);
        (0..2).filter(move |&e| t.iter().any(|h| event(h) == EVENTS[e] && { let s = slots(h); !s.0.is_empty() || s.1 })).map(|e| (x.1.uid, e)).collect::<Vec<_>>()
    }).filter(|x| x.1 == 0 || !last_round(g)).collect();
    if hs.is_empty() { return (fin, start); }
    let mut gc = g.clone();
    for e in 0..2 { for h in hs.iter().filter(|h| h.1 == e) {
        let v = run(&mut gc, h.0, EVENTS[e]);
        let o = if e == 0 { &mut fin } else { &mut start };
        for i in 0..NB { o[i] += v[i]; }
    } }
    (fin, start)
}
/// by_bond in all for a layout of the board's operators
pub fn of_plan(g: &Game, plan: &[(u32, Key, Dir)]) -> f64 {
    let mut gc = g.clone();
    for x in gc.board.v.iter_mut() { if let Some(p) = plan.iter().find(|p| p.0 == x.1.uid) { x.0 = p.1; x.1.dir = Some(p.2); } }
    let (a, b) = by_bond(&gc);
    a.iter().chain(&b).sum()
}

fn map(v: &[f64; NB]) -> Value { Value::Object((0..NB).filter(|&i| v[i].abs() > 1e-9).map(|i| (BONDS[i].to_string(), json!(v[i]))).collect()) }
/// everything the table depends on besides the places
fn key(g: &Game) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (g.seed, g.round, &g.band_id, g.shop.level, g.shop.free_refreshes, g.lp.to_bits(), g.funds.to_bits(), g.rc.spent.to_bits(), g.rc.refreshes, g.rc.gained_chess).hash(&mut h);
    let mut b: Vec<(u32, u16)> = g.board.v.iter().filter(|x| x.1.kind == Kind::Chess).map(|x| (x.1.uid, x.1.id)).collect(); b.sort(); b.hash(&mut h);
    for p in g.hand.iter().flatten() { (p.uid, p.id).hash(&mut h); }
    for v in layers_now(g) { v.to_bits().hash(&mut h); }
    for s in g.bonds.iter().flatten() { (s.active, s.count.to_bits()).hash(&mut h); }
    h.finish()
}
thread_local! { static SEEN: std::cell::RefCell<Vec<(u64, Value)>> = const { std::cell::RefCell::new(vec![]) }; }
/// the table (module comment); an empty one when nobody on the board has such a trait
pub fn table(g: &Game) -> Value {
    let hs: Vec<(u32, Vec<i8>)> = g.board.v.iter().filter(|x| x.1.kind == Kind::Chess).filter_map(|x| {
        let mut s: Vec<i8> = traits(g.d, &x.1).iter().filter(|h| EVENTS.contains(&event(h))).flat_map(|h| slots(h).0.to_vec()).collect(); s.sort(); s.dedup();
        if s.is_empty() { None } else { Some((x.1.uid, s)) }
    }).collect();
    if hs.is_empty() { return json!([]); }
    let k = key(g);
    if let Some(v) = SEEN.with(|s| s.borrow().iter().find(|x| x.0 == k).map(|x| x.1.clone())) { return v; }
    // everybody far from everybody, in the board's order (a tie for the most layers goes by it)
    let mut apart = g.clone();
    let mut ks: Vec<Key> = g.board.v.iter().map(|x| x.0).collect(); ks.sort();
    for x in apart.board.v.iter_mut() { x.0 = (1000 + 10 * ks.iter().position(|k| *k == x.0).unwrap() as i32, 1000); x.1.dir = Some(Dir::Right); }
    let evs: &[&str] = if last_round(g) { &EVENTS[..1] } else { &EVENTS };
    // the layers of holder h with operator t in `slot`
    let with = |h: u32, slot: i8, t: u32| -> [f64; NB] {
        let mut gc = apart.clone();
        let at = gc.board.v.iter().find(|x| x.1.uid == h).unwrap().0;
        if slot != 0 { for x in gc.board.v.iter_mut() { if x.1.uid == t { x.0 = (at.0, at.1 + slot as i32); x.1.dir = Some(Dir::Up); } } }
        let mut o = [0.0; NB];
        for ev in evs { let v = run(&mut gc, h, ev); for i in 0..NB { o[i] += v[i]; } }
        o
    };
    let ops: Vec<u32> = g.board.v.iter().filter(|x| x.1.kind == Kind::Chess).map(|x| x.1.uid).collect();
    let mut out: Vec<Value> = vec![];
    for (h, ss) in &hs {
        let own = with(*h, 0, *h);
        if own.iter().any(|v| *v != 0.0) { out.push(json!([h, 0, h, map(&own)])); }
        for s in ss { for t in &ops {
            if t == h { continue; }
            let mut v = with(*h, *s, *t);
            for i in 0..NB { v[i] -= own[i]; }
            if v.iter().any(|x| x.abs() > 1e-9) { out.push(json!([h, s, t, map(&v)])); }
        } }
    }
    let v = Value::Array(out);
    SEEN.with(|s| { let mut s = s.borrow_mut(); if s.len() >= 32 { s.remove(0); } s.push((k, v.clone())); });
    v
}

/// what a trait is worth besides layers, for the choice among partners: pieces of equipment by their tier, a refresh, funds (a rough order, no measured value)
fn gear_of(h: &Garrison) -> f64 {
    let n = |k: &str| { let x = crate::jsv::to_number(h.bb.get(k)); if x.is_finite() { x } else { 0.0 } };
    match h.effect_key.as_str() {
        "SERVER_GAIN_EQUIP" => n("count") * text(h, "chess").trim_start_matches("chess_item_").chars().next().and_then(|c| c.to_digit(10)).unwrap_or(1) as f64,
        "SERVER_POOL_EQUIP" => n("count") * if h.id.ends_with("_b") { 3.0 } else { 2.0 },
        "SERVER_GAIN_FREE_REFRESH_UPGRADE_COUNT" | "SERVER_GAIN_FREE_REFRESH_COUNT" => 2.0,
        "SERVER_GAIN_SPECIAL_REFRESH_BOND_CHAR" => 1.0,
        "SERVER_ONCE_GOLD" => n("count"),
        _ => 0.0,
    }
}
/// a relation as crate::theory::Link: (holder, partner, the partner's offsets in the holder's frame)
pub type Pair = (u32, u32, Vec<(i32, i32)>);
/// ECON_FACE_GEAR: (the useful relations without layers that stand on the board now, those that could be added to it). A holder counts as busy where a layer relation of `links` or a
/// useful one stands; the last round has none
pub fn gear(g: &Game, links: &[Pair]) -> (Vec<Pair>, Vec<Pair>) {
    let (mut now, mut more) = (vec![], vec![]);
    if !gear_on() || last_round(g) { return (now, more); }
    let ops: Vec<&(Key, Piece)> = g.board.v.iter().filter(|x| x.1.kind == Kind::Chess).collect();
    for x in &ops {
        // (the trait's reach, whose traits it repeats)
        let (n, ev) = match traits(g.d, &x.1).iter().find_map(|h| match h.effect_key.as_str() {
            "SERVER_TRIGGER_ANOTHER" | "SERVER_TRIGGER_FRONT_COUNT" if !slots(h).0.is_empty() => Some((slots(h).0.len() as i32, "SERVER_GAIN")),
            "SERVER_FRONT_SAME_EFFECT_PREP_FIN" => Some((1, "SERVER_PREP_FIN")),
            _ => None }) { Some(z) => z, None => continue };
        let off: Vec<(i32, i32)> = (1..=n).map(|i| (i, 0)).collect();
        let worth = |p: &Piece| traits(g.d, p).iter().filter(|h| event(h) == ev).map(|h| gear_of(h)).sum::<f64>();
        let v = x.1.dir.unwrap_or(Dir::Right).vec();
        let (mut free, mut taken) = (n as usize, vec![x.1.uid]);
        for l in links.iter().filter(|l| l.0 == x.1.uid) { if !taken.contains(&l.1) { free = free.saturating_sub(1); taken.push(l.1); } }
        for i in 1..=n { if let Some(o) = ops.iter().find(|o| o.0 == (x.0 .0 + v.0 * i, x.0 .1 + v.1 * i)) {
            if free > 0 && !taken.contains(&o.1.uid) && worth(&o.1) > 0.0 { now.push((x.1.uid, o.1.uid, off.clone())); free -= 1; taken.push(o.1.uid); }
        } }
        let mut c: Vec<(f64, u32)> = ops.iter().filter(|o| !taken.contains(&o.1.uid)).map(|o| (worth(&o.1), o.1.uid)).filter(|c| c.0 > 0.0).collect();
        c.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
        for (_, u) in c.into_iter().take(free) { more.push((x.1.uid, u, off.clone())); }
    }
    (now, more)
}
