//! What the tools that judge a layout by battles have in common (crate::trial, crate::search, crate::prepsearch, crate::coop::leader): a layout as rows
//! (uid, tile, facing), the match with it after its prep end, a normal round's battle and what that battle is worth.
use crate::game::*;
use crate::genobj::ObjCfg;
use crate::teach::{self, Plan, WaveJs};
use serde_json::{json, Value};

/// the layers a normal round brings on average (rounds 1–13): what a battle's layers are measured against
const LAYERS: [f64; 14] = [0.0, 0.055, 0.732, 1.944, 5.53, 11.902, 19.186, 31.98, 46.035, 65.801, 85.634, 101.996, 121.091, 136.294];
/// the value of a normal round's battle: its layers, its leaks, the LP lost (crate::genobj `norm`)
pub fn worth() -> ObjCfg { ObjCfg { norm: true, mu: LAYERS.to_vec(), wf: 1.0, ..Default::default() } }

/// the numbers "a:b:c" of a setting, each within its bounds; `form`: what an error says is expected
pub fn numbers<const N: usize>(key: &str, form: &str, most: [usize; N]) -> Result<Option<[usize; N]>, String> {
    let Some(s) = std::env::var(key).ok().filter(|s| !s.trim().is_empty()) else { return Ok(None) };
    let v: Option<Vec<usize>> = s.split(':').map(|x| x.trim().parse().ok()).collect();
    match v.and_then(|v| <[usize; N]>::try_from(v).ok()) {
        Some(v) if v.iter().zip(&most).all(|(x, m)| (1..=*m).contains(x)) => Ok(Some(v)),
        _ => Err(format!("{key}={s}: expected {form}")),
    }
}

pub const DIRS: [Dir; 4] = [Dir::Up, Dir::Right, Dir::Down, Dir::Left];
pub fn dix(d: Dir) -> usize { DIRS.iter().position(|x| *x == d).unwrap() }
/// a quarter turn k times, the sense of DIRS (Up (1, 0) → Right (0, 1) → Down → Left)
pub fn turn(v: (i32, i32), k: usize) -> (i32, i32) { let mut v = v; for _ in 0..k { v = (-v.1, v.0); } v }
pub fn mean(v: &[f64]) -> f64 { v.iter().sum::<f64>() / v.len().max(1) as f64 }
pub fn r3(x: f64) -> Value { teach::jn(crate::jsmath::fixed_num(x, 3)) }

pub fn board_plan(g: &Game) -> Plan { g.board.v.iter().map(|(k, p)| (p.uid, *k, p.dir.unwrap_or(Dir::Right))).collect() }
pub fn sig(p: &Plan) -> Vec<(u32, Key, usize)> { let mut v: Vec<_> = p.iter().map(|x| (x.0, x.1, dix(x.2))).collect(); v.sort(); v }
/// the pieces of `a` that stand otherwise than in `b`, and the summons it took back
pub fn moved(a: &Plan, b: &Plan) -> usize { a.iter().filter(|x| !b.contains(x)).count() + b.iter().filter(|x| !a.iter().any(|y| y.0 == x.0)).count() }

/// the predicted layers of `g`'s board with layout `p`; None: not a layout for it, or no layer table
pub fn planned(g: &Game, p: &Plan, wave: &WaveJs) -> Option<f64> { let mut gc = g.clone(); if teach::put_plan(&mut gc, p) { crate::laychoice::total(&gc, wave) } else { None } }

/// one battle of a layout: its value, the LP lost, the layers it brought (the prep's own counted), the seat after it and its result (perPlayer)
pub struct Fought<'d> { pub v: f64, pub lp: f64, pub layers: f64, pub g: Game<'d>, pub pp: Value }
/// one layout: the match after its prep end, the prep's own layers, and its battles (value, LP lost, layers)
pub struct Lay<'d> { pub plan: Plan, pub src: &'static str, pub g: Game<'d>, pub pos: f64, pub v: Vec<f64>, pub lp: Vec<f64>, pub layers: Vec<f64> }
impl<'d> Lay<'d> {
    /// `src`: where the layout comes from, for the records; None: the game does not allow it
    pub fn new(g: &Game<'d>, plan: Plan, src: &'static str) -> Option<Lay<'d>> {
        let mut gc = g.clone();
        if !teach::put_plan(&mut gc, &plan) { return None; }
        let start: f64 = crate::laychoice::pos_by_bond(&gc).1.iter().sum();
        let a: f64 = crate::laychoice::layers_now(&gc).iter().sum();
        crate::fachain::prep_end(&mut gc);
        let b: f64 = crate::laychoice::layers_now(&gc).iter().sum();
        Some(Lay { plan, src, g: gc, pos: b - a + start, v: vec![], lp: vec![], layers: vec![] })
    }
    /// the seat's own battle with this layout, `lp`: its life
    pub fn battle(&self, o: &ObjCfg, wave: &WaveJs, sim: &teach::SimCtx, lp: f64, seed: u32) -> Fought<'d> {
        let mut gb = self.g.clone();
        gb.phase = Phase::Combat;
        let mut spec = teach::live_normal_opts(&mut gb, &sim.seat, wave);
        spec["seed"] = json!(seed);
        let mut b = crate::sim::Battle::new(sim.data.clone(), &spec, seed, "n:ai_0");
        let cap = (3700.0 / b.dt).ceil() as usize;
        let mut t = 0usize;
        while !b.finished && t < cap { b.step(); t += 1; }
        if !b.finished { b.force_end("timeout"); }
        let pp = b.result.as_ref().and_then(|r| r.get("perPlayer")).and_then(|x| x.get("ai_0")).cloned().filter(|x| !x.is_null()).unwrap_or_else(teach::empty_per_player);
        let row = crate::coop::res_row(self.g.d, &pp);
        Fought { v: o.value(self.g.round, &row, self.pos, lp, None, self.g.d.lp_cap_per_round() as f64, 0.0), lp: row[0], layers: row[2] + self.pos, g: gb, pp }
    }
    pub fn fight(&mut self, o: &ObjCfg, wave: &WaveJs, sim: &teach::SimCtx, lp: f64, seeds: &[u32]) { for &s in seeds { let f = self.battle(o, wave, sim, lp, s); self.v.push(f.v); self.lp.push(f.lp); self.layers.push(f.layers); } }
    pub fn clear(&mut self) { self.v.clear(); self.lp.clear(); self.layers.clear(); }
}

/// `q` after operators of `old` moved (the same rows): a summon its summoner can no longer hold keeps its place relative to it, turned with it, where the game lets it
/// stand, else it goes back to the 整备区
pub fn follow(g: &mut Game, old: &Plan, mut q: Plan) -> Plan {
    let mut gone = vec![];
    for j in 0..q.len() {
        let p = match g.piece(q[j].0) { Some(p) if p.kind == Kind::Token && p.owner_uid.is_some() => p.clone(), _ => continue };
        let i = match q.iter().position(|x| Some(x.0) == p.owner_uid) { Some(i) => i, None => continue };
        if q[i] == old[i] { continue; }
        let own = Some((q[i].1, q[i].0, q[i].2));
        let free = |q: &Plan, k: Key| q.iter().enumerate().all(|(x, r)| x == j || r.1 != k);
        if g.legal(&p, q[j].1 .0, q[j].1 .1, own) && free(&q, q[j].1) { continue; }
        let rot = (dix(q[i].2) + 4 - dix(old[i].2)) % 4;
        let v = turn((q[j].1 .0 - old[i].1 .0, q[j].1 .1 - old[i].1 .1), rot);
        let k = (q[i].1 .0 + v.0, q[i].1 .1 + v.1);
        if g.legal(&p, k.0, k.1, own) && free(&q, k) { q[j].1 = k; q[j].2 = DIRS[(dix(q[j].2) + rot) % 4]; } else { gone.push(j); }
    }
    for j in gone.into_iter().rev() { q.remove(j); }
    q
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_quarter_turn_follows_the_facings() { for k in 0..4 { for (i, d) in DIRS.iter().enumerate() { assert_eq!(turn(d.vec(), k), DIRS[(i + k) % 4].vec()); } } }
    #[test]
    fn what_a_layout_is_worth() {
        // 10 layers more, one LP lost, a leak without LP lost: each moves the value the way it should, and an LP counts for more when few are left
        let (o, cap) = (worth(), 10.0);
        let v = |layers: f64, leaks: f64, lp: f64| o.value(8, &[leaks, leaks, layers, 20.0, 0.0], 0.0, lp, None, cap, 0.0);
        assert!(v(40.0, 0.0, 18.0) > v(30.0, 0.0, 18.0));
        assert!(v(40.0, 0.0, 18.0) > v(40.0, 1.0, 18.0));
        assert!(v(40.0, 0.0, 18.0) - v(40.0, 1.0, 18.0) < v(40.0, 0.0, 4.0) - v(40.0, 1.0, 4.0));
    }
    #[test]
    fn the_numbers_of_a_setting() {
        let k = "SH_TEST_NUMBERS";
        let read = |s: &str| { std::env::set_var(k, s); numbers::<3>(k, "<a>:<b>:<c>", [9, 9, 9]) };
        assert_eq!(read("1:2:9"), Ok(Some([1, 2, 9])));
        assert_eq!(read(" "), Ok(None));
        for s in ["1:2", "1:2:3:4", "0:1:1", "1:1:10", "1:x:2", "-1:1:1"] { assert!(read(s).unwrap_err().contains("<a>:<b>:<c>"), "{s}"); }
    }
}
