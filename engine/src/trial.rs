//! ECON_LAYOUT_TRIAL=<changes>:<battles>:<gap> (e.g. 10:1:0.1), unset: nothing here runs. The last step of a normal round's prep (crate::prepfin step 6): the layout
//! that is about to fight is tried out on copies of the match, never on the round's own battle seeds.
//!
//!   1. It fights <battles> battles. When it loses no LP and brings about the layers it is expected to bring, it stays. <gap>: the share of the expected layers that
//!      may be missing (two layers may always be); 0: step 2 follows whatever the battles say.
//!   2. Otherwise up to <changes> other layouts fight the same battles: the board with one operator (or summon) elsewhere or turned, the changes the placement model
//!      finds most probable. A round with summons also tries the best change that takes one back and the best one that fields one or puts it elsewhere. A change that is
//!      expected to cost more than one layer is left out, so a chosen layer plan (crate::laychoice) stays.
//!   3. The best of them all by the value of its battles (crate::genobj `norm`: layers, leaks, LP) fights the round.
//!
//! Only the seat's own battle is fought: no 联防 in a co-op match, no leader fight in rounds 14 and 15. The result hangs on the match (its seed, the board), on nothing
//! else: the same prep gives the same layout. It needs the battle data (SH_SIMDATA), the layer table (ECON_STAKE_TAB) and the placement model.
use crate::game::*;
use crate::genobj::ObjCfg;
use crate::teach::{self, Plan, WaveJs};
use serde_json::{json, Value};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cfg { pub changes: usize, pub battles: usize, pub gap: f64 }
impl Default for Cfg { fn default() -> Cfg { Cfg { changes: 10, battles: 1, gap: 0.1 } } }
impl Cfg {
    pub fn parse(s: &str) -> Option<Cfg> {
        let v: Vec<&str> = s.trim().split(':').map(|x| x.trim()).collect();
        let [a, b, c] = v[..] else { return None };
        let o = Cfg { changes: a.parse().ok()?, battles: b.parse().ok()?, gap: c.parse().ok()? };
        if o.changes <= 64 && (1..=16).contains(&o.battles) && (0.0..=1.0).contains(&o.gap) { Some(o) } else { None }
    }
}
/// ECON_LAYOUT_TRIAL as the environment has it (module comment): Ok(None): unset or empty; Err: not a setting
pub fn env() -> Result<Option<Cfg>, String> {
    match std::env::var("ECON_LAYOUT_TRIAL").ok().filter(|s| !s.trim().is_empty()) {
        None => Ok(None),
        Some(s) => Cfg::parse(&s).map(Some).ok_or_else(|| format!("ECON_LAYOUT_TRIAL={s}: expected <changes 0–64>:<battles 1–16>:<gap 0–1>, e.g. 10:1:0.1")),
    }
}
/// the setting of this process, read once
pub fn cfg() -> Option<&'static Cfg> {
    static C: std::sync::OnceLock<Option<Cfg>> = std::sync::OnceLock::new();
    C.get_or_init(|| env().unwrap_or_else(|e| panic!("{e}"))).as_ref()
}

/// the layers a normal round brings on average (rounds 1–13): what a battle's layers are measured against
const LAYERS: [f64; 14] = [0.0, 0.055, 0.732, 1.944, 5.53, 11.902, 19.186, 31.98, 46.035, 65.801, 85.634, 101.996, 121.091, 136.294];
fn obj() -> ObjCfg { ObjCfg { norm: true, mu: LAYERS.to_vec(), wf: 1.0, ..Default::default() } }

const DIRS: [Dir; 4] = [Dir::Up, Dir::Right, Dir::Down, Dir::Left];
fn dix(d: Dir) -> usize { DIRS.iter().position(|x| *x == d).unwrap() }
/// a quarter turn k times, the sense of DIRS (Up (1, 0) → Right (0, 1) → Down → Left)
fn turn(v: (i32, i32), k: usize) -> (i32, i32) { let mut v = v; for _ in 0..k { v = (-v.1, v.0); } v }

fn board_plan(g: &Game) -> Plan { g.board.v.iter().map(|(k, p)| (p.uid, *k, p.dir.unwrap_or(Dir::Right))).collect() }
fn sig(p: &Plan) -> Vec<(u32, Key, usize)> { let mut v: Vec<_> = p.iter().map(|x| (x.0, x.1, dix(x.2))).collect(); v.sort(); v }
/// the pieces of `a` that stand otherwise than in `b`, and the summons it took back
fn moved(a: &Plan, b: &Plan) -> usize { a.iter().filter(|x| !b.contains(x)).count() + b.iter().filter(|x| !a.iter().any(|y| y.0 == x.0)).count() }
fn mean(v: &[f64]) -> f64 { v.iter().sum::<f64>() / v.len().max(1) as f64 }

/// one layout: the match after its prep end, the prep's own layers, and its battles (value, LP lost, layers)
struct Lay<'d> { plan: Plan, g: Game<'d>, pos: f64, v: Vec<f64>, lp: Vec<f64>, layers: Vec<f64> }
impl<'d> Lay<'d> {
    fn new(g: &Game<'d>, plan: Plan) -> Option<Lay<'d>> {
        let mut gc = g.clone();
        if !teach::put_plan(&mut gc, &plan) { return None; }
        let start: f64 = crate::laychoice::pos_by_bond(&gc).1.iter().sum();
        let a: f64 = crate::laychoice::layers_now(&gc).iter().sum();
        crate::fachain::prep_end(&mut gc);
        let b: f64 = crate::laychoice::layers_now(&gc).iter().sum();
        Some(Lay { plan, g: gc, pos: b - a + start, v: vec![], lp: vec![], layers: vec![] })
    }
    fn fight(&mut self, o: &ObjCfg, wave: &WaveJs, sim: &teach::SimCtx, lp: f64, seeds: &[u32]) {
        for &s in seeds {
            let mut gb = self.g.clone();
            gb.phase = Phase::Combat;
            let mut spec = teach::live_normal_opts(&mut gb, &sim.seat, wave);
            spec["seed"] = json!(s);
            let mut b = crate::sim::Battle::new(sim.data.clone(), &spec, s, "n:ai_0");
            let cap = (3700.0 / b.dt).ceil() as usize;
            let mut t = 0usize;
            while !b.finished && t < cap { b.step(); t += 1; }
            if !b.finished { b.force_end("timeout"); }
            let pp = b.result.as_ref().and_then(|r| r.get("perPlayer")).and_then(|x| x.get("ai_0")).cloned().filter(|x| !x.is_null()).unwrap_or_else(teach::empty_per_player);
            let row = crate::coop::res_row(self.g.d, &pp);
            self.v.push(o.value(self.g.round, &row, self.pos, lp, None, self.g.d.lp_cap_per_round() as f64, 0.0));
            self.lp.push(row[0]); self.layers.push(row[2] + self.pos);
        }
    }
}

/// `q` after an operator of `old` moved (the same rows): a summon its summoner can no longer hold keeps its place relative to it, turned with it, where the game lets it
/// stand, else it goes back to the 整备区
fn follow(g: &mut Game, old: &Plan, mut q: Plan) -> Plan {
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

/// step 2's layouts, the most probable first; none like the board as it stands or like another one
fn changes<'d>(g: &Game<'d>, n: usize, start: &Plan, wave: &WaveJs) -> Vec<Lay<'d>> {
    let mut out: Vec<Lay<'d>> = vec![];
    if n == 0 { return out; }
    let Some(loc) = teach::gen_local(&mut g.clone(), start) else { return out };
    let least = crate::laychoice::total(g, wave).unwrap_or(0.0) - 1.0;
    let mut seen = vec![sig(start)];
    let mut add = |it: &mut dyn Iterator<Item = &Plan>, n: usize| {
        let mut k = 0;
        for q in it {
            if k >= n { break; }
            let sg = sig(q);
            if seen.contains(&sg) { continue; }
            let mut gc = g.clone();
            if !teach::put_plan(&mut gc, q) || crate::laychoice::total(&gc, wave).map(|t| t < least).unwrap_or(true) { continue; }
            if let Some(l) = Lay::new(g, q.clone()) { seen.push(sg); out.push(l); k += 1; }
        }
    };
    // per change: how much likelier it is than the piece's present place (a summon in the 整备区: than staying there), which makes operators comparable
    let summon = |u: u32| g.piece(u).map(|p| p.kind == Kind::Token && g.board.v.iter().any(|x| Some(x.1.uid) == p.owner_uid && x.1.kind == Kind::Chess)).unwrap_or(false);
    let mut gl = g.clone();
    let mut all: Vec<(f64, Plan)> = vec![];
    let mut sm: Vec<(f64, Plan, bool)> = vec![];   // (a summon's: it is on the field after it)
    for (u, at, p) in &loc {
        let i = start.iter().position(|x| x.0 == *u);
        let now = i.map(|i| (start[i].1, start[i].2));
        let p0 = loc.iter().find(|x| x.0 == *u && x.1 == now).map(|x| x.2).unwrap_or(-20.0);
        let mut q = start.clone();
        match (i, at) {
            (Some(i), Some((k, d))) => { q[i].1 = *k; q[i].2 = *d; if q[i] == start[i] { continue; } q = follow(&mut gl, start, q); }
            (Some(i), None) => { q.remove(i); }
            (None, Some((k, d))) => q.push((*u, *k, *d)),
            (None, None) => continue,
        }
        if summon(*u) { sm.push((*p - p0, q.clone(), at.is_some())); }
        all.push((*p - p0, q));
    }
    let down = |a: f64, b: f64| b.partial_cmp(&a).unwrap_or(std::cmp::Ordering::Equal);
    all.sort_by(|a, b| down(a.0, b.0));
    add(&mut all.iter().map(|x| &x.1), n);
    sm.sort_by(|a, b| down(a.0, b.0));
    for on in [false, true] { add(&mut sm.iter().filter(|x| x.2 == on).map(|x| &x.1), 1); }
    out
}

/// steps 1–3 on a normal round's prep, `g` ends with the layout that should fight → {"fire": step 2 ran, "fights": battles fought, "moved": pieces that stand
/// otherwise, "t": the layers the board was expected to bring, "layers" and "lp": [of the board as it stood, of the layout taken] in the battles, "ms"}; None: a
/// leader round, or an empty board
pub fn run(g: &mut Game, c: &Cfg) -> Option<Value> {
    let t0 = std::time::Instant::now();
    let (wave, boss) = crate::laychoice::round_wave(g)?;
    if boss || !g.board.v.iter().any(|x| x.1.kind == Kind::Chess) { return None; }
    let (o, sim, lp) = (obj(), crate::env::sim_ctx(), g.lp);
    let start = board_plan(g);
    let mut own = Lay::new(g, start.clone())?;
    // (the seeds after those of ECON_LAYOUT_CHOICE's own trials, at most 16)
    let seeds = crate::laychoice::trial_seeds(g, 32 + c.battles).split_off(32);
    own.fight(&o, &wave, &sim, lp, &seeds);
    let t = crate::laychoice::theory_own(g, &wave)? + own.pos;
    let (lost, kept) = (mean(&own.lp), mean(&own.layers));
    let gap = t - kept;
    let fire = c.gap <= 0.0 || lost > 0.0 || (gap >= 2.0 && gap >= c.gap * t);
    let mut ls = if fire { changes(g, c.changes, &start, &wave) } else { vec![] };
    for l in ls.iter_mut() { l.fight(&o, &wave, &sim, lp, &seeds); }
    let mut best = &own;
    for l in &ls { if mean(&l.v) > mean(&best.v) + 1e-9 { best = l; } }
    let r3 = |x: f64| teach::jn(crate::jsmath::fixed_num(x, 3));
    let rec = json!({ "fire": fire, "fights": c.battles * (ls.len() + 1), "moved": moved(&best.plan, &start), "t": r3(t), "layers": [r3(kept), r3(mean(&best.layers))], "lp": [r3(lost), r3(mean(&best.lp))], "ms": t0.elapsed().as_millis() as u64 });
    let plan = best.plan.clone();
    if plan != start && !teach::put_plan(g, &plan) { return None; }   // (Lay::new has put it on a copy: it stands)
    Some(rec)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_switch() {
        assert_eq!(Cfg::parse("10:1:0.1"), Some(Cfg::default()));
        assert_eq!(Cfg::parse(" 0:16:0 "), Some(Cfg { changes: 0, battles: 16, gap: 0.0 }));
        for s in ["1", "10:1", "10:0:0.1", "10:17:0.1", "65:1:0.1", "10:1:1.5", "10:1:-1", "10:1:x", "10:1:0.1:2"] { assert_eq!(Cfg::parse(s), None, "{s}"); }
    }
    #[test]
    fn a_quarter_turn_follows_the_facings() { for k in 0..4 { for (i, d) in DIRS.iter().enumerate() { assert_eq!(turn(d.vec(), k), DIRS[(i + k) % 4].vec()); } } }
    #[test]
    fn what_a_layout_is_worth() {
        // 10 layers more, one LP lost, a leak without LP lost: each moves the value the way it should, and an LP counts for more when few are left
        let (o, cap) = (obj(), 10.0);
        let v = |layers: f64, leaks: f64, lp: f64| o.value(8, &[leaks, leaks, layers, 20.0, 0.0], 0.0, lp, None, cap, 0.0);
        assert!(v(40.0, 0.0, 18.0) > v(30.0, 0.0, 18.0));
        assert!(v(40.0, 0.0, 18.0) > v(40.0, 1.0, 18.0));
        assert!(v(40.0, 0.0, 18.0) - v(40.0, 1.0, 18.0) < v(40.0, 0.0, 4.0) - v(40.0, 1.0, 4.0));
    }
}
