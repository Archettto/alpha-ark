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
use crate::layout::*;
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
            if let Some(l) = Lay::new(g, q.clone(), "trial") { seen.push(sg); out.push(l); k += 1; }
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
    let (o, sim, lp) = (worth(), crate::env::sim_ctx(), g.lp);
    let start = board_plan(g);
    let mut own = Lay::new(g, start.clone(), "own")?;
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
}
