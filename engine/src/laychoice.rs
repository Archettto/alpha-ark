//! ECON_LAYOUT_CHOICE=<max>:<trials> (e.g. 5:0), unset: nothing here runs. At the end of a round's prep, after the layout tools (the placement model's
//! layout, its summons included, is candidate 0), the economy net chooses one of up to <max> layouts whose layers per bond differ — a decision of its own
//! (T_LAYOUT candidates), trained by PPO with the reward unchanged. Layers of different bonds are worth different amounts; the placement objective and the
//! theoretical optimum add them up as equal, so with the total about the same the choice of bonds is left to the net that knows the lineup's plan.
//!
//! Candidates: the theoretical optimum of the predicted layers (crate::theory, ECON_STAKE_TAB's table) from candidate 0, once with
//! every layer at 1 and once per lit bond with that bond's layers weighted (ECON_LAYOUT_W, default 1.5 and 3). Summons are lifted
//! before the climb and put back at their tiles (where the game lets them stand; else the built-in tiles, bot::place_summons). Each is
//! checked with the game's rules (teach::gen_check) and deduplicated by its predicted layers per bond (every bond within
//! ECON_LAYOUT_TOL = 2 layers of a kept one: dropped); each kept one goes through the prep's end (fachain::prep_end) on a copy.
//! With <trials> 0 no battle is fought: they are ordered by the layers in all, and the trial features carry the prediction.
//! With <trials> > 0 the ECON_LAYOUT_KEEP = 8 most different from candidate 0 fight <trials> battles on the round's live field
//! (teach::live_normal_opts) on seeds of their own — the same seeds for every candidate, never the round's own battle seeds.
//! Candidates beaten by another (no bond more layers, no less LP lost) are dropped; candidate 0 always stays. With one candidate
//! left there is no decision (no step).
//! ECON_STAKE (rounds 1–14 fight no battle): candidate 0 is the round's theoretical optimum as before (crate::stake::optimise), the
//! others are climbed from it. The skipped battle then adds the chosen layout's predicted layers.
//!
//! Features per candidate (LAYF floats, training/econ/full/attn/model.py LAYF): per bond (BONDS order), minus candidate 0's — predicted
//! permanent battle layers, the trials' mean permanent and temporary layers, the prep end's layers (the engine's), the next prep start's positional
//! layers; then LP lost (mean, max), leaks (mean, share of trials with one), each as itself and minus candidate 0's, the total
//! predicted / tried layer difference, the battle's seconds (and minus 0's), operators moved, candidate 0 or not.
//!
//! Only a net with the layout input (attn.rs `lay`, model.py lay=True) decides; its lay weights start at zero and lay_b0 at 3.5, so
//! the greedy choice is candidate 0 and every match is the one without the switch.
//!
//! ECON_LAYOUT_PLACE=1: a chosen plan other than candidate 0 is not played as it was climbed (it knows the layers only), but laid out by the placement
//! model, which keeps the plan's relations (`place`, crate::theory::links, gen.rs "rel").
use crate::econ::cands::{Act, Cand, BONDS, DYN_MAX, T_LAYOUT};
use crate::game::*;
use crate::teach::{self, Plan, WaveJs};
use serde_json::{json, Value};
use std::collections::HashMap;

pub const NB: usize = 26;
/// ECON_LAYOUT_BOSS=1: the layer plans at the Final Assault's and the Hidden Core's prep too, with those rounds' layer rates,
/// and the leader rounds' placement model lays the chosen one out. Never a trial battle there; no swaps (ECON_SWAP). Unset: normal rounds only
pub fn boss_on() -> bool { static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *C.get_or_init(|| std::env::var("ECON_LAYOUT_BOSS").map(|v| v == "1").unwrap_or(false)) }
/// is this a prep the layer plans look at
pub fn round_ok(g: &Game) -> bool { g.wave.is_some() || (boss_on() && g.boss_wave.is_some()) }
/// the round's enemies, and whether they are a leader's; None: not a prep the layer plans look at
pub fn round_wave(g: &Game) -> Option<(WaveJs, bool)> { if round_ok(g) { Some(teach::prep_wave(g)) } else { None } }
/// the state the layer functions get: teach::state_of, with ECON_PREP_SIM the prep layers by places (crate::prepsim::table)
pub fn state(g: &mut Game, wave: &WaveJs) -> Value {
    let boss = g.wave.is_none() && g.boss_wave.is_some();
    let mut st = teach::state_of(g, wave, boss);
    if crate::prepsim::on() { st["prep"] = crate::prepsim::table(g); }
    st
}
/// the scalars after the five per-bond blocks
pub const EXTRA: usize = 14;
/// the features per layout candidate (model.py LAYF)
pub const LAYF: usize = 5 * NB + EXTRA;
/// the climb's steps (crate::theory::opt_state_w): finite, with no time cap, so a candidate does not depend on the machine
const ITERS: usize = 200;

pub struct Cfg { pub max: usize, pub trials: usize, pub weights: Vec<f64>, pub tol: f64, pub keep: usize }

/// ECON_LAYOUT_CHOICE=<max>:<trials> (e.g. 5:0), None unset. Needs ECON_STAKE_TAB (crate::theory's table)
pub fn cfg() -> Option<&'static Cfg> {
    static C: std::sync::OnceLock<Option<Cfg>> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        let v = std::env::var("ECON_LAYOUT_CHOICE").ok().filter(|s| !s.trim().is_empty())?;
        let (a, b) = v.split_once(':').unwrap_or_else(|| panic!("ECON_LAYOUT_CHOICE={}: expected <max candidates>:<trial battles>", v));
        let max: usize = a.trim().parse().ok().filter(|m| *m >= 2).unwrap_or_else(|| panic!("ECON_LAYOUT_CHOICE={}: the candidates must be ≥ 2", v));
        let trials: usize = b.trim().parse().ok().filter(|t| (0..=16).contains(t)).unwrap_or_else(|| panic!("ECON_LAYOUT_CHOICE={}: trial battles 0–16", v));
        if trials > 0 && crate::stake::on() { panic!("ECON_LAYOUT_CHOICE={}: ECON_STAKE fights no battles, use <max>:0", v); }
        if crate::theory::tab().is_none() { panic!("ECON_LAYOUT_CHOICE needs ECON_STAKE_TAB (the theoretical optimum's table)"); }
        let num = |k: &str, d: f64| std::env::var(k).ok().filter(|s| !s.trim().is_empty()).map(|s| s.trim().parse::<f64>().unwrap_or_else(|_| panic!("{}={}: not a number", k, s))).unwrap_or(d);
        let weights: Vec<f64> = match std::env::var("ECON_LAYOUT_W").ok().filter(|s| !s.trim().is_empty()) {
            Some(s) => s.split(',').map(|x| x.trim().parse::<f64>().ok().filter(|w| w.is_finite() && *w > 0.0).unwrap_or_else(|| panic!("ECON_LAYOUT_W: bad weight {:?}", x))).collect(),
            None => vec![1.5, 3.0],
        };
        Some(Cfg { max, trials, weights, tol: num("ECON_LAYOUT_TOL", 2.0), keep: num("ECON_LAYOUT_KEEP", 8.0).max(2.0) as usize })
    }).as_ref()
}

/// one layout candidate
pub struct Lc<'d> {
    /// the match with this layout (the prep not ended)
    pub g: Game<'d>,
    /// where it came from: "0", "plain" (every layer 1) or "<bond>×<w>"
    pub src: String,
    /// operators on another tile or facing than in candidate 0
    pub moved: usize,
    /// predicted permanent battle layers; the static positional layers of this prep's end and of the next prep's start
    pub pred: [f64; NB], pub pos_fin: [f64; NB], pub pos_start: [f64; NB],
    /// the prediction as crate::theory gives it (ECON_STAKE adds these layers for the skipped battle)
    pub perm: Vec<(String, f64)>,
    /// after the trials: the prep end's layers (the engine's), the battles' mean permanent / temporary layers, and per battle the
    /// LP lost, the leaks and the seconds
    pub fin: [f64; NB], pub tperm: [f64; NB], pub ttemp: [f64; NB], pub lp: Vec<f64>, pub leaks: Vec<f64>, pub sec: Vec<f64>,
    /// ECON_LAYOUT_CHECK: the board after the trial's prep end (board_sig)
    pub sig_end: String,
}
impl<'d> Lc<'d> {
    fn mean(v: &[f64]) -> f64 { if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } }
    pub fn lp_mean(&self) -> f64 { Self::mean(&self.lp) }
    fn lp_max(&self) -> f64 { self.lp.iter().copied().fold(0.0, f64::max) }
    fn leak_mean(&self) -> f64 { Self::mean(&self.leaks) }
    fn leak_share(&self) -> f64 { if self.leaks.is_empty() { 0.0 } else { self.leaks.iter().filter(|x| **x > 0.0).count() as f64 / self.leaks.len() as f64 } }
    fn sec_mean(&self) -> f64 { Self::mean(&self.sec) }
    /// per bond: the layers this layout is expected to keep (predicted battle + prep end + next prep start)
    fn keep_pred(&self) -> [f64; NB] { let mut o = [0.0; NB]; for b in 0..NB { o[b] = self.pred[b] + self.fin[b] + self.pos_start[b]; } o }
    fn keep_trial(&self) -> [f64; NB] { let mut o = [0.0; NB]; for b in 0..NB { o[b] = self.tperm[b] + self.fin[b] + self.pos_start[b]; } o }
    /// before the trials: predicted battle + the static positional layers (the dedup's vector)
    fn dedup_vec(&self) -> [f64; NB] { let mut o = [0.0; NB]; for b in 0..NB { o[b] = self.pred[b] + self.pos_fin[b] + self.pos_start[b]; } o }
}

/// a round's candidates: `lcs[0]` is the board as it stands; one entry means there is nothing to decide
pub struct Built<'d> { pub lcs: Vec<Lc<'d>>, pub raw: usize, pub ms: f64 }

pub(crate) fn bond_ix(name: &str) -> Option<usize> { BONDS.iter().position(|b| *b == name) }
fn arr_of(m: &[(String, f64)]) -> [f64; NB] { let mut o = [0.0; NB]; for (b, v) in m { if let (Some(i), true) = (bond_ix(b), v.is_finite()) { o[i] += v; } } o }
/// a battle result's per-bond map (layerGains / tempLayerGains)
pub(crate) fn arr_val(v: Option<&Value>) -> [f64; NB] {
    let mut o = [0.0; NB];
    if let Some(m) = v.and_then(|x| x.as_object()) { for (b, x) in m { if let (Some(i), Some(n)) = (bond_ix(b), x.as_f64().filter(|n| n.is_finite())) { o[i] += n; } } }
    o
}
fn map_of(a: &[f64; NB]) -> Value {
    Value::Object(a.iter().enumerate().filter(|(_, v)| v.abs() > 1e-9).map(|(i, v)| (BONDS[i].to_string(), teach::jn(crate::jsmath::fixed_num(*v, 3)))).collect())
}
/// the layers per bond now
pub fn layers_now(g: &Game) -> [f64; NB] {
    let mut o = [0.0; NB];
    for (i, s) in g.bonds.iter().enumerate() { if let Some(s) = s { if let Some(k) = bond_ix(&g.d.bonds[i].id) { if s.layers.is_finite() { o[k] = s.layers; } } } }
    o
}
/// the layers per bond a step added to `pre`
pub fn added(pre: &[f64; NB], g: &Game) -> [f64; NB] { let mut f = layers_now(g); for b in 0..NB { f[b] -= pre[b]; } f }
fn board_plan(g: &Game) -> Plan { g.board.v.iter().map(|(k, p)| (p.uid, *k, p.dir.unwrap_or(Dir::Right))).collect() }
fn moved(a: &Game, b: &Game) -> usize {
    a.board.v.iter().filter(|x| x.1.kind == Kind::Chess).filter(|(k, p)| !b.board.v.iter().any(|(k2, q)| q.uid == p.uid && k2 == k && q.dir.unwrap_or(Dir::Right) == p.dir.unwrap_or(Dir::Right))).count()
}

/// teach::prep_positional itemised: per bond, the positional prep traits' layers of this prep's end (fin) and of the next prep's
/// start (start: SERVER_PREP_START traits and SERVER_TRIGGER_ANOTHER, apart), the board as it stands
pub fn pos_by_bond(g: &Game) -> ([f64; NB], [f64; NB]) {
    if crate::prepsim::on() { return crate::prepsim::by_bond(g); }
    let d = g.d;
    let active: Vec<crate::data::BId> = g.bonds.iter().enumerate().filter(|(_, b)| b.map(|s| s.active).unwrap_or(false)).map(|(i, _)| i as crate::data::BId).collect();
    let at: Vec<(Key, &Piece, Dir)> = g.board.v.iter().filter(|x| x.1.kind == Kind::Chess).map(|(k, p)| (*k, p, p.dir.unwrap_or(Dir::Right))).collect();
    let bonds_of = |p: &Piece| -> Vec<usize> { d.ch(p.id).bonds.iter().filter(|b| active.contains(b)).filter_map(|b| bond_ix(&d.bond(*b).id)).collect() };
    let gars = |p: &Piece| -> Vec<&crate::data::Garrison> { d.ch(p.id).garrisons.iter().filter_map(|gid| d.garrison(gid)).collect() };
    let front = |k: Key, dir: Dir, n: i32| -> Option<&(Key, &Piece, Dir)> { let (a, b) = dir.vec(); let t = (k.0 + a * n, k.1 + b * n); at.iter().find(|x| x.0 == t) };
    let num = |v: Option<&Value>| { let x = crate::jsv::to_number(v); if x.is_nan() { 0.0 } else { x } };
    let is_start = |g2: &crate::data::Garrison| g2.raw.get("eventType").and_then(|v| v.as_str()) == Some("SERVER_PREP_START");
    let listed = |g2: &crate::data::Garrison| -> Vec<usize> {
        g2.raw.get("bbStr").and_then(|s| s.get("bond")).and_then(|x| x.as_str()).unwrap_or("").split(',').filter(|s| !s.is_empty())
            .filter(|b| d.bid(b).map(|i| active.contains(&i)).unwrap_or(false)).filter_map(bond_ix).collect()
    };
    // the terms (next prep's start?, bond, layers)
    let mut terms: Vec<(bool, usize, f64)> = vec![];
    for x in &at {
        // position(x, h, amount): the holder's own active bonds and those of the piece on its link tile (front / behind)
        let position = |terms: &mut Vec<(bool, usize, f64)>, h: &crate::data::Garrison, amount: f64, st: bool| {
            for b in bonds_of(x.1) { terms.push((st, b, amount)); }
            let dirn = if h.raw.get("bbStr").and_then(|s| s.get("dir")).and_then(|v| v.as_str()) == Some("behind") { -1 } else { 1 };
            if let Some(o) = front(x.0, x.2, dirn) { if o.1.uid != x.1.uid { for b in bonds_of(o.1) { terms.push((st, b, amount)); } } }
        };
        for g2 in gars(x.1) {
            let k = g2.effect_key.as_str();
            if k == "SERVER_ADD_BOND_POSITION" { position(&mut terms, g2, num(g2.bb.get("count")), is_start(g2)); }
            else if k == "SERVER_ADD_BOND_POSITION_COUNT_SELL_PRICE" {
                let sp = d.ch(x.1.id).sell_price.filter(|v| *v != 0.0 && !v.is_nan()).unwrap_or(1.0);
                let multi = { let m = crate::jsv::to_number(g2.bb.get("multi")); if m != 0.0 && !m.is_nan() { m } else { 1.0 } };
                position(&mut terms, g2, sp * multi, is_start(g2));
            } else if k == "SERVER_FRONT_SAME_EFFECT_PREP_FIN" || k == "SERVER_FRONT_SAME_EFFECT_PREP_START" {
                let st = k.ends_with("START");
                let ev = if st { "SERVER_PREP_START" } else { "SERVER_PREP_FIN" };
                let o = match front(x.0, x.2, 1) { Some(o) => o.1, None => continue };
                for h in gars(o) {
                    if h.raw.get("eventType").and_then(|v| v.as_str()) != Some(ev) { continue; }
                    if h.effect_key == "SERVER_ADD_BOND" { let n = num(h.bb.get("count")); for b in listed(h) { terms.push((st, b, n)); } }
                    else if h.effect_key == "SERVER_ADD_BOND_POSITION" { position(&mut terms, h, num(h.bb.get("count")), st); }
                }
            } else if k == "SERVER_TRIGGER_ANOTHER" {
                let o = match front(x.0, x.2, 1) { Some(o) => o.1, None => continue };
                for h in gars(o) {
                    if h.raw.get("eventType").and_then(|v| v.as_str()) == Some("SERVER_GAIN") && h.effect_key == "SERVER_ADD_BOND" { let n = num(h.bb.get("count")); for b in listed(h) { terms.push((true, b, n)); } }
                }
            }
        }
    }
    let (mut fin, mut start) = ([0.0; NB], [0.0; NB]);
    for (st, b, n) in terms { if st { start[b] += n; } else { fin[b] += n; } }
    (fin, start)
}

/// a summon on the board whose summoner stands there too (they are lifted before a climb and put back)
struct Sm { owner: u32, tid: u16, at: Key, dir: Dir }
fn summons_of(g: &Game) -> Vec<Sm> {
    let owners: Vec<u32> = g.board.v.iter().filter(|x| x.1.kind == Kind::Chess).map(|x| x.1.uid).collect();
    g.board.v.iter().filter(|x| x.1.kind == Kind::Token && x.1.owner_uid.map(|o| owners.contains(&o)).unwrap_or(false))
        .map(|(k, p)| Sm { owner: p.owner_uid.unwrap(), tid: p.id, at: *k, dir: p.dir.unwrap_or(Dir::Right) }).collect()
}

/// the predicted permanent battle layers per bond of the board as it stands (theory's evaluation without a climb), on a copy
fn predict(g: &Game, wave: &WaveJs, tab: &crate::theory::Tab) -> Option<Vec<(String, f64)>> {
    let mut gc = g.clone();
    let st = state(&mut gc, wave);
    crate::theory::opt_state_w(tab, &st, f64::INFINITY, 0, None).ok().map(|o| o.perm)
}

/// one climbed layout from candidate 0 (`bw`: the bond weights): the match with it applied and its summons back, or None (no move,
/// a skipped climb, a layout or summon the game refuses)
fn climb<'d>(g0: &Game<'d>, wave: &WaveJs, tab: &crate::theory::Tab, bw: Option<&HashMap<String, f64>>, sms: &[Sm], n_sm: usize) -> Option<Game<'d>> {
    let mut gc = g0.clone();
    if !sms.is_empty() { gc.lift_summons(); }
    let st = state(&mut gc, wave);
    let o = crate::theory::best(tab, &st, f64::INFINITY, ITERS, bw).ok()?;
    if o.skipped.is_some() || o.moved == 0 { return None; }
    if !teach::apply_plan(&mut gc, &o.plan_json(), 8) { return None; }
    // the summons back where they stood when the game lets them (a summoner's range follows its new tile), else the bot's tiles
    let mut missing = false;
    for s in sms {
        let ok = match gc.summon_stack(s.owner, s.tid) { Some(su) => gc.move_to_board(su, s.at.0, s.at.1, s.dir).is_ok(), None => false };
        if !ok { missing = true; }
    }
    if missing { gc.place_summons(); }
    if gc.board.v.iter().filter(|x| x.1.kind == Kind::Token).count() != n_sm { return None; }
    let plan = teach::plan_out(&board_plan(&gc));
    if teach::gen_check(&mut gc, plan.as_array().unwrap()).is_some() { return None; }
    Some(gc)
}

/// crate::swapchoice: the predicted permanent battle layers per bond of the board as it stands
pub(crate) fn predicted(g: &Game, wave: &WaveJs, tab: &crate::theory::Tab) -> Option<[f64; NB]> { Some(arr_of(&predict(g, wave, tab)?)) }
/// crate::swapchoice: the layout climbed from a board without summons (the board itself when nobody moves) and its predicted layers per bond; None: a
/// skipped climb or a layout the game refuses. `bw`: the climb's bond weights (the layers returned are unweighted)
pub(crate) fn climbed<'d>(g0: &Game<'d>, wave: &WaveJs, tab: &crate::theory::Tab, bw: Option<&HashMap<String, f64>>) -> Option<(Game<'d>, [f64; NB])> {
    let mut gc = g0.clone();
    let st = state(&mut gc, wave);
    let o = crate::theory::best(tab, &st, f64::INFINITY, ITERS, bw).ok()?;
    if o.skipped.is_some() || (o.moved > 0 && !teach::apply_plan(&mut gc, &o.plan_json(), 8)) { return None; }
    let p = predicted(&gc, wave, tab)?;
    Some((gc, p))
}

/// the predicted permanent battle layers of the board as it stands, in all
pub fn theory_own(g: &Game, wave: &WaveJs) -> Option<f64> { Some(predict(g, wave, crate::theory::tab()?)?.iter().map(|x| x.1).filter(|x| x.is_finite()).sum()) }
/// the predicted layers in all of the board as it stands (battle + the positional layers of the prep's end and the next prep's start)
pub fn total(g: &Game, wave: &WaveJs) -> Option<f64> {
    let (a, b) = pos_by_bond(g);
    Some(arr_of(&predict(g, wave, crate::theory::tab()?)?).iter().sum::<f64>() + a.iter().sum::<f64>() + b.iter().sum::<f64>())
}
/// the most layers a layout of this board's operators is predicted to bring (the summons left out of its moves); None: no layer table
pub fn most(g: &Game, wave: &WaveJs) -> Option<f64> {
    let n_sm = g.board.v.iter().filter(|x| x.1.kind == Kind::Token).count();
    let own = total(g, wave)?;
    Some(climb(g, wave, crate::theory::tab()?, None, &summons_of(g), n_sm).and_then(|gc| total(&gc, wave)).unwrap_or(own).max(own))
}
/// the relations of the board as it stands that bring layers (crate::theory::links)
pub fn links(g: &Game, wave: &WaveJs) -> Vec<crate::theory::Link> {
    match crate::theory::tab() { Some(tab) => crate::theory::links(tab, &state(&mut g.clone(), wave)), None => vec![] }
}
/// the round's real battle seeds (solo n:<r>:0, a co-op seat's n:<r>:<seat>, the 联防 u:<r>) — no trial may use one
fn real_seeds(g: &Game) -> Vec<u32> {
    let mut v: Vec<u32> = (0..4).map(|i| crate::rng::derive_seed(g.seed, &format!("n:{}:{}", g.round, i))).collect();
    v.push(crate::rng::derive_seed(g.seed, &format!("u:{}", g.round)));
    v
}
/// the trial seeds of this round: derive_seed(match seed, lc:<round>:<i>), any real battle seed skipped
pub fn trial_seeds(g: &Game, n: usize) -> Vec<u32> {
    let real = real_seeds(g);
    let mut out = vec![];
    let mut i = 0u32;
    while out.len() < n {
        let s = crate::rng::derive_seed(g.seed, &format!("lc:{}:{}", g.round, i));
        i += 1;
        if real.contains(&s) || out.contains(&s) { continue; }
        out.push(s);
    }
    out
}

/// the prep's end and the trial battles of one candidate (on copies)
fn trial(c: &mut Lc, wave: &WaveJs, sim: &teach::SimCtx, seeds: &[u32]) {
    let mut ge = c.g.clone();
    let before = layers_now(&ge);
    crate::fachain::prep_end(&mut ge);
    let after = layers_now(&ge);
    if check_on() { c.sig_end = board_sig(&ge); }
    for b in 0..NB { c.fin[b] = after[b] - before[b]; }
    let lp_cap = ge.d.config.get("lpCapPerRound").filter(|x| !x.is_null()).and_then(|x| x.as_f64()).unwrap_or(10.0);
    let (mut perm, mut temp) = ([0.0; NB], [0.0; NB]);
    for &s in seeds {
        let mut gb = ge.clone();
        gb.phase = Phase::Combat;
        let mut spec = teach::live_normal_opts(&mut gb, &sim.seat, wave);
        spec["seed"] = json!(s);
        let mut b = crate::sim::Battle::new(sim.data.clone(), &spec, s, "n:ai_0");
        let cap = (3700.0 / b.dt).ceil() as usize;
        let mut t = 0usize;
        while !b.finished && t < cap { b.step(); t += 1; }
        if !b.finished { b.force_end("timeout"); }
        let pp = b.result.as_ref().and_then(|r| r.get("perPlayer")).and_then(|x| x.get("ai_0")).cloned().filter(|x| !x.is_null()).unwrap_or_else(teach::empty_per_player);
        let lk: Vec<&Value> = pp.get("leaked").and_then(|x| x.as_array()).map(|a| a.iter().filter(|l| l.is_object() && l.get("counted") != Some(&json!(false))).collect()).unwrap_or_default();
        let lp = lk.iter().fold(0.0, |a, l| a + l.get("lpr").and_then(|x| x.as_f64()).filter(|x| x.is_finite()).unwrap_or(1.0));
        c.lp.push(crate::jsmath::min(lp_cap, lp));
        c.leaks.push(lk.len() as f64);
        c.sec.push(t as f64 * b.dt);
        let (p, q) = (arr_val(pp.get("layerGains")), arr_val(pp.get("tempLayerGains")));
        for k in 0..NB { perm[k] += p[k]; temp[k] += q[k]; }
    }
    if seeds.is_empty() { c.tperm = c.pred; return; }   // no trials: the prediction stands in for them
    let n = seeds.len() as f64;
    for k in 0..NB { c.tperm[k] = perm[k] / n; c.ttemp[k] = temp[k] / n; }
}

/// the candidates of the match as it stands at the end of a normal prep (the layout tools done): None when the round has no
/// decision to offer at all (not a normal round, no operator on the board); Some with one entry when only candidate 0 is left
pub fn candidates<'d>(g: &Game<'d>, c: &Cfg) -> Option<Built<'d>> {
    let t0 = std::time::Instant::now();
    let (wave, boss) = round_wave(g)?;
    if !g.board.v.iter().any(|x| x.1.kind == Kind::Chess) { return None; }
    let tab = crate::theory::tab()?;
    let trials = if boss { 0 } else { c.trials };   // (a leader round fights no trial battle)
    let (pf0, ps0) = pos_by_bond(g);
    let z = [0.0; NB];
    let mk = |gg: Game<'d>, src: String, perm: Vec<(String, f64)>, mv: usize| -> Lc<'d> {
        let (pf, ps) = pos_by_bond(&gg);
        Lc { g: gg, src, moved: mv, pred: arr_of(&perm), perm, pos_fin: pf, pos_start: ps, fin: z, tperm: z, ttemp: z, lp: vec![], leaks: vec![], sec: vec![], sig_end: String::new() }
    };
    let pred0 = predict(g, &wave, tab)?;
    let mut c0 = mk(g.clone(), "0".into(), pred0, 0);
    c0.pos_fin = pf0; c0.pos_start = ps0;
    // the climbs: every layer 1, then each lit bond weighted
    let sms = summons_of(g);
    let n_sm = g.board.v.iter().filter(|x| x.1.kind == Kind::Token).count();
    let mut runs: Vec<(String, Option<HashMap<String, f64>>)> = vec![("plain".into(), None)];
    for (i, s) in g.bonds.iter().enumerate() {
        if !s.map(|s| s.active).unwrap_or(false) { continue; }
        let id = &g.d.bonds[i].id;
        if bond_ix(id).is_none() { continue; }
        for &w in &c.weights { runs.push((format!("{}×{}", id, w), Some(HashMap::from([(id.clone(), w)])))); }
    }
    let mut raw: Vec<Lc<'d>> = vec![];
    for (src, bw) in &runs {
        let gc = match climb(g, &wave, tab, bw.as_ref(), &sms, n_sm) { Some(x) => x, None => continue };
        let pred = match predict(&gc, &wave, tab) { Some(p) => p, None => continue };
        let mv = moved(&gc, g);
        raw.push(mk(gc, src.clone(), pred, mv));
    }
    let n_raw = raw.len();
    // dedup by the layers per bond: the candidates most different from candidate 0 first
    let v0 = c0.dedup_vec();
    // (no trials: the most predicted layers in all first, every one that differs kept)
    let mut order: Vec<(f64, usize, usize)> = raw.iter().enumerate().map(|(i, l)| {
        let v = l.dedup_vec();
        (if trials == 0 { v.iter().sum::<f64>() } else { (0..NB).map(|b| (v[b] - v0[b]).abs()).fold(0.0, f64::max) }, l.moved, i)
    }).collect();
    order.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let mut kept_ix: Vec<usize> = vec![];
    let mut kept_v: Vec<[f64; NB]> = vec![v0];
    for (_, _, i) in order {
        if trials > 0 && kept_ix.len() + 1 >= c.keep { break; }
        let v = raw[i].dedup_vec();
        if kept_v.iter().all(|k| (0..NB).any(|b| (v[b] - k[b]).abs() >= c.tol)) { kept_ix.push(i); kept_v.push(v); }
    }
    let mut slots: Vec<Option<Lc<'d>>> = raw.into_iter().map(Some).collect();
    let mut lcs: Vec<Lc<'d>> = vec![c0];
    for i in kept_ix { lcs.push(slots[i].take().unwrap()); }
    if lcs.len() == 1 { return Some(Built { lcs, raw: n_raw, ms: t0.elapsed().as_secs_f64() * 1000.0 }); }
    // the trials: the same seeds for every candidate
    let sim = crate::env::sim_ctx();
    let seeds = trial_seeds(g, trials);
    for l in lcs.iter_mut() { trial(l, &wave, &sim, &seeds); }
    // no trials: by the layers they keep, the engine's prep end included
    if trials == 0 { let z = lcs.remove(0); lcs.sort_by(|a, b| b.keep_pred().iter().sum::<f64>().partial_cmp(&a.keep_pred().iter().sum::<f64>()).unwrap_or(std::cmp::Ordering::Equal)); lcs.insert(0, z); }
    // drop the candidates another one beats (no bond more layers, no less LP lost); candidate 0 stays
    let mut alive: Vec<bool> = vec![true; lcs.len()];
    for j in 1..lcs.len() {
        let (vj, lj) = (lcs[j].keep_pred(), lcs[j].lp_mean());
        let beaten = (0..lcs.len()).any(|i| i != j && alive[i] && {
            let (vi, li) = (lcs[i].keep_pred(), lcs[i].lp_mean());
            (0..NB).all(|b| vj[b] <= vi[b] + 1e-6) && lj >= li - 1e-9
        });
        if beaten { alive[j] = false; }
    }
    let mut out: Vec<Lc<'d>> = vec![];
    for (l, a) in lcs.into_iter().zip(alive) { if a && out.len() < c.max { out.push(l); } }
    Some(Built { lcs: out, raw: n_raw, ms: t0.elapsed().as_secs_f64() * 1000.0 })
}

/// the decision's candidates (T_LAYOUT, Act::Layout(k)) and their features (LAYF per candidate, Toks.ly)
pub fn cands_feats(b: &Built) -> (Vec<Cand>, Vec<f32>) {
    let z = &b.lcs[0];
    let (kp0, kt0) = (z.keep_pred(), z.keep_trial());
    let mut f: Vec<f32> = Vec::with_capacity(b.lcs.len() * LAYF);
    let mut cands = vec![];
    for (k, l) in b.lcs.iter().enumerate() {
        let blocks: [(&[f64; NB], &[f64; NB]); 5] = [(&l.pred, &z.pred), (&l.tperm, &z.tperm), (&l.ttemp, &z.ttemp), (&l.fin, &z.fin), (&l.pos_start, &z.pos_start)];
        for (a, a0) in blocks { for i in 0..NB { f.push((a[i] - a0[i]) as f32); } }
        let (kp, kt) = (l.keep_pred(), l.keep_trial());
        let ex = [l.lp_mean(), l.lp_mean() - z.lp_mean(), l.lp_max(), l.lp_max() - z.lp_max(), l.leak_mean(), l.leak_mean() - z.leak_mean(),
            l.leak_share(), l.leak_share() - z.leak_share(), kp.iter().sum::<f64>() - kp0.iter().sum::<f64>(), kt.iter().sum::<f64>() - kt0.iter().sum::<f64>(),
            l.sec_mean(), l.sec_mean() - z.sec_mean(), l.moved as f64, if k == 0 { 1.0 } else { 0.0 }];
        debug_assert_eq!(ex.len(), EXTRA);
        f.extend(ex.iter().map(|x| *x as f32));
        cands.push(Cand { t: T_LAYOUT, a: 0, b: 0, i: 0, y: 0, dy: [0.0; DYN_MAX], act: Act::Layout(k) });
    }
    debug_assert_eq!(f.len(), b.lcs.len() * LAYF);
    (cands, f)
}

/// the round's record (real.lc): candidates, choice, and per candidate where it came from, its mean LP lost and its predicted /
/// tried layer difference to candidate 0; for the chosen one its per-bond predicted, tried and prep layers (the real battle's are
/// added after it, add_real)
pub fn record(b: &Built, round: i64, a: usize) -> Value {
    let z = &b.lcs[0];
    let r3 = |x: f64| teach::jn(crate::jsmath::fixed_num(x, 3));
    let mut o = json!({ "r": round, "n": b.lcs.len(), "raw": b.raw, "ms": r3(b.ms) });
    if b.lcs.len() > 1 {
        let c = &b.lcs[a];
        let m = o.as_object_mut().unwrap();
        m.insert("a".into(), json!(a));
        m.insert("src".into(), json!(b.lcs.iter().map(|l| l.src.clone()).collect::<Vec<_>>()));
        m.insert("lp".into(), json!(b.lcs.iter().map(|l| r3(l.lp_mean())).collect::<Vec<_>>()));
        m.insert("dp".into(), json!(b.lcs.iter().map(|l| r3(l.keep_pred().iter().sum::<f64>() - z.keep_pred().iter().sum::<f64>())).collect::<Vec<_>>()));
        m.insert("dt".into(), json!(b.lcs.iter().map(|l| r3(l.keep_trial().iter().sum::<f64>() - z.keep_trial().iter().sum::<f64>())).collect::<Vec<_>>()));
        m.insert("pred".into(), map_of(&c.pred));
        m.insert("trial".into(), map_of(&c.tperm));
        m.insert("temp".into(), map_of(&c.ttemp));
        m.insert("fin".into(), map_of(&c.fin));
        m.insert("start".into(), map_of(&c.pos_start));
        // ECON_LAYOUT_CHECK with ECON_PREP_SIM: per candidate the prep layers by places, the search's table against the traits run on the board
        if let (true, true, Some(tab)) = (check_on(), crate::prepsim::on(), crate::theory::tab()) { if let Some((wave, _)) = round_wave(&z.g) {
            m.insert("pt".into(), json!(b.lcs.iter().map(|l| [r3(crate::theory::prep_now(tab, &state(&mut l.g.clone(), &wave)).unwrap_or(f64::NAN)), r3(l.pos_fin.iter().chain(&l.pos_start).sum::<f64>())]).collect::<Vec<_>>()));
        } }
        // ECON_LAYOUT_CHECK: every candidate's layers per bond minus candidate 0's (predicted battle + prep end + next prep start)
        if check_on() { let k0 = z.keep_pred(); m.insert("kb".into(), json!(b.lcs.iter().map(|l| { let mut k = l.keep_pred(); for i in 0..NB { k[i] -= k0[i]; } map_of(&k) }).collect::<Vec<_>>())); }
    }
    o
}
/// ECON_LAYOUT_CHECK=1: the record keeps the chosen layout's board ("sig") and add_real says whether the real
/// battle's board is that one ("same")
pub fn check_on() -> bool { static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *C.get_or_init(|| std::env::var("ECON_LAYOUT_CHECK").map(|v| v == "1").unwrap_or(false)) }
/// the board as text: every piece (operators, summons, items) with its tile and facing, sorted
pub fn board_sig(g: &Game) -> String {
    let mut v: Vec<String> = g.board.v.iter().map(|(k, p)| format!("{}:{}:{}@{},{}:{}", p.kind.as_str(), p.id, p.uid, k.0, k.1, p.dir.unwrap_or(Dir::Right).as_str())).collect();
    v.sort(); v.join(" ")
}

/// the round's real battle on the chosen layout (predicted / tried against the real layers, per bond); `sig`: the board as the
/// real battle started (ECON_LAYOUT_CHECK, board_sig)
pub fn add_real(rec: &mut Value, pp: &Value, fin: Option<&[f64; NB]>, sig: Option<&str>) {
    if let Some(m) = rec.as_object_mut() {
        if !m.contains_key("a") { return; }
        if let (Some(s), Some(now)) = (m.remove("sig"), sig) { m.insert("same".into(), json!(s.as_str() == Some(now))); }
        m.insert("real".into(), map_of(&arr_val(pp.get("layerGains"))));
        m.insert("realTemp".into(), map_of(&arr_val(pp.get("tempLayerGains"))));
        if let Some(f) = fin { m.insert("realFin".into(), map_of(f)); }
        let lk = pp.get("leaked").and_then(|x| x.as_array()).map(|a| a.iter().filter(|l| l.is_object() && l.get("counted") != Some(&json!(false))).fold(0.0, |s, l| s + l.get("lpr").and_then(|x| x.as_f64()).filter(|x| x.is_finite()).unwrap_or(1.0))).unwrap_or(0.0);
        m.insert("realLp".into(), teach::jn(crate::jsmath::fixed_num(lk, 3)));
    }
}

/// a leader round's battle on the chosen layout: the real prep end's layers, the battle's (permanent, temporary), the board as in add_real
pub fn add_boss(rec: &mut Value, fin: Option<&[f64; NB]>, lay: [f64; 2], sig: Option<&str>) {
    if let Some(m) = rec.as_object_mut() {
        if !m.contains_key("a") { return; }
        if let (Some(s), Some(now)) = (m.remove("sig"), sig) { m.insert("same".into(), json!(s.as_str() == Some(now))); }
        if let Some(f) = fin { m.insert("realFin".into(), map_of(f)); }
        m.insert("realSum".into(), json!(lay.map(|x| teach::jn(crate::jsmath::fixed_num(x, 1)))));
    }
}
/// ECON_STAKE with ECON_LAYOUT_CHECK=1: the board the skipped battle starts with is the chosen one ("same"), the layers it is given
/// ("used", against "pred") and the real prep end's ("realFin", against "fin")
pub fn add_stake(rec: &mut Value, used: Option<&Vec<(String, f64)>>, fin: Option<&[f64; NB]>, sig: &str) {
    if let Some(m) = rec.as_object_mut() {
        if !m.contains_key("a") { return; }
        if let Some(s) = m.remove("sig") { m.insert("same".into(), json!(s.as_str() == Some(sig))); }
        m.insert("used".into(), used.map(|u| map_of(&arr_of(u))).unwrap_or(Value::Null));
        if let Some(f) = fin { m.insert("realFin".into(), map_of(f)); }
    }
}

/// the whole decision at the end of a normal prep: the candidates, the net's choice (`decide`: the caller's decide_ex with these
/// candidates and features → the index), the chosen match in place of `g` → the round's record (None: not a round for it) and, when it
/// is not candidate 0, the chosen layout's predicted layers (ECON_STAKE: the skipped battle adds them)
pub fn run<'d>(g: &mut Game<'d>, c: &Cfg, decide: impl FnOnce(&mut Game<'d>, &[Cand], Vec<f32>) -> usize) -> Option<(Value, Option<Vec<(String, f64)>>)> {
    let b = candidates(g, c)?;
    if b.lcs.len() == 1 { return Some((record(&b, g.round, 0), None)); }
    let (cands, f) = cands_feats(&b);
    let a = decide(g, &cands, f).min(b.lcs.len() - 1);
    let mut rec = record(&b, g.round, a);
    if check_on() { rec["sig"] = json!(b.lcs[a].sig_end); }
    let mut perm = None;
    if a != 0 { let mut lcs = b.lcs; let l = lcs.swap_remove(a); *g = l.g; perm = Some(l.perm); }
    Some((rec, perm))
}

/// ECON_LAYOUT_PLACE=1 (module comment)
pub fn place_on() -> bool { static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *C.get_or_init(|| std::env::var("ECON_LAYOUT_PLACE").map(|v| v == "1").unwrap_or(false)) }
/// after `run`: with `changed` (a plan other than candidate 0 was chosen) the placement model's best layout under the plan's relations; a layout the game
/// refuses leaves the climbed one. With ECON_FACE_GEAR also the relations without layers that are worth something (crate::prepsim::gear), if they cost none.
/// → {"plan": changed, "placed": laid out by the placement model, "t": the layers the board is expected to bring, "gear": null or [such relations that stood,
/// that could be added, added]}; None: not a prep the layer plans look at, or an empty board
pub fn place(g: &mut Game, changed: bool) -> Option<Value> {
    let (wave, _) = round_wave(g)?;
    if !g.board.v.iter().any(|x| x.1.kind == Kind::Chess) { return None; }
    let (mut placed, mut geared) = (false, Value::Null);
    let mut ln = if changed || crate::prepsim::gear_on() { links(g, &wave) } else { vec![] };
    let (now, more) = crate::prepsim::gear(g, &ln);
    ln.extend(now.iter().cloned());
    if !more.is_empty() {
        let l0 = total(g, &wave);
        // (all of them, else one alone)
        let sets: Vec<Vec<crate::theory::Link>> = if more.len() > 1 { std::iter::once(more.clone()).chain(more.iter().map(|x| vec![x.clone()])).collect() } else { vec![more.clone()] };
        for s in sets {
            let mut gc = g.clone();
            let l: Vec<crate::theory::Link> = ln.iter().chain(&s).cloned().collect();
            let ok = teach::gen_rel_best(&mut g.clone(), &l).map(|p| teach::put_plan(&mut gc, &p)).unwrap_or(false);
            if ok && total(&gc, &wave).zip(l0).map(|(a, b)| a >= b - 1e-6).unwrap_or(false) { *g = gc; placed = true; geared = json!([now.len(), more.len(), s.len()]); break; }
        }
    }
    if geared.is_null() && now.len() + more.len() > 0 { geared = json!([now.len(), more.len(), 0]); }
    if changed && !placed { if let Some(p) = teach::gen_rel_best(&mut g.clone(), &ln) { placed = teach::put_plan(g, &p); } }
    let (a, b) = pos_by_bond(g);
    let t = theory_own(g, &wave)? + a.iter().chain(&b).sum::<f64>();
    Some(json!({ "plan": changed, "placed": placed, "t": teach::jn(crate::jsmath::fixed_num(t, 3)), "gear": geared }))
}
