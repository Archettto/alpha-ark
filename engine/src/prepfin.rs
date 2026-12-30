//! The end of a prep, after the seat's own economy decisions: what turns the lineup the economy net stopped at into the board that fights. The matches
//! (env.rs, coop.rs) and a front end that plays the real game (`finish`) go through the same steps, in this order:
//!   1. swaps        ECON_SWAP, crate::swapchoice: the net may put operators of the 整备区 in the place of fielded ones (normal rounds);
//!   2. built-in     bot::plan_layout, auto_links, place_links: a legal start for the layout tools;
//!   3. placement    the placement model lays operators and summons out (teach::gen_pick; a leader round's prep with the leader model);
//!   4. layer plans  ECON_LAYOUT_CHOICE, crate::laychoice: the net chooses among layouts that bring different bonds their layers;
//!   5. placement    ECON_LAYOUT_PLACE: a chosen plan is laid out by the placement model, which keeps the plan's relations;
//!   6. trial        ECON_LAYOUT_TRIAL, crate::trial, off unless asked for: the layout is tried out in battles, and changed when it loses LP or layers (normal rounds).
//!   7. search       ECON_LAYOUT_SEARCH, crate::search (normal rounds), ECON_BOSS_SEARCH, crate::coop::leader (leader rounds in co-op), off unless asked for: the best of many
//!                   layouts by their battles. Not in `finish`: a front end's has several threads and a limit of time (crate::prepsearch; prepjson::answer calls both).
//! Steps 1 and 4 are decisions of the economy net; a net without those inputs (every release up to econ-v0.3.2) leaves them out, and with their switches
//! unset nothing here differs from the engine before it.
use crate::econ::cands::{Act, Cand};
use crate::econ::gains::Gains;
use crate::econ::score::ScoreOut;
use crate::game::*;
use serde_json::Value;

/// step 1 at a normal round's prep: `score` = the lineup score of a board (the net's inputs hold it), `decide(game, score, candidates, their Toks.ly)` = the
/// net's choice → (its records, whether the lineup changed)
pub fn swaps<'d>(g: &mut Game<'d>, score: &dyn Fn(&Game<'d>) -> ScoreOut, decide: impl FnMut(&mut Game<'d>, &ScoreOut, &[Cand], Vec<f32>) -> usize) -> (Vec<Value>, bool) {
    match crate::swapchoice::cfg() { Some(c) if g.wave.is_some() => crate::swapchoice::run(g, c, score, decide), _ => (vec![], false) }
}

/// step 2: `chosen` (the fielded operators) onto the tiles of `plan`, the summons back to the 整备区 first
pub fn lay_out(g: &mut Game, gains: &Gains, chosen: &[Piece], plan: &[(u32, Key, Dir)]) {
    let tokens: Vec<u32> = g.board.v.iter().filter(|x| x.1.kind == Kind::Token).map(|x| x.1.uid).collect();
    for t in tokens { if let Some(i) = g.hand.iter().position(|x| x.is_none()) { let _ = g.move_to_hand(t, i); } }
    for _pass in 0..3 {
        let mut moved = false;
        for p in chosen {
            let (k, dir) = match plan.iter().find(|x| x.0 == p.uid) { Some(x) => (x.1, x.2), None => continue };
            let loc = match g.find(p.uid) { Some(l) => l, None => continue };
            let cur_dir = g.piece(p.uid).unwrap().dir.unwrap_or(Dir::Right);
            if loc == Loc::Board(k) && cur_dir == dir { continue; }
            if g.move_to_board(p.uid, k.0, k.1, dir).is_ok() && loc != Loc::Board(k) { moved = true; }
        }
        if !moved { break; }
    }
    for p in chosen { if let Some(l) = g.find(p.uid) { if !matches!(l, Loc::Board(_)) && g.deploy_count() < g.deploy_cap() { g.apply_cand(&Act::Field(p.uid)); } } }
    g.auto_links(gains);
    g.place_links(gains);
}

/// steps 4 to 6: the layer plan the net chooses → (the prep's record, the chosen plan's predicted layers for crate::stake); None: not a prep it looks at.
/// `place`: a chosen plan is laid out by the placement model (ECON_LAYOUT_PLACE) and tried out (ECON_LAYOUT_TRIAL); the record gets "pl", laychoice::place's
/// answer, and "tr", trial::run's
pub fn plans<'d>(g: &mut Game<'d>, place: bool, decide: impl FnOnce(&mut Game<'d>, &[Cand], Vec<f32>) -> usize) -> Option<(Value, Option<Vec<(String, f64)>>)> {
    let mut out = choose_plan(g, place, decide);
    if let (Some(o), Some(c), true) = (out.as_mut(), crate::trial::cfg(), place) { if let Some(t) = crate::trial::run(g, c) { o.0["tr"] = t; } }
    out
}
/// steps 4 and 5 of `plans`
fn choose_plan<'d>(g: &mut Game<'d>, place: bool, decide: impl FnOnce(&mut Game<'d>, &[Cand], Vec<f32>) -> usize) -> Option<(Value, Option<Vec<(String, f64)>>)> {
    let c = crate::laychoice::cfg().filter(|_| crate::laychoice::round_ok(g))?;
    let mut out = crate::laychoice::run(g, c, decide);
    if place && crate::laychoice::place_on() {
        let changed = out.as_ref().map(|x| x.0["a"].as_i64().unwrap_or(0) > 0).unwrap_or(false);
        let p = crate::laychoice::place(g, changed);
        if let (Some(o), Some(p)) = (out.as_mut(), p) { o.0["pl"] = p; }
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// the whole prep end in one call, for a front end

/// the switches a net with the layer-plan and swap inputs needs, beside those of econ-v0.3.x (README): what its inputs hold and which steps ask
/// it. They are read once, so set them before anything of the engine runs (`setup`)
pub const SWITCHES: [(&str, &str); 10] = [
    ("SH_POOL_FEAT", "1"),          // the shared pool's copies left, an input per operator
    ("ECON_LAYER_FULL", "1"),       // a bond's layers up to 999 in the inputs (300 before)
    ("ECON_SWAP", "8:8:3"),         // step 1: up to 8 lineups, 8 of the pairs climbed, 3 swaps a prep
    ("ECON_LAYOUT_CHOICE", "5:0"),  // step 4: up to 5 layouts, no trial battles
    ("ECON_LAYOUT_PLACE", "1"),     // step 5
    ("ECON_LAYOUT_BOSS", "1"),      // steps 4 and 5 at the leader rounds' preps too
    ("ECON_LAYER_SOLVE", "1"),      // the layer plans solved exactly (crate::exact)
    ("ECON_PREP_SIM", "1"),         // the prep's layers by places, asked of the traits themselves (crate::prepsim)
    ("ECON_FACE_GEAR", "1"),        // relations without layers that are worth something, where they cost none
    ("ECON_NO_LINK", "1"),          // whom an operator faces is no decision of its own: steps 4 and 5 see to it
];
/// the input switches of every net since econ-v0.3.0 (an older one: set them to 0 yourself)
pub const INPUTS: [(&str, &str); 3] = [("SH_MAP_FEAT", "1"), ("ECON_OFFER_FEAT", "1"), ("ECON_MERGE_FEAT", "1")];
/// the switches the net <net>.json describes needs, unless the environment has them already, and the files named here ("": the environment's): the placement
/// models of the leader rounds and of the normal rounds, the layer table. Call it before the net or a placement model is loaded, with no other thread running
pub fn setup(net: &str, leader: &str, normal: &str, table: &str) {
    let spec: Value = std::fs::read_to_string(format!("{net}.json")).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Value::Null);
    let new = ["lay", "swap"].iter().any(|k| crate::jsv::truthy(spec.get(*k)));
    for (k, v) in INPUTS.iter().chain(if new { &SWITCHES[..] } else { &[] }).copied().chain([("ECON_REAL_PICK", "all"), ("ECON_GEN_MODE", "b")]) {
        if std::env::var_os(k).is_none() { std::env::set_var(k, v); }
    }
    for (k, v) in [("ECON_GEN_RS", leader), ("ECON_GEN_RS_NORMAL", normal), ("ECON_STAKE_TAB", table)] { if !v.is_empty() { std::env::set_var(k, v); } }
}
/// what is missing for a net with these inputs: a switch that is not set, a file that is not named, a placement model of the wrong kind (empty: nothing)
pub fn missing(swap: bool, lay: bool) -> Vec<String> {
    let on = |k: &str| std::env::var(k).map(|v| !v.is_empty() && v != "0").unwrap_or(false);
    let mut out: Vec<String> = INPUTS.iter().filter(|(k, _)| (swap || lay) && !on(k)).map(|(k, v)| format!("{k}={v} is not set: every net since econ-v0.3.0 needs it")).collect();
    out.extend(SWITCHES.iter().filter(|(k, _)| match *k { "ECON_SWAP" => swap, _ => swap || lay } && !on(k)).map(|(k, v)| format!("{k}={v} is not set: the net needs it")));
    if swap || lay { if crate::theory::tab().is_none() { out.push("ECON_STAKE_TAB (the layer table) is not set".into()); } }
    if lay {
        // steps 4, 6 and 7 fight or prepare battles
        let p = crate::env::simdata_path();
        if !std::path::Path::new(&p).is_file() { out.push(format!("SH_SIMDATA (the battle data): {p}: no such file")); }
        if let Err(e) = crate::trial::env() { out.push(e); }
    }
    out.extend([crate::search::env().err(), crate::search::env_unite().err(), crate::coop::leader::env().err(), crate::prepsearch::threads().err()].into_iter().flatten());
    match crate::gen::rs() {
        None => out.push("ECON_GEN_RS (the placement model) is not set".into()),
        Some(m) => {
            let two = crate::gen::rs_normal();
            if lay && !m.has_ways() { out.push(format!("{}: a placement model from before the layer plans", m.path)); }
            if lay && two.is_none() { out.push("ECON_GEN_RS_NORMAL (the normal rounds' placement model) is not set: the leader model would lay them out".into()); }
        }
    }
    out
}

/// the tables of one data version and mode (env::Shared has them)
pub struct Tables<'a> { pub tabs: &'a crate::econ::tabs::Tabs, pub score: &'a crate::econ::score::Score, pub gains: &'a Gains }
/// the prep so far, as the net's inputs hold it: its counters, and the lineup score of the last decision (total, damage, survival, penalty; None: the
/// board's as it stands)
#[derive(Clone, Copy)]
pub struct Prep { pub st: crate::econ::encode::St, pub score: Option<(f64, f64, f64, f64)> }
#[derive(Clone, Copy)]
pub struct Opts {
    /// lay out summons too; false: the summons stay in the 整备区, for a front end that cannot move them
    pub summons: bool,
    /// what lies in the overflow queue goes to the 整备区, or is sold / destroyed when that is full, as the engine's own matches do at this point; false:
    /// it stays, for a front end that has seen to it or leaves it to the game
    pub overflow: bool,
    /// step 6: None: as ECON_LAYOUT_TRIAL says (unset: no trial); Some(true): a trial, with ECON_LAYOUT_TRIAL's numbers or 10:1:0.1; Some(false): none
    pub trial: Option<bool> }
impl Default for Opts { fn default() -> Opts { Opts { summons: true, overflow: false, trial: None } } }
/// what was done: the swaps taken (整备区 operator, fielded operator), and the records of the steps (swaps, placement model, layer plan) as the matches keep
/// them in games[].real (sw, picks, lc); `placed`: the board after step 3
pub struct Fin { pub swapped: Vec<(u32, u32)>, pub sw: Vec<Value>, pub pick: Value, pub lc: Value, pub placed: crate::teach::Plan }

/// the economy net as `finish` asks it: the decision's tokens (Toks.ly: the candidates' features) and candidates → a logit per candidate. `swap`, `lay`: it
/// has these inputs. The teammates of a co-op match are the caller's to set for this thread first (econ::team::set)
pub struct Net<'a> { pub swap: bool, pub lay: bool, pub logits: &'a mut dyn FnMut(&crate::econ::tokens::Toks, &[Cand]) -> Vec<f32> }
/// the engine's own forward of a loaded net
pub fn forward(net: &crate::econ::attn::AttnNet) -> impl FnMut(&crate::econ::tokens::Toks, &[Cand]) -> Vec<f32> + '_ {
    let mut w = crate::econ::attn::AttnWork::default();
    move |tk, cands| crate::econ::attn::forward_toks(net, &mut w, tk, cands).0
}

/// steps 1–6 on a seat in its prep, greedy: `g` ends with the board that should fight. Err: the game is as it was
pub fn finish<'d>(g: &mut Game<'d>, t: &Tables, gc: &crate::teach::GenCfg, p: &Prep, o: Opts, net: &mut Net) -> Result<Fin, String> {
    if g.wave.is_none() && g.boss_wave.is_none() { return Err("not a prep with a fight ahead".into()); }
    let keep = g.clone();
    let r = steps(g, t, gc, p, o, net);
    if r.is_err() { *g = keep; }
    r
}
fn steps<'d>(g: &mut Game<'d>, t: &Tables, gc: &crate::teach::GenCfg, p: &Prep, o: Opts, net: &mut Net) -> Result<Fin, String> {
    let four = |s: &ScoreOut| (s.total, s.dmg, s.surv, s.pen);
    let score = |g: &Game<'d>| g.score_lineup(t.tabs, t.score, crate::env::enemies_now(g));
    let mut last = p.score.unwrap_or_else(|| four(&score(g)));
    let mut ask = |g: &mut Game<'d>, last: (f64, f64, f64, f64), cands: &[Cand], ly: Vec<f32>| -> usize {
        let ctx = g.cctx(t.tabs);
        let tk = crate::econ::tokens::Toks { ly, ..g.tokens(t.tabs, &ctx, &p.st, "econ", Some(last), cands) };
        crate::econ::policy::sample(&(net.logits)(&tk, cands), &mut || 0.0, true).0
    };
    let (mut sw, mut swapped) = (vec![], vec![]);
    if net.swap {
        let (recs, changed) = swaps(g, &score, |g, sc, cands, ly| {
            let a = ask(g, four(sc), cands, ly);
            if let Act::Swap(i, o) = cands[a].act { swapped.push((i, o)); }
            a
        });
        sw = recs;
        if changed { last = four(&score(g)); }
    }
    let fielded = |g: &Game| { let mut v: Vec<u32> = g.board.v.iter().filter(|x| x.1.kind == Kind::Chess).map(|x| x.1.uid).collect(); v.sort_unstable(); v };
    let own = fielded(g);
    let chosen: Vec<Piece> = g.board.v.iter().filter(|x| x.1.kind == Kind::Chess).map(|x| x.1.clone()).collect();
    if !chosen.is_empty() { let plan = g.plan_layout(&chosen); lay_out(g, t.gains, &chosen, &plan); }
    if o.overflow { g.bot_fa_hunt = Some(g.round); g.bot_resolve_temp(); }
    if !o.summons {
        g.lift_summons();
        for x in g.hand.iter_mut().chain(g.temp.iter_mut()) { if x.as_ref().map(|p| p.kind == Kind::Token).unwrap_or(false) { *x = None; } }
    }
    let pick = crate::teach::gen_pick_or_search(g, gc)?.unwrap_or(Value::Null);
    if o.summons && crate::bot::summon_place_on() { g.place_summons(); }
    let placed = crate::layout::board_plan(g);
    let mut lc = Value::Null;
    let trial = match o.trial { None => crate::trial::cfg().copied(), Some(false) => None, Some(true) => Some(crate::trial::cfg().copied().unwrap_or_default()) };
    if o.trial == Some(true) && !net.lay { return Err("a trial needs a net with the layer-plan input".into()); }
    if net.lay { if let Some((x, _)) = choose_plan(g, true, |g, cands, ly| ask(g, last, cands, ly)) { lc = x; } }
    if let (Some(c), true) = (trial, lc.is_object()) {
        // on a copy: a battle that cannot be fought costs the trial, not the layout
        let mut t = g.clone();
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| crate::trial::run(&mut t, &c))) {
            Ok(None) => {}
            Ok(Some(r)) => { *g = t; lc["tr"] = r; }
            Err(e) => lc["tr"] = serde_json::json!({ "error": e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default() }),
        }
    }
    if fielded(g) != own { return Err("the layout lost an operator".into()); }
    Ok(Fin { swapped, sw, pick, lc, placed })
}
