//! ECON_SWAP=<max>:<climbs>:<times>, e.g. 8:8:3, unset: nothing here runs. At the end of a normal round's prep, after the
//! seat's own decisions and before anything places the board (the built-in layout, the placement model, crate::laychoice), the economy net
//! chooses one of up to <max> lineups: the one it has (candidate 0) or one operator of the 整备区 in the place of a fielded one — a decision of its
//! own (T_SWAP candidates), trained by PPO with the reward unchanged. After a swap the same is asked again, up to <times> swaps a prep; an operator
//! swapped in stays in, one swapped out stays out. The layout tools then work on the final lineup as before.
//!
//! Why: with every deploy place taken the net could field another operator only by benching one first, and saw no layers at either step.
//!
//! The candidates, by theory alone (crate::theory, ECON_STAKE_TAB's table; no battle):
//!   1. the present lineup's optimum, climbed from the board as it stands, summons lifted;
//!   2. every pair (整备区 operator, fielded operator) on that optimum's board in the leaver's tile: the bonds and the predicted layers as they are there
//!      — the coarse filter: <climbs> pairs go on, 5 in 8 by the layers in all, the others by a bond tier they raise (one pair per
//!      bond, the most layers first; without such pairs by the layers again);
//!   3. those are climbed to their own optimum.
//! With ECON_LAYER_SOLVE=1 every optimum is solved (crate::exact) and step 2 takes every pair at its own optimum, so the ones with the most layers
//! are the ones with the most layers for certain.
//! A pair that brings nothing (no bond more layers, no tier more, no better lineup score) is dropped. Two copies alike count once.
//!
//! ECON_STAKE: the same step at the end of the skipped normal rounds 1–13, before
//! crate::stake::optimise lays the board out. The climbs value the bonds as that one does (ECON_STAKE_BOND_W) and so do the coarse filter and
//! the order, so a candidate shows the layout the round will have; the layers in the features stay unweighted. There the skipped battle adds what was
//! predicted, so the layers the net sees with a swap are the ones it gets.
//!
//! Features per candidate: a row of Toks.ly like a layout's (crate::laychoice::LAYF floats), read by the net's own `swp` layer — per bond (BONDS order),
//! minus candidate 0's: predicted battle layers at the optimum, the prep end's and the next prep start's layers there, the tier, the layers already
//! stacked that become active (or, negative, inactive), the layers now of the bonds that change; then 14 scalars (feats()). Its pointers name the two
//! operators' tokens, which the net reads through `swa` / `swb`.
//!
//! Only a net with this input (attn.rs `swap`, training/econ/full/attn/model.py swap=True) decides; its weights start at zero and swp_b0 at 3.5, so the greedy choice is
//! candidate 0 and every match is the one without the switch. Unset: nothing here runs. The record: real.sw, one entry per decision.
use crate::econ::cands::{Act, Cand, BONDS, DYN_MAX, T_SWAP};
use crate::econ::score::ScoreOut;
use crate::game::*;
use crate::laychoice::{layers_now, pos_by_bond, LAYF, NB};
use crate::teach::{self, WaveJs};
use crate::theory::Tab;
use serde_json::{json, Value};

pub struct Cfg { pub max: usize, pub climbs: usize, pub times: usize }

pub fn parse(s: &str) -> Cfg {
    let v: Vec<usize> = s.split(':').map(|x| x.trim().parse().unwrap_or_else(|_| panic!("ECON_SWAP={}: expected <max candidates>:<climbs>:<swaps a prep>", s))).collect();
    if v.len() != 3 || v[0] < 2 || v[1] < 1 || v[2] < 1 { panic!("ECON_SWAP={}: expected <max candidates ≥ 2>:<climbs ≥ 1>:<swaps a prep ≥ 1>", s); }
    Cfg { max: v[0], climbs: v[1], times: v[2] }
}
/// ECON_SWAP, None unset; needs ECON_STAKE_TAB
pub fn cfg() -> Option<&'static Cfg> {
    static C: std::sync::OnceLock<Option<Cfg>> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        let c = std::env::var("ECON_SWAP").ok().filter(|s| !s.trim().is_empty()).map(|s| parse(&s))?;
        if crate::theory::tab().is_none() { panic!("ECON_SWAP needs ECON_STAKE_TAB (the theoretical optimum's table)"); }
        Some(c)
    }).as_ref()
}

/// one candidate lineup
pub struct Sw<'d> {
    /// the match with the swap made (candidate 0: as it is); its layout is the layout tools' business
    pub g: Game<'d>,
    /// the operator that comes in and the one that leaves (candidate 0: None)
    pub pair: Option<(u32, u32)>,
    /// at the lineup's optimum: the predicted permanent battle layers, the prep end's + the next prep start's
    pub pred: [f64; NB], pub pos: [f64; NB],
    pub tier: [i64; NB], pub layers: [f64; NB], pub score: ScoreOut,
}
impl Sw<'_> {
    fn sum(&self) -> f64 { self.pred.iter().sum::<f64>() + self.pos.iter().sum::<f64>() }
}
/// ECON_STAKE: the bond weights its optimum climbs with (ECON_STAKE_BOND_W); a real match counts every layer 1
fn weights(tab: &Tab) -> Option<&'static std::collections::HashMap<String, f64>> { if crate::stake::on() { crate::theory::bond_w(tab) } else { None } }
/// battle + prep layers with those weights: what the coarse filter and the order go by
fn worth(pred: &[f64; NB], pos: &[f64; NB], bw: Option<&std::collections::HashMap<String, f64>>) -> f64 {
    match bw { None => pred.iter().sum::<f64>() + pos.iter().sum::<f64>(), Some(w) => (0..NB).map(|i| (pred[i] + pos[i]) * w.get(BONDS[i]).copied().unwrap_or(1.0)).sum() }
}
/// a decision's candidates; `pairs` looked at, `climbed` of them, the milliseconds
pub struct Built<'d> { pub sws: Vec<Sw<'d>>, pub pairs: usize, pub climbed: usize, pub ms: f64 }

pub(crate) fn tiers(g: &Game) -> [i64; NB] {
    let mut o = [0; NB];
    for (i, s) in g.bonds.iter().enumerate() { if let (Some(s), Some(k)) = (s, BONDS.iter().position(|b| *b == g.d.bonds[i].id)) { o[k] = s.tier; } }
    o
}
fn dir_of(p: &Piece) -> Dir { p.dir.unwrap_or(Dir::Right) }

/// the match with `h` (整备区) in the place of `b` (fielded): the game's own move onto an occupied tile. Where the newcomer may not stand there (melee /
/// ranged) the leaver goes first to a tile both may take, free or another operator's
pub fn exchange<'d>(g0: &Game<'d>, h: u32, b: u32) -> Option<Game<'d>> {
    let (k, dir) = g0.board.v.iter().find(|x| x.1.uid == b).map(|x| (x.0, dir_of(&x.1)))?;
    let done = |g: &Game| g.board.v.iter().any(|x| x.1.uid == h) && g.hand.iter().flatten().any(|p| p.uid == b);
    let mut g = g0.clone();
    if g.move_to_board(h, k.0, k.1, dir).is_ok() { return Some(g).filter(done); }
    let tiles: Vec<Key> = g0.clone().deploy_map_now().iter().map(|x| x.0).collect();
    for t in tiles {
        if t == k || g0.board.get(t).map(|x| x.kind != Kind::Chess).unwrap_or(false) { continue; }
        let mut g = g0.clone();
        if g.move_to_board(b, t.0, t.1, dir).is_ok() && g.move_to_board(h, t.0, t.1, dir).is_ok() && done(&g) { return Some(g); }
    }
    None
}

/// the best layout the climb finds from the board as it stands (no summon on it) and its predicted battle layers; None: a board the climb leaves alone
fn optimum<'d>(g: &Game<'d>, wave: &WaveJs, tab: &Tab) -> Option<(Game<'d>, [f64; NB])> { crate::laychoice::climbed(g, wave, tab, weights(tab)) }

/// the candidates now, candidate 0 first; `ins` / `outs`: the operators swapped in / out in this prep.
/// None: nothing to look at (not a normal round, nobody in the 整备区 or on the field)
pub fn candidates<'d>(g: &Game<'d>, c: &Cfg, score: &dyn Fn(&Game<'d>) -> ScoreOut, ins: &[u32], outs: &[u32]) -> Option<Built<'d>> {
    let t0 = std::time::Instant::now();
    let tab = crate::theory::tab()?;
    if g.wave.is_none() { return None; }
    let alike = |p: &Piece, q: &Piece| p.id == q.id && p.items.iter().map(|i| i.id).eq(q.items.iter().map(|i| i.id));
    let mut hand: Vec<&Piece> = vec![];
    for p in g.hand.iter().flatten().filter(|p| p.kind == Kind::Chess && !outs.contains(&p.uid)) { if !hand.iter().any(|q| alike(p, q)) { hand.push(p); } }
    let mut board: Vec<&Piece> = vec![];
    for p in g.board.v.iter().map(|x| &x.1).filter(|p| p.kind == Kind::Chess && !ins.contains(&p.uid)) { if !board.iter().any(|q| alike(p, q)) { board.push(p); } }
    if hand.is_empty() || board.is_empty() { return None; }
    let bw = weights(tab);
    let wave = teach::normal_wave(g.d, &g.setup, g.round);
    let mut lift = g.clone();
    lift.lift_summons();
    let (gb, pred0) = optimum(&lift, &wave, tab)?;
    let pos = |g: &Game| -> [f64; NB] { let (mut a, b) = pos_by_bond(g); for i in 0..NB { a[i] += b[i]; } a };
    let z = Sw { g: g.clone(), pair: None, pred: pred0, pos: pos(&gb), tier: tiers(g), layers: layers_now(g), score: score(g) };
    // the coarse filter: every pair in place
    let mut rough: Vec<(f64, u32, u32, Game<'d>, [i64; NB])> = vec![];
    let mut pairs = 0;
    for h in &hand { for b in &board {
        if alike(h, b) { continue; }
        pairs += 1;
        let gs = match exchange(&gb, h.uid, b.uid) { Some(x) => x, None => continue };
        // ECON_LAYER_SOLVE: every pair by the layers of its own optimum; else by the layers in place
        let solved = if crate::exact::on() { crate::exact::value(tab, &crate::laychoice::state(&mut gs.clone(), &wave), bw).ok() } else { None };
        let v = match solved { Some(v) => v, None => match crate::laychoice::predicted(&gs, &wave, tab) { Some(p) => worth(&p, &pos(&gs), bw), None => continue } };
        let t = tiers(&gs);
        rough.push((v, h.uid, b.uid, gs, t));
    } }
    rough.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));   // stable: 整备区 order, then board order
    let mut take: Vec<usize> = (0..rough.len().min((c.climbs * 5).div_ceil(8))).collect();
    let mut raised: Vec<usize> = vec![];
    for (i, r) in rough.iter().enumerate() {
        if take.len() >= c.climbs { break; }
        if let Some(k) = (0..NB).find(|&k| r.4[k] > z.tier[k] && !raised.contains(&k)) { raised.push(k); if !take.contains(&i) { take.push(i); } }
    }
    for i in 0..rough.len() { if take.len() >= c.climbs { break; } if !take.contains(&i) { take.push(i); } }
    // the chosen ones at their optimum, the swap made on the real board
    let climbed = take.len();
    let mut sws: Vec<Sw<'d>> = vec![];
    for i in take {
        let (_, h, b, gs, _) = &rough[i];
        let (go, pred) = match optimum(gs, &wave, tab) { Some(x) => x, None => continue };
        let gr = match exchange(g, *h, *b) { Some(x) => x, None => continue };
        let s = Sw { pair: Some((*h, *b)), pred, pos: pos(&go), tier: tiers(&gr), layers: layers_now(&gr), score: score(&gr), g: gr };
        let more = (0..NB).any(|k| s.pred[k] + s.pos[k] > z.pred[k] + z.pos[k] + 0.01 || s.tier[k] > z.tier[k]) || s.score.total > z.score.total + 1e-9;
        if more { sws.push(s); }
    }
    sws.sort_by(|a, b| worth(&b.pred, &b.pos, bw).partial_cmp(&worth(&a.pred, &a.pos, bw)).unwrap_or(std::cmp::Ordering::Equal));
    sws.insert(0, z);
    sws.truncate(c.max);
    Some(Built { sws, pairs, climbed, ms: t0.elapsed().as_secs_f64() * 1000.0 })
}

/// the decision's candidates (T_SWAP, Act::Swap) and their features (LAYF per candidate, Toks.ly); `n`: swaps made in this prep
pub fn cands_feats(b: &Built, n: usize) -> (Vec<Cand>, Vec<f32>) {
    let z = &b.sws[0];
    let mut f: Vec<f32> = Vec::with_capacity(b.sws.len() * LAYF);
    let mut cands = vec![];
    for (k, s) in b.sws.iter().enumerate() {
        let on = |t: i64| if t > 0 { 1.0 } else { 0.0 };
        let dl: Vec<f64> = (0..NB).map(|i| s.pred[i] - z.pred[i]).collect();
        let dp: Vec<f64> = (0..NB).map(|i| s.pos[i] - z.pos[i]).collect();
        let dt: Vec<f64> = (0..NB).map(|i| (s.tier[i] - z.tier[i]) as f64).collect();
        let da: Vec<f64> = (0..NB).map(|i| s.layers[i] * on(s.tier[i]) - z.layers[i] * on(z.tier[i])).collect();
        let now: Vec<f64> = (0..NB).map(|i| if dl[i].abs() > 0.01 || dp[i].abs() > 0.01 || dt[i] != 0.0 { z.layers[i] } else { 0.0 }).collect();
        for v in [&dl, &dp, &dt, &da, &now] { f.extend(v.iter().map(|x| *x as f32)); }
        let info = |u: Option<u32>| -> (f64, f64, f64) { u.and_then(|u| s.g.piece(u)).map(|p| (if s.g.d.ch(p.id).is_golden { 1.0 } else { 0.0 }, p.items.len() as f64, s.g.d.chess_tier(p.id) as f64)).unwrap_or((0.0, 0.0, 0.0)) };
        let (i, o) = (info(s.pair.map(|x| x.0)), info(s.pair.map(|x| x.1)));
        let ex = [s.sum() - z.sum(), z.sum(), dt.iter().filter(|x| **x > 0.0).count() as f64, dt.iter().filter(|x| **x < 0.0).count() as f64,
            s.score.total - z.score.total, s.score.dmg - z.score.dmg, s.score.surv - z.score.surv, i.0, o.0, i.1, o.1, i.2 - o.2, n as f64, if k == 0 { 1.0 } else { 0.0 }];
        f.extend(ex.iter().map(|x| if x.is_finite() { *x as f32 } else { 0.0 }));
        cands.push(Cand { t: T_SWAP, a: 0, b: 0, i: 0, y: 0, dy: [0.0; DYN_MAX], act: match s.pair { Some((h, b)) => Act::Swap(h, b), None => Act::Stay } });
    }
    assert_eq!(f.len(), b.sws.len() * LAYF);
    (cands, f)
}

/// the decision's record: the round, swaps made before it, candidates, pairs looked at / climbed, ms; with a choice: the one taken, per candidate the two
/// operators (chess id, "+" for an elite one), the layers it adds in all and the lineup score, and the taken one's layers and tiers per bond [before, after, layers now]
pub fn record(b: &Built, round: i64, n: usize, a: usize) -> Value {
    let z = &b.sws[0];
    let r3 = |x: f64| teach::jn(crate::jsmath::fixed_num(x, 3));
    let mut o = json!({ "r": round, "k": n, "n": b.sws.len(), "pairs": b.pairs, "climbed": b.climbed, "ms": r3(b.ms) });
    if b.sws.len() < 2 { return o; }
    let name = |g: &Game, u: u32| g.piece(u).map(|p| { let c = g.d.ch(p.id); format!("{}{}", g.d.ch(c.base).id.trim_end_matches("_a"), if c.is_golden { "+" } else { "" }) }).unwrap_or_default();
    let m = o.as_object_mut().unwrap();
    m.insert("a".into(), json!(a));
    m.insert("opt".into(), r3(z.sum()));
    m.insert("in".into(), json!(b.sws.iter().map(|s| s.pair.map(|p| name(&s.g, p.0)).unwrap_or_default()).collect::<Vec<_>>()));
    m.insert("out".into(), json!(b.sws.iter().map(|s| s.pair.map(|p| name(&s.g, p.1)).unwrap_or_default()).collect::<Vec<_>>()));
    m.insert("dv".into(), json!(b.sws.iter().map(|s| r3(s.sum() - z.sum())).collect::<Vec<_>>()));
    m.insert("ds".into(), json!(b.sws.iter().map(|s| r3(s.score.total - z.score.total)).collect::<Vec<_>>()));
    // per candidate: bond tiers up, down
    m.insert("ud".into(), json!(b.sws.iter().map(|s| [(0..NB).filter(|&i| s.tier[i] > z.tier[i]).count(), (0..NB).filter(|&i| s.tier[i] < z.tier[i]).count()]).collect::<Vec<_>>()));
    if a > 0 {
        let s = &b.sws[a];
        m.insert("d".into(), Value::Object((0..NB).filter(|&i| (s.pred[i] + s.pos[i] - z.pred[i] - z.pos[i]).abs() > 0.01).map(|i| (BONDS[i].to_string(), r3(s.pred[i] + s.pos[i] - z.pred[i] - z.pos[i]))).collect()));
        m.insert("t".into(), Value::Object((0..NB).filter(|&i| s.tier[i] != z.tier[i]).map(|i| (BONDS[i].to_string(), json!([z.tier[i], s.tier[i], r3(z.layers[i])]))).collect()));
    }
    o
}

fn fielded(g: &Game) -> Vec<u32> { let mut v: Vec<u32> = g.board.v.iter().filter(|x| x.1.kind == Kind::Chess).map(|x| x.1.uid).collect(); v.sort(); v }
/// ECON_LAYOUT_CHECK=1: what is wrong with a swap ("" nothing): exactly the one operator in, the one out, nobody lost, the bonds those of a fresh count,
/// the leader / shared state (LP, funds) untouched
fn check(g: &Game, s: &Sw, h: u32, o: u32) -> String {
    let mut e = vec![];
    let mut want: Vec<u32> = fielded(g).into_iter().filter(|u| *u != o).collect(); want.push(h); want.sort();
    if fielded(&s.g) != want { e.push("lineup"); }
    let hand = |g: &Game| { let mut v: Vec<u32> = g.hand.iter().chain(g.temp.iter()).flatten().filter(|p| p.kind == Kind::Chess).map(|p| p.uid).collect(); v.sort(); v };
    let mut hw: Vec<u32> = hand(g).into_iter().filter(|u| *u != h).collect(); hw.push(o); hw.sort();
    if hand(&s.g) != hw { e.push("hand"); }
    let mut f = s.g.clone(); f.recompute();
    if tiers(&f) != tiers(&s.g) || layers_now(&f) != layers_now(&s.g) || tiers(&f) != s.tier { e.push("bonds"); }
    if s.g.lp != g.lp || s.g.funds != g.funds || s.g.deploy_count() != g.deploy_count() || s.g.deploy_count() > s.g.deploy_cap() { e.push("state"); }
    e.join(",")
}
/// ECON_LAYOUT_CHECK=1, at the end of the prep, into the round's last record: whether the lineup that fights is the chosen one ("same"), and, where no swap was
/// taken, the optimum climbed from the final layout ("opt2") beside the one the decision was made with ("opt", climbed from the board before the layout)
pub fn check_end(recs: &mut [Value], g: &Game) {
    if !crate::laychoice::check_on() { return; }
    let x = match recs.last_mut().filter(|x| x["r"] == json!(g.round)) { Some(x) => x, None => return };
    if let Some(u) = x.as_object_mut().and_then(|m| m.remove("uids")) { x["same"] = json!(u == json!(fielded(g))); }
    if x["a"] == json!(0) {
        let mut l = g.clone(); l.lift_summons();
        if let Some((go, p)) = crate::theory::tab().and_then(|t| optimum(&l, &teach::normal_wave(g.d, &g.setup, g.round), t)) { let (a, b) = pos_by_bond(&go); x["opt2"] = json!(p.iter().chain(&a).chain(&b).sum::<f64>()); }
    }
}

/// the whole step at the end of a normal prep: ask, swap, ask again (`decide`: the caller's decide_ex with the
/// lineup's score now, these candidates and features → the index).
/// → the records, and whether the lineup changed
pub fn run<'d>(g: &mut Game<'d>, c: &Cfg, score: &dyn Fn(&Game<'d>) -> ScoreOut, mut decide: impl FnMut(&mut Game<'d>, &ScoreOut, &[Cand], Vec<f32>) -> usize) -> (Vec<Value>, bool) {
    let (mut ins, mut outs, mut recs) = (vec![], vec![], vec![]);
    while ins.len() < c.times {
        let mut b = match candidates(g, c, score, &ins, &outs) { Some(b) => b, None => break };
        if b.sws.len() == 1 { recs.push(record(&b, g.round, ins.len(), 0)); break; }
        let (cands, f) = cands_feats(&b, ins.len());
        let a = decide(g, &b.sws[0].score, &cands, f).min(b.sws.len() - 1);
        recs.push(record(&b, g.round, ins.len(), a));
        let s = b.sws.swap_remove(a);
        match s.pair {
            Some((h, o)) => {
                if crate::laychoice::check_on() { let e = check(g, &s, h, o); recs.last_mut().unwrap()["chk"] = json!(e); }
                ins.push(h); outs.push(o); *g = s.g;
            }
            None => break,
        }
    }
    let changed = !ins.is_empty();
    if let (true, true, Some(x)) = (changed, crate::laychoice::check_on(), recs.last_mut()) { x["uids"] = json!(fielded(g)); }
    (recs, changed)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_switch() {
        let c = parse("8:8:3"); assert_eq!((c.max, c.climbs, c.times), (8, 8, 3));
        for s in ["8:8", "1:8:3", "8:0:3", "x:8:3"] { assert!(std::panic::catch_unwind(|| parse(s)).is_err(), "{}", s); }
    }
}
