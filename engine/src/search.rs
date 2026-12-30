//! ECON_LAYOUT_SEARCH=<changes>:<first>:<top>:<confirm>:<rounds> (e.g. 80:3:6:16:4), unset: nothing here runs. After the prep end of a normal round
//! (crate::prepfin) the layout that is about to fight is improved by battles on copies of the match, never on the round's own battle seeds.
//!
//! A round of the search: <changes> other layouts — the best one so far with one operator moved, turned, two swapped, a linked pair moved and turned as one body, or
//! a summon fielded, moved or taken back; in the first round up to a third of them are samples of the placement model — fight <first> battles each. The <top> best and
//! the best one so far then fight <confirm> battles more on new seeds, and only those decide: a layout is not kept for its luck in the first ones. The search ends
//! after <rounds>, or with a round that finds nothing better. The value of a battle is the trial's (crate::layout::worth: layers, leaks, LP).
//!
//! It never trades layers for LP: with a layer table (ECON_STAKE_TAB) a layout has to be expected to bring at least the layers of the one the search began with, so a
//! chosen layer plan (crate::laychoice) stays, and in the deciding battles it may not bring fewer (KEEP).
//!
//! ECON_LAYOUT_UNITE=<layouts>:<first>:<top>:<confirm>:<rounds> (e.g. 32:3:5:12:3; co-op, a front end's prep only: crate::prepsearch): when the layout found loses no
//! LP and is expected to bring at least NEAR of the most layers this board can bring, the layouts that serve the seat as well are compared by the round's 联防: every
//! living teammate lets all elites through, and the seat goes on against them alone (crate::coop::elites). The seat's own battle comes first: a layout that loses LP or
//! layers there is out.
//!
//! In a match the search runs on the match's thread without a time limit, so a match comes out the same again. crate::prepsearch runs it for a front end, on several
//! threads and with a time limit.
use crate::coop::elites::Elites;
use crate::game::*;
use crate::layout::*;
use crate::teach::{self, Plan};
use serde_json::{json, Value};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cfg { pub changes: usize, pub first: usize, pub top: usize, pub confirm: usize, pub rounds: usize }
impl Default for Cfg { fn default() -> Cfg { Cfg { changes: 80, first: 3, top: 6, confirm: 16, rounds: 4 } } }
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Unite { pub layouts: usize, pub first: usize, pub top: usize, pub confirm: usize, pub rounds: usize }
impl Default for Unite { fn default() -> Unite { Unite { layouts: 32, first: 3, top: 5, confirm: 12, rounds: 3 } } }
/// ECON_LAYOUT_SEARCH as the environment has it: Ok(None): unset or empty; Err: not a setting
pub fn env() -> Result<Option<Cfg>, String> {
    Ok(numbers("ECON_LAYOUT_SEARCH", "<changes 1–400>:<first 1–64>:<top 1–64>:<confirm 1–256>:<rounds 1–16>, e.g. 80:3:6:16:4", [400, 64, 64, 256, 16])?
        .map(|[changes, first, top, confirm, rounds]| Cfg { changes, first, top, confirm, rounds }))
}
pub fn env_unite() -> Result<Option<Unite>, String> {
    Ok(numbers("ECON_LAYOUT_UNITE", "<layouts 1–400>:<first 1–64>:<top 1–64>:<confirm 1–256>:<rounds 1–16>, e.g. 32:3:5:12:3", [400, 64, 64, 256, 16])?
        .map(|[layouts, first, top, confirm, rounds]| Unite { layouts, first, top, confirm, rounds }))
}
/// the settings of this process, read once
pub fn cfg() -> Option<&'static Cfg> { static C: std::sync::OnceLock<Option<Cfg>> = std::sync::OnceLock::new(); C.get_or_init(|| env().unwrap_or_else(|e| panic!("{e}"))).as_ref() }

/// a layout keeps its layers with a loss of up to this share (or half a layer) in the deciding battles
pub const KEEP: f64 = 0.02;
/// the share of the most layers a layout has to be expected to bring before the teammates' 联防 is looked at
const NEAR: f64 = 0.9;
/// how many enemies fewer have to get through the 联防 for a change
const GAIN: f64 = 0.25;
pub fn keeps(x: f64, y: f64) -> bool { x >= least(y) }
fn least(y: f64) -> f64 { y - (KEEP * y).max(0.5) }

/// who fights a front end's battles (crate::prepsearch): the battles of several layouts on the seeds, each going on with the teammates' elites when the last argument
/// is true → per layout and seed [value, LP lost, layers, enemies through the 联防 (0 without one)]; None: that battle was not fought
pub type Fights<'a> = &'a dyn Fn(&[Plan], &[u32], bool) -> Vec<Vec<Option<[f64; 4]>>>;
/// `ms`: how long the search may take, about; `unite`: ECON_LAYOUT_UNITE, its 联防, and when it has to be over (ms from the search's start)
pub struct Crew<'a> { pub fights: Fights<'a>, pub threads: usize, pub ms: Option<u64>, pub unite: Option<(Unite, &'a Elites, u64)> }

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 { self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15); let mut z = self.0; z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9); z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB); ((z ^ (z >> 31)) >> 11) as f64 / 9007199254740992.0 }
    fn below(&mut self, n: usize) -> usize { ((self.next() * n as f64) as usize).min(n.saturating_sub(1)) }
}

/// the rows of a layout in the order of `uids` (the board's), then the ones it adds (summons from the 整备区)
fn order(uids: &[u32], pl: &Plan) -> Plan {
    let mut v: Plan = uids.iter().filter_map(|u| pl.iter().find(|x| x.0 == *u).copied()).collect();
    v.extend(pl.iter().filter(|x| !uids.contains(&x.0)).copied());
    v
}
/// which rows of a layout are operators, and the rows of each row's summons
fn parts(g: &Game, p: &Plan) -> (Vec<usize>, Vec<Vec<usize>>) {
    let k: Vec<(Kind, Option<u32>)> = p.iter().map(|x| g.piece(x.0).map(|q| (q.kind, if q.kind == Kind::Token { q.owner_uid } else { None })).unwrap_or((Kind::Item, None))).collect();
    ((0..p.len()).filter(|&i| k[i].0 == Kind::Chess).collect(), (0..p.len()).map(|i| (0..p.len()).filter(|&j| k[j].1 == Some(p[i].0)).collect()).collect())
}
/// the summons a seat could have on the board, its summoner being there: (the uid a row names it by, copies)
fn summons(g: &Game) -> Vec<(u32, usize)> {
    let on = |o: Option<u32>| o.map(|o| g.board.v.iter().any(|x| x.1.uid == o && x.1.kind == Kind::Chess)).unwrap_or(false);
    let ok = |p: &Piece| p.kind == Kind::Token && on(p.owner_uid) && !teach::summon_no_sim(g.d, p.id);
    g.board.v.iter().filter(|x| ok(&x.1)).map(|x| (x.1.uid, 1)).chain(g.hand.iter().chain(g.temp.iter()).flatten().filter(|p| ok(p)).map(|p| (p.uid, p.count.unwrap_or(1).max(1) as usize))).collect()
}
/// a random change of a layout's summons: one goes back to the 整备区, to another place or another way, or a copy is fielded
fn change_summon(g: &Game, p: &Plan, sm: &[(u32, usize)], tiles: &[Key], rng: &mut Rng) -> Option<Plan> {
    let mut q = p.clone();
    let on: Vec<usize> = (0..q.len()).filter(|&i| sm.iter().any(|s| s.0 == q[i].0)).collect();
    let off: Vec<u32> = sm.iter().flat_map(|s| std::iter::repeat_n(s.0, s.1.saturating_sub(q.iter().filter(|x| x.0 == s.0).count()))).collect();
    let k = rng.below(on.len() + off.len());
    let (to, d) = (tiles[rng.below(tiles.len())], DIRS[rng.below(4)]);
    let free = !q.iter().any(|x| x.1 == to);
    if k >= on.len() { if !free { return None; } q.push((off[k - on.len()], to, d)); }
    else {
        let (i, u) = (on[k], rng.next());
        if u < 0.25 { q.remove(i); } else if u < 0.45 { if q[i].2 == d { return None; } q[i].2 = d; } else { if !free { return None; } q[i].1 = to; q[i].2 = d; }
    }
    Some(teach::canon_plan(g, &q))
}
/// a random change of `p` (None: the draw made none); whether the game allows it is Lay::new's to say. `chess`, `own`: parts of `p`
fn change(p: &Plan, chess: &[usize], own: &[Vec<usize>], tiles: &[Key], rng: &mut Rng) -> Option<(Plan, &'static str)> {
    let mut q = p.clone();
    let i = chess[rng.below(chess.len())];
    let at = |q: &Plan, k: Key| q.iter().position(|x| x.1 == k);
    let u = rng.next();
    if u < 0.15 { q[i].2 = DIRS[(dix(q[i].2) + 1 + rng.below(3)) % 4]; return Some((q, "turn")); }
    if u < 0.35 {
        let j = chess[rng.below(chess.len())];
        if i == j { return None; }
        let (a, b) = (q[i].1, q[j].1); q[i].1 = b; q[j].1 = a;
        if rng.next() < 0.5 { let (a, b) = (q[i].2, q[j].2); q[i].2 = b; q[j].2 = a; }
        return Some((q, "swap"));
    }
    let to = tiles[rng.below(tiles.len())];
    if u < 0.65 {
        if at(&q, to).is_some() { return None; }
        q[i].1 = to; if rng.next() < 0.5 { q[i].2 = DIRS[rng.below(4)]; }
        return Some((q, "move"));
    }
    // a linked pair as one body: an operator and the one it faces (or the one behind it)
    let (f, k) = (q[i].2.vec(), q[i].1);
    let side: Vec<usize> = [1, -1].iter().filter_map(|n| at(&q, (k.0 + f.0 * n, k.1 + f.1 * n))).filter(|j| chess.contains(j)).collect();
    if side.is_empty() { return None; }
    let j = side[rng.below(side.len())];
    let rot = if rng.next() < 0.5 { 0 } else { rng.below(4) };
    pair_to(p, i, j, to, rot, own, tiles).map(|q| (q, "pair"))
}
/// the pair (i, j) and their summons with i on `to`, turned `rot` quarters as one body
fn pair_to(p: &Plan, i: usize, j: usize, to: Key, rot: usize, own: &[Vec<usize>], tiles: &[Key]) -> Option<Plan> {
    let mut q = p.clone();
    let k = q[i].1;
    let mut body = vec![i, j]; body.extend(&own[i]); body.extend(&own[j]);
    let old: Vec<Key> = body.iter().map(|&b| q[b].1).collect();
    let new: Vec<Key> = old.iter().map(|o| { let v = turn((o.0 - k.0, o.1 - k.1), rot); (to.0 + v.0, to.1 + v.1) }).collect();
    if new.iter().any(|t| !tiles.contains(t)) || new == old { return None; }
    // whoever stands there takes the tiles the pair leaves
    let mut free: Vec<Key> = old.iter().filter(|o| !new.contains(o)).copied().collect();
    for t in &new { if let Some(o) = q.iter().position(|x| x.1 == *t) { if !body.contains(&o) { q[o].1 = free.pop()?; } } }
    for (b, t) in body.iter().zip(&new) { q[*b].1 = *t; q[*b].2 = DIRS[(dix(q[*b].2) + rot) % 4]; }
    Some(q)
}

/// one thread's part of a Crew's battles: `g`: the seat as it stands, `next` hands out (layout number, layout, seed number, seed)
pub fn fight_some(g: &Game, el: Option<&Elites>, next: &mut dyn FnMut() -> Option<(usize, Plan, usize, u32)>, out: &mut dyn FnMut(usize, usize, [f64; 4])) {
    let (o, wave, sim) = (worth(), teach::normal_wave(g.d, &g.setup, g.round), crate::env::sim_ctx());
    let mut at: Option<(usize, Option<Lay>)> = None;
    while let Some((i, p, j, s)) = next() {
        if at.as_ref().map(|a| a.0) != Some(i) { at = Some((i, Lay::new(g, p, "crew"))); }
        let Some((_, Some(l))) = &at else { continue };
        let f = l.battle(&o, &wave, &sim, g.lp, s);
        let r = [f.v, f.lp, f.layers];
        let through = match el { None => 0.0, Some(e) => match e.fight(f.g, f.pp, s, &sim) { Some(x) => x, None => continue } };
        out(i, j, [r[0], r[1], r[2], through]);
    }
}

/// the search on the board of a normal round's prep, `g` ends with the best layout found → its record {"r": round, "tried": layouts, "fights": battles, "rounds",
/// "moved": pieces that stand otherwise, "from": what the changes taken were, "gain": the value won in the deciding battles, "lp", "layers": [the layout it began
/// with, the one it ended with] there, "plan": the expected layers of both, "unite"? (below), "ms"}; None: not a normal round, or an empty board
pub fn run(g: &mut Game, c: &Cfg, crew: Option<&Crew>) -> Option<Value> {
    let t0 = std::time::Instant::now();
    let ms = || t0.elapsed().as_millis() as u64;
    if g.wave.is_none() || !g.board.v.iter().any(|x| x.1.kind == Kind::Chess) { return None; }
    let (o, wave, sim) = (worth(), teach::normal_wave(g.d, &g.setup, g.round), crate::env::sim_ctx());
    let (lp, round) = (g.lp, g.round);
    let mut tiles: Vec<Key> = g.deploy_map_now().iter().map(|x| x.0).collect(); tiles.sort();
    let uids: Vec<u32> = g.board.v.iter().map(|x| x.1.uid).collect();
    let mut base = g.clone();
    let start = board_plan(&base);
    let sm = summons(&base);
    let mut best = Lay::new(&base, start.clone(), "own")?;
    let mut rng = Rng(crate::rng::derive_seed(g.seed, &format!("ls:{}", round)) as u64);
    // (the first ones are those of ECON_LAYOUT_CHOICE's trials and ECON_LAYOUT_TRIAL)
    let all = 32 + c.rounds * (c.first + c.confirm);
    let seeds = crate::laychoice::trial_seeds(g, all);
    let mut next = 32usize;
    let (mut fights, mut tried, mut done) = (0usize, 0usize, 0usize);
    let (mut gain, mut from, mut lp01, mut la01) = (0.0, vec![], (0.0, 0.0), (0.0, 0.0));
    let floor = planned(&base, &start, &wave);
    let holds = |b: &Game, p: &Plan| floor.map(|f| planned(b, p, &wave).map(|x| x >= f - 1e-6).unwrap_or(false)).unwrap_or(true);
    let mut pool: Vec<(Plan, f64)> = vec![];   // for ECON_LAYOUT_UNITE: the layouts that lost no LP in their first battles
    let fight = |ls: &mut [Lay], s: &[u32]| {
        let r = crew.map(|f| (f.fights)(&ls.iter().map(|l| l.plan.clone()).collect::<Vec<_>>(), s, false)).unwrap_or_default();
        for (i, l) in ls.iter_mut().enumerate() {
            match r.get(i).and_then(|x| x.iter().copied().collect::<Option<Vec<[f64; 4]>>>()).filter(|x| x.len() == s.len()) {
                Some(x) => for y in x { l.v.push(y[0]); l.lp.push(y[1]); l.layers.push(y[2]); },
                None => l.fight(&o, &wave, &sim, lp, s),
            }
        }
    };
    let limit = crew.and_then(|x| x.ms);
    for rd in 0..c.rounds {
        if limit.map(|m| rd > 0 && ms() * (rd as u64 + 1) / rd as u64 > m).unwrap_or(false) { break; }
        done += 1;
        let mut seen = vec![sig(&best.plan)];
        let mut cs: Vec<Lay> = vec![];
        if rd == 0 {
            for pl in teach::gen_samples(&mut base.clone(), (c.changes / 3).max(1)) {
                if seen.contains(&sig(&pl)) { continue; }
                let pl = order(&uids, &pl);
                if !holds(&base, &pl) { continue; }
                if let Some(l) = Lay::new(&base, pl, "sample") { seen.push(sig(&l.plan)); cs.push(l); }
            }
        }
        let mut draws = 0;
        // (of the best layout so far: it may have more or fewer summons than the board)
        let (chess, own) = parts(&base, &best.plan);
        while cs.len() < c.changes && draws < 30 * c.changes {
            draws += 1;
            let (q, src) = if !sm.is_empty() && rng.next() < 0.2 { match change_summon(&base, &best.plan, &sm, &tiles, &mut rng) { Some(q) => (q, "summon"), None => continue } }
                else { match change(&best.plan, &chess, &own, &tiles, &mut rng) { Some((q, s)) => (if sm.is_empty() { q } else { follow(&mut base, &best.plan, q) }, s), None => continue } };
            let s = sig(&q);
            if seen.contains(&s) { continue; }
            seen.push(s);
            if !holds(&base, &q) { continue; }
            if let Some(l) = Lay::new(&base, q, src) { cs.push(l); }
        }
        let (a, b) = (&seeds[next..next + c.first], &seeds[next + c.first..next + c.first + c.confirm]);
        next += c.first + c.confirm;
        match limit {
            // (a slow computer: the first round takes as many layouts as half of the time allows, the deciding battles as many as the rest does)
            Some(m) => {
                let part = 4 * crew.map(|x| x.threads).unwrap_or(1).max(1);
                let mut n = 0;
                while n < cs.len() && (n == 0 || ms() < m / 2 || rd > 0) { let e = (n + part).min(cs.len()); fight(&mut cs[n..e], a); fights += (e - n) * a.len(); n = e; }
                cs.truncate(n);
            }
            None => { fight(&mut cs, a); fights += cs.len() * a.len(); }
        }
        tried += cs.len();
        cs.sort_by(|x, y| mean(&y.v).partial_cmp(&mean(&x.v)).unwrap_or(std::cmp::Ordering::Equal));
        if crew.map(|x| x.unite.is_some()).unwrap_or(false) { pool.extend(cs.iter().filter(|l| mean(&l.lp) == 0.0).map(|l| (l.plan.clone(), mean(&l.layers)))); }
        cs.truncate(c.top);
        if let Some(m) = limit.filter(|_| fights > 0) {
            let can = m.saturating_sub(ms()) as f64 * fights as f64 / ms().max(1) as f64;   // battles, at the pace so far
            cs.truncate(((can / b.len() as f64) as usize).saturating_sub(1));
            if cs.is_empty() { break; }
        }
        best.clear();
        for l in cs.iter_mut() { l.clear(); }
        cs.push(best); fight(&mut cs, b); best = cs.pop().unwrap();
        fights += (cs.len() + 1) * b.len();
        if rd == 0 { lp01.0 = mean(&best.lp); la01.0 = mean(&best.layers); }
        let mut pick: Option<Lay> = None;
        // (against the layout so far on the same battles, and against the first one's)
        let floor_l = if floor.is_some() { least(mean(&best.layers)).max(least(la01.0)) } else { f64::NEG_INFINITY };
        for l in cs { if mean(&l.layers) >= floor_l && mean(&l.v) > pick.as_ref().map(|p| mean(&p.v)).unwrap_or(mean(&best.v)) + 1e-9 { pick = Some(l); } }
        lp01.1 = mean(&best.lp); la01.1 = mean(&best.layers);
        match pick { Some(l) => { gain += mean(&l.v) - mean(&best.v); from.push(l.src); lp01.1 = mean(&l.lp); la01.1 = mean(&l.layers); best = l; } None => break }
    }
    // ---- ECON_LAYOUT_UNITE: of the layouts that serve the seat's own battle as well, the one that helps the teammates most
    let mut un = Value::Null;
    if let Some((crew, (uc, el, most))) = crew.and_then(|x| x.unite.as_ref().map(|u| (x, u))) {
        let t1 = std::time::Instant::now();
        let (lp0, la0) = (mean(&best.lp), mean(&best.layers));
        let own = planned(&base, &best.plan, &wave).unwrap_or(0.0);
        let opt = crate::laychoice::most(&base, &wave).map(|x| x.max(own)).unwrap_or(own);
        let mut rec = json!({ "mates": el.mates(), "sent": el.sent(), "plan": [r3(own), r3(opt)] });
        if best.v.is_empty() { rec["why"] = json!("time"); } else if lp0 > 0.0 { rec["why"] = json!("lp"); } else if own < NEAR * opt - 1e-9 { rec["why"] = json!("layers"); } else {
            // about how long one battle with its 联防 takes: twice one of the search's
            let mut one = 2.0 * ms() as f64 / fights.max(1) as f64;
            let useeds = crate::laychoice::trial_seeds(g, all + uc.rounds * (uc.first + uc.confirm));
            let mut nx = all;
            let (mut n, mut done, mut through, mut fu, mut src) = (0usize, 0usize, None::<(f64, f64)>, 0usize, vec![]);
            let before = best.plan.clone();
            for rd in 0..uc.rounds {
                let mut seen = vec![sig(&best.plan)];
                let mut ps: Vec<(Plan, &'static str)> = vec![];
                if rd == 0 { for (p, la) in pool.drain(..) { if ps.len() < uc.layouts / 2 && keeps(la, la0) && !seen.contains(&sig(&p)) { seen.push(sig(&p)); ps.push((p, "found")); } } }
                let (chess, own) = parts(&base, &best.plan);
                let p0 = planned(&base, &best.plan, &wave).unwrap_or(0.0);
                let mut draws = 0;
                while ps.len() < uc.layouts && draws < 20 * uc.layouts {
                    draws += 1;
                    let Some((q, s)) = change(&best.plan, &chess, &own, &tiles, &mut rng) else { continue };
                    let q = if sm.is_empty() { q } else { follow(&mut base, &best.plan, q) };
                    if seen.contains(&sig(&q)) || !planned(&base, &q, &wave).map(|x| keeps(x, p0)).unwrap_or(false) { continue; }
                    seen.push(sig(&q)); ps.push((q, s));
                }
                if ps.is_empty() || ms() as f64 + one * (ps.len() * uc.first + (uc.top + 1) * uc.confirm) as f64 > *most as f64 { if done == 0 { rec["why"] = json!(if ps.is_empty() { "none" } else { "time" }); } break; }
                done += 1; n += ps.len();
                let (a, b) = (&useeds[nx..nx + uc.first], &useeds[nx + uc.first..nx + uc.first + uc.confirm]);
                nx += uc.first + uc.confirm;
                // [layers, enemies through] of a layout that loses no LP in any of them
                let clean = |r: &Vec<Option<[f64; 4]>>| -> Option<[f64; 2]> {
                    let v: Vec<[f64; 4]> = r.iter().copied().collect::<Option<_>>()?;
                    if v.iter().any(|x| x[1] > 0.0) { return None; }
                    Some([mean(&v.iter().map(|x| x[2]).collect::<Vec<_>>()), mean(&v.iter().map(|x| x[3]).collect::<Vec<_>>())])
                };
                let r1 = (crew.fights)(&ps.iter().map(|x| x.0.clone()).collect::<Vec<_>>(), a, true);
                fu += ps.len() * a.len();
                let mut ix: Vec<(usize, f64)> = r1.iter().enumerate().filter_map(|(i, r)| clean(r).filter(|x| keeps(x[0], la0)).map(|x| (i, x[1]))).collect();
                ix.sort_by(|x, y| x.1.partial_cmp(&y.1).unwrap_or(std::cmp::Ordering::Equal).then(x.0.cmp(&y.0)));
                ix.truncate(uc.top);
                let mut pl: Vec<Plan> = vec![best.plan.clone()]; pl.extend(ix.iter().map(|x| ps[x.0].0.clone()));
                let r2 = (crew.fights)(&pl, b, true);
                fu += pl.len() * b.len();
                one = t1.elapsed().as_millis() as f64 / fu as f64;
                let Some(me) = r2.first().and_then(clean) else { if through.is_none() { rec["why"] = json!("lp"); } break };
                if through.is_none() { through = Some((me[1], me[1])); }
                let mut pick: Option<(usize, f64)> = None;
                for (k, r) in r2.iter().enumerate().skip(1) { if let Some(x) = clean(r) { if keeps(x[0], me[0]) && keeps(x[0], la0) && x[1] <= me[1] - GAIN && pick.map(|p| x[1] < p.1).unwrap_or(true) { pick = Some((k, x[1])); } } }
                let Some((k, x)) = pick else { break };
                let i = ix[k - 1].0;
                let Some(l) = Lay::new(&base, ps[i].0.clone(), "unite") else { break };
                best = l; through = through.map(|t| (t.0, x)); src.push(ps[i].1);
                if x <= 0.0 { break; }
            }
            rec["tried"] = json!(n); rec["rounds"] = json!(done); rec["fights"] = json!(fu); rec["from"] = json!(src); rec["moved"] = json!(moved(&best.plan, &before));
            if let Some((a, b)) = through { rec["through"] = json!([r3(a), r3(b)]); }
        }
        rec["ms"] = json!(t1.elapsed().as_millis() as u64);
        un = rec;
    }
    let n = moved(&best.plan, &start);
    if n > 0 && !teach::put_plan(g, &best.plan) { from.push("failed"); }
    let plan = floor.map(|f| json!([r3(f), r3(planned(&base, &best.plan, &wave).unwrap_or(0.0))])).unwrap_or(Value::Null);
    let mut rec = json!({ "r": round, "tried": tried, "fights": fights, "rounds": done, "moved": n, "from": from, "gain": r3(gain), "lp": [r3(lp01.0), r3(lp01.1)], "layers": [r3(la01.0), r3(la01.1)], "plan": plan, "ms": ms() });
    if !un.is_null() { rec["unite"] = un; }
    Some(rec)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_layout_may_lose_a_little() {
        assert!(keeps(98.0, 100.0) && !keeps(97.9, 100.0));
        assert!(keeps(9.5, 10.0) && !keeps(9.4, 10.0));   // (half a layer)
    }
    #[test]
    fn a_pair_turns_as_one_body() {
        // the second stands in front of the first; the pair goes to (10, 5) and turns a quarter: in front of the first is now to the right of it, and whoever stood there
        // has a tile the pair left
        let p: Plan = vec![(1, (9, 3), Dir::Up), (2, (10, 3), Dir::Left), (3, (10, 6), Dir::Down)];
        let tiles: Vec<Key> = (9..=12).flat_map(|r| (2..=10).map(move |c| (r, c))).collect();
        let q = pair_to(&p, 0, 1, (10, 5), 1, &[vec![], vec![], vec![]], &tiles).unwrap();
        assert_eq!((q[0], q[1]), ((1, (10, 5), Dir::Right), (2, (10, 6), Dir::Up)));
        assert!([(9, 3), (10, 3)].contains(&q[2].1) && q[2].2 == Dir::Down);
        assert!(pair_to(&p, 0, 1, (12, 5), 0, &[vec![], vec![], vec![]], &tiles).is_none(), "the second would leave the field");
    }
}
