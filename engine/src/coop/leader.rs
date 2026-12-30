//! ECON_BOSS_SEARCH=<layouts>:<first>:<top>:<confirm> (e.g. 32:3:6:12), unset: nothing here runs. A leader round of 联合模拟 is fought in advance, both pair fields with all
//! four seats as they stand, to choose a seat's layout: its own and up to <layouts> samples of the placement model fight <first> battles each, the <top> best and its own
//! <confirm> more; the same battle seeds for every layout, never the match's own.
//!
//! In a match (`search`) the seats on their band's current net without random actions do it one after another, once every seat has laid its board out, and it is the
//! team's fight that counts. Hidden Core: the kill (1) and its speed (up to 0.5), without a kill the share of the leader's HP taken (× 0.4); when a seat's own layout
//! kills in every first battle, nothing else is tried. Final Assault: the kill (4) or that share, and the layers / 100: the Hidden Core still needs them.
//!
//! A front end (crate::prepsearch) knows its teammates only as far as the screen shows them, so there the seat's own damage counts (`Ahead`).
//!
//! The leader rounds of 孤星模拟 are not searched.
use super::*;
use crate::teach::Plan;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cfg { pub layouts: usize, pub first: usize, pub top: usize, pub confirm: usize }
impl Default for Cfg { fn default() -> Cfg { Cfg { layouts: 32, first: 3, top: 6, confirm: 12 } } }
/// ECON_BOSS_SEARCH as the environment has it: Ok(None): unset or empty; Err: not a setting
pub fn env() -> Result<Option<Cfg>, String> {
    Ok(crate::layout::numbers("ECON_BOSS_SEARCH", "<layouts 1–64>:<first 1–64>:<top 1–64>:<confirm 1–64>, e.g. 32:3:6:12", [64; 4])?.map(|[layouts, first, top, confirm]| Cfg { layouts, first, top, confirm }))
}
/// the setting of this process, read once
pub fn cfg() -> Option<&'static Cfg> { static C: std::sync::OnceLock<Option<Cfg>> = std::sync::OnceLock::new(); C.get_or_init(|| env().unwrap_or_else(|e| panic!("{e}"))).as_ref() }

/// a seat's prep end, as the match does it
fn prep_end(g: &mut Game) {
    let r = g.round;
    let _ = g.set_ready(true);
    g.resolve_stash();
    g.dispatch(Hook::PrepEnd, &mut Ev { round: Some(r), ..Default::default() });
    g.ps_end_prep();
}

/// the four seats as the leader fields start
struct Table<'d> { seats: Vec<Game<'d>>, holder: usize, pairs: Vec<Vec<usize>>, hidden: bool, team_lp: f64, lp: [f64; SEATS] }
/// a fight of it: the share of the leader's HP the team took, whether it was all of it, the seconds of the countdown it lasted; the seat's own share, and the permanent and
/// temporary layers it gained
struct Fight { share: f64, kill: bool, sec: f64, own: f64, lay: [f64; 2] }
impl<'d> Table<'d> {
    /// `c`: a copy of the match in the prep, this thread holding the 自选 view of its `view_at`; `team_lp`: the team's life in the Hidden Core, None: the seats' together
    fn new(mut c: Coop<'d>, pairs: &[Vec<usize>], hidden: bool, team_lp: Option<f64>, sum: bool) -> Table<'d> {
        let (alive, r) = (c.alive(), c.seats[0].round);
        for &j in &alive { prep_end(c.take(j)); }
        after_prep_end(&mut c, &alive, r);
        if sum { let s: f64 = alive.iter().map(|&j| active_layers(&c.seats[j])).sum(); c.set_all(|g| g.hidden_layer_sum = s); }
        let lp: [f64; SEATS] = std::array::from_fn(|j| if c.seats[j].alive { crate::jsmath::max(0.0, c.seats[j].lp) } else { 0.0 });
        c.set_all(|g| g.phase = if hidden { Phase::HiddenCore } else { Phase::FinalAssault });
        let team_lp = team_lp.unwrap_or_else(|| alive.iter().map(|&j| lp[j]).sum());
        Table { seats: c.seats, holder: c.holder, pairs: pairs.to_vec(), hidden, team_lp, lp }
    }
    /// `seat`'s fight with layout `plan` on `g`, the seat in its prep; None: not a layout for it. Leaves this thread with another seat's 自选 view
    fn fight(&self, seat: usize, g: &Game<'d>, plan: &Plan, root: u32, sim: &SimCtx) -> Option<Fight> {
        let mut g = cap_clone(g);
        crate::diy::put_view(seat_view(&g));
        if !crate::teach::put_plan(&mut g, plan) { return None; }
        prep_end(&mut g);
        let mut seats: Vec<Game<'d>> = self.seats.iter().map(cap_clone).collect();
        let was = &seats[seat];
        // what the other seats and the match gave it at the prep's end does not depend on its layout
        g.phase = was.phase; g.hidden_layer_sum = was.hidden_layer_sum; g.lp = was.lp;
        for k in ["team:duck", "team:touch"] { match was.counters.get(k) { Some(v) => { g.counters.insert(k.into(), v.clone()); } None => { g.counters.remove(k); } } }
        let uids = g.uid_seq;
        SharedSt::of(was).put(&mut g);
        g.uid_seq = g.uid_seq.max(uids);
        seats[seat] = g;
        let views = (0..SEATS).map(|j| if j == self.holder { vec![] } else { seat_view(&seats[j]) }).collect();
        crate::diy::put_view(seat_view(&seats[self.holder]));
        let mut c = Coop { seats, holder: self.holder, views, view_at: self.holder };
        let mut tl = self.team_lp;
        let o = run_boss_round_s(&mut c, sim, &self.pairs, self.hidden, &mut tl, &self.lp, Some(root));
        Some(Fight { share: o.share, kill: o.victory, sec: o.sec, own: o.dmg[seat], lay: o.lay[seat] })
    }
}
/// the countdown of a leader round, in its seconds
fn countdown(sim: &SimCtx, r: i64) -> f64 { overtime_start(&sim.data.raw["game"]["bossRules"], r, true) }
/// the battle seeds of the round's fights in advance
fn root(seed: u32, r: i64, k: usize) -> u32 { derive_seed(seed, &format!("boss-more:{}:{}", r, k)) }
/// what the team's fight is worth in a match; `limit`: the countdown
fn worth(hidden: bool, f: &Fight, limit: f64) -> f64 {
    if hidden { if f.kill { 1.0 + 0.5 * ((limit / f.sec.max(1.0)).ln() / (limit / 15.0).ln()).clamp(0.0, 1.0) } else { 0.4 * f.share } }
    else { (if f.kill { 4.0 } else { f.share }) + (f.lay[0] + f.lay[1]) / 100.0 }
}

/// seat `i` of a match in its leader round's prep, every seat laid out: its board ends with the best layout found → the record {"r": round, "tried": layouts, "fights":
/// battles, "moved": pieces that stand otherwise, "value", "kill": [its own layout, the one kept] on average, "ms"}; None: an empty board
#[allow(clippy::too_many_arguments)]
pub(super) fn search(c: &mut Coop, i: usize, seed: u32, sim: &SimCtx, pairs: &[Vec<usize>], hidden: bool, team_lp: f64, cfg: &Cfg) -> Option<Value> {
    let t0 = std::time::Instant::now();
    let base = cap_clone(c.take(i));
    if !base.board.v.iter().any(|x| x.1.kind == Kind::Chess) { return None; }
    let r = base.round;
    let view = crate::diy::take_view();
    crate::diy::put_view(view.clone());
    let t = Table::new(Coop { seats: c.seats.iter().map(cap_clone).collect(), holder: c.holder, views: c.views.clone(), view_at: c.view_at }, pairs, hidden, Some(team_lp).filter(|_| hidden), !hidden);
    let limit = countdown(sim, r);
    let mut n = 0usize;
    let mut fight = |plan: &Plan, k: usize| -> Option<(f64, f64)> { n += 1; t.fight(i, &base, plan, root(seed, r, k), sim).map(|f| (worth(hidden, &f, limit), f.kill as i32 as f64)) };
    // (the layout, its battles' values and kills)
    let mut cs: Vec<(Plan, Vec<(f64, f64)>)> = vec![(crate::layout::board_plan(&base), vec![])];
    for k in 0..cfg.first { if let Some(x) = fight(&cs[0].0, k) { cs[0].1.push(x); } }
    let sure = hidden && cs[0].1.len() == cfg.first && cs[0].1.iter().all(|x| x.1 != 0.0);
    if !sure && !cs[0].1.is_empty() {
        crate::diy::put_view(view.clone());
        for pl in crate::teach::gen_samples(&mut cap_clone(&base), cfg.layouts) {
            let v: Vec<(f64, f64)> = (0..cfg.first).map_while(|k| fight(&pl, k)).collect();
            if v.len() == cfg.first { cs.push((pl, v)); }
        }
    }
    let mean = |v: &[(f64, f64)]| v.iter().map(|x| x.0).sum::<f64>() / v.len().max(1) as f64;
    let mut pick = 0;
    if cs.len() > 1 {
        let mut ix: Vec<usize> = (1..cs.len()).collect();
        ix.sort_by(|&a, &b| mean(&cs[b].1).partial_cmp(&mean(&cs[a].1)).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
        ix.truncate(cfg.top); ix.insert(0, 0);
        for &j in &ix { for k in 0..cfg.confirm { if let Some(x) = fight(&cs[j].0, cfg.first + k) { cs[j].1.push(x); } } }
        for &j in &ix { if mean(&cs[j].1) > mean(&cs[pick].1) + 1e-9 { pick = j; } }
    }
    crate::diy::put_view(view);
    if pick > 0 && !crate::teach::put_plan(c.take(i), &cs[pick].0) { pick = 0; }
    let kill = |v: &[(f64, f64)]| v.iter().map(|x| x.1).sum::<f64>() / v.len().max(1) as f64;
    let num = |x: f64| jn(crate::jsmath::fixed_num(x, 4));
    Some(json!({ "r": r, "tried": cs.len(), "fights": n, "moved": crate::layout::moved(&cs[pick].0, &cs[0].0), "value": [num(mean(&cs[0].1)), num(mean(&cs[pick].1))], "kill": [num(kill(&cs[0].1)), num(kill(&cs[pick].1))], "ms": t0.elapsed().as_millis() as u64 }))
}

/// a leader round a front end is about to fight: the four seats as far as they are known, the front end's first, and the ways they may be paired: battle k takes way k
/// mod n, as the game does not tell the pairs before the fight. The layout is judged by the seat's own damage (its share of the leader's HP, per countdown's length of
/// fighting, so that a leader the others bring down early does not make it smaller) and, in the Final Assault, by its layers / 100; the others only fight along
pub struct Ahead<'d> { base: Game<'d>, tables: Vec<Table<'d>>, limit: f64, hidden: bool }
impl<'d> Ahead<'d> {
    /// `ways`: the pairings, without the seats that are out; `team_lp`: the team's life in the Hidden Core (None: the seats' own together)
    pub fn new(seats: &[Game<'d>], ways: &[Vec<Vec<usize>>], team_lp: Option<f64>, sim: &SimCtx) -> Ahead<'d> {
        let (d, r) = (seats[0].d, seats[0].round);
        let hidden = r != d.boss_round();
        let bid = if hidden { seats[0].setup.hidden_boss_id.clone() } else { seats[0].boss_id.clone() }.unwrap_or_default();
        let tables = ways.iter().map(|pairs| {
            let mut c = Coop { seats: seats.iter().map(cap_clone).collect(), holder: 0, views: seats.iter().enumerate().map(|(j, g)| if j == 0 { vec![] } else { seat_view(g) }).collect(), view_at: 0 };
            crate::diy::put_view(seat_view(&seats[0]));
            for gr in pairs { for &j in gr { c.seats[j].boss_wave = Some(crate::waves::build_boss_wave(d, &c.seats[j].setup, r, &bid, gr.len() == 1)); } }
            Table::new(c, pairs, hidden, team_lp.filter(|_| hidden), true)
        }).collect();
        crate::diy::put_view(seat_view(&seats[0]));
        Ahead { base: cap_clone(&seats[0]), tables, limit: countdown(sim, r), hidden }
    }
    /// the seat's layout in battle k → [value, killed, its share of the leader's HP, the permanent layers it gains]; None: not a layout for it
    pub fn fight(&self, plan: &Plan, k: usize, sim: &SimCtx) -> Option<[f64; 4]> {
        let f = self.tables[k % self.tables.len()].fight(0, &self.base, plan, root(self.base.seed, self.base.round, k), sim)?;
        Some([f.own * self.limit / f.sec.max(1.0) + if self.hidden { 0.0 } else { (f.lay[0] + f.lay[1]) / 100.0 }, f.kill as i32 as f64, f.own, f.lay[0]])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn what_a_leader_fight_is_worth() {
        let f = |share: f64, sec: f64, layers: f64| Fight { share, kill: share >= 1.0, sec, own: 0.0, lay: [layers, 0.0] };
        // Hidden Core: any kill before any fight without one, a quicker kill before a slower one, no more for one within 15 s; layers do not count
        assert!(worth(true, &f(1.0, 119.0, 0.0), 120.0) > worth(true, &f(0.99, 120.0, 50.0), 120.0));
        assert!(worth(true, &f(1.0, 30.0, 0.0), 120.0) > worth(true, &f(1.0, 60.0, 0.0), 120.0));
        assert_eq!(worth(true, &f(1.0, 15.0, 0.0), 120.0), 1.5);
        assert_eq!(worth(true, &f(1.0, 5.0, 0.0), 120.0), 1.5);
        // Final Assault: the kill first, then the layers
        assert!(worth(false, &f(1.0, 100.0, 0.0), 120.0) > worth(false, &f(0.9, 100.0, 200.0), 120.0));
        assert!(worth(false, &f(1.0, 100.0, 30.0), 120.0) > worth(false, &f(1.0, 20.0, 20.0), 120.0));
    }
}
