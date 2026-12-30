//! Step 7 of a front end's prep end (crate::prepfin, crate::prepjson), off unless asked for: the searches of crate::search (a normal round, with the 联防 of
//! ECON_LAYOUT_UNITE in co-op) and crate::coop::leader (a leader round of 联合模拟), their battles on ECON_SEARCH_THREADS threads (4) and within a time the front end
//! gives. A Game stays on its thread, so each thread rebuilds the seats from their states (prepjson::state, game) and keeps battle data of its own.
//! Without the time limit in the way the number of threads changes nothing but the time.
//!
//! A leader round (`leader`): the layout as it stands, the placement model's own before the layer plans and up to <layouts> samples of it are fought with the table as the
//! front end sees it, and the seat's own damage decides (coop::leader::Ahead). The Final Assault keeps the layers, those of the battle and those the prep's traits
//! bring by place: a sample that loses the latter is tried with one such pair put together again (`relink`), and a layout with fewer layers than the seat's own is out.
//! The seat's layout fights first; how many others follow depends on how long that took.
use crate::coop::elites::Elites;
use crate::coop::leader;
use crate::env::Shared;
use crate::game::*;
use crate::layout::*;
use crate::prepjson;
use crate::search::{self, keeps, Crew};
use crate::teach::{self, GenCfg, Plan};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};

/// what a front end asks for. `mates`: the living teammates in all; `team`: their states (prepjson::mate), None for a seat that is out, empty when the request has none; `team_lp`: the
/// team's life in the Hidden Core
pub struct Ask<'a> { pub ms: Option<u64>, pub unite: bool, pub mates: usize, pub team: &'a [Option<Value>], pub team_lp: Option<f64>, pub placed: Option<&'a Plan> }
/// how long a search may take when the request does not say, in ms: a normal round's, one with the 联防 stage (a third of it), a leader round's
pub const MS: [u64; 3] = [10_000, 15_000, 30_000];
/// the most layouts `relink` may add to those that keep the layers as they are
const RELINKED: usize = 8;

type Job = Box<dyn FnOnce() + Send>;
struct Threads { n: usize, tx: Mutex<mpsc::Sender<Job>> }
/// ECON_SEARCH_THREADS; Err: not a number of threads
pub fn threads() -> Result<usize, String> { Ok(numbers("ECON_SEARCH_THREADS", "<threads 1–256>", [256])?.map(|x| x[0]).unwrap_or(4)) }
fn crew() -> &'static Threads {
    static C: OnceLock<Threads> = OnceLock::new();
    C.get_or_init(|| {
        let n = threads().unwrap_or_else(|e| panic!("{e}"));
        let (tx, rx) = mpsc::channel::<Job>(); let rx = Arc::new(Mutex::new(rx));
        for k in 0..n {
            let rx = rx.clone();
            std::thread::Builder::new().name(format!("search{k}")).stack_size(64 << 20).spawn(move || { let _ = crate::env::sim_ctx(); loop { let j = rx.lock().unwrap().recv(); let Ok(j) = j else { return }; j(); } }).unwrap();
        }
        Threads { n, tx: Mutex::new(tx) }
    })
}
/// jobs 0 … n − 1 on the threads: `work` asks for the next one and hands each result in. None: the job had none, or its thread's work broke off
fn spread<T: Send + 'static>(n: usize, work: impl Fn(&dyn Fn() -> Option<usize>, &dyn Fn(usize, T)) + Send + Sync + 'static) -> Vec<Option<T>> {
    let c = crew();
    let w = Arc::new((work, AtomicUsize::new(0)));
    let (out, res) = mpsc::channel::<(usize, T)>();
    for _ in 0..c.n.min(n) {
        let (w, out) = (w.clone(), out.clone());
        let _ = c.tx.lock().unwrap().send(Box::new(move || {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _view = crate::diy::ViewGuard::new();
                (w.0)(&|| { let i = w.1.fetch_add(1, Ordering::Relaxed); (i < n).then_some(i) }, &|i, x| { let _ = out.send((i, x)); });
            }));
        }));
    }
    drop(out);
    let mut r: Vec<Option<T>> = (0..n).map(|_| None).collect();
    for (i, x) in res { r[i] = Some(x); }
    r
}

/// a normal round: crate::search::run on the threads
pub fn normal(sh: &'static Shared, g: &mut Game, c: &search::Cfg, un: Option<&search::Unite>, a: &Ask) -> Option<Value> {
    let st = Arc::new(prepjson::state(g));
    let mates = if a.unite && un.is_some() && !sh.d.is_solo() { a.mates } else { 0 };
    let el = Elites::new(g, mates);
    let most = a.ms.unwrap_or(MS[el.is_some() as usize]);
    let fights = |plans: &[Plan], seeds: &[u32], unite: bool| -> Vec<Vec<Option<[f64; 4]>>> {
        let (st, plans, seeds, m, mates) = (st.clone(), plans.to_vec(), seeds.to_vec(), seeds.len(), if unite { mates } else { 0 });
        let r = spread(plans.len() * m, move |next, out| {
            let Ok(g) = prepjson::game(sh, &st) else { return };
            let el = Elites::new(&g, mates);
            search::fight_some(&g, el.as_ref(), &mut || { let k = next()?; Some((k / m, plans[k / m].clone(), k % m, seeds[k % m])) }, &mut |i, j, x| out(i * m + j, x));
        });
        r.chunks(m).map(|x| x.to_vec()).collect()
    };
    let unite = un.and_then(|u| el.as_ref().map(|e| (*u, e, most)));
    let ms = if unite.is_some() { most * 2 / 3 } else { most };
    search::run(g, c, Some(&Crew { fights: &fights, threads: crew().n, ms: Some(ms), unite }))
}

/// the layers the prep's traits bring outside the battle with layout `p`, those of the next prep's start included; None: not a layout for the board
fn by_place(g: &Game, p: &Plan) -> Option<f64> { Lay::new(g, p.clone(), "place").map(|l| l.pos) }
/// `p` with one operator whose prep trait looks at a place put where it reaches another, so that the layers of `by_place` become the most one such move can give, the
/// nearest tile first (whoever stands there takes its place) → (the layout, those layers); None: no move gives more than `p`
fn relink(g: &Game, p: &Plan) -> Option<(Plan, f64)> {
    let have = by_place(g, p)?;
    let ch = |u: u32| g.board.v.iter().find(|x| x.1.uid == u && x.1.kind == Kind::Chess).map(|x| x.1.id);
    let mut best: Option<(f64, i32, Plan)> = None;
    for i in 0..p.len() {
        let Some(id) = ch(p[i].0) else { continue };
        for n in crate::prepsim::reach(g.d, id) { for j in (0..p.len()).filter(|&j| j != i && ch(p[j].0).is_some()) { for d in DIRS {
            let (f, t) = (d.vec(), p[j].1);
            let to = (t.0 - f.0 * n, t.1 - f.1 * n);
            let mut q = p.clone();
            if let Some(o) = q.iter().position(|x| x.1 == to) { q[o].1 = p[i].1; }
            q[i].1 = to; q[i].2 = d;
            let Some(v) = by_place(g, &q) else { continue };
            let far = (to.0 - p[i].1 .0).abs() + (to.1 - p[i].1 .1).abs();
            if v > have + 1e-9 && best.as_ref().map(|b| v > b.0 + 1e-9 || (v > b.0 - 1e-9 && far < b.1)).unwrap_or(true) { best = Some((v, far, q)); }
        } } }
    }
    best.map(|b| (b.2, b.0))
}

/// the seats of a leader round from their states, the front end's first; a seat that is out stands empty
fn seats(sh: &'static Shared, st: &[Option<Value>]) -> Result<Vec<Game<'static>>, String> {
    let first = st[0].as_ref().ok_or("no state")?;
    (0..crate::coop::SEATS).map(|j| match st.get(j).and_then(|x| x.as_ref()) {
        Some(x) => prepjson::game(sh, x),
        None => { let mut g = prepjson::game(sh, &prepjson::mate(first, &json!({ "lp": 0 }), j))?; g.alive = false; Ok(g) }
    }).collect()
}
/// the ways the living seats `on` (without the first, the front end's) may be paired; `pair`: its field is one of two seats
fn ways(on: &[usize], pair: bool) -> Vec<Vec<Vec<usize>>> {
    let two = |v: Vec<usize>| -> Vec<Vec<usize>> { v.chunks(2).map(|c| c.to_vec()).collect() };
    if pair && !on.is_empty() { on.iter().map(|&m| { let mut p = vec![vec![0, m]]; p.extend(two(on.iter().copied().filter(|x| *x != m).collect())); p }).collect() }
    else { let mut p = vec![vec![0]]; p.extend(two(on.to_vec())); vec![p] }
}

/// a leader round of 联合模拟: `g` ends with the best layout found → the record {"r": round, "tried": layouts, "fights": battles, "moved": pieces that stand otherwise,
/// "value", "kill", "damage" (the seat's share of the leader's HP), "layers": [its own layout, the one kept] on average in the deciding battles, "linked": layouts made by `relink`, "ms"}, or
/// {"r", "why"}: "time": not even one other layout fits into it, "none": there is no other
pub fn leader(sh: &'static Shared, gc: &GenCfg, g: &mut Game, c: &leader::Cfg, a: &Ask) -> Result<Value, String> {
    let t0 = std::time::Instant::now();
    let ms = || t0.elapsed().as_millis() as f64;
    let most = a.ms.unwrap_or(MS[2]) as f64;
    let own = board_plan(g);
    if !g.board.v.iter().any(|x| x.1.kind == Kind::Chess) { return Ok(Value::Null); }
    // the table; a teammate's layout that is none on this map (its own of the last round, say) is laid out by the placement model
    let mut ours = prepjson::state(g);
    ours["uidSeq"] = json!(prepjson::FAR * crate::coop::SEATS as u32);   // (above every teammate's)
    let pair = crate::jsv::truthy(ours.get("pair"));
    let mut st = vec![Some(ours)];
    let view = crate::diy::take_view();   // (this thread's 自选 view is the seat's: a teammate's game takes its place)
    for x in a.team {
        let Some(x) = x else { st.push(None); continue };
        let mut m = prepjson::game(sh, x)?;
        if teach::gen_check(&mut m.clone(), teach::plan_out(&board_plan(&m)).as_array().unwrap()).is_some() { let _ = teach::gen_pick(&mut m, gc); }
        st.push(Some(prepjson::state(&m)));
    }
    crate::diy::put_view(view);
    let on: Vec<usize> = (1..st.len()).filter(|&j| st[j].is_some()).collect();
    let (st, ways, team_lp) = (Arc::new(st), Arc::new(ways(&on, pair)), a.team_lp);
    // every layout's battles from … from + n: [value, killed, own damage, layers] and how long one took (ms)
    let fight = |ps: Vec<Plan>, from: usize, n: usize| -> (Vec<Vec<[f64; 4]>>, f64) {
        let (st, ways) = (st.clone(), ways.clone());
        let r = spread(ps.len() * n, move |next, out| {
            let Ok(seats) = seats(sh, &st) else { return };
            let sim = crate::env::sim_ctx();
            let t = leader::Ahead::new(&seats, &ways, team_lp, &sim);
            while let Some(k) = next() { let t1 = std::time::Instant::now(); if let Some(x) = t.fight(&ps[k / n], from + k % n, &sim) { out(k, (x, t1.elapsed().as_secs_f64() * 1e3)); } }
        });
        let took: Vec<f64> = r.iter().flatten().map(|x| x.1).collect();
        (r.chunks(n).map(|x| x.iter().flatten().map(|x| x.0).collect()).collect(), mean(&took))
    };
    let whole = |v: &Vec<[f64; 4]>, n: usize| v.len() == n;
    let (mut v1, one) = fight(vec![own.clone()], 0, c.first);
    let mut fights = c.first;
    if !whole(&v1[0], c.first) { return Err("the battle in advance did not run".into()); }
    // battles the time left has room for
    let room = |one: f64| ((most - ms()).max(0.0) * crew().n as f64 / one.max(0.1)) as usize;
    let mut plans = vec![own.clone()];
    for p in a.placed.cloned().into_iter().chain(teach::gen_samples(&mut g.clone(), c.layouts)) { let p = teach::canon_plan(g, &p); if !plans.contains(&p) && teach::put_plan(&mut g.clone(), &p) { plans.push(p); } }
    let keep = g.round == sh.d.boss_round();
    let mut pos = vec![0.0; plans.len()];
    let mut linked = 0;
    if keep {
        let floor = by_place(g, &own).unwrap_or(0.0);
        let (mut ps, mut v, mut more): (Vec<Plan>, Vec<f64>, usize) = (vec![], vec![], 0);
        for (i, p) in plans.iter().enumerate() {
            let x = by_place(g, p).unwrap_or(f64::NEG_INFINITY);
            let holds = i == 0 || x >= floor - 1e-9;
            if holds && !ps.contains(p) { ps.push(p.clone()); v.push(if i == 0 { floor } else { x }); }
            if holds && more == RELINKED { continue; }
            if let Some((q, y)) = relink(g, p) { if y >= floor - 1e-9 && !ps.contains(&q) && !plans.contains(&q) { ps.push(q); v.push(y); linked += 1; if holds { more += 1; } } }
        }
        plans = ps; pos = v;
    }
    // as many others as there is time for, with the deciding battles of the best and of our own
    let (others, can) = (plans.len() - 1, room(one));
    let n = (0..=others).rev().find(|&n| n * c.first + (n.min(c.top) + 1) * c.confirm <= can).unwrap_or(0);
    if n == 0 { return Ok(json!({ "r": g.round, "why": if others == 0 { "none" } else { "time" }, "fights": fights, "ms": ms() as u64 })); }
    plans.truncate(1 + n); pos.truncate(1 + n);
    let (v, two) = fight(plans[1..].to_vec(), 0, c.first);
    fights += (plans.len() - 1) * c.first;
    v1.extend(v);
    let avg = |v: &[[f64; 4]], i: usize| v.iter().map(|x| x[i]).sum::<f64>() / v.len().max(1) as f64;
    // a layout's permanent layers, and its value with those by place (/ 100, as the battle's)
    let lay = |v: &[[f64; 4]], i: usize| avg(v, 3) + pos[i];
    let val = |v: &[[f64; 4]], i: usize| avg(v, 0) + pos[i] / 100.0;
    let holds = |v: &[[f64; 4]], i: usize, own: &[[f64; 4]]| !keep || keeps(lay(v, i), lay(own, 0));
    let mut ix: Vec<usize> = (1..plans.len()).filter(|&i| whole(&v1[i], c.first) && holds(&v1[i], i, &v1[0])).collect();
    ix.sort_by(|&a, &b| val(&v1[b], b).partial_cmp(&val(&v1[a], a)).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    ix.truncate(c.top.min((room(if two > 0.0 { two } else { one }) / c.confirm).saturating_sub(1)));
    ix.insert(0, 0);
    // only the later battles decide (a layout is not kept for its luck in the first)
    let (v2, _) = fight(ix.iter().map(|&i| plans[i].clone()).collect(), c.first, c.confirm);
    fights += ix.len() * c.confirm;
    if !whole(&v2[0], c.confirm) { return Err("the battle in advance did not run".into()); }
    let mut pick = 0;
    for i in 1..ix.len() { if whole(&v2[i], c.confirm) && holds(&v2[i], ix[i], &v2[0]) && val(&v2[i], ix[i]) > val(&v2[pick], ix[pick]) + 1e-9 { pick = i; } }
    if pick > 0 && !teach::put_plan(g, &plans[ix[pick]]) { pick = 0; }
    let both = |i: usize| json!([r3(avg(&v2[0], i)), r3(avg(&v2[pick], i))]);
    let mut rec = json!({ "r": g.round, "tried": plans.len(), "fights": fights, "moved": moved(&plans[ix[pick]], &own), "value": [r3(val(&v2[0], 0)), r3(val(&v2[pick], ix[pick]))], "kill": both(1), "damage": both(2), "ms": ms() as u64 });
    if keep { rec["layers"] = json!([r3(lay(&v2[0], 0)), r3(lay(&v2[pick], ix[pick]))]); rec["linked"] = json!(linked); }
    Ok(rec)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_ways_a_table_is_paired() {
        assert_eq!(ways(&[1, 2, 3], true), vec![vec![vec![0, 1], vec![2, 3]], vec![vec![0, 2], vec![1, 3]], vec![vec![0, 3], vec![1, 2]]]);
        assert_eq!(ways(&[1, 3], true), vec![vec![vec![0, 1], vec![3]], vec![vec![0, 3], vec![1]]]);
        assert_eq!(ways(&[1, 3], false), vec![vec![vec![0], vec![1, 3]]]);
        assert_eq!(ways(&[], true), vec![vec![vec![0]]]);
    }
}
