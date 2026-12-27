//! Chess-id kits using kits/shared/tier3.js: 3_21 archet (空弦 type).
use super::{num, select_spec, up};
use crate::sim::attack::DmgOpts;
use crate::sim::content::{Kit, ProfileOv};
use crate::sim::hooks::{Ctx, Owner};
use crate::sim::skills::{SkillCtx, SkillSpec, Targeting};
use crate::sim::unit::*;
use crate::sim::Battle;
use serde_json::Value;
use std::rc::Rc;

/// tier3 talentBb(d, i): the normalized def's talent i
pub fn t3_talent(b: &Battle, u: UId, i: usize) -> Value { Value::Object(b.units[u].def.op().talents.get(i).map(|t| t.bb.clone()).unwrap_or_default()) }
/// tier3 moduleTalentBb(chess): the hidden module talent's bb
pub fn module_talent_bb(chess: &Value) -> Option<Value> {
    chess.get("talents").and_then(|x| x.as_array()).and_then(|a| a.iter().find(|t| crate::jsv::truthy(t.get("hidden")) && crate::jsv::truthy(t.get("fromModule")))).map(|t| t.get("bb").cloned().unwrap_or(Value::Object(Default::default())))
}
fn sel_bb(b: &Battle, u: UId) -> Value { Value::Object(b.units[u].def.op().skill.as_ref().map(|s| s.bb.clone()).unwrap_or_default()) }
fn sel_charges(b: &Battle, u: UId) -> f64 { b.units[u].def.op().skill.as_ref().map(|s| s.max_charges).unwrap_or(1.0) }
fn instant_kind(b: &Battle, u: UId) -> String { if sel_charges(b, u) > 1.0 { "charges".into() } else { "instant".into() } }
/// tier3 giveSp(u, n)
pub fn give_sp3(b: &mut Battle, u: UId, n: f64, reason: &str) -> f64 {
    match b.units[u].skill.as_ref() { None => return 0.0, Some(s) => if s.no_skill || !(n > 0.0) || (s.active && s.is_timed()) { return 0.0; } }
    b.skill_gain_sp(u, n, reason, false, false)
}
/// tier3 isLeader(battle, unit, tag): the lowest-id living unit of its owner with mem[tag]
pub fn is_leader(b: &Battle, u: UId, tag: &str) -> bool {
    let o = b.units[u].owner_id.clone();
    let best = b.ally_units.iter().copied().filter(|&a| up(b, a) && b.units[a].owner_id == o && crate::jsv::truthy(b.units[a].mem.get(tag))).min_by_key(|&a| b.units[a].id);
    best == Some(u)
}

const TACTICS_TIMER: &str = "archetTacticsTimer";

fn tactics_source(b: &Battle, a: UId) -> bool {
    b.ally_units.iter().any(|&id| up(b, id) && b.units[id].owner_id == b.units[a].owner_id
        && crate::jsv::truthy(b.units[id].mem.get("archetTactics")))
}

// Periodic recovery belongs to each recipient of the aura. A sniper
// deployed later must wait a whole interval. A second overlapping source
// neither awards a second point nor resets the first timer.
fn tactics_aura(b: &mut Battle, source: UId, iv: f64, sp: f64) {
    let period = crate::sim::period_on_grid(iv, b.dt);
    b.on("deploy", Rc::new(move |bt, c| {
        if !up(bt, source) || !is_leader(bt, source, "archetTactics") { return; }
        let Some(new) = c.unit else { return; };
        if bt.units[new].owner_id != bt.units[source].owner_id { return; }
        for i in 0..bt.ally_units.len() {
            let a = bt.ally_units[i];
            let x = &bt.units[a];
            if !up(bt, a) || x.kind != Kind::Op || x.owner_id != bt.units[source].owner_id
                || x.def.op().profession != "SNIPER"
                || !x.skill.as_ref().is_some_and(|sk| sk.sp_type == "attack")
                || x.mem.contains_key(TACTICS_TIMER) { continue; }
            let epoch = bt.deploy_seq;
            bt.units[a].mem.insert(TACTICS_TIMER.into(), epoch.into());
            bt.every(period, Rc::new(move |b2, timer| {
                if b2.units[a].mem.get(TACTICS_TIMER).and_then(Value::as_u64) != Some(epoch) {
                    timer.borrow_mut().cancelled = true;
                } else if !up(b2, a) || !tactics_source(b2, a) {
                    b2.units[a].mem.remove(TACTICS_TIMER);
                    timer.borrow_mut().cancelled = true;
                } else {
                    // A scheduled pulse may hit an SP lock or a full charge.
                    let trace = b2.has_hook("tacticsTick");
                    let before = if trace { b2.units[a].skill.as_ref().map(|sk| sk.sp) } else { None };
                    let gain = give_sp3(b2, a, sp, "talent");
                    if trace {
                        let skill = b2.units[a].skill.as_ref();
                        let mut log = Ctx { target: Some(a), amount: gain,
                            value: serde_json::json!([sp, before, skill.map(|s| s.sp), skill.map(|s| s.active), period]),
                            ..Default::default() };
                        b2.emit("tacticsTick", &mut log);
                    }
                }
            }), Owner::Unit(a), false);

        }
    }), 0., Owner::Unit(source), false);
    b.on("death", Rc::new(move |bt, c| {
        let Some(dead) = c.unit else { return; };
        if bt.units[dead].kind != Kind::Op || bt.units[dead].owner_id != bt.units[source].owner_id { return; }
        bt.units[dead].mem.remove(TACTICS_TIMER);
        if dead == source && !tactics_source(bt, source) {
            for &id in &bt.ally_units {
                if bt.units[id].owner_id == bt.units[source].owner_id {
                    bt.units[id].mem.remove(TACTICS_TIMER);
                }
            }
        }
    }), 0., Owner::Unit(source), false);
}
/// tier3 groundAspd(key, aspd, cnt): ASPD while a ground enemy is in range (polled every 0.1 s)
pub fn ground_aspd(b: &mut Battle, unit: UId, key: &'static str, aspd: f64, cnt: usize) {
    let on = Rc::new(std::cell::Cell::new(false));
    b.every(0.1, Rc::new(move |bt: &mut Battle, _s| {
        let n = if up(bt, unit) { let keys = bt.units[unit].range_keys.clone(); let l = bt.enemies_in_keys(&keys, Some(unit), Some(crate::sim::queries::TargetRule { can_hit_fly: true, ..Default::default() })); l.into_iter().filter(|&e| !bt.units[e].is_flying()).count() } else { 0 };
        let want = n >= cnt.max(1);
        if want == on.get() && (!want || bt.units[unit].find_buff(key).is_some()) { return; }
        on.set(want);
        if want { let mut bs = BuffSpec::new(key); bs.mods = Some(vec![("aspd".into(), aspd)]); bt.add_buff(unit, bs); } else { bt.remove_buff_key(unit, key); }
    }), Owner::Unit(unit), false);
}
fn profile_mul(b: &mut Battle, u: UId, t: UId) -> f64 {
    let p = b.units[u].profile.clone().unwrap();
    let m = if let Some(f) = &p.dmg_mul { f(b, u, t) } else { p.dmg_mul_num.unwrap_or(1.0) };
    if m.is_finite() { m } else { 1.0 }
}
/// enemiesAround(battle, unit, x, y, r, skip): targetable foes within r by body distance, then spawnSeq
fn enemies_around(b: &mut Battle, unit: UId, x: f64, y: f64, r: f64, skip: &[UId]) -> Vec<UId> {

    let mut list = b.foes_in_radius(x, y, { r }, false);

    let mut out: Vec<UId> = list.into_iter().filter(|&e| !skip.contains(&e) && b.can_target_enemy(Some(unit), e, Some(crate::sim::queries::TargetRule { can_hit_fly: true, ..Default::default() }))).collect();

    let d = |e: UId| {
        let distance = { crate::sim::body::body_dist(&b.units[e], x, y) };
        // Diagnostic for a distance-squared threat filter. This changes
        // ties at the bucket edge, never eligibility or the splash radius.
        { distance }
    };
    out.sort_by(|&a, &c| crate::sim::queries::js_chain(&[d(a) - d(c), b.units[a].spawn_seq as f64 - b.units[c].spawn_seq as f64]));
    out
}
fn phys_hit(b: &mut Battle, u: UId, e: UId, scale: f64, tag: &str) -> f64 {
    let m = profile_mul(b, u, e);
    let atk = b.units[u].s().atk;
    b.deal_damage(Some(u), e, DmgOpts { amount: atk * scale * m, typ: "phys".into(), is_skill: true, tags: vec!["skill".into(), tag.into()], ..Default::default() })
}

// PRTS 空弦 · 箭矢·追猎. A target receives its first hit on arrival.
// Later hits are relative to that arrival, not to the last rounded
// callback. An already delivered volley retains its cast-time ATK.
fn pursuit_hits(b: &mut Battle, unit: UId, target: UId, n: usize, amount: f64) {
    let seq = b.units[target].deploy_seq;
    let hit = move |bt: &mut Battle| {
        if !bt.units[target].alive || bt.units[target].deploy_seq != seq { return; }
        bt.deal_damage(Some(unit), target, DmgOpts {
            amount, typ: "phys".into(), is_skill: true, calculation: Some("precomputed".into()),
            tags: vec!["skill".into(), "archetPursuit".into()], ..Default::default()
        });
    };
    let spaced = b.kind == "normal" && crate::calibration::full();
    for index in 0..n {
        if !b.units[target].alive { break; }
        if index == 0 || !spaced {
            hit(b);
        } else {
            b.after(0.15 * index as f64, Rc::new(move |bt, _| hit(bt)), Owner::None, false);
        }
    }
}

pub fn archet(b: &mut Battle, u: UId) -> Kit {
    let chess = b.units[u].def.op().raw.clone();
    let bb = sel_bb(b, u);
    let (t0, t1) = (t3_talent(b, u, 0), t3_talent(b, u, 1));
    let module = module_talent_bb(&chess);
    let mut sk = SkillSpec { kind: Some("duration".into()), mods: Some(vec![("atkPct".into(), num(bb.get("atk"), 0.0))]),
        attack: Some(ProfileOv { hits: Some(crate::jsmath::max(1.0, num(bb.get("attack@times"), 1.0).floor())), ..Default::default() }), ..Default::default() };
    let mut tg = Targeting::default(); let mut any = false;
    if num(bb.get("ability_range_forward_extend"), 0.0) > 0.0 { tg.range_extend = crate::jsmath::round(bb["ability_range_forward_extend"].as_f64().unwrap()); any = true; }
    if num(bb.get("attack@max_target"), 0.0) > 1.0 { tg.max_targets = Some(bb["attack@max_target"].as_f64().unwrap().floor()); any = true; }
    if any { sk.targeting = Some(tg); }
    let kind = instant_kind(b, u);
    // skchr_archet_1 / _2 use the selected skill's data when selected (altSkills → skillData)
    let s1 = { let more = crate::jsmath::max(0.0, num(bb.get("max_target"), 4.0).floor() - 1.0); let sc2 = num(bb.get("atk_scale_2"), 1.0);
        SkillSpec { kind: Some(kind.clone()), attack: Some(ProfileOv { atk_scale: Some(num(bb.get("atk_scale"), 1.0)), on_hit: Some(Rc::new(move |bt: &mut Battle, c: &mut SkillCtx| {
            let (cx, cy) = match c.target { Some(t) => (bt.units[t].x, bt.units[t].y), None => (c.x, c.y) };
            if !cx.is_finite() || !cy.is_finite() || !(more > 0.0) { return; }
            let skip: Vec<UId> = c.target.into_iter().collect();
            let others = enemies_around(bt, c.unit, cx, cy, 1.5, &skip);
            if bt.has_hook("scatterRange") {
                let near: Vec<_> = bt.enemies.iter().filter_map(|&e| {
                    let f = &bt.units[e];
                    let d = crate::sim::body::body_dist(f, cx, cy);
                    (f.alive && !f.hidden && !skip.contains(&e)
                        && (d <= 1.5 + crate::sim::ENEMY_COLLIDER_RADIUS || others.contains(&e)))
                        .then(|| serde_json::json!([e, d, f.x, f.y, f.spawn_seq,
                            others.iter().position(|&id| id == e)]))
                }).collect();
                let mut ctx = Ctx { source: Some(c.unit), target: c.target, amount: more,
                    value: serde_json::json!([[cx, cy], near]), ..Default::default() };
                bt.emit("scatterRange", &mut ctx);
            }
            if bt.has_hook("scatterChoice") {
                let mut choice = Ctx { unit: Some(c.unit), target: c.target, targets: others.clone(),
                    amount: more, ..Default::default() };
                choice.extra.insert("center".into(), serde_json::json!([cx, cy]));
                bt.emit("scatterChoice", &mut choice);
            }
            for e in others.into_iter().take(more as usize) {
                let unit = c.unit;
                {
                    phys_hit(bt, unit, e, sc2, "archetScatter");
                }
            }
        })), ..Default::default() }), ..Default::default() } };
    let s2 = { let times = crate::jsmath::max(1.0, num(bb.get("times"), 5.0).floor()); let sc = num(bb.get("atk_scale"), 1.0);
        SkillSpec { kind: Some(kind),
            // A standalone instant cast can otherwise miss every manual
            // poll when normal attacks repeat on a different clock phase.
            trigger_rule: false
                .then(|| "SEARCH".into()),
            on_start: Some(Rc::new(move |bt: &mut Battle, c: &mut SkillCtx| {
            let unit = c.unit;
            let keys = bt.units[unit].range_keys.clone();
            let prof = bt.units[unit].profile.clone().unwrap();
            let mut list = bt.enemies_in_keys(&keys, Some(unit), Some(prof.rule()));
            bt.sort_enemy_targets(unit, &mut list, prof.priority.as_deref());
            let first = match list.first() { Some(&f) => f, None => return };
            // ab0a59f9: the ATK cached at the cast, precomputed (no MAR-X ×, no damageCalculate) for the whole chain
            let amount = bt.units[unit].s().atk * sc;
            fn fire(bt: &mut Battle, unit: UId, from: Option<(f64, f64)>, target: UId, n: f64, amount: f64, seen: Rc<std::cell::RefCell<Vec<UId>>>) {
                seen.borrow_mut().push(target);
                let s2 = seen.clone();
                bt.add_projectile(crate::sim::projectiles::ProjSpec { from: unit, from_xy: from, target, speed: 16.0, source: Some(unit), hit_dead: true, visual: "arrow",
                    on_hit: Rc::new(move |b2: &mut Battle, t: Option<UId>, x: f64, y: f64| {
                        if let Some(t) = t { pursuit_hits(b2, unit, t, n as usize, amount); }
                        if n <= 1.0 { return; }
                        let skip = s2.borrow().clone();
                        if let Some(&next) = enemies_around(b2, unit, x, y, 1.5, &skip).first() { fire(b2, unit, Some((x, y)), next, n - 1.0, amount, s2.clone()); }
                    }) });
            }
            fire(bt, unit, None, first, times, amount, Rc::new(std::cell::RefCell::new(vec![])));
        })), ..Default::default() } };
    let skill = select_spec(b, u, Some(sk), vec![("skchr_archet_1", s1), ("skchr_archet_2", s2)]);
    let (iv, sp0, sp1) = (num(t0.get("interval"), 2.5), num(t0.get("sp"), 1.0), num(t1.get("sp"), 0.0));
    let ga = module.map(|m| num(m.get("attack_speed"), 0.0)).filter(|x| *x > 0.0);
    Kit {
        skill,
        talents: vec![
            Rc::new(move |bt: &mut Battle, unit: UId| {
                bt.units[unit].mem.insert("archetTactics".into(), true.into());

                if bt.kind == "normal" && crate::calibration::full() {
                    tactics_aura(bt, unit, iv, sp0);
                    return;
                }
                let local = bt.kind == "normal" && false;
                let each = bt.kind == "normal" && false;
                let arm = move |b: &mut Battle| {
                    let seq = b.units[unit].deploy_seq;
                    let period = if local { crate::sim::period_on_grid(iv, b.dt) } else { iv };
                    b.every(period, Rc::new(move |b2: &mut Battle, sched| {
                        if local && (b2.units[unit].deploy_seq != seq || !b2.units[unit].alive) {
                            sched.borrow_mut().cancelled = true;
                            return;
                        }
                        if !up(b2, unit) || (!each && !is_leader(b2, unit, "archetTactics")) { return; }
                        let o = b2.units[unit].owner_id.clone();
                        let allies: Vec<UId> = b2.ally_units.iter().copied().filter(|&a| { let x = &b2.units[a]; x.alive && x.deployed && x.kind != Kind::Device && x.owner_id == o }).collect();
                        for a in allies {
                            if b2.units[a].kind == Kind::Op && b2.units[a].def.op().profession == "SNIPER" && b2.units[a].skill.as_ref().map(|s| s.sp_type == "attack").unwrap_or(false) { give_sp3(b2, a, sp0, "talent"); }
                        }
                    }), Owner::Unit(unit), false);
                };
                if local {
                    bt.on("deploy", Rc::new(move |b, c| {
                        if c.unit == Some(unit) { arm(b); }
                    }), 0., Owner::Unit(unit), false);
                } else {
                    arm(bt);
                }
            }),
            Rc::new(move |bt: &mut Battle, unit: UId| {
                bt.on("deploy", Rc::new(move |b2: &mut Battle, c: &mut Ctx| {
                    if c.unit != Some(unit) { return; }
                    let mut bs = BuffSpec::new("talent:archet_shield"); bs.shield_hits = 1.0; bs.visible = true;
                    bs.on_remove = Some(Rc::new(move |b3: &mut Battle, x: UId, buff: &BuffRef, _dt: f64| {
                        if buff.borrow().shield_hits > 0.0 || !b3.units[x].alive { return; }
                        give_sp3(b3, x, sp1, "talent");
                    }));
                    b2.add_buff(unit, bs);
                }), 0.0, Owner::Unit(unit), false);
            }),
        ],
        install: ga.map(|a| -> crate::sim::content::InstallFn { Rc::new(move |bt: &mut Battle, unit: UId| ground_aspd(bt, unit, "trait:archet_ground", a, 1)) }),
        ..Default::default()
    }
}
