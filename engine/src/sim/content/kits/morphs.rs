//! ops/op-morphs.js — 莫菲丝 (char_4152_morphs) 自选 operator kit: 6★ 塑灵术师 (术师) of 规程 V3_1_1's pool; every skill, both
//! talents, the trait, the module SOC-X and the kit of her summon 卡尔顿 (token_10073_morphs_ghost). Ported line by line
//! from Stronghold-Protocol 9a46f719 (§37.415; the JS file's notes hold the sources and the [ASSUMED] readings):
//! - trait: her 卡尔顿's blocked enemies are her targets too (setExtraRange each tick; S1 / S2 also open on them,
//!   attack-only trigger range); SOC-X × atk_scale on an enemy one of her 卡尔顿 blocks;
//! - T1 卡尔顿一箩筐: a knock-out on her own range summons one (its tile first, else a random free melee tile of her range,
//!   those with an enemy first); at the cap / no tile one 卡尔顿 gets a stack (block +1, a lethal hit only takes the
//!   stack); a 卡尔顿's respawn (spawn_prob; certain for S1 / S3 attack damage, tag `morphs:sure`);
//! - T2 碰碰撞圆舞曲: each 「卡尔顿被击倒」 throws it at a random enemy of the twelve tiles around (3 tiles/s), then
//!   ATK × damage_scale arts every interval s for damage_duration; 【圆舞曲】 stacks (RES ignore per stack) from her 卡尔顿's
//!   damage and the collision ticks;
//! - S1: ATK × base_atk_scale × (1 + extra_atk_scale × n) on every enemy and 卡尔顿 of her range, n = the stored knock-outs;
//! - S2: ATK / ASPD / targets, 沉睡 rolls on her and her 卡尔顿's damage, every 沉睡 becomes 噩梦 (stun, wakes at 40 % of max
//!   HP taken: a 1.5 burst around it, and a 卡尔顿 on its tile at entry), 噩梦 targets first;
//! - S3: 3-21, splash 1.5 (and on her own 卡尔顿), 4 summons at the cast, extra summons on knock-outs, 90 % of each
//!   physical / arts hit she takes moves to the lowest-HP 卡尔顿 on the field (any 莫菲丝's) as 无来源 HP loss.
use super::batch_b::{grid_of_json, mods};
use super::{body_in_range, num, select_spec, skill_rec, talent_bb, trait_bb, up};
use crate::sim::attack::DmgOpts;
use crate::sim::content::{Kit, ProfileOv};
use crate::sim::hooks::{Ctx, Owner, SchedRef};
use crate::sim::queries::absolute_range_keys;
use crate::sim::skills::{SkillCtx, SkillSpec, Targeting, TrigEntry};
use crate::sim::status::StatusOpts;
use crate::sim::summons::SpawnOpts;
use crate::sim::unit::*;
use crate::sim::{Battle, COLS};
use serde_json::Value;
use std::cell::RefCell;
use std::rc::Rc;

const S1: &str = "skchr_morphs_1";
const S2: &str = "skchr_morphs_2";
const S3: &str = "skchr_morphs_3";
pub const KALTON: &str = "token_10073_morphs_ghost";
const STACK_KEY: &str = "morphs:stack";
const NIGHTMARE_KEY: &str = "morphs:nightmare";
/// Damage of S1 / S3 attacks on a 卡尔顿: its respawn is certain (T1 spawn_prob_morphs).
const SURE_TAG: &str = "morphs:sure";
/// 术语释义 噩梦 "受到相当于最大生命值40%的伤害时会惊醒" (no blackboard key).
const NIGHTMARE_WAKE: f64 = 0.4;
/// S2 wake burst "对其周围": no radius in the data [ASSUMED: 1.5, her other areas' radius].
const WAKE_RADIUS: f64 = 1.5;
/// S3 splash radius (PRTS 备注 "攻击溅射半径1.5").
const S3_SPLASH_RADIUS: f64 = 1.5;
/// T2 collision: PRTS "弹道飞行速度3.0"; "索敌范围为周围十二格" (Manhattan ≤ 2).
const CRASH_SPEED: f64 = 3.0;
const CRASH_REACH: i32 = 2;

fn bb_of(chess: &Value, id: &str) -> Value { skill_rec(chess, id).and_then(|r| r.get("bb").cloned()).unwrap_or(Value::Object(Default::default())) }
fn tile_key(r: i32, c: i32) -> i32 { r * COLS + c }
fn skill_on(b: &Battle, u: UId, id: &str) -> bool { b.units[u].skill.as_ref().map(|s| s.id == id && s.active).unwrap_or(false) }
/// list.sort((a, b) => a.hp - b.hp || aggroCmp(a, b)) (stable)
fn sort_hp_aggro(b: &mut Battle, list: &mut Vec<UId>) {
    let keys: Vec<(UId, f64, f64, f64)> = list.iter().map(|&u| { let t = b.units[u].s().taunt; let x = &b.units[u];
        (u, x.hp, if t.is_nan() { 0.0 } else { t }, if x.aggro_seq != 0 { x.aggro_seq as f64 } else { x.deploy_seq as f64 }) }).collect();
    let mut k = keys;
    k.sort_by(|p, q| crate::sim::queries::js_chain(&[p.1 - q.1, if p.2 != q.2 { q.2 - p.2 } else { q.3 - p.3 }]));
    *list = k.into_iter().map(|x| x.0).collect();
}
/// Her own attack range (no extra keys): the live grid behind her rangeKeys (queries.js _refreshRange liveRangeGrid: the
/// running skill's grid, or her own while it only selects, grown by the extend of the last refresh; her own grid before
/// the first refresh)
fn own_range(b: &Battle, u: UId) -> Vec<i32> {
    let x = &b.units[u];
    let own_grid = if x.range_grid.is_empty() { vec![(0.0, 0.0)] } else { x.range_grid.clone() };
    let (grid, ext) = match x.range_extend_seen {
        None => (own_grid, 0.0),
        Some((re, _)) => {
            let tg = x.skill.as_ref().filter(|s| s.active).and_then(|s| s.spec.as_ref().and_then(|sp| sp.targeting.clone()));
            match tg {
                Some(t) if t.show_own_range => (own_grid, re),
                Some(t) => (t.range_grid.clone().unwrap_or(own_grid), (if t.no_range_extend { 0.0 } else { re }) + t.range_extend),
                None => (own_grid, re),
            }
        }
    };
    absolute_range_keys(&grid, x.tile_r, x.tile_c, x.dir, ext)
}

#[derive(Default)]
struct St {
    ghosts: Vec<UId>, s1: f64,
    /// 【圆舞曲】 stacks of hers per enemy
    waltz: Vec<(UId, f64)>,
    /// T2's running damage series per enemy
    crash: Vec<(UId, SchedRef)>,
    /// 噩梦 entries: (enemy, taken, wake)
    nightmares: Vec<(UId, f64, f64)>,
}

struct M {
    max_cnt: f64, respawn_p: f64, sure_p: f64, crash_scale: f64, crash_every: f64, crash_dur: f64, pen_per: f64, pen_max: f64,
    trait_scale: f64, s1_max: f64,
    s2_cnt_add: f64, s3_cnt_add: f64, s3_spawn_prob: f64, wake_scale: f64,
    st: RefCell<St>,
}
type MRef = Rc<M>;

impl M {
    fn ghosts_up(&self, b: &Battle) -> Vec<UId> { self.st.borrow().ghosts.iter().copied().filter(|&g| up(b, g)).collect() }
    fn has_ghost(&self, g: UId) -> bool { self.st.borrow().ghosts.contains(&g) }
    /// The 卡尔顿 cap now: max_token_cnt + the running S2 / S3's talent@skill_token_cnt_add.
    fn cap_of(&self, b: &Battle, unit: UId) -> f64 {
        self.max_cnt + (if skill_on(b, unit, S2) { self.s2_cnt_add } else { 0.0 }) + (if skill_on(b, unit, S3) { self.s3_cnt_add } else { 0.0 })
    }
}
fn tile_free(b: &Battle, r: i32, c: i32) -> bool { b.grid.in_rect(r, c) && !b.is_reserved_tile(r, c) && b.grid.can_stand(r, c, false) }
/// Free low melee tiles of her range, those with an enemy first (死芒's selector [ASSUMED]); `avoid` = a tile to skip.
fn spawn_tiles(b: &Battle, unit: UId, avoid: Option<(i32, i32)>) -> Vec<(i32, i32)> {
    let mut free = vec![]; let mut with_enemy = vec![];
    for k in own_range(b, unit) {
        let (r, c) = (k.div_euclid(COLS), k % COLS);
        if avoid == Some((r, c)) { continue; }
        if !tile_free(b, r, c) { continue; }
        free.push((r, c));
        if b.enemies.iter().any(|&e| { let x = &b.units[e]; x.alive && !x.hidden && crate::jsmath::round(x.y) as i32 == r && crate::jsmath::round(x.x) as i32 == c }) { with_enemy.push((r, c)); }
    }
    if !with_enemy.is_empty() { with_enemy } else { free }
}
/// T1's stack on one 卡尔顿 not yet stacked (the lowest HP, then the higher 仇恨值); false when every one is.
fn stack_one(m: &MRef, b: &mut Battle, _unit: UId) -> bool {
    let mut list: Vec<UId> = m.ghosts_up(b).into_iter().filter(|&g| b.units[g].find_buff(STACK_KEY).is_none()).collect();
    sort_hp_aggro(b, &mut list);
    let g = match list.first() { Some(&g) => g, None => return false };
    let mut bs = BuffSpec::new(STACK_KEY); bs.mods = Some(mods(&[("blockCnt", 1.0)])); bs.persist = true; bs.allow_dead = true; bs.tags = vec!["talent".into()];
    b.add_buff(g, bs);
    true
}
/// One summon (T1's logic): a new 卡尔顿 on `hint` (a free melee tile — of her range unless `anywhere`) or a random tile
/// of her range; at the cap or with no tile, the stack instead.
fn summon(m: &MRef, b: &mut Battle, unit: UId, hint: Option<(i32, i32)>, anywhere: bool, avoid: Option<(i32, i32)>) -> Option<UId> {
    if !up(b, unit) { return None; }
    if (m.ghosts_up(b).len() as f64) < m.cap_of(b, unit) {
        let mut tile = hint.filter(|&(r, c)| tile_free(b, r, c) && (anywhere || own_range(b, unit).contains(&tile_key(r, c))));
        if tile.is_none() { let opts = spawn_tiles(b, unit, avoid); tile = b.rng.pick_idx(opts.len()).map(|i| opts[i]); }
        if let Some((r, c)) = tile {
            let dir = b.units[unit].dir;
            let g = b.spawn_token_with(unit, KALTON, r, c, SpawnOpts { kit: Some(ghost_kit(m.clone(), unit)), dir: Some(dir), any_source: true, ..Default::default() });
            if let Some(g) = g {
                let live: Vec<UId> = m.ghosts_up(b);
                let mut st = m.st.borrow_mut();
                st.ghosts = live; st.ghosts.push(g);
                return Some(g);
            }
        }
    }
    stack_one(m, b, unit);
    None
}
/// One 【圆舞曲】 of hers on `e`.
fn add_waltz(m: &MRef, e: UId) {
    let mut st = m.st.borrow_mut();
    let max = m.pen_max;
    match st.waltz.iter_mut().find(|x| x.0 == e) { Some(x) => x.1 = crate::jsmath::min(max, x.1 + 1.0), None => st.waltz.push((e, crate::jsmath::min(max, 1.0))) }
}
fn crash_drop(m: &MRef, e: UId, s: &SchedRef) {
    let mut st = m.st.borrow_mut();
    if let Some(i) = st.crash.iter().position(|x| x.0 == e && Rc::ptr_eq(&x.1, s)) { st.crash.remove(i); }
}
/// T2's damage series on `e` after a collision (a new one restarts it).
fn start_crash(m: &MRef, b: &mut Battle, unit: UId, e: UId) {
    if !up(b, unit) || !b.units[e].alive || !(m.crash_scale > 0.0) { return; }
    if let Some(old) = m.st.borrow().crash.iter().find(|x| x.0 == e).map(|x| x.1.clone()) { old.borrow_mut().cancelled = true; }
    let ticks = crate::jsmath::max(1.0, crate::jsmath::round(m.crash_dur / m.crash_every));
    let n = Rc::new(std::cell::Cell::new(0.0));
    let m2 = m.clone();
    let sc = b.every(m.crash_every, Rc::new(move |bt: &mut Battle, s: &SchedRef| {
        if !bt.units[e].alive || !up(bt, unit) { s.borrow_mut().cancelled = true; crash_drop(&m2, e, s); return; }
        n.set(n.get() + 1.0);
        let atk = bt.units[unit].s().atk;
        let d = bt.deal_damage(Some(unit), e, DmgOpts { amount: atk * m2.crash_scale, typ: "arts".into(), ignore_sleep: true, tags: vec!["talent".into(), "morphs:crash".into()], ..Default::default() });
        if d > 0.0 { add_waltz(&m2, e); }
        if n.get() >= ticks { s.borrow_mut().cancelled = true; crash_drop(&m2, e, s); }
    }), Owner::Unit(unit), false);
    let mut st = m.st.borrow_mut();
    match st.crash.iter_mut().find(|x| x.0 == e) { Some(x) => x.1 = sc, None => st.crash.push((e, sc)) }
}
/// T2's collision from (x, y) on tile (r, c): a random enemy of the twelve tiles around it.
fn crash(m: &MRef, b: &mut Battle, unit: UId, x: f64, y: f64, r: i32, c: i32) {
    if !up(b, unit) || !(m.crash_scale > 0.0) { return; }
    let mut keys = vec![];
    for dr in -CRASH_REACH..=CRASH_REACH {
        for dc in -CRASH_REACH..=CRASH_REACH {
            if dr.abs() + dc.abs() > CRASH_REACH || !b.grid.in_rect(r + dr, c + dc) { continue; }
            keys.push(tile_key(r + dr, c + dc));
        }
    }
    let mut rule = b.units[unit].profile.as_ref().map(|p| p.rule()).unwrap_or_default();
    rule.can_hit_fly = true; rule.hit_sleep = true;
    let list = b.enemies_in_keys(&keys, Some(unit), Some(rule));
    let e = match b.rng.pick_idx(list.len()) { Some(i) => list[i], None => return };
    let m2 = m.clone();
    b.add_projectile(crate::sim::projectiles::ProjSpec { from: unit, from_xy: Some((x, y)), target: e, speed: CRASH_SPEED, source: Some(unit), hit_dead: false, visual: "bolt",
        on_hit: Rc::new(move |bt: &mut Battle, t: Option<UId>, _x: f64, _y: f64| { if let Some(t) = t { if bt.units[t].alive { start_crash(&m2, bt, unit, t); } } }) });
}
/// 「卡尔顿被击倒」 (a knock-out, a respawn or a stack lost) of `g`, hers: T2's collision, S1's 【击倒的卡尔顿】, S3's extra summon.
fn knocked(m: &MRef, b: &mut Battle, unit: UId, g: UId) {
    if !up(b, unit) { return; }
    if b.units[unit].skill.as_ref().map(|s| s.id == S1).unwrap_or(false) { let mut st = m.st.borrow_mut(); st.s1 = crate::jsmath::min(m.s1_max, st.s1 + 1.0); }
    // its position at the knock-out
    let (x, y) = (b.units[g].x, b.units[g].y);
    let (r, c) = (crate::jsmath::round(y) as i32, crate::jsmath::round(x) as i32);
    let m2 = m.clone();
    b.after(0.0, Rc::new(move |bt: &mut Battle, _s: &SchedRef| {
        if !up(bt, unit) { return; }
        crash(&m2, bt, unit, x, y, r, c);
        let p = m2.s3_spawn_prob;
        if skill_on(bt, unit, S3) && p > 0.0 && bt.rng.chance(p) { summon(&m2, bt, unit, None, false, Some((r, c))); }
    }), Owner::Unit(unit), false);
}
/// 卡尔顿 kit: 禁疗; its respawn / stack loss on a lethal hit (the knock-out itself: T1's death hook).
fn ghost_kit(m: MRef, owner: UId) -> Kit {
    Kit { skill: None, talents: vec![], trait_: None, generic: false, from_tokens: false,
        install: Some(Rc::new(move |bt: &mut Battle, me: UId| {
            let mut bs = BuffSpec::new("morphs:healFree"); bs.flags = Some(Flags::of(&["noHeal", "healFree"])); bs.persist = true; bs.allow_dead = true;
            bt.add_buff(me, bs);
            let m = m.clone();
            bt.on("fatal", Rc::new(move |b2: &mut Battle, c: &mut Ctx| {
                if c.unit != Some(me) || crate::jsv::truthy(c.extra.get("prevented")) { return; }
                let sure = c.info.as_ref().map(|d| d.borrow().tags.iter().any(|t| t == SURE_TAG)).unwrap_or(false);
                let p = if sure { m.sure_p } else { m.respawn_p };
                if p >= 1.0 || (p > 0.0 && b2.rng.chance(p)) {
                    c.extra.insert("prevented".into(), true.into());
                    let mh = b2.units[me].s().max_hp; b2.units[me].hp = mh;
                    knocked(&m, b2, owner, me);
                } else if b2.units[me].find_buff(STACK_KEY).is_some() {
                    c.extra.insert("prevented".into(), true.into());
                    b2.remove_buff_key(me, STACK_KEY);
                    let mh = b2.units[me].s().max_hp; b2.units[me].hp = mh;
                    knocked(&m, b2, owner, me);
                }
            }), -20.0, Owner::Unit(me), false);
        })) }
}
/// S2's 噩梦 on `e` for `duration` s (whoever's 沉睡 it replaces), owned by `unit`.
fn enter_nightmare(m: &MRef, b: &mut Battle, unit: UId, e: UId, duration: f64) {
    let mut bs = BuffSpec::new(NIGHTMARE_KEY); bs.duration = Some(duration); bs.flags = Some(Flags::of(&["stun"])); bs.tags = vec!["skill".into()];
    b.add_buff(e, bs);
    let wake = b.units[e].s().max_hp * NIGHTMARE_WAKE;
    { let mut st = m.st.borrow_mut(); match st.nightmares.iter_mut().find(|x| x.0 == e) { Some(x) => { x.1 = 0.0; x.2 = wake; } None => st.nightmares.push((e, 0.0, wake)) } }
    let tile = (crate::jsmath::round(b.units[e].y) as i32, crate::jsmath::round(b.units[e].x) as i32);
    let m2 = m.clone();
    b.after(0.0, Rc::new(move |bt: &mut Battle, _s: &SchedRef| { summon(&m2, bt, unit, Some(tile), true, None); }), Owner::Unit(unit), false);
}
fn nightmare_drop(m: &MRef, e: UId) { let mut st = m.st.borrow_mut(); if let Some(i) = st.nightmares.iter().position(|x| x.0 == e) { st.nightmares.remove(i); } }
/// 惊醒: the 噩梦 ends; her burst around it on the next timer pass (not inside the damage that woke it).
fn wake(m: &MRef, b: &mut Battle, unit: UId, e: UId) {
    nightmare_drop(m, e);
    b.remove_buff_key(e, NIGHTMARE_KEY);
    let (x, y) = (b.units[e].x, b.units[e].y);
    let scale = m.wake_scale;
    b.after(0.0, Rc::new(move |bt: &mut Battle, _s: &SchedRef| {
        if !up(bt, unit) { return; }
        let amount = { let s = bt.units[unit].s(); s.atk * scale * s.atk_scale_mul };
        for v in bt.foes_in_radius(x, y, WAKE_RADIUS, true) {
            if bt.units[v].alive { bt.deal_damage(Some(unit), v, DmgOpts { amount, typ: "arts".into(), is_skill: true, tags: vec!["skill".into(), "morphs:wake".into()], ..Default::default() }); }
        }
    }), Owner::Unit(unit), false);
}

pub fn morphs(b: &mut Battle, u: UId) -> Kit {
    let chess = b.units[u].def.op().raw.clone();
    let (t0, t1) = (talent_bb(&chess, 0), talent_bb(&chess, 1));
    let (b1, b2, b3) = (bb_of(&chess, S1), bb_of(&chess, S2), bb_of(&chess, S3));
    let (s1r, s3r) = (skill_rec(&chess, S1), skill_rec(&chess, S3));
    let m: MRef = Rc::new(M {
        max_cnt: crate::jsmath::max(0.0, num(t0.get("max_token_cnt"), 4.0).floor()),
        respawn_p: num(t0.get("spawn_prob"), 0.0), sure_p: num(t0.get("spawn_prob_morphs"), 1.0),
        crash_scale: num(t1.get("damage_scale"), 0.0), crash_every: num(t1.get("interval"), 0.1), crash_dur: num(t1.get("damage_duration"), 0.5),
        pen_per: num(t1.get("pen_per_stack"), 0.0), pen_max: crate::jsmath::max(0.0, num(t1.get("morphs_t_2[penetrate].max_stack_cnt"), 18.0).floor()),
        trait_scale: num(trait_bb(&chess).get("atk_scale"), 1.0),
        s1_max: crate::jsmath::max(0.0, num(b1.get("max_stack_cnt"), 5.0).floor()),
        s2_cnt_add: num(b2.get("talent@skill_token_cnt_add"), 0.0), s3_cnt_add: num(b3.get("talent@skill_token_cnt_add"), 0.0),
        s3_spawn_prob: num(b3.get("talent@skill_spawn_prob"), 0.0), wake_scale: num(b2.get("attack@wake_atk_scale"), 0.0),
        st: RefCell::new(St::default()),
    });

    let s1 = { let m = m.clone(); let (base, extra) = (num(b1.get("base_atk_scale"), 0.0), num(b1.get("extra_atk_scale"), 0.0));
        SkillSpec { kind: Some(if num(s1r.as_ref().and_then(|r| r.get("maxChargeTime")), 1.0) > 1.0 { "charges" } else { "instant" }.into()),
            on_start: Some(Rc::new(move |bt: &mut Battle, c: &mut SkillCtx| {
                let unit = c.unit;
                let n = m.st.borrow().s1;
                let amount = { let s = bt.units[unit].s(); s.atk * base * (1.0 + extra * n) * s.atk_scale_mul };
                m.st.borrow_mut().s1 = 0.0;
                let keys = own_range(bt, unit);
                let mut rule = bt.units[unit].profile.as_ref().map(|p| p.rule()).unwrap_or_default(); rule.hit_sleep = true;
                for e in bt.enemies_in_keys(&keys, Some(unit), Some(rule)) {
                    if bt.units[e].alive { bt.deal_damage(Some(unit), e, DmgOpts { amount, typ: "arts".into(), is_skill: true, ignore_sleep: true, tags: vec!["skill".into(), "morphs:s1".into()], ..Default::default() }); }
                }
                for g in m.ghosts_up(bt) {
                    let k = tile_key(bt.units[g].tile_r, bt.units[g].tile_c);
                    if keys.contains(&k) { bt.deal_damage(Some(unit), g, DmgOpts { amount, typ: "arts".into(), is_skill: true, tags: vec!["skill".into(), SURE_TAG.into()], ..Default::default() }); }
                }
            })), ..Default::default() } };
    let s2 = SkillSpec { kind: Some("duration".into()), mods: Some(mods(&[("atkPct", num(b2.get("atk"), 0.0)), ("aspd", num(b2.get("attack_speed"), 0.0))])),
        targeting: Some(Targeting { max_targets: Some(crate::jsmath::max(1.0, num(b2.get("attack@max_target"), 4.0).floor())), ..Default::default() }), ..Default::default() };
    let hit_sleep0: Rc<RefCell<Option<bool>>> = Rc::new(RefCell::new(None));
    let s3 = { let (m1, m2) = (m.clone(), m.clone()); let (h1, h2) = (hit_sleep0.clone(), hit_sleep0.clone());
        let atk_scale = num(b3.get("attack@atk_scale"), 1.0); let splash = num(b3.get("attack@splash_atk_scale"), 0.0);
        let cnt = crate::jsmath::max(0.0, num(b3.get("spawn_cnt_start"), 0.0).floor());
        SkillSpec { kind: Some("duration".into()), mods: Some(mods(&[("atkPct", num(b3.get("atk"), 0.0))])),
            targeting: Some(Targeting { range_grid: grid_of_json(s3r.as_ref().and_then(|r| r.get("rangeGrid")).filter(|v| !v.is_null())), max_targets: Some(crate::jsmath::max(1.0, num(b3.get("attack@max_target"), 2.0).floor())), ..Default::default() }),
            attack: Some(ProfileOv { atk_scale: Some(atk_scale), splash_radius: Some(S3_SPLASH_RADIUS),
                // the engine's splash is atk × atkScale × splashScale: attack@splash_atk_scale of ATK
                splash_scale: Some(splash / atk_scale), hit_sleep: Some(true),
                on_hit: Some(Rc::new(move |bt: &mut Battle, c: &mut SkillCtx| {
                    // the independent splash on her own 卡尔顿 (中点判定)
                    let unit = c.unit; let (x, y) = (c.x, c.y);
                    let amount = { let s = bt.units[unit].s(); s.atk * splash * s.atk_scale_mul };
                    for g in m1.ghosts_up(bt) {
                        if crate::detmath::hypot(bt.units[g].x - x, bt.units[g].y - y) <= S3_SPLASH_RADIUS + 1e-9 {
                            bt.deal_damage(Some(unit), g, DmgOpts { amount, typ: "arts".into(), is_attack: true, is_splash: true, is_skill: true, tags: vec!["skill".into(), SURE_TAG.into()], ..Default::default() });
                        }
                    }
                })), ..Default::default() }),
            on_start: Some(Rc::new(move |bt: &mut Battle, c: &mut SkillCtx| {
                let unit = c.unit;
                // "可以攻击沉睡的敌人": its attacks reach sleepers while it runs (an in-place edit of her profile)
                if h1.borrow().is_none() { *h1.borrow_mut() = Some(bt.units[unit].profile.as_ref().map(|p| p.hit_sleep).unwrap_or(false)); }
                set_hit_sleep(bt, unit, true);
                let mut i = 0.0;
                while i < cnt { summon(&m2, bt, unit, None, false, None); i += 1.0; }
            })),
            on_end: Some(Rc::new(move |bt: &mut Battle, c: &mut SkillCtx| { let v = h2.borrow().unwrap_or(false); set_hit_sleep(bt, c.unit, v); })),
            ..Default::default() } };
    let skill = select_spec(b, u, None, vec![(S1, s1), (S2, s2), (S3, s3)]);

    let (mt1, mt2, mi) = (m.clone(), m.clone(), m.clone());
    Kit {
        skill,
        talents: vec![
            Rc::new(move |bt: &mut Battle, unit: UId| {
                // 卡尔顿一箩筐: a knock-out on her range ⇒ a summon (its tile first)
                let m = mt1.clone();
                bt.on("death", Rc::new(move |b2: &mut Battle, c: &mut Ctx| {
                    let e = match c.unit { Some(e) => e, None => return };
                    if b2.units[e].side != Side::Enemy || c.reason.as_deref() != Some("killed") || !up(b2, unit) { return; }
                    let keys = own_range(b2, unit);
                    if !body_in_range(b2, e, &keys) { return; }
                    let tile = (crate::jsmath::round(b2.units[e].y) as i32, crate::jsmath::round(b2.units[e].x) as i32);
                    let m2 = m.clone();
                    b2.after(0.0, Rc::new(move |b3: &mut Battle, _s: &SchedRef| { summon(&m2, b3, unit, Some(tile), false, None); }), Owner::Unit(unit), false);
                }), 0.0, Owner::Unit(unit), false);
                // a 卡尔顿 of hers knocked out (no respawn, no stack left); her 卡尔顿 leave with her
                let m = mt1.clone();
                bt.on("death", Rc::new(move |b2: &mut Battle, c: &mut Ctx| {
                    if c.unit == Some(unit) {
                        for g in m.ghosts_up(b2) { b2.retreat(g, "expired", true, false); }
                        return;
                    }
                    if let Some(g) = c.unit { if c.reason.as_deref() == Some("killed") && m.has_ghost(g) { knocked(&m, b2, unit, g); } }
                }), 0.0, Owner::Unit(unit), false);
            }),
            Rc::new(move |bt: &mut Battle, unit: UId| {
                // 碰碰撞圆舞曲: her 卡尔顿's damage gives 【圆舞曲】; her damage ignores pen_per_stack RES per stack; SOC-X ×atk_scale
                // on an enemy her 卡尔顿 blocks
                let m = mt2.clone();
                bt.on("damaged", Rc::new(move |b2: &mut Battle, c: &mut Ctx| {
                    let e = match c.target { Some(e) => e, None => return };
                    if b2.units[e].side != Side::Enemy { return; }
                    match c.source { Some(s) if m.has_ghost(s) => add_waltz(&m, e), _ => {} }
                }), 0.0, Owner::Unit(unit), false);
                let m = mt2.clone();
                bt.on("hit", Rc::new(move |b2: &mut Battle, c: &mut Ctx| {
                    let e = match c.target { Some(e) => e, None => return };
                    if c.source != Some(unit) || b2.units[e].side != Side::Enemy { return; }
                    let d = match c.info.clone() { Some(d) => d, None => return };
                    if m.trait_scale != 1.0 { if let Some(bl) = b2.units[e].blocked_by { if m.has_ghost(bl) { d.borrow_mut().amount *= m.trait_scale; } } }
                    let n = m.st.borrow().waltz.iter().find(|x| x.0 == e).map(|x| x.1).unwrap_or(0.0);
                    if n > 0.0 && m.pen_per > 0.0 { let mut x = d.borrow_mut(); x.res_ignore_flat = (if x.res_ignore_flat != 0.0 && !x.res_ignore_flat.is_nan() { x.res_ignore_flat } else { 0.0 }) + m.pen_per * n; }
                }), 0.0, Owner::Unit(unit), false);
            }),
        ],
        install: Some(Rc::new(move |bt: &mut Battle, unit: UId| {
            let m = mi.clone();
            let sid = bt.units[unit].skill.as_ref().map(|s| s.id.clone()).unwrap_or_default();
            // trait: the enemies her 卡尔顿 block are her targets too (as 死芒)
            let blocked_keys = { let m = m.clone(); Rc::new(move |b2: &Battle| -> Vec<i32> {
                if !up(b2, unit) { return vec![]; }
                let mut keys: Vec<i32> = vec![];
                for g in m.ghosts_up(b2) {
                    for &e in &b2.units[g].blocking {
                        let x = &b2.units[e];
                        if x.alive && x.blocked_by == Some(g) { keys.push(tile_key(crate::jsmath::round(x.y) as i32, crate::jsmath::round(x.x) as i32)); }
                    }
                }
                let mut uniq: Vec<i32> = vec![];
                for k in keys { if !uniq.contains(&k) { uniq.push(k); } }
                uniq.sort();
                uniq
            }) };
            if sid == S1 || sid == S2 {
                let bk = blocked_keys.clone();
                bt.skill_add_trigger_range(unit, Rc::new(move |b2: &mut Battle, x: UId| {
                    let rule = b2.units[x].profile.as_ref().map(|p| p.rule()).unwrap_or_default();
                    vec![TrigEntry::Prof(bk(b2), rule)]
                }), true);
            }
            { let bk = blocked_keys.clone();
              bt.on("tick", Rc::new(move |b2: &mut Battle, _c: &mut Ctx| {
                if !up(b2, unit) { return; }
                let uniq = bk(b2);
                let cur: Vec<i32> = b2.units[unit].mem.get("_extraRangeKeys").and_then(|x| x.as_array()).map(|a| a.iter().map(|k| k.as_i64().unwrap() as i32).collect()).unwrap_or_default();
                if uniq == cur { return; }
                b2.set_extra_range(unit, if uniq.is_empty() { None } else { Some(uniq) });
              }), 0.0, Owner::Unit(unit), false); }
            if sid == S2 {
                // her and her 卡尔顿's damage: attack@sleep_prob 沉睡
                let (prob, dur) = (num(b2.get("attack@sleep_prob"), 0.0), num(b2.get("attack@sleep"), 0.0));
                { let m = m.clone();
                  bt.on("damaged", Rc::new(move |b3: &mut Battle, c: &mut Ctx| {
                    let e = match c.target { Some(e) => e, None => return };
                    if !skill_on(b3, unit, S2) || !(prob > 0.0) || !(c.amount > 0.0) || b3.units[e].side != Side::Enemy || !b3.units[e].alive { return; }
                    if c.source != Some(unit) && !c.source.map(|s| m.has_ghost(s)).unwrap_or(false) { return; }
                    if b3.rng.chance(prob) { b3.apply_status(e, "sleep", StatusOpts { duration: Some(dur), source: Some(unit), ..Default::default() }); }
                  }), 0.0, Owner::Unit(unit), false); }
                // while it runs, every enemy's 沉睡 becomes 噩梦 (one 噩梦 at a time)
                { let m = m.clone();
                  bt.on("statusApplied", Rc::new(move |b3: &mut Battle, c: &mut Ctx| {
                    let e = match c.target { Some(e) => e, None => return };
                    if c.status.as_deref() != Some("sleep") || b3.units[e].side != Side::Enemy || !skill_on(b3, unit, S2) || crate::jsv::truthy(c.extra.get("morphsNightmare")) { return; }
                    c.extra.insert("morphsNightmare".into(), true.into());
                    let fresh = b3.units[e].find_buff(NIGHTMARE_KEY).is_none();
                    b3.remove_buff_key(e, "sleep");
                    if fresh && b3.units[e].alive { enter_nightmare(&m, b3, unit, e, c.duration); }
                  }), 0.0, Owner::Unit(unit), false); }
                // the damage taken in 噩梦 (from its entry's max HP) wakes it
                { let m = m.clone();
                  bt.on("damaged", Rc::new(move |b3: &mut Battle, c: &mut Ctx| {
                    let e = match c.target { Some(e) => e, None => return };
                    let n = m.st.borrow().nightmares.iter().find(|x| x.0 == e).map(|x| (x.1, x.2));
                    let (taken, wk) = match n { Some(n) => n, None => return };
                    if !b3.units[e].alive || b3.units[e].find_buff(NIGHTMARE_KEY).is_none() { nightmare_drop(&m, e); return; }
                    let fl = b3.units[e].s().flags;
                    let add = if fl.has("hitCount") || fl.has("hitCountArts") { if c.amount > 0.0 { 1.0 } else { 0.0 } } else { crate::jsmath::max(0.0, if c.amount.is_nan() { 0.0 } else { c.amount }) };
                    let taken = taken + add;
                    { let mut st = m.st.borrow_mut(); if let Some(x) = st.nightmares.iter_mut().find(|x| x.0 == e) { x.1 = taken; } }
                    if taken + 1e-9 >= wk { wake(&m, b3, unit, e); }
                  }), -2000.0, Owner::Unit(unit), false); }
                // she attacks the enemies in 噩梦 first
                let max = crate::jsmath::max(1.0, num(b2.get("attack@max_target"), 4.0).floor()) as usize;
                bt.on("beforeAttack", Rc::new(move |b3: &mut Battle, c: &mut Ctx| {
                    if c.attacker != Some(unit) || !skill_on(b3, unit, S2) { return; }
                    // ctx.profile: the attack's (effective) profile
                    let prof = crate::sim::ai::effective_profile(b3, unit);
                    let keys = b3.units[unit].range_keys.clone();
                    let mut nm: Vec<UId> = b3.enemies_in_keys(&keys, Some(unit), Some(prof.rule())).into_iter().filter(|&e| b3.units[e].find_buff(NIGHTMARE_KEY).is_some()).collect();
                    if nm.is_empty() { return; }
                    b3.sort_enemy_targets(unit, &mut nm, prof.priority.as_deref());
                    let mut out = nm.clone();
                    for &t in &c.targets { if !nm.contains(&t) { out.push(t); } }
                    out.truncate(max);
                    c.targets = out;
                }), 0.0, Owner::Unit(unit), false);
            }
            if sid == S3 {
                // 90 % of a physical / arts damage instance she takes → the lowest-HP 卡尔顿 on the field (any 莫菲丝's), 无来源 HP loss
                let res = num(b3.get("damage_morphs_resistance"), 0.0);
                let ghost_scale = num(b3.get("damage_ghost_scale"), res);
                bt.on("hpDamage", Rc::new(move |b3: &mut Battle, c: &mut Ctx| {
                    if c.target != Some(unit) || !(c.amount > 0.0) || !skill_on(b3, unit, S3) || !(res > 0.0) { return; }
                    let dmg = match c.info.clone() { Some(d) => d, None => return };
                    let typ = dmg.borrow().typ.clone();
                    if typ != "phys" && typ != "arts" { return; }
                    let mut list: Vec<UId> = b3.ally_units.iter().copied().filter(|&g| up(b3, g) && b3.units[g].def_id == KALTON).collect();
                    sort_hp_aggro(b3, &mut list);
                    let g = match list.first() { Some(&g) => g, None => return };
                    let origin = dmg.clone();
                    crate::sim::attack::reserve_transfer(c, res, "morphs:transfer", Rc::new(move |b4: &mut Battle, amount: f64, tags: &[String]| {
                        let o = origin.borrow().clone();
                        b4.deal_hp_lose_from(g, amount * ghost_scale / res, None, tags.to_vec(), true, false, Some(&o));
                    }));
                }), -4000.0, Owner::Unit(unit), false);
            }
        })),
        trait_: None,
        generic: false,
        from_tokens: false,
    }
}
/// unit.profile.hitSleep = v: an in-place edit (the profile keeps its identity)
fn set_hit_sleep(b: &mut Battle, u: UId, v: bool) {
    if let Some(p0) = b.units[u].profile.as_ref() { if p0.hit_sleep != v { let mut p = (**p0).clone(); p.hit_sleep = v; b.units[u].profile = Some(Rc::new(p)); } }
}
