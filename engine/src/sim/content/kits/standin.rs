//! 规程 V3_1_1 补位. Bind the selected skill, never the replaced chess's loadout.
//! Values come from the composed standIn definition (including elite modules).
use super::{
    allies_for, body_in_range, enemies_in_grid, install_aura, install_lord_arts_addition,
    module_bb, num, stat_buff, talent_bb, toggle_buff, up,
};
use crate::sim::attack::DmgOpts;
use crate::sim::content::{Kit, ProfileOv};
use crate::sim::hooks::Owner;

use crate::sim::skills::{SkillSpec, Targeting};
use crate::sim::status::StatusOpts;
use crate::sim::unit::*;
use crate::sim::Battle;
use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    rc::Rc,
};

fn active(b: &Battle, u: UId) -> bool {
    up(b, u) && b.units[u].skill.as_ref().is_some_and(|s| s.active)
}

fn adjacent(b: &Battle, u: UId, a: UId) -> bool {
    let (x, y) = (&b.units[u], &b.units[a]);
    (x.tile_r - y.tile_r).abs() + (x.tile_c - y.tile_c).abs() == 1
}

fn deal(b: &mut Battle, u: UId, e: UId, scale: f64, typ: &str, tag: &str, pen: f64) {
    let amount = b.units[u].s().atk * scale;
    b.deal_damage(
        Some(u),
        e,
        DmgOpts {
            amount,
            typ: typ.into(),
            is_skill: true,
            tags: vec!["skill".into(), tag.into()],
            def_ignore_pct: pen,
            ..Default::default()
        },
    );
}

fn dp(b: &mut Battle, u: UId, amount: f64) {
    let id = b.units[u].owner_id.clone();
    b.add_dp(id.as_deref(), amount);
}

fn reset_stacks(b: &mut Battle, u: UId) {
    b.remove_buff_key(u, "acguad:stack");
}

fn aura(b: &mut Battle, u: UId, fragile: f64, weaken: f64) {
    for e in enemies_in_grid(b, u, None, 0, None, true, false) {
        for (k, v) in [("fragile", fragile), ("weaken", weaken)] {
            if v > 0. {
                b.apply_status(
                    e,
                    k,
                    StatusOpts {
                        duration: Some(0.4),
                        value: Some(v),
                        source: Some(u),
                        ..Default::default()
                    },
                );
            }
        }
    }
}

pub fn kit(b: &mut Battle, u: UId, key: &str) -> Kit {
    let d = b.units[u].def.op_rc();
    let rec = d.skill.as_ref().expect("named stand-in skill");
    let (t0, t1) = (talent_bb(&d.raw, 0), talent_bb(&d.raw, 1));
    let module = module_bb(&d.raw);
    let sb = |k: &str| num(rec.bb.get(k), 0.);
    let first = |k: &str| num(t0.get(k), 0.);
    let second = |k: &str| num(t1.get(k), 0.);
    let md = |k: &str| num(d.trait_bb.get(k), 0.);
    let mut sk = SkillSpec {
        kind: Some("duration".into()),
        ..Default::default()
    };
    let mut kit = Kit::default();
    let mut target = Targeting {
        range_grid: rec.range_grid.clone(),
        ..Default::default()
    };
    if sb("attack@max_target") > 0. {
        target.max_targets = Some(sb("attack@max_target"));
    }
    if target.range_grid.is_some() || target.max_targets.is_some() {
        sk.targeting = Some(target);
    }
    match (key, rec.id.as_str()) {
        ("char_612_accast", "skchr_accast_3") => {
            let (scale, pen, bonus) = (
                sb("atk_scale_aoe"),
                first("magic_resist_penetrate_fixed"),
                second("atk"),
            );
            kit.trait_ = Some(ProfileOv {
                splash_radius: Some(md("attack@projectile_range")),
                ..Default::default()
            });
            sk.mods = Some(vec![("aspd".into(), sb("attack_speed"))]);
            sk.attack = Some(ProfileOv {
                splash_radius: Some(sb("attack@projectile_range")),
                ..Default::default()
            });
            sk.on_start = Some(Rc::new(move |bt, c| {
                for e in enemies_in_grid(bt, c.unit, None, 0, None, true, false) {
                    deal(bt, c.unit, e, scale, "arts", "accast:aoe", 0.);
                }
            }));
            let chess = d.raw.clone();
            kit.install = Some(Rc::new(move |bt, i| {
                stat_buff(bt, i, "accast:res", vec![("resIgnoreFlat".into(), pen)]);
                install_aura(
                    bt,
                    i,
                    "accast:caster",
                    bonus,
                    0.25,
                    Rc::new(move |b, a| {
                        b.units[a].kind == Kind::Op
                            && b.units[a].def.op().profession == "CASTER"
                            && (i == a || adjacent(b, i, a))
                    }),
                    vec![("atkPct".into(), bonus)],
                );
                super::t5x::module_range_up(bt, i, &chess);
            }));
        }
        ("char_617_sharp2", "skchr_sharp2_1") => {
            let (atk, dodge, cnt, speed) = (
                first("atk"),
                first("prob"),
                second("cnt") as usize,
                second("attack_speed"),
            );
            let magic = num(module.get("magic_atk_scale"), 0.);
            sk.mods = Some(vec![
                ("atkPct".into(), sb("atk")),
                ("aspd".into(), sb("attack_speed")),
            ]);
            sk.attack = Some(ProfileOv {
                dmg_mul_fn: Some(Rc::new(|_, _, _| 1.)),
                ..Default::default()
            });
            kit.install = Some(Rc::new(move |bt, i| {
                stat_buff(
                    bt,
                    i,
                    "sharp2:t1",
                    vec![("atkPct".into(), atk), ("dodgeArts".into(), dodge)],
                );
                toggle_buff(
                    bt,
                    i,
                    "sharp2:t2",
                    Rc::new(move |b, u| {
                        enemies_in_grid(b, u, None, 0, None, true, false).len() >= cnt
                    }),
                    vec![("aspd".into(), speed)],
                );
                if magic > 0. {
                    install_lord_arts_addition(bt, i, magic);
                }
            }));
        }
        ("char_609_acguad", "skchr_acguad_3") => {
            let (atk, dodge, delay, speed) = (
                first("atk"),
                first("prob"),
                second("interval"),
                second("attack_speed"),
            );
            let (scale, layer, cap) = (
                md("atk_scale"),
                sb("atk_each_stack"),
                sb("max_atk_stack_cnt"),
            );
            if scale > 0. {
                kit.trait_ = Some(ProfileOv {
                    dmg_mul_fn: Some(Rc::new(move |b, _, e| {
                        if b.units[e].blocked_by.is_some() {
                            scale
                        } else {
                            1.
                        }
                    })),
                    ..Default::default()
                });
            }
            sk.mods = Some(vec![("atkPct".into(), sb("atk"))]);
            sk.on_end = Some(Rc::new(|b, c| reset_stacks(b, c.unit)));
            kit.install = Some(Rc::new(move |bt, i| {
                stat_buff(
                    bt,
                    i,
                    "acguad:t1",
                    vec![("atkPct".into(), atk), ("dodgePhys".into(), dodge)],
                );
                toggle_buff(
                    bt,
                    i,
                    "acguad:t2",
                    Rc::new(move |b, u| b.time - b.units[u].deployed_at + 1e-8 >= delay),
                    vec![("aspd".into(), speed)],
                );
                bt.on(
                    "fatal",
                    Rc::new(move |b, c| {
                        if c.unit == Some(i) && active(b, i) {
                            c.extra.insert("prevented".into(), true.into());
                        }
                    }),
                    -100.,
                    Owner::Unit(i),
                    false,
                );
                let last = Cell::new(None);
                bt.on(
                    "beforeAttack",
                    Rc::new(move |b, c| {
                        if c.attacker != Some(i) || !active(b, i) {
                            return;
                        }
                        let Some(&e) = c.targets.first() else { return };
                        if last.replace(Some(e)) != Some(e) {
                            reset_stacks(b, i);
                        }
                        let mut bs = BuffSpec::new("acguad:stack");
                        bs.refresh = Some(Refresh::Stack);
                        bs.max_stacks = Some(cap);
                        bs.mods = Some(vec![("atkPct".into(), layer)]);
                        b.add_buff(i, bs);
                    }),
                    -100.,
                    Owner::Unit(i),
                    false,
                );
            }));
        }
        ("char_610_acfend", "skchr_acfend_3") => {
            let (def, extra, low, aspd, block) = (
                first("def"),
                first("acfend_t_1[extra].def"),
                first("hp_ratio"),
                second("attack_speed"),
                md("def"),
            );
            let scale = sb("atk_scale");
            sk.mods = Some(vec![
                ("defPct".into(), sb("def")),
                ("blockCnt".into(), sb("block_cnt")),
            ]);
            let elapsed = Rc::new(Cell::new(0.));
            let reset = elapsed.clone();
            sk.on_start = Some(Rc::new(move |_, _| reset.set(0.)));
            sk.on_tick = Some(Rc::new(move |bt, c| {
                let t = elapsed.get() + c.dt;
                if t + 1e-8 < 1. {
                    elapsed.set(t);
                    return;
                }
                elapsed.set(t - 1.);
                for e in bt.units[c.unit].blocking.clone() {
                    if bt.units[e].alive && bt.units[e].blocked_by == Some(c.unit) {
                        deal(bt, c.unit, e, scale, "arts", "acfend:stress", 0.);
                    }
                }
            }));
            kit.install = Some(Rc::new(move |bt, i| {
                stat_buff(bt, i, "acfend:def", vec![("defPct".into(), def)]);
                if block > 0. {
                    toggle_buff(
                        bt,
                        i,
                        "acfend:module",
                        Rc::new(|b, u| !b.units[u].blocking.is_empty()),
                        vec![("defPct".into(), block)],
                    );
                }
                bt.every(
                    0.1,
                    Rc::new(move |b, _| {
                        if !up(b, i) {
                            return;
                        }
                        let want = b.units[i].hp_ratio() < low - 1e-9;
                        if want && b.units[i].find_buff("acfend:extra").is_none() {
                            let mut bs = BuffSpec::new("acfend:extra");
                            bs.mods = Some(vec![("defPct".into(), extra)]);
                            b.add_buff(i, bs);
                        } else if !want {
                            b.remove_buff_key(i, "acfend:extra");
                        }
                        for e in b.units[i].blocking.clone() {
                            if b.units[e].blocked_by != Some(i)
                                || b.units[e].find_buff("acfend:feedback").is_some()
                            {
                                continue;
                            }
                            let mut bs = BuffSpec::new("acfend:feedback");
                            bs.interval = 0.1;
                            bs.mods = Some(vec![("aspd".into(), aspd)]);
                            bs.on_tick = Some(Rc::new(|b, t, _, _| {
                                if b.units[t].blocked_by.is_none() {
                                    b.remove_buff_key(t, "acfend:feedback");
                                }
                            }));
                            b.add_buff(e, bs);
                        }
                    }),
                    Owner::Unit(i),
                    false,
                );
            }));
        }

        ("char_613_acmedc", "skchr_acmedc_3") => {
            let (scale, limit) = (md("heal_scale"), md("hp_ratio"));
            let (gospel, install) = super::super::misc::touch_gospel(rec);
            sk = gospel;
            kit.talents = super::super::misc::map_char_talents(&d);
            kit.install = Some(Rc::new(move |bt, i| {
                install(bt, i);
                if scale > 0. && limit > 0. {
                    bt.on(
                        "heal",
                        Rc::new(move |b, c| {
                            if c.source == Some(i)
                                && !c.extra.contains_key("regen")
                                && c.target
                                    .is_some_and(|t| b.units[t].hp_ratio() < limit - 1e-9)
                            {
                                c.amount *= scale;
                            }
                        }),
                        10.,
                        Owner::Unit(i),
                        false,
                    );
                }
            }));
        }
        ("char_611_acnipe", "skchr_acnipe_3") => {
            let (crit, p, delay, regen) = (
                first("atk_scale"),
                first("prob"),
                second("delay"),
                second("sp_recovery_per_sec"),
            );
            let (boost, ratio, extra, air) = (
                sb("talent@prob"),
                sb("attack@hp_ratio"),
                sb("attack@atk_scale_extra"),
                md("atk_scale"),
            );
            sk.attack = Some(ProfileOv {
                hits: Some(sb("attack@times")),
                ..Default::default()
            });
            let pending = Rc::new(RefCell::new(BTreeMap::new()));
            let queue = pending.clone();
            sk.on_hit = Some(Rc::new(move |bt, c| {
                if let Some(t) = c.target {
                    if queue.borrow_mut().remove(&t).is_some() && bt.units[t].alive {
                        deal(bt, c.unit, t, extra, "phys", "acnipe:extra", 0.);
                    }
                }
            }));
            kit.install = Some(Rc::new(move |bt, i| {
                let marks = pending.clone();
                let seen = RefCell::new(BTreeMap::new());
                bt.on(
                    "hit",
                    Rc::new(move |b, c| {
                        let (Some(e), Some(info)) = (c.target, c.info.as_ref()) else {
                            return;
                        };
                        if c.source != Some(i) || b.units[e].side != Side::Enemy {
                            return;
                        }
                        let mut hit = info.borrow_mut();
                        if !hit.is_attack || hit.typ == "element" {
                            return;
                        }
                        let on = active(b, i);
                        if b.rng.chance(if on { boost } else { p }) {
                            hit.amount *= crit;
                        }
                        if air > 0. && b.units[e].motion == "FLY" {
                            hit.amount *= air;
                        }
                        if !on || hit.is_splash {
                            return;
                        }
                        if seen.borrow_mut().insert(e, hit.attack_id) == Some(hit.attack_id)
                            && hit.attack_id != 0
                        {
                            return;
                        }
                        if b.units[e].hp_ratio() > ratio + 1e-9 {
                            marks.borrow_mut().insert(e, ());
                        } else {
                            marks.borrow_mut().remove(&e);
                        }
                    }),
                    0.,
                    Owner::Unit(i),
                    false,
                );
                toggle_buff(
                    bt,
                    i,
                    "acnipe:t2",
                    Rc::new(move |b, u| {
                        b.time - b.units[u].last_attack_at.max(b.units[u].deployed_at) + 1e-9
                            >= delay
                    }),
                    vec![("spRecoveryFlat".into(), regen)],
                );
            }));
        }
        ("char_608_acpion", "skchr_acpion_3") => {
            let (atk, per, casts, bounty) = (
                second("atk"),
                first("sp_recovery_per_sec"),
                first("cnt"),
                second("cost"),
            );
            let (cost, hits, scale, pen) = (
                sb("cost"),
                sb("times") as usize,
                sb("atk_scale"),
                sb("def_penetrate"),
            );
            let (at, def) = (md("atk"), md("def"));
            let range = rec.range_grid.clone();
            sk.kind = Some("instant".into());
            sk.targeting = None;
            sk.on_start = Some(Rc::new(move |bt, c| {
                let i = c.unit;
                dp(bt, i, cost);
                let mut bs = BuffSpec::new("acpion:slash");
                // Skill clip has events at 12,17,...,47 frames, then 7 frames of recovery.
                bs.duration = Some((12. + 5. * (hits.saturating_sub(1) as f64) + 7.) / 30.);
                bs.flags = Some(Flags::of(&["invulnerable", "noBlock", "disarm"]));
                bt.add_buff(i, bs);
                bt.release_blocked(i);
                for n in 0..hits {
                    let grid = range.clone();
                    bt.after(
                        (12. + 5. * (n as f64)) / 30.,
                        Rc::new(move |b, _| {
                            if !up(b, i) || b.units[i].find_buff("acpion:slash").is_none() {
                                return;
                            }
                            for e in enemies_in_grid(b, i, grid.as_ref(), 0, None, true, false) {
                                deal(b, i, e, scale, "phys", "acpion:slash", pen);
                            }
                        }),
                        Owner::Unit(i),
                        false,
                    );
                }
            }));
            kit.install = Some(Rc::new(move |bt, i| {
                stat_buff(bt, i, "acpion:t2", vec![("atkPct".into(), atk)]);
                if at > 0. || def > 0. {
                    toggle_buff(
                        bt,
                        i,
                        "acpion:module",
                        Rc::new(|b, u| !b.units[u].blocking.is_empty()),
                        vec![("atkPct".into(), at), ("defPct".into(), def)],
                    );
                }
                let n = Rc::new(Cell::new(0.0));
                let reset = n.clone();
                bt.on(
                    "deploy",
                    Rc::new(move |b, c| {
                        if c.unit == Some(i) {
                            reset.set(0.);
                            let mut bs = BuffSpec::new("acpion:t1");
                            bs.mods = Some(vec![("spRecoveryFlat".into(), per)]);
                            b.add_buff(i, bs);
                        }
                    }),
                    0.,
                    Owner::Unit(i),
                    false,
                );
                bt.on(
                    "skillStart",
                    Rc::new(move |b, c| {
                        if c.unit == Some(i) {
                            n.set(n.get() + 1.);
                            if n.get() >= casts {
                                b.remove_buff_key(i, "acpion:t1");
                            }
                        }
                    }),
                    0.,
                    Owner::Unit(i),
                    false,
                );
                bt.on(
                    "kill",
                    Rc::new(move |b, c| {
                        if c.killer == Some(i)
                            && c.victim.is_some_and(|e| b.units[e].side == Side::Enemy)
                        {
                            dp(b, i, bounty);
                        }
                    }),
                    0.,
                    Owner::Unit(i),
                    false,
                );
                bt.on(
                    "beforeStatus",
                    Rc::new(move |b, c| {
                        if c.target == Some(i)
                            && matches!(c.status.as_deref(), Some("stun" | "freeze"))
                            && b.units[i].find_buff("acpion:slash").is_some()
                        {
                            c.cancel = true;
                        }
                    }),
                    0.,
                    Owner::Unit(i),
                    false,
                );
            }));
        }
        ("char_615_acspec", "skchr_acspec_3") => {
            let (atk, prob, bonus, cnt, alone) = (
                first("atk"),
                first("attack@prob"),
                second("atk"),
                second("cnt") as usize,
                md("atk"),
            );
            let (scale, force, duration) = (sb("atk_scale"), sb("force"), sb("sluggish"));
            let range = rec.range_grid.clone();
            sk.kind = Some("passive".into());
            sk.targeting = None;
            kit.trait_ = Some(ProfileOv {
                hits_fn: Some(Rc::new(
                    move |b, _, _| if b.rng.chance(prob) { 2. } else { 1. },
                )),
                ..Default::default()
            });
            kit.install = Some(Rc::new(move |bt, i| {
                stat_buff(bt, i, "acspec:t1", vec![("atkPct".into(), atk)]);
                let cross = vec![(0., 0.), (0., 1.), (0., -1.), (1., 0.), (-1., 0.)];
                toggle_buff(
                    bt,
                    i,
                    "acspec:t2",
                    Rc::new(move |b, u| {
                        enemies_in_grid(b, u, Some(&cross), 0, None, true, false).len() == cnt
                    }),
                    vec![("atkPct".into(), bonus)],
                );
                if alone > 0. {
                    toggle_buff(
                        bt,
                        i,
                        "acspec:module",
                        Rc::new(|b, u| !allies_for(b, u).into_iter().any(|a| adjacent(b, u, a))),
                        vec![("atkPct".into(), alone)],
                    );
                }
                let grid = range.clone();
                bt.on(
                    "damaged",
                    Rc::new(move |b, c| {
                        if c.source != Some(i)
                            || !c
                                .info
                                .as_ref()
                                .is_some_and(|d| super::tagged(&d.borrow(), "acspec:pull"))
                        {
                            return;
                        }
                        if let Some(e) = c.target {
                            if b.units[e].alive && b.units[e].blocked_by.is_none() {
                                b.pull_to_front(e, i, force);
                                b.apply_status(
                                    e,
                                    "sluggish",
                                    StatusOpts {
                                        source: Some(i),
                                        duration: Some(duration),
                                        ..Default::default()
                                    },
                                );
                            }
                        }
                    }),
                    1000.,
                    Owner::Unit(i),
                    false,
                );
                bt.on(
                    "deploy",
                    Rc::new(move |b, c| {
                        if c.unit != Some(i)
                            || !up(b, i)
                            || c.extra.get("move").and_then(|x| x.as_bool()) == Some(true)
                        {
                            return;
                        }
                        let foes = enemies_in_grid(b, i, grid.as_ref(), 0, None, false, true);
                        for &e in &foes {
                            deal(b, i, e, scale, "phys", "acspec:burst", 0.);
                        }
                        for e in foes {
                            if b.units[e].alive && b.units[e].blocked_by.is_none() {
                                deal(b, i, e, 0., "phys", "acspec:pull", 0.);
                            }
                        }
                    }),
                    10.,
                    Owner::Unit(i),
                    false,
                );
            }));
        }

        ("char_614_acsupo", "skchr_acsupo_3") => {
            let (own, ally, gain) = (
                first("attack_speed"),
                first("acsupo_t_1[ally].attack_speed"),
                sb("talent_scale"),
            );
            let (fragile, weaken) = (sb("damage_scale") - 1., 1. - sb("atk"));
            let (physical, arts) = (
                second("damage_hitrate_physical").abs(),
                second("damage_hitrate_magical").abs(),
            );
            let sp = num(module.get("sp_recovery_per_sec"), 0.);
            sk.mods = Some(vec![
                ("atkPct".into(), sb("acsupo_s_3.atk")),
                ("aspd".into(), own * (gain - 1.)),
            ]);
            sk.on_start = Some(Rc::new(move |bt, c| aura(bt, c.unit, fragile, weaken)));
            kit.install = Some(Rc::new(move |bt, i| {
                stat_buff(bt, i, "acsupo:self", vec![("aspd".into(), own)]);
                if sp > 0. {
                    toggle_buff(
                        bt,
                        i,
                        "acsupo:module",
                        Rc::new(|b, u| {
                            !enemies_in_grid(b, u, None, 1, None, true, false).is_empty()
                        }),
                        vec![("spRecoveryFlat".into(), sp)],
                    );
                }
                bt.every(
                    0.25,
                    Rc::new(move |b, _| {
                        if !up(b, i) {
                            return;
                        }
                        let on = active(b, i);
                        if on {
                            aura(b, i, fragile, weaken);
                        }
                        let speed = if on { ally * gain } else { ally };
                        for a in allies_for(b, i) {
                            if b.units[a].kind != Kind::Op || !adjacent(b, i, a) {
                                continue;
                            }
                            if b.units[a].find_buff("acsupo:ally").is_some_and(|v| {
                                let cur = v.borrow();
                                cur.source != Some(i)
                                    && cur.time_left > 0.05
                                    && num(cur.data.get("v"), 0.) > speed
                            }) {
                                continue;
                            }
                            let mut bs = BuffSpec::new("acsupo:ally");
                            bs.source = Some(i);
                            bs.duration = Some(0.4);
                            bs.data.insert("v".into(), speed.into());
                            bs.mods = Some(vec![("aspd".into(), speed)]);
                            b.add_buff(a, bs);
                        }
                    }),
                    Owner::Unit(i),
                    true,
                );
                // One hit-rate roll per enemy attack, including splash. Overlapping
                // copies choose the strongest aura, breaking ties in installation order.
                let seen = RefCell::new(BTreeMap::new());
                let rate:crate::sim::hooks::HookFn=Rc::new(move |b,c| {
                        if c.info.as_ref().is_some_and(|v|v.borrow().cast_miss.is_some()) {return;}
                        let (Some(e), Some(info)) = (c.source, c.info.as_ref()) else {
                            return;
                        };
                        if !up(b, i)
                            || b.units[e].side != Side::Enemy
                            || !body_in_range(b, e, &b.units[i].range_keys)
                        {
                            return;
                        }
                        let mut hit = info.borrow_mut();
                        if hit.cancel || !hit.is_attack {
                            return;
                        }
                        let (cut, k) = match hit.typ.as_str() {
                            "phys" => (physical, "damage_hitrate_physical"),
                            "arts" => (arts, "damage_hitrate_magical"),
                            _ => return,
                        };
                        if cut <= 0. {
                            return;
                        }
                        for &a in &b.ally_units {
                            if i == a || !up(b, a) || b.units[a].kind != Kind::Op {
                                continue;
                            }
                            let def = b.units[a].def.op();
                            if def.char_id.as_deref() != Some("char_614_acsupo")
                                || !body_in_range(b, e, &b.units[a].range_keys)
                            {
                                continue;
                            }
                            let other = num(talent_bb(&def.raw, 1).get(k), 0.).abs();
                            if other > cut || (other == cut && a < i) {
                                return;
                            }
                        }
                        if c.extra.contains_key("casting") {
                            if b.rng.chance(cut) {hit.cancel=true; hit.missed=true;}
                            return;
                        }
                        let id = hit.attack_id;
                        let prior = seen.borrow().get(&e).copied();
                        let miss = match prior {
                            Some((a, r)) if id != 0 && a == id => r,
                            _ => {
                                let r = b.rng.chance(cut);
                                seen.borrow_mut().insert(e, (id, r));
                                r
                            }
                        };
                        if miss {
                            hit.cancel = true;
                            hit.missed = true;
                        }
                    });
                bt.on("enemyHitRate",rate.clone(),-100.,Owner::Unit(i),false);
                bt.on("hit",rate,-100.,Owner::Unit(i),false);
            }));
        }
        _ => panic!("unsupported stand-in {key} / {}", rec.id),
    }
    kit.skill = Some(Rc::new(sk));
    kit
}
