//! Individual encounters missing from the training export's kit registry.
//! Parameters come from EnemyAb, so wave overrides and child definitions still apply.
use super::ekits::sknum;
use super::ekits::{
    ab_fn, area_allies, blink_forward, cd_skill, elem, hurt, remaining_route, skb, spawn_children,
    spawn_fn, targets_near, tick_fn, ChildOpts,
};
use super::enemies::{Ability, EnemyAb};
use crate::sim::{Battle, BuffSpec, UId};
use crate::sim::{Flags, Kind, Side, COLS};
use std::rc::Rc;

const PHANTOM: &str = "enemy_2017_csphts";
// The training reference supplies the radius; the level table supplies multipliers.
const PULSE_RADIUS: f64 = 2.0;

fn evade(b: &mut Battle, e: UId, chance: f64) {
    let key = "boss:evade";
    let wanted = b.units[e].blocked_by.is_none() && chance > 0.;
    if b.units[e].find_buff(key).is_some() == wanted {
        return;
    }
    if wanted {
        let mut buff = BuffSpec::new(key);
        buff.persist = true;
        buff.mods = Some(vec![
            ("dodgePhys".into(), chance),
            ("dodgeArts".into(), chance),
        ]);
        b.add_buff(e, buff);
    } else {
        b.remove_buff_key(e, key);
    }
}

pub(super) fn lucien(b: &Battle, e: UId, ab: &EnemyAb, leader: bool) -> Vec<Ability> {
    let penetration = ab.t(&["penetrate.def_penetrate"]).unwrap_or(0.);
    let chance = ab.t(&["evade.prob"]).unwrap_or(0.);
    let neural = ab.t(&["combat.attack@ep_damage_ratio"]).unwrap_or(0.);
    let mut list = vec![Ability {
        spawn: spawn_fn(move |b, e, _| {
            let mut buff = BuffSpec::new("boss:pierce");
            buff.persist = true;
            buff.mods = Some(vec![("defIgnorePct".into(), penetration)]);
            b.add_buff(e, buff);
            evade(b, e, chance);
        }),
        blocked: ab_fn(move |_, b, e, _| {
            evade(b, e, chance);
            false
        }),
        unblocked: ab_fn(move |_, b, e, _| {
            evade(b, e, chance);
            false
        }),
        tick: tick_fn(move |b, e, _, _| evade(b, e, chance)),
        // The common dispatcher emits dealt for normal hits only.
        dealt: ab_fn(move |c, b, e, _| {
            if let Some(target) = c.target {
                let amount = b.units[e].s().atk * neural;
                elem(b, e, target, "neural", amount);
            }
            false
        }),
        ..Default::default()
    }];
    let skill = ab.sk.get("aoe");
    let scale = skb(skill, "atk_scale", 0.);
    let ratio = skb(skill, "ep_damage_ratio", 0.);
    // Selection and area impact use distinct visibility rules.
    if let Some(mut pulse) = cd_skill(
        skill,
        Rc::new(move |b, e, _| {
            let (x, y) = (b.units[e].x, b.units[e].y);
            let atk = b.units[e].s().atk;
            for target in area_allies(b, e, x, y, PULSE_RADIUS) {
                hurt(b, e, target, atk * scale, "phys");
                elem(b, e, target, "neural", atk * ratio);
            }
        }),
        false,
        Some(Rc::new(|b, e, _| {
            !targets_near(b, e, PULSE_RADIUS).is_empty()
        })),
    ) {
        pulse.atk = true;
        pulse.own = true;
        pulse.clip = super::ids::boss_attack_skill_clip(b, &b.units[e].def_id, "aoe");
        list.push(pulse);
    }
    if leader {
        let blink = ab.sk.get("blink");
        let dist = skb(blink, "dist", 1.5);
        list.extend(cd_skill(
            blink,
            Rc::new(move |b, e, _| {
                let route = remaining_route(b, e);
                let Some((x, y)) = blink_forward(b, e, dist) else {
                    return;
                };
                b.unblock(e);
                evade(b, e, chance);
                let mods = super::bosses::summon_mods(b, None, PHANTOM);
                spawn_children(
                    b,
                    e,
                    PHANTOM,
                    1.,
                    ChildOpts {
                        route: Some(route),
                        pos: Some((y, x)),
                        mods: Some(if mods.is_null() {
                            serde_json::json!({})
                        } else {
                            mods
                        }),
                        ..Default::default()
                    },
                );
            }),
            false,
            Some(Rc::new(|b, e, _| b.units[e].blocked_by.is_some())),
        ));
    }
    list
}

// enemy_ubba_damage_resistance: DamageScale, PHYSICAL_AND_MAGICAL, one minus the talent.
// enm_pfb_30 has a 1.7 tile CircleCollider2D. Resolve membership at damage application
// so that a move, death or removal earlier in the same tick takes effect immediately.
fn breadwinner(ab: &EnemyAb) -> Vec<Ability> {
    let Some(resistance) = ab.t(&["Talent1.damage_resistance"]) else { return vec![] };
    vec![Ability {
        spawn: spawn_fn(move |b, e, _| {
            b.on("damageApplying", Rc::new(move |bt, c| {
                let (Some(t), Some(dmg)) = (c.target, c.info.as_ref()) else { return };
                let owner = &bt.units[e];
                if !owner.alive || !owner.deployed || owner.hidden || owner.removed
                    || owner.mem.contains_key("carrier") { return; }
                let target = &bt.units[t];
                if target.side != Side::Enemy || !matches!(dmg.borrow().typ.as_str(), "phys" | "arts") {
                    return;
                }
                if crate::detmath::hypot(target.x - owner.x, target.y - owner.y) <= 1.7 + 1e-9 {
                    c.amount *= 1.0 - resistance;
                }
            }), 0.0, crate::sim::hooks::Owner::Unit(e), false);
        }),
        ..Default::default()
    }]
}

// enemy_mmstck_t_listener[a/b], enemy_mmstck_t[trigger] and enemy_mmstck_t_atk.
// Unlike a lancer this is magical, only hits the blocker and resets on the two
// abnormal flags STUNNED / UNMOVABLE, not every state which prevents acting.
fn knight(ab: &EnemyAb) -> Vec<Ability> {
    let interval = ab.t(&["Rush.enemy_mmstck_t[trigger].interval"]).unwrap_or(0.);
    let gain = ab.t(&["Rush.enemy_mmstck_t[trigger].move_speed"]).unwrap_or(0.);
    let cap = ab.t(&["Rush.enemy_mmstck_t[trigger].trig_cnt"]).unwrap_or(0.);
    let scale = ab.t(&["FirstAttack.atk_scale"]).unwrap_or(0.);
    fn held(b: &Battle, e: UId) -> bool {
        b.units[e].buffs.iter().any(|x| {
            matches!(x.borrow().status.as_deref(), Some("stun" | "bind"))
        })
    }
    fn reset(b: &mut Battle, e: UId, a: &Ability) {
        a.set("rushing", false.into());
        a.set("layers", 0.into());
        a.set("elapsed", 0.into());
        b.remove_buff_key(e, "mmstck:rush");
    }
    vec![Ability {
        spawn: spawn_fn(|b, e, a| {
            a.set("rushing", (b.units[e].blocked_by.is_none() && !held(b, e)).into());
        }),
        unblocked: ab_fn(|_, b, e, a| {
            if !held(b, e) && !b.units[e].hidden { a.set("rushing", true.into()); }
            false
        }),
        status: ab_fn(|_, b, e, a| {
            if held(b, e) { reset(b, e, a); }
            false
        }),
        tick: tick_fn(move |b, e, a, dt| {
            if held(b, e) {
                if a.getb("rushing") { reset(b, e, a); }
                return;
            }
            if b.units[e].hidden || interval <= 0. { return; }
            if !a.getb("rushing") {
                if b.units[e].blocked_by.is_some() { return; }
                a.set("rushing", true.into());
            }
            let n = a.getn("layers");
            if n >= cap { return; }
            let elapsed = a.getn("elapsed") + dt;
            let steps = ((elapsed + 1e-9) / interval).floor().min(cap - n);
            a.set("elapsed", (elapsed - steps * interval).into());
            if steps < 1. { return; }
            a.set("layers", (n + steps).into());
            let mut buff = BuffSpec::new("mmstck:rush");
            buff.persist = true;
            buff.mods = Some(vec![("moveMul".into(), 1. + gain * (n + steps))]);
            b.add_buff(e, buff);
        }),
        dealt: ab_fn(move |c, b, e, a| {
            let Some(t) = c.target else { return false };
            if !a.getb("rushing") || b.units[e].blocked_by != Some(t)
                || c.info.as_ref().is_some_and(|d| d.borrow().is_skill) { return false; }
            let amount = b.units[e].s().move_speed * scale;
            reset(b, e, a);
            if b.units[t].alive && b.units[t].hp > 0. && amount > 0. {
                b.deal_damage(Some(e), t, crate::sim::attack::DmgOpts {
                    amount, typ: "arts".into(), calculation: Some("precomputed".into()),
                    attack_type: Some("NORMAL".into()), apply_way: Some("MELEE".into()),
                    no_sp: true, can_dodge: Some(false),
                    tags: vec!["enemyAbility".into(), "mmstckRush".into()],
                    ..Default::default()
                });
            }
            false
        }),
        ..Default::default()
    }]
}

type Builder = fn(&EnemyAb) -> Vec<Ability>;
pub(super) fn builder(key: &str) -> Option<Builder> {
    if key == "enemy_10147_nsbomb" && crate::realfix::on(crate::realfix::NSBOMB) {
        return Some(bomber);
    }
    if key == "enemy_1413_mmstck" && crate::realfix::on(crate::realfix::MMSTCK) {
        return Some(knight);
    }
    if key == "enemy_10196_ubba" && crate::realfix::on(crate::realfix::UBBA) {
        return Some(breadwinner);
    }
    if !crate::realfix::on(crate::realfix::ENCOUNTERS) {
        return None;
    }
    match key {
        "enemy_1438_dspred" => Some(predator),
        "enemy_10077_mpbarr" => Some(terminal),
        "enemy_2135_shkrbt" => Some(hunter),
        "enemy_10123_uareap" => Some(breaker),
        "enemy_10003_trwlpl_2" => Some(plant),
        _ => None,
    }
}

// 遮天面包机: every Passive.interval seconds, unless blocked, a bomb falls where it
// is; it lands on that point after 0.5 s.
fn bomber(ab: &EnemyAb) -> Vec<Ability> {
    let (Some(interval), Some(radius), Some(scale)) = (
        ab.t(&["Passive.interval"]),
        ab.t(&["Passive.range_radius"]),
        ab.t(&["Passive.atk_scale"]),
    ) else {
        return vec![];
    };
    if interval <= 0. || radius <= 0. || scale <= 0. {
        return vec![];
    }
    vec![Ability {
        tick: tick_fn(move |b, e, a, dt| {
            let elapsed = a.acc.get() + dt;
            if !super::enemies::ready_now(interval - elapsed) {
                a.acc.set(elapsed);
                return;
            }
            a.acc.set(0.);
            let u = &mut b.units[e];
            if u.blocked_by.is_some() || u.hidden {
                return;
            }
            let (x, y, damage) = (u.x, u.y, u.s().atk * scale);
            b.after(
                0.5,
                Rc::new(move |b, _| {
                    // the blast circle against the ally's own circle
                    let reach = radius + crate::sim::ALLY_COLLIDER_RADIUS;
                    for t in area_allies(b, e, x, y, reach) {
                        b.deal_damage(Some(e), t, crate::sim::attack::DmgOpts {
                            amount: damage, typ: "phys".into(), is_splash: true,
                            is_projectile: true, is_skill: true, tags: vec!["enemyAbility".into()],
                            ..Default::default()
                        });
                    }
                }),
                crate::sim::hooks::Owner::None,
                false,
            );
        }),
        ..Default::default()
    }]
}

fn terminal(ab: &EnemyAb) -> Vec<Ability> {
    let s = ab.sk.get("Spawn");
    let Some(key) = s
        .and_then(|s| s["bs"]["enemy_key"].as_str())
        .map(str::to_owned)
    else {
        return vec![];
    };
    cd_skill(
        s,
        Rc::new(move |b, e, _| {
            let mut route = remaining_route(b, e);
            if let Some(steps) = route["steps"].as_array_mut() {
                steps.retain(|x| x["t"] != "wait");
            }
            let parent = &b.units[e];
            let pos = (
                crate::jsmath::round(parent.y) - 0.05,
                crate::jsmath::round(parent.x),
            );
            spawn_children(
                b,
                e,
                &key,
                1.,
                ChildOpts {
                    route: Some(route),
                    pos: Some(pos),
                    ..Default::default()
                },
            );
        }),
        true,
        None,
    )
    .into_iter()
    .collect()
}

// Use the same destination field as movement. Walkable but disconnected
// tiles must not strand a hunter on the wrong side of an obstacle.
fn destination(b: &Battle, e: UId, source: UId) -> Option<(i32, i32)> {
    let u = &b.units[e];
    let target = &b.units[source];
    let row = crate::jsmath::round(target.y) as i32;
    let col = crate::jsmath::round(target.x) as i32;
    let start = (
        crate::jsmath::round(u.y) as i32,
        crate::jsmath::round(u.x) as i32,
    );
    let leg = u
        .route
        .legs
        .iter()
        .skip(u.route.leg_idx)
        .find(|l| l.t == "move")?;
    let future = b.grid.flow_field(leg.r as i32, leg.c as i32, true);
    let mut tiles = Vec::new();
    for r in row - 1..=row + 1 {
        for c in col - 1..=col + 1 {
            if b.grid.in_rect(r, c)
                && b.grid.ground_passable(r, c, false)
                && future.dist[(r * COLS + c) as usize] >= 0
            {
                tiles.push(((start.0 - r).pow(2) + (start.1 - c).pow(2), r, c));
            }
        }
    }
    tiles.into_iter().min().map(|(_, r, c)| (r, c))
}

fn hunter(ab: &EnemyAb) -> Vec<Ability> {
    let Some(s) = ab.sk.get("Blink") else {
        return vec![];
    };
    let cd = skb(Some(s), "cooldown", sknum(Some(s), "cd"));
    let a = Ability {
        taken: ab_fn(move |c, b, e, a| {
            let Some(src) = c.source else { return false };
            if b.units[e].blocked_by.is_some()
                || b.units[e].hp <= 0.
                || !b.units[e].alive
                || b.units[src].side != Side::Ally
                || !b.units[src].deployed
                || !b.units[src].alive
                || !super::enemies::ready_now(a.getn("next") - b.time)
                || b.units[e].def.immune_has("teleport")
            {
                return false;
            }
            let Some((r, col)) = destination(b, e, src) else {
                return false;
            };
            a.set("next", (b.time + cd).into());
            b.cut_attack_stand(e);
            let unit = &mut b.units[e];
            unit.x = col as f64;
            unit.y = r as f64;
            unit.swing = false;
            unit.swing_targets = None;
            unit.route.pts = None;
            unit.route.pt_idx = 0;
            b.remove_buff_key(e, "tremble");
            true
        }),
        ..Default::default()
    };
    a.set("next", sknum(Some(s), "icd").into());
    vec![a]
}

fn ground_targets(b: &mut Battle, e: UId, r: f64) -> Vec<UId> {
    let mut targets = targets_near(b, e, r);
    targets.retain(|&u| !b.units[u].is_flying() && !b.units[u].s().flags.has("liftoff"));
    b.sort_ally_targets(e, &mut targets);
    targets
}

fn breaker(ab: &EnemyAb) -> Vec<Ability> {
    let mut list = vec![Ability {
        spawn: spawn_fn(|b, e, _| b.units[e].block_weight = 3.),
        ..Default::default()
    }];
    let s = ab.sk.get("SkyProjectile");
    let scale = skb(s, "atk_scale", 0.);
    if let Some(mut volley) = cd_skill(
        s,
        Rc::new(move |b, e, _| {
            let targets = ground_targets(b, e, b.units[e].base.range_radius);
            let amount = b.units[e].s().atk * scale;
            // The training pool has no commander order. Distribute the three
            // normal shots over distinct targets before assigning repeats.
            for &t in targets.iter().cycle().take(3) {
                let to = (b.units[t].x, b.units[t].y);
                b.add_point_projectile(
                    e,
                    to,
                    crate::sim::projectiles::speed_of("bomb"),
                    Some(e),
                    "bomb",
                    Rc::new(move |bt, _, x, y| {
                        for u in area_allies(bt, e, x, y, 1.1) {
                            if !bt.units[u].is_flying() && !bt.units[u].s().flags.has("liftoff") {
                                hurt(bt, e, u, amount, "phys");
                            }
                        }
                    }),
                );
            }
        }),
        false,
        Some(Rc::new(|b, e, _| {
            !ground_targets(b, e, b.units[e].base.range_radius).is_empty()
        })),
    ) {
        volley.atk = true;
        volley.own = true;
        list.push(volley);
    }
    list
}

pub(crate) const DIGEST: &str = "encounter:digestion";
fn prey(b: &mut Battle, e: UId) -> Option<UId> {
    if b.units[e].find_buff(DIGEST).is_some() {
        return None;
    }
    ground_targets(b, e, 1.).into_iter().find(|&u| {
        let flags = b.units[u].s().flags;
        !flags.has("invulnerable")
            && !b.units[u].def.immune_has("devour")
            && !b.units[u]
                .def
                .op()
                .raw
                .get("tags")
                .and_then(|v| v.as_array())
                .is_some_and(|tags| tags.iter().any(|s| s == "DEVOUR_IMMU"))
    })
}
fn release(b: &mut Battle, a: &Ability) {
    let Some(v) = a.st.borrow_mut().remove("victim").and_then(|v| v.as_u64()) else {
        return;
    };
    let u = &mut b.units[v as usize];
    if !u.alive && !u.removed && u.death_at == a.getn("deathAt") {
        u.respawn_at = b.time;
    }
}
fn plant(ab: &EnemyAb) -> Vec<Ability> {
    let (Some(s), Some(eat)) = (ab.sk.get("Devour"), ab.sk.get("Eat")) else {
        return vec![];
    };
    let duration = skb(Some(eat), "duration", 0.);
    // InitEat is a stage entry mode. No V3_1_1 bounty supplies a pre-eaten fruit.
    let mut bite = cd_skill(
        Some(s),
        Rc::new(move |b, e, a| {
            let Some(t) = prey(b, e) else { return };
            b.kill(t, Some(e));
            if !b.units[e].alive || b.units[t].alive {
                return;
            }
            let mut stop = BuffSpec::new(DIGEST);
            stop.flags = Some(Flags::of(&["noMove", "selfBound", "noDisplace", "disarm"]));
            stop.duration = Some(duration);
            b.add_buff(e, stop);
            if b.units[t].kind == Kind::Op && !b.units[t].removed {
                a.set("victim", (t as u64).into());
                a.set("deathAt", b.units[t].death_at.into());
                b.units[t].respawn_at = b.time + duration;
            }
        }),
        false,
        Some(Rc::new(|b, e, _| prey(b, e).is_some())),
    )
    .unwrap();
    bite.atk = true;
    bite.own = true;
    bite.spawn = spawn_fn(|b, e, _| b.units[e].eprofile.block_free = true);
    bite.tick = tick_fn(|b, e, a, _| {
        if b.units[e].find_buff(DIGEST).is_none() {
            release(b, a);
        }
    });
    bite.death = ab_fn(|_, b, _, a| {
        release(b, a);
        false
    });
    vec![bite]
}

// The V3_1_1 h07_04 waves include the predator but not the shell trap.
// The presence of an unrelated blocker must never grant this buff.
const SHELL: &str = "trap_156_dsshell";
fn shell_near(b: &Battle, e: UId, r: f64) -> Option<UId> {
    let here = &b.units[e];
    b.ally_units.iter().copied().find(|&u| {
        let other = &b.units[u];
        other.alive
            && other.deployed
            && !other.hidden
            && here.blocked_by.is_none_or(|blocker| blocker == u)
            && other.def_id == SHELL
            && (other.x - here.x).powi(2) + (other.y - here.y).powi(2) <= r * r
    })
}
fn predator(ab: &EnemyAb) -> Vec<Ability> {
    let (Some(trigger), Some(gain)) = (ab.sk.get("0"), ab.sk.get("1")) else {
        return vec![];
    };
    let radius = skb(Some(trigger), "range_radius", 0.) * 1.5;
    let hp = skb(Some(gain), "maxhp", 0.);
    let atk = skb(Some(gain), "atk", 0.);
    let mut consume = cd_skill(
        Some(trigger),
        Rc::new(move |b, e, _| {
            let Some(target) = shell_near(b, e, radius) else {
                return;
            };
            b.kill(target, Some(e));
            if !b.units[target].alive && b.units[e].alive {
                let mut buff = BuffSpec::new("encounter:shell");
                buff.persist = true;
                buff.mods = Some(vec![("hpPct".into(), hp), ("atkPct".into(), atk)]);
                b.add_buff(e, buff);
            }
        }),
        true,
        Some(Rc::new(move |b, e, _| shell_near(b, e, radius).is_some())),
    )
    .unwrap();
    consume.atk = true;
    consume.own = true;
    vec![consume]
}
