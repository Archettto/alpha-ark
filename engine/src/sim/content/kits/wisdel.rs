//! 维什戴尔 and 魂灵之影 (规程, selectable in tiers 5/6).
//! PRTS targeting and damage rules. The intra-volley spacing and the
//! deployment clip are not specified by the exported board data.
use super::{bat_mod, num, talent_bb, up};
use crate::sim::{
    attack::DmgOpts,
    content::{Kit, ProfileOv},
    hooks::Owner,
    professions::AfterHitFn,
    queries::TargetRule,
    skills::{SkillSpec, Targeting},
    status::StatusOpts,
    unit::{BuffSpec, Flags, Kind, UId},
    Battle, COLS,
};
use std::{cell::Cell, rc::Rc};

const SHADOW: &str = "token_10035_wisdel_wward";

fn mark_key(host: UId) -> String {
    format!("wisdel:mark:{host}")
}

// PRTS 好礼. Even an unmarked survivor gets a roll, but cannot explode.
fn bomb_roll(rng: &mut crate::rng::Rng, probability: f64, marked: bool) -> bool {
    let success = probability >= 1. || (probability > 0. && rng.chance(probability));
    marked && success
}

#[test]
fn an_unmarked_aftershock_still_consumes_a_roll() {
    let mut rng = crate::rng::Rng::new(28);
    let mut reference = rng.clone();
    reference.next();
    assert!(!bomb_roll(&mut rng, 0.15, false));
    assert_eq!(rng.state(), reference.state());
    assert_eq!(bomb_roll(&mut rng, 0.15, true), reference.chance(0.15));
}
fn mark(b: &mut Battle, host: UId, e: UId) {
    if !up(b, host) || !b.has_hp(e) {
        return;
    }
    let key = mark_key(host);
    if b.units[e].find_buff(&key).is_none() {
        let mut bs = BuffSpec::new(&key);
        bs.source = Some(host);
        b.add_buff(e, bs);
    }
}
fn stun(b: &mut Battle, u: UId, t: UId, duration: f64) {
    if duration > 0. && b.has_hp(t) {
        b.apply_status(
            t,
            "stun",
            StatusOpts {
                duration: Some(duration),
                source: Some(u),
                ..Default::default()
            },
        );
    }
}

#[derive(Clone, Copy)]
struct Wave {
    count: usize,
    radius: f64,
    primary: f64,
    scale: f64,
    prob: f64,
    stun: f64,
    bomb_radius: f64,
    bomb_scale: f64,
    bomb_stun: f64,
    skill: bool,
}
impl Wave {
    fn detonate(&self, b: &mut Battle, u: UId, e: UId) {
        b.remove_buff_key(e, &mark_key(u));
        let (x, y) = (b.units[e].x, b.units[e].y);
        let s = b.units[u].s();
        let amount = s.atk * self.bomb_scale * s.atk_scale_mul;
        for v in b.foes_in_radius(x, y, self.bomb_radius, true) {
            b.deal_damage(
                Some(u),
                v,
                DmgOpts {
                    amount,
                    typ: "phys".into(),
                    is_splash: true,
                    tags: vec!["wisdel:bomb".into()],
                    ..Default::default()
                },
            );
            stun(b, u, v, self.bomb_stun);
        }
    }
    fn schedule(self) -> AfterHitFn {
        Rc::new(move |b, u, main, _, x, y| {
            for n in 1..=self.count {
                b.after(
                    n as f64 * 0.3,
                    Rc::new(move |bt, _| {
                        // Bomb explosions can hit aerial targets. Aftershocks cannot.
                        for e in bt.foes_in_radius(x, y, self.radius, true) {
                            if bt.units[e].is_flying() || !bt.has_hp(e) {
                                continue;
                            }
                            let boost = if Some(e) == main { self.primary } else { 1. };
                            let s = bt.units[u].s();
                            let amount = s.atk * self.scale * boost * s.atk_scale_mul;
                            bt.deal_damage(
                                Some(u),
                                e,
                                DmgOpts {
                                    amount,
                                    typ: "phys".into(),
                                    is_splash: true,
                                    is_skill: self.skill,
                                    tags: vec!["aftershock".into(), "wisdel:shock".into()],
                                    ..Default::default()
                                },
                            );
                            if !bt.has_hp(e) {
                                continue;
                            }
                            stun(bt, u, e, self.stun);
                            let marked = bt.units[e].find_buff(&mark_key(u)).is_some();
                            if bomb_roll(&mut bt.rng, self.prob, marked) {
                                self.detonate(bt, u, e);
                            }
                        }
                    }),
                    Owner::Unit(u),
                    false,
                );
            }
        })
    }
}

fn shadow_target(b: &mut Battle, host: UId, token: UId) -> Option<UId> {
    let keys = b.units[host].range_keys.clone();
    let mut pool = b.enemies_in_keys(&keys, Some(token), Some(TargetRule::default()));
    let key = mark_key(host);
    if pool.iter().any(|&e| b.units[e].find_buff(&key).is_none()) {
        pool.retain(|&e| b.units[e].find_buff(&key).is_none());
    }
    b.sort_enemy_targets(token, &mut pool, None);
    pool.first().copied()
}

fn shadow_kit(host: UId) -> Kit {
    let aim = Rc::new(Cell::new(None::<UId>));
    let saved = aim.clone();
    let sk = SkillSpec {
        kind: Some("instant".into()),
        trigger_rule: Some("NEVER".into()),
        on_start: Some(Rc::new(move |b, c| {
            let i = c.unit;
            let d = b.units[i].def.op_rc();
            let bb = &d.skill.as_ref().expect("shadow skill").bb;
            if let Some(e) = saved.take().filter(|&t| b.units[t].alive) {
                let s = b.units[i].s();
                let amount = s.atk * s.atk_scale_mul;
                b.deal_damage(
                    Some(i),
                    e,
                    DmgOpts {
                        amount,
                        typ: "arts".into(),
                        is_skill: true,
                        tags: vec!["skill".into(), "wisdel:shadow".into()],
                        ..Default::default()
                    },
                );
                if b.has_hp(e) {
                    b.apply_status(
                        e,
                        "sluggish",
                        StatusOpts {
                            duration: Some(num(bb.get("sluggish"), 1.)),
                            source: Some(i),
                            ..Default::default()
                        },
                    );
                    mark(b, host, e);
                }
            }
            let lo = num(bb.get("sp_min"), 0.);
            let add = lo + b.rng.int((num(bb.get("sp_max"), lo + 1.) - lo).max(1.));
            if add > 0. {
                b.skill_gain_sp(i, add, "init", false, false);
            }
        })),
        ..Default::default()
    };
    Kit {
        skill: Some(Rc::new(sk)),
        trait_: Some(ProfileOv {
            no_attack: Some(true),
            ..Default::default()
        }),
        install: Some(Rc::new(move |b, t| {
            let mut bs = BuffSpec::new("wisdel:noHeal");
            bs.flags = Some(Flags::of(&["noHeal"]));
            bs.persist = true;
            bs.allow_dead = true;
            b.add_buff(t, bs);
            let aim = aim.clone();
            b.on(
                "tick",
                Rc::new(move |bt, _| {
                    if !up(bt, host)
                        || !bt.units[t]
                            .skill
                            .as_ref()
                            .is_some_and(|s| s.ready() && !s.active)
                        || !bt.units[t].can_act()
                        || bt.units[t].s().flags.has("silence")
                    {
                        return;
                    }
                    if let Some(e) = shadow_target(bt, host, t) {
                        aim.set(Some(e));
                        bt.skill_activate(t, "DEFAULT", false);
                    }
                }),
                0.,
                Owner::Unit(t),
                false,
            );
            b.on(
                "death",
                Rc::new(move |bt, c| {
                    if c.unit == Some(t) {
                        bt.remove_buff_key(host, &format!("wisdel:camou:{t}"));
                    }
                }),
                0.,
                Owner::Unit(t),
                false,
            );
        })),
        ..Default::default()
    }
}

fn tile_order(r: i32, c: i32, home: (i32, i32)) -> (i32, i32, i32) {
    ((r - home.0).pow(2) + (c - home.1).pow(2), r, c)
}
fn summon(b: &mut Battle, host: UId, n: usize, initial: f64) {
    let current = b
        .ally_units
        .iter()
        .filter(|&&a| {
            let x = &b.units[a];
            x.alive && x.kind == Kind::Token && x.owner_unit == Some(host) && x.def_id == SHADOW
        })
        .count();
    let h = &b.units[host];
    let home = (h.tile_r, h.tile_c);
    for j in 0..n.min(3usize.saturating_sub(current)) {
        let best = b.units[host]
            .range_keys
            .iter()
            .map(|&k| (k / COLS, k % COLS))
            .filter(|&(r, c)| {
                b.grid.in_rect(r, c)
                    && (0..b.players.len()).any(|pi| b.on_own_board(Some(pi), r, c))
                    && b.grid.can_stand(r, c, true)
                    && !b.is_reserved_tile(r, c)
            })
            .min_by_key(|&(r, c)| tile_order(r, c, home));
        let Some((r, c)) = best else {
            return;
        };
        let Some(t) = b.spawn_token(host, SHADOW, r, c, Some(shadow_kit(host))) else {
            return;
        };
        if j == 0 && initial > 0. && b.units[t].skill.is_some() {
            b.skill_gain_sp(t, initial, "init", false, false);
        }
        if (r - home.0).abs() + (c - home.1).abs() <= 1 && !b.units[host].s().flags.has("isolated")
        {
            let mut bs = BuffSpec::new(&format!("wisdel:camou:{t}"));
            bs.source = Some(t);
            bs.flags = Some(Flags::of(&["camou"]));
            b.add_buff(host, bs);
        }
    }
}

pub fn kit(b: &mut Battle, u: UId) -> Kit {
    let d = b.units[u].def.op_rc();
    let sk = d.skill.as_ref().expect("Wisdel skill");
    let t = talent_bb(&d.raw, 0);
    let tn = |key: &str| num(t.get(key), 0.);
    let sn = |key: &str| num(sk.bb.get(key), 0.);
    let count = if num(d.trait_bb.get("attack@enable_third_attack"), 0.) > 0. {
        2
    } else {
        1
    };
    let base = Wave {
        count,
        radius: 0.9,
        primary: tn("attack@main_atk_scale"),
        scale: num(d.trait_bb.get("attack@append_atk_scale"), 0.5),
        prob: tn("attack@prob"),
        stun: 0.,
        bomb_radius: tn("attack@range_radius"),
        bomb_scale: tn("attack@bomb_atk_scale"),
        bomb_stun: tn("attack@stun"),
        skill: false,
    };
    let trait_ = ProfileOv {
        splash_radius: Some(base.radius),
        dmg_mul_fn: Some(Rc::new(move |_, _, _| base.primary)),
        trait_on_each_hit: Some(Rc::new(move |bt, h, e, hc| {
            if hc.kind == "main" {
                mark(bt, h, e);
            }
        })),
        after_hit: Some(base.schedule()),
        ..Default::default()
    };
    let mods = vec![
        ("atkPct".into(), sn("atk")),
        (
            "batPct".into(),
            bat_mod(sk.bb.get("base_attack_time"), &d.raw, ""),
        ),
    ];
    let mut overdrive = None;
    let skill = match sk.id.as_str() {
        "skchr_wisdel_1" => {
            let dur = sn("stun_duration");
            let wave = Wave {
                count: base.count + 2,
                scale: sn("append_atk_scale"),
                radius: 1.1,
                stun: dur,
                skill: true,
                ..base
            };
            SkillSpec {
                kind: Some(
                    if sk.max_charges > 1. {
                        "charges"
                    } else {
                        "instant"
                    }
                    .into(),
                ),
                attack: Some(ProfileOv {
                    splash_radius: Some(wave.radius),
                    after_hit: Some(wave.schedule()),
                    on_each_hit: Some(Rc::new(move |bt, c| {
                        if let Some(t) = c.target {
                            stun(bt, c.unit, t, dur);
                        }
                    })),
                    ..Default::default()
                }),
                ..Default::default()
            }
        }
        "skchr_wisdel_2" => {
            let ol = sn("attack@atk_scale_ol");
            let normal = Wave {
                skill: true,
                ..base
            };
            overdrive = Some(Rc::new(ProfileOv {
                atk_scale: Some(ol),
                after_hit: Some(
                    Wave {
                        scale: ol * base.scale,
                        ..normal
                    }
                    .schedule(),
                ),
                ..Default::default()
            }));
            SkillSpec {
                kind: Some("duration".into()),
                mods: Some(mods),
                targeting: Some(Targeting {
                    max_targets: Some(3.),
                    ..Default::default()
                }),
                attack: Some(ProfileOv {
                    after_hit: Some(normal.schedule()),
                    ..Default::default()
                }),
                ..Default::default()
            }
        }
        "skchr_wisdel_3" => {
            let (n, sp, atk) = (sn("max_cnt") as usize, sn("sp"), sn("attack@atk_scale_3"));
            let wave = Wave {
                scale: atk * base.scale,
                radius: 2.5,
                prob: sn("attack@prob"),
                skill: true,
                ..base
            };
            SkillSpec {
                kind: Some("ammo".into()),
                ammo: sn("attack@trigger_time"),
                mods: Some(mods),
                targeting: Some(Targeting {
                    can_hit_fly: Some(true),
                    ..Default::default()
                }),
                attack: Some(ProfileOv {
                    atk_scale: Some(atk),
                    ground_only: Some(false),
                    splash_radius: Some(wave.radius),
                    after_hit: Some(wave.schedule()),
                    ..Default::default()
                }),
                on_start: Some(Rc::new(move |bt, c| summon(bt, c.unit, n, sp))),
                ..Default::default()
            }
        }
        name => panic!("unsupported Wisdel skill {name}"),
    };
    Kit {
        skill: Some(Rc::new(skill)),
        trait_: Some(trait_),
        install: Some(Rc::new(move |bt, i| {
            bt.on(
                "death",
                Rc::new(move |b, c| {
                    if c.unit != Some(i) {
                        return;
                    }
                    let key = mark_key(i);
                    for e in b.enemies.clone() {
                        b.remove_buff_key(e, &key);
                    }
                }),
                0.,
                Owner::Unit(i),
                false,
            );
            bt.on(
                "deploy",
                Rc::new(move |b, c| {
                    if c.unit == Some(i) {
                        summon(b, i, 1, 0.);
                    }
                }),
                0.,
                Owner::Unit(i),
                false,
            );
            let Some(ov) = overdrive.clone() else {
                return;
            };
            bt.on(
                "beforeAttack",
                Rc::new(move |b, c| {
                    if c.attacker != Some(i)
                        || !b.units[i]
                            .skill
                            .as_ref()
                            .is_some_and(|s| s.active && s.time_left <= 0.5 * s.duration + 1e-9)
                    {
                        return;
                    }
                    let keys = b.units[i].range_keys.clone();
                    let mut pool = b.enemies_in_keys(&keys, Some(i), Some(TargetRule::default()));
                    for e in b.blocked_targets(i, Some(TargetRule::default())) {
                        if !pool.contains(&e) {
                            pool.push(e);
                        }
                    }
                    if pool.is_empty() {
                        return;
                    }
                    // Four independent draws with replacement. Use one immutable
                    // projectile profile for this volley, even across skill end.
                    c.targets = (0..4)
                        .map(|_| pool[b.rng.pick_idx(pool.len()).unwrap()])
                        .collect();
                    c.attack_override = Some(ov.clone());
                }),
                -100.,
                Owner::Unit(i),
                false,
            );
        })),
        ..Default::default()
    }
}

#[test]
fn shadow_prefers_distance_then_lower_row_then_left_column() {
    let mut tiles = [(11, 5), (10, 6), (10, 4), (9, 5), (9, 4)];
    tiles.sort_by_key(|&(r, c)| tile_order(r, c, (10, 5)));
    assert_eq!(tiles, [(9, 5), (10, 4), (10, 6), (11, 5), (9, 4)]);
}
