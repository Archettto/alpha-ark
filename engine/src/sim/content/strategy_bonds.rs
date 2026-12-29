//! Battle effects selected by opening strategy. Effects come from the replacement
//! record, never from both the original and the alternate blackboard.
use super::*;
use crate::sim::attack::DmgOpts;
use crate::sim::status::StatusOpts;

pub(super) fn kazimierz(b: &mut Battle, members: &Rc<Vec<usize>>, bb: &serde_json::Map<String, Value>) {
    let (interval, radius, scale, stun, pure) = (
        nb(bb, "damage_interval"),
        nb(bb, "range_radius"),
        nb(bb, "damage_atk_scale"),
        nb(bb, "stun"),
        nb(bb, "pure_atk_scale"),
    );
    if interval > 0. && scale > 0. {
        let group = members.clone();
        b.every(
            interval,
            Rc::new(move |bt, _| {
                for &u in group.iter() {
                    if !on_field(bt, u) || bt.units[u].blocking.is_empty() {
                        continue;
                    }
                    let amount = scale * atk_of(bt, u);
                    let (x, y) = (bt.units[u].x, bt.units[u].y);
                    for e in bt.foes_in_radius(x, y, radius, false) {
                        if !bt.units[e].alive {
                            continue;
                        }
                        bt.deal_damage(
                            Some(u),
                            e,
                            DmgOpts {
                                amount,
                                typ: "true".into(),
                                can_dodge: Some(false),
                                tags: vec!["bond:kazimierz".into()],
                                ..Default::default()
                            },
                        );
                        if bt.units[e].alive && stun > 0. {
                            bt.apply_status(
                                e,
                                "stun",
                                StatusOpts {
                                    duration: Some(stun),
                                    source: Some(u),
                                    ..Default::default()
                                },
                            );
                        }
                    }
                }
            }),
            Owner::None,
            false,
        );
    }
    if pure <= 0. {
        return;
    }
    let group = members.clone();
    b.on(
        "damaged",
        Rc::new(move |bt, c| {
            let (Some(u), Some(t), Some(info)) = (c.source, c.target, c.info.as_ref()) else {
                return;
            };
            if !group.contains(&u)
                || !bt.units[u].blocking.is_empty()
                || bt.units[t].side != Side::Enemy
                || !bt.units[t].alive
            {
                return;
            }
            {
                let x = info.borrow();
                if x.attack_type != "NORMAL"
                    || x.typ == "element"
                    || tagged(&x, "hpLoss")
                    || tagged(&x, "bond:kazimierz")
                {
                    return;
                }
            }
            let amount = pure * atk_of(bt, u);
            bt.deal_damage_req(
                None,
                Some(u),
                t,
                DmgOpts {
                    amount,
                    typ: "true".into(),
                    can_dodge: Some(false),
                    attack_type: Some("ADDITION".into()),
                    tags: vec!["bond:kazimierz".into()],
                    ..Default::default()
                },
                None,
            );
        }),
        0.,
        Owner::None,
        false,
    );
}

pub(super) fn victoria(b: &mut Battle, pid: &str, eff: &str, members: Vec<usize>) {
    let bb = bb_of(b, "victoriaShip", eff, "act3autochess_bond_eff_victoria");
    install_victoria(b, pid, bb.clone(), members.clone());
    if !reached(b, pid, "victoriaShip", nb(&bb, "power_bond_char_cnt")) {
        return;
    }
    let p = pid.to_owned();
    b.on(
        "skillStart",
        Rc::new(move |bt, c| {
            let Some(u) = c.unit.filter(|u| members.contains(u)) else {
                return;
            };
            let dur = scaled(
                &bb,
                "share_equip_duration_base",
                "share_equip_duration_per_stack",
                bond_layers(bt, &p, "victoriaShip"),
                "share_equip_duration_max",
            );
            if dur <= 0. || bt.units[u].items.is_empty() {
                return;
            }
            for a in bt.ally_units.clone() {
                if a == u || !on_field(bt, a) || bt.units[a].kind != Kind::Op {
                    continue;
                }
                if (bt.units[u].tile_r - bt.units[a].tile_r).abs() <= 1
                    && (bt.units[u].tile_c - bt.units[a].tile_c).abs() <= 1
                {
                    crate::sim::content::items::lend(bt, u, a, dur);
                }
            }
        }),
        0.,
        Owner::None,
        false,
    );
}

pub(super) fn yan(b: &mut Battle, pid: &str, eff: &str, members: Vec<usize>) {
    let bb = bb_of(b, "yanShip", eff, "act1autochess_bond_eff_yan");
    let sp = bb_of(b, "yanShip", eff, "act1autochess_bond_eff_yan[spawn]");
    let (p, group) = (pid.to_owned(), members.clone());
    let apply: Rc<dyn Fn(&mut Battle)> = Rc::new(move |bt| {
        let bonus = nb(&bb, "base_atk") + nb(&bb, "atk_per_stack") * bond_layers(bt, &p, "yanShip");
        for &u in &group {
            passive_buff(bt, u, "bond:yan", direct_mods(bonus, 0., 0.));
        }
    });
    apply(b);
    on_layers(b, pid, "yanShip", apply);
    if !reached(b, pid, "yanShip", nb(&sp, "power_bond_char_cnt")) {
        return;
    }
    let extra = reached(b, pid, "yanShip", nb(&sp, "ex_bond_char_cnt"));
    b.on(
        "battleStart",
        Rc::new(move |bt, _| {
            const ID: &str = "enemy_9012_acloon";
            let Some(rec) = bt.data.get_enemy(ID) else { return };
            let raw = rec.raw.clone();
            let t = &raw["talents"]["bb"];
            let stats = &raw["stats"];
            let mut def = (*raw).clone();
            def["id"] = ID.into();
            def["profession"] = "CASTER".into();
            def["attackKind"] = "ranged".into();
            def["dmgType"] = "arts".into();
            def["canHitFly"] = true.into();
            def["projectile"] = "bolt".into();
            def["rangeGrid"] = serde_json::json!([[0, 0]]);
            let def = Rc::new(crate::sim::summons::normalize_inline_token(ID, &def));
            let (mut atk, mut hp) = (0., 0.);
            for &u in &members {
                if !on_field(bt, u) {
                    continue;
                }
                // A wildcard can receive the bonus but contributes no stats.
                if !unit_bonds(bt, u).iter().any(|s| s == "yanShip") {
                    continue;
                }
                atk += atk_of(bt, u);
                hp += bt.units[u].s().max_hp;
            }
            if hp <= 0. {
                return;
            }
            let stats_new = vec![
                ("atk".into(), stats["atk"].as_f64().unwrap_or(0.) + 0.30 * atk),
                ("maxHp".into(), stats["maxHp"].as_f64().unwrap_or(0.) + 0.30 * hp),
                ("blockCnt".into(), 0.),
            ];
            let (radius, speed) = (
                stats["rangeRadius"].as_f64().unwrap_or(2.),
                stats["moveSpeed"].as_f64().unwrap_or(1.) * 0.5,
            );
            let (targets, burn, fragile) = (
                t["1.attack@max_target"].as_f64().unwrap_or(3.),
                t["2.ep_damage_ratio"].as_f64().unwrap_or(0.2),
                t["2.damage_scale"].as_f64().unwrap_or(1.2) - 1.,
            );
            let sk = raw["skills"]
                .as_array()
                .and_then(|a| a.iter().find(|v| v["prefabKey"] == "Skill_2"))
                .cloned()
                .unwrap_or_default();
            for i in 0..if extra { 2 } else { 1 } {
                let anchor = members[0];
                let (r, c) = (bt.units[anchor].tile_r, bt.units[anchor].tile_c);
                let kit = crate::sim::content::Kit {
                    trait_: Some(crate::sim::content::ProfileOv {
                        can_hit_fly: Some(true),
                        max_targets: Some(targets),
                        attack: Some("ranged".into()),
                        dmg_type: Some("arts".into()),
                        projectile: Some("bolt".into()),
                        no_attack: Some(false),
                        ..Default::default()
                    }),
                    ..Default::default()
                };
                if let Some(u) = spawn_pursuer_token(bt, anchor, def.clone(), r, c, stats_new.clone(), kit) {
                    bt.units[u].motion = "FLY".into();
                    if extra {
                        passive_buff(
                            bt,
                            u,
                            "bond:yanyou",
                            vec![
                                ("atkMul".into(), nb(&sp, "atk")),
                                ("dmgTakenMul".into(), 1. - nb(&sp, "damage_resistance")),
                            ],
                        );
                    }
                    bt.units[u].hp = bt.units[u].s().max_hp;
                    follow(bt, u, radius, speed, i as f64 * 0.8, burn, fragile, &sk);
                }
            }
        }),
        0.,
        Owner::None,
        true,
    );
}

fn follow(b: &mut Battle, u: usize, radius: f64, speed: f64, dy: f64, burn: f64, fragile: f64, sk: &Value) {
    use crate::sim::queries::TargetRule;
    use std::cell::Cell;
    let rule = TargetRule {
        can_hit_fly: true,
        ..Default::default()
    };
    let (cd, duration, scale, rad) = (
        sk["cooldown"].as_f64().unwrap_or(15.),
        sk["bb"]["hit_duration"].as_f64().unwrap_or(20.),
        sk["bb"]["atk_scale"].as_f64().unwrap_or(0.6),
        sk["bb"]["range_radius"].as_f64().unwrap_or(1.),
    );
    let next = Cell::new(b.time + sk["initCooldown"].as_f64().unwrap_or(cd));
    let channel = Cell::new(None::<(usize, f64, f64)>);
    b.on(
        "tick",
        Rc::new(move |bt, c| {
            if !on_field(bt, u) {
                return;
            }
            let mut targets: Vec<_> = bt
                .enemies
                .clone()
                .into_iter()
                .filter(|&e| bt.can_target_enemy(Some(u), e, Some(rule)))
                .collect();
            bt.sort_enemy_targets(u, &mut targets, None);
            if let Some((e, end, _)) = channel.get() {
                if end <= bt.time || !targets.contains(&e) || bt.units[u].s().flags.has("silence") {
                    channel.set(None);
                    next.set(bt.time + cd);
                    if let Some(p) = bt.units[u].profile.as_mut() {
                        Rc::make_mut(p).no_attack = false;
                    }
                }
            }
            if !bt.units[u].can_act() {
                return;
            }
            if let Some(t) = channel.get().map(|v| v.0).or_else(|| targets.first().copied()) {
                let (x, y) = (bt.units[t].x - bt.units[u].x, bt.units[t].y + dy - bt.units[u].y);
                let dist = x.hypot(y);
                if dist > 0.25 && !bt.units[u].s().flags.has("noMove") {
                    let f = (speed * c.dt).min(dist - 0.25) / dist;
                    bt.units[u].x += f * x;
                    bt.units[u].y += f * y;
                }
            }
            let (x, y) = (bt.units[u].x, bt.units[u].y);
            let mut keys = vec![];
            for r in (y - radius).floor() as i32..=(y + radius).ceil() as i32 {
                for col in (x - radius).floor() as i32..=(x + radius).ceil() as i32 {
                    if bt.grid.in_rect(r, col) && (col as f64 - x).hypot(r as f64 - y) <= radius + 1e-8 {
                        keys.push(r * crate::sim::COLS + col);
                    }
                }
            }
            bt.units[u].range_keys = keys;
            if next.get() <= bt.time && channel.get().is_none() && !bt.units[u].s().flags.has("silence") {
                if let Some(&e) = targets
                    .iter()
                    .find(|&&e| crate::sim::content::kits::body_in_range(bt, e, &bt.units[u].range_keys))
                {
                    channel.set(Some((e, bt.time + duration, bt.time)));
                    if let Some(p) = bt.units[u].profile.as_mut() {
                        Rc::make_mut(p).no_attack = true;
                    }
                }
            }
            if let Some((e, end, at)) = channel.get() {
                if bt.time + 1e-8 >= at {
                    channel.set(Some((e, end, at + 1.)));
                    let (x, y) = (bt.units[e].x, bt.units[e].y);
                    let amount = atk_of(bt, u) * scale;
                    for hit in bt.foes_in_radius(x, y, rad, true) {
                        bt.deal_damage(
                            Some(u),
                            hit,
                            DmgOpts {
                                amount,
                                typ: "arts".into(),
                                tags: vec!["flame".into()],
                                ..Default::default()
                            },
                        );
                    }
                }
            }
        }),
        0.,
        Owner::Unit(u),
        false,
    );
    b.every(
        0.2,
        Rc::new(move |bt, _| {
            if !on_field(bt, u) {
                return;
            }
            let (x, y) = (bt.units[u].x, bt.units[u].y);
            for e in bt.foes_in_radius(x, y, 1.5, false) {
                bt.apply_status(
                    e,
                    "elemFragile",
                    StatusOpts {
                        duration: Some(0.4),
                        source: Some(u),
                        value: Some(fragile),
                        ..Default::default()
                    },
                );
            }
        }),
        Owner::Unit(u),
        true,
    );
    b.on(
        "elementHit",
        Rc::new(move |_, c| {
            if c.target == Some(u) {
                if let Some(d) = &c.info {
                    d.borrow_mut().cancel = true;
                }
            }
        }),
        0.,
        Owner::Unit(u),
        false,
    );
    b.on(
        "damaged",
        Rc::new(move |bt, c| {
            if c.source != Some(u)
                || c.amount <= 0.
                || c.info
                    .as_ref()
                    .is_none_or(|x| matches!(x.borrow().typ.as_str(), "element" | "elemental"))
            {
                return;
            }
            if let Some(e) = c
                .target
                .filter(|&e| bt.units[e].side == Side::Enemy && bt.units[e].hp > 0.)
            {
                let amount = burn * atk_of(bt, u);
                bt.deal_damage(
                    Some(u),
                    e,
                    DmgOpts {
                        amount,
                        typ: "element".into(),
                        element: Some("burn".into()),
                        tags: vec!["yanyou".into()],
                        ..Default::default()
                    },
                );
            }
        }),
        0.,
        Owner::Unit(u),
        false,
    );
}
