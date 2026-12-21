//! Focused tests exercise the actual spawn hooks, targeting and clock.
use serde_json::json;
use std::{rc::Rc, sync::Once};
use stronghold_rs::sim::{
    attack::{elem_idx, DmgOpts},
    content::enemies::{ab_of_opt, attack_turn_skill, Ability},
    defs::SimData,
    hooks::Ctx,
    status::StatusOpts,
    Battle, UId, FP_SCALE,
};

const LUCIEN: &str = "enemy_2016_csphtm";
const PHANTOM: &str = "enemy_2017_csphts";
const TERMINAL: &str = "enemy_10077_mpbarr";

fn data() -> Rc<SimData> {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        for name in ["SH_REAL_FIXES", "SH_DEV_FIXES", "SH_LIVE_LAYERS"] {
            std::env::set_var(name, "all");
        }
    });
    thread_local! {
        static DATA: Rc<SimData> = Rc::new(SimData::load(concat!(env!("CARGO_MANIFEST_DIR"),"/../data/simdata_v3_1_1_diy_p1.json")));
    }
    DATA.with(Rc::clone)
}

fn battle(key: &str, n: usize) -> (Battle, UId, Vec<UId>) {
    battle_with_op(key, n, "chess_char_1_01_a")
}
fn battle_with_op(key: &str, n: usize, chess: &str) -> (Battle, UId, Vec<UId>) {
    battle_with_bonds(key, n, chess, 1, json!({}))
}
fn battle_with_bonds(
    key: &str,
    n: usize,
    chess: &str,
    skill: i64,
    bonds: serde_json::Value,
) -> (Battle, UId, Vec<UId>) {
    let route = json!({"motion":"WALK","start":[9,5],"end":[9,2],"checkpoints":[]});
    let units: Vec<_> = (0..n)
        .map(|i| json!({"uid":i+1,"col":3+i,"row":9,"chessId":chess,"skillIndex":skill,"potential":1}))
        .collect();
    let spec = json!({"kind":"normal","stageId":"act3autochess_m02","round":1,"timeLimit":90,
        "waveTemplate":{"routes":[route]}, "routes":[route],
        "players":[{"playerId":"probe","coords":"field","units":units,"bonds":bonds}],
        "spawns":[{"enemyKey":key,"time":0,"count":1,"routeIndex":0}]});
    let mut b = Battle::new(data(), &spec, 1, "probe");
    b.start();
    b.process_spawns();
    let e = b.enemies[0];
    let us = b.players[0].units.clone();
    assert_eq!(us.len(), n);
    for &u in &us {
        assert!(b.units[u].deployed);
        b.units[u].base.max_hp = 1e6;
        b.units[u].hp = 1e6;
        b.units[u].mark_dirty();
    }
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
    (b, e, us)
}
#[test]
fn arcane_res_reduction_does_not_create_vulnerability() {
    // Isolate the enemy-side effect from attack riders by using sourceless hits.
    let (mut b, e, _) = battle_with_bonds(
        "enemy_1381_winman",
        1,
        "chess_char_6_16_a",
        2,
        json!({"arcaneShip":{"count":3,"tier":2,"active":true,"layers":318}}),
    );
    b.units[e].base.res = 2.;
    b.units[e].mark_dirty();
    let hit = |b: &mut Battle| {
        let before = b.units[e].hp;
        b.deal_damage(
            None,
            e,
            DmgOpts {
                amount: 100.,
                typ: "arts".into(),
                ..Default::default()
            },
        );
        before - b.units[e].hp
    };
    for expected in [98., 99., 100., 100., 100.] {
        let amount = hit(&mut b);
        assert!((amount - expected).abs() < 1e-6, "damage {amount}");
    }
    // Extra stacks still offset later RES gains.
    b.units[e].base.res += 10.;
    b.units[e].mark_dirty();
    assert!((hit(&mut b) - 93.).abs() < 1e-6);
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
}

#[test]
fn arcane_distinguishes_gauge_from_elemental_hp_damage() {
    let (mut b, e, us) = battle_with_bonds(
        "enemy_1381_winman",
        1,
        "chess_char_6_16_a",
        2,
        json!({"arcaneShip":{"count":2,"tier":1,"active":true,"layers":30}}),
    );
    let u = us[0];
    let hit = |b: &mut Battle, typ: &str| {
        b.deal_damage(
            Some(u),
            e,
            DmgOpts {
                amount: 10.,
                typ: typ.into(),
                element: Some("burn".into()),
                ..Default::default()
            },
        );
    };
    let hp = b.units[e].hp;
    hit(&mut b, "element");
    b.time += b.dt;
    b.run_scheduled();
    assert!(b.units[e].elem[elem_idx("burn").unwrap()] > 0.);
    assert_eq!(b.units[e].hp, hp);

    hit(&mut b, "elemental");
    let direct = b.units[e].hp;
    assert!(direct < hp);
    b.time += b.dt;
    b.run_scheduled();
    let with_rider = b.units[e].hp;
    assert!(with_rider < direct);
    // Talulah's rider itself builds burn. That gauge gain cannot start a new rider.
    b.time += b.dt;
    b.run_scheduled();
    assert_eq!(b.units[e].hp, with_rider);
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
}

#[test]
fn bgsnow_block_reveals_but_does_not_override_ranged_selection() {
    let (mut b, e, us) =
        battle_with_bonds("enemy_1019_jshoot_2", 1, "chess_char_5_23_a", 1, json!({}));
    let u = us[0];
    b.queue_spawn(
        &json!({"enemyKey":"enemy_1381_winman","time":0,"routeIndex":0,"pos":[9,4]}),
        true,
    );
    b.process_spawns();
    let other = b.enemies[1];
    let profile = stronghold_rs::sim::ai::effective_profile(&b, u);
    assert!(b.enemy_stealthed(e));
    block(&mut b, e, u);
    assert!(!b.enemy_stealthed(e));
    assert!(b.remaining_distance(other) < b.remaining_distance(e));
    let mut candidates = vec![e, other];
    b.sort_enemy_targets(u, &mut candidates, profile.priority.as_deref());
    assert_eq!(candidates, [other, e]);
    b.sort_enemy_targets(u, &mut candidates, None);
    assert_eq!(candidates, [e, other]);
    b.units[u].range_keys.clear();
    assert!(stronghold_rs::sim::ai::acquire_targets(&mut b, u, &profile).is_empty());
}

fn kit(b: &Battle, e: UId) -> Vec<Rc<Ability>> {
    ab_of_opt(b, e).unwrap().borrow().list.clone()
}
fn tick(b: &mut Battle) {
    b.time += b.dt;
    b.emit(
        "tick",
        &mut Ctx {
            dt: b.dt,
            ..Default::default()
        },
    );
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
}
fn block(b: &mut Battle, e: UId, u: UId) {
    b.units[e].blocked_by = Some(u);
    b.units[u].blocking.push(e);
    b.emit(
        "blocked",
        &mut Ctx {
            enemy: Some(e),
            unit: Some(u),
            ..Default::default()
        },
    );
}
fn status(b: &mut Battle, e: UId, key: &str, force: bool) -> bool {
    b.apply_status(
        e,
        key,
        StatusOpts {
            duration: Some(2.),
            force,
            ..Default::default()
        },
    )
}
#[test]
fn bomber_drops_at_interval_and_checks_colliders_only_at_impact() {
    let (mut b, e, us) = battle("enemy_10147_nsbomb", 3);
    b.units[e].x = 5.15;
    let atk = b.units[e].s().atk;
    let def = b.units[us[1]].s().def;
    for _ in 0..75 {
        tick(&mut b);
        b.run_scheduled();
    }
    assert!(us.iter().all(|&u| b.units[u].hp == 1e6));
    b.units[e].x = 3.;
    b.units[us[2]].x = 7.;
    for _ in 0..14 {
        tick(&mut b);
        b.run_scheduled();
    }
    assert_eq!(b.units[us[1]].hp, 1e6);
    for _ in 0..2 {
        tick(&mut b);
        b.run_scheduled();
    }
    assert_eq!(b.units[us[0]].hp, 1e6);
    assert_eq!(b.units[us[1]].hp, 1e6 - (2. * atk - def));
    assert_eq!(b.units[us[2]].hp, 1e6);
    block(&mut b, e, us[0]);
    for _ in 0..75 {
        tick(&mut b);
        b.run_scheduled();
    }
    assert_eq!(b.units[us[0]].hp, 1e6);
}

#[test]
fn both_slugs_fire_at_close_range_and_burn_on_impact() {
    for key in ["enemy_1305_mhslim", "enemy_1305_mhslim_2"] {
        let (mut b, e, us) = battle(key, 1);
        let u = us[0];
        assert_eq!(b.units[e].def.enemy().attack_anim, Some((1., Some((2.0_f32 / 3.) as f64))));
        b.units[e].x = 3.65;
        b.units[e].atk_cd = 0.;
        block(&mut b, e, u);
        let dt = b.dt;
        let atk = b.units[e].s().atk;
        b.units[u].base.res = 30.;
        b.units[u].mark_dirty();
        for _ in 0..60 {
            stronghold_rs::sim::ai::update_enemy(&mut b, e, dt);
            if !b.projectiles.is_empty() {
                break;
            }
        }
        assert_eq!(b.projectiles.len(), 1);
        assert_eq!(b.projectiles[0].speed, 5.);
        assert_eq!(b.units[u].elem[0], 0.);
        assert_eq!(b.units[u].hp, 1e6);
        for _ in 0..5 {
            b.projectiles_update(dt);
        }
        assert_eq!(b.units[u].elem[0], atk);
        assert!((1e6 - b.units[u].hp - atk * 0.7).abs() < 1e-5);
        b.units[u].elem[0] = 1000. - atk;
        let hit = DmgOpts { amount: atk, typ: "arts".into(), is_attack: true, ..Default::default() };
        let hp = b.units[u].hp;
        b.deal_damage(Some(e), u, hit.clone());
        assert!((hp - b.units[u].hp - atk * 0.7 - 1200. * 0.9).abs() < 1e-5);
        assert_eq!(b.units[u].s().res, 10.);
        assert_eq!(b.units[u].find_buff("burnBurst").unwrap().borrow().time_left, 10.);
        let hp = b.units[u].hp;
        b.deal_damage(Some(e), u, hit);
        assert!((hp - b.units[u].hp - atk * 0.9).abs() < 1e-5);
        assert_eq!(b.error_count, 0);
    }
}

#[test]
fn mirror_converts_pre_reduction_damage_on_defender() {
    let (mut b, e, us) = battle_with_op("enemy_1305_mhslim", 1, "chess_char_1_20_a");
    let u = us[0];
    assert!(b.skill_activate(u, "test", true));
    let amount = b.units[u].s().def + 500.;
    let hp = b.units[u].hp;
    b.deal_damage(Some(e), u, DmgOpts { amount, typ: "phys".into(), ..Default::default() });
    let anger = elem_idx("rampage").unwrap();
    assert!((hp - b.units[u].hp - 350.).abs() < 1e-5);
    assert!((b.units[u].elem[anger] - 75.).abs() < 1e-5);
    assert_eq!(b.units[e].elem[anger], 0.);
    assert_eq!(b.error_count, 0);
}

#[test]
fn lucien_blinks_before_pulse_and_leaves_a_non_recursive_phantom() {
    let (mut b, e, us) = battle(LUCIEN, 1);
    assert_eq!(b.units[e].s().def_ignore_pct, 0.4);
    assert_eq!(b.units[e].s().dodge_phys, 0.4);
    assert_eq!(b.units[e].s().dodge_arts, 0.4);
    let u = us[0];
    b.units[e].x = 4.;
    block(&mut b, e, u);
    assert_eq!(b.units[e].s().dodge_phys, 0.);
    let list = kit(&b, e);
    assert_eq!(list.len(), 3);
    assert_eq!((list[1].getn("left"), list[2].getn("left")), (5., 10.));
    // Only the original position is within pulse range of this target.
    b.units[u].x = 5.;
    b.units[e].atk_cd = 0.;
    for a in &list[1..] {
        a.set("left", 0.into());
    }
    tick(&mut b);
    assert_eq!(list[2].getn("left"), 15.);
    assert_eq!(list[1].getn("casts"), 0.);
    assert_eq!(b.units[e].blocked_by, None);
    assert!(!b.units[u].blocking.contains(&e));
    assert_eq!(b.units[e].s().dodge_phys, 0.4);
    assert_eq!(b.units[e].x, 2.5);
    assert_eq!(b.enemies.len(), 2);
    let ph = b.enemies[1];
    assert_eq!(b.units[ph].def_id, PHANTOM);
    assert_eq!((b.units[ph].x, b.units[ph].y), (4., 9.));
    assert_eq!(kit(&b, ph).len(), 2);
}
#[test]
fn pulse_requires_visible_target_and_hits_camouflage_once() {
    for key in [LUCIEN, PHANTOM] {
        let (mut b, e, us) = battle(key, 2);
        let pulse = kit(&b, e)[1].clone();
        pulse.set("left", 0.into());
        for &u in &us {
            assert!(status(&mut b, u, "camou", false));
        }
        assert!(attack_turn_skill(&mut b, e, true).is_none());
        b.remove_buff_key(us[0], "camou");
        pulse.set("left", (42_950. / FP_SCALE).into());
        assert!(attack_turn_skill(&mut b, e, true).is_none());
        pulse.set("left", (42_949. / FP_SCALE).into());
        assert!(attack_turn_skill(&mut b, e, true).is_some());
        for &u in &us {
            assert!(b.units[u].hp < 1e6);
            let expected = b.units[e].s().atk * 0.2;
            assert_eq!(b.units[u].elem[elem_idx("neural").unwrap()], expected);
        }
        assert_eq!(pulse.getn("casts"), 1.);
        assert_eq!(
            pulse.getn("left"),
            10. + (pulse.clip as f32 as f64 * FP_SCALE).trunc() / FP_SCALE
        );
        assert_eq!(b.error_count, 0, "{:?}", b.errors);
    }
}
#[test]
fn terminal_clock_matches_integer_oracle_and_respects_silence() {
    let (mut b, e, _) = battle(TERMINAL, 1);
    let skill = kit(&b, e)[0].clone();
    let step = (b.dt * FP_SCALE) as i64;
    assert_eq!(b.dt * FP_SCALE, step as f64);
    for (n, seconds) in [(1, 3_i64), (2, 5), (3, 5)] {
        // Independent integer reference for abs(remaining) < round(2^32/100000).
        let epsilon = ((1_i64 << 32) + 50_000) / 100_000;
        let ticks = (seconds * (1_i64 << 32) - epsilon) / step + 1;
        for k in 1..ticks {
            tick(&mut b);
            assert_eq!(
                skill.getn("left") * FP_SCALE,
                (seconds * (1_i64 << 32) - step * k) as f64
            );
        }
        assert_eq!(b.enemies.len(), n);
        if n == 1 {
            assert!(status(&mut b, e, "silence", false));
            tick(&mut b);
            assert_eq!(b.enemies.len(), n);
            b.remove_buff_key(e, "silence");
        }
        tick(&mut b);
        assert_eq!(skill.getn("left"), 5.);
        assert_eq!(b.enemies.len(), n + 1);
        let child = b.enemies[n];
        assert_eq!(b.units[child].def_id, "enemy_10073_mpcar");
        assert_eq!((b.units[child].x, b.units[child].y), (5., 8.95));
    }
}
#[test]
fn hunter_only_reacts_when_unblocked_and_ready() {
    let (mut b, e, us) = battle("enemy_2135_shkrbt", 1);
    let u = us[0];
    let hit = |b: &mut Battle| {
        b.deal_damage(
            Some(u),
            e,
            DmgOpts {
                amount: 1.,
                typ: "true".into(),
                is_attack: true,
                ..Default::default()
            },
        );
    };
    block(&mut b, e, u);
    hit(&mut b);
    assert_eq!(b.units[e].x, 5.);
    b.unblock(e);
    // No valid exit at (10, 0) on this stage. A failed search cannot use the cooldown.
    b.units[e].route.legs[0].r = 10.;
    b.units[e].route.legs[0].c = 0.;
    hit(&mut b);
    assert_eq!(b.units[e].x, 5.);
    assert_eq!(kit(&b, e)[0].getn("next"), 0.);
    b.units[e].route.legs[0].r = 9.;
    b.units[e].route.legs[0].c = 2.;
    hit(&mut b);
    assert_eq!((b.units[e].x, b.units[e].y), (4., 9.));
    b.units[u].x = 2.;
    b.time = 30. - 42_950. / FP_SCALE;
    hit(&mut b);
    assert_eq!(b.units[e].x, 4.);
    b.time = 30.;
    hit(&mut b);
    assert_eq!(b.units[e].x, 3.);
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
}
#[test]
fn breaker_prioritizes_blocker_and_distributes_ground_impacts() {
    let (mut b, e, us) = battle("enemy_10123_uareap", 3);
    assert_eq!(b.units[e].block_weight, 3.);
    b.units[e].x = 4.;
    let [a, c, d] = us[..] else { panic!() };
    block(&mut b, e, a);
    assert!(status(&mut b, c, "taunt", false));
    assert!(status(&mut b, d, "camou", false));
    kit(&b, e)[1].set("left", 0.into());
    assert!(attack_turn_skill(&mut b, e, true).is_some());
    assert_eq!(
        b.projectiles.iter().map(|p| p.tx).collect::<Vec<_>>(),
        vec![3., 4., 3.]
    );
    assert_eq!(b.units[a].hp, 1e6);
    b.projectiles_update(1.);
    assert!(b.units[a].hp < b.units[d].hp && b.units[d].hp < 1e6);
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
}
#[test]
fn plant_digest_locks_one_victim_and_releases_on_death() {
    let (mut b, e, us) = battle("enemy_10003_trwlpl_2", 2);
    b.units[e].x = 4.;
    assert!(b.units[e].eprofile.block_free);
    assert!(status(&mut b, us[1], "camou", false));
    assert!(attack_turn_skill(&mut b, e, true).is_some());
    assert!(b.units[us[1]].alive && !b.units[us[0]].alive);
    assert_eq!(b.units[us[0]].respawn_at, 20.);
    for key in ["stun", "freeze", "levitate", "fear", "sleep"] {
        assert!(!status(&mut b, e, key, false), "{key}");
    }
    assert!(b.units[e].s().flags.has("noMove"));
    b.time = 5.;
    b.kill(e, None);
    assert_eq!(b.units[us[0]].respawn_at, 5.);
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
}
#[test]
fn predator_eats_only_a_shell_in_contact() {
    let (mut b, e, us) = battle("enemy_1438_dspred", 1);
    assert!(attack_turn_skill(&mut b, e, true).is_none());
    let shell = b
        .spawn_device_ex("trap_156_dsshell", 9, 4, 100., false, "shell", 0.)
        .unwrap();
    assert!(attack_turn_skill(&mut b, e, true).is_none());
    b.units[e].x = 4.5;
    block(&mut b, e, us[0]);
    assert!(attack_turn_skill(&mut b, e, true).is_none());
    assert!(b.units[shell].alive);
    b.unblock(e);
    let (hp, atk) = (b.units[e].s().max_hp, b.units[e].s().atk);
    assert!(attack_turn_skill(&mut b, e, true).is_some());
    assert!(!b.units[shell].alive);
    assert_eq!(b.units[e].s().max_hp, hp * 1.7);
    assert_eq!(b.units[e].s().atk, atk * 1.4);
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
}
#[test]
fn mapped_immunities_and_force_override() {
    for (id, key) in [
        ("enemy_1430_lrrook", "disarm"),
        ("enemy_1521_dslily", "attract"),
        ("enemy_9027_acfnca", "groundbind"),
        (LUCIEN, "freeze"),
    ] {
        let (mut b, e, _) = battle(id, 1);
        assert!(!status(&mut b, e, key, false), "{key}");
        assert!(status(&mut b, e, key, true), "{key}");
        let (mut b, e, _) = battle(TERMINAL, 1);
        assert!(status(&mut b, e, key, false), "{key}");
    }
}

#[test]
fn skill_priority_filters_before_breaking_ties_and_replaces_basic_attack() {
    use stronghold_rs::sim::content::enemies::attach;
    let (mut b, e, us) = battle(TERMINAL, 1);
    let make = |pr, valid| Ability {
        cd: Some(5.),
        icd: 0.,
        pr,
        atk: true,
        own: false,
        cond: Some(Rc::new(move |_, _, _| valid)),
        fire: Some(Rc::new(|_, _, _| {})),
        ..Default::default()
    };
    attach(
        &mut b,
        e,
        vec![
            make(1., true),
            make(4., false),
            make(3., true),
            make(3., true),
        ],
    );
    let list = kit(&b, e);
    let mut c = Ctx {
        attacker: Some(e),
        targets: vec![us[0]],
        ..Default::default()
    };
    assert!(attack_turn_skill(&mut b, e, true).is_none());
    b.emit("beforeAttack", &mut c);
    assert!(c.targets.is_empty());
    assert_eq!(list[1].getn("casts") + list[2].getn("casts"), 0.);
    assert_eq!(list[3].getn("casts") + list[4].getn("casts"), 1.);
    assert!(b.units[e].atk_cd > 0.);
    assert!(attack_turn_skill(&mut b, e, false).is_some());
    assert_eq!(list[3].getn("casts"), 1.);
    assert_eq!(list[4].getn("casts"), 1.);
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
}
#[test]
fn targeting_orders_blocker_then_taunt_then_latest_and_excludes_sleep() {
    let (mut b, e, us) = battle("enemy_10123_uareap", 3);
    let [a, c, d] = us[..] else { panic!() };
    b.units[a].aggro_seq = 1;
    b.units[c].aggro_seq = 2;
    b.units[d].aggro_seq = 3;
    let mut ordered = us.clone();
    b.sort_ally_targets(e, &mut ordered);
    assert_eq!(ordered, [d, c, a]);
    assert!(status(&mut b, c, "taunt", false));
    b.sort_ally_targets(e, &mut ordered);
    assert_eq!(ordered, [c, d, a]);
    block(&mut b, e, a);
    b.sort_ally_targets(e, &mut ordered);
    assert_eq!(ordered, [a, c, d]);
    assert!(status(&mut b, a, "camou", false));
    assert!(b.can_target_ally(e, a, true));
    b.unblock(e);
    assert!(!b.can_target_ally(e, a, true));
    for (u, flag) in [(c, "sleep"), (d, "stealth")] {
        assert!(status(&mut b, u, flag, false));
        assert!(!b.can_target_ally(e, u, true));
    }
    kit(&b, e)[1].set("left", 0.into());
    assert!(attack_turn_skill(&mut b, e, true).is_none());
}
#[test]
fn phantom_normal_hit_deals_neural_only_for_attacks() {
    let (mut b, e, us) = battle(PHANTOM, 1);
    let u = us[0];
    for is_attack in [false, true] {
        b.deal_damage(
            Some(e),
            u,
            DmgOpts {
                amount: 100.,
                typ: "phys".into(),
                is_attack,
                can_dodge: Some(false),
                ..Default::default()
            },
        );
        let expected = if is_attack {
            b.units[e].s().atk * 0.2
        } else {
            0.
        };
        assert_eq!(b.units[u].elem[elem_idx("neural").unwrap()], expected);
    }
}

#[test]
fn undefined_blade_fields_do_not_grant_permanent_immunity() {
    for key in ["enemy_9014_acstma", "enemy_9015_acstmb"] {
        for k in ["stun", "freeze", "disarm", "palsy"] {
            let (mut b, e, _) = battle(key, 1);
            assert!(status(&mut b, e, k, false), "{key} {k}");
            assert!(!status(&mut b, e, "silence", false));
            assert_eq!(b.error_count, 0, "{:?}", b.errors);
        }
    }
}
#[test]
fn timed_digest_expires_and_restores_status_and_target_selection() {
    let (mut b, e, us) = battle("enemy_10003_trwlpl_2", 2);
    b.units[e].x = 4.;
    assert!(attack_turn_skill(&mut b, e, true).is_some());
    b.time = 19.;
    b.tick_buffs(19.);
    assert!(!status(&mut b, e, "stun", false));
    assert!(b.units[e].s().flags.has("noMove"));
    b.time = 20.;
    b.tick_buffs(1.);
    assert!(!b.units[e].s().flags.has("noMove"));
    assert!(status(&mut b, e, "stun", false));
    assert_eq!(us.iter().filter(|&&u| b.units[u].alive).count(), 1);
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
}

#[test]
fn giant_spider_restarts_its_five_second_timer_on_the_summoning_frame() {
    for id in ["enemy_1133_harchn", "enemy_1133_harchn_2"] {
        let (mut b, e, _) = battle(id, 1);
        let list = kit(&b, e);
        let summon = list.iter().find(|a| a.cd == Some(5.)).unwrap();
        // At 150 ordinary frames the raw remainder is +20,480. That is
        // inside the zero window, one frame before strict zero.
        assert_eq!((5. - 150. * b.dt) * FP_SCALE, 20_480.);
        for n in 1..=3 {
            for _ in 0..149 {
                tick(&mut b);
            }
            assert_eq!(b.enemies.len(), n);
            assert!(summon.getn("left") > b.dt);
            tick(&mut b);
            assert_eq!(b.enemies.len(), n + 1);
            assert_eq!(summon.getn("left"), 5.);
            let child = b.enemies[n];
            let expected = &b.units[e].def.enemy().v["skills"][0]["bbStr"]["enemy_key"];
            assert_eq!(b.units[child].def_id, expected.as_str().unwrap());
        }
    }
}

#[test]
fn full_frame_updates_position_before_spawn_and_does_not_tick_child_twice() {
    let (mut b, e, us) = battle(TERMINAL, 1);
    let u = us[0];
    b.units[u].base.atk = 0.;
    b.units[u].mark_dirty();
    b.units[e].x = 4.51;
    b.units[e].base.move_speed = 1.;
    b.units[e].mark_dirty();
    let timer = kit(&b, e)[0].clone();
    timer.set("left", b.dt.into());
    b.step();
    assert_eq!(b.tick_count, 1);
    assert!(b.units[e].x < 4.5);
    assert_eq!(b.enemies.len(), 2);
    let child = b.enemies[1];
    assert_eq!((b.units[child].x, b.units[child].y), (4., 8.95));
    assert_eq!(timer.getn("left"), 5.);
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
}

#[test]
fn natural_spider_spawn_uses_the_150th_full_battle_step() {
    let (mut b, e, _) = battle("enemy_1133_harchn", 1);
    // Keep this lane open long enough to observe the parent without killing it.
    b.units[e].base.max_hp = 1e6;
    b.units[e].base.move_speed = 0.;
    b.units[e].hp = 1e6;
    b.units[e].mark_dirty();
    for _ in 0..149 {
        b.step();
    }
    assert_eq!(b.enemies.len(), 1);
    b.step();
    assert_eq!(b.tick_count, 150);
    assert_eq!(b.enemies.len(), 2);
    assert_eq!(b.units[b.enemies[1]].def_id, "enemy_1137_plasm");
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
}

fn active_bond(bond: &str) -> (Battle, UId) {
    let data = data();
    let members = data.raw_bond(bond).unwrap()["members"].as_array().unwrap();
    let units: Vec<_> = members
        .iter()
        .take(6)
        .enumerate()
        .map(|(i, v)| {
            let id = v.as_str().unwrap();
            let d = &data.chess[&format!("{id}|{}", data.loadouts[id])];
            json!({"uid":i+1,"chessId":id,"potential":1,"skillIndex":d.loadout["skillIndex"],
            "moduleId":d.loadout["moduleId"],"row":10+i/3,"col":3+i%3})
        })
        .collect();
    let route = json!({"motion":"WALK","start":[9,5],"end":[9,2]});
    let spec = json!({"kind":"normal","stageId":"act3autochess_m02","round":1,"timeLimit":60,
        "waveTemplate":{"routes":[route]},"routes":[route],
        "players":[{"playerId":"probe","coords":"field","units":units,
            "bonds":{(bond):{"active":true,"count":6,"tier":2,"layers":1}}}],
        "spawns":[{"enemyKey":"enemy_1000_gopro_2","time":0,"count":1,"routeIndex":0}]});
    let mut b = Battle::new(data, &spec, 1, "probe");
    b.start();
    b.process_spawns();
    assert_eq!(b.players[0].units.len(), 6);
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
    let e = b.enemies[0];
    (b, e)
}
#[test]
fn six_yan_apply_elemental_damage_without_spawning_a_dragon() {
    let (mut b, e) = active_bond("yanShip");
    let u = b.players[0].units[0];
    assert!(b.units[u].find_buff("bond:yan").is_some());
    assert_eq!(b.units[e].elem.iter().sum::<f64>(), 0.);
    b.deal_damage(
        Some(u),
        e,
        DmgOpts {
            amount: 10.,
            typ: "true".into(),
            is_attack: true,
            ..Default::default()
        },
    );
    let expected = b.units[u].s().atk * 0.2;
    assert!((b.units[e].elem.iter().sum::<f64>() - expected).abs() < 1e-7);
    assert!(!b.units.iter().any(|u| u.def_id == "enemy_9012_acloon"));
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
}
#[test]
fn six_kjerag_schedule_cold_wind_without_spawning_a_giant() {
    let (mut b, e) = active_bond("kjeragShip");
    b.time = 24.99;
    b.run_scheduled();
    assert!(b.units[e].find_buff("cold").is_none());
    b.time = 25.;
    b.run_scheduled();
    assert!(b.units[e].find_buff("cold").is_some());
    assert!(!b.units.iter().any(|u| u.def_id == "enemy_9024_acsgnt"));
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
}

#[test]
fn six_lethania_spawn_chorus_as_an_ally_on_enemy_death() {
    let (mut b, e) = active_bond("lethaniaShip");
    // Hit the upper bound of the table's 0.3 + 0.001 * layers chance.
    b.players[0].bonds["lethaniaShip"]["layers"] = json!(700);
    assert!(!b.units.iter().any(|u| u.def_id == "enemy_9026_acltm"));
    let killer = b.players[0].units[0];
    b.kill(e, Some(killer));
    let chorus = b
        .ally_units
        .iter()
        .copied()
        .find(|&u| b.units[u].def_id == "enemy_9026_acltm")
        .unwrap();
    assert!(b.units[chorus].alive && b.units[chorus].deployed);
    assert_eq!(b.units[chorus].owner_id.as_deref(), Some("probe"));
    assert!(!b.enemies.contains(&chorus));
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
}
