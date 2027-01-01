//! Focused tests exercise the actual spawn hooks, targeting and clock.
mod support;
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
        std::env::set_var("SH_GUN_TRACE", "1");
        std::env::set_var("SH_GUN_BLOCK", "1");
        for name in ["SH_REAL_FIXES", "SH_DEV_FIXES", "SH_LIVE_LAYERS", "SH_STRIKE_PROFILE"] {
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
    let units: Vec<_> = (0..n)
        .map(|i| json!({"uid":i+1,"col":3+i,"row":9,"chessId":chess,"skillIndex":skill,"potential":1}))
        .collect();
    battle_roster(key, units, bonds)
}

fn battle_roster(key: &str, units: Vec<serde_json::Value>, bonds: serde_json::Value) -> (Battle, UId, Vec<UId>) {
    battle_wave(key, 1, units, bonds)
}

fn battle_wave(key: &str, count: usize, units: Vec<serde_json::Value>, bonds: serde_json::Value) -> (Battle, UId, Vec<UId>) {
    let n = units.len();
    let route = json!({"motion":"WALK","start":[9,5],"end":[9,2],"checkpoints":[]});
    let spec = json!({"kind":"normal","flags":{"queuedLead":0},"stageId":"act3autochess_m02","round":1,"timeLimit":90,
        "waveTemplate":{"routes":[route]}, "routes":[route],
        "players":[{"playerId":"probe","coords":"field","units":units,"bonds":bonds}],
        "spawns":[{"enemyKey":key,"time":0,"count":count,"routeIndex":0}]});
    let mut b = Battle::new(data(), &spec, 1, "probe");
    b.start();
    support::spawn_at_zero(&mut b);
    let e = b.enemies[0];
    // Some operators (e.g. Closure) deploy a token at battle start.
    let us: Vec<_> = b.players[0].units.iter().copied()
        .filter(|&u| b.units[u].kind == stronghold_rs::sim::unit::Kind::Op).collect();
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
fn tombstone_does_not_apply_isw_df_stage_penalties() {
    let (mut b, e, us) = battle("enemy_2008_flking", 1);
    let u = us[0];
    let before = b.units[u].s().clone();
    let dp = b.players[0].dp;
    for _ in 0..30 {
        b.step();
    }
    assert!(b.units[e].alive && b.units[u].deployed);
    let after = b.units[u].s();
    let expected = dp + 30. * b.dt * b.flags.dp_per_sec;
    let actual = b.players[0].dp;
    assert!((actual - expected).abs() < 1e-8, "DP after 30 steps: {actual} vs {expected}");
    assert_eq!(
        (after.atk, after.def, after.redeploy_mul),
        (before.atk, before.def, before.redeploy_mul)
    );
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
}

#[test]
fn tombstone_still_refreshes_its_own_shield() {
    let (mut b, e, us) = battle("enemy_2008_flking", 1);
    b.units[e].base.move_speed = 0.;
    b.units[e].mark_dirty();
    b.units[us[0]].base.atk = 0.;
    b.units[us[0]].mark_dirty();
    for _ in 0..360 {
        b.step();
        if b.units[e].s().shield > 0. {
            break;
        }
    }
    let stats = b.units[e].s();
    assert!((stats.shield - 0.1 * stats.max_hp).abs() < 1e-8);
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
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
        assert!((amount - expected * 100. * 0.01_f32 as f64).abs() < 1e-6, "damage {amount}");
    }
    // Extra stacks still offset later RES gains.
    b.units[e].base.res += 10.;
    b.units[e].mark_dirty();
    assert!((hit(&mut b) - 9300. * 0.01_f32 as f64).abs() < 1e-6);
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
    support::spawn_at_zero(&mut b);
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
    // Calibrated ranged units ignore block priority even without hatredDesc.
    let expected = if b.dt == stronghold_rs::sim::TICK { [other, e] } else { [e, other] };
    assert_eq!(candidates, expected);
    b.units[u].range_keys.clear();
    assert!(stronghold_rs::sim::ai::acquire_targets(&mut b, u, &profile).is_empty());
}

// Ground lane, facing right. Block through the normal collision search so
// range checks see the enemy's real body rather than the blocker's tile.
fn ground_lane(chess: &str, teammate_col: Option<i32>, enemy_x: f64) -> (Battle, UId, Vec<UId>) {
    let mut roster = vec![json!({"uid":1,"row":9,"col":4,"dir":"RIGHT",
        "chessId":chess,"potential":1})];
    if let Some(col) = teammate_col {
        roster.push(json!({"uid":2,"row":9,"col":col,"dir":"RIGHT",
            "chessId":"chess_char_1_20_a","potential":1}));
    }
    let (mut b, e, us) = battle_roster("enemy_1000_gopro_2", roster, json!({}));
    b.units[e].x = enemy_x;
    b.units[e].y = 9.;
    b.build_enemy_index();
    assert!(b.units[us[0]].ground);
    // The owner scans for ground contacts after movement. Keep the
    // collision point fixed across this step.
    b.units[e].base.move_speed = 0.;
    b.units[e].mark_dirty();
    b.step();
    assert_eq!(b.units[e].blocked_by, us.last().copied());
    b.refresh_range(us[0]);
    (b, e, us)
}

fn acquire(b: &mut Battle, u: UId) -> Vec<UId> {
    let profile = stronghold_rs::sim::ai::effective_profile(b, u);
    stronghold_rs::sim::ai::acquire_targets(b, u, &profile)
}

#[test]
fn ground_ranged_own_block_does_not_expand_the_attack_mask() {
    // Greyy the Lightningbearer, Ho'olheyak and GreyThroat.
    for chess in ["chess_char_2_14_b", "chess_char_4_18_b", "chess_char_1_07_a"] {
        let (mut b, e, us) = ground_lane(chess, None, 3.30);
        assert!(acquire(&mut b, us[0]).is_empty(), "{chess} hit behind its mask");
        // The same enemy remains blocked but now overlaps the origin cell.
        b.units[e].x = 3.55;
        b.build_enemy_index();
        assert_eq!(acquire(&mut b, us[0]), [e], "{chess}");
    }
    // A melee BlockedOrAdvancedSelector still includes its own blocked target.
    let (mut b, e, us) = ground_lane("chess_char_1_20_a", None, 3.30);
    assert_eq!(acquire(&mut b, us[0]), [e]);
}

#[test]
fn ground_ranged_teammate_block_still_uses_enemy_position_and_facing() {
    let (mut b, _, us) = ground_lane("chess_char_4_18_b", Some(3), 3.);
    assert!(acquire(&mut b, us[0]).is_empty());
    // A rear cell is in Istina's normal attack mask.
    let (mut b, e, us) = ground_lane("chess_char_2_20_a", Some(3), 3.);
    assert_eq!(acquire(&mut b, us[0]), [e]);
    // A teammate between the caster and the enemy does not occlude the shot.
    let (mut b, e, us) = ground_lane("chess_char_4_18_b", Some(5), 5.68);
    assert_eq!(acquire(&mut b, us[0]), [e]);
}

#[test]
fn ground_ranged_search_trigger_waits_for_the_enemy_to_enter_range() {
    let (mut b, e, us) = ground_lane("chess_char_1_07_a", None, 3.30);
    let u = us[0];
    b.skill_set_trigger(u, "SEARCH", None);
    b.time = b.units[u].skill.as_ref().unwrap().op_ready_at;
    // Full calibration checks manual triggers once every six ticks.
    for _ in 0..6 {
        if !b.skill_op_cooling(u) { break; }
        b.tick_count += 1;
        b.time += b.dt;
    }
    assert!(!b.skill_op_cooling(u));
    let cost = b.skill_sp_cost(u);
    b.skill_set_sp_total(u, cost);
    assert!(b.units[u].skill.as_ref().unwrap().ready());
    b.skill_tick(u, b.dt);
    assert_eq!(b.units[u].skill.as_ref().unwrap().activations, 0);
    b.units[e].x = 3.55;
    b.build_enemy_index();
    b.skill_tick(u, b.dt);
    // Count cast starts even if GreyThroat is still playing the skill intro.
    assert_eq!(b.units[u].skill.as_ref().unwrap().activations, 1);
}

#[test]
fn ground_ranged_heal_uses_the_injured_blockers_own_tile() {
    for col in [3, 5] {
        let (mut b, _, us) = ground_lane("chess_char_4_26_a", Some(col), col as f64);
        b.units[us[1]].hp *= 0.25;
        let expected = if col == 5 { vec![us[1]] } else { vec![] };
        assert_eq!(acquire(&mut b, us[0]), expected);
    }
}

#[test]
fn frozen_enemy_keeps_its_attack_cooldown_running_a_stunned_one_does_not() {
    for (key, runs) in [("freeze", true), ("stun", false)] {
        let (mut b, e, _) = battle("enemy_1000_gopro_2", 1);
        assert!(b.apply_status(e, key, StatusOpts { duration: Some(1.), force: true, ..Default::default() }));
        b.units[e].atk_cd = 3.;
        let steps = 15;
        for _ in 0..steps { b.step(); }
        assert!(b.units[e].find_buff(key).is_some(), "{key} ended early");
        let expected = if runs { 3. - steps as f64 * b.dt } else { 3. };
        assert!((b.units[e].atk_cd - expected).abs() < 1e-6, "{key}: {} instead of {expected}", b.units[e].atk_cd);
        // No attack during the control, even with the cooldown over.
        b.units[e].atk_cd = 0.;
        b.step();
        assert!(!b.units[e].swing, "{key}");
    }
}

#[test]
fn sbell2_lures_to_her_own_tile_or_one_beside_it() {
    let lured_from = |x: f64, y: f64| {
        // On the ground, facing left: both starts are in range.
        let (mut b, e, us) = battle_roster("enemy_1000_gopro_2",
            vec![json!({"uid":1,"row":9,"col":4,"dir":"LEFT","chessId":"chess_char_5_07_a","potential":1})], json!({}));
        assert!(b.grid.ground_passable(10, 3, false));
        b.units[e].x = x;
        b.units[e].y = y;
        b.build_enemy_index();
        assert!(b.skill_activate(us[0], "DEFAULT", true));
        let lure = b.units[e].buffs.iter().find(|x| x.borrow().status.as_deref() == Some("attract")).expect("not lured").clone();
        let goal = lure.borrow().data["attract"].clone();
        (goal["r"].as_f64().unwrap() as i32, goal["c"].as_f64().unwrap() as i32)
    };
    // From the passable tile diagonally below her: not to that tile itself.
    let (r, c) = lured_from(3., 10.);
    assert_eq!((r - 9).abs() + (c - 4).abs(), 1, "lured to ({r}, {c})");
    // Almost on her tile: her own tile is the nearest.
    assert_eq!(lured_from(3.8, 9.), (9, 4));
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
        let pct = 0.01_f32 as f64;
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
        assert!((1e6 - b.units[u].hp - atk * 70. * pct).abs() < 1e-5);
        b.units[u].elem[0] = 1000. - atk;
        let hit = DmgOpts { amount: atk, typ: "arts".into(), is_attack: true, ..Default::default() };
        let hp = b.units[u].hp;
        b.deal_damage(Some(e), u, hit.clone());
        assert!((hp - b.units[u].hp - atk * 70. * pct - 1200. * 90. * pct).abs() < 1e-5);
        assert_eq!(b.units[u].s().res, 10.);
        assert_eq!(b.units[u].find_buff("burnBurst").unwrap().borrow().time_left, 10.);
        let hp = b.units[u].hp;
        b.deal_damage(Some(e), u, hit);
        assert!((hp - b.units[u].hp - atk * 90. * pct).abs() < 1e-5);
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
    // Even at 30 Hz the enemy skill clock consumes whole Q32.32 units.
    if b.dt == stronghold_rs::sim::TICK {
        assert_eq!(step, (1_i64 << 32) / 30);
    } else {
        assert_eq!(b.dt * FP_SCALE, step as f64);
    }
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
    let (mut b, e, us) = battle("enemy_1005_yokai_2", 1);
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
    let list = &list[list.len() - 4..];
    assert!(attack_turn_skill(&mut b, e, true).is_none());
    // Exercise the real AttackWrapper selection before the ordinary windup.
    b.units[e].x = b.units[us[0]].x + 1.;
    b.units[e].y = b.units[us[0]].y;
    b.units[e].atk_cd = 0.;
    let dt = b.dt;
    stronghold_rs::sim::ai::update_enemy(&mut b, e, dt);
    assert!(!b.units[e].swing);
    assert_eq!(b.units[e].ustats.attacks, 0.);
    assert_eq!(list[0].getn("casts") + list[1].getn("casts"), 0.);
    assert_eq!(list[2].getn("casts") + list[3].getn("casts"), 1.);
    // Even with the other peer ready, a replacement cannot steal the
    // next ordinary windup and start another attack one windup early.
    let interval = b.units[e].s().interval;
    assert!(b.units[e].atk_cd > interval);
    for _ in 1..(interval / dt).round() as usize {
        b.time += dt;
        b.tick_count += 1;
        stronghold_rs::sim::ai::update_enemy(&mut b, e, dt);
    }
    assert_eq!(list[2].getn("casts") + list[3].getn("casts"), 1.);
    assert!(attack_turn_skill(&mut b, e, false).is_some());
    assert_eq!(list[2].getn("casts"), 1.);
    assert_eq!(list[3].getn("casts"), 1.);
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
        // The Q32.32 skill clock truncates each step, including a nominal 1/30 s.
        let step = (b.dt * FP_SCALE) as i64;
        let remainder = 5 * (1_i64 << 32) - 150 * step;
        assert_eq!(remainder, if b.dt == stronghold_rs::sim::TICK { 80 } else { 20_480 });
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
    // Cross the rounding boundary even on the first acceleration-limited step.
    b.units[e].x = 4.501;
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
    let spec = json!({"kind":"normal","flags":{"queuedLead":0},"stageId":"act3autochess_m02","round":1,"timeLimit":60,
        "waveTemplate":{"routes":[route]},"routes":[route],
        "players":[{"playerId":"probe","coords":"field","units":units,
            "bonds":{(bond):{"active":true,"count":6,"tier":2,"layers":1}}}],
        "spawns":[{"enemyKey":"enemy_1000_gopro_2","time":0,"count":1,"routeIndex":0}]});
    let mut b = Battle::new(data, &spec, 1, "probe");
    b.start();
    support::spawn_at_zero(&mut b);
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

#[test]
fn timed_intro_holds_sp_and_starts_with_full_duration() {
    let (mut b, _, us) = battle_with_bonds("enemy_1381_winman", 1, "chess_char_5_05_a", 2, json!({}));
    let u = us[0];
    assert!(b.skill_activate(u, "test", true));
    assert!(!b.units[u].skill.as_ref().unwrap().active);
    assert!(!b.skill_activate(u, "test", true));
    let initial_sp = b.skill_sp_total(u);
    for i in 1..=5 {
        b.tick_count = i;
        b.time = i as f64 * b.dt;
        b.skill_tick(u, b.dt);
        assert_eq!(b.units[u].skill.as_ref().unwrap().active, i == 5);
        assert_eq!(b.skill_sp_total(u), initial_sp);
    }
    let s = b.units[u].skill.as_ref().unwrap();
    assert_eq!(s.duration, s.time_left);
    assert_eq!(s.activations, 1);
}

#[test]
fn retreat_during_intro_discards_pending_skill() {
    let (mut b, _, us) = battle_with_bonds("enemy_1381_winman", 1, "chess_char_5_05_a", 2, json!({}));
    let u = us[0];
    assert!(b.skill_activate(u, "test", true));
    b.retreat(u, "killed", false, false);
    assert!(b.units[u].skill.as_ref().unwrap().cast.is_none());
}

fn update_attack(b: &mut Battle, u: UId, tick: u64) {
    // Frame zero here is the first eligible attack frame, after deployment recovery.
    let origin = (b.units[u].attack_ready_at.max(0.) / b.dt).round() as u64;
    b.tick_count = origin + tick;
    b.time = b.tick_count as f64 * b.dt;
    stronghold_rs::sim::ai::update_ally(b, u, b.dt);
}

fn windup_fixture() -> (Battle, UId, UId) {
    let (mut b, e, us) = battle("enemy_1381_winman", 1);
    let u = us[0];
    b.units[e].x = b.units[u].x;
    b.units[e].y = b.units[u].y;
    b.build_enemy_index();
    b.units[u].atk_cd = 0.;
    assert_eq!(b.units[u].def.op().char_id.as_deref(), Some("char_4207_branch"));
    update_attack(&mut b, u, 0);
    assert!(b.units[u].atk_cd > 0.);
    assert!(!b.units[u].last_attack_at.is_finite());
    (b, e, u)
}

#[test]
fn normal_attack_waits_for_event_and_keeps_locked_target_out_of_range() {
    let (mut b, e, u) = windup_fixture();
    b.units[e].x += 4.;
    // The clip marker is at 22/30 s. The shorter fixed step needs one more frame.
    let hit = if b.dt == stronghold_rs::sim::TICK { 22 } else { 23 };
    for tick in 1..hit {
        update_attack(&mut b, u, tick);
        assert!(!b.units[u].last_attack_at.is_finite());
    }
    update_attack(&mut b, u, hit);
    assert_eq!(b.units[u].last_attack_at, b.time);
}

#[test]
fn interrupted_attack_restarts_and_lost_target_is_not_hit() {
    let (mut b, e, u) = windup_fixture();
    b.units[u].hidden = true;
    update_attack(&mut b, u, 1);
    assert_eq!(b.units[u].atk_cd, 0.);
    b.units[u].hidden = false;
    update_attack(&mut b, u, 2);
    assert!(b.units[u].atk_cd > 0.);
    update_attack(&mut b, u, 23);
    assert!(!b.units[u].last_attack_at.is_finite());
    b.units[e].alive = false;
    b.queue_spawn(&json!({"enemyKey":"enemy_1381_winman","time":0,"routeIndex":0}), true);
    support::spawn_at_zero(&mut b);
    let replacement = *b.enemies.last().unwrap();
    assert_ne!(replacement, e);
    b.units[replacement].x = b.units[u].x;
    b.units[replacement].y = b.units[u].y;
    b.build_enemy_index();
    update_attack(&mut b, u, 25);
    assert!(!b.units[u].last_attack_at.is_finite());
}

#[test]
fn action_locks_cancel_the_pending_attack_but_keep_the_timer() {
    for status in ["stun", "freeze", "sleep", "levitate", "disarm", "forceDisarm", "doze", "palsying"] {
        let (mut b, e, u) = windup_fixture();
        let full = b.units[u].atk_cd;
        let ready_at = b.time + full;
        let hp = b.units[e].hp;
        assert!(b.apply_status(u, status, StatusOpts { duration: Some(0.3), ..Default::default() }));
        for tick in 1..=6 {
            update_attack(&mut b, u, tick);
        }
        assert!((b.units[u].atk_cd - (full - 6. * b.dt)).abs() < 1e-7, "{status}");
        b.remove_buff_key(u, status);
        for tick in 7..=30 {
            update_attack(&mut b, u, tick);
        }
        assert!(!b.units[u].last_attack_at.is_finite(), "{status}");
        assert_eq!(b.units[e].hp, hp);
        for tick in 31..=100 {
            update_attack(&mut b, u, tick);
            if b.units[u].last_attack_at.is_finite() { break; }
        }
        assert!(b.units[u].last_attack_at >= ready_at && b.units[u].last_attack_at.is_finite());
        assert!(b.units[e].hp < hp);
    }
}

#[test]
fn earthspirit_uses_explicit_delay_and_projectile_before_damage() {
    let (mut b, e, us) = battle_with_bonds("enemy_1381_winman", 1, "chess_char_1_19_a", 0, json!({}));
    let u = us[0];
    b.units[e].x = b.units[u].x;
    b.units[e].y = b.units[u].y;
    b.build_enemy_index();
    b.units[u].atk_cd = 0.;
    let hp = b.units[e].hp;
    for tick in 0..15 {
        update_attack(&mut b, u, tick);
        assert!(!b.units[u].last_attack_at.is_finite());
    }
    update_attack(&mut b, u, 15);
    assert_eq!(b.units[u].last_attack_at, b.time);
    assert_eq!(b.units[e].hp, hp);
    assert!(!b.projectiles.is_empty());
    for _ in 0..10 { b.projectiles_update(b.dt); }
    assert!(b.units[e].hp < hp);
}

fn target_at_release(chess: &str, original_dies: bool) -> (UId, UId, Vec<UId>) {
    let (mut b, e, us) = battle_with_bonds("enemy_1381_winman", 1, chess, 2, json!({}));
    let u = us[0];
    b.units[e].x = b.units[u].x;
    b.units[e].y = b.units[u].y;
    b.build_enemy_index();
    assert!(b.skill_activate(u, "test", true));
    assert!(b.units[u].skill.as_ref().unwrap().active);
    b.units[u].atk_cd = 0.;
    update_attack(&mut b, u, 0);
    assert!(b.units[u].atk_cd > 0.);
    assert!(!b.units[u].last_attack_at.is_finite());
    b.units[e].x += 8.;
    b.units[e].alive = !original_dies;
    b.queue_spawn(&json!({"enemyKey":"enemy_1381_winman","time":0,"routeIndex":0}), true);
    support::spawn_at_zero(&mut b);
    let next = *b.enemies.last().unwrap();
    assert_ne!(e, next);
    b.units[next].x = b.units[u].x;
    b.units[next].y = b.units[u].y;
    b.build_enemy_index();
    let result = Rc::new(std::cell::RefCell::new(Vec::new()));
    let record = result.clone();
    b.on("attack", Rc::new(move |_: &mut Battle, c: &mut Ctx| {
        if c.attacker == Some(u) { *record.borrow_mut() = c.targets.clone(); }
    }), -1000., stronghold_rs::sim::hooks::Owner::None, false);
    for tick in 1..=20 {
        b.skill_tick(u, b.dt);
        update_attack(&mut b, u, tick);
        if b.units[u].last_attack_at.is_finite() { break; }
    }
    let targets = result.take();
    (e, next, targets)
}

#[test]
fn closure_s3_reselects_on_death_but_not_range_exit() {
    let (old, _, targets) = target_at_release("chess_char_5_21_a", false);
    assert_eq!(targets, vec![old]);
    let (_, next, targets) = target_at_release("chess_char_5_21_a", true);
    assert_eq!(targets, vec![next]);
}

#[test]
fn halo_s3_refreshes_links_even_between_attacks() {
    let (mut b, e, us) = battle_with_bonds("enemy_1381_winman", 1, "chess_char_5_18_a", 2, json!({}));
    let u = us[0];
    b.units[e].x = b.units[u].x + 8.;
    b.build_enemy_index();
    assert!(b.skill_activate(u, "test", true));
    let p = stronghold_rs::sim::ai::effective_profile(&b, u);
    let excluded = p.skip_enemy.as_ref().unwrap();
    b.units[e].x = b.units[u].x;
    b.units[e].y = b.units[u].y;
    b.build_enemy_index();
    for _ in 0..2 {
        b.skill_tick(u, b.dt);
        assert!(excluded(&mut b, e));
    }
    b.skill_tick(u, b.dt);
    assert!(!excluded(&mut b, e));
    b.units[e].x += 8.;
    b.build_enemy_index();
    for _ in 0..3 { b.skill_tick(u, b.dt); }
    assert!(excluded(&mut b, e));
}

#[test]
fn halo_s3_searches_from_owner_at_release() {
    let (_, next, targets) = target_at_release("chess_char_5_18_a", false);
    assert_eq!(targets, vec![next]);
}


#[test]
fn soft_status_does_not_restart_an_attack_in_progress() {
    for status in ["bind", "silence", "cold", "palsy"] {
        let (mut b, _, u) = windup_fixture();
        assert!(b.apply_status(u, status, StatusOpts { duration: Some(0.3), ..Default::default() }));
        update_attack(&mut b, u, 1);
        b.remove_buff_key(u, status);
        update_attack(&mut b, u, 23);
        assert_eq!(b.units[u].last_attack_at, b.time, "{status}");
    }
}

fn halo_pair() -> (Battle, UId, UId, UId) {
    let (mut b, e, us) = battle_with_bonds("enemy_1381_winman", 1, "chess_char_5_18_a", 2, json!({}));
    let u = us[0];
    b.queue_spawn(&json!({"enemyKey":"enemy_1381_winman","time":0,"routeIndex":0}), true);
    support::spawn_at_zero(&mut b);
    let other = *b.enemies.last().unwrap();
    assert_ne!(e, other);
    for t in [e, other] {
        b.units[t].x = b.units[u].x;
        b.units[t].y = b.units[u].y;
    }
    b.build_enemy_index();
    b.units[u].atk_cd = 0.;
    (b, e, other, u)
}

#[test]
fn halo_mode_change_discards_both_pending_swings_and_reacquires() {
    let (mut b, e, other, u) = halo_pair();
    b.units[other].x += 8.;
    b.build_enemy_index();
    update_attack(&mut b, u, 0);
    assert!(b.units[u].atk_cd > 0.);
    assert!(b.skill_activate(u, "test", true));
    update_attack(&mut b, u, 1);
    assert!(b.units[u].atk_cd > 0.);
    b.skill_end(u, "duration");
    assert_eq!(b.units[u].atk_cd, 0.);
    b.units[other].x = b.units[u].x;
    b.units[e].x += 8.;
    b.build_enemy_index();
    let targets = Rc::new(std::cell::RefCell::new(Vec::new()));
    let seen = targets.clone();
    b.on("attack", Rc::new(move |_: &mut Battle, c: &mut Ctx| {
        seen.borrow_mut().extend(c.targets.iter().copied());
    }), -1000., stronghold_rs::sim::hooks::Owner::None, false);
    // At tick 2 begin the base 21/30 s windup, one frame longer on the fixed clock.
    let hit = 2 + if b.dt == stronghold_rs::sim::TICK { 21 } else { 22 };
    for tick in 2..hit { update_attack(&mut b, u, tick); }
    assert!(targets.borrow().is_empty());
    update_attack(&mut b, u, hit);
    assert_eq!(*targets.borrow(), vec![other]);
}

#[test]
fn halo_link_filters_unsourced_and_absorbed_hits_and_keeps_original_credit() {
    let (mut b, e, other, u) = halo_pair();
    assert!(b.skill_activate(u, "test", true));
    for _ in 0..3 { b.skill_tick(u, b.dt); }
    let hits = Rc::new(std::cell::RefCell::new(Vec::new()));
    let seen = hits.clone();
    b.on("damageApplied", Rc::new(move |_: &mut Battle, c: &mut Ctx| {
        let d = c.info.as_ref().unwrap().borrow();
        if d.tags.iter().any(|s| s == "link") {
            seen.borrow_mut().push((c.source, c.credit, c.target, d.origin_amount));
        }
    }), 0., stronghold_rs::sim::hooks::Owner::None, false);
    let hit = |b: &mut Battle, src| b.deal_damage(src, e, DmgOpts {
        typ: "arts".into(), amount: 100., can_dodge: Some(false), ..Default::default()
    });
    hit(&mut b, None);
    let mut shield = stronghold_rs::sim::unit::BuffSpec::new("testshield");
    shield.shield = Some(500.);
    b.add_buff(e, shield);
    hit(&mut b, Some(u));
    assert!(hits.borrow().is_empty());
    b.remove_buff_key(e, "testshield");
    hit(&mut b, Some(u));
    let hits = hits.borrow();
    assert_eq!(hits.len(), 1);
    let (source, credit, target, amount) = hits[0];
    assert_eq!((source, credit, target), (None, Some(u), Some(other)));
    assert!(amount > 0. && amount < 100.);
}

#[test]
fn halo_copy_of_talulah_damage_does_not_repeat_burn() {
    let (mut b, e, us) = battle_roster("enemy_1381_winman", vec![
        json!({"uid":1,"col":3,"row":9,"chessId":"chess_char_5_18_a","skillIndex":2,"potential":1}),
        json!({"uid":2,"col":4,"row":9,"chessId":"chess_char_6_16_a","skillIndex":2,"potential":1}),
    ], json!({}));
    let (halo, talulah) = (us[0], us[1]);
    b.queue_spawn(&json!({"enemyKey":"enemy_1381_winman","time":0,"routeIndex":0}), true);
    support::spawn_at_zero(&mut b);
    let other = *b.enemies.last().unwrap();
    for t in [e, other] {
        b.units[t].x = b.units[halo].x;
        b.units[t].y = b.units[halo].y;
    }
    b.build_enemy_index();
    assert!(b.skill_activate(halo, "test", true));
    for _ in 0..3 { b.skill_tick(halo, b.dt); }
    let hp = b.units[other].hp;
    b.deal_damage(Some(talulah), e, DmgOpts {
        amount: 100., typ: "arts".into(), can_dodge: Some(false), ..Default::default()
    });
    let burn = elem_idx("burn").unwrap();
    assert!(b.units[e].elem[burn] > 0.);
    assert!(b.units[other].hp < hp);
    assert_eq!(b.units[other].elem[burn], 0.);
}

#[test]
fn silence_shelter_scales_with_lost_hp_and_caps_at_thirty_percent_hp() {
    for (ratio, protection) in [(1., 0.10), (0.5, 0.20), (0.30, 0.24), (0.1, 0.24)] {
        let (mut b, _, us) = battle_with_bonds("enemy_1381_winman", 1, "chess_char_4_20_a", 2, json!({}));
        let u = us[0];
        b.units[u].hp = b.units[u].s().max_hp * ratio;
        for _ in 0..4 { b.time += b.dt; b.run_scheduled(); }
        let stats = b.units[u].s();
        assert!((stats.phys_taken_mul - (1. - protection)).abs() < 1e-6,
            "{ratio} {}", stats.phys_taken_mul);
        assert_eq!(stats.phys_taken_mul, stats.arts_taken_mul);
    }
}

#[test]
fn non_interrupting_skill_end_keeps_the_pending_attack() {
    let (mut b, e, us) = battle_with_bonds("enemy_1381_winman", 1, "chess_char_2_20_a", 1, json!({}));
    let u = us[0];
    assert_eq!(b.units[u].def.op().char_id.as_deref(), Some("char_195_glassb"));
    b.units[e].x = b.units[u].x;
    b.units[e].y = b.units[u].y;
    b.build_enemy_index();
    b.units[u].atk_cd = 0.;
    assert!(b.skill_activate(u, "test", true));
    update_attack(&mut b, u, 0);
    let cd = b.units[u].atk_cd;
    assert!(cd > 0.);
    b.skill_end(u, "duration");
    assert_eq!(b.units[u].atk_cd, cd);
    for tick in 1..=7 { update_attack(&mut b, u, tick); }
    assert!(b.units[u].last_attack_at.is_finite());
}

#[test]
fn gun_charge_follows_the_target_and_replaces_a_lost_deployment() {
    let (mut b, e, us) = battle("enemy_9017_achunt_2", 2);
    let (u, v) = (us[0], us[1]);
    for t in [u, v] { b.units[t].ground = true; }
    b.units[u].base.def = 5000.;
    b.units[u].mark_dirty();
    let ab = ab_of_opt(&b, e).unwrap();
    let list = ab.borrow().list.clone();
    let charge = list.iter().find(|a| a.icd == 10. && a.cd == Some(30.)).unwrap();
    let movement = list.iter().find(|a| a.before.is_some() && a.tick.is_some()).unwrap();
    let step = movement.tick.as_ref().unwrap();
    let (x, y) = (b.units[e].x, b.units[e].y);
    b.units[u].x = x - 2.;
    b.units[u].y = y;
    b.units[v].x = x - 2.;
    b.units[v].y = y;
    assert!(!b.units[e].s().flags.has("unblockable"));
    b.units[e].blocked_by = Some(u);
    b.units[u].blocking.push(e);
    charge.fire.as_ref().unwrap()(&mut b, e, charge);
    assert!(b.units[e].blocked_by.is_none());
    assert!(!b.units[u].blocking.contains(&e));
    assert!(b.units[e].s().flags.has("unblockable"));
    assert!(b.units[e].has_buff("boss:charge"));
    b.units[u].x = x + 2.;
    let dt = b.dt;
    step(&mut b, e, movement, dt);
    assert!(b.units[e].x > x);
    let after = b.units[e].x;
    b.units[u].deployed = false;
    b.time += dt;
    step(&mut b, e, movement, dt);
    assert_eq!(b.units[e].x, after);
    b.time += 0.3;
    step(&mut b, e, movement, dt);
    assert!(b.units[e].x < after);
    b.units[v].x = b.units[e].x - 0.35;
    step(&mut b, e, movement, dt);
    assert!(!b.units[e].has_buff("boss:charge"));
    assert!(!b.units[e].s().flags.has("unblockable"));
}

#[test]
fn gun_can_be_blocked_by_pallas_after_charge_but_springs_cannot() {
    for key in ["enemy_9017_achunt_2", "enemy_9018_actrpa", "enemy_9019_actrpb", "enemy_9020_actrpc"] {
        let (mut b, e, us) = battle_with_bonds(key, 1, "chess_char_6_20_a", 0, json!({}));
        let u = us[0];
        b.units[e].x = b.units[u].x;
        b.units[e].y = b.units[u].y;
        let mult = b.units[u].profile.as_ref().unwrap().dmg_mul.clone().unwrap();
        assert!((mult(&mut b, u, e) - 1.2).abs() < 1e-6);
        if key.contains("achunt") {
            // Full mode attaches ground blockers in the post-movement scan.
            b.step();
            assert!(b.check_block(e));
            assert_eq!(b.units[e].blocked_by, Some(u));
            assert_eq!(mult(&mut b, u, e), 1.);
            b.unblock(e);
            assert!((mult(&mut b, u, e) - 1.2).abs() < 1e-6);
        } else {
            assert!(b.units[e].s().flags.has("unblockable"), "{key}");
            assert!(!b.check_block(e));
        }
    }
}

#[test]
fn erosion_lowers_def_before_physical_damage_and_cannot_reburst_during_lock() {
    let (mut b, e, us) = battle("enemy_9017_achunt_2", 1);
    let u = us[0];
    let def = b.units[u].s().def;
    let hp = b.units[u].hp;
    b.element_burst(Some(e), u, "erosion", Some(e));
    assert!(b.burst_locked(u));
    let reduced = b.units[u].s().def;
    assert!((reduced - (def - 100.).max(0.)).abs() < 1e-6);
    assert!((hp - b.units[u].hp - (800. - reduced).max(40.)).abs() < 1e-5);
    let after = b.units[u].hp;
    b.element_burst(Some(e), u, "erosion", Some(e));
    assert_eq!(b.units[u].hp, after);
    assert_eq!(b.units[u].s().def, reduced);
}

#[test]
fn launched_projectile_survives_control() {
    let (mut b, e, us) = battle_with_bonds("enemy_1381_winman", 1, "chess_char_1_19_a", 0, json!({}));
    let u = us[0];
    b.units[e].x = b.units[u].x;
    b.units[e].y = b.units[u].y;
    b.build_enemy_index();
    b.units[u].atk_cd = 0.;
    let hp = b.units[e].hp;
    for tick in 0..=15 { update_attack(&mut b, u, tick); }
    assert!(!b.projectiles.is_empty());
    assert!(b.apply_status(u, "stun", StatusOpts { duration: Some(1.), ..Default::default() }));
    update_attack(&mut b, u, 16);
    for _ in 0..10 { b.projectiles_update(b.dt); }
    assert!(b.units[e].hp < hp);
}

#[test]
fn gun_charge_uses_field_cooldowns() {
    for key in ["enemy_9017_achunt", "enemy_9017_achunt_2"] {
        for (first, repeat) in [(10., 30.), (999., 999.)] {
            let route = json!({"motion":"WALK","start":[9,5],"end":[9,2],"checkpoints":[]});
            let mut spec = json!({"kind":"normal","flags":{"queuedLead":0},"stageId":"act3autochess_m02","round":1,"timeLimit":90,
                "waveTemplate":{"routes":[route]}, "routes":[route],
                "players":[{"playerId":"probe","coords":"field","units":[],"bonds":{}}],
                "spawns":[{"enemyKey":key,"time":0,"count":1,"routeIndex":0}]});
            if first == 999. {
                spec["enemyOverrides"][key] = json!({"skills":[
                    {"prefabKey":"1","cooldown":999,"initCooldown":999,"bb":{}}]});
            }
            let mut b = Battle::new(data(), &spec, 1, "probe");
            b.start();
            support::spawn_at_zero(&mut b);
            let ab = ab_of_opt(&b, b.enemies[0]).unwrap();
            assert!(ab.borrow().list.iter().any(|a| a.fire.is_some() && a.cd == Some(repeat) && a.icd == first));
        }
    }
}

#[test]
fn knight_rush_hits_blocker_once_and_bind_resets_speed() {
    let (mut b, e, us) = battle("enemy_1413_mmstck", 1);
    let u = us[0];
    let a = ab_of_opt(&b, e).unwrap().borrow().list[0].clone();
    let tick = a.tick.clone().unwrap();
    let speed = b.units[e].s().move_speed;
    tick(&mut b, e, &a, 0.49);
    assert_eq!(b.units[e].s().move_speed, speed);
    tick(&mut b, e, &a, 0.01);
    assert!((b.units[e].s().move_speed - 1.5 * speed).abs() < 1e-6);
    b.units[e].blocked_by = Some(u);
    let hit = |b: &mut Battle| {
        let hp = b.units[u].hp;
        b.deal_damage(Some(e), u, DmgOpts {
            amount: 100., typ: "true".into(), is_attack: true, can_dodge: Some(false),
            ..Default::default()
        });
        hp - b.units[u].hp
    };
    let first = hit(&mut b);
    assert_eq!(b.units[e].s().move_speed, speed);
    let second = hit(&mut b);
    assert!(first > second && second > 0., "{first} {second}");
    b.units[e].blocked_by = None;
    tick(&mut b, e, &a, 15.);
    assert_eq!(a.getn("layers"), 25.);
    b.apply_status(e, "bind", StatusOpts { duration: Some(1.), ..Default::default() });
    assert_eq!(b.units[e].s().move_speed, 0.);
    assert!(b.units[e].find_buff("mmstck:rush").is_none());
    assert_eq!(a.getn("layers"), 0.);
}

#[test]
fn breadwinner_reduces_only_physical_and_arts_while_present() {
    let (mut b, e, _) = battle("enemy_10196_ubba", 1);
    let hit = |b: &mut Battle, typ: &str| b.deal_damage(None, e, DmgOpts {
        amount: 100., typ: typ.into(), sourceless: true,
        can_dodge: Some(false), ..Default::default()
    });
    for typ in ["phys", "arts", "true"] {
        let with = hit(&mut b, typ);
        b.units[e].mem.insert("carrier".into(), true.into());
        let without = hit(&mut b, typ);
        b.units[e].mem.remove("carrier");
        let factor = if typ == "true" { 1. } else { 0.75 };
        assert!(without > 0. && (with - factor * without).abs() < 1e-4, "{typ} {with} {without}");
    }
}

#[test]
fn aura_follows_target_movement_and_ends_when_owner_leaves() {
    let (mut b, e, _) = battle("enemy_10196_ubba", 1);
    b.queue_spawn(&json!({"enemyKey":"enemy_1381_winman","time":0,"routeIndex":0}), true);
    support::spawn_at_zero(&mut b);
    let t = b.enemies[1];
    let hit = |b: &mut Battle| b.deal_damage(None, t, DmgOpts {
        amount: 100., typ: "arts".into(), sourceless: true,
        can_dodge: Some(false), ..Default::default()
    });
    b.units[t].y = b.units[e].y;
    b.units[t].x = b.units[e].x + 1.71;
    let normal = hit(&mut b);
    b.units[t].x = b.units[e].x + 1.7;
    assert!((hit(&mut b) - normal * 0.75).abs() < 1e-4);
    b.remove_unit(e, "expired", None, true, false);
    assert_eq!(hit(&mut b), normal);
}

fn board_token(chess: &str, token: &str) -> (Battle, UId, UId) {
    board_token_at(chess, token, 3, 2)
}

fn board_token_at(chess: &str, token: &str, owner_col: i32, col: i32) -> (Battle, UId, UId) {
    let spec = json!({"kind":"normal","flags":{"queuedLead":0},"stageId":"act3autochess_m02","round":1,"timeLimit":90,
        "players":[{"playerId":"probe","coords":"field","units":[
            {"uid":1,"col":owner_col,"row":9,"chessId":chess,"skillIndex":1,"potential":1},
            {"kind":"token","uid":2,"ownerUid":1,"col":col,"row":9,"tokenId":token,"dir":"RIGHT"}
        ]}]});
    let mut b = Battle::new(data(), &spec, 1, "probe");
    b.start();
    let (u, t) = (b.players[0].units[0], b.players[0].units[1]);
    assert!(b.units[t].alive && b.units[t].deployed);
    assert_eq!(b.units[t].owner_unit, Some(u));
    assert_eq!(b.ally_units.len(), 2, "a preplaced piece must not create an extra token");
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
    (b, u, t)
}

#[test]
fn placed_machine_uses_its_facing_and_applies_two_shields() {
    let (b, u, t) = board_token("chess_char_3_19_a", "token_10018_robrta_mach");
    let shield = b.units[u].find_buff("robrta:shield").expect("facing the operator");
    assert_eq!(shield.borrow().source, Some(t));
    assert_eq!(shield.borrow().shield_hits, 2.);
    assert!(b.units[u].find_buff("robrta:def").is_some());
}

#[test]
fn tactical_car_and_wrecks_reject_targeted_healing_across_redeployment() {
    use stronghold_rs::sim::attack::HealOpts;
    for reason in ["killed", "expired", "retreat"] {
        let (mut b, u, t) = board_token_at("chess_char_2_17_a", "token_10037_mitm_trshrb", 5, 6);
        let check = |b: &mut Battle, id: UId| {
            let flags = b.units[id].s().flags;
            assert!(flags.has("noHeal") && flags.has("healFree"));
            b.units[id].hp -= 100.;
            let hp = b.units[id].hp;
            assert_eq!(b.heal(u, id, 50., HealOpts::default()), 0.);
            assert_eq!(b.units[id].hp, hp);
            let key = b.units[id].tile_r * stronghold_rs::sim::COLS + b.units[id].tile_c;
            assert!(!b.injured_allies_in_keys(&[key], u, false).contains(&id));
        };
        check(&mut b, t);
        b.retreat(t, reason, true, false);
        b.run_scheduled();
        assert_eq!(b.ally_units.len(), 2);
        b.tick_count += 1;
        b.time += b.dt;
        b.run_scheduled();
        let wrecks = b.ally_units.iter().copied().filter(|&a| a != t && a != u).collect::<Vec<_>>();
        assert!(!wrecks.is_empty(), "expected a free adjacent tile");
        for w in wrecks {
            check(&mut b, w);
            assert!(b.units[w].profile.as_ref().unwrap().no_attack);
        }
        b.time = 17.1;
        b.run_scheduled();
        assert!(b.units[t].alive && b.units[t].deployed);
        check(&mut b, t);
    }
}

#[test]
fn placed_car_is_the_only_reinforcement_and_returns_after_destruction() {
    let (mut b, u, t) = board_token("chess_char_2_17_a", "token_10037_mitm_trshrb");
    assert_eq!(b.units[u].reinforcement, Some(t));
    let seq = b.units[t].deploy_seq;
    b.retreat(t, "killed", true, false);
    assert!(!b.units[t].removed && !b.units[t].alive);
    b.time = 16.9;
    b.run_scheduled();
    assert!(!b.units[t].alive);
    b.time = 17.1;
    b.run_scheduled();
    assert_eq!(b.units[u].reinforcement, Some(t));
    assert!(b.units[t].alive && b.units[t].deploy_seq > seq);
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
}

// Regression cases use the released combat tables and real damage hooks.
#[test]
fn regulation_mirror_guard_resistance_starts_on_the_second_stack() {
    for (key, cap) in [("enemy_1329_cbshld", 80), ("enemy_1329_cbshld_2", 85)] {
        let (mut b, e, _) = battle(key, 1);
        let def = b.units[e].s().def;
        let res = b.units[e].s().res;
        for n in 1..=cap+1 {
            b.deal_damage(None, e, DmgOpts { amount: 1., typ: "true".into(), ..Default::default() });
            let stacks = b.units[e].find_buff("ab:defDecay").unwrap().borrow().stacks;
            assert_eq!(stacks, n.min(cap) as f64, "{key}, after hit {n}");
            if n <= 3 {
                let active = if n == 1 { 0. } else { stacks };
                assert_eq!(b.units[e].s().def, def - 50. * active, "{key}, after hit {n}");
                assert_eq!(b.units[e].s().res, res - 2. * active);
            }
        }
    }
}

#[test]
fn regulation_phalanx_counts_other_grades_and_excludes_self() {
    let (mut b, e, _) = battle("enemy_1169_duphlx", 1);
    let def = b.units[e].s().def;
    for _ in 0..17 { tick(&mut b); }
    assert_eq!(b.units[e].s().def, def);
    b.queue_spawn(&json!({"enemyKey":"enemy_1169_duphlx_2","time":0,"count":1,"routeIndex":0}), true);
    support::spawn_at_zero(&mut b);
    let ally = b.enemies[1];
    let other = b.units[ally].s().def;
    for _ in 0..17 { tick(&mut b); }
    assert_eq!(b.units[e].s().def, def + 200.);
    assert_eq!(b.units[ally].s().def, other + 200.);
}

#[test]
fn arcing_enemy_shells_fly_at_their_own_speed_even_at_contact() {
    for (key, distance, speed) in [
        ("enemy_10122_uacann_2", 5.0, 4.0),
        ("enemy_10122_uacann_2", 0.6, 4.0),
        ("enemy_1133_harchn", 1.5, 12.0),
        ("enemy_1133_harchn_2", 0.6, 12.0),
    ] {
        let (mut b, e, us) = battle(key, 1);
        let u = us[0];
        b.units[e].x = b.units[u].x + distance;
        b.units[e].y = b.units[u].y;
        b.units[e].atk_cd = 0.;
        let dt = b.dt;
        let hp = b.units[u].hp;
        for _ in 0..90 {
            stronghold_rs::sim::ai::update_enemy(&mut b, e, dt);
            if !b.projectiles.is_empty() { break; }
        }
        assert_eq!(b.units[u].hp, hp, "{key}: damage before impact");
        assert_eq!(b.projectiles.len(), 1, "{key} at {distance}");
        assert_eq!(b.projectiles[0].speed, speed, "{key}");
        let frames = (distance / (speed * dt)).ceil() as usize;
        for _ in 1..frames {
            b.projectiles_update(dt);
            assert_eq!(b.units[u].hp, hp, "{key}: early impact");
        }
        b.projectiles_update(dt);
        assert!(b.units[u].hp < hp, "{key}: missing impact");
    }
}

#[test]
fn regulation_stealthed_ranged_enemies_skip_flyers_but_attack_ground() {
    for key in ["enemy_1283_sgkill", "enemy_1283_sgkill_2", "enemy_1019_jshoot",
                "enemy_1019_jshoot_2", "enemy_1023_jmage"] {
        let (mut b, e, us) = battle(key, 1);
        let u = us[0];
        b.units[e].x = b.units[u].x + 0.6;
        b.units[e].y = b.units[u].y;
        b.units[e].atk_cd = 0.;
        b.units[u].motion = "FLY".into();
        let dt = b.dt;
        for _ in 0..6 { stronghold_rs::sim::ai::update_enemy(&mut b, e, dt); }
        assert!(b.projectiles.is_empty() && !b.units[e].swing && b.units[e].atk_cd <= 0., "{key}");
        b.units[u].motion = "WALK".into();
        for _ in 0..6 { stronghold_rs::sim::ai::update_enemy(&mut b, e, dt); }
        assert!(b.units[e].swing || b.units[e].atk_cd > 0. || !b.projectiles.is_empty(), "{key}");
    }
}

#[test]
fn regulation_skullshatterer_gains_attack_at_exactly_half_hp_once() {
    let (mut b, e, _) = battle("enemy_1500_skulsr", 1);
    let atk = b.units[e].s().atk;
    let hp = b.units[e].s().max_hp;
    b.units[e].hp = hp / 2. + 2.;
    for expected in [atk, atk * 1.5, atk * 1.5] {
        b.deal_damage(None, e, DmgOpts { amount: 1., typ: "true".into(), ..Default::default() });
        assert_eq!(b.units[e].s().atk, expected);
    }
}

#[test]
fn regulation_sunt_discount_rounds_up_and_preserves_other_costs() {
    let (mut b, _, us) = battle("enemy_1500_skulsr", 1);
    let u = us[0];
    b.units[u].mem.insert("bond:suntShip".into(), true.into());
    for (base, expected) in [(0., 0.), (1., 1.), (3., 3.), (10., 7.), (11., 8.)] {
        let sk = b.units[u].skill.as_mut().unwrap();
        sk.base_sp_cost = base;
        sk.sp_cost_mul = 0.7;
        assert_eq!(b.skill_sp_cost(u), expected);
    }
    b.units[u].mem.remove("bond:suntShip");
    assert_eq!(b.skill_sp_cost(u), 7.);
}

#[test]
fn regulation_heart_candle_is_only_selectable_by_its_caster() {
    let (mut b, e, us) =
        battle_with_bonds("enemy_1500_skulsr", 2, "chess_char_5_16_a", 2, json!({}));
    let u = us[1];
    b.units[e].is_boss = false;
    b.build_enemy_index();
    assert!(b.skill_activate(u, "test", true));
    let candle = b.enemies.iter().copied()
        .find(|&id| b.units[id].mem.get("candleOwner") == Some(&json!(u)))
        .expect("a non-boss in range must have a candle");
    assert!(b.can_target_enemy(Some(u), candle, None));
    assert!(!b.can_target_enemy(Some(us[0]), candle, None));
    assert!(!b.can_target_enemy(None, candle, None));
    assert!(b.can_target_enemy(Some(us[0]), e, None));
}

#[test]
fn regulation_pepe_s3_adds_seconds_to_the_attack_interval() {
    let (mut b, _, us) =
        battle_with_bonds("enemy_1500_skulsr", 1, "chess_char_5_06_a", 2, json!({}));
    let u = us[0];
    let base = b.units[u].s().bat;
    assert!(b.skill_activate(u, "test", true));
    assert!((b.units[u].s().bat - base - 0.2).abs() < 1e-6);
}

#[test]
fn regulation_warfarin_does_not_reroll_a_blocked_ally() {
    let (mut b, e, us) = battle_roster("enemy_1500_skulsr", vec![
        json!({"uid":1,"col":3,"row":9,"chessId":"chess_char_4_26_a","skillIndex":0}),
        json!({"uid":2,"col":4,"row":9,"chessId":"chess_char_1_01_a","skillIndex":1}),
        json!({"uid":3,"col":5,"row":9,"chessId":"chess_char_1_01_a","skillIndex":1}),
    ], json!({}));
    let (caster, busy, ready) = (us[0], us[1], us[2]);
    b.units[caster].range_keys = (3..=5).map(|col| 9 * stronghold_rs::sim::COLS + col).collect();
    let s = b.units[busy].skill.as_mut().unwrap();
    s.kind = "duration".into();
    s.active = true;
    for &u in &[busy, ready] {
        let s = b.units[u].skill.as_mut().unwrap();
        s.sp = 0.;
        s.charges = 0.;
    }
    // Exercise both outcomes without depending on a magic battle seed.
    for index in [0, 1] {
        while b.rng.clone().pick_idx(2) != Some(index) { b.rng.next(); }
        b.emit("death", &mut Ctx { unit: Some(e), reason: Some("killed".into()), ..Default::default() });
        assert_eq!(b.units[busy].skill.as_ref().unwrap().sp, 0.);
        assert_eq!(b.units[ready].skill.as_ref().unwrap().sp, index as f64 * 2.);
    }
}

#[test]
fn regulation_greyy_rolls_for_each_physical_splash_and_aftershock() {
    let (mut b, e, us) = battle_with_op("enemy_1500_skulsr", 1, "chess_char_2_14_a");
    for phase in ["ball", "initial", "aftershock"] {
        b.remove_buff_key(e, "sluggish");
        while !b.rng.clone().chance(0.25) { b.rng.next(); }
        b.deal_damage(Some(us[0]), e, DmgOpts {
            amount: 10.,
            typ: if phase == "ball" { "arts" } else { "phys" }.into(),
            is_attack: phase == "initial",
            is_splash: true,
            tags: vec![phase.into()],
            ..Default::default()
        });
        assert_eq!(b.units[e].find_buff("sluggish").is_some(), phase != "ball", "{phase}");
    }
}

#[test]
fn regulation_eye_cost_tie_grants_the_deployment_bonus() {
    let (mut b, _, us) = battle_roster("enemy_1500_skulsr", vec![
        json!({"uid":1,"col":3,"row":9,"chessId":"chess_char_5_08_a","skillIndex":1}),
        json!({"uid":2,"col":4,"row":9,"chessId":"chess_char_1_01_a","skillIndex":1}),
    ], json!({}));
    let (source, ally) = (us[0], us[1]);
    let eye = b.units[source].mem.get("eyeCost").unwrap().as_f64().unwrap();
    for delta in [1., 0., -1.] {
        b.units[ally].base.cost = eye + delta;
        let s = b.units[ally].skill.as_mut().unwrap();
        s.sp = 0.;
        s.charges = 0.;
        b.emit("deploy", &mut Ctx { unit: Some(ally), ..Default::default() });
        assert_eq!(b.units[ally].skill.as_ref().unwrap().sp > 0., delta <= 0., "delta {delta}");
    }
}

#[test]
fn regulation_cold_blast_keeps_its_origin_and_checks_targets_at_impact() {
    for (key, delay, duration, both) in [
        ("enemy_1067_snslime", 1.0, 10., false),
        ("enemy_1067_snslime_2", 1.0, 10., false),
        ("enemy_1191_krgrg", 1.2, 5., true),
        ("enemy_1191_krgrg_2", 1.2, 5., true),
    ] {
        let (mut b, e, us) = battle_wave(key, 2, vec![
            json!({"uid":1,"col":3,"row":9,"chessId":"chess_char_1_01_a","skillIndex":1}),
            json!({"uid":2,"col":4,"row":9,"chessId":"chess_char_1_01_a","skillIndex":1}),
        ], json!({}));
        let other = b.enemies[1];
        let (x, y) = (b.units[e].x, b.units[e].y);
        let (enters, leaves) = (us[0], us[1]);
        b.units[enters].x = x + 3.;
        b.units[leaves].x = x;
        for t in [enters, leaves, other] { b.units[t].y = y; }
        b.units[other].x = x;
        b.kill(e, None);
        b.units[e].x = x + 5.;
        b.units[enters].x = x + 1.5;
        b.units[leaves].x = x + 3.;
        b.time += delay - 0.01;
        b.run_scheduled();
        for u in [enters, leaves, other] {
            assert!(b.units[u].find_buff("cold").is_none(), "early blast on {key}");
        }
        b.time += 0.02;
        b.run_scheduled();
        let cold = b.units[enters].find_buff("cold").expect(key);
        assert_eq!(cold.borrow().time_left, duration, "{key}");
        assert!(b.units[enters].find_buff("freeze").is_none());
        assert!(b.units[leaves].find_buff("cold").is_none());
        assert_eq!(b.units[other].find_buff("cold").is_some(), both, "{key}");
        assert_eq!(b.error_count, 0, "{:?}", b.errors);
    }
}

#[test]
fn regulation_hostile_cold_converts_only_the_incoming_application() {
    let (mut b, e, us) = battle("enemy_1500_skulsr", 1);
    let u = us[0];
    let cold = |b: &mut Battle, t, seconds| {
        assert!(b.apply_status(t, "cold", StatusOpts { duration: Some(seconds), ..Default::default() }));
    };
    cold(&mut b, u, 5.);
    cold(&mut b, u, 2.);
    assert_eq!(b.units[u].find_buff("freeze").unwrap().borrow().time_left, 2.);
    assert_eq!(b.units[u].find_buff("cold").unwrap().borrow().time_left, 5.);
    b.remove_buff_key(u, "cold");
    cold(&mut b, u, 4.);
    assert!(b.units[u].find_buff("cold").is_none());
    assert_eq!(b.units[u].find_buff("freeze").unwrap().borrow().time_left, 4.);
    cold(&mut b, e, 5.);
    cold(&mut b, e, 2.);
    assert_eq!(b.units[e].find_buff("freeze").unwrap().borrow().time_left, 5.);
    assert!(b.units[e].find_buff("cold").is_none());
}

fn blood_hit(b: &mut Battle, caster: UId, target: UId) {
    b.deal_damage(Some(caster), target, DmgOpts {
        amount: 10., typ: "true".into(), is_attack: true, ..Default::default()
    });
}

#[test]
fn regulation_hp_steal_precedes_damage_and_uses_independent_caps() {
    use stronghold_rs::sim::unit::BuffSpec;
    let (mut b, e, us) = battle_wave("enemy_1500_skulsr", 2, vec![
        json!({"uid":1,"col":3,"row":9,"chessId":"chess_char_5_16_a","skillIndex":2}),
        json!({"uid":2,"col":4,"row":9,"chessId":"chess_char_5_16_a","skillIndex":2}),
    ], json!({}));
    let (first, second, other) = (us[0], us[1], b.enemies[1]);
    for u in [first, e, other] {
        b.units[u].base.max_hp = 10000.;
        let mut m = BuffSpec::new("test:double");
        m.mods = Some(vec![("hpPct".into(), 1.)]);
        b.add_buff(u, m);
        b.units[u].s();
    }
    let (start, initial) = (b.units[first].s().max_hp, b.units[e].s().max_hp);
    b.units[e].hp = initial / 2.;
    blood_hit(&mut b, first, e);
    let gain = b.units[first].s().max_hp - start;
    assert!(gain > 0.);
    assert_eq!(gain, b.units[first].mem.get("stolen").unwrap().as_f64().unwrap());
    assert_eq!(b.units[e].s().max_hp, initial - gain);
    assert!((b.units[e].hp - ((initial - gain) / 2. - 10.)).abs() < 1e-6);
    blood_hit(&mut b, second, e);
    assert_eq!(b.units[e].s().max_hp, initial - gain);
    for _ in 0..30 { blood_hit(&mut b, first, e); }
    let capped = b.units[first].s().max_hp;
    let before = b.units[other].s().max_hp;
    blood_hit(&mut b, first, other);
    assert_eq!(b.units[first].s().max_hp, capped);
    assert_eq!(b.units[other].s().max_hp, before - gain);
}

#[test]
fn regulation_hit_count_blocks_steal_and_limits_candle_transfer() {
    let (mut b, e, us) = battle_wave("enemy_1500_skulsr", 2, vec![
        json!({"uid":1,"col":3,"row":9,"chessId":"chess_char_5_16_a","skillIndex":2})
    ], json!({}));
    let (u, candle) = (us[0], b.enemies[1]);
    stronghold_rs::sim::content::ekits::hit_count(&mut b, e, true, false);
    let before = b.units[e].s().max_hp;
    let hp = b.units[e].hp;
    blood_hit(&mut b, u, e);
    assert_eq!(b.units[e].s().max_hp, before);
    assert_eq!(b.units[e].hp, hp - 1.);
    b.units[candle].mem.insert("candleOwner".into(), json!(u));
    b.units[candle].mem.insert("candleOf".into(), json!(e));
    blood_hit(&mut b, u, candle);
    assert_eq!(b.units[e].hp, hp - 2.);
    assert_eq!(b.units[u].mem.get("stolen").unwrap().as_f64(), Some(0.));
}

fn activate_after_intro(b: &mut Battle, u: UId) {
    assert!(b.skill_activate(u, "test", true));
    for _ in 0..90 {
        if b.units[u].skill.as_ref().unwrap().active { return; }
        b.time += b.dt;
        b.skill_tick(u, b.dt);
    }
    panic!("skill did not start after its intro");
}

#[test]
fn regulation_tocka_transfers_rearm_a_single_mark_outside_s3_attacks() {
    let (mut b, e, us) = battle_roster("enemy_1500_skulsr", vec![
        json!({"uid":1,"col":3,"row":9,"chessId":"chess_char_5_25_a","skillIndex":2}),
        json!({"uid":2,"col":4,"row":9,"chessId":"chess_char_1_01_a","skillIndex":1}),
        json!({"uid":3,"col":5,"row":9,"chessId":"chess_char_1_01_a","skillIndex":1}),
    ], json!({}));
    let u = us[0];
    b.units[u].range_keys = (3..=5).map(|col| 9 * stronghold_rs::sim::COLS + col).collect();
    activate_after_intro(&mut b, u);
    let shot = |b: &mut Battle| {
        b.emit("attack", &mut Ctx { attacker: Some(u), targets: vec![e], ..Default::default() });
    };
    assert!(b.units[u].find_buff("tocka:snow").is_some());
    shot(&mut b);
    assert_eq!(b.remove_buff_key(u, "tocka:snow"), 1);
    let key = format!("tocka:s3:{}", b.units[u].id);
    for _ in 0..2 {
        let holder = *us[1..].iter().find(|&&a| b.units[a].find_buff(&key).is_some()).unwrap();
        b.emit("skillStart", &mut Ctx { unit: Some(holder), ..Default::default() });
    }
    assert_eq!(b.units[u].buffs.iter().filter(|x| x.borrow().key == "tocka:snow").count(), 1);
    b.units[u].skill.as_mut().unwrap().active = false;
    shot(&mut b);
    assert!(b.units[u].find_buff("tocka:snow").is_none());
}

#[test]
fn regulation_gladiia_vortex_has_six_damage_ticks_and_a_pull_only_tail() {
    let (mut b, e, us) = battle_with_bonds("enemy_1500_skulsr", 1, "chess_char_5_09_a", 2, json!({}));
    let u = us[0];
    b.units[u].range_keys = (3..=6).map(|col| 9 * stronghold_rs::sim::COLS + col).collect();
    b.units[e].base.max_hp = 1e6;
    b.units[e].mark_dirty();
    b.units[e].s();
    b.units[e].hp = 1e6;
    let hits = Rc::new(std::cell::Cell::new(0));
    let observed = hits.clone();
    b.on("damaged", Rc::new(move |_, c| {
        if c.target == Some(e) && c.info.as_ref().is_some_and(|d| d.borrow().tags.iter().any(|t| t == "tornado")) {
            observed.set(observed.get() + 1);
        }
    }), 0., stronghold_rs::sim::hooks::Owner::None, false);
    b.build_enemy_index();
    activate_after_intro(&mut b, u);
    assert_eq!(hits.get(), 1);
    for _ in 0..(7.6 / b.dt).ceil() as usize { b.time += b.dt; b.run_scheduled(); }
    assert_eq!(hits.get(), 6);
    assert!(b.units[e].find_buff("bind").is_some());
    for _ in 0..(2. / b.dt).ceil() as usize { b.time += b.dt; b.run_scheduled(); }
    assert_eq!(hits.get(), 6);
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
}

#[test]
fn reconstruction_starts_losing_hp_on_its_first_interval() {
    let spec = json!({
        "kind":"normal","flags":{"queuedLead":0}, "stageId":"act3autochess_m02", "round":1, "timeLimit":90,
        "players":[{"playerId":"probe", "coords":"field", "units":[
            {"uid":1,"col":3,"row":9,"chessId":"chess_char_5_20_a","potential":1},
            {"uid":2,"col":4,"row":9,"kind":"token","tokenId":"token_10050_monstr_prosts","ownerUid":1}
        ]}],
        "spawns":[{"enemyKey":"enemy_1019_jshoot","time":10,"count":1,"routeIndex":0}]
    });
    let mut b = Battle::new(data(), &spec, 1, "probe");
    b.start();
    let t = b.players[0].units.iter().copied().find(|&i| b.units[i].owner_unit.is_some()).unwrap();
    assert!(b.units[t].deployed);
    let hp = b.units[t].hp;
    // Check nominal deadlines independently from the battle's fixed step.
    for (time, lost) in [(0.09, 0.), (0.10, 8.), (0.19, 8.), (0.20, 16.)] {
        b.time = time;
        b.run_scheduled();
        assert!((b.units[t].hp - (hp - lost)).abs() < 1e-5, "time {time}");
    }
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
}

#[test]
fn salt_cannon_can_board_a_stealthed_passenger_but_not_a_hidden_one() {
    let route = json!({"motion":"WALK","start":[12,6],"end":[12,2],"checkpoints":[]});
    let spec = json!({
        "kind":"normal","flags":{"queuedLead":0}, "stageId":"act3autochess_m10", "round":1, "timeLimit":90,
        "rect":{"r0":9,"r1":12,"c0":0,"c1":10},
        "waveTemplate":{"routes":[route]}, "routes":[route],
        "players":[{"playerId":"probe","coords":"field","units":[
            {"uid":1,"col":2,"row":9,"chessId":"chess_char_1_01_a","skillIndex":1,"potential":1}
        ]}],
        "spawns":[{"enemyKey":"enemy_1019_jshoot_2","time":0,"count":1,"routeIndex":0}]
    });
    let mut b = Battle::new(data(), &spec, 1, "probe");
    b.start();
    support::spawn_at_zero(&mut b);
    let e = b.enemies.iter().copied().find(|&i| b.units[i].kind == stronghold_rs::sim::unit::Kind::Enemy).unwrap();
    assert!(b.enemy_stealthed(e));
    assert!(!b.can_target_enemy(None, e, None));
    b.units[e].hidden = true;
    b.emit("tick", &mut Ctx { dt: 0.03, ..Default::default() });
    assert!(!b.units[e].mem.contains_key("carrier"));
    b.units[e].hidden = false;
    b.emit("tick", &mut Ctx { dt: 0.03, ..Default::default() });
    assert!(b.units[e].mem.contains_key("carrier") && b.units[e].hidden);
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
}

#[test]
fn santalla_keeps_dropping_icicles_without_a_target() {
    let (mut b, e, us) = battle_with_bonds("enemy_1019_jshoot", 1, "chess_char_4_27_a", 1, json!({}));
    let u = us[0];
    b.units[e].alive = false;
    b.build_enemy_index();
    assert!(b.skill_activate(u, "test", true));
    for _ in 0..60 {
        b.time += b.dt;
        b.skill_tick(u, b.dt);
    }
    assert!(b.units[u].ustats.attacks >= 2.);
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
}

#[test]
fn santalla_can_start_s2_with_a_stealthed_enemy_in_its_trigger_area() {
    let unit = json!({"uid":1,"col":3,"row":9,"dir":"RIGHT","chessId":"chess_char_4_27_a","skillIndex":1,"potential":1});
    let (mut b, e, us) = battle_roster("enemy_1019_jshoot_2", vec![unit], json!({}));
    let u = us[0];
    assert!(b.enemy_stealthed(e));
    assert!(!b.can_target_enemy(Some(u), e, None));
    b.time = 3.;
    b.skill_add_charge(u, 1.);
    b.units[e].alive = false;
    b.build_enemy_index();
    b.skill_tick(u, b.dt);
    assert!(!b.units[u].skill.as_ref().unwrap().active);
    b.units[e].alive = true;
    b.build_enemy_index();
    b.skill_tick(u, b.dt);
    assert!(b.units[u].skill.as_ref().unwrap().active);
    assert!(!b.can_target_enemy(Some(u), e, None));
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
}
