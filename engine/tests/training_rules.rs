//! V3_1_1 offline training. Separate test binary so the process-wide switch cache is isolated.
mod support;
use serde_json::json;
use std::{cell::RefCell, rc::Rc, sync::Once};
use stronghold_rs::sim::{
    attack::{make_damage_info, DmgOpts},
    boss::BossPool,
    defs::SimData,
    Battle, LEADER_DT, NORMAL_DT,
};

fn setup() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap();
    static SETUP: Once = Once::new();
    SETUP.call_once(|| {
        std::env::set_var("SH_REAL_FIXES", "all");
        std::env::set_var(
            "SH_ENEMY_BUFFS",
            root.join("training/econ/full/enemy_buffs_single20.json"),
        );
    });
}

fn data() -> Option<Rc<SimData>> {
    setup();
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap();
    let path = root.join("data/simdata_v3_1_1_diy_p1.json");
    if !path.is_file() {
        eprintln!("skip: no sim data at {}", path.display());
        return None;
    }
    Some(Rc::new(SimData::load(path.to_str().unwrap())))
}

fn field(data: Rc<SimData>, kind: &str, pool: Option<BossPool>) -> Battle {
    let spec = json!({"kind":kind, "stageId":"act3autochess_m02", "round":7});
    Battle::with_pool(data, &spec, 1, "training", pool)
}

fn spawn(b: &mut Battle, key: &str, hp_mul: f64, boss: bool) -> usize {
    let r = b.rect.r0;
    let tag = if boss { "boss" } else { "test" };
    b.queue_spawn(
        &json!({"time":0, "enemyKey":key, "tag":tag, "mods":{"hpMul":hp_mul},
        "route":{"motion":"WALK", "start":[r,0], "end":[r,9]}}),
        true,
    );
    support::spawn_at_zero(b);
    *b.enemies.last().unwrap()
}

#[test]
fn leader_only_step_and_integer_damage_in_all_pool_modes() {
    let Some(d) = data() else { return };
    let rules = json!({"timeScale":2.0});
    assert_eq!(stronghold_rs::teach::boss_time_scale(&rules, true), 1.5);
    assert_eq!(stronghold_rs::teach::boss_time_scale(&rules, false), 1.5); // co-op too (SH_COOP_BOSSCLOCK, on by default)
    let calibrated = std::env::var("SH_CALIBRATION").as_deref() == Ok("full");
    let normal_dt = if calibrated { stronghold_rs::sim::TICK } else { NORMAL_DT };
    assert_eq!(field(d.clone(), "normal", None).dt, normal_dt);
    assert_eq!(field(d.clone(), "unite", None).dt, NORMAL_DT);
    for kind in ["boss", "hidden"] {
        let hp = 1_000_000.0;
        for pool in [
            BossPool::credit(hp, hp),
            BossPool::local(hp, Some(hp)),
            BossPool::shared(hp),
        ] {
            let mut b = field(d.clone(), kind, Some(pool));
            assert_eq!(b.dt, LEADER_DT);
            let u = spawn(&mut b, "enemy_1000_gopro_2", 1.0, true);
            assert!(b.units[u].boss_pool);
            let hit = |b: &mut Battle, n: f64, damage: bool| {
                let info = make_damage_info(&DmgOpts {
                    typ: "true".into(),
                    ..Default::default()
                });
                b.apply_hp_decrease(None, None, u, Rc::new(RefCell::new(info)), n, damage)
            };
            assert_eq!(hit(&mut b, 100.25, true), 101.0);
            assert_eq!(hit(&mut b, 100.25, true), 101.0);
            assert!(!b.leader_hit_cancelled(u, 299_999.001));
            assert!(b.leader_hit_cancelled(u, 299_999.1));
            assert_eq!(hit(&mut b, 299_999.001, true), 299_999.0);
            assert_eq!(hit(&mut b, 299_999.1, true), 0.0);
            assert_eq!(hit(&mut b, 300_000.0, true), 0.0);
            assert_eq!(hit(&mut b, 10.25, false), 10.25);
            assert_eq!(
                b.shared_boss.as_ref().unwrap().hp(),
                hp - 202.0 - 299_999.0 - 10.25
            );
        }
    }
}

#[test]
fn round_seven_children_keep_their_own_hit_counts_and_speed_overrides() {
    let Some(d) = data() else { return };
    let mut b = field(d, "normal", None);
    let mul = (0..5).fold(1.0, |x, _| x * 1.2);
    for (key, hits) in [("enemy_1196_msfyin", 2.0), ("enemy_1198_msfshu_2", 10.0)] {
        let u = spawn(&mut b, key, mul, false);
        assert_eq!(b.units[u].base.max_hp, hits);
        assert_eq!(b.units[u].hp, hits);
    }
    let u = spawn(&mut b, "enemy_1000_gopro_2", 1.0, false);
    for (raw, speed) in [(0.0, 0.0), (0.01, 0.1), (0.3, 0.3)] {
        b.units[u].base.move_speed = raw;
        b.units[u].mark_dirty();
        assert_eq!(b.units[u].s().move_speed, speed);
    }
    b.units[u].base.move_speed = 0.01;
    b.units[u].mem.insert("moveSpeedFloor".into(), 0.02.into());
    b.units[u].mark_dirty();
    assert_eq!(b.units[u].s().move_speed, 0.02);
}

#[test]
fn explicit_zero_is_distinct_from_missing_and_level_overrides_are_local() {
    use stronghold_rs::sim::defs::normalize_enemy;
    let Some(d) = data() else { return };
    let absent = normalize_enemy("probe", &json!({}));
    assert_eq!((absent.aspd, absent.block_cnt, absent.lpr), (100., 1., 1.));
    let zero = json!({"stats":{"aspd":0,"blockCnt":0,"lpr":0}});
    let inline = normalize_enemy("probe", &zero);
    assert_eq!((inline.aspd, inline.block_cnt, inline.lpr), (0., 0., 0.));
    for key in [
        "enemy_9017_achunt",
        "enemy_9017_achunt_2",
        "enemy_9021_acduml",
        "enemy_9021_acduml_2",
        "enemy_9022_acdumm",
        "enemy_9038_achest",
    ] {
        assert_eq!(d.get_enemy(key).unwrap().aspd, 0., "{key}");
    }
    for key in [
        "enemy_2001_duckmi_2",
        "enemy_2002_bearmi_2",
        "enemy_2034_sythef_2",
        "enemy_2085_skzjxd_2",
    ] {
        assert_eq!(d.get_enemy(key).unwrap().lpr, 0., "{key}");
    }
    assert_eq!(d.get_enemy("enemy_9024_acsgnt").unwrap().block_cnt, 0.);
    let key = "enemy_1000_gopro_2";
    let mut b = field(d.clone(), "normal", None);
    b.enemy_overrides = json!({(key):zero});
    let u = spawn(&mut b, key, 1., false);
    assert_eq!(
        (
            b.units[u].base.aspd,
            b.units[u].block_weight,
            b.units[u].lpr
        ),
        (0., 0., 0.)
    );
    assert_eq!(b.units[u].s().aspd, 10.);
    b.enemy_overrides = json!({(key):{"stats":{"aspd":120,"blockCnt":2,"lpr":3}}});
    let v = spawn(&mut b, key, 1., false);
    assert_eq!(
        (
            b.units[v].base.aspd,
            b.units[v].block_weight,
            b.units[v].lpr
        ),
        (120., 2., 3.)
    );
    assert_eq!(b.units[u].base.aspd, 0.);
    assert_eq!(d.get_enemy(key).unwrap().aspd, 100.);
}

#[test]
fn damage_floor_penetration_and_true_damage() {
    use stronghold_rs::sim::{attack::mitigate, Stats, FP_SCALE};
    setup();
    let mut s = Stats {
        def: 100.,
        res: 50.,
        ..Default::default()
    };
    assert_eq!(mitigate(100., "phys", &s, 20., 0.25, 0., 0., 0.), 40.);
    // BattleFormula multiplies by the Q32.32 conversion of 0.01f after resistance.
    assert_eq!(
        mitigate(100., "arts", &s, 0., 0., 10., 0.25, 0.) * FP_SCALE,
        7000. * 42949672.
    );
    s.res = 100.;
    let floor = 100. * 0.05_f32 as f64;
    for (kind, expected) in [("phys", floor), ("arts", floor), ("true", 100.)] {
        assert_eq!(mitigate(100., kind, &s, 0., 0., 0., 0., 0.), expected);
    }
}

#[test]
fn fixed_step_and_attack_speed_limits() {
    use stronghold_rs::sim::FP_SCALE;
    assert_eq!(FP_SCALE, 4294967296.);
    assert_eq!(NORMAL_DT * FP_SCALE, 143165440.);
    assert_eq!(LEADER_DT * FP_SCALE, 214748364.);
    let Some(d) = data() else { return };
    let mut b = field(d, "normal", None);
    let u = spawn(&mut b, "enemy_1000_gopro_2", 1., false);
    for (raw, expected, ticks) in [
        (1., 10., 85899345840.),
        (100., 100., 8589934592.),
        (800., 600., 1431655765.),
    ] {
        b.units[u].base.aspd = raw;
        b.units[u].base.bat = 2.;
        b.units[u].mark_dirty();
        let stats = b.units[u].s();
        assert_eq!(stats.aspd, expected);
        assert_eq!(stats.interval * FP_SCALE, ticks);
    }
}

#[test]
fn stalkers_keep_keyframe_priority_and_dodge_without_removing_other_taunts() {
    let Some(d) = data() else { return };
    for (id, base, expected) in [
        ("chess_char_3_18_a", -1., -1.),
        ("chess_char_3_18_b", -1., -1.),
        ("chess_char_4_11_a", -1., -1.),
        ("chess_char_4_11_b", -1., -1.),
        ("chess_char_4_06_b", 0., -1.),
        ("chess_char_4_13_a", 0., 1.),
        ("chess_char_4_13_b", 0., 1.),
    ] {
        let op = &d.chess[&format!("{id}|{}", d.loadouts[id])];
        let spec = json!({"kind":"normal","stageId":"act3autochess_m02","round":1,
        "players":[{"playerId":"test","coords":"field","units":[{
            "uid":1,"row":10,"col":3,"chessId":id,"potential":1,
            "skillIndex":op.loadout["skillIndex"],"moduleId":op.loadout["moduleId"]
        }]}]});
        let mut b = Battle::new(d.clone(), &spec, 1, "test");
        let u = b.players[0].units[0];
        b.start();
        assert!(b.units[u].deployed, "{id}");
        assert_eq!(b.units[u].base.taunt_level, base, "{id}");
        let stats = b.units[u].s();
        assert_eq!(stats.taunt, expected, "{id}");
        if base == -1. {
            assert_eq!((stats.dodge_phys, stats.dodge_arts), (0.5, 0.5), "{id}");
        }
    }
}

#[test]
fn leader_waits_for_external_confirmation_and_recovers_after_expiry() {
    let Some(d) = data() else { return };
    let mut b = field(d, "boss", Some(BossPool::sequenced(1000., 1000.)));
    let u = spawn(&mut b, "enemy_1000_gopro_2", 1., true);
    let hit = |b: &mut Battle, amount| b.pool_hp_decrease(None, u, amount);
    assert_eq!(hit(&mut b, 700.), 700.);
    assert_eq!(b.update_boss_seq(1, &[], None), Ok(1000.));
    assert_eq!(hit(&mut b, 600.), 299.);
    assert!(!b.hp_gone(u));
    assert_eq!(b.update_boss_seq(90, &[], None), Ok(1000.));
    assert_eq!(b.shared_boss.as_ref().unwrap().hp(), 1.);
    assert_eq!(b.update_boss_seq(91, &[], None), Ok(1000.));
    assert_eq!(b.shared_boss.as_ref().unwrap().hp(), 400.);
    assert_eq!(b.update_boss_seq(91, &[1], None), Ok(400.));
    assert!(b.units[u].alive);
    assert_eq!(hit(&mut b, 400.), 399.);
    assert_eq!(b.update_boss_seq(92, &[91], None), Ok(0.));
    assert!(b.hp_gone(u));
    assert!(!b.units[u].alive);
}

#[test]
fn same_enemy_uses_token_action_only_when_summoned() {
    use stronghold_rs::{
        coop::build_unite_wave,
        data::{version_dir, Data},
        sim::content::ekits::{spawn_children, ChildOpts},
    };
    let Some(d) = data() else { return };
    let mut b = Battle::new(
        d,
        &json!({"stageId":"act3autochess_m02","kind":"normal",
        "modeId":"mode_multi_abyss","round":7,"players":[{"playerId":"ai_0","units":[]}]}),
        1,
        "n:ai_0",
    );
    let parent = spawn(&mut b, "enemy_1197_sfshu", 1., false);
    let key = "enemy_1198_msfshu";
    let wave = spawn(&mut b, key, 1., false);
    let child = spawn_children(
        &mut b,
        parent,
        key,
        1.,
        ChildOpts {
            count_in_total: Some(true),
            ..Default::default()
        },
    )[0];
    b.leak(wave);
    b.leak(child);
    let leaks = &b.per_player[0].leaked;
    assert_eq!(leaks.len(), 2);
    assert!(!leaks[0].contains_key("isToken"));
    assert_eq!(leaks[1]["isToken"], true);
    let dir = version_dir();
    if !std::path::Path::new(&dir).join("config.json").is_file() {
        eprintln!("skip: no wave data");
        return;
    }
    let data = Data::load(&dir, "mode_multi_abyss");
    let entries: Vec<_> = leaks
        .iter()
        .cloned()
        .map(serde_json::Value::Object)
        .collect();
    for helpers in [1, 2] {
        let (_, spawns, _) = build_unite_wave(&data, &entries, helpers);
        assert_eq!(spawns.len(), 2);
        assert_eq!(spawns[0]["actionIndex"], 3);
        assert_eq!(spawns[1]["actionIndex"], 6);
        assert_eq!(spawns[0]["time"].as_f64(), Some(3.));
        assert_eq!(
            spawns[1]["time"].as_f64(),
            Some(if helpers == 1 { 5. } else { 3. })
        );
    }
}

fn empty_field(d: Rc<SimData>, kind: &str, mode: &str) -> Battle {
    let mut b = Battle::new(
        d,
        &json!({"stageId":"act3autochess_m02","kind":kind,"modeId":mode,
        "round":7,"players":[{"playerId":"ai_1","units":[]}]}),
        1,
        "ink",
    );
    b.start();
    b
}

fn entrant(b: &mut Battle, enemy: &str, source: &str, time: f64) {
    let r = b.rect.r0 + 1;
    b.queue_spawn(
        &json!({"enemyKey":enemy, "time":time, "sourcePlayerId":source,
        "route":{"motion":"WALK","start":[r,5],"end":[r,0]}}),
        true,
    );
    b.process_spawns();
}

#[test]
fn ink_children_are_staggered_and_billed_only_on_their_home_field() {
    let Some(d) = data() else { return };
    for (kind, mode) in [
        ("normal", "mode_single_20"),
        ("normal", "mode_multi_abyss"),
        ("unite", "mode_multi_abyss"),
    ] {
        let mut b = empty_field(d.clone(), kind, mode);
        entrant(&mut b, "enemy_1197_sfshu_2", "ai_0", 0.);
        let parent = *b.enemies.last().unwrap();
        let (x, y) = (b.units[parent].x, b.units[parent].y);
        b.kill(parent, None);
        assert!(b.has_pending_enemy_schedules());
        assert!(!b.units.iter().any(|u| u.def_id == "enemy_1198_msfshu_2"));
        // Exercise removal of the parent, wave completion and actual callbacks.
        for _ in 0..23 {
            b.step();
            assert!(!b.finished);
        }
        let children: Vec<_> = b
            .enemies
            .iter()
            .copied()
            .filter(|&i| b.units[i].def_id == "enemy_1198_msfshu_2")
            .collect();
        assert_eq!(children.len(), 3);
        assert!(!b.has_pending_enemy_schedules());
        assert!(b.units[children[0]].deployed_at < b.units[children[2]].deployed_at);
        for i in children {
            let child = &b.units[i];
            assert!(child.deployed_at <= 0.7 + b.dt);
            assert!((child.spawn_x - x).abs() <= 0.5 && (child.spawn_y - y).abs() <= 0.5);
            assert!(child.counted && !child.in_total);
            b.leak(i);
        }
        b.step();
        let result = b.result.as_ref().unwrap();
        let leaks = result["perPlayer"]["ai_1"]["leaked"].as_array().unwrap();
        assert_eq!(leaks.len(), 3);
        for l in leaks {
            assert_eq!(l["sourcePlayerId"], "ai_0");
            assert_eq!(l["counted"], true);
            assert_eq!(l["uniteRuntime"] == true, kind == "unite");
            assert_eq!(
                l["isToken"] == true,
                kind == "normal" && mode == "mode_multi_abyss"
            );
        }
        if kind == "unite" {
            assert_eq!(stronghold_rs::coop::count_unite_survivors(result), [0.; 4]);
        }
    }
}

#[test]
fn assist_keeps_entering_tokens_and_reborn_units_but_ignores_new_children() {
    let Some(d) = data() else { return };
    let mut b = empty_field(d, "unite", "mode_multi_abyss");
    entrant(&mut b, "enemy_1197_sfshu_2", "ai_0", 0.);
    let parent = *b.enemies.last().unwrap();
    b.kill(parent, None);
    entrant(&mut b, "enemy_1198_msfshu_2", "ai_2", 0.);
    let token = *b.enemies.last().unwrap();
    b.leak(token);
    entrant(&mut b, "enemy_9010_acpupp", "ai_3", 0.);
    let regen = *b.enemies.last().unwrap();
    b.kill(regen, None);
    assert!(b.units[regen].alive);
    assert_eq!(b.units[regen].hp, 15.);
    for _ in 0..33 {
        b.step();
    }
    b.force_end("timeout");
    let result = b.result.as_ref().unwrap();
    let leaks = result["perPlayer"]["ai_1"]["leaked"].as_array().unwrap();
    assert_eq!(leaks.len(), 5);
    assert_eq!(
        leaks.iter().filter(|l| l["uniteRuntime"] == true).count(),
        3
    );
    assert_eq!(
        stronghold_rs::coop::count_unite_survivors(result),
        [0., 0., 1., 1.]
    );
}

#[test]
fn assist_timeout_keeps_queued_entrants_separate_from_pending_children() {
    let Some(d) = data() else { return };
    let mut b = empty_field(d, "unite", "mode_multi_abyss");
    entrant(&mut b, "enemy_1197_sfshu_2", "ai_0", 0.);
    let parent = *b.enemies.last().unwrap();
    b.kill(parent, None);
    entrant(&mut b, "enemy_1198_msfshu", "ai_2", 5.);
    b.force_end("timeout");
    let result = b.result.as_ref().unwrap();
    assert_eq!(result["unspawned"].as_array().unwrap().len(), 1);
    assert_eq!(result["unspawned"][0]["sourcePlayerId"], "ai_2");
    assert_eq!(
        stronghold_rs::coop::count_unite_survivors(result),
        [0., 0., 1., 0.]
    );
}

#[test]
fn only_original_entrants_count_towards_helper_loss() {
    let result = json!({"perPlayer":{"helper":{"leaked":[
        {"sourcePlayerId":"ai_1","counted":true},
        {"sourcePlayerId":"ai_2","counted":false},
        {"sourcePlayerId":"ai_2","uniteRuntime":true},
        {"sourcePlayerId":"ai_3","isToken":true}
    ]}},"unspawned":[{"sourcePlayerId":"ai_1"}]});
    assert_eq!(
        stronghold_rs::coop::count_unite_survivors(&result),
        [0., 2., 0., 1.]
    );
}

#[test]
fn flying_route_and_target_distance_share_the_same_fixed_point_precision() {
    use stronghold_rs::sim::{ai, FP_SCALE};
    let Some(d) = data() else { return };
    let mut b = field(d, "normal", None);
    let r = b.rect.r0;
    b.queue_spawn(
        &json!({"time":0,"enemyKey":"enemy_1005_yokai",
        "route":{"motion":"FLY","start":[r,1],"end":[r+2,3]}}),
        true,
    );
    b.process_spawns();
    let e = b.enemies[0];
    assert_eq!(b.units[e].motion, "FLY");
    let speed = b.units[e].s().move_speed;
    let distance = ((speed * 0.5 * FP_SCALE).trunc() as i128 * 143165440) >> 32;
    let diagonal = (8_u128 << 64).isqrt() as i128;
    let unit = ((2_i128 << 64) + diagonal / 2) / diagonal;
    let moved = ((unit * distance) >> 32) as f64;
    let origin = (b.units[e].x, b.units[e].y);
    assert_eq!(b.remaining_distance(e) * FP_SCALE, diagonal as f64);
    ai::update_enemy(&mut b, e, NORMAL_DT);
    assert_eq!((b.units[e].x - origin.0) * FP_SCALE, moved);
    assert_eq!((b.units[e].y - origin.1) * FP_SCALE, moved);
    let left = (2.0 * FP_SCALE - moved) as u128;
    assert_eq!(
        b.remaining_distance(e) * FP_SCALE,
        (2 * left * left).isqrt() as f64
    );
}
