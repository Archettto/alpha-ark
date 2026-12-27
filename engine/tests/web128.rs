//! Behavior tests on the shipped V3_1_1 training roster. No replay files required.
mod support;
use serde_json::{json, Value};
use std::{path::Path, rc::Rc, sync::Once};
use stronghold_rs::sim::{defs::SimData, Battle};

fn setup() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        std::env::set_var("SH_REAL_FIXES", "all");
        std::env::set_var("SH_STRIKE_PROFILE", "all");
        std::env::set_var("SH_DEV_FIXES", "all");
    });
}
fn op(id: &str, uid: i64, row: i32, col: i32, skill: i32) -> Value {
    json!({"kind":"chess","chessId":format!("chess_char_{id}_a"),"uid":uid,
        "row":row,"col":col,"abs":true,"dir":"RIGHT","skillIndex":skill,"items":[]})
}
fn field(player: Value) -> Battle {
    setup();
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("../data/simdata_v3_1_1_diy_p1.json");
    let d = Rc::new(SimData::load(file.to_str().unwrap()));
    let mut battle = Battle::new(
        d,
        &json!({"kind":"normal","flags":{"queuedLead":0},"stageId":"act3autochess_m02","round":7,
        "players":[player],"spawns":[{"time":120,"enemyKey":"enemy_1000_gopro_2",
        "route":{"motion":"WALK","start":[9,0],"end":[9,9]}}]}),
        1,
        "test",
    );
    battle.start();
    battle
}
fn player(units: Vec<Value>) -> Value {
    json!({"playerId":"p","side":"L","seat":0,"units":units,"bonds":{},"coords":"field"})
}
fn reserve(id: &str, uid: i64, slot: i64, bond: &str, skill: i32) -> Value {
    let mut x = op(id, uid, 0, 0, skill);
    x["dir"] = "UP".into();
    x["idx"] = slot.into();
    x["bonds"] = json!([bond]);
    x["cultivate"] = 2.into();
    x
}
fn reserves(p: &mut Value, bond: &str, rows: Vec<Value>) {
    p["bonds"][bond] = json!({"count":6,"tier":2,"active":true,"layers":0});
    p["contentInfo"] = json!({"handPieces":rows.iter().map(|x|
        json!({"id":x["chessId"],"uid":x["uid"],"slot":x["idx"],"bonds":x["bonds"]})
    ).collect::<Vec<_>>()});
    p["bench"] = json!(rows);
}

#[test]
fn kazimierz_uses_the_rightmost_card_even_if_ranged() {
    let bond = "kazimierzShip";
    let mut p = player(vec![op("1_04", 1, 9, 4, 1)]);
    let mut ranged = reserve("4_12", 3, 5, bond, 1);
    ranged["items"] = json!(["chess_item_3_16_e_a"]);
    reserves(&mut p, bond, vec![reserve("1_04", 2, 2, bond, 1), ranged]);
    let mut b = field(p);
    let first = b.ally_units[0];
    let dir = b.units[first].dir;
    b.kill(first, None);
    let new = *b.ally_units.last().unwrap();
    assert_eq!(b.units[new].uid, Some(3));
    assert_eq!(b.units[new].dir, dir);
    assert_eq!(b.units[new].cultivate, Some(2));
    assert_eq!(b.units[new].items, ["chess_item_3_16_e_a"]);
    assert!(b.units[first].removed && b.units[new].alive);
    assert_eq!(b.units[new].tile_c, 4);
}

#[test]
fn kazimierz_reserves_can_relay_but_never_twice_from_one_slot() {
    let bond = "kazimierzShip";
    let mut p = player(vec![op("1_04", 1, 9, 4, 1)]);
    reserves(
        &mut p,
        bond,
        vec![
            reserve("1_04", 2, 1, bond, 1),
            reserve("1_04", 3, 2, bond, 1),
        ],
    );
    let mut b = field(p);
    for expected in [3, 2] {
        let unit = *b.ally_units.last().unwrap();
        b.kill(unit, None);
        assert_eq!(b.units[*b.ally_units.last().unwrap()].uid, Some(expected));
    }
    b.kill(*b.ally_units.last().unwrap(), None);
    assert_eq!(b.ally_units.len(), 3);
}

#[test]
fn egir_second_direction_is_capped_and_the_normal_route_still_revives() {
    let bond = "egirShip";
    let mut p = player(vec![op("3_11", 1, 9, 4, 1)]);
    reserves(
        &mut p,
        bond,
        (2..=5).map(|n| reserve("3_11", n, n, bond, 1)).collect(),
    );
    let mut normal = field(p.clone());
    let u = normal.ally_units[0];
    normal.kill(u, None);
    assert!(normal.units[u].alive);
    assert_eq!(normal.ally_units.len(), 1);
    p["bondEffectOverrides"] = json!({"bondeffect_egir":"bondeffect_egir_2"});
    let mut b = field(p);
    for expected in [5, 4, 3] {
        b.kill(*b.ally_units.last().unwrap(), None);
        assert_eq!(b.units[*b.ally_units.last().unwrap()].uid, Some(expected));
    }
    b.kill(*b.ally_units.last().unwrap(), None);
    assert_eq!(b.ally_units.len(), 4);
}

#[test]
fn chnut_waits_for_a_patient_and_locks_the_most_damaged_gauge() {
    let mut b = field(player(vec![
        op("1_15", 1, 9, 3, 0),
        op("1_13", 2, 9, 4, 1),
        op("1_18", 3, 9, 5, 1),
    ]));
    let (u, a, z) = (b.ally_units[0], b.ally_units[1], b.ally_units[2]);
    assert!(!b.skill_activate(u, "test", true));
    b.units[a].elem[0] = 300.;
    b.units[z].elem[1] = 500.;
    let keys = b.units[u].range_keys.clone();
    assert_eq!(b.injured_allies_in_keys(&keys, u, true)[0], z);
    b.units[a].hp *= 0.5;
    assert_eq!(b.injured_allies_in_keys(&keys, u, true)[0], a);
    assert_eq!(b.chnut_patient(u), Some(z));
    assert!(b.skill_activate(u, "test", true));
    b.units[a].elem[0] = 900.;
    assert_eq!(b.skill_gain_sp(u, 1., "test", false, false), 0.);
    let start = b.time;
    for i in 1..=14 {
        b.time = start + b.dt * i as f64;
        b.skill_tick(u, b.dt);
        if i < 14 {
            assert_eq!(b.units[z].elem[1], 500.);
        }
    }
    assert!(b.units[z].elem[1] < 500.);
    assert_eq!(b.units[a].elem[0], 900.);
    assert!(b.units[u].skill.as_ref().unwrap().cast.is_some());
    b.time = start + 28. * b.dt;
    b.skill_tick(u, b.dt);
    assert!(b.units[u].skill.as_ref().unwrap().cast.is_none());
}

#[test]
fn styler_does_not_create_an_extra_piece_and_expires() {
    let owner = op("3_19", 1, 9, 3, 1);
    let mut b = field(player(vec![owner.clone()]));
    assert_eq!(b.ally_units.len(), 1);
    assert!(b.skill_activate(b.ally_units[0], "test", true));
    b.skill_end(b.ally_units[0], "test");
    assert_eq!(b.ally_units.len(), 1);
    let token = json!({"kind":"token","uid":2,"ownerUid":1,"tokenId":"token_10018_robrta_mach",
        "row":9,"col":4,"abs":true,"dir":"LEFT"});
    let mut b = field(player(vec![owner, token]));
    let (u, t) = (b.ally_units[0], b.ally_units[1]);
    assert!(b.units[t].s().flags.has("invulnerable"));
    assert!(b.units[u].find_buff("robrta:def").is_some());
    assert_eq!(
        b.units[u]
            .find_buff("robrta:shield")
            .unwrap()
            .borrow()
            .shield_hits,
        2.
    );
    b.time = 25.1;
    b.run_scheduled();
    assert!(!b.units[t].alive);
    assert!(b.units[u].find_buff("robrta:def").is_none());
    b.players[0].dp = 30.;
    b.time += 15.1;
    b.run_scheduled();
    assert!(b.units[t].alive);
    assert_eq!(b.players[0].dp, 25.);
}

fn enemy(b: &mut Battle, col: i32) -> usize {
    b.pending.clear();
    b.queue_spawn(
        &json!({"time":0,"enemyKey":"enemy_1000_gopro_2","mods":{"hpMul":100.},
        "route":{"motion":"WALK","start":[9,col],"end":[9,9]}}),
        true,
    );
    support::spawn_at_zero(b);
    b.build_enemy_index();
    *b.enemies.last().unwrap()
}

#[test]
fn released_drones_wait_for_owner_and_relaunch_after_a_kill() {
    for id in ["1_09", "3_08"] {
        let mut b = field(player(vec![op(id, 1, 9, 3, 1)]));
        let u = b.ally_units[0];
        let a = enemy(&mut b, 4);
        let z = enemy(&mut b, 5);
        assert!(b.skill_activate(u, "test", true));
        for _ in 0..20 {
            b.time += b.dt;
            b.skill_tick(u, b.dt);
        }
        assert!(b.units[u].skill.as_ref().unwrap().active);
        let a0 = b.units[a].hp;
        let z0 = b.units[z].hp;
        b.skill_on_attack_performed(u, &[a], false, false);
        assert_eq!(b.units[a].hp, a0);
        b.skill_tick(u, b.dt);
        assert!(b.units[a].hp < a0);
        assert_eq!(b.units[z].hp, z0);
        b.kill(a, None);
        for _ in 0..60 {
            b.time += b.dt;
            b.skill_tick(u, b.dt);
        }
        assert_eq!(b.units[z].hp, z0);
        b.skill_on_attack_performed(u, &[z], false, false);
        b.skill_tick(u, b.dt);
        assert!(b.units[z].hp < z0);
        b.skill_end(u, "test");
        assert_eq!(b.units[u].funnel_target, Some(b.units[z].id));
        assert!(b.units[u].profile.as_ref().unwrap().funnel_mul.is_some());
    }
}

#[test]
fn spore_projectile_outlives_the_caster() {
    let mut b = field(player(vec![op("2_13", 1, 9, 3, 1)]));
    let u = b.ally_units[0];
    assert!(!b.skill_activate(u, "test", true));
    let e = enemy(&mut b, 5);
    let hp = b.units[e].hp;
    assert!(b.skill_activate(u, "test", true));
    for i in 1..=21 {
        b.time += b.dt;
        b.skill_tick(u, b.dt);
        if i < 21 {
            assert!(b.projectiles.is_empty());
        }
    }
    assert_eq!(b.projectiles.len(), 1);
    b.kill(u, None);
    for _ in 0..20 {
        b.time += b.dt;
        b.tick_count += 1;
        b.projectiles_update(b.dt);
        b.run_scheduled();
    }
    assert!(b.units[e].hp < hp);
    assert!(b.units[e].s().flags.has("silence"));
}

#[test]
fn base_pool_sizes_include_solo_and_shared_shop_multipliers() {
    setup();
    let dir = stronghold_rs::data::version_dir();
    if !Path::new(&dir).exists() {
        eprintln!("no external economy tables");
        return;
    }
    for (mode, mumu) in [("mode_single_20", 4), ("mode_multi_abyss", 8)] {
        let d = stronghold_rs::data::Data::load(&dir, mode);
        let id = d.cid("chess_char_6_19_a").unwrap();
        assert_eq!(d.pool_copies(id), mumu);
        for (item, n) in [
            ("3_15", 5),
            ("3_16", 6),
            ("5_05", 6),
            ("5_06", 5),
            ("5_09", 5),
            ("5_11", 5),
            ("5_12", 5),
            ("6_01", 5),
            ("6_07", 5),
            ("6_09", 5),
        ] {
            let i = d.iid(&format!("chess_item_{item}_e_a")).unwrap();
            assert_eq!(d.item_pool_copies(i), Some(n), "{mode} {item}");
        }
    }
}

#[test]
fn opening_keeps_immediate_effects_and_blocks_attacks_only() {
    let mut b = field(player(vec![op("1_09", 1, 9, 3, 1)]));
    let u = b.ally_units[0];
    let atk = b.units[u].s().atk;
    assert!(b.skill_activate(u, "test", true));
    assert!(b.units[u].skill.as_ref().unwrap().active);
    assert!(b.units[u].s().atk > atk);
    assert!((b.units[u].atk_cd - 17. * b.dt).abs() < 1e-9);
    b.skill_end(u, "test");
    assert_eq!(b.units[u].atk_cd, 0.);
    b.units[u].atk_cd = 1.5;
    assert!(b.skill_activate(u, "test", true));
    assert_eq!(b.units[u].atk_cd, 1.5);
}

#[test]
fn split_shots_reselect_at_the_second_marker() {
    let mut b = field(player(vec![op("2_05", 1, 9, 3, 1)]));
    let u = b.ally_units[0];
    let first = enemy(&mut b, 4);
    assert!(b.skill_activate(u, "test", true));
    let clip = b.units[u].skill.as_ref().unwrap().cast.unwrap();
    let before = b.projectiles.len();
    b.time = clip.hit_at;
    b.skill_tick(u, b.dt);
    assert_eq!(b.projectiles.len(), before + 1);
    assert_eq!(b.projectiles.last().unwrap().target, Some(first));
    b.kill(first, None);
    let next = enemy(&mut b, 5);
    b.time = clip.follow_up.unwrap();
    b.skill_tick(u, b.dt);
    assert_eq!(b.projectiles.last().unwrap().target, Some(next));
    let after = b.projectiles.len();
    b.skill_tick(u, b.dt);
    assert_eq!(b.projectiles.len(), after);
}

#[test]
fn death_during_a_cast_does_not_launch_the_bottle() {
    let mut b = field(player(vec![op("2_13", 1, 9, 3, 1)]));
    let u = b.ally_units[0];
    enemy(&mut b, 4);
    assert!(b.skill_activate(u, "test", true));
    b.kill(u, None);
    assert!(b.units[u].skill.as_ref().unwrap().cast.is_none());
    b.time = 1.;
    b.run_scheduled();
    assert!(b.projectiles.is_empty());
}
