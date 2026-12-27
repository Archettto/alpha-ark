//! Medic Amiya's damage drives her heal. Test at release without advancing
//! projectiles, so a fake fast bolt cannot pass a same-frame assertion.
use serde_json::json;
use std::{rc::Rc, sync::Once};
use stronghold_rs::sim::{
    ai::{effective_profile, perform_attack},
    defs::SimData,
    Battle, UId,
};

fn setup() -> (Battle, UId, UId, UId, UId) {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        std::env::set_var("SH_CALIBRATION", "full");
    });
    thread_local! {
        static DATA: Rc<SimData> = Rc::new(SimData::load(concat!(
            env!("CARGO_MANIFEST_DIR"), "/../data/simdata_v3_1_1_diy_p1.json"
        )));
    }
    let spec = json!({
        "flags":{"queuedLead":0},
        "kind":"normal","stageId":"act3autochess_m02","round":1,"timeLimit":90,
        "players":[{"playerId":"probe","coords":"field","units":[
            {"uid":1,"col":3,"row":9,"chessId":"chess_char_5_26_a","dir":"RIGHT","skillIndex":1},
            {"uid":2,"col":4,"row":9,"chessId":"chess_char_4_26_a","skillIndex":0},
            {"uid":3,"col":3,"row":10,"chessId":"chess_char_1_19_a","dir":"RIGHT","skillIndex":0}
        ]}],"spawns":[]
    });
    let mut b = Battle::new(DATA.with(Rc::clone), &spec, 1, "probe");
    b.start();
    let ids = &b.players[0].units;
    let (amiya, patient, other) = (ids[0], ids[1], ids[2]);
    for id in [amiya, patient, other] {
        assert!(b.units[id].deployed);
        b.units[id].hp = b.units[id].s().max_hp;
    }
    b.units[patient].hp *= 0.35;
    b.refresh_range(amiya);
    let keys = b.units[amiya].range_keys.clone();
    assert_eq!(b.injured_allies_in_keys(&keys, amiya, false), vec![patient]);
    let r = b.units[amiya].tile_r;
    let c = b.units[amiya].tile_c + 2;
    b.queue_spawn(
        &json!({"time":0, "enemyKey":"enemy_1000_gopro_2","mods":{"hpMul":5},
            "route":{"motion":"WALK","start":[r,c],"end":[r,c+3]}}),
        true,
    );
    b.process_spawns();
    let enemy = *b.enemies.last().unwrap();
    (b, amiya, patient, other, enemy)
}

#[test]
fn amiya_normal_bolt_and_direct_s2_heal_only_on_damage() {
    for active in [false, true] {
        let (mut b, u, patient, _, enemy) = setup();
        b.units[u].skill.as_mut().unwrap().active = active;
        let profile = effective_profile(&b, u);
        assert_eq!(profile.is_skill, active);
        let hp = b.units[patient].hp;
        let enemy_hp = b.units[enemy].hp;
        perform_attack(&mut b, u, &profile, vec![enemy], false);
        if !active {
            assert_eq!(b.projectiles.len(), 1);
            assert_eq!(b.projectiles[0].target, Some(enemy));
            assert_eq!(b.units[enemy].hp, enemy_hp);
            assert_eq!(b.units[patient].hp, hp);
            for _ in 0..30 {
                if b.projectiles.is_empty() { break; }
                assert_eq!(b.units[patient].hp, hp);
                b.projectiles_update(b.dt);
            }
        }
        assert!(b.units[enemy].hp < enemy_hp);
        assert!(b.units[patient].hp > hp);
        assert!(b.projectiles.is_empty());
        let healed = b.units[patient].hp;
        b.projectiles_update(b.dt);
        assert_eq!(b.units[patient].hp, healed);
    }
}

#[test]
fn lost_bolt_does_not_heal() {
    let (mut b, u, patient, _, enemy) = setup();
    let hp = b.units[patient].hp;
    let profile = effective_profile(&b, u);
    perform_attack(&mut b, u, &profile, vec![enemy], false);
    assert_eq!(b.projectiles.len(), 1);
    b.units[enemy].alive = false;
    b.projectiles_update(b.dt);
    assert!(b.projectiles.is_empty());
    assert_eq!(b.units[patient].hp, hp);
}

#[test]
fn invalid_enemy_cannot_produce_a_heal() {
    let (mut b, u, patient, _, enemy) = setup();
    b.units[enemy].alive = false;
    let hp = b.units[patient].hp;
    let profile = effective_profile(&b, u);
    perform_attack(&mut b, u, &profile, vec![enemy], false);
    assert_eq!(b.units[patient].hp, hp);
    assert!(b.projectiles.is_empty());
}

#[test]
fn another_bolt_user_still_needs_projectile_travel() {
    let (mut b, _, _, other, enemy) = setup();
    let profile = effective_profile(&b, other);
    assert_eq!(profile.projectile, "bolt");
    let hp = b.units[enemy].hp;
    perform_attack(&mut b, other, &profile, vec![enemy], false);
    assert_eq!(b.units[enemy].hp, hp);
    assert_eq!(b.projectiles.len(), 1);
    assert_eq!(b.projectiles[0].target, Some(enemy));
}
