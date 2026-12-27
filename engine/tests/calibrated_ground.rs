//! Full calibration uses the post-movement contact scan only in ordinary combat.
use serde_json::json;
use std::{rc::Rc, sync::Once};
use stronghold_rs::sim::{defs::SimData, Battle};

fn field(kind: &str, lead: Option<u32>) -> Battle {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        std::env::set_var("SH_CALIBRATION", "full");
        std::env::set_var("SH_REAL_FIXES", "all");
    });
    thread_local! {
        static DATA: Rc<SimData> = Rc::new(SimData::load(concat!(
            env!("CARGO_MANIFEST_DIR"), "/../data/simdata_v3_1_1_diy_p1.json"
        )));
    }
    let row = if matches!(kind, "boss" | "hidden") { 2 } else { 9 };
    let mut spec = json!({
        "kind":kind,"modeId":"mode_multi_abyss","stageId":"act3autochess_m02","round":7,"timeLimit":60,
        "players":[{"playerId":"p","coords":"field","units":[
            {"uid":1,"abs":true,"row":row,"col":3,"chessId":"chess_char_1_01_a","skillIndex":1}
        ]}],
        "spawns":[{"enemyKey":"enemy_1007_slime","time":0,"count":2,
            "route":{"motion":"WALK","start":[row,3],"end":[row,0]}}]
    });
    if let Some(seconds) = lead {
        spec["flags"] = json!({"queuedLead":seconds});
    }
    Battle::new(DATA.with(Rc::clone), &spec, 1, "test")
}

fn assert_ground_contact(kind: &str) {
    let mut b = field(kind, None);
    b.step();
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
    assert_eq!(b.enemies.len(), 2, "{kind} does not use the normal spawn queue");
    let u = b.players[0].units[0];
    let e = b.enemies[0];
    assert!(b.units[u].deployed && b.units[u].ground, "{kind} requires a deployed blocker");
    assert_eq!(b.units[e].blocked_by, Some(u), "{kind}");
    assert!(b.units[u].blocking.contains(&e));
}

#[test]
fn unite_keeps_ground_blocking() { assert_ground_contact("unite"); }
#[test]
fn boss_keeps_ground_blocking() { assert_ground_contact("boss"); }
#[test]
fn hidden_keeps_ground_blocking() { assert_ground_contact("hidden"); }

#[test]
fn ordinary_opening_delays_then_serializes_the_wave() {
    let mut b = field("normal", None);
    for _ in 0..120 {
        b.step();
        assert!(b.enemies.is_empty());
    }
    assert_eq!(b.time, 4.);
    assert_eq!(b.time_limit, 64.);
    b.step();
    assert_eq!(b.enemies.len(), 1);
    let u = b.players[0].units[0];
    assert_eq!(b.units[b.enemies[0]].blocked_by, Some(u));
    b.step();
    assert_eq!(b.enemies.len(), 2);
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
}

#[test]
fn zero_lead_still_preserves_the_first_attack_delay() {
    let mut b = field("normal", Some(0));
    b.step();
    assert_eq!(b.enemies.len(), 1);
    let u = b.players[0].units[0];
    assert_eq!(b.units[u].attack_ready_at, 1.);
    for _ in 1..30 {
        b.step();
        assert_eq!(b.units[u].atk_cd, 0.);
    }
    b.step();
    assert!(b.units[u].atk_cd > 0.);
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
}
