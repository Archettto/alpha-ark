//! Isolate the normal S3-equipped chain medic's attack from map damage,
//! regeneration and unrelated first-frame recovery.
use serde_json::json;
use std::{cell::RefCell, rc::Rc, sync::Once};
use stronghold_rs::sim::{
    ai::{effective_profile, perform_attack, update_ally},
    defs::{OpDef, SimData},
    hooks::{Ctx, Owner},
    Battle, UId,
};

type Hits = Rc<RefCell<Vec<(u64, UId, f64)>>>;

fn setup() -> (Battle, UId, UId, UId, Hits) {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        std::env::set_var("SH_CALIBRATION", "full");
        // These tests measure clip timing, including in historical audit builds.
        #[cfg(feature = "audit-switches")]
        {
            let fixes = std::env::var("SH_REAL_FIXES").unwrap_or_default();
            std::env::set_var("SH_REAL_FIXES", format!("{fixes},strikeclip"));
        }
    });
    thread_local! {
        static DATA: Rc<SimData> = {
            // Stock data selects S2. Keep its caster and raw kit records, but
            // select S3 for this pre-activation test. Never mutate shared data.
            let mut d = SimData::load(concat!(
                env!("CARGO_MANIFEST_DIR"), "/../data/simdata_v3_1_1_diy_p1.json"
            ));
            let mut op = (*d.chess["chess_char_5_20_a|1|"].v).clone();
            op["skill"]["id"] = json!("skchr_monstr_3");
            op["skill"]["index"] = json!(2);
            op["skill"]["spCost"] = json!(40);
            op["skill"]["initSp"] = json!(0);
            d.chess.insert("chess_char_5_20_a|2|".into(), Rc::new(OpDef::from(&op)));
            Rc::new(d)
        };
    }
    let spec = json!({
        "flags":{"queuedLead":0},
        "kind":"normal","stageId":"act3autochess_m02","round":1,"timeLimit":90,
        "players":[{"playerId":"probe","coords":"field","units":[
            {"uid":1,"col":3,"row":9,"chessId":"chess_char_5_20_a","dir":"RIGHT","skillIndex":2},
            {"uid":2,"col":4,"row":9,"chessId":"chess_char_4_26_a","skillIndex":0},
            {"uid":3,"col":4,"row":10,"chessId":"chess_char_4_26_a","skillIndex":0}
        ]}],
        "spawns":[]
    });
    let mut b = Battle::new(DATA.with(Rc::clone), &spec, 1, "probe");
    b.start();
    let ids = &b.players[0].units;
    let (u, t, next) = (ids[0], ids[1], ids[2]);
    assert_eq!(b.units[u].skill.as_ref().unwrap().id, "skchr_monstr_3");
    for &i in &[u, t, next] {
        assert!(b.units[i].deployed);
        b.units[i].hp = b.units[i].s().max_hp;
    }
    // The action starts after deployment in these isolated windup tests.
    b.units[u].attack_ready_at = 0.;
    b.units[u].atk_cd = 0.;
    b.refresh_range(u);
    let hits = Hits::default();
    let log = hits.clone();
    b.on("heal", Rc::new(move |b: &mut Battle, c: &mut Ctx| {
        if c.source == Some(u) {
            log.borrow_mut().push((b.tick_count, c.target.unwrap(), c.amount));
        }
    }), 0., Owner::None, false);
    (b, u, t, next, hits)
}

fn step(b: &mut Battle, frame: u64) {
    b.tick_count = frame;
    b.time = frame as f64 * b.dt;
}

fn release(b: &mut Battle, u: UId, t: UId) {
    let profile = effective_profile(b, u);
    perform_attack(b, u, &profile, vec![t], false);
}

#[test]
fn filling_the_primary_during_windup_preserves_recovery_and_the_entire_chain() {
    let (mut b, u, t, next, hits) = setup();
    let dt = b.dt;
    let max = b.units[t].hp;
    let init = b.skill_sp_total(u);
    let speed = b.units[u].s().aspd;
    b.units[t].hp *= 0.4;
    step(&mut b, 1);
    update_ally(&mut b, u, dt);
    assert!(b.projectiles.is_empty());
    b.heal(next, t, max, Default::default());
    assert_eq!(b.units[t].hp, max);
    let mut launched = 0;
    for j in 2..32 {
        step(&mut b, j);
        update_ally(&mut b, u, dt);
        if !b.projectiles.is_empty() {
            launched = j;
            break;
        }
    }
    assert!(launched > 1);
    assert_eq!(b.projectiles.len(), 1);
    assert_eq!(b.projectiles[0].target, Some(t));
    assert_eq!(b.skill_sp_total(u), init + 1.);
    // The secondary is injured only after release. Select it at impact.
    b.units[next].hp *= 0.5;
    let old = b.units[next].hp;
    for j in launched..launched + 4 {
        step(&mut b, j);
        b.projectiles_update(dt);
        assert!(hits.borrow().is_empty());
        assert_eq!(b.units[u].s().aspd, speed);
    }
    step(&mut b, launched + 4);
    b.projectiles_update(dt);
    let chain = hits.borrow();
    assert_eq!(chain.len(), 3);
    assert_eq!((chain[0].1, chain[1].1, chain[2].1), (t, next, u));
    assert!((chain[1].2 - 0.75 * chain[0].2).abs() < 1e-6);
    assert_eq!(b.units[t].hp, max);
    assert!(b.units[next].hp > old);
    assert!(b.units[u].s().aspd > speed);
    assert_eq!(b.skill_sp_total(u), init + 1.);
}

#[test]
fn full_allies_remain_eligible_for_bounces() {
    let (mut b, u, t, _, hits) = setup();
    b.units[t].hp *= 0.8;
    release(&mut b, u, t);
    for j in 1..=5 {
        step(&mut b, j);
        b.projectiles_update(b.dt);
    }
    let chain = hits.borrow();
    assert!(chain.len() >= 2);
    assert_eq!(chain[0].1, t);
    assert_ne!(chain[1].1, t);
    assert!(chain.iter().all(|h| h.0 == chain[0].0));
}

#[test]
fn replaced_target_cannot_inherit_a_shot_and_sp_is_not_granted_twice() {
    let (mut b, u, t, _, hits) = setup();
    let init = b.skill_sp_total(u);
    b.units[t].hp *= 0.5;
    release(&mut b, u, t);
    assert_eq!(b.projectiles.len(), 1);
    b.units[t].deploy_seq += 1;
    step(&mut b, 1);
    b.projectiles_update(b.dt);
    assert!(b.projectiles.is_empty() && hits.borrow().is_empty());
    assert_eq!(b.skill_sp_total(u), init + 1.);
}

#[test]
fn self_heal_has_no_flight() {
    let (mut b, u, _, _, hits) = setup();
    b.units[u].hp *= 0.5;
    let old = b.units[u].hp;
    release(&mut b, u, u);
    assert!(b.projectiles.is_empty());
    assert!(b.units[u].hp > old);
    assert_eq!(hits.borrow()[0].1, u);
}
