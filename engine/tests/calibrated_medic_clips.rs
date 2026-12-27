//! Ordinary direct heals, using the client's attack clips and the stock simdata.
//! Separate binary so full mode cannot leak into the upstream tests.
use serde_json::json;
use std::{cell::RefCell, rc::Rc, sync::Once};
use stronghold_rs::sim::{
    ai::update_ally,
    defs::SimData,
    hooks::{Ctx, Owner},
    Battle, UId,
};

type Locks = Rc<RefCell<Vec<(u64, u64, UId)>>>;

fn setup() -> (Battle, UId, UId, Locks) {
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
        static DATA: Rc<SimData> = Rc::new(SimData::load(concat!(
            env!("CARGO_MANIFEST_DIR"), "/../data/simdata_v3_1_1_diy_p1.json"
        )));
    }
    let spec = json!({
        "flags":{"queuedLead":0},
        "kind":"normal","stageId":"act3autochess_m02","round":1,"timeLimit":90,
        "players":[{"playerId":"probe","coords":"field","units":[
            {"uid":1,"col":3,"row":9,"chessId":"chess_char_4_26_a","dir":"RIGHT","skillIndex":0,"potential":1},
            {"uid":2,"col":4,"row":9,"chessId":"chess_char_4_26_a","skillIndex":0,"potential":1}
        ]}],
        "spawns":[]
    });
    let mut b = Battle::new(DATA.with(Rc::clone), &spec, 1, "probe");
    b.start();
    let u = b.players[0].units[0];
    let t = b.players[0].units[1];
    assert!(b.units[u].deployed && b.units[t].deployed);
    assert_eq!(b.units[u].skill.as_ref().unwrap().id, "skchr_bldsk_1");
    // The action starts after deployment in these isolated windup tests.
    b.units[u].attack_ready_at = 0.;
    b.units[u].atk_cd = 0.;
    b.units[u].hp = b.units[u].s().max_hp;
    b.units[t].hp = b.units[t].s().max_hp * 0.45;
    b.refresh_range(u);
    let keys = b.units[u].range_keys.clone();
    let injured = b.injured_allies_in_keys(&keys, u, false);
    assert_eq!(
        injured,
        vec![t],
        "range {keys:?} patient {},{} source {},{}",
        b.units[t].tile_r,
        b.units[t].tile_c,
        b.units[u].tile_r,
        b.units[u].tile_c
    );
    assert!(b.units[u].can_act());
    let locks = Locks::default();
    let out = locks.clone();
    b.on(
        "windupStart",
        Rc::new(move |b: &mut Battle, c: &mut Ctx| {
            if c.attacker == Some(u) {
                let delay = c.extra.get("ticks").unwrap().as_u64().unwrap();
                out.borrow_mut()
                    .push((b.tick_count, b.tick_count + delay, c.targets[0]));
            }
        }),
        0.,
        Owner::Unit(u),
        false,
    );
    (b, u, t, locks)
}

fn advance(b: &mut Battle, u: UId, frame: u64) {
    b.tick_count = frame;
    b.time = b.dt * frame as f64;
    update_ally(b, u, b.dt);
}

#[test]
fn bandage_commits_when_injured_and_applies_once_even_if_another_medic_heals() {
    let (mut b, u, t, locks) = setup();
    b.skill_add_charge(u, 2.);
    let hp = b.units[t].s().max_hp;
    let initial = b.units[u].skill.as_ref().unwrap().charges;
    // Normal frames emit the readiness tick before acquiring a patient.
    b.emit("tick", &mut Ctx::default());
    advance(&mut b, u, 1);
    let (_, due, target) = locks.borrow()[0];
    assert_eq!(target, t);
    assert!(due > 2);
    assert_eq!(b.units[u].skill.as_ref().unwrap().charges, initial - 1.);
    b.units[t].hp = hp * 0.6;
    for frame in 2..due {
        advance(&mut b, u, frame);
    }
    assert_eq!(b.units[t].hp, hp * 0.6);
    advance(&mut b, u, due);
    assert!(b.units[t].hp > hp * 0.6 + b.units[u].s().atk);
    assert_eq!(b.units[u].skill.as_ref().unwrap().activations, 1);
    assert_eq!(locks.borrow().len(), 1);
}

#[test]
fn half_hp_is_not_below_threshold() {
    let (mut b, u, t, locks) = setup();
    b.skill_add_charge(u, 2.);
    let hp = b.units[t].s().max_hp;
    b.units[t].hp = hp * 0.5;
    b.emit("tick", &mut Ctx::default());
    advance(&mut b, u, 1);
    let (_, due, _) = locks.borrow()[0];
    for frame in 2..=due {
        b.emit("tick", &mut Ctx::default());
        advance(&mut b, u, frame);
    }
    assert_eq!(b.units[u].skill.as_ref().unwrap().activations, 0);
    assert!(b.units[t].hp > hp * 0.5);
}

#[test]
fn auto_charge_during_a_clip_is_spent_once_and_only_heals_at_release() {
    let (mut b, u, t, locks) = setup();
    b.skill_add_charge(u, 2.);
    let hp = b.units[t].s().max_hp;
    b.units[t].hp = hp * 0.6;
    b.emit("tick", &mut Ctx::default());
    advance(&mut b, u, 1);
    let (_, due, _) = locks.borrow()[0];
    assert_eq!(b.units[u].skill.as_ref().unwrap().activations, 0);
    b.units[t].hp = hp * 0.25;
    for frame in 2..due {
        b.emit("tick", &mut Ctx::default());
        advance(&mut b, u, frame);
    }
    assert_eq!(b.units[u].skill.as_ref().unwrap().activations, 1);
    assert_eq!(b.units[t].hp, hp * 0.25);
    advance(&mut b, u, due);
    assert!(b.units[t].hp > hp * 0.25 + b.units[u].s().atk);
    assert_eq!(b.units[u].skill.as_ref().unwrap().activations, 1);
}

#[test]
fn retiring_the_only_patient_restarts_a_full_clip_at_the_next_scan() {
    let (mut b, u, t, locks) = setup();
    advance(&mut b, u, 1);
    let (_, due, _) = locks.borrow()[0];
    b.retreat(t, "killed", false, false);
    b.units[u].hp *= 0.6;
    let hp = b.units[u].hp;
    advance(&mut b, u, 2);
    let (start, second, patient) = locks.borrow()[1];
    assert_eq!((start, patient), (2, u));
    assert_eq!(second - start, due - 1);
    for frame in 3..second {
        advance(&mut b, u, frame);
    }
    assert_eq!(b.units[u].hp, hp);
    advance(&mut b, u, second);
    assert!(b.units[u].hp > hp);
    assert_eq!(locks.borrow().len(), 2);
}

#[test]
fn the_marker_does_not_restart_the_cooldown() {
    let (mut b, u, t, locks) = setup();
    let interval = b.units[u].s().interval;
    let period = (30. * interval - 1e-9).ceil() as u64;
    for frame in 1..=1 + period {
        b.units[t].hp = b.units[t].s().max_hp * 0.6;
        advance(&mut b, u, frame);
    }
    let hits = locks.borrow();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[1].0 - hits[0].0, period);
    assert_eq!(hits[1].1 - hits[0].1, period);
}
