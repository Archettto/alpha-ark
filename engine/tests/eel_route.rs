//! First swing with 薇薇安娜 either blocking 鳍 or standing one tile behind its blocker.
mod support;
use serde_json::json;
use std::cell::RefCell;
use std::rc::Rc;
use stronghold_rs::realfix;
use stronghold_rs::sim::{attack::DmgOpts, defs::SimData, hooks::Owner, Battle, BuffSpec};

const HIDDEN: &str = "enemy_9037_aceel_2";
const NORMAL: &str = "enemy_9037_aceel";
const SHIELD: &str = "talent:vvana:shield";

#[derive(Clone, Copy, Debug, PartialEq)]
enum Defense {
    Sanhua,
    HitCount,
    Dodge,
}

fn check(data: &Rc<SimData>, key: &str, boosted: bool, jump: bool, defense: Defense) {
    let route = json!({"motion":"WALK", "start":[12, if boosted { 7 } else { 5 }], "end":[12, 2]});
    let spec = json!({"kind":"normal", "flags":{"queuedLead":0},
        "stageId":"act3autochess_m01", "routes":[route], "waveTemplate":{"routes":[route]},
        "players":[{"playerId":"ai_0", "coords":"field", "units":[
            {"uid":1, "row":12, "col":if jump {4} else {5}, "chessId":"chess_char_5_11_b", "dir":"RIGHT"},
            {"uid":2, "row":12, "col":if jump {5} else {4}, "chessId":"chess_char_1_01_a", "dir":"LEFT"}
        ]}],
        "spawns":[{"time":0, "enemyKey":key, "routeIndex":0, "count":1}]
    });
    let mut b = Battle::new(data.clone(), &spec, 4, "eel");
    b.start();
    support::spawn_at_zero(&mut b);
    let boss = *b.enemies.iter().find(|&&e| b.units[e].def_id == key).unwrap();
    let (v, other) = (b.ally_units[0], b.ally_units[1]);
    let (first, second) = if jump { (other, v) } else { (v, other) };
    // Let the real talent grant one layer, then prevent the two allies from refilling it.
    b.units[v].atk_cd = 99.0;
    b.units[other].atk_cd = 99.0;
    match defense {
        Defense::Sanhua => {
            for _ in 0..100 {
                if b.units[v].has_buff(SHIELD) {
                    break;
                }
                b.deal_damage(
                    Some(v),
                    boss,
                    DmgOpts {
                        amount: 1.0,
                        typ: "true".into(),
                        ..Default::default()
                    },
                );
            }
            assert!(b.units[v].has_buff(SHIELD));
        }
        Defense::HitCount => {
            let mut shield = BuffSpec::new("test:shield");
            shield.shield_hits = 1.0;
            b.add_buff(v, shield);
        }
        Defense::Dodge => {
            let mut dodge = BuffSpec::new("test:dodge");
            dodge.mods = Some(vec![("dodgeArts".into(), 1.0)]);
            b.add_buff(v, dodge);
        }
    }
    let hits = Rc::new(RefCell::new(Vec::new()));
    let log = hits.clone();
    b.on(
        "hit",
        Rc::new(move |_, c| {
            if c.source != Some(boss) {
                return;
            }
            let d = c.info.as_ref().unwrap().borrow();
            if d.typ == "arts" {
                log.borrow_mut().push((
                    c.target.unwrap(),
                    d.apply_way.clone(),
                    d.is_attack,
                    d.is_projectile,
                ));
            }
        }),
        1000.0,
        Owner::None,
        false,
    );
    let (hp, hp2) = (b.units[first].hp, b.units[second].hp);
    while b.time < 8.0 && !b.finished && hits.borrow().is_empty() {
        b.step();
    }
    assert_eq!(b.units[boss].blocked_by, Some(first));
    // The standard build always uses the real client's route. Only audits can select the inferred one.
    let ranged = key == HIDDEN && (!cfg!(feature = "audit-switches") || realfix::on(realfix::SHIELDCHAIN));
    let chain = key == HIDDEN && defense != Defense::Dodge && (ranged || defense != Defense::Sanhua || jump);
    let mut expected = vec![(
        first,
        if ranged { "RANGED" } else { "MELEE" }.to_string(),
        true,
        false,
    )];
    if chain {
        expected.push((
            second,
            if ranged { "RANGED" } else { "NONE" }.to_string(),
            false,
            false,
        ));
    }
    assert_eq!(*hits.borrow(), expected);
    let damage = if jump {
        810.0
    } else if defense != Defense::Sanhua || !ranged {
        0.0
    } else if boosted {
        1097.775
    } else {
        627.3
    };
    let damage2 = if !chain || (jump && !ranged) {
        0.0
    } else if jump {
        470.475
    } else {
        607.5
    };
    // Arts resistance multiplies by the truncated Q32.32 form of 0.01f.
    // Keep the original damage and shield expectations, including the zero cases.
    let percent = 100.0 * 42_949_672.0 / 4_294_967_296.0;
    let (damage, damage2) = (damage * percent, damage2 * percent);
    // Settlement is complete on the hit tick. A cancelled attack must not reappear on the next tick.
    for tick in 0..=1 {
        if tick == 1 {
            b.step();
        }
        assert!(
            (hp - b.units[first].hp - damage).abs() < 1e-5,
            "{key} {defense:?} boosted={boosted} jump={jump} expected={damage} actual={}", hp - b.units[first].hp
        );
        assert!((hp2 - b.units[second].hp - damage2).abs() < 1e-5, "expected={damage2} actual={}", hp2 - b.units[second].hp);
        assert_eq!(b.units[first].elem[1], if chain { 300.0 } else { 0.0 });
        assert_eq!(b.units[second].elem[1], if chain { 225.0 } else { 0.0 });
        assert_eq!(b.units[v].has_buff(SHIELD), ranged && defense == Defense::Sanhua);
        assert!(!b.units[v].has_buff("test:shield"));
        assert_eq!(b.error_count, 0, "{:?}", b.errors);
    }
}

#[test]
fn eel_attack_and_chain_respect_the_damage_route() {
    let data = Rc::new(SimData::load(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../data/simdata_v3_1_1_diy_p1.json"
    )));
    for key in [NORMAL, HIDDEN] {
        for boosted in [false, true] {
            check(&data, key, boosted, false, Defense::Sanhua);
        }
    }
    check(&data, HIDDEN, false, true, Defense::Sanhua);
    check(&data, HIDDEN, false, false, Defense::HitCount);
    check(&data, HIDDEN, false, false, Defense::Dodge);
}
