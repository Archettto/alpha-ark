//! Normal co-op fields share only squad passives, sampled before combat.
//! Separate test process because the calibration preset is process-wide.
use serde_json::{json, Value};
use std::{rc::Rc, sync::Once};
use stronghold_rs::sim::{defs::SimData, Battle};

fn data() -> SimData {
    static INIT: Once = Once::new();
    INIT.call_once(|| std::env::set_var("SH_CALIBRATION", "full"));
    SimData::load(concat!(env!("CARGO_MANIFEST_DIR"), "/../data/simdata_v3_1_1_diy_p1.json"))
}

const WARFARIN: &str = "chess_char_4_26_a";
const CLOSURE: &str = "chess_char_5_21_a";
const HUNTER: &str = "chess_char_1_03_a";
const CASTER: &str = "chess_char_2_22_a";

fn field(target: &str, peers: Value) -> Value {
    json!({
        "kind":"normal", "modeId":"mode_multi_abyss", "flags":{"queuedLead":0},
        "stageId":"act3autochess_m02", "round":1, "timeLimit":60, "spawns":[],
        "players":[{"playerId":"home","coords":"field",
            "units":[{"uid":1,"row":9,"col":3,"dir":"RIGHT","chessId":target}],
            "contentInfo":{"teamPieces":peers}}]
    })
}

fn run(data: &Rc<SimData>, spec: &Value) -> Battle {
    let mut b = Battle::new(data.clone(), spec, 1, "test");
    b.start();
    assert!(b.errors.is_empty(), "{:?}", b.errors);
    b
}

#[test]
fn closure_applies_once_to_rhodes_and_never_spawns_a_remote_unit() {
    let d = Rc::new(data());
    let mut spec = field(WARFARIN, json!([]));
    let mut solo = run(&d, &spec);
    let atk = solo.units[0].s().atk;
    let shared = json!([{"chessId":CLOSURE,"ownerPlayerId":"one","uid":1},
                        {"id":CLOSURE,"ownerPlayerId":"two"}]);
    spec["players"][0]["contentInfo"]["teamPieces"] = shared;
    let mut b = run(&d, &spec);
    assert_eq!(b.players[0].units.len(), 1);
    assert_eq!(b.players[0].dp_floor, -4.);
    assert!((b.units[0].s().atk - 1.04 * atk).abs() < 1e-6);
    spec["players"][0]["contentInfo"]["handPieces"] = json!([{"id":CLOSURE}]);
    let mut both = run(&d, &spec);
    assert_eq!(both.units[0].s().atk, b.units[0].s().atk);
    assert_eq!(both.players[0].dp_floor, -4.);
    let other = run(&d, &field(CASTER, json!([{"id":CLOSURE}])));
    assert!(!other.units[0].has_buff("talent:closur:rhodes"));
}

#[test]
fn second_players_board_and_hand_are_sources_but_solo_ignores_remote_pieces() {
    let d = Rc::new(data());
    let mut spec = field(WARFARIN, json!([{"id":CLOSURE}]));
    spec["modeId"] = json!("mode_single_abyss");
    let b = run(&d, &spec);
    assert_eq!(b.players[0].dp_floor, 0.);
    assert!(!b.units[0].has_buff("talent:closur:rhodes"));
    let mut spec = field(WARFARIN, json!([]));
    spec["players"].as_array_mut().unwrap().push(json!({
        "playerId":"other", "coords":"field",
        "units":[{"uid":2,"row":9,"col":6,"dir":"RIGHT","chessId":CLOSURE}]
    }));
    let b = run(&d, &spec);
    assert!(b.units[0].has_buff("talent:closur:rhodes"));
    spec["players"][1]["units"] = json!([]);
    spec["players"][1]["contentInfo"] = json!({"handPieces":[{"id":CLOSURE}]});
    let b = run(&d, &spec);
    assert!(b.units[0].has_buff("talent:closur:rhodes"));
    assert_eq!(b.players[0].dp_floor, -4.);
}

#[test]
fn hunters_take_each_effect_once_and_stand_ins_do_not_lend_original_talents() {
    let d = Rc::new(data());
    let spec = field(HUNTER, json!([
        {"id":"chess_char_2_23_a"}, {"id":"chess_char_3_11_a"},
        {"id":"chess_char_4_10_a"}, {"id":"chess_char_2_23_a"}
    ]));
    let mut b = run(&d, &spec);
    let mut base = run(&d, &field(HUNTER, json!([])));
    assert_eq!(b.units[0].s().aspd - base.units[0].s().aspd, 8.);
    assert!(b.units[0].has_buff("talent:skadi_predator"));
    assert!(b.units[0].has_buff("ghost2:abyss"));
    let swapped = run(&d, &field(HUNTER, json!([
        {"id":"chess_char_3_11_a","standIn":true}, {"id":"unknown"}
    ])));
    assert!(!swapped.units[0].has_buff("talent:skadi_predator"));
}

#[test]
fn deployment_grants_respect_faction_and_carried_sp() {
    let d = Rc::new(data());
    let peers = json!([{"id":"chess_char_6_19_a"},{"id":"chess_char_6_06_a"}]);
    let base = run(&d, &field(CASTER, json!([])));
    let mut spec = field(CASTER, peers.clone());
    spec["players"][0]["units"].as_array_mut().unwrap().push(json!({
        "uid":2,"row":9,"col":4,"dir":"RIGHT","chessId":CASTER
    }));
    let b = run(&d, &spec);
    assert_eq!(b.units[0].base.cost, base.units[0].base.cost - 4.);
    assert_eq!(b.units[1].base.cost, base.units[0].base.cost - 2.);
    let mut spec = field("chess_char_1_18_a", peers);
    let with = run(&d, &spec);
    let sp = |b: &Battle| b.units[0].skill.as_ref().unwrap().sp;
    let base = run(&d, &field("chess_char_1_18_a", json!([])));
    assert_eq!(sp(&with) - sp(&base), 6.);
    spec["players"][0]["units"][0]["carryState"] = json!({"sp":3});
    let b = run(&d, &spec);
    assert_eq!(sp(&b), 3.);
}

#[test]
fn eyja_requires_the_carry_variant_of_her_talent() {
    let mut d = data();
    let spec = field(CASTER, json!([{"id":"chess_char_4_02_a"}]));
    // The stock export only has the on-field version. Provide a separate
    // carry variant without changing the exported loadout.
    let mut carry = (*d.chess["chess_char_4_02_a|default"]).clone();
    carry.talents.iter_mut().find(|t| t.name=="炎息").unwrap().description="携带时".into();
    d.chess.insert("carry|default".into(), Rc::new(carry));
    let d = Rc::new(d);
    assert!(!run(&d, &spec).units[0].has_buff("talent:amgoat:casters"));
    let b = run(&d, &field(CASTER, json!([{"id":"carry"}])));
    assert!(b.units[0].has_buff("talent:amgoat:casters"));
}

#[test]
fn four_sui_must_be_distinct_and_owned_by_one_provider() {
    let mut d = data();
    // The standard pool contains three different Sui. Supply a fourth
    // identity in this fixture so the positive condition is reachable.
    let mut nian = (*d.chess["chess_char_6_17_a|default"]).clone();
    nian.char_id = Some("char_2014_nian".into());
    d.chess.insert("fourth|default".into(), Rc::new(nian));
    let d = Rc::new(d);
    let mut spec = field(WARFARIN, json!([
        {"ownerPlayerId":"a","id":"chess_char_5_05_a"},
        {"ownerPlayerId":"a","id":"chess_char_4_07_a"},
        {"ownerPlayerId":"a","id":"chess_char_6_17_a"},
        {"ownerPlayerId":"a","id":"chess_char_6_17_a"},
        {"ownerPlayerId":"b","id":"fourth"}
    ]));
    let a = run(&d, &spec);
    assert!(!a.units[0].has_buff("talent:shu:sui"));
    spec["players"][0]["contentInfo"]["teamPieces"][4]["ownerPlayerId"] = json!("a");
    let b = run(&d, &spec);
    assert!(b.units[0].has_buff("talent:shu:sui"));
    assert!(b.units[0].has_buff("talent:shu:suiSp"));
    assert!(!b.players[0].four_sui);
}
