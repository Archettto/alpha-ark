//! 华法琳's trait on the operator in front (`wflsame`, the real client, 2026-12-24; the web remake stacks both): two of one form hand over one copy,
//! a normal and an elite one two; 阿米娅's grants stack per granter. A trigger belongs to a granter. Its budget belongs to the receiving unit, garrison and bond.
use serde_json::{json, Value};
use std::{path::Path, rc::Rc, sync::Once};
use stronghold_rs::sim::{content::garrisons, defs::SimData, Battle};

fn op(id: &str, uid: i64, row: i32, col: i32, dir: &str) -> Value {
    // the trained loadouts: 华法琳 skill 0, the others 1; elites carry their module
    let (skill, equip) = match id {
        "4_26_a" => (0, None),
        "4_26_b" => (0, Some("uniequip_002_bldsk")),
        "5_26_b" => (1, Some("uniequip_002_amiya3")),
        "5_20_b" => (1, Some("uniequip_002_monstr")),
        _ => (1, None),
    };
    let mut x = json!({"kind":"chess","chessId":format!("chess_char_{id}"),"uid":uid,
        "row":row,"col":col,"abs":true,"dir":dir,"skillIndex":skill,"items":[]});
    if let Some(e) = equip { x["moduleId"] = e.into(); }
    x
}
/// the copies of garrison `gid`_* on the operator at (9,4): (id, cap), with `granters` left, right and above, all facing it
fn copies(granters: &[&str], gid: &str) -> Vec<(String, f64)> {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        if std::env::var_os("SH_REAL_FIXES").is_none() { std::env::set_var("SH_REAL_FIXES", "all"); }
        std::env::set_var("SH_DEV_FIXES", "all");
    });
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("../data/simdata_v3_1_1_diy_p1.json");
    let d = Rc::new(SimData::load(file.to_str().unwrap()));
    let mut units = vec![op("1_04_a", 1, 9, 4, "RIGHT")];
    for (i, (id, (r, c, dir))) in granters.iter().zip([(9, 3, "RIGHT"), (9, 5, "LEFT"), (10, 4, "DOWN")]).enumerate() {
        units.push(op(id, 2 + i as i64, r, c, dir));
    }
    let mut b = Battle::new(d, &json!({"kind":"normal","flags":{"queuedLead":0},"stageId":"act3autochess_m02","round":7,
        "players":[{"playerId":"p","side":"L","seat":0,"units":units,"bonds":{},"coords":"field"}],
        "spawns":[{"time":120,"enemyKey":"enemy_1000_gopro_2","route":{"motion":"WALK","start":[9,0],"end":[9,9]}}]}), 1, "test");
    b.start();
    assert_eq!(b.error_count, 0);
    let x = b.ally_units.iter().copied().find(|&u| b.units[u].uid == Some(1)).unwrap();
    let v: Vec<_> = garrisons::view(&b).into_iter().filter(|g| g.unit == x && g.gid.starts_with(gid)).collect();
    let mut keys: Vec<_> = v.iter().map(|g| g.cap_key.clone()).collect();
    keys.sort(); keys.dedup();
    let mut grants: Vec<_> = v.iter().map(|g| (g.gid.clone(), g.granter)).collect();
    grants.sort();
    grants.dedup();
    assert_eq!(grants.len(), v.len(), "each trigger retains its source");
    let ids: std::collections::BTreeSet<_> = v.iter().map(|g| &g.gid).collect();
    assert_eq!(keys.len(), ids.len(), "same receiver and garrison share the budget");
    if v.len() == 2 && ids.len() == 1 {
        // Isolate budget usage from source-specific layer multipliers.
        let mut b = Battle::new(b.data.clone(), &json!({"kind":"normal","stageId":"act3autochess_m02",
            "players":[{"playerId":"p","coords":"field","units":[]}]}), 1, "test");
        let apply = |b: &mut Battle, i: usize, bond: &str| {
            stronghold_rs::sim::content::bonds::gain_layers(
                b, "p", &[bond.into()], 2., false, None, "garrison", 3., Some(&v[i].cap_key)
            )
        };
        assert_eq!(apply(&mut b, 0, "lethaniaShip"), 2.);
        assert_eq!(apply(&mut b, 1, "lethaniaShip"), 1.);
        assert_eq!(apply(&mut b, 1, "kjeragShip"), 2.);
    }
    let mut out: Vec<_> = v.into_iter().map(|g| (g.gid, g.cap)).collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}
fn w(form: &str) -> (String, f64) { (format!("garrison_143_{form}"), if form == "a" { 7.0 } else { 14.0 }) }

#[test]
fn mon3tr_raises_the_granted_cap_once_after_adding_rates() {
    // Warfarin grants 7. Mon3tr supplies 30% / 60% in the surrounding tiles.
    let cap = |lineup: &[&str]| copies(lineup, "garrison_143")[0].1;
    assert_eq!(cap(&["4_26_a", "5_20_a"]), 10.);
    assert_eq!(cap(&["5_20_b", "4_26_a", "5_20_a"]), 14.);
    assert_eq!(cap(&["5_20_a", "4_26_a", "5_20_b"]), 14.);
}

#[test]
fn skipped_battle_estimates_apply_the_same_cap_to_a_grant() {
    use stronghold_rs::data::{Data, version_dir};
    use stronghold_rs::econ::gains::{battle_gains, Gains, OpSnap, Traits};
    let d = Data::load(&version_dir(), "mode_multi_abyss");
    let mut gn = Gains::load(&d);
    gn.rates.clear();
    gn.user.clear();
    let ops: Vec<_> = ["1_04_a", "4_26_a", "5_20_a", "5_20_b"].iter().enumerate().map(|(i, s)| {
        let id = d.cid(&format!("chess_char_{s}")).unwrap();
        OpSnap { uid: i as u32, id, key: (9, i as i32), elite: s.ends_with("_b"), bonds: vec!["test".into()] }
    }).collect();
    // Keep only the three links, and let the receiver cast often enough to hit the cap.
    gn.traits[ops[0].id as usize] = Traits::default();
    gn.skill.insert(d.ch(ops[0].id).id.clone(), 20.);
    for op in &ops[1..] { gn.traits[op.id as usize].gain.clear(); }
    let links = [(1, vec![0]), (2, vec![0]), (3, vec![0])];
    for (n, cap) in [(1, 7.), (2, 10.), (3, 14.)] {
        let result = battle_gains(&gn, &d, 7, &ops, &["test".into()], &links[..n], false, 0.);
        assert_eq!(result, vec![("test".to_string(), cap)]);
    }
}

#[test]
fn two_warfarins_of_one_form_hand_over_one_copy() {
    assert_eq!(copies(&[], "garrison_143"), vec![]);
    assert_eq!(copies(&["4_26_a"], "garrison_143"), vec![w("a")]);
    assert_eq!(copies(&["4_26_a", "4_26_a"], "garrison_143"), vec![w("a")]);
    assert_eq!(copies(&["4_26_b", "4_26_b"], "garrison_143"), vec![w("b")]);
}

#[test]
fn a_normal_and_an_elite_warfarin_hand_over_two() {
    assert_eq!(copies(&["4_26_a", "4_26_b"], "garrison_143"), vec![w("a"), w("b")]);
    assert_eq!(copies(&["4_26_a", "4_26_b", "4_26_a"], "garrison_143"), vec![w("a"), w("b")]);
}

#[test]
fn amiyas_stack_per_granter() {
    assert_eq!(copies(&["5_26_a"], "garrison_235").len(), 1);
    assert_eq!(copies(&["5_26_a", "5_26_a"], "garrison_235").len(), 2);
    assert_eq!(copies(&["5_26_b", "5_26_b"], "garrison_235").len(), 2);
}
