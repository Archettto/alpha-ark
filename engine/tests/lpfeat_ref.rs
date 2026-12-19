// The layer-potential pair tables (crate::lpfeat) against stronghold-rl train/gen/lpfeat.py: tests/data/lpfeat_ref.json, written
// by `lp_test.py fixture` from 320 sh_env states with a position-dependent trait holder (277 with two or more): the frozen table
// cut to what they read, and per state the fielded units, the active bonds, round, kind, the holder kinds and the non-zero pair
// values V (f64, which lpfeat.py computes like layerpot.potential). Rust must give the same V exactly (and so the same lpv).
use serde_json::Value;
use stronghold_rs::lpfeat::{pair_table, scaled, LpTab, LpUnit};

#[test]
fn pair_tables_match_python() {
    let r: Value = serde_json::from_str(&std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/lpfeat_ref.json")).unwrap()).unwrap();
    let tab = LpTab::from_json(&r["tab"]).unwrap();
    let strs = |v: &Value| -> Vec<String> { v.as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect() };
    let (mut n, mut two, mut nz) = (0, 0, 0);
    for c in r["cases"].as_array().unwrap() {
        let units: Vec<LpUnit> = c["units"].as_array().unwrap().iter().map(|u| LpUnit {
            form: u[0].as_str().unwrap().to_string(), t: u[1].as_f64(), items: strs(&u[2]), rec_bonds: if u[3].is_null() { None } else { Some(strs(&u[3])) } }).collect();
        let p = units.len();
        let (v, hk) = pair_table(&tab, &units, Some(&c["bonds"]), c["round"].as_i64().unwrap(), c["kind"].as_str().unwrap());
        let want_hk: Vec<u8> = c["hk"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u8).collect();
        assert_eq!(hk, want_hk, "case {}", n);
        let mut want = vec![0f64; p * p];
        for e in c["V"].as_array().unwrap() { want[e[0].as_u64().unwrap() as usize] = e[1].as_f64().unwrap(); nz += 1; }
        for i in 0..p * p { assert!(v[i] == want[i], "case {} entry ({}, {}): rust {} python {}", n, i / p, i % p, v[i], want[i]); }
        let (a, b) = (scaled(&v, &hk), scaled(&want, &want_hk));
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "case {}: lpv", n);
        n += 1;
        if hk.iter().filter(|&&k| k > 0).count() >= 2 { two += 1; }
    }
    assert!(n >= 300 && two >= 100 && nz >= 1000, "{} cases, {} with two holders, {} non-zero values", n, two, nz);
}

#[test]
fn front_grant_by_hand() {
    // 华法琳 (garrison_122_a: the operator in front gets garrison_143_a, +1 to its active bonds per skill cast, at most 7 per
    // bond and battle) facing a unit with one active bond and 10 casts in the fight: V = min(7, 1 × 10) = 7
    let tab = LpTab::from_json(&serde_json::json!({
        "T": {"normal:5": 30.0, "default": 60.0},
        "casts": {"w": {"normal:5": [10.0, 10.0], "default": [20.0, 20.0]}, "h": {"normal:5": [0.0, 0.0], "default": [0.0, 0.0]}},
        "rates": {"normal": {}, "final": {}, "hidden": {}},
        "gar": {
            "g122": {"ib": true, "ab": false, "ex": null, "gr": "g143", "chk": null, "all": false, "rowr": false, "sf": false, "ev": "ADD_BOND", "n": 0.0, "cap": null, "bt": "bond_by_id", "bids": [], "brid": null, "tmp": false, "lvl": false, "sm": null},
            "g143": {"ib": true, "ab": true, "ex": null, "gr": null, "chk": null, "all": false, "rowr": false, "sf": false, "ev": "gar_event_useskill", "n": 1.0, "cap": 7.0, "bt": "bond_self", "bids": [], "brid": null, "tmp": false, "lvl": false, "sm": null}},
        "pieces": {"h": {"g": ["g122"], "gold": false, "tier": 4.0, "bonds": ["x"], "hk": 1}, "w": {"g": [], "gold": false, "tier": 5.0, "bonds": ["y"], "hk": 0}},
        "items": {}, "grids": {"b-4": [[0, -1]]}, "core": [], "sunt": {"ratio": 1.0}})).unwrap();
    let u = |f: &str| LpUnit { form: f.into(), t: None, items: vec![], rec_bonds: None };
    let bonds = serde_json::json!({"y": [2, 1, 0], "x": [1, 0, 0]});
    let (v, hk) = pair_table(&tab, &[u("h"), u("w")], Some(&bonds), 5, "normal");
    assert_eq!(hk, vec![1, 0]);
    assert_eq!(v, vec![0.0, 7.0, 0.0, 0.0]);
    // the table's T key falls back to 'default' (20 casts: still capped at 7); a round without a key, an inactive bond: 0
    let (v, _) = pair_table(&tab, &[u("h"), u("w")], Some(&bonds), 9, "normal");
    assert_eq!(v[1], 7.0);
    let (v, _) = pair_table(&tab, &[u("h"), u("w")], Some(&serde_json::json!({"y": [1, 0, 0]})), 5, "normal");
    assert_eq!(v[1], 0.0);
    assert_eq!(scaled(&[0.0, 80.0, 0.0, 0.0], &[1, 0]), vec![0.0, 4.0, 0.0, 0.0]);
}
