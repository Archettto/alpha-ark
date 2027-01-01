// The layer-potential pair tables (crate::lpfeat) against stronghold-rl train/gen/lpfeat.py: tests/data/lpfeat_ref.json, written
// by `lp_test.py fixture` from 320 sh_env states with a position-dependent trait holder (277 with two or more): the frozen table
// cut to what they read, and per state the fielded units, the active bonds, round, kind, the holder kinds and the non-zero pair
// values V (f64, which lpfeat.py computes like layerpot.potential). Rust must give the same V exactly (and so the same lpv). Layer caps rise as in the battle (realfix `capround`).
use serde_json::Value;
use stronghold_rs::lpfeat::{pair_table, scaled, LpTab, LpUnit};

/// The switch build reads its rules once, on first use.
fn rules() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| std::env::set_var("SH_REAL_FIXES", "all"));
}

#[test]
fn pair_tables_match_python() {
    rules();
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
    rules();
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

/// a hand-made table: 华法琳 normal / elite (garrison_122_a / _b → 143_a / _b, 7 / 14 layers per bond) and 阿米娅 (114 → 235: +1 per gain) facing a caster
fn grant_tab() -> serde_json::Value {
    let gar = |gr: Option<&str>, ab: bool, ev: &str, n: f64, cap: Option<f64>, ex: Option<f64>| serde_json::json!({"ib": true, "ab": ab, "ex": ex, "gr": gr, "chk": null, "all": false, "rowr": false, "sf": false,
        "ev": ev, "n": n, "cap": cap, "bt": if ab { "bond_self" } else { "bond_by_id" }, "bids": [], "brid": null, "tmp": false, "lvl": false, "sm": null});
    let pc = |g: &[&str], hk: u8, b: &str| serde_json::json!({"g": g, "gold": false, "tier": 4.0, "bonds": [b], "hk": hk});
    let casts = |n: f64| serde_json::json!({"default": [n, n]});
    serde_json::json!({
        "T": {"default": 60.0}, "casts": {"wa": casts(0.0), "wb": casts(0.0), "am": casts(0.0), "x": casts(20.0), "z": casts(20.0)}, "rates": {"normal": {}, "final": {}, "hidden": {}},
        "gar": {"garrison_122_a": gar(Some("garrison_143_a"), false, "ADD_BOND", 0.0, None, None), "garrison_143_a": gar(None, true, "gar_event_useskill", 1.0, Some(7.0), None),
                "garrison_122_b": gar(Some("garrison_143_b"), false, "ADD_BOND", 0.0, None, None), "garrison_143_b": gar(None, true, "gar_event_useskill", 2.0, Some(14.0), None),
                "garrison_114_a": gar(Some("garrison_235_a"), false, "ADD_BOND", 0.0, None, None), "garrison_235_a": gar(None, false, "", 0.0, None, Some(1.0))},
        "pieces": {"wa": pc(&["garrison_122_a"], 1, "w"), "wb": pc(&["garrison_122_b"], 1, "w"), "am": pc(&["garrison_114_a"], 1, "w"), "x": pc(&[], 0, "y"), "z": pc(&[], 0, "y")},
        "items": {}, "grids": {"b-4": [[0, -1]]}, "core": [], "sunt": {"ratio": 1.0}})
}
fn one(f: &str) -> LpUnit { LpUnit { form: f.into(), t: None, items: vec![], rec_bonds: None } }

/// two 华法琳 of one form facing one operator give one copy of the trait; a normal and an elite one two; the net's holder kinds mark the twins
#[test]
fn two_warfarins_of_one_form_are_twins() {
    rules();
    let tab = LpTab::from_json(&grant_tab()).unwrap();
    let bonds = serde_json::json!({"y": [2, 1, 0]});
    let sum = |a: &str, b: &str| {   // both face x at (0, 0): from the left and from the right
        let u = [one(a), one(b), one("x")];
        let r = stronghold_rs::lpfeat::LpEval::new(&tab, &u, &[(0, -1, 1), (0, 1, 3), (0, 0, 0)], Some(&bonds), 5, "normal").sums().0; r };
    assert_eq!((sum("wa", "wa"), sum("wb", "wb"), sum("wa", "wb"), sum("wa", "z")), (7.0, 14.0, 21.0, 7.0));
    let kinds = |v: &[&str]| { let u: Vec<LpUnit> = v.iter().map(|f| one(f)).collect(); let (_, hk) = pair_table(&tab, &u, Some(&bonds), 5, "normal"); tab.twins(&u, &hk) };
    assert_eq!(kinds(&["wa", "x", "wb", "am"]), vec![1, 0, 1, 1]);          // one of each: the kinds as ever
    assert_eq!(kinds(&["am", "am", "x"]), vec![1, 1, 0]);                  // 阿米娅 stacks per granter
    assert_eq!(kinds(&["wa", "x", "wa", "wb"]), vec![5, 0, 5, 1]);
    assert_eq!(kinds(&["wb", "wa", "wb", "wa", "wa"]), vec![5, 9, 5, 9, 9]);
}

/// a layer plan's relations (the placement net keeps them): the second 华法琳 of one form on the same operator is not one of them
#[test]
fn a_plan_keeps_one_relation_per_twin_target() {
    rules();
    let tab = stronghold_rs::theory::Tab::from_json(&serde_json::json!({"lp": grant_tab(), "prep": {"gar": {}, "chess": {}, "posk": []}, "place": {"chess": {}, "tokens": {}}})).unwrap();
    let st = |a: &str, b: &str| serde_json::json!({"round": 5, "bonds": {"y": [2, 1, 0]}, "pieces": [{"uid": 1, "id": a, "at": "5,4", "d": "RIGHT"}, {"uid": 2, "id": b, "at": "5,6", "d": "LEFT"}, {"uid": 3, "id": "x", "at": "5,5", "d": "UP"}]});
    let l = |a: &str, b: &str| stronghold_rs::theory::links(&tab, &st(a, b)).into_iter().map(|x| (x.0, x.1)).collect::<Vec<_>>();
    assert_eq!(l("wa", "wa"), vec![(1, 3)]);
    assert_eq!(l("wa", "wb"), vec![(1, 3), (2, 3)]);
}

/// crate::exact: the solved layout is the best of all there are, the list falls, and every layout is legal
#[test]
fn the_solved_layout_is_the_best_there_is() {
    rules();
    use stronghold_rs::{exact, theory::Tab};
    let tab = Tab::from_json(&serde_json::json!({"lp": grant_tab(), "prep": {"gar": {}, "chess": {}, "posk": []}, "place": {"chess": {}, "tokens": {}}})).unwrap();
    let dm: Vec<_> = ["5,4", "5,5", "5,6", "6,4", "6,5", "6,6"].iter().map(|t| serde_json::json!([t, "melee"])).collect();
    for ids in [vec!["wa", "wb", "x", "z"], vec!["wa", "wa", "x", "z"], vec!["wa", "am", "x"], vec!["wb", "am", "wa", "x"], vec!["x", "z"]] {
        let ps: Vec<_> = ids.iter().enumerate().map(|(i, f)| serde_json::json!({"uid": i + 1, "id": f, "at": dm[i][0], "d": "UP"})).collect();
        // (and with a table of prep layers by places, crate::prepsim: the first operator looks two tiles ahead as elite 铃兰 does, the last one behind it, the second alone brings 1)
        for prep in [serde_json::Value::Null, serde_json::json!([[1, 1, 2, {"y": 9.0}], [1, 2, 2, {"y": 9.0}], [1, 1, 3, {"w": 5.0, "y": 1.0}], [1, 2, 3, {"w": 5.0, "y": 1.0}], [2, 0, 2, {"y": 1.0}], [ids.len(), -1, 1, {"w": 4.0}]])] {
        let mut st = serde_json::json!({"round": 5, "bonds": {"y": [2, 1, 0], "w": [2, 1, 0]}, "pieces": ps, "deployMap": dm});
        if !prep.is_null() { st["prep"] = prep; }
        let o = exact::solve(&tab, &st, None, &exact::Cfg { want: 5, tol: 2.0, pops: 20000 }).unwrap();
        let (best, n) = exact::brute(&tab, &st, None, 1e7).unwrap().unwrap();
        assert!(n > 1 && (o.sols[0].v - best).abs() < 1e-6, "{:?}: {} against {}", ids, o.sols[0].v, best);
        assert!(o.sure && o.sols.windows(2).all(|w| w[0].v >= w[1].v - 1e-9), "{:?}", ids);
        for s in &o.sols {
            let at: std::collections::HashSet<_> = s.plan.iter().map(|p| p.1).collect();
            assert!(at.len() == ids.len() && (s.v - s.named).abs() < 1e-6, "{:?}", ids);
        }
        }
    }
}
