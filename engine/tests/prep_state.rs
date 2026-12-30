//! crate::prepjson: a seat's state written and read again is the same seat (every field `state` writes, the bonds and the deploy cap recounted), what cannot be
//! read is refused by name, and prepfin::missing names what a net still needs. Needs the data checkout; skipped without it.
use serde_json::{json, Value};
use stronghold_rs::{econ::cands::Act, env::Shared, game::*, prepfin, prepjson};

fn shared() -> Option<&'static Shared> {
    static S: std::sync::OnceLock<Option<&'static Shared>> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
        if std::env::var("SP_REPO").is_err() { std::env::set_var("SP_REPO", format!("{root}/third_party/Stronghold-Protocol")); }
        if std::env::var("ECON_VERSION").is_err() { std::env::set_var("ECON_VERSION", "act3autochess@V3_1_1"); }
        if std::env::var("SH_TABLES").is_err() { std::env::set_var("SH_TABLES", format!("{root}/engine/tables_v3_1_1.json")); }
        for k in prepfin::SWITCHES.iter().chain(&prepfin::INPUTS) { std::env::remove_var(k.0); }
        let dir = stronghold_rs::data::version_dir();
        if !std::path::Path::new(&dir).exists() { eprintln!("skip: no data at {dir}"); return None; }
        Some(Box::leak(Box::new(Shared::load_mode(None, "mode_single_20"))))
    })
}
/// a seat with operators on the board and in the 整备区, one of them carrying a piece of equipment, layers, a bounty and a frozen shop
fn seat(sh: &'static Shared, round: i64) -> Game<'static> {
    let d = &sh.d;
    let mut g = Game::new(d, 11);
    let stage = d.file("stages").unwrap().as_object().unwrap().iter().find(|(_, s)| s["active"] == json!(true)).unwrap().0.clone();
    g.setup.stage_id = Some(stage.clone()); g.stage_id = Some(stage);
    g.round = round; g.phase = Phase::Prep; g.alive = true; g.ready = false; g.real_battles = true; g.shop.level = 5; g.funds = 7.0; g.lp = 23.0; g.band_id = Some("band_bonus".into());
    g.wave = Some(stronghold_rs::waves::build_normal_wave(d, &g.setup, round));
    let ids: Vec<u16> = (0..d.chess.len() as u16).filter(|&c| { let r = d.ch(c); r.id.starts_with("chess_char_") && r.id.ends_with("_a") && !r.is_diy && r.tier.unwrap_or(9) <= 2 }).take(6).collect();
    g.disabled_bonds.clear(); g.static_inactive_bonds.clear(); g.bond_choice = None;   // no bans: every operator can be had
    let us: Vec<u32> = ids.iter().map(|&c| g.acquire_chess(c, "test", true, true).unwrap_or_else(|| panic!("{} cannot be had", d.ch(c).id))).collect();
    for &u in &us[..4] { assert!(g.apply_cand(&Act::Field(u)), "field {u}"); }
    let it = (0..d.items.len() as u16).find(|&i| d.it(i).id.starts_with("chess_item_") && d.it(i).id.ends_with("_e_a")).unwrap();
    g.uid_seq += 1;
    let e = Piece { uid: g.uid_seq, kind: Kind::Item, id: it, items: vec![], count: None, owner_uid: None, pool_copies: 0, bought_round: round, meta: Default::default(), dir: None, defer_merge: false, pending_fusion: false, merged_into: None };
    g.board.v[0].1.items.push(e);
    let b = d.ch(ids[0]).bonds[0];
    g.layers.push((b, 12.5)); g.counters.insert("a counter".into(), json!(3)); g.temp_due.push((us[4], 2)); g.deploy_cap_bonus = 1; g.shop.frozen = true;
    g.recompute();
    g
}

#[test]
fn a_state_read_again_is_the_same_seat() {
    let Some(sh) = shared() else { return };
    for round in [2, 9] {
        let g = seat(sh, round);
        let v = prepjson::state(&g);
        // through text, as a front end sends it
        let back: Value = serde_json::from_str(&v.to_string()).unwrap();
        let h = prepjson::game(sh, &back).unwrap();
        let w = prepjson::state(&h);
        for (k, x) in v.as_object().unwrap() { assert_eq!(x, &w[k], "round {round}: {k}"); }
        assert_eq!(prepjson::board(&g), prepjson::board(&h));
        assert_eq!((g.wave.as_ref().unwrap().spawns.len(), g.deploy_cap(), g.deploy_count()), (h.wave.as_ref().unwrap().spawns.len(), h.deploy_cap(), h.deploy_count()));
        assert!(h.find(g.board.v[0].1.items[0].uid).is_some(), "the equipment is where it was");
    }
}

#[test]
fn what_cannot_be_read_is_refused_by_name() {
    let Some(sh) = shared() else { return };
    let v = prepjson::state(&seat(sh, 4));
    let bad = |f: &dyn Fn(&mut Value)| { let mut w = v.clone(); f(&mut w); prepjson::game(sh, &w).map(|_| ()).unwrap_err() };
    assert!(bad(&|w| w["board"][0][1]["id"] = json!("chess_char_9_99_a")).contains("chess_char_9_99_a"));
    assert!(bad(&|w| w["board"][0][0] = json!("here")).contains("here"));
    assert!(bad(&|w| { let u = w["board"][0][1]["u"].clone(); w["board"][1][1]["u"] = u; }).contains("uid"));
    assert!(bad(&|w| { w.as_object_mut().unwrap().remove("round"); }).contains("round"));
}

#[test]
fn missing_names_the_switches_and_files() {
    if shared().is_none() { return }
    let old = prepfin::missing(false, false);
    assert!(old.iter().all(|x| x.contains("ECON_GEN_RS")), "a net without the inputs needs only a placement model: {old:?}");
    let new = prepfin::missing(true, true).join("; ");
    for (k, _) in prepfin::SWITCHES.iter().chain(&prepfin::INPUTS) { assert!(new.contains(k), "{k} is not named: {new}"); }
    assert!(new.contains("ECON_STAKE_TAB"));
    // the battle data and a setting of the trial that is none are named before the first request, for a net that has a use for them
    std::env::set_var("SH_SIMDATA", "/nowhere/simdata.json"); std::env::set_var("ECON_LAYOUT_TRIAL", "10");
    let new = prepfin::missing(true, true).join("; ");
    assert!(new.contains("/nowhere/simdata.json") && new.contains("ECON_LAYOUT_TRIAL=10"), "{new}");
    let old = prepfin::missing(false, false);
    assert!(old.iter().all(|x| x.contains("ECON_GEN_RS")), "{old:?}");
}

/// scripts/plan_env.sh sets for matches what prepfin::setup sets for a front end
#[test]
fn the_script_sets_the_same_switches() {
    let t = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../scripts/plan_env.sh")).unwrap();
    let mut have: Vec<&str> = t.lines().filter_map(|l| l.strip_prefix("export ")).flat_map(|l| l.split_whitespace()).collect();
    let mut want: Vec<String> = prepfin::INPUTS.iter().chain(&prepfin::SWITCHES).map(|(k, v)| format!("{k}={v}")).collect();
    have.sort(); want.sort();
    assert_eq!(have, want);
}
