//! ECON_LAYOUT_SEARCH, ECON_LAYOUT_UNITE and ECON_BOSS_SEARCH (crate::search, crate::prepsearch): a search leaves the seat with the same operators and moves nothing but the board, comes
//! out the same every time and with any number of threads, takes a layout only when its battles are worth more, keeps the layers, and heeds its time limit. Needs the data
//! checkout, the battle data, placement-v0.3.0 and the co-op layer table in models/; skipped without them.
use serde_json::{json, Value};
use stronghold_rs::{coop::leader, econ::cands::Act, env::Shared, game::*, prepjson, prepsearch::{self, Ask}, search, teach::GenCfg};

fn shared() -> Option<&'static Shared> {
    static S: std::sync::OnceLock<Option<&'static Shared>> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
        let (sim, gen, tab, br) = (format!("{root}/data/simdata_v3_1_1_diy_p1.json"), format!("{root}/models/placement-v0.3.0.genrs"), format!("{root}/models/layer-table-coop-v0.4.0.json"), format!("{root}/data/bossrules_mode_multi_abyss.json"));
        for (k, v) in [("SP_REPO", format!("{root}/third_party/Stronghold-Protocol")), ("ECON_VERSION", "act3autochess@V3_1_1".into()), ("SH_TABLES", format!("{root}/engine/tables_v3_1_1.json")),
            ("ECON_POTENTIAL", "1".into()), ("SH_LOADOUT", format!("{root}/data/loadout_v3_1_1.json"))] {
            if std::env::var(k).is_err() { std::env::set_var(k, v); }
        }
        let dir = stronghold_rs::data::version_dir();
        for p in [&dir, &sim, &gen, &tab, &br] { if !std::path::Path::new(p).exists() { eprintln!("skip: no {p}"); return None; } }
        for (k, v) in [("SH_SIMDATA", sim.as_str()), ("ECON_GEN_RS", &gen), ("ECON_GEN_RS_NORMAL", &gen), ("ECON_STAKE_TAB", &tab), ("SH_BOSSRULES", &br), ("ECON_GEN_MODE", "b"), ("ECON_REAL_PICK", "all"), ("ECON_SEARCH_THREADS", "3")] { std::env::set_var(k, v); }
        for (k, v) in stronghold_rs::prepfin::SWITCHES { std::env::set_var(k, v); }
        Some(Box::leak(Box::new(Shared::load_mode(None, "mode_multi_abyss"))))
    })
}
/// a prep of round `r` with five operators fielded, of the first tiers or (an even seed) of tiers 4 and 5
fn seat(sh: &'static Shared, seed: u32, r: i64) -> Game<'static> {
    let d = &sh.d;
    let mut g = Game::new(d, seed);
    g.round = r; g.phase = Phase::Prep; g.alive = true; g.ready = false; g.real_battles = true; g.shop.level = 5; g.lp = 18.0; g.band_id = Some("band_bonus".into());
    if r < d.boss_round() { g.wave = Some(stronghold_rs::waves::build_normal_wave(d, &g.setup, r)); } else {
        let boss = if r == d.boss_round() { g.boss_id.clone() } else { g.setup.hidden_boss_id.clone() }.unwrap();
        g.wave = None; g.boss_wave = Some(stronghold_rs::waves::build_boss_wave(d, &g.setup, r, &boss, false));
    }
    g.disabled_bonds.clear(); g.static_inactive_bonds.clear(); g.bond_choice = None;
    let ids: Vec<u16> = (0..d.chess.len() as u16).filter(|&c| { let x = d.ch(c); x.id.starts_with("chess_char_") && x.id.ends_with("_a") && !x.is_diy && (if seed % 2 == 0 { 4..=5 } else { 1..=2 }).contains(&x.tier.unwrap_or(9)) }).skip(seed as usize % 7).step_by(3).take(5).collect();
    for c in ids { if let Some(u) = g.acquire_chess(c, "test", true, true) { g.apply_cand(&Act::Field(u)); } }
    g.recompute();
    g
}
fn all_but_the_pieces(g: &Game) -> Value { let mut v = prepjson::state(g); for k in ["board", "hand", "temp", "uidSeq"] { v.as_object_mut().unwrap().remove(k); } v }
fn operators(g: &Game) -> Vec<u32> { let mut v: Vec<u32> = g.board.v.iter().filter(|x| x.1.kind == Kind::Chess).map(|x| x.1.uid).collect(); v.sort(); v }
fn still(v: &Value) -> Value { let mut v = v.clone(); v.as_object_mut().unwrap().remove("ms"); if let Some(u) = v.get_mut("unite").and_then(|u| u.as_object_mut()) { u.remove("ms"); } v }
fn moved_only(g: &Game, g0: &Game, x: &Value) {
    assert_eq!(operators(g), operators(g0));
    assert_eq!(all_but_the_pieces(g), all_but_the_pieces(g0));
    for (k, p) in &g.board.v { assert!(p.kind != Kind::Chess || g.clone().legal(p, k.0, k.1, None), "{} at {k:?}", p.uid); }
    assert_eq!(x["moved"] == json!(0), prepjson::board(g) == prepjson::board(g0), "{x}");
}
const LONG: u64 = 3_600_000;
fn ask(ms: u64, team: &[Option<Value>]) -> Ask<'_> { Ask { ms: Some(ms), unite: false, mates: 0, team, team_lp: None, placed: None } }

#[test]
fn a_search_moves_pieces_and_keeps_the_layers() {
    let Some(sh) = shared() else { return };
    let c = search::Cfg { changes: 24, first: 1, top: 3, confirm: 4, rounds: 2 };
    let mut n = 0;
    for (seed, r) in [(1, 4), (2, 6), (3, 4), (4, 8), (6, 7), (8, 9)] {
        let g0 = seat(sh, seed, r);
        let (mut a, mut b) = (g0.clone(), g0.clone());
        // on this thread, and on three with a time that is never up
        let x = search::run(&mut a, &c, None).unwrap();
        let y = prepsearch::normal(sh, &mut b, &c, None, &ask(LONG, &[])).unwrap();
        assert_eq!((still(&x), prepjson::board(&a)), (still(&y), prepjson::board(&b)), "seed {seed} round {r}");
        moved_only(&a, &g0, &x);
        let f = |k: &str, i: usize| x[k][i].as_f64().unwrap();
        assert!(x["gain"].as_f64().unwrap() >= 0.0 && f("plan", 1) >= f("plan", 0) - 1e-6 && search::keeps(f("layers", 1) + 1e-3, f("layers", 0)), "{x}");
        assert!(x["fights"].as_u64().unwrap() <= 2 * (24 + 4 * 4), "{x}");
        n += (x["moved"] != json!(0)) as usize;
    }
    assert!(n >= 2, "{n} of 6 preps found a better layout");
}

#[test]
fn a_search_heeds_its_time() {
    let Some(sh) = shared() else { return };
    let g0 = seat(sh, 2, 8);
    let mut g = g0.clone();
    let x = prepsearch::normal(sh, &mut g, &search::Cfg::default(), None, &ask(0, &[])).unwrap();
    assert_eq!((&x["moved"], &x["rounds"]), (&json!(0), &json!(1)), "{x}");
    assert_eq!(prepjson::state(&g), prepjson::state(&g0));
}

#[test]
fn the_teammates_elites_come_after_the_own_battle() {
    let Some(sh) = shared() else { return };
    let (c, u) = (search::Cfg { changes: 12, first: 1, top: 3, confirm: 4, rounds: 1 }, search::Unite { layouts: 6, first: 1, top: 2, confirm: 2, rounds: 1 });
    let mut why = vec![];
    for (seed, r) in [(1, 2), (2, 3), (3, 4), (5, 2)] {
        let g0 = seat(sh, seed, r);
        let (mut a, mut b) = (g0.clone(), g0.clone());
        let q = |mates| Ask { ms: Some(LONG), unite: true, mates, team: &[], team_lp: None, placed: None };
        let (x, y) = (prepsearch::normal(sh, &mut a, &c, Some(&u), &q(2)).unwrap(), prepsearch::normal(sh, &mut b, &c, Some(&u), &q(2)).unwrap());
        assert_eq!((still(&x), prepjson::board(&a)), (still(&y), prepjson::board(&b)));
        moved_only(&a, &g0, &x);
        // without teammates there is none
        assert!(prepsearch::normal(sh, &mut g0.clone(), &c, Some(&u), &q(0)).unwrap().get("unite").is_none());
        let Some(z) = x.get("unite") else { why.push("no elites".to_string()); continue };
        assert_eq!(z["mates"], json!(2));
        assert!(z["sent"].as_u64().unwrap() % 2 == 0, "each of the two lets the same elites through: {z}");
        if let Some(t) = z.get("through") { assert!(t[1].as_f64().unwrap() <= t[0].as_f64().unwrap(), "{z}"); }
        why.push(z.get("why").and_then(|w| w.as_str()).unwrap_or("compared").to_string());
    }
    assert!(why.iter().any(|w| w == "compared"), "{why:?}");
}

/// what a front end sees of another seat
fn seen(g: &Game) -> Value {
    let v = prepjson::state(g);
    let board: Vec<Value> = v["board"].as_array().unwrap().iter().map(|x| json!([x[0], { "k": x[1]["k"], "id": x[1]["id"], "d": x[1]["d"], "it": x[1]["it"] }])).collect();
    json!({ "lp": g.lp, "band": g.band_id, "level": g.shop.level, "board": board, "layers": v["layers"] })
}

#[test]
fn a_leader_round_is_fought_with_the_table() {
    let Some(sh) = shared() else { return };
    let gc = GenCfg::from_env().unwrap();
    let c = leader::Cfg { layouts: 6, first: 1, top: 2, confirm: 2 };
    for (r, out) in [(14, false), (15, true)] {
        let g0 = seat(sh, 3, r);
        let mates: Vec<Option<Value>> = (1..4).map(|j| { let mut m = seat(sh, 3, r); m.band_id = Some(["band_amiya", "band_takecare", "band_fund"][j - 1].into()); (!out || j != 2).then(|| prepjson::mate(&prepjson::state(&g0), &seen(&m), j)) }).collect();
        // a teammate's pieces have uids of their own, and nothing of what it alone sees is made up
        let m = prepjson::game(sh, mates[0].as_ref().unwrap()).unwrap();
        assert!(m.board.v.iter().all(|x| x.1.uid > prepjson::FAR && x.1.uid < 2 * prepjson::FAR) && m.hand.iter().all(|x| x.is_none()) && m.board.v.len() == g0.board.v.len());
        let (mut a, mut b) = (g0.clone(), g0.clone());
        let x = prepsearch::leader(sh, &gc, &mut a, &c, &ask(LONG, &mates)).unwrap();
        let y = prepsearch::leader(sh, &gc, &mut b, &c, &ask(LONG, &mates)).unwrap();
        assert_eq!((still(&x), prepjson::board(&a)), (still(&y), prepjson::board(&b)));
        moved_only(&a, &g0, &x);
        assert!(x["value"][1].as_f64().unwrap() >= x["value"][0].as_f64().unwrap() && x["tried"].as_u64().unwrap() > 1, "{x}");
        assert_eq!(x.get("layers").is_some(), r == 14, "{x}");
        // no time: the seat's own layout stays
        let mut g = g0.clone();
        assert_eq!(prepsearch::leader(sh, &gc, &mut g, &c, &ask(0, &mates)).unwrap()["why"], json!("time"));
        assert_eq!(prepjson::state(&g), prepjson::state(&g0));
    }
}
