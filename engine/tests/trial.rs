//! ECON_LAYOUT_TRIAL (crate::trial): a trial leaves the seat with the same operators, moves nothing but the board, comes out the same every time, takes a layout only when its
//! battles are worth more, and never touches a leader round. Needs the data checkout, the battle data, placement-v0.3.0 and the solo layer table in models/; skipped without them.
use serde_json::{json, Value};
use stronghold_rs::{econ::cands::Act, env::Shared, game::*, prepjson, trial};

fn shared() -> Option<&'static Shared> {
    static S: std::sync::OnceLock<Option<&'static Shared>> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
        let (sim, gen, tab) = (format!("{root}/data/simdata_v3_1_1_diy_p1.json"), format!("{root}/models/placement-v0.3.0.genrs"), format!("{root}/models/layer-table-solo-v0.4.0.json"));
        for (k, v) in [("SP_REPO", format!("{root}/third_party/Stronghold-Protocol")), ("ECON_VERSION", "act3autochess@V3_1_1".into()), ("SH_TABLES", format!("{root}/engine/tables_v3_1_1.json")),
            ("ECON_POTENTIAL", "1".into()), ("SH_LOADOUT", format!("{root}/data/loadout_v3_1_1.json"))] {
            if std::env::var(k).is_err() { std::env::set_var(k, v); }
        }
        let dir = stronghold_rs::data::version_dir();
        for p in [&dir, &sim, &gen, &tab] { if !std::path::Path::new(p).exists() { eprintln!("skip: no {p}"); return None; } }
        for (k, v) in [("SH_SIMDATA", sim.as_str()), ("ECON_GEN_RS", &gen), ("ECON_GEN_RS_NORMAL", &gen), ("ECON_STAKE_TAB", &tab), ("ECON_GEN_MODE", "b"), ("ECON_REAL_PICK", "all")] { std::env::set_var(k, v); }
        for (k, v) in stronghold_rs::prepfin::SWITCHES { std::env::set_var(k, v); }
        Some(Box::leak(Box::new(Shared::load_mode(None, "mode_single_20"))))
    })
}
/// a prep of round `r` with six operators of the first tiers fielded
fn seat(sh: &'static Shared, seed: u32, r: i64) -> Game<'static> {
    let d = &sh.d;
    let mut g = Game::new(d, seed);
    g.round = r; g.phase = Phase::Prep; g.alive = true; g.ready = false; g.real_battles = true; g.shop.level = 5; g.lp = 18.0; g.band_id = Some("band_bonus".into());
    g.wave = Some(stronghold_rs::waves::build_normal_wave(d, &g.setup, r));
    g.disabled_bonds.clear(); g.static_inactive_bonds.clear(); g.bond_choice = None;
    let ids: Vec<u16> = (0..d.chess.len() as u16).filter(|&c| { let x = d.ch(c); x.id.starts_with("chess_char_") && x.id.ends_with("_a") && !x.is_diy && x.tier.unwrap_or(9) <= 2 }).skip(seed as usize % 7).step_by(3).take(5).collect();
    for c in ids { if let Some(u) = g.acquire_chess(c, "test", true, true) { g.apply_cand(&Act::Field(u)); } }
    g.recompute();
    g
}
fn all_but_the_pieces(g: &Game) -> Value { let mut v = prepjson::state(g); for k in ["board", "hand", "temp", "uidSeq"] { v.as_object_mut().unwrap().remove(k); } v }
fn operators(g: &Game) -> Vec<u32> { let mut v: Vec<u32> = g.board.v.iter().filter(|x| x.1.kind == Kind::Chess).map(|x| x.1.uid).collect(); v.sort(); v }

#[test]
fn a_trial_moves_pieces_and_nothing_else() {
    let Some(sh) = shared() else { return };
    let (mut fired, mut moved) = (0, 0);
    for seed in 1..=6 {
        for r in [4, 8, 12] {
            let g0 = seat(sh, seed, r);
            assert!(!operators(&g0).is_empty());
            let (mut a, mut b) = (g0.clone(), g0.clone());
            // gap 0: the changes are tried whatever the first battle says
            let c = trial::Cfg { gap: 0.0, ..Default::default() };
            let (x, y) = (trial::run(&mut a, &c).unwrap(), trial::run(&mut b, &c).unwrap());
            let still = |v: &Value| { let mut v = v.clone(); v.as_object_mut().unwrap().remove("ms"); v };
            assert_eq!((still(&x), prepjson::board(&a)), (still(&y), prepjson::board(&b)), "seed {seed} round {r}: the same prep, the same answer");
            assert_eq!(operators(&a), operators(&g0));
            assert_eq!(all_but_the_pieces(&a), all_but_the_pieces(&g0), "seed {seed} round {r}");
            for (k, p) in &a.board.v { assert!(p.kind != Kind::Chess || a.clone().legal(p, k.0, k.1, None), "seed {seed} round {r}: {} at {k:?}", p.uid); }
            assert_eq!(x["fire"], json!(true));
            assert!(x["fights"].as_u64().unwrap() <= 13, "{x}");
            assert_eq!(x["moved"] == json!(0), prepjson::board(&a) == prepjson::board(&g0), "{x}");
            fired += (x["fights"].as_u64().unwrap() > 1) as usize; moved += (x["moved"] != json!(0)) as usize;
        }
    }
    assert!(fired >= 12 && moved >= 3, "{fired} of 18 preps had changes to try, {moved} took one");
}

#[test]
fn no_changes_leave_the_board() {
    let Some(sh) = shared() else { return };
    let g0 = seat(sh, 3, 8);
    let mut g = g0.clone();
    let x = trial::run(&mut g, &trial::Cfg { changes: 0, battles: 2, gap: 0.0 }).unwrap();
    assert_eq!((&x["fights"], &x["moved"]), (&json!(2), &json!(0)));
    assert_eq!(prepjson::state(&g), prepjson::state(&g0));
}

#[test]
fn a_leader_round_and_an_empty_board_have_no_trial() {
    let Some(sh) = shared() else { return };
    let mut g = seat(sh, 2, 14);
    let boss = g.setup.boss_id.clone().unwrap();
    g.wave = None; g.boss_wave = Some(stronghold_rs::waves::build_boss_wave(&sh.d, &g.setup, 14, &boss, true));
    assert!(trial::run(&mut g, &trial::Cfg::default()).is_none());
    let mut g = seat(sh, 2, 6);
    g.board = Board::default();
    assert!(trial::run(&mut g, &trial::Cfg::default()).is_none());
}
