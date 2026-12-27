// 联合模拟 with 杰西卡 and 变形者集群 at the table (ECON_COOP_BANDS): a net plays both seats through a whole match with real battles.
// The other two seats draw from the four default strategies, the 变形同构体 is there in R5's battle, and the teammate input leaves
// the two strategies' slots at 0 (SH_TEAM_BANDS unset: no net was trained with them). Needs the data checkout, the simdata and
// models/econ-v0.3.0 (skipped without them; the env is tests/coop_fair.rs's).
use stronghold_rs::coop::{CapRound, SEATS};
use stronghold_rs::env::{Cfg, Shared, DRAFT_BANDS};

fn setup() -> Option<String> {
    let r = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
    let p = |x: &str| r.join(x).to_string_lossy().replace('\\', "/");
    let net = p("models/econ-v0.3.0");
    let sp = std::env::var("SP_REPO").unwrap_or_else(|_| p("third_party/Stronghold-Protocol"));
    for f in [net.clone(), p("data/simdata_v3_1_1_diy_p1.json"), sp.clone()] { if !std::path::Path::new(&f).exists() { eprintln!("skip: no {}", f); return None; } }
    let set = |k: &str, v: &str| std::env::set_var(k, v);
    set("SP_REPO", &sp); set("ECON_VERSION", "act3autochess@V3_1_1");
    for (k, v) in [("ECON_REAL", "1"), ("ECON_PHI", "0"), ("ECON_SALT", "0"), ("ECON_NOHUNT", "1"), ("ECON_PICK_METRIC", "mean"),
        ("ECON_REAL_RW", "1"), ("ECON_COMP", "0"), ("ECON_DIY", "1"), ("ECON_MORPHFEAT", "1"), ("ECON_LINEUP14", "1"), ("ECON_POTENTIAL", "1"),
        ("ECON_CULTIVATE", "6=3,*=0"), ("ECON_GEN_MODE", "b"), ("ECON_MODE", "mode_multi_abyss"), ("ECON_DIY_TIERS", "5"), ("SH_MAP_FEAT", "1"), ("ECON_OFFER_FEAT", "1"),
        ("ECON_MERGE_FEAT", "1"), ("ECON_OFFER_WAIT", "1"), ("SH_ITEM_ROW", "1"), ("SH_NO_AUTOSELL", "1"), ("SH_OFFER_LOCK", "1"), ("ECON_NO_ITEM_SELL", "1"),
        ("SH_DEV_FIXES", "all"), ("SH_REAL_FIXES", "all"), ("SH_COCOON_FIX", "1"), ("SH_LIVE_LAYERS", "all"), ("SH_TOK", "1"),
        ("ECON_COOP_BANDS", "band_jesica,band_damaztic")] { set(k, v); }
    set("ECON_DIY_POOL", &p("data/pool/diy_pool.json")); set("SH_DIY", &p("engine/diy_v3_1_1.json")); set("SH_TABLES", &p("engine/tables_v3_1_1.json"));
    set("SH_LOADOUT", &p("data/loadout_v3_1_1.json")); set("SH_SIMDATA", &p("data/simdata_v3_1_1_diy_p1.json"));
    set("SH_BOSSRULES", &p("data/bossrules_mode_multi_abyss.json")); set("SH_ENEMY_BUFFS", &p("training/econ/full/enemy_buffs_multi_abyss.json"));
    for k in ["ECON_GEN_RS", "ECON_GEN", "ECON_COOP_NETS", "ECON_COOP_POOL", "ECON_COOP_DRAFT", "ECON_COOP_BOT", "SH_TEAM_BANDS", "ECON_REAL_PICK", "ECON_PICK"] { std::env::remove_var(k); }
    Some(net)
}

#[test]
fn a_match_with_both_strategies() {
    let Some(net) = setup() else { return };
    let sh: &'static Shared = Box::leak(Box::new(Shared::load_mode(Some(&net), "mode_multi_abyss")));
    let cfg = Cfg { greedy: true, phi: 0.0, no_hunt: true, hard_ban: 0.0, salt: 0.0, trace: false, teach: None, teach_battles: false, real: true, real_scale: 10.0, real_tb: false,
        pick: None, gen: None, l14: true, diy: true, band: stronghold_rs::env::DEFAULT_BAND.to_string() };
    let mut caps: Vec<CapRound<'static>> = vec![];
    let mut cb = |c: CapRound<'static>| caps.push(c);
    let outs = stronghold_rs::coop::run_coop_cap(sh, &cfg, 8_800_777, Some(&mut cb));
    let bands: Vec<&str> = outs.iter().map(|o| o.band.as_str()).collect();
    assert_eq!(bands[..2], ["band_jesica", "band_damaztic"]);
    assert!(bands[2] != bands[3] && bands[2..].iter().all(|b| DRAFT_BANDS.contains(b)), "{:?}", bands);
    for (i, o) in outs.iter().enumerate() { assert!(o.err.is_none() && !o.steps.is_empty(), "seat {}: {:?}", i, o.err); }
    let g = caps.iter().find(|c| c.round == 5).and_then(|c| c.prep[1].as_ref()).expect("R5 of seat 1");
    let morph = g.d.iid("chess_item_6_03_e_a").unwrap();
    let n = g.hand.iter().chain(g.temp.iter()).flatten().chain(g.board.v.iter().map(|x| &x.1)).filter(|p| p.id == morph && p.kind == stronghold_rs::game::Kind::Item || p.items.iter().any(|x| x.id == morph)).count();
    assert!(n >= 1, "no 变形同构体 at R5");
    // seat i's teammates are seats i + 1, i + 2, i + 3; the strategy slots are floats 56–63 of each teammate's 64
    for (i, o) in outs.iter().enumerate() {
        let tm = o.steps[0].tok.as_ref().unwrap().tm.as_ref().expect("the teammate input");
        for j in 0..SEATS - 1 {
            let (b, f) = (bands[(i + 1 + j) % SEATS], &tm.f[j * 64 + 56..j * 64 + 64]);
            let want: Vec<f32> = (0..8).map(|k| if DRAFT_BANDS.get(k) == Some(&b) { 1.0 } else { 0.0 }).collect();
            assert_eq!(f, &want[..], "seat {} teammate {}", i, b);
        }
    }
}
