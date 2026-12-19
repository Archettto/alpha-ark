// 联合模拟 positions of the placement generator (crate::coop run_coop_cap / replay_seat, crate::serve coop_states): every seat of
// every normal round of a co-op match, replayed with its own layout, gives back the match's own battle (the whole perPlayer
// result) and the round's 联防 outcome for the seat (helpers, leakers, enemies through, the LP lost after the 联防). Needs the data
// checkout, the simdata and models/econ-v0.3.0 (+ placement-v0.1.0.genrs when present); skipped without them. The env is
// work/coop/run.sh's (env.sh + the formal switches, the co-op mode).
use stronghold_rs::coop::{replay_seat, CapRound, SeatOut};
use stronghold_rs::env::{Cfg, Shared};

fn root() -> std::path::PathBuf { std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf() }

fn setup() -> Option<String> {
    let r = root();
    let p = |x: &str| r.join(x).to_string_lossy().replace('\\', "/");
    let net = p("models/econ-v0.3.0");
    let sp = std::env::var("SP_REPO").unwrap_or_else(|_| p("third_party/Stronghold-Protocol"));
    for f in [net.clone(), p("data/simdata_v3_1_1_diy_p1.json"), sp.clone()] {
        if !std::path::Path::new(&f).exists() { eprintln!("skip: no {}", f); return None; }
    }
    let set = |k: &str, v: &str| std::env::set_var(k, v);
    set("SP_REPO", &sp); set("ECON_VERSION", "act3autochess@V3_1_1");
    for (k, v) in [("ECON_REAL", "1"), ("ECON_REAL_PICK", "all"), ("ECON_PHI", "0"), ("ECON_SALT", "0"), ("ECON_NOHUNT", "1"), ("ECON_PICK_METRIC", "mean"),
        ("ECON_REAL_RW", "1"), ("ECON_COMP", "0"), ("ECON_REAL_TB_MODE", "linear"), ("ECON_REAL_TB_FA", "0.5"), ("ECON_REAL_TB_HC", "0.5"), ("ECON_DIY", "1"),
        ("ECON_MORPHFEAT", "1"), ("ECON_LINEUP14", "1"), ("ECON_POTENTIAL", "1"), ("ECON_CULTIVATE", "6=3,*=0"), ("ECON_GEN_MODE", "b"), ("ECON_MODE", "mode_multi_abyss"),
        ("ECON_DIY_TIERS", "5"), ("SH_MAP_FEAT", "1"), ("ECON_OFFER_FEAT", "1"), ("ECON_MERGE_FEAT", "1"), ("ECON_OFFER_WAIT", "1"), ("SH_ITEM_ROW", "1"), ("SH_NO_AUTOSELL", "1"),
        ("SH_OFFER_LOCK", "1"), ("ECON_NO_ITEM_SELL", "1"), ("SH_DEV_FIXES", "all"), ("SH_REAL_FIXES", "all"), ("SH_COCOON_FIX", "1"), ("SH_LIVE_LAYERS", "all"),
        ("ECON_COOP_BANDS", "band_bonus,band_bonus,band_bonus,band_bonus")] { set(k, v); }
    set("ECON_DIY_POOL", &p("data/pool/diy_pool.json")); set("SH_DIY", &p("engine/diy_v3_1_1.json")); set("SH_TABLES", &p("engine/tables_v3_1_1.json"));
    set("SH_LOADOUT", &p("data/loadout_v3_1_1.json")); set("SH_SIMDATA", &p("data/simdata_v3_1_1_diy_p1.json"));
    set("SH_BOSSRULES", &p("data/bossrules_mode_multi_abyss.json")); set("SH_ENEMY_BUFFS", &p("training/econ/full/enemy_buffs_multi_abyss.json"));
    let genrs = p("models/placement-v0.1.0.genrs");
    if std::path::Path::new(&genrs).exists() { set("ECON_GEN_RS", &genrs); } else { std::env::remove_var("ECON_GEN_RS"); }
    std::env::remove_var("ECON_GEN");
    Some(net)
}

#[test]
fn a_captured_coop_position_replays_the_match() {
    let Some(net) = setup() else { return };
    let sh: &'static Shared = Box::leak(Box::new(Shared::load_mode(Some(&net), "mode_multi_abyss")));
    let gen = stronghold_rs::teach::GenCfg::from_env();
    let cfg = Cfg { greedy: true, phi: 0.0, no_hunt: true, hard_ban: 0.0, salt: 0.0, trace: false, teach: None, teach_battles: false, real: true, real_scale: 10.0, real_tb: true,
        pick: None, gen, l14: true, diy: true, band: stronghold_rs::env::DEFAULT_BAND.to_string() };
    let seed = 8_800_123u32;
    // the same match with and without the capture
    let plain: Vec<String> = stronghold_rs::coop::run_coop(sh, &cfg, seed).iter().map(|o| o.real.clone().unwrap()).collect();
    let mut caps: Vec<CapRound<'static>> = vec![];
    let mut cb = |c: CapRound<'static>| caps.push(c);
    let with: Vec<String> = stronghold_rs::coop::run_coop_cap(sh, &cfg, seed, Some(&mut cb)).iter().map(|o| o.real.clone().unwrap()).collect();
    assert_eq!(plain, with, "the capture changes the match");
    assert!(caps.len() >= 5, "{} normal rounds captured", caps.len());
    let sim = stronghold_rs::env::sim_ctx();
    let (mut n, mut n_unite, mut n_helper) = (0, 0, 0);
    for cr in &caps {
        for &i in &cr.alive {
            let g = match &cr.prep[i] { Some(g) => g, None => continue };
            let plan = stronghold_rs::fachain::board_plan(g);
            let post: Vec<_> = cr.post.iter().map(stronghold_rs::coop::cap_clone).collect();
            let _view = stronghold_rs::diy::ViewGuard::new();
            let (o, row, pp) = replay_seat(stronghold_rs::coop::cap_clone(g), cr.combat_sh[i].clone().unwrap(), post, cr.holder, &cr.results, i, &plan, None, &sim).unwrap();
            let actual: &SeatOut = cr.actual[i].as_ref().unwrap();
            assert_eq!(&pp, cr.results[i].as_ref().unwrap(), "round {} seat {}: own battle", cr.round, i);
            assert_eq!(row, stronghold_rs::coop::res_row(g.d, cr.results[i].as_ref().unwrap()));
            assert_eq!(&o, actual, "round {} seat {}: 联防 outcome", cr.round, i);
            n += 1;
            if o.unite { n_unite += 1; }
            if o.helper { n_helper += 1; }
        }
    }
    eprintln!("{} positions replayed, {} in a 联防 round, {} as a helper", n, n_unite, n_helper);
    assert!(n >= 20);
    // another battle seed root: deterministic, and a different battle
    let cr = &caps[caps.len() / 2];
    let i = cr.alive[0];
    let g = cr.prep[i].as_ref().unwrap();
    let plan = stronghold_rs::fachain::board_plan(g);
    let run = |root: u32| {
        let post: Vec<_> = cr.post.iter().map(stronghold_rs::coop::cap_clone).collect();
        let _view = stronghold_rs::diy::ViewGuard::new();
        replay_seat(stronghold_rs::coop::cap_clone(g), cr.combat_sh[i].clone().unwrap(), post, cr.holder, &cr.results, i, &plan, Some(root), &sim).unwrap()
    };
    let (a, b) = (run(12345), run(12345));
    assert_eq!(a.2, b.2);
    assert_eq!(a.0, b.0);
}
