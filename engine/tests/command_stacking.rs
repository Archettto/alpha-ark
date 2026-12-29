//! PRTS 游戏数据基础 / 属性基本公式. Direct percentages sum before scaling.
//! 众志合一 explicitly uses this category. For 统御号令 this checks the remake's convention.
use stronghold_rs::data::{CId, Data};
use stronghold_rs::econ::cands::Act;
use stronghold_rs::game::{Dir, Game, Kind, Phase};
use stronghold_rs::sim::{aggregate_mods, Battle, BuffSpec, Def};
use stronghold_rs::teach::{normal_opts, normal_wave, Plan, SimCtx};

#[test]
fn percentage_bonuses_stack_with_amiya_and_ioleta() {
    if std::env::var_os("ECON_VERSION").is_none() {
        std::env::set_var("ECON_VERSION", "act3autochess@V3_1_1");
    }
    let dir = stronghold_rs::data::version_dir();
    let path = std::env::var("SH_SIMDATA").unwrap_or_else(|_| "../data/simdata_v3_1_1_diy_p1.json".into());
    if !std::path::Path::new(&dir).exists() || !std::path::Path::new(&path).exists() {
        eprintln!("skip: missing game or battle data");
        return;
    }
    if std::env::var_os("ECON_POTENTIAL").is_none() && path.contains("_p1") {
        std::env::set_var("ECON_POTENTIAL", "1");
    }
    let data = Data::load(&dir, "mode_single_20");
    let sim = SimCtx::load(&path);
    for (band, want) in [("band_amiya", 0.4), ("band_ioleta", 0.3)] {
        let mut g = Game::new(&data, 31);
        g.round = 3;
        g.phase = Phase::Prep;
        g.bond_choice = None;
        g.shop.level = 6;
        g.band_id = Some(band.to_owned());
        g.sync_command();
        let ops: Vec<_> = (0..data.chess.len() as CId)
            .filter(|&id| {
                let op = data.ch(id);
                !op.is_golden && op.tier == Some(1) && data.golden_chess(id).is_some() && g.pool.has(id)
            })
            .take(4)
            .collect();
        for (i, id) in ops.into_iter().enumerate() {
            let uid = g.acquire_chess(id, "test", true, false).unwrap();
            if i < 3 {
                assert!(g.promote(uid));
            }
            assert!(g.apply_cand(&Act::Field(uid)));
        }
        let plan: Plan = g.board.v.iter().filter(|(_, p)| p.kind == Kind::Chess)
            .map(|(tile, p)| (p.uid, *tile, p.dir.unwrap_or(Dir::Right))).collect();
        assert_eq!(plan.len(), 4);
        let wave = normal_wave(&data, &g.setup, g.round);
        let mut spec = normal_opts(&mut g, &sim.seat, &wave, &plan, 1);
        if band == "band_amiya" {
            let mut bonds = serde_json::Map::new();
            for id in ["visiShip", "miraShip", "skillfulShip", "preciShip", "arcaneShip"] {
                assert!(data.bid(id).is_some());
                bonds.insert(id.into(), serde_json::json!({"active":true,"tier":1,"count":2,"layers":0}));
            }
            spec["players"][0]["bonds"] = bonds.into();
        }
        let mut battle = Battle::new(sim.data.clone(), &spec, 1, "r:ai_0");
        battle.start();
        for _ in 0..90 {
            if !battle.start_deploying {
                break;
            }
            battle.step();
        }
        assert!(!battle.start_deploying);
        let mut checked = 0;
        let mut elites = 0;
        for u in battle.ally_units.clone() {
            let Def::Op(op) = &battle.units[u].def else { continue };
            if battle.units[u].owner_id.as_deref() != Some("ai_0") {
                continue;
            }
            let elite = op.golden || op.id.ends_with("_b");
            elites += usize::from(elite);
            checked += 1;
            assert!(battle.units[u].alive && battle.units[u].deployed);
            let grant = battle.units[u].find_buff(&format!("band:{band}"));
            if band == "band_ioleta" && !elite {
                assert!(grant.is_none());
                continue;
            }
            // Isolate the two grants from the operator's own talents and the map.
            let other = battle.add_buff(u, BuffSpec {
                key: "test:direct".into(),
                mods: Some(vec![("atkPct".into(), 0.5), ("hpPct".into(), 0.5)]),
                ..Default::default()
            }).unwrap();
            let agg = aggregate_mods(&[grant.expect("opening strategy bonus"), other]);
            for (pct, mul) in [("atkPct", "atkMul"), ("hpPct", "hpMul")] {
                assert!((1. + agg.a(pct) - (1.5 + want)).abs() < 1e-9, "{band} {pct}");
                assert_eq!(agg.m(mul), 1., "{band} {mul}");
            }
        }
        assert_eq!((checked, elites), (4, 3));
    }
}
