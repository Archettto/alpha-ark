// shared by tests/enemy_horn_*.rs (SH_REAL_FIXES=orchestra, 2026-12-18): a fixed field with two operators `gap` tiles apart in
// one row and one 乐团 enemy (圆号手 enemy_1373_ltnhor / 鼓手 enemy_1376_ltndru) pinned at their midpoint (both within 1.0 of it,
// its HP and theirs topped up every tick). Records each of its strikes by attack id (time, allies damaged, silenced). Needs the data checkout
// (SP_REPO, else third_party/Stronghold-Protocol here or in the main checkout) and data/simdata_v3_1_1_diy_p1.json; returns
// None without them.
#![allow(dead_code)]
use std::cell::RefCell;
use std::rc::Rc;
use stronghold_rs::data::{CId, Data};
use stronghold_rs::game::*;
use stronghold_rs::sim::hooks::{Ctx, Owner};
use stronghold_rs::sim::unit::Kind as UKind;
use stronghold_rs::sim::Battle;

pub const HORN: &str = "enemy_1373_ltnhor";
pub const DRUMMER: &str = "enemy_1376_ltndru";

fn root() -> std::path::PathBuf { std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf() }
pub fn data() -> Option<&'static Data> {
    let root = root();
    if std::env::var("SP_REPO").is_err() {
        let cands = [root.join("third_party/Stronghold-Protocol"), root.join("../../alpha-ark/third_party/Stronghold-Protocol"), root.join("../alpha-ark/third_party/Stronghold-Protocol"), root.join("../../../../alpha-ark/third_party/Stronghold-Protocol")];
        match cands.iter().find(|p| p.exists()) { Some(p) => std::env::set_var("SP_REPO", p.to_string_lossy().replace('\\', "/")), None => { eprintln!("skip: no data checkout"); return None; } }
    }
    if std::env::var("ECON_VERSION").is_err() { std::env::set_var("ECON_VERSION", "act3autochess@V3_1_1"); }
    if std::env::var("SH_TABLES").is_err() { std::env::set_var("SH_TABLES", root.join("engine/tables_v3_1_1.json").to_string_lossy().replace('\\', "/")); }
    if std::env::var("ECON_POTENTIAL").is_err() { std::env::set_var("ECON_POTENTIAL", "1"); }
    let dir = stronghold_rs::data::version_dir();
    if !std::path::Path::new(&dir).exists() { eprintln!("skip: no data at {}", dir); return None; }
    Some(Box::leak(Box::new(Data::load(&dir, "mode_single_20"))))
}
pub fn simdata() -> Option<String> {
    let p = std::env::var("SH_SIMDATA").unwrap_or_else(|_| root().join("data/simdata_v3_1_1_diy_p1.json").to_string_lossy().replace('\\', "/"));
    if !std::path::Path::new(&p).exists() { eprintln!("skip: no sim data at {}", p); return None; }
    Some(p)
}

/// one strike of the enemy: (time, allies it damaged, silenced at the strike)
pub type Strike = (f64, usize, bool);

/// run the fixed field for `secs` s with enemy `key`, the operators `gap` (1 or 2) tiles apart; `silence` = (from, to): the
/// enemy is silenced in that window
pub fn run(key: &'static str, gap: i32, silence: Option<(f64, f64)>, secs: f64) -> Option<Vec<Strike>> {
    let d = data()?;
    let sim = stronghold_rs::teach::SimCtx::load(&simdata()?);
    let mut g = Game::new(d, 77);
    g.round = 3; g.phase = Phase::Prep; g.ready = false; g.alive = true; g.bond_choice = None;
    g.deploy_cap_min = 6;
    // two tier-1 operators (no summons) on two tiles of one row, `gap` apart
    let mut ids: Vec<CId> = (0..d.chess.len() as CId).filter(|&c| { let r = d.ch(c); !r.is_golden && r.tier == Some(1) && r.id.ends_with("_a") && !r.id.contains("diy") && d.econ().placeable_tokens(c).is_empty() }).collect();
    ids.sort_by(|a, b| d.ch(*a).id.cmp(&d.ch(*b).id));
    let tiles: Vec<Key> = (FIELD_R0..=FIELD_R1).flat_map(|r| (FIELD_C0..=FIELD_C1).map(move |c| (r, c))).collect();
    let mut placed: Vec<Key> = vec![];
    'outer: for &c1 in &ids {
        for &c2 in &ids {
            if c1 == c2 { continue; }
            for &k in &tiles {
                for k2 in [(k.0, k.1 + gap)] {
                    let mut h = g.clone();
                    let (Some(u1), Some(u2)) = (h.acquire_chess(c1, "test", false, true), h.acquire_chess(c2, "test", false, true)) else { continue };
                    if h.move_to_board(u1, k.0, k.1, Dir::Right).is_ok() && h.move_to_board(u2, k2.0, k2.1, Dir::Right).is_ok() { g = h; placed = vec![k, k2]; break 'outer; }
                }
            }
        }
    }
    assert_eq!(placed.len(), 2, "two operators {} tile(s) apart", gap);
    let plan: stronghold_rs::teach::Plan = g.board.v.iter().filter(|x| x.1.kind == Kind::Chess).map(|x| (x.1.uid, x.0, x.1.dir.unwrap_or(Dir::Right))).collect();
    assert_eq!(plan.len(), 2);
    let wave = stronghold_rs::teach::normal_wave(d, &g.setup, g.round);
    let mut spec = stronghold_rs::teach::normal_opts(&mut g, &sim.seat, &wave, &plan, 1);
    let mut sp = spec["spawns"].as_array().and_then(|a| a.first()).cloned().expect("a spawn to copy");
    sp["enemyKey"] = key.into(); sp["bounty"] = serde_json::Value::Null; sp["time"] = 0.5.into(); sp["count"] = 1.into();
    spec["spawns"] = serde_json::json!([sp]);
    spec["timeLimit"] = serde_json::json!(secs + 30.0);
    let mut b = Battle::new(sim.data.clone(), &spec, 1, "r:ai_0");
    let ops: Vec<usize> = b.ally_units.iter().copied().filter(|&u| b.units[u].kind == UKind::Op).collect();
    assert_eq!(ops.len(), 2, "the two operators");
    // attack id → (time, allies damaged, silenced)
    let rec: Rc<RefCell<std::collections::BTreeMap<u64, (f64, Vec<usize>, bool)>>> = Default::default();
    let r2 = rec.clone();
    b.on("damaged", Rc::new(move |bt: &mut Battle, c: &mut Ctx| {
        let (Some(s), Some(t), Some(d)) = (c.source, c.target, c.info.clone()) else { return };
        if bt.units[s].def_id != key || d.borrow().attack_id == 0 { return; }
        let sil = bt.units[s].s().flags.has("silence");
        let id = d.borrow().attack_id;
        let mut m = r2.borrow_mut();
        let e = m.entry(id).or_insert((bt.time, vec![], sil));
        if !e.1.contains(&t) { e.1.push(t); }
    }), 0.0, Owner::None, false);
    let mut horn: Option<usize> = None;
    let mut silenced = false;
    while b.time < secs && !b.finished {
        if horn.is_none() { horn = b.enemies.iter().copied().find(|&e| b.units[e].def_id == key); }
        if let Some(h) = horn {
            // pinned between the two operators (0.5 from each), nobody dies
            let (x, y) = ((b.units[ops[0]].x + b.units[ops[1]].x) / 2.0, (b.units[ops[0]].y + b.units[ops[1]].y) / 2.0);
            b.units[h].x = x; b.units[h].y = y;
            let m = b.units[h].s().max_hp; b.units[h].hp = m;
            for &o in &ops { let m = b.units[o].s().max_hp; b.units[o].hp = m; }
            if let Some((from, _to)) = silence {
                if !silenced && b.time >= from {
                    silenced = true;
                    let dur = silence.unwrap().1 - from;
                    b.apply_status(h, "silence", stronghold_rs::sim::status::StatusOpts { duration: Some(dur), ..Default::default() });
                }
            }
        }
        b.step();
    }
    assert!(horn.is_some(), "the enemy spawned");
    let v: Vec<Strike> = rec.borrow().values().map(|x| (x.0, x.1.len(), x.2)).collect();
    Some(v)
}
