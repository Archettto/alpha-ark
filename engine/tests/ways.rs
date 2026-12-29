//! crate::ways against the battle: one enemy per route of every normal and leader template on every map, no operator on the field;
//! the tiles it is seen on are the tiles of its way. Needs the data checkout (SP_REPO, else third_party/Stronghold-Protocol) and
//! data/simdata_v3_1_1_diy_p1.json; skipped without them.
use serde_json::{json, Value};
use std::rc::Rc;
use stronghold_rs::data::Data;
use stronghold_rs::sim::{defs::SimData, unit::Kind, Battle};

const WALKER: &str = "enemy_1007_slime";
const FLYER: &str = "enemy_1005_yokai";

fn data() -> Option<(&'static Data, Rc<SimData>)> {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    if std::env::var("SP_REPO").is_err() { std::env::set_var("SP_REPO", format!("{root}/third_party/Stronghold-Protocol")); }
    if std::env::var("ECON_VERSION").is_err() { std::env::set_var("ECON_VERSION", "act3autochess@V3_1_1"); }
    let dir = stronghold_rs::data::version_dir();
    let sim = format!("{root}/data/simdata_v3_1_1_diy_p1.json");
    if !std::path::Path::new(&dir).exists() || !std::path::Path::new(&sim).exists() { eprintln!("skip: no data at {dir}"); return None; }
    Some((Box::leak(Box::new(Data::load(&dir, "mode_single_20"))), Rc::new(SimData::load(&sim))))
}

/// the tiles an enemy is seen on, in order, until it is gone or `cap` seconds passed (true: it reached the exit)
fn trace(sim: &Rc<SimData>, stage: &str, route: &Value, key: &str, boss: bool, cap: f64) -> (Vec<(i32, i32)>, bool) {
    let mut spec = json!({"kind": if boss { "boss" } else { "normal" }, "stageId": stage, "round": 1, "timeLimit": null, "routes": [route],
        "players": [{"playerId": "p", "coords": "field", "units": [], "bonds": {}}], "spawns": [{"enemyKey": key, "time": 0, "count": 1, "routeIndex": 0}]});
    if boss { spec["boss"] = json!({"poolHp": 1e9, "poolMax": 1e9}); spec["sharedBoss"] = json!({"maxHp": 1e9, "hp": 1e9}); }
    let mut b = Battle::new(sim.clone(), &spec, 1, "ways");
    let mut out: Vec<(i32, i32)> = vec![];
    let mut e = None;
    for _ in 0..(cap / b.dt) as usize {
        b.step();
        if e.is_none() {
            e = b.enemies.iter().copied().find(|&u| b.units[u].kind != Kind::Device);
            if let Some(u) = e { b.units[u].base.max_hp = 1e9; b.units[u].hp = 1e9; b.units[u].base.mass_level = 6.0; b.units[u].mark_dirty(); }   // the infection tiles do not kill it, the cannon of m10 cannot load it
        }
        let Some(u) = e else { continue };
        if !b.units[u].alive || b.finished { return (out, true); }
        let t = (stronghold_rs::jsmath::round(b.units[u].y) as i32, stronghold_rs::jsmath::round(b.units[u].x) as i32);
        if out.last() != Some(&t) { out.push(t); }
    }
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
    (out, false)
}

#[test]
fn an_enemy_walks_its_way() {
    let Some((d, sim)) = data() else { return };
    let waves = d.file("waves").unwrap().as_object().unwrap();
    let stages: Vec<&String> = d.file("stages").unwrap().as_object().unwrap().iter().filter(|(_, s)| s["active"] == json!(true)).map(|x| x.0).collect();
    let near = |t: &(i32, i32), l: &[(i32, i32)]| l.iter().any(|x| (x.0 - t.0).abs() <= 1 && (x.1 - t.1).abs() <= 1);
    let (mut n, mut seen, mut on, mut tiles, mut hit) = (0, 0usize, 0usize, 0usize, 0usize);
    let mut done = std::collections::HashSet::new();
    for (id, w) in waves {
        let kind = w["kind"].as_str().unwrap_or("");
        let boss = matches!(kind, "boss" | "hidden");
        if !boss && kind != "normal" { continue; }
        for r in w["routes"].as_array().unwrap().iter().filter(|r| r.is_object()) {
            for st in &stages {
                if !done.insert((r.to_string(), st.to_string(), boss)) { continue; }
                let key = if r["motion"] == json!("FLY") { FLYER } else { WALKER };
                let v = stronghold_rs::ways::ways(d, Some(st), &json!([r]), &[json!({"enemyKey": key, "count": 1, "routeIndex": 0})], boss);
                let up = if boss { 7 } else { 0 };
                let way: Vec<(i32, i32)> = v[0]["t"].as_array().unwrap().iter().map(|t| (t[0].as_i64().unwrap() as i32 - up, t[1].as_i64().unwrap() as i32)).collect();
                assert_eq!(v[0]["f"], json!((key == FLYER) as i64));
                let (tr, out) = trace(&sim, st, r, key, boss, 240.0);
                for t in &tr { assert!(near(t, &way), "{id} {st}: {t:?} is off the way {way:?}\nseen {tr:?}\nroute {r}"); }
                if out { for t in &way { assert!(near(t, &tr), "{id} {st}: the way's {t:?} was never near\nseen {tr:?}\nroute {r}"); } }
                n += 1; seen += tr.len(); on += tr.iter().filter(|t| way.contains(t)).count();
                if out { tiles += way.len(); hit += way.iter().filter(|t| tr.contains(t)).count(); }
            }
        }
    }
    println!("{n} routes: {on} of {seen} tiles seen are on the way, {hit} of the ways' {tiles} tiles seen");
    // every tile of a way is walked; a few tiles seen are not on it (all next to it: the corner a diagonal step brushes)
    assert!(n > 400 && hit == tiles && on as f64 >= 0.95 * seen as f64, "{on}/{seen} {hit}/{tiles}");
}
