// 联合模拟 (crate::coop) against the remake: the boss pairs (finalAssault.js pairPlayers on deriveSeed(seed, salt)) and the
// 联防 waves (waves.js buildUniteWave) of tests/data/coop_ref.json, written by tools/coop_ref.mjs from the remake itself.
// Needs the data checkout (SP_REPO / the built-in SP_DIR); skipped without it.
use serde_json::Value;
use stronghold_rs::data::Data;

fn load() -> Option<(&'static Data, Value)> {
    if std::env::var("ECON_VERSION").is_err() { std::env::set_var("ECON_VERSION", "act3autochess@V3_1_1"); }
    let dir = stronghold_rs::data::version_dir();
    if !std::path::Path::new(&dir).exists() { eprintln!("skip: no data at {}", dir); return None; }
    let d: &'static Data = Box::leak(Box::new(Data::load(&dir, "mode_multi_abyss")));
    let r: Value = serde_json::from_str(&std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/coop_ref.json")).unwrap()).unwrap();
    Some((d, r))
}

#[test]
fn boss_pairs_match_the_remake() {
    let Some((_d, r)) = load() else { return };
    let mut n = 0;
    for c in r["pairs"].as_array().unwrap() {
        let alive: Vec<usize> = c["alive"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
        let want: Vec<Vec<usize>> = c["pairs"].as_array().unwrap().iter().map(|g| g.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect()).collect();
        let got = stronghold_rs::coop::pair_seats(&alive, c["seed"].as_u64().unwrap() as u32, c["salt"].as_str().unwrap());
        assert_eq!(got, want, "seed {} salt {} alive {:?}", c["seed"], c["salt"], alive);
        n += 1;
    }
    assert!(n >= 300);
}

#[test]
fn unite_waves_match_the_remake() {
    let Some((d, r)) = load() else { return };
    for c in r["unite"].as_array().unwrap() {
        let leaked: Vec<Value> = c["leaked"].as_array().unwrap().clone();
        let helpers = c["helpers"].as_u64().unwrap() as usize;
        let (tid, spawns, _routes) = stronghold_rs::coop::build_unite_wave(d, &leaked, helpers);
        assert_eq!(tid.as_deref(), c["templateId"].as_str(), "template, helpers {}", helpers);
        let want = c["spawns"].as_array().unwrap();
        assert_eq!(spawns.len(), want.len(), "spawn count, helpers {}", helpers);
        for (k, (a, b)) in spawns.iter().zip(want.iter()).enumerate() {
            for f in ["enemyKey", "routeIndex", "count", "interval", "sourcePlayerId", "actionIndex", "mods", "bounty", "tag"] {
                let (x, y) = (a.get(f).cloned().unwrap_or(Value::Null), b.get(f).cloned().unwrap_or(Value::Null));
                assert_eq!(x, y, "spawn {} field {} (helpers {})", k, f, helpers);
            }
            let (ta, tb) = (a["time"].as_f64().unwrap(), b["time"].as_f64().unwrap());
            assert!((ta - tb).abs() < 1e-9, "spawn {} time {} vs {} (helpers {})", k, ta, tb, helpers);
        }
    }
}
