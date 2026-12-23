// 终极模拟 after the balance patch of 2026-12-23: the enemies' HP, ATK, move speed and attack speed come from the recorded list
// (training/econ/full/enemy_buffs_multi_abyss.json), whose own `effects` define what the installed effects.json does not have.
// Solo with solomove off (the training setting) keeps the table's ×1.3 move speed. Needs the data checkout.
use serde_json::{json, Value};
use stronghold_rs::{data::Data, teach::{boss_flag_scale, boss_wave_solo, normal_wave}, waves::Setup};

const HP_ONLY_EXCLUDED: &str = "enemy_9016_acstmr"; // spared by the HP parts, not by the ATK / speed parts

fn data(mode: &str) -> Option<&'static Data> {
    std::env::set_var("ECON_VERSION", "act3autochess@V3_1_1");
    std::env::set_var("SH_REAL_FIXES", "all,-solomove");
    std::env::set_var("SH_ENEMY_BUFFS", concat!(env!("CARGO_MANIFEST_DIR"), "/../training/econ/full/enemy_buffs_multi_abyss.json"));
    let dir = stronghold_rs::data::version_dir();
    if !std::path::Path::new(&dir).exists() { eprintln!("skip: no data at {}", dir); return None; }
    Some(Box::leak(Box::new(Data::load(&dir, mode))))
}
fn setup(boss: &str) -> Setup { Setup { stage_id: None, factions: vec![], boss_id: Some(boss.into()), hidden_boss_id: None, type_slots: vec![], picks: vec![None; 16] } }
fn near(a: &Value, b: f64) -> bool { (a.as_f64().unwrap_or(f64::NAN) - b).abs() < 1e-9 * b.abs().max(1.0) }

// (HP, ATK, move speed, attack speed) of an ordinary enemy: the products and sums of the game's own numbers
const WANT: [(f64, f64, f64, f64); 15] = [
    (1.2, 1.1, 1.0, 5.0), (1.44, 1.21, 1.0, 5.0), (1.512, 1.21, 1.15, 10.0), (1.8144, 1.331, 1.15, 10.0), (2.268, 1.331, 1.15, 10.0),
    (2.7216, 1.4641, 1.15, 10.0), (3.26592, 1.537305, 1.15, 10.0), (3.755808, 1.61417025, 1.15, 10.0), (4.5069696, 1.61417025, 1.15, 10.0),
    (5.85906048, 1.6948787625, 1.15, 10.0), (7.030872576, 1.86436663875, 1.15, 15.0), (8.78859072, 1.86436663875, 1.15, 15.0),
    (9.667449792, 1.9575849706875, 1.15, 15.0), (11.1175672608, 2.15334346775625, 1.15, 15.0), (13.34108071296, 2.15334346775625, 1.15, 15.0),
];

#[test]
fn every_round_has_the_recorded_strength() {
    let Some(d) = data("mode_multi_abyss") else { return };
    let mut seen = 0;
    for r in 1..=13i64 {
        let w = normal_wave(d, &setup("boss_7"), r);
        for s in &w.spawns {
            let (m, (hp, atk, speed, aspd)) = (&s["mods"], WANT[r as usize - 1]);
            // the 器物 and the event enemies have their own exclusions
            let key = s["enemyKey"].as_str().unwrap();
            if key.starts_with("enemy_90") || !near(&m["hpMul"], hp) && m["hpMul"].as_f64().unwrap() < hp { continue; }
            assert!(near(&m["hpMul"], hp) && near(&m["atkMul"], atk) && near(&m["speedMul"], speed) && near(&m["aspdAdd"], aspd), "R{r} {key} {m}");
            seen += 1;
        }
    }
    assert!(seen > 50, "{seen}");
    let br = json!({ "enemyScale": { "14": { "speedMul": 1.3, "aspdAdd": 30 }, "15": { "speedMul": 1.3, "aspdAdd": 30 } } });
    for r in [14i64, 15] {
        let (s, (hp, atk, speed, aspd)) = (boss_flag_scale(d, &br, r), WANT[r as usize - 1]);
        assert!(near(&s["hpMul"], hp) && near(&s["atkMul"], atk) && near(&s["speedMul"], speed) && near(&s["aspdAdd"], aspd), "R{r} {s}");
        let own = &s["byKey"][HP_ONLY_EXCLUDED];
        assert!(own["hpMul"].as_f64().unwrap() < hp && near(&own["speedMul"], speed) && near(&own["aspdAdd"], aspd), "{own}");
        // the leader: its pool is the mode's own, its attack and speeds are the round's
        let w = boss_wave_solo(d, &setup("boss_7"), r, "boss_7", false);
        let b = w.spawns.iter().find(|s| s["tag"] == "boss").expect("leader");
        assert!(b["mods"].get("hpMul").is_none_or(|x| near(x, 1.0)) && near(&b["mods"]["atkMul"], atk) && near(&b["mods"]["speedMul"], speed) && near(&b["mods"]["aspdAdd"], aspd), "{b}");
    }
}

#[test]
fn solo_training_keeps_its_own_move_speed() {
    let Some(d) = data("mode_single_20") else { return };
    let w = normal_wave(d, &setup("boss_7"), 5);
    let m = &w.spawns.iter().find(|s| near(&s["mods"]["hpMul"], WANT[4].0)).expect("an ordinary enemy")["mods"];
    assert!(near(&m["speedMul"], 1.3) && near(&m["aspdAdd"], 10.0), "{m}");
}
