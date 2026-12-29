//! 鸭爵. PRTS describes the last one or two spawn GROUPS. Keep the action identity
//! through bounty retiming. Unknown probabilities are modelled by a uniform 0..2 draw.
//! Rehearsal, evaluation and actual battles use the same seed, never the shop stream.
use super::*;
use crate::rng::{derive_seed, Rng};

pub fn apply(g: &Game, wave: &WaveJs, spawns: &mut [Value], pid: &str, side: Option<&str>) {
    let params = g.band_meta_params("round_start_all_player_change_enemy_2");
    let fallback = g.counters.get("team:duck").and_then(Value::as_object);
    let Some(p) = params.first().or(fallback) else { return };
    if g.round < p["round"].as_i64().unwrap_or(5) {
        return;
    }
    let salt = format!("duck:{}", g.round);
    let mut rng = Rng::new(derive_seed(g.seed, &salt));
    let (lo, hi) = (p["min"].as_i64().unwrap_or(0), p["max"].as_i64().unwrap_or(2));
    let want = lo + rng.int(1. + (hi - lo) as f64) as i64;
    if want <= 0 {
        return;
    }
    let variants: Vec<_> = p["enemylist"]
        .as_str()
        .unwrap_or_default()
        .split(',')
        .filter(|id| crate::waves::enemy(g.d, id).is_some())
        .collect();
    let mut kind = Rng::new(derive_seed(g.seed, &format!("{salt}:{pid}")));
    let Some(index) = kind.pick_idx(variants.len()) else {
        return;
    };
    let mut groups = vec![];
    for s in &wave.spawns {
        let Some(action) = s["actionIndex"].as_u64() else {
            continue;
        };
        if crate::jsv::truthy(s.get("tag")) || s["countInTotal"] == false {
            continue;
        }
        let route = &wave.routes[s["routeIndex"].as_u64().unwrap_or(0) as usize];
        if let Some(half) = side {
            let col = route["end"][1].as_i64().unwrap_or(7);
            if (half == "L" && col >= 7) || (half == "R" && col <= 7) {
                continue;
            }
        }
        if gate_of(route.get("start"), Some(wave.leader)) != "lower" {
            continue;
        }
        let Some(e) = s["enemyKey"].as_str().and_then(|id| crate::waves::enemy(g.d, id)) else {
            continue;
        };
        if e["rank"] == "BOSS" || e["notCountInTotal"] == true || e["stats"]["motion"] == "FLY" {
            continue;
        }
        groups.push((s["time"].as_f64().unwrap_or_default(), action));
    }
    groups.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));
    let mut selected = Vec::new();
    for (_, id) in groups {
        if !selected.contains(&id) {
            selected.push(id)
        }
        if selected.len() >= want as usize {
            break;
        }
    }
    for s in spawns {
        if crate::jsv::truthy(s.get("tag")) || !s["actionIndex"].as_u64().is_some_and(|id| selected.contains(&id))
        {
            continue;
        }
        s["enemyKey"] = variants[index].into();
        s["tag"] = "duck".into();
        s["bounty"] = json!({"coins":1,"ownerPlayerId":pid});
        if let Some(m) = s.get_mut("mods").and_then(Value::as_object_mut) {
            m.remove("slot");
        }
    }
}
