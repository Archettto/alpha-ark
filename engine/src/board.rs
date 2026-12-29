//! server/match/board.js buildDeployMap (no per-player device / tile overrides: no effect of this env sets them).
use crate::data::Data;
use crate::game::{in_field, Key, FIELD_C0, FIELD_C1, FIELD_R0, FIELD_R1};

pub const BOARD_ROWS_ABOVE_BOSS: i32 = 7;
const BOSS_MIRROR_COL: i32 = 20;

pub fn field_tile(field: &str, r: i32, c: i32) -> (i32, i32) {
    match field { "normal" => (r, c), "bossR" => (r - BOARD_ROWS_ABOVE_BOSS, BOSS_MIRROR_COL - c), _ => (r - BOARD_ROWS_ABOVE_BOSS, c) }
}
fn board_tile_of(field: &str, r: i32, c: i32) -> (i32, i32) {
    match field { "normal" => (r, c), "bossR" => (r + BOARD_ROWS_ABOVE_BOSS, BOSS_MIRROR_COL - c), _ => (r + BOARD_ROWS_ABOVE_BOSS, c) }
}

/// → [(tile, melee?)]: melee tiles take melee and ranged chess, ranged tiles ranged only
pub fn build_deploy_map(d: &Data, stage_id: Option<&str>, field: &str) -> Vec<(Key, bool)> {
    let stage = stage_id.and_then(|s| d.rec("stages", s));
    let mut map: Vec<(Key, bool)> = vec![];
    let rows = stage.and_then(|s| s.get("rows")).and_then(|r| r.as_array());
    let legend = stage.and_then(|s| s.get("tiles")).and_then(|t| t.as_object());
    for r in FIELD_R0..=FIELD_R1 {
        for c in FIELD_C0..=FIELD_C1 {
            let (sr, sc) = field_tile(field, r, c);
            let line = rows.and_then(|rs| if sr >= 0 { rs.get(sr as usize) } else { None }).and_then(|l| l.as_str());
            let mut cls: Option<bool> = None;
            if let Some(line) = line {
                // JS `line[sc]` indexes UTF-16 code units; the stage rows are ASCII glyphs
                let g: Option<String> = if sc >= 0 { line.encode_utf16().nth(sc as usize).map(|u| String::from_utf16_lossy(&[u])) } else { None };
                if let Some(t) = g.and_then(|g| legend.and_then(|l| l.get(&g))) {
                    let b = t.get("buildable").and_then(|x| x.as_str());
                    let h = t.get("height").and_then(|x| x.as_str());
                    if h == Some("LOW") && (b == Some("ALL") || b == Some("MELEE")) { cls = Some(true); }
                    else if (h == Some("HIGH") && (b == Some("ALL") || b == Some("RANGED"))) || (h == Some("LOW") && b == Some("RANGED")) { cls = Some(false); }
                }
            } else if stage.is_none() {
                cls = if c == 9 { None } else { Some(true) };
            }
            if let Some(m) = cls { map.push(((r, c), m)); }
        }
    }
    if let Some(devs) = stage.and_then(|s| s.get("devices")).and_then(|x| x.as_array()) {
        for dv in devs {
            let pos = match dv.get("pos").and_then(|p| p.as_array()) { Some(p) => p, None => continue };
            let (pr, pc) = (crate::jsv::to_number(pos.first()), crate::jsv::to_number(pos.get(1)));
            if !pr.is_finite() || !pc.is_finite() { continue; }
            let (r, c) = board_tile_of(field, pr as i32, pc as i32);
            if !in_field(r, c) || pr.fract() != 0.0 || pc.fract() != 0.0 { continue; }
            let active = match dv.get("active").and_then(|a| a.as_bool()) { Some(a) => a, None => !crate::jsv::truthy(dv.get("hidden")) };
            if !active { continue; }
            let role = dv.get("role").and_then(|x| x.as_str()).unwrap_or("");
            let k = (r, c);
            match role {
                "crate" | "mound" => map.retain(|x| x.0 != k),
                "platform" => { if let Some(x) = map.iter_mut().find(|x| x.0 == k) { x.1 = false; } else { map.push((k, false)); } }
                "waterPlatform" => { if let Some(x) = map.iter_mut().find(|x| x.0 == k) { x.1 = true; } else { map.push((k, true)); } }
                _ => {}
            }
        }
    }
    map
}

/// The tiles no summon may stand on: the 射击台 (trap_1106_achplat, 「可将高台干员部署于其上」: operators only; the real game does not light one up
/// for a held summon). The maps' own high ground stays open to them. SH_TOKEN_PLATFORM=1: allowed, as before 2026-12-29
pub fn no_summon(d: &Data, stage_id: Option<&str>, field: &'static str) -> std::rc::Rc<Vec<Key>> {
    static OLD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    thread_local! { static C: std::cell::RefCell<std::collections::HashMap<(String, &'static str), std::rc::Rc<Vec<Key>>>> = Default::default(); }
    let old = *OLD.get_or_init(|| std::env::var("SH_TOKEN_PLATFORM").map(|s| s.trim() == "1").unwrap_or(false));
    let id = (stage_id.unwrap_or("").to_string(), field);
    if let Some(v) = C.with(|c| c.borrow().get(&id).cloned()) { return v; }
    let devs = stage_id.filter(|_| !old).and_then(|s| d.rec("stages", s)).and_then(|s| s.get("devices")).and_then(|x| x.as_array());
    let v: Vec<Key> = devs.map(|a| a.iter().filter_map(|dv| {
        if dv.get("role").and_then(|x| x.as_str()) != Some("platform") { return None; }
        if !dv.get("active").and_then(|a| a.as_bool()).unwrap_or(!crate::jsv::truthy(dv.get("hidden"))) { return None; }
        let p = dv.get("pos")?.as_array()?;
        let (r, c) = board_tile_of(field, p.first()?.as_f64()? as i32, p.get(1)?.as_f64()? as i32);
        if in_field(r, c) { Some((r, c)) } else { None }
    }).collect()).unwrap_or_default();
    let v = std::rc::Rc::new(v);
    C.with(|c| c.borrow_mut().insert(id, v.clone()));
    v
}
