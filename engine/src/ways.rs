//! The ways this round's enemies really take, in the board's own tiles: state["wave"]["ways"], written by
//! teach::state_of and read by the placement generator's route input of cfg.routes = 2 (gen.rs Tab::route_map2, online.py /
//! common.route_map2).
//!
//! The first route input (cfg without routes: gen.rs route_tiles, features.route_tiles) reads state["wave"]["routes"], every route
//! of the round's template, and differs from the battle in four points:
//!   1. a template has a spawn action per slot, also for enemies this round's draw does not have (a ground-only round still
//!      showed the flyers' routes);
//!   2. a flyer goes from checkpoint to checkpoint, not straight from its start to the exit;
//!   3. a walker goes around the map's crates and platforms, and a route's weight is the number of enemies on it, not 1;
//!   4. a leader round is fought on rows 0–5, which the board shows as rows 7–12 (board.rs BOARD_ROWS_ABOVE_BOSS): the routes
//!      were left on rows 0–5, where no operator stands.
//! Here the spawns of the round (the bounties' too) are followed as the battle does it: sim/ai.rs normalize_route / compile_route /
//! plan_leg (a flyer straight to each leg's tile, a walker along the grid's flow field), the obstacles of sim/lifecycle.rs
//! spawn_stage_devices, and the portals of the leader field (a route that ends on an entrance goes on from the exit to the door).
//! What moves a single enemy off its way in the battle is not in it: a block, a push, a crate that breaks, the
//! cannons of map m10 (one light enemy every 18 s). tests/ways.rs holds them against battles without operators.
//!
//! ways: [{"n": enemies, "b": leaders, "f": 1 when only anti-air attacks reach them, "t": [[row, col], …]}], one entry per
//! distinct way in the order of the spawns; "t" in the order they walk it, consecutive repeats left out (a patrol or a portal can
//! visit a tile again). An enemy that floats low (HOVER) walks the ground way and counts as "f".
use crate::board::BOARD_ROWS_ABOVE_BOSS;
use crate::data::Data;
use crate::grid::{Grid, COLS, ROWS};
use crate::jsv;
use crate::sim::ai::{compile_route, normalize_route, portal_exit, Leg, RouteSpec};
use crate::sim::{Rect, BOSS_RECT, NORMAL_RECT};
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

/// the enemies that float over the ground way (sim/content/ekits.rs, the "float" flag)
pub const HOVER: [&str; 2] = ["enemy_2025_syufo", "enemy_10045_parrot"];

/// the stage's grid with its standing obstacles, as a battle starts (sim/lifecycle.rs spawn_stage_devices)
pub fn stage_grid(stage: &Value, rect: Rect) -> Grid {
    let mut g = Grid::new(stage, (rect.r0, rect.r1, rect.c0, rect.c1));
    for d in stage.get("devices").and_then(|x| x.as_array()).map(|v| v.as_slice()).unwrap_or(&[]) {
        if !d.get("active").and_then(|x| x.as_bool()).unwrap_or(!jsv::truthy(d.get("hidden"))) { continue; }
        let at = |i: usize| d.get("pos").and_then(|p| p.get(i)).and_then(|x| x.as_f64()).filter(|x| x.is_finite()).map(|x| x as i32);
        let (r, c) = match (at(0), at(1)) { (Some(r), Some(c)) if g.in_rect(r, c) => (r, c), _ => continue };
        let role = d.get("role").and_then(|x| x.as_str());
        if matches!(role, Some("platform") | Some("mound")) { g.set_obstacle(r, c, false); }
        else if role == Some("crate") || d.get("key").and_then(|x| x.as_str()) == Some("trap_1105_accrate") { g.set_obstacle(r, c, true); }
    }
    g
}

/// the tiles of one route in the field's own rows; empty when the route has no start
fn follow(grid: &Grid, rect: Rect, route: &RouteSpec, fly: bool) -> Vec<(i32, i32)> {
    let round = |x: f64| crate::jsmath::round(x) as i32;
    let tile = |r: f64, c: f64| (round(r).clamp(rect.r0, rect.r1), round(c).clamp(rect.c0, rect.c1));
    let mut at = match route.start { Some(s) if s.0.is_finite() && s.1.is_finite() => tile(s.0, s.1), _ => return vec![] };
    let mut out = vec![at];
    let mut away = false;   // between a portal's two ends
    let mut legs: std::collections::VecDeque<Leg> = compile_route(route, Some(rect)).into();
    let mut doors = 0;
    while let Some(Leg { t, r, c, fin, .. }) = legs.pop_front() {
        match t {
            "disappear" => away = true,
            "appear" => { away = false; at = tile(r, c); if out.last() != Some(&at) { out.push(at); } }
            "move" => {
                let to = tile(r, c);
                let path = if fly || away { None } else { grid.find_path(at.0, at.1, to.0, to.1).or_else(|| grid.find_path_ign(at.0, at.1, to.0, to.1, true)) };
                for p in path.unwrap_or_else(|| crate::grid::bresenham_tiles(at, to)) { if out.last() != Some(&p) { out.push(p); } }
                at = to;
                if let Some((o, door)) = if fin && doors < 4 { portal_exit(grid, at.0, at.1) } else { None } {   // on through the portal (ai.rs portal_pickup)
                    doors += 1; at = o; if out.last() != Some(&at) { out.push(at); }
                    if let Some(d) = door { legs.push_back(Leg { t: "move", r: d.0 as f64, c: d.1 as f64, time: 0.0, fin: true }); }
                }
            }
            _ => {}
        }
    }
    out
}

thread_local! {
    /// (the data, stage, leader field) → its grid (with its flow fields)
    static GRIDS: RefCell<HashMap<(usize, String, bool), Rc<Grid>>> = RefCell::new(HashMap::new());
}

/// state["wave"]["ways"] of the spawns on the template's routes; boss: a leader round (the board shows the field's left half)
pub fn ways(d: &Data, stage_id: Option<&str>, routes: &Value, spawns: &[Value], boss: bool) -> Value {
    let stage = match stage_id.and_then(|s| d.rec("stages", s)) { Some(s) => s, None => return json!([]) };
    let rect = if boss { BOSS_RECT } else { NORMAL_RECT };
    let grid = GRIDS.with(|m| m.borrow_mut().entry((d as *const Data as usize, stage_id.unwrap_or("").to_string(), boss)).or_insert_with(|| Rc::new(stage_grid(stage, rect))).clone());
    let up = if boss { BOARD_ROWS_ABOVE_BOSS } else { 0 };
    let list = routes.as_array().map(|v| v.as_slice()).unwrap_or(&[]);
    let mut tiles: HashMap<(i64, bool), Vec<(i32, i32)>> = HashMap::new();
    let mut out: Vec<(Vec<(i32, i32)>, bool, f64, f64)> = vec![];   // tiles, f, n, b
    for s in spawns {
        let key = match s.get("enemyKey").and_then(|x| x.as_str()) { Some(k) if crate::waves::enemy(d, k).is_some() => k, _ => continue };
        let tag = s.get("tag").and_then(|x| x.as_str());
        if tag == Some("part") { continue; }   // a part stands at its leader
        let n = s.get("count").and_then(|x| x.as_f64()).unwrap_or(1.0).floor().max(1.0);
        let fly = crate::waves::is_fly_key(d, key);
        let ri = s.get("routeIndex").and_then(|x| x.as_i64()).unwrap_or(0);
        let t = tiles.entry((ri, fly)).or_insert_with(|| match list.get(ri.max(0) as usize).or(list.first()) {
            Some(r) if r.is_object() => follow(&grid, rect, &normalize_route(r), fly).into_iter().map(|(r, c)| (r + up, c)).filter(|&(r, c)| (0..ROWS).contains(&r) && (0..COLS).contains(&c)).collect(),
            _ => vec![],
        });
        if t.is_empty() { continue; }
        let f = fly || HOVER.contains(&key);
        let (dn, db) = if tag == Some("boss") { (0.0, n) } else { (n, 0.0) };
        match out.iter_mut().find(|x| x.1 == f && x.0 == *t) { Some(x) => { x.2 += dn; x.3 += db; } None => out.push((t.clone(), f, dn, db)) }
    }
    Value::Array(out.into_iter().map(|(t, f, n, b)| json!({ "n": n as i64, "b": b as i64, "f": f as i64, "t": t.iter().map(|x| [x.0, x.1]).collect::<Vec<_>>() })).collect())
}
