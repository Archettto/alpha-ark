//! server/sim/ai.js: operator attack loop (effectiveProfile, updateAlly, acquireTargets, performAttack, resolveHit, heals)
//! and enemy AI (routes: compileRoute / planLeg / advanceRoute / remainingDistance; updateEnemy; enemyAttack) +
//! simdata.js normalizeRoute.
use super::attack::DmgOpts;
use super::fixed;
use super::hooks::Ctx;
use super::professions::Profile;
use super::unit::*;
use super::{Battle, ALLY_COLLIDER_RADIUS, ATTACK_PAUSE, COLS, MOVE_SCALE};
use crate::detmath::{hypot, powi};
use serde_json::Value;

// ---------------------------------------------------------------- routes
#[derive(Clone, Debug)]
pub struct Checkpoint { pub typ: String, pub pos: (f64, f64), pub time: f64 }
#[derive(Clone, Debug)]
pub struct RouteSpec { pub motion: String, pub start: Option<(f64, f64)>, pub end: Option<(f64, f64)>, pub checkpoints: Vec<Checkpoint>, pub spawn_offset: (f64, f64) }
#[derive(Clone, Debug)]
pub struct Leg { pub t: &'static str, pub r: f64, pub c: f64, pub time: f64, pub fin: bool }
#[derive(Clone, Debug, Default)]
pub struct RouteState {
    pub legs: Vec<Leg>, pub leg_idx: usize, pub pts: Option<Vec<(f64, f64)>>, pub pt_idx: usize, pub suffix: Vec<f64>, pub version: i64,
    // The ground cell from which the current flow-field node was chosen.
    pub planned_cell: i32,
    pub motion: super::steering::Motion,
    pub wait_left: Option<f64>, pub tail: Option<Vec<f64>>, pub tail_version: i64,
}

fn num(v: Option<&Value>, d: f64) -> f64 {
    match v { Some(Value::Number(n)) => n.as_f64().filter(|x| x.is_finite()).unwrap_or(d), Some(Value::String(s)) if !s.trim().is_empty() => s.trim().parse::<f64>().ok().filter(|x| x.is_finite()).unwrap_or(d), _ => d }
}
fn pair_of(v: Option<&Value>) -> Option<(f64, f64)> {
    match v? { Value::Array(a) => Some((num(a.first(), 0.0), num(a.get(1), 0.0))), Value::Object(o) => Some((num(o.get("row").or(o.get("r")), 0.0), num(o.get("col").or(o.get("c")), 0.0))), _ => None }
}
fn norm_cp_type(t: Option<&Value>) -> String {
    let s = t.and_then(|x| x.as_str()).unwrap_or("MOVE").to_uppercase();
    if s.contains("DISAPPEAR") { "DISAPPEAR" } else if s.contains("APPEAR") { "APPEAR" } else if s.contains("WAIT") { "WAIT" } else { "MOVE" }.to_string()
}
fn portal_appear(cps: &mut Vec<Checkpoint>) {
    let mut i = 0;
    while i < cps.len() {
        if cps[i].typ == "DISAPPEAR" {
            let mut j = i + 1;
            while j < cps.len() && cps[j].typ == "WAIT" { j += 1; }
            if j < cps.len() && cps[j].typ == "MOVE" { let p = cps[j].pos; cps.insert(j, Checkpoint { typ: "APPEAR".into(), pos: p, time: 0.0 }); }
        }
        i += 1;
    }
}
/// simdata.js normalizeRoute(r)
pub fn normalize_route(r: &Value) -> RouteSpec {
    let m = r.get("motion").or(r.get("m")).and_then(|x| x.as_str()).unwrap_or("W").to_uppercase();
    let motion = if m.starts_with('F') { "FLY" } else { "WALK" }.to_string();
    let start = pair_of(r.get("start").or(r.get("s")).or(r.get("startPosition")));
    let end = pair_of(r.get("end").or(r.get("e")).or(r.get("endPosition")));
    let mut cps = vec![];
    let spawn_offset = r.get("spawnOffset").and_then(|v| {
        Some((v.get("x")?.as_f64()?, v.get("y")?.as_f64()?))
    }).unwrap_or_default();
    if let Some(steps) = r.get("steps").and_then(|x| x.as_array()).filter(|a| !a.is_empty()) {
        for st in steps { cps.push(Checkpoint { typ: norm_cp_type(st.get("t").or(st.get("type"))), pos: pair_of(st.get("p").or(st.get("pos"))).unwrap_or((0.0, 0.0)), time: num(st.get("s").or(st.get("time")), 0.0) }); }
        portal_appear(&mut cps);
        return RouteSpec { motion, start, end, checkpoints: cps, spawn_offset };
    }
    for cp in r.get("checkpoints").or(r.get("cp")).and_then(|x| x.as_array()).cloned().unwrap_or_default() {
        match &cp {
            Value::Array(a) if a.first().map(|x| x.is_number()).unwrap_or(false) => cps.push(Checkpoint { typ: "MOVE".into(), pos: (num(a.first(), 0.0), num(a.get(1), 0.0)), time: 0.0 }),
            Value::Array(a) => cps.push(Checkpoint { typ: norm_cp_type(a.first()), pos: (num(a.get(1), 0.0), num(a.get(2), 0.0)), time: num(a.get(3), 0.0) }),
            Value::Object(o) => cps.push(Checkpoint { typ: norm_cp_type(o.get("type")), pos: pair_of(o.get("pos").or(o.get("position"))).unwrap_or((0.0, 0.0)), time: num(o.get("time").or(o.get("t")), 0.0) }),
            _ => {}
        }
    }
    portal_appear(&mut cps);
    RouteSpec { motion, start, end, checkpoints: cps, spawn_offset }
}
/// compileRoute(route, rect)
pub fn compile_route(route: &RouteSpec, rect: Option<super::Rect>) -> Vec<Leg> {
    let cr = |r: f64| match rect { Some(R) => crate::jsmath::max(R.r0 as f64, crate::jsmath::min(R.r1 as f64, r)), None => r };
    let cc = |c: f64| match rect { Some(R) => crate::jsmath::max(R.c0 as f64, crate::jsmath::min(R.c1 as f64, c)), None => c };
    let mut legs = vec![];
    for cp in &route.checkpoints {
        match cp.typ.as_str() {
            "MOVE" => legs.push(Leg { t: "move", r: cr(cp.pos.0), c: cc(cp.pos.1), time: 0.0, fin: false }),
            "WAIT" => legs.push(Leg { t: "wait", r: 0.0, c: 0.0, time: if cp.time.is_finite() { crate::jsmath::max(0.0, cp.time) } else { 0.0 }, fin: false }),
            "DISAPPEAR" => legs.push(Leg { t: "disappear", r: 0.0, c: 0.0, time: 0.0, fin: false }),
            "APPEAR" => legs.push(Leg { t: "appear", r: cr(cp.pos.0), c: cc(cp.pos.1), time: 0.0, fin: false }),
            _ => {}
        }
    }
    if let Some(e) = route.end { legs.push(Leg { t: "move", r: cr(e.0), c: cc(e.1), time: 0.0, fin: true }); }
    legs
}
fn tile_key(b: &Battle, e: UId) -> i32 {
    let u = &b.units[e];
    let (r, c) = super::steering::tile(u.route.motion.cursor(u.x, u.y));
    if crate::grid::Grid::in_bounds(r, c) { r * COLS + c } else { -1 }
}
fn leg_field(b: &Battle, r: f64, c: f64, k: i32) -> Option<std::rc::Rc<crate::grid::FlowField>> {
    let (r, c) = (r as i32, c as i32);
    let f = b.grid.flow_field(r, c, false);
    if k >= 0 && f.dist[k as usize] >= 0 { return Some(f); }
    let f2 = b.grid.flow_field(r, c, true);
    if k >= 0 && f2.dist[k as usize] >= 0 { return Some(f2); }
    None
}
fn plan_leg(b: &mut Battle, e: UId, leg: &Leg) {
    let pts: Vec<(f64, f64)>;
    let k = tile_key(b, e);
    if b.units[e].motion == "FLY" { pts = vec![(leg.c, leg.r)]; }
    else {
        let f = leg_field(b, leg.r, leg.c, k);
        let mut p = vec![];
        if let Some(f) = &f {
            let mut x = k; let mut guard = COLS * 32;
            while x != f.dest && guard > 0 { guard -= 1; x = f.next[x as usize]; if x < 0 { break; } p.push(((x % COLS) as f64, (x / COLS) as f64)); }
        }
        if p.last().map(|l| l.0 != leg.c || l.1 != leg.r).unwrap_or(true) { p.push((leg.c, leg.r)); }
        if f.is_some() {
            let u = &b.units[e];
            let (ex, ey) = u.route.motion.cursor(u.x, u.y);
            let (kx, ky) = ((k % COLS) as f64, (k / COLS) as f64);
            if (ex != kx || ey != ky) && !crate::grid::straight_clear(&b.grid, ex, ey, p[0].0, p[0].1) { p.insert(0, (kx, ky)); }
        }
        pts = p;
    }
    let mut suf = vec![0.0; pts.len()];
    for i in (0..pts.len().saturating_sub(1)).rev() { suf[i] = suf[i + 1] + fixed::length(pts[i + 1].0 - pts[i].0, pts[i + 1].1 - pts[i].1); }
    let ver = b.grid.version as i64;
    let rs = &mut b.units[e].route;
    rs.planned_cell = k;
    rs.pts = Some(pts); rs.pt_idx = 0; rs.version = ver; rs.suffix = suf;
}

// A path node inside a leg is not an explicit MOVE checkpoint. When
// entering a new tile, look up the direction from that tile's flow field.
// Routes without checkpoints approach the previous node to within 0.25
// tiles first (visitEveryNodeStably). Keep the last point of a leg, even
// when the goal tile has been entered: only advance_route can consume it.
fn needs_new_heading(route: &RouteState, cell: i32, x: f64, y: f64) -> bool {
    if cell < 0 || cell == route.planned_cell { return false; }
    let Some(points) = route.pts.as_ref() else { return false; };
    let Some(&(tx, ty)) = points.get(route.pt_idx) else { return false; };
    let entered_target = tx == (cell % COLS) as f64 && ty == (cell / COLS) as f64;
    if entered_target {
        if route.pt_idx + 1 == points.len() { return false; }
        if route.legs.len() == 1 && (x - tx).powi(2) + (y - ty).powi(2) > 0.25 * 0.25 {
            return false;
        }
    }
    true
}

#[test]
fn steering_distinguishes_flow_nodes_from_checkpoints() {
    let cell = 2 * COLS + 3;
    let leg = Leg { t: "move", r: 4., c: 3., time: 0., fin: true };
    let mut route = RouteState {
        planned_cell: cell + 1, pts: Some(vec![(3., 2.), (3., 4.)]),
        legs: vec![leg.clone()], ..Default::default()
    };
    assert!(!needs_new_heading(&route, cell, 3.4, 2.));
    assert!(needs_new_heading(&route, cell, 3.25, 2.));
    assert!(!needs_new_heading(&route, cell, 3.2, 2.2));
    route.legs.insert(0, Leg { fin: false, ..leg });
    assert!(needs_new_heading(&route, cell, 3.4, 2.));
    assert!(!needs_new_heading(&route, cell + 1, 3.7, 2.));
    route.pt_idx = 1;
    assert!(!needs_new_heading(&route, cell + 2 * COLS, 3., 3.6));
    assert!(needs_new_heading(&route, cell + COLS, 3., 3.1));
    assert!(!needs_new_heading(&route, -1, 3., 3.1));
}
fn tail_length(b: &mut Battle, e: UId, idx: usize) -> f64 {
    let ver = b.grid.version as i64;
    if b.units[e].route.tail_version != ver || b.units[e].route.tail.is_none() {
        let legs = b.units[e].route.legs.clone();
        let mut tail = vec![0.0; legs.len() + 1];
        let mut starts = vec![];
        let (mut pr, mut pc) = (crate::jsmath::round(b.units[e].spawn_y), crate::jsmath::round(b.units[e].spawn_x));
        for l in &legs { starts.push((pr, pc)); if l.t == "move" || l.t == "appear" { pr = l.r; pc = l.c; } }
        let fly = b.units[e].motion == "FLY";
        for i in (0..legs.len()).rev() {
            let l = &legs[i];
            let mut len = 0.0;
            if l.t == "move" {
                let (sr, sc) = starts[i];
                len = fixed::length(l.r - sr, l.c - sc);
                if !fly && crate::grid::Grid::in_bounds(sr as i32, sc as i32) {
                    let k = sr as i32 * COLS + sc as i32;
                    let fl = match leg_field(b, l.r, l.c, k) { Some(f) => b.grid.field_length(&f, k), None => f64::INFINITY };
                    if fl.is_finite() { len = fl; }
                }
            }
            tail[i] = tail[i + 1] + len;
        }
        b.units[e].route.tail = Some(tail); b.units[e].route.tail_version = ver;
    }
    b.units[e].route.tail.as_ref().unwrap().get(idx).copied().unwrap_or(0.0)
}
// PRTS 仇恨. The map cost is measured along the raw grid, even when
// the navigation path joins several cells in one straight segment.
fn heading_correction(local: (f64, f64), heading: (f64, f64)) -> f64 {
    let len = crate::detmath::hypot(heading.0, heading.1);
    if len < 1e-9 { return 0.; }
    -(local.0 * heading.0 + local.1 * heading.1) / len
}

pub(super) fn threat_distance(b: &Battle, e: UId) -> Option<f64> {
    let u = &b.units[e];
    if u.motion != "WALK" { return None; }
    let route = &u.route;
    // Keep the unit position separate from its navigation cursor.
    let mut at = (u.x, u.y);
    let mut sum = 0.;
    let mut first = true;
    for leg in route.legs.iter().skip(route.leg_idx) {
        // A portal exit supplies a new origin without charging the gap.
        if leg.t == "appear" { at = (leg.c, leg.r); first = false; continue; }
        if leg.t != "move" { continue; }
        let (r,c) = super::steering::tile(at);
        let k = if crate::grid::Grid::in_bounds(r, c) { r * COLS + c } else { -1 };
        let Some(field) = leg_field(b, leg.r, leg.c, k) else {
            let straight = fixed::length(leg.c - at.0, leg.r - at.1);
            if first { return Some(straight); }
            return None;
        };
        sum += f64::from(field.dist[k as usize]);
        if first {
            let next = field.next[k as usize];
            let goal = if k == field.dest || next < 0 {
                (leg.c, leg.r)
            } else { ((next % COLS) as f64, (next / COLS) as f64) };
            let heading = (goal.0 - at.0, goal.1 - at.1);
            sum += heading_correction((at.0 - c as f64, at.1 - r as f64), heading);
        }
        first = false;
        at = (leg.c, leg.r);
    }
    Some(sum)
}

#[test]
fn threat_correction_is_signed_and_uses_the_forward_axis() {
    assert_eq!(heading_correction((-0.4, -0.3), (-5., 0.)), -0.4);
    assert_eq!(heading_correction((0.4, 0.3), (-5., 0.)), 0.4);
    assert_eq!(heading_correction((0.4, 0.3), (0., 0.)), 0.);
    assert!((heading_correction((-0.3, -0.4), (3., 4.)) - 0.5).abs() < 1e-9);
}

/// remainingDistance(b, e)
pub fn remaining_distance(b: &mut Battle, e: UId) -> f64 {
    let li = b.units[e].route.leg_idx;
    let mut d = tail_length(b, e, li + 1);
    let u = &b.units[e];
    if let Some(leg) = u.route.legs.get(li) {
        if leg.t == "move" {
            let (x, y) = u.route.motion.cursor(u.x, u.y);
            match &u.route.pts { Some(p) if u.route.pt_idx < p.len() => { let q = p[u.route.pt_idx]; d += fixed::length(q.0 - x, q.1 - y) + u.route.suffix[u.route.pt_idx]; }
                _ => { d += fixed::length(leg.c - x, leg.r - y); } }
        }
    }
    d
}

// ---------------------------------------------------------------- profiles
/// effectiveProfile(u)
pub fn effective_profile(b: &Battle, u: UId) -> std::rc::Rc<Profile> {
    let base = b.units[u].profile.as_ref().unwrap();
    // attackOverride() / targetingOverride(): the active skill's spec.attack / spec.targeting while it is timed, passive
    // or pending (skill_attack_override / skill_targeting_override, read in place)
    let s = match b.units[u].skill.as_ref() { Some(s) if s.active => s, _ => return base.clone() };
    let spec = match s.spec.as_ref() { Some(sp) => sp, None => return base.clone() };
    if !(s.is_timed() || s.kind == "passive" || s.pending) || (spec.attack.is_none() && spec.targeting.is_none()) { return base.clone(); }
    // the memo is exact while both inputs are immutable; an attack override with a live noAttack cell (ver3) is not
    let memo = spec.attack.as_ref().map(|a| a.no_attack_cell.is_none()).unwrap_or(true);
    if memo { if let Some(c) = b.units[u].eff_cache.borrow().as_ref() { if std::rc::Rc::ptr_eq(&c.0, base) && std::rc::Rc::ptr_eq(&c.1, spec) { return c.2.clone(); } } }
    let (ov, tg) = (spec.attack.as_ref(), spec.targeting.as_ref());
    let mut p = (**base).clone();
    p.is_skill = true;
    if let Some(ov) = &ov {
        ov.apply_skill(&mut p);
        if ov.dmg_type.as_deref() == Some("heal") && p.heal.is_none() { p.heal = Some(super::professions::Heal { mode: "single".into(), ..Default::default() }); }
        if ov.dmg_type.as_deref().map(|d| d != "heal").unwrap_or(false) && ov.heal.is_none() { p.heal = None; }
    }
    if let Some(tg) = &tg {
        if let Some(m) = tg.max_targets { p.max_targets = m; }
        if let Some(pr) = &tg.priority { p.priority = Some(pr.clone()); }
        if let Some(a) = tg.all_in_range { p.all_in_range = a; }
        if let Some(c) = tg.can_hit_fly { p.can_hit_fly = c; }
    }
    let p = std::rc::Rc::new(p);
    if memo { *b.units[u].eff_cache.borrow_mut() = Some((base.clone(), spec.clone(), p.clone())); }
    p
}

// ---------------------------------------------------------------- ally attack loop
#[derive(Clone, Debug)]
pub struct AllyWindup {
    due: u64,
    deployment: u64,
    skill: bool,
    targets: Vec<(UId, u64)>,
}

// Observe a real, unsuccessful target search. Timers, windups, disarm
// and skills that cannot attack take other branches and are not counted.
fn trace_empty_search(b: &mut Battle, u: UId) {
    if b.has_hook("emptySearch") {
        let mut ctx = Ctx { unit: Some(u), ..Default::default() };
        b.emit("emptySearch", &mut ctx);
    }
}

pub(super) fn trace_lock(b: &mut Battle, attacker: UId, targets: &[UId], ticks: u64) {
    if !b.has_hook("windupStart") { return; }
    let mut ctx = Ctx { attacker: Some(attacker), targets: targets.to_vec(), ..Default::default() };
    ctx.extra.insert("ticks".into(), ticks.into());
    b.emit("windupStart", &mut ctx);
}

// OnAttack events from the PRTS battle clips, in 30 Hz frames. Converting
// authored frames to combat ticks is experimental; it never adds a second
// delay to an Incantation Medic's damage-triggered healing.
fn medical_frames(skill: &str, active: bool, aspd: f64, interval: f64) -> u64 {
    let frames = match (skill, active) {
        ("skchr_bldsk_1", _) => 15.,
        ("skchr_amiya3_2", false) => 23.,
        ("skchr_amiya3_2", true) => 19.,
        ("skchr_monstr_3", false) => 17.,
        _ => return 0,
    };
    scaled_frames(frames, aspd, interval)
}

fn scaled_frames(frames: f64, aspd: f64, interval: f64) -> u64 {
    let ticks = (frames * 100. / aspd.max(1.)).round() as u64;
    ticks.min(((interval * 30.).round() as u64).saturating_sub(1))
}

// Single OnAttack offsets from PRTS default front/back animations. Only
// use actions which agree in both directions. Playback scaling and
// interruption policy are independent experimental switches.
fn ally_event(skill: &str, active: bool) -> f64 {
    match (skill, active) {
        ("skchr_archet_1", _) => 17.,
        ("skchr_heyak_1", _) => 12.,
        ("skchr_caledo_2", _) => 13.,
        _ => 0.,
    }
}

#[test]
fn ally_animation_offsets_do_not_add_to_the_attack_period() {
    let base = ally_event("skchr_archet_1", false);
    assert_eq!(scaled_frames(base, 100., 1.), 17);
    assert_eq!(scaled_frames(base, 200., 0.5), 9);
    assert_eq!(scaled_frames(base, 100., 0.2), 5);
    assert_eq!(ally_event("skchr_meteo_1", true), 0.);
    assert_eq!(ally_event("skchr_heyak_1", true), 12.);
}

// Front and back OnAttack timestamps from the default PRTS skeletons.
// Keep the hit event within the existing attack period. An attack that was
// committed earlier keeps its target even if priorities change en route.
fn contact_frames(skill: &str, active: bool, lee: bool, astesi: bool, silver: bool) -> Option<f64> {
    match skill {
        "skchr_lmlee_3" if lee => Some(if active { 1. } else { 14. }),
        "skchr_astesi_2" if astesi => Some(16.),
        "skchr_svash2_3" if silver && active => Some(15.),
        _ => None,
    }
}

#[test]
fn contact_animation_events() {
    let frames = |s, on| contact_frames(s, on, true, true, true);
    assert_eq!(frames("skchr_lmlee_3", false), Some(14.));
    assert_eq!(frames("skchr_lmlee_3", true), Some(1.));
    assert_eq!(frames("skchr_astesi_2", true), Some(16.));
    assert_eq!(frames("skchr_svash2_3", true), Some(15.));
    assert_eq!(frames("skchr_svash2_3", false), None);
    assert_eq!(contact_frames("skchr_lmlee_3", true, false, false, false), None);
}

fn same_target(b: &Battle, t: UId, seq: u64) -> bool {
    let x = &b.units[t];
    x.alive && x.deployed && !x.hidden && x.deploy_seq == seq
}

fn release_windup(b: &mut Battle, u: UId, prof: &Profile, cast: &AllyWindup) {
    let mut live: Vec<_> = cast.targets.iter().filter_map(|&(t, seq)| same_target(b, t, seq).then_some(t)).collect();
    // Test loss of range after lock separately from loss of a deployment.
    if prof.projectile == "svash2_line" && crate::calibration::full() && live.len() == 1 {
        let keys = b.units[u].range_keys.clone();
        if !b.enemies_in_keys(&keys, Some(u), Some(prof.rule())).contains(&live[0]) {
            live = acquire_targets(b, u, prof);
        }
    }
    if !live.is_empty() {
        perform_attack(b, u, prof, live, false);
    } else if cast.skill && b.units[u].skill.as_ref().is_some_and(|s| s.pending) {
        b.skill_end(u, "targetLost");
    }
}

// Isolate same-tick order. Do not defer the projectile of a damage dealer
// or charge an extra frame for a direct heal.
pub fn settle_direct_heals(b: &mut Battle) {
    for i in 0..b.ally_units.len() {
        if b.end_req.is_some() { break; }
        let u = b.ally_units[i];
        if !b.units[u].windup.as_ref().is_some_and(|c| c.due <= b.tick_count) { continue; }
        let cast = b.units[u].windup.take().unwrap();
        let x = &mut b.units[u];
        if x.deploy_seq != cast.deployment || !x.can_act() || x.profile.is_none() { continue; }
        let prof = effective_profile(b, u);
        if cast.skill == prof.is_skill && prof.heal.is_some() && prof.dmg_type == "heal"
            && !prof.no_attack && !b.units[u].s().flags.has("disarm") {
            release_windup(b, u, &prof, &cast);
        }
    }
}

pub fn attack_countdown(cd: f64, dt: f64) -> f64 { let l = cd - dt; if l > 1e-9 { l } else { 0.0 } }

fn attack_period(b: &Battle, seconds: f64) -> f64 {
    if b.kind == "normal" && crate::calibration::full() {
        super::period_on_grid(seconds, b.dt)
    } else { seconds }
}

// These controls only apply to direct heals with a recorded windup.
// Keep their cooldown, effect frame and target-loss policy independent.
fn direct_heal_period(raw: f64, normal: f64, dt: f64, ceil: bool, next: bool) -> f64 {
    let period = if ceil { (raw * 30. - 1e-9).ceil().max(1.) * dt } else { normal };
    period + if next { dt } else { 0. }
}

#[test]
fn direct_heal_period_separates_rounding_from_recheck() {
    let dt = 1. / 30.;
    let raw = 2.85 * 100. / 111.;
    for (ceil, next, n) in [(false, false, 77.), (true, false, 78.),
                            (false, true, 78.), (true, true, 79.)] {
        let actual = direct_heal_period(raw, 77. * dt, dt, ceil, next);
        assert!((actual - n * dt).abs() < 1e-9);
    }
    assert_eq!(direct_heal_period(2., 2., dt, true, false), 2.);
}

// Cooldown starts at acquisition, independently of the animation marker.
// The period experiment replaces the interval, never adds a second cycle.
fn record_heal_period(b: &mut Battle, u: UId, prof: &Profile, targets: &[UId],
                      due: u64, interval: f64, adjust: bool) {

    if b.kind != "normal" || prof.heal.is_none() || prof.dmg_type != "heal" { return; }
    if adjust {
        b.units[u].atk_cd = direct_heal_period(interval, b.units[u].atk_cd, b.dt,
                                              crate::calibration::full(), false);
    }
    if b.has_hook("healClock") {
        let targets = b.units[u].ally_swing.as_ref()
            .map_or_else(|| targets.to_vec(), |s| s.target_ids());
        let aspd = b.units[u].s().aspd;
        let mut c = Ctx { source: Some(u), target: targets.first().copied(),
            amount: due as f64, value: serde_json::json!([aspd, interval, b.units[u].atk_cd / b.dt]),
            targets, ..Default::default() };
        b.emit("healClock", &mut c);
    }
}

#[inline(never)] pub fn update_ally(b: &mut Battle, u: UId, dt: f64) {
    if b.units[u].atk_cd > 0.0 && (b.units[u].can_act() || super::windup::controlled(&mut b.units[u])) {
        b.units[u].atk_cd = attack_countdown(b.units[u].atk_cd, dt);
    }
    if !b.units[u].blocking.is_empty() { enforce_block_capacity(b, u); }
    if !b.units[u].can_act() || b.units[u].profile.is_none() {
        if b.units[u].windup.as_ref().is_some_and(|w| w.skill && w.deployment == b.units[u].deploy_seq)
            && b.units[u].skill.as_ref().is_some_and(|s| s.pending) {
            b.skill_end(u, "interrupted");
        }
        super::windup::cancel(&mut b.units[u]);
        b.units[u].windup = None;
        return;
    }
    if b.range_changed(u) { b.refresh_range(u); }
    let mut prof = effective_profile(b, u);
    if let Some(cast) = b.units[u].windup.take() {
        if cast.deployment == b.units[u].deploy_seq && cast.skill == prof.is_skill
            && !prof.no_attack && !b.units[u].s().flags.has("disarm") {

            if (b.kind == "normal" && crate::calibration::full()
                && !cast.targets.iter().any(|&(t, seq)| same_target(b, t, seq))) {
                if prof.heal.is_some() && prof.dmg_type == "heal" {
                    let hold = crate::calibration::full() && b.tick_count < cast.due;
                    if b.has_hook("healLoss") {
                        let mut c = Ctx { source: Some(u), target: cast.targets.first().map(|t| t.0),
                            amount: cast.due as f64, value: serde_json::json!([hold, b.units[u].atk_cd]),
                            ..Default::default() };
                        b.emit("healLoss", &mut c);
                    }
                    if hold {
                        b.units[u].windup = Some(cast);
                        return;
                    }
                }
                // Ordinary swings can restart when every locked target is
                // gone. Instant attack skills already spent their charge.
                if cast.skill && b.units[u].skill.as_ref().is_some_and(|s| s.pending) {
                    b.skill_end(u, "targetLost");
                    return;
                }
                b.units[u].atk_cd = 0.;
            } else if b.tick_count < cast.due {
                b.units[u].windup = Some(cast);
                return;
            } else {
                release_windup(b, u, &prof, &cast);
                return;
            }
        } else if cast.deployment == b.units[u].deploy_seq && cast.skill
            && b.units[u].skill.as_ref().is_some_and(|s| s.pending) {
            b.skill_end(u, "interrupted");
            return;
        }
    }
    if super::windup::blocked(&mut b.units[u], &prof) { super::windup::cancel(&mut b.units[u]); return; }
    if b.units[u].ally_swing.is_some() {
        if !super::windup::resolve(b, u) || b.units[u].atk_cd > 0.0 || !b.units[u].can_act() { return; }
        prof = effective_profile(b, u);
        if super::windup::blocked(&mut b.units[u], &prof) { return; }
    }
    if b.time + 1e-9 < b.units[u].attack_ready_at { return; }
    if b.units[u].atk_cd > 0.0 { return; }
    if let Some(ca) = prof.can_attack.clone() {
        if !ca(b, u) { if prof.store_energy.is_some() { b.units[u].mem.insert("_hadTarget".into(), false.into()); store_energy(b, u, &prof); } return; }
    }
    let mut targets = acquire_targets(b, u, &prof);
    // a DEFAULT charged heal can replace this attack with an eligible ally even when no enemy exists (#406)
    if targets.is_empty() && b.skill_trigger_allies(u) && b.skill_on_about_to_attack(u) {
        if b.units[u].skill.as_ref().is_some_and(|s| s.cast.is_some() || s.holds_attack(b.time)) { return; }
        prof = effective_profile(b, u);
        if prof.no_attack || !b.units[u].alive { return; }
        targets = acquire_targets(b, u, &prof);
    }
    else if targets.is_empty() { let c = committed_attack_targets(b, u, &prof); if !c.is_empty() { targets = c; } }
    if targets.is_empty() {
        trace_empty_search(b, u);
        // Independent idle-search probe. Leave successful heal cycles and
        // loss of a locked target under their existing controls.
        if b.kind == "normal" && crate::calibration::full()
            && prof.heal.is_some() && prof.dmg_type == "heal" {
            b.units[u].atk_cd = 6. * b.dt;
        }
        b.units[u].mem.insert("_hadTarget".into(), false.into());
        store_energy(b, u, &prof);
        return;
    }
    b.units[u].mem.insert("_hadTarget".into(), true.into());
    if b.units[u].skill.is_some() && b.skill_on_about_to_attack(u) {
        // a cast clip replaces this attack: the unit attacks when the clip has ended
        if b.units[u].skill.as_ref().is_some_and(|s| s.cast.is_some() || s.holds_attack(b.time)) { return; }
        prof = effective_profile(b, u);
        if prof.no_attack || !b.units[u].alive { return; }
        targets = acquire_targets(b, u, &prof);
        if targets.is_empty() {
            trace_empty_search(b, u);
            store_energy(b, u, &prof);
            return;
        }
    }

    if b.kind == "normal" && crate::calibration::full() && b.units[u].kind == Kind::Op {
        let stats = b.units[u].s();
        let (aspd, interval) = (stats.aspd, stats.interval);
        let skill = b.units[u].skill.as_ref().map_or("", |s| s.id.as_str());
        let active = b.units[u].skill.as_ref().is_some_and(|s| s.active);
        let frames = contact_frames(skill, active, true, true, true)
            .unwrap_or_else(|| ally_event(skill, prof.is_skill));
        let ticks = if frames > 0. {
            scaled_frames(frames, aspd, interval)
        } else if skill == "skchr_amiya3_2" && prof.is_skill {
            super::windup::ticks([48, 19], interval, b.dt)
        } else if skill == "skchr_amiya3_2" {
            medical_frames(skill, false, aspd, interval)
        } else { 0 };
        if ticks > 0 {
            trace_lock(b, u, &targets, ticks);
            b.units[u].windup = Some(Box::new(AllyWindup {
                due: b.tick_count + ticks, deployment: b.units[u].deploy_seq, skill: prof.is_skill,
                targets: targets.iter().map(|&t| (t, b.units[t].deploy_seq)).collect(),
            }));
            b.units[u].atk_cd = attack_period(b, interval);
            record_heal_period(b, u, &prof, &targets, b.tick_count + ticks, interval, true);
            return;
        }
    }
    // A calibration override returns above. Each attack uses exactly one event clock.
    super::windup::start(b, u, prof.clone(), targets);
    let iv = b.units[u].s().interval;
    b.units[u].atk_cd = crate::jsmath::max(b.units[u].atk_cd, attack_period(b, iv));
    if prof.heal.is_some() && prof.dmg_type == "heal" {
        if let Some(swing) = &b.units[u].ally_swing {
            let due = swing.due();
            record_heal_period(b, u, &prof, &[], due, iv, crate::calibration::full());
        }
    }
}
fn store_energy(b: &mut Battle, u: UId, prof: &Profile) {
    if let Some(f) = prof.store_energy.clone() {
        if f(b, u) {
            let iv = b.units[u].s().interval;
            let period = attack_period(b, iv);
            b.units[u].atk_cd = crate::jsmath::max(b.units[u].atk_cd, period);
        }
    }
}
/// enforceBlockCapacity(b, u)
pub fn enforce_block_capacity(b: &mut Battle, u: UId) {
    let cap = if b.units[u].alive && b.units[u].deployed { b.units[u].s().block_cnt } else { 0.0 };
    let mut used = b.units[u].blocking.iter().fold(0.0, |a, &e| a + b.units[e].block_weight);
    while used > cap && !b.units[u].blocking.is_empty() {
        let e = b.units[u].blocking.pop().unwrap();
        if b.units[e].blocked_by == Some(u) { b.units[e].blocked_by = None; b.block_ended(e, u); }
        used -= b.units[e].block_weight;
    }
}
/// noteAttackCommit(b, dt)
#[inline(never)] pub fn note_attack_commit(b: &mut Battle, dt: f64) {
    b.attack_commit = None;
    let mut map: Option<Vec<(u32, Vec<UId>)>> = None;
    for i in 0..b.ally_units.len() {
        let u = b.ally_units[i];
        if !b.units[u].alive || !b.units[u].deployed || !b.units[u].can_act() || b.units[u].profile.is_none() { continue; }
        if b.units[u].s().flags.has("disarm") { continue; }
        if b.units[u].ally_swing.is_some() || b.units[u].atk_cd > dt + 1e-9 { continue; }
        if b.units[u].atk_cd <= 0.0 && b.units[u].mem.get("_hadTarget").and_then(|x| x.as_bool()) == Some(false) { continue; }
        let prof = effective_profile(b, u);
        if prof.no_attack || (prof.no_attack_unless_skill && !b.units[u].skill.as_ref().map(|s| s.active).unwrap_or(false)) { continue; }
        if prof.heal.is_some() && prof.dmg_type == "heal" { continue; }
        if prof.all_in_range || prof.range_aoe { continue; }
        if let Some(ca) = prof.can_attack.clone() { if !ca(b, u) { continue; } }
        let t = acquire_targets(b, u, &prof);
        if t.is_empty() { continue; }
        let id = b.units[u].id;
        let live: Vec<UId> = t.into_iter().filter(|&x| b.units[x].alive).collect();
        map.get_or_insert_with(Vec::new).push((id, live));
    }
    b.attack_commit = map;
}
fn committed_attack_targets(b: &mut Battle, u: UId, prof: &Profile) -> Vec<UId> {
    if prof.range_aoe || prof.all_in_range || (prof.heal.is_some() && prof.dmg_type == "heal") { return vec![]; }
    let id = b.units[u].id;
    let raw = match b.attack_commit.as_ref().and_then(|m| m.iter().find(|x| x.0 == id).map(|x| x.1.clone())) { Some(r) if !r.is_empty() => r, _ => return vec![] };
    let mut out = vec![];
    for t in raw { if b.can_target_enemy(Some(u), t, Some(prof.rule())) && !prof.skip_enemy.clone().map(|f| f(b, t)).unwrap_or(false) { out.push(t); } }
    out
}
/// acquireTargets(b, u, prof)
pub fn acquire_targets(b: &mut Battle, u: UId, prof: &Profile) -> Vec<UId> {
    if let (Some(h), true) = (&prof.heal, prof.dmg_type == "heal") {
        let keys = b.units[u].range_keys.clone();
        let mut cands = b.injured_allies_in_keys(&keys, u, h.element_heal_ratio.map(|x| x != 0.0).unwrap_or(false));
        if h.hp_at_most > 0.0 { cands.retain(|&a| b.units[a].hp_ratio() <= h.hp_at_most + 1e-9); }
        if cands.is_empty() { return cands; }
        let mut n = if h.mode == "multi" { crate::jsmath::max(1.0, if h.count != 0.0 { h.count } else { 3.0 }) } else { 1.0 };
        if prof.max_targets > n { n = prof.max_targets.floor(); }
        let extra = crate::jsmath::max(0.0, b.units[u].s().max_targets.floor());
        let take = (n + extra) as usize;
        // Optional early selection can only promote an already valid ally.
        if b.has_hook("reserveHealTarget") {
            let mut ctx = Ctx { unit: Some(u), ..Default::default() };
            b.emit("reserveHealTarget", &mut ctx);
            if let Some(i) = cands.iter().position(|&a| Some(a) == ctx.target) {
                cands[..=i].rotate_right(1);
            }
        }
        if b.has_hook("healSearch") {
            let mut ctx = Ctx { unit: Some(u), targets: cands.clone(), amount: take as f64, ..Default::default() };
            b.emit("healSearch", &mut ctx);
        }
        cands.truncate(take);
        return cands;
    }
    if let Some(mut bl) = super::content::lethania::birth_local_targets(b, u) {
        b.sort_enemy_targets(u, &mut bl, prof.priority.as_deref());
        let n = crate::jsmath::max(1.0, target_count(b, u, prof) as f64) as usize;
        bl.truncate(n); return bl;
    }
    if prof.fortress { todo!("fortress targeting"); }
    let rule = Some(prof.rule());
    let mut cands = if let Some(r) = prof.attack_range_radius.filter(|x| x.is_finite()) { let (x, y) = (b.units[u].x, b.units[u].y); super::content::lethania::foes_in_collider_radius(b, x, y, r).into_iter().filter(|&e| b.can_target_enemy(Some(u), e, rule)).collect() } else { let k = b.units[u].range_keys.clone(); b.enemies_in_keys(&k, Some(u), rule) };
    let ranged = crate::calibration::full()
        && b.units[u].kind == Kind::Op && b.units[u].def.op().position == "RANGED";
    if !ranged && !b.units[u].blocking.is_empty() && !prof.strict_attack_range {
        for e in b.blocked_targets(u, rule) { if !cands.contains(&e) { cands.push(e); } }
    }
    // canTargetEnemy(u, e, prof): the profile's own exclusion skipEnemy(e) (矩 / 嵯峨 kit trait) on every candidate
    if let Some(f) = prof.skip_enemy.clone() { cands = cands.into_iter().filter(|&e| !f(b, e)).collect(); }
    // an ally target (Battle.setAllyTarget: 白铁's 铁钳号·原型机, an enemy-camp summon with 嘲讽等级 −2) after every enemy
    if b.mem_bits & 1 != 0 {
        let extra = { let k = b.units[u].range_keys.clone(); b.ally_targets_in_keys(&k, u) };
        if !extra.is_empty() {
            if prof.all_in_range { cands.extend(extra); return cands; }
            b.sort_enemy_targets(u, &mut cands, prof.priority.as_deref());
            cands.extend(extra);
            let n = target_count(b, u, prof);
            if n < cands.len() { cands.truncate(n); }
            return cands;
        }
    }
    if cands.is_empty() { return cands; }
    if prof.all_in_range { return cands; }
    let n = target_count(b, u, prof);
    b.sort_enemy_targets(u, &mut cands, prof.priority.as_deref());
    if n >= cands.len() { cands } else { cands.truncate(n); cands }
}
fn target_count(b: &mut Battle, u: UId, prof: &Profile) -> usize {
    let base = if prof.hit_all_blocked { crate::jsmath::max(1.0, b.units[u].s().block_cnt.floor()) } else if prof.max_targets != 0.0 { prof.max_targets } else { 1.0 };
    crate::jsmath::max(1.0, (base + b.units[u].s().max_targets).floor()) as usize
}

// Timing probe for Lee S3. The animation event still owns the push and
// attack recovery. The separate primary hit may be a visual delay only.
fn lee_impact_ticks(b: &mut Battle, u: UId) -> u64 {

    if !crate::calibration::full() || b.kind != "normal"
        || !b.units[u].skill.as_ref().is_some_and(|s| s.active && s.id == "skchr_lmlee_3") {
        return 0;
    }
    let s = b.units[u].s();
    scaled_frames(10., s.aspd, s.interval)
}

fn delay_lee_hit(b: &mut Battle, u: UId, t: UId, prof: &Profile, info: HitInfo, ticks: u64) {
    use super::hooks::Owner;
    let (seq, target_seq) = (b.units[u].deploy_seq, b.units[t].deploy_seq);
    let start = b.tick_count;
    let profile = prof.clone();
    b.after(ticks as f64 * b.dt, std::rc::Rc::new(move |b, _| {
        if !same_target(b, u, seq) { return; }
        let live = same_target(b, t, target_seq);
        if b.has_hook("leeImpact") {
            let mut c = Ctx { source: Some(u), target: Some(t), amount: info.attack_id as f64,
                value: serde_json::json!([start, ticks, live]), ..Default::default() };
            b.emit("leeImpact", &mut c);
        }
        if live {
            let (x, y) = (b.units[t].x, b.units[t].y);
            resolve_hit(b, u, &profile, Some(t), &info, x, y);
        }
    }), Owner::Unit(u), false);
}

/// performAttack(b, u, prof, targets, opts)
pub fn perform_attack(b: &mut Battle, u: UId, prof: &Profile, mut targets: Vec<UId>, no_ammo: bool) {
    let is_skill = prof.is_skill;
    // the attack's profile is the unit's own object (effectiveProfile without overrides): a projectile reads it at hit
    let base_pid = b.units[u].profile.as_ref().filter(|bp| std::ptr::eq(&***bp, prof)).map(|bp| bp.pid);
    let mut owned: Option<Profile> = None;
    if b.has_hook("beforeAttack") {
        let mut c = Ctx { attacker: Some(u), targets: targets.clone(), is_skill, ..Default::default() };
        // (ctx.profile: the fields kits read; `profileIsBase` = ctx.profile === unit.profile)
        c.extra.insert("splashRadius".into(), prof.splash_radius.into());
        let is_base = b.units[u].profile.as_ref().map(|p| std::ptr::eq(&**p, prof)).unwrap_or(false);
        c.extra.insert("profileIsBase".into(), is_base.into());
        b.emit("beforeAttack", &mut c);
        // a kit that set ctx.profile.healScale on this attack's (skill) profile (流明 S3)
        if let Some(hs) = c.extra.get("healScale").and_then(|x| x.as_f64()) { let mut p = prof.clone(); p.heal_scale = Some(hs); owned = Some(p); }
        if let Some(ov) = c.attack_override {
            ov.apply_skill(owned.get_or_insert_with(|| prof.clone()));
        }
        targets = c.targets.into_iter().filter(|&t| b.units[t].alive).collect();
        if targets.is_empty() || !b.units[u].alive { return; }
    }
    // Ho'olheyak S1 counts missiles fired. A later cast cannot change the
    // lift eligibility of a projectile that is still in flight.
    if is_skill && targets.len() == 1 && b.units[u].kind == Kind::Op
        && b.units[u].def.op().skill.as_ref().is_some_and(|s| s.id == "skchr_heyak_1")
    {
        owned.get_or_insert_with(|| prof.clone()).tags.push("heyak:single".into());
    }
    let prof: &Profile = owned.as_ref().unwrap_or(prof);
    b.units[u].last_attack_at = b.time;
    b.units[u].ustats.attacks += 1.0;
    b.attack_seq += 1;
    let attack_id = b.attack_seq;
    let is_heal = prof.heal.is_some() && prof.dmg_type == "heal";
    if !is_heal && b.units[u].side == Side::Ally && !crate::jsv::truthy(b.units[u].mem.get("engaged")) && targets.iter().any(|&t| b.units[t].side == Side::Enemy) { b.units[u].mem.insert("engaged".into(), true.into()); }
    let ranged = !prof.fortress_melee && prof.attack == "ranged" && prof.projectile != "none" && prof.projectile != "beam";
    let energy = match prof.release_energy.clone() { Some(f) if !is_heal => f(b, u), _ => 0.0 };
    let amiya_s2 = b.kind == "normal" && is_skill
        && b.units[u].skill.as_ref().is_some_and(|s| s.id == "skchr_amiya3_2" && s.active);
    let direct = amiya_s2 && crate::calibration::full();
    let lee_delay = lee_impact_ticks(b, u);
    for (i, &t) in targets.iter().enumerate() {
        if is_heal {
            // The kit launches its own chain from the attack event. Attack
            // recovery and ammo still execute once at release below.
            if !super::content::kits::mon3tr::flying_heal(b, u, t) {
                do_heal(b, u, prof, t);
            }
            continue;
        }
        let info = HitInfo { is_skill, index: i, attack_id, fortress_melee: prof.fortress_melee, energy: if i == 0 { energy } else { 0.0 } };
        // foe = t.side === 'enemy' || b.isAllyTarget(t); an ally that is no registered ally target (暴躁铁皮 S1's swing) is hit
        // at once (resolveHit), never by a projectile
        let foe = b.units[t].side == Side::Enemy || b.is_ally_target(t);
        if lee_delay > 0 && i == 0 && foe {
            delay_lee_hit(b, u, t, prof, info, lee_delay);
        } else if foe && prof.projectile == "svash2_line" {
            // One attack, one path. Acquisition range limits the aim point,
            // not subsequent collisions along the path.
            if i == 0 { silver_path(b, u, prof, t, info); }
        } else if ranged && foe && prof.projectile == "boomerang" { throw_boomerang(b, u, std::rc::Rc::new(prof.clone()), t, info); }
        else if ranged && foe && !direct {
            let mut speed = super::projectiles::speed_of(&prof.projectile);

            let p2 = std::rc::Rc::new(prof.clone());
            let live = if owned.is_none() { base_pid } else { None };
            let hit_dead = prof.splash_radius > 0.0;
            let shot = super::projectiles::ProjSpec { from: u, target: t, speed, source: Some(u), hit_dead, from_xy: None, visual: proj_visual(&prof.projectile),
                on_hit: std::rc::Rc::new(move |bt: &mut Battle, tgt: Option<UId>, x: f64, y: f64| {
                    match live.and_then(|pid| bt.units[u].profile.clone().filter(|c| c.pid == pid)) { Some(cur) => resolve_hit(bt, u, &cur, tgt, &info, x, y), None => resolve_hit(bt, u, &p2, tgt, &info, x, y) }
                }) };
            // Test the phase of ordinary operator shots, never custom
            // projectiles, chain heals, enemy attacks or direct spells.
            {
                b.add_projectile(shot);
            }
        } else { let (x, y) = (b.units[t].x, b.units[t].y); resolve_hit(b, u, prof, Some(t), &info, x, y); }
    }
    if b.has_hook("attack") { let mut c = Ctx { attacker: Some(u), targets: targets.clone(), is_skill, ..Default::default() }; b.emit("attack", &mut c); }
    if b.units[u].skill.is_some() { b.skill_on_attack_performed(u, &targets, is_skill, no_ammo); }
    if let Some(f) = prof.after_attack.clone() { b.safe("profile.afterAttack", |bt| f(bt, u)); }
}
/// throwBoomerang(b, u, prof, t, info): out at the boomerang speed, the hit on arrival, then back at 3.75 tiles/s
fn throw_boomerang(b: &mut Battle, u: UId, prof: std::rc::Rc<Profile>, t: UId, info: HitInfo) {
    use std::rc::Rc;
    let seq = b.units[u].deploy_seq;
    b.units[u].boomerangs_out += 1.0;
    let home: Rc<dyn Fn(&Battle) -> bool> = Rc::new(move |bt: &Battle| bt.units[u].alive && bt.units[u].deployed && bt.units[u].deploy_seq == seq);
    let sent = Rc::new(std::cell::Cell::new(false));
    let h1 = home.clone();
    let come_back: Rc<dyn Fn(&mut Battle, f64, f64)> = Rc::new(move |bt: &mut Battle, x: f64, y: f64| {
        if sent.get() || !h1(bt) { return; }
        sent.set(true);
        let h2 = h1.clone();
        bt.add_projectile(super::projectiles::ProjSpec { from: u, from_xy: Some((x, y)), target: u, speed: 3.75, source: Some(u), hit_dead: true, visual: "boomerangReturn",
            on_hit: Rc::new(move |b2: &mut Battle, _t: Option<UId>, rx: f64, ry: f64| {
                if !h2(b2) || !(b2.units[u].boomerangs_out > 0.0) { return; }
                b2.units[u].boomerangs_out -= 1.0;
                if b2.has_hook("boomerangCaught") {
                    let mut c = Ctx { unit: Some(u), is_skill: info.is_skill, ..Default::default() };
                    c.extra.insert("attackId".into(), info.attack_id.into()); c.extra.insert("x".into(), rx.into()); c.extra.insert("y".into(), ry.into());
                    b2.emit("boomerangCaught", &mut c);
                }
            }) });
    });
    let speed = super::projectiles::speed_of("boomerang");
    b.add_projectile(super::projectiles::ProjSpec { from: u, from_xy: None, target: t, speed, source: Some(u), hit_dead: true, visual: "boomerang",
        on_hit: Rc::new(move |bt: &mut Battle, tgt: Option<UId>, x: f64, y: f64| {
            if tgt.is_some() || prof.splash_radius > 0.0 { resolve_hit(bt, u, &prof, tgt, &info, x, y); }
            if !home(bt) { return; }
            if let Some(f) = prof.boomerang_onward.clone() {
                let p2 = prof.clone();
                let ctx = super::professions::BoomCtx { unit: u, target: tgt, x, y, attack_id: info.attack_id, is_skill: info.is_skill, home: home.clone(), come_back: come_back.clone(),
                    hit: Rc::new(move |b2: &mut Battle, t2: Option<UId>, x2: f64, y2: f64| resolve_hit(b2, u, &p2, t2, &info, x2, y2)), profile: prof.clone() };
                f(bt, &ctx);
                return;
            }
            come_back(bt, x, y);
        }) });
}
fn silver_direction(dir: crate::game::Dir, dx: f64, dy: f64, distance: f64, near: f64) -> (f64, f64) {
    if distance >= near { return (dx / distance, dy / distance); }
    let (row, col) = dir.vec();
    (f64::from(col), f64::from(row))
}

#[test]
fn close_target_follows_board_axes() {
    use crate::game::Dir::*;
    for (dir, want) in [(Up, (0., 1.)), (Down, (0., -1.)), (Left, (-1., 0.)), (Right, (1., 0.))] {
        assert_eq!(silver_direction(dir, 0., 0., 0., 0.5), want);
        assert_eq!(silver_direction(dir, 0.4, -0.3, 0.5, 0.5), (0.8, -0.6));
    }
}

// PRTS 凛御银灰 / 变革已至. The near-target fallback distance is
// undocumented; use the edge of the caster's tile as a calibration hypothesis.
fn silver_path(b: &mut Battle, u: UId, prof: &Profile, main: UId, info: HitInfo) {
    const SPEED: f64 = 10.0;
    const DURATION: f64 = 0.3;
    // Independent sensitivity probes. Neither the visual launch point
    // nor the fallback distance is a measured ground-plane coordinate.
    let offset = if crate::calibration::full() { 0.2 } else { 0. };
    let near = if crate::calibration::full() { 0.1 } else { 0.5 };
    let (x, y) = (b.units[u].x, b.units[u].y + offset);
    let (dx, dy) = (b.units[main].x - x, b.units[main].y - y);
    let d = hypot(dx, dy);
    let aim_at_target = d >= near;
    let (vx, vy) = silver_direction(b.units[u].dir, dx, dy, d, near);
    let to = (x + vx * SPEED * DURATION, y + vy * SPEED * DURATION);
    // Record the main target before this projectile moves. Impact coordinates
    // alone cannot distinguish a forward fallback from an aligned target.
    if b.has_hook("pathAim") {
        let mut ev = Ctx { source: Some(u), target: Some(main), amount: info.attack_id as f64,
            value: serde_json::json!([[x, y], [b.units[main].x, b.units[main].y],
                [vx, vy], d, !aim_at_target, to]), ..Default::default() };
        b.emit("pathAim", &mut ev);
    }
    let mut prof = prof.clone();
    // Only S3's fragile application is moved. The damage resolver must not
    // invoke it again after the hit in this independent order control.
    let mark = if crate::calibration::full() { prof.skill_on_each_hit.take() } else { None };
    let seen = std::cell::RefCell::new(Vec::new());
    let seq = b.add_point_projectile(u, to, SPEED, Some(u), "piercing",
        std::rc::Rc::new(move |bt, _, px, py| {
            let mut rule = prof.rule();
            rule.can_hit_fly = true;
            let mut seen = seen.borrow_mut();
            let mut victims = Vec::new();
            for i in 0..bt.enemies.len() {
                let e = bt.enemies[i];
                let target = &bt.units[e];
                let padding = if target.hit_area.is_none() { 0.1 } else { 0. };
                if !seen.contains(&e) && super::body::body_in_radius(target, px, py, 0.8 + padding)
                    && bt.can_target_enemy(Some(u), e, Some(rule)) {
                    victims.push(e);
                }
            }
            for e in victims {
                let mut hit = info;
                hit.index = seen.len();
                if hit.index > 0 { hit.energy = 0.; }
                seen.push(e);
                if bt.has_hook("pathImpact") {
                    let mut ev = Ctx { source: Some(u), target: Some(e), amount: hit.attack_id as f64,
                        value: serde_json::json!([main, px, py, bt.units[e].x, bt.units[e].y]),
                        ..Default::default() };
                    bt.emit("pathImpact", &mut ev);
                }
                if let Some(f) = &mark {
                    let mut c = super::skills::SkillCtx { unit: u, target: Some(e), main: Some(main),
                        is_skill: hit.is_skill, attack_id: hit.attack_id, ..Default::default() };
                    bt.safe("svash2.applyFragile", |b| f(b, &mut c));
                }
                resolve_hit(bt, u, &prof, Some(e), &hit, px, py);
            }
        }));
    let p = b.projectiles.iter_mut().rev().find(|p| p.seq == seq).unwrap();
    p.y = y;
    p.pierces = true;
    p.max_age = DURATION;
}

#[derive(Clone, Copy)]
pub struct HitInfo { pub is_skill: bool, pub index: usize, pub attack_id: u64, pub fortress_melee: bool, pub energy: f64 }
fn proj_visual(p: &str) -> &'static str { match p { "none" => "none", "" => "", _ => "arrow" } }
/// resolveHit(b, u, prof, target, info, x, y)
pub fn resolve_hit(b: &mut Battle, u: UId, prof: &Profile, target: Option<UId>, info: &HitInfo, x: f64, y: f64) {
    let atk = b.units[u].s().atk;
    resolve_hit_with_atk(b, u, prof, target, info, x, y, atk);
}
/// Projectiles with useCachedAtkOnly retain the caster's ATK at launch.
pub(crate) fn resolve_hit_with_atk(b: &mut Battle, u: UId, prof: &Profile, target: Option<UId>,
        info: &HitInfo, mut x: f64, mut y: f64, atk: f64) {
    let scale = prof.atk_scale.unwrap_or(1.0) * b.units[u].s().atk_scale_mul;
    let mut dealt_total = 0.0;
    let base_type = if prof.dmg_type == "heal" || prof.dmg_type == "none" { "phys".to_string() } else { prof.dmg_type.clone() };
    let skill_mul = prof.skill_dmg_mul.unwrap_or(1.0);
    let has_each = prof.on_each_hit.is_some() || prof.skill_on_each_hit.is_some();
    let each = |b: &mut Battle, victim: UId, dealt: f64, kind: &'static str| {
        let hc = super::professions::EachHit { dealt, kind, main: target, attack_id: info.attack_id, is_skill: info.is_skill };
        if let Some(f) = prof.on_each_hit.clone() { b.safe("profile.onEachHit", |bt| f(bt, u, victim, &hc)); }
        if let Some(f) = prof.skill_on_each_hit.clone() { if b.units[u].skill.is_some() {
            let mut c = super::skills::SkillCtx { unit: u, target: Some(victim), dealt, kind: kind.into(), main: target, attack_id: info.attack_id, is_skill: info.is_skill, ..Default::default() };
            b.safe("skill.attack.onEachHit", |bt| f(bt, &mut c));
        } }
    };
    if let Some(t) = target.filter(|&t| b.units[t].alive) {
        let mut mul_t = skill_mul;
        if let Some(n) = prof.dmg_mul_num { if n.is_finite() { mul_t *= n; } }
        if let Some(f) = prof.dmg_mul.clone() { let m = f(b, u, t); if m.is_finite() { mul_t *= m; } }
        let funnel_mul = match prof.funnel_mul.clone() { Some(f) => f(b, u, t), None => 1.0 };
        // unreleased drones are additional damage on the caster's attack; funnelBodyHits 0 = drone-only
        let attached = prof.funnel_mul.is_some() && prof.funnel_body_hits != Some(0.0);
        if !attached { mul_t *= funnel_mul; }
        let hits = match prof.hits_fn.clone() { Some(f) => f(b, u, info), None => crate::jsmath::max(1.0, if prof.hits != 0.0 && !prof.hits.is_nan() { prof.hits } else { 1.0 }) };
        let hits = crate::jsmath::min(super::content::PLUGIN_TIMES_MAX, hits);
        let split = prof.hit_dmg_mul.filter(|x| x.is_finite() && *x > 0.0);
        let mut dealt_main = 0.0;
        if attached && info.index == 0 {
            let body = crate::jsmath::min(super::content::PLUGIN_TIMES_MAX, crate::jsmath::max(1.0, prof.funnel_body_hits.filter(|x| *x > 0.0).unwrap_or(1.0)));
            let mut h = 0.0;
            while h < body && b.units[t].alive {
                dealt_main += b.deal_damage(Some(u), t, DmgOpts { amount: atk * scale * mul_t, typ: base_type.clone(), is_attack: true, is_skill: info.is_skill, tags: prof.tags.clone(), attack_id: info.attack_id, ..Default::default() });
                h += 1.0;
            }
        }
        let mut h = 0.0;
        while h < hits && b.units[t].alive {
            let tags = if attached { let mut v = prof.tags.clone(); v.push("addition".into()); v.push("funnel".into()); v } else { prof.tags.clone() };
            let mut d = DmgOpts { amount: atk * scale * mul_t * if attached { funnel_mul } else { 1.0 }, typ: base_type.clone(), is_attack: !attached, is_skill: info.is_skill, tags, attack_id: info.attack_id, ..Default::default() };
            if let Some(s) = split { d.mul = Some(s); if h > 0.0 { d.no_sp = true; } }
            dealt_main += b.deal_damage(Some(u), t, d);
            h += 1.0;
        }
        dealt_total += dealt_main;
        if let Some(st) = prof.on_hit_status.clone() { if b.units[t].alive { b.apply_status(t, &st.key, super::status::StatusOpts { duration: Some(st.duration), source: Some(u), value: st.value, ..Default::default() }); } }
        if has_each { each(b, t, dealt_main, "main"); }
        x = b.units[t].x; y = b.units[t].y;
    }
    if prof.splash_radius > 0.0 && (!info.fortress_melee || prof.fortress_melee_splash) {
        let r = prof.splash_radius; let sc = prof.splash_scale;
        // Pepe S3 includes every other enemy she is blocking, even outside
        // the splash radius or in the air. Apply the hit once per target.
        let mut victims = b.foes_in_radius(x, y, r, true);
        let blocked_splash = info.is_skill && b.units[u].kind == Kind::Op
            && b.units[u].def.op().skill.as_ref().is_some_and(|s| s.id == "skchr_pepe_3");
        if blocked_splash {
            for &e in &b.units[u].blocking {
                if b.units[e].alive && !victims.contains(&e) { victims.push(e); }
            }
        }
        for e in victims {
            if Some(e) == target { continue; }
            let blocked = blocked_splash && b.units[u].blocking.contains(&e);
            if !blocked && b.units[e].is_flying() && (prof.ground_only || (!prof.can_hit_fly && !prof.splash_hits_fly)) { continue; }
            if b.units[e].s().flags.has("untargetable") { continue; }
            let d = b.deal_damage(Some(u), e, DmgOpts { amount: atk * scale * sc * skill_mul, typ: base_type.clone(), is_attack: true, is_splash: true, is_skill: info.is_skill, attack_id: info.attack_id, ..Default::default() });
            dealt_total += d;
            if has_each { each(b, e, d, "splash"); }
        }
    }
    if let (Some(ch), Some(t)) = (prof.chain.clone(), target) {
        let mut hit = vec![b.units[t].id];
        let mut prev = t;
        let n = crate::jsmath::max(1.0, if ch.count != 0.0 { ch.count } else { 3.0 }) as usize;
        for k in 1..n {
            let mut best: Option<UId> = None; let mut bd = f64::INFINITY;
            let (px, py) = (b.units[prev].x, b.units[prev].y);
            for e in b.enemies_in_radius(px, py, if ch.radius != 0.0 { ch.radius } else { 1.7 }, false) {
                if hit.contains(&b.units[e].id) || !b.can_target_enemy(Some(u), e, Some(prof.rule())) || prof.skip_enemy.clone().map(|f| f(b, e)).unwrap_or(false) { continue; }
                let d = hypot(b.units[e].x - px, b.units[e].y - py);
                if d < bd - 1e-9 || ((d - bd).abs() <= 1e-9 && best.map(|bb| b.units[e].spawn_seq < b.units[bb].spawn_seq).unwrap_or(false)) { bd = d; best = Some(e); }
            }
            let best = match best { Some(x) => x, None => break };
            hit.push(b.units[best].id);
            let d = b.deal_damage(Some(u), best, DmgOpts { amount: atk * scale * skill_mul * powi(1.0 - ch.falloff, k as f64), typ: base_type.clone(), is_attack: true, is_skill: info.is_skill, tags: vec!["chain".into()], attack_id: info.attack_id, ..Default::default() });
            dealt_total += d;
            if ch.sluggish != 0.0 && b.units[best].alive { b.apply_status(best, "sluggish", super::status::StatusOpts { duration: Some(ch.sluggish), source: Some(u), ..Default::default() }); }
            if has_each { each(b, best, d, "chain"); }
            prev = best;
        }
        if ch.sluggish != 0.0 && b.units[t].alive { b.apply_status(t, "sluggish", super::status::StatusOpts { duration: Some(ch.sluggish), source: Some(u), ..Default::default() }); }
    }
    if let Some(f) = prof.after_hit.clone() { b.safe("profile.afterHit", |bt| f(bt, u, target, dealt_total, x, y)); }
    if let Some(f) = prof.skill_on_hit.clone() { let mut c = super::skills::SkillCtx { unit: u, target, dealt: dealt_total, x, y, ..Default::default() }; b.safe("skill.attack.onHit", |bt| f(bt, &mut c)); }
    let on_hit = b.units[u].skill.as_ref().filter(|s| s.active).and_then(|s| s.spec().on_hit.clone());
    if let Some(f) = on_hit { let mut c = super::skills::SkillCtx { unit: u, target, dealt: dealt_total, x, y, ..Default::default() }; b.safe("skill.onHit", |bt| f(bt, &mut c)); }
}
/// chainHealNext(b, healer, prev, seen): the most injured ally next to `prev` (ties: the later aggroSeq)
pub fn chain_heal_next(b: &mut Battle, healer: UId, prev: UId, seen: &[u32]) -> Option<UId> {
    let through = b.units[healer].profile.as_ref().and_then(|p| p.heal_through.clone());
    let (r0, c0) = (b.units[prev].tile_r, b.units[prev].tile_c);
    let mut best: Option<UId> = None;
    for a in b.ally_units.clone() {
        { let x = &b.units[a]; if !x.alive || !x.deployed || x.hidden || x.kind == Kind::Device || seen.contains(&x.id) { continue; }
          if (x.tile_r - r0).abs() > 1 || (x.tile_c - c0).abs() > 1 { continue; } }
        if a != healer {
            let f = b.units[a].s().flags;
            if f.has("isolated") || (f.has("noHeal") && !through.as_ref().map(|t| t(b, healer, a)).unwrap_or(false)) || b.units[a].profile.as_ref().map(|p| p.no_heal).unwrap_or(false) { continue; }
        }
        let hr = b.units[a].hp_ratio();
        let better = match best { None => true, Some(bb) => { let br = b.units[bb].hp_ratio(); hr < br - 1e-12 || ((hr - br).abs() <= 1e-12 && b.units[a].aggro_seq > b.units[bb].aggro_seq) } };
        if better { best = Some(a); }
    }
    best
}
fn do_heal(b: &mut Battle, u: UId, prof: &Profile, t: UId) {
    let atk = b.units[u].s().atk;
    let scale = prof.atk_scale.unwrap_or(1.0) * prof.heal_scale.unwrap_or(1.0) * b.units[u].s().atk_scale_mul;
    let h = prof.heal.clone().unwrap_or(super::professions::Heal { mode: "single".into(), ..Default::default() });
    let mut amount = atk * scale;
    if let Some(fm) = h.far_mul { let dist = (b.units[t].tile_r - b.units[u].tile_r).abs().max((b.units[t].tile_c - b.units[u].tile_c).abs()) as f64; if fm != 0.0 && dist > h.near_dist.unwrap_or(2.0) { amount *= fm; } }
    if let Some(er) = h.element_heal_ratio.filter(|x| *x != 0.0 && !x.is_nan()) { b.heal_element(t, atk * er, None); }
    b.heal(u, t, amount, super::attack::HealOpts::default());
    if h.mode == "chain" {
        let mut seen = vec![b.units[t].id];
        let mut prev = t;
        let n = crate::jsmath::max(1.0, if h.count != 0.0 && !h.count.is_nan() { h.count } else { 3.0 }) as usize;
        for k in 1..n {
            let best = match chain_heal_next(b, u, prev, &seen) { Some(x) => x, None => break };
            seen.push(b.units[best].id);
            b.heal(u, best, amount * crate::detmath::powi(1.0 - h.falloff.unwrap_or(0.25), k as f64), super::attack::HealOpts::default());
            prev = best;
        }
    }
    let on_hit = b.units[u].skill.as_ref().filter(|s| s.active).and_then(|s| s.spec().on_hit.clone());
    if let Some(f) = on_hit { let mut c = super::skills::SkillCtx { unit: u, target: Some(t), heal: amount, x: b.units[t].x, y: b.units[t].y, ..Default::default() }; b.safe("skill.onHit", |bt| f(bt, &mut c)); }
}

// ---------------------------------------------------------------- enemy update
// Diagnostic boundary at the start of an enemy's update, before the
// single normal decrement. Never pay damage early or create a new swing.
fn committed_push_hit(left: f64, dt: f64, frames: u8) -> bool {
    frames != 0 && left >= 0.0 && left <= f64::from(frames) * dt + 1e-9
}

#[test]
fn push_impact_is_bounded_before_countdown() {
    let dt = super::TICK;
    assert!(!committed_push_hit(0., dt, 0));
    for n in 1..=3u8 {
        assert!(committed_push_hit(f64::from(n) * dt + 1e-12, dt, n));
        assert!(!committed_push_hit((f64::from(n) + 1.) * dt, dt, n));
    }
}

/// Opt-in cooldown experiment for normal attacks that change on block.
/// Only stancecancel can interrupt a wind-up. The inactive clock belongs to the actor,
/// never the target. Use the same countdown gate as the active attack.
fn update_stance(b: &mut Battle, e: UId, dt: f64, can_tick: bool) {

    let split = crate::calibration::full();
    let trace = b.has_hook("stanceChange");
    let actor = &mut b.units[e];
    let blocked = actor.blocked_by.is_some();
    let last = actor.mem.get("stanceBlocked").and_then(|v| v.as_bool());
    let mut other = actor.mem.get("stanceOther").and_then(|v| v.as_f64()).unwrap_or(0.);
    let changed = last.is_some_and(|previous| previous != blocked);
    let cancelled = changed && actor.swing && crate::calibration::full();
    let remaining = actor.atk_cd;
    if cancelled {
        // A different ability must acquire its own targets and wind-up.
        // Do not disturb already launched projectiles or post-hit cooldown.
        actor.swing = false;
        actor.swing_targets = None;
        actor.swing_deployment = None;
        actor.atk_cd = 0.;
        actor.mem.remove("swingPeriod");
        actor.mem.remove("contactSample");
    }
    let swap = !actor.swing && changed;
    if last.is_none() || swap {
        actor.mem.insert("stanceBlocked".into(), blocked.into());
    }
    let old = actor.atk_cd;
    if split && swap {
        std::mem::swap(&mut actor.atk_cd, &mut other);
    }
    // Separate control: a change of attack ability forgets the previous
    // cooldown. Do not reset on first contact state, a continuing windup
    // or a change of blocker within the same attack form.

    if split && (other > 0. || swap) {
        if can_tick { other = attack_countdown(other, dt); }
        actor.mem.insert("stanceOther".into(), other.into());
    }
    if swap && !blocked && crate::calibration::full() {
        let frames = super::attack_clips::get(&actor.def_id).end;
        if frames > 0 {
            actor.atk_stand_until = actor.atk_stand_until.max(b.time) + f64::from(frames) * dt;
        }
    }
    let (blocker, left, stand) = (actor.blocked_by, actor.atk_cd, actor.atk_stand_until);
    if trace && cancelled {
        let mut ev = Ctx { source: Some(e), target: blocker, amount: remaining / dt,
            value: blocked.into(), ..Default::default() };
        b.emit("stanceCancel", &mut ev);
    }
    if trace && swap {
        let mut log = Ctx { source: Some(e), target: blocker,
            amount: left / dt,
            value: serde_json::json!([blocked, old / dt, (stand - b.time).max(0.) / dt, split]),
            ..Default::default() };
        b.emit("stanceChange", &mut log);
    }
}

#[inline(never)] pub fn update_enemy(b: &mut Battle, e: UId, dt: f64) {
    if !b.units[e].alive { return; }
    if let Some(mut path) = b.units[e].route.motion.separation.take() {
        let actor = &mut b.units[e];
        if actor.blocked_by.is_some() && actor.unbalance_until <= b.time + 1e-9 && !actor.hidden {
            let ((x, y), more) = path.advance((actor.x, actor.y));
            actor.x = x;
            actor.y = y;
            actor.route.pts = None;
            if more { actor.route.motion.separation = Some(path); }
        }
    }
    // carried (passengers.js): pinned by the carrier, route and attacks frozen
    if let Some(carrier) = b.units[e].mem.get("carrier") {
        // Separate hypothesis: a transported unit cannot attack, but its
        // existing cooldown can elapse. Never grant an instant free attack.
        if b.kind == "normal" && crate::calibration::full()
            && carrier.as_u64().and_then(|i| b.units.get(i as usize))
                .is_some_and(|u| u.def_id == super::content::salt_cannon::SALT_CANNON)
            && b.units[e].atk_cd > 0. && !b.units[e].s().flags.has("stun") {
            b.units[e].atk_cd = attack_countdown(b.units[e].atk_cd, dt);
        }
        b.units[e].moving = false;
        return;
    }
    let stunned = b.units[e].s().flags.has("stun");
    if stunned || b.units[e].hidden || b.units[e].s().flags.has("fear") { b.cut_attack_stand(e); }
    if b.units[e].s().flags.has("levitate") && b.units[e].unbalance_until > b.time { b.units[e].unbalance_until = f64::NEG_INFINITY; }
    let unbalanced = b.time < b.units[e].unbalance_until - 1e-9;

    if b.kind == "normal" && (crate::calibration::full()
        || b.has_hook("stanceChange")) && b.units[e].mem.contains_key("dualSplash") {
        update_stance(b, e, dt, !stunned && !b.units[e].hidden);
    }
    let prev_cd = b.units[e].atk_cd;
    // Only test continuing a committed swing on an uninterrupted block.
    // A release, even if followed by re-contact, invalidates it.
    let mut hold = false;
    let mut carry = false;
    let mut finish = false;
    if unbalanced && b.units[e].swing && b.kind == "normal" {

        let t = b.units[e].blocked_by;
        let contact = t.is_some_and(|j| b.units[j].alive && b.units[j].deployed
            && !b.units[j].hidden && b.units[e].swing_targets.as_deref() == Some(&[j][..]));
        let flags = b.units[e].s().flags;
        let window = crate::calibration::push_window();
        let late = committed_push_hit(prev_cd, dt, window)
            && b.units[e].mem.get("_profileMelee").and_then(|v| v.as_bool())
                .unwrap_or_else(|| b.units[e].def.enemy_rc().apply_way == "MELEE")
            && t.is_some_and(|j| b.units[e].swing_deployment.is_none_or(|s| b.units[j].deploy_seq == s));
        carry = contact && !stunned && !b.units[e].hidden && !flags.has("disarm")
            && !flags.has("fear") && !flags.has("tremble")
            && (late);
        hold = false;
        finish = carry && !hold && (late);
        if b.has_hook("pushWind") {
            let mut c = Ctx { attacker: Some(e), target: t, amount: prev_cd / dt,
                reason: Some(if finish { "finish" } else if hold { "hold" } else if carry { "carry" } else { "restart" }.into()),
                value: if window > 0 {
                    serde_json::json!([window, contact, late, b.units[e].swing_targets])
                } else { serde_json::Value::Null },
                ..Default::default() };
            b.emit("pushWind", &mut c);
        }
    }
    // A frozen enemy does not attack, but its cooldown goes on (`freezeclock`). A plain stun stops it.
    let run_cd = !stunned || (crate::realfix::on(crate::realfix::FREEZECLOCK) && b.units[e].s().flags.has("freeze"));
    if b.units[e].atk_cd > 0.0 && run_cd && !b.units[e].hidden && !hold { b.units[e].atk_cd = attack_countdown(b.units[e].atk_cd, dt); }
    if b.units[e].swing && (stunned || b.units[e].hidden || (unbalanced && !carry)) {
        if stunned && b.has_hook("controlBreak") {
            let flags = b.units[e].s().flags;
            let mut event = Ctx { source: Some(e), amount: prev_cd / dt,
                value: serde_json::json!([flags.has("freeze"), b.units[e].swing_targets]),
                ..Default::default() };
            b.emit("controlBreak", &mut event);
        }

        b.units[e].swing = false;
        b.units[e].swing_targets = None;
    }
    // Only an already committed, continuously blocked blow can finish
    // while displaced. No new windup may begin during displacement.
    // Probe one last movement step when acquiring a ranged target. The
    // lock sample, windup duration, and fire timer remain unchanged.
    // Distinguish a ready attacker entering range from one already
    // counting down to its next swing. Classify before enemy_attack
    // consumes the step. Both probes together are the walklock control.

    let winding = !b.units[e].hidden && !stunned && (!unbalanced || finish)
        && enemy_attack(b, e, prev_cd);
    if !b.units[e].alive { return; }
    if stunned && !b.units[e].hidden {
        b.units[e].atk_stand_until = f64::NEG_INFINITY;
        if b.units[e].blocked_by.is_some() && b.units[e].s().flags.has("sleep") { b.unblock(e); }
        b.check_block(e);
        return;
    }
    if let Some(bl) = b.units[e].blocked_by {
        let ef = b.units[e].s().flags;
        let blf = b.units[bl].s().flags;
        if !b.units[bl].alive || !b.units[bl].deployed || b.units[bl].hidden || blf.has("noBlock") || blf.has("sleep") || ef.has("unblockable") || ef.has("levitate") || ef.has("fear") { b.unblock(e); } else { return; }
    }
    if !b.units[e].hidden && b.check_block(e) { return; }
    if b.time < b.units[e].pause_until { return; }
    let channeling = b.units[e].find_buff("ab:channel").is_some();
    let fear = b.units[e].s().flags.has("fear");
    // Movement may have to wait for the exit pose. A push still advances
    // in the physics pass. Never extend the attack clock or reserve a slot.

    // Control for committing the end of a ground attack at tick end.
    // Neither the attack timer nor the release event is shifted.

    let standing = (winding) || unbalanced || (channeling && !fear) || (b.time < b.units[e].atk_stand_until && !fear);
    if b.units[e].s().flags.has("noMove") { b.units[e].moving = false; return; }
    if fear && !b.units[e].hidden { if unbalanced { b.units[e].moving = false; } else { super::fear::move_feared(b, e, dt); } return; }
    if b.units[e].fear_move.is_some() { super::fear::end_fear(b, e); }
    if b.units[e].s().flags.has("attract") { if standing { b.units[e].moving = false; } else { move_attracted(b, e, dt); } return; }
    advance_route(b, e, dt, standing);
}
fn advance_route(b: &mut Battle, e: UId, dt: f64, mut standing: bool) {

    let ground = b.kind == "normal" && b.units[e].motion == "WALK";
    let steering = ground && crate::calibration::full();
    let near = ground && crate::calibration::full();
    let mut budget = dt; let mut guard = 16;
    while budget > 1e-9 && guard > 0 && b.units[e].alive {
        guard -= 1;
        let li = b.units[e].route.leg_idx;
        let leg = match b.units[e].route.legs.get(li).cloned() { Some(l) => l, None => { if !portal_pickup(b, e) { b.leak(e); return; } continue; } };
        if leg.t == "wait" {
            let r = &mut b.units[e].route;
            if r.wait_left.is_none() { r.wait_left = Some(leg.time); }
            let use_ = budget.min(r.wait_left.unwrap());
            r.wait_left = Some(r.wait_left.unwrap() - use_);
            budget -= use_;
            b.units[e].moving = false;
            let r = &mut b.units[e].route;
            if r.wait_left.unwrap() <= 1e-9 { r.wait_left = None; r.leg_idx += 1; r.pts = None; }
            continue;
        }
        if leg.t == "disappear" { b.cut_attack_stand(e); b.set_hidden(e, true); b.units[e].atk_stand_until = f64::NEG_INFINITY; standing = false; let r = &mut b.units[e].route; r.leg_idx += 1; r.pts = None; continue; }
        if leg.t == "appear" { b.units[e].x = leg.c; b.units[e].y = leg.r; b.set_hidden(e, false); b.units[e].unbalance_until = f64::NEG_INFINITY; let r = &mut b.units[e].route; r.leg_idx += 1; r.pts = None; continue; }
        if standing { b.units[e].moving = false; return; }
        let ver = b.grid.version as i64;
        let u = &b.units[e];
        let (cx, cy) = u.route.motion.cursor(u.x, u.y);
        if u.route.pts.is_none() || u.route.version != ver
            || (b.kind == "normal" && crate::calibration::full()
                && u.motion != "FLY" && needs_new_heading(&u.route, tile_key(b, e), cx, cy)) {
            plan_leg(b, e, &leg);
        }
        let speed = b.units[e].s().move_speed * MOVE_SCALE;
        if speed <= 0.0 { b.units[e].moving = false; return; }
        let mut dist = fixed::distance(speed, budget);
        b.units[e].moving = true;
        let mut steps = 64;
        while dist > 1e-9 && steps > 0 {
            steps -= 1;
            let ver = b.grid.version as i64;
            if b.units[e].route.pts.is_none() || b.units[e].route.version != ver { plan_leg(b, e, &leg); }
            let (pi, plen) = (b.units[e].route.pt_idx, b.units[e].route.pts.as_ref().unwrap().len());
            if pi >= plen { break; }
            let p = b.units[e].route.pts.as_ref().unwrap()[pi];
            let (ex, ey) = (b.units[e].x, b.units[e].y);
            let (cx, cy) = b.units[e].route.motion.cursor(ex, ey);
            let (dx, dy) = (p.0 - cx, p.1 - cy);
            let d = fixed::length(dx, dy);
            if near && pi + 1 == plen && d <= 0.05 {
                b.units[e].route.pt_idx += 1;
            } else if d <= dist {
                let offset = b.units[e].route.motion.offset;
                b.units[e].x = p.0 + offset.0; b.units[e].y = p.1 + offset.1;
                dist -= d; b.units[e].route.pt_idx += 1;
            } else if steering {
                let u = &mut b.units[e];
                (u.x, u.y) = u.route.motion.advance(&b.grid, (ex, ey), p, speed,
                    fixed::time_left(dist, speed), b.tick_count, crate::calibration::full());
                dist = 0.;
            }
            else { b.units[e].x = fixed::offset(ex, dx, d, dist); b.units[e].y = fixed::offset(ey, dy, d, dist); dist = 0.0; }
            if b.check_block(e) { return; }
        }
        budget = fixed::time_left(dist, speed);
        let done = b.units[e].route.pts.as_ref().map(|p| b.units[e].route.pt_idx >= p.len()).unwrap_or(false);
        if done {
            if leg.fin { if !portal_pickup(b, e) { b.leak(e); return; } }
            let r = &mut b.units[e].route; r.leg_idx += 1; r.pts = None;
        }
    }
}
/// ai.js PORTAL_WAIT: how long an enemy stays hidden between a portal's entrance and exit (s)
const PORTAL_WAIT: f64 = 3.0;
/// a route that ends on a portal's entrance (r, c): the farthest exit tile it goes on from, and the door nearest to the entrance (its
/// new end); None: no portal there. crate::ways follows the same rule
pub fn portal_exit(grid: &crate::grid::Grid, r: i32, c: i32) -> Option<((i32, i32), Option<(i32, i32)>)> {
    if !crate::grid::Grid::in_bounds(r, c) || grid.tile(r, c).special.as_deref() != Some("telin") { return None; }
    let outs = grid.special_tiles("telout");
    if outs.is_empty() { return None; }
    let dist = |p: &(i32, i32)| crate::detmath::hypot((p.0 - r) as f64, (p.1 - c) as f64);
    let out = outs.iter().skip(1).fold(outs[0], |a, x| if dist(x) > dist(&a) { *x } else { a });
    let ends = grid.special_tiles("end");
    Some((out, if ends.is_empty() { None } else { Some(ends.iter().skip(1).fold(ends[0], |a, x| if dist(x) < dist(&a) { *x } else { a })) }))
}
fn portal_pickup(b: &mut Battle, e: UId) -> bool {
    let (r, c) = (crate::jsmath::round(b.units[e].y) as i32, crate::jsmath::round(b.units[e].x) as i32);
    let (out, door) = match portal_exit(&b.grid, r, c) { Some(x) => x, None => return false };
    let rt = &mut b.units[e].route;
    let at = rt.leg_idx + 1;
    rt.legs.splice(at..at, [Leg { t: "disappear", r: 0.0, c: 0.0, time: 0.0, fin: false }, Leg { t: "wait", r: 0.0, c: 0.0, time: PORTAL_WAIT, fin: false }, Leg { t: "appear", r: out.0 as f64, c: out.1 as f64, time: 0.0, fin: false }]);
    if let Some(door) = door {
        rt.legs.push(Leg { t: "move", r: door.0 as f64, c: door.1 as f64, time: 0.0, fin: true });
    }
    rt.pts = None;
    rt.tail_version = -1;
    true
}
fn clip_hit(a: (f64, Option<f64>)) -> f64 { match a.1 { Some(h) if h.is_finite() => a.0.min(h.max(0.0)), _ => a.0 / 2.0 } }
fn clip_speed(b: &mut Battle, e: UId, a: (f64, Option<f64>)) -> f64 { let iv = b.units[e].s().interval; if iv > 0.0 && iv < a.0 { a.0 / iv } else { 1.0 } }
/// attackStand(e).rest
fn attack_stand_rest(b: &mut Battle, e: UId) -> f64 {
    let def = b.units[e].def.enemy_rc();
    if b.units[e].mem.get("_attackMoves").and_then(|x| x.as_bool()).unwrap_or(def.attack_moves) { return 0.0; }
    let a = match def.attack_anim { Some(a) if a.0 > 0.0 => a, _ => return ATTACK_PAUSE };
    let sp = clip_speed(b, e, a);
    (a.0 - clip_hit(a)) / sp
}
fn attack_windup(b: &mut Battle, e: UId) -> f64 {

    match b.units[e].def.enemy().attack_anim { Some(a) if a.0 > 0.0 => clip_hit(a) / clip_speed(b, e, a), _ => 0.0 }
}
fn attack_targets(b: &mut Battle, e: UId, radius: f64, reach: f64) -> Vec<UId> {
    let mut targets = vec![];
    if let Some(bl) = b.units[e].blocked_by.filter(|_| !(radius > 0.0 && b.units[e].eprofile.block_free)) {
        if radius > 0.0 {
            let (x, y) = (b.units[e].x, b.units[e].y);
            for a in b.allies_in_radius(x, y, reach, None, false) { if a == bl || b.can_target_ally(e, a, true) { targets.push(a); } }
            if !targets.contains(&bl) && b.units[bl].alive { targets.push(bl); }
        } else if b.units[bl].alive && b.units[bl].deployed { targets = vec![bl]; }
    } else if radius > 0.0 {
        let (x, y) = (b.units[e].x, b.units[e].y);
        for a in b.allies_in_radius(x, y, reach, None, false) { if b.can_target_ally(e, a, true) { targets.push(a); } }
    }
    targets
}
fn eligible_targets(b: &mut Battle, e: UId, radius: f64, reach: f64, rule: Option<&str>) -> Vec<UId> {
    let mut targets = attack_targets(b, e, radius, reach);
    if let Some(rule) = rule {
        targets.retain(|&a| match rule {
            "groundOnly" => b.units[a].ground && !b.units[a].is_flying(),
            "noFly" => !b.units[a].is_flying(),
            x => todo!("enemy canTarget {}", x),
        });
    }
    targets
}

fn muzzle_xy(from: (f64, f64), to: (f64, f64)) -> (f64, f64) {
    let (dx, dy) = (to.0 - from.0, to.1 - from.1);
    let dist = hypot(dx, dy);
    if dist <= 0.5 { return to; }
    (from.0 + dx * 0.5 / dist, from.1 + dy * 0.5 / dist)
}

// AttackWrapper.SearchTarget B00BDA: snapshot the selected targets, not the pool.
pub(super) fn lock_main_targets(b:&mut Battle,e:UId,targets:&mut Vec<UId>) {
    super::content::bosses::lock_gun_target(b,e,targets);
    if targets.len()>1 { b.sort_ally_targets(e,targets); }
    let n = crate::jsmath::max(1.0, b.units[e].eprofile.max_targets.floor() + b.units[e].s().max_targets.floor()) as usize;
    if targets.len() > n { targets.truncate(n); }
    b.units[e].swing_deployment = if targets.len()==1 { Some(b.units[targets[0]].deploy_seq) } else { None };
    b.units[e].swing_group.clear();
    if targets.len()>1 {
        for &id in targets.iter() {
            let seq=b.units[id].deploy_seq;
            b.units[e].swing_group.push((id,seq));
        }
    }
}

/// enemyAttack(b, e, prevCd)
// AbstractBasicAttack.OnCastStart snapshots hit rate once. A projectile
// owns the result, including false, regardless of later swings or aura changes.
fn basic_miss(b: &mut Battle, e: UId, typ: &str) -> Option<bool> {
    if b.units[e].mem.contains_key("_deferHit") { return None; }
    if !b.has_hook("enemyHitRate") { return Some(false); }
    let opts=DmgOpts {is_attack:true, typ:if typ=="heal" {"arts"} else {typ}.into(), ..Default::default()};
    let info=std::rc::Rc::new(std::cell::RefCell::new(super::attack::make_damage_info(&opts)));
    let mut ctx=Ctx {source:Some(e),info:Some(info.clone()),..Default::default()};
    ctx.extra.insert("casting".into(),true.into());
    b.emit("enemyHitRate",&mut ctx);
    let miss=info.borrow().missed;
    Some(miss)
}
pub(super) fn enemy_attack(b: &mut Battle, e: UId, prev_cd: f64) -> bool {

    let def = b.units[e].def.enemy_rc();
    if b.units[e].eprofile.no_attack { b.units[e].swing = false; return false; }
    let dmg_type = b.units[e].eprofile.dmg_type.clone().unwrap_or(def.dmg_type.clone());
    if dmg_type == "none" || b.units[e].s().atk <= 0.0 { b.units[e].swing = false; return false; }
    let f = b.units[e].s().flags;
    if f.has("fear") || f.has("disarm") || (f.has("tremble") && b.units[e].blocked_by.is_some()) { b.units[e].swing = false; b.units[e].swing_targets = None; return false; }
    if dmg_type == "heal" { todo!("enemyHeal"); }
    let melee = b.units[e].mem.get("_profileMelee").and_then(|x| x.as_bool()).unwrap_or(def.apply_way == "MELEE");
    let radius = if melee { 0.0 } else { b.units[e].base.range_radius };
    // Compare a centre test with the usual ally collision circle.
    let reach = if radius <= 0.0 { 0.0 }
        else { radius + ALLY_COLLIDER_RADIUS };
    // e.profile.canTarget: the enemy's own target rule (content), by name
    let own = b.units[e].mem.get("_canTarget").and_then(|x| x.as_str()).map(|s| s.to_string());
    // Only use unambiguous animation events, and only in continuous
    // contact. Picking another target or losing the block restores the intro.
    let block = b.units[e].blocked_by;
    // Transfer control for a different normal-attack ability. The ordinary
    // countdown already advances in enemy_update. While it is positive,
    // a new form may have to wait to *begin* its wind-up. Returning to the
    // released form uses its normal overlapping countdown. No extra timer.
    let gate = b.kind == "normal" && crate::calibration::full()
        && !crate::calibration::full() && b.units[e].mem.contains_key("dualSplash");
    if gate && (block.is_none()) && !b.units[e].swing
        && b.units[e].atk_cd > 1e-9
        && b.units[e].mem.get("releasedBlocked").and_then(|v| v.as_bool())
            .is_some_and(|old| old != block.is_some()) {
        // Independent movement control. Recheck availability each tick
        // without locking, selecting a recipient or starting a new timer.

        return false;
    }
    let clips = b.kind == "normal" && crate::calibration::full();
    let alt = if clips && b.units[e].swing {
        // Changing contact during an existing swing must not shorten or
        // cancel it by silently switching the animation under its timer.
        b.units[e].mem.get("lockedClip").and_then(|x| {
            Some([x[0].as_u64()? as u16, x[1].as_u64()? as u16])
        })
    } else if clips && block.is_some() {
        let repeat = crate::calibration::full() && b.units[e].mem.contains_key("openedContact");
        super::attack_clips::get(&b.units[e].def_id).select(crate::calibration::full(), repeat)
    } else { None };
    let clip = alt.map(|[n, h]| (f64::from(n) * super::TICK, Some(f64::from(h) * super::TICK)));
    let mut wind = if let Some(anim) = clip {
        super::period_on_grid(clip_hit(anim) / clip_speed(b, e, anim), b.dt)
    } else { attack_windup(b, e) };
    // Does attack-speed loss also stretch a melee clip when it already
    // fits the period? Sample at lock. Preserve the interval between
    // starts across changes of playback speed.
    let trial = b.kind == "normal" && crate::calibration::full() && melee
        && !(crate::calibration::full() && b.units[e].mem.contains_key("dualSplash"));
    let mut slow = false;
    if trial {
        if b.units[e].swing {
            if let Some(locked) = b.units[e].mem.get("slowMeleeWind").and_then(|v| v.as_f64()) {
                wind = locked;
                slow = true;
            }
        } else if block.is_some() && wind > 0. {
            let s = b.units[e].s();
            if s.aspd < 100. {
                wind = scaled_frames(wind / b.dt, s.aspd, s.interval) as f64 * b.dt;
                slow = true;
            }
        }
    }
    // A change of clip can change the time of impact even if starts
    // remain one period apart. Never adjust a swing already in flight.
    let start_recovery = slow || (trial && b.units[e].mem.contains_key("slowMeleeWind"));
    // An alternate test keeps the start interval only for the same
    // ability on one continuous block. A Combat/Attack transition and
    // an unrelated attack speed change never qualify.
    let link_repeat = clips && crate::calibration::full();
    if link_repeat && !start_recovery && !b.units[e].swing && block.is_some() && alt.is_some() {
        let intro = b.units[e].mem.remove("introWind").and_then(|x| x.as_f64());
        if let Some(old) = intro {
            if b.units[e].atk_cd > 0. {
                b.units[e].atk_cd = (b.units[e].atk_cd + wind - old).max(0.);
            }
        }
    }
    if start_recovery && !b.units[e].swing {
        if let Some(old) = b.units[e].mem.get("recoveryWind").and_then(|x| x.as_f64()) {
            if b.units[e].atk_cd > 0. && (old - wind).abs() > b.dt * 0.5 {
                b.units[e].atk_cd = (b.units[e].atk_cd + wind - old).max(0.);
                b.units[e].mem.insert("recoveryWind".into(), wind.into());
            }
        }
    }

    if b.units[e].atk_cd > wind + 1e-9 { b.units[e].swing = false; b.units[e].swing_targets = None; return false; }
    // Retiring a deployment is different from leaving attack range. Only
    // reconsider a committed single-target shot when the old unit is gone.
    let attack_moves = b.units[e].mem.get("_attackMoves").and_then(|x| x.as_bool()).unwrap_or(def.attack_moves);

    let mut restarting = false;

    let mut targets: Vec<UId>;
    if b.units[e].swing { targets = b.units[e].swing_targets.clone().unwrap_or_default(); }
    else {
        // Even an available alternative attack may have to wait for
        // the previous animation to release the actor.
        if crate::calibration::full()
            && b.units[e].mem.contains_key("dualSplash") && b.time < b.units[e].atk_stand_until {
            return false;
        }
        // Probe only the first *new* melee windup of this contact.
        // Keep in-flight swings, ranged attacks and cooldowns unchanged.
        if radius <= 0. && !b.fresh_contacts.is_empty() && b.fresh_contacts.contains(&e) {
            return false;
        }
        targets = eligible_targets(b, e, radius, reach, own.as_deref());
        lock_main_targets(b,e,&mut targets);
        if let Some(skill) = super::content::enemies::attack_turn_skill(b,e,targets.is_empty()) {
            // The selected ability has its own clip. Do not schedule the main hit as well.
            // A replacement consumes this attack at windup start. atk_cd is
            // measured to the next release, and unlocks selection at <= wind.
            let iv = b.units[e].s().interval.max(skill.clip);
            b.units[e].atk_cd = attack_period(b, iv) + wind;
            return false;
        }
        if targets.is_empty() { b.units[e].swing = false; b.units[e].swing_targets = None; return false; }

        // Re-contact can only consume the original deadline once. A long
        // gap, hard CC, or an unrelated target pays a full new windup.

        if clips {
            if let Some(pair) = alt {
                b.units[e].mem.insert("lockedClip".into(), serde_json::json!(pair));
            } else {
                b.units[e].mem.remove("lockedClip");
            }
        }
        if trial {
            if slow {
                b.units[e].mem.insert("slowMeleeWind".into(), wind.into());
            } else {
                b.units[e].mem.remove("slowMeleeWind");
            }
        }
        // Independent of hit strength. A speed change during windup
        // may only take effect in the following attack cycle.
        if b.kind == "normal" && crate::calibration::full() {
            let period = b.units[e].s().interval;
            b.units[e].mem.insert("swingPeriod".into(), period.into());
        }
        // Trial only. Keep a sample for the current blocker's deployment.
        // A new swing always discards any interrupted swing's sample.
        if b.kind == "normal" && (crate::calibration::full() || b.has_hook("contactStrike")) {
            b.units[e].mem.remove("contactSample");
            if let Some(t) = b.units[e].blocked_by.filter(|t| targets.contains(t)) {
                let atk = b.units[e].s().atk;
                let sample = serde_json::json!([b.tick_count, b.units[t].deploy_seq, atk]);
                b.units[e].mem.insert("contactSample".into(), sample);
            }
        }
        if b.kind == "normal" && crate::calibration::full() {
            // A cooldown can reach its event one step early on a repeat.
            // Keep the end of the moving unit's attack relative to lock,
            // not relative to the (possibly early) shot.
            b.units[e].mem.remove("rangedResume");
            if block.is_none() && radius > 0. && b.units[e].motion == "WALK" {
                if let Some(anim) = def.attack_anim.filter(|a| a.0 > 0.) {
                    let seconds = anim.0 / clip_speed(b, e, anim);
                    // Half-open animation window. A clip ending exactly
                    // on the grid need not hold an additional whole frame.
                    let frames = { (seconds * 30. + 1e-9).floor() as u64 + 1 };
                    let resume = b.tick_count + frames;
                    b.units[e].mem.insert("rangedResume".into(), resume.into());
                }
            }
        }
        // Interrupted windups may end without firing. Clear navigation
        // velocity at entry only for an unblocked, stationary attack.

        trace_lock(b, e, &targets, (wind * 30.0).round() as u64);
        b.units[e].cast_miss=basic_miss(b,e,&dmg_type);
        b.units[e].swing = true; b.units[e].swing_targets = Some(targets.clone());
        if restarting || prev_cd < wind { b.units[e].atk_cd = wind; }
    }
    if b.units[e].atk_cd > 0.0 { return b.units[e].blocked_by.is_none() && radius > 0.0 && !attack_moves; }
    b.units[e].swing = false;
    let cast_miss=b.units[e].cast_miss.take();
    let locked = targets.clone();
    b.units[e].swing_targets = None;
    let deployment = b.units[e].swing_deployment.take();
    let group = std::mem::take(&mut b.units[e].swing_group);
    let still = |b: &mut Battle, list: &[UId]| -> Vec<UId> {
        let mut out = vec![];
        for &t in list {
            // A beforeAttack callback can append a new target (e.g. the horn's
            // third shot). Only the locked target owns the deployment snapshot.
            if (locked.first() == Some(&t) && deployment.is_some_and(|s| s != b.units[t].deploy_seq))
                || group.iter().any(|&(id,seq)| id==t && seq!=b.units[t].deploy_seq) { continue; }
            if !b.units[t].alive { continue; }
            if b.units[e].blocked_by == Some(t) && !(radius > 0.0 && b.units[e].eprofile.block_free) { if b.units[t].deployed { out.push(t); } continue; }
            if b.can_target_ally(e, t, radius > 0.0) { out.push(t); }
        }
        out
    };
    targets = still(b, &locked);

    if b.has_hook("enemyAttackStart") { let mut c = Ctx { enemy: Some(e), targets: targets.clone(), ..Default::default() }; b.emit("enemyAttackStart", &mut c); if !b.units[e].alive || b.units[e].s().flags.has("stun") { return false; } }
    // 麻痹: each stack interrupts one normal attack (palsyTrigger may keep the stack)
    let palsy = if b.units[e].buffs.is_empty() { None } else { b.units[e].find_buff("palsy") };
    if let Some(pb) = palsy {
        let mut keep = false;
        if b.has_hook("palsyTrigger") { let mut c = Ctx { enemy: Some(e), buff: Some(pb.clone()), ..Default::default() }; b.emit("palsyTrigger", &mut c); keep = c.keep; if !b.units[e].alive { return false; } }
        if !keep { let left = { let mut x = pb.borrow_mut(); x.stacks -= 1.0; x.stacks }; if left <= 0.0 { b.remove_buff(e, &pb); } else { b.units[e].mark_dirty(); } }
        let iv = b.units[e].s().interval;
        b.units[e].atk_cd = attack_period(b, iv);
        let am = b.units[e].mem.get("_attackMoves").and_then(|x| x.as_bool()).unwrap_or(def.attack_moves);
        if b.units[e].blocked_by.is_none() && radius > 0.0 && !am { b.units[e].atk_stand_until = b.time + ATTACK_PAUSE; }
        return false;
    }

    if b.has_hook("beforeAttack") {
        let mut c = Ctx { attacker: Some(e), targets: targets.clone(), ..Default::default() };
        b.emit("beforeAttack", &mut c);
        if !b.units[e].alive || (!targets.is_empty() && c.targets.is_empty()) { return false; }
        targets = still(b, &c.targets);
    }
    b.units[e].last_attack_at = b.time;
    b.units[e].ustats.attacks += 1.0;
    b.attack_seq += 1;
    let attack_id = b.attack_seq;
    let typ = if dmg_type == "heal" { "arts".to_string() } else { dmg_type.clone() };
    let dual = crate::calibration::full() && b.units[e].mem.contains_key("dualSplash");
    let ranged_shot = if dual { block.is_none() } else {
        radius > 0.0 && !(block.is_some() && targets.first().copied() == block && radius < 1.0)
    };
    // content-resolved attacks (e.profile.deferHit: 帝国炮火先兆者's shell): the content's 'attack' handler deals the damage
    let deferred = b.units[e].mem.contains_key("_deferHit");
    // targetDeployments: a lethal strike may redeploy its target; post-attack effects belong to the struck deployment
    let tdep: Vec<Value> = targets.iter().map(|&t| serde_json::json!([t, b.units[t].deploy_seq])).collect();
    // `arcspeed`: these shells fly in an arc at their own speed, also at
    // contact. The wind-up stays separate.
    let arc_speed = match b.units[e].def_id.as_str() {
        _ if !crate::realfix::on(crate::realfix::ARCSPEED) => None,
        "enemy_10122_uacann_2" => Some(4.0),
        "enemy_1133_harchn" | "enemy_1133_harchn_2" => Some(12.0),
        _ => None,
    };
    for &t in &targets.clone() {
        if deferred { continue; }
        let atk_scale = b.units[e].eprofile.atk_scale;
        let apply_way = b.units[e].eprofile.attack_apply_way;
        let slug = matches!(b.units[e].def_id.as_str(), "enemy_1305_mhslim" | "enemy_1305_mhslim_2")
            && crate::realfix::on(crate::realfix::MHSLIM);
        // Retain the old contact shortcut only for unclassified ranged attacks.
        if ranged_shot && (arc_speed.is_some() || slug || dual || hypot(b.units[t].x - b.units[e].x, b.units[t].y - b.units[e].y) > 0.75) {
            let cached = dual.then(|| b.units[e].s().atk);
            let tt = typ.clone();
            let from_xy = false.then(||
                muzzle_xy((b.units[e].x, b.units[e].y), (b.units[t].x, b.units[t].y)));
            // Approximate flight time using the horizontal distance.
            let speed = if let Some(speed) = arc_speed {
                speed
            } else if slug || (crate::calibration::full() && b.units[e].mem.contains_key("splashArc")) {
                5.0
            } else { super::projectiles::speed_of("enemy") };
            b.add_projectile(super::projectiles::ProjSpec { from: e, target: t, speed, source: Some(e), hit_dead: false, from_xy, visual: "enemy",
                on_hit: std::rc::Rc::new(move |bt: &mut Battle, tgt: Option<UId>, _x: f64, _y: f64| {
                    let tgt = match tgt { Some(x) => x, None => return };
                    if !bt.units[tgt].alive || (!bt.units[e].alive && !ranged_shot) { return; }
                    let a = cached.filter(|_| !bt.units[e].alive).unwrap_or_else(|| bt.units[e].s().atk);
                    bt.deal_damage(Some(e), tgt, DmgOpts { cast_miss, amount: a * atk_scale, typ: tt.clone(), is_attack: true, attack_id, is_projectile: true, apply_way: apply_way.map(String::from), ..Default::default() });
                }) });
        } else {
            if !b.units[t].alive || (!b.units[e].alive && !ranged_shot) { continue; }
            let live = b.units[e].s().atk;
            let mut a = live;
            let trace = b.has_hook("contactStrike");
            if b.kind == "normal" && b.units[e].blocked_by == Some(t)
                && (crate::calibration::full() || trace) {
                let sample = b.units[e].mem.remove("contactSample").filter(|v|
                    v[1].as_u64() == Some(b.units[t].deploy_seq));
                if crate::calibration::full() {
                    a = sample.as_ref().and_then(|s| s[2].as_f64()).unwrap_or(live);
                }
                if trace {
                    let mut log = Ctx { source: Some(e), target: Some(t), amount: a * atk_scale,
                        value: serde_json::json!([sample, live, atk_scale, b.units[e].hp]),
                        ..Default::default() };
                    b.emit("contactStrike", &mut log);
                }
            }
            b.deal_damage(Some(e), t, DmgOpts { cast_miss, amount: a * atk_scale, typ: typ.clone(), is_attack: true, attack_id, apply_way: apply_way.map(String::from), ..Default::default() });
        }
    }
    if b.has_hook("attack") { let mut c = Ctx { attacker: Some(e), targets: targets.clone(), ..Default::default() }; c.extra.insert("targetDeployments".into(), Value::Array(tdep)); b.emit("attack", &mut c); }

    let iv = if b.kind == "normal" && crate::calibration::full() {
        b.units[e].mem.remove("swingPeriod").and_then(|v| v.as_f64())
            .unwrap_or_else(|| b.units[e].s().interval)
    } else { b.units[e].s().interval };
    b.units[e].atk_cd = { attack_period(b, iv) };
    // A unit with a ranged profile can still have just used a melee attack.
    // Use the stance at release, even if this blow killed its blocker.
    // Probe a separate readiness check after an ordinary ranged cooldown.
    // Exclude stance changes, custom impacts and any existing splash delay.
    // shotopen restricts the probe to attacks released while unblocked.

    if ranged_shot && crate::calibration::full() && b.units[e].mem.get("splashArc")
        .is_some_and(|switches| block.is_none() || switches.as_bool() == Some(false)) {
        b.units[e].atk_cd += b.dt;
    }
    if gate { b.units[e].mem.insert("releasedBlocked".into(), block.is_some().into()); }
    if start_recovery {
        b.units[e].mem.insert("recoveryWind".into(), wind.into());
    }
    if clips && crate::calibration::full() && block.is_some() && block == b.units[e].blocked_by
        && targets.first().copied() == block {
        if link_repeat && !start_recovery && !b.units[e].mem.contains_key("openedContact") {
            let data = super::attack_clips::get(&b.units[e].def_id);
            let combat = crate::calibration::full() && data.combat.is_some();
            let follow = if combat { data.combat_repeat } else { data.repeat };
            if follow.is_some() && follow != alt {
                b.units[e].mem.insert("introWind".into(), wind.into());
            }
        }
        b.units[e].mem.insert("openedContact".into(), true.into());
    }
    let rest = match clip {
        Some(anim) if !attack_moves => super::period_on_grid(
            (anim.0 - clip_hit(anim)) / clip_speed(b, e, anim), b.dt),
        _ => attack_stand_rest(b, e),
    };
    // Counterfactual for a ranged stop. Keep the navigation cursor and
    // re-use the normal acceleration curve when walking resumes.
    if b.kind == "normal" && rest > 0. && radius > 0. && b.units[e].blocked_by.is_none()
        && b.units[e].motion == "WALK"
        && (crate::calibration::full()
            || (crate::calibration::full() && b.units[e].mem.contains_key("dualSplash")))
        && crate::calibration::full() {
        b.units[e].route.motion.velocity = (0., 0.);
    }
    b.units[e].atk_stand_until = b.time + rest;
    if b.kind == "normal" && crate::calibration::full() && rest > 0. && !attack_moves
        && b.units[e].blocked_by.is_none() {
        if let Some(resume) = b.units[e].mem.remove("rangedResume").and_then(|v| v.as_u64()) {
            let remaining = resume.saturating_sub(b.tick_count);
            let until = b.time + remaining as f64 * b.dt - 1e-9;
            let actor = &mut b.units[e];
            actor.atk_stand_until = { actor.atk_stand_until.max(until) };

            if b.has_hook("rangeRest") {
                let u = &b.units[e];
                let mut c = Ctx { source: Some(e), amount: (u.atk_stand_until - b.time) / b.dt,
                    value: serde_json::json!([resume, u.x, u.y, u.route.motion.velocity]), ..Default::default() };
                b.emit("rangeRest", &mut c);
            }
        }
    }
    false
}

impl Battle {
    /// _cutAttackStand(unit): display metadata only (snapshot standCut)
    pub fn cut_attack_stand(&mut self, unit: UId) {
        let t = self.time;
        let u = &mut self.units[unit];
        if u.side == Side::Enemy && u.atk_stand_until.is_finite() && u.atk_stand_until > t { u.atk_stand_cut_at = t; }
    }
}

/// moveAttracted(b, e, dt): 诱导 — walk to the point of its `attract` status (ground: grid path, flyers: straight) and stay
fn move_attracted(b: &mut Battle, e: UId, dt: f64) {
    let bf = b.units[e].buffs.iter().find(|x| { let x = x.borrow(); x.status.as_deref() == Some("attract") && x.data.get("attract").map(|a| a.is_object()).unwrap_or(false) }).cloned();
    let bf = match bf { Some(x) => x, None => { b.units[e].moving = false; return; } };
    let mut a = bf.borrow().data.get("attract").cloned().unwrap();
    let (ex, ey) = (b.units[e].x, b.units[e].y);
    let ver = b.grid.version as i64;
    let same = |k: &str, v: f64| a.get(k).and_then(|x| x.as_f64()) == Some(v);
    if a["pts"].is_null() || a["ver"].as_i64() != Some(ver) || !same("px", ex) || !same("py", ey) {
        let (sr, sc) = (crate::jsmath::round(ey) as i32, crate::jsmath::round(ex) as i32);
        let (ar, ac) = (a["r"].as_f64().unwrap(), a["c"].as_f64().unwrap());
        let mut pts: Option<Vec<(f64, f64)>> = None;
        if b.units[e].motion != "FLY" {
            let path = b.grid.waypoints(sr, sc, ar as i32, ac as i32, false).or_else(|| b.grid.waypoints(sr, sc, ar as i32, ac as i32, true));
            if let Some(p) = path {
                let mut v = vec![];
                for (i, &(r, c)) in p.iter().enumerate() { if i == 0 && (ex - c as f64).abs() < 1e-6 && (ey - r as f64).abs() < 1e-6 { continue; } v.push((c as f64, r as f64)); }
                pts = Some(v);
            }
        }
        let pts = pts.unwrap_or(vec![(ac, ar)]);
        a["pts"] = serde_json::json!(pts.iter().map(|p| [p.0, p.1]).collect::<Vec<_>>());
        a["i"] = serde_json::json!(0); a["ver"] = serde_json::json!(ver);
    }
    let pts: Vec<(f64, f64)> = a["pts"].as_array().unwrap().iter().map(|p| (p[0].as_f64().unwrap(), p[1].as_f64().unwrap())).collect();
    let mut i = a["i"].as_u64().unwrap_or(0) as usize;
    let mut dist = fixed::distance(b.units[e].s().move_speed * MOVE_SCALE, dt);
    let mut moved = false;
    while dist > 1e-9 && i < pts.len() {
        let p = pts[i];
        let (dx, dy) = (p.0 - b.units[e].x, p.1 - b.units[e].y); let d = fixed::length(dx, dy);
        if d <= dist { b.units[e].x = p.0; b.units[e].y = p.1; dist -= d; i += 1; } else { b.units[e].x = fixed::offset(b.units[e].x, dx, d, dist); b.units[e].y = fixed::offset(b.units[e].y, dy, d, dist); dist = 0.0; }
        moved = true;
    }
    a["i"] = serde_json::json!(i); a["px"] = serde_json::json!(b.units[e].x); a["py"] = serde_json::json!(b.units[e].y);
    bf.borrow_mut().data.insert("attract".into(), a);
    b.units[e].moving = moved;
    if moved { b.units[e].route.pts = None; }
}

#[cfg(test)]
mod medical_tests {
    use super::medical_frames;

    #[test]
    fn use_distinct_release_events_for_each_attack() {
        assert_eq!(medical_frames("skchr_bldsk_1", false, 100., 2.85), 15);
        assert_eq!(medical_frames("skchr_amiya3_2", false, 100., 1.6), 23);
        assert_eq!(medical_frames("skchr_amiya3_2", true, 100., 1.6), 19);
        assert_eq!(medical_frames("skchr_monstr_3", true, 100., 1.6), 0);
        assert_eq!(medical_frames("skchr_monstr_3", false, 100., 1.6), 17);
    }

    #[test]
    fn release_scales_with_speed_and_precedes_next_attack() {
        assert_eq!(medical_frames("skchr_amiya3_2", false, 200., 0.8), 12);
        assert_eq!(medical_frames("skchr_amiya3_2", true, 100., 0.3), 8);
    }
}

#[cfg(test)]
mod shot_tests {
    use super::muzzle_xy;

    #[test]
    fn muzzle_uses_direction_and_never_overshoots() {
        assert_eq!(muzzle_xy((3., 2.), (1., 2.)), (2.5, 2.));
        assert_eq!(muzzle_xy((0., 0.), (3., 4.)), (0.3, 0.4));
        assert_eq!(muzzle_xy((2., 2.), (2., 2.)), (2., 2.));
    }
}
