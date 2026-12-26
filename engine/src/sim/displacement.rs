//! battle/displacement.js: 受力等级 (force − weight), push (radial / directional), pull, the raw mover `displace`, who can
//! be moved at all, and the 失衡 state they leave.
use super::detmath::hypot;
use super::unit::{Side, UId};
use super::{Battle, COLS};
use super::hooks::Ctx;

// PRTS 推与拉 / 失衡位移机制. Unit mass, 1 tile = 1 m. Integrate
// velocity vectors, not a pre-rounded travel distance for each push.
const PUSH_SPEED: [f64; 6] = [1., 2., 4., 4.5, 5.3, 5.8];
const FRICTION: f64 = 0.5 * 9.81;
const STOP_SPEED: f64 = 0.1;
const MAX_TRAVEL: f64 = 2.0 * COLS as f64;

// The final mover already limits a step to MAX_TRAVEL. A collision
// during a short tether can make the fourth-power pull very large.
// A wall past the reachable segment cannot be the first contact.
fn wall_search_margin(distance: f64) -> f64 {
    0.5 + super::ENEMY_COLLIDER_RADIUS + distance.min(MAX_TRAVEL)
}

fn impulse(level: f64) -> f64 {
    let n = lvl(level);
    if n < -2 { 0. } else { PUSH_SPEED[(n.min(3) + 2) as usize] }
}

#[derive(Clone, Copy, Default, Debug)]
pub(super) struct PushMotion {
    id: UId,
    v: (f64, f64),
    // Effect pushes start losing speed on the impact frame but do
    // not contribute a displacement on that frame.
    skip: (f64, f64),
}

// PRTS 推与拉. Each hook retains its own original distance. Integrate
// the net velocity with pushes, applying friction and collisions only once.
#[derive(Clone, Copy, Debug)]
pub(super) struct Pull {
    owner: UId,
    deployment: u64,
    id: UId,
    end: u64,
    origin: Point,
    center: Point,
    start: f64,
    force: f64,
    stop: f64,
    release: bool,
    drag_per_tile: f64,
}

/// A static rigid body can be held in UNBALANCE but never receives
/// velocity. Track the binding separately from the minimum stun clock.
#[derive(Clone, Copy, Debug)]
pub(super) struct StaticPull {
    owner: UId,
    deployment: u64,
    id: UId,
    end: u64,
}

fn pull_force(level: f64) -> f64 {
    match lvl(level) {
        ..=-3 => 0., -2 => 2., -1 => 10., 0 => 40., 1 => 42., 2 => 44., _ => 46.,
    }
}

impl Pull {
    fn impulse(&self, pos: Point, dt: f64) -> Point {
        let (x, y) = (self.origin.0 - pos.0, self.origin.1 - pos.1);
        let dist = hypot(x, y);
        if dist <= 1e-9 || self.start <= 1e-9 || hypot(self.center.0 - pos.0, self.center.1 - pos.1) <= self.stop { return (0., 0.); }
        let r = dist / self.start;
        let dv = dt * self.force * r * r * r * r / dist;
        (x * dv, y * dv)
    }
}

impl PushMotion {
    fn add(&mut self, dv: (f64, f64), effect: bool) {
        self.v.0 += dv.0;
        self.v.1 += dv.1;
        if effect {
            self.skip.0 += dv.0;
            self.skip.1 += dv.1;
        }
    }

    fn advance(&mut self, dt: f64) -> ((f64, f64), bool) {
        let delta = ((self.v.0 - self.skip.0) * dt, (self.v.1 - self.skip.1) * dt);
        self.skip = (0., 0.);
        let speed = hypot(self.v.0, self.v.1);
        let next = speed - FRICTION * dt;
        if next <= STOP_SPEED {
            self.v = (0., 0.);
            return (delta, false);
        }
        let scale = next / speed;
        self.v = (self.v.0 * scale, self.v.1 * scale);
        (delta, true)
    }
}

// Only pushed bodies are active here. PRTS gives equal mass and a
// circular cross section, but no restitution coefficient or solver.
// Test a frictionless, inelastic normal contact using the existing
// circular hit radius. Return opposite position corrections separately
// so that separating an existing overlap cannot inject kinetic energy.
type Point = (f64, f64);

/// constants.js PUSH_TILES / PUSH_TILES_EFFECT (受力等级 −2 … 3), PUSH_UNBALANCE, the pull constants
const PUSH_TILES: [f64; 6] = [0.12, 0.44, 1.7, 2.14, 2.96, 3.53];
const PUSH_TILES_EFFECT: [f64; 6] = [0.085, 0.374, 1.562, 1.987, 2.773, 3.331];
const PUSH_UNBALANCE: [f64; 6] = [0.2, 0.4, 0.8, 0.9, 32.0 / 30.0, 35.0 / 30.0];
pub const PULL_WEAK_SHARE: f64 = 0.35;
pub const PULL_CRAWL: f64 = 0.03;
pub const PULL_ORIGIN: f64 = 0.5;
pub const PULL_STOP_RADIUS: f64 = 0.6708;
pub const PUSH_DIRECTIONAL_MIN_DIST: f64 = 0.25;
pub const PULL_UNBALANCE: f64 = 1.0;
pub const PULL_UNBALANCE_WEAK: f64 = 0.5;
pub const UNBALANCE_MIN: f64 = 0.1;

fn fin(v: f64, d: f64) -> f64 { if v.is_finite() { v } else { d } }

// Experimental terrain collision for physics pushes. Sweep the existing
// body disc against the four faces and round corners of one solid tile.
// Coordinates are relative to the tile centre, d is a unit vector.
fn wall_limit((x, y): (f64, f64), (u, v): (f64, f64), mut limit: f64) -> f64 {
    let radius = super::ENEMY_COLLIDER_RADIUS;
    let a = x - x.clamp(-0.5, 0.5);
    let b = y - y.clamp(-0.5, 0.5);
    // A start pose can already overlap a wall after normal navigation.
    // Allow tangential or outward motion without snapping to the edge.
    if a * a + b * b <= radius * radius + 1e-12 {
        return if a * u + b * v < -1e-12 { 0. } else { limit };
    }
    for (p, q, dp, dq) in [(x, y, u, v), (y, x, v, u)] {
        if p * dp >= 0. { continue; }
        let hit = ((0.5 + radius).copysign(p) - p) / dp;
        if hit >= 0. && hit < limit && (q + hit * dq).abs() <= 0.5 { limit = hit; }
    }
    for i in [-0.5, 0.5] {
        for j in [-0.5, 0.5] {
            let (px, py) = (x - i, y - j);
            let along = -(px * u + py * v);
            let across = px * v - py * u;
            let disc = radius * radius - across * across;
            if along > 0. && disc > 1e-12 {
                let hit = along - disc.sqrt();
                if hit >= 0. && hit < limit { limit = hit; }
            }
        }
    }
    limit
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wall_search_respects_the_displacement_envelope() {
        let pad = 0.5 + super::super::ENEMY_COLLIDER_RADIUS;
        assert_eq!(wall_search_margin(0.1), pad + 0.1);
        for dist in [MAX_TRAVEL, 1e9, f64::INFINITY] {
            assert_eq!(wall_search_margin(dist), pad + MAX_TRAVEL);
        }
    }

    #[test]
    fn swept_push_stops_at_wall_and_can_leave_it() {
        let d = 0.5 + super::super::ENEMY_COLLIDER_RADIUS;
        let m = std::f64::consts::FRAC_1_SQRT_2;
        assert!((wall_limit((0., d + 0.03), (0., -1.), 0.1) - 0.03).abs() < 1e-9);
        assert_eq!(wall_limit((0., d), (0., -1.), 0.1), 0.);
        assert_eq!(wall_limit((0., d - 0.01), (0., 1.), 0.1), 0.1);
        assert_eq!(wall_limit((-d, 0.), (0., 1.), 0.1), 0.1);
        assert_eq!(wall_limit((d, d), (-m, -m), 0.03), 0.03);
        let contact = wall_limit((d, d), (-m, -m), 0.1);
        assert!((contact - (d - 0.5) * (2.0_f64.sqrt() - 1.)).abs() < 1e-9);
    }

    #[test]
    fn free_push_matches_prts_for_both_impact_phases() {
        assert_eq!(impulse(-3.), 0.);
        assert_eq!(impulse(4.), impulse(3.));
        for (level, frames, shot, effect) in [
            (-2., 6, 0.11825, 0.08492), (-1., 12, 0.44030, 0.37363),
            (0., 24, 1.69580, 1.56247), (1., 27, 2.13705, 1.98705),
            (2., 32, 2.95013, 2.77347), (3., 35, 3.52392, 3.33058),
        ] {
            for (late, expected) in [(false, shot), (true, effect)] {
                let mut body = PushMotion::default();
                body.add((impulse(level), 0.), late);
                let mut travel = 0.;
                for tick in 0..frames {
                    let ((dx, dy), more) = body.advance(1. / 30.);
                    assert_eq!(dy, 0.);
                    if tick == 0 { assert_eq!(dx == 0., late); }
                    assert_eq!(more, tick + 1 < frames);
                    travel += dx;
                }
                assert!((travel - expected).abs() < 0.000005);
                assert_eq!(body.advance(1. / 30.), ((0., 0.), false));
            }
        }
    }

    #[test]
    fn impulses_share_one_friction_step_per_tick() {
        let dt = 1. / 30.;
        let mut body = PushMotion::default();
        body.add((1., 0.), false);
        body.add((-1., 0.), false);
        assert_eq!(body.advance(dt), ((0., 0.), false));
        body.add((3., 0.), false);
        body.add((0., 4.), true);
        assert_eq!(body.advance(dt), ((3. * dt, 0.), true));
        let left = 5. - FRICTION * dt;
        assert!((hypot(body.v.0, body.v.1) - left).abs() < 1e-9);
        body.add((0., -body.v.1), false);
        let ((dx, dy), _) = body.advance(dt);
        assert!((dx - left * 0.6 * dt).abs() < 1e-9);
        assert_eq!(dy, 0.);
    }
}
fn lvl(level: f64) -> i64 { crate::jsmath::round(fin(level, -99.0)) as i64 }
/// pushTiles(level, effect)
pub fn push_tiles(level: f64, effect: bool) -> f64 {
    let l = lvl(level);
    if l <= -3 { return 0.0; }
    let i = (l.min(3) + 2) as usize;
    if effect { PUSH_TILES_EFFECT[i] } else { PUSH_TILES[i] }
}
/// pushUnbalance(level)
pub fn push_unbalance(level: f64) -> f64 { let l = lvl(level); if l <= -3 { 0.0 } else { PUSH_UNBALANCE[(l.min(3) + 2) as usize] } }
/// pullUnbalance(level)
pub fn pull_unbalance(level: f64) -> f64 { let l = lvl(level); if l <= -3 { 0.0 } else if l < -1 { PULL_UNBALANCE_WEAK } else { PULL_UNBALANCE } }

/// push(e, force, { from, dir, fixed, fixedAngle, inward, effect })
#[derive(Default, Clone, Copy)]
pub struct PushOpts { pub from: Option<UId>, pub dir: Option<(f64, f64)>, pub fixed: bool, pub fixed_angle: bool, pub inward: bool, pub effect: bool }

impl Battle {
    fn push_active(&mut self, e: UId) -> bool {
        let u = &self.units[e];
        u.alive && !u.hidden && !u.mem.contains_key("carrier") && u.unbalance_until > self.time
            && !self.units[e].s().flags.has("levitate") && self.displaceable(e)
    }

    // Runs before the enemy pass. A second force must not overwrite
    // a longer unrelated stun. A retired caster cannot renew the binding.
    pub(super) fn update_static_pulls(&mut self) {
        let mut active = std::mem::take(&mut self.static_pulls);
        active.retain(|p| {
            let (u, e) = (&self.units[p.owner], &self.units[p.id]);
            let held = self.tick_count < p.end && u.alive && u.deployed
                && u.deploy_seq == p.deployment && e.alive && !e.hidden
                && !e.mem.contains_key("carrier");
            let held = held && {
                let flags = self.units[p.id].s().flags;
                !flags.has("levitate") && !flags.has("noDisplace")
            };
            if held { self.unbalance(p.id, self.dt); }
            if self.has_hook("staticTow") {
                let mut c = Ctx { source: Some(p.owner), target: Some(p.id),
                    amount: if held { 1. } else { -1. },
                    value: serde_json::json!([p.end,self.units[p.id].unbalance_until]), ..Default::default() };
                self.emit("staticTow", &mut c);
            }
            held
        });
        self.static_pulls = active;
    }

    /// Attach a radial hook. A zero-distance hit can still unbalance.
    pub(crate) fn begin_pull(&mut self, owner: UId, e: UId, force: f64, origin: Point,
                            seconds: f64, net_center: Option<Point>, release: bool, drag_per_tile: f64) {
        let level = self.force_level(e, force);
        let strength = pull_force(level);
        if strength == 0. || !self.units[e].alive { return; }
        if !self.displaceable(e) {
            if !self.units[e].is_boss && matches!(&self.units[e].def, super::unit::Def::Enemy(d) if d.static_body) {
                let flags = self.units[e].s().flags;
                if flags.has("noDisplace") || flags.has("levitate") { return; }
                let bind = false;
                let ticks = (seconds / self.dt).round().max(1.) as u64;
                let end = self.tick_count + ticks + u64::from(false);
                let dur = if bind { UNBALANCE_MIN } else { seconds.max(UNBALANCE_MIN) };
                self.unbalance(e, dur);
                if bind {
                    self.static_pulls.push(StaticPull { owner, deployment: self.units[owner].deploy_seq, id: e, end });
                }
                if self.has_hook("staticTow") {
                    let mut c = Ctx { source: Some(owner), target: Some(e), amount: 0.,
                        value: serde_json::json!([end,self.units[e].unbalance_until,dur,bind]), ..Default::default() };
                    self.emit("staticTow", &mut c);
                }
            }
            return;
        }
        let start = hypot(self.units[e].x - origin.0, self.units[e].y - origin.1);
        let ticks = (seconds / self.dt).round().max(1.) as u64;
        self.unbalance(e, ticks as f64 * self.dt);
        self.pulls.push(Pull { owner, deployment: self.units[owner].deploy_seq,
            id: e, end: self.tick_count + ticks, origin, start, force: strength,
            center: net_center.unwrap_or(origin),
            stop: if net_center.is_some() { PULL_STOP_RADIUS } else { 0.05 },
            release, drag_per_tile });
    }

    pub(super) fn step_pushes(&mut self) {
        let mut pending = std::mem::take(&mut self.pushes);
        let mut pulls = std::mem::take(&mut self.pulls);
        pulls.retain(|p| {
            let u = &self.units[p.owner];
            p.end > self.tick_count && u.alive && u.deployed && u.deploy_seq == p.deployment
                && self.push_active(p.id)
        });
        for p in &pulls {
            let e = p.id;
            let dv = p.impulse((self.units[e].x, self.units[e].y), self.dt);
            if let Some(state) = pending.iter_mut().find(|s| s.id == e) {
                state.add(dv, false);
            } else {
                pending.push(PushMotion { id: e, v: dv, ..Default::default() });
            }
        }

        pending.retain_mut(|state| {
            let e = state.id;
            if !self.push_active(e) { return false; }
            let before = (self.units[e].x, self.units[e].y);
            let mut sources = pulls.iter().filter(|p| p.id == e);
            let single = sources.next().filter(|_| sources.next().is_none());
            let (delta, mut more) = state.advance(self.dt);
            let dist = hypot(delta.0, delta.1);
            let mut travel = dist;
            if let Some(p) = single {
                let dx = p.center.0 - before.0;
                let dy = p.center.1 - before.1;
                let d = hypot(dx, dy);
                // Stop on a crossing too, even if the step ends beyond the disc.
                let projection = (dx * delta.0 + dy * delta.1) / dist.max(1e-9);
                let disc = p.stop * p.stop - (d * d - projection * projection);
                if d <= p.stop || (projection > 0. && disc >= 0. && projection - disc.sqrt() <= dist) {
                    travel = if d <= p.stop { 0. } else { (projection - disc.sqrt()).max(0.) };
                    state.v = (0., 0.);
                    more = false;
                }
                if p.release && p.end <= self.tick_count + 1 {
                    state.v = (0., 0.);
                    more = false;
                }
            }
            if dist > 1e-6 && self.kind == "normal" && crate::calibration::full() && !self.units[e].is_flying() {
                let d = (delta.0 / dist, delta.1 / dist);
                let margin = wall_search_margin(dist);
                for r in (before.1 - margin).ceil() as i32..=(before.1 + margin).floor() as i32 {
                    for c in (before.0 - margin).ceil() as i32..=(before.0 + margin).floor() as i32 {
                        if !self.grid.ground_passable(r, c, false) {
                            travel = wall_limit((before.0 - c as f64, before.1 - r as f64), d, travel);
                        }
                    }
                }
            }
            let moved = if travel > 1e-6 { self.displace(e, delta, travel) } else { 0. };
            // Use the normal map passability test. No wall bounce or
            // cross-body collision is inferred from video.
            let keep = more && moved + 1e-6 >= dist;
            if (single.is_none() && (keep))
                || (keep && single.is_some_and(|p| !p.release && p.end <= self.tick_count + 1)) {
                self.units[e].unbalance_until = self.units[e].unbalance_until.max(self.time + 2. * self.dt);
            }
            if let Some(p) = single {
                if self.has_hook("towStep") {
                    let mut c = Ctx { source: Some(p.owner), target: Some(e), amount: moved,
                        value: serde_json::json!([p.origin, p.start, p.force, p.end, state.v]), ..Default::default() };
                    self.emit("towStep", &mut c);
                }
                if p.drag_per_tile > 0. && moved > 0. && self.units[e].alive {
                    self.deal_damage(Some(p.owner), e, super::attack::DmgOpts {
                        typ: "arts".into(), is_skill: true, amount: p.drag_per_tile * moved,
                        tags: vec!["drag".into()], ..Default::default()
                    });
                }
            }
            if self.has_hook("pushStep") {
                let mut ctx = Ctx { target: Some(e), amount: moved, ..Default::default() };
                ctx.extra.insert("motion".into(), serde_json::json!([before, state.v, keep]));
                self.emit("pushStep", &mut ctx);
            }
            keep
        });
        pending.append(&mut self.pushes);
        self.pushes = pending;
        pulls.retain(|p| p.end > self.tick_count + 1);
        pulls.append(&mut self.pulls);
        self.pulls = pulls;
    }

    /// forceLevel(e, force): round(force) − its current 重量等级
    pub fn force_level(&mut self, e: UId, force: f64) -> f64 { crate::jsmath::round(fin(force, 0.0)) - self.units[e].s().mass_level }

    /// _displaceable(e): a living enemy, not a leader, not 失衡免疫 (noDisplace), not a 静态刚体
    pub fn displaceable(&mut self, e: UId) -> bool {
        let u = &self.units[e];
        if !u.alive || u.side != Side::Enemy || u.is_boss { return false; }
        let sb = match &u.def { super::unit::Def::Enemy(d) => d.static_body, _ => false };
        !self.units[e].s().flags.has("noDisplace") && !sb
    }

    /// _staticForce(e, force, pull): a 静态刚体 enters 失衡 for the force's time (no movement)
    fn static_force(&mut self, e: UId, force: f64, pull: bool) {
        let u = &self.units[e];
        let sb = match &u.def { super::unit::Def::Enemy(d) => d.static_body, _ => false };
        if !(u.alive && u.side == Side::Enemy && !u.is_boss && sb) || self.units[e].s().flags.has("noDisplace") { return; }
        let level = self.force_level(e, force);
        if level >= -2.0 { self.unbalance(e, if pull { crate::jsmath::max(UNBALANCE_MIN, pull_unbalance(level)) } else { UNBALANCE_MIN }); }
    }

    /// _unbalance(e, dur): the 失衡 state until now + dur (a longer running one is kept)
    pub fn unbalance(&mut self, e: UId, dur: f64) {
        if !(dur > 0.0) || !self.units[e].alive { return; }
        let until = self.time + dur;
        if !(self.units[e].unbalance_until >= until) { self.units[e].unbalance_until = until; }
        self.cut_attack_stand(e);
        self.units[e].atk_stand_until = f64::NEG_INFINITY;
    }

    /// push(e, force, opts): the official distance of its 受力等级, radial or directional; returns the tiles moved
    pub fn push(&mut self, e: UId, force: f64, o: PushOpts) -> f64 {
        if !self.displaceable(e) { self.static_force(e, force, false); return 0.0; }
        let mut level = self.force_level(e, force);
        let (ex, ey) = (self.units[e].x, self.units[e].y);
        let (fx0, fy0) = o.from.map(|f| (fin(self.units[f].x, ex), fin(self.units[f].y, ey))).unwrap_or((ex, ey));
        let (vx, vy) = (ex - fx0, ey - fy0); let d = hypot(vx, vy);
        let (mut ux, mut uy) = (0.0, 0.0);
        let (dir_x, dir_y) = o.dir.map(|(x, y)| (fin(x, 0.0), fin(y, 0.0))).unwrap_or((0.0, 0.0));
        let dl = hypot(dir_x, dir_y);
        if dl > 0.0 {
            ux = dir_x / dl; uy = dir_y / dl;
            if o.from.is_some() && !o.fixed && (d < PUSH_DIRECTIONAL_MIN_DIST || (!o.fixed_angle && vx * ux + vy * uy < d * std::f64::consts::FRAC_1_SQRT_2)) {
                level -= 2.0;
                if d > 1e-6 { ux = vx / d; uy = vy / d; }
            }
        } else if d > 1e-6 { ux = vx / d; uy = vy / d; }
        else if let (false, Some(f)) = (o.inward, o.from) { let (r, c) = self.units[f].dir.vec(); ux = c as f64; uy = r as f64; }
        else { return 0.0; }
        let mut dist = push_tiles(level, o.effect);
        if o.inward && !(dl > 0.0) { ux = -ux; uy = -uy; dist = crate::jsmath::min(dist, crate::jsmath::max(0.0, d - PULL_STOP_RADIUS)); }
        let hold = push_unbalance(level);
        let effect = o.effect || (o.dir.is_none() && crate::calibration::full());
        if self.has_hook("pushImpulse") {
            let mut ctx = Ctx { source: o.from, target: Some(e), amount: level, ..Default::default() };
            ctx.extra.insert("motion".into(), serde_json::json!([[ux, uy], effect]));
            self.emit("pushImpulse", &mut ctx);
        }
        if self.kind == "normal" && crate::calibration::full() && !o.inward && hold > 0. {
            let dv = impulse(level);
            if let Some(state) = self.pushes.iter_mut().find(|m| m.id == e) {
                state.add((ux * dv, uy * dv), effect);
            } else {
                let mut state = PushMotion { id: e, ..Default::default() };
                state.add((ux * dv, uy * dv), effect);
                self.pushes.push(state);
            }
            // Navigation velocity and impulse velocity are separate state.
            if !crate::calibration::full() {
                self.units[e].route.motion.velocity = (0., 0.);
            }
            self.unbalance(e, UNBALANCE_MIN);
            return 0.; // actual movement is deferred to the physics pass
        }
        let moved = self.displace(e, (ux, uy), dist);
        if hold > 0.0 { self.unbalance(e, if moved > 0.0 { hold } else { UNBALANCE_MIN }); }
        moved
    }

    /// pull(e, force, { to, center, stop }): towards `to`, until within `stop` of `center` (急停); returns the tiles moved
    pub fn pull(&mut self, e: UId, force: f64, to: (f64, f64), center: Option<UId>, stop: f64) -> f64 {
        if let Some(c) = center { if self.units[c].side == Side::Ally && self.units[e].blocked_by == Some(c) { return 0.0; } }
        if !self.displaceable(e) { self.static_force(e, force, true); return 0.0; }
        let level = self.force_level(e, force);
        let hold = pull_unbalance(level);
        if !(hold > 0.0) { return 0.0; }
        let (ex, ey) = (self.units[e].x, self.units[e].y);
        let (tx, ty) = (fin(to.0, ex), fin(to.1, ey));
        let (dx, dy) = (tx - ex, ty - ey); let d0 = hypot(dx, dy);
        if !(d0 > 1e-6) { self.unbalance(e, hold); return 0.0; }
        let (ux, uy) = (dx / d0, dy / d0);
        let mut full = d0;
        let (cx, cy) = center.map(|c| (fin(self.units[c].x, tx), fin(self.units[c].y, ty))).unwrap_or((tx, ty));
        let r = crate::jsmath::max(0.0, fin(stop, 0.0));
        let (wx, wy) = (ex - cx, ey - cy); let (wu, w2) = (wx * ux + wy * uy, wx * wx + wy * wy);
        if w2 <= r * r { full = 0.0; }
        else { let disc = wu * wu - w2 + r * r; if disc >= 0.0 { let t = -wu - disc.sqrt(); if t >= 0.0 { full = crate::jsmath::min(full, t); } } }
        let dist = if level >= 0.0 { full } else if level == -1.0 { crate::jsmath::min(full, PULL_WEAK_SHARE * d0) } else { crate::jsmath::min(full, PULL_CRAWL) };
        let moved = if dist > 1e-6 { self.displace(e, (ux, uy), dist) } else { 0.0 };
        self.unbalance(e, hold);
        moved
    }

    /// pullToFront(e, unit, force): "至面前" — the 拉力起点 PULL_ORIGIN tiles ahead of the ally, 急停 around its centre
    pub fn pull_to_front(&mut self, e: UId, unit: UId, force: f64) -> f64 {
        let (r, c) = self.units[unit].dir.vec();
        let to = (self.units[unit].x + c as f64 * PULL_ORIGIN, self.units[unit].y + r as f64 * PULL_ORIGIN);
        self.pull(e, force, to, Some(unit), PULL_STOP_RADIUS)
    }

    /// displace(e, dir, distance): the raw mover, 0.1-tile steps over the tiles its motion may cross
    pub fn displace(&mut self, e: UId, dir: (f64, f64), distance: f64) -> f64 {
        if !self.displaceable(e) { return 0.0; }
        let (dxv, dyv) = (fin(dir.0, 0.0), fin(dir.1, 0.0));
        let len = hypot(dxv, dyv);
        if !(len > 0.0) { return 0.0; }
        let eff = crate::jsmath::min(fin(distance, 0.0), MAX_TRAVEL);
        if !(eff > 0.0) { return 0.0; }
        let (ux, uy) = (dxv / len, dyv / len);
        let mut moved = 0.0;
        while moved + 1e-9 < eff {
            let s = crate::jsmath::min(0.1, eff - moved);
            let (nx, ny) = (self.units[e].x + ux * s, self.units[e].y + uy * s);
            let (r, c) = (crate::jsmath::round(ny) as i32, crate::jsmath::round(nx) as i32);
            let ok = if self.units[e].motion == "FLY" { self.grid.in_rect(r, c) } else { self.grid.ground_passable(r, c, false) };
            if !ok { break; }
            self.units[e].x = nx; self.units[e].y = ny; moved += s;
        }
        if moved > 0.0 {
            self.unblock(e);
            self.cut_attack_stand(e);
            self.units[e].atk_stand_until = f64::NEG_INFINITY;
            self.units[e].route.pts = None;
        }
        moved
    }
}
