//! Optional ground steering in ordinary battles. The route chooses a
//! heading. Acceleration changes velocity, not the target or the attack
//! radius. All coordinates are in tiles, with +y toward the upper row.
use crate::{detmath::hypot, grid::Grid};

type Vec2 = (f64, f64);

#[derive(Clone, Debug, Default)]
pub struct Motion {
    pub(super) separation: Option<Separation>,
    pub velocity: Vec2,
    // Explicit integration only on the return to walking after a shot.
    pub(super) restart: bool,
    // Position of the body relative to the navigation cursor.
    pub offset: Vec2,
    wall: Vec2,
    next_wall_tick: u64,
}

// A block offset has no attack interruption, acceleration or cursor reset.
#[derive(Clone, Debug)]
pub(super) struct Separation {
    pub goal: Vec2,
    left: u8,
}
impl Separation {
    pub fn new(goal: Vec2) -> Self {
        // Estimated at 2x. Not a published duration.
        Self { goal, left: 6 }
    }
    pub fn advance(&mut self, at: Vec2) -> (Vec2, bool) {
        let pos = add(at, mul(sub(self.goal, at), 1. / self.left as f64));
        self.left -= 1;
        (pos, self.left != 0)
    }
}

/// Prefer the radial endpoint. If obstructed, search the same circle in
/// both directions. With no legal endpoint, leave the unit in place.
pub(super) fn clear_ring(center: Vec2, desired: Vec2, clear: impl Fn(Vec2) -> bool) -> Option<Vec2> {
    if clear(desired) { return Some(desired); }
    let (x, y) = sub(desired, center);
    for step in 1..=180 {
        let angle = step as f64 * (std::f64::consts::PI / 180.);
        let c = crate::detmath::cos(angle);
        let s = crate::detmath::sin(angle);
        for dy in [s, -s] {
            let candidate = add(center, (x * c - y * dy, x * dy + y * c));
            if clear(candidate) { return Some(candidate); }
        }
    }
    None
}

/// For a blocked radial endpoint, compare both legal arcs by the
/// incoming side of the walking unit. Never cross to an illegal point.
pub(super) fn approach_ring(center: Vec2, goal: Vec2, velocity: Vec2, clear: impl Fn(Vec2) -> bool) -> Option<Vec2> {
    if clear(goal) { return Some(goal); }
    clear_ring(center, goal, |q| dot(sub(q, center), velocity) <= 0. && clear(q))
        .or_else(|| clear_ring(center, goal, clear))
}

#[test]
fn inner_offset_preserves_radius_and_progresses_once_per_step() {
    let p = (3., 5.);
    let mut from = (3., 4.9);
    let goal = clear_ring(p, ring(p, from).unwrap(), |q| q.1 >= 4.6).unwrap();
    assert!((hypot(goal.0 - p.0, goal.1 - p.1) - 0.5).abs() < 1e-8);
    assert!(goal.1 >= 4.6 && goal.1 < 4.61);
    let mut path = Separation::new(goal);
    for i in 1..=6 {
        let (next, more) = path.advance(from);
        assert_eq!(more, i < 6);
        assert!(next.1 < from.1);
        from = next;
    }
    assert_eq!(from, goal);
    assert!(clear_ring(p, goal, |_| false).is_none());
}

pub fn tile(p: Vec2) -> (i32, i32) {
    (crate::jsmath::round(p.1) as i32, crate::jsmath::round(p.0) as i32)
}

fn dot(a: Vec2, b: Vec2) -> f64 { a.0 * b.0 + a.1 * b.1 }
fn sub(a: Vec2, b: Vec2) -> Vec2 { (a.0 - b.0, a.1 - b.1) }
fn add(a: Vec2, b: Vec2) -> Vec2 { (a.0 + b.0, a.1 + b.1) }
fn mul(a: Vec2, k: f64) -> Vec2 { (a.0 * k, a.1 * k) }

fn norm(a: Vec2) -> Vec2 {
    let n = hypot(a.0, a.1);
    if n <= 1e-10 { (0., 0.) } else { mul(a, n.recip()) }
}

fn clamp(a: Vec2, limit: f64) -> Vec2 {
    if dot(a, a) > limit * limit { mul(norm(a), limit) } else { a }
}

// Ground defaults in the movement analysis referenced in the calibration
// notes. Keep velocity while stopped. Limit both acceleration and speed.
fn accelerate(old: Vec2, dir: Vec2, wall: Vec2, speed: f64, dt: f64) -> Vec2 {
    if speed <= 0. { return (0., 0.); }
    let force = mul(wall, (hypot(old.0, old.1) / speed).max(0.5));
    let accel = clamp(add(mul(sub(mul(dir, speed), old), 8.), force), 10.);
    clamp(add(old, mul(accel, dt)), speed)
}

// Adjacent walls contribute only within 0.25 tiles of the appropriate
// sample on the foot line. A diagonal must overlap along both axes.
fn pressure(p: Vec2, dx: f64, dy: f64) -> Vec2 {
    let x = (p.0 + 0.2 * dx) * dx - 0.25;
    let y = (p.1 - 0.2) * dy - 0.25;
    if dy == 0. { (-dx * x.max(0.), 0.) }
    else if dx == 0. { (0., -dy * y.max(0.)) }
    else if x > 0. && y > 0. { mul((dx, dy), -0.5 * (x + y)) }
    else { (0., 0.) }
}

fn avoidance(grid: &Grid, cursor: Vec2, body: Vec2, dir: Vec2) -> Vec2 {
    let (r, c) = tile(cursor);
    let local = sub(body, (c as f64, r as f64));
    let free = grid.ground_passable(r, c, false);
    let mut a = (0., 0.);
    let mut best = 3;
    for (dx, dy) in [(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1),(-1,0),(-1,1)] {
        if !grid.in_rect(r + dy, c + dx) { continue; }
        let pass = grid.ground_passable(r + dy, c + dx, false);
        if !free && pass && dx * dx + dy * dy < best {
            a = (dx as f64, dy as f64);
            best = dx * dx + dy * dy;
        } else if free && !pass {
            a = add(a, pressure(local, dx as f64, dy as f64));
        }
    }
    let n = norm(a);
    sub(n, mul(dir, dot(n, dir)))
}

impl Motion {
    pub fn cursor(&self, x: f64, y: f64) -> Vec2 { sub((x, y), self.offset) }

    pub fn advance(&mut self, grid: &Grid, body: Vec2, target: Vec2, speed: f64,
                   dt: f64, tick: u64, use_walls: bool) -> Vec2 {
        let cursor = self.cursor(body.0, body.1);
        let dir = norm(sub(target, cursor));
        if use_walls && tick >= self.next_wall_tick {
            self.wall = avoidance(grid, cursor, body, dir);
            self.next_wall_tick = tick + 3;
        }
        // Explicit versus semi-implicit integration, with the same
        // steering force, speed limits and wall crossing test.
        let previous = self.velocity;
        self.velocity = accelerate(previous, dir, self.wall, speed, dt);
        let delayed = self.restart;
        let mut delta = mul(if delayed { clamp(previous, speed) } else { self.velocity }, dt);
        if self.restart && hypot(self.velocity.0, self.velocity.1) >= speed - 1e-6 {
            self.restart = false;
        }
        let (r, c) = tile(add(body, delta));
        // Reflect a proposed crossing into solid terrain. A destructible
        // obstacle on a walkable tile uses contact handling instead.
        if use_walls && (r,c) != tile(body) && grid.in_rect(r, c)
            && !grid.ground_passable(r, c, true) {
            let n = norm(sub((c as f64, r as f64), body));
            delta = sub(delta, mul(n, 2. * dot(delta, n)));
        }
        add(body, delta)
    }
}

// Diagnostic endpoint only. No guessed duration or multi-target angular
// slots. Ordinary contacts already outside the inner ring do not move.
pub fn ring(center: Vec2, body: Vec2) -> Option<Vec2> {
    let v = sub(body, center);
    let d = hypot(v.0, v.1);
    if d <= 1e-5 || d >= 0.5 { None } else { Some(add(center, mul(v, 0.5 / d))) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_acceleration_and_turn() {
        let step = |v, d, s| accelerate(v, d, (0.,0.), s, 1. / 30.);
        let mut v = step((0., 0.), (1., 0.), 0.45);
        assert!((v.0 - 0.12).abs() < 1e-9);
        for _ in 0..90 { v = step(v, (1., 0.), 0.45); }
        let w = step(v, (0., 1.), 0.45);
        assert!(w.0 > w.1 && w.1 > 0.);
        let slowed = step(w, (-1., 0.), 0.1);
        assert!(hypot(slowed.0, slowed.1) <= 0.1000001);
        assert!(step((0.,0.), (1.,0.), 3.).0 <= 10. / 30.);
    }
    #[test]
    fn feet_cursor_and_contact_use_distinct_geometry() {
        assert_eq!(pressure((0.,0.), 1., 0.), (0.,0.));
        assert!(pressure((0.10, 0.), 1., 0.).0 < 0.);
        assert!(pressure((0., -0.1), 0., -1.).1 > 0.);
        assert_eq!(pressure((0.13,0.), 1., 1.), (0., 0.));
        let m = Motion { offset: (0.25,-0.125), ..Default::default() };
        assert_eq!(m.cursor(3.25,1.875), (3.,2.));
        assert_eq!(ring((3.,2.), (3.,2.)), None);
        assert_eq!(ring((3.,2.), (3.6,2.)), None);
        assert_eq!(ring((3.,2.), (3.,2.125)), Some((3.,2.5)));
    }
}
