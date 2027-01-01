//! server/sim/projectiles.js: projectile flight (chasing a target's live position) and impact.
use super::hooks::Ctx;
use super::unit::UId;
use super::Battle;
use crate::detmath::hypot;
use std::rc::Rc;

pub const PROJECTILE_SPEED: f64 = 12.0;
pub fn speed_of(visual: &str) -> f64 {
    match visual { "arrow" => 14.0, "bolt" => 11.0, "bomb" => 8.0, "lob" => 8.0, "orb" => 10.0, "drone" => 16.0, "enemy" => 10.0, "boomerang" => 15.0, "droneBomb" => 5.0, _ => PROJECTILE_SPEED }
}
/// onHit(battle, target (alive, same deployment) or None, x, y)
pub type ProjHit = Rc<dyn Fn(&mut Battle, Option<UId>, f64, f64)>;
pub struct ProjSpec { pub from: UId, pub target: UId, pub speed: f64, pub source: Option<UId>, pub hit_dead: bool, pub on_hit: ProjHit, pub from_xy: Option<(f64, f64)>, pub visual: &'static str }
pub struct Projectile {
    // Optional next-tick movement, independent of impact and attack recovery.
    wait_on_tick: Option<u64>,
    pub pierces: bool, pub x: f64, pub y: f64, pub target: Option<UId>, pub tseq: u64, pub tx: f64, pub ty: f64, pub speed: f64, pub on_hit: ProjHit, pub hit_dead: bool, pub age: f64, pub max_age: f64,
    pub source: Option<UId>, pub speed_changeable: bool, pub removable: bool,
    /// logos S3: (original speed, the slowing units' ids)
    pub slowed: Option<(f64, Vec<u32>)>,
    /// identity (JS: the projectile object): Battle.proj_seq at its creation
    pub seq: u64,
    /// identity of the projectile object (content keeps per-projectile state by it: 余's fire-wall WeakMap) — = seq
    pub id: u64 }

impl Battle {
    fn trace_flight(&mut self, source: Option<UId>, target: Option<UId>, pid: u64, speed: f64, stage: &'static str) {
        if !self.has_hook("flightTrace") { return; }
        let mut c = Ctx { source, target, ..Default::default() };
        c.extra.insert("pid".into(), pid.into());
        c.extra.insert("stage".into(), stage.into());
        c.extra.insert("speed".into(), speed.into());
        self.emit("flightTrace", &mut c);
    }
    /// addProjectile({ from, target, speed, visual, source, hitDead, onHit }): `source ?? from` (a unit `from`; a bare
    /// {x, y} start — from_xy here — has no id, so no fallback)
    pub fn add_projectile(&mut self, p: ProjSpec) -> u64 {
        // Include targeted enemy shots using the shared "enemy" visual,
        // including custom attacks that use that tag. Point shots and heals are separate.

        self.add_targeted(p, false.then_some(self.tick_count))
    }
    pub(crate) fn add_heal_projectile(&mut self, p: ProjSpec) {
        self.add_next_projectile(p);
    }
    pub(crate) fn add_next_projectile(&mut self, p: ProjSpec) -> u64 {
        self.add_targeted(p, Some(self.tick_count))
    }
    fn add_targeted(&mut self, p: ProjSpec, wait_on_tick: Option<u64>) -> u64 {
        let (fx, fy) = p.from_xy.unwrap_or((self.units[p.from].x, self.units[p.from].y));
        let (fx, fy) = (if fx.is_finite() { fx } else { 0.0 }, if fy.is_finite() { fy } else { 0.0 });
        let t = &self.units[p.target];
        let proj = Projectile { wait_on_tick, pierces: false, x: fx, y: fy, target: Some(p.target), tseq: t.deploy_seq, tx: if t.x.is_finite() { t.x } else { fx }, ty: if t.y.is_finite() { t.y } else { fy },
            speed: if p.speed.is_finite() && p.speed >= 0.0 { p.speed } else { PROJECTILE_SPEED }, on_hit: p.on_hit, hit_dead: p.hit_dead, age: 0.0, max_age: 10.0,
            source: p.source.or(if p.from_xy.is_none() { Some(p.from) } else { None }), speed_changeable: p.visual != "none" && !p.visual.is_empty(), removable: p.visual != "none" && !p.visual.is_empty(), slowed: None, seq: { self.proj_seq += 1; self.proj_seq }, id: self.proj_seq };
        let seq = proj.seq;
        if self.has_hook("shotPath") && self.units[p.from].side == super::unit::Side::Enemy {
            let mut c = Ctx { source: proj.source, target: proj.target, amount: proj.speed,
                value: serde_json::json!([seq,fx,fy,proj.tx,proj.ty,wait_on_tick]), ..Default::default() };
            self.emit("shotPath", &mut c);
        }
        self.trace_flight(proj.source, proj.target, seq, proj.speed, "launch");
        self.projectiles.push(proj);
        seq
    }
    /// addProjectile({ from, to: {x, y}, speed, source, visual, onHit }): a point shot (no target; 盐坨子炮)
    pub fn add_point_projectile(&mut self, from: UId, to: (f64, f64), speed: f64, source: Option<UId>, visual: &'static str, on_hit: ProjHit) -> u64 {
        let (fx, fy) = (self.units[from].x, self.units[from].y);
        let (fx, fy) = (if fx.is_finite() { fx } else { 0.0 }, if fy.is_finite() { fy } else { 0.0 });
        let proj = Projectile { wait_on_tick: None, pierces: false, x: fx, y: fy, target: None, tseq: 0, tx: if to.0.is_finite() { to.0 } else { fx }, ty: if to.1.is_finite() { to.1 } else { fy },
            speed: if speed.is_finite() && speed >= 0.0 { speed } else { PROJECTILE_SPEED }, on_hit, hit_dead: false, age: 0.0, max_age: 10.0,
            source: source.or(Some(from)), speed_changeable: visual != "none" && !visual.is_empty(), removable: visual != "none" && !visual.is_empty(), slowed: None, seq: { self.proj_seq += 1; self.proj_seq }, id: self.proj_seq };
        let seq = proj.seq;
        self.trace_flight(proj.source, proj.target, seq, proj.speed, "launch");
        self.projectiles.push(proj);
        seq
    }
    /// ProjectileSystem.update(dt)
    pub fn projectiles_update(&mut self, dt: f64) {
        self.projectiles_through(dt,self.proj_seq);
    }
    #[inline(never)] pub(super) fn projectiles_through(&mut self, dt: f64, limit: u64) {
        if self.projectiles.is_empty() { return; }
        let moving = std::mem::take(&mut self.projectiles);
        let mut keep = vec![]; let mut arrived = vec![];
        for mut p in moving {
            if p.seq > limit || p.wait_on_tick == Some(self.tick_count) { keep.push(p); continue; }
            p.age += dt;
            if let Some(t) = p.target {
                let u = &self.units[t];
                if u.alive && !u.hidden && u.deploy_seq == p.tseq { if u.x.is_finite() { p.tx = u.x; } if u.y.is_finite() { p.ty = u.y; } }
                else if !p.hit_dead {
                    self.trace_flight(p.source, p.target, p.seq, p.speed, "lost");
                    continue;
                }
                else { p.target = None; }
            }
            let (dx, dy) = (p.tx - p.x, p.ty - p.y);
            let d = hypot(dx, dy);
            let step = p.speed * dt;
            // A time-limited piercing projectile stops at its last physical
            // position even if slowed. Ordinary target-seeking shots keep
            // their historical expiry behaviour.
            let expired = p.pierces && p.age + 1e-9 >= p.max_age;
            let lands = d <= step || (!p.pierces && p.age >= p.max_age);
            if lands { p.x = p.tx; p.y = p.ty; } else { p.x += (dx / d) * step; p.y += (dy / d) * step; }
            if self.has_hook("projectileStep") {
                // ctx.projectile: its source, position, speed, removable and identity
                let mut c = Ctx { source: p.source, ..Default::default() };
                for (k, v) in [("pid", serde_json::json!(p.id)), ("x", p.x.into()), ("y", p.y.into()), ("speed", p.speed.into()), ("removable", p.removable.into())] { c.extra.insert(k.into(), v); }
                self.emit("projectileStep", &mut c);
                if c.cancel {
                    self.trace_flight(p.source, p.target, p.seq, p.speed, "cancel");
                    continue;
                }
            }
            if p.pierces && !lands && !expired {
                self.safe("projectile.onPass", |b| (p.on_hit)(b, None, p.x, p.y));
            }
            if lands || expired { arrived.push(p); } else { keep.push(p); }
        }
        let spawned = std::mem::take(&mut self.projectiles);
        keep.extend(spawned);
        self.projectiles = keep;
        for p in arrived {
            // A previous arrival in this same pass can retire the target.
            // Apply the same loss policy as in flight, including the identity
            // of its deployment. Point shots and hit_dead impacts still fire.
            let t = p.target.filter(|&t| {
                let u = &self.units[t];
                u.alive && !u.hidden && u.deploy_seq == p.tseq
            });
            if p.target.is_some() && t.is_none() && !p.hit_dead {
                self.trace_flight(p.source, p.target, p.seq, p.speed, "lost");
                continue;
            }
            self.trace_flight(p.source, t, p.seq, p.speed, "arrive");
            let f = p.on_hit.clone();
            let (x, y) = (p.x, p.y);
            self.safe("projectile.onHit", |b| f(b, t, x, y));
        }
    }
    pub fn projectiles_clear(&mut self) { self.projectiles.clear(); }
}

#[cfg(test)]
#[test]
fn phase1_projectile_snapshot_holds_new_shots_but_not_older_ones() {
    use serde_json::json;
    use std::cell::Cell;
    let data=Rc::new(crate::sim::combat_fixture());
    let mut b=Battle::new(data,&json!({"kind":"normal","stageId":"act3autochess_m02",
        "players":[{"playerId":"probe","coords":"field","units":[
        {"uid":1,"kind":"chess","chessId":"chess_char_4_21_a","skillIndex":0,"row":10,"col":4,"dir":"RIGHT","items":[]}]}]}),1,"probe");
    b.start();
    let a=b.ally_units[0];
    let hits=Rc::new(Cell::new(0));
    let make=|| {
        let n=hits.clone();
        ProjSpec {from:a,target:a,speed:10.,source:Some(a),hit_dead:false,from_xy:None,visual:"enemy",
            on_hit:Rc::new(move |_,_,_,_| n.set(n.get()+1))}
    };
    b.add_projectile(make());
    let snapshot=b.proj_seq;
    b.add_projectile(make());
    let more=hits.clone();
    let xy=(b.units[a].x,b.units[a].y);
    b.add_point_projectile(a,xy,10.,Some(a),"orb",Rc::new(move |_,_,_,_|more.set(more.get()+1)));
    b.projectiles_through(b.dt,snapshot);
    assert_eq!(hits.get(),1);
    assert_eq!(b.projectiles.len(),2);
    assert!(b.projectiles.iter().all(|p|p.age==0.));
    b.tick_count+=1;
    b.projectiles_through(b.dt,b.proj_seq);
    assert_eq!(hits.get(),3);
    assert!(b.projectiles.is_empty());
}
