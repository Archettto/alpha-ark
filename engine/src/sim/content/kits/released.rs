//! [web r121, §37.539] Remote drone attacks. One release per owner's strike, independent cooldowns
//! and damage ramps. The original drone keeps its ramp when the skill ends.
use crate::sim::{
    ai::attack_countdown, attack::DmgOpts, professions::{new_pid, DmgMulFn},
    skills::SkillSpec, status::StatusOpts, unit::{UId, Unit}, windup, Battle,
};
use std::{cell::RefCell, rc::Rc};

#[derive(Clone, Default)]
struct Drone {
    lock: Option<UId>,
    cd: f64,
    last: Option<u32>,
    scale: Option<f64>,
}
impl Drone {
    fn advance(&mut self, id: u32, (init, delta, max): (f64, f64, f64)) -> f64 {
        let amount = if self.last == Some(id) {
            (self.scale.unwrap_or(init) + delta).min(max)
        } else { init };
        self.last = Some(id);
        self.scale = Some(amount);
        amount
    }
}
struct Flight { saved: Option<DmgMulFn>, drones: Vec<Drone> }

fn set_trait(unit: &mut Unit, mul: Option<DmgMulFn>) {
    let update = |p: &mut Rc<crate::sim::professions::Profile>| {
        let mut copy = (**p).clone();
        copy.pid = new_pid();
        copy.funnel_mul = mul.clone();
        *p = Rc::new(copy);
    };
    if let Some(p) = unit.profile.as_mut() { update(p); }
    if let Some(s) = unit.ally_swing.as_mut() { update(&mut s.profile); }
}

fn valid(b: &mut Battle, owner: UId, target: UId) -> bool {
    let profile = b.units[owner].profile.clone();
    profile.is_some_and(|p| windup::selectable(b, owner, &p, target))
}

pub fn attach(sk: &mut SkillSpec, count: usize, tag: &'static str, status: &'static str, chance: f64, duration: f64) {
    let state = Rc::new(RefCell::new(None::<Flight>));
    let start = state.clone();
    sk.on_start = Some(Rc::new(move |b,c| {
        let unit = &mut b.units[c.unit];
        let mut drones = vec![Drone::default(); count];
        drones[0].last = unit.funnel_target;
        drones[0].scale = unit.funnel_scale;
        let saved = unit.profile.as_ref().and_then(|p| p.funnel_mul.clone());
        *start.borrow_mut() = Some(Flight { saved, drones });
        set_trait(unit, None);
    }));
    let send = state.clone();
    sk.on_attack = Some(Rc::new(move |b,c| {
        let Some(&t) = c.targets.first() else { return };
        if !valid(b, c.unit, t) { return; }
        if let Some(f) = send.borrow_mut().as_mut() {
            for d in &mut f.drones {
                if d.lock.is_none() { d.lock = Some(t); d.cd = 0.; }
            }
        }
    }));
    let tick = state.clone();
    sk.on_tick = Some(Rc::new(move |b,c| {
        let u = c.unit;
        for i in 0..count {
            let Some(t) = tick.borrow().as_ref().and_then(|f| f.drones[i].lock) else { continue };
            let usable = valid(b,u,t);
            let scale = {
                let mut guard = tick.borrow_mut();
                let Some(f) = guard.as_mut() else { return };
                let d = &mut f.drones[i];
                if !usable { d.lock = None; continue; }
                d.cd = attack_countdown(d.cd, c.dt);
                if d.cd > 0. { continue; }
                let ramp = b.units[u].profile.as_ref().and_then(|p| p.funnel).unwrap_or((0.2,0.15,1.1));
                d.cd = b.units[u].s().interval;
                d.advance(b.units[t].id, ramp)
            };
            let stats = b.units[u].s();
            let amount = stats.atk * stats.atk_scale_mul * scale;
            // Damage can kill the owner through reflection. Hold no state borrow across it.
            b.deal_damage(Some(u),t,DmgOpts { amount, typ:"arts".into(), is_skill:true,
                is_attack:false, tags:vec!["skill".into(),"drone".into(),tag.into()], ..Default::default() });
            if b.units[t].alive && duration > 0. && b.rng.chance(chance) {
                b.apply_status(t,status,StatusOpts { duration:Some(duration), source:Some(u), ..Default::default() });
            }
            if tick.borrow().is_none() { return; }
        }
    }));
    sk.on_end = Some(Rc::new(move |b,c| {
        if let Some(f) = state.borrow_mut().take() {
            let unit = &mut b.units[c.unit];
            unit.funnel_target = f.drones[0].last;
            unit.funnel_scale = f.drones[0].scale;
            set_trait(unit, f.saved);
        }
    }));
}

#[test]
fn ramps_are_per_drone_and_reset_on_retarget() {
    let mut a = Drone::default();
    let mut b = Drone::default();
    let ramp = (0.2, 0.15, 1.1);
    assert_eq!(a.advance(1,ramp), 0.2);
    assert_eq!(a.advance(1,ramp), 0.35);
    assert_eq!(b.advance(1,ramp), 0.2);
    assert_eq!(a.advance(2,ramp), 0.2);
    for _ in 0..10 { a.advance(2,ramp); }
    assert_eq!(a.scale, Some(1.1));
}
