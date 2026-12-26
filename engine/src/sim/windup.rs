//! Attack clips and ability rules read from the PC client resources (attack_clips.json, attack_rules.json).
use super::ai::{acquire_targets, perform_attack};
use super::professions::Profile;
use super::unit::{Def, Side, UId, Unit};
use super::Battle;
use std::{collections::HashMap, rc::Rc, sync::OnceLock};

type Clip = [u32; 2]; // duration, first OnAttack (30 Hz)
type Table = HashMap<String, HashMap<String, Option<Clip>>>;

// Standard builds fix every path. Only audit-switches builds parse the switches.
#[derive(Default)]
struct Experiment {
    clock: bool,
    target: bool,
    control: bool,
    link: bool,
    transition: bool,
    share: bool,
}

const CORRECTED: Experiment = Experiment {
    clock: true, target: true, control: true, link: true, transition: true, share: true,
};

#[cfg(not(feature = "audit-switches"))]
#[inline]
const fn experiment() -> &'static Experiment { &CORRECTED }

#[cfg(feature = "audit-switches")]
fn experiment() -> &'static Experiment {
    static MODE: OnceLock<Experiment> = OnceLock::new();
    MODE.get_or_init(|| {
        let mut e = Experiment::default();
        let names = std::env::var("SH_STRIKE_PROFILE").unwrap_or_default();
        for name in names.split(',').map(str::trim) {
            match name {
                "" => (),
                "all" => e = CORRECTED,
                "clock" => e.clock = true,
                "target" => e.target = true,
                "control" => e.control = true,
                "link" => e.link = true,
                "transition" => e.transition = true,
                "share" => e.share = true,
                _ => panic!("unknown SH_STRIKE_PROFILE component {name}"),
            }
        }
        e
    })
}

pub(super) fn settled_links() -> bool {
    crate::realfix::on(crate::realfix::STRIKECLIP) && experiment().share
}

pub(super) fn periodic_links() -> bool {
    crate::realfix::on(crate::realfix::STRIKECLIP) && experiment().link
}

#[derive(Clone, Copy, Default, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
enum Reselect {
    #[default]
    Legacy,
    Spell,
    Dead,
}

#[derive(Clone, Copy, Default, serde::Deserialize)]
struct Rule {
    scale: Option<f32>,
    delay: Option<f32>,
    #[serde(default)]
    detach: bool,
    #[serde(default)]
    reselect: Reselect,
}

struct Clips {
    frames: HashMap<String, Option<Clip>>,
    rules: HashMap<String, Rule>,
}

// [web r123, §37.545] Clips of the attack on a blocked enemy, in 30 Hz spine frames.
fn blocked_clip(id: &str, key: &str) -> Option<Clip> {
    match (id, key) {
        ("char_193_frostl", "base") => Some([35, 15]),
        ("char_194_leto", "base") => Some([39, 14]),
        ("char_140_whitew", "base" | "1") => Some([35, 14]),
        _ => None,
    }
}

#[test]
fn combat_is_not_a_global_speedup() {
    assert_eq!(blocked_clip("char_140_whitew", "1"), Some([35, 14]));
    assert_eq!(blocked_clip("char_194_leto", "base"), Some([39, 14]));
    assert_eq!(blocked_clip("char_194_leto", "1"), None);
}

fn clip(unit: &Unit) -> Option<(Clip, Rule)> {
    static TABLE: OnceLock<HashMap<String, Clips>> = OnceLock::new();
    let Def::Op(d) = &unit.def else { return None };
    let table = TABLE.get_or_init(|| {
        let frames: Table = serde_json::from_str(include_str!("attack_clips.json")).unwrap();
        let mut rules: HashMap<String, HashMap<String, Rule>> =
            serde_json::from_str(include_str!("attack_rules.json")).unwrap();
        frames
            .into_iter()
            .map(|(name, frames)| {
                let rules = rules.remove(&name).unwrap_or_default();
                (name, Clips { frames, rules })
            })
            .collect()
    });
    let row = table.get(d.char_id.as_deref().unwrap_or(&d.id))?;
    let active = unit
        .skill
        .as_ref()
        .is_some_and(|s| s.active && s.kind != "passive");
    let index = d.skill.as_ref().and_then(|s| s.index).unwrap_or(0);
    let skill_key = active.then(|| index.to_string());
    let key = skill_key
        .as_deref()
        .filter(|k| row.frames.contains_key(*k))
        .unwrap_or("base");
    // Explicit null means this skill has its own cadence. A fallback animation
    // does not prove that an unclassified skill shares the default selector.
    let event = (*row.frames.get(key)?)?;
    // The decision belongs to the beginning of the swing, not to the hit tick.
    let event = if crate::realfix::on(crate::realfix::BLOCKCLIP) && !unit.blocking.is_empty() {
        blocked_clip(d.char_id.as_deref().unwrap_or(&d.id), key).unwrap_or(event)
    } else { event };
    let rule = if !(active && key == "base") {
        row.rules.get(key).copied().unwrap_or_default()
    } else {
        Rule::default()
    };
    Some((event, rule))
}

// Normal playback without dynamic animation slowdowns. Unity advances the
// single-precision track in OnLateTick, after the attack coroutine has polled.
// A marker reached during that update is observable on the next poll.
fn client_ticks(
    [duration, hit]: Clip,
    interval: f64,
    dt: f64,
    cap: f32,
    delay: Option<f32>,
) -> u64 {
    let length = duration as f32 / 30.;
    let mut ratio = (interval as f32 / length).max(0.1);
    if cap >= 0.0 {
        ratio = ratio.min(cap);
    }
    let timeout = ratio * length;
    if let Some(seconds) = delay {
        return super::fixed::wait_ticks((seconds * ratio).min(timeout), dt);
    }
    let limit = super::fixed::wait_ticks(timeout, dt);
    let step = dt as f32 * ratio.recip();
    let marker = hit as f32 / 30.;
    let mut elapsed = 0.0_f32;
    for tick in 1..limit {
        elapsed += step;
        if elapsed >= marker {
            return tick;
        }
    }
    limit
}

// The simulation consumes a marker on the next update. Convert from animation
// frames to battle ticks only once (boss battles use a different tick rate).
pub(super) fn ticks([duration, hit]: Clip, interval: f64, dt: f64) -> u64 {
    let hz = dt.recip().round();
    let speed_scale = (interval * 30.0 / duration.max(1) as f64).min(1.0);
    let marker = hit as f64 * hz / 30.0 * speed_scale;
    let cycle = (interval * hz - 1e-9).ceil().max(1.0) as u64;
    cycle.min((marker + 1e-9).floor() as u64 + 1)
}

pub(super) struct Swing {
    at: u64,
    seq: u64,
    targets: Vec<(UId, u64)>,
    pub(super) profile: Rc<Profile>,
    detach: bool,
    reselect: Reselect,
}

impl Swing {
    pub(super) fn due(&self) -> u64 { self.at }
    pub(super) fn target_ids(&self) -> Vec<UId> { self.targets.iter().map(|x| x.0).collect() }
}

// While holding the old target, the healer cannot pre-lock a replacement.
// On the due frame resolve() may discard it and start a fresh full windup.
fn hold_lost_heal(direct: bool, wait: bool, tick: u64, due: u64) -> bool {
    direct && wait && tick < due
}

pub(super) fn start(b: &mut Battle, u: UId, profile: Rc<Profile>, targets: Vec<UId>) {
    let unit = &mut b.units[u];
    let event = if crate::realfix::on(crate::realfix::STRIKECLIP) {
        clip(unit)
    } else {
        None
    };
    if let Some((event, rule)) = event {
        let interval = unit.s().interval;
        let delay = match rule.scale {
            Some(cap) if experiment().clock => client_ticks(event, interval, b.dt, cap, rule.delay),
            _ => ticks(event, interval, b.dt),
        };
        let seq = unit.deploy_seq;
        super::ai::trace_lock(b, u, &targets, delay);
        b.units[u].ally_swing = Some(Box::new(Swing {
            at: b.tick_count + delay,
            seq,
            targets: targets.into_iter().map(|t| (t, b.units[t].deploy_seq)).collect(),
            profile,
            detach: rule.detach,
            reselect: if experiment().target {
                rule.reselect
            } else {
                Reselect::Legacy
            },
        }));
    } else {
        perform_attack(b, u, &profile, targets, false);
    }
}

// AttackState.OnExit interrupts the cast. The ability timer keeps ticking
// in Entity.OnTick, even while the character state machine cannot attack.
pub(super) fn controlled(unit: &mut Unit) -> bool {
    if !crate::realfix::on(crate::realfix::STRIKECLIP) || !experiment().control
        || !unit.alive || !unit.deployed || unit.hidden {
        return false;
    }
    // Aggregate flags, including named boss buffs. Unit::s folds sleep,
    // freeze and levitation into the same action lock as stun.
    let flags = unit.s().flags;
    flags.has("stun") || flags.has("disarm") || flags.has("actionLock")
}

// Changing modes detaches the old attack. The outgoing component decides
// whether the cast is interrupted. A projectile already in flight is separate.
pub(super) fn leave_mode(unit: &mut Unit) {
    if experiment().transition && unit.ally_swing.as_ref().is_some_and(|s| s.detach) {
        cancel(unit);
    }
}

pub(super) fn enter_cast(unit: &mut Unit) {
    if experiment().transition && unit.ally_swing.is_some() {
        cancel(unit);
    }
}

pub(super) fn cancel(unit: &mut Unit) {
    if unit.ally_swing.take().is_some() && !controlled(unit) {
        unit.atk_cd = 0.0;
    }
}

pub(super) fn blocked(unit: &mut Unit, p: &Profile) -> bool {
    p.no_attack
        || (p.no_attack_unless_skill && !unit.skill.as_ref().is_some_and(|s| s.active))
        || unit.s().flags.has("disarm")
        || unit.skill.as_ref().is_some_and(|s| s.cast.is_some())
}

pub(super) fn selectable(b: &mut Battle, u: UId, p: &Profile, t: UId) -> bool {
    if !b.units[t].alive {
        return false;
    }
    if p.heal.is_some() && p.dmg_type == "heal" {
        return b.units[t].side == Side::Ally && b.units[t].deployed && !b.is_ally_target(t);
    }
    if b.units[t].side == Side::Enemy {
        b.can_target_enemy(Some(u), t, Some(p.rule()))
            && !p.skip_enemy.as_ref().is_some_and(|skip| skip(b, t))
    } else {
        b.is_ally_target(t)
    }
}

fn still_deployed(b: &Battle, (t, seq): (UId, u64)) -> bool {
    let target = &b.units[t];
    target.alive && target.deployed && target.deploy_seq == seq
}

// Only a FROM_OWNER search is equivalent to a fresh acquire_targets call.
// Keep the original first target until after the death test.
pub(super) fn resolve(b: &mut Battle, u: UId) -> bool {
    let unit = &b.units[u];
    let Some(sw) = unit.ally_swing.as_ref() else {
        return true;
    };
    if sw.seq != unit.deploy_seq {
        b.units[u].ally_swing = None;
        return true;
    }

    let retry = b.kind == "normal" && crate::calibration::full()
        && (!sw.profile.is_skill)
        && matches!(sw.reselect, Reselect::Legacy)
        && !sw.profile.range_aoe && !sw.profile.all_in_range
        && !sw.targets.iter().any(|&t| still_deployed(b, t));
    // Test a full patient at the action marker. Group heals, chains and
    // special attacks must not lose their other targets or change clocks.

    if retry && hold_lost_heal(
        sw.profile.heal.is_some() && sw.profile.dmg_type == "heal",
        false,
        b.tick_count, sw.at,
    ) {
        return false;
    }
    if b.tick_count < sw.at && !retry {
        return false;
    }
    let Swing {
        targets: locked, profile, reselect, ..
    } = *b.units[u].ally_swing.take().unwrap();

    let refresh = match reselect {
        Reselect::Spell => true,
        Reselect::Dead => locked.first().is_none_or(|&t| !still_deployed(b, t)),
        Reselect::Legacy => profile.range_aoe || profile.all_in_range,
    };
    let targets = if refresh {
        acquire_targets(b, u, &profile)
    } else {
        locked.into_iter().filter_map(|lock| {
            (still_deployed(b, lock) && selectable(b, u, &profile, lock.0)).then_some(lock.0)
        }).collect()
    };
    if !targets.is_empty() {
        perform_attack(b, u, &profile, targets, false);
    } else if retry && !profile.is_skill {
        // Separate experiment: another attack must pay a full windup.
        b.units[u].atk_cd = 0.;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lost_heal_defers_retry_until_marker_only_for_direct_heals() {
        assert!(hold_lost_heal(true, true, 41, 42));
        assert!(!hold_lost_heal(true, true, 42, 42));
        assert!(!hold_lost_heal(true, true, 43, 42));
        assert!(!hold_lost_heal(false, true, 41, 42));
        assert!(!hold_lost_heal(true, false, 41, 42));
    }

    #[test]
    fn marker_at_equality_and_fixed_delay_follow_separate_clocks() {
        use super::super::{fixed::wait_ticks, LEADER_DT, NORMAL_DT};
        // The PC normal step falls just short of 1/30. The 20 Hz step
        // reaches 0.3 seconds on the sixth update, not the seventh.
        assert_eq!(client_ticks([24, 9], 1., NORMAL_DT, 1., None), 10);
        assert_eq!(client_ticks([24, 9], 1., LEADER_DT, 1., None), 6);
        assert_eq!(client_ticks([46, 22], 1.6, NORMAL_DT, 1., None), 23);
        assert_eq!(client_ticks([57, 18], 1.9, NORMAL_DT, 1., Some(0.5)), 15);
        assert_eq!(client_ticks([57, 18], 0.95, LEADER_DT, 1., Some(0.5)), 5);
        assert_eq!(client_ticks([30, 12], 1.5, LEADER_DT, -1., None), 12);
        assert_eq!(client_ticks([30, 0], 1., NORMAL_DT, 1., None), 1);
        assert_eq!(wait_ticks(0., NORMAL_DT), 1);
        assert_eq!(wait_ticks(0.625, 0.25), 2);
        assert_eq!(wait_ticks(0.875, 0.25), 4);
    }

    #[test]
    fn marker_follows_playback_and_battle_clock() {
        assert_eq!(ticks([24, 9], 1.0, 1.0 / 30.0), 10);
        assert_eq!(ticks([24, 9], 1.0, 1.0 / 20.0), 7);
        assert_eq!(ticks([24, 9], 0.4, 1.0 / 30.0), 5);
        assert_eq!(ticks([24, 24], 0.4, 1.0 / 30.0), 12);
    }
}
