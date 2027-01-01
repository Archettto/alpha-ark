//! server/sim/skills.js: SkillSpec (a kit's skill description) and SkillRuntime (SP, charges, trigger rules, kinds).
//! The runtime's data lives on the unit (`Unit.skill`); its methods are Battle methods taking the unit.
use super::content::ProfileOv;
use super::defs::{Bb, Grid, SkillDef};
use super::hooks::Ctx;
use super::unit::*;
use super::{Battle, COLS};
use std::rc::Rc;

/// spec callback ctx: { battle, unit, skill, bb, target?, dealt?, targets?, dt?, reason?, noAmmo? }
#[derive(Default, Clone)]
pub struct SkillCtx { pub unit: UId, pub target: Option<UId>, pub targets: Vec<UId>, pub dealt: f64, pub heal: f64, pub x: f64, pub y: f64, pub dt: f64, pub reason: String, pub no_ammo: bool,
    /// onEachHit: the victim's kind ('main' | 'splash' | 'chain'), the main target, the attack id
    pub kind: String, pub main: Option<UId>, pub attack_id: u64, pub is_skill: bool }
pub type SkillFn = Rc<dyn Fn(&mut Battle, &mut SkillCtx)>;
pub type SkillHitFn = SkillFn;

#[derive(Clone, Default)]
pub struct Targeting { pub max_targets: Option<f64>, pub range_grid: Option<Grid>, pub priority: Option<String>, pub all_in_range: Option<bool>, pub range_extend: f64, pub no_range_extend: bool, pub show_own_range: bool, pub can_hit_fly: Option<bool> }

#[derive(Clone, Default)]
pub struct SkillSpec {
    pub id: Option<String>, pub name: Option<String>, pub kind: Option<String>, pub duration: Option<f64>, pub ammo: f64, pub sp_cost: Option<f64>,
    pub init_sp: Option<f64>, pub charges: Option<f64>, pub sp_type: Option<String>, pub trigger_rule: Option<String>, pub trigger_grid: Option<Grid>,
    pub trigger_allies: bool, pub trigger_enemies: bool, pub trigger_hp_at_most: Option<f64>,
    pub mods: Option<Mods>, pub flags: Option<Flags>, pub targeting: Option<Targeting>, pub attack: Option<ProfileOv>, pub heal: Option<bool>,
    pub ally_targets: Option<bool>, pub activate_on_deploy: bool,
    /// A timed skill with a separate entrance can apply its modifiers at landing.
    pub defer_mods: bool,
    pub on_start: Option<SkillFn>, pub on_end: Option<SkillFn>, pub on_hit: Option<SkillFn>, pub on_attack: Option<SkillFn>, pub on_tick: Option<SkillFn>,
    /// Standalone action (length, first impact), in seconds. An interrupted
    /// impact is lost, without cancelling any later markers of the same cast.
    pub cast: Option<(f64, f64)>, pub on_cast: Option<SkillFn>,
}
/// a running cast clip (SkillRuntime.cast): battle times of the hit and of the end, and whether the hit was made
#[derive(Clone, Copy, PartialEq)]
pub struct CastClip { pub hit_at: f64, pub until: f64, pub hit: bool, pub follow_up: Option<f64> }

/// a content trigger range entry (an addTriggerRange fn's list items): an ally unit (its current range while it is on the
/// field), absolute tile keys (any targetable enemy, flyers included), or tile keys with the enemy profile the effect
/// selects by ({ keys, profile })
pub enum TrigEntry { Unit(UId), Keys(Vec<i32>), Prof(Vec<i32>, super::queries::TargetRule) }
/// addTriggerRange(fn): fn(battle, unit) → entries
pub type TriggerRangeFn = Rc<dyn Fn(&mut Battle, UId) -> Vec<TrigEntry>>;

const TICK_RULES: [&str; 8] = ["MEDICAL_CHECK", "ENEMY_CHECK", "SP_FULL", "SEARCH", "CUSTOM_RANGE", "SKILL_RANGE", "ACTIVE_RANGE", "GDGLOW_SKILL_2"];
fn changes_range(tg: &Option<Targeting>) -> bool { tg.as_ref().map(|t| t.range_grid.is_some() || t.range_extend != 0.0 || t.no_range_extend).unwrap_or(false) }

// Skill_N_Begin durations agreed by both local facings and the r115 timing data.
// The cast consumes charges at entry. The active duration starts after the intro.
fn intro_frames(id: &str) -> u32 {
    match id {
        "skchr_clemnt_2" => 18,
        "skchr_demetr_2" | "skchr_shu_3" => 5,
        "skchr_tocka_3" => 24,
        _ => 0,
    }
}

// [web r126, §37.550] Opening clips with no internal hit event, checked across the facings of the models. The frames equal the web's but for ten
// skills the web starts at once: pianst_2, robrta_2, alga_2, dusk_2, brigid_2, christ_2, whitw2_2, phatm2_3, oxi_3, cetsyr_2.
// Keep impact-bearing intros and dedicated channels on their own kit timelines.
fn measured_lead(id: &str) -> u32 {
    match id {
        "skchr_vigil_3" => 1,
        "skchr_kichi_2" => 3,
        "skchr_swllow_2" | "skchr_mitm_2" | "skchr_pianst_2" | "skchr_udflow_2"
        | "skchr_robrta_2" | "skchr_alga_2" | "skchr_veen_3" | "skchr_f12yin_3"
        | "skchr_logos_3" | "skchr_dusk_2" | "skchr_mlyss_3" => 5,
        "skchr_brigid_2" | "skchr_ebnhlz_1" => 6,
        "skchr_christ_2" | "skchr_halo2_3" | "skchr_monstr_2" | "skchr_whitw2_2"
        | "skchr_haruka_2" | "skchr_mcnist_3" | "skchr_lemuen_3" => 8,
        "skchr_varkis_2" | "skchr_harold_2" | "skchr_rosesa_2" | "skchr_highmo_2"
        | "skchr_lumen_3" | "skchr_mlynar_3" | "skchr_jesca2_3" | "skchr_pepe_3"
        | "skchr_sbell2_3" | "skchr_etlchi_3" | "skchr_phatm2_3" | "skchr_mantra_3" => 10,
        "skchr_agoat2_3" | "skchr_siege2_3" | "skchr_blaze2_3" => 12,
        "skchr_cathy_2" => 13,
        "skchr_caledo_2" | "skchr_closur_3" => 15,
        "skchr_cammou_2" => 17,
        "skchr_surtr_3" | "skchr_oxi_3" => 18,
        "skchr_quercu_2" => 20,
        "skchr_cetsyr_2" => 30,
        _ => 0,
    }
}

// [web r124, §37.548] (full length, impact) in source frames, all equal to the web's. Only standalone callbacks: never
// replay an attack replacement here, which would apply its damage twice.
fn standalone_cast(id: &str) -> Option<(u32,u32)> {
    Some(match id {
        "skchr_liesel_2" => (45,8),
        "skchr_greyy2_2" => (38,24),
        "skchr_tinman_2" => (45,17),
        "skchr_turdus_2" => (45,18),
        "skchr_hbound_2" => (40,13),
        "skchr_weedy_3" => (35,10),
        "skchr_gnosis_2" => (35,13),
        "skchr_cqbw_2" => (84,8),
        "skchr_svash2_2" => (42,12),
        "skchr_thorn2_2" => (45,17),
        _ => return None,
    })
}

// Follow-animation skills ignore attack speed. Interval-bound casts either
// truncate or squeeze the entire action to fit before the next attack (the web's r129 squeezes all of them).
fn fit_cast(id: &str, time: f64, hit: f64, iv: f64) -> (f64,f64) {
    if !(iv > 0. && iv < time) { return (time,hit); }
    match id {
        "skchr_tinman_2" | "skchr_hbound_2" | "skchr_svash2_2" | "skchr_thorn2_2" => (iv,hit.min(iv)),
        "skchr_gnosis_2" | "skchr_snhunt_2" => (iv,((hit*30.).round()*iv/time+1e-6).floor()/30.),
        _ => (time,hit),
    }
}

fn snap_to_step(seconds: f64, dt: f64) -> f64 {
    ((seconds * dt.recip().round()) - 1e-9).ceil().max(0.) * dt
}

#[test]
fn cast_markers_use_the_battle_clock() {
    let dt = 0.033333_f64;
    assert_eq!(snap_to_step(14./30.,dt),14.*dt);
    assert_eq!(snap_to_step(28./30.,dt),28.*dt);
    assert_eq!(fit_cast("skchr_tinman_2",1.5,0.5,0.4),(0.4,0.4));
    assert_eq!(fit_cast("skchr_gnosis_2",1.,0.4,0.5),(0.5,0.2));
    assert_eq!(fit_cast("skchr_liesel_2",1.5,0.4,0.5),(1.5,0.4));
    assert_eq!(standalone_cast("skchr_turdus_2"),Some((45,18)));
    assert_eq!(standalone_cast("skchr_halo_1"),None);
    assert_eq!(measured_lead("skchr_cammou_2"),17);
    assert_eq!(measured_lead("skchr_podego_2"),0);
}

pub struct SkillRuntime {
    // Automatic recovery has a separate clock. Spending SP and external
    // grants do not change the phase of the next natural credit.
    natural_left: f64,
    finish_on_recovery: bool,
    pub def: Option<SkillDef>, pub spec: Option<Rc<SkillSpec>>, pub bb: Bb, pub id: String, pub kind: String, pub duration: f64, pub ammo: f64,
    pub base_sp_cost: f64, pub init_sp: f64, pub max_charges: f64, pub sp_type: String, pub rule: String, pub trigger_grid: Option<Grid>,
    pub trigger_allies: bool, pub trigger_enemies: bool, pub trigger_hp_at_most: f64, pub heal_skill: bool, pub manual: bool,
    pub attack_lock_until: f64, pub op_ready_at: f64, pub next_cast_at: f64, pub sp_cost_mul: f64, pub sp: f64, pub charges: f64, pub active: bool, pub time_left: f64,
    pub ammo_left: f64, pub ammo_max: f64, pub pending: bool, pub activations: u64, pub last_start: f64, pub buff_key: String,
    pub trig_keys: Option<(Vec<i32>, i32, crate::game::Dir, f64)>, pub no_skill: bool, pub before_attack: bool,
    /// content trigger ranges (addTriggerRange): (handle, fn, attackOnly) in registration order, and the handle counter
    pub trigger_ranges: Vec<(u64, TriggerRangeFn, bool)>, pub trigger_range_seq: u64,
    /// a kit's own `activate` wrapper (Object.defineProperty(sk, 'activate', …): W S2 / 艾丽妮 S2 / 莎草 S2): every
    /// activation is refused (false, the SP kept) while it says no
    pub activate_guard: Option<Rc<dyn Fn(&mut Battle, UId) -> bool>>,
    /// A running instant cast or the introduction to a timed skill.
    intro_reason: Option<String>,
    attack_hold_until: f64,
    pub cast: Option<CastClip>,
}
// PRTS 卫戍协议/帮助v2, 技能操作. The unit's automatic controller
// polls a manual skill independently of its next attack. A profession
// fallback must not override special actions or next-attack skills.
fn area_controller(prof: &str, branch: Option<&str>, rule: &str, manual: bool,
                   timed: bool, healing: bool, med: bool, area: bool) -> Option<&'static str> {
    if !manual || !timed || !matches!(rule, "DEFAULT" | "ACTIVE_RANGE") { return None; }
    match (prof, branch) {
        ("MEDIC", Some("incantationmedic")) if area => Some("ENEMY_CHECK"),
        ("MEDIC", Some("incantationmedic")) => None,
        ("MEDIC", _) if med && healing => Some("MEDICAL_CHECK"),
        // Only the generic range condition. Overrides including global
        // skills and special controllers keep their own activation policy.
        ("SNIPER" | "CASTER", _) if area && !healing => Some("ENEMY_CHECK"),
        _ => None,
    }
}

#[test]
fn controller_preserves_innate_and_special_skill_rules() {
    fn pick(prof: &str, branch: &str, rule: &str, manual: bool, heal: bool) -> Option<&'static str> {
        area_controller(prof, Some(branch), rule, manual, true, heal, true, true)
    }
    assert_eq!(pick("MEDIC", "chainhealer", "DEFAULT", true, true), Some("MEDICAL_CHECK"));
    assert_eq!(pick("MEDIC", "incantationmedic", "DEFAULT", true, false), Some("ENEMY_CHECK"));
    assert_eq!(pick("CASTER", "corecaster", "ACTIVE_RANGE", true, false), Some("ENEMY_CHECK"));
    assert_eq!(pick("MEDIC", "wandermedic", "GDGLOW_SKILL_2", true, true), None);
    assert_eq!(pick("MEDIC", "medic", "DEFAULT", false, true), None);
    assert_eq!(pick("SNIPER", "sniper", "DEFAULT", false, false), None);
    assert_eq!(pick("WARRIOR", "instructor", "DEFAULT", true, false), None);
}

impl SkillRuntime {
    pub fn new(b: &mut Battle, u: UId, def: Option<SkillDef>, spec: Option<Rc<SkillSpec>>) -> SkillRuntime {
        let s = spec.clone().unwrap_or_default();
        let bb = def.as_ref().map(|d| d.bb.clone()).unwrap_or_default();
        let dd = def.clone();
        let kind = s.kind.clone().unwrap_or_else(|| "instant".into());
        let duration = s.duration.filter(|x| x.is_finite()).unwrap_or_else(|| dd.as_ref().map(|d| if d.duration > 0.0 { d.duration } else { 0.0 }).unwrap_or(0.0));
        let mut base = crate::jsmath::max(0.0, s.sp_cost.filter(|x| x.is_finite()).unwrap_or_else(|| dd.as_ref().map(|d| d.sp_cost).unwrap_or(0.0)));
        let init_sp = crate::jsmath::max(0.0, s.init_sp.filter(|x| x.is_finite()).unwrap_or_else(|| dd.as_ref().map(|d| d.init_sp).unwrap_or(0.0)));
        let max_charges = crate::jsmath::max(1.0, s.charges.or(dd.as_ref().map(|d| d.max_charges)).unwrap_or(1.0).floor());
        let sp_type = s.sp_type.clone().or(dd.as_ref().map(|d| d.sp_type.clone())).unwrap_or_else(|| "time".into());
        // trigger: the spec's, else the def's (the grid: trig.grid ?? d.trigger?.grid — a kit's own rule keeps the def's grid)
        let (mut rule, grid, allies) = match &s.trigger_rule {
            Some(r) => (r.clone(), s.trigger_grid.clone().or_else(|| dd.as_ref().and_then(|d| d.trigger_grid.clone())), s.trigger_allies),
            None => match &dd { Some(d) => (d.trigger_rule.clone(), d.trigger_grid.clone(), d.trigger_allies), None => ("DEFAULT".into(), None, false) },
        };
        rule = if rule.is_empty() { "DEFAULT".into() } else { rule.to_uppercase() };
        if rule == "ALWAYS" { rule = "SP_FULL".into(); }
        if rule == "MANUAL" { rule = "NEVER".into(); }
        if rule.starts_with("CUSTOM_RANGE") { rule = "CUSTOM_RANGE".into(); }
        let prof = b.units[u].profile.clone();
        let heal_skill = s.heal.unwrap_or_else(|| prof.as_ref().map(|p| p.dmg_type == "heal" && p.heal.is_some()).unwrap_or(false));
        let manual = dd.as_ref().map(|d| d.skill_type.to_uppercase()).unwrap_or_else(|| "MANUAL".into()) == "MANUAL";
        let mut grid = grid;
        if b.kind == "normal" && b.units[u].kind == Kind::Op && s.trigger_rule.is_none() && !allies {

            let op = b.units[u].def.op();
            // A permanent, auto-activated self buff can become active before
            // the first attack. Leave manual and kit-specific rules intact.
            if kind == "toggle" && rule == "DEFAULT" && !heal_skill
                && dd.as_ref().is_some_and(|d| d.skill_type == "AUTO" && d.duration < 0.0)
                && crate::calibration::full() {
                rule = "SP_FULL".into();
            }
            if let Some(controller) = area_controller(
                &op.profession, op.sub_prof.as_deref(), &rule, manual,
                matches!(kind.as_str(), "duration" | "ammo" | "toggle"), heal_skill,
                crate::calibration::full(), false,
            ) {
                rule = controller.into();
                if grid.is_none() && (rule == "ENEMY_CHECK") {
                    grid = dd.as_ref().and_then(|d| d.range_grid.clone()).filter(|g| !g.is_empty());
                }
            }
        }
        if kind == "passive" { base = 0.0; }
        let id = s.id.clone().or(dd.as_ref().map(|d| d.id.clone())).unwrap_or_else(|| "skill".into());
        let mut spec = spec;
        if crate::realfix::on(crate::realfix::CASTCLIP) && matches!(kind.as_str(),"instant"|"charges")
            && s.cast.is_none() && s.attack.is_none() && s.on_start.is_some() && s.on_cast.is_none() {
            if let Some((duration,hit)) = standalone_cast(&id) {
                let mut clip = (*s).clone();
                clip.cast = Some((duration as f64 / 30.,hit as f64 / 30.));
                clip.on_cast = clip.on_start.take();
                spec = Some(Rc::new(clip));
            }
        }
        SkillRuntime {
            natural_left: 1.0, finish_on_recovery: false,
            def, no_skill: spec.is_none(), spec, bb, id, kind, duration, ammo: crate::jsmath::max(0.0, s.ammo.floor()), base_sp_cost: base, init_sp, max_charges,
            sp_type, rule, trigger_grid: grid, trigger_allies: allies, trigger_enemies: s.trigger_enemies,
            trigger_hp_at_most: s.trigger_hp_at_most.filter(|x| *x > 0.0).unwrap_or(1.0), heal_skill, manual, attack_lock_until: f64::NEG_INFINITY, op_ready_at: f64::NEG_INFINITY,
            next_cast_at: f64::NEG_INFINITY, sp_cost_mul: 1.0, sp: 0.0, charges: 0.0, active: false, time_left: 0.0, ammo_left: 0.0, ammo_max: 0.0,
            pending: false, activations: 0, last_start: f64::NEG_INFINITY, buff_key: format!("skill:{}", b.units[u].id), trig_keys: None,
            trigger_ranges: vec![], trigger_range_seq: 0, before_attack: false, activate_guard: None, cast: None, intro_reason: None, attack_hold_until: f64::NEG_INFINITY,
        }
    }
    pub(super) fn holds_attack(&self, time: f64) -> bool { self.attack_hold_until > time + 1e-9 }
    pub(super) fn in_intro(&self) -> bool { self.intro_reason.is_some() }
    pub fn is_timed(&self) -> bool { self.kind == "duration" || self.kind == "ammo" || self.kind == "toggle" }
    pub fn ready(&self) -> bool { !self.no_skill && self.kind != "passive" && self.charges >= 1.0 }
    pub fn spec(&self) -> Rc<SkillSpec> { self.spec.clone().unwrap_or_default() }
}

fn sk(b: &mut Battle, u: UId) -> &mut SkillRuntime { b.units[u].skill.as_mut().unwrap() }

fn charge_meter(total: f64, cost: f64, max_charges: f64) -> (f64, f64) {
    if cost <= 0. { return (0., max_charges); }
    let stored = ((total + 1e-9) / cost).floor();
    if stored >= max_charges { return (cost, max_charges); }
    ((total - stored * cost).max(0.), stored)
}

#[test]
fn cost_change_preserves_points_until_the_new_cap() {
    assert_eq!(charge_meter(13., 18., 1.), (13., 0.));
    assert_eq!(charge_meter(3., 3., 1.), (3., 1.));
    assert_eq!(charge_meter(7., 3., 3.), (1., 2.));
    assert_eq!(charge_meter(11., 3., 3.), (3., 3.));
    assert_eq!(charge_meter(1., 0., 2.), (0., 2.));
}

// PRTS 技能, 技力冷却槽. Advance in units of one second at normal
// recovery speed. Carry overshoot even when a credit lands just before 0.
fn natural_credits(left: &mut f64, elapsed: f64, paused: bool) -> f64 {
    const EPS: f64 = 1e-5;
    if paused || !elapsed.is_finite() || elapsed <= 0. { return 0.; }
    *left -= elapsed;
    if *left >= EPS { return 0.; }
    let credits = (EPS - *left).ceil();
    *left += credits;
    credits
}

#[cfg(test)]
mod natural_tests {
    use super::natural_credits;
    use crate::sim::NORMAL_DT;

    #[test]
    fn one_credit_per_second_before_the_accumulated_remainder_reaches_epsilon() {
        let mut left = 1.;
        let hits: Vec<_> = (1..=240)
            .filter(|_| natural_credits(&mut left, NORMAL_DT, false) == 1.)
            .collect();
        assert_eq!(hits, (30..=240).step_by(30).collect::<Vec<_>>());
    }

    #[test]
    fn spending_after_a_pause_keeps_partial_recovery() {
        let mut left = 1.;
        assert_eq!(natural_credits(&mut left, 0.75, false), 0.);
        assert_eq!(natural_credits(&mut left, 32., true), 0.);
        assert_eq!(natural_credits(&mut left, 0.25, false), 1.);
        assert_eq!(left, 1.);
        assert_eq!(natural_credits(&mut left, 2.25, false), 2.);
        assert_eq!(left, 0.75);
    }

    #[test]
    fn credit_threshold_is_strict_and_preserves_overshoot() {
        let mut left = 2e-5;
        assert_eq!(natural_credits(&mut left, 1e-5, false), 0.);
        assert_eq!(natural_credits(&mut left, 1e-6, false), 1.);
        assert!((left - 1.000009).abs() < 1e-12);
    }
}

// Only positive requirements are discounted. A token with no cost must
// remain free. Preserve a separate flat modifier that already made it free.
fn discounted_cost(base: f64, factor: f64, flat: f64) -> f64 {
    let points = (base * factor + flat - 1e-9).ceil();
    if base > 0. && base + flat > 0. { points.max(1.) } else { points.max(0.) }
}

#[test]
fn swift_credit_only_skips_the_no_sp_flag() {
    use crate::sim::{defs::SimData, unit::{BuffSpec, Flags}, Battle};
    use std::rc::Rc;
    let data = Rc::new(SimData::load(concat!(
        env!("CARGO_MANIFEST_DIR"), "/../data/simdata_v3_1_1_diy_p1.json"
    )));
    let spec = serde_json::json!({"kind":"normal","stageId":"act3autochess_m03",
        "players":[{"playerId":"probe","coords":"field","units":[{
            "uid":1,"kind":"chess","chessId":"chess_char_1_01_a","skillIndex":1,
            "row":9,"col":6,"dir":"RIGHT","items":[]
        }]}]});
    let mut b = Battle::new(data, &spec, 1, "probe");
    b.start();
    let u = b.ally_units[0];
    let mut lock = BuffSpec::new("test:sp");
    lock.flags = Some(Flags::of(&["noSp"]));
    b.add_buff(u, lock);
    let skill = b.units[u].skill.as_mut().unwrap();
    skill.sp = 0.;
    skill.charges = 0.;
    skill.active = false;
    assert_eq!(b.skill_gain_sp(u, 12., "bond", false, false), 0.);
    assert_eq!(b.gain_sp_inner(u, 12., "bond", false, false, true), 12.);
    let skill = b.units[u].skill.as_mut().unwrap();
    skill.kind = "duration".into();
    skill.active = true;
    assert_eq!(b.gain_sp_inner(u, 15., "bond", false, false, true), 0.);
    assert_eq!(b.units[u].skill.as_ref().unwrap().sp, 12.);
}

#[test]
fn discount_cannot_create_a_free_positive_cost_skill() {
    assert_eq!(discounted_cost(4., 0.7, 0.), 3.);
    assert_eq!(discounted_cost(15., 0.7, 0.), 11.);
    assert_eq!(discounted_cost(25., 0.7, 0.), 18.);
    assert_eq!(discounted_cost(4., 0.7, -3.), 1.);
    assert_eq!(discounted_cost(0., 0.7, 0.), 0.);
    assert_eq!(discounted_cost(2., 0.7, -2.), 0.);
}

impl Battle {
    /// skill.spCost
    pub fn skill_sp_cost(&mut self, u: UId) -> f64 {
        let flat = self.units[u].s().sp_cost_flat;
        let s = self.units[u].skill.as_ref().unwrap();
        let raw = s.base_sp_cost * s.sp_cost_mul + flat;
        let c = if s.sp_cost_mul < 1.0 && self.units[u].mem.contains_key("bond:suntShip")
            && s.base_sp_cost > 0.0 && s.base_sp_cost + flat > 0.0
        {
            // 绝技: round the discounted cost up, keeping a minimum of one.
            // Ignore tiny residues from multiplying integer costs by 0.7.
            discounted_cost(s.base_sp_cost, s.sp_cost_mul, flat)
        } else { raw.floor() };
        if c.is_finite() { crate::jsmath::max(0.0, c) } else { s.base_sp_cost }
    }
    pub fn skill_sp_total(&mut self, u: UId) -> f64 {
        let (ns, kind) = { let s = self.units[u].skill.as_ref().unwrap(); (s.no_skill, s.kind.clone()) };
        if ns || kind == "passive" { return 0.0; }
        let cost = self.skill_sp_cost(u);
        let s = self.units[u].skill.as_ref().unwrap();
        if s.charges >= s.max_charges { s.max_charges * cost } else { s.charges * cost + s.sp }
    }
    /// skill.setSpTotal(total): charges rebuilt silently (a passive skill, or a running timed one, is left alone)
    pub fn skill_set_sp_total(&mut self, u: UId, total: f64) {
        { let s = sk(self, u); if s.no_skill || s.kind == "passive" || (s.active && s.is_timed()) || s.in_intro() || !total.is_finite() { return; } s.sp = 0.0; s.charges = 0.0; }
        self.skill_gain_sp(u, crate::jsmath::max(0.0, total), "init", true, false);
        if self.skill_sp_cost(u) <= 0.0 { let s = sk(self, u); s.charges = s.max_charges; }
    }
    /// Repack a charge meter after a cost reduction. This is a change of
    /// capacity, not an external award and must not invoke SP gain hooks.
    pub(crate) fn skill_reprice(&mut self, u: UId, ratio: f64) {
        let old = self.skill_sp_cost(u);
        let held = self.skill_sp_total(u);
        sk(self, u).sp_cost_mul *= ratio;
        let cost = self.skill_sp_cost(u);
        let s = sk(self, u);
        if s.no_skill || s.kind == "passive" { return; }
        let (points, charges) = charge_meter(held, cost, s.max_charges);
        s.sp = points;
        s.charges = charges;
        if self.has_hook("spCost") {
            let mut ev = Ctx { unit: Some(u), amount: held, ..Default::default() };
            ev.extra.insert("old".into(), old.into());
            ev.extra.insert("new".into(), cost.into());
            self.emit("spCost", &mut ev);
        }
    }
    /// unitsEnd `sp`: round(spTotal × 100) / 100 (0 without a skill)
    pub fn skill_sp_total_report(&mut self, u: UId) -> f64 {
        match self.units[u].skill.as_ref() { Some(s) if !s.no_skill => {}, _ => return 0.0 }
        crate::jsmath::round(self.skill_sp_total(u) * 100.0) / 100.0
    }
    fn skill_call(&mut self, u: UId, f: Option<SkillFn>, mut ctx: SkillCtx) -> SkillCtx {
        if let Some(f) = f { ctx.unit = u; self.safe("skill.call", |b| f(b, &mut ctx)); }
        ctx
    }
    // Only the initial natural timer is shifted. Never move a deployment,
    // queue a grant, or credit a later redeployment or an attack skill.
    pub(super) fn phase_initial_recovery(&mut self, u: UId) {
        if !crate::calibration::full() { return; }
        let advance = self.opening_sp_phase as f64 * self.dt * self.units[u].s().sp_recovery;
        if let Some(s) = self.units[u].skill.as_mut() {
            if !s.no_skill && s.sp_type == "time" && s.charges < s.max_charges {
                s.natural_left -= advance;
            }
        }
    }

    /// reset(carry)
    pub fn skill_reset(&mut self, u: UId, carry: Option<serde_json::Value>) {
        sk(self, u).natural_left = 1.0;
        { let s = sk(self, u); s.active = false; s.pending = false; s.cast = None; s.intro_reason = None; s.attack_hold_until = f64::NEG_INFINITY; s.time_left = 0.0; s.ammo_left = 0.0; s.ammo_max = 0.0; s.charges = 0.0; s.sp = 0.0;
          s.trig_keys = None; s.finish_on_recovery = false; s.attack_lock_until = f64::NEG_INFINITY; s.op_ready_at = f64::NEG_INFINITY; s.next_cast_at = f64::NEG_INFINITY; if s.no_skill { return; } }
        if sk(self, u).kind == "passive" { self.skill_start_passive(u); return; }
        sk(self, u).sp = 0.0;
        let init = carry.as_ref().and_then(|c| c.get("sp")).and_then(|x| x.as_f64()).filter(|x| x.is_finite()).unwrap_or(sk(self, u).init_sp);
        self.skill_gain_sp(u, init, "init", true, false);
        if self.skill_sp_cost(u) <= 0.0 { let m = sk(self, u).max_charges; sk(self, u).charges = m; }
        if sk(self, u).spec().activate_on_deploy { self.skill_activate(u, "deploy", false); }
    }
    fn skill_start_passive(&mut self, u: UId) {
        sk(self, u).active = true;
        self.skill_apply_mods(u);
        let f = sk(self, u).spec().on_start.clone();
        self.skill_call(u, f, SkillCtx { reason: "passive".into(), ..Default::default() });
    }
    pub(super) fn skill_apply_mods(&mut self, u: UId) {
        let spec = sk(self, u).spec();
        if spec.mods.is_some() || spec.flags.is_some() {
            let mut bs = BuffSpec::new(&sk(self, u).buff_key.clone());
            bs.mods = spec.mods.clone(); bs.flags = spec.flags; bs.tags = vec!["skill".into()];
            self.add_buff(u, bs);
        }
        if changes_range(&spec.targeting) { self.refresh_range(u); }
    }
    fn skill_remove_mods(&mut self, u: UId) {
        let k = sk(self, u).buff_key.clone();
        self.remove_buff_key(u, &k);
        if changes_range(&sk(self, u).spec().targeting) { self.refresh_range(u); }
    }
    /// gainSp(amount, reason, silent, { ignoreLock })
    pub fn skill_gain_sp(&mut self, u: UId, amount: f64, reason: &str, silent: bool, ignore_lock: bool) -> f64 {
        self.gain_sp_inner(u, amount, reason, silent, ignore_lock, false)
    }
    // 迅捷 bypasses 阻回 without overriding a new cast or a timed skill.
    pub(crate) fn swift_sp(&mut self, u: UId, amount: f64) -> f64 {
        self.gain_sp_inner(u, amount, "bond", false, false, true)
    }
    fn gain_sp_inner(&mut self, u: UId, amount: f64, reason: &str, silent: bool, ignore_lock: bool, bypass_no_sp: bool) -> f64 {
        if reason != "init" && !ignore_lock && self.pending_lock(u, bypass_no_sp) { return 0.0; }
        { let s = sk(self, u); if s.no_skill || s.kind == "passive" || !(amount > 0.0) { return 0.0; } if ((s.active && s.is_timed()) || s.cast.is_some()) && reason != "init" && !ignore_lock { return 0.0; } }
        if reason != "init" && !ignore_lock && !bypass_no_sp && self.units[u].s().flags.has("noSp") { return 0.0; }
        let mut cost = self.skill_sp_cost(u);
        { let s = sk(self, u); if s.charges >= s.max_charges && s.sp >= cost { return 0.0; } }
        let mut amt = amount;
        if !silent && self.has_hook("spGain") {
            let mut c = Ctx { unit: Some(u), amount: amt, reason: Some(reason.into()), ..Default::default() };
            self.emit("spGain", &mut c);
            amt = if c.amount.is_finite() { c.amount } else { 0.0 };
            if !(amt > 0.0) { return 0.0; }
            { let s = sk(self, u); if s.kind == "passive" || s.no_skill { return 0.0; } }
            cost = self.skill_sp_cost(u);
            let s = sk(self, u); if s.charges >= s.max_charges && s.sp >= cost { return 0.0; }
        }
        if cost <= 0.0 { return 0.0; }
        // crate::layercap: SP per unit and reason (the casts a fight allowed), when a log is attached
        if let Some(l) = self.ext.get("layercap:log").cloned() { crate::layercap::note_sp(&l, u, reason, amt); }
        let s = sk(self, u);
        s.sp += amt;
        while s.sp > cost - 1e-9 && s.charges < s.max_charges {
            s.charges += 1.0;
            if s.charges < s.max_charges { s.sp = crate::jsmath::max(0.0, s.sp - cost); } else { s.sp = cost; }
        }
        if s.charges >= s.max_charges { s.sp = cost; }
        if self.has_hook("spCredited") {
            let mut c = Ctx { unit: Some(u), amount: amt, reason: Some(reason.into()), ..Default::default() };
            self.emit("spCredited", &mut c);
        }
        amt
    }
    fn skill_normalize(&mut self, u: UId) {
        { let s = sk(self, u); if s.no_skill || s.kind == "passive" { return; } }
        let cost = self.skill_sp_cost(u);
        let s = sk(self, u);
        if cost <= 0.0 { if s.sp > 0.0 { s.sp = 0.0; s.charges = s.max_charges; } return; }
        while s.sp > cost - 1e-9 && s.charges < s.max_charges { s.charges += 1.0; s.sp = if s.charges < s.max_charges { crate::jsmath::max(0.0, s.sp - cost) } else { cost }; }
        if s.sp > cost { s.sp = cost; }
    }
    // Only a measured, pending replacement attack holds this experimental
    // lock. A charge waiting for a target must not stall recovery on its own.
    fn pending_lock(&self, u: UId, bypass_extra: bool) -> bool {

        if self.kind != "normal" { return false; }
        let Some(s) = self.units[u].skill.as_ref() else { return false; };
        // Independent experiment. Does an attack-recovery replacement
        // still prevent external grants after its damage event?
        if self.time < s.attack_lock_until - 1e-9 && !(bypass_extra && s.sp_type == "time") {
            return true;
        }
        self.units[u].windup.is_some() && crate::calibration::full() && s.pending && s.active
    }

    /// tick(dt)
    #[inline(never)] pub fn skill_tick(&mut self, u: UId, dt: f64) {
        if sk(self, u).no_skill { return; }
        if sk(self, u).finish_on_recovery && self.time + 1e-9 >= sk(self, u).attack_lock_until {
            self.skill_end(u, "instant");
        }
        let cost = self.skill_sp_cost(u);
        if sk(self, u).kind != "passive" && sk(self, u).sp > cost { self.skill_normalize(u); }
        let casting = sk(self,u).cast.is_some();
        if let Some(clip) = sk(self, u).cast {
            if sk(self, u).in_intro() {
                if self.time + 1e-9 < clip.until { return; }
                sk(self, u).cast = None;
                let reason = sk(self, u).intro_reason.take().unwrap();
                if self.units[u].alive && self.units[u].deployed {
                    sk(self, u).last_start = self.time;
                    self.skill_begin(u, &reason);
                }
                return;
            }
            self.skill_cast_tick(u);
        }
        let (active, kind) = { let s = sk(self, u); (s.active, s.kind.clone()) };
        if active && kind != "passive" {
            let f = sk(self, u).spec().on_tick.clone();
            if f.is_some() { self.skill_call(u, f, SkillCtx { dt, ..Default::default() }); }
            let elapsed = super::nominal_delta(dt, false);
            let s = sk(self, u);
            if s.kind == "duration" || (s.kind == "ammo" && s.time_left.is_finite()) {
                s.time_left -= elapsed;
                if s.time_left <= 1e-9 { self.skill_end(u, "duration"); }
            }
        } else if active && kind == "passive" {
            let f = sk(self, u).spec().on_tick.clone();
            if f.is_some() { self.skill_call(u, f, SkillCtx { dt, ..Default::default() }); }
        }
        let timed_active = self.pending_lock(u, false) || { let s = sk(self, u); (s.active && s.is_timed()) || s.cast.is_some() };
        if !(casting && crate::realfix::on(crate::realfix::CASTCLIP)) && sk(self, u).sp_type == "time" && !timed_active && !self.units[u].s().flags.has("noSp") && self.units[u].alive && self.units[u].deployed && !self.units[u].hidden {
            let rate = self.units[u].s().sp_recovery;
            if rate > 0.0 {
                let elapsed = super::nominal_delta(dt, false);
                let amount = if self.kind == "normal" && crate::calibration::full() {
                    let s = sk(self, u);
                    let paused = cost <= 0.0 || s.charges >= s.max_charges;
                    natural_credits(&mut s.natural_left, rate * elapsed, paused)
                } else { rate * elapsed };
                if amount > 0.0 { self.skill_gain_sp(u, amount, "time", false, false); }
            }
        }
        if !self.units[u].can_act() { return; }
        if sk(self, u).rule == "AUTO_STOP" { todo!("AUTO_STOP rule"); }
        // a DEFAULT cast bound to an ally condition is withdrawn when the condition failed before its attack
        if sk(self, u).pending && sk(self, u).trigger_allies && sk(self, u).rule != "SKILL_RANGE" && !self.skill_ally_trigger_satisfied(u) {
            self.skill_end(u, "withdrawn");
            self.skill_add_charge(u, 1.0);
        }
        if !sk(self, u).ready() || self.units[u].s().flags.has("silence") { return; }
        { let s = sk(self, u); if (s.active && s.is_timed()) || s.cast.is_some() { return; } }
        if sk(self, u).pending || self.skill_op_cooling(u) { return; }
        { let t = self.time; let s = sk(self, u); let has_attack = s.spec().attack.is_some(); if !s.is_timed() && !has_attack && t < s.next_cast_at - 1e-9 { return; } }
        let rule = sk(self, u).rule.clone();
        if TICK_RULES.contains(&rule.as_str()) {
            if self.skill_tick_rule_satisfied(u) { self.skill_activate(u, &rule, false); }
        } else if rule == "TAKE_DAMAGE" && self.kind == "normal"
            && crate::calibration::full()
            && self.units[u].kind == Kind::Op && self.units[u].def.op().profession == "TANK" {
            // PRTS lists two defender conditions. Their applicability to
            // individual TAKE_DAMAGE rows is uncertain. Keep the ordinary
            // on-damage trigger, testing each extra readiness check alone.

            let ranged = crate::calibration::full()
                && self.skill_default_condition(u, None);
            if ranged { self.skill_activate(u, { "SEARCH" }, false); }
        } else if rule != "TAKE_DAMAGE" && rule != "NEVER" {
            let prof = self.units[u].profile.clone();
            let active = sk(self, u).active;
            let no_attack = prof.map(|p| p.no_attack || (p.no_attack_unless_skill && !active)).unwrap_or(false);
            if no_attack { if self.skill_default_condition(u, None) { self.skill_activate(u, "DEFAULT", false); } }
            // A manual duration skill can see a valid target between two attacks.
            // Exclude healing, ally triggers and profiles with special range rules.
            else if self.kind == "normal" && crate::calibration::full()
                && rule == "DEFAULT" && sk(self, u).manual && sk(self, u).is_timed()
                && !sk(self, u).heal_skill && !sk(self, u).trigger_allies
                && self.units[u].profile.as_ref().is_some_and(|p| !p.fortress)
                && !self.units[u].s().flags.has("disarm") && self.skill_default_condition(u, None) {
                self.skill_activate(u, "DEFAULT", false);
            }
            // content trigger ranges are checked every tick for everyone (nothing may be in the unit's own range)
            else if !sk(self, u).trigger_ranges.is_empty() && !sk(self, u).heal_skill && self.skill_extra_trigger_satisfied(u, false) { self.skill_activate(u, "DEFAULT", false); }
        }
    }
    /// _allyTriggerSatisfied(): an injured healable ally of the trigger grid (else the initial range) at ≤ triggerHpAtMost
    pub fn skill_ally_trigger_satisfied(&mut self, u: UId) -> bool {
        let keys = if sk(self, u).trigger_grid.is_some() { self.skill_trigger_keys(u) } else { self.units[u].base_range_keys.clone().unwrap_or_else(|| self.units[u].range_keys.clone()) };
        let lim = sk(self, u).trigger_hp_at_most + 1e-9;
        let l = self.injured_allies_in_keys(&keys, u, false);
        l.into_iter().any(|a| self.units[a].hp_ratio() <= lim)
    }
    pub fn skill_op_cooling(&mut self, u: UId) -> bool {
        if !sk(self, u).manual { return false; }
        if self.time < sk(self, u).op_ready_at - 1e-9 { return true; }
        self.kind == "normal" && crate::calibration::full()
            && ((self.tick_count as i64 + self.opening_sp_phase).rem_euclid(6) != 0
                || self.last_manual_poll == Some(self.tick_count))
    }
    fn skill_tick_rule_satisfied(&mut self, u: UId) -> bool {
        let rule = sk(self, u).rule.clone();
        match rule.as_str() {
            "MEDICAL_CHECK" | "ENEMY_CHECK" => {
                let keys = if sk(self, u).trigger_grid.is_some() {
                    self.skill_trigger_keys(u)
                } else {
                    if self.range_changed(u) { self.refresh_range(u); }
                    self.units[u].base_range_keys.clone().unwrap_or_else(|| self.units[u].range_keys.clone())
                };
                if rule == "ENEMY_CHECK" {
                    // Decide whether to use the skill before resolving the
                    // attack. An untargetable enemy can meet this condition.
                    self.any_enemy_in_keys(&keys, u) || self.skill_ally_target_in(u, &keys)
                } else {
                    self.medical_trigger(u, &keys)
                }
            }
            "SP_FULL" => true,
            "SEARCH" => self.skill_default_condition(u, None),
            "ACTIVE_RANGE" => { let k = if sk(self, u).trigger_grid.is_some() { Some(self.skill_trigger_keys(u)) } else { None }; self.skill_default_condition(u, k) }
            "CUSTOM_RANGE" => {
                if sk(self, u).trigger_grid.is_none() { return self.skill_default_condition(u, None); }
                let keys = self.skill_trigger_keys(u);
                !self.enemies_in_keys(&keys, Some(u), Some(super::queries::TargetRule { can_hit_fly: true, ..Default::default() })).is_empty() || self.skill_ally_target_in(u, &keys)
            }
            "SKILL_RANGE" => {
                if sk(self, u).trigger_allies { return self.skill_ally_trigger_satisfied(u); }
                if sk(self, u).trigger_grid.is_none() { return self.skill_default_condition(u, None); }
                let keys = self.skill_trigger_keys(u);
                self.any_enemy_in_keys(&keys, u) || self.skill_ally_target_in(u, &keys)
            }
            "GDGLOW_SKILL_2" => {
                if sk(self, u).heal_skill {
                    let all: Vec<i32> = (0..(super::ROWS * COLS)).collect();
                    let el = self.units[u].profile.as_ref().and_then(|p| p.heal.as_ref()).and_then(|h| h.element_heal_ratio).map(|x| x != 0.0 && !x.is_nan()).unwrap_or(false);
                    return !self.injured_allies_in_keys(&all, u, el).is_empty();
                }
                let es = self.enemies.clone();
                es.into_iter().any(|e| self.can_target_enemy(Some(u), e, Some(super::queries::TargetRule { can_hit_fly: true, ..Default::default() })))
                    || (self.mem_bits & 1 != 0 && { let all: Vec<i32> = (0..(super::ROWS * COLS)).collect(); self.skill_ally_target_in(u, &all) })
            }
            o => todo!("tick trigger rule {}", o),
        }
    }
    // Test missing HP and 禁疗. This does not attempt to select a heal
    // target and does not treat isolated characters as absent. Devices,
    // undeployed cards and dead characters are not patients.
    fn medical_trigger(&mut self, healer: UId, keys: &[i32]) -> bool {
        // Mirror the special healing permission in injured_allies_in_keys.
        // The owner exception does not make this a patient for other healers.
        let through = if crate::calibration::full() {
            self.units[healer].profile.as_ref().and_then(|p| p.heal_through.clone())
        } else { None };
        for i in 0..self.ally_units.len() {
            let a = self.ally_units[i];
            let x = &mut self.units[a];
            if !x.alive || !x.deployed || x.kind == Kind::Device
                || !keys.contains(&(x.tile_r * COLS + x.tile_c))
                || x.profile.as_ref().is_some_and(|p| p.no_heal) { continue; }
            let hp = x.hp;
            let stats = x.s();
            if hp >= stats.max_hp - 1e-6 { continue; }
            if !stats.flags.has("noHeal") || through.as_ref().is_some_and(|f| f(self, healer, a)) {
                return true;
            }
        }
        false
    }

    /// skills.js allyTargetsOk: does this skill act on a registered ally target, so that one may start it? Never a heal skill.
    /// SkillSpec `ally_targets` answers for a kit; without it: a skill that acts through the unit's own attacks — a timed one
    /// that keeps attacking or a cast that is the next attack — on a unit that attacks
    fn skill_ally_targets_ok(&mut self, u: UId) -> bool {
        let no_attack = self.units[u].profile.as_ref().map(|p| p.no_attack).unwrap_or(false);
        let s = sk(self, u);
        if s.heal_skill || s.no_skill || s.kind == "passive" { return false; }
        let spec = s.spec.clone();
        if let Some(v) = spec.as_ref().and_then(|x| x.ally_targets) { return v; }
        if no_attack { return false; }
        let at = spec.as_ref().and_then(|x| x.attack.as_ref());
        if at.and_then(|a| a.no_attack).unwrap_or(false) { return false; }
        s.is_timed() || at.is_some()
    }
    /// skills.js _allyTargetIn(keys): a registered ally target (白铁's 铁钳号·原型机) on `keys` counts like an enemy for the
    /// automatic start of a skill that acts on it
    fn skill_ally_target_in(&mut self, u: UId, keys: &[i32]) -> bool {
        if self.mem_bits & 1 == 0 || !self.skill_ally_targets_ok(u) { return false; }
        !self.ally_targets_in_keys(keys, u).is_empty()
    }
    /// _defaultCondition(range)
    fn skill_default_condition(&mut self, u: UId, range: Option<Vec<i32>>) -> bool {
        if self.range_changed(u) { self.refresh_range(u); }
        let keys = range.unwrap_or_else(|| self.units[u].base_range_keys.clone().unwrap_or_else(|| self.units[u].range_keys.clone()));
        let heal_skill = sk(self, u).heal_skill;
        let prof = self.units[u].profile.clone().unwrap();
        if heal_skill {
            let el = prof.heal.as_ref().and_then(|h| h.element_heal_ratio).map(|x| x != 0.0).unwrap_or(false);
            if !self.injured_allies_in_keys(&keys, u, el).is_empty() { return true; }
            if sk(self, u).trigger_enemies { todo!("triggerEnemies"); }
            return false;
        }
        // Santalla S2 checks for presence in its configured trigger area.
        // It does not need a selectable target for an ordinary attack.
        if sk(self, u).id == "skchr_sntlla_2" {
            return self.any_enemy_in_keys(&keys, u) || self.skill_ally_target_in(u, &keys);
        }
        // canTargetEnemy with unit.profile: its skipEnemy(e) (矩 / 嵯峨 kit trait) too
        let skip = prof.skip_enemy.clone();
        let el = self.enemies_in_keys(&keys, Some(u), Some(prof.rule()));
        if el.into_iter().any(|e| !skip.as_ref().map(|f| f(self, e)).unwrap_or(false)) { return true; }
        if self.skill_ally_target_in(u, &keys) { return true; }
        if prof.fortress { todo!("fortress default condition"); }
        if !self.units[u].blocking.is_empty() && prof.priority.as_deref() != Some("hatredDesc")
            && self.blocked_targets(u, Some(prof.rule())).into_iter().any(|e| !skip.as_ref().map(|f| f(self, e)).unwrap_or(false)) { return true; }
        !sk(self, u).trigger_ranges.is_empty() && self.skill_extra_trigger_satisfied(u, true)
    }
    /// addTriggerRange(fn, { attackOnly }): an extra DEFAULT-trigger range; returns the handle its unregister fn removes
    pub fn skill_add_trigger_range(&mut self, u: UId, f: TriggerRangeFn, attack_only: bool) -> u64 {
        let s = sk(self, u);
        s.trigger_range_seq += 1;
        let id = s.trigger_range_seq;
        s.trigger_ranges.push((id, f, attack_only));
        id
    }
    /// the unregister fn addTriggerRange returned
    pub fn skill_remove_trigger_range(&mut self, u: UId, id: u64) { sk(self, u).trigger_ranges.retain(|x| x.0 != id); }
    /// _extraTriggerSatisfied(allowAttackOnly): an enemy inside one of the content trigger ranges
    fn skill_extra_trigger_satisfied(&mut self, u: UId, allow_attack_only: bool) -> bool {
        let list: Vec<(TriggerRangeFn, bool)> = sk(self, u).trigger_ranges.iter().map(|x| (x.1.clone(), x.2)).collect();
        for (f, attack_only) in list {
            if !allow_attack_only && attack_only { continue; }
            let entries = match self.safe("skill.triggerRange", |bt| f(bt, u)) { Some(l) => l, None => continue };
            for x in entries {
                let any = super::queries::TargetRule { can_hit_fly: true, ..Default::default() };
                let (keys, prof) = match x {
                    TrigEntry::Unit(a) => { let y = &self.units[a]; if y.side == Side::Ally && y.alive && y.deployed && !y.hidden { (y.range_keys.clone(), any) } else { continue } }
                    TrigEntry::Keys(k) => (k, any),
                    TrigEntry::Prof(k, p) => (k, p),
                };
                if keys.is_empty() { continue; }
                if !self.enemies_in_keys(&keys, Some(u), Some(prof)).is_empty() { return true; }
                // _allyTargetIn(keys): a registered ally target (Battle.setAllyTarget) on those tiles
                if self.skill_ally_target_in(u, &keys) { return true; }
            }
        }
        false
    }
    /// onAboutToAttack(): true when the skill fired
    pub fn skill_on_about_to_attack(&mut self, u: UId) -> bool {
        if !sk(self, u).ready() || self.units[u].s().flags.has("silence") { return false; }
        { let s = sk(self, u); if (s.active && s.is_timed()) || s.cast.is_some() { return false; } if s.rule == "TAKE_DAMAGE" || s.rule == "NEVER" || TICK_RULES.contains(&s.rule.as_str()) { return false; } }
        if sk(self, u).pending || sk(self, u).finish_on_recovery || self.skill_op_cooling(u) { return false; }
        // guardian charged heals supply their own attack target: no enemy is required (#406)
        if sk(self, u).trigger_allies { if !self.skill_ally_trigger_satisfied(u) { return false; } }
        else if !self.skill_default_condition(u, None) { return false; }
        sk(self, u).before_attack = true;
        let r = self.skill_activate(u, "DEFAULT", false);
        sk(self, u).before_attack = false;
        r
    }
    /// onDamaged()
    pub(super) fn credit_damage_sp(&mut self, u: UId) {
        if self.units[u].skill.as_ref().map(|s| s.no_skill).unwrap_or(true) { return; }
        { let s = sk(self, u); if s.sp_type == "hurt" && !(s.active && s.is_timed()) { self.skill_gain_sp(u, 1.0, "hurt", false, false); } }
    }
    pub fn skill_on_damaged(&mut self, u: UId) {
        if self.units[u].skill.as_ref().map(|s| s.no_skill).unwrap_or(true) { return; }

        let s = sk(self, u);
        if s.rule == "TAKE_DAMAGE" && s.ready() && !s.pending && !(s.active && s.is_timed()) && self.units[u].can_act() && !self.units[u].s().flags.has("silence") && !self.skill_op_cooling(u) {
            self.skill_activate(u, "TAKE_DAMAGE", false);
        }
    }
    /// activate(reason, { free })
    pub fn skill_activate(&mut self, u: UId, reason: &str, free: bool) -> bool {
        if let Some(g) = sk(self, u).activate_guard.clone() { if !g(self, u) { return false; } }
        { let s = sk(self, u); if s.no_skill || s.kind == "passive" { return false; } if !free && !s.ready() { return false; } if (s.active && s.is_timed()) || s.cast.is_some() { return false; } }
        if !self.units[u].alive || !self.units[u].deployed { return false; }
        if crate::realfix::on(crate::realfix::EPMEDIC) && sk(self,u).id == "skchr_chnut_1" && self.chnut_patient(u).is_none() { return false; }
        if crate::realfix::on(crate::realfix::SPORE) && sk(self,u).id == "skchr_podego_2" && !self.skill_default_condition(u,None) { return false; }
        if !free { if let Some(l) = self.ext.get("layercap:log").cloned() { let c = self.skill_sp_cost(u); crate::layercap::note_cost(&l, u, c); } }
        let t = self.time;
        let op_delay = super::AUTO_OP_COOLDOWN;
        if self.kind == "normal" && crate::calibration::full() && !free && sk(self, u).manual {
            self.last_manual_poll = Some(self.tick_count);
        }
        // PRTS 技能: the SP timer pauses while recovery is blocked. A
        // replacement attack's hit and the end of the orange bar need not
        // coincide. Keep its charge debit and hit on their original frames.
        // A stored charge remains usable, even while new SP is blocked.
        if self.kind == "normal" && !free && reason == "DEFAULT"
            && crate::calibration::full()
            && self.units[u].skill.as_ref().is_some_and(|s| {
                s.before_attack && s.sp_type == "time" && !s.is_timed()
                    && s.spec().attack.is_some() && !s.heal_skill && !s.trigger_allies
                    && (s.max_charges > 1.)
            })
        {
            let iv = self.units[u].s().interval;
            let until = t + super::period_on_grid(iv, self.dt);
            let s = sk(self, u);
            s.attack_lock_until = s.attack_lock_until.max(until);
        }
        if self.has_hook("chargeCycle") && self.units[u].skill.as_ref().is_some_and(|s|
            s.sp_type == "time" && s.before_attack && !s.is_timed())
        {
            let amount = self.skill_sp_cost(u);
            let dt = self.dt;
            let s = sk(self, u);
            let mut c = Ctx { source: Some(u), amount,
                value: serde_json::json!([s.charges, s.sp, s.max_charges, s.natural_left,
                    ((s.attack_lock_until - t).max(0.) / dt).round()]),
                ..Default::default() };
            self.emit("chargeCycle", &mut c);
        }
        // Narrow control for Archetto S1. Keep the global replacement
        // attack lock option independent for other operators.

        { let s = sk(self, u);
          if !free { let was_full = s.charges >= s.max_charges; s.charges -= 1.0; if s.max_charges == 1.0 || was_full { s.sp = 0.0; } }
          s.activations += 1; s.last_start = t; if s.manual { s.op_ready_at = t + op_delay; } }
        if free { if let Some(l) = self.ext.get("layercap:log").cloned() { crate::layercap::note_sp(&l, u, "@free", 1.0); } }
        if crate::realfix::on(crate::realfix::SKILLINTRO) && sk(self, u).is_timed() {
            let frames = intro_frames(&sk(self, u).id);
            if frames > 0 {
                super::windup::cancel(&mut self.units[u]);
                // Use complete battle steps even when the fixed-point dt is just below 1/30.
                let steps = (frames as f64 * self.dt.recip().round() / 30.).ceil();
                let until = t + steps * self.dt;
                let s = sk(self, u);
                s.intro_reason = Some(reason.into());
                s.cast = Some(CastClip { hit_at: t, until, hit: true, follow_up: None });
                return true;
            }
        }
        self.skill_begin(u, reason);
        true
    }
    fn skill_begin(&mut self, u: UId, reason: &str) {
        let t = self.time;
        if sk(self, u).is_timed() {
            super::windup::cancel(&mut self.units[u]);
            let s = sk(self, u);
            s.active = true;
            s.time_left = if s.kind == "duration" { crate::jsmath::max(0.01, s.duration) } else if s.kind == "ammo" && s.duration > 0.0 { s.duration } else { f64::INFINITY };
            s.ammo_left = if s.kind == "ammo" { crate::jsmath::max(1.0, s.ammo) } else { 0.0 };
            s.ammo_max = s.ammo_left;
            if !s.spec.as_ref().is_some_and(|x| x.defer_mods) { self.skill_apply_mods(u); }
            // The mode and its buffs are live during an opening without a hit
            // event. Only the next attack waits. Never shorten a prior cooldown.
            if crate::realfix::on(crate::realfix::SKILLLEAD) {
                let lead = measured_lead(&sk(self,u).id);
                let wait = snap_to_step(lead as f64 / 30., self.dt);
                if wait > self.units[u].atk_cd && lead > 0 {
                    self.units[u].atk_cd = wait;
                    sk(self,u).attack_hold_until = t + wait;
                }
            }
        } else {
            let spec = sk(self, u).spec();
            if spec.cast.is_some() && spec.attack.is_none() { super::windup::enter_cast(&mut self.units[u]); }
            let s = sk(self, u);
            s.active = true; s.pending = spec.attack.is_some();
            if spec.mods.is_some() || spec.flags.is_some() || spec.targeting.is_some() { self.skill_apply_mods(u); }
            // a cast clip (SkillSpec `cast`): the skill stays on until the clip ends, its effect at the hit (skill_cast_tick)
            if let Some((time, hit)) = spec.cast {
                let dt = self.dt;
                let iv = self.units[u].s().interval;
                let s = sk(self, u);
                if !s.pending {
                    let follow_up = (s.id == "skchr_snhunt_2").then(|| {
                        let (_,marker) = fit_cast(&s.id,time,11./30.,iv);
                        t + snap_to_step(marker,dt)
                    });
                    let (time,hit) = fit_cast(&s.id,time,hit,iv);
                    let measured = standalone_cast(&s.id).is_some() || matches!(s.id.as_str(), "skchr_chnut_1" | "skchr_podego_2" | "skchr_snhunt_2");
                    let delay = |v: f64| if measured { snap_to_step(v,dt) } else { v.max(0.) };
                    s.cast = Some(CastClip { hit_at:t+delay(hit), until:t+delay(time), hit:false, follow_up });
                }
            }
        }
        let f = sk(self, u).spec().on_start.clone();
        self.skill_call(u, f, SkillCtx { reason: reason.into(), ..Default::default() });
        if self.has_hook("skillStart") { let mut c = Ctx { unit: Some(u), reason: Some(reason.into()), ..Default::default() }; self.emit("skillStart", &mut c); }
        { let s = sk(self, u); if s.active && s.ammo_left > s.ammo_max { s.ammo_max = s.ammo_left; } }
        // a zero-length clip: hit and end now
        { let now = self.time; let s = sk(self, u); if s.active && s.cast.map(|c| c.until <= now + 1e-9).unwrap_or(false) { self.skill_cast_tick(u); } }
        if !sk(self, u).is_timed() && !sk(self, u).pending && sk(self, u).cast.is_none() {
            self.skill_end(u, "instant");
            let has_attack = sk(self, u).spec().attack.is_some();
            if !sk(self, u).active && !has_attack && !sk(self, u).before_attack && self.units[u].alive {
                let iv = self.units[u].s().interval;
                if iv > 0.0 { let t = self.time; sk(self, u).next_cast_at = t + iv; }
            }
        }
    }
    /// onAttackPerformed(targets, usedOverride, noAmmo)
    pub fn skill_on_attack_performed(&mut self, u: UId, targets: &[UId], used_override: bool, no_ammo: bool) {
        if sk(self, u).no_skill { return; }
        let mut no_ammo = no_ammo;
        let skill_attack = { let s = sk(self, u); s.active && (s.is_timed() || (used_override && s.pending)) };
        let on_attack = { let s = sk(self, u); if s.active { s.spec().on_attack.clone() } else { None } };
        if let Some(f) = on_attack { let c = self.skill_call(u, Some(f), SkillCtx { targets: targets.to_vec(), no_ammo, ..Default::default() }); no_ammo = c.no_ammo; }
        let (active, kind, pending, timed) = { let s = sk(self, u); (s.active, s.kind.clone(), s.pending, s.is_timed()) };
        if active && kind == "ammo" && no_ammo {
        } else if active && kind == "ammo" {
            sk(self, u).ammo_left -= 1.0;
            if self.has_hook("ammoUsed") { let mut c = Ctx { unit: Some(u), ..Default::default() }; c.extra.insert("left".into(), sk(self, u).ammo_left.into()); self.emit("ammoUsed", &mut c); }
            if sk(self, u).ammo_left <= 0.0 { self.skill_end(u, "ammo"); }
        } else if used_override && pending && !timed {
            sk(self, u).pending = false;
            // Independent control: delay the end event (including the
            // 迅捷 roll), never the projectile, to the recovery boundary.
            {
                self.skill_end(u, "instant");
            }
        }
        let s = sk(self, u);
        if s.sp_type == "attack" && !skill_attack && !(s.active && s.is_timed()) { self.skill_gain_sp(u, 1.0, "attack", false, false); }
    }
    /// dev's _castTick(): the clip's `on_cast` at its hit (not for a unit that cannot act then: the hit is lost), and the
    /// skill's end when the clip runs out — first in the skill tick, before the unit's attack check of the same tick
    fn skill_cast_tick(&mut self, u: UId) {
        let c = match sk(self, u).cast { Some(c) => c, None => return };
        let now = self.time;
        let generation = sk(self,u).activations;
        for (i,at) in [(!c.hit).then_some(c.hit_at), c.follow_up].into_iter().enumerate() {
            if !at.is_some_and(|v| now + 1e-9 >= v) { continue; }
            if let Some(x) = sk(self,u).cast.as_mut() {
                if i == 0 { x.hit = true; } else { x.follow_up = None; }
            }
            if self.units[u].alive && self.units[u].can_act() {
                let f = sk(self,u).spec().on_cast.clone();
                self.skill_call(u,f,SkillCtx::default());
            }
            if sk(self,u).cast.is_none() || sk(self,u).activations != generation { return; }
        }
        let same = sk(self, u).cast.map(|x| x.hit_at == c.hit_at && x.until == c.until).unwrap_or(false);
        if same && self.time + 1e-9 >= c.until { sk(self, u).cast = None; self.skill_end(u, "instant"); }
    }
    /// end(reason)
    pub fn skill_end(&mut self, u: UId, reason: &str) {
        sk(self, u).finish_on_recovery = false;
        if sk(self, u).intro_reason.take().is_some() { sk(self, u).cast = None; return; }
        { let s = sk(self, u); if !s.active || (s.kind == "passive" && reason != "death") { return; } }
        if sk(self, u).is_timed() {
            let remaining = sk(self,u).attack_hold_until - self.time;
            if remaining > 0. && self.units[u].atk_cd <= remaining + self.dt + 1e-9 { self.units[u].atk_cd = 0.; }
            sk(self,u).attack_hold_until = f64::NEG_INFINITY;
            super::windup::leave_mode(&mut self.units[u]);
        }
        { let s = sk(self, u); s.active = false; s.pending = false; s.cast = None; s.time_left = 0.0; s.ammo_left = 0.0; s.ammo_max = 0.0; }
        let n = sk(self, u).activations;
        let f = sk(self, u).spec().on_end.clone();
        self.skill_call(u, f, SkillCtx { reason: reason.into(), ..Default::default() });
        if sk(self, u).active || sk(self, u).activations != n { return; }
        self.skill_remove_mods(u);
        if self.has_hook("skillEnd") { let mut c = Ctx { unit: Some(u), reason: Some(reason.into()), ..Default::default() }; self.emit("skillEnd", &mut c); }
    }
    /// attackOverride()
    pub fn skill_attack_override(&self, u: UId) -> Option<ProfileOv> {
        let s = self.units[u].skill.as_ref()?;
        if !s.active { return None; }
        if s.is_timed() || s.kind == "passive" { return s.spec().attack.clone(); }
        if s.pending { s.spec().attack.clone() } else { None }
    }
    /// targetingOverride()
    pub fn skill_targeting_override(&self, u: UId) -> Option<Targeting> {
        let s = self.units[u].skill.as_ref()?;
        if !s.active { return None; }
        let tg = s.spec().targeting.clone()?;
        if !s.is_timed() && s.kind != "passive" && !s.pending { return None; }
        Some(tg)
    }
    pub fn skill_trigger_allies(&self, u: UId) -> bool { self.units[u].skill.as_ref().map(|s| s.trigger_allies).unwrap_or(false) }
    /// _triggerKeys(): the trigger grid at the unit's tile / direction (cached); ACTIVE_RANGE grows it by baseRangeExtend
    fn skill_trigger_keys(&mut self, u: UId) -> Vec<i32> {
        let tile = self.units[u].tile_r * COLS + self.units[u].tile_c;
        let no_ext = sk(self, u).spec().targeting.as_ref().map(|t| t.no_range_extend).unwrap_or(false);
        let ext = if matches!(sk(self, u).rule.as_str(), "ACTIVE_RANGE" | "ENEMY_CHECK" | "MEDICAL_CHECK") && !no_ext { let e = self.units[u].s().base_range_extend; if e.is_nan() { 0.0 } else { e } } else { 0.0 };
        let dir = self.units[u].dir;
        if let Some((k, t, d, e)) = &sk(self, u).trig_keys { if *t == tile && *d == dir && *e == ext { return k.clone(); } }
        let grid = sk(self, u).trigger_grid.clone().unwrap_or_default();
        let keys = super::queries::absolute_range_keys(&grid, self.units[u].tile_r, self.units[u].tile_c, dir, ext);
        sk(self, u).trig_keys = Some((keys.clone(), tile, dir, ext));
        keys
    }
    /// setTrigger(rule, grid)
    pub fn skill_set_trigger(&mut self, u: UId, rule: &str, grid: Option<Grid>) {
        let s = sk(self, u);
        s.rule = rule.to_uppercase();
        s.trigger_grid = grid.filter(|g| !g.is_empty());
        s.trig_keys = None;
    }
    /// addCharge(n)
    pub fn skill_add_charge(&mut self, u: UId, n: f64) {
        if !n.is_finite() { return; }
        if n > 0.0 { if let Some(l) = self.ext.get("layercap:log").cloned() { crate::layercap::note_sp(&l, u, "@charge", n); } }
        let cost = self.skill_sp_cost(u);
        let s = sk(self, u);
        s.charges = crate::jsmath::max(0.0, crate::jsmath::min(s.max_charges, s.charges + n));
        if s.charges >= s.max_charges { s.sp = cost; }
    }
}
