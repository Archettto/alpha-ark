//! SH_REAL_FIXES (2026-12-15): opt-in fixes where the remake (upstream dev 8772b8fc, and so our port) departs from the
//! game's own data / description, found by a check of the remake's leader kits against the game data (2026-12-15; all of them
//! are on in training). Not upstream ports (that is
//! SH_DEV_FIXES): each one is our reading of the official text or blackboard, documented at its call site.
//! The value is `all` or a comma list of the short names below; unset or empty = every fix off, i.e. the engine bit for bit
//! as before. An unknown name panics, so a typo cannot silently leave a fix off.

/// short names, in bit order
const NAMES: &[&str] = &["storm", "chaindecay", "chargereset", "beast", "shellzone", "summonexcl"];

/// `storm`: hidden 假想敌：鳍's 雷暴天气 ("周期性雷击站位密集的我方单位", Weather.interval 30) strikes the densest 3×3 of our
/// units (Weather.atk_scale arts + Weather.ep_damage_ratio neural on each), not only a tile two units share — sim/content/regbosses.rs
pub const STORM: u32 = 1 << 0;
/// `chaindecay`: hidden 鳍's chain loses Charge.attack@chain.atk_scale (×0.75) per further jump, arts and neural ("每次跳跃伤害降低",
/// "每次传导都会衰减伤害"), as every other enemy chain of the remake — sim/content/regbosses.rs
pub const CHAINDECAY: u32 = 1 << 1;
/// `chargereset`: hidden 鳍's Charge stacks count consecutive attacks on one target only ("连续攻击同一目标时…"): a new target
/// starts again at 1 — sim/content/regbosses.rs
pub const CHARGERESET: u32 = 1 << 2;
/// `beast`: 矩兽's 【非命】 adds Overload.block_volume to its block weight ("自身占用阻挡数…提升": 最终攻势 2 → 3) instead of setting
/// it; 【明力】's damage cut applies to physical and arts damage only ("受到的物理与法术伤害大幅降低"), not true — sim/content/regbosses.rs
pub const BEAST: u32 = 1 << 3;
/// `shellzone`: 刺胄之弹's blast leaves its 3×3 zone for killed.duration s; every second (from the blast) each unit inside takes
/// killed.value physical and a killed.stun stun (PRTS 爆炸模式), instead of one stun + DoT on the units there at the blast —
/// sim/content/bosses.rs
pub const SHELLZONE: u32 = 1 << 4;
/// `summonexcl`: under SH_ENEMY_BUFFS a leader's mid-fight summons (刺胄之弹, 胄's drones, 余音) take the real buffs with their own
/// key's enemy_exclude (补给线 / 攻坚装备XXXVII / LIX's HP spare the shell and 余音), as the wave spawns do — teach.rs, bosses.rs
pub const SUMMONEXCL: u32 = 1 << 5;

fn mask() -> u32 {
    static M: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        let v = std::env::var("SH_REAL_FIXES").unwrap_or_default();
        let mut m = 0u32;
        for name in v.split(',').map(|x| x.trim()).filter(|x| !x.is_empty()) {
            if name == "all" { m |= (1u32 << NAMES.len()) - 1; continue; }
            match NAMES.iter().position(|n| *n == name) {
                Some(i) => m |= 1 << i,
                None => panic!("SH_REAL_FIXES: unknown fix {:?} (known: all, {})", name, NAMES.join(", ")),
            }
        }
        m
    })
}

/// is the fix `bit` (STORM, …) on
#[inline]
pub fn on(bit: u32) -> bool { mask() & bit != 0 }

/// SH_REAL_TRACE=<file> (verification only): the call sites of these fixes append one JSON line per event (both with the fix on
/// and off), tagged with the battle's seed / round / kind. Recording only reads the battle: games are the same with or without it.
fn trace_file() -> &'static Option<std::sync::Mutex<std::fs::File>> {
    static F: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> = std::sync::OnceLock::new();
    F.get_or_init(|| {
        let p = std::env::var("SH_REAL_TRACE").ok().filter(|s| !s.is_empty())?;
        Some(std::sync::Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&p).unwrap_or_else(|e| panic!("SH_REAL_TRACE {}: {}", p, e))))
    })
}
#[inline]
pub fn trace_on() -> bool { trace_file().is_some() }
/// append `v` with the battle's seed, round, kind and time
pub fn trace(b: &crate::sim::Battle, mut v: serde_json::Value) {
    use std::io::Write;
    let f = match trace_file() { Some(f) => f, None => return };
    if let Some(o) = v.as_object_mut() {
        o.insert("seed".into(), b.seed.into()); o.insert("r".into(), b.round.into()); o.insert("kind".into(), b.kind.clone().into());
        o.insert("t".into(), serde_json::json!((b.time * 1000.0).round() / 1000.0));
    }
    if let Ok(mut f) = f.lock() { let _ = writeln!(f, "{}", v); }
}
