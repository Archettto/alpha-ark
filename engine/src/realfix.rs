//! Rules derived from client data and replays. Standard builds enable all rules.
//! SH_SOLO_MOVE controls the single-player wave speed independently.
//! Only the audit-switches feature interprets the full SH_REAL_FIXES mask,
//! where an empty mask selects the old behavior.

/// short names, in bit order
const NAMES: &[&str] = &["storm", "chaindecay", "chargereset", "beast", "shellzone", "summonexcl", "childexcl", "poolextra", "bossclock", "orchestra", "bossstep", "hitround", "buffround", "speedfloor", "zerostats", "fixedstep", "stalkertaunt", "encounters", "statusimmune", "skillclock", "bossack", "fpdamage", "fpinterval", "fpmove", "childslot", "nsbomb", "mhslim", "mirrortarget", "mhslimclip", "arcaneres", "arcanehp", "solomove", "snowtarget", "mitmpiece", "ubba", "mmstck", "robrtapiece", "skillintro", "strikeclip", "tombstone", "miraroll", "dronelock", "blockclip", "castclip", "skilllead", "epmedic", "pool128", "spore", "styler", "relief", "wflsame", "shieldchain", "lethhate", "freezeclock", "lurecross", "blockrange", "capround", "arcspeed"];

/// `storm`: hidden 假想敌：鳍's 雷暴天气 ("周期性雷击站位密集的我方单位", Weather.interval 30) strikes the densest 3×3 of our
/// units (Weather.atk_scale arts + Weather.ep_damage_ratio neural on each), not only a tile two units share — sim/content/regbosses.rs
pub const STORM: u64 = 1 << 0;
/// `chaindecay`: hidden 鳍's chain loses Charge.attack@chain.atk_scale (×0.75) per further jump, arts and neural ("每次跳跃伤害降低",
/// "每次传导都会衰减伤害"), as every other enemy chain of the remake — sim/content/regbosses.rs
pub const CHAINDECAY: u64 = 1 << 1;
/// `chargereset`: hidden 鳍's Charge stacks count consecutive attacks on one target only ("连续攻击同一目标时…"): a new target
/// starts again at 1 — sim/content/regbosses.rs
pub const CHARGERESET: u64 = 1 << 2;
/// `beast`: 矩兽's 【非命】 adds Overload.block_volume to its block weight ("自身占用阻挡数…提升": 最终攻势 2 → 3) instead of setting
/// it; 【明力】's damage cut applies to physical and arts damage only ("受到的物理与法术伤害大幅降低"), not true — sim/content/regbosses.rs
pub const BEAST: u64 = 1 << 3;
/// `shellzone`: 刺胄之弹's blast leaves its 3×3 zone for killed.duration s; every second (from the blast) each unit inside takes
/// killed.value physical and a killed.stun stun (PRTS 爆炸模式), instead of one stun + DoT on the units there at the blast —
/// sim/content/bosses.rs
pub const SHELLZONE: u64 = 1 << 4;
/// `summonexcl`: under SH_ENEMY_BUFFS a leader's mid-fight summons (刺胄之弹, 胄's drones, 余音) take the real buffs with their own
/// key's enemy_exclude (补给线 / 攻坚装备XXXVII / LIX's HP spare the shell and 余音), as the wave spawns do — teach.rs, bosses.rs
pub const SUMMONEXCL: u64 = 1 << 5;
/// `childexcl` (2026-12-18): under SH_ENEMY_BUFFS an enemy spawned by another (器物 children, splits: helpers.js
/// spawnChildren with the parent's mods) takes the real buffs with its own key's enemy_exclude, as the wave spawns do (teach.rs
/// real_override), instead of the parent's HP / ATK multipliers. 补给线 VI and others spare the 器物 children: the replay of 18 real
/// rounds with such parents leaked 35–40 against 14 real, 12–17 with each child's own exclusions — sim/content/ekits.rs
pub const CHILDEXCL: u64 = 1 << 6;
/// `poolextra` (2026-12-18): a leader's pool at the fight's start is floor(single × (100 n + 1) / 100) for n seats
/// alive (35 of 35 real fights, n = 1, 3, 4), one single pool's 1 % above the remake's single (solo) or n × single (co-op) —
/// teach.rs run_final / boss_candidate_opts, coop.rs
pub const POOLEXTRA: u64 = 1 << 7;
/// the real start pool for `single` (one seat's pool) and n seats with SH_REAL_FIXES=poolextra, else None
pub fn pool_extra(single: f64, n: usize) -> Option<f64> { if on(POOLEXTRA) && single.is_finite() && single > 0.0 { Some((single * (100.0 * n as f64 + 1.0) / 100.0).floor()) } else { None } }

/// `bossclock` (2026-12-18): the solo leader fight (teach.rs run_final, the teacher's eval_boss) runs its countdown /
/// overtime clock at BOSS_CLOCK_SCALE (1.5) game seconds per real second instead of bossRules.timeScale (the remake's assumed 2×).
/// Live captures (leader rounds: 10 steps per wall second, the overtime drain 1 LP per 10 steps from step
/// ~1205) show ≈ 1.5 game s per real s: 艾雅法拉 S3 (15 s) ≈ 95–100 steps where the remake runs it 435–470 ticks, and
/// 243 normal rounds' Rust battle length ÷ live wall length has median 1.57 (IQR 1.48–1.64).
/// Co-op leader fights too since 2026-12-28 (coop.rs boss_speed_on, SH_COOP_BOSSCLOCK=0: solo only).
/// Empirical calibration. Use all,-bossclock to keep the configured countdown.
pub const BOSSCLOCK: u64 = 1 << 8;
/// game seconds per real second of the leader fight under `bossclock`
pub const BOSS_CLOCK_SCALE: f64 = 1.5;
/// `orchestra`: 残党 / 巫王乐团圆号手 and 鼓手 (enemy_1373_ltnhor / enemy_1376_ltndru and their _2, 特训敌人·致命 pool) get the kits
/// the remake leaves out (hasKit false): every third attack is the skill (spCost 2, SP from attacks) — the horn's strikes one
/// more ally within 1.5 of its target (「攻击2次后，下一次攻击额外攻击一个目标」, PRTS 劈音), the drummer's is an ATK ×1 arts blast
/// on every ally within 2.0 (PRTS 重奏), and the drummer attacks within 1.5 when unblocked (PRTS; its client range is
/// undefined, read as 0); not while silenced — sim/content/ekits.rs horn / drummer / real_has_kit, gated in enemies.rs on_spawn
pub const ORCHESTRA: u64 = 1 << 9;
/// Non-tutorial leader fields in the training engine take 20 simulation steps per game second.
pub const BOSSSTEP: u64 = 1 << 10;
/// Convert each damage event to single precision and round up before charging the leader pool.
pub const HITROUND: u64 = 1 << 11;
/// SH_ENEMY_BUFFS writes integer HP and attack back after each applicable multiplier.
pub const BUFFROUND: u64 = 1 << 12;
/// Default floor for moving enemies. Explicit overrides and stationary units keep their values.
pub const SPEEDFLOOR: u64 = 1 << 13;
/// Preserve explicit zero stats when the export normalized them to defaults.
pub const ZEROSTATS: u64 = 1 << 14;
/// Represent the field time step in whole units of 2^-32 seconds.
pub const FIXEDSTEP: u64 = 1 << 15;
/// Stalker base stats already include the reduced targeting priority.
pub const STALKERTAUNT: u64 = 1 << 16;
/// Bounty encounters with explicit skill data but no registered kit.
pub const ENCOUNTERS: u64 = 1 << 17;
/// Honor immunity names exported with the enemy definition.
pub const STATUSIMMUNE: u64 = 1 << 18;
/// Resolve enemy cooldown boundaries at Q32.32 precision.
pub const SKILLCLOCK: u64 = 1 << 19;

/// Group offline solo hits at each step. External confirmation uses explicit sequence numbers.
pub const BOSSACK: u64 = 1 << 20;
/// Q32.32 damage reduction and float32 minimum damage constant.
pub const FPDAMAGE: u64 = 1 << 21;
/// Q32.32 attack interval.
pub const FPINTERVAL: u64 = 1 << 22;
/// Q32.32 route distance and position updates.
pub const FPMOVE: u64 = 1 << 23;
/// Keep the runtime token flag when a child enters the helper field.
pub const CHILDSLOT: u64 = 1 << 24;
/// 遮天面包机 drops a periodic bomb even when it has no normal attack target.
pub const NSBOMB: u64 = 1 << 25;
/// 灼热源石虫 / 炽焰源石虫 fire a projectile of speed 5 at any range, point-blank included.
pub const MHSLIM: u64 = 1 << 26;
/// 镜匠 S2 puts the 狂躁 converted from incoming damage on the unit that was hit, not on the attacker.
pub const MIRRORTARGET: u64 = 1 << 27;
/// Attack clip length and hit time of the two 源石虫, from the game data.
pub const MHSLIMCLIP: u64 = 1 << 28;
/// 奥术 applies an additive RES modifier only. The damage pipeline clamps RES at zero.
pub const ARCANERES: u64 = 1 << 29;
/// Restrict the Arcane rider to HP damage, excluding elemental gauge gain.
pub const ARCANEHP: u64 = 1 << 30;
/// Solo waves and mid-fight summons (leaders included) under SH_ENEMY_BUFFS: no ×1.3 move speed from round 3 unless the round's real effect list holds 急行军.
pub const SOLOMOVE: u64 = 1 << 31;
/// Use the normal ranged selector for 鸿雪, including her S2.
pub const SNOWTARGET: u64 = 1 << 32;
pub const MITMPIECE: u64 = 1 << 33;
pub const UBBA: u64 = 1 << 34;
pub const MMSTCK: u64 = 1 << 35;
pub const ROBRTAPIECE: u64 = 1 << 36;
pub const SKILLINTRO: u64 = 1 << 37;
pub const STRIKECLIP: u64 = 1 << 38;
/// ISW-DF stage penalties do not follow Tombstone into a Stronghold bounty.
pub const TOMBSTONE: u64 = 1 << 39;
// [web] = the rule follows a change of the web remake (sganggs/Stronghold-Protocol dev, r120-r128; § = its docs/history/0.4.0.md).
// Individually reversible in audit builds.
/// [web r128, PR #1121, §37.554] `miraroll`: 奇迹 also rolls its free refresh when a round start restocks the shop — not with a frozen
/// shop or a free refresh left, and not counted as a refresh.
pub const MIRAROLL: u64 = 1 << 40;
/// [web r121, PR #1115, §37.539] `dronelock`: 卡达 S2 / 耶拉 S2 send their drones with her own attack; a drone whose target is gone or
/// cannot be selected waits for her next attack; one damage ramp per drone.
pub const DRONELOCK: u64 = 1 << 41;
/// [web r123, §37.545] `blockclip`: the attack of an operator that blocks has its own clip (拉普兰德, 霜叶, 烈夏: the three of the web's
/// eight that are in this season).
pub const BLOCKCLIP: u64 = 1 << 42;
/// [web r124, §37.547-548] `castclip`: skills without a duration play a clip of their own, the effect on its strike frame (11 skills, the
/// web's frames). The web's r129 squeezes a clip longer than the attack interval; four skills here still cut it (`fit_cast`).
pub const CASTCLIP: u64 = 1 << 43;
/// [web r126, §37.550, in part] `skilllead`: no attack before the skill's opening clip ends. 35 of the 45 openings are the web's; the web
/// holds no opening for the other ten (`measured_lead`). In the web the whole skill starts after the clip, here its effects start at once.
pub const SKILLLEAD: u64 = 1 << 44;
/// [web r121, PR #1114 / #1116, §37.537-538] `epmedic`: 褐果 S1 is a 28-frame cast on the heaviest element damage, never without a
/// patient; 行医 heals order equal HP ratios by element damage.
pub const EPMEDIC: u64 = 1 << 45;
/// [web r127, §37.551] `pool128`: 缪尔赛思 has 4 copies (8 in co-op), ten items other stocks.
pub const POOL128: u64 = 1 << 46;
/// [web r120, PR #1113, §37.535] `spore`: 波登可 S2 throws at frame 21 and the cloud hits each enemy on contact, then every second.
pub const SPORE: u64 = 1 << 47;
/// [web r120, PR #1102, §37.536] `styler`: 罗比菈塔's 造型仪 only from the board, 25 s on the field, two shield layers held by the device.
pub const STYLER: u64 = 1 << 48;
/// [web r128, PR #1119, §37.552 / §37.555, in part] `relief`: operators 卡西米尔 (6) and 阿戈尔 (second direction) bring in from the bench keep
/// their own skill, module and items, get these two bonds' bonuses and can be replaced in turn. The web gives them every bond's and
/// strategy's bonus.
pub const RELIEF: u64 = 1 << 49;
/// `wflsame` (the real client, 2026-12-24; the web remake differs, it stacks both): two 华法琳 of the same form facing one operator
/// hand it one copy of their trait (garrison_143: still 7 / 14 layers a battle); a normal and an elite one give two (two ids).
/// Everything else granted, 阿米娅's extra layers above all, does stack per granter (devfix `garrison`, upstream #1089, whose
/// recording shows 阿米娅 only) — sim/content/garrisons.rs; the predictions (lpfeat.rs, lpfeat.py) always follow it
pub const WFLSAME: u64 = 1 << 50;
/// `shieldchain` (the real client; the web remake differs): hidden 假想敌：鳍 uses the ranged damage route on the initial attack and
/// every jump, at contact too, so a shield that takes melee attacks only (薇薇安娜's 散华) lets them through — sim/content/regbosses.rs
/// kit_eel. Off = the route is inferred from the flight, as in the remake (at contact: melee).
pub const SHIELDCHAIN: u64 = 1 << 51;
// Six rules of the real client, 2026-12-31. The web remake (r130) has `capround` too and differs in the others.
/// `lethhate`: 莱塔尼亚's 一个小节 / 一个乐部 are allied `Enemy` instances. At equal taunt the client ranks them by their remaining way (negated),
/// not by deployment order, so they come after the operators. Blockers and taunt still come first — sim/queries.rs aggro_key,
/// sim/content/lethania.rs pursuit_distance. Off = the latest deployed unit first, the summons included.
pub const LETHHATE: u64 = 1 << 52;
/// `freezeclock`: an enemy's attack cooldown keeps running while it is frozen, its attack still waits for the end of the freeze. A plain stun
/// stops the cooldown as before, and operators are not changed (no recording of either) — sim/ai.rs update_enemy.
pub const FREEZECLOCK: u64 = 1 << 53;
/// `lurecross`: 圣聆初雪 pulls an enemy to the nearest tile it can walk to among her own (if she stands on the ground) and the four beside it,
/// never to a diagonal one — sim/content/kits/sbell2.rs attract_goal.
pub const LURECROSS: u64 = 1 << 54;
/// `blockrange`: an operator of a ranged position reaches an enemy it blocks only inside its attack range (behind it: not at all). Melee
/// operators reach whatever they block — sim/queries.rs blocked_targets.
pub const BLOCKRANGE: u64 = 1 << 55;
/// `capround`: garrison traits that raise a layer cap (Mon3tr, 凛御银灰, 薇薇安娜): the percentages add up, the base cap is multiplied once and
/// rounded up, then the fixed bonuses are added. Off = one after the other, each rounded down — calibration.rs cap, sim/content/garrisons.rs
/// apply_stack_max, and the estimates in econ/gains.rs, layercap.rs and lpfeat.rs.
pub const CAPROUND: u64 = 1 << 56;
/// `arcspeed`: the shells of 集团军重型火炮 (elite) fly at 4 tiles/s and those of 变异巨岩蛛 at 12, also at contact. Off = 10, and an
/// immediate hit within 0.75 tile — sim/ai.rs enemy_attack.
pub const ARCSPEED: u64 = 1 << 57;
/// the granting trait of 华法琳 (规程 garrison_122, 盟约 garrison_72)
#[inline]
pub fn grants_once(granter_gid: &str) -> bool { granter_gid.starts_with("garrison_122_") || granter_gid.starts_with("garrison_72_") }

#[cfg(feature = "audit-switches")]
fn mask() -> u64 {
    static M: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *M.get_or_init(|| parse(&std::env::var("SH_REAL_FIXES").unwrap_or_default()))
}

// The movement override is evaluated only when building the wave. Other rules
// are constants in the standard engine, including inside the per-frame loop.
#[cfg(not(feature = "audit-switches"))]
fn solo_move() -> bool {
    static VALUE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| match std::env::var("SH_SOLO_MOVE").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        Ok(_) => panic!("SH_SOLO_MOVE expects 0 or 1"),
        Err(_) => {
            // Keep the explicit -solomove opt-out of older launch scripts.
            let v = std::env::var("SH_REAL_FIXES").unwrap_or_default();
            v.split(',').map(str::trim).rev()
                .find(|s| matches!(*s, "all" | "solomove" | "-solomove")) != Some("-solomove")
        }
    })
}

/// the mask of an SH_REAL_FIXES value (comma-separated, evaluated left to right)
#[cfg(any(test, feature = "audit-switches"))]
fn parse(v: &str) -> u64 {
    let mut m = 0u64;
    for name in v.split(',').map(|x| x.trim()).filter(|x| !x.is_empty()) {
        if name == "all" { m |= (1u64 << NAMES.len()) - 1; continue; }
        // "-name" takes a fix back out (e.g. all,-poolextra: a control run, 2026-12-18)
        if let Some(n) = name.strip_prefix('-') { match NAMES.iter().position(|x| *x == n) { Some(i) => { m &= !(1u64 << i); continue; } None => panic!("SH_REAL_FIXES: unknown fix {:?}", n) } }
        match NAMES.iter().position(|n| *n == name) {
            Some(i) => m |= 1u64 << i,
            None => panic!("SH_REAL_FIXES: unknown fix {:?} (known: all, {})", name, NAMES.join(", ")),
        }
    }
    m
}

/// is the fix `bit` (STORM, …) on
#[inline]
pub fn on(bit: u64) -> bool {
    #[cfg(feature = "audit-switches")]
    { mask() & bit != 0 }
    #[cfg(not(feature = "audit-switches"))]
    { bit & (((1u64 << NAMES.len()) - 1) & !SOLOMOVE) != 0 || (bit & SOLOMOVE != 0 && solo_move()) }
}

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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_includes_training_fixes_with_individual_opt_out() {
        let all = parse("all");
        assert_eq!(all, STORM | CHAINDECAY | CHARGERESET | BEAST | SHELLZONE | SUMMONEXCL | CHILDEXCL | POOLEXTRA | BOSSCLOCK | ORCHESTRA | BOSSSTEP | HITROUND | BUFFROUND | SPEEDFLOOR | ZEROSTATS | FIXEDSTEP | STALKERTAUNT | ENCOUNTERS | STATUSIMMUNE | SKILLCLOCK | BOSSACK | FPDAMAGE | FPINTERVAL | FPMOVE | CHILDSLOT | NSBOMB | MHSLIM | MIRRORTARGET | MHSLIMCLIP | ARCANERES | ARCANEHP | SOLOMOVE | SNOWTARGET | MITMPIECE | UBBA | MMSTCK | ROBRTAPIECE | SKILLINTRO | STRIKECLIP | TOMBSTONE | MIRAROLL | DRONELOCK | BLOCKCLIP | CASTCLIP | SKILLLEAD | EPMEDIC | POOL128 | SPORE | STYLER | RELIEF | WFLSAME | SHIELDCHAIN | LETHHATE | FREEZECLOCK | LURECROSS | BLOCKRANGE | CAPROUND | ARCSPEED);
        // every constant is its own name's bit
        for (n, bit) in [("childslot", CHILDSLOT), ("nsbomb", NSBOMB), ("mhslim", MHSLIM), ("mirrortarget", MIRRORTARGET), ("mhslimclip", MHSLIMCLIP), ("arcaneres", ARCANERES), ("arcanehp", ARCANEHP), ("solomove", SOLOMOVE), ("snowtarget", SNOWTARGET), ("mitmpiece", MITMPIECE), ("ubba", UBBA), ("mmstck", MMSTCK), ("robrtapiece", ROBRTAPIECE), ("skillintro", SKILLINTRO), ("strikeclip", STRIKECLIP), ("tombstone", TOMBSTONE), ("miraroll", MIRAROLL), ("dronelock", DRONELOCK), ("blockclip", BLOCKCLIP), ("castclip", CASTCLIP), ("skilllead", SKILLLEAD), ("epmedic", EPMEDIC), ("pool128", POOL128), ("spore", SPORE), ("styler", STYLER), ("relief", RELIEF), ("wflsame", WFLSAME), ("shieldchain", SHIELDCHAIN), ("lethhate", LETHHATE), ("freezeclock", FREEZECLOCK), ("lurecross", LURECROSS), ("blockrange", BLOCKRANGE), ("capround", CAPROUND), ("arcspeed", ARCSPEED)] {
            assert_eq!(parse(n), bit, "{n}");
        }
        assert_eq!(all.count_ones() as usize, NAMES.len());
        assert_eq!(parse("all,-bossclock"), all & !BOSSCLOCK);
        assert_eq!(parse("all,-bossclock,bossclock"), all);
        assert_eq!(parse("bossclock"), BOSSCLOCK);
        assert_eq!(parse(""), 0);
        assert_eq!(parse("all,-poolextra"), all & !POOLEXTRA);
        assert_eq!(parse("all,-childexcl"), all & !CHILDEXCL);
        assert_eq!(parse("nsbomb,mhslim,mirrortarget,mhslimclip"), NSBOMB | MHSLIM | MIRRORTARGET | MHSLIMCLIP);
        assert_eq!(parse("all,-snowtarget"), all & !SNOWTARGET);
        assert_eq!(parse("all,-solomove"), all & !SOLOMOVE);
        assert_eq!(parse("all,-arcanehp"), all & !ARCANEHP);
        assert_eq!(parse("all,-arcaneres"), all & !ARCANERES);
        assert_eq!(parse("all,-orchestra,-bossclock,-bossstep,-hitround,-buffround,-speedfloor,-zerostats,-fixedstep,-stalkertaunt,-encounters,-statusimmune,-skillclock,-bossack,-fpdamage,-fpinterval,-fpmove,-childslot,-nsbomb,-mhslim,-mirrortarget,-mhslimclip,-arcaneres,-arcanehp,-solomove,-snowtarget,-mitmpiece,-ubba,-mmstck,-robrtapiece,-skillintro,-strikeclip,-tombstone,-miraroll,-dronelock,-blockclip,-castclip,-skilllead,-epmedic,-pool128,-spore,-styler,-relief,-wflsame,-shieldchain,-lethhate,-freezeclock,-lurecross,-blockrange,-capround,-arcspeed"), (1 << 8) - 1);
    }
}
