//! Battle-start squad passives. Hand records are providers, never combat units.
//! Capture each provider once so re-entry and bench summons cannot grant it again.
use super::content::kits::{give_sp, num};
use super::defs::{OpDef, SimData};
use super::hooks::{Ctx, Owner};
use super::unit::{BuffRef, BuffSpec, Kind, UId};
use super::Battle;

use serde_json::Value;
use std::rc::Rc;

pub fn enabled(b: &Battle) -> bool {
    b.kind == "normal" && crate::calibration::full()
}

const HUNTERS: [&str; 6] = ["char_143_ghost", "char_263_skadi", "char_474_glady",
    "char_4145_ulpia", "char_1023_ghost2", "char_218_cuttle"];
pub(super) const SUI: [&str; 7] = ["char_2014_nian", "char_2015_dusk", "char_2023_ling",
    "char_2024_chyue", "char_2025_shu", "char_2026_yu", "char_2027_wang"];
const RHINE: [&str; 7] = ["char_108_silent", "char_128_plosis", "char_202_demkni",
    "char_249_mlyss", "char_1047_halo2", "char_135_halo", "char_1031_slent2"];

/// Compare magnitudes per effect, not the sum of copies. Values come from
/// the actual promotion/module record. Never substitute a stand-in's original.
#[derive(Clone, Copy, Default, Debug)]
struct Grants {
    rhodes: f64, floor: f64, speed: f64, hunter_atk: f64, skadi_hp: f64,
    shark_hp: f64, shark_sp: f64, caster: f64, rhine: f64, first: f64,
    initial: f64, triggered: f64, seasons: f64, sp: f64, period: f64,
}
impl Grants {
    fn add(&mut self, d: &OpDef, four_sui: bool) {
        let id = d.char_id.as_deref().unwrap_or("");
        for t in &d.talents {
            let val = |key: &str| num(t.bb.get(key), 0.0);
            match (id, t.name.as_str()) {
                ("char_4228_closur", "极限调度") => {
                    self.rhodes = self.rhodes.max(val("atk"));
                    self.floor = self.floor.min(val("cost"));
                }
                ("char_218_cuttle", "深海直觉") => self.speed = self.speed.max(val("attack_speed")),
                ("char_263_skadi", "深海掠食者") => {
                    self.hunter_atk = self.hunter_atk.max(val("atk"));
                    self.skadi_hp = self.skadi_hp.max(val("max_hp"));
                }
                ("char_1023_ghost2", "阿戈尔的深邃") => {
                    self.shark_hp = self.shark_hp.max(val("max_hp"));
                    self.shark_sp = self.shark_sp.max(val("sp_recovery_per_sec"));
                }
                ("char_180_amgoat", "炎息") if t.description.contains("携带时") =>
                    self.caster = self.caster.max(val("atk")),
                ("char_1038_whitw2", "叙拉古的荣幸") => {
                    self.initial = self.initial.max(val("sp"));
                    self.triggered = self.triggered.max(val("attack_speed"));
                }
                ("char_249_mlyss", "开源节流") => {
                    self.rhine = self.rhine.min(val("cost"));
                    self.first = self.first.min(val("runtime_cost"));
                }
                ("char_2025_shu", "天有四时") if four_sui && val("atk") > self.seasons => {
                    self.seasons = val("atk");
                    self.sp = val("sp");
                    self.period = val("interval");
                }
                _ => {}
            }
        }
    }

    fn include(&mut self, squad: &[Rc<OpDef>]) -> bool {
        // Different owners never pool the four Sui slots. In this mode multiple
        // copies exist, so keep distinct identities as the conservative rule.
        let four = SUI.iter().filter(|&&id| squad.iter().any(|d| d.char_id.as_deref() == Some(id))).count() >= 4;
        for d in squad { self.add(d, four); }
        four
    }
}

fn piece(data: &SimData, p: &Value) -> Option<Rc<OpDef>> {
    let id = p.get("chessId").or_else(|| p.get("id"))?.as_str()?;
    if p.get("standIn") == Some(&Value::Bool(true)) { return data.stand_ins.as_ref()?.get(id).cloned(); }
    if let Some(diy) = p.get("diy").filter(|x| x.is_object()) {
        use super::defs::key_part;
        let key = format!("{id}|diy|{}|{}|{}|p{}", key_part(diy.get("charId")),
            key_part(diy.get("skillIndex")), key_part(diy.get("uniEquipId")),
            p.get("potential").and_then(Value::as_i64).unwrap_or(6));
        return data.diy.get(&key)?.clone();
    }
    let module = p.get("moduleId").and_then(Value::as_str).unwrap_or("");
    let skill = p.get("skillIndex").and_then(Value::as_i64);
    if skill.is_some() || !module.is_empty() {
        let s = skill.map(|i| i.to_string()).unwrap_or_default();
        return data.chess.get(&format!("{id}|{s}|{module}")).cloned();
    }
    // handPieces in the economy snapshot normally only has id, uid and slot.
    data.get_chess(id, None, None)
}

fn own_squad(b: &Battle, pi: usize) -> Vec<Rc<OpDef>> {
    let p = &b.players[pi];
    let mut squad: Vec<_> = p.units.iter().filter_map(|&u| {
        (b.units[u].kind == Kind::Op).then(|| b.units[u].def.op_rc())
    }).collect();
    let info = &p.input["contentInfo"];
    for key in ["handPieces", "benchTalents"] {
        for rec in info.get(key).and_then(Value::as_array).into_iter().flatten() {
            let details = rec.get("uid").filter(|x| x.is_number()).and_then(|uid|
                p.input.get("bench")?.as_array()?.iter().find(|x| x.get("uid") == Some(uid)));
            if let Some(d) = piece(&b.data, details.unwrap_or(rec)) { squad.push(d); }
        }
    }
    squad
}

/// A single-field replay may only know a few pieces on other seats. Resolve
/// their loadouts independently of local UIDs. A legacy flat list describes
/// one ally. Never join different owners to meet a roster requirement.
fn include_teammates(g: &mut Grants, data: &SimData, info: &Value) {
    let Some(pieces) = info.get("teamPieces").and_then(Value::as_array) else { return };
    let mut squads = std::collections::BTreeMap::<&str, Vec<Rc<OpDef>>>::new();
    for rec in pieces {
        let owner = match rec.get("ownerPlayerId") {
            Some(Value::String(id)) if !id.is_empty() => id.as_str(),
            None => "",
            _ => continue,
        };
        if let Some(d) = piece(data, rec) { squads.entry(owner).or_default().push(d); }
    }
    for squad in squads.values() { g.include(squad); }
}

fn nation(d: &OpDef) -> &str {
    d.raw.get("nationId").and_then(Value::as_str)
        .or_else(|| d.v.get("nationId").and_then(Value::as_str)).unwrap_or("")
}
fn sira(b: &Battle, u: UId, pi: usize) -> bool {
    let x = &b.units[u];
    x.kind == Kind::Op && x.player == Some(pi) && nation(x.def.op()) == "siracusa"
}
fn buff(b: &mut Battle, u: UId, key: &str, stat: &str, v: f64) {
    if v <= 0.0 || b.units[u].find_buff(key).is_some() { return; }
    let mut bs = BuffSpec::new(key);
    bs.mods = Some(vec![(stat.into(), v)]);
    bs.persist = true;
    bs.allow_dead = true;
    bs.tags = vec!["talent".into()];
    b.add_buff(u, bs);
}
fn apply(b: &mut Battle, u: UId, g: Grants) {
    let d = b.units[u].def.op_rc();
    if nation(&d) == "rhodes" {
        buff(b, u, "talent:closur:rhodes", "atkPct", g.rhodes);
    }
    if d.profession == "CASTER" && g.caster > 0.0 {
        buff(b, u, "talent:amgoat:casters", "atkPct", g.caster);
    }
    if HUNTERS.contains(&d.char_id.as_deref().unwrap_or("")) {
        buff(b, u, "cuttle:abyss", "aspd", g.speed);
        buff(b, u, "talent:skadi_predator", "atkPct", g.hunter_atk);
        buff(b, u, "talent:skadi_hp", "hpPct", g.skadi_hp);
        buff(b, u, "ghost2:abyss", "hpPct", g.shark_hp);
        buff(b, u, "ghost2:sp", "spRecoveryFlat", g.shark_sp);
    }
    buff(b, u, "talent:shu:sui", "atkPct", g.seasons);
}

pub fn install(b: &mut Battle) {
    if !enabled(b) { return; }
    // Take one immutable pre-battle snapshot per player. Each provider is
    // resolved on its owner's roster, then grants merge by strongest effect.
    let squads: Vec<_> = (0..b.players.len()).map(|pi| own_squad(b, pi)).collect();
    let share = !b.mode_id.as_deref().is_some_and(|id| id.starts_with("mode_single_"));
    for pi in 0..b.players.len() {
        let mut g = Grants::default();
        b.players[pi].four_sui = g.include(&squads[pi]);
        if share {
            for (other, squad) in squads.iter().enumerate() {
                if other != pi { g.include(squad); }
            }
            include_teammates(&mut g, &b.data, &b.players[pi].input["contentInfo"]);
        }
        b.players[pi].dp_floor = g.floor;
        for u in b.players[pi].units.clone() {
            if b.units[u].kind == Kind::Op { apply(b, u, g); }
        }
        if g.rhine < 0.0 {
            b.on("battleStart", Rc::new(move |bt, _| {
                let mut units: Vec<_> = bt.players[pi].units.iter().copied().filter(|&u| {
                    let x = &bt.units[u];
                    x.kind == Kind::Op && RHINE.contains(&x.def.op().char_id.as_deref().unwrap_or(""))
                }).collect();
                units.sort_by_key(|&u| bt.units[u].deploy_seq);
                for (i, u) in units.into_iter().enumerate() {
                    let fee = &mut bt.units[u].base.cost;
                    *fee = (*fee + g.rhine + if i == 0 { g.first } else { 0.0 }).max(0.0);
                }
            }), 0.0, Owner::None, false);
        }
        b.on("deploy", Rc::new(move |bt, c: &mut Ctx| {
            let Some(u) = c.unit else {return};
            if bt.units[u].player != Some(pi) || bt.units[u].kind != Kind::Op { return; }
            if !c.initial { apply(bt, u, g); }
            if g.initial > 0.0 && sira(bt, u, pi) && bt.units[u].skill.is_some()
                && !(c.initial && bt.units[u].carry.get("sp").is_some_and(Value::is_number)) {
                bt.skill_gain_sp(u, g.initial, "talent", false, false);
            }
            if g.sp > 0.0 && g.period > 0.0 {
                let mut bs = BuffSpec::new("talent:shu:suiSp");
                bs.interval = g.period;
                bs.on_tick = Some(Rc::new(move |b2: &mut Battle, t: UId, _: &BuffRef, _| {
                    give_sp(b2, t, g.sp, "talent");
                }));
                bt.add_buff(u, bs);
            }
        }), 0.0, Owner::None, false);
        if g.triggered > 0.0 {
            b.on("skillStart", Rc::new(move |bt, c| {
                let Some(u) = c.unit else {return};
                if !sira(bt, u, pi) || bt.units[u].has_buff("whitw2:honor") { return; }
                let mut bs = BuffSpec::new("whitw2:honor");
                bs.mods = Some(vec![("aspd".into(), g.triggered)]);
                bt.add_buff(u, bs);
            }), 0.0, Owner::None, false);
        }
    }
}
