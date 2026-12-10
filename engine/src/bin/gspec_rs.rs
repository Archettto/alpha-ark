//! The generic spec (content/generic.rs) of every def with a skill in simdata.json, one line each, in the format of
//! scratch-side `gspec_js.mjs` (the JS genericSkillSpec / statTalentMods): `gspec_rs <simdata.json>`; diff the two.
use stronghold_rs::sim::content::generic::{describe, generic_skill_spec, stat_talent_mods};
use stronghold_rs::sim::defs::OpDef;

fn main() {
    let path = std::env::args().nth(1).expect("simdata.json");
    let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let n = |x: f64| -> String { let r: f64 = format!("{:.11e}", x).parse().unwrap_or(x); stronghold_rs::jsmath::num_to_string(r) };
    for sec in ["chess", "tokens", "standIns", "diy"] {
        let m = match j.get(sec).and_then(|x| x.as_object()) { Some(m) => m, None => continue };
        for (k, v) in m {
            if !v.is_object() { continue; }
            let d = OpDef::from(v);
            let sk = match d.skill.as_ref() { Some(s) => s, None => continue };
            let (spec, c) = generic_skill_spec(sk, &sk.bb, Some(&d));
            let tal: Vec<String> = d.talents.iter().map(|t| match stat_talent_mods(&t.description, &t.bb) {
                Some(m) => { let mut v: Vec<String> = m.iter().map(|(k, x)| format!("{}={}", k, n(*x))).collect(); v.sort(); v.join(",") }
                None => "-".into(),
            }).collect();
            println!("{} {} {} T:{}", sec, k, describe(&spec, c.as_deref()), tal.join(";"));
        }
    }
}
