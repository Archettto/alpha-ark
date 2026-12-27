//! Sparse public animation timing observations in frames at 30 Hz.
//! These are alternative clips, not overrides for normal attack data.
//! Choosing a clip based on block state is an opt-in hypothesis.
use std::{collections::BTreeMap, sync::OnceLock};

#[derive(Clone, Copy, Default, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(super) struct Clips {
    pub combat: Option<[u16; 2]>,
    pub repeat: Option<[u16; 2]>,
    pub combat_repeat: Option<[u16; 2]>,
    pub end: u16,
    pub attack_end: u16,
}

pub(super) fn get(key: &str) -> Clips {
    static DATA: OnceLock<BTreeMap<String, Clips>> = OnceLock::new();
    let clips = DATA.get_or_init(|| serde_json::from_str(include_str!("contact_clips.json"))
        .expect("invalid attack clip table"));
    clips.get(key).copied().unwrap_or_default()
}

impl Clips {
    pub fn select(self, combat: bool, repeated: bool) -> Option<[u16; 2]> {
        if combat && self.combat.is_some() {
            if repeated { return self.combat_repeat.or(self.combat); }
            self.combat
        } else if repeated {
            self.repeat
        } else { None }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn separate_intro_and_repeat() {
        let c = Clips { combat: Some([44, 19]), repeat: Some([34, 12]), ..Default::default() };
        assert_eq!(c.select(true, true), c.combat);
        assert_eq!(c.select(false, true), c.repeat);
        assert_eq!(c.select(false, false), None);
        assert_eq!(get("unknown").select(true, true), None);
        let d: BTreeMap<String, Clips> = serde_json::from_str(include_str!("contact_clips.json")).unwrap();
        for v in d.values() {
            for [length, hit] in [v.combat, v.repeat, v.combat_repeat].into_iter().flatten() {
                assert!(hit > 0 && hit <= length);
            }
        }
    }
}
