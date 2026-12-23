//! Ordered processing of the training effect schedule, shared by waves and summons.
use serde_json::Value;

pub(crate) fn excludes(buff: &Value, key: &str) -> bool {
    !key.is_empty()
        && buff
            .get("bbStr")
            .and_then(|s| s.get("enemy_exclude"))
            .and_then(Value::as_str)
            .is_some_and(|s| s.split('|').any(|k| k.trim() == key))
}

/// One listed buff on an enemy it does not exclude.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Buff {
    /// enemy_attribute_mul: max HP and ATK multipliers
    Mul(f64, f64),
    /// enemy_attribute_add: attack speed points
    Aspd(f64),
    /// env_gbuff_new enemy_move_speed_mul: a share of the move speed
    Speed(f64),
}

fn visit(effects: &Value, ids: &[String], key: &str, mut apply: impl FnMut(Buff)) {
    for id in ids {
        let rec = crate::teach::listed_effect(id)
            .or_else(|| effects.get(id.as_str()))
            .unwrap_or_else(|| panic!("SH_ENEMY_BUFFS: unknown effect {}", id));
        for buff in rec
            .get("buffs")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let k = buff.get("key").and_then(Value::as_str).unwrap_or("");
            let bb = |name: &str| {
                buff.get("bb")
                    .and_then(|bb| bb.get(name))
                    .and_then(Value::as_f64)
            };
            let only = |names: &[&str]| {
                buff.get("bb")
                    .and_then(Value::as_object)
                    .is_some_and(|m| m.keys().all(|n| names.contains(&n.as_str())))
            };
            let what = buff
                .get("bbStr")
                .and_then(|s| s.get("key"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let b = match (k, what) {
                ("enemy_attribute_mul", _) if only(&["max_hp", "atk"]) => {
                    Buff::Mul(bb("max_hp").unwrap_or(1.0), bb("atk").unwrap_or(1.0))
                }
                ("enemy_attribute_add", _) if only(&["attack_speed"]) => {
                    Buff::Aspd(bb("attack_speed").unwrap_or(0.0))
                }
                ("env_gbuff_new", "enemy_move_speed_mul") if only(&["move_speed"]) => {
                    Buff::Speed(bb("move_speed").unwrap_or(0.0))
                }
                _ => panic!("SH_ENEMY_BUFFS: {} has an unsupported buff {}", id, buff),
            };
            if !excludes(buff, key) {
                apply(b);
            }
        }
    }
}

pub(crate) fn product(effects: &Value, ids: &[String], key: &str) -> (f64, f64) {
    let mut mul = (1.0, 1.0);
    visit(effects, ids, key, |b| {
        if let Buff::Mul(h, a) = b {
            mul.0 *= h;
            mul.1 *= a;
        }
    });
    mul
}

/// (move speed multiplier, additive attack speed) of the listed effects.
pub(crate) fn motion(effects: &Value, ids: &[String], key: &str) -> (f64, f64) {
    let mut out = (1.0, 0.0);
    visit(effects, ids, key, |b| match b {
        Buff::Speed(s) => out.0 += s,
        Buff::Aspd(a) => out.1 += a,
        Buff::Mul(..) => {}
    });
    out
}

/// Quantize the result of each multiplication at the integer attribute boundary.
/// The input spec may independently override one stat (e.g. a boss pool or a split's HP).
/// Only replay a stat if its supplied factor is the product for this enemy and this round.
pub(super) fn write_back(
    effects: &Value,
    ids: &[String],
    key: &str,
    base: (f64, f64),
    supplied: (f64, f64),
) -> (f64, f64) {
    let mut mul = (1.0, 1.0);
    let mut stat = base;
    let rounded = |n: f64| (n as f32).round_ties_even() as f64;
    visit(effects, ids, key, |b| {
        let Buff::Mul(h, a) = b else { return };
        mul.0 *= h;
        mul.1 *= a;
        if h != 1.0 {
            stat.0 = rounded(stat.0 * h).max(1.0);
        }
        if a != 1.0 {
            stat.1 = rounded(stat.1 * a).max(0.0);
        }
    });
    if supplied.0 != mul.0 {
        stat.0 = base.0 * supplied.0;
    }
    if supplied.1 != mul.1 {
        stat.1 = base.1 * supplied.1;
    }
    stat
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn each_write_rounds_to_even_and_preserves_the_other_override() {
        let effects = json!({
            "x": {"buffs": [{"key":"enemy_attribute_mul","bb":{"max_hp":1.25,"atk":1.5}}]},
            "y": {"buffs": [{"key":"enemy_attribute_mul","bb":{"max_hp":2.0,"atk":1.5},
                             "bbStr":{"enemy_exclude":"other| child "}}]}
        });
        let list = ["x".to_owned(), "y".to_owned()];
        assert_eq!(product(&effects, &list, "child"), (1.25, 1.5));
        assert_eq!(
            write_back(&effects, &list, "child", (2.0, 3.0), (1.25, 1.5)),
            (2.0, 4.0)
        );
        assert_eq!(
            write_back(&effects, &list, "parent", (2.0, 3.0), (2.5, 2.25)),
            (4.0, 6.0)
        );
        assert_eq!(
            write_back(&effects, &list, "parent", (2.0, 3.0), (3.5, 2.25)),
            (7.0, 6.0)
        );
        assert_eq!(
            write_back(&effects, &list, "parent", (2.0, 3.0), (2.5, 0.5)),
            (4.0, 1.5)
        );
        assert_eq!(
            write_back(&effects, &[], "parent", (2.0, 3.0), (1.5, 0.5)),
            (3.0, 1.5)
        );
    }
}

#[cfg(test)]
mod motion_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn speed_and_attack_speed_add_up_and_keep_their_own_exclusions() {
        let effects = json!({
            "hp_only": {"buffs": [{"key":"enemy_attribute_mul","bb":{"max_hp":1.2}}]},
            "fast": {"buffs": [
                {"key":"enemy_attribute_mul","bb":{"max_hp":1.05},"bbStr":{"enemy_exclude":"token"}},
                {"key":"env_gbuff_new","bb":{"move_speed":0.15},"bbStr":{"key":"enemy_move_speed_mul","enemy_exclude":"event"}},
                {"key":"enemy_attribute_add","bb":{"attack_speed":5.0},"bbStr":{"enemy_exclude":"event"}}]}
        });
        let ids = ["hp_only".to_owned(), "fast".to_owned(), "fast".to_owned()];
        assert_eq!(motion(&effects, &ids[..1], ""), (1.0, 0.0));
        assert_eq!(motion(&effects, &ids[..2], ""), (1.15, 5.0));
        assert_eq!(motion(&effects, &ids, "token").1, 10.0);
        assert_eq!(motion(&effects, &ids, "event"), (1.0, 0.0));
        assert_eq!(product(&effects, &ids, "token"), (1.2, 1.0));
        assert!((product(&effects, &ids, "").0 - 1.2 * 1.05 * 1.05).abs() < 1e-12);
    }

    #[test]
    #[should_panic(expected = "unsupported buff")]
    fn an_unknown_buff_is_refused() {
        product(&json!({"x": {"buffs": [{"key":"enemy_attribute_mul","bb":{"def":1.1}}]}}), &["x".to_owned()], "");
    }
}
