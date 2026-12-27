//! Additional selectable 规程 skills. Keep the operator's talent installation
//! in its own kit. Only the exact skill IDs below opt in to these overrides.
use super::{bat_mod, num};
use crate::sim::content::ProfileOv;
use crate::sim::defs::OpDef;
use crate::sim::professions::Heal;
use crate::sim::skills::{SkillSpec, Targeting};
use crate::sim::status::StatusOpts;
use crate::sim::unit::Flags;
use std::rc::Rc;

pub(super) fn alternate(d: &OpDef) -> Option<SkillSpec> {
    let rec = d.skill.as_ref()?;
    let n = |key: &str| num(rec.bb.get(key), 0.);
    let id = rec.id.as_str();
    let mut s = SkillSpec {
        kind: Some("duration".into()),
        ..Default::default()
    };
    let mut mods = vec![];
    match id {
        "skchr_yak_1" => {
            mods.push(("hpPct".into(), n("max_hp")));
            mods.push(("hpRegen".into(), n("hp_recovery_per_sec")));
        }
        "skchr_utage_1" => {
            s.attack = Some(ProfileOv {
                no_attack: Some(true),
                ..Default::default()
            });
            s.flags = Some(Flags::of(&["noBlock"]));
            s.on_start = Some(Rc::new(|bt, c| bt.release_blocked(c.unit)));
            mods.push(("defPct".into(), n("def")));
            mods.push((
                "hpRegenRatio".into(),
                n("hp_recovery_per_sec_by_max_hp_ratio"),
            ));
        }
        "skchr_astesi_1" | "skchr_udflow_1" | "skchr_robrta_1" => {
            mods.push(("atkPct".into(), n("atk")));
            mods.push(("defPct".into(), n("def")));
        }
        "skchr_pianst_1" => {
            mods.push(("atkPct".into(), n("atk")));
            mods.push(("resMul".into(), 1. + n("magic_resistance")));
        }
        "skchr_turdus_1" | "skchr_lisa_1" => {
            // 乌啾's chain length is handled separately by the operator's kit.
            if id == "skchr_turdus_1" {
                s.heal = Some(true);
            } else {
                mods.push(("atkPct".into(), n("atk")));
            }
            mods.push(("aspd".into(), n("attack_speed")));
        }
        "skchr_quercu_1" => {
            s.kind = Some("toggle".into());
            mods.push(("atkPct".into(), n("atk")));
            s.attack = Some(ProfileOv {
                dmg_type: Some("heal".into()),
                heal: Some(Some(Heal {
                    mode: "single".into(),
                    ..Default::default()
                })),
                heal_scale: Some(num(d.trait_bb.get("heal_scale"), 0.75)),
                projectile: Some("none".into()),
                ..Default::default()
            });
            s.heal = Some(true);
        }
        "skchr_glassb_1" | "skchr_jesca2_2" => {
            mods.push((
                "batPct".into(),
                bat_mod(rec.bb.get("base_attack_time"), &d.raw, &rec.description),
            ));
            if id == "skchr_jesca2_2" {
                mods.extend([
                    ("atkPct".into(), n("atk")),
                    ("dodgePhys".into(), n("prob")),
                    ("dodgeArts".into(), n("prob")),
                ]);
            }
        }
        "skchr_indigo_1" => {
            // PRTS 灯塔守卫者 gives a relative 80% interval reduction.
            mods.push(("batPct".into(), n("base_attack_time")));
            s.attack = Some(ProfileOv {
                atk_scale: Some(n("attack@atk_scale")),
                ..Default::default()
            });
        }
        "skchr_sidero_2" => {
            mods.extend([
                ("atkPct".into(), n("atk")),
                (
                    "hpRegenRatio".into(),
                    n("hp_recovery_per_sec_by_max_hp_ratio"),
                ),
            ]);
        }
        "skchr_helage_3" | "skchr_halo_2" | "skchr_lisa_2" | "skchr_bluep_2" => {
            if id == "skchr_lisa_2" {
                s.kind = Some("toggle".into());
            }
            mods.push(("atkPct".into(), n("atk")));
            // Both white and elite Blue Poison have two additional targets
            // at ranks 4 and 7. The extra shot against the primary is mastery-only.
            let count = if id == "skchr_bluep_2" {
                3.
            } else {
                n("attack@max_target")
            };
            s.targeting = Some(Targeting {
                max_targets: Some(count),
                range_extend: n("ability_range_forward_extend"),
                ..Default::default()
            });
        }
        "skchr_pallas_2" => {
            mods.push(("atkPct".into(), n("atk")));
            s.targeting = Some(Targeting {
                range_extend: n("ability_range_forward_extend"),
                ..Default::default()
            });
            let (p, duration) = (n("attack@buff_prob"), n("attack@stun"));
            s.on_hit = Some(Rc::new(move |b, c| {
                if let Some(t) = c.target {
                    if b.units[t].alive && b.rng.chance(p) {
                        b.apply_status(
                            t,
                            "stun",
                            StatusOpts {
                                source: Some(c.unit),
                                duration: Some(duration),
                                ..Default::default()
                            },
                        );
                    }
                }
            }));
        }
        "skchr_snhunt_1" | "skchr_liesel_1" | "skchr_dusk_1" | "skchr_alga_1"
        | "skchr_helage_1" => {
            s.kind = Some(
                if rec.max_charges > 1. {
                    "charges"
                } else {
                    "instant"
                }
                .into(),
            );
            let splash = matches!(id, "skchr_liesel_1" | "skchr_dusk_1");
            let double = matches!(id, "skchr_alga_1" | "skchr_helage_1");
            s.attack = Some(ProfileOv {
                atk_scale: Some(n("atk_scale")),
                hits: double.then_some(2.),
                splash_radius: splash.then_some(1.7),
                ..Default::default()
            });
        }
        _ => return None,
    }
    if let Some(grid) = rec.range_grid.clone().filter(|g| !g.is_empty()) {
        s.targeting.get_or_insert_with(Default::default).range_grid = Some(grid);
    }
    if !mods.is_empty() {
        s.mods = Some(mods);
    }
    Some(s)
}
