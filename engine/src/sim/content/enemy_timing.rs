//! PC enemy timing rules. Only audit builds can replay the legacy behavior.
use super::ekits::{all_targets, allies_all, area_allies, area_allies_in_tiles, hurt};
use super::enemies::Ability;
use crate::sim::attack::DmgOpts;
use crate::sim::hooks::Owner;
use crate::sim::unit::{BuffSpec, Flags, UId};
use crate::sim::Battle;
use std::rc::Rc;
#[cfg(feature = "audit-switches")]
use std::sync::OnceLock;

#[cfg(not(feature = "audit-switches"))]
#[inline]
pub(super) const fn enabled(_: &str) -> bool { true }

#[cfg(feature = "audit-switches")]
pub(super) fn enabled(name: &str) -> bool {
    static PROFILE: OnceLock<String> = OnceLock::new();
    PROFILE
        .get_or_init(|| std::env::var("SH_ENEMY_TIMING").unwrap_or_default())
        .split(',')
        .map(str::trim)
        .any(|s| s == "all" || s == name)
}

const BEAST_END_DELAY: f64 = 0.75;
const BEAST_BLOCK_DELAY: f64 = 0.5;

// Thurder picks a tile by density in x-5. The projectile has a separate
// selector in x-6 with a one-target cap. Its radius is not a splash radius.
const THUNDER_DELAY: f64 = 0.15_f32 as f64;
const CROSS: [(i32, i32); 5] = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)];

fn thunder_target(positions: &[(UId, i32, i32)], r: i32, c: i32) -> Option<UId> {
    // For equal distances preserve the engine's candidate order.
    positions
        .iter()
        .filter(|&&(_, x, y)| {
            let (dr, dc) = ((x - r).abs(), (y - c).abs());
            (dr == 0 || dc == 0) && dr + dc <= 2
        })
        .min_by_key(|&&(_, x, y)| (x - r).abs() + (y - c).abs())
        .map(|v| v.0)
}

pub(super) fn thunder(b: &mut Battle, e: UId, scale: f64, ep: f64) {
    let mut centres = std::collections::BTreeMap::new();
    for u in allies_all(b) {
        let op = &b.units[u];
        if op.hidden {
            continue;
        }
        for (dr, dc) in CROSS {
            let tile = (op.tile_r + dr, op.tile_c + dc);
            if b.grid.tile(tile.0, tile.1).build != "NONE" {
                *centres.entry(tile).or_insert(0usize) += 1;
            }
        }
    }
    let Some(&max) = centres.values().max() else {
        return;
    };
    let tiles: Vec<_> = centres
        .into_iter()
        .filter_map(|(t, n)| (n == max).then_some(t))
        .collect();
    let Some(i) = b.rng.pick_idx(tiles.len()) else {
        return;
    };
    let (r, c) = tiles[i];
    b.after(
        THUNDER_DELAY,
        Rc::new(move |bt, _| {
            if !bt.units[e].alive {
                return;
            }
            let positions: Vec<_> = area_allies_in_tiles(bt, e, r, c, false, 2)
                .into_iter()
                .map(|u| (u, bt.units[u].tile_r, bt.units[u].tile_c))
                .collect();
            if let Some(u) = thunder_target(&positions, r, c) {
                let atk = bt.units[e].s().atk;
                hurt(bt, e, u, atk * scale, "arts");
                if ep > 0. && bt.units[u].alive {
                    super::ekits::elem(bt, e, u, "neural", atk * ep);
                }
            }
        }),
        Owner::Unit(e),
        false,
    );
}

// enemy_dyjsfg_t[kill_all] targets the units present when the effect is attached.
// Both sub-buffs wait before the first trigger. Do not extend a finished battle.
pub(super) fn beast_end(b: &mut Battle, e: UId, tail: &str, scale: f64) {
    let amount = b.units[e].s().atk * scale;
    let allies: Vec<_> = allies_all(b)
        .into_iter()
        .map(|u| (u, b.units[u].deploy_seq))
        .collect();
    let enemies: Vec<_> = b
        .enemies
        .iter()
        .copied()
        .filter(|&u| u != e && b.units[u].alive && b.units[u].def_id != tail)
        .collect();
    b.after(
        BEAST_END_DELAY,
        Rc::new(move |bt, _| {
            for &u in &enemies {
                if !bt.units[u].alive {
                    continue;
                }
                bt.units[u].counted = false;
                bt.units[u].in_total = false;
                bt.kill(u, None);
            }
            for &(u, generation) in &allies {
                let target = &bt.units[u];
                if !target.alive || !target.deployed || target.deploy_seq != generation {
                    continue;
                }
                bt.deal_damage(
                    None,
                    u,
                    DmgOpts {
                        amount,
                        typ: "phys".into(),
                        can_dodge: Some(false),
                        ignore_select: true,
                        tags: vec!["enemyAbility".into(), "beastEnd".into()],
                        ..Default::default()
                    },
                );
            }
        }),
        Owner::None,
        false,
    );
}

// CombatDamage's block checker triggers CombatAoe on a new block. Its cooldown
// limits repeated activations, it does not cast repeatedly on the same block.
pub(super) fn beast_block(radius: f64, scale: f64, cooldown: f64) -> Ability {
    Ability {
        blocked: super::ekits::ab_fn(move |_, b, e, a| {
            if b.time < a.getn("nextBlockAoe") {
                return false;
            }
            a.set("nextBlockAoe", (b.time + cooldown).into());
            b.after(
                BEAST_BLOCK_DELAY,
                Rc::new(move |bt, _| {
                    if !bt.units[e].alive {
                        return;
                    }
                    let (x, y) = (bt.units[e].x, bt.units[e].y);
                    let amount = bt.units[e].s().atk * scale;
                    for u in area_allies(bt, e, x, y, radius) {
                        hurt(bt, e, u, amount, "phys");
                    }
                }),
                Owner::Unit(e),
                false,
            );
            false
        }),
        ..Default::default()
    }
}

const BARRAGE_DELAY: f64 = 0.8_f32 as f64;
const BARRAGE_INTERVAL: f64 = 0.5333_f32 as f64;
const BARRAGE_LIFETIME: f64 = 5.85_f32 as f64;
const BARRAGE_ANIM: f64 = 6.033;

pub(super) const BOMB_CLIP: f64 = 3.033;
// CrossBomb waits for each Spine event, CrossAttack only for the first.
fn cross_times(bomb: bool, n: usize) -> impl Iterator<Item = f64> {
    let events = if bomb {
        [1.867, 2.033, 2.233]
    } else {
        [1.033, 1.133, 1.233]
    };
    events.into_iter().take(n)
}

pub(super) fn cross_shots(
    b: &mut Battle,
    e: UId,
    bomb: bool,
    n: usize,
    shoot: Rc<dyn Fn(&mut Battle)>,
) {
    if bomb {
        let mut cast = BuffSpec::new("ab:crossBombCast");
        cast.duration = Some(BOMB_CLIP);
        cast.flags = Some(Flags::of(&["noMove", "disarm"]));
        b.add_buff(e, cast);
    }
    let interrupted = Rc::new(std::cell::Cell::new(false));
    for delay in cross_times(bomb, n) {
        let shoot = shoot.clone();
        let cancelled = interrupted.clone();
        b.after(
            delay,
            Rc::new(move |bt, _| {
                let flags = bt.units[e].s().flags;
                // Stats folds freeze, sleep and levitate into stun.
                if flags.has("stun") || flags.has("silence") {
                    cancelled.set(true);
                }
                if !cancelled.get() {
                    shoot(bt);
                }
            }),
            Owner::Unit(e),
            false,
        );
    }
}

// OnTriggerEnter2D fires on entry. Continuous contact is not a series of hits.
pub(super) fn entries(
    b: &Battle,
    previous: &mut Vec<(UId, u64)>,
    targets: Vec<UId>,
    repeat: bool,
) -> Vec<UId> {
    let now: Vec<_> = targets
        .iter()
        .map(|&u| (u, if repeat { b.units[u].deploy_seq } else { 0 }))
        .collect();
    entered(previous, now, repeat)
}

fn entered(previous: &mut Vec<(UId, u64)>, now: Vec<(UId, u64)>, repeat: bool) -> Vec<UId> {
    let mut fresh = vec![];
    for &id in &now {
        if !previous.contains(&id) {
            fresh.push(id.0);
            previous.push(id);
        }
    }
    if repeat {
        *previous = now;
    }
    fresh
}

pub(super) fn spring_combo(b: &mut Battle, e: UId, u: UId, scale: f64, hits: usize) {
    let deployment = b.units[u].deploy_seq;
    let pulse = move |bt: &mut Battle| {
        if !bt.units[e].alive
            || !bt.units[u].alive
            || !bt.units[u].deployed
            || bt.units[u].deploy_seq != deployment
            || bt.units[e].has_buff("boss:dash")
        {
            return;
        }
        let amount = bt.units[e].s().atk * scale;
        hurt(bt, e, u, amount, "phys");
    };
    for i in 0..hits {
        if i == 0 {
            pulse(b)
        } else {
            b.after(
                i as f64 * 0.1_f32 as f64,
                Rc::new(move |bt, _| pulse(bt)),
                Owner::Unit(e),
                false,
            );
        }
    }
}

fn barrage_times(n: usize) -> impl Iterator<Item = f64> {
    (1..=n)
        .map(|i| BARRAGE_DELAY + i as f64 * BARRAGE_INTERVAL)
        .take_while(|&due| due <= BARRAGE_LIFETIME)
}

fn highest_hp(b: &Battle, mut targets: Vec<UId>) -> Option<UId> {
    targets.sort_by(|&x, &y| crate::sim::queries::js_chain(&[b.units[y].hp - b.units[x].hp]));
    targets.first().copied()
}

// The Appear projectile is separate from the empty projectile on Skill_1.
// Keep the impact tile fixed and run its HP_DES selector anew on each pulse.
pub(super) fn barrage(b: &mut Battle, e: UId, times: usize) {
    if times == 0 {
        return;
    }
    let candidates = all_targets(b, e);
    let Some(lock) = highest_hp(b, candidates) else {
        return;
    };
    let (r, c) = (b.units[lock].tile_r, b.units[lock].tile_c);
    let mut casting = BuffSpec::new("ab:vtskAppear");
    casting.duration = Some(BARRAGE_ANIM);
    casting.flags = Some(Flags::of(&["disarm", "noMove"]));
    b.add_buff(e, casting);
    let atk = b.units[e].s().atk;
    for due in barrage_times(times) {
        b.after(
            due,
            Rc::new(move |bt, _| {
                let candidates = area_allies_in_tiles(bt, e, r, c, false, 1);
                if let Some(u) = highest_hp(bt, candidates) {
                    hurt(bt, e, u, atk, "phys");
                }
            }),
            Owner::None,
            false,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::defs::SimData;
    use serde_json::json;

    fn probe() -> (Battle, UId, Vec<UId>) {
        thread_local! {
            static DATA: Rc<SimData> = Rc::new(SimData::load(concat!(
                env!("CARGO_MANIFEST_DIR"),"/../data/simdata_v3_1_1_diy_p1.json")));
        }
        let units = (0..3)
            .map(|i| {
                json!({"uid":i+1, "row":9, "col":3+i,
            "chessId":"chess_char_1_01_a", "skillIndex":1, "potential":1})
            })
            .collect::<Vec<_>>();
        let route = json!({"motion":"WALK","start":[9,5],"end":[9,2],"checkpoints":[]});
        let spec = json!({"kind":"normal","flags":{"queuedLead":0},"stageId":"act3autochess_m02","round":1,"timeLimit":90,
            "waveTemplate":{"routes":[route]}, "routes":[route],
            "players":[{"playerId":"test","coords":"field","units":units,"bonds":{}}],
            "spawns":[{"enemyKey":"enemy_1165_duhond","time":0,"count":1,"routeIndex":0}]});
        let mut b = Battle::new(DATA.with(Rc::clone), &spec, 1, "test");
        b.start();
        b.process_spawns();
        let e = b.enemies[0];
        let us = b.players[0].units.clone();
        assert_eq!(us.len(), 3);
        b.units[e].base.atk = 2000.;
        b.units[e].mark_dirty();
        for &u in &us {
            b.units[u].base.max_hp = 1e6;
            b.units[u].mark_dirty();
            // Flush proportional HP recalculation before arranging selector ties.
            b.units[u].s();
            b.units[u].hp = 1e6;
        }
        assert_eq!(b.error_count, 0);
        (b, e, us)
    }

    #[test]
    fn delayed_blast_skips_redeployment_and_keeps_its_original_attack() {
        let (mut b, e, us) = probe();
        beast_end(&mut b, e, "", 1.);
        b.units[e].base.atk = 0.;
        b.units[e].mark_dirty();
        b.units[us[0]].deploy_seq += 1;
        b.time = 0.749;
        b.run_scheduled();
        assert!(us.iter().all(|&u| b.units[u].hp == 1e6));
        b.time = 0.75;
        b.run_scheduled();
        assert_eq!(b.units[us[0]].hp, 1e6);
        assert!(b.units[us[1]].hp < 999500.);
    }

    #[test]
    fn barrage_reselects_one_target_per_period() {
        let (mut b, e, us) = probe();
        b.units[us[0]].hp -= 1.;
        b.units[us[2]].hp -= 2.;
        barrage(&mut b, e, 8);
        b.time = 1.32;
        b.run_scheduled();
        assert_eq!(b.units[us[1]].hp, 1e6);
        for i in 1..=8 {
            let before = us.iter().map(|&u| b.units[u].hp).collect::<Vec<_>>();
            b.time = 0.801 + 0.5333 * i as f64;
            b.run_scheduled();
            let changed = us
                .iter()
                .enumerate()
                .filter_map(|(i, &u)| (b.units[u].hp < before[i]).then_some(i))
                .collect::<Vec<_>>();
            assert_eq!(changed.len(), 1);
            if i == 1 {
                assert_eq!(changed, [1]);
            }
            if i == 2 {
                assert_eq!(changed, [0]);
            }
        }
    }

    #[test]
    fn thunder_does_not_splash_or_hit_diagonals() {
        assert_eq!(thunder_target(&[(1, 2, 2), (2, 1, 4)], 1, 1), None);
        assert_eq!(thunder_target(&[(1, 3, 1), (2, 2, 1)], 1, 1), Some(2));
        let (mut b, e, us) = probe();
        thunder(&mut b, e, 1., 0.);
        b.time = 0.14;
        b.run_scheduled();
        assert!(us.iter().all(|&u| b.units[u].hp == 1e6));
        b.time = 0.16;
        b.run_scheduled();
        assert_eq!(us.iter().filter(|&&u| b.units[u].hp < 1e6).count(), 1);
    }

    #[test]
    fn continuous_overlap_does_not_retrigger_but_entry_can() {
        for repeat in [true, false] {
            let mut prev = vec![];
            assert_eq!(entered(&mut prev, vec![(1, 0)], repeat), [1]);
            assert!(entered(&mut prev, vec![(1, 0)], repeat).is_empty());
            assert!(entered(&mut prev, vec![], repeat).is_empty());
            assert_eq!(
                entered(&mut prev, vec![(1, 0)], repeat).len(),
                repeat as usize
            );
        }
        assert_eq!(entered(&mut vec![(2, 1)], vec![(2, 2)], true), [2]);
    }

    #[test]
    fn cross_shots_obey_event_mode_and_count() {
        assert_eq!(cross_times(true, 2).collect::<Vec<_>>(), [1.867, 2.033]);
        assert_eq!(
            cross_times(false, 3).collect::<Vec<_>>(),
            [1.033, 1.133, 1.233]
        );
    }
}
