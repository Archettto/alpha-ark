//! Data-backed regression tests for 规程. Set SP_REPO or SH_DATA_DIR for the game data.
use super::*;
use crate::{
    curriculum,
    data::Data,
    econ::cands::{Act, EnumExtra},
    ev::{Ev, Hook},
};
use serde_json::json;
use std::sync::OnceLock;

fn data() -> Option<&'static Data> {
    static DATA: OnceLock<Data> = OnceLock::new();
    // The counts below are V3_1_1's. Same default as the other tests.
    if std::env::var_os("ECON_VERSION").is_none() {
        std::env::set_var("ECON_VERSION", "act3autochess@V3_1_1");
    }
    let dir = crate::data::version_dir();
    if !std::path::Path::new(&dir).exists() {
        assert!(
            std::env::var_os("SH_STRATEGY_V3").is_none(),
            "missing game data at {dir}"
        );
        return None;
    }
    Some(DATA.get_or_init(|| Data::load(&dir, "mode_single_20")))
}
fn prep(d: &'static Data, band: &str, r: i64) -> Game<'static> {
    let mut g = Game::new(d, 649);
    curriculum::install(&mut g, vec![]);
    g.round = r;
    g.alive = true;
    g.phase = Phase::Prep;
    g.ready = false;
    g.band_id = Some(band.to_owned());
    g.lp = d.start_lp(band) as f64;
    g.funds = 40.;
    g.begin_command_prep();
    g
}
fn effect<'d>(g: &Game<'d>) -> &'d str {
    g.command_skill().unwrap()["effectId"].as_str().unwrap()
}
fn field_some(g: &mut Game) {
    let ids: Vec<_> = g.pool.order.clone();
    for event in ["SERVER_GAIN", "SERVER_PREP_FIN"] {
        let id = *ids
            .iter()
            .find(|&&id| {
                g.d.ch(id)
                    .garrisons
                    .iter()
                    .any(|gid| g.d.garrison(gid).unwrap().raw["eventType"] == event)
            })
            .unwrap();
        let uid = g.acquire_chess(id, "test", false, true).unwrap();
        assert!(g.apply_cand(&Act::Field(uid)));
    }
}
#[test]
fn all_single_core_pools() {
    let Some(d) = data() else { return };
    let cores: Vec<_> = d.bond_ids.iter().copied().filter(|&b| d.bond(b).is_core).collect();
    assert_eq!(cores.len(), 10);
    for &keep in &cores {
        let list = curriculum::resolve(d, Some(&d.bond(keep).name), None).unwrap().unwrap();
        assert_eq!(list.len(), 9);
        assert!(list.iter().all(|&b| b != keep && d.bond(b).is_core));
        assert_eq!(
            list,
            curriculum::resolve(d, Some(&d.bond(keep).id), None).unwrap().unwrap()
        );
        let mut g = Game::new(d, 991);
        curriculum::install(&mut g, list);
        assert!(g.bond_choice.is_none());
        for &id in &d.visible_chess {
            let member = &d.ch(id).bonds;
            // 烛煌 is eligible in either 炎 or 维多利亚. A small bond by itself
            // cannot keep a card with all of its cores removed in the pool.
            let allowed = member.contains(&keep) || !member.iter().any(|&b| d.bond(b).is_core);
            assert_eq!(g.pool.has(id), allowed, "{} {}", d.bond(keep).name, d.ch(id).name);
        }
        g.recompute();
        for b in g.disabled_bonds.clone() {
            assert!(g.bonds[b as usize].is_none());
            assert_eq!(g.add_layers(b, 10., false, "test"), 0.);
        }
        assert_eq!(g.pool.order.len(), 59);
        eprintln!("CORE_CHECK {} {}", d.bond(keep).id, g.pool.order.len());
    }
    assert_eq!(
        curriculum::resolve(d, None, Some("莱塔尼亚,sargonShip，精准"))
            .unwrap()
            .unwrap()
            .len(),
        3
    );
    for s in ["bogus", "炎,yanShip", "雷", "炎,,精准"] {
        assert!(curriculum::resolve(d, None, Some(s)).is_err());
    }
    assert!(curriculum::resolve(d, Some("灵巧"), None).is_err());
    assert!(curriculum::resolve(d, Some("炎"), Some("none")).is_err());
}

#[test]
fn every_active_level_and_target() {
    let Some(d) = data() else { return };
    let tabs = crate::econ::tabs::Tabs::load(d);
    let gains = crate::econ::gains::Gains::load(d);
    let mut seen = std::collections::BTreeSet::new();
    let mut actions = 0;
    for band in d.band_ids() {
        for row in d.rec("bands", &band).unwrap()["skills"].as_array().unwrap() {
            if row["type"] != "ACTIVE" {
                continue;
            }
            let eff = st(row, "effectId").unwrap();
            let mut g = prep(d, &band, 2);
            g.shop.level = 6;
            g.roll_shop(false);
            field_some(&mut g);
            // Provide a permanent item for 布丁 and an active member bond for 但书.
            let eq = d
                .shop_items_by_tier
                .iter()
                .flatten()
                .find(|&&id| !d.it(id).raw["desc"].as_str().unwrap_or_default().contains("装备时销毁"))
                .unwrap();
            g.set_shop_slot(0, Some((Kind::Item, *eq, None, None)));
            if band == "band_jenga" {
                let b = d.ch(g.board.v[0].1.id).bonds[0];
                g.bonds[b as usize] = Some(BondState {
                    active: true,
                    tier: 1,
                    count: 3.,
                    ..Default::default()
                });
            }
            // Freeze this level to check intermediate rows as well, independently of upgrade tests.
            g.command = Some(Command {
                band_id: band.clone(),
                current_effect_id: Some(eff.into()),
                swapped: false,
                records: vec![CommandRecord {
                    effect_id: eff.into(),
                    current_cost: row["cost"].as_f64().unwrap_or_default(),
                    round: g.round,
                    used: 0,
                    total_used: 0,
                    ready_round: 0,
                }],
            });
            let before = g.rng_meta.clone().next();
            let targets = g.command_targets();
            assert!(
                !targets.is_empty(),
                "{band} {eff} {:?} {:?} {:?}",
                actions::plan(row),
                g.command_reason(row),
                g.stage_id
            );
            assert_eq!(targets, g.command_targets());
            assert!(g.use_command_at("stale", targets[0]).is_err());
            assert!(g.use_command_at(eff, Target::Slot(999)).is_err());
            assert_eq!(g.rng_meta.clone().next(), before);
            assert_eq!(g.funds, 40.);
            if crate::econ::cands::cmd_cand() || curriculum::enabled() {
                let ctx = g.cctx(&tabs);
                let choices = g.enumerate_econ(
                    &tabs,
                    &gains,
                    &ctx,
                    &EnumExtra {
                        froze: false,
                        fielded: &[],
                        benched: &[],
                        linked: &[],
                    },
                );
                for c in &choices {
                    match &c.act {
                        Act::Command => {
                            assert_eq!(eff, "aceffect_band_80");
                            assert_eq!(c.y, 0);
                            assert_eq!(c.dy[..4], [0.; 4]);
                        }
                        Act::CommandAt(..) => assert!(c.dy[0] > 0., "{band}/{eff}"),
                        _ => {}
                    }
                }
                let offered: Vec<_> = choices
                    .into_iter()
                    .filter_map(|c| match c.act {
                        Act::Command if eff == FUND => Some(Target::None),
                        Act::CommandAt(e, t) if e == eff => Some(t),
                        _ => None,
                    })
                    .collect();
                assert_eq!(targets, offered, "{band}/{eff}");
            }
            for t in targets {
                let mut probe = g.clone();
                assert!(probe.apply_cand(&Act::command(eff, t)), "{band}/{eff} {t:?}");
                assert_eq!(probe.command_record(eff).unwrap().total_used, 1);
                if row["availType"] == "ALL_LIMIT" || row["availType"] == "COOLDOWN" {
                    assert!(!probe.apply_cand(&Act::command(eff, t)));
                }
                actions += 1;
            }
            seen.insert(eff);
        }
    }
    eprintln!("COMMAND_CHECK levels={} targets={actions}", seen.len());
    assert_eq!(seen.len(), 35);
}

#[test]
fn draft_pool_and_cooldowns() {
    let Some(d) = data() else { return };
    let mut g = prep(d, "band_fund", 1);
    let original = effect(&g);
    g.use_command(original).unwrap();
    let ready = g.command_record(original).unwrap().ready_round;
    let pool = g.command_pool(false);
    assert!(!pool.iter().any(|e| e == original));
    assert!(!pool.iter().any(|e| e == "aceffect_band_89"));
    assert!(g.command_pool(true).iter().any(|e| e == "aceffect_band_89"));
    for e in &pool {
        let mut other = g.clone();
        assert!(matches!(
            st(g.skill_row(e).unwrap(), "type"),
            Some("ACTIVE" | "PASSIVE")
        ));
        other.command_drafts.push(json!({"id":"d","cards":[e]}));
        assert!(other.command_targets().is_empty());
        other.pick_command_draft("d", 0).unwrap();
        assert_eq!(effect(&other), e);
        assert_eq!(other.lp, g.lp);
        assert_eq!(other.band_id, g.band_id);
        other.command_drafts.push(json!({"id":"r","cards":[original]}));
        other.pick_command_draft("r", 0).unwrap();
        assert_eq!(other.command_record(original).unwrap().ready_round, ready);
        assert!(other.command_targets().is_empty());
    }
    let mut followers = prep(d, "band_random", 1);
    for r in 1..=13 {
        followers.round = r;
        followers.begin_command_prep();
        followers.dispatch(Hook::PrepStart, &mut Ev::default());
        let draft = followers.command_drafts[0].clone();
        assert_eq!(draft["cards"].as_array().unwrap().len(), 2);
        followers.pick_command_draft(draft["id"].as_str().unwrap(), 0).unwrap();
        assert_eq!(followers.band_id.as_deref(), Some("band_random"));
    }
    let mut rich = prep(d, "band_rich", 5);
    rich.stats.gold = 60.;
    rich.sync_command();
    rich.roll_shop(false);
    assert_eq!(effect(&rich), "aceffect_band_54");
    rich.use_command(effect(&rich)).unwrap();
    assert!(rich.command_targets().is_empty());
    rich.stats.gold = 120.;
    rich.sync_command();
    assert_eq!(effect(&rich), "aceffect_band_55");
    rich.use_command(effect(&rich)).unwrap();
    assert_eq!(rich.command_record("aceffect_band_54").unwrap().total_used, 1);
}

#[test]
fn income_prices_and_refreshes() {
    let Some(d) = data() else { return };
    let mut g = prep(d, "band_lmlee", 1);
    for (i, v) in [0., 0., 15.].into_iter().enumerate() {
        g.round = i as i64 + 1;
        g.funds = 0.;
        g.ps_start_round(g.round);
        assert_eq!(g.funds, v);
        g.dispatch(Hook::PrepStart, &mut Ev::default());
    }
    let mut tiers: Vec<_> = g
        .hand
        .iter()
        .flatten()
        .filter(|p| p.kind == Kind::Chess)
        .map(|p| d.chess_tier(p.id))
        .collect();
    tiers.sort();
    assert_eq!(tiers, vec![2, 4]);
    let mut g = prep(d, "band_price", 4);
    g.roll_shop(false);
    let i = g.shop.layout.unwrap().0;
    let before = g.price_of(&g.shop.slots[i].clone().unwrap());
    g.use_command(effect(&g)).unwrap();
    for _ in 0..3 {
        assert_eq!(g.price_of(&g.shop.slots[i].clone().unwrap()), (before - 1.).max(0.));
    }
    g.buy(i).unwrap();
    assert!(g.counters["command:discounts"].as_array().unwrap().is_empty());
    let mut g = prep(d, "band_pepe", 2);
    g.roll_shop(false);
    g.level_up().unwrap();
    assert_eq!(g.counter("command:pepe"), 1.);
    g.roll_shop(false);
    assert_eq!(g.counter("command:pepe"), 1.);
    g.refresh().unwrap();
    assert_eq!(g.counter("command:pepe"), 0.);
    for i in g.command_slots() {
        let c = g.shop.slots[i].as_ref().unwrap().id;
        assert!(d.ch(c).bonds.contains(&d.bid("sargonShip").unwrap()));
    }
}

#[test]
fn disabled_pool_and_ineligible_targets_are_not_charged() {
    let Some(d) = data() else { return };
    let mut g = prep(d, "band_egir", 5);
    g.shop.level = 5;
    g.sync_command();
    curriculum::install(&mut g, vec![d.bid("egirShip").unwrap()]);
    assert!(g.command_targets().is_empty());
    let mut g = prep(d, "band_pudd", 8);
    g.roll_shop(false);
    g.set_shop_slot(0, Some((Kind::Item, d.iid("chess_item_5_06_e_a").unwrap(), None, None)));
    assert!(!g.command_targets().contains(&Target::Slot(0)));
    let mut g = prep(d, "band_dance", 12);
    let t = g.command_targets()[0];
    g.use_command_at(effect(&g), t).unwrap();
    assert!(!g.command_targets().contains(&t));
    let mut g = prep(d, "band_closeout", 6);
    g.funds = 0.;
    g.roll_shop(false);
    assert!(g.command_targets().is_empty());
    g.dispatch(Hook::PrepEnd, &mut Ev::default());
    assert_eq!(g.command_record(effect(&g)).unwrap().current_cost, 8.);
    g.funds = 20.;
    g.use_command(effect(&g)).unwrap();
    assert_eq!(g.funds, 12.);
    assert!(g.command_slots().is_empty());
    assert_eq!(g.command_record(effect(&g)).unwrap().current_cost, 9.);
}

#[test]
fn command_conversion_in_solo_and_coop() {
    let Some(d) = data() else { return };
    assert_eq!(d.band_ids().len(), 60);
    let mut all = std::collections::BTreeSet::new();
    let mut changed = 0;
    for band in d.band_ids() {
        for r in [1, 4, 7, 8, 12] {
            let mut g = prep(d, &band, r);
            if r > 1 {
                g.shop.level = if r == 4 { 3 } else { 5 };
                g.stats.gold = if r == 4 { 60. } else { 130. };
                g.sync_command();
            }
            let current = effect(&g);
            let pool = g.command_pool(false);
            assert_eq!(pool.iter().collect::<std::collections::BTreeSet<_>>().len(), pool.len());
            for e in &pool {
                assert_ne!(current, e);
                let row = g.skill_row(e).unwrap();
                assert!(matches!(st(row, "type"), Some("ACTIVE" | "PASSIVE")));
                assert!(buffs(row).iter().all(|b| !matches!(
                    st(b, "key"),
                    Some(
                        "auto_chess_effect_replace"
                            | "gain_band_skill_from_pool_in_prep"
                            | "skill_drop_hp_to_low_gain_coin"
                    )
                )));
                if all.insert(e.clone()) {
                    let mut h = g.clone();
                    h.command_drafts.push(json!({"id":"all","cards":[e]}));
                    h.pick_command_draft("all", 0).unwrap();
                    assert_eq!(effect(&h), e);
                    assert_eq!(h.band_id, g.band_id);
                    assert_eq!(h.lp, g.lp);
                }
            }
            assert!(g.open_skill_change_draft("skill_change_1"));
            let draft = g.command_drafts.first().unwrap();
            assert_eq!(draft["cards"].as_array().unwrap().len(), 3);
            for i in 0..3 {
                let mut h = g.clone();
                h.pick_command_draft(draft["id"].as_str().unwrap(), i).unwrap();
                assert_eq!(effect(&h), draft["cards"][i].as_str().unwrap());
                assert_eq!(h.lp, g.lp);
                assert_eq!(h.band_id, g.band_id);
                changed += 1;
            }
        }
    }
    eprintln!("DICE_CHECK offers={changed} effects={}", all.len());
    assert_eq!(all.len(), 59);
    let multi = Data::load(&crate::data::version_dir(), "mode_multi_abyss");
    let mut g = Game::new(&multi, 61);
    g.phase = Phase::Prep;
    g.round = 5;
    g.lp = 27.;
    g.band_id = Some("band_protect".to_owned());
    g.begin_command_prep();
    assert!(g.command_targets().is_empty());
    g.counters.insert("command:ally".into(), json!({"seat":2,"lp":11.}));
    let funds = g.funds;
    g.use_command(effect(&g)).unwrap();
    assert_eq!(g.lp, 11.);
    assert_eq!(g.funds, funds + 10.);
    assert_eq!(g.command_marks[0]["heal"], 16.);
}

#[test]
fn duck_groups_retain_action_and_ignore_bounties() {
    let Some(d) = data() else { return };
    let mut g = prep(d, "band_ducklord", 6);
    let mut wave = crate::teach::normal_wave(d, &g.setup, g.round);
    let mut s = wave
        .spawns
        .iter()
        .find(|s| {
            s["tag"].is_null()
                && crate::waves::enemy(d, s["enemyKey"].as_str().unwrap())
                    .is_some_and(|e| e["stats"]["motion"] != "FLY")
        })
        .unwrap()
        .clone();
    s["routeIndex"] = 0.into();
    s["count"] = 3.into();
    s["actionIndex"] = 99.into();
    wave.routes = json!([{"start":[9,7],"end":[11,6]}]);
    let mut reward = s.clone();
    reward["tag"] = "bounty".into();
    wave.spawns = vec![s.clone(), reward.clone()];
    let mut observed = false;
    for seed in 1..16 {
        g.seed = seed;
        let mut test = wave.spawns.clone();
        crate::teach::duck::apply(&g, &wave, &mut test, "ai_0", None);
        assert_eq!(test[1], reward);
        if test[0]["tag"] == "duck" {
            observed = true;
            for k in ["time", "count", "interval", "routeIndex", "actionIndex"] {
                assert_eq!(test[0][k], s[k]);
            }
            assert_eq!(test[0]["bounty"]["coins"], 1);
        }
    }
    assert!(observed);
}

#[test]
fn seven_alternate_bonds_can_run_at_six() {
    let Some(d) = data() else { return };
    let Ok(path) = std::env::var("SH_SIMDATA") else { return };
    let sim = crate::teach::SimCtx::load(&path);
    let mut exercised = 0;
    for band in d.band_ids() {
        let record = d.rec("bands", &band).unwrap();
        if !buffs(record).iter().any(|b| b["key"] == "auto_chess_effect_replace") {
            continue;
        }
        let mut g = prep(d, &band, 8);
        g.shop.level = 6;
        g.sync_command();
        let core = record["bondIds"][0].as_str().unwrap();
        let bid = d.bid(core).unwrap();
        let mut uid = None;
        for id in g.pool.order.clone() {
            if !d.ch(id).bonds.contains(&bid) {
                continue;
            }
            let u = g.acquire_chess(id, "test", true, true).unwrap();
            if g.apply_cand(&Act::Field(u)) {
                uid = Some(u);
                break;
            }
        }
        assert!(uid.is_some(), "{band}");
        let plan: crate::teach::Plan = g
            .board
            .v
            .iter()
            .filter(|(_, p)| p.kind == Kind::Chess)
            .map(|(k, p)| (p.uid, *k, p.dir.unwrap_or(Dir::Right)))
            .collect();
        let wave = crate::teach::normal_wave(d, &g.setup, g.round);
        let mut spec = crate::teach::normal_opts(&mut g, &sim.seat, &wave, &plan, 7);
        let player = &mut spec["players"][0];
        let base = d.bond(bid).raw["effectId"].as_str().unwrap();
        assert!(player["bondEffectOverrides"][base].is_string(), "{band}");
        // Exercise the six-member dispatch independently of the random shop draw.
        player["bonds"][core] = json!({"count":6,"tier":2,"active":true,"layers":25});
        let mut b = crate::sim::Battle::new(sim.data.clone(), &spec, 7, "r:ai_0");
        b.start();
        for _ in 0..600 {
            if b.finished {
                break;
            }
            b.step();
        }
        assert_eq!(b.error_count, 0, "{}: {:?}", band, b.errors);
        if core == "yanShip" {
            assert!(b.units.iter().any(|u| u.def_id == "enemy_9012_acloon"), "炎佑");
        }
        if core == "kjeragShip" {
            assert!(b.units.iter().any(|u| u.def_id == "enemy_9024_acsgnt"), "不眠雪山");
        }
        exercised += 1;
    }
    assert_eq!(exercised, 7);
}

#[test]
fn stock_refresh_and_swap_exceptions() {
    let Some(d) = data() else { return };
    for name in ["band_pith", "band_mech"] {
        let mut g = prep(d, "band_high", 4);
        let id = d
            .cid(
                d.rec("bands", name).unwrap()["buffs"][0]["bbStr"]["chess"]
                    .as_str()
                    .unwrap(),
            )
            .unwrap();
        let uid = g.acquire_chess(id, "test", false, true).unwrap();
        assert!(g.apply_cand(&Act::Field(uid)));
        g.roll_shop(false);
        g.use_command(effect(&g)).unwrap();
        assert!(
            g.command_slots()
                .iter()
                .any(|&i| g.shop.slots[i].as_ref().unwrap().id == id),
            "{name}"
        );
    }
    let mut g = prep(d, "band_substitute", 5);
    g.roll_shop(false);
    let id = g.pool.order[0];
    let uid = g.acquire_chess(id, "test", false, true).unwrap();
    assert_eq!(g.sell_price_of(g.piece(uid).unwrap()), 0.);
    g.piece_mut(uid).unwrap().meta.insert("sellPrice".into(), json!(4));
    assert_eq!(g.sell_price_of(g.piece(uid).unwrap()), 4.);
    let before = g.funds;
    g.sell(uid).unwrap();
    assert_eq!(g.funds, before + 4.);
    assert!(!g.swap_pending());
    assert!(g
        .shop
        .slots
        .iter()
        .flatten()
        .any(|s| s.id == id && s.kind == Kind::Chess));
}

#[test]
fn deferred_coins_and_bond_price_rules() {
    let Some(d) = data() else { return };
    let mut g = prep(d, "band_cannot", 4);
    g.funds = 5.;
    g.ps_end_prep();
    assert_eq!(g.funds, 5.);
    g.round = 5;
    g.ps_start_round(5);
    assert_eq!(g.funds, d.income(5) + 6.);
    for (band, bond) in [
        ("band_mlynar", "kazimierzShip"),
        ("band_ursus", "ursusShip"),
        ("band_kjerag", "kjeragShip"),
        ("band_sargon", "sargonShip"),
        ("band_victoria", "victoriaShip"),
    ] {
        let mut g = prep(d, band, 5);
        let bid = d.bid(bond).unwrap();
        g.shop.level = 4;
        g.shop.upgrade_price = 10.;
        g.roll_shop(false);
        let ids: Vec<_> = g
            .pool
            .order
            .iter()
            .copied()
            .filter(|&c| d.ch(c).bonds.contains(&bid) && d.chess_price(c) >= 2.)
            .take(4)
            .collect();
        assert_eq!(ids.len(), 4);
        for (i, id) in ids.into_iter().enumerate() {
            g.set_shop_slot(0, Some((Kind::Chess, id, None, None)));
            let price = g.price_of(&g.shop.slots[0].clone().unwrap());
            if band == "band_kjerag" {
                assert_eq!(price, if i == 0 { 1. } else { d.chess_price(id) });
            }
            if band == "band_sargon" {
                g.acquire_chess(id, "test", false, false).unwrap();
            } else {
                g.buy(0).unwrap();
            }
        }
        match band {
            "band_sargon" => assert_eq!(g.shop.upgrade_price, 7.),
            "band_mlynar" => assert!(g.pending_funds >= 3.),
            "band_ursus" => assert_eq!(g.command_record(effect(&g)).unwrap().current_cost, 1.),
            "band_victoria" => assert!(!g.item_cards().is_empty()),
            _ => {}
        }
    }
}

#[test]
fn command_copy_occupies_and_returns_stock_once() {
    let Some(d) = data() else { return };
    let mut g = prep(d, "band_copy", 7);
    let id = g.pool.order[0];
    let source = g.acquire_chess(id, "test", true, true).unwrap();
    let before = g.pool.left(id);
    g.use_command_at(effect(&g), Target::Unit(source)).unwrap();
    assert_eq!(g.pool.left(id), before - 1);
    let cp = g
        .hand
        .iter()
        .flatten()
        .find(|p| p.uid != source && p.id == id && p.kind == Kind::Chess)
        .unwrap()
        .uid;
    g.sell(cp).unwrap();
    assert_eq!(g.pool.left(id), before);
}
