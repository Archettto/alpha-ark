// 杰西卡 (集结指示: a 寻呼模块 at the preps of R4 / R7 / R10 / R13) and 变形者集群 (变形同构: a 变形同构体 at R5 / R10 / R15) as
// strategies a seat can take (env::PORTED_BANDS): the grants, what the two items then do, and that the four older strategies get
// nothing. Needs the data checkout (skipped without).
mod cmd_cand_common;
use cmd_cand_common::{load, prep, Env};
use stronghold_rs::env::{DRAFT_BANDS, PORTED_BANDS};
use stronghold_rs::ev::{Ev, Hook};
use stronghold_rs::game::{Game, Kind, Phase};

const PAGER: &str = "chess_item_4_01_e_a";
const MORPH: &str = "chess_item_6_03_e_a";

fn held(g: &Game, id: &str) -> usize { g.hand.iter().chain(g.temp.iter()).flatten().filter(|p| p.kind == Kind::Item && g.d.it(p.id).id == id).count() }
fn items(g: &Game) -> usize { g.hand.iter().chain(g.temp.iter()).flatten().filter(|p| p.kind == Kind::Item).count() }
fn start(g: &mut Game, r: i64) {
    g.round = r; g.phase = Phase::Prep; g.ready = false;
    g.begin_command_prep();
    let mut ev = Ev { round: Some(r), ..Default::default() };
    g.dispatch(Hook::PrepStart, &mut ev);
}

#[test]
fn the_item_comes_at_its_rounds_and_only_there() {
    let Some(e) = load() else { return };
    for (band, item, rounds) in [("band_jesica", PAGER, &[4i64, 7, 10, 13][..]), ("band_damaztic", MORPH, &[5, 10, 15][..])] {
        let mut g = prep(&e, band, 5);
        assert_eq!(e.d.start_lp(band), 22);
        let rng = g.rng_meta.state();
        let mut n = 0;
        for r in 1..=15 {
            start(&mut g, r);
            if rounds.contains(&r) { n += 1; }
            assert_eq!((held(&g, item), items(&g)), (n, n), "{} round {}", band, r);
        }
        assert_eq!(n, rounds.len());
        assert_eq!(g.rng_meta.state(), rng, "a fixed grant draws nothing");
        assert!(g.command_usable_no_target().is_none(), "a passive strategy: nothing to press");
    }
    for band in DRAFT_BANDS {
        let mut g = prep(&e, band, 5);
        for r in 1..=15 { start(&mut g, r); }
        assert_eq!(items(&g), 0, "{}", band);
    }
}

/// 变形同构体 is a fixed gift: it comes even when the shared stock is used up. 寻呼模块 is not (as in the remake): none left, none given.
#[test]
fn the_shared_stock() {
    let Some(e) = load() else { return };
    for (band, item, r, free) in [("band_damaztic", MORPH, 5, true), ("band_jesica", PAGER, 4, false)] {
        let id = e.d.iid(item).unwrap();
        assert_eq!(e.d.is_unlimited_gift_item(id), free, "{}", item);
        let cap = e.d.item_pool_copies(id).expect("a stock");
        let mut g = prep(&e, band, 5);
        g.mates_items = vec![0; e.d.items.len()];
        g.mates_items[e.d.it(id).base as usize] = cap;
        start(&mut g, r);
        assert_eq!(held(&g, item), free as usize, "{}: no copy left", band);
        g.mates_items[e.d.it(id).base as usize] = cap - 1;
        let had = held(&g, item);
        start(&mut g, if r == 5 { 10 } else { 7 });
        assert_eq!(held(&g, item), if free { had + 1 } else { 1 }, "{}: one copy left", band);
    }
}

fn take(e: &Env, g: &mut Game, tier: i64, ok: &dyn Fn(u16) -> bool) -> u32 {
    let c = (0..e.d.chess.len() as u16).find(|&c| { let r = e.d.ch(c); !r.is_golden && r.tier == Some(tier) && g.pool.has(e.d.base_chess(c)) && g.pool.left(e.d.base_chess(c)) > 0 && ok(c) }).expect("an operator");
    g.acquire_chess(c, "test", true, false).expect("chess")
}

#[test]
fn the_pager_offers_operators_of_the_carriers_first_bond() {
    let Some(e) = load() else { return };
    let mut g = prep(&e, "band_jesica", 5);
    g.shop.level = 3;
    start(&mut g, 4);
    let u = take(&e, &mut g, 2, &|c| !e.d.ch(c).bonds.is_empty());
    let first = e.d.ch(g.piece(u).unwrap().id).bonds[0];
    let it = g.hand.iter().chain(g.temp.iter()).flatten().find(|p| p.kind == Kind::Item).unwrap().uid;
    g.equip(it, u).expect("equip");
    assert_eq!(held(&g, PAGER), 0, "used up");
    assert_eq!(g.offers.len(), 1, "one offer");
    let ids = g.offers[0].slots.iter().map(|s| s.id).collect::<Vec<_>>();
    assert!((1..=3).contains(&ids.len()), "{} operators", ids.len());
    for c in ids { assert!(e.d.ch(c).bonds.contains(&first) && e.d.chess_tier(c) <= 3, "{}", e.d.ch(c).id); }
}

#[test]
fn the_morph_item_makes_its_carrier_a_member() {
    let Some(e) = load() else { return };
    let mut g = prep(&e, "band_damaztic", 5);
    start(&mut g, 5);
    let (bond_item, bond) = (0..e.d.items.len() as u16).find_map(|i| { let r = e.d.it(i); if r.is_golden || r.item_type != "EQUIP" { return None; } r.raw.get("giveBondId").and_then(|x| x.as_str()).and_then(|b| e.d.bid(b)).map(|b| (i, b)) }).expect("an item that names a bond");
    let u = take(&e, &mut g, 1, &|c| !e.d.ch(c).bonds.contains(&bond));
    let own = |g: &Game| stronghold_rs::bonds::piece_bonds(e.d, g.piece(u).unwrap());
    let morph = g.hand.iter().chain(g.temp.iter()).flatten().find(|p| p.kind == Kind::Item).unwrap().uid;
    g.equip(morph, u).expect("equip the 变形同构体");
    assert!(!own(&g).contains(&bond), "alone it gives nothing");
    let b = g.grant_item(bond_item, false, "test").expect("item");
    g.equip(b, u).expect("equip the bond item");
    assert!(own(&g).contains(&bond), "with {} a member of {}", e.d.it(bond_item).id, e.d.bond(bond).id);
}

#[test]
fn the_lists() {
    assert_eq!(PORTED_BANDS[..4], DRAFT_BANDS, "the four drawn by default come first");
    assert_eq!(PORTED_BANDS[4..6], ["band_jesica", "band_damaztic"]);
    let Some(e) = load() else { return };
    let coop = stronghold_rs::data::Data::load(&stronghold_rs::data::version_dir(), "mode_multi_abyss");
    let solo = e.d.band_ids();
    let multi = coop.band_ids();
    for &b in &PORTED_BANDS[..6] {
        assert!(solo.iter().any(|x| x == b) && multi.iter().any(|x| x == b), "{b} in solo and co-op");
    }
    let all: std::collections::BTreeSet<_> = solo.iter().chain(&multi).map(String::as_str).collect();
    assert_eq!(all.len(), PORTED_BANDS.len());
    assert_eq!(all, PORTED_BANDS.into_iter().collect());
}
