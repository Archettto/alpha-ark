// SH_COOP_ITEMPOOL unset (the default): each seat counts its own items only, so every seat can hold an item's whole stock — the
// engine before the switch
mod coop_item_pool_common;
use coop_item_pool_common::*;
use stronghold_rs::coop::{Coop, SEATS};
use stronghold_rs::game::Phase;

#[test]
fn every_seat_has_its_own_stock_by_default() {
    std::env::remove_var("SH_COOP_ITEMPOOL");
    let Some(s) = load() else { return };
    let id = s.ids.iter().map(|x| s.d.iid(x).unwrap()).find(|&i| s.d.it(i).tier == Some(6)).unwrap();
    let cap = s.d.item_pool_copies(id).unwrap();
    let mut m = Coop::new(s.d, 1);
    for g in m.seats.iter_mut() { g.phase = Phase::Prep; }
    for i in 0..SEATS {
        for k in 0..cap { assert!(m.take(i).acquire_item(id, "test", false, true, true, false).is_some(), "seat {} copy {}", i, k + 1); }
        assert!(m.take(i).acquire_item(id, "test", false, true, true, false).is_none(), "seat {}: past its own stock", i);
        assert!(m.seats[i].mates_items.is_empty());
    }
}
