// shared by tests/overflow_*.rs: a round-3 prep seat with a full 5-slot equipment row and one item in the overflow queue;
// one row item is then removed (as an equip or a sale frees it) and the state recomputed (player::recompute → fill_split_hand)
use stronghold_rs::data::{Data, IId};
use stronghold_rs::game::{Game, Kind, Phase, TEMP_SIZE};

pub fn run() -> Option<(bool, bool)> {
    if std::env::var("ECON_VERSION").is_err() { std::env::set_var("ECON_VERSION", "act3autochess@V3_1_1"); }
    let dir = stronghold_rs::data::version_dir();
    if !std::path::Path::new(&dir).exists() { eprintln!("skip: no data at {}", dir); return None; }
    let d: &'static Data = Box::leak(Box::new(Data::load(&dir, "mode_single_20")));
    let mut g = Game::new(d, 4242);
    g.round = 3; g.phase = Phase::Prep; g.ready = false; g.alive = true; g.bond_choice = None;
    // six distinct shop equipment items (no merge between them)
    let ids: Vec<IId> = (0..d.items.len() as IId).filter(|&i| { let r = d.it(i); r.shop && !r.is_golden && r.item_type == "EQUIP" }).take(6).collect();
    assert_eq!(ids.len(), 6, "six shop items");
    let uids: Vec<u32> = ids.iter().map(|&i| g.acquire_item(i, "test", true, false, false, true).expect("item")).collect();
    let pos = |g: &Game, u: u32| g.temp.iter().position(|p| p.as_ref().map(|q| q.uid) == Some(u));
    let last = uids[5];
    assert!(pos(&g, last).map(|i| i >= TEMP_SIZE).unwrap_or(false), "the sixth item waits in the overflow");
    assert!(g.temp.iter().take(TEMP_SIZE).all(|p| p.as_ref().map(|q| q.kind == Kind::Item).unwrap_or(false)), "the row is full");
    // free one row slot
    let i0 = pos(&g, uids[0]).unwrap();
    g.temp[i0] = None;
    g.recompute();
    let at = pos(&g, last).expect("the sixth item is still owned");
    Some((at < TEMP_SIZE, g.temp.iter().take(TEMP_SIZE).any(|p| p.is_none())))
}
