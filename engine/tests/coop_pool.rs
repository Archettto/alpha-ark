// 联合模拟: one chess pool for the four seats (pool.js SharedPool, co-op copies doubled). A copy one seat takes is gone for every
// other seat, the shop's copy-weighted roll sees fewer of it, and a sale gives it back. Needs the data checkout.
use stronghold_rs::coop::Coop;
use stronghold_rs::data::Data;
use stronghold_rs::game::Phase;

fn data() -> Option<&'static Data> {
    if std::env::var("ECON_VERSION").is_err() { std::env::set_var("ECON_VERSION", "act3autochess@V3_1_1"); }
    let dir = stronghold_rs::data::version_dir();
    if !std::path::Path::new(&dir).exists() { eprintln!("skip: no data at {}", dir); return None; }
    Some(Box::leak(Box::new(Data::load(&dir, "mode_multi_abyss"))))
}

#[test]
fn a_copy_taken_by_one_seat_is_gone_for_the_others() {
    let Some(d) = data() else { return };
    let solo: &'static Data = Box::leak(Box::new(Data::load(&stronghold_rs::data::version_dir(), "mode_single_20")));
    let mut c = Coop::new(d, 777);
    for g in c.seats.iter_mut() { g.round = 3; g.phase = Phase::Prep; g.ready = false; g.alive = true; g.bond_choice = None; }
    // a tier-1 operator in the pool
    let base = c.seats[0].pool.order.iter().copied().find(|&x| c.seats[0].pool.entries[x as usize].map(|e| e.tier == 1).unwrap_or(false)).unwrap();
    let cap = c.seats[0].pool.cap(base);
    let solo_cap = stronghold_rs::pool::SharedPool::new(solo, &[]).cap(base);
    assert_eq!(cap, 2 * solo_cap, "co-op copies are doubled (coopPoolMultiplier)");
    let share = |c: &mut Coop, i: usize| -> f64 { let p = &c.take(i).pool; let tot: i64 = p.order.iter().map(|&x| p.entries[x as usize].map(|e| if e.tier <= 1 { e.left.max(0) } else { 0 }).unwrap_or(0)).sum(); p.left(base) as f64 / tot as f64 };
    let s0 = share(&mut c, 1);
    // seat 0 takes two copies
    let u1 = c.take(0).acquire_chess(base, "test", true, true).expect("seat 0 gains one");
    let _u2 = c.take(0).acquire_chess(base, "test", true, true).expect("seat 0 gains another");
    assert_eq!(c.take(0).pool.left(base), cap - 2);
    // seat 1 now holds the shared state: the two copies are gone for it too, and its roll sees fewer of them
    assert_eq!(c.take(1).pool.left(base), cap - 2, "seat 1 sees the copies seat 0 took");
    let s1 = share(&mut c, 1);
    assert!(s1 < s0, "the operator's share of seat 1's tier-1 rolls drops ({} → {})", s0, s1);
    // and the draws themselves: over many rolls on seat 2's turn the operator comes up in proportion to the copies left
    let n = 20000;
    let mut hits = 0;
    { let g = c.take(2); let mut rng = stronghold_rs::rng::Rng::new(99); for _ in 0..n { if g.pool.roll(&mut rng, 1, None, None) == Some(base) { hits += 1; } } }
    let freq = hits as f64 / n as f64;
    assert!((freq - s1).abs() < 0.01, "roll frequency {} vs copy share {}", freq, s1);
    assert!(c.pool_check().is_ok(), "{:?}", c.pool_check());
    // seat 0 sells one: the copy is back for seat 3
    let g0 = c.take(0); let _ = g0.sell(u1);
    assert_eq!(c.take(3).pool.left(base), cap - 1, "a sale returns the copy to the shared pool");
    assert!(c.pool_check().is_ok(), "{:?}", c.pool_check());
}
