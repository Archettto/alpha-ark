// SH_REAL_FIXES without `orchestra` (the engine as before): 残党乐团圆号手 and 鼓手 have no kit — every attack strikes one target
// (the drummer, range 0 as the client leaves it undefined, strikes the operator that blocks it)
mod enemy_horn_common;
use enemy_horn_common::*;

#[test]
fn without_the_fix_every_strike_hits_one_target() {
    std::env::set_var("SH_REAL_FIXES", "storm,chaindecay,chargereset,beast,shellzone,summonexcl");
    let Some(v) = run(HORN, 1, None, 40.0) else { return };
    assert!(v.len() >= 9, "at least 9 attacks (got {})", v.len());
    assert!(v.iter().all(|s| s.1 == 1), "{:?}", v);
    let Some(w) = run(DRUMMER, 1, None, 40.0) else { return };
    assert!(w.len() >= 12, "{:?}", w);
    assert!(w.iter().all(|s| s.1 == 1), "{:?}", w);
}
