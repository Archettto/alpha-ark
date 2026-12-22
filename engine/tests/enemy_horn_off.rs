// An old mask lacking orchestra should affect only a historical audit build.
mod enemy_horn_common;
use enemy_horn_common::*;

#[test]
fn historical_mask_applies_only_in_audit_builds() {
    std::env::set_var("SH_REAL_FIXES", "storm,chaindecay,chargereset,beast,shellzone,summonexcl");
    let Some(v) = run(HORN, 1, None, 40.0) else { return };
    assert!(v.len() >= 9, "at least 9 attacks (got {})", v.len());
    let expected = |i: usize| if !cfg!(feature = "audit-switches") && i % 3 == 2 { 2 } else { 1 };
    assert!(v.iter().enumerate().all(|(i,s)| s.1 == expected(i)), "{:?}", v);
    let Some(w) = run(DRUMMER, 1, None, 40.0) else { return };
    assert!(w.len() >= 12, "{:?}", w);
    assert!(w.iter().enumerate().all(|(i,s)| s.1 == expected(i)), "{:?}", w);
}
