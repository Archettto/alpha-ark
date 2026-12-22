// SH_REAL_FIXES=orchestra: 残党乐团圆号手 (enemy_1373_ltnhor) and 鼓手 (enemy_1376_ltndru) on a fixed field (two operators, the
// enemy pinned at their midpoint): every third attack is the skill — the horn strikes a second ally only when one stands
// within 1.5 of its target; the drummer's blast hits both operators (within 2.0) and its normal attacks one; a silenced horn
// strikes one only. The standard engine still charges while silenced.
mod enemy_horn_common;
use enemy_horn_common::*;

fn on() { std::env::set_var("SH_REAL_FIXES", "orchestra"); std::env::remove_var("SH_DEV_FIXES"); }
fn cycle(v: &[Strike]) { for (i, s) in v.iter().enumerate() { assert_eq!(s.1, if (i + 1) % 3 == 0 { 2 } else { 1 }, "strike {} at {:.2} s: {:?}", i + 1, s.0, v); } }

#[test]
fn horn_every_third_attack_strikes_the_neighbour_of_its_target() {
    on();
    let Some(v) = run(HORN, 1, None, 40.0) else { return };
    assert!(v.len() >= 9, "at least 9 attacks in 40 s (got {}): {:?}", v.len(), v);
    cycle(&v);
}

#[test]
fn horn_extra_target_must_be_within_1_5_of_the_target() {
    on();
    // both operators within its range (1.0 from it), but 2 tiles from each other: no second target ever
    let Some(v) = run(HORN, 2, None, 40.0) else { return };
    assert!(v.len() >= 9, "{:?}", v);
    assert!(v.iter().all(|s| s.1 == 1), "{:?}", v);
}

#[test]
fn horn_silenced_strikes_one_target() {
    on();
    let Some(v) = run(HORN, 1, Some((10.0, 22.0)), 45.0) else { return };
    let during: Vec<_> = v.iter().filter(|s| s.2).collect();
    assert!(during.len() >= 3, "attacks during the silence: {:?}", v);
    assert!(during.iter().all(|s| s.1 == 1), "no extra target while silenced: {:?}", v);
    let before: Vec<Strike> = v.iter().filter(|s| s.0 < 10.0).cloned().collect();
    cycle(&before);
    let after: Vec<_> = v.iter().filter(|s| !s.2 && s.0 > 22.0).collect();
    let first2 = after.iter().position(|s| s.1 == 2).expect("the extra target is back after the silence");
    if cfg!(feature = "audit-switches") {
        // The legacy 0.4.1 control explicitly turns off charging during silence.
        let held = before.iter().rev().take_while(|s| s.1 == 1).count();
        assert_eq!(held + first2 + 1, 3, "held cycle: {:?}", v);
    } else {
        assert_eq!(first2, 0, "charge capped during silence: {:?}", v);
        for (i, hit) in after.iter().enumerate() {
            assert_eq!(hit.1, if i % 3 == 0 { 2 } else { 1 }, "{:?}", v);
        }
    }
}

#[test]
fn drummer_attacks_in_range_and_every_third_is_a_blast() {
    on();
    let Some(v) = run(DRUMMER, 1, None, 40.0) else { return };
    // bat 1.8: ~20 strikes in 40 s
    assert!(v.len() >= 12, "got {}: {:?}", v.len(), v);
    cycle(&v);
    // two operators 2 apart, 1.0 from it: still both in the blast (2.0)
    let Some(w) = run(DRUMMER, 2, None, 40.0) else { return };
    assert!(w.len() >= 12, "{:?}", w);
    cycle(&w);
}
