//! Opt-in combat profile. One choice per process, shared by all workers.
//! Default rules stay enabled in both modes. Do not stack alternate clocks.
use std::sync::OnceLock;

pub(crate) fn full() -> bool {
    static FULL: OnceLock<bool> = OnceLock::new();
    *FULL.get_or_init(|| match std::env::var("SH_CALIBRATION").as_deref() {
        Ok("full") => true,
        Ok("off" | "default" | "") | Err(_) => false,
        Ok(name) => panic!("unknown SH_CALIBRATION profile {name}"),
    })
}

pub(crate) fn push_window() -> u8 {
    if full() { 2 } else { 0 }
}

pub(crate) fn per_granter(id: &str, upstream: bool) -> bool {
    match id {
        "garrison_143_a" | "garrison_143_b" => false, // Warfarin: white and gold have distinct IDs
        "garrison_235_a" | "garrison_235_b" => true,  // Amiya: each grant adds layers
        _ => upstream,
    }
}

/// Layer caps as the client computes them (realfix `capround`; also part of the full profile).
pub(crate) fn client_caps() -> bool { crate::realfix::on(crate::realfix::CAPROUND) || full() }

// The client adds up the percentages in single precision, multiplies the
// base once, rounds up, then adds the fixed bonuses.
pub(crate) fn add_rate(rate: f64, extra: f64) -> f64 {
    (rate as f32 + extra as f32) as f64
}

pub(crate) fn cap(base: f64, rate: f64, flat: f64) -> f64 {
    (base as f32 * (1.0f32 + rate as f32)).ceil() as f64 + flat
}

#[test]
fn client_cap_rounds_once_before_flats() {
    assert_eq!(cap(7., 0.3, 7.), 17.);
    assert_eq!(cap(7., 0.75, 0.), 13.);
    assert_eq!(cap(10., 0.3f32 as f64, 0.), 13.);
    assert_eq!(cap(10., add_rate(0.6, 0.3), 0.), 19.);
    assert_eq!(cap(14., 0., 2.), 16.);
}
