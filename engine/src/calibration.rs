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

// Factor sources modify the base together, never a prior flat bonus.
// Avoid a spurious extra layer when e.g. 1.2 + 0.6 lands just above an integer.
pub(crate) fn cap(base: f64, rate: f64, flat: f64) -> f64 {
    (base * (1.0 + rate) - 1e-9).ceil() + flat
}
