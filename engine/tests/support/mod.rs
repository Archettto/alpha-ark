use stronghold_rs::sim::Battle;

/// Arrange an immediate wave without letting units move or attack during setup.
/// A serial dispatch consumes one frame even for enemies with identical times.
pub fn spawn_at_zero(b: &mut Battle) {
    let count = b.pending.len();
    assert!(count > 0 && b.pending.iter().all(|p| p.time == 0.));
    for _ in 0..count {
        b.time = b.time.max(b.wave_dispatch_ticks as f64 * b.dt);
        b.process_spawns();
        if b.pending.is_empty() {
            break;
        }
    }
    assert!(b.pending.is_empty(), "zero-time wave did not finish dispatching");
    assert_eq!(b.error_count, 0, "{:?}", b.errors);
}
