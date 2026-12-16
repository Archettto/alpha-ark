// SH_OVERFLOW_STAY=1: the overflow item stays outside the freed equipment row (the real game, winpc live 12-15)
mod overflow_common;
#[test]
fn overflow_item_stays_outside() {
    std::env::set_var("SH_OVERFLOW_STAY", "1");
    let Some((moved_in, row_has_gap)) = overflow_common::run() else { return };
    assert!(!moved_in, "the overflow item was pulled into the row");
    assert!(row_has_gap, "the freed row slot stays empty");
}
