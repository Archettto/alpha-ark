// default (switch off): the remake's _fillSplitHand pulls the overflow item into the freed row slot, as t5i1398 trained
mod overflow_common;
#[test]
fn overflow_item_refills_by_default() {
    std::env::remove_var("SH_OVERFLOW_STAY");
    let Some((moved_in, _)) = overflow_common::run() else { return };
    assert!(moved_in, "the default refill did not move the overflow item in");
}
