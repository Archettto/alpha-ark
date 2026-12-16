// ECON_CMD_CAND unset (the default): no command candidate, even for a 小贾斯汀 seat whose command is usable
mod cmd_cand_common;
use cmd_cand_common::*;

#[test]
fn no_command_candidate_by_default() {
    std::env::remove_var("ECON_CMD_CAND");
    let Some(e) = load() else { return };
    for band in ["band_bonus", "band_amiya", "band_takecare", "band_fund"] {
        let mut g = prep(&e, band, 9);
        assert!(cmd_cands(&e, &mut g).is_empty(), "{}", band);
    }
    let g = prep(&e, "band_fund", 9);
    assert_eq!(g.command_usable_no_target(), Some("aceffect_band_80"), "the command itself is usable");
}
