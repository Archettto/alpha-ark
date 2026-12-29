// ECON_CMD_CAND=1: a 小贾斯汀 seat off cooldown gets the command candidate (T_CMD, no ids, refresh-style misc); applying it
// gains 1–6 funds and sets the cooldown, during which the candidate is gone; passive commands are not offered
mod cmd_cand_common;
use cmd_cand_common::*;
use stronghold_rs::econ::cands::{Act, MISC, T_CMD};

#[test]
fn command_candidate_with_switch_on() {
    std::env::set_var("ECON_CMD_CAND", "1");
    let Some(e) = load() else { return };
    for band in ["band_bonus", "band_amiya", "band_takecare"] {
        let mut g = prep(&e, band, 5);
        assert!(cmd_cands(&e, &mut g).is_empty(), "{} has no usable command", band);
    }
    for seed in 1..25u32 {
        let mut g = prep(&e, "band_fund", seed);
        g.funds = 7.0;
        let cs = cmd_cands(&e, &mut g);
        assert_eq!(cs.len(), 1, "one command candidate");
        let c = &cs[0];
        assert_eq!((c.t, c.a, c.b, c.i, c.y), (T_CMD, 0, 0, 0, 0));
        assert_eq!(c.dy[MISC], (7.0f64 / 20.0) as f32);
        assert_eq!(c.dy[MISC + 1], 0.0, "cost 0");
        assert!(c.dy[..MISC].iter().all(|&x| x == 0.0), "no piece / bond features");
        assert!(g.apply_cand(&Act::Command), "apply");
        let gain = g.funds - 7.0;
        assert!((1.0..=6.0).contains(&gain), "gain {}", gain);
        let ready = g.command.as_ref().unwrap().records[0].ready_round;
        assert_eq!(ready, 3 + gain as i64);
        assert!(cmd_cands(&e, &mut g).is_empty(), "cooling down this round");
        assert!(!g.apply_cand(&Act::Command), "a stale candidate fails");
        for r in 4..ready { g.round = r; g.begin_command_prep(); assert!(cmd_cands(&e, &mut g).is_empty(), "round {}", r); }
        g.round = ready; g.begin_command_prep();
        assert_eq!(cmd_cands(&e, &mut g).len(), 1, "ready again at round {}", ready);
    }
    // A replacement must bind to its own effect, including an old action kept across a draft.
    let mut g = prep(&e, "band_amiya", 31);
    g.command_drafts.push(serde_json::json!({"id":"first","cards":["aceffect_band_80"]}));
    g.pick_command_draft("first", 0).unwrap();
    let cs = cmd_cands(&e, &mut g);
    assert_eq!(cs.len(), 1);
    assert_eq!(cs[0].act, Act::Command);
    assert_eq!(cs[0].y, 0);
    assert!(cs[0].dy[..MISC].iter().all(|&x| x == 0.));
    g.command_drafts.push(serde_json::json!({"id":"second","cards":["aceffect_band_73"]}));
    g.pick_command_draft("second", 0).unwrap();
    assert!(!g.apply_cand(&cs[0].act));
    let next = cmd_cands(&e, &mut g);
    assert_eq!(next.len(), 1);
    assert_ne!(next[0].act, Act::Command);
    assert_eq!(next[0].dy[0] * 256., 73.);
    assert_eq!(g.band_id.as_deref(), Some("band_amiya"));
}
