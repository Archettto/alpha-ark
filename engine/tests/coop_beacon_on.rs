// SH_COOP_BEACON unset (the default: on): the operator a 信标 destroys goes to the teammate with the most members of its bonds at the next round start, as in
// the remake (builtinMeta.js equip_tier_recr_gift / builtin_gift): the receiver (ties on the meta stream), an elite sent as that
// elite, a giver out, a receiver out, nobody left, and no copy left in the shared pool (the gift waits).
mod coop_beacon_common;
use coop_beacon_common::*;
use serde_json::Value;

#[test]
fn the_gift_goes_where_the_remake_sends_it() {
    std::env::remove_var("SH_COOP_BEACON");
    let Some((d, scenes)) = load() else { return };
    let pending = |v: &Value| -> usize { v["seats"].as_array().unwrap().iter().map(|s| s["gifts"].as_array().unwrap().len()).sum() };
    let (mut sent, mut waited, mut elite, mut ties) = (0, 0, 0, 0);
    for s in &scenes {
        let mut before = 0;
        play(d, s, |m, step, want| {
            let got = state(m);
            if let Some(x) = first_diff(&living(m, &got), &living(m, want), "") { panic!("seed {} kind {} after {} {}: {}", s["seed"], s["kind"], step[0], step[1], x); }
            let now = pending(&got);
            if step[0] == "round" { sent += before - now; waited += now; }
            if step[0] == "equip" { ties += (step[6] != 1) as usize; elite += got["seats"][step[1].as_u64().unwrap() as usize]["gifts"].as_array().unwrap().iter().filter(|g| g[2]["chessId"].as_str().unwrap().ends_with("_b")).count(); }
            before = now;
        });
    }
    assert!(sent >= 60 && waited >= 5 && elite >= 10 && ties >= 10, "sent or dropped {}, waited {}, elites {}, ties {}", sent, waited, elite, ties);
    eprintln!("{} scenes: gifts sent or dropped {}, waited a round {}, elites {}, receivers drawn from a tie {}", scenes.len(), sent, waited, elite, ties);
}
