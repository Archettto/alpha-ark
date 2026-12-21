// SH_COOP_BEACON unset (the default): a 信标 gives its offer and nothing to the teammates, the engine before the switch
mod coop_beacon_common;
use coop_beacon_common::*;

#[test]
fn nobody_gets_the_operator_by_default() {
    std::env::remove_var("SH_COOP_BEACON");
    let Some((d, scenes)) = load() else { return };
    let mut n = 0;
    for s in &scenes {
        let mut had: Vec<usize> = vec![];
        play(d, s, |m, step, _| {
            let have: Vec<usize> = m.seats.iter().map(|g| g.all_chess().len()).collect();
            assert!(m.seats.iter().all(|g| g.effects.is_empty() && g.mates.is_empty()), "seed {}: an effect or teammates recorded", s["seed"]);
            if step[0] == "equip" { assert!(!m.seats[step[1].as_u64().unwrap() as usize].offers.is_empty()); n += 1; }
            if step[0] == "round" { for i in 0..4 { if m.seats[i].alive { assert_eq!(have[i], had[i], "seed {}: seat {} gained an operator", s["seed"], i); } } }
            had = have;
        });
    }
    assert!(n >= 60);
}
