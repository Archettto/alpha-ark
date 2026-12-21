// SH_COOP_TEAMCARD unset (the default): every tactic card, `team` or not, changes the picker only — the engine before the switch
mod coop_team_card_common;
use coop_team_card_common::*;
use stronghold_rs::coop::SEATS;

#[test]
fn a_team_card_stays_with_the_picker_by_default() {
    std::env::remove_var("SH_COOP_TEAMCARD");
    let Some((d, cases)) = load() else { return };
    for c in cases.iter().filter(|c| c["picks"].as_array().unwrap().len() == 1) {
        let (by, id) = picks(c)[0].clone();
        let mut m = start(d, c);
        let before = all_seats(&m);
        m.apply_card(by, &card(d, &id));
        let mut solo = start(d, c);
        solo.take(by).apply_card(&card(d, &id));
        for i in 0..SEATS { assert_eq!(all_seats(&m)[i], if i == by { all_seats(&solo)[i].clone() } else { before[i].clone() }, "card {} picked by seat {}: seat {}", id, by, i); }
        assert_ne!(all_seats(&m)[by], before[by], "card {}", id);
    }
}
