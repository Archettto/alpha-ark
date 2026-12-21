// SH_COOP_TEAMCARD unset (the default: on): a picked tactic card with `team` (「若存在其他队友则他们也获得」) reaches the picker and every other living seat, a
// card without it the picker only, and the seats, the uid sequence and the shared RNG streams end as in the remake (choices.js
// applyCard) — every tactic card alone, with and without a dead seat, and drafts of four picks.
mod coop_team_card_common;
use coop_team_card_common::*;
use serde_json::json;
use stronghold_rs::coop::SEATS;

#[test]
fn team_cards_reach_every_living_seat_as_in_the_remake() {
    std::env::remove_var("SH_COOP_TEAMCARD");
    let Some((d, cases)) = load() else { return };
    let (mut team, mut own) = (0, 0);
    for c in &cases {
        let mut m = start(d, c);
        let before = all_seats(&m);
        let ps = picks(c);
        for (i, id) in &ps { m.apply_card(*i, &card(d, id)); }
        let after = all_seats(&m);
        for i in 0..SEATS { assert_eq!(after[i], c["seats"][i], "seed {} picks {:?} dead {}: seat {}", c["seed"], ps, c["dead"], i); }
        let g = m.take(0);
        assert_eq!(json!(g.uid_seq), c["uidSeq"], "uid sequence, picks {:?}", ps);
        assert_eq!(json!([g.rng_shop.state(), g.rng_waves.state(), g.rng_draft.state(), g.rng_bots.state(), g.rng_meta.state()]), c["rng"], "RNG streams, picks {:?}", ps);
        if ps.len() > 1 { continue; }
        // one card: who changed
        let (by, id) = (ps[0].0, &ps[0].1);
        let got: Vec<usize> = (0..SEATS).filter(|&i| after[i] != before[i]).collect();
        if card(d, id)["team"] == json!(true) { assert_eq!(got, m.alive(), "team card {}", id); team += 1; } else { assert_eq!(got, vec![by], "card {}", id); own += 1; }
    }
    assert_eq!((team, own), (19, 12), "the V3_1_1 tactic cards");
}
