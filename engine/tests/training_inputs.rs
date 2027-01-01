#[allow(dead_code)]
mod cmd_cand_common;
use cmd_cand_common::*;
use stronghold_rs::{
    curriculum,
    econ::{
        encode::St,
        tokens::{TF, TI, TY_SHOP, TY_UNIT},
    },
    game::{Game, Kind, Offer, OfferSlot},
    scenario::Scenario,
};

#[test]
fn fixed_start_uses_real_board_and_pool_without_gain_events() {
    let Some(e) = load() else { return };
    let src = include_str!("../scenarios/mira325.json");
    let s: Scenario = serde_json::from_str(src).unwrap();
    let start = || {
        let mut g = Game::new(e.d, s.seed);
        curriculum::install(&mut g, vec![]);
        g.band_id = Some("band_bonus".into());
        g.round = s.round;
        g
    };
    let mut g = start();
    s.apply(&mut g).unwrap();
    assert_eq!(g.deploy_count(), 3);
    assert_eq!(
        g.bonds[g.d.bid("investShip").unwrap() as usize]
            .unwrap()
            .count,
        3.
    );
    assert_eq!(g.layers_of(g.d.bid("miraShip").unwrap()), 325.);
    assert_eq!(g.rc.gained_chess, 0);
    assert_eq!(
        (g.funds, g.lp, g.shop.level, g.preps_ended),
        (30., 20., 6, 9)
    );
    assert_eq!(
        g.shop.slots[0].as_ref().unwrap().id,
        e.d.cid("chess_char_2_11_a").unwrap()
    );
    assert!(g.board.v.iter().all(|(_, p)| p.pool_copies == 1));
    for bad in [
        src.replace("325", "1000"),
        src.replace("chess_char_4_19_a", "invalid"),
        src.replace("\"col\": 6", "\"col\": 5"),
    ] {
        assert!(serde_json::from_str::<Scenario>(&bad)
            .unwrap()
            .apply(&mut start())
            .is_err());
    }
}

#[test]
fn capped_round_features_and_offer_token_reach_the_observation() {
    std::env::set_var("ECON_TRAIT_FEAT", "1");
    std::env::set_var("ECON_OFFER_DETAIL", "1");
    let Some(e) = load() else { return };
    let mut g = prep(&e, "band_fund", 5);
    curriculum::install(&mut g, vec![]);
    let ids = [
        "chess_char_3_06_a",
        "chess_char_6_17_a",
        "chess_char_5_21_a",
        "chess_char_4_25_a",
        "chess_char_2_07_a",
        "chess_char_5_18_a",
    ];
    for (k, name) in ids.iter().chain(ids[..1].iter()).enumerate() {
        let p = g.new_piece(Kind::Chess, e.d.cid(name).unwrap());
        g.hand[k] = Some(p);
    }
    g.rc.gained_chess = 9;
    g.rc.refreshes = 3;
    g.rc.spent = 8.;
    let id = e.d.cid(ids[0]).unwrap();
    let slots = [id, e.d.cid("chess_char_2_11_a").unwrap()]
        .into_iter()
        .map(|id| OfferSlot {
            kind: Kind::Chess,
            id,
            price: 0.,
            sold: false,
        })
        .collect();
    g.offers.push(Offer {
        tier: None,
        source: "test".into(),
        label: None,
        slots,
        picks: Some(1),
        taken: 0,
        due: 3,
    });
    let ctx = g.cctx(e.tabs);
    let c = g.enumerate_offer(e.tabs, &ctx);
    let t = g.tokens(e.tabs, &ctx, &St::default(), "offer", None, &c);
    assert_eq!(t.f[29], 9. / 16.);
    let units: Vec<_> =
        t.i.chunks_exact(TI)
            .enumerate()
            .filter(|(_, i)| i[0] == TY_UNIT)
            .map(|(k, _)| k)
            .collect();
    for (&k, (done, left)) in
        units
            .iter()
            .zip([(8., 0.), (9., 3.), (8., 0.), (3., 1.), (0., 1.), (2., 7.)])
    {
        assert_eq!(
            &t.f[k * TF + 14..k * TF + 16],
            &[done / 16., left / 16.],
            "unit {k}"
        );
    }
    let uid = g.hand[4].as_ref().unwrap().uid;
    g.bump_piece_round_count(
        uid,
        "garrison:SERVER_GAIN_BOND_LAYER_BY_REFRESH_CNT:refreshes",
        1.,
    );
    let after = g.tokens(e.tabs, &ctx, &St::default(), "offer", None, &c);
    let k = units[4] * TF;
    assert_eq!(&after.f[k + 14..k + 16], &[1. / 16., 0.]);
    g.round += 1;
    let next = g.tokens(e.tabs, &ctx, &St::default(), "offer", None, &c);
    assert_eq!(&next.f[k + 14..k + 16], &[0., 1. / 16.]);
    assert_eq!(c[0].dy[5], 1.);
    assert_eq!(c[1].dy[5], 0.);
    assert_eq!(t.ptr[0][1], units[0] as i16);
    assert_eq!(t.ptr[1][1], -1);
    for (i, ptr) in t.ptr.iter().enumerate() {
        let k = ptr[0] as usize;
        assert_eq!(t.i[k * TI], TY_SHOP);
        assert_eq!(t.i[k * TI + 1], c[i].a as i16);
        assert!(t.i[k * TI + 7] > 0);
        assert_eq!(t.f[k * TF + 10], c[i].dy[5]);
        assert_eq!(t.f[k * TF + 16], 1.);
    }
}
