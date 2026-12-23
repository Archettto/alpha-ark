// The Final Assault's layers pay 远见's funds into the Hidden Core's prep. The official game did not until the patch of
// 2026-12-23 (layers gained in round 14 paid nothing in round 15); the engine always did. Needs the data checkout.
use serde_json::json;
use stronghold_rs::{data::Data, game::{Game, Phase}, teach::finish_final_seat};

fn paid(mode: &str, before: f64, gain: f64) -> Option<f64> {
    if std::env::var("ECON_VERSION").is_err() { std::env::set_var("ECON_VERSION", "act3autochess@V3_1_1"); }
    let dir = stronghold_rs::data::version_dir();
    if !std::path::Path::new(&dir).exists() { eprintln!("skip: no data at {}", dir); return None; }
    let d: &'static Data = Box::leak(Box::new(Data::load(&dir, mode)));
    let mut g = Game::new(d, 7);
    g.round = 14; g.phase = Phase::Prep; g.ready = false; g.alive = true; g.bond_choice = None;
    let b = d.bid("visiShip").unwrap();
    // two different members in the 整备区 activate it
    for id in ["chess_char_2_17_a", "chess_char_3_16_a"] { g.acquire_chess(d.cid(id).unwrap(), "test", true, true).expect("room"); }
    g.recompute();
    assert!(g.bond_active(b), "two members in the hand activate 远见");
    g.set_layers(b, before);
    g.set_counter("bondaddon:visi:paid", (before / 10.0).floor());
    g.phase = Phase::FinalAssault;
    let f = g.funds + g.pending_funds;
    finish_final_seat(&mut g, true, &json!({ "layerGains": { "visiShip": gain }, "perfect": true, "leaked": [], "coins": 0 }));
    assert_eq!(g.layers_of(b), before + gain);
    Some(g.funds + g.pending_funds - f)
}

#[test]
fn round_14_layers_pay_the_hidden_core_prep() {
    for mode in ["mode_single_20", "mode_multi_abyss"] {
        for (before, gain, want) in [(47.0, 20.0, 4.0), (86.0, 20.0, 4.0), (29.0, 27.0, 6.0), (41.0, 5.0, 0.0)] {
            let Some(x) = paid(mode, before, gain) else { return };
            assert_eq!(x, want, "{mode} {before} + {gain}");
        }
    }
}
