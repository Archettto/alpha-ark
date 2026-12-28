// ECON_PREP_SIM (crate::prepsim): the prep's layers that depend on who stands where. 铃兰 repeats the "gained" traits of the one in front (elite: of the two in front), 塞雷娅 has the
// "prep end" trait of the one in front; the table the search over layouts uses says what the traits say when they run on the board. Needs the data checkout.
use stronghold_rs::{data::Data, game::{Dir, Game, Phase}, laychoice::NB, prepsim};

fn game(round: i64, ops: &[(&str, (i32, i32), Dir)], hand: &[&str]) -> Option<Game<'static>> {
    if std::env::var("ECON_VERSION").is_err() { std::env::set_var("ECON_VERSION", "act3autochess@V3_1_1"); }
    std::env::set_var("ECON_PREP_SIM", "1"); std::env::set_var("ECON_FACE_GEAR", "1");
    let dir = stronghold_rs::data::version_dir();
    if !std::path::Path::new(&dir).exists() { eprintln!("skip: no data at {}", dir); return None; }
    static D: std::sync::OnceLock<&'static Data> = std::sync::OnceLock::new();
    let d = *D.get_or_init(|| Box::leak(Box::new(Data::load(&dir, "mode_multi_abyss"))));
    let mut g = Game::new(d, 7);
    g.round = round; g.phase = Phase::Prep; g.ready = false; g.alive = true; g.bond_choice = None; g.shop.level = 6;
    g.disabled_bonds.clear(); g.static_inactive_bonds.clear();   // no bans: every operator can be had
    for (id, k, dir) in ops {
        let u = g.acquire_chess(d.cid(&format!("chess_char_{id}")).unwrap_or_else(|| panic!("{id}")), "test", true, true).expect("room");
        let i = g.hand.iter().position(|p| p.as_ref().map(|p| p.uid == u).unwrap_or(false)).expect("in the hand");
        let mut p = g.hand[i].take().unwrap(); p.dir = Some(*dir); g.board.set(*k, p);
    }
    for id in hand { g.acquire_chess(d.cid(&format!("chess_char_{id}")).unwrap(), "test", true, true).expect("room"); }
    // the bonds of everybody on the board become active as in a match: further members far away from everything, until each one's first number is reached
    g.recompute();
    let ids: Vec<u16> = g.board.v.iter().map(|x| x.1.id).collect();
    let want: std::collections::BTreeSet<_> = ids.iter().flat_map(|&c| d.ch(c).bonds.iter().copied()).collect();
    for b in want { for c in (0..d.chess.len() as u16).filter(|&c| { let r = d.ch(c); r.id.starts_with("chess_char_") && r.id.ends_with("_a") && !r.is_diy && r.bonds.contains(&b) }) {
        if g.bond_active(b) { break; }
        if ids.contains(&c) || g.board.v.iter().any(|x| x.1.id == c) { continue; }
        let Some(u) = g.acquire_chess(c, "test", true, true) else { continue };
        let i = g.hand.iter().position(|p| p.as_ref().map(|p| p.uid == u).unwrap_or(false)).expect("in the hand");
        let mut p = g.hand[i].take().unwrap(); p.dir = Some(Dir::Up); let n = g.board.v.len() as i32; g.board.set((40 + 5 * n, 40), p); g.recompute();
    } }
    Some(g)
}
fn sum(v: &[f64; NB]) -> f64 { v.iter().sum() }
/// (this prep's end, the next prep's start) in all
fn at(g: &Game) -> (f64, f64) { let (a, b) = prepsim::by_bond(g); (sum(&a), sum(&b)) }
const R: Dir = Dir::Right;

#[test]
fn suzuran_repeats_what_the_one_in_front_brought() {
    // 逻各斯, "gained": 奥术 +10 and 远见 +5, elite +20 and +10 (at the next prep's start; the members that activate the bonds may bring something at this prep's end)
    let st = |g: &Game| at(g).1;
    for (id, n) in [("6_08_a", 15.0), ("6_08_b", 30.0)] {
        let Some(g) = game(9, &[("5_12_a", (9, 3), R), (id, (9, 4), R)], &[]) else { return };
        assert_eq!(st(&g), n, "铃兰 → {id}");
        assert_eq!(st(&game(9, &[("5_12_a", (9, 3), Dir::Up), (id, (9, 4), R)], &[]).unwrap()), 0.0, "turned away");
        // the elite one reaches one tile further: 逻各斯 behind an operator that brings nothing
        assert_eq!(st(&game(9, &[("5_12_b", (9, 3), R), ("1_04_a", (9, 4), R), (id, (9, 5), R)], &[]).unwrap()), n, "elite 铃兰 → … → {id}");
        assert_eq!(st(&game(14, &[("5_12_a", (9, 3), R), (id, (9, 4), R)], &[]).unwrap()), n, "the hidden round's prep comes after round 14");
        assert_eq!(st(&game(15, &[("5_12_a", (9, 3), R), (id, (9, 4), R)], &[]).unwrap()), 0.0, "nothing comes after the hidden round");
    }
}

/// every operator before 铃兰, elite 铃兰 (one and two tiles ahead) and 塞雷娅: the table's entry is what the board brings
#[test]
fn the_table_says_what_the_traits_say() {
    let Some(g0) = game(9, &[("5_12_a", (9, 3), R)], &[]) else { return };
    let ids: Vec<String> = g0.d.chess.iter().filter(|c| c.id.starts_with("chess_char_") && !c.is_diy).map(|c| c.id.trim_start_matches("chess_char_").to_string()).collect();
    let (mut n, mut some, mut off) = (0, [0usize; 4], 0);
    for id in &ids { for (q, (h, far)) in [("5_12_a", 1), ("5_12_b", 1), ("5_12_b", 2), ("5_17_a", 1)].iter().enumerate() {
        if id.as_str() == *h || id.starts_with("5_17") { continue; }
        let Some(g) = game(9, &[(h, (9, 3), R), (id, (9, 3 + far), R), ("1_04_a", (11, 8), R)], &["2_17_a"]) else { return };
        let all_u: Vec<u32> = g.board.v.iter().map(|x| x.1.uid).collect();
        let u: Vec<u32> = [(9, 3), (9, 3 + far)].iter().map(|k| g.board.v.iter().find(|x| x.0 == *k).unwrap().1.uid).collect();
        let t = prepsim::table(&g);
        let of = |slot: i64, a: u32, b: u32| -> f64 { t.as_array().unwrap().iter().filter(|e| e[0] == a && e[1] == slot && e[2] == b).flat_map(|e| e[3].as_object().unwrap().values().map(|v| v.as_f64().unwrap()).collect::<Vec<_>>()).sum() };
        // (青枳 looks behind her: the holder stands there when it is next to her)
        let all: f64 = of(*far as i64, u[0], u[1]) + if *far == 1 { of(-1, u[1], u[0]) } else { 0.0 } + all_u.iter().map(|x| of(0, *x, *x)).sum::<f64>();
        let v = at(&g);
        n += 1;
        if of(*far as i64, u[0], u[1]) != 0.0 { some[q] += 1; }
        // 罗比菈塔 counts her row: two in the table, what stands there on the board
        if id.starts_with("3_19") { continue; }
        if (all - v.0 - v.1).abs() > 1e-9 { off += 1; println!("OFF {h} → {id} ({far}): table {all}, board {:?} {}", v, t); }
    } }
    println!("{n} pairs, partners with layers: 铃兰 {}, elite {} / {}, 塞雷娅 {}", some[0], some[1], some[2], some[3]);
    assert!(off == 0 && some.iter().all(|x| *x > 10));
}

/// 铃兰 without a layer partner: 奥斯塔 (refreshes) and 凯瑟琳 (equipment) are worth facing, 杜林 is not; one who faces 凯瑟琳 already needs no other
#[test]
fn a_useful_partner_is_named_when_no_layers_are_to_be_had() {
    let Some(g) = game(9, &[("5_12_a", (9, 3), Dir::Up), ("3_21_a", (9, 4), R), ("1_04_a", (9, 5), R)], &[]) else { return };
    let u: Vec<u32> = g.board.v.iter().map(|x| x.1.uid).collect();
    let (now, more) = prepsim::gear(&g, &[]);
    assert!(now.is_empty() && more.len() == 1 && (more[0].0, more[0].1) == (u[0], u[1]), "{:?} {:?}", now, more);
    let (now, more) = prepsim::gear(&g, &[(u[0], u[2], vec![(1, 0)])]);
    assert!(now.is_empty() && more.is_empty(), "a layer partner keeps her busy");
    let g = game(9, &[("5_12_a", (9, 3), R), ("3_21_a", (9, 4), R), ("1_04_a", (9, 5), R)], &[]).unwrap();
    let (now, more) = prepsim::gear(&g, &[]);
    assert!(now.len() == 1 && more.is_empty());
    let g = game(15, &[("5_12_a", (9, 3), Dir::Up), ("3_21_a", (9, 4), R)], &[]).unwrap();
    assert!(prepsim::gear(&g, &[]).1.is_empty());
}
