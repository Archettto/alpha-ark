// Summons on the board and in the 整备区 (2026-12-18, the placement model fields summons after the operators): the game's rules
// as this port has them (placement.js 0.4.1) and the layout path built on them (teach::realize_plan, serve::validate_plan).
//   - fielding a summoner grants its summons as one stack in the 整备区; summons never count toward the deploy cap
//   - a summon with a range rule stands only inside its summoner's range; when the summoner moves or turns and the summon is no
//     longer legal where it stands, it goes back to the 整备区 (its stack, else a free slot, else the overflow queue)
//   - a summon in the overflow queue is gone at the end of the prep; the next round's start grants it again
//   - benching or selling the summoner removes its summons everywhere
// Needs the data checkout (SP_REPO, else third_party/Stronghold-Protocol here or in the main checkout); skipped without it.
use stronghold_rs::data::{CId, Data};
use stronghold_rs::game::*;
use stronghold_rs::teach::{realize_plan, summon_change, summon_info, Plan};

fn data() -> Option<&'static Data> {
    static D: std::sync::OnceLock<Option<&'static Data>> = std::sync::OnceLock::new();
    *D.get_or_init(|| {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
        if std::env::var("SP_REPO").is_err() {
            let cands = [root.join("third_party/Stronghold-Protocol"), root.join("../../alpha-ark/third_party/Stronghold-Protocol"), root.join("../alpha-ark/third_party/Stronghold-Protocol")];
            match cands.iter().find(|p| p.exists()) { Some(p) => std::env::set_var("SP_REPO", p.to_string_lossy().replace('\\', "/")), None => { eprintln!("skip: no data checkout"); return None; } }
        }
        if std::env::var("ECON_VERSION").is_err() { std::env::set_var("ECON_VERSION", "act3autochess@V3_1_1"); }
        if std::env::var("SH_TABLES").is_err() { std::env::set_var("SH_TABLES", root.join("engine/tables_v3_1_1.json").to_string_lossy().replace('\\', "/")); }
        let dir = stronghold_rs::data::version_dir();
        if !std::path::Path::new(&dir).exists() { eprintln!("skip: no data at {}", dir); return None; }
        Some(Box::leak(Box::new(Data::load(&dir, "mode_single_20"))) as &'static Data)
    })
}

const WOLF_OWNER: &str = "chess_char_3_14_a";   // 1 × token_10028_vigil_wolf, inside the summoner's range
const MACH_OWNER: &str = "chess_char_3_19_a";   // 3 × token_10018_robrta_mach, no range rule
const BIRD_OWNER: &str = "chess_char_4_22_a";   // 3 × token_10003_cgbird_bird, no range rule

fn game(d: &'static Data) -> Game<'static> {
    let mut g = Game::new(d, 4242);
    g.round = 3; g.phase = Phase::Prep; g.ready = false; g.alive = true; g.bond_choice = None;
    g.deploy_cap_min = 6;
    g
}
fn cid(d: &Data, id: &str) -> CId { d.cid(id).unwrap_or_else(|| panic!("no chess {}", id)) }
fn gain(g: &mut Game<'static>, id: &str) -> u32 { let c = cid(g.d, id); g.acquire_chess(c, "test", false, true).unwrap_or_else(|| panic!("{} not gained", id)) }
fn tiles() -> Vec<Key> { let mut v = vec![]; for r in FIELD_R0..=FIELD_R1 { for c in FIELD_C0..=FIELD_C1 { v.push((r, c)); } } v }
const DIRS: [Dir; 4] = [Dir::Up, Dir::Right, Dir::Down, Dir::Left];
/// would the game take this move (tried on a copy)
fn can(g: &Game<'static>, uid: u32, k: Key, dir: Dir) -> bool { let mut c = g.clone(); c.move_to_board(uid, k.0, k.1, dir).is_ok() }
/// the first free tile that takes the piece
fn field(g: &mut Game<'static>, uid: u32) -> Key {
    for k in tiles() { if !g.board.has(k) && g.move_to_board(uid, k.0, k.1, Dir::Right).is_ok() { return k; } }
    panic!("no tile for {}", uid)
}
fn board_tokens(g: &Game, owner: u32) -> Vec<(Key, u32)> { g.board.v.iter().filter(|x| x.1.kind == Kind::Token && x.1.owner_uid == Some(owner)).map(|x| (x.0, x.1.uid)).collect() }
/// (stack uid, copies, in the overflow queue) of the owner's stacks
fn stacks(g: &Game, owner: u32) -> Vec<(u32, i64, bool)> {
    let mut v = vec![];
    for p in g.hand.iter().flatten() { if p.kind == Kind::Token && p.owner_uid == Some(owner) { v.push((p.uid, p.count.unwrap_or(1).max(1), false)); } }
    for (i, p) in g.temp.iter().enumerate() { if let Some(p) = p { if p.kind == Kind::Token && p.owner_uid == Some(owner) { v.push((p.uid, p.count.unwrap_or(1).max(1), i >= TEMP_SIZE)); } } }
    v
}
fn copies(g: &Game, owner: u32) -> i64 { board_tokens(g, owner).len() as i64 + stacks(g, owner).iter().map(|x| x.1).sum::<i64>() }
fn hand_free(g: &Game) -> usize { g.hand.iter().filter(|p| p.is_none()).count() }
/// fill the 整备区 with operators that summon nothing and do not merge (distinct ids)
fn fill_hand(g: &mut Game<'static>) {
    let d = g.d;
    let mut ids: Vec<String> = (0..d.chess.len()).map(|i| d.ch(i as CId).id.clone()).filter(|id| id.ends_with("_a") && !id.contains("diy") && d.econ().placeable_tokens(d.cid(id).unwrap()).is_empty()).collect();
    ids.sort();
    let mut it = ids.into_iter();
    while hand_free(g) > 0 {
        let id = it.next().expect("ran out of operators");
        let before = hand_free(g);
        let c = d.cid(&id).unwrap();
        if g.acquire_chess(c, "test", false, true).is_none() { continue; }
        assert!(hand_free(g) < before || hand_free(g) == 0, "{} did not take a slot", id);
    }
}

#[test]
fn fielding_a_summoner_grants_a_stack_and_summons_are_outside_the_cap() {
    let Some(d) = data() else { return };
    let mut g = game(d);
    let o = gain(&mut g, MACH_OWNER);
    assert_eq!(copies(&g, o), 0, "no summons while the summoner waits in the 整备区");
    field(&mut g, o);
    let st = stacks(&g, o);
    assert_eq!(st.len(), 1, "one stack"); assert_eq!(st[0].1, 3, "three copies"); assert!(!st[0].2, "in the 整备区");
    assert_eq!(g.deploy_count(), 1);
    // the board up to the cap with operators, then all three summons: still legal, the cap counts operators only
    let cap = g.deploy_cap();
    let d0 = g.d;
    let mut ids: Vec<String> = (0..d0.chess.len()).map(|i| d0.ch(i as CId).id.clone()).filter(|id| id.ends_with("_a") && !id.contains("diy") && d0.econ().placeable_tokens(d0.cid(id).unwrap()).is_empty()).collect();
    ids.sort();
    let mut it = ids.into_iter();
    while g.deploy_count() < cap { let u = gain(&mut g, &it.next().unwrap()); field(&mut g, u); }
    assert_eq!(g.deploy_count(), cap);
    let extra = gain(&mut g, &it.next().unwrap());
    assert!(tiles().iter().all(|&k| g.board.has(k) || !can(&g, extra, k, Dir::Right)), "an operator past the cap is refused");
    for i in 0..3 {
        let stack = stacks(&g, o).first().map(|x| x.0).expect("a copy left");
        let k = tiles().into_iter().find(|&k| !g.board.has(k) && can(&g, stack, k, Dir::Left)).expect("a tile for the summon");
        g.move_to_board(stack, k.0, k.1, Dir::Left).unwrap();
        assert_eq!(board_tokens(&g, o).len(), i + 1);
        assert_eq!(copies(&g, o), 3, "copies are conserved");
    }
    assert!(stacks(&g, o).is_empty(), "the stack is used up");
    assert_eq!(g.deploy_count(), cap, "summons do not count");
    assert_eq!(g.board.v.len() as i64, cap + 3);
    // a summon dragged back: one stack again; a second one joins it (one slot)
    let free0 = hand_free(&g);
    let bt = board_tokens(&g, o);
    let slot = g.hand.iter().position(|p| p.is_none()).unwrap();
    g.move_to_hand(bt[0].1, slot).unwrap();
    assert_eq!(hand_free(&g), free0 - 1);
    let slot = g.hand.iter().position(|p| p.is_none()).unwrap();
    g.move_to_hand(bt[1].1, slot).unwrap();
    assert_eq!(hand_free(&g), free0 - 1, "the second copy joins the stack");
    assert_eq!(stacks(&g, o), vec![(stacks(&g, o)[0].0, 2, false)]);
    assert_eq!(copies(&g, o), 3);
}

#[test]
fn a_ranged_summon_follows_its_summoners_range() {
    let Some(d) = data() else { return };
    let mut g = game(d);
    let o = gain(&mut g, WOLF_OWNER);
    // a summoner tile / facing from which the wolf has tiles inside the range and class-legal tiles outside it
    let mut found = None;
    'a: for k in tiles() {
        for dir in DIRS {
            if !can(&g, o, k, dir) { continue; }
            let mut c = g.clone();
            c.move_to_board(o, k.0, k.1, dir).unwrap();
            let su = stacks(&c, o)[0].0;
            let inside: Vec<Key> = tiles().into_iter().filter(|&t| !c.board.has(t) && can(&c, su, t, Dir::Right)).collect();
            if !inside.is_empty() && inside.len() < 8 { found = Some((k, dir, inside)); break 'a; }
        }
    }
    let (ok, odir, inside) = found.expect("a summoner placement with a bounded range");
    g.move_to_board(o, ok.0, ok.1, odir).unwrap();
    let su = stacks(&g, o)[0].0;
    assert_eq!(stacks(&g, o)[0].1, 1);
    // outside the range: refused, whatever the facing
    let mut refused = 0;
    for t in tiles() {
        if g.board.has(t) || inside.contains(&t) { continue; }
        assert!(DIRS.iter().all(|&dd| !can(&g, su, t, dd)), "the wolf at {:?} is outside the range", t); refused += 1;
    }
    assert!(refused > 0);
    // inside: taken; the piece keeps its uid (a single copy leaves the 整备区 whole)
    let w = inside[0];
    g.move_to_board(su, w.0, w.1, Dir::Right).unwrap();
    assert_eq!(board_tokens(&g, o), vec![(w, su)]);
    assert!(stacks(&g, o).is_empty());
    // every summoner move / turn: the wolf either still stands (it is legal there) or is back in the 整备区 — never lost
    let (mut stays, mut returns) = (0, 0);
    for k in tiles() {
        for dir in DIRS {
            if (k == ok && dir == odir) || (g.board.has(k) && k != ok) { continue; }
            let mut c = g.clone();
            if c.move_to_board(o, k.0, k.1, dir).is_err() { continue; }
            assert_eq!(copies(&c, o), 1, "summoner to {:?} {:?}: the wolf is conserved", k, dir);
            let on = board_tokens(&c, o);
            if on.is_empty() {
                returns += 1;
                assert_eq!(stacks(&c, o).len(), 1); assert!(!stacks(&c, o)[0].2, "a free 整备区 slot takes it");
                // it was not legal where it stood: the game refuses to put it back there
                let s2 = stacks(&c, o)[0].0;
                assert!(DIRS.iter().all(|&dd| !can(&c, s2, w, dd)), "summoner to {:?} {:?}: the wolf was lifted from a legal tile", k, dir);
            } else {
                stays += 1;
                assert_eq!(on[0].0, w, "the wolf does not move by itself");
            }
        }
    }
    assert!(stays > 0 && returns > 0, "both outcomes occur (stays {}, returns {})", stays, returns);
}

#[test]
fn a_full_bench_sends_a_lifted_summon_to_the_overflow_and_it_is_gone_at_the_prep_end() {
    let Some(d) = data() else { return };
    let mut g = game(d);
    let o = gain(&mut g, WOLF_OWNER);
    let ok = field(&mut g, o);
    let su = stacks(&g, o)[0].0;
    let w = tiles().into_iter().find(|&t| !g.board.has(t) && can(&g, su, t, Dir::Right)).expect("a tile in range");
    g.move_to_board(su, w.0, w.1, Dir::Right).unwrap();
    fill_hand(&mut g);
    assert_eq!(hand_free(&g), 0);
    // the player cannot drag it into a full 整备区
    assert!(g.clone().move_to_hand(su, 0).is_err(), "a full 整备区 refuses the summon");
    // a summoner move that leaves the wolf out of range
    let mut moved = None;
    'a: for k in tiles() { for dir in DIRS {
        if k == ok || g.board.has(k) { continue; }
        let mut c = g.clone();
        if c.move_to_board(o, k.0, k.1, dir).is_ok() && board_tokens(&c, o).is_empty() { moved = Some((k, dir)); break 'a; }
    } }
    let (k, dir) = moved.expect("a move that breaks the range");
    g.move_to_board(o, k.0, k.1, dir).unwrap();
    assert!(board_tokens(&g, o).is_empty());
    assert_eq!(stacks(&g, o), vec![(su, 1, true)], "the wolf waits in the overflow queue");
    assert_eq!(copies(&g, o), 1);
    // it can still be fielded from there, in range
    let back = tiles().into_iter().find(|&t| !g.board.has(t) && can(&g, su, t, Dir::Right));
    assert!(back.is_some(), "the overflow summon can be fielded");
    // left there, it is gone when the prep ends …
    g.resolve_stash();
    assert_eq!(copies(&g, o), 0, "an overflow summon is dropped at the end of the prep");
    assert!(g.find(o).is_some(), "its summoner stays");
    // … and granted again at the next round's start (with the 整备区 still full: the overflow again)
    g.grant_tokens_for(o);
    assert_eq!(copies(&g, o), 1);
    assert!(stacks(&g, o)[0].2);
    // a turn, unlike a move, is refused when the lifted summon has nowhere in the 整备区 to go
    let mut h = game(d);
    let o2 = gain(&mut h, WOLF_OWNER);
    let k2 = field(&mut h, o2);
    let s2 = stacks(&h, o2)[0].0;
    let w2 = tiles().into_iter().find(|&t| !h.board.has(t) && can(&h, s2, t, Dir::Right)).unwrap();
    h.move_to_board(s2, w2.0, w2.1, Dir::Right).unwrap();
    let turn = DIRS.into_iter().find(|&dd| { let mut c = h.clone(); c.move_to_board(o2, k2.0, k2.1, dd).is_ok() && board_tokens(&c, o2).is_empty() });
    if let Some(dd) = turn {
        fill_hand(&mut h);
        assert!(h.clone().move_to_board(o2, k2.0, k2.1, dd).is_err(), "a turn that would lift the summon into a full 整备区 is refused");
    }
}

#[test]
fn benching_or_selling_the_summoner_removes_its_summons() {
    let Some(d) = data() else { return };
    for sell in [false, true] {
        let mut g = game(d);
        let o = gain(&mut g, BIRD_OWNER);
        field(&mut g, o);
        let st = stacks(&g, o)[0].0;
        let k = tiles().into_iter().find(|&t| !g.board.has(t) && can(&g, st, t, Dir::Right)).unwrap();
        g.move_to_board(st, k.0, k.1, Dir::Right).unwrap();
        assert_eq!(board_tokens(&g, o).len(), 1); assert_eq!(copies(&g, o), 3);
        if sell { g.sell(o).unwrap(); } else { let i = g.hand.iter().position(|p| p.is_none()).unwrap(); g.move_to_hand(o, i).unwrap(); }
        assert_eq!(copies(&g, o), 0, "sell {}: the summons go with the summoner", sell);
        assert!(g.board.v.iter().all(|x| x.1.kind != Kind::Token));
        if !sell {
            // fielded again: a fresh full stack
            field(&mut g, o);
            assert_eq!(stacks(&g, o).iter().map(|x| x.1).sum::<i64>(), 3);
        }
    }
}

/// a board with a ranged-rule summoner (its wolf on the board) and a three-copy summoner (one bird on the board, two waiting)
fn two_summoners(d: &'static Data) -> (Game<'static>, u32, u32) {
    let mut g = game(d);
    let a = gain(&mut g, WOLF_OWNER); field(&mut g, a);
    let b = gain(&mut g, BIRD_OWNER); field(&mut g, b);
    let sa = stacks(&g, a)[0].0;
    let w = tiles().into_iter().find(|&t| !g.board.has(t) && can(&g, sa, t, Dir::Right)).unwrap();
    g.move_to_board(sa, w.0, w.1, Dir::Right).unwrap();
    let sb = stacks(&g, b)[0].0;
    let k = tiles().into_iter().find(|&t| !g.board.has(t) && can(&g, sb, t, Dir::Right)).unwrap();
    g.move_to_board(sb, k.0, k.1, Dir::Right).unwrap();
    (g, a, b)
}
fn plan_of(g: &Game) -> Plan { g.board.v.iter().map(|(k, p)| (p.uid, *k, p.dir.unwrap_or(Dir::Right))).collect() }

#[test]
fn a_layout_fields_and_returns_summons_with_the_games_moves() {
    let Some(d) = data() else { return };
    let (g, a, b) = two_summoners(d);
    let start = plan_of(&g);
    assert!(!summon_change(&g, &start), "the board itself is a plain plan");
    let info = summon_info(&g);
    assert_eq!(info.as_array().unwrap().len(), 3, "two board summons and the birds' stack: {}", info);
    let wolf = board_tokens(&g, a)[0];
    let bird = board_tokens(&g, b)[0];
    let bstack = stacks(&g, b)[0];
    assert_eq!(bstack.1, 2);
    let ops: Plan = start.iter().filter(|x| x.0 == a || x.0 == b).cloned().collect();

    // 1. the operators alone: both board summons go back to their stacks
    let mut c = g.clone();
    assert!(summon_change(&c, &ops));
    let out = realize_plan(&mut c, &ops).expect("operators only");
    assert_eq!(out.len(), 2);
    assert!(c.board.v.iter().all(|x| x.1.kind == Kind::Chess));
    assert_eq!(copies(&c, a), 1); assert_eq!(copies(&c, b), 3);
    assert_eq!(stacks(&c, b).iter().map(|x| x.1).sum::<i64>(), 3);

    // 2. every copy fielded: the board summons where they stood, the two waiting birds on two more tiles
    let mut free: Vec<Key> = tiles().into_iter().filter(|&t| !g.board.has(t) && can(&g, bstack.0, t, Dir::Up)).collect();
    assert!(free.len() >= 2);
    let (t1, t2) = (free.remove(0), free.remove(0));
    let mut full = start.clone();
    full.push((bstack.0, t1, Dir::Up)); full.push((bstack.0, t2, Dir::Left));
    let mut c = g.clone();
    let out = realize_plan(&mut c, &full).expect("every copy");
    assert_eq!(out.len(), 6);
    assert_eq!(board_tokens(&c, b).len(), 3); assert_eq!(board_tokens(&c, a).len(), 1);
    assert!(stacks(&c, b).is_empty() && stacks(&c, a).is_empty());
    assert_eq!(c.deploy_count(), 2, "summons are outside the cap");
    for (k, dd) in [(t1, Dir::Up), (t2, Dir::Left), (bird.0, Dir::Right), (wolf.0, Dir::Right)] {
        let p = c.board.get(k).expect("a summon on its tile");
        assert_eq!(p.kind, Kind::Token); assert_eq!(p.dir, Some(dd));
    }
    // the result is a plain plan of the new board
    assert!(!summon_change(&c, &out));

    // 3. a third waiting copy does not exist
    let mut bad = full.clone();
    let t3 = free.remove(0);
    bad.push((bstack.0, t3, Dir::Up));
    assert!(realize_plan(&mut g.clone(), &bad).is_err(), "more copies than the stack holds");

    // 4. the summoner moved so that the wolf's old tile is out of range: naming the old tile fails, a tile in the new range works
    let mut tried = false;
    'a: for k in tiles() { for dir in DIRS {
        if g.board.has(k) { continue; }
        let mut c = g.clone();
        if c.move_to_board(a, k.0, k.1, dir).is_err() || !board_tokens(&c, a).is_empty() { continue; }
        // c: the summoner at (k, dir), the wolf back in its stack
        let s2 = stacks(&c, a)[0].0;
        let Some(nw) = tiles().into_iter().find(|&t| !c.board.has(t) && can(&c, s2, t, Dir::Down)) else { continue };
        let mut p: Plan = ops.iter().map(|x| if x.0 == a { (a, k, dir) } else { *x }).collect();
        p.push((bird.1, bird.0, Dir::Right));
        let mut old = p.clone(); old.push((wolf.1, wolf.0, Dir::Right));
        assert!(realize_plan(&mut g.clone(), &old).is_err(), "the wolf outside the moved summoner's range");
        let mut new = p.clone(); new.push((wolf.1, nw, Dir::Down));
        let mut c2 = g.clone();
        realize_plan(&mut c2, &new).expect("the wolf inside the moved summoner's range");
        assert_eq!(board_tokens(&c2, a).iter().map(|x| x.0).collect::<Vec<_>>(), vec![nw]);
        tried = true; break 'a;
    } }
    assert!(tried, "no summoner move with a reachable wolf tile");

    // 5. a full 整备区: the lifted summons pass through the overflow queue and still reach their tiles; one left out is in the
    //    overflow afterwards and gone at the prep end
    let mut h = g.clone();
    fill_hand(&mut h);
    assert_eq!(hand_free(&h), 0);
    let mut c = h.clone();
    let mut moved = start.clone();
    for x in moved.iter_mut() { if x.0 == bird.1 { x.1 = t1; x.2 = Dir::Left; } }
    moved.push((bstack.0, t2, Dir::Up));
    realize_plan(&mut c, &moved).expect("a full 整备区 does not stop the layout");
    assert_eq!(board_tokens(&c, b).len(), 2); assert_eq!(copies(&c, b), 3); assert_eq!(copies(&c, a), 1);
    let mut c = h.clone();
    let no_wolf: Plan = start.iter().filter(|x| x.0 != wolf.1).cloned().collect();
    realize_plan(&mut c, &no_wolf).expect("the wolf left out");
    assert_eq!(stacks(&c, a), vec![(stacks(&c, a)[0].0, 1, true)], "with a full 整备区 the returned wolf is in the overflow");
    c.resolve_stash();
    assert_eq!(copies(&c, a), 0);
}

#[test]
fn the_evaluators_check_takes_summon_rows() {
    let Some(d) = data() else { return };
    let (mut g, a, b) = two_summoners(d);
    let js = |p: &Plan| stronghold_rs::teach::plan_out(p);
    let start = plan_of(&g);
    let wolf = board_tokens(&g, a)[0];
    let bstack = stacks(&g, b)[0];
    let v = |g: &mut Game<'static>, p: &Plan| stronghold_rs::serve::validate_plan(g, &js(p));
    assert!(v(&mut g, &start).is_ok(), "the board");
    // an operator left out: refused; a summon left out: fine
    let no_op: Plan = start.iter().filter(|x| x.0 != a).cloned().collect();
    assert!(v(&mut g, &no_op).is_err());
    let no_wolf: Plan = start.iter().filter(|x| x.0 != wolf.1).cloned().collect();
    assert!(v(&mut g, &no_wolf).is_ok());
    // stack rows: up to its copies, on free tiles the game allows
    let free: Vec<Key> = tiles().into_iter().filter(|&t| !g.board.has(t) && can(&g, bstack.0, t, Dir::Up)).collect();
    let mut p = start.clone(); p.push((bstack.0, free[0], Dir::Up));
    assert!(v(&mut g, &p).is_ok());
    p.push((bstack.0, free[1], Dir::Up));
    assert!(v(&mut g, &p).is_ok());
    p.push((bstack.0, free[2], Dir::Up));
    assert!(v(&mut g, &p).unwrap_err().contains("copies"));
    // a tile taken twice, a board summon named twice
    let mut p = start.clone(); p.push((bstack.0, wolf.0, Dir::Up));
    assert!(v(&mut g, &p).unwrap_err().contains("twice"));
    let mut p = start.clone(); p.push((wolf.1, free[0], Dir::Up));
    assert!(v(&mut g, &p).unwrap_err().contains("twice"));
    // the wolf outside its summoner's range
    let far: Vec<Key> = tiles().into_iter().filter(|&t| !g.board.has(t) && { let mut c = g.clone(); let i = c.hand.iter().position(|p| p.is_none()).unwrap(); c.move_to_hand(wolf.1, i).unwrap(); let s = stacks(&c, a)[0].0; !can(&c, s, t, Dir::Right) }).collect();
    if let Some(&t) = far.first() {
        let p: Plan = start.iter().map(|x| if x.0 == wolf.1 { (wolf.1, t, Dir::Right) } else { *x }).collect();
        assert!(v(&mut g, &p).is_err(), "the wolf at {:?}", t);
    }
    // the state itself is untouched by the checks
    assert_eq!(plan_of(&g), start);
}

/// a 射击台 takes operators only: no summon may be moved there, whatever its position class; the other tiles stay as they were
#[test]
fn no_summon_stands_on_a_platform() {
    let Some(d) = data() else { return };
    let stages: Vec<String> = d.file("stages").unwrap().as_object().unwrap().iter().filter(|(_, s)| s["active"] == serde_json::json!(true)).map(|(k, _)| k.clone()).collect();
    let mut seen = 0;
    for st in stages {
        let off = stronghold_rs::board::no_summon(d, Some(&st), "normal");
        let map = stronghold_rs::board::build_deploy_map(d, Some(&st), "normal");
        for k in off.iter() { assert!(map.contains(&(*k, false)), "{st} {k:?}: a platform is a ranged tile of the map"); }
        if off.is_empty() { continue; }
        let mut g = game(d);
        g.setup.stage_id = Some(st.clone()); g.stage_id = Some(st.clone());
        let u = gain(&mut g, MACH_OWNER);
        let k = map.iter().map(|x| x.0).find(|&k| !off.contains(&k) && can(&g, u, k, Dir::Right)).unwrap();
        g.move_to_board(u, k.0, k.1, Dir::Right).unwrap();
        let s = stacks(&g, u)[0].0;
        for k in off.iter() { assert!(!DIRS.iter().any(|&f| can(&g, s, *k, f)), "{st} {k:?}: a summon went onto a platform"); seen += 1; }
        assert!(map.iter().any(|x| !off.contains(&x.0) && can(&g, s, x.0, Dir::Right)), "{st}: no tile left for the summon");
        // the placement model is told
        let mut h = g.clone();
        h.wave = Some(stronghold_rs::waves::build_normal_wave(d, &h.setup, h.round));
        let w = stronghold_rs::teach::prep_wave(&h).0;
        let mut told: Vec<String> = stronghold_rs::teach::state_of(&mut h, &w, false)["noSummon"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect();
        let mut want: Vec<String> = off.iter().map(|k| key_str(*k)).collect();
        told.sort(); want.sort();
        assert_eq!(told, want, "{st}");
    }
    assert!(seen > 0, "no active stage has a platform");
}
