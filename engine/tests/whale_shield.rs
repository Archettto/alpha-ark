//! Hidden 假想敌：鳍 (`shieldchain`, the real client, 2026-12-27): a blow that a shield takes whole (薇薇安娜's 散华) still jumps to the
//! neighbour and still builds up 神经损伤 on its target. In the web remake it brought neither; a shield with an amount already let both through.
use serde_json::json;
use std::{cell::RefCell, path::Path, rc::Rc};
use stronghold_rs::sim::{attack::InjuryEvent, defs::SimData, hooks::{Ctx, Owner}, unit::{BuffSpec, Kind}, Battle};

const WHALE: &str = "enemy_9037_aceel_2";
#[derive(Clone, Copy, PartialEq)]
enum Shield { Whole, Amount }

/// two operators side by side, the whale held in front of the first one for `secs` s, everybody topped up at every step:
/// (blows the shield took whole, times the first operator was hurt, times the second one was, the first one's 神经损伤 grew)
fn run(shield: Shield, secs: f64) -> (usize, usize, usize, bool) {
    if std::env::var_os("SH_REAL_FIXES").is_none() { std::env::set_var("SH_REAL_FIXES", "all"); }
    std::env::set_var("SH_DEV_FIXES", "all");
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("../data/simdata_v3_1_1_diy_p1.json");
    let d = Rc::new(SimData::load(file.to_str().unwrap()));
    let op = |uid: i64, col: i32| json!({"kind":"chess","chessId":"chess_char_1_04_a","uid":uid,"row":9,"col":col,"abs":true,"dir":"LEFT","skillIndex":1,"items":[]});
    let mut b = Battle::new(d, &json!({"kind":"normal","stageId":"act3autochess_m02","round":7,"template":{"routes":[]},
        "players":[{"playerId":"p","side":"L","seat":0,"units":[op(1, 4), op(2, 5)],"bonds":{},"coords":"field"}],
        "spawns":[{"time":0.5,"enemyKey":WHALE,"route":{"motion":"WALK","start":[9,0],"end":[9,9]}}]}), 1, "test");
    b.start();
    let ops: Vec<usize> = b.ally_units.iter().copied().filter(|&u| b.units[u].kind == Kind::Op).collect();
    let (front, back) = if b.units[ops[0]].uid == Some(1) { (ops[0], ops[1]) } else { (ops[1], ops[0]) };
    let (hurt, taken): (Rc<RefCell<Vec<usize>>>, Rc<RefCell<usize>>) = Default::default();
    let h = hurt.clone();
    b.on("damaged", Rc::new(move |bt: &mut Battle, c: &mut Ctx| {
        if let (Some(s), Some(t)) = (c.source, c.target) { if bt.units[s].def_id == WHALE { h.borrow_mut().push(t); } }
    }), 0.0, Owner::None, false);
    let mut s = BuffSpec::new("test:shield"); s.persist = true;
    match shield {
        Shield::Amount => s.shield = Some(1e12),
        Shield::Whole => {
            let n = taken.clone();
            s.injury_fn = Some(Rc::new(move |bt: &mut Battle, ev: &mut InjuryEvent| {
                if ev.dmg.borrow().is_attack && ev.block(bt, None) { *n.borrow_mut() += 1; }
            }));
        }
    }
    b.add_buff(front, s);
    let mut neural = false;
    while b.time < secs && !b.finished {
        if let Some(w) = b.enemies.iter().copied().find(|&e| b.units[e].def_id == WHALE) {
            let (x, y) = (b.units[front].x - 0.6, b.units[front].y);
            b.units[w].x = x; b.units[w].y = y;
        }
        for &o in &ops { let m = b.units[o].s().max_hp; b.units[o].hp = m; }
        b.step();
        neural |= b.units[front].elem.iter().any(|x| *x > 0.0);
    }
    assert_eq!(b.error_count, 0);
    let (v, n) = (hurt.borrow(), *taken.borrow());
    println!("{} {:?} {}", n, v, neural);
    (n, v.iter().filter(|&&x| x == front).count(), v.iter().filter(|&&x| x == back).count(), neural)
}

#[test]
fn a_blow_taken_whole_by_a_shield_still_jumps() {
    let (taken, _, back, neural) = run(Shield::Whole, 12.0);
    assert!(taken >= 2, "the shield took {taken} blows");
    assert_eq!(back, 2 * taken, "every blow jumps once: arts and 神经损伤 on the neighbour");
    assert!(neural, "神经损伤 on the shielded operator");
}

#[test]
fn an_amount_shield_lets_the_blow_jump_once() {
    let (_, front, back, neural) = run(Shield::Amount, 12.0);
    assert!(front >= 4 && neural, "{front}");
    assert_eq!(front, back, "the rule adds no second jump to a blow that already jumped");
}
