// shared by tests/coop_beacon_{on,off}.rs: the 信标 scenes of tests/data/coop_ref*.json (tools/coop_ref.mjs, played in the remake) replayed
// step by step on crate::coop, each recorded state handed to `check`. None when the data is missing.
#![allow(dead_code)]
use serde_json::{json, Map, Value};
use stronghold_rs::coop::{Coop, SEATS};
use stronghold_rs::data::Data;
use stronghold_rs::game::{Dir, Kind, Phase, Piece};

pub fn load() -> Option<(&'static Data, Vec<Value>)> {
    if std::env::var("ECON_VERSION").is_err() { std::env::set_var("ECON_VERSION", "act3autochess@V3_1_1"); }
    let dir = stronghold_rs::data::version_dir();
    if !std::path::Path::new(&dir).exists() { eprintln!("skip: no data at {}", dir); return None; }
    let d: &'static Data = Box::leak(Box::new(Data::load(&dir, "mode_multi_abyss")));
    let file = if stronghold_rs::realfix::on(stronghold_rs::realfix::POOL128) { "coop_ref_pool127.json" } else { "coop_ref.json" };
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(file);
    let r: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    Some((d, r["beacon"].as_array().unwrap().clone()))
}
/// the match as the reference writes it
pub fn state(m: &mut Coop) -> Value {
    let d = m.seats[0].d;
    let name = |p: &Piece| -> Value { json!(match p.kind { Kind::Item => &d.it(p.id).id, Kind::Token => &d.token_ids[p.id as usize], _ => &d.ch(p.id).id }) };
    let cells = |row: &[Option<Piece>]| -> Value { row.iter().flatten().map(|p| json!([p.uid, name(p)])).collect() };
    let seats: Vec<Value> = (0..SEATS).map(|i| {
        let g = &m.seats[i];
        let mut board: Vec<(String, Value)> = g.board.v.iter().map(|(k, p)| { let k = format!("{},{}", k.0, k.1); (format!("{},{},", k, p.uid), json!([k, p.uid, name(p)])) }).collect();
        board.sort_by(|a, b| a.0.cmp(&b.0));
        let layers: Map<String, Value> = g.layers.iter().filter(|x| x.1 != 0.0).map(|x| (d.bonds[x.0 as usize].id.clone(), json!(x.1 as i64))).collect();
        json!({ "board": board.into_iter().map(|x| x.1).collect::<Vec<_>>(), "hand": cells(&g.hand), "temp": cells(&g.temp), "layers": layers, "funds": g.funds as i64,
            "offers": g.offers.iter().map(|o| o.slots.iter().map(|s| d.ch(s.id).id.clone()).collect::<Vec<_>>()).collect::<Vec<_>>(),
            "gifts": g.effects.iter().map(|e| json!([e["id"], e["key"], e["params"]])).collect::<Vec<_>>() })
    }).collect();
    let g = m.take(0);
    let pool = g.pool.order.iter().fold(0i32, |h, &c| h.wrapping_mul(31).wrapping_add(g.pool.left(c) as i32));
    json!({ "uidSeq": g.uid_seq, "rng": g.rng_meta.state(), "shop": g.rng_shop.state(), "pool": pool, "seats": seats })
}
/// play a scene; `check(match, step, recorded state)` after every 信标 and every round start
pub fn play(d: &'static Data, scene: &Value, mut check: impl FnMut(&mut Coop, &Value, &Value)) {
    let mut m = Coop::new(d, scene["seed"].as_u64().unwrap() as u32);
    for g in m.seats.iter_mut() { g.round = 5; g.phase = Phase::Prep; g.ready = false; }
    for s in scene["steps"].as_array().unwrap() {
        let n = |k: usize| s[k].as_u64().unwrap() as usize;
        match s[0].as_str().unwrap() {
            "chess" => { m.take(n(1)).acquire_chess(d.cid(s[2].as_str().unwrap()).unwrap(), "test", true, false).unwrap(); }
            "place" => m.take(n(1)).move_to_board(n(2) as u32, n(3) as i32, n(4) as i32, Dir::Right).unwrap(),
            "item" => { m.take(n(1)).acquire_item(d.iid(s[2].as_str().unwrap()).unwrap(), "test", false, false, true, false).unwrap(); }
            "equip" => { let ok = m.take(n(1)).equip(n(2) as u32, n(3) as u32).is_ok(); assert_eq!(json!(ok), s[4]); check(&mut m, s, &s[5]); }
            "out" => { let g = m.take(n(1)); g.alive = false; g.temp_layers = None; g.eliminate_copies(); }
            "drain" => { let c = d.cid(s[1].as_str().unwrap()).unwrap(); m.take(0).pool.take(c, n(2) as f64, false); }
            "give" => { let c = d.cid(s[1].as_str().unwrap()).unwrap(); m.take(0).pool.give(c, n(2) as f64); }
            "round" => {
                for g in m.seats.iter_mut() { g.round = n(1) as i64; g.phase = Phase::RoundStart; }
                let alive = m.alive();
                m.round_start(&alive, n(1) as i64);
                check(&mut m, s, &s[2]);
            }
            x => panic!("step {}", x),
        }
    }
}
/// the recorded state with what the two sides keep differently taken out: an eliminated seat's pieces and offers (the remake clears
/// them, the engine only returns their pool copies: nothing reads them any more)
pub fn living(m: &Coop, v: &Value) -> Value {
    let mut v = v.clone();
    for i in 0..SEATS { if !m.seats[i].alive { let gifts = v["seats"][i]["gifts"].clone(); v["seats"][i] = json!({ "gifts": gifts }); } }
    v
}
/// the first place two states differ, as a path
pub fn first_diff(a: &Value, b: &Value, at: &str) -> Option<String> {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) if x.len() == y.len() => x.iter().find_map(|(k, v)| first_diff(v, y.get(k).unwrap_or(&Value::Null), &format!("{}.{}", at, k))),
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => x.iter().zip(y).enumerate().find_map(|(k, (v, w))| first_diff(v, w, &format!("{}[{}]", at, k))),
        _ => if a == b { None } else { Some(format!("{}: engine {} remake {}", at, a, b)) },
    }
}
