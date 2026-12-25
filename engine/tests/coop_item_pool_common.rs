// shared by tests/coop_item_pool_{on,off}.rs: the equipment stock scenes of tests/data/coop_ref*.json (tools/coop_ref.mjs, played in the
// remake) replayed step by step on crate::coop, each recorded state handed to `check`. None when the data is missing.
#![allow(dead_code)]
use serde_json::{json, Value};
use stronghold_rs::coop::{Coop, SEATS};
use stronghold_rs::data::Data;
use stronghold_rs::game::{Game, Kind, Phase, Piece};

pub struct Scenes { pub d: &'static Data, pub ids: Vec<String>, pub scenes: Vec<Value> }
pub fn load() -> Option<Scenes> {
    if std::env::var("ECON_VERSION").is_err() { std::env::set_var("ECON_VERSION", "act3autochess@V3_1_1"); }
    let dir = stronghold_rs::data::version_dir();
    if !std::path::Path::new(&dir).exists() { eprintln!("skip: no data at {}", dir); return None; }
    let d: &'static Data = Box::leak(Box::new(Data::load(&dir, "mode_multi_abyss")));
    let file = if stronghold_rs::realfix::on(stronghold_rs::realfix::POOL128) { "coop_ref_pool127.json" } else { "coop_ref.json" };
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(file);
    let r: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let ids = r["stock"]["ids"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect();
    Some(Scenes { d, ids, scenes: r["stock"]["scenes"].as_array().unwrap().clone() })
}
/// a seat as the reference writes it: funds, its items by uid, its shop (null once it is out)
pub fn seat(g: &Game) -> Value {
    if !g.alive { return Value::Null; }
    let d = g.d;
    let mut items: Vec<(u32, String)> = vec![];
    for p in g.board.v.iter().map(|x| &x.1).chain(g.hand.iter().flatten()).chain(g.temp.iter().flatten()) {
        let mut see = |p: &Piece| if p.kind == Kind::Item { items.push((p.uid, d.it(p.id).id.clone())); };
        see(p); for it in &p.items { see(it); }
    }
    items.sort();
    let shop: Vec<Value> = g.shop.slots.iter().map(|s| s.as_ref().map(|s| json!([if s.kind == Kind::Item { &d.it(s.id).id } else { &d.ch(s.id).id }, s.sold])).unwrap_or(Value::Null)).collect();
    json!({ "funds": g.funds as i64, "items": items, "shop": shop })
}
/// the match after a step of seat i
pub fn state(s: &Scenes, m: &mut Coop, i: usize) -> Value {
    let k = m.alive()[0]; // a living seat: one that is out does not act, its own pieces no longer count
    let g = m.take(k);
    let left: String = s.ids.iter().map(|id| g.item_left(s.d.iid(id).unwrap()).to_string()).collect();
    let mut debt: Vec<(String, i64)> = g.item_debt.debt.iter().map(|x| (s.d.it(x.0).id.clone(), x.1)).collect();
    debt.sort();
    json!({ "uidSeq": g.uid_seq, "rng": [g.rng_shop.state(), g.rng_draft.state(), g.rng_meta.state()], "left": left, "debt": debt, "seat": seat(&m.seats[i]) })
}
/// play a scene; `check(match, step, its outcome in the engine, the recorded state)` after every step
pub fn play(s: &Scenes, scene: &Value, mut check: impl FnMut(&mut Coop, &Value, Option<Value>, &Value)) -> Coop<'static> {
    let d = s.d;
    let mut m = Coop::new(d, scene["seed"].as_u64().unwrap() as u32);
    for g in m.seats.iter_mut() { g.round = 11; g.phase = Phase::Prep; g.ready = false; g.funds = 300.0; }
    for t in scene["steps"].as_array().unwrap() {
        let n = |k: usize| t[k].as_u64().unwrap() as usize;
        let i = n(1);
        let got = match t[0].as_str().unwrap() {
            "level" => { m.take(i).shop.level = n(2) as i64; None }
            "chess" => { m.take(i).acquire_chess(d.cid(t[2].as_str().unwrap()).unwrap(), "test", true, false).unwrap(); None }
            "gain" => Some(json!(m.take(i).acquire_item(d.iid(t[2].as_str().unwrap()).unwrap(), "test", false, false, true, t[3] == json!(true)).is_some())),
            "shop" => { m.take(i).roll_shop(false); None }
            "buy" => Some(json!(m.take(i).buy(n(2)).is_ok())),
            "equip" => Some(json!(m.take(i).equip(n(2) as u32, n(3) as u32).is_ok())),
            "destroy" => Some(json!(m.take(i).destroy_item(n(2) as u32))),
            "out" => { m.eliminate(i); None }
            "draft" => Some(json!(stronghold_rs::choices::generate_draft(m.take(i), 11).unwrap().1.iter().map(|c| c["id"].clone()).collect::<Vec<_>>())),
            x => panic!("step {}", x),
        };
        let a = t.as_array().unwrap();
        check(&mut m, t, got, &a[a.len() - 1]);
    }
    m
}
pub fn ends(m: &Coop) -> Value { (0..SEATS).map(|i| seat(&m.seats[i])).collect() }
/// the first place two states differ, as a path
pub fn first_diff(a: &Value, b: &Value, at: &str) -> Option<String> {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) if x.len() == y.len() => x.iter().find_map(|(k, v)| first_diff(v, y.get(k).unwrap_or(&Value::Null), &format!("{}.{}", at, k))),
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => x.iter().zip(y).enumerate().find_map(|(k, (v, w))| first_diff(v, w, &format!("{}[{}]", at, k))),
        _ => if a == b { None } else { Some(format!("{}: engine {} remake {}", at, a, b)) },
    }
}
