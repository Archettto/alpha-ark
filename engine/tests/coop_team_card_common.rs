// shared by tests/coop_team_card_{on,off}.rs: the tactic card cases of tests/data/coop_ref.json (tools/coop_ref.mjs: choices.js
// applyCard in the remake, a new four-seat match per case) and the same picks on crate::coop. None when the data is missing.
use serde_json::{json, Map, Value};
use stronghold_rs::coop::{Coop, SEATS};
use stronghold_rs::data::Data;
use stronghold_rs::game::{Game, Piece};

pub fn load() -> Option<(&'static Data, Vec<Value>)> {
    if std::env::var("ECON_VERSION").is_err() { std::env::set_var("ECON_VERSION", "act3autochess@V3_1_1"); }
    let dir = stronghold_rs::data::version_dir();
    if !std::path::Path::new(&dir).exists() { eprintln!("skip: no data at {}", dir); return None; }
    let d: &'static Data = Box::leak(Box::new(Data::load(&dir, "mode_multi_abyss")));
    let r: Value = serde_json::from_str(&std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/coop_ref.json")).unwrap()).unwrap();
    Some((d, r["cards"].as_array().unwrap().clone()))
}
/// the draft's card for a cards.tactic entry (choices.js tacticCard)
pub fn card(d: &Data, id: &str) -> Value {
    let c = d.file("choices").unwrap()["cards"]["tactic"].as_array().unwrap().iter().find(|c| c["effectId"] == json!(id)).unwrap().clone();
    json!({ "kind": "tactic", "id": id, "name": c["name"], "desc": c["desc"], "tier": null, "team": c["team"] == json!(true), "tacticKind": c["kind"], "idx": 0, "family": "tactic" })
}
/// a case's match before its picks: the remake's fresh match of the same seed, the case's dead seats out
pub fn start(d: &'static Data, c: &Value) -> Coop<'static> {
    let mut m = Coop::new(d, c["seed"].as_u64().unwrap() as u32);
    for i in c["dead"].as_array().unwrap() { m.seats[i.as_u64().unwrap() as usize].alive = false; }
    m
}
pub fn picks(c: &Value) -> Vec<(usize, String)> { c["picks"].as_array().unwrap().iter().map(|p| (p[0].as_u64().unwrap() as usize, p[1].as_str().unwrap().to_string())).collect() }
/// a seat as the reference writes it
pub fn seat(g: &Game) -> Value {
    let cells = |row: &[Option<Piece>]| -> Value { row.iter().flatten().map(|p| json!([p.uid, match p.kind { stronghold_rs::game::Kind::Item => g.d.it(p.id).id.clone(), _ => g.d.ch(p.id).id.clone() }])).collect() };
    let layers: Map<String, Value> = g.layers.iter().filter(|x| x.1 != 0.0).map(|x| (g.d.bonds[x.0 as usize].id.clone(), json!(x.1 as i64))).collect();
    let effects: Vec<Value> = g.effects.iter().map(|e| json!([e["key"], e.get("counter").and_then(|x| x.as_f64()).map(|x| x as i64), e["iconKind"], e["battle"]])).collect();
    json!({ "layers": layers, "funds": g.funds as i64, "free": g.shop.free_refreshes, "hand": cells(&g.hand), "temp": cells(&g.temp), "effects": effects })
}
pub fn all_seats(m: &Coop) -> Vec<Value> { (0..SEATS).map(|i| seat(&m.seats[i])).collect() }
