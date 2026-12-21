// SH_COOP_ITEMPOOL unset (the default: on): one equipment stock for the four seats, as in the remake (pool.js SharedItemPool): what every living seat holds
// counts against an item's copies for all of them — in grants, shop rolls, drafts, merges —, a displayed card taken past the stock is
// owed until a copy leaves the match, and a seat that is out frees what it held.
mod coop_item_pool_common;
use coop_item_pool_common::*;
use serde_json::{json, Value};

#[test]
fn the_seats_share_the_stock_as_in_the_remake() {
    std::env::remove_var("SH_COOP_ITEMPOOL");
    std::env::remove_var("SH_COOP_BEACON"); // on too (a scene may equip a 信标: the remake draws its receiver)
    let Some(s) = load() else { return };
    let (mut steps, mut refused, mut owed) = (0, 0, 0);
    for scene in &s.scenes {
        let m = play(&s, scene, |m, t, got, want| {
            let at = format!("seed {} step {} {}", scene["seed"], steps, t.as_array().unwrap().iter().take(5).filter(|x| !x.is_object()).map(|x| x.to_string()).collect::<Vec<_>>().join(" "));
            let a = t.as_array().unwrap();
            if let Some(g) = got { assert_eq!(g, a[a.len() - 2], "{}", at); if g == json!(false) { refused += 1; } }
            let st = state(&s, m, t[1].as_u64().unwrap() as usize);
            if let Some(x) = first_diff(&st, want, "") { panic!("{}: {}", at, x); }
            m.item_check().unwrap();
            m.pool_check().unwrap();
            if st["debt"] != Value::Array(vec![]) { owed += 1; }
            steps += 1;
        });
        assert_eq!(ends(&m), scene["end"], "seed {}: the seats at the end", scene["seed"]);
    }
    eprintln!("{} scenes: {} steps, {} refused, {} with copies owed", s.scenes.len(), steps, refused, owed);
    assert!(steps >= 1000 && refused >= 30 && owed >= 50, "{} steps, {} refused, {} owed", steps, refused, owed);
}
