//! Phase 1 check: Match construction (rng streams, stage / factions / leader, bond bans, pool) vs the JS trace's setup event.
use stronghold_rs::{data::Data, pool, rng::{derive_seed, Rng}, waves};
use serde_json::Value;
fn main() {
    let dir = std::env::args().nth(1).expect("trace dir");
    let d = Data::load(&stronghold_rs::data::version_dir(), "mode_single_20");
    let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().map(|x| x == "jsonl").unwrap_or(false)).collect();
    files.sort();
    let (mut ok, mut bad) = (0, 0);
    for f in files {
        let seed: u32 = f.file_stem().unwrap().to_str().unwrap().parse().unwrap();
        let line = std::fs::read_to_string(&f).unwrap().lines().find(|l| l.contains("\"ev\":\"setup\"")).unwrap().to_string();
        let js: Value = serde_json::from_str(&line).unwrap();
        let mk = |n: &str| Rng::new(derive_seed(seed, n));
        let (mut setup_r, shop, waves_r, draft, bots, meta) = (mk("setup"), mk("shop"), mk("waves"), mk("draft"), mk("bots"), mk("meta"));
        let st = waves::setup_match_waves(&d, &mut setup_r);
        let bans = pool::draw_disabled_bonds(&d, &mut setup_r);
        let names = |v: &[u8]| v.iter().map(|b| d.bond(*b).id.clone()).collect::<Vec<_>>();
        let mine = serde_json::json!({
            "stage": st.stage_id, "factions": st.factions, "boss": st.boss_id, "hidden": st.hidden_boss_id,
            "disabled": names(&bans.drawn), "staticOff": names(&bans.static_off),
            "banned": bans.banned.iter().map(|c| d.ch(*c).id.clone()).collect::<Vec<_>>(),
            "choice": bans.choice.as_ref().map(|c| serde_json::json!({"groups": [names(&c[0]), names(&c[1])], "picked": null})),
            "rng": [setup_r.state(), shop.state(), waves_r.state(), draft.state(), bots.state(), meta.state()],
        });
        let mut diff = vec![];
        for (k, v) in mine.as_object().unwrap() { if js.get(k) != Some(v) { diff.push(format!("{}: js {} rust {}", k, js.get(k).map(|x| x.to_string()).unwrap_or_default(), v)); } }
        if diff.is_empty() { ok += 1; } else { bad += 1; println!("seed {}: {}", seed, diff.join(" | ")); }
    }
    println!("setup: {} identical, {} different", ok, bad);
}
