// 联合模拟, 2026-12-16 evening (酒馆战棋 / 麻将 ideas, crate::coop): every seat's real.coop carries the team's leader damage
// (hcDmgAll / faDmgAll, the reward's relative part), the historical opponent pool (ECON_COOP_POOL: a seat on an earlier net of its
// band, drawn by a hash of (seed, seat[, rotation]), recorded as real.coop.net), the duplicate deals (ECON_COOP_DUP: the bands rotated
// over the seats, real.coop.dup / dupSeed) and the pool-copies input (SH_POOL_FEAT: Toks.p). The pure parts run anywhere; the match
// test needs the data checkout, the simdata and models/econ-v0.3.0 (skipped without them; the env is tests/coop_capture.rs's).
use stronghold_rs::coop::{dup_bands, pool_pick, SEATS};
use stronghold_rs::env::{Cfg, Shared, PORTED_BANDS};

#[test]
fn the_pool_pick_is_a_deterministic_hash_with_the_asked_share() {
    // the same (seed, seat, rotation) always gives the same answer; p = 0 / an empty pool never pick
    for seed in [1u32, 77, 9_400_000, 70_000_123] {
        for seat in 0..SEATS {
            for rot in [None, Some(0), Some(3)] {
                assert_eq!(pool_pick(seed, seat, rot, 5, 0.5), pool_pick(seed, seat, rot, 5, 0.5));
                assert_eq!(pool_pick(seed, seat, rot, 5, 0.0), None);
                assert_eq!(pool_pick(seed, seat, rot, 0, 1.0), None);
                assert!(pool_pick(seed, seat, rot, 5, 1.0).is_some());
            }
        }
    }
    // the share of pool seats is p, the seats independent of each other, and the drawn index uniform over the pool
    let (n, p) = (20_000u32, 0.5);
    let mut hits = [0usize; SEATS]; let mut both = 0usize; let mut idx = [0usize; 4];
    for s in 0..n {
        let pk: Vec<Option<usize>> = (0..SEATS).map(|i| pool_pick(70_000_000 + s, i, None, 4, p)).collect();
        for i in 0..SEATS { if let Some(k) = pk[i] { hits[i] += 1; idx[k] += 1; } }
        if pk[0].is_some() && pk[1].is_some() { both += 1; }
    }
    for h in hits { let f = h as f64 / n as f64; assert!((f - p).abs() < 0.02, "pool share {} (p {})", f, p); }
    let fb = both as f64 / n as f64; assert!((fb - p * p).abs() < 0.02, "seats 0 and 1 both on the pool: {} (independent: {})", fb, p * p);
    let tot: usize = idx.iter().sum();
    for c in idx { let f = c as f64 / tot as f64; assert!((f - 0.25).abs() < 0.02, "pool index share {}", f); }
    // p = 0.25: a quarter
    let q = (0..n).filter(|&s| pool_pick(5_000_000 + s, 2, Some(1), 3, 0.25).is_some()).count() as f64 / n as f64;
    assert!((q - 0.25).abs() < 0.02, "p 0.25 → {}", q);
}

#[test]
fn the_duplicate_rotations_put_every_band_in_every_seat_once() {
    // without ECON_COOP_BANDS / ECON_COOP_NETS the base order is PORTED_BANDS
    let rots: Vec<Vec<String>> = (0..SEATS).map(dup_bands).collect();
    assert_eq!(rots[0], PORTED_BANDS.iter().map(|s| s.to_string()).collect::<Vec<_>>());
    for r in &rots { let mut u = r.clone(); u.sort(); u.dedup(); assert_eq!(u.len(), SEATS, "rotation {:?}: four distinct bands", r); }
    for seat in 0..SEATS {
        let mut col: Vec<&String> = rots.iter().map(|r| &r[seat]).collect(); col.sort(); col.dedup();
        assert_eq!(col.len(), SEATS, "seat {}: every band once over the rotations", seat);
    }
}

fn root() -> std::path::PathBuf { std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf() }

fn setup() -> Option<String> {
    let r = root();
    let p = |x: &str| r.join(x).to_string_lossy().replace('\\', "/");
    let net = p("models/econ-v0.3.0");
    let sp = std::env::var("SP_REPO").unwrap_or_else(|_| p("third_party/Stronghold-Protocol"));
    for f in [net.clone(), p("data/simdata_v3_1_1_diy_p1.json"), sp.clone()] {
        if !std::path::Path::new(&f).exists() { eprintln!("skip: no {}", f); return None; }
    }
    let set = |k: &str, v: &str| std::env::set_var(k, v);
    set("SP_REPO", &sp); set("ECON_VERSION", "act3autochess@V3_1_1");
    for (k, v) in [("ECON_REAL", "1"), ("ECON_PHI", "0"), ("ECON_SALT", "0"), ("ECON_NOHUNT", "1"), ("ECON_PICK_METRIC", "mean"),
        ("ECON_REAL_RW", "1"), ("ECON_COMP", "0"), ("ECON_DIY", "1"), ("ECON_MORPHFEAT", "1"), ("ECON_LINEUP14", "1"), ("ECON_POTENTIAL", "1"),
        ("ECON_CULTIVATE", "6=3,*=0"), ("ECON_GEN_MODE", "b"), ("ECON_MODE", "mode_multi_abyss"), ("ECON_DIY_TIERS", "5"), ("SH_MAP_FEAT", "1"), ("ECON_OFFER_FEAT", "1"),
        ("ECON_MERGE_FEAT", "1"), ("ECON_OFFER_WAIT", "1"), ("SH_ITEM_ROW", "1"), ("SH_NO_AUTOSELL", "1"), ("SH_OFFER_LOCK", "1"), ("ECON_NO_ITEM_SELL", "1"),
        ("SH_DEV_FIXES", "all"), ("SH_REAL_FIXES", "all"), ("SH_COCOON_FIX", "1"), ("SH_LIVE_LAYERS", "all"),
        // the switches under test: a pool of two exports for 复奏 and 阿米娅, half the seats on it; the pool-copies input
        ("ECON_COOP_POOL_P", "0.5"), ("SH_POOL_FEAT", "1"), ("SH_TOK", "1")] { set(k, v); }
    set("ECON_COOP_POOL", &format!("band_bonus={n}|{n},band_amiya={n}|{n}", n = net));
    set("ECON_DIY_POOL", &p("data/pool/diy_pool.json")); set("SH_DIY", &p("engine/diy_v3_1_1.json")); set("SH_TABLES", &p("engine/tables_v3_1_1.json"));
    set("SH_LOADOUT", &p("data/loadout_v3_1_1.json")); set("SH_SIMDATA", &p("data/simdata_v3_1_1_diy_p1.json"));
    set("SH_BOSSRULES", &p("data/bossrules_mode_multi_abyss.json")); set("SH_ENEMY_BUFFS", &p("training/econ/full/enemy_buffs_multi_abyss.json"));
    for k in ["ECON_GEN_RS", "ECON_GEN", "ECON_COOP_BANDS", "ECON_COOP_NETS", "ECON_REAL_PICK", "ECON_PICK"] { std::env::remove_var(k); }
    Some(net)
}

#[test]
fn a_duplicate_league_match_records_the_new_fields() {
    let Some(net) = setup() else { return };
    let sh: &'static Shared = Box::leak(Box::new(Shared::load_mode(Some(&net), "mode_multi_abyss")));
    let cfg = Cfg { greedy: true, phi: 0.0, no_hunt: true, hard_ban: 0.0, salt: 0.0, trace: false, teach: None, teach_battles: false, real: true, real_scale: 10.0, real_tb: false,
        pick: None, gen: None, l14: true, diy: true, band: stronghold_rs::env::DEFAULT_BAND.to_string() };
    let seed = 8_800_321u32;
    let pools = ["band_bonus", "band_amiya"];
    for rot in [0usize, 1] {
        let outs = stronghold_rs::coop::run_coop_dup(sh, &cfg, seed, Some(rot));
        assert_eq!(outs.len(), SEATS);
        let want = dup_bands(rot);
        let reals: Vec<serde_json::Value> = outs.iter().map(|o| serde_json::from_str(o.real.as_deref().unwrap()).unwrap()).collect();
        let all_hc = reals[0]["coop"]["hcDmgAll"].clone(); let all_fa = reals[0]["coop"]["faDmgAll"].clone();
        assert_eq!(all_hc.as_array().unwrap().len(), SEATS);
        for (i, (o, rl)) in outs.iter().zip(&reals).enumerate() {
            let co = &rl["coop"];
            // the duplicate deal: this rotation's band in this seat, the deal's seed
            assert_eq!(o.band, want[i], "rotation {} seat {}", rot, i);
            assert_eq!(co["dup"], serde_json::json!(rot)); assert_eq!(co["dupSeed"], serde_json::json!(seed)); assert_eq!(o.seed, seed);
            // the team's leader damage, the same in every seat, its own entry its hcDmg / faDmg
            assert_eq!(co["hcDmgAll"], all_hc); assert_eq!(co["faDmgAll"], all_fa);
            assert_eq!(co["hcDmgAll"][i], co["hcDmg"], "seat {}", i); assert_eq!(co["faDmgAll"][i], co["faDmg"], "seat {}", i);
            // the pool seat: exactly pool_pick's answer for a band with a pool, "cur" otherwise
            let n = if pools.contains(&o.band.as_str()) { 2 } else { 0 };
            let exp = match pool_pick(seed, i, Some(rot), n, 0.5) { Some(k) => format!("pool:{}", k), None => "cur".to_string() };
            assert_eq!(co["net"], serde_json::json!(exp), "rotation {} seat {} ({})", rot, i, o.band);
            // SH_POOL_FEAT: one value per token, in [0, 1]; the unit and shop tokens carry it (a shop operator still in the pool: > 0)
            let mut shop_pos = 0usize;
            for s in &o.steps {
                let t = s.tok.as_ref().expect("a step without tokens");
                assert_eq!(t.p.len(), t.n());
                for (k, &v) in t.p.iter().enumerate() {
                    assert!((0.0..=1.0).contains(&v), "pool input {}", v);
                    let ty = t.i[k * stronghold_rs::econ::tokens::TI];
                    if v != 0.0 { assert!(ty == stronghold_rs::econ::tokens::TY_UNIT || ty == stronghold_rs::econ::tokens::TY_SHOP, "pool input on token type {}", ty); }
                    if ty == stronghold_rs::econ::tokens::TY_SHOP && v > 0.0 { shop_pos += 1; }
                }
            }
            assert!(shop_pos > 0, "seat {}: no shop operator with copies left", i);
        }
        // the same match again: identical records
        if rot == 0 {
            let again: Vec<String> = stronghold_rs::coop::run_coop_dup(sh, &cfg, seed, Some(rot)).iter().map(|o| o.real.clone().unwrap()).collect();
            assert_eq!(again, outs.iter().map(|o| o.real.clone().unwrap()).collect::<Vec<_>>(), "the duplicate league match is not deterministic");
        }
    }
}
