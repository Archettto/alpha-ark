//! Drop-in for stronghold-rl/econ/full/env_full.mjs in policy mode: same arguments, same environment variables, same
//! output files (games.json + obs.f16, a.i16, logp.f32, value.f32, round.i16, phi.f32, kc.i32, ct.u8, cA.u16, cB.u16,
//! cI.u16, cY.u8, cd.f16) and the same summary line on stdout.
//!   sh_env <out_dir> policy <games> <seed0> <net> [greedy=0] [jobs]
//! Env: ECON_PHI (0.5), ECON_HARDBAN (0), ECON_NOHUNT (1), ECON_SALT (0), ECON_REAL (0) + ECON_REAL_SCALE (10). The forward is the exact one (env_full
//! ECON_FASTFWD=0/1; ECON_FASTFWD=2's lookup tables differ from it at float-rounding level).
//! SH_FWD32=1: the model forward accumulates in f32 (register block 64) instead of f64 — about 1.4x faster forward on the
//! Mac, but no longer bit-identical to env_full (rounding-level logit differences; a rare game takes another action late);
//! leave it off for the JS comparisons. SH_TPROF=1: time per part (rehearsals, forward, live final field) on stderr.
//! Games are written in seed order (env_full writes them in worker completion order; tools/cmp_out.mjs compares per seed).
//! 联合模拟 (ECON_MODE=mode_multi_*): one games[] entry per seat; ECON_COOP_DUP=1 plays game index g as rotation g % 4 of the deal on
//! seed seed0 + g / 4 (crate::coop::dup_bands; `seed` is the deal's); ECON_COOP_POOL marks a seat on a pool net `"frozen": true`;
//! SH_POOL_FEAT=1 with SH_TOK=1 adds tp.f16 (the pool-copies input per token, tok.json "pool": 1).
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;
use half::f16;
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use stronghold_rs::env::{run_game, Cfg, GameOut, Shared};
use stronghold_rs::jsmath::{fixed_num, num_to_string};

const FILES: [&str; 13] = ["obs.f16", "a.i16", "logp.f32", "value.f32", "round.i16", "phi.f32", "kc.i32", "ct.u8", "cA.u16", "cB.u16", "cI.u16", "cY.u8", "cd.f16"];

fn env_num(k: &str, d: f64) -> f64 {
    match std::env::var(k) { Ok(s) if !s.is_empty() => stronghold_rs::jsv::str_to_number(&s), _ => d }
}
fn js(v: f64) -> String { num_to_string(v) }
fn jstr(s: &str) -> String { serde_json::to_string(s).unwrap() }

/// one game's arrays (little-endian bytes per file)
fn arrays(o: &GameOut, bufs: &mut [Vec<u8>; 13]) {
    for s in &o.steps {
        for &x in &s.obs { bufs[0].extend_from_slice(&f16::from_f32(x).to_le_bytes()); }
        bufs[1].extend_from_slice(&s.a.to_le_bytes());
        bufs[2].extend_from_slice(&s.logp.to_le_bytes());
        bufs[3].extend_from_slice(&s.value.to_le_bytes());
        bufs[4].extend_from_slice(&s.round.to_le_bytes());
        bufs[5].extend_from_slice(&s.phi.to_le_bytes());
        bufs[6].extend_from_slice(&(s.cands.len() as i32).to_le_bytes());
        for c in &s.cands {
            bufs[7].push(c.t);
            bufs[8].extend_from_slice(&c.a.to_le_bytes());
            bufs[9].extend_from_slice(&c.b.to_le_bytes());
            bufs[10].extend_from_slice(&c.i.to_le_bytes());
            bufs[11].push(c.y);
            for &x in c.dyv() { bufs[12].extend_from_slice(&f16::from_f32(x).to_le_bytes()); }
        }
    }
}

/// SH_TOK=1: tokens per step (tn.u8), the tokens' int and float columns (ti.i16, tf.f16), per candidate two pointers
/// (cp.i16) and the policy's logit (lg.f32) — crate::econ::tokens
const TOK_FILES: [&str; 5] = ["tn.u8", "ti.i16", "tf.f16", "cp.i16", "lg.f32"];
fn tok_arrays(o: &GameOut, bufs: &mut [Vec<u8>; 5]) {
    for s in &o.steps {
        let t = s.tok.as_ref().expect("SH_TOK: a step without tokens");
        assert!(t.n() < 256 && t.ptr.len() == s.cands.len() && s.lg.len() == s.cands.len());
        bufs[0].push(t.n() as u8);
        for &x in &t.i { bufs[1].extend_from_slice(&x.to_le_bytes()); }
        for &x in &t.f { bufs[2].extend_from_slice(&f16::from_f32(x).to_le_bytes()); }
        for p in &t.ptr { bufs[3].extend_from_slice(&p[0].to_le_bytes()); bufs[3].extend_from_slice(&p[1].to_le_bytes()); }
        for &x in &s.lg { bufs[4].extend_from_slice(&x.to_le_bytes()); }
    }
}

/// 联合模拟 with SH_TOK=1: the acting seat's teammates per step (crate::econ::team) — tmu.i16 (TM_N × TM_UNITS × TM_UI per step)
/// and tmf.f16 (TM_N × TM_F per step); written only for co-op runs (solo output files are unchanged)
const TEAM_FILES: [&str; 2] = ["tmu.i16", "tmf.f16"];
fn team_arrays(o: &GameOut, bufs: &mut [Vec<u8>; 2]) {
    use stronghold_rs::econ::team::{TM_F, TM_N, TM_UI, TM_UNITS};
    for s in &o.steps {
        let t = s.tok.as_ref().and_then(|t| t.tm.as_ref()).expect("co-op SH_TOK: a step without the team input");
        assert!(t.u.len() == TM_N * TM_UNITS * TM_UI && t.f.len() == TM_N * TM_F);
        for &x in &t.u { bufs[0].extend_from_slice(&x.to_le_bytes()); }
        for &x in &t.f { bufs[1].extend_from_slice(&f16::from_f32(x).to_le_bytes()); }
    }
}

/// max |Δlogit|, |Δvalue| of the Rust forward against the reference lines {ti, tf, ptr, cands: [[t, a, b, i, y, dyn…]], lg, v, and the
/// team input tmu / tmf when the line has it (co-op steps)}
fn attn_check(net: &str, file: &str) {
    use stronghold_rs::econ::cands::{Act, Cand, DYN_MAX};
    let n = stronghold_rs::econ::attn::AttnNet::load(net);
    let mut w = stronghold_rs::econ::attn::AttnWork::default();
    let (mut dl, mut dv, mut steps, mut cands_n) = (0f64, 0f64, 0usize, 0usize);
    let t0 = std::time::Instant::now();
    let mut ft = 0f64;
    for line in std::fs::read_to_string(file).unwrap().lines() {
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        let ti: Vec<i16> = v["ti"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i16).collect();
        let tf: Vec<f32> = v["tf"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
        let ptr: Vec<[i16; 2]> = v["ptr"].as_array().unwrap().iter().map(|p| [p[0].as_i64().unwrap() as i16, p[1].as_i64().unwrap() as i16]).collect();
        let cands: Vec<Cand> = v["cands"].as_array().unwrap().iter().map(|c| {
            let c = c.as_array().unwrap();
            let mut dy = [0f32; DYN_MAX];
            for (k, x) in c[5..].iter().enumerate() { dy[k] = x.as_f64().unwrap() as f32; }
            Cand { t: c[0].as_u64().unwrap() as u8, a: c[1].as_u64().unwrap() as u16, b: c[2].as_u64().unwrap() as u16, i: c[3].as_u64().unwrap() as u16, y: c[4].as_u64().unwrap() as u8, dy, act: Act::End }
        }).collect();
        let tm = v.get("tmu").filter(|x| x.is_array()).map(|u| stronghold_rs::econ::team::Team {
            u: u.as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i16).collect(),
            f: v["tmf"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect(), held: vec![] });
        let t1 = std::time::Instant::now();
        let tp: Option<Vec<f32>> = v.get("tp").filter(|x| x.is_array()).map(|a| a.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect());
        let ly: Option<Vec<f32>> = v.get("ly").filter(|x| x.is_array()).map(|a| a.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect());
        let (lg, val) = n.forward(&mut w, &ti, &tf, &ptr, &cands, tm.as_ref(), tp.as_deref(), ly.as_deref());
        ft += t1.elapsed().as_secs_f64();
        for (a, b) in lg.iter().zip(v["lg"].as_array().unwrap()) { dl = dl.max((*a as f64 - b.as_f64().unwrap()).abs()); }
        dv = dv.max((val as f64 - v["v"].as_f64().unwrap()).abs());
        steps += 1; cands_n += cands.len();
    }
    println!("{{\"steps\":{},\"cands\":{},\"max_dlogit\":{:.3e},\"max_dvalue\":{:.3e},\"fwd_ms\":{:.3},\"sec\":{:.1}}}", steps, cands_n, dl, dv, 1000.0 * ft / steps.max(1) as f64, t0.elapsed().as_secs_f64());
}

struct Row { json: String, ok: bool, r: f64, dmg: f64, surv: f64, real: Option<serde_json::Value>, diy: Option<serde_json::Value> }

/// JSON.stringify of the diy record (its numbers are integers: serde's own output matches)
fn diy_json(v: &serde_json::Value) -> String { v.to_string() }

/// env_full's games[] entry (key order and number formatting of JSON.stringify)
/// 联合模拟 with ECON_COOP_POOL: whether this seat played a pool net (real.coop.net "pool:<i>"), as game_json's "frozen"
fn seat_frozen(o: &GameOut) -> bool {
    o.real.as_deref().and_then(|r| serde_json::from_str::<serde_json::Value>(r).ok())
        .and_then(|v| v.get("coop").and_then(|c| c.get("net")).and_then(|x| x.as_str()).map(|s| s.starts_with("pool:"))).unwrap_or(false)
}
fn game_json(o: &GameOut, start: usize, kstart: usize, n: usize, k: usize) -> Row {
    let scores = &o.scores;
    let late_pen = scores.iter().filter(|s| s.0 >= 8 && s.0 <= 13).fold(0.0, |a, s| a + s.4);
    // TEACH: R and final over the scored rounds up to the leader round (env_full.mjs scoredR)
    let fin = match o.score_cut { Some(cut) => scores.iter().filter(|s| s.0 <= cut).last(), None => scores.last() };
    let total = fin.map(|s| s.1).unwrap_or(0.0);
    let r = o.r_real.unwrap_or(total - late_pen);
    let final_s = match fin {
        Some(s) => format!("{{\"r\":{},\"total\":{},\"dmg\":{},\"surv\":{},\"pen\":{}}}", s.0, js(s.1), js(s.2), js(s.3), js(s.4)),
        None => "{\"total\":0}".to_string(),
    };
    let err = match &o.err { Some(e) => jstr(e), None => "null".into() };
    let sc = scores.iter().map(|s| format!("[{},{},{},{},{}]", s.0, js(fixed_num(s.1, 3)), js(fixed_num(s.2, 3)), js(fixed_num(s.3, 3)), js(fixed_num(s.4, 2)))).collect::<Vec<_>>().join(",");
    // ECON_DIY: `diy` last (env_full `diy: r.diy`, absent without ECON_DIY)
    let diy = o.diy.as_ref().map(|v| format!(",\"diy\":{}", diy_json(v))).unwrap_or_default();
    // SH_HC_BRANCH: n / k cover the game's own path (trunk + its hidden core); `br` places the trunk and the extra branches, whose
    // steps follow (start / kstart absolute, as the games')
    let kof = |a: usize, b: usize| -> usize { o.steps[a..b].iter().map(|s| s.cands.len()).sum() };
    let (n, k, br) = match &o.branches {
        Some(b) if n > 0 => {
            let x = b.extra.iter().map(|e| format!("{{\"hc\":{},\"w\":{},\"start\":{},\"kstart\":{},\"n\":{},\"k\":{},\"real\":{}}}", jstr(&e.hc), js(e.w), start + e.start, kstart + kof(0, e.start), e.n, kof(e.start, e.start + e.n), e.real)).collect::<Vec<_>>().join(",");
            (b.prim_n, kof(0, b.prim_n), format!(",\"br\":{{\"nT\":{},\"hc0\":{},\"w0\":{},\"x\":[{}]}}", b.trunk_n, jstr(&b.hc0), js(b.w0), x))
        }
        _ => (n, k, String::new()),
    };
    let real: Option<serde_json::Value> = o.real.as_deref().map(|x| serde_json::from_str(x).unwrap());
    // 联合模拟 with ECON_COOP_POOL: a seat played by a pool net (real.coop.net "pool:<i>") is marked "frozen" (the trainer's band update skips it)
    let frozen = if real.as_ref().and_then(|v| v.get("coop")).and_then(|c| c.get("net")).and_then(|x| x.as_str()).map(|s| s.starts_with("pool:")).unwrap_or(false) { ",\"frozen\":true" } else { "" };
    let json = format!("{{\"fin\":{},\"real\":{},\"seed\":{},\"hardBan\":{},\"start\":{},\"kstart\":{},\"n\":{},\"k\":{},\"R\":{},\"final\":{},\"latePen\":{},\"band\":{},\"rounds\":{},\"err\":{},\"injected\":{{\"bounty\":{}}},\"scores\":[{}]{}{}{}}}",
        o.fin.as_deref().unwrap_or("null"), o.real.as_deref().unwrap_or("null"), o.seed, o.hard_ban, start, kstart, n, k, js(r), final_s, js(late_pen), jstr(&o.band), o.rounds, err, js(o.bounty), sc, diy, br, frozen);
    Row { json, ok: o.err.is_none(), r, dmg: fin.map(|s| s.2).unwrap_or(0.0), surv: fin.map(|s| s.3).unwrap_or(0.0), real, diy: o.diy.clone() }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // sh_env prepfin <economy net> <placement model> <layer table>, or <economy net> [leader placement model] [normal placement model] [layer table]: the end of a
    // prep for a front end, JSON lines on stdin / stdout (src/prepjson.rs). A file not named, or named "", is the environment's (ECON_GEN_RS, ECON_GEN_RS_NORMAL, ECON_STAKE_TAB); the switches the net needs
    // are set unless the environment has them (prepfin::setup)
    if args.first().map(|s| s == "prepfin").unwrap_or(false) {
        if args.len() < 2 { eprintln!("usage: sh_env prepfin <economy net> <placement model> <layer table>\n       sh_env prepfin <economy net> [leader placement model] [normal placement model] [layer table]"); std::process::exit(2); }
        let at = |i: usize| args.get(i).map(|s| s.as_str()).unwrap_or("");
        // three files: one placement model for the leader rounds and the normal rounds
        let (normal, table) = if args.len() == 4 { (at(2), at(3)) } else { (at(3), at(4)) };
        stronghold_rs::prepfin::setup(at(1), at(2), normal, table);
        let net = args[1].clone();
        std::thread::Builder::new().stack_size(64 << 20).spawn(move || stronghold_rs::prepjson::serve(&net)).unwrap().join().unwrap();
        return;
    }
    // sh_env serve [threads] [cap]: the placement generator's layout evaluator (src/serve.rs)
    if args.first().map(|s| s == "serve").unwrap_or(false) {
        let envn = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok());
        let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let threads = args.get(1).and_then(|v| v.parse().ok()).or_else(|| envn("SH_SERVE_THREADS")).unwrap_or(1.max(cpus.saturating_sub(4)));
        let cap = args.get(2).and_then(|v| v.parse().ok()).or_else(|| envn("SH_SERVE_CAP")).unwrap_or(4000);
        stronghold_rs::serve::serve(threads, cap);
        return;
    }
    // sh_env theory <states.jsonl> <out.jsonl> [cap=60]: the engine's theoretical optimum (src/theory.rs, ECON_STAKE_TAB) on
    // {"state": …} lines, for the parity test against training/train/gen/stake_tab.py ref
    if args.first().map(|s| s == "theory").unwrap_or(false) {
        if args.len() < 3 { eprintln!("usage: sh_env theory <states.jsonl> <out.jsonl> [cap=60] (ECON_STAKE_TAB=<stake_tab.py export>)"); std::process::exit(2); }
        let tab = stronghold_rs::theory::tab().unwrap_or_else(|| { eprintln!("sh_env theory: set ECON_STAKE_TAB"); std::process::exit(2) });
        let cap: f64 = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(60.0);
        use std::io::{BufRead, Write};
        let fi = std::io::BufReader::new(std::fs::File::open(&args[1]).expect("states"));
        let mut fo = std::io::BufWriter::new(std::fs::File::create(&args[2]).expect("out"));
        let t0 = std::time::Instant::now(); let mut n = 0;
        for line in fi.lines() {
            let v: serde_json::Value = serde_json::from_str(&line.expect("line")).expect("json");
            let o = match stronghold_rs::theory::opt_state(tab, &v["state"], cap) { Ok(o) => o.json(), Err(e) => serde_json::json!({ "err": e }) };
            writeln!(fo, "{}", o).unwrap(); n += 1;
        }
        eprintln!("{} states in {:.2} s", n, t0.elapsed().as_secs_f64());
        return;
    }
    // sh_env fachain <out.jsonl> <games> <seed0> <net> [threads] [K] [S] [HS] [greedy]: the Final Assault layout → layers →
    // Hidden Core chain (src/fachain.rs; the placement plan's step 0)
    if args.first().map(|s| s == "fachain").unwrap_or(false) {
        match stronghold_rs::fachain::Args::parse(&args[1..]) {
            Ok(a) => stronghold_rs::fachain::run(a),
            Err(e) => { eprintln!("usage: sh_env fachain <out.jsonl> <games> <seed0> <net> [threads=8] [K=32] [S=4] [HS=4] [greedy=1] ({})", e); std::process::exit(2); }
        }
        return;
    }
    // sh_env layercap-board <spec.json> <out.jsonl>: a hand-made board in a real game's Final Assault (src/layercap.rs)
    if args.first().map(|s| s == "layercap-board").unwrap_or(false) {
        if args.len() < 3 { eprintln!("usage: sh_env layercap-board <spec.json> <out.jsonl>"); std::process::exit(2); }
        stronghold_rs::layercap::board_run(&args[1], &args[2]); return;
    }
    // sh_env layercap <out.jsonl> <games> <seed0> <net> [threads] [seeds]: the battle layer-cap calculator on the leader fights
    // of real games (src/layercap.rs; the placement plan's step 1)
    if args.first().map(|s| s == "layercap").unwrap_or(false) {
        match stronghold_rs::layercap::Args::parse(&args[1..]) {
            Ok(a) => stronghold_rs::layercap::run(a),
            Err(e) => { eprintln!("usage: sh_env layercap <out.jsonl> <games> <seed0> <net> [threads=8] [seeds=1] ({})", e); std::process::exit(2); }
        }
        return;
    }
    // sh_env scorer_ref <requests.jsonl> <out.jsonl> (ECON_GEN_RS + ECON_GEN_SCORER): the placement scorer's raw heads per plan, as
    // stronghold-rl train/gen/export_scorer_rs.py ref writes them (a request is {"state", "plans"} or an ECON_GEN_LABEL record)
    if args.first().map(|s| s == "scorer_ref").unwrap_or(false) {
        if args.len() < 3 { eprintln!("usage: sh_env scorer_ref <requests.jsonl> <out.jsonl>"); std::process::exit(2); }
        let (gm, sc) = match (stronghold_rs::gen::rs(), stronghold_rs::gen::scorer()) { (Some(g), Some(s)) => (g, s), _ => { eprintln!("scorer_ref needs ECON_GEN_RS and ECON_GEN_SCORER"); std::process::exit(2); } };
        use std::io::{BufRead, Write};
        let fi = std::io::BufReader::new(std::fs::File::open(&args[1]).expect("requests"));
        let mut fo = std::io::BufWriter::new(std::fs::File::create(&args[2]).expect("out"));
        let t0 = std::time::Instant::now(); let mut nr = 0usize; let mut np = 0usize;
        for line in fi.lines() {
            let line = line.unwrap(); if line.trim().is_empty() { continue; }
            let r: serde_json::Value = serde_json::from_str(&line).expect("request json");
            let (st, plans): (&serde_json::Value, Vec<Vec<serde_json::Value>>) = if r.get("state").is_some() {
                (&r["state"], r["plans"].as_array().unwrap().iter().map(|p| p.as_array().cloned().unwrap_or_default()).collect())
            } else { (&r, r["cands"].as_array().unwrap().iter().map(|c| c["plan"].as_array().cloned().unwrap_or_default()).collect()) };
            let row = match sc.heads(gm, st, &plans) {
                Ok(h) => { np += h.len(); serde_json::json!({ "pn": h.iter().map(|x| x.0.to_vec()).collect::<Vec<_>>(), "pb": h.iter().map(|x| x.1.to_vec()).collect::<Vec<_>>() }) }
                Err(e) => serde_json::json!({ "err": e }),
            };
            writeln!(fo, "{}", row).unwrap(); nr += 1;
        }
        eprintln!("scorer_ref: {} requests, {} plans, {:.1} ms per plan", nr, np, t0.elapsed().as_secs_f64() * 1000.0 / np.max(1) as f64);
        return;
    }
    // sh_env attn-check <net> <check.jsonl>: the attention net's forward against PyTorch's (stronghold-rl econ/full/attn/export.py --check)
    if args.first().map(|s| s == "attn-check").unwrap_or(false) { attn_check(&args[1], &args[2]); return; }
    // sh_env map-tiles <out.jsonl>: SH_MAP_FEAT's inputs of every tokens::STAGES stage, deploy field, board tile and facing as
    // tokens.rs computes them (stage code, the field's tile counts and global columns 7–11, unit float columns 23–31 of the board
    // tiles with any), one JSON line per stage and field — a reference to check other implementations of these inputs against
    if args.first().map(|s| s == "map-tiles").unwrap_or(false) {
        use stronghold_rs::econ::tokens::{map_tiles, stage_code, tile_counts, tile_feats, FIELDS, STAGES};
        use stronghold_rs::game::{Dir, FIELD_C0, FIELD_C1, FIELD_R0, FIELD_R1};
        use std::io::Write;
        let d = stronghold_rs::data::Data::load(&stronghold_rs::data::version_dir(), "mode_single_20");
        let mut fo = std::io::BufWriter::new(std::fs::File::create(&args[1]).expect("out"));
        for st in STAGES {
            let m = map_tiles(&d, st);
            for (fi, field) in FIELDS.iter().enumerate() {
                let mut cells = vec![];
                for r in FIELD_R0..=FIELD_R1 { for c in FIELD_C0..=FIELD_C1 {
                    let f: Vec<Vec<f32>> = [None, Some(Dir::Up), Some(Dir::Right), Some(Dir::Down), Some(Dir::Left)].iter().map(|dir| tile_feats(&m, field, r, c, *dir).to_vec()).collect();
                    if f.iter().any(|x| x.iter().any(|v| *v != 0.0)) { cells.push(serde_json::json!({ "r": r, "c": c, "f": f })); }
                } }
                writeln!(fo, "{}", serde_json::json!({ "stage": st, "code": stage_code(Some(st)), "inData": d.rec("stages", st).is_some(), "field": field,
                    "counts": m.counts[fi].to_vec(), "tok": tile_counts(&m, field).to_vec(), "cells": cells })).unwrap();
            }
        }
        return;
    }
    let get = |i: usize, d: &str| args.get(i).cloned().unwrap_or_else(|| d.to_string());
    let out = get(0, "");
    let mode = get(1, "policy");
    let games: usize = get(2, "8").parse().unwrap();
    let seed0: u32 = get(3, "50000000").parse().unwrap();
    let net = get(4, "");
    let greedy = stronghold_rs::env::greedy_flag(args.get(5).map(String::as_str), std::env::var("ECON_EVAL_GREEDY").ok().as_deref(), false)
        .unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(2) });
    let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let jobs: usize = get(6, &(1.max(10.min(cpus.saturating_sub(4)))).to_string()).parse().unwrap();
    if out.is_empty() || mode != "policy" || net.is_empty() { eprintln!("usage: sh_env <out_dir> policy <games> <seed0> <net> [greedy=0] [jobs]  (policy mode with a net only)"); std::process::exit(2); }
    // ECON_MODE: mode_single_20 (default), or a co-op mode (联合模拟, crate::coop: four seats played by the net, ECON_REAL=1;
    // ported and checked for 终极模拟 mode_multi_abyss); a co-op game writes one games[] entry per seat
    let econ_mode = std::env::var("ECON_MODE").ok().filter(|v| !v.is_empty()).unwrap_or_else(|| "mode_single_20".into());
    let coop = econ_mode.starts_with("mode_multi_");
    if econ_mode != "mode_single_20" && econ_mode != "mode_multi_abyss" { eprintln!("ECON_MODE={} is not ported (mode_single_20, mode_multi_abyss)", econ_mode); std::process::exit(2); }
    if let Ok(v) = std::env::var("ECON_SCORE") { if !v.is_empty() && v != "score7.mjs" { eprintln!("ECON_SCORE={} is not ported (only score7.mjs)", v); std::process::exit(2); } }
    // ECON_BAND (env_full.mjs, default band_bonus): the seat's strategy; only the ported ones run
    let band = std::env::var("ECON_BAND").ok().filter(|v| !v.is_empty()).unwrap_or_else(|| stronghold_rs::env::DEFAULT_BAND.to_string());
    if !stronghold_rs::env::PORTED_BANDS.contains(&band.as_str()) { eprintln!("ECON_BAND={}: this strategy's effects (command, opening strategy, band rules) are not ported (ported: {})", band, stronghold_rs::env::PORTED_BANDS.join(", ")); std::process::exit(2); }
    // ECON_REAL=1 (env_full.mjs 1eca028): real battles, the match played out; the teacher is off in that mode
    let real = std::env::var("ECON_REAL").map(|v| v == "1").unwrap_or(false);
    let teach = !real && std::env::var("ECON_TEACH").map(|v| v == "1").unwrap_or(false);
    if coop {
        if !real { eprintln!("ECON_MODE={}: the co-op match needs ECON_REAL=1 (real battles: 联防 and the shared boss fields)", econ_mode); std::process::exit(2); }
        if std::env::var("SH_HC_BRANCH").map(|v| !v.is_empty() && v != "0").unwrap_or(false) { eprintln!("ECON_MODE={}: SH_HC_BRANCH is not ported for the co-op match", econ_mode); std::process::exit(2); }
        if std::env::var("SH_BOSSRULES").map(|v| v.is_empty()).unwrap_or(true) { eprintln!("ECON_MODE={}: set SH_BOSSRULES to the mode's boss rules (data/bossrules_{}.json)", econ_mode, econ_mode); std::process::exit(2); }
    }
    for k in ["ECON_TRACE", "ECON_DIAG", "ECON_FORCE_SPEND", "ECON_FORCE_FIELD", "ECON_BANOBS"] {
        if std::env::var(k).map(|v| !v.is_empty() && v != "0").unwrap_or(false) { eprintln!("{} is not ported", k); std::process::exit(2); }
    }
    let cfg = Cfg { greedy, phi: env_num("ECON_PHI", 0.5), no_hunt: std::env::var("ECON_NOHUNT").map(|v| v != "0").unwrap_or(true), hard_ban: env_num("ECON_HARDBAN", 0.0), salt: env_num("ECON_SALT", 0.0), trace: false,
        teach: if teach { Some(stronghold_rs::teach::TeachCfg::from_env()) } else { None }, teach_battles: std::env::var("SH_TEACH_BATTLES").map(|v| v == "1").unwrap_or(false),
        real, real_scale: env_num("ECON_REAL_SCALE", 10.0),
        real_tb: real && ["linear", "inverse"].contains(&std::env::var("ECON_REAL_TB_MODE").unwrap_or_default().trim().to_lowercase().as_str()), pick: if real && stronghold_rs::teach::GenCfg::from_env().is_none() { stronghold_rs::teach::PickCfg::from_env() } else { None },
        gen: if real { stronghold_rs::teach::GenCfg::from_env() } else { None },
        l14: real && std::env::var("ECON_LINEUP14").map(|v| v == "1").unwrap_or(false),
        diy: std::env::var("ECON_DIY").map(|v| v == "1").unwrap_or(false), band };
    // ECON_DIY=1 (env_full.mjs 7e41bc2): the net needs the 选择自编 type row (rl/widen_diy.py)
    let v3=stronghold_rs::curriculum::enabled();
    let fixed = stronghold_rs::scenario::fixed();
    let extreme = stronghold_rs::scenario::extreme_steps().is_some();
    if (coop && (fixed.is_some() || extreme)) || (extreme && (!real || teach || stronghold_rs::stake::on())) ||
        (fixed.is_some() && (cfg.diy || std::env::var_os("SH_CURRICULUM").is_some())) {
        eprintln!("SH_SCENARIO and SH_EXTREME_STACK are solo only. Fixed preps exclude DIY and SH_CURRICULUM. Extreme stacking requires ECON_REAL=1 without ECON_STAKE.");
        std::process::exit(2);
    }
    let uniform=v3 && net=="uniform";
    if uniform && (coop||greedy||teach) {panic!("uniform is for stochastic solo exploration only");}
    if coop && ["SH_CURRICULUM","SH_BOND_BANS","SH_ONLY_CORE"].iter().any(|k|!std::env::var(k).unwrap_or_default().is_empty()){
        panic!("custom training bans require solo mode");
    }
    if cfg.diy && !uniform && !stronghold_rs::econ::attn::AttnNet::is_attn(&net) {
        let spec: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{}.json", net)).unwrap_or_default()).unwrap_or(serde_json::Value::Null);
        let rows = spec["tensors"].as_array().and_then(|a| a.iter().find(|t| t[0] == "embT")).and_then(|t| t[1][0].as_u64()).unwrap_or(0);
        if rows <= 12 { eprintln!("ECON_DIY=1: {} has no 选择自编 type row (12 types): widen it with rl/widen_diy.py", net); std::process::exit(2); }
        if teach { eprintln!("ECON_DIY=1 with ECON_TEACH=1 is not ported"); std::process::exit(2); }
    }
    if !real && std::env::var("ECON_PICK").map(|v| !v.is_empty() && v != "0").unwrap_or(false) { eprintln!("ECON_PICK is ported for ECON_REAL=1 only (the picker test of ECON_TEACH is not)"); std::process::exit(2); }
    std::fs::create_dir_all(&out).unwrap();
    let t0 = std::time::Instant::now();
    let sh = Arc::new(Shared::load_mode((!uniform).then_some(net.as_str()), &econ_mode));
    let cfg = Arc::new(cfg);
    // results by game index; written in order as soon as the prefix is complete
    let slots: Arc<Mutex<Vec<Option<Result<Vec<GameOut>, String>>>>> = Arc::new(Mutex::new((0..games).map(|_| None).collect()));
    let dup = coop && stronghold_rs::coop::dup_on();
    if dup && games % 4 != 0 { eprintln!("ECON_COOP_DUP=1: {} games is not a multiple of 4 (the last deal is played in fewer rotations)", games); }
    let next = Arc::new(AtomicUsize::new(0));
    let done = Arc::new(AtomicUsize::new(0));
    let mut hs = vec![];
    for _ in 0..jobs.max(1).min(games.max(1)) {
        let (sh, cfg, slots, next, done) = (sh.clone(), cfg.clone(), slots.clone(), next.clone(), done.clone());
        hs.push(std::thread::spawn(move || loop {
            let i = next.fetch_add(1, Ordering::SeqCst);
            if i >= games { break; }
            // ECON_COOP_DUP=1 (co-op): game i is rotation i % 4 of the deal on seed seed0 + i / 4 (crate::coop::dup_bands)
            let (seed, rot) = if dup { (seed0 + (i / 4) as u32, Some(i % 4)) } else { (seed0 + i as u32, None) };
            let tp = stronghold_rs::tprof::start();
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| if coop { stronghold_rs::coop::run_coop_dup(&sh, &cfg, seed, rot) } else { vec![run_game(&sh, &cfg, seed, None)] }))
                .map_err(|e| e.downcast_ref::<String>().cloned().or(e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "panic".into()));
            stronghold_rs::tprof::stop(tp, stronghold_rs::tprof::GAME);
            slots.lock().unwrap()[i] = Some(r);
            let d = done.fetch_add(1, Ordering::SeqCst) + 1;
            if d % 100 == 0 { eprintln!("{}/{} {}s", d, games, t0.elapsed().as_secs()); }
        }));
    }
    let mut strategy=v3.then(||std::io::BufWriter::new(std::fs::File::create(format!("{}/strategy.jsonl",out)).unwrap()));
    let mut fds: Vec<std::io::BufWriter<std::fs::File>> = FILES.iter().map(|f| std::io::BufWriter::new(std::fs::File::create(format!("{}/{}", out, f)).unwrap())).collect();
    let tok = stronghold_rs::econ::tokens::on() && !teach;
    let lite = std::env::var("SH_LITE").map(|v| v == "1").unwrap_or(false);
    // SH_NO_OBS=1: obs.f16 (the flat observation, the largest file after cd.f16) stays empty — the attention trainer reads the tokens
    // (SH_TOK) instead; an 800-match co-op rollout then fits a RAM disk (~10 GB instead of ~14 GB)
    let no_obs = std::env::var("SH_NO_OBS").map(|v| v == "1").unwrap_or(false);
    let mut tfds: Vec<std::io::BufWriter<std::fs::File>> = if tok { TOK_FILES.iter().map(|f| std::io::BufWriter::new(std::fs::File::create(format!("{}/{}", out, f)).unwrap())).collect() } else { vec![] };
    let team_out = tok && coop;
    // SH_POOL_FEAT=1 with SH_TOK=1: tp.f16, the pool-copies input per token (crate::econ::tokens pool_feat)
    let pool_out = tok && stronghold_rs::econ::tokens::pool_feat();
    // ECON_LAYOUT_CHOICE / ECON_SWAP with SH_TOK=1: ly.f16, crate::laychoice::LAYF floats per T_LAYOUT / T_SWAP candidate (Toks.ly; tok.json "lay": LAYF)
    let lay_out = tok && (stronghold_rs::laychoice::cfg().is_some() || stronghold_rs::swapchoice::cfg().is_some());
    let mut lfd: Option<std::io::BufWriter<std::fs::File>> = if lay_out { Some(std::io::BufWriter::new(std::fs::File::create(format!("{}/ly.f16", out)).unwrap())) } else { None };
    let mut pfd: Option<std::io::BufWriter<std::fs::File>> = if pool_out { Some(std::io::BufWriter::new(std::fs::File::create(format!("{}/tp.f16", out)).unwrap())) } else { None };
    let mut mfds: Vec<std::io::BufWriter<std::fs::File>> = if team_out { TEAM_FILES.iter().map(|f| std::io::BufWriter::new(std::fs::File::create(format!("{}/{}", out, f)).unwrap())).collect() } else { vec![] };
    let skip_frozen = std::env::var("ECON_COOP_SKIP_FROZEN").map(|v| v == "1").unwrap_or(false);
    let mut t_tot = 0usize;
    let (mut n_tot, mut k_tot, mut d_dim) = (0usize, 0usize, 0usize);
    let mut rows: Vec<Row> = vec![];
    let mut pdata_lines: Vec<String> = vec![];
    let mut w = 0usize;
    // SH_DETAIL=1: <out>/detail.jsonl, one line per game in seed order: {seed, rounds, br: [{hc, rounds}]} (env::round_detail)
    let mut detf: Option<std::io::BufWriter<std::fs::File>> = if stronghold_rs::env::detail_on() { Some(std::io::BufWriter::new(std::fs::File::create(format!("{}/detail.jsonl", out)).unwrap())) } else { None };
    let mut flush = |upto_all: bool, w: &mut usize, rows: &mut Vec<Row>| {
        loop {
            if *w >= games { break; }
            let item = { let mut s = slots.lock().unwrap(); s[*w].take() };
            let item = match item { Some(x) => x, None => { if upto_all { std::thread::sleep(std::time::Duration::from_millis(2)); continue; } else { break; } } };
            match item {
                Ok(outs) => for o in outs {
                    if teach {
                        if !o.teach.is_empty() { std::fs::create_dir_all(format!("{}/teach", out)).unwrap(); std::fs::write(format!("{}/teach/{}.jsonl", out, o.seed), o.teach.join("\n") + "\n").unwrap(); }
                        for p in &o.pdata { pdata_lines.push(p.to_string()); }
                    }
                    // TEACH: the trajectory drives the decisions but is not written (env_full.mjs `traj.length && !TEACH`)
                    // ECON_COOP_SKIP_FROZEN=1: a seat on a pool net (games[] "frozen", in no band's update) writes no steps (n 0): ~half the
                    // co-op rollout's size with ECON_COOP_POOL_P 0.5. Its games[] row (reward, real) stays.
                    let skip = skip_frozen && seat_frozen(&o);
                    let (n, k) = if teach || skip { (0, 0) } else { (o.steps.len(), o.steps.iter().map(|s| s.cands.len()).sum()) };
                    if n > 0 {
                        if let Some(file)=strategy.as_mut(){
                            for (i,step) in o.steps.iter().enumerate(){
                                writeln!(file,"{}",serde_json::json!({"seed":o.seed,"step":i,"selected":step.a,"count":step.cands.len(),"state":step.strategy})).unwrap();
                            }
                        }
                        d_dim = o.obs_dim;
                        let mut bufs: [Vec<u8>; 13] = Default::default();
                        arrays(&o, &mut bufs);
                        // SH_LITE=1 (evaluations that read games.json and the small arrays only, e.g. the formal test): obs.f16 and
                        // cd.f16, the two big files, stay empty
                        for ((f, b), name) in fds.iter_mut().zip(bufs.iter()).zip(FILES.iter()) { if (lite && (*name == "obs.f16" || *name == "cd.f16")) || (no_obs && *name == "obs.f16") { continue; } f.write_all(b).unwrap(); }
                        if tok {
                            let mut tb: [Vec<u8>; 5] = Default::default();
                            tok_arrays(&o, &mut tb);
                            t_tot += tb[0].iter().map(|&x| x as usize).sum::<usize>();
                            for (f, b) in tfds.iter_mut().zip(tb.iter()) { f.write_all(b).unwrap(); }
                            if let Some(pf) = pfd.as_mut() {
                                let mut pb: Vec<u8> = vec![];
                                for s in &o.steps { let t = s.tok.as_ref().unwrap(); assert!(t.p.len() == t.n(), "SH_POOL_FEAT: a step without the pool input"); for &x in &t.p { pb.extend_from_slice(&f16::from_f32(x).to_le_bytes()); } }
                                pf.write_all(&pb).unwrap();
                            }
                            if let Some(lf) = lfd.as_mut() {
                                use stronghold_rs::econ::cands::{T_LAYOUT, T_SWAP};
                                let mut lb: Vec<u8> = vec![];
                                for s in &o.steps {
                                    let t = s.tok.as_ref().unwrap();
                                    let nl = s.cands.iter().filter(|c| c.t == T_LAYOUT || c.t == T_SWAP).count();
                                    assert!(t.ly.len() == nl * stronghold_rs::laychoice::LAYF, "ECON_LAYOUT_CHOICE: a step with {} layout candidates and {} layout features", nl, t.ly.len());
                                    for &x in &t.ly { lb.extend_from_slice(&f16::from_f32(x).to_le_bytes()); }
                                }
                                lf.write_all(&lb).unwrap();
                            }
                            if team_out {
                                let mut mb: [Vec<u8>; 2] = Default::default();
                                team_arrays(&o, &mut mb);
                                for (f, b) in mfds.iter_mut().zip(mb.iter()) { f.write_all(b).unwrap(); }
                            }
                        }
                    }
                    if let Some(df) = detf.as_mut() {
                        let br: Vec<serde_json::Value> = o.branches.as_ref().map(|b| b.extra.iter().map(|x| serde_json::json!({ "hc": x.hc, "rounds": x.detail })).collect()).unwrap_or_default();
                        let hc0 = o.branches.as_ref().map(|b| serde_json::json!(b.hc0)).unwrap_or(serde_json::Value::Null);
                        writeln!(df, "{}", serde_json::json!({ "seed": o.seed, "hc": hc0, "rounds": o.detail, "br": br })).unwrap();
                    }
                    rows.push(game_json(&o, n_tot, k_tot, n, k));
                    n_tot += n; k_tot += k;
                },
                Err(e) => {
                    let e: String = format!("{}", e).chars().take(800).collect();
                    rows.push(Row { json: format!("{{\"seed\":{},\"start\":{},\"kstart\":{},\"n\":0,\"k\":0,\"R\":0,\"err\":{}}}", if dup { seed0 + (*w / 4) as u32 } else { seed0 + *w as u32 }, n_tot, k_tot, jstr(&e)), ok: false, r: 0.0, dmg: 0.0, surv: 0.0, real: None, diy: None });
                }
            }
            *w += 1;
        }
    };
    while w < games { flush(false, &mut w, &mut rows); std::thread::sleep(std::time::Duration::from_millis(5)); if hs.iter().all(|h| h.is_finished()) { flush(true, &mut w, &mut rows); } }
    for h in hs { h.join().unwrap(); }
    if teach { std::fs::write(format!("{}/pdata.jsonl", out), pdata_lines.iter().map(|l| format!("{}\n", l)).collect::<String>()).unwrap(); }
    for f in fds.iter_mut().chain(tfds.iter_mut()).chain(mfds.iter_mut()) { f.flush().unwrap(); }
    if let Some(df) = detf.as_mut() { df.flush().unwrap(); }
    if let Some(lf) = lfd.as_mut() { lf.flush().unwrap(); }
    if let Some(pf) = pfd.as_mut() { pf.flush().unwrap(); }
    if tok { std::fs::write(format!("{}/tok.json", out), format!("{{\"TI\":{},\"TF\":{},\"T\":{},\"N\":{},\"K\":{},\"ext\":{},\"ban\":{},\"diy\":{}{}", stronghold_rs::econ::tokens::TI, stronghold_rs::econ::tokens::TF, t_tot, n_tot, k_tot,
        stronghold_rs::game::Game::extra_size(&sh.tabs), stronghold_rs::game::Game::ban_size(&sh.tabs), stronghold_rs::diy::DIY_OBS,
        if team_out { format!(",\"team\":{{\"N\":{},\"U\":{},\"UI\":{},\"F\":{}}}", stronghold_rs::econ::team::TM_N, stronghold_rs::econ::team::TM_UNITS, stronghold_rs::econ::team::TM_UI, stronghold_rs::econ::team::TM_F) } else { String::new() }) + if pool_out { ",\"pool\":1" } else { "" } + (if stronghold_rs::econ::tokens::trait_feat() { ",\"roundTraits\":1" } else { "" })
        + (if stronghold_rs::econ::tokens::offer_detail() { ",\"offerDetail\":1" } else { "" })
        + &if lay_out { format!(",\"lay\":{}}}", stronghold_rs::laychoice::LAYF) } else { "}".to_string() }).unwrap(); }
    let gj = format!("{{\"N\":{},\"K\":{},\"D\":{},\"DYN\":{},\"mode\":{},\"games\":[{}]}}", n_tot, k_tot, d_dim, stronghold_rs::econ::cands::dyn_w(), jstr(&mode), rows.iter().map(|r| r.json.as_str()).collect::<Vec<_>>().join(","));
    std::fs::write(format!("{}/games.json", out), gj).unwrap();
    let ok: Vec<&Row> = rows.iter().filter(|r| r.ok).collect();
    let mean = |v: &[f64]| v.iter().fold(0.0, |a, b| a + b) / (v.len().max(1) as f64);
    let mut rs: Vec<f64> = ok.iter().map(|r| r.r).collect();
    rs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = if rs.is_empty() { 0.0 } else { fixed_num(rs[rs.len() >> 1], 3) };
    if stronghold_rs::tprof::on() {
        // SH_TPROF=1: seconds summed over the worker threads; share of the games' time; battles and ticks
        let t = stronghold_rs::tprof::totals();
        let total = t[stronghold_rs::tprof::GAME].0.max(1e-9);
        let rest = total - t[..4].iter().map(|x| x.0).sum::<f64>();
        for (k, x) in t.iter().enumerate().take(4) {
            eprintln!("[tprof] {:<17} {:9.2} s {:5.1}%  calls {:8}  battles {:7}  ticks {:10}", stronghold_rs::tprof::NAMES[k], x.0, 100.0 * x.0 / total, x.1, x.2, x.3);
        }
        eprintln!("[tprof] {:<17} {:9.2} s {:5.1}%", "rest", rest, 100.0 * rest / total);
        eprintln!("[tprof] {:<17} {:9.2} s over {} games; load + output {:.2} s", "game total", total, rows.len(), t0.elapsed().as_secs_f64() * jobs.max(1).min(games.max(1)) as f64 - total);
    }
    if stronghold_rs::econ::remote::get().is_some() {
        let (b, r, m) = stronghold_rs::econ::remote::stats();
        eprintln!("[infer] {} batches, {} requests, mean {:.1}, largest {}", b, r, r as f64 / (b.max(1) as f64), m);
    }
    // ECON_REAL: the outcome rates and mean pool shares over the games without an error
    let real_sum = if real {
        let rl: Vec<&serde_json::Value> = ok.iter().filter_map(|r| r.real.as_ref()).collect();
        let fr = |f: &dyn Fn(&serde_json::Value) -> bool| js(fixed_num(rl.iter().filter(|x| f(x)).count() as f64 / (rl.len().max(1) as f64), 4));
        let t = |k: &'static str| move |x: &serde_json::Value| x.get(k) == Some(&serde_json::Value::Bool(true));
        let m = |k: &str| js(fixed_num(mean(&rl.iter().map(|x| x[k].as_f64().unwrap_or(0.0)).collect::<Vec<_>>()), 4));
        let mut s = format!(",\"dead\":{},\"faWin\":{},\"hidden\":{},\"hcClear\":{},\"fa\":{},\"hc\":{}", fr(&t("dead")), fr(&t("win")), fr(&t("hid")), fr(&t("hcl")), m("fa"), m("hc"));
        if cfg.gen.is_some() {
            // ECON_GEN: picks, changed, applied, fallbacks, errors
            let p: Vec<&serde_json::Value> = rl.iter().filter_map(|x| x.get("picks").and_then(|v| v.as_array())).flatten().collect();
            let n = |f: &dyn Fn(&serde_json::Value) -> bool| p.iter().filter(|x| f(x)).count();
            let i = |x: &serde_json::Value, k: usize| x.get(k).and_then(|v| v.as_f64());
            s += &format!(",\"gen\":{{\"picks\":{},\"changed\":{},\"applied\":{},\"fallback\":{},\"errors\":{}}}", p.len(), n(&|x| i(x, 1) == Some(1.0)), n(&|x| i(x, 2) == Some(1.0)),
                n(&|x| i(x, 1).map(|v| v >= 0.0).unwrap_or(false) && stronghold_rs::jsv::truthy(x.get(6))), n(&|x| i(x, 1) == Some(-1.0)));
        }
        s
    } else { String::new() };
    // ECON_DIY: picks per tier and the share of games that brought nothing (games without an error, with a bring record)
    let diy_sum = if cfg.diy {
        let p: Vec<&Vec<serde_json::Value>> = ok.iter().filter_map(|r| r.diy.as_ref().and_then(|d| d["picks"].as_array())).collect();
        let n = |t: i64| js(fixed_num(mean(&p.iter().map(|x| x.iter().filter(|y| y[0].as_i64() == Some(t)).count() as f64).collect::<Vec<_>>()), 3));
        format!(",\"diy5\":{},\"diy6\":{},\"diyNone\":{}", n(5), n(6), js(fixed_num(p.iter().filter(|x| x.is_empty()).count() as f64 / (p.len().max(1) as f64), 3)))
    } else { String::new() };
    println!("{{\"out\":{},\"mode\":{},\"games\":{},\"errors\":{},\"N\":{},\"K\":{},\"D\":{},\"R\":{},\"median\":{},\"dmg\":{},\"surv\":{},\"sec\":{}{}{}}}",
        jstr(&out), jstr(&mode), rows.len(), rows.len() - ok.len(), n_tot, k_tot, d_dim, js(fixed_num(mean(&rs), 3)), js(median),
        js(fixed_num(mean(&ok.iter().map(|r| r.dmg).collect::<Vec<_>>()), 3)), js(fixed_num(mean(&ok.iter().map(|r| r.surv).collect::<Vec<_>>()), 3)), t0.elapsed().as_secs_f64().round(), real_sum, diy_sum);
}
