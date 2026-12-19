//! sh_gen: the in-process placement generator (stronghold_rs::gen, sh_env ECON_GEN_RS) on recorded serve_gen requests
//! (serve_gen.py --dump), against serve_gen's own replies (stronghold-rl train/gen/export_gen_rs.py ref), and its speed.
//!
//! usage: sh_gen <bundle> <requests.jsonl> [<ref.jsonl>] [--n N] [--modes b,a] [--K 16] [--threads T] [--out replies.jsonl]
//!   mode b: the reply's plan (as an order-free signature), src and fallback against ref's `b`
//!   mode a: the "plans" list (the battle search's candidates: built-in + greedy + K samples, legal, deduplicated) against
//!           ref's `a` — the same list, and the same set
//! The environment of the run that recorded the requests (ECON_VERSION) must be set: the bundle is checked against it.
//!
//! sh_gen <bundle> <requests.jsonl> --debug <out.jsonl> [--step k] [--lpz 1] [--n N]: per request the generator inputs and the
//! raw logits of one decoding step — the first k fielded operators on their built-in tiles first (export_gen_rs.py ref
//! --feats --step k; export_gen_rs.py cmp compares the two) — and with the layer-potential input lpv / lpk and the step's lp
//! features (lp_test.py steps); --lpz 1 adds the lp linears' contributions.
use serde_json::{json, Value};
use std::io::Write;

fn sig(plan: &Value) -> String {
    let mut v: Vec<String> = plan.as_array().map(|a| a.iter().map(|e| format!("{}@{}:{}", e[0], e[1].as_str().unwrap_or(""), e[2].as_str().unwrap_or(""))).collect()).unwrap_or_default();
    v.sort();
    v.join(" ")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let pos: Vec<&String> = { let mut v = vec![]; let mut i = 1; while i < args.len() { if args[i].starts_with("--") { i += 2; } else { v.push(&args[i]); i += 1; } } v };
    let opt = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    if pos.len() < 2 { eprintln!("usage: sh_gen <bundle> <requests.jsonl> [<ref.jsonl>] [--n N] [--modes b,a] [--K 16] [--threads T] [--out file]"); std::process::exit(2); }
    let g = stronghold_rs::gen::GenRs::load(pos[0]).unwrap_or_else(|e| panic!("{}", e));
    if let Some(p) = opt("--debug") {
        // one JSON line per request of <requests.jsonl>: inputs and first-step logits (export_gen_rs.py ref --feats)
        let mut f = std::io::BufWriter::new(std::fs::File::create(p).unwrap());
        let n: usize = opt("--n").and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
        let k: usize = opt("--step").and_then(|s| s.parse().ok()).unwrap_or(0);
        let lpz = opt("--lpz").map(|s| s == "1").unwrap_or(false);
        for l in std::fs::read_to_string(pos[1]).unwrap().lines().filter(|l| !l.trim().is_empty()).take(n) { let r: Value = serde_json::from_str(l).unwrap(); writeln!(f, "{}", g.debug_step(&r["state"], k, lpz)).unwrap(); }
        return;
    }
    let mut reqs: Vec<Value> = std::fs::read_to_string(pos[1]).unwrap().lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).unwrap()).collect();
    let refs: Option<Vec<Value>> = pos.get(2).map(|p| std::fs::read_to_string(p).unwrap().lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).unwrap()).collect());
    if let Some(n) = opt("--n").and_then(|s| s.parse::<usize>().ok()) { reqs.truncate(n); }
    let modes = opt("--modes").unwrap_or_else(|| "b".into());
    let k: usize = opt("--K").and_then(|s| s.parse().ok()).unwrap_or(16);
    let threads: usize = opt("--threads").and_then(|s| s.parse().ok()).unwrap_or(1);
    eprintln!("sh_gen: {} ({}), {} requests, modes {}, K {}, {} threads, isa {}, terrain input {}, layer-potential input {}", g.path, g.version, reqs.len(), modes, k, threads, g.isa_name(), g.has_terrain(), g.has_lp());
    let n = reqs.len();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out: Vec<std::sync::Mutex<Option<(Value, f64, Value, f64)>>> = (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    let t0 = std::time::Instant::now();
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= n { break; }
                let st = &reqs[i]["state"];
                let seed = reqs[i].get("seed").cloned().unwrap_or(json!(0));
                let (mut rb, mut tb, mut ra, mut ta) = (Value::Null, 0.0, Value::Null, 0.0);
                if modes.contains('b') {
                    let t = std::time::Instant::now();
                    rb = g.respond(&json!({ "state": st, "seed": seed, "mode": "b" })).unwrap_or_else(|e| json!({ "error": e }));
                    tb = t.elapsed().as_secs_f64() * 1000.0;
                }
                if modes.contains('a') {
                    let t = std::time::Instant::now();
                    ra = g.respond(&json!({ "state": st, "seed": seed, "mode": "a", "K": k, "plans": true })).unwrap_or_else(|e| json!({ "error": e }));
                    ta = t.elapsed().as_secs_f64() * 1000.0;
                }
                *out[i].lock().unwrap() = Some((rb, tb, ra, ta));
            });
        }
    });
    let wall = t0.elapsed().as_secs_f64();
    let res: Vec<(Value, f64, Value, f64)> = out.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect();
    if let Some(p) = opt("--out") {
        let mut f = std::io::BufWriter::new(std::fs::File::create(p).unwrap());
        for (i, (rb, _, ra, _)) in res.iter().enumerate() { writeln!(f, "{}", json!({ "i": i, "b": rb, "a": ra })).unwrap(); }
    }
    let mean = |v: Vec<f64>| if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 };
    let pct = |mut v: Vec<f64>, q: f64| { if v.is_empty() { return 0.0; } v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[((v.len() as f64 * q) as usize).min(v.len() - 1)] };
    let boss = |i: usize| reqs[i]["state"]["boss"].as_bool().unwrap_or(false);
    for (m, idx) in [("b", 1usize), ("a", 3usize)] {
        if !modes.contains(m) { continue; }
        let t: Vec<f64> = res.iter().map(|r| if idx == 1 { r.1 } else { r.3 }).collect();
        let tn: Vec<f64> = (0..n).filter(|&i| !boss(i)).map(|i| t[i]).collect();
        let tl: Vec<f64> = (0..n).filter(|&i| boss(i)).map(|i| t[i]).collect();
        println!("mode {}: {:.2} ms / request (normal {:.2}, leader {:.2}), p50 {:.2}, p90 {:.2}, max {:.2}; wall {:.1} s for all modes, {:.1} requests / s",
            m, mean(t.clone()), mean(tn), mean(tl), pct(t.clone(), 0.5), pct(t.clone(), 0.9), pct(t, 1.0), wall, n as f64 / wall);
    }
    let refs = match refs { Some(r) => r, None => return };
    if modes.contains('b') {
        let (mut same, mut diff, mut fbd, mut srcd) = (0, 0, 0, 0);
        let mut ex = vec![];
        for (i, (rb, ..)) in res.iter().enumerate() {
            let rf = &refs[i]["b"];
            if sig(&rb["plan"]) == sig(&rf["plan"]) { same += 1; } else { diff += 1; if ex.len() < 12 { ex.push(i); } }
            if rb["fallback"] != rf["fallback"] { fbd += 1; if fbd <= 5 { println!("  fallback {}: rust {} / python {}", i, rb["fallback"], rf["fallback"]); } }
            if rb["src"] != rf["src"] { srcd += 1; }
        }
        println!("mode b vs serve_gen: {} same plan, {} different ({:.2}%), fallback differs {}, src differs {}; first different: {:?}", same, diff, 100.0 * diff as f64 / n as f64, fbd, srcd, ex);
    }
    if modes.contains('a') {
        let (mut list_same, mut set_same, mut np, mut nmatch) = (0, 0, 0usize, 0usize);
        let mut ex = vec![];
        for (i, (_, _, ra, _)) in res.iter().enumerate() {
            let a: Vec<String> = ra["plans"].as_array().map(|v| v.iter().map(sig).collect()).unwrap_or_default();
            let b: Vec<String> = refs[i]["a"]["plans"].as_array().map(|v| v.iter().map(sig).collect()).unwrap_or_default();
            if a == b { list_same += 1; } else if ex.len() < 12 { ex.push(i); }
            let (mut sa, mut sb) = (a.clone(), b.clone()); sa.sort(); sb.sort();
            if sa == sb { set_same += 1; }
            np += b.len(); nmatch += b.iter().filter(|x| a.contains(x)).count();
        }
        println!("mode a vs serve_gen: plans list same {} / {}, same set {} / {}; {} of serve_gen's {} candidates also in Rust's ({:.2}%); first different: {:?}", list_same, n, set_same, n, nmatch, np, 100.0 * nmatch as f64 / np.max(1) as f64, ex);
    }
}
