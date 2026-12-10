//! Differential check against tools/jsref.mjs --trace: replays each traced game in Rust (the JS actions and, with
//! --js-layout, the JS layouts) and compares every event field by field. Reports the first difference per game.
//!   sh_check <trace_dir> <net> [--greedy] [--js-layout] [--no-follow] [--max N] [--seed S] [--all]
use serde_json::Value;
use stronghold_rs::env::{run_game, Cfg, Replay, Shared};
use stronghold_rs::game::{Dir, Key};

fn parse_key(s: &str) -> Key { let mut it = s.split(','); (it.next().unwrap().parse().unwrap(), it.next().unwrap().parse().unwrap()) }

/// JSON-string fields of the JS state record are parsed before comparing
fn norm_js(v: &Value, path: &str) -> Value {
    match v {
        Value::String(s) if (path.ends_with(".counters") || path.ends_with(".round") || path.ends_with(".stats") || path.ends_with(".cmd")) => serde_json::from_str(s).unwrap_or(v.clone()),
        Value::Object(o) => Value::Object(o.iter().map(|(k, x)| (k.clone(), norm_js(x, &format!("{}.{}", path, k)))).collect()),
        Value::Array(a) => Value::Array(a.iter().enumerate().map(|(i, x)| norm_js(x, &format!("{}[{}]", path, i))).collect()),
        _ => v.clone(),
    }
}
fn num_eq(a: f64, b: f64) -> bool { a == b || (a.is_nan() && b.is_nan()) }
/// compare a (JS) with b (Rust); string-encoded objects in JS (meta, slot extras, eff data, econ acc) are parsed
fn diff(a: &Value, b: &Value, path: &str, out: &mut Vec<String>) {
    if out.len() > 8 { return; }
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => { if !num_eq(x.as_f64().unwrap(), y.as_f64().unwrap()) { out.push(format!("{}: js {} rust {}", path, x, y)); } }
        (Value::String(s), other) if !other.is_string() => {
            match serde_json::from_str::<Value>(s) { Ok(p) => diff(&p, other, path, out), Err(_) => out.push(format!("{}: js {} rust {}", path, s, other)) }
        }
        (Value::Array(x), Value::Array(y)) => {
            if x.len() != y.len() { out.push(format!("{}: len js {} rust {} | js {} | rust {}", path, x.len(), y.len(), trunc(a), trunc(b))); return; }
            for i in 0..x.len() { diff(&x[i], &y[i], &format!("{}[{}]", path, i), out); }
        }
        (Value::Object(x), Value::Object(y)) => {
            for (k, v) in x { match y.get(k) { Some(w) => diff(v, w, &format!("{}.{}", path, k), out), None => if !v.is_null() { out.push(format!("{}.{}: missing in rust (js {})", path, k, trunc(v))) } } }
            for (k, w) in y { if !x.contains_key(k) && !w.is_null() { out.push(format!("{}.{}: extra in rust ({})", path, k, trunc(w))); } }
        }
        (Value::Null, Value::Array(y)) if y.is_empty() => {}
        _ => { if a != b { out.push(format!("{}: js {} rust {}", path, trunc(a), trunc(b))); } }
    }
}
fn trunc(v: &Value) -> String { let s = v.to_string(); if s.len() > 300 { format!("{}…", &s[..300]) } else { s } }

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = &args[0]; let net = &args[1];
    let flag = |f: &str| args.iter().any(|a| a == f);
    let opt = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();
    let sh = Shared::load(Some(net));
    let cfg = Cfg { greedy: flag("--greedy"), phi: 0.5, no_hunt: true, hard_ban: std::env::var("ECON_HARDBAN").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0), salt: 0.0, trace: true, teach: None, teach_battles: false, real: false, real_scale: 10.0, real_tb: false, pick: None, gen: None, l14: false, diy: false, band: stronghold_rs::env::DEFAULT_BAND.to_string() };
    let mut files: Vec<_> = std::fs::read_dir(dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().map(|x| x == "jsonl").unwrap_or(false)).collect();
    files.sort();
    if let Some(s) = opt("--seed") { files.retain(|p| p.file_stem().unwrap().to_str().unwrap() == s); }
    if let Some(m) = opt("--max") { files.truncate(m.parse().unwrap()); }
    let (mut ok, mut bad) = (0, 0);
    for f in files {
        let seed: u32 = f.file_stem().unwrap().to_str().unwrap().parse().unwrap();
        let js: Vec<Value> = std::fs::read_to_string(&f).unwrap().lines().filter(|l| !l.is_empty()).map(|l| serde_json::from_str(l).unwrap()).collect();
        let actions: Vec<usize> = js.iter().filter(|e| e["ev"] == "dec").map(|e| e["a"].as_u64().unwrap() as usize).collect();
        let layouts: Vec<Vec<(u32, Key, Dir)>> = js.iter().filter(|e| e["ev"] == "layout").map(|e| {
            let dirs = e["dirs"].as_array().cloned().unwrap_or_default();
            e["plan"].as_array().unwrap().iter().map(|p| { let uid = p[0].as_u64().unwrap() as u32; let dir = dirs.iter().find(|d| d[0].as_u64() == Some(uid as u64)).and_then(|d| d[1].as_str()).and_then(Dir::parse).unwrap_or(Dir::Right); (uid, parse_key(p[1].as_str().unwrap()), dir) }).collect()
        }).collect();
        let rp = Replay { actions, layouts, use_actions: !flag("--no-follow"), use_layouts: flag("--js-layout") };
        let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_game(&sh, &cfg, seed, Some(&rp))));
        let out = match out { Ok(o) => o, Err(e) => { bad += 1; println!("seed {}: rust panicked: {:?}", seed, e.downcast_ref::<String>().cloned().or(e.downcast_ref::<&str>().map(|s| s.to_string()))); continue; } };
        let rs: Vec<Value> = out.trace.iter().map(|l| serde_json::from_str(l).unwrap()).collect();
        // align by event kind sequence (dec / prep / layout / score / cards)
        let kinds = ["dec", "prep", "layout", "score", "cards"];
        let jse: Vec<&Value> = js.iter().filter(|e| kinds.contains(&e["ev"].as_str().unwrap_or(""))).collect();
        let rse: Vec<&Value> = rs.iter().filter(|e| kinds.contains(&e["ev"].as_str().unwrap_or(""))).collect();
        let mut first: Option<String> = None;
        let n = jse.len().min(rse.len());
        let mut logit_note = None;
        for i in 0..n {
            let (a, b) = (jse[i], rse[i]);
            if a["ev"] != b["ev"] || a["r"] != b["r"] { first = Some(format!("event {}: js {} r{} vs rust {} r{}", i, a["ev"], a["r"], b["ev"], b["r"])); break; }
            let mut d: Vec<String> = vec![];
            let ev = a["ev"].as_str().unwrap();
            let a2 = norm_js(a, "");
            for (k, w) in b.as_object().unwrap() {
                if k == "ev" { continue; }
                if ev == "dec" && (k == "a" || k == "logp" || k == "value" || k == "logits") { continue; }
                match a2.get(k) { Some(v) => diff(v, w, &format!("{}#{}.{}", ev, i, k), &mut d), None => {} }
            }
            if ev == "dec" && logit_note.is_none() {
                let mut d2 = vec![];
                for k in ["logits", "value", "logp"] { if let (Some(x), Some(y)) = (a2.get(k), b.get(k)) { diff(x, y, &format!("dec#{}.{}", i, k), &mut d2); } }
                if !rp.use_actions && a["a"] != b["a"] { d2.push(format!("dec#{}.a: js {} rust {}", i, a["a"], b["a"])); }
                if !d2.is_empty() { logit_note = Some(d2.join(" | ")); }
            }
            if !d.is_empty() { first = Some(format!("r{} {}: {}", a["r"], ev, d.join(" | "))); break; }
        }
        if first.is_none() && jse.len() != rse.len() { first = Some(format!("event count js {} rust {}", jse.len(), rse.len())); }
        if let Some(e) = &out.err { first = Some(format!("{} [{}]", first.unwrap_or_default(), e)); }
        match first {
            None => { ok += 1; if let Some(l) = logit_note { println!("seed {}: state OK; policy differs: {}", seed, l); } else if flag("--all") { println!("seed {}: identical", seed); } }
            Some(e) => { bad += 1; println!("seed {}: {}", seed, e); if let Some(l) = logit_note { println!("   (policy: {})", l); } }
        }
    }
    println!("{} identical, {} different", ok, bad);
}
