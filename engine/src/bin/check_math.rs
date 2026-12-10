//! Compare jsmath against V8 results (tools/gen_math.mjs).
use stronghold_rs::jsmath;
fn main() {
    let path = std::env::args().nth(1).expect("path");
    let b = std::fs::read(&path).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    let mut bad = [0usize; 5];
    let mut n = [0usize; 5];
    for t in v.chunks_exact(3) {
        let f = t[0] as usize; let x = t[1]; let y = t[2];
        let got = match f { 0 => jsmath::exp(x), 1 => jsmath::log(x), 2 => jsmath::log1p(x), 3 => { let a = (x / 16.0).round(); let bb = x - a * 16.0; jsmath::hypot(&[a, bb]) }, _ => jsmath::round(x) };
        n[f] += 1;
        if got.to_bits() != y.to_bits() && !(got.is_nan() && y.is_nan()) { if bad[f] < 5 { eprintln!("fn {} x {:e} js {:e} rust {:e}", f, x, y, got); } bad[f] += 1; }
    }
    println!("exp {}/{} log {}/{} log1p {}/{} hypot {}/{} round {}/{} mismatches", bad[0], n[0], bad[1], n[1], bad[2], n[2], bad[3], n[3], bad[4], n[4]);
    let fx: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(format!("{}.fixed.json", path)).unwrap()).unwrap();
    let mut fb = 0;
    for r in &fx {
        let x = r[0].as_f64().unwrap();
        let exp = [r[1].as_str().unwrap(), r[2].as_str().unwrap(), r[3].as_str().unwrap(), r[4].as_str().unwrap(), r[5].as_str().unwrap()];
        let got = [jsmath::to_fixed(x, 3), jsmath::to_fixed(x, 2), jsmath::to_fixed(x, 1), jsmath::num_to_string(x), jsmath::num_to_string(jsmath::fixed_num(x, 3))];
        for i in 0..5 { if got[i] != exp[i] { if fb < 10 { eprintln!("x {} case {} js {} rust {}", x, i, exp[i], got[i]); } fb += 1; } }
    }
    println!("fixed/toString: {} mismatches of {}", fb, fx.len() * 5);
}
