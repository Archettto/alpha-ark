fn main() {
    let b = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    let mut bad = [0usize; 3]; let mut n = [0usize; 3];
    for t in v.chunks_exact(3) {
        let f = t[0] as usize; if f > 2 { continue; }
        let got = match f { 0 => t[1].exp(), 1 => t[1].ln(), _ => t[1].ln_1p() };
        n[f] += 1; if got.to_bits() != t[2].to_bits() && !(got.is_nan() && t[2].is_nan()) { bad[f] += 1; }
    }
    println!("system libm: exp {}/{} log {}/{} log1p {}/{}", bad[0], n[0], bad[1], n[1], bad[2], n[2]);
}
