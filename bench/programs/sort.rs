// Sorting: std's generic sort algorithms monomorphized in the user crate.
fn lcg(s: &mut u64) -> u64 { *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); *s >> 33 }
fn main() {
    let n: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(5_000_000);
    let mut seed = 42u64;
    let mut v: Vec<u64> = (0..n).map(|_| lcg(&mut seed)).collect();
    v.sort_unstable();
    let mut w: Vec<(u32, u32)> = (0..n).map(|_| ((lcg(&mut seed) % 1000) as u32, lcg(&mut seed) as u32)).collect();
    w.sort();
    let mut s: Vec<String> = (0..n / 10).map(|_| format!("k{}", lcg(&mut seed) % 100000)).collect();
    s.sort();
    let ok = v.windows(2).all(|p| p[0] <= p[1]);
    println!("{} {} {} {} {}", ok, v[n / 2], w[n / 3].0, w[n / 3].1, s[s.len() / 2]);
}
