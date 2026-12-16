// HashMap workload: hashing (SipHash), probing, String keys.
use std::collections::HashMap;
fn main() {
    let n: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(2_000_000);
    let mut m: HashMap<u64, u64> = HashMap::new();
    let mut x = 1u64;
    for i in 0..n as u64 { x = x.wrapping_mul(2862933555777941757).wrapping_add(3037000493); *m.entry(x % (n as u64 / 2)).or_insert(0) += i; }
    let mut acc = 0u64;
    for k in 0..(n as u64 / 2) { if let Some(v) = m.get(&k) { acc = acc.wrapping_add(*v); } }
    let mut words: HashMap<String, usize> = HashMap::new();
    for i in 0..n / 4 { *words.entry(format!("w{}", i % 5000)).or_default() += 1; }
    println!("{} {} {}", m.len(), acc, words.len());
}
