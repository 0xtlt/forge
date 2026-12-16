// Sieve of Eratosthenes + prime sum: tight integer loops, bounds checks.
fn main() {
    let n: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(50_000_000);
    let mut is = vec![true; n + 1]; is[0] = false; if n >= 1 { is[1] = false; }
    let mut i = 2;
    while i * i <= n { if is[i] { let mut j = i * i; while j <= n { is[j] = false; j += i; } } i += 1; }
    let (mut count, mut sum) = (0u64, 0u64);
    for (k, &p) in is.iter().enumerate() { if p { count += 1; sum = sum.wrapping_add(k as u64); } }
    println!("{} {}", count, sum);
}
