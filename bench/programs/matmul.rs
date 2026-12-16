// Dense matrix multiply with slices (bounds checks, loop nests).
fn main() {
    let n: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(800);
    let a: Vec<f64> = (0..n * n).map(|i| (i % 17) as f64 * 0.5).collect();
    let b: Vec<f64> = (0..n * n).map(|i| (i % 13) as f64 * 0.25).collect();
    let mut c = vec![0.0f64; n * n];
    for i in 0..n { for k in 0..n { let aik = a[i * n + k]; let row = &b[k * n..(k + 1) * n]; let out = &mut c[i * n..(i + 1) * n]; for j in 0..n { out[j] += aik * row[j]; } } }
    let tr: f64 = (0..n).map(|i| c[i * n + i]).sum();
    println!("{:.3}", tr);
}
