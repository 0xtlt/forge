// Mandelbrot set: float loops + bit packing.
fn main() {
    let n: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(4000);
    let mut sum: u64 = 0;
    let inv = 2.0 / n as f64;
    for y in 0..n {
        let ci = y as f64 * inv - 1.0;
        let mut byte: u8 = 0;
        for x in 0..n {
            let cr = x as f64 * inv - 1.5;
            let (mut zr, mut zi, mut tr, mut ti) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            let mut i = 0;
            while i < 50 && tr + ti <= 4.0 { zi = 2.0 * zr * zi + ci; zr = tr - ti + cr; tr = zr * zr; ti = zi * zi; i += 1; }
            byte = (byte << 1) | (tr + ti <= 4.0) as u8;
            if x % 8 == 7 { sum = sum.wrapping_mul(31).wrapping_add(byte as u64); byte = 0; }
        }
    }
    println!("{}", sum);
}
