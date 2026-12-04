// Loops the vectorizers see on wasm32 (tests/run_wasm.sh, with and without
// `-Ctarget-feature=+simd128`): ops SIMD128 has (sums, i32 min/max, compares)
// and ops it lacks (lane shifts, i8 multiply, i64 min/max and unsigned
// compares, min/max reductions, copysign, round, 64-bit conversions), which
// must stay scalar instead of failing to compile. Also prints what
// `cfg(target_feature = "simd128")` says, which LLVM and Forge must agree on.
use std::hint::black_box as bb;

#[inline(never)]
fn shr_u32(a: &mut [u32], b: &[u32]) {
    for i in 0..a.len().min(b.len()) {
        a[i] = b[i] >> 3;
    }
}

#[inline(never)]
fn shifts(a: &mut [i32], b: &[i32], s: u32) {
    for i in 0..a.len().min(b.len()) {
        a[i] = (b[i] << (s & 7)) ^ (b[i] >> 2);
    }
}

#[inline(never)]
fn mul_u8(a: &mut [u8], b: &[u8], c: &[u8]) {
    for i in 0..a.len().min(b.len()).min(c.len()) {
        a[i] = b[i].wrapping_mul(c[i]);
    }
}

#[inline(never)]
fn max_i32(v: &[i32]) -> i32 {
    v.iter().copied().fold(i32::MIN, i32::max)
}

#[inline(never)]
fn min_u16(v: &[u16]) -> u16 {
    v.iter().copied().fold(u16::MAX, u16::min)
}

#[inline(never)]
fn minmax_f32(v: &[f32]) -> (f32, f32) {
    v.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &x| (lo.min(x), hi.max(x)))
}

#[inline(never)]
fn u64_ops(out: &mut [u64], a: &[u64], b: &[u64]) -> (u64, u64, usize) {
    let n = out.len().min(a.len()).min(b.len());
    for i in 0..n {
        out[i] = if a[i] < b[i] { a[i].max(b[i] >> 1) } else { a[i].min(b[i]) };
    }
    let lo = a[..n].iter().copied().fold(u64::MAX, u64::min);
    let hi = b[..n].iter().copied().fold(0, u64::max);
    let gt = (0..n).filter(|&i| a[i] > b[i]).count();
    (lo, hi, gt)
}

#[inline(never)]
fn i64_minmax(out: &mut [i64], a: &[i64], b: &[i64]) {
    for i in 0..out.len().min(a.len()).min(b.len()) {
        out[i] = a[i].max(b[i]).min(1 << 40);
    }
}

#[inline(never)]
fn floats(out: &mut [f64], a: &[f64], b: &[f64]) {
    for i in 0..out.len().min(a.len()).min(b.len()) {
        out[i] = a[i].copysign(b[i]) + a[i].round();
    }
}

#[inline(never)]
fn unordered(a: &[f64], b: &[f64]) -> usize {
    (0..a.len().min(b.len())).filter(|&i| !(a[i] < b[i]) && !(a[i] >= b[i])).count()
}

#[inline(never)]
fn convert(out: &mut [f64], a: &[i64], back: &mut [i64]) {
    for i in 0..out.len().min(a.len()).min(back.len()) {
        out[i] = a[i] as f64;
        back[i] = (out[i] * 0.5) as i64;
    }
}

#[inline(never)]
fn add_u32(a: &mut [u32], b: &[u32], c: &[u32]) {
    for i in 0..a.len().min(b.len()).min(c.len()) {
        a[i] = b[i].wrapping_add(c[i]) ^ 0x55;
    }
}

#[inline(never)]
fn sum_i32(v: &[i32]) -> i32 {
    v.iter().fold(0i32, |s, &x| s.wrapping_add(x))
}

fn main() {
    println!("simd128: {}", cfg!(target_feature = "simd128"));
    let n = bb(1003usize);
    let u: Vec<u32> = (0..n as u32).map(|i| i.wrapping_mul(2654435761)).collect();
    let mut a = vec![0u32; n];
    shr_u32(&mut a, &u);
    println!("shr {}", a.iter().fold(0u32, |s, &x| s.wrapping_add(x)));
    let mut d = vec![0u32; n];
    add_u32(&mut d, &u, &a);
    println!("add {}", d.iter().fold(0u32, |s, &x| s.wrapping_add(x)));

    let s: Vec<i32> = u.iter().map(|&x| x as i32).collect();
    let mut t = vec![0i32; n];
    shifts(&mut t, &s, bb(5));
    println!("shifts {} sum {}", sum_i32(&t), sum_i32(&s));
    println!("max_i32 {} {}", max_i32(&s), max_i32(&[]));

    let bytes: Vec<u8> = u.iter().map(|&x| (x >> 7) as u8).collect();
    let mut prod = vec![0u8; n];
    mul_u8(&mut prod, &bytes, &bytes[1..]);
    println!("mul_u8 {}", prod.iter().map(|&x| x as u32).sum::<u32>());
    let halves: Vec<u16> = u.iter().map(|&x| (x >> 9) as u16 | 1).collect();
    println!("min_u16 {}", min_u16(&halves));

    let f: Vec<f32> = s.iter().map(|&x| x as f32 * 1e-6).collect();
    let (lo, hi) = minmax_f32(&f);
    println!("minmax_f32 {lo} {hi}");

    let w: Vec<u64> = u.iter().map(|&x| (x as u64) << 31 | (x as u64 >> 3)).collect();
    let v: Vec<u64> = w.iter().rev().map(|&x| x ^ 0x8000_0000_0000_0001).collect();
    let mut o = vec![0u64; n];
    let (l, h, gt) = u64_ops(&mut o, &w, &v);
    println!("u64 {l} {h} {gt} {}", o.iter().fold(0u64, |s, &x| s.wrapping_add(x)));

    let si: Vec<i64> = w.iter().map(|&x| x as i64).collect();
    let ti: Vec<i64> = v.iter().map(|&x| x as i64).collect();
    let mut oi = vec![0i64; n];
    i64_minmax(&mut oi, &si, &ti);
    println!("i64_minmax {}", oi.iter().fold(0i64, |s, &x| s.wrapping_add(x)));

    let fa: Vec<f64> = s.iter().map(|&x| x as f64 / 7.0).collect();
    let mut fb: Vec<f64> = fa.iter().rev().map(|&x| -x).collect();
    fb[3] = f64::NAN;
    let mut fo = vec![0f64; n];
    floats(&mut fo, &fa, &fb);
    println!("floats {:.3} unordered {}", fo.iter().sum::<f64>(), unordered(&fa, &fb));

    let mut back = vec![0i64; n];
    convert(&mut fo, &si, &mut back);
    println!("convert {:.1} {}", fo.iter().sum::<f64>(), back.iter().fold(0i64, |s, &x| s.wrapping_add(x)));
}
