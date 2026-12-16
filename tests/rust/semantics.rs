// Language-semantics edge cases. Output must match LLVM byte-for-byte.
use std::hint::black_box as bb;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Small { A = -3, B = 7, C = 300 }
#[derive(Debug, Clone, PartialEq)]
enum Tree { Leaf(i32), Node(Box<Tree>, Box<Tree>) }
#[derive(Debug, Clone, Copy, Default)]
struct Big { a: u64, b: u8, c: f32, d: [u16; 5], e: i128 }

fn sum_tree(t: &Tree) -> i64 { match t { Tree::Leaf(x) => *x as i64, Tree::Node(l, r) => sum_tree(l) + sum_tree(r) } }
#[inline(never)] fn pass_big(b: Big) -> Big { Big { a: b.a * 3, b: b.b.wrapping_add(200), c: b.c * 0.5, d: [b.d[4], b.d[3], b.d[2], b.d[1], b.d[0]], e: b.e * -7 } }
#[inline(never)] fn pair(x: u32, y: f64) -> (u32, f64) { (x.rotate_left(5), y.sqrt()) }
#[inline(never)] fn many(a: u8, b: i16, c: u32, d: i64, e: f32, f: f64, g: u8, h: i8, i: u16, j: u64, k: f32, l: bool) -> f64 {
    a as f64 + b as f64 * 2.0 + c as f64 * 3.0 + d as f64 * 4.0 + e as f64 * 5.0 + f * 6.0 + g as f64 * 7.0 + h as f64 * 8.0 + i as f64 * 9.0 + j as f64 * 10.0 + k as f64 * 11.0 + l as u8 as f64 * 12.0
}
fn apply<F: Fn(i32) -> i32>(f: F, n: i32) -> i32 { (0..n).map(&f).fold(0, |a, b| a.wrapping_add(b)) }
fn dyn_apply(fs: &[&dyn Fn(u64) -> u64], x: u64) -> u64 { fs.iter().fold(x, |acc, f| f(acc)) }

fn main() {
    // integer semantics
    let (a, b): (i32, i32) = (bb(i32::MIN), bb(-1));
    println!("{:?} {:?} {:?} {}", a.checked_div(b), a.overflowing_mul(b), a.wrapping_rem(b), a.wrapping_neg());
    let x: u8 = bb(250);
    println!("{} {:?} {} {}", x.wrapping_add(10), x.checked_add(10), x.saturating_add(10), x.wrapping_mul(3));
    let s: i16 = bb(-12345);
    println!("{} {} {} {} {}", s >> 3, (s as u16) >> 3, s.rotate_right(4), s.count_ones(), s.leading_zeros());
    let y: u64 = bb(0x8000_0000_0000_0001);
    println!("{} {} {} {} {}", y.trailing_zeros(), y.swap_bytes(), y.reverse_bits(), y.wrapping_shl(65), (y as i64) >> 63);
    let sh: u32 = bb(37);
    println!("{} {}", 1u32.wrapping_shl(sh), (-1i64).wrapping_shr(sh));
    let w: i128 = bb(-170141183460469231731687303715884105728);
    let z: u128 = bb(0xdead_beef_0000_0000_1234_5678_9abc_def0);
    println!("{} {} {} {} {}", w.wrapping_add(1), z >> 17, z.wrapping_mul(0x1_0000_0001), z % 1_000_000_007, (z as f64) / 1e30);
    println!("{} {}", u128::MAX / 3, i128::MAX / -12345);
    // float semantics
    let fs = [bb(f64::NAN), bb(f64::INFINITY), bb(-1e300), bb(3.99), bb(-0.0), bb(255.5), bb(-129.7)];
    for f in fs { print!("[{} {} {} {} {}] ", f as u8, f as i8, f as i32, f as u64, f as i64); }
    println!();
    let g: f32 = bb(1.5e10);
    println!("{} {} {} {} {}", g as i32, g as u32, (g as f64).floor(), (-2.5f64).round(), 2.5f64.round_ties_even());
    println!("{} {} {} {:?} {:?}", 0.1f32 + 0.2f32, f64::MIN_POSITIVE * 0.5, (2.0f64).powi(-3), f64::NAN.max(1.0), 1.0f64.min(f64::NAN));
    println!("{} {} {}", (bb(1.0f64) / 3.0).mul_add(3.0, -1.0), 10f64.ln(), (-8f64).cbrt());
    // enums, options, niches
    let smalls = [Small::A, Small::C, Small::B];
    let mut sorted = smalls; sorted.sort();
    println!("{:?} {:?} {}", sorted, smalls.iter().map(|s| *s as i32).collect::<Vec<_>>(), std::mem::size_of::<Option<Small>>());
    let opts: [Option<&str>; 3] = [Some("x"), None, Some("yz")];
    println!("{:?} {}", opts, opts.iter().flatten().map(|s| s.len()).sum::<usize>());
    let r: Result<u8, String> = "300".parse::<u8>().map_err(|e| e.to_string());
    println!("{:?}", r);
    let t = Tree::Node(Box::new(Tree::Leaf(5)), Box::new(Tree::Node(Box::new(Tree::Leaf(-2)), Box::new(Tree::Leaf(10)))));
    println!("{} {:?}", sum_tree(&t), t.clone() == t);
    // structs by value, pairs, many args
    let big = Big { a: 11, b: 100, c: 2.5, d: [1, 2, 3, 4, 5], e: -99 };
    println!("{:?}", pass_big(bb(big)));
    println!("{:?}", pair(bb(0x8000_0001), bb(2.0)));
    println!("{}", many(1, -2, 3, -4, 5.5, 6.25, 7, -8, 9, 10, 11.5, true));
    // closures, dyn
    let k = bb(3);
    println!("{} {}", apply(|v| v * k, 1000), apply(move |v| v ^ k, 77));
    let add = |v: u64| v + 1; let dbl = |v: u64| v * 2; let sq = move |v: u64| v * v + k as u64;
    println!("{}", dyn_apply(&[&add, &dbl, &sq, &add], bb(5)));
    // slices, patterns, chars
    let v: Vec<i32> = (1..=10).collect();
    if let [first, .., last] = v.as_slice() { println!("{} {}", first, last); }
    let (l, r) = v.split_at(4);
    println!("{:?} {:?} {:?}", l, &r[..2], v.chunks(3).map(|c| c.iter().sum::<i32>()).collect::<Vec<_>>());
    let word = "héllo wörld ✓";
    println!("{} {} {:?} {}", word.len(), word.chars().count(), word.char_indices().nth(7), word.to_uppercase());
    let mut arr = [[0u8; 4]; 3];
    for (i, row) in arr.iter_mut().enumerate() { for (j, c) in row.iter_mut().enumerate() { *c = (i * 4 + j) as u8; } }
    println!("{:?}", arr);
    let mut fib = [0u64; 90]; fib[1] = 1; for i in 2..90 { fib[i] = fib[i - 1] + fib[i - 2]; }
    println!("{}", fib[89]);
    println!("{:?}", std::mem::size_of::<Big>());
}
