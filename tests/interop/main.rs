// Compiled by Forge, linked against lib.rs compiled by LLVM.
use interop_lib::*;
fn cb(a: u32, b: f32) -> f64 { a as f64 * b as f64 }
fn main() {
    println!("{}", l_mix(200, -300, 70000, -5_000_000_000, 1.25, 2.5, true, 'é'));
    println!("{:?}", l_p2(P2 { x: 1.5, y: -2.0 }, 3.0));
    println!("{:?}", l_s3(S3 { a: 1, b: 30000, c: 3 }));
    println!("{:?}", l_large(Large { v: [1, 2, 3, 4, 5, 6], tag: 'x' }));
    println!("{:?} {:?} {:?}", l_pair(u64::MAX / 2), l_opt(Some(42)), l_opt(None));
    println!("{} {}", l_slice(&[1, 2, 3, 4_000_000_000]), l_str("ab✓"));
    println!("{}", l_many(1, 2, 4, 8, 16, 32, 64, 128, 255, 65535, 3.75, 1 << 40));
    println!("{}", l_i128(-12345678901234567890123456789, 98765432109876543210987654321));
    let k = 10u8;
    println!("{:?}", l_callback(cb, &|p: P2| S3 { a: p.x as u8 + k, b: (p.y * 100.0) as u16, c: k }));
    println!("{:?}", l_bool_pair(0x1234_5678_9abc_def0));
}
