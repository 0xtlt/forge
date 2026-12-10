// Compiled by LLVM. Exercises the Rust ABI across the backend boundary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct P2 { pub x: f64, pub y: f64 }
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct S3 { pub a: u8, pub b: u16, pub c: u8 }
#[derive(Debug, Clone, PartialEq)]
pub struct Large { pub v: [u64; 6], pub tag: char }
#[inline(never)] pub fn l_mix(a: u8, b: i16, c: u32, d: i64, e: f32, f: f64, g: bool, h: char) -> f64 { a as f64 + b as f64 + c as f64 + d as f64 + e as f64 + f + g as u8 as f64 + h as u32 as f64 }
#[inline(never)] pub fn l_p2(p: P2, s: f64) -> P2 { P2 { x: p.x * s, y: p.y + s } }
#[inline(never)] pub fn l_s3(s: S3) -> S3 { S3 { a: s.c, b: s.b.wrapping_mul(3), c: s.a } }
#[inline(never)] pub fn l_large(l: Large) -> Large { let mut v = l.v; v.reverse(); Large { v, tag: 'λ' } }
#[inline(never)] pub fn l_pair(x: u64) -> (u64, bool) { x.overflowing_mul(3) }
#[inline(never)] pub fn l_opt(x: Option<u32>) -> Option<u64> { x.map(|v| v as u64 * 1000) }
#[inline(never)] pub fn l_slice(s: &[u32]) -> u64 { s.iter().map(|&x| x as u64).sum() }
#[inline(never)] pub fn l_str(s: &str) -> String { s.repeat(2) }
#[inline(never)] pub fn l_many(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64, g: u64, h: u64, i: u8, j: u16, k: f32, l: u64) -> u64 { a ^ b ^ c ^ d ^ e ^ f ^ g ^ h ^ i as u64 ^ j as u64 ^ k as u64 ^ l }
#[inline(never)] pub fn l_i128(a: i128, b: u128) -> i128 { a.wrapping_mul(3) ^ b as i128 }
#[inline(never)] pub fn l_callback(f: fn(u32, f32) -> f64, g: &dyn Fn(P2) -> S3) -> (f64, S3) { (f(7, 1.5), g(P2 { x: 1.0, y: 2.0 })) }
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoolPair { pub on: bool, pub code: u32 }
#[inline(never)] pub fn l_bool_pair(seed: u64) -> BoolPair { BoolPair { on: seed & 1 == 1, code: seed as u32 } }
