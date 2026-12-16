// Switch torture: dense and sparse `match`es over signed and unsigned
// scrutinees of every width, negative and offset ranges, enums with explicit
// (negative, sparse) discriminants, niche-encoded `Option`s, i128 arms, and
// default arms. Jump tables, binary search trees and range tests all show.

use std::hint::black_box as bb;
include!("common.rs");

#[derive(Clone, Copy, Debug)]
#[repr(i16)]
enum Neg {
    A = -300,
    B = -2,
    C = -1,
    D = 0,
    E = 5,
    F = 1000,
}

#[derive(Clone, Copy)]
enum Shape {
    Unit,
    Pair(u8, i32),
    Big(u64),
    Text(&'static str),
    Nested(Option<bool>),
}

#[inline(never)]
fn dense_u8(x: u8) -> u32 {
    match x {
        0 => 11,
        1 => 13,
        2 => 17,
        3 => 19,
        4 => 23,
        5 => 29,
        6 => 31,
        7 => 37,
        8 => 41,
        9 => 43,
        10 => 47,
        11 => 53,
        12 | 13 => 59,
        14..=20 => 61,
        250..=255 => 67,
        _ => x as u32 * 3,
    }
}

#[inline(never)]
fn dense_neg(x: i32) -> i64 {
    match x {
        -8 => 1,
        -7 => -2,
        -6 => 3,
        -5 => -4,
        -4 => 5,
        -3 => -6,
        -2 => 7,
        -1 => -8,
        0 => 9,
        1 => -10,
        2 => 11,
        3 => -12,
        i32::MIN => 99,
        i32::MAX => -99,
        _ => x as i64 * 7 - 1,
    }
}

#[inline(never)]
fn offset_dense(x: u64) -> u64 {
    match x {
        1000 => 3,
        1001 => 5,
        1002 => 8,
        1003 => 13,
        1004 => 21,
        1005 => 34,
        1006 => 55,
        1007 => 89,
        0xffff_ffff_ffff_fff0..=0xffff_ffff_ffff_ffff => 144,
        _ => x.rotate_left(3),
    }
}

#[inline(never)]
fn sparse_i64(x: i64) -> u8 {
    match x {
        i64::MIN => 1,
        -1_000_000_007 => 2,
        -65536 => 3,
        -1 => 4,
        0 => 5,
        7 => 6,
        255 => 7,
        256 => 8,
        65535 => 9,
        4294967296 => 10,
        1099511627779 => 11,
        i64::MAX => 12,
        _ => 0,
    }
}

#[inline(never)]
fn sparse_i128(x: i128) -> u8 {
    match x {
        i128::MIN => 1,
        -1 => 2,
        0 => 3,
        1 => 4,
        0x1_0000_0000_0000_0000 => 5,
        0xffff_ffff_ffff_ffff => 6,
        -0x1_0000_0000_0000_0000 => 7,
        i128::MAX => 8,
        _ => 0,
    }
}

#[inline(never)]
fn ranges_i8(x: i8) -> u8 {
    match x {
        i8::MIN..=-100 => 1,
        -99..=-10 => 2,
        -9..=-1 => 3,
        0 => 4,
        1..=9 => 5,
        10..=99 => 6,
        100..=i8::MAX => 7,
    }
}

#[inline(never)]
fn ranges_u16(x: u16) -> u8 {
    match x {
        0..=0x7f => 1,
        0x80..=0x7ff => 2,
        0xd800..=0xdfff => 3,
        0x800..=0xffff => 4,
    }
}

#[inline(never)]
fn neg_enum(e: Neg) -> i32 {
    match e {
        Neg::A => 1,
        Neg::B => 2,
        Neg::C => 4,
        Neg::D => 8,
        Neg::E => 16,
        Neg::F => 32,
    }
}

#[inline(never)]
fn neg_from(x: i16) -> Option<Neg> {
    Some(match x {
        -300 => Neg::A,
        -2 => Neg::B,
        -1 => Neg::C,
        0 => Neg::D,
        5 => Neg::E,
        1000 => Neg::F,
        _ => return None,
    })
}

#[inline(never)]
fn shape(s: Shape) -> u64 {
    match s {
        Shape::Unit => 1,
        Shape::Pair(0, y) if y < 0 => 2,
        Shape::Pair(x, y) => (x as u64 * 3).wrapping_add(y as u64),
        Shape::Big(v) if v > 1 << 60 => 4,
        Shape::Big(v) => v ^ 0x55,
        Shape::Text(t) => t.len() as u64 * 100 + t.bytes().next().unwrap_or(0) as u64,
        Shape::Nested(None) => 5,
        Shape::Nested(Some(true)) => 6,
        Shape::Nested(Some(false)) => 7,
    }
}

#[inline(never)]
fn char_class(c: char) -> u8 {
    match c {
        'a'..='z' => 1,
        'A'..='Z' => 2,
        '0'..='9' => 3,
        ' ' | '\t' | '\n' | '\r' => 4,
        '\u{80}'..='\u{7ff}' => 5,
        '\u{10000}'..=char::MAX => 6,
        _ => 0,
    }
}

// A switch inside a loop whose arms are loop exits, continues and state
// transitions (an interpreter's dispatch).
#[inline(never)]
fn machine(code: &[u8]) -> i64 {
    let mut acc: i64 = 0;
    let mut pc = 0usize;
    let mut steps = 0;
    loop {
        steps += 1;
        if steps > 10_000 || pc >= code.len() {
            break acc ^ 0x5a5a;
        }
        let op = code[pc];
        pc += 1;
        match op % 12 {
            0 => acc = acc.wrapping_add(1),
            1 => acc = acc.wrapping_sub(3),
            2 => acc = acc.wrapping_mul(-5),
            3 => {
                if acc & 1 == 0 {
                    pc += 1;
                }
            }
            4 => continue,
            5 => acc ^= (op as i64) << 9,
            6 => pc = (acc.unsigned_abs() as usize) % code.len(),
            7 if acc < 0 => break acc,
            7 => acc = acc.wrapping_neg(),
            8 => acc = acc.rotate_left(13),
            9 => {
                if acc > 1 << 40 {
                    return -1;
                }
            }
            10 => acc >>= 1,
            _ => acc = acc.wrapping_add(op as i64 * 1_000_003),
        }
    }
}

fn main() {
    let v = inputs(21, 400);
    let mut h = Hash::new("dense_u8");
    for x in 0..=255u8 {
        h.add(dense_u8(bb(x)) as u128);
    }
    drop(h);
    let mut h = Hash::new("dense_neg");
    for x in -20..20 {
        h.add(dense_neg(bb(x)) as u128);
    }
    for &x in &v {
        h.add(dense_neg(bb(x as i32)) as u128);
    }
    h.add(dense_neg(bb(i32::MIN)) as u128 ^ (dense_neg(bb(i32::MAX)) as u128) << 64);
    drop(h);
    let mut h = Hash::new("offset_dense");
    for x in 990..1020 {
        h.add(offset_dense(bb(x)) as u128);
    }
    for &x in &v {
        h.add(offset_dense(bb(x as u64)) as u128);
        h.add(offset_dense(bb(!(x as u64 & 31))) as u128);
    }
    drop(h);
    let mut h = Hash::new("sparse");
    for x in [i64::MIN, -1_000_000_007, -65536, -65535, -1, 0, 1, 7, 255, 256, 65535, 1 << 32, (1 << 40) + 3, i64::MAX, i64::MAX - 1] {
        h.add(sparse_i64(bb(x)) as u128);
    }
    for &x in &v {
        h.add(sparse_i64(bb(x as i64)) as u128);
        h.add(sparse_i128(bb(x as i128)) as u128);
        h.add(sparse_i128(bb((x as i128) >> 64)) as u128);
    }
    for x in [i128::MIN, -1, 0, 1, 1 << 64, (1 << 64) - 1, -(1 << 64), i128::MAX, 2, -2] {
        h.add(sparse_i128(bb(x)) as u128);
    }
    drop(h);
    let mut h = Hash::new("ranges");
    for x in i8::MIN..=i8::MAX {
        h.add(ranges_i8(bb(x)) as u128);
    }
    for x in (0..=u16::MAX).step_by(37).chain([0x7f, 0x80, 0x7ff, 0x800, 0xd7ff, 0xd800, 0xdfff, 0xe000, 0xffff]) {
        h.add(ranges_u16(bb(x)) as u128);
    }
    for c in ['a', 'z', 'A', 'Z', '0', '9', ' ', '\t', '\u{7f}', '\u{80}', '\u{7ff}', '\u{800}', '\u{ffff}', '\u{10000}', char::MAX, '@', '['] {
        h.add(char_class(bb(c)) as u128);
    }
    drop(h);
    let mut h = Hash::new("enums");
    for x in -310i16..1010 {
        let e = neg_from(bb(x));
        h.add(e.map_or(77, |e| neg_enum(bb(e)) as u128 ^ (e as i16 as u16 as u128) << 8));
    }
    let shapes = [
        Shape::Unit,
        Shape::Pair(0, -5),
        Shape::Pair(0, 5),
        Shape::Pair(200, -1),
        Shape::Big(1 << 61),
        Shape::Big(17),
        Shape::Text(""),
        Shape::Text("forge"),
        Shape::Nested(None),
        Shape::Nested(Some(true)),
        Shape::Nested(Some(false)),
    ];
    for s in shapes {
        h.add(shape(bb(s)) as u128);
    }
    drop(h);
    let mut h = Hash::new("machine");
    let mut r = Rng::new(5);
    for len in 1..60 {
        let code: Vec<u8> = (0..len).map(|_| r.next() as u8).collect();
        h.add(machine(bb(&code)) as u128);
    }
}
