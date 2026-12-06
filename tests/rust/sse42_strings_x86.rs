// SSE4.2 packed string compares (`pcmp{i,e}str{i,m}` and their flag forms)
// against a plain-Rust model of the SDM's section 4.1. The hardware checks run
// when sse4.2 is detected, or with the `native` argument (Forge hides sse4.2
// from `cpuid`, so that is how its lowering is exercised on a capable CPU).
#[cfg(target_arch = "x86_64")]
mod x86 {
use std::{arch::x86_64::*, hint::black_box, mem::transmute};

struct Model {
    r2: u32,
    la: usize,
    lb: usize,
    n: usize,
    words: bool,
}

fn elem(x: &[u8; 16], i: usize, words: bool, signed: bool) -> i32 {
    match (words, signed) {
        (false, false) => x[i] as i32,
        (false, true) => x[i] as i8 as i32,
        (true, false) => u16::from_le_bytes([x[2 * i], x[2 * i + 1]]) as i32,
        (true, true) => i16::from_le_bytes([x[2 * i], x[2 * i + 1]]) as i32,
    }
}

// `lens`: explicit (la, lb), or None for the implicit-length forms.
fn model(a: &[u8; 16], b: &[u8; 16], lens: Option<(i32, i32)>, imm: u8) -> Model {
    let words = imm & 1 != 0;
    let signed = imm & 2 != 0;
    let mode = (imm >> 2) & 3;
    let polarity = (imm >> 4) & 3;
    let n = if words { 8 } else { 16 };
    let length = |x: &[u8; 16], explicit: Option<i32>| match explicit {
        Some(l) => (l.unsigned_abs().min(n as u32)) as usize,
        None => (0..n).find(|&i| elem(x, i, words, false) == 0).unwrap_or(n),
    };
    let la = length(a, lens.map(|l| l.0));
    let lb = length(b, lens.map(|l| l.1));
    // BoolRes[j, i] for b[j] and a[i], with the SDM's override of invalid pairs.
    let bool_res = |j: usize, i: usize| -> bool {
        let (av, bv) = (elem(a, i, words, signed), elem(b, j, words, signed));
        let (a_ok, b_ok) = (i < la, j < lb);
        match (a_ok, b_ok) {
            (false, false) => mode >= 2,
            (false, true) => mode == 3,
            (true, false) => false,
            (true, true) => match mode {
                0 | 2 | 3 => av == bv,
                _ => if i % 2 == 0 { bv >= av } else { bv <= av },
            },
        }
    };
    let mut r1 = 0u32;
    for j in 0..n {
        let bit = match mode {
            0 => (0..n).any(|i| bool_res(j, i)),
            1 => (0..n).step_by(2).any(|i| bool_res(j, i) && bool_res(j, i + 1)),
            2 => bool_res(j, j),
            _ => (j..n).all(|k| bool_res(k, k - j)),
        };
        r1 |= (bit as u32) << j;
    }
    let full = (1u32 << n) - 1;
    let r2 = match polarity {
        0 | 2 => r1,
        1 => !r1 & full,
        _ => (0..n).fold(0, |acc, j| acc | ((((r1 >> j) & 1) ^ (j < lb) as u32) << j)),
    };
    Model { r2, la, lb, n, words }
}

impl Model {
    fn index(&self, imm: u8) -> i32 {
        if self.r2 == 0 {
            self.n as i32
        } else if imm & 0x40 != 0 {
            31 - self.r2.leading_zeros() as i32
        } else {
            self.r2.trailing_zeros() as i32
        }
    }
    fn mask(&self, imm: u8) -> [u8; 16] {
        let mut out = [0u8; 16];
        if imm & 0x40 == 0 {
            out[..2].copy_from_slice(&(self.r2 as u16).to_le_bytes());
        } else {
            let size = if self.words { 2 } else { 1 };
            for j in 0..self.n {
                if (self.r2 >> j) & 1 != 0 {
                    out[j * size..(j + 1) * size].fill(0xff);
                }
            }
        }
        out
    }
    // [a, c, o, s, z]
    fn flags(&self) -> [i32; 5] {
        let c = (self.r2 != 0) as i32;
        let z = (self.lb < self.n) as i32;
        [(c == 0 && z == 0) as i32, c, (self.r2 & 1) as i32, (self.la < self.n) as i32, z]
    }
}

#[inline(never)]
#[target_feature(enable = "sse4.2")]
unsafe fn implicit<const IMM: i32>(a: [u8; 16], b: [u8; 16]) -> (i32, [u8; 16], [i32; 5]) {
    let (a, b): (__m128i, __m128i) = (transmute(a), transmute(b));
    (
        _mm_cmpistri::<IMM>(a, b),
        transmute(_mm_cmpistrm::<IMM>(a, b)),
        [
            _mm_cmpistra::<IMM>(a, b),
            _mm_cmpistrc::<IMM>(a, b),
            _mm_cmpistro::<IMM>(a, b),
            _mm_cmpistrs::<IMM>(a, b),
            _mm_cmpistrz::<IMM>(a, b),
        ],
    )
}

#[inline(never)]
#[target_feature(enable = "sse4.2")]
unsafe fn explicit<const IMM: i32>(a: [u8; 16], la: i32, b: [u8; 16], lb: i32) -> (i32, [u8; 16], [i32; 5]) {
    let (a, b): (__m128i, __m128i) = (transmute(a), transmute(b));
    (
        _mm_cmpestri::<IMM>(a, la, b, lb),
        transmute(_mm_cmpestrm::<IMM>(a, la, b, lb)),
        [
            _mm_cmpestra::<IMM>(a, la, b, lb),
            _mm_cmpestrc::<IMM>(a, la, b, lb),
            _mm_cmpestro::<IMM>(a, la, b, lb),
            _mm_cmpestrs::<IMM>(a, la, b, lb),
            _mm_cmpestrz::<IMM>(a, la, b, lb),
        ],
    )
}

fn str16(s: &[u8]) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[..s.len()].copy_from_slice(s);
    out
}

fn words16(w: &[u16]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for (i, v) in w.iter().enumerate() {
        out[2 * i..2 * i + 2].copy_from_slice(&v.to_le_bytes());
    }
    out
}

fn inputs() -> Vec<[u8; 16]> {
    let mut v = vec![
        [0u8; 16],
        str16(b"hello world 1234"),
        str16(b"hello\0world\0abc\0"),
        str16(b"az09"),
        str16(b"AZaz09"),
        str16(b"abc"),
        str16(b"ab"),
        str16(b"a"),
        str16(b"xxabcxxabcxxxxab"),
        str16(b"   Hello"),
        str16(b"Hello"),
        str16(b"hello! good-bye!"),
        str16(b"\r\n\t"),
        str16(b":;<=>?@[\\]^_`abc"),
        str16(b"0123456789abcdef"),
        str16(b"\x80\xff\x01\x7f\0"),
        str16(b"\xff\xfe\xfd\xfc\xfb\xfa\xf9\xf8\xf7\xf6\xf5\xf4\xf3\xf2\xf1\xf0"),
        str16(b"aaaaaaaaaaaaaaaa"),
        str16(b"aaaaaaaaaaaaaaab"),
        words16(&[0x41, 0x42, 0x43]),
        words16(&[0x41, 0x1234, 0x8000, 0xffff, 0x7fff, 0x0100, 0x00ff, 0x42]),
        words16(&[0x0041, 0x0000, 0x0042]),
        words16(&[0x7a, 0x61, 0x39, 0x30]),
        words16(&[0xffff, 0x8000, 0x0001, 0x7fff, 0xfffe, 0x8001, 0x7ffe, 0x0002]),
    ];
    let mut state = 0x9e3779b97f4a7c15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let alphabet = [0u8, 0, 1, 2, 3, b'a', b'b', b'z', 0x80, 0xff, 0x7f];
    for round in 0..10 {
        let mut x = [0u8; 16];
        let limit = 4 + round % 13;
        for (i, b) in x.iter_mut().enumerate() {
            *b = if i < limit { alphabet[(next() % alphabet.len() as u64) as usize] } else { 0 };
        }
        v.push(x);
    }
    v
}

const LENGTHS: [i32; 13] = [0, 1, 3, 8, 15, 16, 17, -1, -5, -16, -17, 100, -1000];

fn check<const IMM: i32>(cases: &[[u8; 16]], hash: &mut u64) {
    let imm = IMM as u8;
    let note = |h: &mut u64, r: (i32, [u8; 16], [i32; 5])| {
        let mix = |h: &mut u64, v: u64| *h = (*h ^ v).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(17);
        mix(h, r.0 as u64);
        let m = u128::from_le_bytes(r.1);
        mix(h, m as u64);
        mix(h, (m >> 64) as u64);
        for f in r.2 {
            mix(h, f as u64);
        }
    };
    let mut pair = 0usize;
    for a in cases {
        for b in cases {
            let (a, b) = (black_box(*a), black_box(*b));
            let m = model(&a, &b, None, imm);
            let got = unsafe { implicit::<IMM>(a, b) };
            let msg = format!("implicit imm={imm:#04x} a={a:02x?} b={b:02x?}");
            assert_eq!(got.0, m.index(imm), "index {msg}");
            assert_eq!(got.1, m.mask(imm), "mask {msg}");
            assert_eq!(got.2, m.flags(), "flags {msg}");
            note(hash, got);
            pair += 1;
            for k in 0..3 {
                let la = LENGTHS[(pair + k) % LENGTHS.len()];
                let lb = LENGTHS[(pair * 5 + 3 * k + 1) % LENGTHS.len()];
                let m = model(&a, &b, Some((la, lb)), imm);
                let got = unsafe { explicit::<IMM>(a, black_box(la), b, black_box(lb)) };
                let msg = format!("explicit imm={imm:#04x} a={a:02x?} la={la} b={b:02x?} lb={lb}");
                assert_eq!(got.0, m.index(imm), "index {msg}");
                assert_eq!(got.1, m.mask(imm), "mask {msg}");
                assert_eq!(got.2, m.flags(), "flags {msg}");
                note(hash, got);
            }
        }
    }
}

macro_rules! each {
    ($cases:expr, $hash:expr; $($imm:literal)*) => { $( check::<$imm>($cases, $hash); )* };
}

pub fn run() {
    let detected = is_x86_feature_detected!("sse4.2");
    let native = std::env::args().any(|s| s == "native");
    let mut hash = 0u64;
    if detected || native {
        let cases = inputs();
        each!(&cases, &mut hash;
            0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15
            16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
            32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47
            48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63
            64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79
            80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95
            96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111
            112 113 114 115 116 117 118 119 120 121 122 123 124 125 126 127);
    }
    println!("sse42 strings: {hash:016x}");
}
}
fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
