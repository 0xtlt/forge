// SM3 (`_mm_sm3msg1_epi32`, `_mm_sm3msg2_epi32`, `_mm_sm3rnds2_epi32`) and
// SM4 (`_mm*_sm4key4_epi32`, `_mm*_sm4rnds4_epi32`): SM3 and SM4 built on
// them must give the GB/T 32905-2016 and GB/T 32907-2016 test vectors, and
// each instruction must match a scalar model of the SDM pseudo-code on random
// inputs. The model is checked against the same vectors on any CPU. Forge
// emulates the instructions, so `--emulated` runs them whatever the CPU;
// otherwise they only run when the CPU has SM3 and SM4.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::{arch::x86_64::*, hint::black_box, mem::transmute};

    type D4 = [u32; 4];

    #[rustfmt::skip]
    const SBOX: [u8; 256] = [
        0xd6, 0x90, 0xe9, 0xfe, 0xcc, 0xe1, 0x3d, 0xb7, 0x16, 0xb6, 0x14, 0xc2, 0x28, 0xfb, 0x2c, 0x05,
        0x2b, 0x67, 0x9a, 0x76, 0x2a, 0xbe, 0x04, 0xc3, 0xaa, 0x44, 0x13, 0x26, 0x49, 0x86, 0x06, 0x99,
        0x9c, 0x42, 0x50, 0xf4, 0x91, 0xef, 0x98, 0x7a, 0x33, 0x54, 0x0b, 0x43, 0xed, 0xcf, 0xac, 0x62,
        0xe4, 0xb3, 0x1c, 0xa9, 0xc9, 0x08, 0xe8, 0x95, 0x80, 0xdf, 0x94, 0xfa, 0x75, 0x8f, 0x3f, 0xa6,
        0x47, 0x07, 0xa7, 0xfc, 0xf3, 0x73, 0x17, 0xba, 0x83, 0x59, 0x3c, 0x19, 0xe6, 0x85, 0x4f, 0xa8,
        0x68, 0x6b, 0x81, 0xb2, 0x71, 0x64, 0xda, 0x8b, 0xf8, 0xeb, 0x0f, 0x4b, 0x70, 0x56, 0x9d, 0x35,
        0x1e, 0x24, 0x0e, 0x5e, 0x63, 0x58, 0xd1, 0xa2, 0x25, 0x22, 0x7c, 0x3b, 0x01, 0x21, 0x78, 0x87,
        0xd4, 0x00, 0x46, 0x57, 0x9f, 0xd3, 0x27, 0x52, 0x4c, 0x36, 0x02, 0xe7, 0xa0, 0xc4, 0xc8, 0x9e,
        0xea, 0xbf, 0x8a, 0xd2, 0x40, 0xc7, 0x38, 0xb5, 0xa3, 0xf7, 0xf2, 0xce, 0xf9, 0x61, 0x15, 0xa1,
        0xe0, 0xae, 0x5d, 0xa4, 0x9b, 0x34, 0x1a, 0x55, 0xad, 0x93, 0x32, 0x30, 0xf5, 0x8c, 0xb1, 0xe3,
        0x1d, 0xf6, 0xe2, 0x2e, 0x82, 0x66, 0xca, 0x60, 0xc0, 0x29, 0x23, 0xab, 0x0d, 0x53, 0x4e, 0x6f,
        0xd5, 0xdb, 0x37, 0x45, 0xde, 0xfd, 0x8e, 0x2f, 0x03, 0xff, 0x6a, 0x72, 0x6d, 0x6c, 0x5b, 0x51,
        0x8d, 0x1b, 0xaf, 0x92, 0xbb, 0xdd, 0xbc, 0x7f, 0x11, 0xd9, 0x5c, 0x41, 0x1f, 0x10, 0x5a, 0xd8,
        0x0a, 0xc1, 0x31, 0x88, 0xa5, 0xcd, 0x7b, 0xbd, 0x2d, 0x74, 0xd0, 0x12, 0xb8, 0xe5, 0xb4, 0xb0,
        0x89, 0x69, 0x97, 0x4a, 0x0c, 0x96, 0x77, 0x7e, 0x65, 0xb9, 0xf1, 0x09, 0xc5, 0x6e, 0xc6, 0x84,
        0x18, 0xf0, 0x7d, 0xec, 0x3a, 0xdc, 0x4d, 0x20, 0x79, 0xee, 0x5f, 0x3e, 0xd7, 0xcb, 0x39, 0x48,
    ];

    // Scalar models of the SDM pseudo-code.

    fn p0(x: u32) -> u32 {
        x ^ x.rotate_left(9) ^ x.rotate_left(17)
    }
    fn p1(x: u32) -> u32 {
        x ^ x.rotate_left(15) ^ x.rotate_left(23)
    }

    fn msg1_model(a: D4, b: D4, c: D4) -> D4 {
        std::array::from_fn(|i| p1(a[i] ^ c[i] ^ if i < 3 { b[i].rotate_left(15) } else { 0 }))
    }

    fn msg2_model(a: D4, b: D4, c: D4) -> D4 {
        let mut w: D4 = std::array::from_fn(|i| b[i].rotate_left(7) ^ c[i] ^ a[i]);
        w[3] ^= w[0].rotate_left(6) ^ w[0].rotate_left(15) ^ w[0].rotate_left(30);
        w
    }

    // a = [H, G, D, C] (not yet rotated), b = [F, E, B, A], c = [W0, W1, W4, W5].
    fn rnds2_model(a: D4, b: D4, c: D4, imm: u32) -> D4 {
        let round = imm & 0x3e;
        let [mut f, mut e, mut bb, mut aa] = b;
        let (mut cc, mut d) = (a[3].rotate_left(9), a[2].rotate_left(9));
        let (mut g, mut h) = (a[1].rotate_left(19), a[0].rotate_left(19));
        let mut k = if round < 16 {
            0x79cc4519u32
        } else {
            0x7a879d8a
        }
        .rotate_left(round);
        for i in 0..2 {
            let s1 = aa
                .rotate_left(12)
                .wrapping_add(e)
                .wrapping_add(k)
                .rotate_left(7);
            let s2 = s1 ^ aa.rotate_left(12);
            let (ff, gg) = if round < 16 {
                (aa ^ bb ^ cc, e ^ f ^ g)
            } else {
                ((aa & bb) | (aa & cc) | (bb & cc), (e & f) | (!e & g))
            };
            let t1 = ff
                .wrapping_add(d)
                .wrapping_add(s2)
                .wrapping_add(c[i] ^ c[i + 2]);
            let t2 = gg.wrapping_add(h).wrapping_add(s1).wrapping_add(c[i]);
            (d, cc, bb, aa) = (cc, bb.rotate_left(9), aa, t1);
            (h, g, f, e) = (g, f.rotate_left(19), e, p0(t2));
            k = k.rotate_left(1);
        }
        [f, e, bb, aa]
    }

    fn tau(x: u32) -> u32 {
        u32::from_le_bytes(x.to_le_bytes().map(|b| SBOX[b as usize]))
    }

    fn sm4_model(key: bool, a: D4, b: D4) -> D4 {
        let mut p = a.to_vec();
        for j in 0..4 {
            let t = tau(p[j + 1] ^ p[j + 2] ^ p[j + 3] ^ b[j]);
            let l = if key {
                t ^ t.rotate_left(13) ^ t.rotate_left(23)
            } else {
                t ^ t.rotate_left(2) ^ t.rotate_left(10) ^ t.rotate_left(18) ^ t.rotate_left(24)
            };
            p.push(p[j] ^ l);
        }
        [p[4], p[5], p[6], p[7]]
    }

    // The instructions.

    #[target_feature(enable = "sm3,avx")]
    unsafe fn msg1(a: D4, b: D4, c: D4) -> D4 {
        transmute(_mm_sm3msg1_epi32(transmute(a), transmute(b), transmute(c)))
    }
    #[target_feature(enable = "sm3,avx")]
    unsafe fn msg2(a: D4, b: D4, c: D4) -> D4 {
        transmute(_mm_sm3msg2_epi32(transmute(a), transmute(b), transmute(c)))
    }
    #[target_feature(enable = "sm3,avx")]
    unsafe fn rnds2(a: D4, b: D4, c: D4, imm: u32) -> D4 {
        let (a, b, c) = (transmute(a), transmute(b), transmute(c));
        macro_rules! rounds {
            ($($r:literal)*) => {
                match imm {
                    $($r => _mm_sm3rnds2_epi32::<$r>(a, b, c),)*
                    _ => unreachable!(),
                }
            };
        }
        transmute(
            rounds!(0 2 4 6 8 10 12 14 16 18 20 22 24 26 28 30 32 34 36 38 40 42 44 46 48 50 52 54 56 58 60 62),
        )
    }
    #[target_feature(enable = "sm4,avx")]
    unsafe fn sm4_128(key: bool, a: D4, b: D4) -> D4 {
        let (a, b) = (transmute(a), transmute(b));
        transmute(if key {
            _mm_sm4key4_epi32(a, b)
        } else {
            _mm_sm4rnds4_epi32(a, b)
        })
    }
    #[target_feature(enable = "sm4,avx")]
    unsafe fn sm4_256(key: bool, a: [u32; 8], b: [u32; 8]) -> [u32; 8] {
        let (a, b) = (transmute(a), transmute(b));
        transmute(if key {
            _mm256_sm4key4_epi32(a, b)
        } else {
            _mm256_sm4rnds4_epi32(a, b)
        })
    }

    struct Ops {
        msg1: fn(D4, D4, D4) -> D4,
        msg2: fn(D4, D4, D4) -> D4,
        rnds2: fn(D4, D4, D4, u32) -> D4,
        sm4: fn(bool, D4, D4) -> D4,
    }

    // SM3 whose message expansion and compression only use `ops`.
    fn sm3(ops: &Ops, msg: &[u8]) -> [u32; 8] {
        let mut data = msg.to_vec();
        data.push(0x80);
        while data.len() % 64 != 56 {
            data.push(0);
        }
        data.extend_from_slice(&(msg.len() as u64 * 8).to_be_bytes());
        let mut v: [u32; 8] = [
            0x7380166f, 0x4914b2b9, 0x172442d7, 0xda8a0600, 0xa96f30bc, 0x163138aa, 0xe38dee4d,
            0xb0fb0e4e,
        ];
        for block in data.chunks(64) {
            let mut w = [0u32; 68];
            for j in 0..16 {
                w[j] = u32::from_be_bytes(block[4 * j..4 * j + 4].try_into().unwrap());
            }
            let q = |w: &[u32; 68], s: usize| -> D4 { w[s..s + 4].try_into().unwrap() };
            for j in (16..68).step_by(4) {
                let t = (ops.msg1)(
                    q(&w, j - 9),
                    [w[j - 3], w[j - 2], w[j - 1], 0],
                    q(&w, j - 16),
                );
                let r = (ops.msg2)(t, q(&w, j - 13), q(&w, j - 6));
                w[j..j + 4].copy_from_slice(&r);
            }
            let [a, b, c, d, e, f, g, h] = v;
            let mut abef = [f, e, b, a];
            let mut cdgh = [
                h.rotate_right(19),
                g.rotate_right(19),
                d.rotate_right(9),
                c.rotate_right(9),
            ];
            for j in (0..64).step_by(2) {
                let next = (ops.rnds2)(cdgh, abef, [w[j], w[j + 1], w[j + 4], w[j + 5]], j as u32);
                cdgh = abef;
                abef = next;
            }
            let [f, e, b, a] = abef;
            let [h, g, d, c] = cdgh;
            let (c, d, g, h) = (
                c.rotate_left(9),
                d.rotate_left(9),
                g.rotate_left(19),
                h.rotate_left(19),
            );
            for (s, x) in v.iter_mut().zip([a, b, c, d, e, f, g, h]) {
                *s ^= x;
            }
        }
        v
    }

    // SM4 encryption of one block, with the key schedule and rounds on `ops`.
    fn sm4_encrypt(ops: &Ops, key: [u8; 16], block: [u8; 16]) -> [u8; 16] {
        let words = |b: [u8; 16]| -> D4 {
            std::array::from_fn(|i| u32::from_be_bytes(b[4 * i..4 * i + 4].try_into().unwrap()))
        };
        let fk = [0xa3b1bac6, 0x56aa3350, 0x677d9197, 0xb27022dc];
        let ck =
            |i: usize| u32::from_be_bytes(std::array::from_fn(|j| ((4 * i + j) * 7 % 256) as u8));
        let mut k: D4 = std::array::from_fn(|i| words(key)[i] ^ fk[i]);
        let mut x = words(block);
        for r in 0..8 {
            k = (ops.sm4)(true, k, std::array::from_fn(|i| ck(4 * r + i)));
            x = (ops.sm4)(false, x, k);
        }
        let mut out = [0u8; 16];
        for (i, w) in x.iter().rev().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&w.to_be_bytes());
        }
        out
    }

    fn hex(b: &[u8]) -> String {
        b.iter().map(|b| format!("{b:02x}")).collect()
    }

    fn check(ops: &Ops, what: &str) {
        let abc = sm3(ops, black_box(b"abc"))
            .map(|w| format!("{w:08x}"))
            .concat();
        assert_eq!(
            abc, "66c7f0f462eeedd9d1f2d46bdc10e4e24167c4875cf2f7a2297da02b8f4ba8e0",
            "{what} SM3(abc)"
        );
        let long = sm3(ops, black_box(&b"abcd".repeat(16)))
            .map(|w| format!("{w:08x}"))
            .concat();
        assert_eq!(
            long, "debe9ff92275b8a138604889c18e5a4d6fdb70e5387e5765293dcba39c0c5732",
            "{what} SM3(abcd x16)"
        );
        let key = [
            0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54,
            0x32, 0x10,
        ];
        assert_eq!(
            hex(&sm4_encrypt(ops, black_box(key), black_box(key))),
            "681edf34d206965e86b3e94f536e4246",
            "{what} SM4"
        );
    }

    pub fn run() {
        let model = Ops {
            msg1: msg1_model,
            msg2: msg2_model,
            rnds2: rnds2_model,
            sm4: sm4_model,
        };
        check(&model, "model");
        let emulated = std::env::args().any(|a| a == "--emulated");
        let detected = is_x86_feature_detected!("sm3")
            && is_x86_feature_detected!("sm4")
            && is_x86_feature_detected!("avx");
        if !emulated && !detected {
            println!("sm3/sm4: model ok, instructions skipped");
            return;
        }
        let hw = Ops {
            msg1: |a, b, c| unsafe { msg1(a, b, c) },
            msg2: |a, b, c| unsafe { msg2(a, b, c) },
            rnds2: |a, b, c, r| unsafe { rnds2(a, b, c, r) },
            sm4: |k, a, b| unsafe { sm4_128(k, a, b) },
        };
        check(&hw, "instructions");
        let mut s = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s as u32
        };
        let mut checked = 0;
        for n in 0..256 {
            let a: D4 = black_box(std::array::from_fn(|_| next()));
            let b: D4 = black_box(std::array::from_fn(|_| next()));
            let c: D4 = black_box(std::array::from_fn(|_| next()));
            let round = 2 * (n % 32);
            assert_eq!(
                unsafe { msg1(a, b, c) },
                msg1_model(a, b, c),
                "msg1 {a:x?} {b:x?} {c:x?}"
            );
            assert_eq!(
                unsafe { msg2(a, b, c) },
                msg2_model(a, b, c),
                "msg2 {a:x?} {b:x?} {c:x?}"
            );
            assert_eq!(
                unsafe { rnds2(a, b, c, round) },
                rnds2_model(a, b, c, round),
                "rnds2 {round} {a:x?} {b:x?} {c:x?}"
            );
            for key in [true, false] {
                assert_eq!(
                    unsafe { sm4_128(key, a, b) },
                    sm4_model(key, a, b),
                    "sm4 key={key} {a:x?} {b:x?}"
                );
                let wide = unsafe {
                    sm4_256(
                        key,
                        [a, c].concat().try_into().unwrap(),
                        [b, a].concat().try_into().unwrap(),
                    )
                };
                assert_eq!(
                    wide[..4],
                    sm4_model(key, a, b),
                    "256 sm4 key={key} low lane"
                );
                assert_eq!(
                    wide[4..],
                    sm4_model(key, c, a),
                    "256 sm4 key={key} high lane"
                );
            }
            checked += 7;
        }
        println!("sm3/sm4: test vectors and {checked} random cases ok");
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
