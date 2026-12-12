// SHA512 (`_mm256_sha512msg1_epi64`, `_mm256_sha512msg2_epi64`,
// `_mm256_sha512rnds2_epi64`): a SHA-512 built on them must give the FIPS
// 180-4 digests, and each instruction must match a scalar model of the SDM
// pseudo-code on random inputs. Forge emulates the instructions, so
// `--emulated` runs them whatever the CPU; otherwise they only run when the
// CPU has SHA512.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::{arch::x86_64::*, hint::black_box, mem::transmute};

    #[rustfmt::skip]
    const K: [u64; 80] = [
        0x428a2f98d728ae22, 0x7137449123ef65cd, 0xb5c0fbcfec4d3b2f, 0xe9b5dba58189dbbc, 0x3956c25bf348b538,
        0x59f111f1b605d019, 0x923f82a4af194f9b, 0xab1c5ed5da6d8118, 0xd807aa98a3030242, 0x12835b0145706fbe,
        0x243185be4ee4b28c, 0x550c7dc3d5ffb4e2, 0x72be5d74f27b896f, 0x80deb1fe3b1696b1, 0x9bdc06a725c71235,
        0xc19bf174cf692694, 0xe49b69c19ef14ad2, 0xefbe4786384f25e3, 0x0fc19dc68b8cd5b5, 0x240ca1cc77ac9c65,
        0x2de92c6f592b0275, 0x4a7484aa6ea6e483, 0x5cb0a9dcbd41fbd4, 0x76f988da831153b5, 0x983e5152ee66dfab,
        0xa831c66d2db43210, 0xb00327c898fb213f, 0xbf597fc7beef0ee4, 0xc6e00bf33da88fc2, 0xd5a79147930aa725,
        0x06ca6351e003826f, 0x142929670a0e6e70, 0x27b70a8546d22ffc, 0x2e1b21385c26c926, 0x4d2c6dfc5ac42aed,
        0x53380d139d95b3df, 0x650a73548baf63de, 0x766a0abb3c77b2a8, 0x81c2c92e47edaee6, 0x92722c851482353b,
        0xa2bfe8a14cf10364, 0xa81a664bbc423001, 0xc24b8b70d0f89791, 0xc76c51a30654be30, 0xd192e819d6ef5218,
        0xd69906245565a910, 0xf40e35855771202a, 0x106aa07032bbd1b8, 0x19a4c116b8d2d0c8, 0x1e376c085141ab53,
        0x2748774cdf8eeb99, 0x34b0bcb5e19b48a8, 0x391c0cb3c5c95a63, 0x4ed8aa4ae3418acb, 0x5b9cca4f7763e373,
        0x682e6ff3d6b2b8a3, 0x748f82ee5defb2fc, 0x78a5636f43172f60, 0x84c87814a1f0ab72, 0x8cc702081a6439ec,
        0x90befffa23631e28, 0xa4506cebde82bde9, 0xbef9a3f7b2c67915, 0xc67178f2e372532b, 0xca273eceea26619c,
        0xd186b8c721c0c207, 0xeada7dd6cde0eb1e, 0xf57d4f7fee6ed178, 0x06f067aa72176fba, 0x0a637dc5a2c898a6,
        0x113f9804bef90dae, 0x1b710b35131c471b, 0x28db77f523047d84, 0x32caab7b40c72493, 0x3c9ebe0a15c9bebc,
        0x431d67c49c100d4c, 0x4cc5d4becb3e42b6, 0x597f299cfc657e2a, 0x5fcb6fab3ad6faec, 0x6c44198c4a475817,
    ];

    type Q4 = [u64; 4];

    fn s0(x: u64) -> u64 {
        x.rotate_right(1) ^ x.rotate_right(8) ^ (x >> 7)
    }
    fn s1(x: u64) -> u64 {
        x.rotate_right(19) ^ x.rotate_right(61) ^ (x >> 6)
    }

    fn msg1_model(a: Q4, b: [u64; 2]) -> Q4 {
        let w = [a[0], a[1], a[2], a[3], b[0]];
        std::array::from_fn(|i| w[i].wrapping_add(s0(w[i + 1])))
    }

    fn msg2_model(a: Q4, b: Q4) -> Q4 {
        let mut w = [0u64; 6];
        w[0] = b[2];
        w[1] = b[3];
        for i in 0..4 {
            w[i + 2] = a[i].wrapping_add(s1(w[i]));
        }
        [w[2], w[3], w[4], w[5]]
    }

    // srcdest = [H, G, D, C], src1 = [F, E, B, A]; returns the new [F, E, B, A].
    fn rnds2_model(cdgh: Q4, abef: Q4, wk: [u64; 2]) -> Q4 {
        let [mut f, mut e, mut b, mut a] = abef;
        let [mut h, mut g, mut d, mut c] = cdgh;
        for k in wk {
            let ch = (e & f) ^ (g & !e);
            let big1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let t1 = ch.wrapping_add(big1).wrapping_add(k).wrapping_add(h);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let big0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            (h, g, f, e, d, c, b, a) = (
                g,
                f,
                e,
                t1.wrapping_add(d),
                c,
                b,
                a,
                t1.wrapping_add(maj.wrapping_add(big0)),
            );
        }
        [f, e, b, a]
    }

    #[target_feature(enable = "sha512,avx")]
    unsafe fn msg1(a: Q4, b: [u64; 2]) -> Q4 {
        transmute(_mm256_sha512msg1_epi64(transmute(a), transmute(b)))
    }
    #[target_feature(enable = "sha512,avx")]
    unsafe fn msg2(a: Q4, b: Q4) -> Q4 {
        transmute(_mm256_sha512msg2_epi64(transmute(a), transmute(b)))
    }
    #[target_feature(enable = "sha512,avx")]
    unsafe fn rnds2(cdgh: Q4, abef: Q4, wk: [u64; 2]) -> Q4 {
        transmute(_mm256_sha512rnds2_epi64(
            transmute(cdgh),
            transmute(abef),
            transmute(wk),
        ))
    }

    struct Ops {
        msg1: fn(Q4, [u64; 2]) -> Q4,
        msg2: fn(Q4, Q4) -> Q4,
        rnds2: fn(Q4, Q4, [u64; 2]) -> Q4,
    }

    // SHA-512 whose message schedule and rounds only use `ops`.
    fn sha512(ops: &Ops, msg: &[u8]) -> [u64; 8] {
        let mut data = msg.to_vec();
        data.push(0x80);
        while data.len() % 128 != 112 {
            data.push(0);
        }
        data.extend_from_slice(&(msg.len() as u128 * 8).to_be_bytes());
        let mut hs: [u64; 8] = [
            0x6a09e667f3bcc908,
            0xbb67ae8584caa73b,
            0x3c6ef372fe94f82b,
            0xa54ff53a5f1d36f1,
            0x510e527fade682d1,
            0x9b05688c2b3e6c1f,
            0x1f83d9abfb41bd6b,
            0x5be0cd19137e2179,
        ];
        for block in data.chunks(128) {
            let mut w = [0u64; 80];
            for t in 0..16 {
                w[t] = u64::from_be_bytes(block[8 * t..8 * t + 8].try_into().unwrap());
            }
            for t in (16..80).step_by(4) {
                // msg1: w[t-16+i] + s0(w[t-15+i]); add w[t-7+i]; msg2 adds s1(w[t-2+i]).
                let m = (ops.msg1)(w[t - 16..t - 12].try_into().unwrap(), [w[t - 12], 0]);
                let m: Q4 = std::array::from_fn(|i| m[i].wrapping_add(w[t - 7 + i]));
                let r = (ops.msg2)(m, [0, 0, w[t - 2], w[t - 1]]);
                w[t..t + 4].copy_from_slice(&r);
            }
            let [a, b, c, d, e, f, g, h] = hs;
            let (mut abef, mut cdgh) = ([f, e, b, a], [h, g, d, c]);
            for t in (0..80).step_by(2) {
                let wk = [w[t].wrapping_add(K[t]), w[t + 1].wrapping_add(K[t + 1])];
                let next = (ops.rnds2)(cdgh, abef, wk);
                cdgh = abef;
                abef = next;
            }
            let [f, e, b, a] = abef;
            let [h, g, d, c] = cdgh;
            for (s, v) in hs.iter_mut().zip([a, b, c, d, e, f, g, h]) {
                *s = s.wrapping_add(v);
            }
        }
        hs
    }

    fn hex(h: [u64; 8]) -> String {
        h.iter().map(|w| format!("{w:016x}")).collect()
    }

    pub fn run() {
        let digests = [
            (&b""[..], "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e"),
            (&b"abc"[..], "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"),
            (
                &b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"[..],
                "8e959b75dae313da8cf4f72814fc143f8f7779c6eb9f7fa17299aeadb6889018501d289e4900f7e4331b99dec4b5433ac7d329eeb6dd26545e96e55b874be909",
            ),
        ];
        // The model itself must give the FIPS 180-4 digests on any CPU.
        let model = Ops {
            msg1: msg1_model,
            msg2: msg2_model,
            rnds2: rnds2_model,
        };
        for (msg, want) in digests {
            assert_eq!(
                hex(sha512(&model, black_box(msg))),
                want,
                "model SHA-512 of {:?}",
                String::from_utf8_lossy(msg)
            );
        }
        let emulated = std::env::args().any(|a| a == "--emulated");
        if !emulated && !(is_x86_feature_detected!("sha512") && is_x86_feature_detected!("avx")) {
            println!("sha512: model ok, instructions skipped");
            return;
        }
        let hw = Ops {
            msg1: |a, b| unsafe { msg1(a, b) },
            msg2: |a, b| unsafe { msg2(a, b) },
            rnds2: |a, b, k| unsafe { rnds2(a, b, k) },
        };
        for (msg, want) in digests {
            assert_eq!(
                hex(sha512(&hw, black_box(msg))),
                want,
                "SHA-512 of {:?}",
                String::from_utf8_lossy(msg)
            );
        }
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut checked = 0;
        for _ in 0..200 {
            let a: Q4 = black_box(std::array::from_fn(|_| next()));
            let b: Q4 = black_box(std::array::from_fn(|_| next()));
            let k: [u64; 2] = black_box([next(), next()]);
            assert_eq!(
                unsafe { msg1(a, k) },
                msg1_model(a, k),
                "msg1 {a:x?} {k:x?}"
            );
            assert_eq!(
                unsafe { msg2(a, b) },
                msg2_model(a, b),
                "msg2 {a:x?} {b:x?}"
            );
            assert_eq!(
                unsafe { rnds2(a, b, k) },
                rnds2_model(a, b, k),
                "rnds2 {a:x?} {b:x?} {k:x?}"
            );
            checked += 3;
        }
        println!(
            "sha512: {} digests and {checked} random cases ok",
            digests.len()
        );
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
