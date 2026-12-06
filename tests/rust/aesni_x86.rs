#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::{arch::x86_64::*, hint::black_box, mem::transmute};

    fn gmul(mut a: u8, mut b: u8) -> u8 {
        let mut p = 0;
        while b != 0 {
            if b & 1 != 0 {
                p ^= a;
            }
            let hi = a & 0x80;
            a <<= 1;
            if hi != 0 {
                a ^= 0x1b;
            }
            b >>= 1;
        }
        p
    }

    // S-box from the GF(2^8) inverse and the affine transform.
    fn sbox_table() -> ([u8; 256], [u8; 256]) {
        let mut s = [0u8; 256];
        let mut inv = [0u8; 256];
        for x in 0..=255u8 {
            let i = if x == 0 { 0 } else { (1..=255u8).find(|&y| gmul(x, y) == 1).unwrap() };
            let v = i ^ i.rotate_left(1) ^ i.rotate_left(2) ^ i.rotate_left(3) ^ i.rotate_left(4) ^ 0x63;
            s[x as usize] = v;
            inv[v as usize] = x;
        }
        (s, inv)
    }

    type State = [u8; 16];

    // Byte i of the register is row i % 4, column i / 4.
    fn shift_rows(s: &State, inverse: bool) -> State {
        let mut o = [0u8; 16];
        for c in 0..4 {
            for r in 0..4 {
                let from = if inverse { (c + 4 - r) % 4 } else { (c + r) % 4 };
                o[4 * c + r] = s[4 * from + r];
            }
        }
        o
    }

    fn mix_columns(s: &State, inverse: bool) -> State {
        let m: [u8; 4] = if inverse { [14, 11, 13, 9] } else { [2, 3, 1, 1] };
        let mut o = [0u8; 16];
        for c in 0..4 {
            for r in 0..4 {
                o[4 * c + r] = (0..4).fold(0, |acc, k| acc ^ gmul(m[k], s[4 * c + (r + k) % 4]));
            }
        }
        o
    }

    fn xor(a: &State, b: &State) -> State {
        std::array::from_fn(|i| a[i] ^ b[i])
    }

    struct Model {
        sbox: [u8; 256],
        inv: [u8; 256],
    }

    impl Model {
        fn round(&self, s: &State, k: &State, inverse: bool, last: bool) -> State {
            let table = if inverse { &self.inv } else { &self.sbox };
            let sub = |s: &State| -> State { std::array::from_fn(|i| table[s[i] as usize]) };
            let t = sub(&shift_rows(s, inverse));
            let t = if last { t } else { mix_columns(&t, inverse) };
            xor(&t, k)
        }
        fn keygen_assist(&self, a: &State, imm: u8) -> State {
            let word = |i: usize| -> [u8; 4] { std::array::from_fn(|j| self.sbox[a[4 * i + j] as usize]) };
            // RotWord rotates the little-endian dword right by 8 bits; imm is xored into its low byte.
            let rot = |w: [u8; 4]| -> [u8; 4] { [w[1] ^ imm, w[2], w[3], w[0]] };
            let (x1, x3) = (word(1), word(3));
            let mut o = [0u8; 16];
            o[0..4].copy_from_slice(&x1);
            o[4..8].copy_from_slice(&rot(x1));
            o[8..12].copy_from_slice(&x3);
            o[12..16].copy_from_slice(&rot(x3));
            o
        }
        fn expand(&self, key: &State) -> [State; 11] {
            let mut rk = [*key; 11];
            let mut rcon = 1u8;
            for r in 1..11 {
                let p = rk[r - 1];
                let t = [self.sbox[p[13] as usize] ^ rcon, self.sbox[p[14] as usize], self.sbox[p[15] as usize], self.sbox[p[12] as usize]];
                let mut n = [0u8; 16];
                for i in 0..4 {
                    n[i] = p[i] ^ t[i];
                }
                for i in 4..16 {
                    n[i] = p[i] ^ n[i - 4];
                }
                rk[r] = n;
                rcon = gmul(rcon, 2);
            }
            rk
        }
    }

    fn v(s: State) -> __m128i {
        unsafe { transmute(s) }
    }
    fn b(x: __m128i) -> State {
        unsafe { transmute(x) }
    }

    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn round_all(a: State, k: State) -> [State; 5] {
        let (a, k) = (v(a), v(k));
        [b(_mm_aesenc_si128(a, k)), b(_mm_aesenclast_si128(a, k)), b(_mm_aesdec_si128(a, k)), b(_mm_aesdeclast_si128(a, k)), b(_mm_aesimc_si128(a))]
    }

    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn assist<const IMM: i32>(a: State) -> State {
        b(_mm_aeskeygenassist_si128::<IMM>(v(a)))
    }

    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn next<const RCON: i32>(k: __m128i) -> __m128i {
        let a = _mm_shuffle_epi32::<0xff>(_mm_aeskeygenassist_si128::<RCON>(k));
        let k = _mm_xor_si128(k, _mm_slli_si128::<4>(k));
        let k = _mm_xor_si128(k, _mm_slli_si128::<8>(k));
        _mm_xor_si128(k, a)
    }

    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn expand(key: State) -> [State; 11] {
        let mut rk = [v(key); 11];
        rk[1] = next::<0x01>(rk[0]);
        rk[2] = next::<0x02>(rk[1]);
        rk[3] = next::<0x04>(rk[2]);
        rk[4] = next::<0x08>(rk[3]);
        rk[5] = next::<0x10>(rk[4]);
        rk[6] = next::<0x20>(rk[5]);
        rk[7] = next::<0x40>(rk[6]);
        rk[8] = next::<0x80>(rk[7]);
        rk[9] = next::<0x1b>(rk[8]);
        rk[10] = next::<0x36>(rk[9]);
        rk.map(b)
    }

    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn encrypt(rk: &[State; 11], block: State) -> State {
        let mut s = _mm_xor_si128(v(block), v(rk[0]));
        for k in &rk[1..10] {
            s = _mm_aesenc_si128(s, v(*k));
        }
        b(_mm_aesenclast_si128(s, v(rk[10])))
    }

    // Equivalent inverse cipher: InvMixColumns of the middle round keys.
    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn decrypt(rk: &[State; 11], block: State) -> State {
        let mut s = _mm_xor_si128(v(block), v(rk[10]));
        for k in rk[1..10].iter().rev() {
            s = _mm_aesdec_si128(s, _mm_aesimc_si128(v(*k)));
        }
        b(_mm_aesdeclast_si128(s, v(rk[0])))
    }

    fn hex(s: &State) -> String {
        s.iter().map(|x| format!("{x:02x}")).collect()
    }

    pub fn run() {
        let has = is_x86_feature_detected!("aes");
        let (sbox, inv) = sbox_table();
        assert_eq!((sbox[0], sbox[1], sbox[0x53], sbox[0xff]), (0x63, 0x7c, 0xed, 0x16));
        assert_eq!(inv[0x63], 0);
        let m = Model { sbox, inv };
        let mut hash = 0u64;
        let mut mix = |s: &State| {
            for &x in s {
                hash = hash.rotate_left(7) ^ x as u64;
            }
        };
        if has {
            let mut state = 0x1234_5678_9abc_def0u64;
            let mut next_block = || -> State {
                std::array::from_fn(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (state >> 56) as u8
                })
            };
            let mut inputs: Vec<(State, State)> = vec![([0; 16], [0; 16]), ([0xff; 16], [0xff; 16]), ([0; 16], [0xff; 16]), ([0xff; 16], [0; 16])];
            inputs.push((std::array::from_fn(|i| i as u8), std::array::from_fn(|i| 0xf0 | i as u8)));
            for _ in 0..500 {
                inputs.push((next_block(), next_block()));
            }
            for (a, k) in inputs {
                let (a, k) = black_box((a, k));
                let got = unsafe { round_all(a, k) };
                let want = [
                    m.round(&a, &k, false, false),
                    m.round(&a, &k, false, true),
                    m.round(&a, &k, true, false),
                    m.round(&a, &k, true, true),
                    mix_columns(&a, true),
                ];
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(g, w, "op {i} a={} k={}", hex(&a), hex(&k));
                    mix(g);
                }
                let g = unsafe { assist::<0x00>(a) };
                assert_eq!(g, m.keygen_assist(&a, 0x00), "keygenassist imm=0 a={}", hex(&a));
                mix(&g);
                macro_rules! check_assist {
                    ($($imm:literal)*) => {$(
                        let g = unsafe { assist::<$imm>(a) };
                        assert_eq!(g, m.keygen_assist(&a, $imm), "keygenassist imm={} a={}", $imm, hex(&a));
                        mix(&g);
                    )*};
                }
                check_assist!(0x01 0x02 0x1b 0x36 0x5a 0x80 0xa5 0xff);
            }
            // Every byte value passes through both S-boxes.
            for base in 0..16u8 {
                let sweep: State = std::array::from_fn(|i| base * 16 + i as u8);
                let k = next_block();
                let got = unsafe { round_all(black_box(sweep), black_box(k)) };
                assert_eq!(got[1], m.round(&sweep, &k, false, true), "sbox sweep {base}");
                assert_eq!(got[3], m.round(&sweep, &k, true, true), "inverse sbox sweep {base}");
                mix(&got[1]);
                mix(&got[3]);
            }
            // FIPS-197 appendix C.1.
            let key: State = std::array::from_fn(|i| i as u8);
            let plain: State = std::array::from_fn(|i| 0x11 * i as u8);
            let expected = [0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30, 0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4, 0xc5, 0x5a];
            let rk = unsafe { expand(black_box(key)) };
            assert_eq!(rk, m.expand(&key), "key schedule");
            assert_eq!(hex(&rk[10]), "13111d7fe3944a17f307a78b4d2b30c5");
            let c = unsafe { encrypt(&rk, black_box(plain)) };
            assert_eq!(c, expected, "FIPS-197 ciphertext {}", hex(&c));
            assert_eq!(unsafe { decrypt(&rk, black_box(c)) }, plain, "FIPS-197 decrypt");
            // FIPS-197 appendix B.
            let key = [0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf, 0x4f, 0x3c];
            let plain = [0x32, 0x43, 0xf6, 0xa8, 0x88, 0x5a, 0x30, 0x8d, 0x31, 0x31, 0x98, 0xa2, 0xe0, 0x37, 0x07, 0x34];
            let rk = unsafe { expand(black_box(key)) };
            let c = unsafe { encrypt(&rk, black_box(plain)) };
            assert_eq!(hex(&c), "3925841d02dc09fbdc118597196a0b32");
            assert_eq!(unsafe { decrypt(&rk, black_box(c)) }, plain);
            mix(&c);
            // Random keys against the model's cipher and key schedule.
            for _ in 0..64 {
                let (key, plain) = (next_block(), next_block());
                let rk = unsafe { expand(black_box(key)) };
                assert_eq!(rk, m.expand(&key));
                let c = unsafe { encrypt(&rk, black_box(plain)) };
                let mut s = xor(&plain, &rk[0]);
                for r in 1..10 {
                    s = m.round(&s, &rk[r], false, false);
                }
                s = m.round(&s, &rk[10], false, true);
                assert_eq!(c, s);
                assert_eq!(unsafe { decrypt(&rk, black_box(c)) }, plain);
                mix(&c);
            }
        }
        println!("AES-NI: {has} {hash:016x}");
    }
}
fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
