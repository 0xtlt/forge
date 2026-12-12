// SSE2 packed helpers (`psadbw`, `pmaddwd`, `pavgb`, `pavgw`, `packsswb`,
// `packssdw`, `packuswb`) against scalar models: every byte pair for the
// byte forms, every i16 for the word packs, and the saturation, rounding and
// overflow boundaries of the others plus pseudo-random lanes. The same
// functions also run in an AVX2 function (their VEX forms) when the CPU has
// it. Each operation prints a hash of its results so LLVM and Forge outputs
// compare bit for bit.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    use std::hint::black_box;
    use std::mem::transmute;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    struct Hash(u64);
    impl Hash {
        fn bytes(&mut self, b: &[u8]) {
            for &x in b {
                self.0 = (self.0 ^ u64::from(x)).wrapping_mul(0x100_0000_01b3);
            }
        }
    }

    /// Pairs of 16-byte inputs: every byte pair, every i16 in each operand,
    /// the edges of every lane width against each other, random bytes.
    fn inputs() -> Vec<([u8; 16], [u8; 16])> {
        let mut out = Vec::new();
        for k in 0..4096u32 {
            let a = std::array::from_fn(|i| ((k * 16 + i as u32) >> 8) as u8);
            let b = std::array::from_fn(|i| (k * 16 + i as u32) as u8);
            out.push((a, b));
        }
        for k in 0..8192u32 {
            let a: [u16; 8] = std::array::from_fn(|i| (k * 8 + i as u32) as u16);
            let b: [u16; 8] = std::array::from_fn(|i| (k * 8 + i as u32) as u16 ^ 0x8000);
            out.push(unsafe { (transmute(a), transmute(b)) });
        }
        // `0x8000_8000` against itself is the `pmaddwd` overflow:
        // -32768 * -32768 * 2 wraps to i32::MIN.
        let edges: [u32; 17] = [
            0, 1, 0x7f, 0x80, 0xff, 0x100, 0x7fff, 0x8000, 0xffff, 0x1_0000, 0x7fff_ffff, 0x8000_0000,
            0xffff_ffff, 0xffff_7fff, 0xffff_8000, 0x0000_8001, 0x8000_8000,
        ];
        for &x in &edges {
            for &y in &edges {
                let a = [x, y, x.rotate_left(16), y.rotate_left(16)];
                let b = [y, x, !x, x ^ y];
                out.push(unsafe { (transmute(a), transmute(b)) });
            }
        }
        let mut r = Rng(0x9e37_79b9_7f4a_7c15);
        for _ in 0..20_000 {
            let a = [r.next(), r.next()];
            let b = [r.next(), r.next()];
            out.push(unsafe { (transmute(a), transmute(b)) });
        }
        out
    }

    fn i16s(v: [u8; 16]) -> [i16; 8] {
        unsafe { transmute(v) }
    }
    fn i32s(v: [u8; 16]) -> [i32; 4] {
        unsafe { transmute(v) }
    }

    fn sad(a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
        let half = |h: usize| (0..8).map(|i| u64::from(a[h * 8 + i].abs_diff(b[h * 8 + i]))).sum::<u64>();
        unsafe { transmute([half(0), half(1)]) }
    }
    fn madd(a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
        let (x, y) = (i16s(a), i16s(b));
        let r: [i32; 4] = std::array::from_fn(|i| {
            (i32::from(x[2 * i]) * i32::from(y[2 * i])).wrapping_add(i32::from(x[2 * i + 1]) * i32::from(y[2 * i + 1]))
        });
        unsafe { transmute(r) }
    }
    fn avgb(a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
        std::array::from_fn(|i| ((u16::from(a[i]) + u16::from(b[i]) + 1) >> 1) as u8)
    }
    fn avgw(a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
        let (x, y): ([u16; 8], [u16; 8]) = unsafe { (transmute(a), transmute(b)) };
        let r: [u16; 8] = std::array::from_fn(|i| ((u32::from(x[i]) + u32::from(y[i]) + 1) >> 1) as u16);
        unsafe { transmute(r) }
    }
    fn packsswb(a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
        let (x, y) = (i16s(a), i16s(b));
        std::array::from_fn(|i| {
            let v = if i < 8 { x[i] } else { y[i - 8] };
            v.clamp(-128, 127) as i8 as u8
        })
    }
    fn packuswb(a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
        let (x, y) = (i16s(a), i16s(b));
        std::array::from_fn(|i| {
            let v = if i < 8 { x[i] } else { y[i - 8] };
            v.clamp(0, 255) as u8
        })
    }
    fn packssdw(a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
        let (x, y) = (i32s(a), i32s(b));
        let r: [i16; 8] = std::array::from_fn(|i| {
            let v = if i < 4 { x[i] } else { y[i - 4] };
            v.clamp(-32768, 32767) as i16
        });
        unsafe { transmute(r) }
    }

    macro_rules! ops {
        ($($name:ident = $f:ident, $model:ident;)+) => {
            /// Runs every operation through `call`, an SSE2 or AVX2 function.
            fn all(tag: &str, call: unsafe fn(usize, __m128i, __m128i) -> __m128i) {
                let data = inputs();
                let names = [$(stringify!($name)),+];
                let models: [fn([u8; 16], [u8; 16]) -> [u8; 16]; 7] = [$($model),+];
                for (op, (name, model)) in names.iter().zip(models).enumerate() {
                    let mut h = Hash(0xcbf2_9ce4_8422_2325);
                    for &(a, b) in &data {
                        let r: [u8; 16] = unsafe {
                            transmute(call(black_box(op), black_box(transmute(a)), black_box(transmute(b))))
                        };
                        assert_eq!(r, model(a, b), "{tag} {name} {a:02x?} {b:02x?}");
                        h.bytes(&r);
                    }
                    println!("{tag} {name} {:016x}", h.0);
                }
            }

            #[target_feature(enable = "sse2")]
            unsafe fn sse2(op: usize, a: __m128i, b: __m128i) -> __m128i {
                let fs = [$({ #[target_feature(enable = "sse2")] unsafe fn f(a: __m128i, b: __m128i) -> __m128i { $f(a, b) } f as unsafe fn(__m128i, __m128i) -> __m128i }),+];
                black_box(fs[op])(a, b)
            }

            #[target_feature(enable = "avx2")]
            unsafe fn avx2(op: usize, a: __m128i, b: __m128i) -> __m128i {
                let fs = [$({ #[target_feature(enable = "avx2")] unsafe fn f(a: __m128i, b: __m128i) -> __m128i { $f(a, b) } f as unsafe fn(__m128i, __m128i) -> __m128i }),+];
                black_box(fs[op])(a, b)
            }
        };
    }

    ops! {
        psadbw = _mm_sad_epu8, sad;
        pmaddwd = _mm_madd_epi16, madd;
        pavgb = _mm_avg_epu8, avgb;
        pavgw = _mm_avg_epu16, avgw;
        packsswb = _mm_packs_epi16, packsswb;
        packuswb = _mm_packus_epi16, packuswb;
        packssdw = _mm_packs_epi32, packssdw;
    }

    /// A loop the backend sees whole: the sum of absolute differences of
    /// two byte buffers, the shape of a motion-estimation kernel.
    #[target_feature(enable = "sse2")]
    fn sad_sum(a: &[u8], b: &[u8]) -> u64 {
        let mut acc = _mm_setzero_si128();
        for (x, y) in a.chunks_exact(16).zip(b.chunks_exact(16)) {
            let (x, y) = unsafe { (_mm_loadu_si128(x.as_ptr().cast()), _mm_loadu_si128(y.as_ptr().cast())) };
            acc = _mm_add_epi64(acc, _mm_sad_epu8(x, y));
        }
        let lanes: [u64; 2] = unsafe { transmute(acc) };
        lanes[0] + lanes[1]
    }

    pub fn run() {
        // The one `pmaddwd` sum that overflows i32 wraps, it does not saturate.
        let m: [u8; 16] = unsafe { transmute([i16::MIN; 8]) };
        assert_eq!(madd(m, m), unsafe { transmute::<[i32; 4], [u8; 16]>([i32::MIN; 4]) });
        assert!(inputs().iter().any(|&(a, b)| a[..4] == m[..4] && b[..4] == m[..4]));
        all("sse2", sse2);
        if is_x86_feature_detected!("avx2") {
            all("avx2", avx2);
        } else {
            println!("avx2 not detected");
        }
        let mut r = Rng(7);
        let a: Vec<u8> = (0..4096).map(|_| r.next() as u8).collect();
        let b: Vec<u8> = (0..4096).map(|_| r.next() as u8).collect();
        let want: u64 = a.iter().zip(&b).map(|(&x, &y)| u64::from(x.abs_diff(y))).sum();
        let got = unsafe { sad_sum(black_box(&a), black_box(&b)) };
        assert_eq!(got, want);
        println!("sad_sum {got}");
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
