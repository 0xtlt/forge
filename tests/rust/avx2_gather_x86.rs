#[cfg(target_arch = "x86_64")]
mod x86 {
use std::{arch::x86_64::*, hint::black_box};

const TABLE: usize = 1024;
const MID: usize = 512;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
}

type Bytes = [u8; 32];

fn pack(v: &[u64; 8], esz: usize) -> Bytes {
    let mut out = [0u8; 32];
    for i in 0..32 / esz {
        out[i * esz..(i + 1) * esz].copy_from_slice(&v[i].to_le_bytes()[..esz]);
    }
    out
}

fn packi(v: &[i64; 8], esz: usize) -> Bytes {
    pack(&v.map(|x| x as u64), esz)
}

fn unpack(b: &Bytes, esz: usize, n: usize) -> Vec<u64> {
    (0..n).map(|i| {
        let mut w = [0u8; 8];
        w[..esz].copy_from_slice(&b[i * esz..(i + 1) * esz]);
        u64::from_le_bytes(w)
    }).collect()
}

fn low(esz: usize) -> u64 {
    if esz == 8 { u64::MAX } else { (1u64 << (esz * 8)) - 1 }
}

#[derive(Clone)]
struct Case {
    src: [u64; 8],
    flags: [bool; 8],
    junk: [u64; 8],
    near: [i64; 8],
    far32: [i64; 8],
    far64: [i64; 8],
}

impl Case {
    // Sign bit set exactly where the lane is selected; the other bits are random.
    fn mask(&self, esz: usize) -> [u64; 8] {
        let sign = 1u64 << (esz * 8 - 1);
        std::array::from_fn(|i| (self.junk[i] & (sign - 1)) | if self.flags[i] { sign } else { 0 })
    }
    // Offsets of the masked-off lanes point far outside the table.
    fn off32(&self) -> [i64; 8] {
        std::array::from_fn(|i| if self.flags[i] { self.near[i] } else { self.far32[i] })
    }
    fn off64(&self) -> [i64; 8] {
        std::array::from_fn(|i| if self.flags[i] { self.near[i] } else { self.far64[i] })
    }
}

// The reference model: `lanes` result elements of `esz` bytes, of which the
// first `min(lanes, offs.len())` gather and the rest are zero.
fn model(table: &[u8], src: &[u64; 8], mask: &[u64; 8], offs: &[i64], esz: usize, scale: i64, lanes: usize) -> Vec<u64> {
    let n = lanes.min(offs.len());
    (0..lanes).map(|i| {
        if i >= n {
            0
        } else if (mask[i] >> (esz * 8 - 1)) & 1 != 0 {
            let at = (MID as i64 + offs[i] * scale) as usize;
            let mut v = 0u64;
            for b in 0..esz {
                v |= (table[at + b] as u64) << (8 * b);
            }
            v
        } else {
            src[i] & low(esz)
        }
    }).collect()
}

#[target_feature(enable = "avx2")]
unsafe fn l128(b: &Bytes) -> __m128i { _mm_loadu_si128(b.as_ptr() as *const __m128i) }
#[target_feature(enable = "avx2")]
unsafe fn l256(b: &Bytes) -> __m256i { _mm256_loadu_si256(b.as_ptr() as *const __m256i) }
#[target_feature(enable = "avx2")]
unsafe fn fps128(b: &Bytes) -> __m128 { _mm_castsi128_ps(l128(b)) }
#[target_feature(enable = "avx2")]
unsafe fn fpd128(b: &Bytes) -> __m128d { _mm_castsi128_pd(l128(b)) }
#[target_feature(enable = "avx2")]
unsafe fn fps256(b: &Bytes) -> __m256 { _mm256_castsi256_ps(l256(b)) }
#[target_feature(enable = "avx2")]
unsafe fn fpd256(b: &Bytes) -> __m256d { _mm256_castsi256_pd(l256(b)) }
#[target_feature(enable = "avx2")]
unsafe fn s128(v: __m128i) -> Bytes {
    let mut o = [0u8; 32];
    _mm_storeu_si128(o.as_mut_ptr() as *mut __m128i, v);
    o
}
#[target_feature(enable = "avx2")]
unsafe fn s256(v: __m256i) -> Bytes {
    let mut o = [0u8; 32];
    _mm256_storeu_si256(o.as_mut_ptr() as *mut __m256i, v);
    o
}
#[target_feature(enable = "avx2")]
unsafe fn sps128(v: __m128) -> Bytes { s128(_mm_castps_si128(v)) }
#[target_feature(enable = "avx2")]
unsafe fn spd128(v: __m128d) -> Bytes { s128(_mm_castpd_si128(v)) }
#[target_feature(enable = "avx2")]
unsafe fn sps256(v: __m256) -> Bytes { s256(_mm256_castps_si256(v)) }
#[target_feature(enable = "avx2")]
unsafe fn spd256(v: __m256d) -> Bytes { s256(_mm256_castpd_si256(v)) }

struct Ctx<'a> {
    table: &'a [u8],
    case: Case,
    scale: i64,
    hash: u64,
    count: u32,
}

impl Ctx<'_> {
    // `r` result lanes of `esz` bytes, `k` index lanes (64-bit if `idx64`).
    fn check(&mut self, name: &str, got: Bytes, esz: usize, r: usize, k: usize, idx64: bool, masked: bool) {
        let c = &self.case;
        let (src, mask, offs) = if masked {
            (c.src, c.mask(esz), if idx64 { c.off64() } else { c.off32() })
        } else {
            ([0; 8], [u64::MAX; 8], c.near)
        };
        let want = model(self.table, &src, &mask, &offs[..k], esz, self.scale, r);
        let have = unpack(&got, esz, r);
        assert_eq!(have, want, "{name} scale={} flags={:?} offs={:?}", self.scale, c.flags, &offs[..k]);
        for v in have {
            self.hash = (self.hash ^ v).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(17);
        }
        self.count += 1;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn all<const S: i32>(x: &mut Ctx, base: *const u8) {
    let c = x.case.clone();
    let (s4, m4, s8, m8) = (pack(&c.src, 4), pack(&c.mask(4), 4), pack(&c.src, 8), pack(&c.mask(8), 8));
    let (o32m, o32p) = (packi(&c.off32(), 4), packi(&c.near, 4));
    let (o64m, o64p) = (packi(&c.off64(), 8), packi(&c.near, 8));
    let t = black_box(base);
    let (p32, p64, pf, pd) = (t as *const i32, t as *const i64, t as *const f32, t as *const f64);

    // epi32, 32-bit index
    x.check("_mm_i32gather_epi32", s128(_mm_i32gather_epi32::<S>(p32, l128(&o32p))), 4, 4, 4, false, false);
    x.check("_mm_mask_i32gather_epi32",
        s128(_mm_mask_i32gather_epi32::<S>(l128(&s4), p32, l128(&o32m), l128(&m4))), 4, 4, 4, false, true);
    x.check("_mm256_i32gather_epi32", s256(_mm256_i32gather_epi32::<S>(p32, l256(&o32p))), 4, 8, 8, false, false);
    x.check("_mm256_mask_i32gather_epi32",
        s256(_mm256_mask_i32gather_epi32::<S>(l256(&s4), p32, l256(&o32m), l256(&m4))), 4, 8, 8, false, true);
    // epi64, 32-bit index
    x.check("_mm_i32gather_epi64", s128(_mm_i32gather_epi64::<S>(p64, l128(&o32p))), 8, 2, 4, false, false);
    x.check("_mm_mask_i32gather_epi64",
        s128(_mm_mask_i32gather_epi64::<S>(l128(&s8), p64, l128(&o32m), l128(&m8))), 8, 2, 4, false, true);
    x.check("_mm256_i32gather_epi64", s256(_mm256_i32gather_epi64::<S>(p64, l128(&o32p))), 8, 4, 4, false, false);
    x.check("_mm256_mask_i32gather_epi64",
        s256(_mm256_mask_i32gather_epi64::<S>(l256(&s8), p64, l128(&o32m), l256(&m8))), 8, 4, 4, false, true);
    // epi32, 64-bit index
    x.check("_mm_i64gather_epi32", s128(_mm_i64gather_epi32::<S>(p32, l128(&o64p))), 4, 4, 2, true, false);
    x.check("_mm_mask_i64gather_epi32",
        s128(_mm_mask_i64gather_epi32::<S>(l128(&s4), p32, l128(&o64m), l128(&m4))), 4, 4, 2, true, true);
    x.check("_mm256_i64gather_epi32", s128(_mm256_i64gather_epi32::<S>(p32, l256(&o64p))), 4, 4, 4, true, false);
    x.check("_mm256_mask_i64gather_epi32",
        s128(_mm256_mask_i64gather_epi32::<S>(l128(&s4), p32, l256(&o64m), l128(&m4))), 4, 4, 4, true, true);
    // epi64, 64-bit index
    x.check("_mm_i64gather_epi64", s128(_mm_i64gather_epi64::<S>(p64, l128(&o64p))), 8, 2, 2, true, false);
    x.check("_mm_mask_i64gather_epi64",
        s128(_mm_mask_i64gather_epi64::<S>(l128(&s8), p64, l128(&o64m), l128(&m8))), 8, 2, 2, true, true);
    x.check("_mm256_i64gather_epi64", s256(_mm256_i64gather_epi64::<S>(p64, l256(&o64p))), 8, 4, 4, true, false);
    x.check("_mm256_mask_i64gather_epi64",
        s256(_mm256_mask_i64gather_epi64::<S>(l256(&s8), p64, l256(&o64m), l256(&m8))), 8, 4, 4, true, true);
    // ps, 32-bit index
    x.check("_mm_i32gather_ps", sps128(_mm_i32gather_ps::<S>(pf, l128(&o32p))), 4, 4, 4, false, false);
    x.check("_mm_mask_i32gather_ps",
        sps128(_mm_mask_i32gather_ps::<S>(fps128(&s4), pf, l128(&o32m), fps128(&m4))), 4, 4, 4, false, true);
    x.check("_mm256_i32gather_ps", sps256(_mm256_i32gather_ps::<S>(pf, l256(&o32p))), 4, 8, 8, false, false);
    x.check("_mm256_mask_i32gather_ps",
        sps256(_mm256_mask_i32gather_ps::<S>(fps256(&s4), pf, l256(&o32m), fps256(&m4))), 4, 8, 8, false, true);
    // pd, 32-bit index
    x.check("_mm_i32gather_pd", spd128(_mm_i32gather_pd::<S>(pd, l128(&o32p))), 8, 2, 4, false, false);
    x.check("_mm_mask_i32gather_pd",
        spd128(_mm_mask_i32gather_pd::<S>(fpd128(&s8), pd, l128(&o32m), fpd128(&m8))), 8, 2, 4, false, true);
    x.check("_mm256_i32gather_pd", spd256(_mm256_i32gather_pd::<S>(pd, l128(&o32p))), 8, 4, 4, false, false);
    x.check("_mm256_mask_i32gather_pd",
        spd256(_mm256_mask_i32gather_pd::<S>(fpd256(&s8), pd, l128(&o32m), fpd256(&m8))), 8, 4, 4, false, true);
    // ps, 64-bit index
    x.check("_mm_i64gather_ps", sps128(_mm_i64gather_ps::<S>(pf, l128(&o64p))), 4, 4, 2, true, false);
    x.check("_mm_mask_i64gather_ps",
        sps128(_mm_mask_i64gather_ps::<S>(fps128(&s4), pf, l128(&o64m), fps128(&m4))), 4, 4, 2, true, true);
    x.check("_mm256_i64gather_ps", sps128(_mm256_i64gather_ps::<S>(pf, l256(&o64p))), 4, 4, 4, true, false);
    x.check("_mm256_mask_i64gather_ps",
        sps128(_mm256_mask_i64gather_ps::<S>(fps128(&s4), pf, l256(&o64m), fps128(&m4))), 4, 4, 4, true, true);
    // pd, 64-bit index
    x.check("_mm_i64gather_pd", spd128(_mm_i64gather_pd::<S>(pd, l128(&o64p))), 8, 2, 2, true, false);
    x.check("_mm_mask_i64gather_pd",
        spd128(_mm_mask_i64gather_pd::<S>(fpd128(&s8), pd, l128(&o64m), fpd128(&m8))), 8, 2, 2, true, true);
    x.check("_mm256_i64gather_pd", spd256(_mm256_i64gather_pd::<S>(pd, l256(&o64p))), 8, 4, 4, true, false);
    x.check("_mm256_mask_i64gather_pd",
        spd256(_mm256_mask_i64gather_pd::<S>(fpd256(&s8), pd, l256(&o64m), fpd256(&m8))), 8, 4, 4, true, true);
}

fn make_case(rng: &mut Rng, ci: usize, scale: i64) -> Case {
    let (lo, hi) = (-(448 / scale), 440 / scale);
    let span = (hi - lo + 1) as u64;
    let far32 = [i32::MIN as i64, i32::MAX as i64, 0x4000_0000, -0x4000_0000];
    let far64 = [i64::MIN, 0x7fff_ffff_ffff_fff0, 0x1234_5678_9abc_def0, -0x1234_5678_9abc_def0, 1 << 40, -(1 << 40)];
    Case {
        src: std::array::from_fn(|_| rng.next()),
        flags: std::array::from_fn(|i| match ci {
            0 => true,
            1 => false,
            2 => i % 2 == 0,
            3 => i % 2 == 1,
            _ => rng.next() & 1 != 0,
        }),
        junk: std::array::from_fn(|_| rng.next()),
        near: std::array::from_fn(|i| match ci {
            4 => if i % 2 == 0 { lo } else { hi },
            5 => 0,
            _ => lo + (rng.next() % span) as i64,
        }),
        far32: std::array::from_fn(|_| far32[(rng.next() % far32.len() as u64) as usize]),
        far64: std::array::from_fn(|_| far64[(rng.next() % far64.len() as u64) as usize]),
    }
}

pub fn run() {
    let has = is_x86_feature_detected!("avx2");
    let mut hash = 0u64;
    if has {
        let mut rng = Rng(0x9e3779b97f4a7c15);
        let mut table = vec![0u8; TABLE];
        for b in table.iter_mut() {
            *b = rng.next() as u8;
        }
        let base = unsafe { table.as_ptr().add(MID) };
        let mut count = 0;
        for scale in [1i64, 2, 4, 8] {
            for ci in 0..24 {
                let case = make_case(&mut rng, ci, scale);
                let mut x = Ctx { table: &table, case, scale, hash, count: 0 };
                unsafe {
                    match scale {
                        1 => all::<1>(&mut x, base),
                        2 => all::<2>(&mut x, base),
                        4 => all::<4>(&mut x, base),
                        _ => all::<8>(&mut x, base),
                    }
                }
                hash = x.hash;
                count += x.count;
            }
        }
        assert_eq!(count, 4 * 24 * 32);
    }
    println!("avx2 gather: {has} {hash:016x}");
}

}
fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
