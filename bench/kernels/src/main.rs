use std::hash::{BuildHasher, Hasher};
use std::hint::black_box;
use std::time::Instant;

const REPS: usize = 7;
const KIB64: usize = 64 * 1024;

fn fill(buf: &mut [u8], mut s: u64) {
    for b in buf.iter_mut() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *b = (s >> 24) as u8;
    }
}

fn first8(b: &[u8]) -> u64 {
    u64::from_le_bytes(b[..8].try_into().unwrap())
}

#[inline(never)]
fn av_sum_u32(s: &[u32]) -> u32 {
    s.iter().sum()
}
#[inline(never)]
fn av_fold_u32(s: &[u32]) -> u32 {
    s.iter().copied().fold(0, u32::wrapping_add)
}
#[inline(never)]
fn av_for_sum_u32(s: &[u32]) -> u32 {
    let mut acc = 0u32;
    for &x in s {
        acc = acc.wrapping_add(x);
    }
    acc
}
#[inline(never)]
fn av_max_u32(s: &[u32]) -> u32 {
    s.iter().copied().max().unwrap_or(0)
}
#[inline(never)]
fn av_min_u32(s: &[u32]) -> u32 {
    s.iter().copied().min().unwrap_or(0)
}
#[inline(never)]
fn av_sum_u8(s: &[u8]) -> u8 {
    s.iter().sum()
}
#[inline(never)]
fn av_sum_u8_widen_u32(s: &[u8]) -> u32 {
    s.iter().map(|&x| x as u32).sum()
}

fn bench<F: FnMut(u64) -> u64>(filter: &str, name: &str, iters: u64, mut f: F) {
    if !filter.is_empty() && filter != name {
        return;
    }
    let mut times = Vec::with_capacity(REPS);
    let mut ck = 0u64;
    for rep in 0..REPS {
        let t = Instant::now();
        let mut c = 0u64;
        for i in 0..iters {
            c = c.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(f(i));
        }
        times.push(t.elapsed().as_nanos() as u64);
        if rep == 0 {
            ck = c;
        } else {
            assert_eq!(ck, c, "{name}: non-deterministic");
        }
    }
    times.sort();
    println!("{name}\t{ck:016x}");
    eprintln!("{name}\t{iters}\t{}\t{}", times[0], times[REPS / 2]);
}

fn main() {
    let filter = std::env::args().nth(1).unwrap_or_default();
    let f = filter.as_str();
    let mut buf = vec![0u8; KIB64];
    fill(&mut buf, 0x1234_5678_9ABC_DEF1);
    let words: Vec<u32> = buf.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let words16k: Vec<u32> = {
        let mut b = vec![0u8; 4 * KIB64];
        fill(&mut b, 0xDEAD_BEEF_0BAD_F00D);
        b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
    };
    let _ = &words;

    {
        use sha2::Digest;
        bench(f, "sha256", 1000, |_| first8(&sha2::Sha256::digest(black_box(&buf[..]))));
        bench(f, "sha512", 600, |_| first8(&sha2::Sha512::digest(black_box(&buf[..]))));
        bench(f, "sha1", 1000, |_| first8(&sha1::Sha1::digest(black_box(&buf[..]))));
    }
    bench(f, "blake3", 2000, |_| first8(blake3::hash(black_box(&buf[..])).as_bytes()));
    {
        let mut hay = buf.clone();
        for b in hay.iter_mut() {
            if *b == 0x7F {
                *b = 0x7E;
            }
        }
        let n = hay.len();
        hay[n - 1] = 0x7F;
        bench(f, "memchr", 30000, |_| memchr::memchr(black_box(0x7F), black_box(&hay[..])).unwrap() as u64);
    }
    {
        use rand_chacha::rand_core::{RngCore, SeedableRng};
        let mut out = vec![0u8; KIB64];
        bench(f, "chacha20_rng_fill", 1000, |i| {
            let mut seed = [7u8; 32];
            seed[0] = i as u8;
            let mut r = rand_chacha::ChaCha20Rng::from_seed(seed);
            r.fill_bytes(black_box(&mut out[..]));
            first8(&out[KIB64 - 8..])
        });
    }
    {
        use chacha20::cipher::{KeyIvInit, StreamCipher};
        let mut data = buf.clone();
        bench(f, "chacha20_cipher", 1000, |i| {
            data.copy_from_slice(&buf);
            let mut key = [1u8; 32];
            key[0] = i as u8;
            let mut c = chacha20::ChaCha20::new(&key.into(), &[2u8; 12].into());
            c.apply_keystream(black_box(&mut data[..]));
            first8(&data[KIB64 - 8..])
        });
    }
    bench(f, "xxh3_64", 30000, |_| xxhash_rust::xxh3::xxh3_64(black_box(&buf[..])));
    bench(f, "xxh3_128", 30000, |_| {
        let h = xxhash_rust::xxh3::xxh3_128(black_box(&buf[..]));
        (h as u64) ^ ((h >> 64) as u64)
    });
    {
        let rs = ahash::RandomState::with_seeds(1, 2, 3, 4);
        bench(f, "ahash", 30000, |_| {
            let mut h = rs.build_hasher();
            h.write(black_box(&buf[..]));
            h.finish()
        });
    }
    bench(f, "crc32", 10000, |_| crc32fast::hash(black_box(&buf[..])) as u64);
    {
        use curve25519_dalek::constants::ED25519_BASEPOINT_POINT;
        use curve25519_dalek::scalar::Scalar;
        bench(f, "ed25519_mul", 600, |i| {
            let mut sb = [0u8; 32];
            sb.copy_from_slice(&buf[(i as usize % 1000) * 32..][..32]);
            let s = Scalar::from_bytes_mod_order(sb);
            let p = black_box(ED25519_BASEPOINT_POINT) * black_box(s);
            first8(&p.compress().to_bytes())
        });
    }
    {
        let words_txt = ["forge ", "llvm ", "rustc ", "codegen ", "backend ", "vector ", "kernel ", "store ", "0123456789 ", "\n"];
        let mut text = Vec::with_capacity(4 * KIB64 + 16);
        let mut s = 0x9E37_79B9u64;
        while text.len() < 4 * KIB64 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            text.extend_from_slice(words_txt[(s >> 20) as usize % words_txt.len()].as_bytes());
        }
        let comp = miniz_oxide::deflate::compress_to_vec(&text, 6);
        bench(f, "inflate", 100, |_| {
            let out = miniz_oxide::inflate::decompress_to_vec(black_box(&comp[..])).unwrap();
            out.len() as u64 ^ first8(&out[out.len() - 8..])
        });
    }
    bench(f, "av_sum_u32", 30000, |_| av_sum_u32(black_box(&words16k[..])) as u64);
    bench(f, "av_fold_u32", 30000, |_| av_fold_u32(black_box(&words16k[..])) as u64);
    bench(f, "av_for_sum_u32", 30000, |_| av_for_sum_u32(black_box(&words16k[..])) as u64);
    bench(f, "av_max_u32", 30000, |_| av_max_u32(black_box(&words16k[..])) as u64);
    bench(f, "av_min_u32", 30000, |_| av_min_u32(black_box(&words16k[..])) as u64);
    bench(f, "av_sum_u8", 30000, |_| av_sum_u8(black_box(&buf[..])) as u64);
    bench(f, "av_sum_u8_widen_u32", 30000, |_| av_sum_u8_widen_u32(black_box(&buf[..])) as u64);
}
