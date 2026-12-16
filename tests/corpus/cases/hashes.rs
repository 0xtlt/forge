//! deps: sha2 = "0.10"
//! deps: sha1 = "0.10"
//! deps: md-5 = "0.10"
//! deps: blake2 = "0.11"
//! deps: hmac = "0.12"
//! deps: crc32fast = "1"
//! deps: fnv = "1"
//! deps: rustc-hash = "2"
//! deps: siphasher = "1"
//! deps: ahash = "0.8"
//! deps: seahash = "4"
//! deps: xxhash-rust = { version = "0.8", features = ["xxh3", "xxh64", "xxh32"] }
//! deps: twox-hash = "2"
//! deps: hex = "0.4"
//! deps: base64 = "0.22"
//! deps: data-encoding = "2"
//! deps: bs58 = "0.5"
use base64::Engine;
use sha2::Digest;
use std::hash::{BuildHasher, Hasher};

fn data(n: usize) -> Vec<u8> {
    let mut x = 0x2545_f491_4f6c_dd1du64;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 32) as u8
        })
        .collect()
}

fn main() {
    let d = data(100_003);
    for n in [0usize, 1, 55, 56, 64, 1000, 100_003] {
        let m = &d[..n];
        println!("n={n}");
        println!(" sha256 {}", hex::encode(sha2::Sha256::digest(m)));
        println!(" sha512 {}", hex::encode(sha2::Sha512::digest(m)));
        println!(" sha1   {}", hex::encode(sha1::Sha1::digest(m)));
        println!(" md5    {}", hex::encode(md5::Md5::digest(m)));
        println!(" blake2 {}", hex::encode(<blake2::Blake2s256 as blake2::Digest>::digest(m)));
        println!(" crc32  {:08x}", crc32fast::hash(m));
        let mut f = fnv::FnvHasher::default();
        f.write(m);
        let mut fx = rustc_hash::FxHasher::default();
        fx.write(m);
        let mut sip = siphasher::sip::SipHasher13::new_with_keys(1, 2);
        sip.write(m);
        println!(" fnv {:x} fx {:x} sip {:x} sea {:x}", f.finish(), fx.finish(), sip.finish(), seahash::hash(m));
        println!(
            " xxh3 {:x} xxh64 {:x} xxh32 {:x} twox {:x}",
            xxhash_rust::xxh3::xxh3_64(m),
            xxhash_rust::xxh64::xxh64(m, 7),
            xxhash_rust::xxh32::xxh32(m, 7),
            twox_hash::XxHash64::oneshot(7, m)
        );
        println!(" ahash {:x}", ahash::RandomState::with_seeds(1, 2, 3, 4).hash_one(m));
    }
    use hmac::Mac;
    let mut mac = hmac::Hmac::<sha2::Sha256>::new_from_slice(b"secret key").unwrap();
    mac.update(&d[..5000]);
    println!("hmac {}", hex::encode(mac.finalize().into_bytes()));
    let mut c = crc32fast::Hasher::new();
    for chunk in d.chunks(977) {
        c.update(chunk);
    }
    println!("crc32 chunks {:08x}", c.finalize());

    let m = &d[..61];
    let b64 = base64::engine::general_purpose::STANDARD.encode(m);
    println!("{b64}");
    assert_eq!(base64::engine::general_purpose::STANDARD.decode(&b64).unwrap(), m);
    println!("{}", base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(&d[..1000]).len());
    println!("{}", data_encoding::BASE32.encode(m));
    println!("{}", data_encoding::HEXUPPER.encode(&m[..16]));
    let b58 = bs58::encode(m).into_string();
    println!("{b58} {}", bs58::decode(&b58).into_vec().unwrap() == m);
    println!("{:?}", hex::decode("zz"));
}
