//! deps: strum = { version = "0.26", features = ["derive"] }
//! deps: num_enum = "0.7"
//! deps: paste = "1"
//! deps: derive_more = { version = "2", features = ["full"] }
//! deps: blake3 = "1"
//! deps: aes = "0.8"
//! deps: chacha20 = "0.9"
//! deps: pbkdf2 = "0.12"
//! deps: sha2 = "0.10"
//! deps: hmac = "0.12"
//! deps: curve25519-dalek = "4"
//! deps: subtle = "2"
//! deps: hex = "0.4"
use aes::cipher::{BlockDecrypt, BlockEncrypt, KeyInit, KeyIvInit, StreamCipher};
use std::str::FromStr;
use strum::IntoEnumIterator;

#[derive(Debug, Clone, Copy, PartialEq, strum::EnumIter, strum::Display, strum::EnumString, strum::EnumCount, strum::AsRefStr)]
#[strum(serialize_all = "kebab-case")]
enum Color {
    Red,
    DarkGreen,
    #[strum(serialize = "bleu")]
    Blue,
}

#[derive(Debug, PartialEq, num_enum::TryFromPrimitive, num_enum::IntoPrimitive, Clone, Copy)]
#[repr(u8)]
enum Op {
    Add = 1,
    Sub = 2,
    Halt = 0xff,
}

#[derive(Debug, Clone, Copy, PartialEq, derive_more::Add, derive_more::Mul, derive_more::From, derive_more::Display, derive_more::Neg)]
#[display("<{x}, {y}>")]
struct V2 {
    x: i32,
    y: i32,
}

macro_rules! getters {
    ($($f:ident: $t:ty),*) => { paste::paste! { $( fn [<get_ $f>](&self) -> $t { self.$f } fn [<$f:upper _NAME>]() -> &'static str { stringify!([<$f:camel>]) } )* } };
}
struct Cfg {
    width: u32,
    depth: u8,
}
#[allow(non_snake_case)]
impl Cfg {
    getters!(width: u32, depth: u8);
}

fn main() {
    println!("{:?} {}", Color::iter().map(|c| format!("{c}/{}", c.as_ref())).collect::<Vec<_>>(), <Color as strum::EnumCount>::COUNT);
    println!("{:?} {:?} {:?}", Color::from_str("dark-green"), Color::from_str("bleu"), Color::from_str("pink").is_err());
    println!("{:?} {:?} {}", Op::try_from(2u8), Op::try_from(9u8).is_err(), u8::from(Op::Halt));
    let v = V2::from((3, -4)) + V2 { x: 10, y: 20 };
    println!("{v} {} {:?}", v * 3, -v);
    let c = Cfg { width: 640, depth: 8 };
    println!("{} {} {} {}", c.get_width(), c.get_depth(), Cfg::WIDTH_NAME(), Cfg::DEPTH_NAME());

    let data: Vec<u8> = (0..70_000u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
    for n in [0usize, 1, 64, 65, 1024, 1025, 70_000] {
        println!("blake3 {n} {}", blake3::hash(&data[..n]).to_hex());
    }
    let mut hasher = blake3::Hasher::new_keyed(&[7u8; 32]);
    for chunk in data.chunks(333) {
        hasher.update(chunk);
    }
    let mut xof = [0u8; 50];
    hasher.finalize_xof().fill(&mut xof);
    println!("{} {}", hex::encode(xof), blake3::derive_key("corpus test", b"material").iter().map(|&b| b as u32).sum::<u32>());

    let key = aes::cipher::generic_array::GenericArray::from([0x2bu8, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf, 0x4f, 0x3c]);
    let aes128 = aes::Aes128::new(&key);
    let mut block = aes::cipher::generic_array::GenericArray::clone_from_slice(&data[..16]);
    let orig = block;
    for _ in 0..1000 {
        aes128.encrypt_block(&mut block);
    }
    println!("aes {}", hex::encode(block));
    for _ in 0..1000 {
        aes128.decrypt_block(&mut block);
    }
    let aes256 = aes::Aes256::new_from_slice(&data[100..132]).unwrap();
    let mut b2 = orig;
    aes256.encrypt_block(&mut b2);
    println!("{} {}", block == orig, hex::encode(b2));

    let mut msg = data[..1000].to_vec();
    let mut cc = chacha20::ChaCha20::new(&[9u8; 32].into(), &[3u8; 12].into());
    cc.apply_keystream(&mut msg);
    println!("chacha {} {}", hex::encode(&msg[..24]), msg.iter().map(|&b| b as u64).sum::<u64>());

    let mut dk = [0u8; 40];
    pbkdf2::pbkdf2::<hmac::Hmac<sha2::Sha256>>(b"password", b"salt", 300, &mut dk).unwrap();
    println!("pbkdf2 {}", hex::encode(dk));

    use curve25519_dalek::{constants::ED25519_BASEPOINT_POINT, scalar::Scalar};
    let s = Scalar::from_bytes_mod_order(*blake3::hash(b"scalar").as_bytes());
    let t = Scalar::from(123456789u64);
    let p = ED25519_BASEPOINT_POINT * s;
    let q = p * t + ED25519_BASEPOINT_POINT * (s * t).invert();
    println!("{} {} {}", hex::encode(p.compress().as_bytes()), hex::encode(q.compress().as_bytes()), hex::encode((s * t + s).as_bytes()));
    use subtle::{ConditionallySelectable, ConstantTimeEq};
    println!("{} {} {}", data[..32].ct_eq(&data[..32]).unwrap_u8(), data[..32].ct_eq(&data[1..33]).unwrap_u8(), u32::conditional_select(&5, &9, 1u8.into()));
}
