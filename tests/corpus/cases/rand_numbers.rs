//! deps: rand = "0.8"
//! deps: rand_chacha = "0.3"
//! deps: fastrand = "2"
//! deps: oorandom = "11"
//! deps: num-bigint = "0.4"
//! deps: num-traits = "0.2"
//! deps: num-integer = "0.1"
//! deps: num-rational = "0.4"
//! deps: num-complex = "0.4"
use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_traits::{One, Pow, Zero};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};

fn main() {
    let mut rng = rand::rngs::StdRng::seed_from_u64(42);
    let a: Vec<u32> = (0..8).map(|_| rng.gen()).collect();
    println!("{a:?}");
    let f: Vec<f64> = (0..4).map(|_| rng.gen_range(-1.0..1.0)).collect();
    println!("{f:?}");
    let mut v: Vec<u32> = (0..20).collect();
    v.shuffle(&mut rng);
    println!("{v:?} {:?}", v.choose(&mut rng));
    let mut c = rand_chacha::ChaCha8Rng::seed_from_u64(7);
    let mut hist = [0u32; 10];
    for _ in 0..100_000 {
        hist[c.gen_range(0..10)] += 1;
    }
    println!("{hist:?} {}", c.gen::<u64>());
    let mut bytes = [0u8; 37];
    c.fill(&mut bytes[..]);
    println!("{bytes:?}");
    let mut fr = fastrand::Rng::with_seed(99);
    println!("{} {} {} {}", fr.u64(..), fr.i32(-50..50), fr.f64(), fr.alphanumeric());
    let mut oo = oorandom::Rand32::new(4);
    println!("{} {} {}", oo.rand_u32(), oo.rand_range(10..20), oo.rand_float());

    let mut fact = BigUint::one();
    for i in 1..=60u32 {
        fact *= i;
    }
    println!("60! = {fact}");
    let (mut x, mut y) = (BigUint::zero(), BigUint::one());
    for _ in 0..400 {
        let z = &x + &y;
        x = y;
        y = z;
    }
    println!("fib400 = {x} bits {}", x.bits());
    let p = Pow::pow(BigInt::from(-3), 101u32) % BigInt::from(1_000_000_007u64);
    let big = BigUint::parse_bytes(b"123456789abcdef0123456789abcdef", 16).unwrap();
    println!("{p} {}", big.modpow(&BigUint::from(65537u32), &fact));
    println!("{} {}", &fact / &big, (&fact % &big).to_str_radix(36));
    println!("{} {} {:?}", 1071u64.gcd(&462), 21u64.lcm(&6), 17i32.div_mod_floor(&-5));
    let r = num_rational::Ratio::new(6i64, 8) + num_rational::Ratio::new(5, 12);
    println!("{r} {} {}", r.pow(3), r.recip().floor());
    let z = num_complex::Complex::new(1.5f64, -2.0);
    println!("{} {} {:.6} {:.6}", z * z, z.norm_sqr(), z.exp(), z.sqrt());
}
