// Shared helpers for the torture programs (`include!`d, not a module).
// Every program prints one line per check: `<name> <fnv hash of results>`,
// so a difference names the operation that diverged.


pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    pub fn next(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn u128(&mut self) -> u128 {
        let v = (self.next() as u128) << 64 | self.next() as u128;
        // Bias towards edge cases: short values, sign boundaries, all-ones.
        match self.next() % 8 {
            0 => v >> (self.next() % 128),
            1 => !(v >> (self.next() % 128)),
            2 => 1u128 << (self.next() % 128),
            3 => (1u128 << (self.next() % 128)).wrapping_sub(1),
            _ => v,
        }
    }
}

pub struct Hash {
    name: &'static str,
    h: u64,
    n: u64,
}
impl Hash {
    pub fn new(name: &'static str) -> Self {
        Hash { name, h: 0xcbf2_9ce4_8422_2325, n: 0 }
    }
    pub fn add(&mut self, v: u128) {
        for b in v.to_le_bytes() {
            self.h ^= b as u64;
            self.h = self.h.wrapping_mul(0x100_0000_01b3);
        }
        self.n += 1;
    }
}
impl Drop for Hash {
    fn drop(&mut self) {
        println!("{} {:016x} {}", self.name, self.h, self.n);
    }
}

#[allow(dead_code)]
pub const EDGE_U128: [u128; 16] = [
    0,
    1,
    2,
    3,
    0x7f,
    0x80,
    0xffff_ffff,
    0x1_0000_0000,
    0x7fff_ffff_ffff_ffff,
    0x8000_0000_0000_0000,
    0xffff_ffff_ffff_ffff,
    0x1_0000_0000_0000_0000,
    0x7fff_ffff_ffff_ffff_ffff_ffff_ffff_ffff,
    0x8000_0000_0000_0000_0000_0000_0000_0000,
    0xffff_ffff_ffff_ffff_ffff_ffff_ffff_fffe,
    u128::MAX,
];

/// Edge values followed by `n` random ones.
#[allow(dead_code)]
pub fn inputs(seed: u64, n: usize) -> Vec<u128> {
    let mut r = Rng::new(seed);
    let mut v = EDGE_U128.to_vec();
    for _ in 0..n {
        v.push(r.u128());
    }
    v
}
