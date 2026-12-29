use core::hash::{BuildHasher, Hasher};
use forge_hash::{fast_hash, fast_hash_seeded, FastBuildHasher, FastHasher};

#[test]
fn byte_fields_and_builders() {
    let bytes: Vec<u8> = (0..4097).map(|i| (i % 251) as u8).collect();
    for n in 0..=bytes.len() {
        let data = &bytes[..n];
        let mut h = FastHasher::new();
        h.write(data);
        assert_eq!(h.finish(), fast_hash(data));
        let build = FastBuildHasher::with_seed(192837);
        let mut seeded = build.build_hasher();
        seeded.write(data);
        assert_eq!(seeded.finish(), fast_hash_seeded(data, 192837));
        assert_ne!(h.finish(), seeded.finish());
    }
    let a = FastBuildHasher::new().hash_one(("name", 123u32));
    let b = FastBuildHasher::default().hash_one(("name", 123u32));
    assert_eq!(a, b);
    #[cfg(not(feature = "std"))]
    assert_eq!(a, FastBuildHasher::with_seed(0).hash_one(("name", 123u32)));
}

#[test]
fn every_input_bit_contributes() {
    // Exercise both ends of all overlapping reads and of each long lane.
    for n in [
        1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 79, 80, 81, 127, 128, 129, 257,
        1024,
    ] {
        let mut data: Vec<u8> = (0..n).map(|i| (i * 73 + 19) as u8).collect();
        let base = fast_hash(&data);
        let mut changes = 0;
        for i in 0..n * 8 {
            data[i / 8] ^= 1 << (i % 8);
            let delta = base ^ fast_hash(&data);
            data[i / 8] ^= 1 << (i % 8);
            assert_ne!(delta, 0, "length {n}, bit {i}");
            changes += delta.count_ones() as usize;
        }
        let mean = changes as f64 / (n * 8) as f64;
        assert!((26.0..38.0).contains(&mean), "length {n}, mean {mean}");
    }
}

#[test]
fn distinct_dense_integers_and_multiple_fields() {
    let b = FastBuildHasher::with_seed(17);
    let mut keys: Vec<u64> = (0..100_000u64).map(|i| b.hash_one(i)).collect();
    keys.sort_unstable();
    keys.dedup();
    assert_eq!(keys.len(), 100_000);
    assert_ne!(b.hash_one((1u64, 2u64)), b.hash_one((2u64, 1u64)));
    assert_ne!(b.hash_one((123u32, "abc")), b.hash_one((124u32, "abc")));
    assert_ne!(b.hash_one(0u128), b.hash_one(1u128 << 122));
}

#[cfg(feature = "std")]
#[test]
fn map_and_set_support_borrowed_keys() {
    use forge_hash::{HashMap, HashSet};
    let mut map = HashMap::default();
    let mut set = HashSet::with_hasher(FastBuildHasher::with_seed(9));
    for n in 0..1000 {
        let name = n.to_string();
        map.insert(name.clone(), n);
        assert!(set.insert(name));
    }
    assert_eq!(map["17"], 17);
    assert!(set.contains("999"));
    assert_eq!(map.remove("42"), Some(42));
    assert!(set.remove("42"));
    assert!(!set.contains("42"));
}

#[test]
fn integer_bit_diffusion() {
    // Count each input/output bit pair independently. An average across
    // all output bits can hide poorly mixed bucket or tag bits.
    let builder = FastBuildHasher::with_seed(955621158);
    let mut flips = [[0u16; 64]; 64];
    let mut x = 31u64;
    for _ in 0..512 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let base = builder.hash_one(x);
        for (i, row) in flips.iter_mut().enumerate() {
            let delta = base ^ builder.hash_one(x ^ (1 << i));
            for (j, count) in row.iter_mut().enumerate() {
                *count += ((delta >> j) & 1) as u16;
            }
        }
    }
    for count in flips.iter().flatten() {
        assert!((192..=320).contains(count), "flip count {count}/512");
    }
}
