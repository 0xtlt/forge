use forge_hash::{
    blake3, blake3_derive_key, blake3_keyed, constant_time_eq, hmac_sha256, sha256, Blake3, Digest,
    HmacSha256, Sha256,
};

// Repeatable, nonuniform splits, including empty updates. Keep the tests
// independent of both a random number crate and the fast hash algorithm.
fn split(mut data: &[u8], mut seed: u32, limit: usize, mut update: impl FnMut(&[u8])) {
    update(&[]);
    while !data.is_empty() {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let len = (1 + seed as usize % limit).min(data.len());
        update(&data[..len]);
        if seed & 3 == 0 {
            update(&[]);
        }
        data = &data[len..];
    }
    update(&[]);
}

#[test]
fn sha256_fips_180_4() {
    fn check(input: &[u8], expected: &str) {
        let digest = sha256(input);
        assert_eq!(digest.to_hex(), expected);
        assert_eq!(digest.to_string(), expected);
        assert_eq!(Digest::from(digest.into_bytes()), digest);
        for (seed, limit) in [(1, 63), (2, 1024), (99, 8193)] {
            let mut h = Sha256::new();
            split(input, seed, limit, |p| {
                h.update(p);
            });
            assert_eq!(h.finalize(), digest);
        }
    }
    check(
        b"",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    );
    check(
        b"abc",
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    );
    check(
        b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
    );
    check(
        b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhi\
        jklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
        "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1",
    );
    check(
        &vec![b'a'; 1_000_000],
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
    );
}

#[test]
fn sha256_padding_and_repeated_finalization() {
    // Includes both padding boundaries (55/56, 119/120), partial
    // updates and the transition out of the short one-shot path.
    let data: [u8; 257] = core::array::from_fn(|i| (i * 73 + 19) as u8);
    let mut h = Sha256::new();
    for (n, byte) in data.iter().enumerate() {
        assert_eq!(h.finalize(), sha256(&data[..n]), "length {n}");
        h.update(&[]).update(core::slice::from_ref(byte));
    }
    assert_eq!(h.finalize(), sha256(&data));
}

#[test]
fn hmac_sha256_rfc_4231() {
    fn check(key: &[u8], input: &[u8], tag: &str) {
        let full = hmac_sha256(key, input);
        // RFC 4231 case 5 specifies a 128-bit truncated result.
        assert_eq!(&full.to_hex()[..tag.len()], tag);
        let mut h = HmacSha256::new(key);
        split(input, 123, 13, |p| {
            h.update(p);
        });
        assert_eq!(h.finalize(), full);
    }
    check(
        &[0x0b; 20],
        b"Hi There",
        "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7",
    );
    check(
        b"Jefe",
        b"what do ya want for nothing?",
        "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843",
    );
    check(
        &[0xaa; 20],
        &[0xdd; 50],
        "773ea91e36800e46854db8ebd09181a72959098b3ef8c122d9635514ced565fe",
    );
    check(
        &(1..=25).collect::<Vec<_>>(),
        &[0xcd; 50],
        "82558a389a443c0ea4cc819899f2083a85f0faa3e578f8077a2e3ff46729665b",
    );
    check(
        &[0x0c; 20],
        b"Test With Truncation",
        "a3b6167473100ee06e0c796c2955552b",
    );
    check(
        &[0xaa; 131],
        b"Test Using Larger Than Block-Size Key - Hash Key First",
        "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54",
    );
    check(
        &[0xaa; 131],
        b"This is a test using a larger than block-size key and a larger \
        than block-size data. The key needs to be hashed before being used by the HMAC algorithm.",
        "9b09ffa71b942fcb27635fbcd5b0e944bfdc63644f0713938a7f51535c3a35e2",
    );
}

#[test]
fn equal_and_unequal_tags() {
    assert!(constant_time_eq(b"", b""));
    assert!(!constant_time_eq(b"", &[0]));
    let tag = [17; 32];
    assert!(constant_time_eq(&tag, &tag));
    assert!(!constant_time_eq(&tag, &tag[..31]));
    for i in 0..tag.len() {
        let mut altered = tag;
        altered[i] ^= 0x80;
        assert!(!constant_time_eq(&tag, &altered));
        assert_ne!(Digest::from(tag), Digest::from(altered));
    }
}

// All 35 cases from https://github.com/BLAKE3-team/BLAKE3/blob/master/test_vectors/test_vectors.json
// in the order input_len, hash, keyed_hash, derive_key (hex, 131 bytes each).
// The extra 65536-byte row was generated separately with blake3 1.8.9.
const KEY: &[u8; 32] = b"whats the Elvish word for friend";
const CONTEXT: &str = "BLAKE3 2019-12-27 16:29:52 test vectors context";

fn check_output(h: &Blake3, expected: &[u8; 131]) {
    assert_eq!(h.finalize().as_bytes(), &expected[..32]);
    let mut actual = [0; 131];
    h.finalize_xof(&mut actual);
    assert_eq!(actual, *expected);
    let mut reader = h.output_reader();
    let mut parts = [0; 131];
    for range in [0..0, 0..1, 1..63, 63..64, 64..64, 64..129, 129..131] {
        reader.fill(&mut parts[range]);
    }
    assert_eq!(parts, *expected);
    let mut tiny = h.output_reader();
    for byte in expected {
        let mut single = [0];
        tiny.fill(&mut single);
        assert_eq!(single[0], *byte);
    }
}

#[test]
fn blake3_all_modes_and_xof() {
    let input: Vec<u8> = (0..102_400).map(|i| (i % 251) as u8).collect();
    let vectors = include_str!("blake3-vectors.txt");
    assert_eq!(vectors.lines().count(), 36);
    for line in vectors.lines() {
        let mut fields = line.split_ascii_whitespace();
        let n: usize = fields.next().unwrap().parse().unwrap();
        let msg = &input[..n];
        for (state, digest) in [
            (Blake3::new(), blake3(msg)),
            (Blake3::new_keyed(KEY), blake3_keyed(KEY, msg)),
            (
                Blake3::new_derive_key(CONTEXT),
                Digest::from(blake3_derive_key(CONTEXT, msg)),
            ),
        ] {
            let hex = fields.next().unwrap();
            assert_eq!(hex.len(), 262);
            let expected: [u8; 131] =
                core::array::from_fn(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap());
            assert_eq!(digest.as_bytes(), &expected[..32], "input length {n}");
            check_output(state.clone().update(msg), &expected);
            for (seed, limit) in [(42, 127), (17, 2003), (0x1234, 19531)] {
                let mut h = state.clone();
                split(msg, seed, limit, |p| {
                    h.update(p);
                });
                check_output(&h, &expected);
            }
        }
        assert!(fields.next().is_none());
    }
}

#[test]
fn update_after_finalize_at_chunk_boundaries() {
    let data: Vec<u8> = (0..65537).map(|i| (i % 251) as u8).collect();
    let mut h = Blake3::new();
    let mut last = 0;
    for end in [0, 4096, 12288, 12289, 16384, 24576, 65536, 65537] {
        h.update(&data[last..end]);
        assert_eq!(h.finalize(), blake3(&data[..end]));
        last = end;
    }
}
