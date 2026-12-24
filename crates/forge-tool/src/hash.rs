//! BLAKE3 hashing for the content-addressed build store (`v2`) and domain-separated cache keys.

pub struct Hasher {
    inner: blake3::Hasher,
}

impl Hasher {
    /// Domain-separated BLAKE3 hasher (`derive_key` mode) for a hardcoded context string.
    pub fn derive_key(context: &str) -> Self {
        Self { inner: blake3::Hasher::new_derive_key(context) }
    }

    /// Length-prefixed field so distinct field boundaries can never collide.
    pub fn field(&mut self, data: impl AsRef<[u8]>) {
        let data = data.as_ref();
        let len = (data.len() as u64).to_le_bytes();
        // Coalesce short fields (len + payload) into one update.
        if data.len() <= 56 {
            let mut buf = [0u8; 64];
            buf[..8].copy_from_slice(&len);
            buf[8..8 + data.len()].copy_from_slice(data);
            self.inner.update(&buf[..8 + data.len()]);
            return;
        }
        self.inner.update(&len);
        self.inner.update(data);
    }

    pub fn hex(self) -> String { self.inner.finalize().to_hex().to_string() }
}

const HEX: &[u8; 16] = b"0123456789abcdef";

pub fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 15) as usize] as char);
    }
    s
}

pub fn hex_of(data: &[u8]) -> String { blake3::hash(data).to_hex().to_string() }

pub fn matches(data: &[u8], expected: &str) -> bool {
    expected.len() == 64 && blake3::hash(data).to_hex().as_str() == expected
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blake3_vectors_matches_and_domain_field_framing() {
        let hello = "ea8f163db38682925e4491c5e58d4bb3506ef8c14eb78a86e908c5624a67200f";
        for (input, want) in [
            ("", "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"),
            ("hello", hello),
            ("abc", "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"),
        ] {
            assert_eq!(hex_of(input.as_bytes()), want);
        }
        assert!(matches(b"hello", hello) && !matches(b"hello", &hello.to_ascii_uppercase()));
        assert!(!matches(b"HELLO", hello) && !matches(b"hello", &hello[..63]));

        let hash_fields = |ctx, fields: &[&[u8]]| {
            let mut h = Hasher::derive_key(ctx);
            for &f in fields { h.field(f); }
            h.hex()
        };
        assert_ne!(hash_fields("forge store v2 domain a", &[&b"same"[..]]), hash_fields("forge store v2 domain b", &[&b"same"[..]]));
        assert_ne!(hash_fields("forge store v2 field test", &[&b"ab"[..], &b"c"[..]]), hash_fields("forge store v2 field test", &[&b"a"[..], &b"bc"[..]]));
        let data = [0xab; 129];
        for len in [0, 1, 7, 8, 55, 56, 57, 64, 129] {
            let mut ref_h = blake3::Hasher::new_derive_key("forge store v2 wire test");
            ref_h.update(&(len as u64).to_le_bytes());
            ref_h.update(&data[..len]);
            ref_h.update(&4u64.to_le_bytes());
            ref_h.update(b"tail");
            assert_eq!(hash_fields("forge store v2 wire test", &[&data[..len], &b"tail"[..]]), ref_h.finalize().to_hex().as_str(), "len={len}");
        }
    }
}
