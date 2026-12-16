//! BLAKE3 hashing for Forge's content-addressed build store (`v2`) and
//! internal cache keys.
//!
//! Blobs are addressed by plain `blake3::hash(bytes)` (matching `b3sum`).
//! Structured cache keys use BLAKE3's built-in domain separation
//! ([`Hasher::derive_key`]) plus length-prefixed fields ([`Hasher::field`])
//! so distinct key kinds and field boundaries can never collide.

pub struct Hasher {
    inner: blake3::Hasher,
    /// The fields hashed so far, when debugging a key (`FORGE_KEY_TRACE`).
    pub trace: Option<String>,
}

impl Hasher {
    /// Creates a domain-separated BLAKE3 hasher using BLAKE3's `derive_key`
    /// mode. `context` should be a hardcoded, globally unique description of
    /// the key domain (e.g. `"forge store v2 unit"`).
    pub fn derive_key(context: &str) -> Self {
        Self {
            inner: blake3::Hasher::new_derive_key(context),
            trace: None,
        }
    }

    /// A length-prefixed field: `field("ab") + field("c")` never collides
    /// with `field("a") + field("bc")`.
    pub fn field(&mut self, data: impl AsRef<[u8]>) {
        let data = data.as_ref();
        if let Some(t) = &mut self.trace {
            t.push_str(&String::from_utf8_lossy(data));
            t.push('\n');
        }
        let len = (data.len() as u64).to_le_bytes();
        // Most fields are short; coalesce length + payload into one update.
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

    pub fn hex(self) -> String {
        self.inner.finalize().to_hex().to_string()
    }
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

/// Lowercase 64-character BLAKE3 hex digest of `data`.
pub fn hex_of(data: &[u8]) -> String {
    blake3::hash(data).to_hex().to_string()
}

/// Returns whether `data`'s BLAKE3 digest equals `expected` (64 lowercase hex
/// digits).
pub fn matches(data: &[u8], expected: &str) -> bool {
    expected.len() == 64 && blake3::hash(data).to_hex().as_str() == expected
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_blake3_vectors() {
        assert_eq!(
            hex_of(b""),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
        assert_eq!(
            hex_of(b"hello"),
            "ea8f163db38682925e4491c5e58d4bb3506ef8c14eb78a86e908c5624a67200f"
        );
        assert_eq!(
            hex_of(b"abc"),
            "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
        );
        assert!(matches(b"hello", "ea8f163db38682925e4491c5e58d4bb3506ef8c14eb78a86e908c5624a67200f"));
        assert!(!matches(b"hello", "EA8F163DB38682925E4491C5E58D4BB3506EF8C14EB78A86E908C5624A67200F"));
        assert!(!matches(b"HELLO", "ea8f163db38682925e4491c5e58d4bb3506ef8c14eb78a86e908c5624a67200f"));
        assert!(!matches(b"hello", "ea8f163db38682925e4491c5e58d4bb3506ef8c14eb78a86e908c5624a67200"));
    }

    #[test]
    fn derive_key_separates_domains() {
        let mut a = Hasher::derive_key("forge store v2 domain a");
        a.field("same");
        let mut b = Hasher::derive_key("forge store v2 domain b");
        b.field("same");
        assert_ne!(a.hex(), b.hex());
    }

    #[test]
    fn fields_are_length_prefixed_and_match_wire_bytes() {
        let mut a = Hasher::derive_key("forge store v2 field test");
        a.field("ab");
        a.field("c");
        let mut b = Hasher::derive_key("forge store v2 field test");
        b.field("a");
        b.field("bc");
        assert_ne!(a.hex(), b.hex());

        let data = [0xab; 129];
        for len in [0, 1, 7, 8, 55, 56, 57, 64, 129] {
            let mut h = Hasher::derive_key("forge store v2 wire test");
            h.field(&data[..len]);
            h.field("tail");

            let mut ref_h = blake3::Hasher::new_derive_key("forge store v2 wire test");
            ref_h.update(&(len as u64).to_le_bytes());
            ref_h.update(&data[..len]);
            ref_h.update(&4u64.to_le_bytes());
            ref_h.update(b"tail");
            assert_eq!(h.hex(), ref_h.finalize().to_hex().as_str(), "len={len}");
        }
    }

    #[test]
    fn trace_records_every_field() {
        let mut h = Hasher::derive_key("forge store v2 trace test");
        h.trace = Some(String::new());
        h.field("first");
        h.field("second");
        assert_eq!(h.trace.as_deref(), Some("first\nsecond\n"));
    }
}
