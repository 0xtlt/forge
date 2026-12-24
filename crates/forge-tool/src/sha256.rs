//! SHA-256 for external checksums (`SHA256SUMS`, `self-update`) and SBOM UUIDs.

use aws_lc_rs::digest::{self, Context, SHA256};

pub struct Sha256(Context);

impl Sha256 {
    pub fn new() -> Self { Self(Context::new(&SHA256)) }
    pub fn update(&mut self, data: &[u8]) { self.0.update(data); }
    pub fn finish(self) -> [u8; 32] { self.0.finish().as_ref().try_into().unwrap() }
}

pub fn hex(bytes: &[u8]) -> String { crate::hash::hex(bytes) }
pub fn hex_of(data: &[u8]) -> String { hex(digest::digest(&SHA256, data).as_ref()) }
pub fn matches(data: &[u8], expected: &str) -> bool { expected.len() == 64 && hex_of(data) == expected }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_vectors_and_streaming() {
        assert_eq!(hex_of(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        let mut h = Sha256::new();
        h.update(b"ab");
        h.update(b"c");
        let got = hex(&h.finish());
        assert_eq!(got, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(got, hex_of(b"abc"));
        assert!(matches(b"abc", &got) && !matches(b"abd", &got) && !matches(b"abc", &got[..63]));
    }
}
