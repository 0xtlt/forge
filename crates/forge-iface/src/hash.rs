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
