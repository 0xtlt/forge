//! Owned UTF-8 strings shared by Forge formats. No global pool or allocator hooks.

use std::{
    borrow::Borrow,
    cmp::Ordering,
    fmt,
    hash::{Hash, Hasher},
    ops::Deref,
    sync::Arc,
};

/// An immutable 24-byte UTF-8 string. Up to 23 bytes live in the value.
/// Longer strings use a reference-counted allocation, shared on clone.
/// No form borrows the input. The internal tag and padding are private.
#[derive(Clone)]
#[repr(align(8))]
pub struct CompactStr(Repr);

// The tag is one byte. Full uses the space that stores Short's length.
// Shared's pointer is aligned by the compiler, including on strict-alignment CPUs.
#[derive(Clone)]
#[repr(u8)]
enum Repr {
    Short(u8, [u8; 22]),
    Full([u8; 23]),
    Shared(Arc<str>),
}

const _: () = assert!(std::mem::size_of::<CompactStr>() == 24);
const _: () = assert!(std::mem::align_of::<CompactStr>() == 8);

impl CompactStr {
    pub const INLINE_CAPACITY: usize = 23;

    /// Fast path for a parser with at least 22 readable bytes. Return None
    /// for a shorter window, a prefix longer than 22, or a non-ASCII prefix.
    /// The caller can fall back to a checked conversion from UTF-8.
    #[inline(always)]
    pub fn try_inline_ascii(s: &[u8], len: usize) -> Option<Self> {
        if len > 22 {
            return None;
        }
        let window = s.first_chunk::<22>()?;
        // A mask starting at 22-len preserves exactly len bytes. The last two
        // words overlap by two bytes and agree there. No bytes
        // from the next member end up stored in this string.
        const MASK: [u8; 44] = {
            let mut a = [0; 44];
            let mut i = 0;
            while i < 22 {
                a[i] = 255;
                i += 1;
            }
            a
        };
        let keep = &MASK[22 - len..];
        let word = |offset: usize| {
            let end = offset + 8;
            u64::from_ne_bytes(window[offset..end].try_into().unwrap())
                & u64::from_ne_bytes(keep[offset..end].try_into().unwrap())
        };
        let (lo, mid, hi) = (word(0), word(8), word(14));
        if (lo | mid | hi) & 0x8080_8080_8080_8080 != 0 {
            return None;
        }
        let mut buf = [0; 22];
        buf[..8].copy_from_slice(&lo.to_ne_bytes());
        buf[8..16].copy_from_slice(&mid.to_ne_bytes());
        buf[14..22].copy_from_slice(&hi.to_ne_bytes());
        Some(Self(Repr::Short(len as u8, buf)))
    }

    #[inline]
    pub fn as_str(&self) -> &str {
        let bytes = match &self.0 {
            Repr::Short(n, buf) => &buf[..*n as usize],
            Repr::Full(buf) => &buf[..],
            Repr::Shared(text) => return text,
        };
        // SAFETY: From<&str> copies complete UTF-8 strings. try_inline_ascii
        // checks every byte of the stored prefix for the high bit. The
        // representation is private and the bytes cannot be mutated.
        unsafe { std::str::from_utf8_unchecked(bytes) }
    }

    pub fn is_inline(&self) -> bool {
        !matches!(self.0, Repr::Shared(_))
    }
}

impl From<&str> for CompactStr {
    #[inline]
    fn from(text: &str) -> Self {
        let bytes = text.as_bytes();
        match bytes.len() {
            0..=22 => {
                let mut buf = [0; 22];
                buf[..bytes.len()].copy_from_slice(bytes);
                Self(Repr::Short(bytes.len() as u8, buf))
            }
            23 => Self(Repr::Full(bytes.try_into().unwrap())),
            _ => Self(Repr::Shared(Arc::from(text))),
        }
    }
}

impl From<String> for CompactStr {
    fn from(text: String) -> Self {
        text.as_str().into()
    }
}

impl From<&String> for CompactStr {
    fn from(text: &String) -> Self {
        text.as_str().into()
    }
}

impl From<CompactStr> for String {
    fn from(text: CompactStr) -> Self {
        text.as_str().to_owned()
    }
}

impl Default for CompactStr {
    fn default() -> Self {
        Self::from("")
    }
}

impl Deref for CompactStr {
    type Target = str;
    #[inline]
    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl AsRef<str> for CompactStr {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl AsRef<[u8]> for CompactStr {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_str().as_bytes()
    }
}

impl std::str::FromStr for CompactStr {
    type Err = std::convert::Infallible;
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        Ok(Self::from(text))
    }
}

impl Borrow<str> for CompactStr {
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for CompactStr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self.as_str(), f)
    }
}

impl fmt::Debug for CompactStr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_str(), f)
    }
}

impl<T: AsRef<str> + ?Sized> PartialEq<T> for CompactStr {
    fn eq(&self, other: &T) -> bool {
        self.as_str() == other.as_ref()
    }
}

impl PartialEq<CompactStr> for str {
    fn eq(&self, other: &CompactStr) -> bool {
        self == other.as_str()
    }
}

impl PartialEq<CompactStr> for &str {
    fn eq(&self, other: &CompactStr) -> bool {
        *self == other.as_str()
    }
}

impl PartialEq<CompactStr> for String {
    fn eq(&self, other: &CompactStr) -> bool {
        self.as_str() == other.as_str()
    }
}

impl Eq for CompactStr {}

impl PartialOrd for CompactStr {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for CompactStr {
    fn cmp(&self, other: &Self) -> Ordering {
        self.as_str().cmp(other.as_str())
    }
}

impl Hash for CompactStr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_str().hash(state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        collections::HashMap,
        mem::{align_of, size_of},
    };

    #[test]
    fn size_and_ownership() {
        assert_eq!((size_of::<CompactStr>(), align_of::<CompactStr>()), (24, 8));
        #[cfg(target_pointer_width = "64")]
        assert_eq!(size_of::<CompactStr>(), size_of::<String>());
        for n in (0..=64).chain([127, 256, 1000, 4096]) {
            for tail in ["", "\0", "é", "界", "🦀"] {
                let s = format!("{}{}", "a".repeat(n), tail);
                let a = CompactStr::from(s.clone());
                let b = a.clone();
                assert_eq!(a, s);
                assert_eq!(s.as_str(), a);
                assert_eq!(a.is_inline(), s.len() <= 23);
                if !a.is_inline() {
                    assert_eq!(a.as_ptr(), b.as_ptr());
                }
                drop(a);
                assert_eq!(b.to_string(), s);
                assert_eq!(format!("{b:?}"), format!("{s:?}"));
                assert_eq!(String::from(b), s);
            }
        }
    }

    #[test]
    fn inline_prefix_checks_every_lane_and_erases_the_suffix() {
        for len in 0..=22 {
            let mut buf = [b'x'; 30];
            buf[len..].fill(0xff);
            let value = CompactStr::try_inline_ascii(&buf, len).unwrap();
            assert_eq!(value, "x".repeat(len));
            let Repr::Short(n, bytes) = &value.0 else {
                panic!()
            };
            assert_eq!(usize::from(*n), len);
            assert!(bytes[len..].iter().all(|&b| b == 0));
            for i in 0..len {
                for b in [128, 191, 192, 224, 255] {
                    buf[i] = b;
                    assert!(CompactStr::try_inline_ascii(&buf, len).is_none());
                }
                buf[i] = b'x';
            }
            assert!(CompactStr::try_inline_ascii(&buf[..21], len).is_none());
        }
        for len in [23, 24, 1000, usize::MAX] {
            assert!(CompactStr::try_inline_ascii(&[0; 64], len).is_none());
        }
    }

    #[test]
    fn string_interop() {
        let text = "héllo";
        let value: CompactStr = text.parse().unwrap();
        let bytes: &[u8] = value.as_ref();
        assert_eq!(bytes, text.as_bytes());
        let borrowed: &str = value.borrow();
        assert_eq!(borrowed, text);
        assert!(value == *text && value == text);
        assert!(CompactStr::default() < value);
        let owned: String = value.clone().into();
        assert_eq!(owned, value);
        assert_eq!(value, owned);
        assert_eq!(value.to_uppercase(), "HÉLLO");
    }

    #[test]
    fn hash_and_drop() {
        let mut keys = HashMap::new();
        for n in 0..80 {
            let text = "z".repeat(n);
            keys.insert(CompactStr::from(&text), n);
            assert_eq!(keys.get(text.as_str()), Some(&n));
        }
        let clone = keys.clone();
        drop(keys);
        assert_eq!(clone[""], 0);
        assert_eq!(clone["zz"], 2);
    }
}
