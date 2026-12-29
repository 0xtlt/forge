//! Statically dispatched serialization for Rust values. Codecs define how to
//! walk a sequence or map and how to represent each scalar. The normal typed
//! path needs neither a registry nor a buffered document.
mod impls;
#[doc(hidden)]
pub mod select;
mod value;

pub use forge_rt::CompactStr;
use std::borrow::Cow;
pub use value::{Data, Fields, Segment, Tree, Value};

/// Write a single value. Implement this trait or derive it from `forge_std`.
pub trait Serialize {
    fn serialize<S: Serializer>(&self, out: &mut S) -> Result<()>;

    #[doc(hidden)]
    fn serialize_fields<S: Serializer>(&self, out: &mut S, _: &mut impl FieldKeys) -> Result<()> {
        Err(out.error("flatten requires a map or struct"))
    }

    #[doc(hidden)]
    fn is_none(&self) -> bool {
        false
    }

    #[doc(hidden)]
    #[inline]
    fn encode<S: Serializer>(&self, out: &mut S) -> Result<()> {
        self.serialize(out)
    }
}

// A plain record only needs a separator flag. Flattened records share one
// set across all contributors to the map, never across nested values.
#[doc(hidden)]
pub trait FieldKeys {
    fn insert_key(&mut self, name: &str, out: &impl Serializer) -> Result<bool>;
}

impl FieldKeys for bool {
    #[inline(always)]
    fn insert_key(&mut self, _: &str, _: &impl Serializer) -> Result<bool> {
        Ok(std::mem::take(self))
    }
}

#[doc(hidden)]
#[derive(Default)]
pub struct CheckedKeys(std::collections::HashSet<String>);

impl FieldKeys for CheckedKeys {
    fn insert_key(&mut self, name: &str, out: &impl Serializer) -> Result<bool> {
        if !self.0.insert(name.to_owned()) {
            return Err(out.error("duplicate serialized field"));
        }
        Ok(self.0.len() == 1)
    }
}

/// Read one value. Borrowed strings can refer to the original input for `'de`.
pub trait Deserialize<'de>: Sized {
    fn deserialize<D: Deserializer<'de>>(input: &mut D) -> Result<Self>;

    #[doc(hidden)]
    #[inline]
    fn decode<D: Deserializer<'de>>(input: &mut D) -> Result<Self> {
        Self::deserialize(input)
    }

    #[doc(hidden)]
    const PLAIN_STRING: bool = false;

    #[doc(hidden)]
    #[inline]
    fn read<D: Deserializer<'de>>(input: &mut D) -> Result<Self> {
        Self::deserialize(input)
    }

    #[doc(hidden)]
    fn plain<D: Deserializer<'de>>(d: &mut D, _: (&'de [u8], usize)) -> Result<Self> {
        Err(d.error("expected a string type"))
    }

    #[doc(hidden)]
    fn missing() -> Option<Self> {
        None
    }

    #[doc(hidden)]
    const CATCH_ALL: bool = false;

    #[doc(hidden)]
    fn accepts_field(_: &str) -> bool {
        true
    }
}

/// A format writer. A key starts a map entry. `first` is true until that
/// entry is written. Sequence items use the same convention.
pub trait Serializer: Sized {
    /// Formats without a null literal omit absent map entries.
    const OMIT_NONE: bool = false;
    fn error(&self, message: &'static str) -> Error;
    fn null(&mut self) -> Result<()>;
    fn boolean(&mut self, value: bool) -> Result<()>;
    fn signed(&mut self, value: i128) -> Result<()>;
    fn unsigned(&mut self, value: u128) -> Result<()>;
    fn float(&mut self, value: f64, repr: std::fmt::Arguments<'_>) -> Result<()>;
    /// Write a buffered number. A writer may preserve its spelling when it
    /// is valid in the target format. Never trust a user-constructed token.
    fn number_text(&mut self, token: &str) -> Result<()> {
        serialize_number(self, token)
    }
    /// Emit one validated raw JSON value. Other formats reject this
    /// operation instead of quoting the token or changing its meaning.
    fn raw_json(&mut self, _value: &str) -> Result<()> {
        Err(self.error("raw JSON requires a JSON writer"))
    }
    fn string(&mut self, value: &str) -> Result<()>;
    fn begin_map(&mut self) -> Result<()>;
    fn key(&mut self, name: &str, first: bool) -> Result<()>;
    fn end_map(&mut self) -> Result<()>;
    fn begin_seq(&mut self) -> Result<()>;
    fn element(&mut self, first: bool) -> Result<()>;
    fn end_seq(&mut self) -> Result<()>;

    #[doc(hidden)]
    #[inline]
    fn field(&mut self, name: &'static str, _literal: &'static str, first: bool) -> Result<()> {
        self.key(name, first)
    }

    fn sequence<T: Serialize>(&mut self, values: &[T]) -> Result<()> {
        self.begin_seq()?;
        for (i, value) in values.iter().enumerate() {
            self.element(i == 0)?;
            value.serialize(self)?;
        }
        self.end_seq()
    }
}

/// Convert a number when the target format cannot copy its spelling.
#[doc(hidden)]
pub fn serialize_number<S: Serializer>(out: &mut S, token: &str) -> Result<()> {
    if let Ok(v) = token.parse::<i128>() {
        return out.signed(v);
    }
    if let Ok(v) = token.parse::<u128>() {
        return out.unsigned(v);
    }
    if token
        .trim_start_matches(['+', '-'])
        .bytes()
        .all(|b| b.is_ascii_digit())
    {
        return Err(out.error("integer out of range"));
    }
    let v = token
        .parse::<f64>()
        .map_err(|_| out.error("invalid number"))?;
    if !v.is_finite() && !matches!(token, "inf" | "+inf" | "-inf" | "nan" | "+nan" | "-nan") {
        return Err(out.error("float out of range"));
    }
    v.serialize(out)
}

/// Data model shared by the streaming and buffered readers.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Kind {
    Null,
    Bool,
    Number,
    String,
    Seq,
    Map,
}

/// A format reader. `next_key` and `element` consume the closing delimiter
/// when they return `None` and `false` respectively.
pub trait Deserializer<'de>: Sized {
    fn source(&self) -> &'de [u8];
    fn offset(&self) -> usize;
    #[cold]
    fn error(&self, message: &'static str) -> Error {
        Error::at(self.source(), self.offset(), message)
    }
    fn kind(&mut self) -> Result<Kind>;
    fn null(&mut self) -> Result<()>;
    fn boolean(&mut self) -> Result<bool>;
    fn number(&mut self) -> Result<Cow<'de, str>>;
    fn string(&mut self) -> Result<Cow<'de, str>>;
    fn begin_map(&mut self) -> Result<()>;
    fn next_key(&mut self, first: &mut bool) -> Result<Option<Cow<'de, str>>>;
    fn begin_seq(&mut self) -> Result<()>;
    fn element(&mut self, first: &mut bool) -> Result<bool>;
    fn skip(&mut self) -> Result<()>;

    /// Consume exactly one JSON value, validating its entire syntax before
    /// returning the original token without surrounding whitespace.
    fn raw_json(&mut self) -> Result<&'de str> {
        Err(self.error("raw JSON requires a streaming JSON reader"))
    }

    /// A finite number spelling which overflows the requested float is an error.
    fn non_finite(&self, _token: &str) -> bool {
        false
    }

    fn compact(&mut self) -> Result<CompactStr> {
        Ok(self.string()?.as_ref().into())
    }

    fn sequence<T: Deserialize<'de>>(&mut self) -> Result<Vec<T>> {
        self.begin_seq()?;
        let mut out = Vec::new();
        let mut first = true;
        while self.element(&mut first)? {
            out.push(T::read(self)?);
        }
        Ok(out)
    }

    /// Buffer only operations that require inspecting a value more than once.
    fn capture(&mut self) -> Result<Value<'de>> {
        Value::capture(self)
    }

    #[doc(hidden)]
    fn compact_text(&mut self, text: &str) -> CompactStr {
        text.into()
    }

    // Formats can optionally probe a record of simple strings in order.
    #[doc(hidden)]
    fn ordered<T>(
        &mut self,
        _keys: &[&str],
        _read: impl FnOnce(&mut Self, &[&str]) -> Option<T>,
    ) -> Option<T> {
        None
    }
    #[doc(hidden)]
    fn ordered_field(&mut self, _: &str, _: &[&str], _: bool) -> Option<(&'de [u8], usize)> {
        None
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Offsets are zero based. Lines and UTF-8 byte columns are one based.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error {
    pub offset: usize,
    pub line: usize,
    pub column: usize,
    pub message: &'static str,
}

impl Error {
    #[cold]
    pub fn at(bytes: &[u8], offset: usize, message: &'static str) -> Self {
        let offset = offset.min(bytes.len());
        let prefix = &bytes[..offset];
        let line = 1 + prefix.iter().filter(|&&b| b == b'\n').count();
        let column = prefix
            .iter()
            .rposition(|&b| b == b'\n')
            .map_or(offset + 1, |i| offset - i);
        Self {
            offset,
            line,
            column,
            message,
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} at line {}, column {} (byte {})",
            self.message, self.line, self.column, self.offset
        )
    }
}
impl std::error::Error for Error {}

/// Cheap dispatch key used by derived readers. An exact string comparison
/// always follows to distinguish fields with the same prefix and length.
#[doc(hidden)]
#[inline]
pub const fn key_id(s: &str) -> u64 {
    let b = s.as_bytes();
    let mut id = (b.len() as u64) << 32;
    let mut i = 0;
    while i < 4 && i < b.len() {
        id |= (b[i] as u64) << (i * 8);
        i += 1;
    }
    id
}

// Schema recursion can revisit the same input without consuming a token.
// Probes and untagged variants can branch repeatedly on the same input.
// Flattened fields also span independent rows, so limit only active calls.
const MAX_SCHEMA_DEPTH: usize = 32;
type Attempts = std::thread::LocalKey<std::cell::Cell<(usize, usize)>>;

struct Guard(&'static Attempts);

impl Guard {
    fn enter(counts: &'static Attempts) -> Option<Self> {
        let (depth, tries) = counts.get();
        if depth >= MAX_SCHEMA_DEPTH || tries >= 4096 {
            return None;
        }
        counts.set((depth + 1, tries + 1));
        Some(Self(counts))
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        let (depth, tries) = self.0.get();
        self.0.set(if depth == 1 {
            (0, 0)
        } else {
            (depth - 1, tries)
        });
    }
}

thread_local! {
    static VARIANTS: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
    static PROBES: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
    static FLATTEN_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

struct FlattenGuard;

impl FlattenGuard {
    fn enter() -> Option<Self> {
        let depth = FLATTEN_DEPTH.get();
        if depth >= MAX_SCHEMA_DEPTH {
            return None;
        }
        FLATTEN_DEPTH.set(depth + 1);
        Some(Self)
    }
}

impl Drop for FlattenGuard {
    fn drop(&mut self) {
        FLATTEN_DEPTH.set(FLATTEN_DEPTH.get() - 1);
    }
}

#[doc(hidden)]
pub fn probe_field(probe: impl FnOnce() -> bool) -> bool {
    let Some(_guard) = Guard::enter(&PROBES) else {
        return false;
    };
    probe()
}

#[doc(hidden)]
pub fn try_variant<'de, T>(
    source: &'de [u8],
    value: &Value<'de>,
    read: impl FnOnce(&mut Tree<'de>) -> Result<T>,
) -> Result<T> {
    let _guard = Guard::enter(&VARIANTS)
        .ok_or_else(|| Error::at(source, value.offset, "untagged variant limit exceeded"))?;
    let mut tree = Tree::new(source, value.clone());
    let result = read(&mut tree)?;
    tree.finish()?;
    Ok(result)
}
