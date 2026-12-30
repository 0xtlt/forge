use crate::{Decoder, Deserialize, Deserializer, Result, Segment, Serialize, Serializer};

/// One validated JSON token borrowed from the input. Its internal whitespace,
/// string escapes and number spellings survive serialization unchanged.
/// Decoding requires a streaming JSON reader with access to the original text.
///
/// ```
/// use forge_json::{from_str, RawValue, to_string};
/// let token: RawValue = from_str(" [1e+2, null] ")?;
/// assert_eq!(token.as_str(), "[1e+2, null]");
/// assert_eq!(to_string(&token)?, token.as_str());
/// # Ok::<_, forge_json::Error>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawValue<'de>(&'de str);

impl<'de> RawValue<'de> {
    /// Validate one complete JSON text and discard only outer whitespace.
    pub fn from_raw_str(input: &'de str) -> Result<Self> {
        crate::from_str(input)
    }

    /// Borrow the exact token for later decoding.
    pub fn as_str(&self) -> &'de str {
        self.0
    }

    /// Borrow the original UTF-8 bytes.
    pub fn as_bytes(&self) -> &'de [u8] {
        self.0.as_bytes()
    }
}

impl<'de: 'a, 'a> Deserialize<'de> for RawValue<'a> {
    fn deserialize<D: Deserializer<'de>>(input: &mut D) -> Result<Self> {
        input.raw_json().map(Self)
    }
}

impl Serialize for RawValue<'_> {
    fn serialize<S: Serializer>(&self, out: &mut S) -> Result<()> {
        out.raw_json(self.0)
    }
}

/// Look up a literal object key or array index. Missing entries and type
/// mismatches return None. The entire input is checked, including the suffix.
pub fn get<'de, 'k>(
    input: &'de (impl AsRef<[u8]> + ?Sized),
    key: impl Into<Segment<'k>>,
) -> Result<Option<RawValue<'de>>> {
    get_path(input, &[key.into()])
}

/// String-slice spelling of [`get`].
pub fn get_str<'de, 'k>(
    input: &'de str,
    key: impl Into<Segment<'k>>,
) -> Result<Option<RawValue<'de>>> {
    get(input, key)
}

/// Byte-slice spelling of [`get`]. Invalid UTF-8 is an error.
pub fn get_slice<'de, 'k>(
    input: &'de [u8],
    key: impl Into<Segment<'k>>,
) -> Result<Option<RawValue<'de>>> {
    get(input, key)
}

/// Borrow a nested JSON token without building a tree or allocating decoded
/// keys. An empty path selects the root. Repeated keys along the requested
/// path are errors, even when the remaining path is missing.
///
/// ```
/// let text = r#"{"rows":[{"id":7}]}"#;
/// let raw = forge_json::get_path(text, &["rows".into(), 0.into(), "id".into()])?;
/// assert_eq!(raw.unwrap().as_str(), "7");
/// # Ok::<_, forge_json::Error>(())
/// ```
pub fn get_path<'de>(
    input: &'de (impl AsRef<[u8]> + ?Sized),
    path: &[Segment<'_>],
) -> Result<Option<RawValue<'de>>> {
    let mut decoder = Decoder::from_bytes(input.as_ref());
    let found = decoder.select(path)?;
    decoder.finish()?;
    Ok(found.map(RawValue))
}
