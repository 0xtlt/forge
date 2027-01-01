//! Native TOML documents. Tables map to Rust records. Date and time literals
//! are calendar-checked and exposed as their exact ISO text. Absent optional
//! fields are omitted on write. The document root must be a table.
#![forbid(unsafe_code)]
mod decode;
mod encode;
mod scalar;
mod table;

pub use encode::{to_string, to_vec};
use forge_serde::Tree;
pub use forge_serde::{CompactStr, Data, Deserialize, Error, Result, Segment, Serialize, Value};

const LIMIT: usize = 64;

/// Extract one literal key or sequence index, validating the entire document.
/// A missing key, out-of-bounds index or incompatible container returns None.
pub fn get<'de, 'k>(
    input: &'de (impl AsRef<[u8]> + ?Sized),
    key: impl Into<Segment<'k>>,
) -> Result<Option<Value<'de>>> {
    get_path(input, &[key.into()])
}

/// Select a nested value by literal keys and zero-based indices. An empty
/// path selects the root. Unrelated collections are checked and discarded.
/// Table declarations and key names remain available for conflict checks.
///
/// ```
/// let path = &["user".into(), "ports".into(), 1.into()];
/// let port = forge_toml::get_path("user.ports = [80, 443]", path)?;
/// assert_eq!(port.unwrap().as_u64(), Some(443));
/// # Ok::<_, forge_toml::Error>(())
/// ```
pub fn get_path<'de>(
    input: &'de (impl AsRef<[u8]> + ?Sized),
    path: &[Segment<'_>],
) -> Result<Option<Value<'de>>> {
    let text = utf8(input.as_ref())?;
    let value = decode::document(text, Some(path))?;
    Ok(forge_serde::select::selected(value, path))
}

pub fn from_str<'de, T: Deserialize<'de>>(input: &'de str) -> Result<T> {
    let value = decode::document(input, ())?;
    Tree::new(input.as_bytes(), value).decode()
}

pub fn from_slice<'de, T: Deserialize<'de>>(input: &'de [u8]) -> Result<T> {
    from_str(utf8(input)?)
}

fn utf8(input: &[u8]) -> Result<&str> {
    std::str::from_utf8(input).map_err(|e| Error::at(input, e.valid_up_to(), "invalid UTF-8"))
}
