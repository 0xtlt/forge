//! Borrow where possible. Retain the source byte offset for type errors even
//! when a table or enum payload is assembled out of input order.
use crate::{Deserialize, Deserializer, Error, Kind, Result, Serialize, Serializer};
use core::ops::Index;
use std::borrow::Cow;

pub type Fields<'de> = Vec<(Cow<'de, str>, Value<'de>)>;

/// One literal map key or zero-based sequence index for document lookups.
/// Keys are never split on dots, slashes or other punctuation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Segment<'a> {
    Key(&'a str),
    Index(usize),
}

impl<'a> From<&'a str> for Segment<'a> {
    fn from(key: &'a str) -> Self {
        Self::Key(key)
    }
}

impl<'a> From<&'a String> for Segment<'a> {
    fn from(key: &'a String) -> Self {
        Self::Key(key)
    }
}

impl From<usize> for Segment<'_> {
    fn from(index: usize) -> Self {
        Self::Index(index)
    }
}

/// A dynamic document shared by JSON, YAML and TOML. Strings, map keys
/// and numbers can borrow from the input. Indexing a missing member or a
/// value of the wrong kind returns a shared null. Use [`Self::get`] or
/// [`Self::get_index`] to distinguish missing entries from explicit nulls.
#[derive(Debug, Clone, PartialEq)]
pub struct Value<'de> {
    pub offset: usize,
    pub data: Data<'de>,
}

/// Numbers retain their spelling so integers do not pass through a float.
#[derive(Debug, Clone, PartialEq)]
pub enum Data<'de> {
    Null,
    Bool(bool),
    Number(Cow<'de, str>),
    String(Cow<'de, str>),
    Seq(Vec<Value<'de>>),
    Map(Fields<'de>),
}

static NULL: Value<'static> = Value::Null;

impl Index<&str> for Value<'_> {
    type Output = Self;

    fn index(&self, key: &str) -> &Self {
        self.get(key).unwrap_or(&NULL)
    }
}

impl Index<usize> for Value<'_> {
    type Output = Self;

    fn index(&self, index: usize) -> &Self {
        self.get_index(index).unwrap_or(&NULL)
    }
}

impl<'de> Value<'de> {
    /// Null without a source position, also used for unsuccessful indexing.
    #[allow(non_upper_case_globals)]
    pub const Null: Self = Self {
        offset: 0,
        data: Data::Null,
    };

    pub fn new(offset: usize, data: Data<'de>) -> Self {
        Self { offset, data }
    }

    /// Return the first matching member in document order.
    pub fn get(&self, key: &str) -> Option<&Self> {
        match &self.data {
            Data::Map(map) => map.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// Return the element at a zero-based array index.
    pub fn get_index(&self, index: usize) -> Option<&Self> {
        self.as_array()?.get(index)
    }

    /// Check for a null value, including the fallback used by indexing.
    pub fn is_null(&self) -> bool {
        matches!(self.data, Data::Null)
    }

    /// Return a boolean without converting strings or numbers.
    pub fn as_bool(&self) -> Option<bool> {
        match self.data {
            Data::Bool(b) => Some(b),
            _ => None,
        }
    }

    /// Borrow the decoded string, including any resolved escapes.
    pub fn as_str(&self) -> Option<&str> {
        if let Data::String(s) = &self.data {
            Some(s)
        } else {
            None
        }
    }

    /// Borrow the elements in input order.
    pub fn as_array(&self) -> Option<&[Self]> {
        if let Data::Seq(xs) = &self.data {
            Some(xs)
        } else {
            None
        }
    }

    /// Borrow all members in input order, including repeated JSON keys.
    pub fn as_object(&self) -> Option<&Fields<'de>> {
        match &self.data {
            Data::Map(entries) => Some(entries),
            _ => None,
        }
    }

    fn number(&self) -> Option<&str> {
        match &self.data {
            Data::Number(n) => Some(n),
            _ => None,
        }
    }

    /// Read a signed integer without rounding or truncating a float.
    pub fn as_i64(&self) -> Option<i64> {
        self.number()?.parse().ok()
    }

    /// Read a nonnegative integer that fits in 64 bits.
    pub fn as_u64(&self) -> Option<u64> {
        self.number()?.parse().ok()
    }

    /// Convert a number to a float. Overflow returns None. Explicit
    /// infinities and NaNs from YAML and TOML are preserved.
    pub fn as_f64(&self) -> Option<f64> {
        let n = self.number()?;
        let f = n.parse::<f64>().ok()?;
        (f.is_finite() || matches!(n, "inf" | "+inf" | "-inf" | "nan" | "+nan" | "-nan"))
            .then_some(f)
    }

    /// Detach the entire subtree from the input, preserving source offsets
    /// and numeric spellings. Already owned strings move without copying.
    pub fn into_owned(self) -> Value<'static> {
        let data = match self.data {
            Data::Null => Data::Null,
            Data::Bool(b) => Data::Bool(b),
            Data::Number(n) => Data::Number(Cow::Owned(n.into_owned())),
            Data::String(s) => Data::String(Cow::Owned(s.into_owned())),
            Data::Seq(items) => Data::Seq(items.into_iter().map(Self::into_owned).collect()),
            Data::Map(entries) => Data::Map(
                entries
                    .into_iter()
                    .map(|(k, v)| (Cow::Owned(k.into_owned()), v.into_owned()))
                    .collect(),
            ),
        };
        Value::new(self.offset, data)
    }

    pub(crate) fn capture<D: Deserializer<'de>>(d: &mut D) -> Result<Self> {
        let kind = d.kind()?;
        let offset = d.offset();
        let data = match kind {
            Kind::Null => {
                d.null()?;
                Data::Null
            }
            Kind::Bool => Data::Bool(d.boolean()?),
            Kind::Number => Data::Number(d.number()?),
            Kind::String => Data::String(d.string()?),
            Kind::Seq => {
                d.begin_seq()?;
                let mut first = true;
                let mut entries = Vec::new();
                while d.element(&mut first)? {
                    entries.push(d.capture()?);
                }
                Data::Seq(entries)
            }
            Kind::Map => {
                d.begin_map()?;
                let mut first = true;
                let mut entries = Vec::new();
                while let Some(key) = d.next_key(&mut first)? {
                    entries.push((key, d.capture()?));
                }
                Data::Map(entries)
            }
        };
        Ok(Self { offset, data })
    }

    /// Separate an enum discriminant and payload, independent of input order.
    #[doc(hidden)]
    pub fn variant(
        self,
        source: &'de [u8],
        tag: Option<&str>,
        content: Option<&str>,
        deny: bool,
    ) -> Result<(Cow<'de, str>, Option<Self>)> {
        let error = |message| Error::at(source, self.offset, message);
        let Some(tag) = tag else {
            return match self.data {
                Data::String(name) => Ok((name, None)),
                Data::Map(mut entries) if entries.len() == 1 => {
                    let (name, value) = entries.pop().unwrap();
                    Ok((name, Some(value)))
                }
                _ => Err(error("expected a variant name or a single-key map")),
            };
        };
        let Data::Map(entries) = self.data else {
            return Err(error("expected tagged enum"));
        };
        let (mut name, mut payload, mut rest) = (None, None, Vec::new());
        for (key, value) in entries {
            if key == tag {
                let Data::String(s) = value.data else {
                    return Err(error("expected enum tag string"));
                };
                if name.replace(s).is_some() {
                    return Err(error("duplicate enum tag"));
                }
            } else if Some(key.as_ref()) == content {
                if payload.replace(value).is_some() {
                    return Err(error("duplicate enum content"));
                }
            } else if content.is_none() {
                rest.push((key, value))
            } else if deny {
                return Err(Error::at(source, value.offset, "unknown enum field"));
            }
        }
        let name = name.ok_or_else(|| error("missing enum tag"))?;
        if content.is_none() {
            payload = Some(Self::new(self.offset, Data::Map(rest)));
        }
        Ok((name, payload))
    }
}

impl<'de: 'a, 'a> Deserialize<'de> for Value<'a> {
    fn deserialize<D: Deserializer<'de>>(d: &mut D) -> Result<Self> {
        d.capture()
    }
}

impl Serialize for Value<'_> {
    fn serialize<S: Serializer>(&self, out: &mut S) -> Result<()> {
        match &self.data {
            Data::Null => out.null(),
            Data::Bool(b) => out.boolean(*b),
            Data::String(s) => out.string(s),
            Data::Number(n) => out.number_text(n),
            Data::Seq(xs) => out.sequence(xs),
            Data::Map(entries) => {
                out.begin_map()?;
                for (i, (k, v)) in entries.iter().enumerate() {
                    out.key(k, i == 0)?;
                    v.serialize(out)?;
                }
                out.end_map()
            }
        }
    }
}

enum Frame<'de> {
    Map(std::vec::IntoIter<(Cow<'de, str>, Value<'de>)>),
    Seq(std::vec::IntoIter<Value<'de>>),
}

/// A consuming reader over a parsed document. Strings borrowed by the result
/// come from `source`, never from temporary parser storage.
pub struct Tree<'de> {
    source: &'de [u8],
    offset: usize,
    value: Option<Value<'de>>,
    stack: Vec<Frame<'de>>,
}

impl<'de> Tree<'de> {
    pub fn new(source: &'de [u8], value: Value<'de>) -> Self {
        Self {
            source,
            offset: value.offset,
            value: Some(value),
            stack: Vec::new(),
        }
    }

    pub fn decode<T: Deserialize<'de>>(mut self) -> Result<T> {
        let item = T::deserialize(&mut self)?;
        self.finish()?;
        Ok(item)
    }

    pub fn finish(&self) -> Result<()> {
        if self.value.is_some() || !self.stack.is_empty() {
            return Err(self.error("incomplete value"));
        }
        Ok(())
    }

    fn set(&mut self, value: Value<'de>) {
        self.offset = value.offset;
        self.value = Some(value);
    }

    #[doc(hidden)]
    pub fn take_fields<T: Deserialize<'de>>(rest: &mut Fields<'de>) -> Fields<'de> {
        if T::CATCH_ALL {
            return std::mem::take(rest);
        }
        let (accepted, other) = std::mem::take(rest)
            .into_iter()
            .partition(|(key, _)| T::accepts_field(key));
        *rest = other;
        accepted
    }

    #[doc(hidden)]
    pub fn flatten<T: Deserialize<'de>>(
        source: &'de [u8],
        offset: usize,
        accepted: Fields<'de>,
    ) -> Result<T> {
        if accepted.is_empty() {
            if let Some(value) = T::missing() {
                return Ok(value);
            }
        }
        let _guard = crate::FlattenGuard::enter()
            .ok_or_else(|| Error::at(source, offset, "flatten limit exceeded"))?;
        Self::new(source, Value::new(offset, Data::Map(accepted))).decode()
    }
}

impl<'de> Deserializer<'de> for Tree<'de> {
    fn source(&self) -> &'de [u8] {
        self.source
    }
    fn offset(&self) -> usize {
        self.offset
    }

    fn capture(&mut self) -> Result<Value<'de>> {
        self.value
            .take()
            .ok_or_else(|| self.error("expected a value"))
    }
    fn skip(&mut self) -> Result<()> {
        self.capture().map(drop)
    }
    fn kind(&mut self) -> Result<Kind> {
        Ok(
            match self
                .value
                .as_ref()
                .ok_or_else(|| self.error("expected a value"))?
                .data
            {
                Data::Null => Kind::Null,
                Data::Bool(_) => Kind::Bool,
                Data::Number(_) => Kind::Number,
                Data::String(_) => Kind::String,
                Data::Map(_) => Kind::Map,
                Data::Seq(_) => Kind::Seq,
            },
        )
    }

    fn null(&mut self) -> Result<()> {
        match self.capture()?.data {
            Data::Null => Ok(()),
            _ => Err(self.error("expected null")),
        }
    }
    fn boolean(&mut self) -> Result<bool> {
        match self.capture()?.data {
            Data::Bool(b) => Ok(b),
            _ => Err(self.error("expected boolean")),
        }
    }
    fn number(&mut self) -> Result<Cow<'de, str>> {
        match self.capture()?.data {
            Data::Number(n) => Ok(n),
            _ => Err(self.error("expected number")),
        }
    }
    fn non_finite(&self, n: &str) -> bool {
        matches!(n, "inf" | "+inf" | "-inf" | "nan" | "+nan" | "-nan")
    }
    fn string(&mut self) -> Result<Cow<'de, str>> {
        match self.capture()?.data {
            Data::String(s) => Ok(s),
            _ => Err(self.error("expected string")),
        }
    }
    fn compact(&mut self) -> Result<crate::CompactStr> {
        match self.capture()?.data {
            Data::String(s) => Ok(s.as_ref().into()),
            _ => Err(self.error("expected string")),
        }
    }
    fn begin_map(&mut self) -> Result<()> {
        let Data::Map(entries) = self.capture()?.data else {
            return Err(self.error("expected map"));
        };
        self.stack.push(Frame::Map(entries.into_iter()));
        Ok(())
    }
    fn next_key(&mut self, first: &mut bool) -> Result<Option<Cow<'de, str>>> {
        let Some(Frame::Map(entries)) = self.stack.last_mut() else {
            return Err(self.error("expected map entry"));
        };
        if let Some((key, value)) = entries.next() {
            *first = false;
            self.set(value);
            Ok(Some(key))
        } else {
            self.stack.pop();
            Ok(None)
        }
    }
    fn sequence<T: Deserialize<'de>>(&mut self) -> Result<Vec<T>> {
        let Data::Seq(items) = self.capture()?.data else {
            return Err(self.error("expected sequence"));
        };
        // The size in memory of an output element can greatly exceed that
        // of a parsed scalar. Bound the reservation before checking its type.
        let limit = (16 << 20) / std::mem::size_of::<T>().max(1);
        let mut out = Vec::with_capacity(items.len().min(limit));
        for item in items {
            self.set(item);
            out.push(T::read(self)?);
        }
        Ok(out)
    }
    fn begin_seq(&mut self) -> Result<()> {
        let Data::Seq(items) = self.capture()?.data else {
            return Err(self.error("expected sequence"));
        };
        self.stack.push(Frame::Seq(items.into_iter()));
        Ok(())
    }
    fn element(&mut self, first: &mut bool) -> Result<bool> {
        let Some(Frame::Seq(items)) = self.stack.last_mut() else {
            return Err(self.error("expected sequence element"));
        };
        if let Some(value) = items.next() {
            *first = false;
            self.set(value);
            Ok(true)
        } else {
            self.stack.pop();
            Ok(false)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn typed_tree_and_borrowed_fields() {
        let input = b"x: [word]";
        let value = Value::new(
            0,
            Data::Map(vec![(
                "x".into(),
                Value::new(
                    3,
                    Data::Seq(vec![Value::new(4, Data::String("word".into()))]),
                ),
            )]),
        );
        assert_eq!(
            value.get("x").unwrap().as_array().unwrap()[0].as_str(),
            Some("word")
        );
        let err = Tree::new(input, value.clone())
            .decode::<BTreeMap<String, Vec<u8>>>()
            .unwrap_err();
        assert_eq!((err.offset, err.column), (4, 5));
        let map = Tree::new(input, value)
            .decode::<BTreeMap<&str, Vec<&str>>>()
            .unwrap();
        assert_eq!(map["x"], ["word"]);
    }
}
