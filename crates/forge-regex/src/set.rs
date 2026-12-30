use crate::{Error, Regex};

/// A collection of expressions. Matches are reported in pattern order,
/// including duplicate patterns. Each expression has a bounded search cache.
#[derive(Clone, Debug)]
pub struct RegexSet {
    regexes: Vec<Regex>,
}

impl RegexSet {
    /// Compile each pattern, failing on the first invalid expression.
    pub fn new<I, S>(patterns: I) -> Result<Self, Error>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let regexes = patterns
            .into_iter()
            .map(|p| Regex::new(p.as_ref()))
            .collect::<Result<_, _>>()?;
        Ok(Self { regexes })
    }

    /// Return true as soon as any pattern matches.
    pub fn is_match(&self, text: &str) -> bool {
        self.regexes.iter().any(|r| r.is_match(text))
    }

    /// Report all matching pattern indices.
    pub fn matches(&self, text: &str) -> SetMatches {
        let indices = self
            .regexes
            .iter()
            .enumerate()
            .filter_map(|(i, r)| r.is_match(text).then_some(i))
            .collect();
        SetMatches {
            indices,
            len: self.len(),
        }
    }

    /// Number of patterns.
    pub fn len(&self) -> usize {
        self.regexes.len()
    }
    /// Whether this set contains no patterns.
    pub fn is_empty(&self) -> bool {
        self.regexes.is_empty()
    }
}

/// Matching pattern indices from [RegexSet::matches].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SetMatches {
    indices: Vec<usize>,
    len: usize,
}

impl SetMatches {
    /// Whether any pattern matched.
    pub fn matched_any(&self) -> bool {
        !self.indices.is_empty()
    }
    /// Whether the pattern at this index matched.
    pub fn matched(&self, i: usize) -> bool {
        self.indices.binary_search(&i).is_ok()
    }
    /// Total number of patterns tested, including those that did not match.
    pub fn len(&self) -> usize {
        self.len
    }
    /// Whether zero patterns were tested.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Iterate over the matching indices in ascending order.
    pub fn iter(&self) -> std::iter::Copied<std::slice::Iter<'_, usize>> {
        self.indices.iter().copied()
    }
}

impl IntoIterator for SetMatches {
    type Item = usize;
    type IntoIter = std::vec::IntoIter<usize>;
    fn into_iter(self) -> Self::IntoIter {
        self.indices.into_iter()
    }
}

impl<'a> IntoIterator for &'a SetMatches {
    type Item = usize;
    type IntoIter = std::iter::Copied<std::slice::Iter<'a, usize>>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
