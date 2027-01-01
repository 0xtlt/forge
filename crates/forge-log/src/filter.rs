use std::fmt;
use std::str::FromStr;

/// Severity, ordered from least to most verbose.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(u8)]
pub enum Level {
    Error = 1,
    Warn,
    Info,
    Debug,
    Trace,
}

impl Level {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Error => "ERROR",
            Self::Warn => "WARN",
            Self::Info => "INFO",
            Self::Debug => "DEBUG",
            Self::Trace => "TRACE",
        }
    }

    pub(crate) fn from_u8(value: u8) -> Option<Self> {
        match value {
            1 => Some(Self::Error),
            2 => Some(Self::Warn),
            3 => Some(Self::Info),
            4 => Some(Self::Debug),
            5 => Some(Self::Trace),
            _ => None,
        }
    }
}

impl fmt::Display for Level {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A directive has an invalid level or target.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InvalidFilter;

impl fmt::Display for InvalidFilter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("expected a level, a module prefix or a module=level directive")
    }
}

impl std::error::Error for InvalidFilter {}

impl FromStr for Level {
    type Err = InvalidFilter;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        [
            Self::Error,
            Self::Warn,
            Self::Info,
            Self::Debug,
            Self::Trace,
        ]
        .into_iter()
        .find(|l| s.eq_ignore_ascii_case(l.as_str()))
        .ok_or(InvalidFilter)
    }
}

fn threshold(s: &str) -> Result<Option<Level>, InvalidFilter> {
    if s.eq_ignore_ascii_case("off") {
        Ok(None)
    } else {
        s.parse().map(Some)
    }
}

/// Comma-separated RUST_LOG directives. The longest matching prefix wins.
/// Bare targets enable trace and a missing global level leaves other targets off.
///
/// ```
/// use forge_log::{Filter, Level};
/// let filter: Filter = "info,app=debug,app::noisy=off".parse()?;
/// assert!(filter.enabled(Level::Debug, "app::http"));
/// assert!(!filter.enabled(Level::Error, "app::noisy"));
/// # Ok::<_, forge_log::InvalidFilter>(())
/// ```
#[derive(Clone, Debug)]
pub struct Filter {
    global: Option<Level>,
    targets: Vec<(String, Option<Level>)>,
}

impl Filter {
    pub fn enabled(&self, level: Level, target: &str) -> bool {
        let limit = self
            .targets
            .iter()
            .find(|(prefix, _)| target.starts_with(prefix))
            .map_or(self.global, |(_, limit)| *limit);
        Some(level) <= limit
    }

    /// The most verbose level admitted by any directive. None means off.
    pub fn max_level(&self) -> Option<Level> {
        self.targets
            .iter()
            .fold(self.global, |max, (_, level)| max.max(*level))
    }
}

impl FromStr for Filter {
    type Err = InvalidFilter;

    fn from_str(spec: &str) -> Result<Self, Self::Err> {
        let mut filter = Self {
            global: None,
            targets: Vec::new(),
        };
        let mut empty = true;
        for directive in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            empty = false;
            let (prefix, level) = if let Some((prefix, level)) = directive.split_once('=') {
                let level = level.trim();
                let limit = if level.is_empty() {
                    Some(Level::Trace)
                } else {
                    threshold(level)?
                };
                (prefix.trim(), limit)
            } else if let Ok(level) = threshold(directive) {
                filter.global = level;
                continue;
            } else {
                (directive, Some(Level::Trace))
            };
            if prefix.is_empty() || prefix.contains('/') || prefix.chars().any(char::is_whitespace)
            {
                return Err(InvalidFilter);
            }
            if let Some((_, old)) = filter.targets.iter_mut().find(|(name, _)| name == prefix) {
                *old = level;
            } else {
                filter.targets.push((prefix.to_owned(), level));
            }
        }
        if empty {
            filter.global = Some(Level::Info);
        }
        filter
            .targets
            .sort_unstable_by_key(|(name, _)| std::cmp::Reverse(name.len()));
        Ok(filter)
    }
}
