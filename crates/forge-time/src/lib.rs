//! Gregorian dates, Unix timestamps and fixed-offset RFC 3339, without
//! dependencies. [`Instant`] is the monotonic clock for measuring elapsed time.
//!
//! ```
//! use forge_time::{Duration, Timestamp, parse_rfc3339};
//!
//! let local = parse_rfc3339("1969-12-31T23:59:59.125-01:00")?;
//! let utc = local.to_timestamp();
//! assert_eq!(utc.as_unix_millis(), 3_599_125);
//! let end = utc.checked_add(Duration::from_secs(1)).unwrap();
//! let mut buf = [0; 35];
//! assert_eq!(end.write_rfc3339(&mut buf), "1970-01-01T01:00:00.125Z");
//! # Ok::<_, forge_time::Error>(())
//! ```
#![forbid(unsafe_code)]

mod civil;
mod rfc3339;

pub use civil::{days_in_month, is_leap_year, Date, DateTime, Time, UtcOffset, Weekday};
pub use rfc3339::{parse_rfc3339, Rfc3339};
use std::time::SystemTime;
pub use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    InvalidDate,
    InvalidTime,
    InvalidOffset,
    InvalidFormat,
    OutOfRange,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidDate => "invalid Gregorian date",
            Self::InvalidTime => "invalid time of day",
            Self::InvalidOffset => "invalid or unrepresentable UTC offset",
            Self::InvalidFormat => "invalid RFC 3339 syntax",
            Self::OutOfRange => "time outside the representable range",
        })
    }
}

impl std::error::Error for Error {}

const BILLION: i128 = 1_000_000_000;

/// A signed span with nanosecond precision. Whole units truncate toward zero.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct SignedDuration(i128);

impl SignedDuration {
    pub const ZERO: Self = Self(0);

    pub const fn from_secs(secs: i64) -> Self {
        Self(secs as i128 * BILLION)
    }
    pub const fn from_millis(ms: i64) -> Self {
        Self(ms as i128 * 1_000_000)
    }
    pub const fn from_nanos(ns: i128) -> Self {
        Self(ns)
    }
    pub const fn as_secs(self) -> i128 {
        self.0 / BILLION
    }
    pub const fn as_millis(self) -> i128 {
        self.0 / 1_000_000
    }
    pub const fn as_nanos(self) -> i128 {
        self.0
    }
    pub const fn is_negative(self) -> bool {
        self.0 < 0
    }

    pub fn checked_add(self, other: Self) -> Option<Self> {
        self.0.checked_add(other.0).map(Self)
    }

    pub fn checked_sub(self, other: Self) -> Option<Self> {
        self.0.checked_sub(other.0).map(Self)
    }

    /// The absolute duration, if it fits the standard library's u64 seconds.
    pub fn unsigned_abs(self) -> Option<Duration> {
        let n = self.0.unsigned_abs();
        let secs = u64::try_from(n / BILLION as u128).ok()?;
        Some(Duration::new(secs, (n % BILLION as u128) as u32))
    }
}

impl From<Duration> for SignedDuration {
    fn from(value: Duration) -> Self {
        Self(value.as_nanos() as i128)
    }
}

/// A UTC instant. Seconds and milliseconds round down, including before 1970.
/// The fractional nanosecond component is always in `0..1_000_000_000`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Timestamp {
    secs: i64,
    nanos: u32,
}

impl Timestamp {
    pub const UNIX_EPOCH: Self = Self::from_unix_secs(0);
    pub const MIN: Self = Self::from_unix_secs(i64::MIN);
    pub const MAX: Self = Self {
        secs: i64::MAX,
        nanos: 999_999_999,
    };

    /// Read the system wall clock in UTC.
    pub fn now() -> Self {
        Self::try_from(SystemTime::now()).expect("system clock outside i64 Unix seconds")
    }

    pub const fn from_unix_secs(secs: i64) -> Self {
        Self { secs, nanos: 0 }
    }

    pub const fn from_unix_millis(ms: i64) -> Self {
        Self {
            secs: ms.div_euclid(1000),
            nanos: ms.rem_euclid(1000) as u32 * 1_000_000,
        }
    }

    /// # Panics
    /// If whole seconds do not fit in i64. See [`Self::checked_from_unix_nanos`].
    pub const fn from_unix_nanos(ns: i128) -> Self {
        match Self::checked_from_unix_nanos(ns) {
            Some(value) => value,
            None => panic!("timestamp outside i64 Unix seconds"),
        }
    }

    pub const fn checked_from_unix_nanos(ns: i128) -> Option<Self> {
        let secs = ns.div_euclid(BILLION);
        if secs < i64::MIN as i128 || secs > i64::MAX as i128 {
            return None;
        }
        Some(Self {
            secs: secs as i64,
            nanos: ns.rem_euclid(BILLION) as u32,
        })
    }

    pub const fn as_unix_secs(self) -> i64 {
        self.secs
    }
    pub const fn as_unix_millis(self) -> i128 {
        self.secs as i128 * 1000 + (self.nanos / 1_000_000) as i128
    }
    pub const fn as_unix_nanos(self) -> i128 {
        self.secs as i128 * BILLION + self.nanos as i128
    }
    pub const fn subsec_nanos(self) -> u32 {
        self.nanos
    }

    /// Accepts both [`Duration`] and [`SignedDuration`].
    pub fn checked_add(self, duration: impl Into<SignedDuration>) -> Option<Self> {
        Self::checked_from_unix_nanos(self.as_unix_nanos().checked_add(duration.into().0)?)
    }

    /// Accepts both [`Duration`] and [`SignedDuration`].
    pub fn checked_sub(self, duration: impl Into<SignedDuration>) -> Option<Self> {
        Self::checked_from_unix_nanos(self.as_unix_nanos().checked_sub(duration.into().0)?)
    }

    /// Signed difference, negative if `earlier` is after `self`.
    pub const fn duration_since(self, earlier: Self) -> SignedDuration {
        SignedDuration(self.as_unix_nanos() - earlier.as_unix_nanos())
    }

    /// Unsigned difference, or `None` if `earlier` is after `self`.
    pub fn checked_duration_since(self, earlier: Self) -> Option<Duration> {
        if self < earlier {
            return None;
        }
        self.duration_since(earlier).unsigned_abs()
    }
}

impl TryFrom<SystemTime> for Timestamp {
    type Error = Error;

    fn try_from(time: SystemTime) -> Result<Self, Error> {
        match time.duration_since(SystemTime::UNIX_EPOCH) {
            Ok(d) => Ok(Self {
                secs: i64::try_from(d.as_secs()).map_err(|_| Error::OutOfRange)?,
                nanos: d.subsec_nanos(),
            }),
            Err(e) => Self::checked_from_unix_nanos(-(e.duration().as_nanos() as i128))
                .ok_or(Error::OutOfRange),
        }
    }
}

impl TryFrom<Timestamp> for SystemTime {
    type Error = Error;

    fn try_from(time: Timestamp) -> Result<Self, Error> {
        let span = time.duration_since(Timestamp::UNIX_EPOCH);
        let duration = span.unsigned_abs().ok_or(Error::OutOfRange)?;
        if span.is_negative() {
            Self::UNIX_EPOCH.checked_sub(duration)
        } else {
            Self::UNIX_EPOCH.checked_add(duration)
        }
        .ok_or(Error::OutOfRange)
    }
}
