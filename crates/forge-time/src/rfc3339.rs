use crate::{Date, DateTime, Error, Time, Timestamp, UtcOffset};
use std::fmt;
use std::str::FromStr;

#[inline]
fn pair(hi: u8, lo: u8) -> Result<u8, Error> {
    let hi = hi.wrapping_sub(b'0');
    let lo = lo.wrapping_sub(b'0');
    if hi > 9 || lo > 9 {
        return Err(Error::InvalidFormat);
    }
    Ok(hi * 10 + lo)
}

/// Parse a four-digit date, time and required UTC offset. Accepts T, t or a
/// space, an optional 1..=9 digit decimal fraction, and Z, z or +/-HH:MM.
/// Leap seconds and trailing data are rejected. Both signed zero offsets
/// normalize to UTC.
pub fn parse_rfc3339(input: &str) -> Result<DateTime, Error> {
    let b = input.as_bytes();
    if !(20..=35).contains(&b.len())
        || b[4] != b'-'
        || b[7] != b'-'
        || !matches!(b[10], b'T' | b't' | b' ')
        || b[13] != b':'
        || b[16] != b':'
    {
        return Err(Error::InvalidFormat);
    }
    let year = i32::from(pair(b[0], b[1])?) * 100 + i32::from(pair(b[2], b[3])?);
    let date = Date::new(year, pair(b[5], b[6])?, pair(b[8], b[9])?)?;
    let (end, offset) = match &b[19..] {
        [.., b'Z' | b'z'] => (b.len() - 1, UtcOffset::UTC),
        [.., sign @ (b'+' | b'-'), h, hh, b':', m, mm] => {
            let hours = pair(*h, *hh)?;
            let minutes = pair(*m, *mm)?;
            if hours > 23 || minutes > 59 {
                return Err(Error::InvalidOffset);
            }
            let total = i32::from(hours) * 60 + i32::from(minutes);
            let minutes = if *sign == b'-' { -total } else { total };
            (b.len() - 6, UtcOffset::from_minutes(minutes)?)
        }
        _ => return Err(Error::InvalidOffset),
    };

    let mut nanos = 0;
    if end != 19 {
        if b[19] != b'.' || !(21..=29).contains(&end) {
            return Err(Error::InvalidFormat);
        }
        for &digit in &b[20..end] {
            if !digit.is_ascii_digit() {
                return Err(Error::InvalidFormat);
            }
            nanos = nanos * 10 + u32::from(digit - b'0');
        }
        const SCALE: [u32; 9] = [
            1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000,
        ];
        nanos *= SCALE[29 - end];
    }
    let time = Time::new(
        pair(b[11], b[12])?,
        pair(b[14], b[15])?,
        pair(b[17], b[18])?,
        nanos,
    )?;
    Ok(DateTime::new(date, time, offset))
}

impl FromStr for DateTime {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self, Error> {
        parse_rfc3339(s)
    }
}

impl FromStr for Timestamp {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self, Error> {
        Self::parse_rfc3339(s)
    }
}

/// An owned, stack-allocated RFC 3339 string. Dereferences to `str`.
#[derive(Clone, Copy, Eq, PartialEq)]
pub struct Rfc3339 {
    bytes: [u8; 35],
    len: u8,
}

impl Rfc3339 {
    pub fn as_str(&self) -> &str {
        std::str::from_utf8(&self.bytes[..self.len as usize]).expect("ASCII date")
    }
}

impl std::ops::Deref for Rfc3339 {
    type Target = str;
    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl AsRef<str> for Rfc3339 {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl PartialEq<&str> for Rfc3339 {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl fmt::Display for Rfc3339 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl fmt::Debug for Rfc3339 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_str(), f)
    }
}

#[inline]
fn digits(n: u8) -> [u8; 2] {
    [b'0' + n / 10, b'0' + n % 10]
}

fn encode(dt: DateTime, out: &mut [u8; 35]) -> Result<usize, Error> {
    let year = dt.date.year();
    if !(0..=9999).contains(&year) {
        return Err(Error::OutOfRange);
    }
    if dt.offset.as_seconds() % 60 != 0 {
        return Err(Error::InvalidOffset);
    }
    out[..2].copy_from_slice(&digits((year / 100) as u8));
    out[2..4].copy_from_slice(&digits((year % 100) as u8));
    out[4] = b'-';
    out[5..7].copy_from_slice(&digits(dt.date.month()));
    out[7] = b'-';
    out[8..10].copy_from_slice(&digits(dt.date.day()));
    out[10] = b'T';
    out[11..13].copy_from_slice(&digits(dt.time.hour()));
    out[13] = b':';
    out[14..16].copy_from_slice(&digits(dt.time.minute()));
    out[16] = b':';
    out[17..19].copy_from_slice(&digits(dt.time.second()));

    let mut pos = 19;
    let mut fraction = dt.time.nanosecond();
    if fraction != 0 {
        out[pos] = b'.';
        pos = 29;
        for digit in out[20..29].iter_mut().rev() {
            *digit = b'0' + (fraction % 10) as u8;
            fraction /= 10;
        }
        while out[pos - 1] == b'0' {
            pos -= 1;
        }
    }

    if dt.offset == UtcOffset::UTC {
        out[pos] = b'Z';
        Ok(pos + 1)
    } else {
        let minutes = dt.offset.as_minutes();
        let abs = minutes.unsigned_abs();
        out[pos] = if minutes < 0 { b'-' } else { b'+' };
        out[pos + 1..pos + 3].copy_from_slice(&digits((abs / 60) as u8));
        out[pos + 3] = b':';
        out[pos + 4..pos + 6].copy_from_slice(&digits((abs % 60) as u8));
        Ok(pos + 6)
    }
}

impl DateTime {
    /// Parse and retain the original fixed offset.
    pub fn parse_rfc3339(input: &str) -> Result<Self, Error> {
        parse_rfc3339(input)
    }

    /// Rejects years outside 0000..=9999 and sub-minute offsets.
    pub fn try_format_rfc3339(self) -> Result<Rfc3339, Error> {
        let mut bytes = [0; 35];
        let len = encode(self, &mut bytes)? as u8;
        Ok(Rfc3339 { bytes, len })
    }

    /// Format with the stored offset, trimming insignificant fractional zeros.
    ///
    /// # Panics
    /// If this value is outside RFC 3339. See [`Self::try_format_rfc3339`].
    pub fn format_rfc3339(self) -> Rfc3339 {
        self.try_format_rfc3339()
            .expect("date or offset outside RFC 3339")
    }

    /// Write directly into the caller's buffer, validating the date and offset.
    pub fn try_write_rfc3339(self, out: &mut [u8; 35]) -> Result<&str, Error> {
        let len = encode(self, out)?;
        Ok(std::str::from_utf8(&out[..len]).expect("ASCII date"))
    }

    /// Write an RFC 3339 date without allocation, retaining the fixed offset.
    ///
    /// # Panics
    /// If this value is outside RFC 3339. See [`Self::try_write_rfc3339`].
    pub fn write_rfc3339(self, out: &mut [u8; 35]) -> &str {
        self.try_write_rfc3339(out)
            .expect("date or offset outside RFC 3339")
    }
}

impl Timestamp {
    /// Parse and normalize to UTC.
    pub fn parse_rfc3339(input: &str) -> Result<Self, Error> {
        Ok(parse_rfc3339(input)?.to_timestamp())
    }

    /// Returns an error if the UTC year is outside 0000..=9999.
    pub fn try_format_rfc3339(self) -> Result<Rfc3339, Error> {
        DateTime::checked_from_timestamp(self, UtcOffset::UTC)?.try_format_rfc3339()
    }

    /// Format in UTC, using the Z suffix.
    ///
    /// # Panics
    /// If the UTC year is outside 0000..=9999. See [`Self::try_format_rfc3339`].
    pub fn format_rfc3339(self) -> Rfc3339 {
        self.try_format_rfc3339()
            .expect("UTC year outside RFC 3339")
    }

    /// Write UTC, returning an error for years outside 0000..=9999.
    pub fn try_write_rfc3339(self, out: &mut [u8; 35]) -> Result<&str, Error> {
        DateTime::checked_from_timestamp(self, UtcOffset::UTC)?.try_write_rfc3339(out)
    }

    /// Write UTC into a caller-provided buffer.
    ///
    /// # Panics
    /// If the UTC year is outside 0000..=9999. See [`Self::try_write_rfc3339`].
    pub fn write_rfc3339(self, out: &mut [u8; 35]) -> &str {
        self.try_write_rfc3339(out)
            .expect("UTC year outside RFC 3339")
    }
}
