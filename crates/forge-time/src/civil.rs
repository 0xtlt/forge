//! Civil time on the proleptic Gregorian calendar, with astronomical year zero.

use crate::{Error, Timestamp};

/// A validated Gregorian date. The epoch is 1970-01-01, a Thursday.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Date {
    year: i32,
    month: u8,
    day: u8,
}

/// Days in ISO order.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Weekday {
    Monday,
    Tuesday,
    Wednesday,
    Thursday,
    Friday,
    Saturday,
    Sunday,
}

impl Weekday {
    /// Monday is 1 and Sunday is 7.
    pub const fn number_from_monday(self) -> u8 {
        self as u8 + 1
    }
}

pub const fn is_leap_year(year: i32) -> bool {
    year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)
}

/// Returns zero for months outside 1..=12.
pub const fn days_in_month(year: i32, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap_year(year) => 29,
        2 => 28,
        _ => 0,
    }
}

impl Date {
    pub const MIN: Self = Self {
        year: i32::MIN,
        month: 1,
        day: 1,
    };
    pub const MAX: Self = Self {
        year: i32::MAX,
        month: 12,
        day: 31,
    };

    /// Both month and day start at 1.
    pub const fn new(year: i32, month: u8, day: u8) -> Result<Self, Error> {
        if day == 0 || day > days_in_month(year, month) {
            return Err(Error::InvalidDate);
        }
        Ok(Self { year, month, day })
    }

    pub const fn year(self) -> i32 {
        self.year
    }
    pub const fn month(self) -> u8 {
        self.month
    }
    pub const fn day(self) -> u8 {
        self.day
    }

    /// One-based day of the year.
    pub const fn ordinal(self) -> u16 {
        const BEFORE: [u16; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
        BEFORE[self.month as usize - 1]
            + self.day as u16
            + (self.month > 2 && is_leap_year(self.year)) as u16
    }

    pub const fn weekday(self) -> Weekday {
        use Weekday::*;
        [
            Thursday, Friday, Saturday, Sunday, Monday, Tuesday, Wednesday,
        ][self.to_unix_days().rem_euclid(7) as usize]
    }

    // Howard Hinnant's civil calendar algorithms. Starting the year in March
    // puts the leap day last. Each 400-year era contains exactly 146097 days.
    /// Signed days since 1970-01-01.
    pub const fn to_unix_days(self) -> i64 {
        let year = self.year as i64 - (self.month <= 2) as i64;
        let era = year.div_euclid(400);
        let y = year - era * 400;
        let m = if self.month > 2 {
            self.month - 3
        } else {
            self.month + 9
        } as i64;
        let d = (153 * m + 2) / 5 + self.day as i64 - 1;
        era * 146097 + y * 365 + y / 4 - y / 100 + d - 719468
    }

    /// Inverse of [`Date::to_unix_days`]. Rejects years outside the i32 range.
    pub const fn from_unix_days(days: i64) -> Result<Self, Error> {
        if days < Self::MIN.to_unix_days() || days > Self::MAX.to_unix_days() {
            return Err(Error::OutOfRange);
        }
        let days = days + 719468;
        let era = days.div_euclid(146097);
        let d = days - era * 146097;
        let y = (d - d / 1460 + d / 36524 - d / 146096) / 365;
        let ordinal = d - (365 * y + y / 4 - y / 100);
        let m = (5 * ordinal + 2) / 153;
        let day = (ordinal - (153 * m + 2) / 5 + 1) as u8;
        let month = if m < 10 { m + 3 } else { m - 9 } as u8;
        let year = (era * 400 + y + (month <= 2) as i64) as i32;
        Ok(Self { year, month, day })
    }
}

/// A wall clock time with nanosecond precision. Seconds run from 0 to 59.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Time {
    hour: u8,
    minute: u8,
    second: u8,
    nanosecond: u32,
}

impl Time {
    pub const MIDNIGHT: Self = Self {
        hour: 0,
        minute: 0,
        second: 0,
        nanosecond: 0,
    };

    pub const fn new(hour: u8, minute: u8, second: u8, nanosecond: u32) -> Result<Self, Error> {
        if hour >= 24 || minute >= 60 || second >= 60 || nanosecond >= 1_000_000_000 {
            return Err(Error::InvalidTime);
        }
        Ok(Self {
            hour,
            minute,
            second,
            nanosecond,
        })
    }

    pub const fn from_hms(hour: u8, minute: u8, second: u8) -> Result<Self, Error> {
        Self::new(hour, minute, second, 0)
    }

    pub const fn hour(self) -> u8 {
        self.hour
    }
    pub const fn minute(self) -> u8 {
        self.minute
    }
    pub const fn second(self) -> u8 {
        self.second
    }
    pub const fn nanosecond(self) -> u32 {
        self.nanosecond
    }

    const fn seconds(self) -> i64 {
        self.hour as i64 * 3600 + self.minute as i64 * 60 + self.second as i64
    }
}

/// A fixed offset east of UTC, strictly less than a day in magnitude.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct UtcOffset(i32);

impl UtcOffset {
    pub const UTC: Self = Self(0);

    pub const fn from_seconds(seconds: i32) -> Result<Self, Error> {
        if seconds <= -86400 || seconds >= 86400 {
            return Err(Error::InvalidOffset);
        }
        Ok(Self(seconds))
    }

    pub const fn from_minutes(minutes: i32) -> Result<Self, Error> {
        if minutes <= -1440 || minutes >= 1440 {
            return Err(Error::InvalidOffset);
        }
        Ok(Self(minutes * 60))
    }

    pub const fn as_seconds(self) -> i32 {
        self.0
    }

    /// Whole minutes, truncating any remainder toward zero.
    pub const fn as_minutes(self) -> i32 {
        self.0 / 60
    }
}

/// A civil date and time with a fixed offset. Equality includes the offset.
/// Compare [`DateTime::to_timestamp`] values to compare instants instead.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct DateTime {
    pub date: Date,
    pub time: Time,
    pub offset: UtcOffset,
}

impl DateTime {
    pub const fn new(date: Date, time: Time, offset: UtcOffset) -> Self {
        Self { date, time, offset }
    }

    /// The i32 year range fits in i64 Unix seconds, even at extreme offsets.
    pub const fn to_timestamp(self) -> Timestamp {
        Timestamp {
            secs: self.date.to_unix_days() * 86400 + self.time.seconds() - self.offset.0 as i64,
            nanos: self.time.nanosecond,
        }
    }

    /// Convert to a UTC date and time.
    ///
    /// # Panics
    /// If the year cannot fit in i32. Use [`Self::checked_from_timestamp`]
    /// to handle arbitrary i64 second counts.
    pub fn from_timestamp(timestamp: Timestamp) -> Self {
        Self::checked_from_timestamp(timestamp, UtcOffset::UTC).expect("year outside i32")
    }

    /// Express the same instant at a chosen fixed offset.
    pub fn checked_from_timestamp(timestamp: Timestamp, offset: UtcOffset) -> Result<Self, Error> {
        let seconds = timestamp
            .secs
            .checked_add(i64::from(offset.0))
            .ok_or(Error::OutOfRange)?;
        let date = Date::from_unix_days(seconds.div_euclid(86400))?;
        let seconds = seconds.rem_euclid(86400);
        let time = Time {
            hour: (seconds / 3600) as u8,
            minute: (seconds / 60 % 60) as u8,
            second: (seconds % 60) as u8,
            nanosecond: timestamp.nanos,
        };
        Ok(Self::new(date, time, offset))
    }

    pub fn to_offset(self, offset: UtcOffset) -> Result<Self, Error> {
        Self::checked_from_timestamp(self.to_timestamp(), offset)
    }
}
