use forge_time::{
    days_in_month, is_leap_year, Date, DateTime, Duration, Error, Instant, SignedDuration, Time,
    Timestamp, UtcOffset, Weekday,
};
use std::time::SystemTime;

#[test]
fn every_day_from_1600_through_2400() {
    // Advance independently, starting on Saturday, 1600-01-01.
    let mut unix_day: i64 = -135_140;
    for year in 1600..=2400 {
        let leap = year % 400 == 0 || (year % 4 == 0 && year % 100 != 0);
        assert_eq!(is_leap_year(year), leap);
        let mut ordinal = 0;
        for month in 1..=12 {
            let count =
                [31, 28 + leap as u8, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][month as usize - 1];
            assert_eq!(days_in_month(year, month), count);
            assert!(Date::new(year, month, 0).is_err());
            assert!(Date::new(year, month, count + 1).is_err());
            for day in 1..=count {
                let date = Date::new(year, month, day).unwrap();
                ordinal += 1;
                assert_eq!(date.ordinal(), ordinal);
                assert_eq!(date.to_unix_days(), unix_day);
                assert_eq!(Date::from_unix_days(unix_day), Ok(date));
                assert_eq!(
                    date.weekday().number_from_monday(),
                    ((unix_day + 3).rem_euclid(7) + 1) as u8
                );
                let local = DateTime::new(
                    date,
                    Time::new(23, 59, 59, 123_456_789).unwrap(),
                    UtcOffset::UTC,
                );
                let ts = local.to_timestamp();
                assert_eq!(ts.as_unix_secs(), unix_day * 86400 + 86399);
                assert_eq!(DateTime::from_timestamp(ts), local);
                let text = local.format_rfc3339();
                assert_eq!(text.parse::<DateTime>(), Ok(local));
                assert_eq!(Timestamp::parse_rfc3339(&text), Ok(ts));
                unix_day += 1;
            }
        }
        assert_eq!(ordinal, 365 + leap as u16);
    }
    assert_eq!(unix_day, 157420);
}

#[test]
fn negative_eras_and_limits() {
    assert_eq!(
        Date::from_unix_days(0).unwrap().weekday(),
        Weekday::Thursday
    );
    assert_eq!(Date::new(1, 1, 1).unwrap().weekday(), Weekday::Monday);
    assert_eq!(Date::new(0, 3, 1).unwrap().to_unix_days(), -719468);
    assert!(Date::new(0, 2, 29).is_ok());
    assert!(Date::new(-100, 2, 29).is_err());
    assert!(Date::new(-400, 2, 29).is_ok());
    for days in -1_000_000..-700_000 {
        let date = Date::from_unix_days(days).unwrap();
        assert_eq!(date.to_unix_days(), days);
        let later = Date::new(date.year() + 400, date.month(), date.day()).unwrap();
        assert_eq!(later.to_unix_days(), days + 146097);
        assert_eq!(later.weekday(), date.weekday());
    }
    for date in [Date::MIN, Date::MAX] {
        assert_eq!(Date::from_unix_days(date.to_unix_days()), Ok(date));
        let dt = DateTime::new(date, Time::MIDNIGHT, UtcOffset::UTC);
        assert_eq!(DateTime::from_timestamp(dt.to_timestamp()), dt);
        assert_eq!(dt.try_format_rfc3339(), Err(Error::OutOfRange));
    }
    for days in [
        i64::MIN,
        Date::MIN.to_unix_days() - 1,
        Date::MAX.to_unix_days() + 1,
        i64::MAX,
    ] {
        assert_eq!(Date::from_unix_days(days), Err(Error::OutOfRange));
    }
}

#[test]
fn components_validate_before_arithmetic() {
    for month in [0, 13, 255] {
        assert_eq!(Date::new(2024, month, 1), Err(Error::InvalidDate));
    }
    for time in [
        Time::new(24, 0, 0, 0),
        Time::new(0, 60, 0, 0),
        Time::new(0, 0, 60, 0),
        Time::new(0, 0, 0, 1_000_000_000),
        Time::new(255, 255, 255, u32::MAX),
    ] {
        assert_eq!(time, Err(Error::InvalidTime));
    }
    for n in [i32::MIN, -86400, 86400, i32::MAX] {
        assert_eq!(UtcOffset::from_seconds(n), Err(Error::InvalidOffset));
        assert_eq!(UtcOffset::from_minutes(n), Err(Error::InvalidOffset));
    }
    for n in [-1440, 1440] {
        assert_eq!(UtcOffset::from_minutes(n), Err(Error::InvalidOffset));
    }
    for n in [-86399, -61, -60, -1, 0, 1, 60, 61, 86399] {
        let offset = UtcOffset::from_seconds(n).unwrap();
        let dt = DateTime::checked_from_timestamp(Timestamp::UNIX_EPOCH, offset).unwrap();
        assert_eq!(dt.to_timestamp(), Timestamp::UNIX_EPOCH);
        assert_eq!(dt.try_write_rfc3339(&mut [0; 35]).is_ok(), n % 60 == 0);
        assert_eq!(dt.to_offset(UtcOffset::UTC).unwrap().time, Time::MIDNIGHT);
    }
}

#[test]
fn unix_rounding_spans_and_system_time() {
    let epoch = Timestamp::UNIX_EPOCH;
    for ms in [i64::MIN, -1001, -999, -1, 0, 1, 1234567890123, i64::MAX] {
        let ts = Timestamp::from_unix_millis(ms);
        assert_eq!(ts.as_unix_millis(), ms as i128);
        assert_eq!(ts.as_unix_nanos(), ms as i128 * 1_000_000);
        assert_eq!(Timestamp::from_unix_nanos(ts.as_unix_nanos()), ts);
    }
    let before = Timestamp::from_unix_nanos(-1);
    assert_eq!(before.as_unix_secs(), -1);
    assert_eq!(before.as_unix_millis(), -1);
    assert_eq!(before.subsec_nanos(), 999_999_999);
    assert_eq!(before.duration_since(epoch).as_nanos(), -1);
    assert_eq!(before.checked_duration_since(epoch), None);
    assert_eq!(
        epoch.checked_duration_since(before),
        Some(Duration::from_nanos(1))
    );
    assert_eq!(before.checked_add(Duration::from_nanos(1)), Some(epoch));
    assert_eq!(
        epoch.checked_add(SignedDuration::from_nanos(-1)),
        Some(before)
    );
    assert_eq!(
        before.checked_sub(SignedDuration::from_nanos(-1)),
        Some(epoch)
    );
    assert_eq!(epoch.checked_sub(Duration::from_nanos(1)), Some(before));
    let delta = SignedDuration::from_millis(-1500);
    assert_eq!(delta.as_secs(), -1);
    assert_eq!(delta.as_millis(), -1500);
    assert_eq!(delta.unsigned_abs(), Some(Duration::from_millis(1500)));
    assert_eq!(
        delta
            .checked_add(SignedDuration::from_secs(2))
            .unwrap()
            .as_millis(),
        500
    );
    for sec in [-1, 0, 1, 1_000_000_000] {
        let ts = Timestamp::from_unix_secs(sec);
        assert_eq!(
            Timestamp::try_from(SystemTime::try_from(ts).unwrap()),
            Ok(ts)
        );
    }
    let _now = Timestamp::now();
    let _elapsed: Duration = Instant::now().elapsed();
}

#[test]
fn overflow_is_checked_at_both_ends() {
    let min = Timestamp::MIN;
    let max = Timestamp::MAX;
    let tick = Duration::from_nanos(1);
    assert_eq!(max.checked_add(tick), None);
    assert_eq!(min.checked_sub(tick), None);
    assert_eq!(max.checked_duration_since(min), Some(Duration::MAX));
    assert_eq!(min.checked_add(Duration::MAX), Some(max));
    assert_eq!(max.checked_sub(Duration::MAX), Some(min));
    assert_eq!(
        Timestamp::checked_from_unix_nanos(min.as_unix_nanos() - 1),
        None
    );
    assert_eq!(
        Timestamp::checked_from_unix_nanos(max.as_unix_nanos() + 1),
        None
    );
    assert_eq!(min.checked_add(SignedDuration::from_nanos(i128::MIN)), None);
    assert_eq!(max.checked_sub(SignedDuration::from_nanos(i128::MIN)), None);
    for ns in [i128::MIN, i128::MAX] {
        assert_eq!(Timestamp::checked_from_unix_nanos(ns), None);
        assert_eq!(SignedDuration::from_nanos(ns).unsigned_abs(), None);
    }
    for ts in [min, max] {
        assert_eq!(Timestamp::from_unix_nanos(ts.as_unix_nanos()), ts);
        assert_eq!(ts.try_format_rfc3339(), Err(Error::OutOfRange));
        for offset in [-1, 1] {
            assert_eq!(
                DateTime::checked_from_timestamp(ts, UtcOffset::from_seconds(offset).unwrap()),
                Err(Error::OutOfRange)
            );
        }
    }
}
