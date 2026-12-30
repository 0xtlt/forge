use forge_time::{parse_rfc3339, DateTime, Error, Timestamp, UtcOffset};

#[test]
fn normalizes_signed_offsets_and_crosses_midnight() {
    for (input, canonical, utc) in [
        (
            "1970-01-01t00:00:00z",
            "1970-01-01T00:00:00Z",
            "1970-01-01T00:00:00Z",
        ),
        (
            "2000-03-01 01:15:00.500+05:30",
            "2000-03-01T01:15:00.5+05:30",
            "2000-02-29T19:45:00.5Z",
        ),
        (
            "1969-12-31T23:59:59.999999999-00:01",
            "1969-12-31T23:59:59.999999999-00:01",
            "1970-01-01T00:00:59.999999999Z",
        ),
        (
            "1999-12-31T23:59:59-23:59",
            "1999-12-31T23:59:59-23:59",
            "2000-01-01T23:58:59Z",
        ),
        (
            "2400-02-29T00:00:00.000000000+00:00",
            "2400-02-29T00:00:00Z",
            "2400-02-29T00:00:00Z",
        ),
        (
            "2023-12-31T23:59:59-00:00",
            "2023-12-31T23:59:59Z",
            "2023-12-31T23:59:59Z",
        ),
        (
            "0000-01-01T00:00:00Z",
            "0000-01-01T00:00:00Z",
            "0000-01-01T00:00:00Z",
        ),
        (
            "9999-12-31T23:59:59.000000001Z",
            "9999-12-31T23:59:59.000000001Z",
            "9999-12-31T23:59:59.000000001Z",
        ),
    ] {
        let local = parse_rfc3339(input).unwrap();
        let mut buf = [255; 35];
        assert_eq!(local.write_rfc3339(&mut buf), canonical);
        assert_eq!(local.format_rfc3339(), canonical);
        assert_eq!(local.format_rfc3339().to_string(), canonical);
        let ts = Timestamp::parse_rfc3339(input).unwrap();
        assert_eq!(ts, local.to_timestamp());
        assert_eq!(ts.write_rfc3339(&mut buf), utc);
        assert_eq!(ts.format_rfc3339(), utc);
        assert_eq!(
            DateTime::from_timestamp(ts).to_offset(local.offset),
            Ok(local)
        );
    }
}

#[test]
fn every_offset_and_fraction_width() {
    let timestamp = Timestamp::from_unix_nanos(-123_456_789);
    for minutes in -1439..=1439 {
        let offset = UtcOffset::from_minutes(minutes).unwrap();
        let dt = DateTime::checked_from_timestamp(timestamp, offset).unwrap();
        let text = dt.format_rfc3339();
        assert_eq!(text.len(), if minutes == 0 { 30 } else { 35 });
        assert_eq!(DateTime::parse_rfc3339(&text), Ok(dt));
        assert_eq!(text.parse(), Ok(timestamp));
    }
    for width in 1..=9 {
        let digits = &"123456789"[..width];
        let input = format!("1970-01-01T00:00:00.{digits}Z");
        let ts = Timestamp::parse_rfc3339(&input).unwrap();
        assert_eq!(
            ts.as_unix_nanos(),
            digits.parse::<i128>().unwrap() * 10i128.pow(9 - width as u32)
        );
        assert_eq!(ts.format_rfc3339(), input.as_str());
    }
}

#[test]
fn utc_may_leave_the_four_digit_range() {
    for input in ["0000-01-01T00:00:00+00:01", "9999-12-31T23:59:59-00:01"] {
        let dt = parse_rfc3339(input).unwrap();
        assert_eq!(dt.format_rfc3339(), input);
        assert_eq!(
            dt.to_timestamp().try_write_rfc3339(&mut [0; 35]),
            Err(Error::OutOfRange)
        );
    }
}

#[test]
fn malformed_input_never_gets_normalized() {
    for input in [
        "",
        "2024-01-01",
        "2024-01-01T00:00:00",
        "2024-01-01T00:00Z",
        "2024-01-01T00:00:00.Z",
        "2024-01-01T00:00:00.1234567890Z",
        "2024-01-01T00:00:00.1.1Z",
        "2024-01-01T00:00:00,123Z",
        "2024-01-01T00:00:00.+01:00",
        "2024-01-01T00:00:00.0x+01:00",
        "2024-01-01T00:00:00Z ",
        " 2024-01-01T00:00:00Z",
        "2024-01-01T00:00:00Z\n",
        "2024-01-01T00:00:00Z+00:00",
        "2024-01-01T00:00:00+24:00",
        "2024-01-01T00:00:00+01:60",
        "2024-01-01T00:00:00-1:00",
        "2024-01-01T00:00:00+0100",
        "2024-01-01T00:00:00+01:00:00",
        "2024-01-01T00:00:00+00:00Z",
        "2024-01-01T00:00:00+aa:00",
        "1900-02-29T00:00:00Z",
        "2100-02-29T00:00:00Z",
        "2001-02-29T00:00:00Z",
        "2024-00-01T00:00:00Z",
        "2024-13-01T00:00:00Z",
        "2024-02-30T00:00:00Z",
        "2024-01-00T00:00:00Z",
        "2024-01-01T24:00:00Z",
        "2024-01-01T23:60:00Z",
        "2016-12-31T23:59:60Z",
        "2024-01-01X00:00:00Z",
        "2024-01-01T00:00:00\0Z",
        "2024-01-01T00:00:00.\u{ff11}Z",
        "00000-01-01T00:00:00Z",
        "-001-01-01T00:00:00Z",
    ] {
        assert!(parse_rfc3339(input).is_err(), "{input:?}");
        assert!(Timestamp::parse_rfc3339(input).is_err(), "{input:?}");
    }
    let full = "2000-01-01T00:00:00.123456789+23:59";
    for i in 0..full.len() {
        assert!(parse_rfc3339(&full[..i]).is_err());
        for replacement in ["!", "\u{00e9}", "\u{1f680}"] {
            let mut mutated = full.to_owned();
            mutated.replace_range(i..=i, replacement);
            assert!(parse_rfc3339(&mutated).is_err(), "{mutated}");
        }
    }
}
