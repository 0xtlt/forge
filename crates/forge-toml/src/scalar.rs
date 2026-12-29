use crate::Data;
use std::borrow::Cow;

pub fn parse(token: &str) -> Option<Data<'_>> {
    match token {
        "true" => return Some(Data::Bool(true)),
        "false" => return Some(Data::Bool(false)),
        "inf" | "+inf" | "-inf" | "nan" | "+nan" | "-nan" => {
            return Some(Data::Number(token.into()))
        }
        _ => {}
    }
    let bytes = token.as_bytes();
    if date_prefix(bytes) || bytes.get(2) == Some(&b':') {
        return datetime(bytes).then_some(Data::String(token.into()));
    }
    for (prefix, radix) in [("0x", 16), ("0b", 2), ("0o", 8)] {
        if let Some(rest) = token.strip_prefix(prefix) {
            if rest.starts_with(['+', '-']) {
                return None;
            }
            let n = i64::from_str_radix(&clean(rest, radix)?, radix).ok()?;
            return Some(Data::Number(n.to_string().into()));
        }
    }
    let normalized = clean(token, 10)?;
    let raw = normalized.trim_start_matches(['-', '+']);
    let mut parts = raw.split(['e', 'E']);
    let mantissa = parts.next()?;
    let exp = parts.next();
    if parts.next().is_some() {
        return None;
    }
    if let Some(exp) = exp {
        if !decimal(exp.trim_start_matches(['+', '-'])) {
            return None;
        }
    }
    let mut parts = mantissa.split('.');
    let int = parts.next()?;
    let fraction = parts.next();
    if !decimal(int)
        || int.len() > 1 && int.starts_with('0')
        || parts.next().is_some()
        || fraction.is_some_and(|s| !decimal(s))
    {
        return None;
    }
    if exp.is_some() || fraction.is_some() {
        normalized.parse::<f64>().ok()?;
    } else {
        normalized.parse::<i64>().ok()?;
    }
    Some(Data::Number(normalized))
}

fn decimal(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

fn clean(s: &str, radix: u32) -> Option<Cow<'_, str>> {
    if !s.contains('_') {
        return Some(Cow::Borrowed(s));
    }
    let bytes = s.as_bytes();
    for (i, &c) in bytes.iter().enumerate() {
        if c == b'_'
            && (i == 0
                || i + 1 == bytes.len()
                || !(bytes[i - 1] as char).is_digit(radix)
                || !(bytes[i + 1] as char).is_digit(radix))
        {
            return None;
        }
    }
    Some(Cow::Owned(s.replace('_', "")))
}

fn decimal_value(s: &[u8]) -> Option<u32> {
    s.iter().try_fold(0, |n, &c| {
        if c.is_ascii_digit() {
            Some(n * 10 + u32::from(c - b'0'))
        } else {
            None
        }
    })
}

pub(super) fn date_prefix(s: &[u8]) -> bool {
    s.len() >= 7
        && s[4] == b'-'
        && s[..4].iter().all(u8::is_ascii_digit)
        && s[5..7].iter().all(u8::is_ascii_digit)
}

fn date(s: &[u8]) -> bool {
    if s.len() != 10 || s[4] != b'-' || s[7] != b'-' {
        return false;
    }
    let Some(year) = decimal_value(&s[..4]) else {
        return false;
    };
    let Some(month) = decimal_value(&s[5..7]) else {
        return false;
    };
    let days = match month {
        4 | 6 | 9 | 11 => 30,
        2 if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) => 29,
        2 => 28,
        1..=12 => 31,
        _ => return false,
    };
    decimal_value(&s[8..]).is_some_and(|d| d > 0 && d <= days)
}

fn hours_minutes(s: &[u8]) -> bool {
    s.len() == 5
        && s[2] == b':'
        && decimal_value(&s[..2]).is_some_and(|n| n < 24)
        && decimal_value(&s[3..]).is_some_and(|n| n < 60)
}

fn datetime(mut s: &[u8]) -> bool {
    let full = s.get(4) == Some(&b'-');
    if full {
        if s.len() < 10 || !date(&s[..10]) {
            return false;
        }
        if s.len() == 10 {
            return true;
        }
        if !matches!(s[10], b'T' | b't' | b' ') {
            return false;
        }
        s = &s[11..];
    }
    if s.len() < 8
        || !hours_minutes(&s[..5])
        || s[5] != b':'
        || decimal_value(&s[6..8]).is_none_or(|n| n >= 60)
    {
        return false;
    }
    s = &s[8..];
    if s.first() == Some(&b'.') {
        s = &s[1..];
        let n = s.iter().take_while(|c| c.is_ascii_digit()).count();
        if n == 0 {
            return false;
        }
        s = &s[n..];
    }
    s.is_empty()
        || full
            && match s {
                [b'Z' | b'z'] => true,
                [b'+' | b'-', rest @ ..] => hours_minutes(rest),
                _ => false,
            }
}
