use crate::Data;
use std::borrow::Cow;

/// YAML 1.2 Core uses exactly three case spellings for each keyword. Dates,
/// legacy booleans such as "yes", and numbers with separators stay strings.
pub fn resolve(text: Cow<'_, str>) -> Data<'_> {
    let s = text.as_ref();
    match s {
        "" | "~" | "null" | "Null" | "NULL" => return Data::Null,
        "true" | "True" | "TRUE" => return Data::Bool(true),
        "false" | "False" | "FALSE" => return Data::Bool(false),
        ".nan" | ".NaN" | ".NAN" => return Data::Number("nan".into()),
        _ => {}
    }
    let body = s.strip_prefix(['+', '-']).unwrap_or(s);
    if matches!(body, ".inf" | ".Inf" | ".INF") {
        return Data::Number(if s.starts_with('-') { "-inf" } else { "inf" }.into());
    }
    for (prefix, radix) in [("0x", 16), ("0o", 8)] {
        if let Some(digits) = s.strip_prefix(prefix) {
            if !digits.is_empty() && digits.chars().all(|c| c.is_digit(radix)) {
                if let Ok(n) = u128::from_str_radix(digits, radix) {
                    return Data::Number(n.to_string().into());
                }
            }
        }
    }
    if body
        .as_bytes()
        .first()
        .is_some_and(|c| c.is_ascii_digit() || *c == b'.')
        && body
            .bytes()
            .all(|c| c.is_ascii_digit() || matches!(c, b'.' | b'e' | b'E' | b'+' | b'-'))
        && (body.bytes().all(|c| c.is_ascii_digit()) || s.parse::<f64>().is_ok())
    {
        return Data::Number(text);
    }
    Data::String(text)
}

pub fn plain_key(s: &str) -> bool {
    s.as_bytes()
        .first()
        .is_some_and(|c| c.is_ascii_alphabetic() || *c == b'_')
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
        && matches!(resolve(Cow::Borrowed(s)), Data::String(_))
}
