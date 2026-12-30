#![cfg(feature = "derive")]
use forge_json::{
    from_slice, from_str, to_string, validate, CompactStr, Decode, Decoder, ForgeJson,
};

#[derive(ForgeJson, Debug, PartialEq)]
struct Row<T> {
    id: T,
    r#type: T,
    created_at: T,
}

const EXAMPLE: &str = r#"{"id":"7","type":"Push","created_at":"now"}"#;

#[test]
fn permutations_and_unknown_members() {
    for s in [
        EXAMPLE,
        r#"{"type":"Push","id":"7","created_at":"now"}"#,
        r#"{"id":"7","created_at":"now","type":"Push"}"#,
        r#"{"id":"7","type":"Push","created_at":"now","other":"x"}"#,
        r#"{"id":"7","other":"x","type":"Push","meta":{},"created_at":"now"}"#,
        r#"{"id":"7","type":"Push","other":{"a":"b","c":"d", "e":1},"created_at":"now"}"#,
        r#"{"id":"7","type":"Push","meta":{"\u0000":"界\n","rows":[true,null,-0.5]},"created_at":"now"}"#,
        r#"{"id":"7","type":"Push","created_at":"now","ignored":{"x":"a", "y" : "b" }}"#,
        r#"{"ignored":"x","id":"7","type":"Push","created_at":"now"}"#,
        r#"{"id":"7","ty\u0070e":"Push","created_at":"now"}"#,
        r#" { "id" : "7" , "type" : "Push" , "created_at" : "now" } "#,
    ] {
        let compact: Row<CompactStr> = from_str(s).unwrap();
        let owned: Row<String> = from_slice(s.as_bytes()).unwrap();
        let borrowed: Row<&str> = from_str(s).unwrap();
        for out in [to_string(&compact), to_string(&owned), to_string(&borrowed)] {
            assert_eq!(out.unwrap(), EXAMPLE);
        }
        assert!(s.as_bytes().as_ptr_range().contains(&borrowed.id.as_ptr()));
    }
    let s = r#"{"id":"\u0037","type":"\uD83C\uDF0D","created_at":"é"}"#;
    let r: Row<CompactStr> = from_str(s).unwrap();
    assert_eq!(
        (r.id.as_str(), r.r#type.as_str(), r.created_at.as_str()),
        ("7", "🌍", "é")
    );
    assert!(from_str::<Row<&str>>(s).is_err());
}

#[test]
fn errors_cannot_hide_behind_the_shortcut() {
    for text in [
        r#"{"id":"7","id":"8","type":"Push","created_at":"now"}"#,
        r#"{"id":"7","type":"Push","type":"X","created_at":"now"}"#,
        r#"{"id":"7","type":"Push","created_at":"now","id":"8"}"#,
        r#"{"id":"7","type":"Push","created_at":"now","i\u0064":"8"}"#,
        r#"{"id":"7","type":"Push","created_at":"now","created_at":"later"}"#,
        r#"{"id":"7","type":"Push","meta":01,"created_at":"now"}"#,
        r#"{"id":"7","type":"Push","meta":{"a":"b",},"created_at":"now"}"#,
        r#"{"id":"7","type":"Push","meta":{"a":"b","x":"z\k"},"created_at":"now"}"#,
        r#"{"id":"7","type":"Push","meta":{"a":"b","x":"z\uDFFF"},"created_at":"now"}"#,
        r#"{"id":"7","type":"Push","created_at":"now",}"#,
        r#"{"id":"7","type":"Push"}"#,
        r#"{"id":"7","type":"Push","created_at":null}"#,
    ] {
        assert!(from_str::<Row<CompactStr>>(text).is_err(), "{text}");
    }
    for n in [126, 127, 128] {
        let s = format!(
            r#"{{"id":"7","type":"A","z":{}0{},"created_at":"now"}}"#,
            "[".repeat(n),
            "]".repeat(n)
        );
        assert_eq!(from_str::<Row<CompactStr>>(&s).is_ok(), n <= 127);
        assert_eq!(
            from_str::<Vec<Row<CompactStr>>>(&format!("[{s}]")).is_ok(),
            n <= 126
        );
    }
}

#[test]
fn ownership_across_array_growth() {
    for len in [0, 1, 10, 15, 16, 17, 21, 22, 23, 24, 25, 1000, 4096, 4097] {
        let value = "x".repeat(len);
        let text = format!(r#"{{"id":"7","type":"{value}","created_at":"now"}}"#);
        let array = format!("[{},{}]", vec![text.as_str(); 33].join(","), text);
        let rows: Vec<Row<CompactStr>> = from_str(&array).unwrap();
        assert_eq!(to_string(&rows).unwrap(), array);
        drop(array);
        assert_eq!(rows.len(), 34);
        assert_eq!(rows[33].r#type, value);
        assert_eq!(rows[0].r#type.is_inline(), len <= 23);
        if (24..=4096).contains(&len) {
            assert_eq!(rows[0].r#type.as_ptr(), rows[33].r#type.as_ptr());
        }
    }
}

fn compare(input: &[u8]) {
    let fast = from_slice::<Row<CompactStr>>(input);
    let Ok(s) = std::str::from_utf8(input) else {
        assert!(fast.is_err());
        assert!(validate(input).is_err());
        return;
    };
    let mut d = Decoder::new(s);
    let regular = Row::<CompactStr>::decode(&mut d).and_then(|row| d.finish().map(|()| row));
    assert_eq!(fast, regular, "{s:?}");
    if fast.is_ok() {
        assert!(validate(input).is_ok());
    }
}

#[test]
fn exact_offsets_on_bad_utf8_in_keys_and_values() {
    let s = br#"{"id":"7","type":"push","ignored":{"a":"a","b":"ok\nq\u0020z"},"created_at":"now","more":"x"}"#;
    for i in 0..s.len() {
        let mut b = *s;
        b[i] = 0xff;
        compare(&b);
        if s[i].is_ascii_lowercase() && !matches!(s[i - 1], b'\\') {
            assert_eq!(from_slice::<Row<CompactStr>>(&b).unwrap_err().offset, i);
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn ordered_matches_general_on_truncations_and_single_byte_edits() {
    let mut bytes = br#"{"id":"a","type":"b","other":{"a":"1","b":"2","c":[null,true,false,12000003]},"created_at":"z","key":"value"}"#.to_vec();
    for i in 0..bytes.len() {
        compare(&bytes[..i]);
        let old = bytes[i];
        for b in 0..=255 {
            bytes[i] = b;
            compare(&bytes);
        }
        bytes[i] = old;
    }
}

#[test]
fn eight_digit_skip_respects_number_grammar() {
    for i in 0..8 {
        for b in 0..=255 {
            let mut input = *b"1234567890";
            input[i] = b;
            // A replacement may form a valid fraction, exponent, sign or
            // leading whitespace. Even very large exponents are legal.
            let expected = match b {
                b'e' | b'E' | b'.' => i != 0,
                b'0' => i != 0,
                b'1'..=b'9' => true,
                b'-' | b' ' | b'\t' | b'\r' | b'\n' => i == 0,
                _ => false,
            };
            assert_eq!(validate(&input).is_ok(), expected, "lane {i}, byte {b}");
        }
    }
}

#[test]
fn literal_prefixes_cover_different_lengths_and_common_starts() {
    #[derive(ForgeJson, Debug)]
    struct Record<'a> {
        a: &'a str,
        ab: String,
        abc: CompactStr,
        abcd0: &'a str,
        abcd1: CompactStr,
        r#type: String,
        abcdef: &'a str,
        abcdefg: CompactStr,
        abcdefgh: &'a str,
        abcdefghi: String,
        abcdefghij: CompactStr,
        abcdefghijk: &'a str,
    }
    let input = concat!(
        r#"{"a":"1","ab":"2","abc":"3","abcd0":"4","abcd1":"5","type":"6","#,
        r#""abcdef":"7","abcdefg":"8","abcdefgh":"9","abcdefghi":"10","#,
        r#""abcdefghij":"11","abcdefghijk":"12"}"#,
    );
    let extra = input.replace(r#""abc":"3""#, r#""abcd2":"x","abc":"3""#);
    for text in [input, extra.as_str()] {
        let row: Record = from_str(text).unwrap();
        assert_eq!(to_string(&row).unwrap(), input);
    }
    let duplicate = input.replace(r#""abcd1":"5""#, r#""abcd0":"4","abcd1":"5""#);
    let error = from_str::<Record>(&duplicate).unwrap_err();
    assert_eq!(error.message, "duplicate field abcd0");
}
