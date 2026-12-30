use forge_json::{
    from_slice, from_str, from_stream, to_string, to_vec, validate, CompactStr, Decoder, Encoder,
};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};

#[test]
fn syntax() {
    for s in [
        "null",
        "true",
        "false",
        "0",
        "-0",
        "0.5",
        "-2.3e+8",
        "1e-0001",
        "1E99",
        "1e4000",
        "[]",
        "{}",
        "[0,1,2.0,null,[],{}]",
        " \t\r\n{\"a\":1,\"a\":true} \r\n",
        r#""日本語 🦀""#,
        r#""\u0000\uFFFE\uffff""#,
        r#"{"[]":["{}"]}"#,
    ] {
        assert!(validate(s.as_bytes()).is_ok(), "{s:?}");
    }
    for s in [
        "",
        " ",
        "undefined",
        "nul",
        "nil",
        "Null",
        "TRUE",
        "falSe",
        "truefalse",
        "true null",
        "\u{feff}null",
        "\u{00a0}0",
        "0\u{000b}",
        "\u{000c}1",
        "01",
        "-01",
        "0x0",
        "-",
        "+",
        "+1",
        ".",
        ".1",
        "-.1",
        "1.",
        "1.e2",
        "1E",
        "1e+",
        "1e-",
        "1e2.3",
        "1e--3",
        "1_0",
        "NaN",
        "inf",
        "Infinity",
        "--1",
        "[",
        "]",
        "{",
        "}",
        "[}",
        "{]",
        "[,]",
        "[1,]",
        "[,1]",
        "[1 2]",
        "[1,,2]",
        "[1",
        "{,}",
        "{x:1}",
        "{'x':1}",
        "{\"x\"}",
        r#"{"a":1,}"#,
        r#"{"a":}"#,
        r#"{"a":0 "b":1}"#,
        r#"{"a":true"#,
        "//x\n1",
        "/*x*/1",
        "true\0",
        "\0",
        "\"",
        "\"abc",
        "\"\\",
        "\"\t\"",
        "\"\n\"",
        "\"\x1f\"",
        r#""\x01""#,
        r#""\a""#,
        r#""\v""#,
        r#""\u""#,
        r#""\u123""#,
        r#""\u0x00""#,
        r#""\uD800""#,
        r#""\uDBFFx""#,
        r#""\udfff""#,
        r#""\uD800\u0041""#,
        r#""\uDBFF\uD800""#,
        r#""\uDC00\uD800""#,
        r#"{"\ud800":1}"#,
    ] {
        assert!(validate(s.as_bytes()).is_err(), "accepted {s:?}");
    }
}

#[test]
fn utf8_and_locations() {
    for bytes in [
        &b"\"\x80\""[..],
        b"\"\xc0\x80\"",
        b"\"\xed\xa0\x80\"",
        b"\"\xe0\x80\x80\"",
        b"\"\xf4\x90\x80\x80\"",
        b"\"\xf0\x90",
        b"\"\xf8\x88\x80\x80\x80\"",
        b"{\"ignored\":\"\xff\"}",
        b"false\xff",
    ] {
        assert!(validate(bytes).is_err());
    }
    let err = from_slice::<String>(b"\r\n \"a\xff\"").unwrap_err();
    assert_eq!((err.offset, err.line, err.column), (5, 2, 4));
    let err = from_str::<Vec<String>>("[\"é\",\n  \"\\q\"]").unwrap_err();
    assert_eq!((err.offset, err.line, err.column), (11, 2, 5));
    assert!(err.to_string().contains("invalid escape"));
    let err = from_str::<bool>("true ")
        .and_then(|_| from_str::<bool>("true \n!"))
        .unwrap_err();
    assert_eq!((err.offset, err.line, err.column), (6, 2, 1));
}

#[test]
fn string_escapes() {
    let source = r#""\"\\\/\b\f\n\r\t\u0000\u00e9\u20AC\uD83D\uDE80\ud800\udc00\udbff\udfff""#;
    let expected = "\"\\/\x08\x0c\n\r\t\0é€🚀\u{10000}\u{10ffff}";
    assert_eq!(from_str::<String>(source).unwrap(), expected);
    assert_eq!(from_str::<CompactStr>(source).unwrap(), expected);
    assert_eq!(from_str::<Cow<str>>(source).unwrap(), expected);
    assert!(matches!(from_str::<Cow<str>>(source), Ok(Cow::Owned(_))));
    assert!(from_str::<&str>(source).is_err());
    let plain = "\"é🌊\"";
    let view: &str = from_str(plain).unwrap();
    assert_eq!(view.as_ptr(), plain[1..].as_ptr());
    assert!(matches!(
        from_str::<Cow<str>>(plain),
        Ok(Cow::Borrowed("é🌊"))
    ));
    for b in 0..32u8 {
        let s = char::from(b).to_string();
        assert!(from_str::<String>(&format!("\"{s}\"")).is_err());
        assert_eq!(from_str::<String>(&to_string(&s).unwrap()).unwrap(), s);
    }
    for n in 0..=72 {
        let s = format!("{}\\\"\n🚀", "x".repeat(n));
        let v = to_vec(&s).unwrap();
        assert_eq!(from_slice::<String>(&v).unwrap(), s);
        assert!(v.iter().all(|&b| b >= 32));
    }
}

#[test]
fn numeric_limits() {
    macro_rules! limits {
        ($($t:ty),*) => {$(
            for x in [<$t>::MIN, <$t>::MAX, 0] {
                let s = to_string(&x).unwrap();
                assert_eq!(from_str::<$t>(&s).unwrap(), x);
            }
            assert!(from_str::<$t>(&format!("{}0", <$t>::MAX)).is_err());
            assert!(from_str::<$t>("0.5").is_err());
            assert!(from_str::<$t>("1e2").is_err());
        )*};
    }
    limits!(u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize);
    assert!(from_str::<i128>("-170141183460469231731687303715884105729").is_err());
    assert!(from_str::<u64>("-1").is_err());
    assert_eq!(from_str::<i8>("-0").unwrap(), 0);
    for f in [
        f64::MIN,
        f64::MAX,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
        -0.0,
        0.00023,
        1.0 / 3.0,
    ] {
        let text = to_string(&f).unwrap();
        assert!(validate(text.as_bytes()).is_ok());
        assert_eq!(from_str::<f64>(&text).unwrap().to_bits(), f.to_bits());
    }
    for f in [f32::MIN, f32::MAX, f32::from_bits(1), -0.0] {
        assert_eq!(
            from_str::<f32>(&to_string(&f).unwrap()).unwrap().to_bits(),
            f.to_bits()
        );
    }
    for n in [
        "1e309", "-1e9999", "NaN", "inf", "-", "01", "0.", "1e", "1e-",
    ] {
        assert!(from_str::<f64>(n).is_err());
    }
    assert!(from_str::<f32>("3.5e38").is_err());
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(to_string(&x).is_err());
    }
}

#[test]
fn collections() {
    type Record<'a> = (u16, bool, Option<Box<Vec<Cow<'a, str>>>>);
    let s = r#"[7,true,["one","two"]]"#;
    let x = from_str::<Record>(s).unwrap();
    assert_eq!(to_string(&x).unwrap(), s);
    assert_eq!(
        from_str::<Record>("[0,false,null]").unwrap(),
        (0, false, None)
    );
    assert!(from_str::<Record>("[1,true]").is_err());
    assert!(from_str::<Record>("[1,true,null,1]").is_err());
    assert!(from_str::<Record>("[1,true,null,]").is_err());
    assert_eq!(from_str::<(bool,)>("[true]").unwrap(), (true,));
    type Twelve = (u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8);
    let twelve = "[1,2,3,4,5,6,7,8,9,10,11,12]";
    assert_eq!(
        to_string(&from_str::<Twelve>(twelve).unwrap()).unwrap(),
        twelve
    );
    let keys = r#"{"false":1,"true":2}"#;
    let flags: BTreeMap<bool, u8> = from_str(keys).unwrap();
    assert_eq!(to_string(&flags).unwrap(), keys);
    assert!(from_str::<HashMap<bool, u8>>(r#"{"TRUE":1}"#).is_err());
    let map: BTreeMap<CompactStr, Vec<u8>> = from_str(r#"{"a":[1,2],"b":[]}"#).unwrap();
    assert_eq!(to_string(&map).unwrap(), r#"{"a":[1,2],"b":[]}"#);
    let map: HashMap<&str, String> = from_str(r#"{"a":"hello"}"#).unwrap();
    assert_eq!(map["a"], "hello");
    assert_eq!(to_string(&map).unwrap(), r#"{"a":"hello"}"#);
    let map: BTreeMap<i128, bool> = from_str(r#"{"-1":true}"#).unwrap();
    assert_eq!(to_string(&map).unwrap(), r#"{"-1":true}"#);
    assert!(from_str::<HashMap<String, u8>>(r#"{"x":0,"\u0078":1}"#).is_err());
    assert!(from_str::<HashMap<&str, u8>>(r#"{"\u0078":0}"#).is_err());
}

#[test]
fn stream_and_reuse() {
    let text = " \n1 2\t3\r\n";
    assert_eq!(from_stream::<u32>(text).unwrap(), [1, 2, 3]);
    assert!(from_stream::<u32>("1-2").is_err());
    assert!(from_stream::<String>("\"a\"\"b\"").is_err());
    assert!(from_stream::<bool>("truef").is_err());
    let text = format!("\"{0}\" \"abc\" \"{0}\"", "long".repeat(12));
    let strings = from_stream::<CompactStr>(&text).unwrap();
    drop(text);
    assert_eq!(strings[0].as_ptr(), strings[2].as_ptr());
    let mut enc = Encoder::with_capacity(64);
    enc.string("text");
    assert_eq!(enc.as_str(), "\"text\"");
    enc.clear();
    enc.string("\n");
    assert_eq!(enc.into_string(), r#""\n""#);
    let mut d = Decoder::new(" [1,\"x\"] 3 ");
    assert_eq!(d.raw().unwrap(), r#"[1,"x"]"#);
    assert_eq!(d.raw().unwrap(), "3");
    d.finish().unwrap();
}

#[test]
fn bounded_nesting() {
    for n in [1, 2, 127, 128, 129, 10_000] {
        let text = format!("{}true{}", "[".repeat(n), "]".repeat(n));
        assert_eq!(validate(text.as_bytes()).is_ok(), n <= 128);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn external_json_test_suite() {
    let Some(dir) = std::env::var_os("JSON_TEST_SUITE") else {
        return;
    };
    let mut counts = [0; 4];
    for file in std::fs::read_dir(dir).unwrap() {
        let path = file.unwrap().path();
        let data = std::fs::read(&path).unwrap();
        let ok = validate(&data).is_ok();
        match path.file_name().unwrap().as_encoded_bytes()[0] {
            b'y' => {
                assert!(ok, "rejected {path:?}");
                counts[0] += 1;
            }
            b'n' => {
                assert!(!ok, "accepted {path:?}");
                counts[1] += 1;
            }
            b'i' => counts[2 + usize::from(ok)] += 1,
            _ => {}
        }
    }
    assert!(counts[0] > 80 && counts[1] > 170);
    eprintln!("JSONTestSuite [valid, invalid, optional rejected, optional accepted] = {counts:?}");
}

#[test]
fn raw_member() {
    use forge_json::get_raw;
    let input = br#"{"i\u0064": [0, "x"] , "n":null}"#;
    assert_eq!(get_raw(input, "id").unwrap(), Some(r#"[0, "x"]"#));
    assert_eq!(get_raw(input, "missing").unwrap(), None);
    assert_eq!(get_raw(input, "n").unwrap(), Some("null"));
    assert!(get_raw(br#"{"id":1,"id":2}"#, "id").is_err());
    assert!(get_raw(br#"{"id":1,"ignored":01}"#, "id").is_err());
}

#[test]
fn vector_sampling_preserves_variable_width_values() {
    for count in [0, 1, 8, 9, 31, 32, 33, 65] {
        let mut values: Vec<String> = (0..count).map(|i| i.to_string()).collect();
        if count > 0 {
            values[count - 1] = "x".repeat(4096);
        }
        let encoded = to_string(&values).unwrap();
        let stream = encoded[1..encoded.len() - 1].replace(',', "\n");
        assert_eq!(from_stream::<String>(&stream).unwrap(), values);
        assert_eq!(from_str::<Vec<String>>(&encoded).unwrap(), values);
        let mut nested = vec![values];
        nested.push(vec!["z".to_owned()]);
        assert_eq!(
            from_slice::<Vec<Vec<String>>>(&to_vec(&nested).unwrap()).unwrap(),
            nested
        );
    }
    let empty = format!("[{}]", " ".repeat(8192));
    assert!(from_str::<Vec<u64>>(&empty).unwrap().is_empty());
}

#[test]
fn compact_decoded_length_controls_inline_storage() {
    for n in (0..=27).chain([127, 4096]) {
        for (escaped, plain) in [
            (r"\n", "\n"),
            (r"\u0000", "\0"),
            (r"\u00e9", "é"),
            (r"\ud83c\udf0d", "🌍"),
            (r"\n\u00e9\t", "\né\t"),
        ] {
            let pad = "a".repeat(n);
            for (json, value) in [
                (format!(r#""{pad}{escaped}""#), format!("{pad}{plain}")),
                (format!(r#""{escaped}{pad}""#), format!("{plain}{pad}")),
            ] {
                let v: CompactStr = from_slice(json.as_bytes()).unwrap();
                assert_eq!(v, value);
                assert_eq!(v.is_inline(), value.len() <= 23);
                assert_eq!(to_string(&v).unwrap(), to_string(&value).unwrap());
            }
        }
    }
    for bad in [r"\uD800", r"\k", r"\uGGGG"] {
        let s = format!(r#""\u0041{}{}""#, "a".repeat(34), bad);
        assert!(from_str::<CompactStr>(&s).is_err());
    }
}

#[test]
fn compact_cache_has_four_slots_per_decoder() {
    let labels: Vec<_> = (0..5).map(|id| format!("{id:024}")).collect();
    let mut input = labels[..4].to_vec();
    input.extend_from_slice(&labels[..4]);
    input.push(labels[4].clone());
    input.push(labels[0].clone());
    let json = to_string(&input).unwrap();
    let rows: Vec<CompactStr> = from_str(&json).unwrap();
    let other: Vec<CompactStr> = from_str(&json).unwrap();
    for i in 0..4 {
        assert_eq!(rows[i].as_ptr(), rows[i + 4].as_ptr());
        assert_ne!(rows[i].as_ptr(), other[i].as_ptr());
    }
    assert_eq!(rows[0], rows[9]);
    assert_ne!(rows[0].as_ptr(), rows[9].as_ptr());
    assert_eq!(to_string(&rows).unwrap(), json);
    for n in [4096, 4097] {
        let s = "b".repeat(n);
        let text = to_string(&vec![&s, &s]).unwrap();
        let pair: Vec<CompactStr> = from_str(&text).unwrap();
        assert_eq!(pair[0].as_ptr() == pair[1].as_ptr(), n == 4096);
    }
}

#[test]
fn value_and_pretty_preserve_strings_and_numbers() {
    let input = r#"{"id":123,"v":[{},[],"\\\",:{}\n",true,null]}"#;
    let value: forge_json::Value = from_str(input).unwrap();
    assert_eq!(value.get("id").unwrap().as_i64(), Some(123));
    let out = forge_json::to_string_pretty(&value).unwrap();
    assert_eq!(
        out,
        r#"{
  "id": 123,
  "v": [
    {},
    [],
    "\\\",:{}\n",
    true,
    null
  ]
}"#
    );
    let value: forge_json::Value = from_str(&out).unwrap();
    assert_eq!(to_string(&value).unwrap(), input);
}

#[test]
fn large_array_and_ndjson_sampling_at_boundaries() {
    // Exercise both early completion and the transition to the regular loop.
    for count in [1, 31, 32, 33, 75] {
        let text = "λ".repeat(2200);
        let mut strings = vec!["x"; count];
        strings[0] = &text;
        let json = to_string(&strings).unwrap();
        assert_eq!(from_str::<Vec<&str>>(&json).unwrap(), strings);
        let stream = json[1..json.len() - 1].replace(',', " \r\n");
        assert_eq!(from_stream::<&str>(&stream).unwrap(), strings);
        assert!(from_stream::<&str>(&format!("{stream}\"x\"")).is_err());
        let bad = format!("{},]", &json[..json.len() - 1]);
        assert!(from_str::<Vec<String>>(&bad).is_err());
    }
    let data = vec![[true; 256]; 10];
    assert_eq!(
        from_str::<Vec<[bool; 256]>>(&to_string(&data).unwrap()).unwrap(),
        data
    );
}
