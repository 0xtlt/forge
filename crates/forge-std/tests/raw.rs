#![cfg(feature = "json")]

use forge_std::{
    json::{self, RawValue},
    Deserialize, Serialize,
};

#[derive(Debug, Deserialize, Serialize)]
struct Message<'a> {
    id: u64,
    body: RawValue<'a>,
}

#[test]
fn raw_struct_field_borrows_and_round_trips() {
    let source = String::from(r#"{"id":7,"body":{ "price":-0.00e+3, "tags":["\u00e9", "☃"] }}"#);
    let msg: Message = json::from_slice(source.as_bytes()).unwrap();
    let raw = msg.body;
    assert_eq!(raw.as_bytes().as_ptr(), source[15..].as_ptr());
    assert_eq!(json::to_string(&msg).unwrap(), source);
    let parsed = json::from_str::<json::Value>(raw.as_str()).unwrap();
    assert_eq!(parsed["tags"][0].as_str(), Some("é"));
    assert_eq!(
        RawValue::from_raw_str(&format!(" \n{}\t", raw.as_str())).unwrap(),
        raw
    );
    assert_eq!(json::get(&source, "body").unwrap(), Some(raw));
    assert_eq!(json::get_str(&source, "body").unwrap(), Some(raw));
    assert!(json::from_str::<Message>(r#"{"id":7,"body":[1,]}"#).is_err());
    #[cfg(feature = "yaml")]
    {
        assert!(forge_std::yaml::to_string(&msg).is_err());
        assert!(forge_std::yaml::from_str::<Message>("id: 7\nbody: x").is_err());
    }
    #[cfg(feature = "toml")]
    {
        assert!(forge_std::toml::to_string(&msg).is_err());
        assert!(forge_std::toml::from_str::<Message>("id=7\nbody='x'").is_err());
    }
}

#[test]
fn raw_scalars_keep_spelling_and_borrow_the_input() {
    for s in [
        "null",
        "true",
        "-12.30E-7",
        "1e9999",
        r#""a\nb""#,
        "[]",
        "{ }",
    ] {
        let v = RawValue::from_raw_str(s).unwrap();
        assert_eq!(v.as_bytes().as_ptr(), s.as_ptr());
        assert_eq!(json::to_vec(&v).unwrap(), s.as_bytes());
        assert_eq!(json::get_path(s, &[]).unwrap().unwrap(), v);
    }
    for bad in [
        "",
        " ",
        "01",
        "true null",
        r#""\uDFFF""#,
        "[}",
        "NaN",
        "1,2",
    ] {
        assert!(RawValue::from_raw_str(bad).is_err(), "{bad}");
    }
}

#[test]
fn paths_match_escaped_keys_and_preserve_raw_tokens() {
    let input = r#"{"\u0061.b":[true,{"\uD83C\uDF0D":"hi\n"}], "":null}"#;
    let path = &["a.b".into(), 1.into(), "🌍".into()];
    assert_eq!(
        json::get_path(input.as_bytes(), path)
            .unwrap()
            .unwrap()
            .as_str(),
        r#""hi\n""#
    );
    assert_eq!(
        json::get_slice(input.as_bytes(), "")
            .unwrap()
            .unwrap()
            .as_str(),
        "null"
    );
    assert_eq!(json::get("[0,1]", 1).unwrap().unwrap().as_str(), "1");
    assert!(json::get("[0,1]", usize::MAX).unwrap().is_none());
    assert!(json::get(input, "a").unwrap().is_none());
    assert!(json::get(input, 0).unwrap().is_none());
    assert!(json::get("null", "key").unwrap().is_none());
    assert!(json::get_path(input, &["a.b".into(), 0.into(), 0.into()])
        .unwrap()
        .is_none());
}

#[test]
fn skipped_input_is_validated_even_after_a_hit() {
    for s in [
        r#"{"k":true,"other":[1,]}"#,
        r#"{"k":1,"\u006b":2}"#,
        r#"{"k":1,"d\uD800":0}"#,
        r#"{"k":1,"other":"\q"}"#,
        r#"{"k":1,"other":01}"#,
        r#"{"k":1}false"#,
        r#"{"other":[null,]}"#,
        r#"[true,]"#,
    ] {
        assert!(json::get(s, "k").is_err(), "{s}");
    }
    assert!(json::get_slice(b"{\"k\":1,\"x\":\"\xff\"}", "k").is_err());
    assert!(json::get_path(r#"{"k":{},"k":{"x":1}}"#, &["k".into(), "x".into()]).is_err());
    let nested = |n: usize| format!("{}0{}", "[".repeat(n), "]".repeat(n));
    let path = vec![0.into(); 128];
    assert_eq!(
        json::get_path(&nested(128), &path)
            .unwrap()
            .unwrap()
            .as_str(),
        "0"
    );
    assert!(json::get_path(&nested(129), &path).is_err());
    assert!(json::get(&nested(129), 0).is_err());
}
