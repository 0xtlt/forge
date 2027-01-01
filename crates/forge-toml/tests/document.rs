use forge_toml::{from_slice, from_str, to_string, to_vec, CompactStr, Data, Value};
use std::collections::{BTreeMap, HashMap};

#[test]
fn dotted_and_quoted_keys() {
    let doc: Value = from_str(
        r#"
# Explicit parent after a child is legal
[app."db.v2"]
'pool name'.size = 20
'pool name'.limits = { reads = 2, writes = 3 }
[app]
version = "1.0"
"#,
    )
    .unwrap();
    let pool = doc
        .get("app")
        .unwrap()
        .get("db.v2")
        .unwrap()
        .get("pool name")
        .unwrap();
    assert_eq!(pool.get("size").unwrap().as_i64(), Some(20));
    assert_eq!(
        pool.get("limits").unwrap().get("writes").unwrap().as_i64(),
        Some(3)
    );
}

#[test]
fn table_array_tracks_latest_element() {
    let doc: Value = from_str(
        "[[items]]\nname='a'\n[[items.deps]]\ncount=2\n[[items]]\nname='b'\n[items.flags]\nok=true",
    )
    .unwrap();
    let items = doc.get("items").unwrap().as_array().unwrap();
    assert_eq!(items.len(), 2);
    assert_eq!(
        items[0].get("deps").unwrap().as_array().unwrap()[0]
            .get("count")
            .unwrap()
            .as_i64(),
        Some(2)
    );
    assert_eq!(items[1].get("name").unwrap().as_str(), Some("b"));
    assert!(items[0].get("flags").is_none());
    let saved = to_string(&doc).unwrap();
    let copy: Value = from_str(&saved).unwrap();
    assert_eq!(to_string(&copy).unwrap(), saved);
}

#[test]
fn escapes_newlines_and_lifetimes() {
    let s = "x = \"\"\"\r\nline\\  \r\n   two\r\n\\U0001F680\"\"\"\ny = '''\nraw\\n\n'''";
    let m: BTreeMap<CompactStr, CompactStr> = from_slice(s.as_bytes()).unwrap();
    assert_eq!(m["x"], "linetwo\n🚀");
    assert_eq!(m["y"], "raw\\n\n");
    let plain = "name='Zoë'";
    let borrowed: BTreeMap<&str, &str> = from_str(plain).unwrap();
    assert!(plain
        .as_bytes()
        .as_ptr_range()
        .contains(&borrowed["name"].as_ptr()));
    assert!(from_str::<BTreeMap<&str, &str>>("k=\"a\\tb\"").is_err());
    let value = BTreeMap::from([("dotted.key", "a\0b\u{7f}\"\\\r\t\n")]);
    let bytes = to_vec(&value).unwrap();
    assert_eq!(
        from_slice::<BTreeMap<String, String>>(&bytes).unwrap()["dotted.key"],
        value["dotted.key"]
    );
}

#[test]
fn numbers_and_dates() {
    let m: HashMap<String, Vec<i64>> = from_str("x=[1_000,0xF_F,0o10,0b10,-2,+3,]").unwrap();
    assert_eq!(m["x"], [1000, 255, 8, 2, -2, 3]);
    let m: BTreeMap<String, Vec<f64>> = from_str("x=[1e+3,-2.5e-2,inf,-inf,nan]").unwrap();
    assert_eq!(
        &m["x"][..4],
        &[1000.0, -0.025, f64::INFINITY, f64::NEG_INFINITY]
    );
    assert!(m["x"][4].is_nan());
    let m: BTreeMap<&str, Vec<&str>> =
        from_str("x=[2000-02-29,1979-05-27 07:32:00Z,07:32:00.001,2020-01-02T03:04:05-03:30]")
            .unwrap();
    assert_eq!(m["x"][2], "07:32:00.001");
    let doc: Value = from_str("x=[4,true,1.25,'',[],{ a=5 }]").unwrap();
    assert!(matches!(
        doc.get("x").unwrap().as_array().unwrap()[1].data,
        Data::Bool(true)
    ));
    assert!(to_string(&BTreeMap::from([("bad", u64::MAX)])).is_err());
    assert!(to_string(&vec!["bad root"]).is_err());
}

#[test]
fn rejects_duplicates_controls_invalid_syntax_and_excess_depth() {
    for s in [
        "a=1\na=2",
        "a.b=1\n[a]",
        "[a]\n[a]",
        "a={x=1}\na.y=2",
        "a=[]\n[[a]]",
        "x = 0_1",
        "x = 0o9",
        "x = -0xFF",
        "x = true junk",
        "x=01",
        "x=1__0",
        "x=1.",
        "x=1e",
        "x=1_",
        "x=\"\\uD800\"",
        "x=2021-02-29",
        "x=1900-02-29",
        "x=33:12:59",
        "x=2000-01-01T10:00:00+24:00",
        "x=[0,,1]",
        "x={a=1,}",
        "[a]\rkey=0",
        "k='a\nb'",
        "a=1 #\0",
    ] {
        assert!(from_str::<Value>(s).is_err(), "{s:?}");
    }
    assert_eq!(from_str::<Value>("a=1\na=2").unwrap_err().line, 2);
    assert!(from_slice::<Value>(b"key='\xff'").is_err());
    for doc in [
        format!("x={}0{}", "[".repeat(5000), "]".repeat(5000)),
        format!("{}x=1", "a.".repeat(5000)),
    ] {
        assert!(from_str::<Value>(&doc).is_err());
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn toml_test_1_0() {
    let Some(dir) = std::env::var_os("TOML_TEST_SUITE") else {
        return;
    };
    let root = std::path::Path::new(&dir);
    let list = std::fs::read_to_string(root.join("files-toml-1.0.0")).unwrap();
    let (mut valid, mut invalid, mut failures) = (0, 0, 0);
    for path in list.lines().filter(|s| s.ends_with(".toml")) {
        let data = std::fs::read(root.join(path)).unwrap();
        let parsed = from_slice::<Value>(&data);
        let expected = path.starts_with("valid/");
        if expected {
            valid += 1
        } else {
            invalid += 1
        }
        if parsed.is_ok() != expected {
            eprintln!("{path} {:?}", parsed.err());
            failures += 1;
        }
    }
    eprintln!("toml-test v1.0: {valid} valid, {invalid} invalid, {failures} disagreements");
    assert_eq!(failures, 0);
}
