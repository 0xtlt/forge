use forge_yaml::{from_slice, from_str, to_string, to_vec, CompactStr, Data, Value};
use std::collections::{BTreeMap, HashMap};

#[test]
fn block_flow_comments_and_document_markers() {
    let text = r#"---
title: Release # human label
website: https://example.org/a#part
items:
  - name: one
    tags: ['a', b, "c"] # flow
    labels: { env: test, boxed: {a: 1}, on: true }
  - name: two
    tags:
    - one
    - two
  - {name: three, tags: []}
...
"#;
    let v: Value = from_slice(text.as_bytes()).unwrap();
    assert_eq!(
        v.get("website").unwrap().as_str(),
        Some("https://example.org/a#part")
    );
    let items = v.get("items").unwrap().as_array().unwrap();
    assert_eq!(items.len(), 3);
    assert_eq!(items[1].get("tags").unwrap().as_array().unwrap().len(), 2);
    let canonical = to_string(&v).unwrap();
    let v: Value = from_str(&canonical).unwrap();
    assert_eq!(to_string(&v).unwrap(), canonical);
    let matrix: Vec<Vec<u8>> = from_str("- - 1\n  - 2\n- [3, 4,]\n").unwrap();
    assert_eq!(matrix, [[1, 2], [3, 4]]);
}

#[test]
fn scalars_and_escapes() {
    let ints: Vec<i32> = from_str("[0xFF, 0o12, 009, -10, +4]").unwrap();
    assert_eq!(ints, [255, 10, 9, -10, 4]);
    let floats: Vec<f64> = from_str("[.inf, -.Inf, .NaN, .5, +12e03, 1.]").unwrap();
    assert_eq!(floats[0], f64::INFINITY);
    assert_eq!(floats[1], f64::NEG_INFINITY);
    assert!(floats[2].is_nan());
    assert_eq!(&floats[3..], &[0.5, 12000., 1.]);
    let opts: Vec<Option<bool>> = from_str("[null, ~, Null, TRUE, True, false]").unwrap();
    assert_eq!(
        opts,
        [None, None, None, Some(true), Some(true), Some(false)]
    );
    let m: BTreeMap<CompactStr, CompactStr> = from_str(
        r#"
a: "hi\n\u00e9 \U0001f680\x21\N"
b: 'it''s me'
c: !!str 007
d: yes
e: 2000-02-29
"#,
    )
    .unwrap();
    assert_eq!(m["a"], "hi\né 🚀!\u{85}");
    assert_eq!(m["b"], "it's me");
    assert_eq!(m["c"], "007");
    assert_eq!(m["d"], "yes");
    assert_eq!(m["e"], "2000-02-29");
    let bytes = to_vec(&m).unwrap();
    assert_eq!(
        from_slice::<BTreeMap<CompactStr, CompactStr>>(&bytes).unwrap(),
        m
    );
}

#[test]
fn literal_folded_explicit_indent_and_chomping() {
    for (header, want) in [
        ("|", "one\ntwo\n\nthree\n"),
        ("|-", "one\ntwo\n\nthree"),
        ("|+", "one\ntwo\n\nthree\n\n"),
        (">", "one two\nthree\n"),
        (">-", "one two\nthree"),
        (">+", "one two\nthree\n\n"),
    ] {
        let s =
            format!("key: {header} # comment\r\n  one\r\n  two\r\n\r\n  three\r\n\r\nnext: done");
        let v: BTreeMap<&str, String> = from_str(&s).unwrap();
        assert_eq!(v["key"], want, "{header}");
        assert_eq!(v["next"], "done");
    }
    let v: HashMap<&str, String> =
        from_str("k: |2-\n    indented\n  x\nf: >-\n  test\n    code\n  after\n").unwrap();
    assert_eq!(v["k"], "  indented\nx");
    assert_eq!(v["f"], "test\n  code\nafter");
    assert_eq!(from_str::<String>("|\n  no newline").unwrap(), "no newline");
    assert_eq!(
        from_str::<String>("'folded\n    string'").unwrap(),
        "folded string"
    );
}

#[test]
fn anchors_and_resource_limits() {
    let v:Value=from_str("defaults: &base\n  retries: 3\n  labels: &names [a, b]\nfirst: *base\nsecond: {tags: *names}\n").unwrap();
    assert_eq!(
        v.get("first").unwrap().get("retries").unwrap().as_i64(),
        Some(3)
    );
    assert_eq!(
        v.get("second")
            .unwrap()
            .get("tags")
            .unwrap()
            .as_array()
            .unwrap()
            .len(),
        2
    );
    for text in ["&x [*x]", "x: &x\n  a: *x", "x: *absent", "[&a {b: *a}]"] {
        assert!(from_str::<Value>(text).is_err(), "{text}");
    }
    // A compact DAG of aliases must not allocate exponentially.
    let mut s = format!("a: &a {}\n", "q".repeat(8192));
    for (a, b) in [('a', 'b'), ('b', 'c'), ('c', 'd'), ('d', 'e')] {
        let aliases = vec![format!("*{a}"); 10].join(", ");
        s += &format!("{b}: &{b} [{aliases}]\n");
    }
    let err = from_str::<Value>(&s).unwrap_err();
    assert!(err.message.contains("limit"));
    for s in [
        format!("{}x{}", "[".repeat(5000), "]".repeat(5000)),
        format!("{}x", "- ".repeat(1000)),
    ] {
        assert!(from_str::<Value>(&s).is_err());
    }
}

#[test]
fn error_locations_and_bad_inputs() {
    for s in [
        "a: 1\na: 2",
        "{a: 1, a: 2}",
        "x: [1, 2",
        "a: {x: 1,,}",
        "a: |0\n  x",
        "x:\n\tk: v",
        "x: 1\n  y: 2",
        "x: 1\n---\ny: 2",
        "x: \"\\q\"",
        "\"\\uD800\"",
        "k: 'abc'junk",
        "k: \"no close",
        "- hello\n  wrong: indent",
        "foo\0bar",
        "k: [ 1,, 2 ]",
        "a: b: c",
    ] {
        assert!(from_str::<Value>(s).is_err(), "{s:?}");
    }
    let err = from_str::<Value>("a: 3\nb: \"\\q\"\n").unwrap_err();
    assert_eq!((err.line, err.column), (2, 6));
    let err = from_str::<BTreeMap<String, bool>>("a: true\nb: x\n").unwrap_err();
    assert_eq!((err.line, err.column), (2, 4));
    assert!(from_slice::<Value>(b"k: \xff").is_err());
    let v: Value = from_str("# only a comment").unwrap();
    assert!(matches!(v.data, Data::Null));
}

#[test]
fn multiline_flow_and_borrowed_text() {
    let s = "['text',\n # note\n plain, \"hello\", ]";
    let v: Vec<&str> = from_str(s).unwrap();
    assert_eq!(v, ["text", "plain", "hello"]);
    assert!(v
        .iter()
        .all(|s0| s.as_bytes().as_ptr_range().contains(&s0.as_ptr())));
    let v: Vec<String> = from_str(
        r#"["a
     b", "a\
    b", 'c
       d']"#,
    )
    .unwrap();
    assert_eq!(v, ["a b", "ab", "c d"]);
    assert_eq!(from_str::<String>("a\n  b\n\n  c").unwrap(), "a b\nc");
}

#[test]
fn explicit_keys_anchor_keys_and_core_tags() {
    let doc="%YAML 1.2\n%TAG !core! tag:yaml.org,2002:\n---\n&label name: !core!str 12\n? copy\n: *label\nnested: !!map {a: !!seq [!!str 4, !!str b]}\n";
    let v: Value = from_str(doc).unwrap();
    assert_eq!(v.get("name").unwrap().as_str(), Some("12"));
    assert_eq!(v.get("copy").unwrap().as_str(), Some("name"));
    assert_eq!(
        v.get("nested")
            .unwrap()
            .get("a")
            .unwrap()
            .as_array()
            .unwrap()[0]
            .as_str(),
        Some("4")
    );
    for s in [
        "a: &x 1\nb: &y *x",
        "a: [b,\nc]",
        "a: \"x\nz\"",
        "[ -, x ]",
        "['a',#missing space\n'b']",
        "a: \"x\n---\ny\"",
    ] {
        assert!(from_str::<Value>(s).is_err(), "{s:?}");
    }
}
