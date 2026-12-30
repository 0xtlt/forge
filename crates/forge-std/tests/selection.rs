#![cfg(all(feature = "yaml", feature = "toml", feature = "json"))]

use forge_std::{json, toml, yaml, Data, Segment, Value};

// Compare every selectable subtree, including source positions, against
// the full reader. Also probe an absent key and index at every node.
fn compare<'a>(
    doc: &'a Value<'_>,
    path: &mut Vec<Segment<'a>>,
    read: &impl Fn(&[Segment<'_>]) -> Option<Value<'a>>,
) {
    assert_eq!(read(path).as_ref(), Some(doc), "{path:?}");
    for missing in [Segment::Index(usize::MAX), Segment::Key("missing")] {
        path.push(missing);
        assert!(read(path).is_none(), "{path:?}");
        path.pop();
    }
    match &doc.data {
        Data::Map(entries) => {
            for (key, value) in entries {
                path.push(Segment::Key(key));
                compare(value, path, read);
                path.pop();
            }
        }
        Data::Seq(items) => {
            for (i, value) in items.iter().enumerate() {
                path.push(Segment::Index(i));
                compare(value, path, read);
                path.pop();
            }
        }
        _ => {}
    }
}

#[test]
fn yaml_projects_aliases_tags_block_and_flow_collections() {
    for s in [
        r#"---
defaults: &base
  tags: &tags [a, "b\n", {k: 7}]
  enabled: true
items:
  - *base
  - {tags: *tags, enabled: false}
  - &next {name: !!str 007, nested: [[a], [b, c]]}
copy: *next
empty:
folded: >-
  two
  lines
...
"#,
        r#"{x: [&a [a, b], *a], "y\u002ez": [k: [0, 1], n: null]}"#,
        "- a\n- b\n- [1, 2]\n",
        "? name\n: value\n? other\n: [x, y]\n",
        "&root {x: 1, y: [3, 5, 7]}",
        "%YAML 1.2\n---\n&label name: !!str 12\n? copy\n: *label\n",
        "# empty\n",
    ] {
        let doc = yaml::from_str::<Value>(s).unwrap();
        compare(&doc, &mut Vec::new(), &|path| {
            yaml::get_path(s, path).unwrap()
        });
    }
    assert!(yaml::get("empty:", "empty").unwrap().unwrap().is_null());
    assert_eq!(yaml::get("[a, b]", 1).unwrap().unwrap().as_str(), Some("b"));
}

#[test]
fn toml_projects_dotted_keys_inline_tables_and_latest_array_entry() {
    for s in [
        r#"
[app."db.v2"]
'pool name'.size = 20
'pool name'.limits = { reads = [1, 2], writes = 3 }
[app]
version = "1.0"
[[items]]
name='first'
[[items.deps]]
count=2
[[items.deps]]
count=3
[[items]]
name='second'
[items.flags]
ok=true
[[items]]
name='third'
[items.flags]
ok=false
"#,
        r#"
"literal.dot" = [[1,2], [3,4], [{ key = 'x' }, { key = 'y' }]]
"\u0061".date = 2024-02-29T04:05:06Z
'0' = """
line\
 two"""
data = { path.to.x = [1_000, 0xFF], path.to.y = 'ok' }
"#,
        "",
    ] {
        let doc = toml::from_str::<Value>(s).unwrap();
        compare(&doc, &mut Vec::new(), &|path| {
            toml::get_path(s.as_bytes(), path).unwrap()
        });
    }
    assert!(toml::get("a.b=7", "a.b").unwrap().is_none());
    assert_eq!(
        toml::get("'a.b'=7", "a.b").unwrap().unwrap().as_i64(),
        Some(7)
    );
}

#[test]
fn common_paths_borrow_plain_strings_from_the_document() {
    let path = &["items".into(), 1.into(), "name".into()];
    let y = "items: [{name: skip}, {name: keep}]";
    let t = "items = [{name='skip'}, {name='keep'}]";
    let j = r#"{"items":[{"name":"skip"},{"name":"keep"}]}"#;
    let raw = json::get_path(j, path).unwrap().unwrap();
    for (input, value) in [
        (y, yaml::get_path(y, path).unwrap().unwrap()),
        (t, toml::get_path(t, path).unwrap().unwrap()),
        (j, json::from_str::<Value>(raw.as_str()).unwrap()),
    ] {
        let s = value.as_str().unwrap();
        assert_eq!(s, "keep");
        assert!(input.as_bytes().as_ptr_range().contains(&s.as_ptr()));
    }
}

#[test]
fn invalid_unselected_branches_still_fail_at_the_original_position() {
    for tail in [
        "x: [1, 2",
        "x: {a: 1, a: 2}",
        "q: 2\nq: 3",
        "x: *absent",
        "x: &x [*x]",
        "x: !!int [3]",
        "x: \"\\q\"",
        "---\nx: 1",
    ] {
        let s = format!("keep: 1\n{tail}");
        let e = yaml::from_str::<Value>(&s).unwrap_err();
        assert_eq!(yaml::get(&s, "keep").unwrap_err(), e);
        assert_eq!(yaml::get(&s, "missing").unwrap_err(), e);
    }
    for tail in [
        "x={a=1,a=2}",
        "x=1\nx=2",
        "x={a=1}\nx.y=2",
        "x=[]\n[[x]]",
        "x=2023-02-29",
        "x=[1, ,2]",
        "x='oops",
        "x.y=1\n[x]",
        "[x]\n[x]",
        "[[x]]\na=1\n[[x]]\na=2\na=3",
    ] {
        let s = format!("keep=1\n{tail}");
        let e = toml::from_str::<Value>(&s).unwrap_err();
        assert_eq!(toml::get(&s, "keep").unwrap_err(), e);
        assert_eq!(toml::get(&s, "missing").unwrap_err(), e);
    }
    assert!(toml::get(b"x='\xff'", "x").is_err());
    assert!(yaml::get(b"x: \xff", "x").is_err());
}

#[test]
fn large_skipped_collections_and_late_duplicate_keys() {
    let items = "1,".repeat(10_000);
    let mut y = format!("skip: [{items}]\n");
    let mut t = format!("skip=[{items}]\n");
    for i in 0..70 {
        y.push_str(&format!("field{i}: {i}\n"));
        t.push_str(&format!("field{i}={i}\n"));
    }
    assert_eq!(
        toml::get(&t, "field69").unwrap().unwrap().as_u64(),
        Some(69)
    );
    assert_eq!(
        yaml::get(&y, "field69").unwrap().unwrap().as_u64(),
        Some(69)
    );
    y.push_str("field0: 0");
    t.push_str("field0=0");
    assert!(toml::get(&t, "field69").is_err());
    assert!(yaml::get(&y, "field69").is_err());
}

#[test]
fn flow_alias_keys_are_resolved_before_selection() {
    for s in [
        "{key: &k name, *k: 2}",
        "{key: &k name, *k : 2}",
        "{key: &k: name, *k: : 2}",
        "key: &k name\n*k : 2",
    ] {
        let doc = yaml::from_str::<Value>(s).unwrap();
        assert_eq!(doc["name"].as_u64(), Some(2));
        assert_eq!(yaml::get(s, "name").unwrap().unwrap().as_u64(), Some(2));
        assert_eq!(
            yaml::get_path(s, &["name".into()]).unwrap(),
            Some(doc["name"].clone())
        );
        assert!(yaml::get(s, "*k").unwrap().is_none());
    }
    for s in [
        "{keep: 1, *missing: 2}",
        "{keep: &k name, name: 1, *k : 2}",
        "{keep: &k 42, *k: 2}",
    ] {
        assert!(yaml::from_str::<Value>(s).is_err());
        assert!(yaml::get(s, "keep").is_err());
        assert!(yaml::get_path(s, &["keep".into()]).is_err());
    }
}

#[test]
fn negative_exponents_are_not_dates() {
    for (token, expected) in [("1.2e-5", 0.000012), ("123E-2", 1.23)] {
        let s = format!("keep = 1\nx = {token}");
        assert_eq!(
            toml::from_str::<Value>(&s).unwrap()["x"].as_f64(),
            Some(expected)
        );
        assert_eq!(toml::get(&s, "keep").unwrap().unwrap().as_u64(), Some(1));
    }
    for s in ["keep = 1\nx = 2023-02-29", "keep = 1\nx = 2024-13-01"] {
        assert!(toml::from_str::<Value>(s).is_err());
        assert!(toml::get(s, "keep").is_err());
    }
}

#[test]
fn explicit_flow_keys_resolve_aliases_and_preserve_plain_names() {
    let s = "{key: &k name, ? *k : 2, ?nom: 3}";
    let doc = yaml::from_str::<Value>(s).unwrap();
    for (key, n) in [("name", 2), ("?nom", 3)] {
        assert_eq!(doc[key].as_u64(), Some(n));
        assert_eq!(yaml::get(s, key).unwrap().as_ref(), Some(&doc[key]));
        assert_eq!(
            yaml::get_path(s, &[key.into()]).unwrap().as_ref(),
            Some(&doc[key])
        );
    }
}

#[test]
fn invalid_explicit_flow_aliases_fail_even_outside_selection() {
    for s in [
        "{keep: 1, ? *missing : 2}",
        "{keep: &k name, name: 1, ? *k : 2}",
    ] {
        assert!(yaml::from_str::<Value>(s).is_err());
        assert!(yaml::get(s, "keep").is_err());
        assert!(yaml::get_path(s, &["keep".into()]).is_err());
    }
}
