#![cfg(all(feature = "json", feature = "yaml", feature = "toml"))]

use forge_std::{json, toml, yaml, Data, Value};
use std::borrow::Cow;

#[test]
fn dynamic_documents_share_indexing_and_accessors() {
    let docs = [
        json::from_str::<json::Value>(r#"{"user":{"name":"A\nB"},"items":[true,-7,42,1.25]}"#)
            .unwrap(),
        yaml::from_str::<yaml::Value>("user:\n  name: \"A\\nB\"\nitems: [true, -7, 42, 1.25]")
            .unwrap(),
        toml::from_str::<toml::Value>("user.name = \"A\\nB\"\nitems = [true, -7, 42, 1.25]")
            .unwrap(),
    ];
    for doc in docs {
        assert_eq!(doc.as_object().unwrap().len(), 2);
        assert_eq!(doc["user"]["name"].as_str(), Some("A\nB"));
        assert!(doc["user"].get("missing").is_none());
        let items = doc.get("items").unwrap();
        assert_eq!(items.as_array().unwrap().len(), 4);
        assert_eq!(items[0].as_bool(), Some(true));
        assert_eq!(items.get_index(1).unwrap().as_i64(), Some(-7));
        assert_eq!(items[1].as_u64(), None);
        assert_eq!(items[2].as_u64(), Some(42));
        assert_eq!(items[2].as_f64(), Some(42.0));
        assert_eq!(items[3].as_f64(), Some(1.25));
        assert_eq!(items[3].as_i64(), None);
        assert_eq!(items[3].as_bool(), None);
        assert!(items.get_index(usize::MAX).is_none());
        assert_eq!(doc["missing"][0]["again"], Value::Null);
        assert!(doc["user"][0].is_null());
        assert!(items[0]["name"].is_null());
        assert!(std::ptr::eq(&items[usize::MAX], &doc["missing"]));
        assert_eq!(doc.clone().into_owned(), doc);
    }
}

#[test]
fn null_is_distinct_from_missing_and_numeric_conversions_are_checked() {
    let doc: Value =
        json::from_str(r#"{"x":null,"n":[18446744073709551615,18446744073709551616,1e999,"2"]}"#)
            .unwrap();
    assert!(doc.get("x").unwrap().is_null());
    assert!(doc.get("y").is_none());
    assert_eq!(doc["n"][0].as_u64(), Some(u64::MAX));
    assert_eq!(doc["n"][0].as_i64(), None);
    assert_eq!(doc["n"][1].as_u64(), None);
    assert_eq!(doc["n"][2].as_f64(), None);
    assert_eq!(doc["n"][3].as_i64(), None);
    assert!(yaml::from_str::<Value>(".nan")
        .unwrap()
        .as_f64()
        .unwrap()
        .is_nan());
    assert_eq!(
        toml::from_str::<Value>("n = -inf").unwrap()["n"].as_f64(),
        Some(f64::NEG_INFINITY)
    );
}

#[test]
fn owning_a_tree_detaches_keys_values_and_numbers() {
    let owned: Value<'static> = {
        let input = String::from(r#"{"k":["word","line\n",-0.20e+2]}"#);
        json::from_str::<Value>(&input).unwrap().into_owned()
    };
    assert!(matches!(owned.as_object().unwrap()[0].0, Cow::Owned(_)));
    assert!(matches!(owned["k"][0].data, Data::String(Cow::Owned(_))));
    assert!(matches!(owned["k"][2].data, Data::Number(Cow::Owned(_))));
    assert_eq!(owned["k"][0].offset, 6);
    assert_eq!(
        json::to_string(&owned).unwrap(),
        r#"{"k":["word","line\n",-0.20e+2]}"#
    );
}
