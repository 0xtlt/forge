#![cfg(all(feature = "yaml", feature = "toml", feature = "json"))]
use forge_std::{json, toml, yaml, Value};

fn check(input: &[u8]) {
    for (tree, selected) in [
        (yaml::from_slice::<Value>(input), yaml::get(input, "k")),
        (toml::from_slice::<Value>(input), toml::get(input, "k")),
    ] {
        match tree {
            Ok(doc) => assert_eq!(selected.unwrap().as_ref(), doc.get("k")),
            Err(error) => {
                assert!(error.line > 0 && error.column > 0 && error.offset <= input.len());
                assert_eq!(selected.unwrap_err(), error);
            }
        }
    }
    let tree = json::from_slice::<Value>(input);
    let raw = json::get(input, "k");
    if let Err(error) = tree {
        assert!(error.line > 0 && error.column > 0 && error.offset <= input.len());
        assert!(raw.is_err());
    } else {
        // Only repeated matches can make a valid document ambiguous.
        let doc = tree.unwrap();
        let count = doc
            .as_object()
            .into_iter()
            .flatten()
            .filter(|(k, _)| k == "k")
            .count();
        if count > 1 {
            assert!(raw.is_err());
        } else {
            assert_eq!(raw.unwrap().is_some(), count == 1);
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn truncations_single_byte_edits_and_mixed_unicode() {
    let mut count = 0usize;
    for doc in [
        "---\nitems:\n  - &a {key: 'it''s me', n: 0x1f}\n  - *a\nline: |+\n  hello\n  🦀\n",
        "k: [\"λ\\n\", 'a', 1, {a: 3}]\r\nv: \"\\U0001f600\"\n",
        "[[service]]\nconfig.a = [1, \"é\", { name='api' }]\ntime=2024-02-29T04:05:06Z",
        "k = \"\"\"\nhello\\\n  world\"\"\"\nx.y = 1_000.0e-3\n",
        r#"{"é":[12e3,{"🚀":"\uD83C\uDF0D"}],"x":true}"#,
    ] {
        let mut bytes = doc.as_bytes().to_vec();
        for i in 0..bytes.len() {
            check(&bytes[..i]);
            count += 1;
            let orig = bytes[i];
            for v in 0..=255 {
                bytes[i] = v;
                check(&bytes);
                count += 1;
            }
            bytes[i] = orig;
        }
    }
    let alphabet = b"[]{}:,~&*!|>#'\"\\-?. \t\n\r0123abcdefgx=uT+_%@";
    let mut state = 42u64;
    let mut random = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state as usize
    };
    let mut bytes = [0; 160];
    for _ in 0..50_000 {
        let n = random() % bytes.len();
        for b in &mut bytes[..n] {
            *b = alphabet[random() % alphabet.len()];
        }
        check(&bytes[..n]);
        count += 1;
    }
    eprintln!("{count} inputs checked across JSON, YAML and TOML");
}
