#![cfg(feature = "yaml")]

use forge_std::{yaml, Deserialize, Result, Value};

#[derive(Debug, Deserialize, PartialEq)]
struct Manifest<'a> {
    kind: &'a str,
}

#[test]
fn manifests_borrow_across_explicit_and_implicit_boundaries() {
    let source = String::from("\u{feff}# preamble\r\nkind: Pod\r\n--- # next\nkind: Job\n... # end\n# comment\n---\nkind: Service\n...\n# done\n");
    let stream: yaml::YamlStream<'_, Manifest<'_>> = yaml::stream(&source);
    let docs = stream.collect::<Result<Vec<_>>>().unwrap();
    assert_eq!(
        docs,
        [
            Manifest { kind: "Pod" },
            Manifest { kind: "Job" },
            Manifest { kind: "Service" }
        ]
    );
    for doc in docs {
        assert_eq!(
            doc.kind.as_ptr(),
            source[source.find(doc.kind).unwrap()..].as_ptr()
        );
    }
    assert!(yaml::from_str::<Value>(&source).is_err());
}

#[test]
fn empty_documents_and_comments_are_distinct() {
    for s in ["", "\r\n# only comments\n  \t", "\u{feff}# hello"] {
        assert!(yaml::stream::<u8>(s).next().is_none());
    }
    let input = "# start\n---\n--- # empty\n...\n# gap\n--- 42\n...\n---\n# last";
    assert_eq!(
        yaml::stream::<Option<u8>>(input)
            .collect::<Result<Vec<_>>>()
            .unwrap(),
        [None, None, Some(42), None]
    );
    assert_eq!(
        yaml::stream::<u8>("1\r...\r2\r--- 3")
            .collect::<Result<Vec<_>>>()
            .unwrap(),
        [1, 2, 3]
    );
}

#[test]
fn markers_must_be_separated_and_at_column_zero() {
    let s = "%YAML 1.2\n---\nmsg: |-\n  ---\n  ...\n--- ---suffix\n--- ...suffix";
    let docs = yaml::stream::<Value>(s)
        .collect::<Result<Vec<_>>>()
        .unwrap();
    assert_eq!(docs.len(), 3);
    assert_eq!(docs[0]["msg"].as_str(), Some("---\n..."));
    assert_eq!(docs[1].as_str(), Some("---suffix"));
    assert_eq!(docs[2].as_str(), Some("...suffix"));
}

#[test]
fn errors_are_lazy_absolute_and_terminal() {
    let s = "--- 1\n--- [\0\n--- 2";
    let mut docs = yaml::stream::<u8>(s);
    assert_eq!(
        docs.by_ref().take(1).collect::<Result<Vec<_>>>().unwrap(),
        [1]
    );
    let e = docs.next().unwrap().unwrap_err();
    assert_eq!((e.offset, e.line, e.column), (s.find('\0').unwrap(), 2, 6));
    assert!(docs.next().is_none());
    assert!(docs.next().is_none());

    for s in [
        "--- 1\n--- [\n--- 2",
        "--- 1\n--- bad\n--- 2",
        "1\n...\n#\0",
        "1\n...\n%YAML 1.2",
    ] {
        let mut docs = yaml::stream::<u8>(s);
        assert_eq!(docs.next(), Some(Ok(1)));
        assert!(docs.next().unwrap().is_err());
        assert!(docs.next().is_none());
    }
    assert!(yaml::stream::<Value>("1\n... invalid")
        .next()
        .unwrap()
        .is_err());
}

#[test]
fn aliases_are_scoped_to_one_document() {
    let mut docs = yaml::stream::<Value>("--- &key 1\n--- *key\n--- &key 2");
    assert_eq!(docs.next().unwrap().unwrap().as_u64(), Some(1));
    assert!(docs.next().unwrap().unwrap_err().message.contains("alias"));
    assert!(docs.next().is_none());
}

#[test]
fn document_prefix_bom_is_distinct_from_quoted_content() {
    for suffix in ["", "...\n", "...\n# pause\n"] {
        let input = format!("--- one\n{suffix}\u{feff}--- two\n");
        assert_eq!(
            yaml::stream::<String>(&input)
                .collect::<Result<Vec<_>>>()
                .unwrap(),
            ["one", "two"]
        );
    }
    let input = "--- \"a\u{feff}b\"\n--- 'c\n  \u{feff}--- d'\n";
    assert_eq!(
        yaml::stream::<String>(input)
            .collect::<Result<Vec<_>>>()
            .unwrap(),
        ["a\u{feff}b", "c \u{feff}--- d"]
    );
}

#[test]
fn standalone_suffixes_do_not_create_documents() {
    let input = "1\n...\n# pause\n...\n--- 2\n";
    assert_eq!(
        yaml::stream::<u8>(input)
            .collect::<Result<Vec<_>>>()
            .unwrap(),
        [1, 2]
    );
    for input in ["---\n...\n", "...\n---\n...\n... # done\n"] {
        assert_eq!(
            yaml::stream::<Option<u8>>(input)
                .collect::<Result<Vec<_>>>()
                .unwrap(),
            [None]
        );
    }
    assert!(yaml::stream::<Value>("...\n...").next().is_none());
    for input in ["... invalid", "... # ok\n... invalid", "...\n#\0"] {
        let mut docs = yaml::stream::<Value>(input);
        assert!(docs.next().unwrap().is_err());
        assert!(docs.next().is_none());
    }
}

#[test]
fn document_prefix_after_directives_and_inside_a_multiline_quote() {
    let input = "%YAML 1.2\n--- one\n\u{feff}--- \"two\n\u{feff}--- three\"\n\u{feff}--- four";
    assert_eq!(
        yaml::stream::<String>(input)
            .collect::<Result<Vec<_>>>()
            .unwrap(),
        ["one", "two \u{feff}--- three", "four"]
    );
}
