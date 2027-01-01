#![cfg(feature = "derive")]
use forge_json::{from_str, to_string, CompactStr, ForgeJson};
use std::{borrow::Cow, collections::BTreeMap};

#[derive(ForgeJson, Debug, PartialEq)]
struct Event<'a> {
    pub id: CompactStr,
    pub(crate) r#type: &'a str,
    #[forge(rename = "when")]
    created_at: Cow<'a, str>,
    optional: Option<Box<u8>>,
    #[forge(default)]
    tags: BTreeMap<String, Vec<i32>>,
    #[forge(skip)]
    local: u8,
}

#[test]
fn fields() {
    let text = r#"{"unknown":{"nested":[{},null,"\ud83d\ude80",1e1000]},"type":"push","when":"\u20ac","id":"7","local":64}"#;
    let event: Event = from_str(text).unwrap();
    assert_eq!(event.id, "7");
    assert_eq!(event.r#type, "push");
    assert_eq!(event.local, 0);
    assert!(event.tags.is_empty());
    assert!(event.optional.is_none());
    assert!(matches!(event.created_at, Cow::Owned(_)));
    assert_eq!(
        to_string(&event).unwrap(),
        r#"{"id":"7","type":"push","when":"€","optional":null,"tags":{}}"#
    );
    let escaped: Event = from_str(r#"{"i\u0064":"8","when":"now","type":"x"}"#).unwrap();
    assert_eq!(escaped.id, "8");
    for extra in [
        r#""id":"9""#,
        r#""\u0069d":"9""#,
        r#""optional":null,"optional":null"#,
        r#""bad":[1,]"#,
        r#""bad":{"k":01}"#,
        r#""bad":"\udfff""#,
        r#""bad":false1"#,
    ] {
        let bad = format!(r#"{{"id":"7","when":"now","type":"x",{extra}}}"#);
        assert!(from_str::<Event>(&bad).is_err(), "{bad}");
    }
    assert!(from_str::<Event>(r#"{"id":"7"}"#)
        .unwrap_err()
        .message
        .contains("type"));
    assert!(from_str::<Event>(r#"{"id":"7","type":"x","when":"now",}"#).is_err());
}

#[derive(ForgeJson, Debug, PartialEq)]
struct Collide {
    start: u8,
    stars: u8,
    #[forge(rename = "\"\n@CTOR@")]
    quoted: u8,
}

#[test]
fn collisions_and_renames() {
    let s = r#"{"start":1,"stars":2,"\"\n@CTOR@":3}"#;
    let x: Collide = from_str(s).unwrap();
    assert_eq!(to_string(&x).unwrap(), s);
    assert!(from_str::<Collide>(r#"{"start":1,"stare":2,"\"\n@CTOR@":3}"#).is_err());
}

#[derive(ForgeJson, Debug, PartialEq)]
enum External<'a> {
    #[forge(rename = "ok")]
    Unit,
    Single(u32),
    Pair(&'a str, i8),
    Struct {
        r#type: &'a str,
        #[forge(default)]
        n: u8,
    },
}

#[derive(ForgeJson, Debug, PartialEq)]
#[forge(tag = "kind", content = "data")]
enum Adjacent {
    Unit,
    Item(String),
    Pos(i32, i32),
    Obj { x: bool },
}

#[derive(ForgeJson, Debug, PartialEq)]
#[forge(tag = "kind")]
enum Internal {
    Ready,
    #[forge(rename = "data")]
    Data {
        name: CompactStr,
        #[forge(skip)]
        code: i32,
    },
}

#[test]
fn enums() {
    for text in [
        r#""ok""#,
        r#"{"Single":2}"#,
        r#"{"Pair":["a",-1]}"#,
        r#"{"Struct":{"type":"z","n":7}}"#,
    ] {
        let decoded: External = from_str(text).unwrap();
        assert_eq!(to_string(&decoded).unwrap(), text);
    }
    for text in [
        r#"{"kind":"Unit"}"#,
        r#"{"kind":"Item","data":"x"}"#,
        r#"{"kind":"Pos","data":[1,2]}"#,
        r#"{"kind":"Obj","data":{"x":true}}"#,
    ] {
        let decoded: Adjacent = from_str(text).unwrap();
        assert_eq!(to_string(&decoded).unwrap(), text);
    }
    let input = r#"[{"data":"a","kind":"Item","extra":0},{"kind":"Unit"}]"#;
    let decoded: Vec<Adjacent> = from_str(input).unwrap();
    assert_eq!(decoded, [Adjacent::Item("a".into()), Adjacent::Unit]);
    for text in [r#"{"kind":"Ready"}"#, r#"{"kind":"data","name":"x"}"#] {
        assert_eq!(
            to_string(&from_str::<Internal>(text).unwrap()).unwrap(),
            text
        );
    }
    let d: Internal = from_str(r#"{"name":"x","kind":"data"}"#).unwrap();
    assert_eq!(
        d,
        Internal::Data {
            name: "x".into(),
            code: 0
        }
    );
    for text in [
        r#""Single""#,
        r#"{"ok":null}"#,
        r#"{"Single":1,"Single":2}"#,
        r#"{"Pair":[]}"#,
        r#""bad""#,
        r#"{"Pair":["x",2,3]}"#,
    ] {
        assert!(from_str::<External>(text).is_err(), "{text}");
    }
    for text in [
        r#"{"kind":"Item"}"#,
        r#"{"kind":"Unit","data":null}"#,
        r#"{"kind":"Unit","kind":"Unit"}"#,
        r#"{"kind":"Item","data":"a","data":"b"}"#,
        r#"{}"#,
    ] {
        assert!(from_str::<Adjacent>(text).is_err(), "{text}");
    }
}

#[derive(ForgeJson, Debug, PartialEq)]
struct Wrapper<T>(T);

#[derive(ForgeJson, Debug, PartialEq)]
struct Generic<'a, T> {
    value: T,
    desc: &'a str,
}

#[derive(ForgeJson, Debug, PartialEq)]
struct Node {
    child: Option<Box<Node>>,
}

#[test]
fn generic_and_recursive() {
    let s = r#"{"value":6,"desc":"abc"}"#;
    let g: Generic<Wrapper<u16>> = from_str(s).unwrap();
    assert_eq!(to_string(&g).unwrap(), s);
    let s = r#"{"child":{"child":null}}"#;
    assert_eq!(to_string(&from_str::<Node>(s).unwrap()).unwrap(), s);
    let too_deep = format!("{}null{}", r#"{"child":"#.repeat(130), "}".repeat(130));
    assert!(from_str::<Node>(&too_deep).is_err());
}
