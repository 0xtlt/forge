#![cfg(feature = "json")]
//! Run the same suite against both registered helper attributes.
use forge_std::{json, CompactStr, Deserialize, Deserializer, Result, Serialize, Serializer};
use std::collections::{BTreeMap, HashMap};

fn seven() -> u8 {
    7
}

mod counter {
    use super::*;
    #[derive(Debug, PartialEq)]
    pub struct Count(pub u8);
    pub fn serialize<S: Serializer>(n: &Count, out: &mut S) -> Result<()> {
        out.unsigned(u128::from(n.0) + 1)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(input: &mut D) -> Result<Count> {
        let n = u8::deserialize(input)?;
        Ok(Count(
            n.checked_sub(1)
                .ok_or_else(|| input.error("count underflow"))?,
        ))
    }
}

macro_rules! rename_case {
    ($attr:ident,$rule:tt,$field:literal,$variant:literal) => {{
        #[derive(Serialize, Deserialize, PartialEq, Debug)]
        #[$attr(rename_all=$rule, rename_all_fields=$rule)]
        enum Example {
            HelloWorld { full_name: u8 },
        }
        let case = Example::HelloWorld { full_name: 7 };
        let text = json::to_string(&case).unwrap();
        assert_eq!(text, format!("{{\"{}\":{{\"{}\":7}}}}", $variant, $field));
        assert_eq!(json::from_str::<Example>(&text).unwrap(), case);
    }};
}

macro_rules! attributes {
    ($attr:ident,$suite:ident) => {
        mod $suite {
            use super::*;
            #[test]
            fn cases() {
                rename_case!($attr, "lowercase", "full_name", "helloworld");
                rename_case!($attr, "UPPERCASE", "FULL_NAME", "HELLOWORLD");
                rename_case!($attr, "PascalCase", "FullName", "HelloWorld");
                rename_case!($attr, "camelCase", "fullName", "helloWorld");
                rename_case!($attr, "snake_case", "full_name", "hello_world");
                rename_case!($attr, "SCREAMING_SNAKE_CASE", "FULL_NAME", "HELLO_WORLD");
                rename_case!($attr, "kebab-case", "full-name", "hello-world");
                rename_case!($attr, "SCREAMING-KEBAB-CASE", "FULL-NAME", "HELLO-WORLD");
            }

            #[derive(Serialize, Deserialize, Debug, PartialEq)]
            #[$attr(rename_all = "camelCase")]
            struct User {
                #[$attr(
                    rename(serialize = "out", deserialize = "in"),
                    alias = "input",
                    alias = "i"
                )]
                user_id: CompactStr,
                #[$attr(default = "seven")]
                attempts: u8,
                #[$attr(skip, default = "seven")]
                internal: u8,
                #[$attr(skip_serializing)]
                password: Option<String>,
                #[$attr(skip_deserializing, default = "seven")]
                local_only: u8,
                #[$attr(skip_serializing_if = "Option::is_none")]
                middle_name: Option<String>,
                #[$attr(default)]
                flags: Vec<bool>,
            }

            #[test]
            fn directions_aliases_defaults_and_skip() {
                for name in ["in", "input", "i"] {
                    let text =
                        format!(r#"{{"{name}":"12","localOnly":19,"password":"pw","internal":1}}"#);
                    let mut user: User = json::from_str(&text).unwrap();
                    assert_eq!(user.password.as_deref(), Some("pw"));
                    assert_eq!(user.internal, 7);
                    assert_eq!(
                        json::to_string(&user).unwrap(),
                        r#"{"out":"12","attempts":7,"localOnly":7,"flags":[]}"#
                    );
                    user.middle_name = Some("Ada".into());
                    assert!(json::to_string(&user)
                        .unwrap()
                        .contains(r#""middleName":"Ada""#));
                }
                assert!(json::from_str::<User>(r#"{"i":"1","input":"2"}"#).is_err());
                assert!(json::from_str::<User>(r#"{"out":"1"}"#).is_err());
            }

            #[derive(Serialize, Deserialize, Debug, PartialEq, Default)]
            #[$attr(default, deny_unknown_fields)]
            struct Profile {
                #[$attr(rename = "full name", alias = "name")]
                full_name: CompactStr,
                id: u8,
            }
            #[derive(Serialize, Deserialize, Debug, PartialEq)]
            #[$attr(default = "defaults")]
            struct Settings {
                a: u8,
                #[$attr(default = "seven")]
                b: u8,
                #[$attr(skip)]
                c: u8,
            }
            fn defaults() -> Settings {
                Settings { a: 1, b: 2, c: 3 }
            }

            #[test]
            fn container_defaults_and_strict_input() {
                assert_eq!(
                    json::from_str::<Settings>("{}").unwrap(),
                    Settings { a: 1, b: 7, c: 3 }
                );
                assert_eq!(json::from_str::<Profile>("{}").unwrap(), Profile::default());
                assert!(json::from_str::<Profile>(r#"{"name":"n","extra":3}"#).is_err());
                #[derive(Deserialize)]
                #[$attr(deny_unknown_fields)]
                struct Ordered {
                    id: CompactStr,
                }
                assert_eq!(json::from_str::<Ordered>(r#"{"id":"7"}"#).unwrap().id, "7");
                assert!(json::from_str::<Ordered>(r#"{"id":"7","other":false}"#).is_err());
            }

            #[derive(Serialize, Deserialize, Debug, PartialEq)]
            struct Flat<'a> {
                before: bool,
                #[$attr(flatten)]
                profile: Profile,
                #[$attr(flatten)]
                rest: BTreeMap<&'a str, u16>,
            }
            #[test]
            fn flatten_struct_and_maps() {
                let row: Flat =
                    json::from_str(r#"{"x":3,"name":"Ada","before":true,"id":1,"y":4}"#).unwrap();
                assert_eq!(row.profile.full_name, "Ada");
                assert_eq!(row.rest.len(), 2);
                assert_eq!(
                    json::to_string(&row).unwrap(),
                    r#"{"before":true,"full name":"Ada","id":1,"x":3,"y":4}"#
                );
                #[derive(Serialize, Deserialize)]
                struct OnlyMap {
                    #[$attr(flatten)]
                    rest: HashMap<CompactStr, bool>,
                }
                let row: OnlyMap = json::from_str(r#"{"status":true}"#).unwrap();
                assert!(row.rest["status"]);
                assert_eq!(json::to_string(&row).unwrap(), r#"{"status":true}"#);
                assert!(json::from_str::<OnlyMap>(r#"{"x":true,"x":false}"#).is_err());
                #[derive(Serialize, Deserialize)]
                #[$attr(deny_unknown_fields)]
                struct Strict {
                    #[$attr(flatten)]
                    profile: Option<Profile>,
                }
                assert_eq!(json::to_string(&Strict { profile: None }).unwrap(), "{}");
                assert!(json::from_str::<Strict>(r#"{"other":1}"#).is_err());
                assert!(json::from_str::<Strict>("{}").unwrap().profile.is_none());
            }

            #[test]
            fn flattened_maps_receive_only_residual_keys_in_either_order() {
                type Rest = BTreeMap<String, u32>;
                #[derive(Serialize, Deserialize, Default)]
                #[$attr(default)]
                struct Base<T> {
                    value: T,
                }
                #[derive(Serialize, Deserialize)]
                struct Row {
                    #[$attr(flatten)]
                    extra: Option<Rest>,
                    #[$attr(flatten, default)]
                    options: Base<String>,
                }
                let row: Row = json::from_str(r#"{"value":"kept","other":9}"#).unwrap();
                assert_eq!(row.options.value, "kept");
                assert_eq!(row.extra.as_ref().unwrap()["other"], 9);
                assert_eq!(
                    json::to_string(&row).unwrap(),
                    r#"{"other":9,"value":"kept"}"#
                );
                let row: Row = json::from_str("{}").unwrap();
                assert!(row.extra.is_none());
                assert!(row.options.value.is_empty());
                assert_eq!(json::from_str::<Base<u32>>("{}").unwrap().value, 0);
            }

            #[derive(Serialize, Deserialize, Debug, PartialEq)]
            #[$attr(transparent)]
            struct Id(CompactStr);
            #[derive(Serialize, Deserialize, Debug, PartialEq)]
            #[$attr(transparent)]
            struct Wrapper {
                data: Id,
            }
            #[derive(Serialize, Deserialize, Debug, PartialEq)]
            struct Custom {
                #[$attr(with = "counter")]
                a: counter::Count,
                #[$attr(
                    serialize_with = "counter::serialize",
                    deserialize_with = "counter::deserialize"
                )]
                b: counter::Count,
                wrapper: Wrapper,
            }
            #[test]
            fn transparent_and_hooks_without_field_traits() {
                let s = r#"{"a":3,"b":4,"wrapper":"wrapped"}"#;
                let x: Custom = json::from_str(s).unwrap();
                assert_eq!((x.a.0, x.b.0), (2, 3));
                assert_eq!(json::to_string(&x).unwrap(), s);
                assert!(json::from_str::<Custom>(r#"{"a":0,"b":4,"wrapper":"x"}"#).is_err());
            }

            #[derive(Serialize, Deserialize, Debug, PartialEq)]
            #[$attr(tag = "type", content = "value", deny_unknown_fields)]
            enum Adj {
                #[$attr(
                    rename(serialize = "send", deserialize = "receive"),
                    alias = "rx",
                    alias = "read"
                )]
                Msg(Id),
                #[$attr(rename = "moved")]
                Move(i32, i32),
                #[$attr(rename_all = "kebab-case")]
                Row { first_name: String },
                #[$attr(skip)]
                Hidden,
                #[$attr(skip_serializing)]
                Read,
                #[$attr(skip_deserializing)]
                Write,
                #[$attr(with = "counter")]
                Wrapped(counter::Count),
            }
            #[test]
            fn variants_and_adjacent_tag() {
                for name in ["rx", "read", "receive"] {
                    let text = format!(r#"{{"value":"ok","type":"{name}"}}"#);
                    let msg: Adj = json::from_str(&text).unwrap();
                    assert_eq!(
                        json::to_string(&msg).unwrap(),
                        r#"{"type":"send","value":"ok"}"#
                    );
                }
                for text in [
                    r#"{"type":"moved","value":[1,2]}"#,
                    r#"{"type":"Row","value":{"first-name":"X"}}"#,
                    r#"{"type":"Wrapped","value":2}"#,
                ] {
                    assert_eq!(
                        json::to_string(&json::from_str::<Adj>(text).unwrap()).unwrap(),
                        text
                    );
                }
                assert!(json::to_string(&Adj::Hidden).is_err());
                assert!(json::to_string(&Adj::Read).is_err());
                assert_eq!(
                    json::from_str::<Adj>(r#"{"type":"Read"}"#).unwrap(),
                    Adj::Read
                );
                assert_eq!(json::to_string(&Adj::Write).unwrap(), r#"{"type":"Write"}"#);
                for bad in [
                    r#"{"type":"Hidden"}"#,
                    r#"{"type":"Write"}"#,
                    r#"{"type":"Read","x":0}"#,
                    r#"{"type":"Read","value":1}"#,
                ] {
                    assert!(json::from_str::<Adj>(bad).is_err());
                }
            }

            #[derive(Serialize, Deserialize, Debug, PartialEq)]
            #[$attr(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
            enum Internal {
                Unit,
                ReloadConfig { path: CompactStr },
                User(Profile),
            }
            #[derive(Serialize, Deserialize, Debug, PartialEq)]
            #[$attr(untagged, deny_unknown_fields)]
            enum Any<'a> {
                Number(i32),
                Text(&'a str),
                Pair(u8, u8),
                Point { x: bool },
                Empty,
            }
            #[test]
            fn internal_and_untagged() {
                for s in [
                    r#"{"kind":"unit"}"#,
                    r#"{"kind":"reload_config","path":"a"}"#,
                    r#"{"kind":"user","full name":"a","id":2}"#,
                ] {
                    assert_eq!(
                        json::to_string(&json::from_str::<Internal>(s).unwrap()).unwrap(),
                        s
                    );
                }
                assert!(json::from_str::<Internal>(r#"{"kind":"unit","x":2}"#).is_err());
                for s in [r#""hello""#, "42", "[2,3]", r#"{"x":true}"#, "null"] {
                    assert_eq!(
                        json::to_string(&json::from_str::<Any>(s).unwrap()).unwrap(),
                        s
                    );
                }
                assert!(json::from_str::<Any>("false").is_err());
            }
        }
    };
}
attributes!(forge, official);
attributes!(serde, compat);

#[test]
fn separate_derives_and_generics() {
    #[derive(Serialize)]
    struct Output<'a> {
        label: &'a str,
    }
    #[derive(Deserialize)]
    #[serde(bound = "", expecting = "a label")]
    struct Input<'a> {
        #[serde(borrow)]
        label: &'a str,
    }
    let s = json::to_string(&Output { label: "word" }).unwrap();
    let input: Input = json::from_str(&s).unwrap();
    assert_eq!(input.label, "word");
    assert!(s.as_bytes().as_ptr_range().contains(&input.label.as_ptr()));
    #[derive(Serialize, Deserialize, Debug, PartialEq)]
    struct Generic<T: Clone, const N: usize>
    where
        T: PartialEq,
    {
        values: [T; N],
    }
    let g: Generic<u16, 2> = json::from_str(r#"{"values":[1,2]}"#).unwrap();
    assert_eq!(g.values, [1, 2]);
    assert_eq!(json::to_string(&g).unwrap(), r#"{"values":[1,2]}"#);
}

#[test]
fn enum_recursion_is_bounded_even_without_input_progress() {
    #[derive(Deserialize)]
    #[forge(untagged)]
    enum Retry {
        Again(Box<Retry>),
        Value(u32),
    }
    let x = json::from_str::<Retry>("7").unwrap();
    let mut x = &x;
    while let Retry::Again(next) = x {
        x = next;
    }
    assert!(matches!(x, Retry::Value(7)));
}

#[test]
fn recursive_flatten_stops_at_unknown_keys() {
    #[derive(Deserialize)]
    struct Node {
        id: u8,
        #[forge(flatten)]
        next: Option<Box<Node>>,
    }
    #[derive(Deserialize)]
    #[forge(deny_unknown_fields)]
    struct Strict {
        #[forge(flatten)]
        next: Option<Box<Indirect>>,
    }
    #[derive(Deserialize)]
    struct Indirect {
        #[forge(flatten)]
        next: Option<Box<Strict>>,
    }
    #[derive(Deserialize)]
    struct Nested {
        next: Option<Box<Nested>>,
    }
    #[derive(Deserialize)]
    struct Required {
        #[forge(flatten)]
        _next: Box<Required>,
    }
    assert!(
        matches!(json::from_str::<Required>("{}"), Err(e) if e.message == "flatten limit exceeded")
    );
    let node: Node = json::from_str(r#"{"id":1,"extra":2}"#).unwrap();
    assert_eq!(node.id, 1);
    assert!(node.next.is_none());
    assert!(json::from_str::<Strict>(r#"{"extra":2}"#).is_err());
    assert!(json::from_str::<Strict>("{}").unwrap().next.is_none());
    assert!(json::from_str::<Indirect>("{}").unwrap().next.is_none());
    let nested: Nested = json::from_str(r#"{"next":{}}"#).unwrap();
    assert!(nested.next.unwrap().next.is_none());
}

#[test]
fn internal_newtype_honors_field_omission() {
    #[derive(Serialize)]
    struct Payload {
        note: u8,
    }
    fn omit(value: &Payload) -> bool {
        value.note == 0
    }
    #[derive(Serialize)]
    #[forge(tag = "kind")]
    enum Event {
        Send(#[forge(skip_serializing_if = "omit")] Payload),
        Copy(#[serde(skip_serializing_if = "omit")] Payload),
        Hide(#[forge(skip_serializing)] ()),
        Drop(#[serde(skip_serializing)] ()),
    }
    for (event, expected) in [
        (Event::Hide(()), r#"{"kind":"Hide"}"#),
        (Event::Drop(()), r#"{"kind":"Drop"}"#),
        (Event::Send(Payload { note: 0 }), r#"{"kind":"Send"}"#),
        (Event::Copy(Payload { note: 0 }), r#"{"kind":"Copy"}"#),
        (
            Event::Send(Payload { note: 1 }),
            r#"{"kind":"Send","note":1}"#,
        ),
    ] {
        assert_eq!(json::to_string(&event).unwrap(), expected);
    }
}

#[test]
fn flattened_fields_must_have_distinct_wire_names() {
    type Extra = BTreeMap<String, u8>;
    #[derive(Serialize)]
    struct Last {
        id: u8,
        #[forge(flatten)]
        extra: Extra,
    }
    #[derive(Serialize)]
    struct First {
        #[forge(flatten)]
        extra: Extra,
        #[serde(rename = "id")]
        number: u8,
    }
    #[derive(Serialize)]
    #[forge(tag = "kind")]
    enum Event {
        Send(Extra),
        Post {
            #[forge(flatten)]
            extra: Extra,
        },
    }
    let extra = Extra::from([("id".into(), 2)]);
    let row = Last {
        id: 1,
        extra: extra.clone(),
    };
    assert_eq!(
        json::to_string(&row).unwrap_err().message,
        "duplicate serialized field"
    );
    #[cfg(feature = "yaml")]
    assert!(forge_std::yaml::to_string(&row).is_err());
    #[cfg(feature = "toml")]
    assert!(forge_std::toml::to_string(&row).is_err());
    assert!(json::to_string(&First { extra, number: 1 }).is_err());
    let extra = Extra::from([("kind".into(), 2)]);
    assert!(json::to_string(&Event::Send(extra.clone())).is_err());
    assert!(json::to_string(&Event::Post { extra }).is_err());
    #[derive(Serialize)]
    struct Pair {
        #[forge(flatten)]
        left: Extra,
        #[forge(flatten)]
        right: Extra,
    }
    let left = Extra::from([("id".into(), 1)]);
    assert!(json::to_string(&Pair {
        left: left.clone(),
        right: left
    })
    .is_err());
    #[derive(Serialize)]
    struct Outer {
        id: u8,
        #[forge(flatten)]
        inner: Last,
    }
    assert!(json::to_string(&Outer {
        id: 1,
        inner: Last {
            id: 2,
            extra: Extra::new()
        }
    })
    .is_err());
}

#[test]
fn derive_names_do_not_shadow_caller_names() {
    enum Local {
        Some,
        None,
        Ok,
        Err,
    }
    use Local::*;
    let _ = (Some, None, Ok, Err);
    #[derive(Serialize, Deserialize)]
    struct Row<'__forge_de, __D, __S> {
        label: &'__forge_de str,
        data: __D,
        size: __S,
    }
    let s = r#"{"label":"ok","data":1,"size":2}"#;
    let row: Row<u8, u8> = json::from_str(s).unwrap();
    assert_eq!(json::to_string(&row).unwrap(), s);
}

#[test]
fn public_tuple_field_retains_its_type() {
    #[derive(Serialize, Deserialize)]
    struct Pair(pub (u8, u8));
    let pair: Pair = json::from_str("[1,2]").unwrap();
    assert_eq!(pair.0, (1, 2));
    assert_eq!(json::to_string(&pair).unwrap(), "[1,2]");
    #[derive(Deserialize)]
    struct Restricted(pub(crate) (u8, u8));
    assert_eq!(json::from_str::<Restricted>("[1,2]").unwrap().0, pair.0);
}

#[test]
fn independent_flattened_rows_do_not_exhaust_the_recursion_limit() {
    #[derive(Deserialize)]
    struct Root {
        #[forge(flatten)]
        group: Group,
    }
    #[derive(Deserialize)]
    struct Group {
        rows: Vec<Row>,
    }
    #[derive(Deserialize)]
    struct Row {
        #[forge(flatten)]
        item: Item,
    }
    #[derive(Deserialize)]
    struct Item {
        id: u8,
    }
    for count in [4095, 4096, 4097] {
        let rows = vec![r#"{"id":1}"#; count].join(",");
        let input = format!(r#"{{"rows":[{rows}]}}"#);
        for group in [
            json::from_str::<Group>(&input).unwrap(),
            json::from_str::<Root>(&input).unwrap().group,
        ] {
            assert_eq!(group.rows.len(), count);
            assert!(group.rows.iter().all(|row| row.item.id == 1));
        }
    }
}
