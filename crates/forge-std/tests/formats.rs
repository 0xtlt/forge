#![cfg(all(feature = "json", feature = "toml", feature = "yaml"))]
use forge_std::{json, toml, yaml, CompactStr, Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

#[derive(Serialize, Deserialize, Debug, PartialEq)]
#[forge(rename_all = "camelCase", deny_unknown_fields)]
struct Manifest {
    app_name: CompactStr,
    features: Vec<Feature>,
    limits: BTreeMap<CompactStr, u16>,
    aliases: HashMap<CompactStr, String>,
    description: Option<String>,
    mode: Mode,
    path: Path,
    shape: Shape,
}

#[derive(Serialize, Deserialize, Debug, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Feature {
    Switch { enabled: bool },
    Retry { count: u8 },
    Trace,
}

#[derive(Serialize, Deserialize, Debug, PartialEq)]
#[forge(tag = "op", content = "args", rename_all = "kebab-case")]
enum Mode {
    CustomConfig(CompactStr, u32),
    Default,
}

#[derive(Serialize, Deserialize, Debug, PartialEq)]
#[forge(transparent)]
struct Path(CompactStr);

#[derive(Serialize, Deserialize, Debug, PartialEq)]
#[forge(untagged)]
enum Shape {
    Size(u16),
    Label(String),
}

#[test]
fn one_schema_three_wire_formats() {
    let config = r#"
appName = "demo"
path = 'src/main.rs'
shape = 4
mode = { op="custom-config", args=["loud", 7] }
limits = { workers=2 }
aliases.dev = "localhost"
[[features]]
type = "switch"
enabled = true
[[features]]
type = "retry"
count = 3
[[features]]
type = "trace"
"#;
    let m: Manifest = toml::from_str(config).unwrap();
    assert!(m.description.is_none());
    assert_eq!(m.app_name, "demo");
    assert_eq!(m.mode, Mode::CustomConfig("loud".into(), 7));
    assert_eq!(m.features[1], Feature::Retry { count: 3 });
    assert_eq!(m.limits["workers"], 2);
    let s = yaml::to_string(&m).unwrap();
    assert_eq!(yaml::from_slice::<Manifest>(s.as_bytes()).unwrap(), m);
    assert_eq!(
        json::from_slice::<Manifest>(&json::to_vec(&m).unwrap()).unwrap(),
        m
    );
    let out = toml::to_string(&m).unwrap();
    assert!(!out.contains("description"));
    assert_eq!(toml::from_str::<Manifest>(&out).unwrap(), m);
    let mut m = m;
    m.description = Some("release #1\nnext".into());
    assert_eq!(
        toml::from_slice::<Manifest>(&toml::to_vec(&m).unwrap()).unwrap(),
        m
    );
}

#[derive(Serialize, Deserialize, Debug, PartialEq)]
struct Nested {
    id: u32,
    #[forge(flatten)]
    extra: Extra,
}
#[derive(Serialize, Deserialize, Debug, PartialEq)]
struct Extra {
    name: CompactStr,
    #[serde(default)]
    enabled: bool,
}

#[test]
fn flatten_defaults_and_unknown_fields() {
    let n: Nested = yaml::from_str("id: 42\nname: X\n").unwrap();
    assert_eq!(n.extra.name, "X");
    assert!(!n.extra.enabled);
    assert_eq!(
        toml::from_str::<Nested>(&toml::to_string(&n).unwrap()).unwrap(),
        n
    );
    assert_eq!(
        json::from_str::<Nested>(&json::to_string(&n).unwrap()).unwrap(),
        n
    );
    assert!(yaml::from_str::<Manifest>("extra: 1")
        .unwrap_err()
        .message
        .contains("unknown"));
    assert!(toml::from_str::<Manifest>("extra = 1")
        .unwrap_err()
        .message
        .contains("unknown"));
}

#[test]
fn borrowed_fields_and_absent_map_entries() {
    #[derive(Serialize, Deserialize)]
    struct App<'a> {
        name: &'a str,
        hosts: BTreeMap<&'a str, Option<u16>>,
    }
    let app = App {
        name: "app",
        hosts: BTreeMap::from([("dev", Some(80)), ("test", None)]),
    };
    let text = toml::to_string(&app).unwrap();
    assert!(!text.contains("test"));
    let v: App = toml::from_str(&text).unwrap();
    assert_eq!(v.name, "app");
    assert_eq!(v.hosts.len(), 1);
    let text = yaml::to_string(&app).unwrap();
    let v: App = yaml::from_str(&text).unwrap();
    assert_eq!(v.hosts, app.hosts);
}

#[test]
fn dynamic_numbers_and_borrowed_values() {
    use forge_std::{Data, Value};
    #[derive(Serialize, Deserialize)]
    struct Payload<'a> {
        field: Value<'a>,
    }
    let source =
        r#"{"field":[-0,1e1000,42.0000,12345678901234567890123456789012345678901234567890]}"#;
    let payload: Payload = json::from_str(source).unwrap();
    assert_eq!(json::to_string(&payload).unwrap(), source);
    assert!(json::to_string_pretty(&payload).unwrap().contains("1e1000"));
    let invalid = Value::new(0, Data::Number("1,\"injected\":true".into()));
    assert!(json::to_string(&invalid).is_err());
    let yaml: Value = yaml::from_str("[.5, 001, +2, 0x10, -1.]").unwrap();
    assert_eq!(json::to_string(&yaml).unwrap(), "[0.5,1,2,16,-1.0]");
    let too_large: Value = json::from_str(r#"{"n":1e1000}"#).unwrap();
    assert!(toml::to_string(&too_large).is_err());
}
