//! Source distribution must also work outside the Forge wrapper.
use std::fs;
use std::path::PathBuf;
use std::process::Command;

struct App(PathBuf);
impl Drop for App {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl App {
    fn new(name: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("forge-std-test-{}-{name}", std::process::id()));
        fs::create_dir(&path).unwrap();
        let app = Self(path);
        fs::create_dir(app.0.join("src")).unwrap();
        fs::write(
            app.0.join("Cargo.toml"),
            "[package]\nname='app'\nversion='0.1.0'\nedition='2021'\n[workspace]\n",
        )
        .unwrap();
        fs::write(
            app.0.join("src/main.rs"),
            r##"
use forge_std::json::{self, CompactStr, ForgeJson};
#[derive(ForgeJson)]
struct Msg<'a> { id: CompactStr, r#type: &'a str }
fn main() {
    let s = r#"{"id":"7","type":"test"}"#;
    let value: Msg = json::from_str(s).unwrap();
    assert_eq!(json::to_string(&value).unwrap(), s);
}
"##,
        )
        .unwrap();
        app
    }
    fn cmd(&self, exe: &str) -> Command {
        let mut c = Command::new(exe);
        c.current_dir(&self.0)
            .env("CARGO_NET_OFFLINE", "true")
            .env("CARGO_TARGET_DIR", self.0.join("target"))
            .env("FORGE_HOME", self.0.join("home"));
        c
    }
    fn add(&self) -> bool {
        self.cmd(env!("CARGO_BIN_EXE_forge"))
            .args(["std", "add", "json"])
            .status()
            .unwrap()
            .success()
    }
}

#[test]
fn runs_with_unmodified_cargo_and_preserves_edits() {
    let app = App::new("cargo");
    assert!(app.add());
    let manifest = fs::read_to_string(app.0.join("Cargo.toml")).unwrap();
    assert!(manifest.contains("forge-libs/forge-std"));
    assert!(!manifest.contains(&app.0.to_string_lossy()[..]));
    let lock = fs::read_to_string(app.0.join("Cargo.lock")).unwrap();
    assert!(!lock.contains("registry+"));
    let file = app.0.join("forge-libs/forge-std/src/lib.rs");
    let edited = format!("{}\n// local edit\n", fs::read_to_string(&file).unwrap());
    fs::write(&file, &edited).unwrap();
    assert!(app.add());
    assert_eq!(fs::read_to_string(file).unwrap(), edited);
    let status = app
        .cmd(env!("CARGO"))
        .args(["run", "--offline", "--locked"])
        .status()
        .unwrap();
    assert!(status.success());
}

#[test]
fn refuses_to_replace_an_existing_directory_or_dependency() {
    let app = App::new("conflict");
    let manifest = app.0.join("Cargo.toml");
    let before = fs::read_to_string(&manifest).unwrap();
    fs::create_dir(app.0.join("forge-libs")).unwrap();
    assert!(!app.add());
    assert_eq!(fs::read_to_string(&manifest).unwrap(), before);
    fs::remove_dir(app.0.join("forge-libs")).unwrap();
    fs::write(
        &manifest,
        format!("{before}[dependencies]\nforge-std='1'\n"),
    )
    .unwrap();
    assert!(!app.add());
    assert!(!app.0.join("forge-libs").exists());
    assert!(
        !app.cmd(env!("CARGO_BIN_EXE_forge"))
            .args(["std", "add", "bad"])
            .status()
            .unwrap()
            .success()
    );
}

#[test]
fn formats_are_opt_in_and_additive() {
    let app = App::new("features");
    let add = |modules: &[&str]| {
        assert!(
            app.cmd(env!("CARGO_BIN_EXE_forge"))
                .args(["std", "add"])
                .args(modules)
                .status()
                .unwrap()
                .success()
        );
    };
    let check = |formats: &[&str]| {
        let output = app
            .cmd(env!("CARGO"))
            .args(["tree", "--locked", "--offline"])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let tree = String::from_utf8(output.stdout).unwrap();
        for name in ["json", "yaml", "toml"] {
            assert_eq!(
                tree.contains(&format!("forge-{name} v")),
                formats.contains(&name),
                "{tree}"
            );
        }
        assert!(
            !tree.contains("syn v") && !tree.contains("quote v") && !tree.contains("proc-macro2 v")
        );
    };
    add(&["yaml"]);
    check(&["yaml"]);
    let file = app.0.join("forge-libs/forge-std/src/lib.rs");
    let edited = format!(
        "{}\n// preserved edit\n",
        fs::read_to_string(&file).unwrap()
    );
    fs::write(&file, &edited).unwrap();
    add(&["toml"]);
    check(&["yaml", "toml"]);
    add(&[]);
    check(&["json", "yaml", "toml"]);
    assert_eq!(fs::read_to_string(file).unwrap(), edited);
}

#[test]
fn all_formats_by_default() {
    let app = App::new("all");
    assert!(
        app.cmd(env!("CARGO_BIN_EXE_forge"))
            .args(["std", "add"])
            .status()
            .unwrap()
            .success()
    );
    fs::write(
        app.0.join("src/main.rs"),
        r##"
use forge_std::{Serialize,Deserialize,CompactStr,json,yaml,toml};
#[derive(Serialize,Deserialize)]
struct Message { name:CompactStr }
fn main(){
    let data:Message=toml::from_str("name='hello'").unwrap();
    let data:Message=yaml::from_str(&yaml::to_string(&data).unwrap()).unwrap();
    assert_eq!(json::to_string(&data).unwrap(),r#"{"name":"hello"}"#);
    let text = r#"{"name":"hello"}"#;
    let mut rows = json::stream_reader::<Message, _>(text.as_bytes());
    assert_eq!(rows.next().unwrap().unwrap().name.as_str(), "hello");
    let mut docs = yaml::stream::<&str>("--- first\n--- second");
    assert_eq!(docs.nth(1).unwrap().unwrap(), "second");
    let doc = json::from_str::<json::Value>(text).unwrap();
    assert_eq!(doc["name"].as_str(), Some("hello"));
    let name: json::RawValue = json::get(text, "name").unwrap().unwrap();
    assert_eq!(name.as_str(), r#""hello""#);
    assert_eq!(yaml::get("name: hello", "name").unwrap().unwrap().as_str(), Some("hello"));
    assert_eq!(toml::get("name='hello'", "name").unwrap().unwrap().as_str(), Some("hello"));
}
"##,
    )
    .unwrap();
    assert!(
        app.cmd(env!("CARGO"))
            .args(["run", "--offline", "--locked"])
            .status()
            .unwrap()
            .success()
    );
    for args in [
        vec!["add", "--release"],
        vec!["warm", "other"],
        vec!["warm", "--release", "--release"],
    ] {
        assert_eq!(
            app.cmd(env!("CARGO_BIN_EXE_forge"))
                .arg("std")
                .args(args)
                .status()
                .unwrap()
                .code(),
            Some(2)
        );
    }
}
