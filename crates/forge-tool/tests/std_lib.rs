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
    fn add(&self, modules: &[&str]) -> bool {
        self.cmd(env!("CARGO_BIN_EXE_forge"))
            .args(["std", "add"])
            .args(modules)
            .status()
            .unwrap()
            .success()
    }

    fn check_modules(&self, modules: &[&str]) {
        let output = self
            .cmd(env!("CARGO"))
            .args([
                "tree",
                "--locked",
                "--offline",
                "--prefix",
                "none",
                "--format",
                "{p}|{f}",
            ])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let tree = String::from_utf8(output.stdout).unwrap();
        for name in ["json", "yaml", "toml", "hash", "time", "log", "regex"] {
            assert_eq!(
                tree.contains(&format!("forge-{name} v")),
                modules.contains(&name),
                "{tree}"
            );
        }
        let hardened = modules.contains(&"alloc-hardened");
        let allocator = (hardened || modules.contains(&"alloc")).then_some(hardened);
        for name in ["forge-allocator-core", "forge-allocator-os", "forge-allocator-abi"] {
            let present = tree
                .lines()
                .find(|line| line.starts_with(&format!("{name} v")))
                .map(|line| line.split_once('|').unwrap().1.contains("hardened"));
            assert_eq!(present, allocator, "{tree}");
        }
        assert!(
            !tree.contains("syn v") && !tree.contains("quote v") && !tree.contains("proc-macro2 v")
        );
    }
}

#[test]
fn runs_with_unmodified_cargo_and_preserves_edits() {
    let app = App::new("cargo");
    assert!(app.add(&["json"]));
    let manifest = fs::read_to_string(app.0.join("Cargo.toml")).unwrap();
    assert!(manifest.contains("forge-libs/forge-std"));
    assert!(!manifest.contains(&app.0.to_string_lossy()[..]));
    let lock = fs::read_to_string(app.0.join("Cargo.lock")).unwrap();
    assert!(!lock.contains("registry+"));
    let file = app.0.join("forge-libs/forge-std/src/lib.rs");
    let edited = format!("{}\n// local edit\n", fs::read_to_string(&file).unwrap());
    fs::write(&file, &edited).unwrap();
    assert!(app.add(&["json"]));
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
    assert!(!app.add(&["json"]));
    assert_eq!(fs::read_to_string(&manifest).unwrap(), before);
    fs::remove_dir(app.0.join("forge-libs")).unwrap();
    fs::write(
        &manifest,
        format!("{before}[dependencies]\nforge-std='1'\n"),
    )
    .unwrap();
    assert!(!app.add(&["json"]));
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
    assert!(app.add(&["yaml"]));
    app.check_modules(&["yaml"]);
    let file = app.0.join("forge-libs/forge-std/src/lib.rs");
    let edited = format!(
        "{}\n// preserved edit\n",
        fs::read_to_string(&file).unwrap()
    );
    fs::write(&file, &edited).unwrap();
    assert!(app.add(&["toml"]));
    app.check_modules(&["yaml", "toml"]);
    assert!(app.add(&[]));
    app.check_modules(&["json", "yaml", "toml"]);
    assert!(app.add(&["alloc"]));
    app.check_modules(&["json", "yaml", "toml", "alloc"]);
    assert!(app.add(&["alloc-hardened"]));
    app.check_modules(&["json", "yaml", "toml", "alloc-hardened"]);
    assert_eq!(fs::read_to_string(file).unwrap(), edited);
}

#[test]
fn allocator_runs_on_stock_cargo_and_stays_opt_in() {
    let app = App::new("alloc");
    assert!(app.add(&["alloc-hardened", "alloc-hardened"]));
    app.check_modules(&["alloc-hardened"]);
    let libs = app.0.join("forge-libs");
    for name in ["forge-allocator-core", "forge-allocator-os", "forge-allocator-abi"] {
        let dir = libs.join(name);
        assert!(dir.join("src/lib.rs").is_file());
        for excluded in ["tests", "benches", "include", "zig-sdk.sh", "target"] {
            assert!(!dir.join(excluded).exists());
        }
    }
    let manifest = fs::read_to_string(app.0.join("Cargo.toml")).unwrap();
    assert!(app.add(&["alloc"]));
    assert_eq!(
        fs::read_to_string(app.0.join("Cargo.toml")).unwrap(),
        manifest
    );
    fs::write(
        app.0.join("src/main.rs"),
        r#"
use forge_std::alloc::ForgeAlloc;
#[global_allocator]
static GLOBAL: ForgeAlloc = ForgeAlloc::new();
fn main() {
    let data: Vec<u64> = (0..1000).collect();
    assert_eq!(std::thread::spawn(move || data.iter().sum::<u64>()).join().unwrap(), 499_500);
}
"#,
    )
    .unwrap();
    assert!(
        app.cmd(env!("CARGO"))
            .args(["run", "--offline", "--locked"])
            .status()
            .unwrap()
            .success()
    );
    assert!(app.add(&["json"]));
    app.check_modules(&["json", "alloc-hardened"]);
    assert!(app.add(&[]));
    app.check_modules(&["json", "yaml", "toml", "alloc-hardened"]);
}

#[test]
fn all_formats_by_default() {
    let app = App::new("all");
    assert!(app.add(&[]));
    app.check_modules(&["json", "yaml", "toml"]);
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

#[test]
fn hash_alone_is_standalone_and_additive() {
    let app = App::new("hash");
    assert!(app.add(&["hash", "hash"]));
    let lock = fs::read_to_string(app.0.join("Cargo.lock")).unwrap();
    assert!(lock.contains("forge-hash"));
    assert!(!lock.contains("registry+"));
    let tree = app
        .cmd(env!("CARGO"))
        .args(["tree", "--locked", "--offline"])
        .output()
        .unwrap();
    assert!(tree.status.success());
    let tree = String::from_utf8(tree.stdout).unwrap();
    for format in ["json", "yaml", "toml"] {
        assert!(!tree.contains(&format!("forge-{format} v")), "{tree}");
    }
    let file = app.0.join("forge-libs/forge-hash/src/lib.rs");
    let local = format!(
        "{}\n// local hash edit\n",
        fs::read_to_string(&file).unwrap()
    );
    fs::write(&file, &local).unwrap();
    fs::write(
        app.0.join("src/main.rs"),
        r#"
use forge_std::hash::{sha256, blake3, Blake3, HashMap};
fn main() {
    assert_eq!(sha256(b"abc").to_hex(),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    let mut map = HashMap::default();
    map.insert("key", blake3(b"abc"));
    assert_eq!(map["key"], Blake3::new().update(b"ab").update(b"c").finalize());
}
"#,
    )
    .unwrap();
    let run = || {
        assert!(
            app.cmd(env!("CARGO"))
                .args(["run", "--offline", "--locked"])
                .status()
                .unwrap()
                .success()
        );
    };
    run();
    assert!(app.add(&[]));
    assert_eq!(fs::read_to_string(file).unwrap(), local);
    run();
}

#[test]
fn warm_hash_does_not_install_sources() {
    let app = App::new("warm-hash");
    let manifest = app.0.join("Cargo.toml");
    let original = fs::read(&manifest).unwrap();
    for args in [vec!["warm", "hash"], vec!["warm", "--release", "hash"]] {
        assert!(
            app.cmd(env!("CARGO_BIN_EXE_forge"))
                .arg("std")
                .args(args)
                .status()
                .unwrap()
                .success()
        );
        assert_eq!(fs::read(&manifest).unwrap(), original);
        assert!(!app.0.join("Cargo.lock").exists());
        assert!(!app.0.join("forge-libs").exists());
    }
}

#[test]
fn time_and_log_work_offline_without_formats() {
    let app = App::new("time-log");
    for module in ["time", "log"] {
        assert!(
            app.cmd(env!("CARGO_BIN_EXE_forge"))
                .args(["std", "add", module])
                .status()
                .unwrap()
                .success()
        );
        let manifest =
            fs::read_to_string(app.0.join(format!("forge-libs/forge-{module}/Cargo.toml")))
                .unwrap();
        assert!(!manifest.contains(".workspace"));
        assert!(manifest.contains(env!("CARGO_PKG_LICENSE")));
        let output = app
            .cmd(env!("CARGO"))
            .args(["tree", "--offline", "--locked"])
            .output()
            .unwrap();
        assert!(output.status.success());
        let tree = String::from_utf8(output.stdout).unwrap();
        assert!(tree.contains("forge-time v"));
        assert_eq!(tree.contains("forge-log v"), module == "log");
        assert!(tree.contains("forge-serde-derive v"));
        for absent in ["forge-json v", "forge-yaml v", "forge-toml v"] {
            assert!(!tree.contains(absent), "{tree}");
        }
    }
    fs::write(
        app.0.join("src/main.rs"),
        r#"
use forge_std::{log, time};
fn main() {
    let ts = time::Timestamp::parse_rfc3339("2000-02-29T04:30:00+05:30").unwrap();
    assert_eq!(ts.format_rfc3339(), "2000-02-28T23:00:00Z");
    log::Logger::builder().format(log::Format::Json).filter("info").init().unwrap();
    log::info!("request", method = "GET", status = 200u16, latency_ms = 12);
}
"#,
    )
    .unwrap();
    let output = app
        .cmd(env!("CARGO"))
        .args(["run", "--quiet", "--offline", "--locked"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let event: serde_json::Value = serde_json::from_slice(&output.stderr).unwrap();
    assert!(event["timestamp"].as_str().unwrap().ends_with('Z'));
    assert_eq!(event["target"], "app");
    assert_eq!(event["fields"]["method"], "GET");
    assert_eq!(event["fields"]["status"], 200);
}

#[test]
fn regex_alone_works_in_an_unrelated_workspace() {
    let app = App::new("regex");
    assert!(app.add(&["regex"]));
    let manifest = fs::read_to_string(app.0.join("forge-libs/forge-regex/Cargo.toml")).unwrap();
    assert!(!manifest.contains(".workspace"));
    let lock = fs::read_to_string(app.0.join("Cargo.lock")).unwrap();
    assert!(!lock.contains("registry+"));
    let active = || {
        let output = app
            .cmd(env!("CARGO"))
            .args(["tree", "--locked", "--offline"])
            .output()
            .unwrap();
        assert!(output.status.success());
        String::from_utf8(output.stdout).unwrap()
    };
    let tree = active();
    assert!(tree.contains("forge-regex v"));
    for dep in ["forge-json", "forge-yaml", "forge-toml"] {
        assert!(!tree.contains(dep), "{tree}");
    }
    fs::write(
        app.0.join("src/main.rs"),
        r#"
use forge_std::{regex::Regex, CompactStr, Deserialize, Serialize};
#[derive(Serialize, Deserialize)]
struct Record { text: CompactStr }
fn main() {
    let record = Record { text: "port=443".into() };
    let re = Regex::new(r"(?<key>\w+)=(\d+)").unwrap();
    assert_eq!(&re.captures(record.text.as_str()).unwrap()["key"], "port");
}
"#,
    )
    .unwrap();
    assert!(
        app.cmd(env!("CARGO"))
            .args(["run", "--offline", "--locked"])
            .status()
            .unwrap()
            .success()
    );
    let file = app.0.join("forge-libs/forge-regex/src/lib.rs");
    let edited = format!("{}\n// local edit\n", fs::read_to_string(&file).unwrap());
    fs::write(&file, &edited).unwrap();
    assert!(app.add(&["regex"]));
    assert!(app.add(&[]));
    assert_eq!(fs::read_to_string(file).unwrap(), edited);
    let tree = active();
    for dep in ["forge-regex", "forge-json", "forge-yaml", "forge-toml"] {
        assert!(tree.contains(dep), "{tree}");
    }
}

impl App {
    // Restore the exact two generated files from the three-format release.
    // The other sources belong to the user and may already contain edits.
    fn legacy(name: &str, modules: &[&str]) -> Self {
        let app = Self::new(name);
        assert!(app.add(modules));
        let root = app.0.join("forge-libs");
        for name in [
            "forge-allocator-core",
            "forge-allocator-os",
            "forge-allocator-abi",
            "forge-hash",
            "forge-time",
            "forge-log",
            "forge-regex",
        ] {
            fs::remove_dir_all(root.join(name)).unwrap();
        }
        fs::write(
            root.join("forge-std/Cargo.toml"),
            include_bytes!("fixtures/std-formats/Cargo.toml.in"),
        )
        .unwrap();
        fs::write(
            root.join("forge-std/src/lib.rs"),
            include_bytes!("fixtures/std-formats/lib.rs"),
        )
        .unwrap();
        assert!(
            app.cmd(env!("CARGO"))
                .args(["generate-lockfile", "--offline"])
                .status()
                .unwrap()
                .success()
        );
        app
    }

    fn snapshot(&self) -> std::collections::BTreeMap<PathBuf, Vec<u8>> {
        let mut files = std::collections::BTreeMap::new();
        let mut paths = vec![
            self.0.join("Cargo.toml"),
            self.0.join("Cargo.lock"),
            self.0.join("forge-libs"),
        ];
        while let Some(path) = paths.pop() {
            if path.is_dir() {
                paths.extend(fs::read_dir(&path).unwrap().map(|e| e.unwrap().path()));
                files.insert(path, Vec::new());
            } else {
                files.insert(path.clone(), fs::read(&path).unwrap());
            }
        }
        files
    }

    fn add_error(&self, modules: &[&str]) -> String {
        let output = self
            .cmd(env!("CARGO_BIN_EXE_forge"))
            .args(["std", "add"])
            .args(modules)
            .output()
            .unwrap();
        assert!(!output.status.success());
        String::from_utf8(output.stderr).unwrap()
    }
}

#[test]
fn legacy_bundles_keep_default_or_yaml_selection_and_local_edits() {
    for (name, initial, formats) in [
        ("defaults", &[][..], &["json", "yaml", "toml"][..]),
        ("yaml", &["yaml"][..], &["yaml"][..]),
    ] {
        for allocator in ["alloc", "alloc-hardened"] {
            let app = App::legacy(&format!("{name}-{allocator}"), initial);
            let root = app.0.join("forge-libs");
            let file = root.join("forge-yaml/src/lib.rs");
            let edited = format!("{}\n// saved change\n", fs::read_to_string(&file).unwrap());
            fs::write(&file, &edited).unwrap();
            fs::write(root.join("forge-std/notes.txt"), "keep me").unwrap();
            let modules = [allocator, "hash", "time", "log", "regex"];
            assert!(app.add(&modules));
            app.check_modules(&[formats, &modules].concat());
            assert_eq!(fs::read_to_string(file).unwrap(), edited);
            assert_eq!(
                fs::read_to_string(root.join("forge-std/notes.txt")).unwrap(),
                "keep me"
            );
            let before = app.snapshot();
            assert!(app.add(&modules));
            assert_eq!(app.snapshot(), before);
            assert!(
                !fs::read_to_string(app.0.join("Cargo.lock"))
                    .unwrap()
                    .contains("registry+")
            );
        }
    }
}

#[test]
fn premature_consumer_feature_still_upgrades_sources_and_lockfile() {
    let app = App::legacy("premature", &["yaml"]);
    let manifest = app.0.join("Cargo.toml");
    let existing = fs::read_to_string(&manifest).unwrap();
    let declared = existing.replace("\"yaml\"", "\"yaml\", \"regex\"");
    assert_ne!(existing, declared);
    fs::write(manifest, declared).unwrap();
    assert!(app.add(&["regex"]));
    app.check_modules(&["yaml", "regex"]);
    fs::write(
        app.0.join("src/main.rs"),
        r#"
use forge_std::{regex::Regex, yaml};
fn main() {
    let value = yaml::from_str::<String>("hello").unwrap();
    assert!(Regex::new("^hello$").unwrap().is_match(&value));
}
"#,
    )
    .unwrap();
    assert!(
        app.cmd(env!("CARGO"))
            .args(["run", "--offline", "--locked"])
            .status()
            .unwrap()
            .success()
    );
    let before = app.snapshot();
    assert!(app.add(&["regex"]));
    assert_eq!(app.snapshot(), before);
}

#[test]
fn legacy_facade_conflicts_leave_the_entire_project_unchanged() {
    for (name, path) in [("manifest", "Cargo.toml"), ("library", "src/lib.rs")] {
        let app = App::legacy(name, &["yaml"]);
        let file = app.0.join("forge-libs/forge-std").join(path);
        let comment = if name == "manifest" {
            "# edited"
        } else {
            "// edited"
        };
        fs::write(
            &file,
            format!("{}\n{comment}\n", fs::read_to_string(&file).unwrap()),
        )
        .unwrap();
        let before = app.snapshot();
        for modules in [&["yaml"][..], &["full"][..]] {
            let error = app.add_error(modules);
            for expected in [
                "forge-libs/forge-std/Cargo.toml",
                "forge-libs/forge-std/src/lib.rs",
                "Back up",
            ] {
                assert!(error.contains(expected), "{error}");
            }
            assert_eq!(app.snapshot(), before);
        }
    }
}

#[test]
fn occupied_new_crate_directory_is_not_partially_replaced() {
    let app = App::legacy("occupied", &[]);
    let dir = app.0.join("forge-libs/forge-regex");
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("notes"), "mine").unwrap();
    let before = app.snapshot();
    assert!(app.add_error(&["hash"]).contains("forge-regex/Cargo.toml"));
    assert_eq!(app.snapshot(), before);
}

#[test]
fn full_is_additive_and_only_explicit_hardening_enables_checks() {
    let app = App::legacy("full", &["yaml"]);
    let modules = [
        "json", "yaml", "toml", "alloc", "hash", "time", "log", "regex",
    ];
    assert!(app.add(&["full"]));
    app.check_modules(&modules);
    let before = app.snapshot();
    assert!(app.add(&modules));
    assert!(app.add(&[]));
    assert_eq!(app.snapshot(), before);
    assert!(app.add(&["alloc-hardened"]));
    app.check_modules(&[
        "json",
        "yaml",
        "toml",
        "alloc-hardened",
        "hash",
        "time",
        "log",
        "regex",
    ]);
}

#[test]
fn incomplete_current_manifest_is_checked_before_an_idempotent_add() {
    let app = App::new("capabilities");
    assert!(app.add(&["regex"]));
    let path = app.0.join("forge-libs/forge-std/Cargo.toml");
    let contents = fs::read_to_string(&path).unwrap();
    fs::write(
        path,
        contents.replace("regex = [\"dep:forge-regex\"]", "regex = []"),
    )
    .unwrap();
    let before = app.snapshot();
    assert!(app.add_error(&["regex"]).contains("forge-std/Cargo.toml"));
    assert_eq!(app.snapshot(), before);
}

#[test]
fn cargo_failure_reports_exact_toolchain_and_feature_arguments() {
    for (name, defaults, selection, expected) in [
        (
            "explicit",
            false,
            &["hash", "alloc-hardened"][..],
            "--no-default-features --features hash,alloc-hardened",
        ),
        (
            "default",
            true,
            &["regex"][..],
            "--default-features --features regex",
        ),
        ("omitted", false, &[][..], "--default-features"),
    ] {
        let app = App::new(&format!("retry-{name}"));
        if defaults {
            assert!(app.add(&[]));
        }
        let manifest = app.0.join("Cargo.toml");
        let text = fs::read_to_string(&manifest).unwrap();
        fs::write(
            manifest,
            format!("{text}\n[dependencies.unavailable]\npath='missing'\n"),
        )
        .unwrap();
        let output = app
            .cmd(env!("CARGO_BIN_EXE_forge"))
            .args(["+stable", "std", "add"])
            .args(selection)
            .output()
            .unwrap();
        assert!(!output.status.success());
        let error = String::from_utf8(output.stderr).unwrap();
        assert!(
            error.contains(&format!(
                "`cargo +stable add --offline --path forge-libs/forge-std {expected}`"
            )),
            "{error}"
        );
    }
}

#[cfg(unix)]
#[test]
fn legacy_upgrade_refuses_linked_bundles_and_source_files() {
    use std::os::unix::fs::symlink;
    let app = App::legacy("links", &["yaml"]);
    let root = app.0.join("forge-libs");
    let other = app.0.join("other");
    fs::rename(&root, &other).unwrap();
    symlink(&other, &root).unwrap();
    let before = app.snapshot();
    assert!(app.add_error(&["regex"]).contains("forge-libs"));
    assert_eq!(app.snapshot(), before);
    fs::remove_file(&root).unwrap();
    fs::rename(&other, &root).unwrap();
    symlink(app.0.join("Cargo.toml"), root.join("notes")).unwrap();
    let before = app.snapshot();
    assert!(app.add_error(&["full"]).contains("notes"));
    assert_eq!(app.snapshot(), before);
    assert!(!app.0.read_dir().unwrap().any(|e| {
        e.unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with("forge-std-upgrade-")
    }));
}
