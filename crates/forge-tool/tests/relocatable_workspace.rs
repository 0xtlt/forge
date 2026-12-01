//! Two checkouts of one workspace share the crates that did not change, and
//! nothing that knows where it was compiled.
//!
//! Compiles with LLVM, or with the plugin `FORGE_BACKEND` names.
#![cfg(unix)]

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const FILES: &[(&str, &str)] = &[
    ("Cargo.toml", "[workspace]\nmembers = [\"crates/*\"]\nresolver = \"2\"\n"),
    ("crates/base/Cargo.toml", "[package]\nname = \"base\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
    ("crates/base/src/lib.rs", "pub mod part;\npub fn source() -> &'static str { file!() }\npub fn old_code() { let unused = 1; }\n"),
    ("crates/base/src/part.rs", "pub fn part() -> &'static str { \"part one\" }\n"),
    // A build script, and generated code.
    ("crates/generated/Cargo.toml", "[package]\nname = \"generated\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
    ("crates/generated/build.rs", "fn main() { std::fs::write(format!(\"{}/gen.rs\", std::env::var(\"OUT_DIR\").unwrap()), \"pub fn number() -> u32 { 42 }\").unwrap(); println!(\"cargo:rerun-if-changed=build.rs\"); }\n"),
    ("crates/generated/src/lib.rs", "include!(concat!(env!(\"OUT_DIR\"), \"/gen.rs\"));\n"),
    ("crates/tool/Cargo.toml", "[package]\nname = \"tool\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nbase = { path = \"../base\" }\ngenerated = { path = \"../generated\" }\n"),
    ("crates/tool/src/main.rs", "fn main() { println!(\"{} {} {}\", base::source(), base::part::part(), generated::number()); }\n"),
    // Reads its own path, two crates below the executable.
    ("crates/place/Cargo.toml", "[package]\nname = \"place\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
    ("crates/place/src/lib.rs", "#[inline(never)] pub fn place() -> String { env!(\"CARGO_MANIFEST_DIR\").to_string() }\n"),
    ("crates/middle/Cargo.toml", "[package]\nname = \"middle\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nplace = { path = \"../place\" }\n"),
    ("crates/middle/src/lib.rs", "#[inline(never)] pub fn place() -> String { place::place() }\n"),
    // Reads its own path, and keeps only its length.
    ("crates/length/Cargo.toml", "[package]\nname = \"length\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
    ("crates/length/src/lib.rs", "pub const LENGTH: usize = env!(\"CARGO_MANIFEST_DIR\").len();\n"),
    // A proc-macro that reads a file of the crate it is used in.
    ("crates/reader/Cargo.toml", "[package]\nname = \"reader\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n"),
    ("crates/reader/src/lib.rs", "#[proc_macro]\npub fn note(_: proc_macro::TokenStream) -> proc_macro::TokenStream {\n    let dir = std::env::var(\"CARGO_MANIFEST_DIR\").unwrap();\n    format!(\"{:?}\", std::fs::read_to_string(format!(\"{dir}/note.txt\")).unwrap().trim()).parse().unwrap()\n}\n"),
    ("crates/locate/Cargo.toml", "[package]\nname = \"locate\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nmiddle = { path = \"../middle\" }\nlength = { path = \"../length\" }\nreader = { path = \"../reader\" }\n"),
    ("crates/locate/note.txt", "note A\n"),
    ("crates/locate/src/main.rs", "fn main() { println!(\"{} {} {}\", middle::place(), length::LENGTH, reader::note!()); }\n"),
];

struct Sandbox(PathBuf);

impl Sandbox {
    fn new(name: &str) -> Sandbox {
        // Not canonical: `/var` is a symbolic link on macOS.
        let dir = std::env::temp_dir().join(format!("forge-relocate-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Sandbox(dir)
    }

    fn checkout(&self, name: &str) -> PathBuf {
        let root = self.0.join(name);
        for (file, text) in FILES {
            let path = root.join(file);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, text).unwrap();
        }
        root
    }

    fn forge(&self, cwd: &Path, args: &[&str], env: &[(&str, &str)]) -> Output {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
        let backend = std::env::var_os("FORGE_BACKEND");
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            let ours = ["CARGO", "RUST", "FORGE_", "__FORGE_"].iter().any(|p| name.starts_with(p));
            if ours && !matches!(name.as_str(), "CARGO_HOME" | "RUSTUP_HOME") {
                cmd.env_remove(name);
            }
        }
        cmd.args(args).current_dir(cwd);
        match backend {
            Some(plugin) => drop(cmd.env("FORGE_BACKEND", plugin)),
            None => drop(cmd.arg("--llvm")),
        }
        cmd.env("FORGE_CARGO", std::env::var_os("CARGO").unwrap_or_else(|| env!("CARGO").into()));
        cmd.env("FORGE_HOME", self.0.join("home")).env("FORGE_VERBOSE", "1").env("FORGE_NATIVE_CACHE", "0").env("CARGO_NET_OFFLINE", "true");
        cmd.envs(env.iter().copied()).output().unwrap()
    }

    /// The build's units: the ones from the store, and what was compiled,
    /// each with what became of it.
    fn build(&self, cwd: &Path, args: &[&str], env: &[(&str, &str)]) -> (BTreeSet<String>, Vec<(String, String)>) {
        let out = self.forge(cwd, args, env);
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{log}");
        let (mut hits, mut misses) = (BTreeSet::new(), Vec::new());
        for line in log.lines().filter_map(|l| l.strip_prefix("forge:   ")) {
            let f: Vec<&str> = line.splitn(5, ' ').collect();
            match f[0] {
                "hit" => drop(hits.insert(f[1].to_string())),
                "miss" => misses.push((f[1].to_string(), f[4].to_string())),
                _ => {}
            }
        }
        misses.sort();
        (hits, misses)
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn set(names: &[&str]) -> BTreeSet<String> {
    names.iter().map(|n| n.to_string()).collect()
}

fn names(misses: &[(String, String)]) -> BTreeSet<String> {
    misses.iter().map(|(n, _)| n.clone()).collect()
}

fn run(program: &Path) -> String {
    let out = Command::new(program).output().unwrap();
    assert!(out.status.success());
    String::from_utf8(out.stdout).unwrap().trim().to_string()
}

#[test]
fn a_second_checkout_reuses_unchanged_crates_and_never_another_s_path() {
    let sandbox = Sandbox::new("release");
    let (a, b) = (sandbox.checkout("first"), sandbox.checkout("second-checkout"));
    fs::write(b.join("crates/locate/note.txt"), "note B\n").unwrap();

    let (hits, misses) = sandbox.build(&a, &["build", "--release"], &[]);
    assert_eq!(hits, set(&[]));
    let fate = |name: &str| misses.iter().find(|(n, _)| n == name).unwrap_or_else(|| panic!("{name}: {misses:?}")).1.as_str();
    for name in ["base", "generated", "build_script_build", "tool", "reader"] {
        assert_eq!(fate(name), "stored", "{name}");
    }
    assert_eq!(fate("place"), "output embeds the workspace path");
    assert_ne!(fate("length"), "stored");
    assert_eq!(fate("locate"), "output embeds the workspace path");

    // From another directory, through a path that is not canonical.
    let manifest = b.join("Cargo.toml");
    let build_b = ["build", "--release", "--manifest-path", manifest.to_str().unwrap()];
    let (hits, misses) = sandbox.build(&sandbox.0, &build_b, &[]);
    assert!(hits.is_superset(&set(&["base", "generated", "build_script_build", "tool", "reader"])), "{hits:?} {misses:?}");
    assert_eq!(names(&misses), set(&["place", "middle", "length", "locate"]), "{misses:?}");

    let (tool_a, tool_b) = (run(&a.join("target/release/tool")), run(&b.join("target/release/tool")));
    assert_eq!(tool_a, "crates/base/src/lib.rs part one 42");
    assert_eq!(tool_a, tool_b);
    let a_real = a.canonicalize().unwrap();
    assert_eq!(run(&a.join("target/release/locate")), format!("{} {} note A", a_real.join("crates/place").display(), a_real.join("crates/length").as_os_str().len()));
    // Cargo was given this spelling of B, and env! says what cargo says.
    assert_eq!(run(&b.join("target/release/locate")), format!("{} {} note B", b.join("crates/place").display(), b.join("crates/length").as_os_str().len()));

    // Cargo believes what came from the store: nothing to do, until a file
    // of this checkout changes.
    assert_eq!(sandbox.build(&sandbox.0, &build_b, &[]), (set(&[]), vec![]));
    fs::write(b.join("crates/base/src/part.rs"), "pub fn part() -> &'static str { \"part two\" }\n").unwrap();
    let (hits, misses) = sandbox.build(&sandbox.0, &build_b, &[]);
    assert_eq!((hits, names(&misses)), (set(&[]), set(&["base", "tool"])));
    assert_eq!(run(&b.join("target/release/tool")), "crates/base/src/lib.rs part two 42");
    // The other checkout is as it was, and takes that edit from the store.
    assert_eq!(sandbox.build(&a, &["build", "--release"], &[]), (set(&[]), vec![]));
    assert_eq!(run(&a.join("target/release/tool")), "crates/base/src/lib.rs part one 42");
    fs::write(a.join("crates/base/src/part.rs"), "pub fn part() -> &'static str { \"part two\" }\n").unwrap();
    let (hits, misses) = sandbox.build(&a, &["build", "--release"], &[]);
    assert_eq!((hits, misses), (set(&["base", "tool"]), vec![]));
    assert_eq!(run(&a.join("target/release/tool")), "crates/base/src/lib.rs part two 42");

    // Off: crates are tied to their checkout, as they were.
    let c = sandbox.checkout("third");
    let (hits, _) = sandbox.build(&c, &["build", "--release"], &[("FORGE_RELOCATE_WORKSPACE", "0")]);
    assert_eq!(hits, set(&[]));
}

#[test]
fn the_first_dev_build_of_a_checkout_uses_the_store_and_the_next_ones_are_incremental() {
    let sandbox = Sandbox::new("dev");
    // Escaped in dep-info.
    let (a, b) = (sandbox.checkout("first"), sandbox.checkout("with space/second"));
    let args = ["build", "-p", "tool"];
    let (hits, misses) = sandbox.build(&a, &args, &[]);
    assert_eq!(hits, set(&[]));
    assert!(misses.iter().any(|m| m == &("base".into(), "stored".into())), "{misses:?}");
    let (hits, misses) = sandbox.build(&b, &args, &[]);
    assert!(hits.is_superset(&set(&["base"])), "{hits:?} {misses:?}");
    assert!(!names(&misses).contains("base"));
    assert_eq!(run(&b.join("target/debug/tool")), "crates/base/src/lib.rs part one 42");
    // Same units for cargo: nothing is compiled again.
    assert_eq!(sandbox.build(&b, &args, &[]), (set(&[]), vec![]));
    fs::write(b.join("crates/base/src/part.rs"), "pub fn part() -> &'static str { \"part two\" }\n").unwrap();
    let (hits, misses) = sandbox.build(&b, &args, &[]);
    assert_eq!((hits, names(&misses)), (set(&[]), set(&["base", "tool"])));
    assert!(misses.iter().all(|(_, why)| why == "incremental"), "{misses:?}");
    assert_eq!(run(&b.join("target/debug/tool")), "crates/base/src/lib.rs part two 42");

    // The user's choice, and the option.
    for (name, env) in [("chosen", ("CARGO_INCREMENTAL", "1")), ("off", ("FORGE_RELOCATE_WORKSPACE", "0"))] {
        let (hits, misses) = sandbox.build(&sandbox.checkout(name), &["build", "-p", "base"], &[env]);
        assert_eq!((hits, misses), (set(&[]), vec![("base".into(), "incremental".into())]), "{name}");
    }
}
