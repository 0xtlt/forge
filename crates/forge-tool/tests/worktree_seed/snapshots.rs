//! Real Cargo / rustc incremental snapshot tests parameterized across LLVM (`--llvm`) and Forge (`FORGE_BACKEND`).
use super::{Fixture, common, git, write};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::LazyLock;

const FLAGS: &str = "-Zquery-dep-graph --cfg=proof -Ccodegen-units=16";

static OTHER: LazyLock<Option<(String, PathBuf)>> = LazyLock::new(|| {
    let name = std::env::var("FORGE_TOOLCHAIN").ok().filter(|n| !n.is_empty())?;
    let out = Command::new("rustup").args(["which", "rustc", "--toolchain", &name]).output().unwrap();
    assert!(out.status.success(), "no rustc of {name}");
    let (rustc, own) = (PathBuf::from(common::stdout(&out).trim()), common::toolchain_rustc());
    (rustc.canonicalize().unwrap() != own.canonicalize().unwrap_or(own)).then_some((name, rustc))
});
fn rustc() -> PathBuf { OTHER.as_ref().map(|(_, r)| r.clone()).unwrap_or_else(common::toolchain_rustc) }
fn cargo() -> PathBuf { OTHER.as_ref().map(|(_, r)| r.with_file_name("cargo")).unwrap_or_else(common::toolchain_cargo) }
static VERSION: LazyLock<String> = LazyLock::new(|| { let o = Command::new(rustc()).arg("-vV").output().unwrap(); assert!(o.status.success(), "{o:?}"); common::stdout(&o) });
fn nightly() -> bool { VERSION.contains("nightly") || VERSION.contains("dev") }
fn per_unit_dirs() -> bool { VERSION.strip_prefix("rustc 1.").and_then(|v| v.split('.').next()).and_then(|v| v.parse::<u32>().ok()).unwrap() >= 100 }
fn forge_plugin() -> Option<PathBuf> {
    let Some(p) = std::env::var_os("FORGE_BACKEND").map(PathBuf::from) else { assert_eq!(*OTHER, None, "no FORGE_BACKEND for FORGE_TOOLCHAIN"); return None; };
    assert!(p.is_file(), "FORGE_BACKEND: {}", p.display());
    Some(p)
}
fn for_each_backend(with_fallback: bool, mut f: impl FnMut(&str, Option<&Path>, bool)) {
    if nightly() { f("llvm", None, false); }
    if let Some(p) = forge_plugin() { f("forge", Some(&p), false); if with_fallback { f("default", Some(&p), true); } }
}
fn with_forge(f: impl FnOnce(Option<&Path>)) { if let Some(p) = forge_plugin() { f(Some(&p)); } }

fn forge(f: &Fixture, tree: &str, verb: &str) -> Command {
    let mut cmd = f.command(common::FORGE, tree);
    cmd.env("FORGE_CARGO", cargo());
    if !nightly() { cmd.env("RUSTC_BOOTSTRAP", "1"); }
    cmd.args([verb, "--offline", "-j1"]).env("FORGE_VERBOSE", "1").env("FORGE_NATIVE_CACHE", "0").env("FORGE_STORE_INCREMENTAL", "1").env("RUSTFLAGS", FLAGS);
    cmd
}
fn build(f: &Fixture, tree: &str, plugin: Option<&Path>) -> Command {
    let mut cmd = forge(f, tree, "build");
    match plugin { Some(p) => cmd.arg("--no-llvm-fallback").env("FORGE_BACKEND", p), None => cmd.arg("--llvm").env_remove("FORGE_BACKEND") };
    cmd
}
fn exec(cmd: &mut Command, expect_ok: bool) -> String { let o = cmd.output().unwrap(); let l = common::stderr(&o); assert_eq!(o.status.success(), expect_ok, "{l}"); l }
fn run(cmd: &mut Command) -> String { exec(cmd, true) }
fn fail(cmd: &mut Command) -> String { exec(cmd, false) }
fn pack(log: &str, name: &str, fate: &str) -> bool { log.lines().any(|l| l.contains(&format!("incr-pack {name} ")) && l.ends_with(fate)) }
fn restored(log: &str) -> bool { pack(log, "member", " restored") }
fn member_src(f: &Fixture, tree: &str, value: i32, added: bool, reused: &[&str]) {
    let attrs: String = reused.iter().map(|m| format!("#![rustc_partition_reused(module=\"member-{m}\", cfg=\"proof\")] ")).collect();
    let (m, call) = if added { ("pub mod added { #[inline(never)] pub fn zero() -> i32 { 0 } }\n", " + added::zero()") } else { ("", "") };
    write(f.join(tree).join("member/src/lib.rs"), &format!(
        "#![feature(rustc_attrs)]\n#![allow(internal_features)]\n{attrs}\npub mod stable {{ #[inline(never)] pub fn identity(v: i32) -> i32 {{ v }} }}\n{m}pub fn v() -> i32 {{ stable::identity({value}){call} }}\n"
    ));
}
fn check(f: &Fixture, tree: &str, expected: i32) {
    let o = f.command(f.join(tree).join("target/debug/app"), tree).output().unwrap();
    assert!(o.status.success() && common::stdout(&o).starts_with(&format!("{expected} ")));
}
fn dependency_free(f: &Fixture, members: &str) { for t in ["main", "two"] { write(f.join(t).join("Cargo.toml"), &format!("[workspace]\nmembers = [{members}]\nresolver = \"2\"\n")); } }
fn llvm_only(f: &Fixture) -> Vec<String> {
    fs::read_dir(f.join("forge-home/store/v2/llvm-only")).into_iter().flatten().map(|e| e.unwrap()).filter(|e| e.file_name().len() == 64).map(|e| fs::read_to_string(e.path()).unwrap()).collect()
}

/// Compiler shim recording backend per call (`llvm`/`forge`/`forge+llvm`) and injecting faults via sentinel files in `bin/`.
struct Front<'a> {
    f: &'a Fixture, plugin: Option<&'a Path>, fallback: bool, name: &'a str, again: bool, release: bool, llvm: bool, args: &'a [&'a str],
}

impl<'a> Front<'a> {
    fn new(f: &'a Fixture, plugin: Option<&'a Path>, fallback: bool) -> Self { Self::of("member", f, plugin, fallback) }
    fn of(name: &'a str, f: &'a Fixture, plugin: Option<&'a Path>, fallback: bool) -> Self {
        let script = r#"#!/bin/sh
case " $* " in *" --crate-name NAME "*) ;; *) exec RUSTC "$@" ;; esac
case " $* " in *codegen-backend=*) by=forge ;; *) by=llvm ;; esac
[ "${__FORGE_LLVM_CODEGEN:-0}" = 1 ] && by=forge+llvm
echo $by >> DIR/calls
[ $by = forge ] && [ -e DIR/panic ] && export FORGE_TEST_PANIC=NAME
if [ $by = forge ] && [ -e DIR/unsupported ]; then
    echo '{"$message_type":"diagnostic","message":"forge failed to compile member: unsupported","code":null,"level":"error","spans":[],"children":[],"rendered":"error: unsupported"}' >&2; exit 1
fi
[ -e DIR/panic-once ] && { rm DIR/panic-once; export FORGE_TEST_PANIC=NAME; }
[ -e DIR/abort-once ] && { rm DIR/abort-once; RUSTC "$@"; kill -ABRT $$; }
[ $by = forge+llvm ] && [ -e DIR/diverge ] && exec RUSTC "$@" -Cmetadata=other
[ -e DIR/poison ] || exec RUSTC "$@"
RUSTC "$@" || exit
for arg; do case $arg in incremental=*) dir=${arg#incremental=} ;; esac; done
[ -n "$dir" ] || exit 0
find "$dir" -name query-cache.bin | while read -r file; do
    size=$(wc -c < "$file")
    printf '\377\377\377\377\377\377\377\377' | dd of="$file" bs=1 seek=$((size - 21)) conv=notrunc 2>/dev/null
done
"#;
        let dir = f.join("bin");
        common::write_executable(&dir.join("rustc"), &script.replace("RUSTC", &format!("{:?}", rustc())).replace("DIR", &dir.display().to_string()).replace("NAME", name));
        Front { f, plugin, fallback, name, again: false, release: false, llvm: false, args: &[] }
    }
    fn set(&self, what: &str, on: bool) {
        let p = self.f.join("bin").join(what);
        if on { fs::write(p, "").unwrap(); } else { fs::remove_file(p).unwrap(); }
    }
    fn build(&self, tree: &str) -> Command {
        let _ = fs::remove_file(self.f.join("bin/calls"));
        let mut cmd = if self.fallback { forge(self.f, tree, "build") } else { build(self.f, tree, self.plugin) };
        if let Some(p) = self.plugin { cmd.env("FORGE_BACKEND", p); }
        if self.release { cmd.arg("--release").env_remove("RUSTFLAGS"); }
        cmd.args(self.args).env("FORGE_RUSTC", self.f.join("bin/rustc"));
        cmd
    }
    fn calls(&self) -> Vec<String> { fs::read_to_string(self.f.join("bin/calls")).unwrap_or_default().lines().map(str::to_owned).collect() }
    fn restored(&self, log: &str) -> bool { pack(log, self.name, " restored") }
    fn value(&self, tree: &str, v: i32) { write(self.f.join(tree).join("member/src/lib.rs"), &format!("pub fn v() -> i32 {{ {v} }}")); }
    fn reports(&self, tree: &str) -> usize { fs::read_dir(self.f.join(tree)).unwrap().filter(|e| e.as_ref().unwrap().file_name().to_string_lossy().starts_with("rustc-ice-")).count() }
    fn poisoned_main(&self) { self.set("poison", true); assert!(pack(&run(&mut self.build("main")), self.name, " stored")); self.set("poison", false); }
    fn seed(&self, tree: &str) { let (ok, l) = self.f.seed(tree, &[]); assert!(ok && !l.contains(", 0 snapshot"), "{l}"); }
    fn stage(&self, tree: &str, lazy: bool) {
        self.seed(tree);
        if lazy { let log = run(&mut self.build(tree)); assert!(log.contains(&format!("hit {} ", self.name)) && !self.restored(&log), "{log}"); }
    }
    fn crashes(&self, tree: &str) {
        let log = exec(&mut self.build(tree), self.fallback);
        let (again, llvm) = (self.fallback && self.again, self.fallback && !self.again);
        assert!(self.restored(&log) && log.contains("MemDecoder exhausted") && !log.contains("the Forge backend panicked"), "{log}");
        assert_eq!(log.matches(&format!("rustc crashed on `{}` with an incremental session restored", self.name)).count(), 1, "{log}");
        assert!(log.contains("using LLVM") == llvm && log.contains("rustc was run again without that session") == again, "{log}");
        assert_eq!(log.matches("the compiler unexpectedly panicked").count(), usize::from(!self.fallback), "{log}");
        let expected: &[&str] = match (self.plugin, self.fallback) {
            (_, true) if self.llvm => &["llvm", "llvm"],
            (None, _) => &["llvm"],
            _ if self.llvm => &["llvm"],
            (_, false) => &["forge"],
            (_, true) if again => &["forge", "forge"],
            (_, true) => &["forge", "forge+llvm"],
        };
        assert!(self.calls() == expected && llvm_only(self.f).is_empty() && (!self.fallback || self.reports(tree) == 0), "{log}");
    }
    #[cfg(any(target_os = "macos", target_env = "gnu"))]
    fn confirmed(&self, log: &str) {
        assert!(self.restored(log) && log.contains("nothing is blamed") && !log.contains("forge: warning") && self.calls() == ["forge", "forge"] && llvm_only(self.f).is_empty(), "{log}");
    }
    fn dies_late(&self, tree: &str, how: &str, expected: &[&str]) -> String {
        self.set(how, true);
        let known = llvm_only(self.f);
        let out = self.build(tree).arg("--message-format=json").output().unwrap();
        let (log, json) = (common::stderr(&out), common::stdout(&out));
        assert!(out.status.success() && self.restored(&log) && !self.f.join("bin").join(how).exists() && self.calls() == expected, "{how}: {log}\n{json}");
        assert_eq!(log.matches(&format!("rustc crashed on `{}` with an", self.name)).count(), 1, "{how}: {log}");
        assert!(["could not compile", "unexpectedly panicked", "new cargo run"].iter().all(|b| !log.contains(b)), "{how}: {log}");
        let target = format!("\"name\":\"{}\"", self.name);
        for (what, times) in [
            ([r#""reason":"compiler-artifact""#, target.as_str()], 1), ([r#""reason":"compiler-message""#, "unused variable"], 1),
            ([r#""reason":"build-finished""#, r#""success":true"#], 1), ([r#""reason":"build-finished""#, r#""success":false"#], 0),
            ([r#""reason":"compiler-message""#, r#""level":"error"#], 0),
        ] { assert_eq!(json.lines().filter(|l| what.iter().all(|w| l.contains(w))).count(), times, "{how}: {what:?}\n{json}"); }
        assert!(llvm_only(self.f) == known && self.reports(tree) == 0, "{how}: {log}");
        log
    }
    fn compiled(&self, tree: &str) {
        let log = run(&mut self.build(tree));
        assert!(log.contains(&format!("miss {} ", self.name)) && !self.restored(&log) && !log.contains("forge: warning") && !log.contains("rustc crashed"), "{log}");
        assert!(self.calls() == [if self.plugin.is_some() { "forge" } else { "llvm" }] && llvm_only(self.f).is_empty(), "{log}");
    }
    fn compiles(&self, tree: &str, expected: i32) { self.compiled(tree); check(self.f, tree, expected); }
}

/// Release bin or cdylib (`top`) linking `member` with incremental enabled.
struct Linked<'a> { front: Front<'a>, cdylib: bool }

impl<'a> Linked<'a> {
    fn new(f: &'a Fixture, plugin: Option<&'a Path>, fallback: bool, cdylib: bool) -> Self {
        let lib = if cdylib { "[lib]\ncrate-type = [\"cdylib\"]\n" } else { "" };
        for tree in ["main", "two"] {
            let root = f.join(tree);
            write(root.join("Cargo.toml"), &format!("[package]\nname = \"top\"\nversion = \"0.1.0\"\nedition = \"2021\"\n{lib}[workspace]\nmembers = [\"member\"]\n[dependencies]\nmember = {{ path = \"member\" }}\n[profile.release]\nincremental = true\n"));
            write(root.join("member/src/lib.rs"), "pub fn v(n: i32) -> i32 { n + 40 }");
            fs::remove_file(root.join("src/main.rs")).unwrap();
        }
        let mut front = Front::of("top", f, plugin, fallback);
        front.again = per_unit_dirs();
        front.release = true;
        let linked = Linked { front, cdylib };
        for tree in ["main", "two"] { linked.source(tree, 1, ""); }
        linked
    }
    fn source(&self, tree: &str, value: i32, more: &str) {
        let (file, code) = if self.cdylib {
            ("src/lib.rs", format!("#[no_mangle] pub static MARK: [u8; 13] = *b\"mark-{value:08}\";\n#[no_mangle] pub extern \"C\" fn top() -> i32 {{ member::v({value}) }}"))
        } else { ("src/main.rs", format!("fn main() {{ println!(\"{{}}\", member::v({value})); }}")) };
        write(self.front.f.join(tree).join(file), &format!("{code}\n{more}"));
    }
    fn check(&self, tree: &str, value: i32) {
        let dir = self.front.f.join(tree).join("target/release");
        if self.cdylib {
            let bytes = fs::read(dir.join(format!("libtop{}", std::env::consts::DLL_SUFFIX))).unwrap();
            let marks: Vec<&[u8]> = bytes.windows(13).filter(|w| w.starts_with(b"mark-0")).collect();
            assert!(!marks.is_empty() && marks.iter().all(|m| *m == format!("mark-{value:08}").as_bytes()), "{marks:?}");
        } else { assert_eq!(common::stdout(&Command::new(dir.join("top")).output().unwrap()), format!("{}\n", value + 40)); }
    }
}

fn linked(name: &str, plugin: Option<&Path>, fallback: bool, cases: &[(&str, bool, bool)], scenario: impl Fn(&Linked<'_>)) {
    for &(tag, cdylib, lazy) in cases {
        let f = Fixture::new(&format!("{name}-{tag}"));
        let top = Linked::new(&f, plugin, fallback, cdylib);
        top.front.poisoned_main();
        if !lazy { top.source("two", 2, ""); }
        top.front.stage("two", lazy);
        if lazy { top.source("two", 2, ""); }
        scenario(&top);
    }
}

#[test]
fn divergent_builds_next_edits_and_dependency_scope() {
    for_each_backend(false, |tag, plugin, _| {
        // 1. Parallel divergent worktrees reuse one snapshot, preserve on compile error, advance on next edit, and seed 3rd worktree.
        let f = Fixture::new(&format!("divergent-{tag}"));
        git(&f.join("main"), &["worktree", "add", "-q", "-b", "three", "../three"]);
        member_src(&f, "main", 1, false, &[]);
        assert!(pack(&run(&mut build(&f, "main", plugin)), "member", " stored"));
        for (tree, v) in [("two", 2), ("three", 3)] {
            member_src(&f, tree, v, true, &["stable"]);
            let (ok, l) = f.seed(tree, &[]);
            assert!(ok && !l.contains(", 0 snapshot") && !f.join(tree).join("target/debug/incremental").exists(), "{l}");
        }
        let source = f.join("two/member/src/lib.rs");
        let good = fs::read_to_string(&source).unwrap();
        fs::write(&source, format!("{good}pub fn bad() -> i32 {{ \"no\" }}\n")).unwrap();
        let log = fail(&mut build(&f, "two", plugin));
        assert!(restored(&log) && log.matches("error[E0308]").count() == 1, "{log}");
        fs::write(&source, good).unwrap();
        std::thread::scope(|s| {
            for (tree, exp) in [("two", 42), ("three", 43)] {
                let f = &f;
                s.spawn(move || {
                    let log = run(&mut build(f, tree, plugin));
                    assert!(restored(&log) && log.contains("miss member ") && pack(&log, "member", " stored"), "{log}");
                    check(f, tree, exp);
                });
            }
        });
        member_src(&f, "two", 4, true, &["stable", "added"]);
        assert!(!restored(&run(&mut build(&f, "two", plugin))));
        for (tree, exp) in [("two", 44), ("three", 43), ("main", 41)] { check(&f, tree, exp); }
        member_src(&f, "three", 5, true, &["stable", "added"]);
        assert!(f.seed("three", &["--force", "../two"]).0 && restored(&run(&mut build(&f, "three", plugin))));
        check(&f, "three", 45);
        member_src(&f, "three", 6, true, &["stable", "added"]);
        assert!(f.seed("three", &["--force"]).0);
        let log = fail(&mut build(&f, "three", plugin));
        assert!(restored(&log) && log.contains("CGU-reuse for `member-added` is") && !log.contains("CGU-reuse for `member-stable` is"), "{log}");
        fs::remove_dir_all(f.join("three/target")).unwrap();
        let log = fail(build(&f, "three", plugin).env("FORGE_HOME", f.join("cold-home")));
        assert!(!restored(&log) && log.contains("member-stable"), "{log}");
        // 2. Lazy hit-then-edit restores locally (not re-stored) and advances on next edit.
        let f = Fixture::new(&format!("lazy-next-{tag}"));
        member_src(&f, "main", 1, false, &[]); assert!(pack(&run(&mut build(&f, "main", plugin)), "member", " stored"));
        member_src(&f, "two", 1, false, &[]); assert!(f.seed("two", &[]).0);
        let log = run(&mut build(&f, "two", plugin)); assert!(log.contains("hit member ") && !restored(&log), "{log}");
        member_src(&f, "two", 2, true, &["stable"]);
        let log = run(&mut build(&f, "two", plugin)); assert!(restored(&log) && log.contains("miss member ") && !pack(&log, "member", " stored"), "{log}");
        check(&f, "two", 42);
        member_src(&f, "two", 3, true, &["stable", "added"]); assert!(!restored(&run(&mut build(&f, "two", plugin)))); check(&f, "two", 43);
        // 3. Edited crate restores its own snapshot and not dependents (`member` vs `mid`).
        let f = Fixture::new(&format!("scope-{tag}"));
        dependency_free(&f, "\"member\", \"mid\"");
        for tree in ["main", "two"] {
            write(f.join(tree).join("mid/Cargo.toml"), "[package]\nname = \"mid\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nmember = { path = \"../member\" }\n");
            write(f.join(tree).join("mid/src/lib.rs"), "pub fn m() -> i32 { member::v() }");
        }
        let log = run(&mut build(&f, "main", plugin));
        assert!(pack(&log, "member", " stored") && pack(&log, "mid", " stored"), "{log}");
        let member = f.join("two/member/src/lib.rs");
        let orig = fs::read_to_string(&member).unwrap();
        fs::write(&member, "pub fn v() -> i32 { 2 }").unwrap();
        assert!(f.seed("two", &["--force"]).1.contains("2 snapshot"));
        let log = run(&mut build(&f, "two", plugin));
        assert!(restored(&log) && log.contains("miss mid ") && !pack(&log, "mid", " restored"), "{log}");
        fs::write(&member, orig).unwrap();
        write(f.join("two/mid/src/lib.rs"), "pub fn m() -> i32 { member::v() + 1 }");
        assert!(f.seed("two", &["--force"]).1.contains("2 snapshot"));
        let log = run(&mut build(&f, "two", plugin));
        assert!(log.contains("hit member ") && pack(&log, "mid", " restored"), "{log}");
    });
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn the_doctor_evicts_restored_sessions_and_no_snapshot() {
    for_each_backend(false, |tag, plugin, _| {
        let f = Fixture::new(&format!("doctor-{tag}"));
        let evict = |tree: &str| {
            let dirs = |d: &Path| fs::read_dir(d).unwrap().map(|e| e.unwrap().path()).filter(|p| p.is_dir()).collect::<Vec<_>>();
            let count = || dirs(&f.join(tree).join("target/debug/incremental")).iter().flat_map(|k| dirs(k)).count();
            let before = count();
            let out = f.command(common::FORGE, tree).args(["cache", "doctor", "--max-size=0", "--apply"]).env("FORGE_CARGO", common::toolchain_cargo()).output().unwrap();
            assert!(out.status.success() && count() == 0, "{}", common::combined(&out));
            before
        };
        member_src(&f, "main", 1, false, &[]);
        assert!(pack(&run(&mut build(&f, "main", plugin)), "member", " stored") && evict("main") == 2);
        member_src(&f, "two", 2, false, &["stable"]);
        assert!(f.seed("two", &[]).0 && restored(&run(&mut build(&f, "two", plugin))));
        check(&f, "two", 42);
        assert_eq!(evict("two"), 2);
        for (tree, v) in [("main", 3), ("two", 4)] { member_src(&f, tree, v, false, &[]); run(&mut build(&f, tree, plugin)); check(&f, tree, 40 + v); }
    });
}

#[test]
fn crashing_snapshot_lazy_session_and_hit_after_crash() {
    for_each_backend(true, |tag, plugin, fallback| {
        for lazy in [false, true] {
            let f = Fixture::new(&format!("crash-{tag}-{lazy}"));
            git(&f.join("main"), &["worktree", "add", "-q", "-b", "three", "../three"]);
            let front = Front::new(&f, plugin, fallback);
            front.poisoned_main();
            if !lazy { front.value("two", 2); }
            front.stage("two", lazy);
            if lazy { front.value("two", 2); }
            front.crashes("two");
            if fallback { check(&f, "two", 42); front.value("two", 3); front.compiles("two", 43); } else {
                if !lazy { assert!(f.join("two/target/debug/.forge-seeded").is_file()); }
                front.compiles("two", 42);
            }
            if !lazy { front.value("three", 4); front.seed("three"); front.crashes("three"); front.value("three", 5); front.compiles("three", 45); }
        }
        if !fallback {
            let f = Fixture::new(&format!("hit-again-{tag}"));
            let front = Front::new(&f, plugin, false);
            front.poisoned_main();
            front.value("two", 2); front.seed("two"); front.crashes("two");
            front.value("two", 1); assert!(run(&mut front.build("two")).contains("hit member "));
            front.value("two", 3); front.crashes("two"); front.compiles("two", 43);
        }
    });
}

#[test]
fn warning_quoting_crash_check_late_crashes_and_llvm_only() {
    const QUOTE: &str = "#[deprecated(note = \"internal compiler error\")]\nfn old() {}\npub fn quote() { old() }\n";
    with_forge(|plugin| {
        // 1. Warning quoting "internal compiler error" is not treated as a crash.
        let f = Fixture::new("quote");
        let front = Front::new(&f, plugin, true);
        assert!(pack(&run(&mut front.build("main")), "member", " stored"));
        front.stage("two", false);
        write(f.join("two/member/src/lib.rs"), &format!("pub fn v() -> i32 {{ 2 }}\n{QUOTE}"));
        let log = run(&mut front.build("two"));
        assert!(front.restored(&log) && log.matches("internal compiler error").count() == 1 && !log.contains("rustc crashed") && front.calls() == ["forge"] && pack(&log, "member", " stored"), "{log}");
        check(&f, "two", 42); front.value("two", 3); front.compiles("two", 43);

        // 2. `forge check` neither restores nor discards seeded or lazy snapshots.
        for lazy in [false, true] {
            let f = Fixture::new(&format!("check-{lazy}"));
            let front = Front::new(&f, plugin, true);
            front.poisoned_main(); front.stage("two", lazy);
            for v in [2, 3] {
                front.value("two", v);
                let log = run(forge(&f, "two", "check").env("FORGE_BACKEND", plugin.unwrap()).env("FORGE_RUSTC", f.join("bin/rustc")));
                assert!(log.contains("miss member ") && !restored(&log) && !log.contains("rustc crashed"), "{log}");
            }
            front.crashes("two"); check(&f, "two", 43);
        }

        // 3. Late crash after metadata (panic-once seeded, abort-once lazy) recovers in one cargo run.
        for (how, lazy) in [("panic-once", false), ("abort-once", true)] {
            let f = Fixture::new(&format!("late-{how}-{lazy}"));
            let front = Front::new(&f, plugin, true);
            run(&mut front.build("main")); front.stage("two", lazy); front.set("diverge", true);
            write(f.join("two/member/src/lib.rs"), "pub fn v() -> i32 { let unused = 1; 2 }");
            assert!(front.dies_late("two", how, &["forge", "forge+llvm"]).contains("in this build only"));
            check(&f, "two", 42); front.set("diverge", false);
            run(&mut front.build("two")); assert!(front.calls().is_empty());
            front.value("two", 3); front.compiles("two", 43);
        }

        // 4. LLVM-only marked crate (`unsupported`) recovers on poisoned LLVM session without re-blaming.
        if nightly() {
            let f = Fixture::new("marked-poison");
            let front = Front::new(&f, plugin, true);
            front.set("unsupported", true); run(&mut front.build("main"));
            let known = llvm_only(&f); assert!(front.calls() == ["forge", "forge+llvm"] && known.len() == 1);
            fs::remove_dir_all(f.join("main/target")).unwrap();
            front.poisoned_main(); assert_eq!(front.calls(), ["llvm"]);
            front.stage("two", false);
            write(f.join("two/member/src/lib.rs"), "pub fn v() -> i32 { let unused = 1; 2 }");
            let log = run(&mut front.build("two"));
            assert!(restored(&log) && log.contains("MemDecoder exhausted") && !log.contains("could not compile") && log.matches("unused variable").count() == 1, "{log}");
            assert!(log.matches("rustc was run again without that session").count() == 1 && front.calls() == ["llvm", "llvm"] && llvm_only(&f) == known, "{log}");
            check(&f, "two", 42); front.value("two", 3);
            let log = run(&mut front.build("two")); assert!(!restored(&log) && front.calls() == ["llvm"], "{log}"); check(&f, "two", 43);
        }
    });
}

#[test]
fn release_link_crashes_readonly_ref_and_failure_blame() {
    use std::os::unix::fs::PermissionsExt;
    const LINK_CASES: &[(&str, bool, bool)] = &[("bin-seeded", false, false), ("cdylib-lazy", true, true)];

    for_each_backend(true, |tag, plugin, fallback| {
        linked(&format!("crash-link-{tag}"), plugin, fallback, LINK_CASES, |top| {
            top.front.crashes("two");
            if !fallback { top.front.compiled("two"); }
            top.check("two", 2); top.source("two", 3, ""); top.front.compiled("two"); top.check("two", 3);
        });
    });

    with_forge(|plugin| {
        for fallback in [true, false] {
            let f = Fixture::new(&format!("kept-{fallback}"));
            let top = Linked::new(&f, plugin, fallback, false);
            top.front.poisoned_main(); top.source("two", 2, ""); top.front.seed("two");
            let dir = f.join("two/target/release/.forge-snapshots");
            let mode = |m| fs::set_permissions(&dir, fs::Permissions::from_mode(m)).unwrap();
            mode(0o555);
            if fs::write(dir.join("probe"), "").is_ok() { break; }
            if fallback { top.front.crashes("two"); } else {
                for _ in 0..2 {
                    let log = fail(&mut top.front.build("two"));
                    assert!(top.front.restored(&log) && log.contains("could not be removed from this target directory") && !log.contains("the next build compiles it"), "{log}");
                }
            }
            mode(0o755);
            if !fallback { top.front.crashes("two"); top.front.compiled("two"); }
            top.check("two", 2); top.source("two", 3, ""); top.front.compiled("two"); top.check("two", 3);
        }

        linked("blame-link", plugin, true, &[("bin", false, false)], |top| {
            let front = &top.front;
            top.source("two", 2, "pub fn bad() -> i32 { \"no\" }");
            let log = fail(&mut front.build("two"));
            let (said, second) = if front.again { ("rustc was run again without that session", "forge") } else { ("the next build compiles it without that session", "forge+llvm") };
            assert!(front.restored(&log) && log.contains(said) && !log.contains("the compiler unexpectedly panicked") && log.matches("error[E0308]").count() == 1, "{log}");
            assert!(front.calls() == ["forge", second] && llvm_only(front.f).is_empty(), "{log}");
            top.source("two", 3, ""); front.compiled("two"); top.check("two", 3);
        });

        // Good snapshot blame separation: source error vs backend panic vs unsupported.
        let f = Fixture::new("blame");
        git(&f.join("main"), &["worktree", "add", "-q", "-b", "three", "../three"]);
        let front = Front::new(&f, plugin, true);
        assert!(pack(&run(&mut front.build("main")), "member", " stored"));
        write(f.join("two/member/src/lib.rs"), "pub fn v() -> i32 { \"no\" }");
        front.seed("two");
        for _ in 0..2 {
            let log = fail(&mut front.build("two"));
            assert!(restored(&log) && !log.contains("rustc crashed") && log.matches("error[E0308]").count() == 1 && front.calls() == ["forge"] && llvm_only(&f).is_empty(), "{log}");
        }
        front.set("panic", true); front.value("two", 2);
        let log = run(&mut front.build("two"));
        assert!(restored(&log) && log.contains("rustc crashed on `member`") && log.contains("FORGE_TEST_PANIC") && front.calls() == ["forge", "forge+llvm"] && llvm_only(&f).is_empty(), "{log}");
        front.value("two", 3);
        let log = run(&mut front.build("two"));
        assert!(!restored(&log) && log.contains("the Forge backend panicked on `member`") && llvm_only(&f).len() == 1, "{log}");
        front.value("two", 4); run(&mut front.build("two")); assert_eq!(front.calls(), ["llvm"]); check(&f, "two", 44);
        front.set("panic", false);

        fs::remove_dir_all(f.join("forge-home/store/v2/llvm-only")).unwrap();
        front.set("unsupported", true); front.value("three", 5); front.seed("three");
        let log = run(&mut front.build("three"));
        assert!(restored(&log) && log.contains("the Forge backend cannot compile `member` yet") && front.calls() == ["forge", "forge+llvm"], "{log}");
        assert_eq!(llvm_only(&f), ["member: forge failed to compile member: unsupported\n"]); check(&f, "three", 45);
    });
}

#[cfg(any(target_os = "macos", target_env = "gnu"))]
#[test]
fn proc_macro_and_host_library_session_crashes() {
    let with_macro = |name: &str| {
        let f = Fixture::new(name);
        for tree in ["main", "two"] {
            let r = f.join(tree);
            write(r.join("mac/Cargo.toml"), "[package]\nname = \"mac\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n");
            write(r.join("mac/src/lib.rs"), "#[proc_macro]\npub fn id(t: proc_macro::TokenStream) -> proc_macro::TokenStream { t }");
            write(r.join("member/Cargo.toml"), "[package]\nname = \"member\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nmac = { path = \"../mac\" }\n");
            write(r.join("member/src/lib.rs"), "pub fn v() -> i32 { mac::id!(1) }");
        }
        f
    };
    let set_mac = |f: &Fixture, v: i32| write(f.join("two/mac/src/lib.rs"), &format!("#[proc_macro]\npub fn id(_: proc_macro::TokenStream) -> proc_macro::TokenStream {{ \"{v}\".parse().unwrap() }}"));

    with_forge(|plugin| {
        // 1. Consumer crash does not blame proc-macro.
        let f = with_macro("crash-macro");
        let front = Front::new(&f, plugin, true);
        front.poisoned_main(); front.stage("two", true);
        write(f.join("two/member/src/lib.rs"), "pub fn v() -> i32 { mac::id!(2) }");
        front.confirmed(&run(&mut front.build("two"))); check(&f, "two", 42);

        // 2. Proc-macro's own session crashes -> recompiled without session.
        let f = with_macro("crash-own-macro");
        let mut front = Front::of("mac", &f, plugin, true);
        front.again = true; front.poisoned_main(); front.stage("two", false); set_mac(&f, 2);
        front.crashes("two"); check(&f, "two", 42); set_mac(&f, 3); front.compiled("two"); check(&f, "two", 43);

        // 3. `--no-host-macros` LLVM proc-macro crash.
        if nightly() {
            let f = with_macro("crash-llvm-macro");
            let mut front = Front::of("mac", &f, plugin, true);
            front.again = true; front.llvm = true; front.args = &["--no-host-macros"];
            front.poisoned_main(); front.stage("two", true); set_mac(&f, 2); front.crashes("two"); check(&f, "two", 42);
        }

        // 4. Host library under `panic = "abort"` crashing late after metadata.
        let f = with_macro("late-host");
        for tree in ["main", "two"] {
            let r = f.join(tree);
            write(r.join("help/Cargo.toml"), "[package]\nname = \"help\"\nversion = \"0.1.0\"\nedition = \"2021\"\n");
            write(r.join("help/src/lib.rs"), "pub fn n() -> i32 { 1 }");
            write(r.join("mac/Cargo.toml"), "[package]\nname = \"mac\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n[dependencies]\nhelp = { path = \"../help\" }\n");
            write(r.join("mac/src/lib.rs"), "#[proc_macro]\npub fn id(_: proc_macro::TokenStream) -> proc_macro::TokenStream { help::n().to_string().parse().unwrap() }");
            let m = r.join("Cargo.toml"); fs::write(&m, fs::read_to_string(&m).unwrap() + "[profile.dev]\npanic = \"abort\"\n").unwrap();
        }
        let front = Front::of("help", &f, plugin, true);
        run(&mut front.build("main")); front.stage("two", false);
        write(f.join("two/help/src/lib.rs"), "pub fn n() -> i32 { let unused = 1; 2 }");
        assert!(front.dies_late("two", "abort-once", &["forge", "forge"]).contains("rustc was run again without that session"));
        check(&f, "two", 42);
    });
}

#[test]
fn snapshot_only_seed_falls_back_on_changed_inputs_or_damage() {
    for_each_backend(false, |tag, plugin, _| {
        let f = Fixture::new(&format!("snapshot-only-{tag}"));
        dependency_free(&f, "\"member\"");
        for tree in ["main", "two"] {
            write(f.join(tree).join("member/Cargo.toml"), "[package]\nname = \"member\"\nversion = \"1.0.0\"\nedition = \"2021\"\n[features]\nextra = []\n");
            write(f.join(tree).join("member/src/lib.rs"), "pub const INPUT: &str = env!(\"SNAPSHOT_INPUT\");");
        }
        let compile = |tree: &str| { let mut c = build(&f, tree, plugin); c.env("SNAPSHOT_INPUT", "same"); c };
        run(&mut compile("main"));
        let hints = |tree: &str| f.join(tree).join("target/debug/.forge-snapshots");
        let hint = fs::read_dir(hints("main")).unwrap().next().unwrap().unwrap().file_name();
        let pack_file = fs::read_dir(f.join("forge-home/store/v2/incr-packs")).unwrap().flat_map(|s| fs::read_dir(s.unwrap().path()).unwrap()).next().unwrap().unwrap().path();
        let seed = || { let (ok, l) = f.seed("two", &["--force"]); assert!(ok && l.contains("1 snapshot"), "{l}"); };
        let cold = |cmd: &mut Command| { let l = run(cmd); assert!(l.contains("miss member ") && !restored(&l), "{l}"); };
        let set_n = |n: usize| write(f.join("two/member/src/lib.rs"), &format!("pub const INPUT: &str = env!(\"SNAPSHOT_INPUT\");\npub const N: usize = {n};"));

        set_n(1);
        for (args, (k, v)) in [
            (&[][..], ("SNAPSHOT_INPUT", "other".to_string())), (&["--features", "extra"], ("SNAPSHOT_INPUT", "same".to_string())),
            (&[], ("RUSTFLAGS", format!("{FLAGS} --cfg=other"))), (&[], ("CARGO_PROFILE_DEV_OPT_LEVEL", "1".to_string())),
            (&[], ("FORGE_STORE_INCREMENTAL", "0".to_string())),
        ] { seed(); cold(compile("two").args(args).env(k, v)); }

        seed(); set_n(2); fs::write(hints("two").join(&hint), "../not-a-key\n").unwrap(); cold(&mut compile("two"));
        seed(); set_n(3);
        let mut bytes = fs::read(&pack_file).unwrap();
        let mid = bytes.len() / 2; bytes[mid] ^= 0x80; fs::write(&pack_file, bytes).unwrap();
        cold(&mut compile("two"));
        seed(); fs::remove_file(&pack_file).unwrap(); set_n(4); cold(&mut compile("two"));

        let original = hints("main").join(&hint);
        let saved = f.join("saved");
        fs::rename(&original, &saved).unwrap();
        std::os::unix::fs::symlink(&saved, &original).unwrap();
        let sentinel = f.join("two/target/sentinel");
        fs::write(&sentinel, "keep").unwrap();
        let (ok, line) = f.seed("two", &["--force"]);
        assert!(!ok && line.contains("no dependency or snapshot") && fs::read_to_string(sentinel).unwrap() == "keep", "{line}");
    });
}
