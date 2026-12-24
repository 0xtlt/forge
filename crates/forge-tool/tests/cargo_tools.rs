//! Cargo tool integrations: `forge check`/`forge clippy` store caching,
//! `RUSTDOC` `@argfile` handling, and third-party external subcommands (`cargo-ndk`, `cargo-nextest`).
#![cfg(unix)]

mod common;

use common::{FORGE, Sandbox, combined, stderr, stdout};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

// ---- clippy & check ----

const CLIPPY_SEP: &str = "__CLIPPY_HACKERY__";
const STAND_IN_CLIPPY: &str = r#"#!/bin/sh
case "$1" in */rustc) rustc=$1; shift ;; *) exit 90 ;; esac
flags=$(printf %s "$CLIPPY_ARGS" | sed 's/__CLIPPY_HACKERY__/ /g')
if [ -f "$CARGO_MANIFEST_DIR/clippy.toml" ]; then flags="$flags -W missing-docs"; fi
exec "$rustc" "$@" $flags
"#;

fn set(names: &[&str]) -> BTreeSet<String> {
    names.iter().map(|s| s.to_string()).collect()
}

struct ClippyRun {
    ok: bool,
    hits: BTreeSet<String>,
    compiled: BTreeSet<String>,
    stderr: String,
    messages: Vec<String>,
}

impl ClippyRun {
    fn of(out: Output) -> Self {
        let e = stderr(&out);
        let units = |kind: &str| {
            let p = format!("forge:   {kind} ");
            e.lines().filter_map(|l| l.strip_prefix(&p)?.split(' ').next()).map(str::to_string).collect()
        };
        let mut messages: Vec<_> = stdout(&out).lines().map(str::to_string).collect();
        messages.sort();
        Self { ok: out.status.success(), hits: units("hit"), compiled: units("miss"), stderr: e, messages }
    }
    #[track_caller]
    fn expect(self, ok: bool, hits: &[&str], compiled: &[&str]) -> Self {
        assert_eq!((self.ok, &self.hits, &self.compiled), (ok, &set(hits), &set(compiled)), "{}", self.stderr);
        self
    }
    fn diagnostics(&self) -> Vec<&str> {
        let skip = |l: &str| l.starts_with("forge:") || l.contains(" generated ") || ["Locking", "Checking", "Finished", "Blocking"].iter().any(|w| l.trim_start().starts_with(w));
        let mut ls: Vec<_> = self.stderr.lines().filter(|l| !skip(l)).collect();
        ls.sort();
        ls
    }
}

fn setup_clippy_ws(sb: &Sandbox) -> PathBuf {
    let ws = sb.write_files("ws", &[
        ("Cargo.toml", "[workspace]\nmembers = [\"app\", \"util\"]\nresolver = \"2\"\n"),
        ("app/Cargo.toml", "[package]\nname=\"app\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[dependencies]\nutil={path=\"../util\"}\n"),
        ("app/src/main.rs", "fn main() { println!(\"{}\", util::add(1, 2)); }\n"),
        ("util/Cargo.toml", "[package]\nname=\"util\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[dependencies]\noutside={path=\"../../outside\"}\n"),
        ("util/src/lib.rs", "//! Docs.\npub fn add(a: u32, b: u32) -> u32 { let leftover = 1; return outside::add(a, b); }\n"),
    ]);
    sb.write_crate("outside", "outside", "src/lib.rs", "//! Docs.\n/// Adds.\npub fn add(a: u32, b: u32) -> u32 { a + b }\n", "");
    common::write_executable(&sb.join("bin/clippy-driver"), STAND_IN_CLIPPY);
    ws
}

fn clippy_forge(sb: &Sandbox, ws: &Path) -> Command {
    let mut cmd = Command::new(FORGE);
    common::clean_env(&mut cmd);
    for (k, _) in std::env::vars_os() {
        let s = k.to_string_lossy();
        if s.starts_with("CLIPPY_") || s == "SYSROOT" { cmd.env_remove(&k); }
    }
    cmd.current_dir(ws).env("FORGE_HOME", sb.home()).env("CARGO_HOME", sb.home().join("cargo-home")).env("FORGE_VERBOSE", "1").env("CARGO_NET_OFFLINE", "true");
    cmd
}

#[test]
fn check_and_clippy_units_use_store_with_flags_configs_and_diagnostics() {
    let sb = Sandbox::new_canon("clippy-check");
    let ws = setup_clippy_ws(&sb);
    let clean = || { let _ = fs::remove_dir_all(ws.join("target")); };
    let clippy_cmd = |args: &[&str], lints: &[&str]| {
        let mut c = clippy_forge(&sb, &ws);
        let joined: String = lints.iter().map(|l| format!("{l}{CLIPPY_SEP}")).collect();
        c.arg("check").args(args).env("RUSTC_WORKSPACE_WRAPPER", sb.join("bin/clippy-driver")).env("CLIPPY_ARGS", joined);
        c
    };
    let clippy = |args: &[&str], lints: &[&str]| ClippyRun::of(clippy_cmd(args, lints).output().unwrap());
    let check = |args: &[&str]| ClippyRun::of(clippy_forge(&sb, &ws).arg("check").args(args).output().unwrap());
    let all = &["app", "outside", "util"][..];
    let members = &["app", "util"][..];

    // 1. Cold clippy -> warm hit replays identical diagnostics & JSON messages.
    let cold = clippy(&[], &[]).expect(true, &[], all);
    assert!(cold.stderr.contains("unused variable"));
    clean();
    assert_eq!(clippy(&[], &[]).expect(true, all, &[]).diagnostics(), cold.diagnostics());
    clean();
    let json_raw = clippy(&["--message-format=json", "--no-store"], &[]).expect(true, &[], &[]);
    clean();
    assert_eq!(clippy(&["--message-format=json"], &[]).expect(true, all, &[]).messages, json_raw.messages);
    clean();

    // 2. Lint flags (`-Dwarnings` fails & never stores; `-Wunreachable-pub` keys separately) + `clippy.toml`.
    let denied = clippy(&[], &["-Dwarnings"]);
    assert!(!denied.ok && denied.hits == set(&["outside"]));
    clean();
    clippy(&[], &["-Wunreachable-pub"]).expect(true, &["outside"], members);
    clean();
    clippy(&[], &["-Wunreachable-pub"]).expect(true, all, &[]);
    clean();

    sb.write("ws/util/clippy.toml", "too-many-arguments-threshold = 1\n");
    let cfg = clippy(&[], &[]);
    assert!(cfg.ok && cfg.compiled.contains("util") && cfg.stderr.contains("missing documentation"));
    clean();
    assert!(clippy(&[], &[]).expect(true, all, &[]).stderr.contains("missing documentation"));
    fs::remove_file(ws.join("util/clippy.toml")).unwrap();
    clean();

    // 3. `check` has distinct cache entries from `clippy`, handles `--all-targets`, and does not feed `build`.
    let ch = check(&["--all-targets"]);
    assert!(ch.ok && ch.compiled.contains("util"));
    clean();
    check(&["--all-targets"]).expect(true, all, &[]);
    let built = ClippyRun::of(clippy_forge(&sb, &ws).args(["build", "--llvm"]).output().unwrap());
    assert!(built.ok && built.compiled.contains("util"));
    clean();

    // 4. `CLIPPY_DISABLE_DOCS_LINKS` + driver binary change invalidate clippy keys.
    clippy(&[], &[]);
    clippy(&[], &[]).expect(true, &[], &[]);
    let mut unlinked = clippy_cmd(&[], &[]);
    unlinked.env("CLIPPY_DISABLE_DOCS_LINKS", "1");
    ClippyRun::of(unlinked.output().unwrap()).expect(true, &[], members);
    clean();
    common::write_executable(&sb.join("bin/clippy-driver"), &format!("{STAND_IN_CLIPPY}# v2\n"));
    assert_eq!(clippy(&[], &[]).hits, set(&["outside"]));

    // 5. Direct wrapper: text diagnostics preserve color/width flags & bare driver resolves via PATH.
    let rustc_bin = {
        let out = Command::new(common::toolchain_rustc()).args(["--print", "sysroot"]).output().unwrap();
        format!("{}/bin/rustc", stdout(&out).trim())
    };
    let direct_wrapper = |compiler: &[&str], flags: &[&str], env: &BTreeMap<&str, String>| -> (String, Output) {
        let out_dir = sb.join("direct/target/debug/deps");
        fs::create_dir_all(&out_dir).unwrap();
        for e in fs::read_dir(&out_dir).unwrap().flatten().filter(|e| e.path().is_file()) { let _ = fs::remove_file(e.path()); }
        sb.write("direct/target/CACHEDIR.TAG", "");
        sb.write("direct/session", "");
        let output = clippy_forge(&sb, &sb.join("direct"))
            .args(compiler)
            .args(["--crate-name", "direct", "--edition=2021", "src/lib.rs", "--crate-type", "lib", "--emit=dep-info,metadata", "-Cextra-filename=-1", "--out-dir"])
            .arg(&out_dir).args(flags)
            .env("__FORGE_WRAPPER", "1").env("__FORGE_STORE", sb.home().join("store"))
            .env("__FORGE_RUSTC_ID", "direct").env("__FORGE_SESSION", sb.join("direct/session")).envs(env).output().unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
        let sess = fs::read_to_string(sb.join("direct/session")).unwrap();
        (sess.split('\t').next().unwrap().to_string(), output)
    };
    sb.write("direct/src/lib.rs", "pub fn f() { let a_very_long_unused_variable_name = \"and a long string literal\"; }\n");
    let mut rendered = BTreeSet::new();
    for flags in [&[][..], &["--color=always"], &["--diagnostic-width=40"]] {
        let (k1, o1) = direct_wrapper(&[&rustc_bin], flags, &BTreeMap::new());
        let (k2, o2) = direct_wrapper(&[&rustc_bin], flags, &BTreeMap::new());
        assert_eq!((k1.as_str(), k2.as_str(), &o1.stderr), ("miss", "hit", &o2.stderr));
        assert!(rendered.insert(o1.stderr));
    }
    sb.write("direct/src/lib.rs", "pub fn f() {}\n");
    assert_eq!(direct_wrapper(&[&rustc_bin], &[], &BTreeMap::new()).0, "miss");
    assert_eq!(direct_wrapper(&[&rustc_bin], &["--color=always", "--diagnostic-width=40"], &BTreeMap::new()).0, "hit");

    for (d, extra) in [("p1", ""), ("p2", "# v2\n")] {
        common::write_executable(&sb.join(d).join("clippy-driver"), &format!("{STAND_IN_CLIPPY}{extra}"));
    }
    let bare = |d: &str| {
        let path = format!("{}:{}", sb.join(d).display(), std::env::var("PATH").unwrap());
        direct_wrapper(&["clippy-driver", &rustc_bin], &[], &BTreeMap::from([("PATH", path)])).0
    };
    assert_eq!([bare("p1"), bare("p1"), bare("p2"), bare("p2"), bare("p1")], ["miss", "hit", "miss", "hit", "hit"]);
    fs::copy(sb.join("p2/clippy-driver"), sb.join("p2/rustup")).unwrap();
    assert_eq!(bare("p2"), "miss");
}

// ---- rustdoc @argfile ----

#[test]
fn rustdoc_argfile_preserves_length_edits_dropped_backend_and_runs_real_doctest() {
    const BACKEND: &str = "-Zcodegen-backend=/forge/plugin";
    const MSVC: &[&str] = &["--crate-name", "app", "--edition=2021", "--test", "src/lib.rs", "--target", "x86_64-pc-windows-msvc"];

    let sb = Sandbox::new("rustdoc-argfile");
    for tool in ["rustdoc", "rustc"] {
        let log = sb.join(format!("{tool}.log"));
        common::fake_script(&sb.join(tool), &format!(
            "{{ for a in \"$@\"; do echo \"arg:$a\"; case \"$a\" in @*) sed 's/^/file:/' \"${{a#@}}\";; esac; done; echo \"RUSTC_BOOTSTRAP=${{RUSTC_BOOTSTRAP-unset}}\"; echo \"__FORGE_RUSTDOC=${{__FORGE_RUSTDOC-unset}}\"; }} > '{}'",
            log.display()
        ));
    }
    let mk_argfile = |name: &str, opts: &[&str]| -> (PathBuf, Vec<String>) {
        let mut args: Vec<String> = opts.iter().map(|s| s.to_string()).collect();
        for i in 0..1000 { args.extend(["--extern".into(), format!("dep_{i:04}={}/libdep_{i:04}.rlib", sb.path().display())]); }
        let p = sb.write(name, args.join("\n") + "\n");
        (p, args)
    };
    let run_rd = |args: &[&str], env: &[(&str, &str)]| {
        for t in ["rustdoc", "rustc"] { let _ = fs::remove_file(sb.join(format!("{t}.log"))); }
        let mut cmd = Command::new(FORGE);
        common::clean_env(&mut cmd);
        let out = cmd.current_dir(sb.path()).args(args)
            .env("FORGE_HOME", sb.home()).env("CARGO_HOME", sb.home().join("cargo-home")).env("FORGE_STORE", sb.join("store"))
            .env("__FORGE_RUSTDOC", sb.join("rustdoc")).env("__FORGE_HOST", "aarch64-apple-darwin")
            .envs(env.iter().copied()).output().unwrap();
        assert!(out.status.success(), "{}", combined(&out));
        out
    };
    let logged = |tool: &str, pfx: &str| -> Vec<String> {
        fs::read_to_string(sb.join(format!("{tool}.log"))).unwrap().lines().filter_map(|l| l.strip_prefix(pfx)).map(str::to_string).collect()
    };

    // 1. Doctest argfile gets `-Clinker=rust-lld` prepended while keeping the argfile untouched.
    let (af, args) = mk_argfile("cargo-af.1", &[MSVC, &[BACKEND]].concat());
    let at_af = format!("@{}", af.display());
    run_rd(&[&at_af], &[("__FORGE_RUSTDOC_BACKEND_FLAG", BACKEND), ("__FORGE_RUSTC_BOOTSTRAP", "1")]);
    assert_eq!(logged("rustdoc", "arg:"), ["-Clinker=rust-lld".to_string(), at_af.clone()]);
    assert_eq!(logged("rustdoc", "file:"), args);
    assert!(fs::read_to_string(sb.join("rustdoc.log")).unwrap().contains("\nRUSTC_BOOTSTRAP=1\n"));

    // 2. Non-test docs add nothing; options split across multiple argfiles / trailing `--test` still work.
    let (plain, _) = mk_argfile("cargo-af.2", &["--crate-name", "app", "--edition=2021", "src/lib.rs"]);
    let target_af = sb.write("target-af", "--target\nx86_64-pc-windows-msvc\n");
    let (at_plain, at_tgt) = (format!("@{}", plain.display()), format!("@{}", target_af.display()));
    run_rd(&[&at_plain, &at_tgt], &[]);
    assert_eq!(logged("rustdoc", "arg:"), [at_plain.clone(), at_tgt.clone()]);
    run_rd(&[&at_plain, &at_tgt, "--test"], &[]);
    assert_eq!(logged("rustdoc", "arg:"), ["-Clinker=rust-lld".to_string(), at_plain.clone(), at_tgt.clone(), "--test".into()]);

    // 3. Dropped backend flag (`RUSTC_BOOTSTRAP=-1` or wasm32 panic=unwind) uses a cleaned temp argfile and deletes it afterward.
    for (opts, env) in [
        (MSVC.to_vec(), vec![("RUSTC_BOOTSTRAP", "-1")]),
        (vec!["--test", "src/lib.rs", "--target=wasm32-unknown-unknown", "-Cpanic=unwind"], vec![("__FORGE_RUSTC_BOOTSTRAP", "1")]),
    ] {
        let (f, a) = mk_argfile("cargo-af.edit", &[&opts[..], &[BACKEND]].concat());
        let env_all = [&[("__FORGE_RUSTDOC_BACKEND_FLAG", BACKEND)][..], &env[..]].concat();
        run_rd(&[&format!("@{}", f.display())], &env_all);
        let rargs = logged("rustdoc", "arg:");
        let edited = rargs.last().unwrap().strip_prefix('@').unwrap();
        assert!(Path::new(edited) != f && !Path::new(edited).exists());
        let expected: Vec<_> = a.into_iter().filter(|x| x != BACKEND).collect();
        assert_eq!(logged("rustdoc", "file:"), expected);
    }

    // 4. `RUSTC_WRAPPER` with argfile stays rustc's, not rustdoc's.
    let rustc_s = sb.join("rustc");
    run_rd(&[rustc_s.to_str().unwrap(), &at_plain], &[("__FORGE_WRAPPER", "1")]);
    assert_eq!(logged("rustc", "arg:"), [at_plain]);
    assert!(!sb.join("rustdoc.log").exists());

    // 5. Real `rustdoc` runs a doctest from a large argfile with backend flag stripped.
    let sysroot = stdout(&Command::new(common::toolchain_rustc()).args(["--print", "sysroot"]).output().unwrap());
    let real_rd = Path::new(sysroot.trim()).join("bin/rustdoc");
    let lib = sb.write("lib.rs", "//! ```\n//! assert_eq!(6 * 7, 42);\n//! ```\n");
    let mut rargs = vec!["--crate-type".into(), "lib".into(), "--crate-name".into(), "argfile_doc".into(), "--edition=2021".into(), "--test".into(), lib.to_str().unwrap().into(), BACKEND.into()];
    rargs.extend((0..3000).map(|i| format!("--cfg=filler_{i:04}")));
    let real_af = sb.write("real-af", rargs.join("\n") + "\n");
    let out = run_rd(&[&format!("@{}", real_af.display())], &[("__FORGE_RUSTDOC", real_rd.to_str().unwrap()), ("__FORGE_RUSTDOC_BACKEND_FLAG", BACKEND), ("RUSTC_BOOTSTRAP", "-1")]);
    assert!(stdout(&out).contains("test result: ok. 1 passed"), "{}", combined(&out));
}

// ---- external Cargo subcommands (cargo-ndk, cargo-nextest, aliases) ----

#[test]
fn external_subcommands_route_through_forge_honour_aliases_flags_and_no_llvm_fallback() {
    let sb = Sandbox::new_canon("ext-subcmd");
    let ws = sb.write_crate("ws", "demo", "src/lib.rs", "pub fn val() -> u32 { 7 }\n#[test] fn it_works() { assert_eq!(val(), 7); }\n", "");
    let fake_backend = sb.write(format!("librustc_codegen_forge.{}", std::env::consts::DLL_EXTENSION), b"fake");
    let calls = sb.join("calls");
    let rustc_shim = sb.join("bin/rustc");
    common::fake_script(&rustc_shim, &format!(
        "crate=''; be=llvm; emit_link=0; prev=''\n\
         for a in \"$@\"; do\n\
           case \"$prev\" in --crate-name) crate=\"$a\";; -Z) case \"$a\" in codegen-backend=*) be=forge;; esac;; esac\n\
           case \"$a\" in --crate-name=*) crate=\"${{a#--crate-name=}}\";; -Zcodegen-backend=*) be=forge;; --emit=*link*) emit_link=1;; esac; prev=\"$a\"\n\
         done\n\
         if [ -n \"$crate\" ] && [ \"$emit_link\" = 1 ]; then\n\
           echo \"$crate $be strict=${{__FORGE_NO_LLVM_FALLBACK:-0}}\" >> {calls:?}\n\
           if [ \"${{TEST_FAIL_FORGE:-0}}\" = 1 ] && [ \"$be\" = forge ]; then echo '{{\"$message_type\":\"diagnostic\",\"message\":\"forge failed to compile demo.cgu.0: unsupported\"}}' >&2; exit 101; fi\n\
         fi\n\
         n=$#; i=0; skip=0\n\
         while [ $i -lt $n ]; do a=\"$1\"; shift; i=$((i+1)); [ $skip = 1 ] && {{ skip=0; continue; }}\n\
           case \"$a\" in -Zcodegen-backend=*) continue;; -Z) case \"${{1:-}}\" in codegen-backend=*) skip=1; continue;; esac;; esac\n\
           set -- \"$@\" \"$a\"\n\
         done\nexec {:?} \"$@\"",
        common::toolchain_rustc()
    ));
    let plugins = sb.join("plugins");
    let ndk_log = sb.join("ndk.log");
    common::fake_script(&plugins.join("cargo-ndk"), &format!("set -eu\necho \"args=$*\" >> {ndk_log:?}\n\"$CARGO\" --version | grep -q '^cargo '\n\"$CARGO\" metadata --no-deps --format-version 1 >/dev/null\nexec \"$CARGO\" build --no-store --offline"));
    common::fake_script(&plugins.join("cargo-nextest"), "set -eu\nexec \"$CARGO\" test --no-run --no-store --offline");
    common::fake_script(&plugins.join("cargo-stripwrap"), "RUSTC_WRAPPER='' exec \"$CARGO\" build --no-store --offline");
    let probe_log = sb.join("probe.log");
    common::fake_script(&plugins.join("cargo-probe"), &format!("touch {probe_log:?}\npwd -P\necho \"$CARGO\""));

    let run = |bin: &Path, args: &[&str], env: &[(&str, &str)]| {
        let _ = fs::remove_dir_all(ws.join("target"));
        let _ = fs::remove_file(&calls);
        let _ = fs::remove_file(&ndk_log);
        let _ = fs::remove_file(&probe_log);
        let mut cmd = Command::new(bin);
        common::clean_env(&mut cmd);
        let new_path = std::env::join_paths(std::iter::once(plugins.clone()).chain(std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()))).unwrap();
        cmd.current_dir(&ws).args(args)
            .env("PATH", new_path).env("FORGE_BACKEND", &fake_backend)
            .env("FORGE_CARGO", common::toolchain_cargo()).env("FORGE_RUSTC", &rustc_shim)
            .env("FORGE_HOME", sb.home()).env("CARGO_HOME", sb.home().join("cargo-home")).env("FORGE_STORE", sb.join("store"))
            .env("FORGE_NATIVE_CACHE", "0").env("CARGO_NET_OFFLINE", "true")
            .envs(env.iter().copied()).output().unwrap()
    };
    let forge = Path::new(FORGE);

    // 1. `forge ndk` routes through Forge & honours `--no-llvm-fallback`.
    let o1 = run(forge, &["ndk", "-t", "arm64-v8a", "build"], &[("FORGE_NO_LLVM_FALLBACK", "1")]);
    assert!(o1.status.success() && fs::read_to_string(&calls).unwrap().contains("demo forge strict=1\n") && fs::read_to_string(&ndk_log).unwrap().contains("args=ndk -t arm64-v8a build"), "{}", stderr(&o1));
    let o2 = run(forge, &["--no-llvm-fallback", "ndk", "-t", "arm64-v8a", "build"], &[("TEST_FAIL_FORGE", "1")]);
    assert!(!o2.status.success() && stderr(&o2).contains("--no-llvm-fallback forbids that") && !fs::read_to_string(&calls).unwrap_or_default().contains("demo llvm"));

    // 2. Custom binary symlink + `nextest` + Cargo `[alias]` + global Cargo flags + `-Zhelp` guard.
    let custom = sb.join("custom-bin/myforge");
    fs::create_dir_all(custom.parent().unwrap()).unwrap();
    std::os::unix::fs::symlink(FORGE, &custom).unwrap();
    sb.write("ws/.cargo/config.toml", "[alias]\nnt = \"nextest run\"\nq = \"-q probe\"\nloud = \"--verbose probe\"\n");
    for args in [&["nextest", "run"][..], &["nt"], &["--offline", "--color=never", "ndk", "build"]] {
        let out = run(&custom, args, &[("FORGE_NO_LLVM_FALLBACK", "1")]);
        assert!(out.status.success() && fs::read_to_string(&calls).unwrap().contains("demo forge"), "{args:?}: {}", stderr(&out));
    }
    let conflict = run(forge, &["-v", "q"], &[]);
    assert!(conflict.status.code() == Some(101) && stderr(&conflict).contains("cannot set both --verbose and --quiet") && !probe_log.exists());
    let zhelp = run(forge, &["-Zhelp", "probe"], &[]);
    assert!(zhelp.status.success() && stdout(&zhelp).contains("-Z unstable-options") && !probe_log.exists());

    // 3. `-C <sub-dir>` uses sub-dir for config & plugin cwd.
    let sub = ws.join("sub");
    sb.write("ws/sub/.cargo/config.toml", "[alias]\nconf = \"--config extra.toml probe\"\n");
    sb.write("ws/sub/extra.toml", "[net]\noffline = true\n");
    let cdir = run(forge, &["-Zunstable-options", "-C", "sub", "conf"], &[]);
    assert_eq!(stdout(&cdir), format!("{}\n{}\n", sub.canonicalize().unwrap().display(), forge.canonicalize().unwrap().display()));

    // 4. `--no-llvm-fallback` refuses bypass via Forge build flags before plugin or `RUSTC_WRAPPER=""` override.
    let b1 = run(forge, &["--no-store", "ndk", "build"], &[("FORGE_NO_LLVM_FALLBACK", "1")]);
    assert!(!b1.status.success() && stderr(&b1).contains("bypass Forge") && !calls.exists());
    let b2 = run(forge, &["stripwrap"], &[("FORGE_NO_LLVM_FALLBACK", "1")]);
    assert!(!b2.status.success() && stderr(&b2).contains("overrode RUSTC/RUSTC_WRAPPER/RUSTDOC"));
}
