//! Target/edit-loop fingerprint sharing, cross-toolchain shim isolation, and `--explain-misses`.
#![cfg(unix)]

mod common;

use common::{FORGE, Sandbox, stderr, stdout};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::Duration;

fn recompiled(what: &str, out: &Output) -> BTreeSet<String> {
    let e = stderr(out);
    assert!(out.status.success(), "{what} failed:\n{e}");
    e.lines()
        .filter_map(|l| {
            let r = l.trim_start();
            r.strip_prefix("Compiling ").or_else(|| r.strip_prefix("Checking "))?.split(' ').next().map(str::to_owned)
        })
        .collect()
}

fn run_cargo(cwd: &Path, args: &[&str], env: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(common::toolchain_cargo());
    common::clean_env(&mut cmd);
    cmd.current_dir(cwd).args(args).arg("--offline")
        .env("CARGO_HOME", cwd.parent().unwrap().join("cargo-home"))
        .env("RUSTC", common::toolchain_rustc()).env("CARGO_NET_OFFLINE", "true")
        .envs(env.iter().copied()).output().unwrap()
}

fn run_forge_be(sb: &Sandbox, cwd: &Path, args: &[&str], backend: Option<&Path>, env: &[(&str, &str)]) -> Output {
    let mut cmd = sb.forge_cmd(cwd, args, env);
    cmd.arg("--offline").env("FORGE_NATIVE_CACHE", "0");
    match backend {
        Some(p) => { cmd.env("FORGE_BACKEND", p); }
        None => { cmd.arg("--llvm"); }
    }
    cmd.output().unwrap()
}

// ---- Shared `./target` interoperability & edit loop ----

#[test]
fn shared_target_cargo_forge_interop_and_edit_loop() {
    let backend = common::find_matching_backend();
    let sb = Sandbox::new("shared-edit");
    let runs_log = sb.join("build_script_runs.log");
    let ws = sb.write_files("ws", &[
        ("Cargo.toml", "[workspace]\nmembers=[\"pm_helper\",\"build_helper\",\"pm\",\"mylib\",\"app\"]\nresolver=\"2\"\n[profile.dist]\ninherits=\"release\"\n"),
        ("pm_helper/Cargo.toml", "[package]\nname=\"pm_helper\"\nversion=\"0.1.0\"\nedition=\"2021\"\n"),
        ("pm_helper/src/lib.rs", "pub fn literal() -> &'static str { \"42u64\" }\n"),
        ("build_helper/Cargo.toml", "[package]\nname=\"build_helper\"\nversion=\"0.1.0\"\nedition=\"2021\"\n"),
        ("build_helper/src/lib.rs", "pub fn greeting() -> &'static str { \"hello\" }\n"),
        ("pm/Cargo.toml", "[package]\nname=\"pm\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[lib]\nproc-macro=true\n[dependencies]\npm_helper={path=\"../pm_helper\"}\n"),
        ("pm/src/lib.rs", "extern crate proc_macro;\n#[proc_macro] pub fn answer(_: proc_macro::TokenStream) -> proc_macro::TokenStream { pm_helper::literal().parse().unwrap() }\n"),
        ("mylib/Cargo.toml", "[package]\nname=\"mylib\"\nversion=\"0.1.0\"\nedition=\"2021\"\n"),
        ("mylib/src/lib.rs", "#[inline(never)] pub fn helper(n: u64) -> u64 { n.wrapping_mul(3).wrapping_add(1) }\n"),
        ("app/Cargo.toml", "[package]\nname=\"app\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[dependencies]\npm={path=\"../pm\"}\nmylib={path=\"../mylib\"}\n[build-dependencies]\nbuild_helper={path=\"../build_helper\"}\n"),
        ("app/build.rs", &format!("use std::io::Write;\nfn main() {{ writeln!(std::fs::OpenOptions::new().create(true).append(true).open({runs_log:?}).unwrap(), \"run\").unwrap(); println!(\"cargo:rustc-env=GREETING={{}}\", build_helper::greeting()); println!(\"cargo:rerun-if-changed=build.rs\"); }}\n")),
        ("app/src/main.rs", "fn main() { println!(\"{} {}\", env!(\"GREETING\"), mylib::helper(pm::answer!())); }\n#[test] fn ok() { assert_eq!(mylib::helper(42), 127); }\n"),
    ]);
    let bs_runs = || fs::read_to_string(&runs_log).map(|s| s.lines().count()).unwrap_or(0);

    // 1. `cargo check` <-> `forge check` <-> `forge build` share build.rs & proc-macros with 0 thrashing.
    assert!(run_cargo(&ws, &["check", "-p", "app"], &[]).status.success() && bs_runs() == 1);
    assert!(recompiled("forge check", &run_forge_be(&sb, &ws, &["check", "-p", "app", "--no-store"], backend.as_deref(), &[])).is_empty());
    let fb1 = recompiled("forge build", &run_forge_be(&sb, &ws, &["build", "-p", "app", "--no-store"], backend.as_deref(), &[]));
    assert!(!fb1.contains("pm") && !fb1.contains("build_helper") && bs_runs() == 1);
    assert_eq!(stdout(&Command::new(ws.join("target/debug/app")).output().unwrap()).trim(), "hello 127");
    assert!(recompiled("cargo check 2", &run_cargo(&ws, &["check", "-p", "app"], &[])).is_empty());
    assert!(recompiled("forge build 2", &run_forge_be(&sb, &ws, &["build", "-p", "app", "--no-store"], backend.as_deref(), &[])).is_empty());

    // 2. `forge test --no-run` -> `forge check` -> `forge build` edit loop recompiles nothing;
    //    editing `mylib` recompiles only `mylib` + `app` without touching host code or build.rs.
    recompiled("test --no-run", &run_forge_be(&sb, &ws, &["test", "--no-run", "-p", "app", "--no-store"], backend.as_deref(), &[]));
    for args in [&["check", "-p", "app", "--no-store"][..], &["build", "-p", "app", "--no-store"], &["test", "--no-run", "-p", "app", "--no-store"]] {
        assert!(recompiled("settled", &run_forge_be(&sb, &ws, args, backend.as_deref(), &[])).is_empty());
    }
    std::thread::sleep(Duration::from_millis(50));
    fs::write(ws.join("mylib/src/lib.rs"), "#[inline(never)] pub fn helper(n: u64) -> u64 { n.wrapping_mul(3).wrapping_add(2) }\n").unwrap();
    let edited = recompiled("after edit", &run_forge_be(&sb, &ws, &["build", "-p", "app", "--no-store"], backend.as_deref(), &[]));
    assert!(edited.contains("mylib") && edited.contains("app") && !edited.contains("pm") && !edited.contains("build_helper") && bs_runs() == 1);

    // 3. With Forge backend: plain cargo <-> forge build toggles codegen cleanly while preserving host code,
    //    custom profiles (`--profile dist`), and `CARGO_CACHE_RUSTC_INFO=0` invalidation.
    if let Some(plugin) = backend.as_deref() {
        let bin = ws.join("target/debug/app");
        let forge_bytes = fs::read(&bin).unwrap();
        let cb = recompiled("cargo build", &run_cargo(&ws, &["build", "-p", "app"], &[("CARGO_CACHE_RUSTC_INFO", "0")]));
        assert!(cb.contains("mylib") && cb.contains("app") && !cb.contains("pm") && bs_runs() == 1);
        let llvm_bytes = fs::read(&bin).unwrap();
        assert_ne!(llvm_bytes, forge_bytes);
        let fb = recompiled("forge after cargo", &run_forge_be(&sb, &ws, &["build", "-p", "app", "--no-store"], Some(plugin), &[]));
        assert!(fb.contains("mylib") && fb.contains("app") && !fb.contains("pm") && bs_runs() == 1);
        assert_ne!(fs::read(&bin).unwrap(), llvm_bytes);

        // Custom profile `--profile dist` and `--llvm` toggle.
        recompiled("cargo dist", &run_cargo(&ws, &["build", "-p", "app", "--profile", "dist"], &[]));
        let c_dist = fs::read(ws.join("target/dist/app")).unwrap();
        assert!(recompiled("forge dist", &run_forge_be(&sb, &ws, &["build", "-p", "app", "--profile", "dist", "--no-store"], Some(plugin), &[])).contains("app"));
        assert_ne!(fs::read(ws.join("target/dist/app")).unwrap(), c_dist);
        assert!(recompiled("forge --llvm", &run_forge_be(&sb, &ws, &["build", "-p", "app", "--no-store"], None, &[])).contains("app"));
        assert!(recompiled("forge --llvm warm", &run_forge_be(&sb, &ws, &["build", "-p", "app", "--no-store"], None, &[])).is_empty());
    }
}

// ---- Cross-toolchain proxy/shim isolation ----

#[test]
fn proxy_shims_isolate_toolchains_and_unwrap_for_external_path_deps() {
    let sb = Sandbox::new_canon("cross-tc");
    let real_cargo = common::toolchain_cargo();
    let real_rustc = common::toolchain_rustc();
    let sysroot = PathBuf::from(stdout(&Command::new(&real_rustc).args(["--print", "sysroot"]).output().unwrap()).trim());
    let direct_rustc = sysroot.join("bin/rustc");
    let direct_cargo = if sysroot.join("bin/cargo").is_file() { sysroot.join("bin/cargo") } else { real_cargo.clone() };

    let log = sb.join("inv.log");
    let shim_cargo = sb.join("shims/cargo");
    let shim_rustc = sb.join("shims/rustc");
    common::fake_script(&shim_cargo, &format!("exec {real_cargo:?} \"$@\""));
    common::fake_script(&shim_rustc, &format!(r#"set -eu
resolve() {{
  [ -n "${{RUSTUP_TOOLCHAIN:-}}" ] && {{ printf '%s' "$RUSTUP_TOOLCHAIN"; return; }}
  d="$PWD"
  while :; do
    [ -f "$d/rust-toolchain.toml" ] && {{ sed -n 's/^[[:space:]]*channel[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' "$d/rust-toolchain.toml" | head -n1; return; }}
    p=$(dirname "$d"); [ "$p" = "$d" ] && {{ printf '1.99.1'; return; }}; d="$p"
  done
}}
ch=$(resolve)
case "$ch" in
  1.100.1*) rel=1.100.1; s=222222222; f=2222222222222222222222222222222222222222; dt=2026-11-25 ;;
  *) rel=1.99.1; s=111111111; f=1111111111111111111111111111111111111111; dt=2026-10-01 ;;
esac
if [ "$#" -eq 1 ] && [ "$1" = -vV ]; then
  {real_rustc:?} -vV | awk -v r="$rel" -v s="$s" -v f="$f" -v d="$dt" 'NR==1{{print "rustc "r" ("s" "d")";next}} /^commit-hash: /{{print "commit-hash: "f;next}} /^commit-date: /{{print "commit-date: "d;next}} /^release: /{{print "release: "r;next}} {{print}}'
  exit 0
fi
[ -n "${{__FORGE_RUSTC_ID:-}}" ] && printf 'commit=%s id=%s\n' "${{__FORGE_RUSTC_COMMIT:-}}" "$__FORGE_RUSTC_ID" >> {log:?}
exec {real_rustc:?} "$@""#));

    let mk_wt = |name: &str, ch: Option<&str>| {
        let wt = sb.write_crate(name, "demo", "src/lib.rs", "pub fn answer() -> u32 { 42 }\n", "");
        if let Some(c) = ch { sb.write(wt.join("rust-toolchain.toml"), format!("[toolchain]\nchannel = \"{c}\"\n")); }
        wt
    };
    let (wt1, wt2, wt_env) = (mk_wt("wt-199", Some("1.99.1")), mk_wt("wt-1100", Some("1.100.1")), mk_wt("wt-env", None));
    let store = sb.join("store");
    let run_shim = |cwd: &Path, args: &[&str], env: &[(&str, &str)]| {
        let _ = fs::remove_file(&log);
        let mut cmd = sb.forge_cmd(cwd, args, env);
        cmd.env("FORGE_CARGO", &shim_cargo).env("FORGE_RUSTC", &shim_rustc).env("FORGE_STORE", &store).env("FORGE_VERBOSE", "1").env("FORGE_NATIVE_CACHE", "0");
        cmd.output().unwrap()
    };
    let last_env = || {
        let l = fs::read_to_string(&log).unwrap();
        let line = l.lines().next().unwrap();
        let get = |k: &str| line.split_whitespace().find_map(|t| t.strip_prefix(k)).unwrap().to_owned();
        (get("commit="), get("id="))
    };

    // 1. Different worktrees & in-place bump & RUSTUP_TOOLCHAIN env never collide or poison store.
    let o1 = run_shim(&wt1, &["build", "--llvm", "--offline"], &[]);
    assert!(o1.status.success() && stderr(&o1).contains("miss demo "), "{}", stderr(&o1));
    let (c1, id1) = last_env();
    let o2 = run_shim(&wt2, &["build", "--llvm", "--offline"], &[]);
    assert!(o2.status.success() && stderr(&o2).contains("miss demo ") && !stderr(&o2).contains("hit demo "), "{}", stderr(&o2));
    let (c2, id2) = last_env();
    assert_ne!((c1.as_str(), id1.as_str()), (c2.as_str(), id2.as_str()));

    fs::write(wt1.join("rust-toolchain.toml"), "[toolchain]\nchannel = \"1.100.1\"\n").unwrap();
    fs::remove_dir_all(wt1.join("target")).unwrap();
    assert!(stderr(&run_shim(&wt1, &["build", "--llvm", "--offline"], &[])).contains("hit demo "));
    assert!(stderr(&run_shim(&wt_env, &["build", "--llvm", "--offline"], &[("RUSTUP_TOOLCHAIN", "1.99.1")])).contains("hit demo "));

    // 2. Unwrappable cwd-dependent shim never poisons store for external path dep with different channel.
    let ext = sb.write_crate("ext_dep", "ext_dep", "src/lib.rs", "pub fn v() -> u32 { 7 }\n", "");
    sb.write(ext.join("rust-toolchain.toml"), "[toolchain]\nchannel = \"1.99.1\"\n");
    let wt_u = sb.write_crate("wt-unwrap", "demo_u", "src/lib.rs", "pub fn v() -> u32 { ext_dep::v() }\n", "[dependencies]\next_dep={path=\"../ext_dep\"}\n");
    sb.write(wt_u.join("rust-toolchain.toml"), "[toolchain]\nchannel = \"1.100.1\"\n");
    let ou = run_shim(&wt_u, &["build", "--llvm", "--offline"], &[]);
    let eu = stderr(&ou);
    assert!(ou.status.success() && eu.contains("miss demo_u ") && !eu.lines().any(|l| l.contains("ext_dep") && l.contains("stored")), "{eu}");

    // 3. Cwd-dependent shim unwraps via `--print sysroot` so external path dep compiles under direct toolchain-b
    //    and subsequent direct build hits every store entry.
    let poison = sb.join("poison.log");
    let unwrap_rustc = sb.join("shims/unwrap-rustc");
    common::fake_script(&unwrap_rustc, &format!(r#"set -eu
d="$PWD"; ch=toolchain-a
while :; do
  if [ -f "$d/rust-toolchain.toml" ]; then ch=$(sed -n 's/^[[:space:]]*channel[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' "$d/rust-toolchain.toml" | head -n1); break; fi
  p=$(dirname "$d"); [ "$p" = "$d" ] && break; d="$p"
done
if [ "$ch" != toolchain-b ]; then echo "WRONG $ch $PWD" >> {poison:?}; exit 42; fi
exec {direct_rustc:?} "$@""#));
    let ep = sb.write_crate("ep", "ep", "src/lib.rs", "pub fn a() -> u32 { 20 }\n", "");
    sb.write(ep.join("rust-toolchain.toml"), "[toolchain]\nchannel = \"toolchain-a\"\n");
    let wb = sb.write_crate("wb", "app_b", "src/lib.rs", "pub fn t() -> u32 { ep::a() }\n", "[dependencies]\nep={path=\"../ep\"}\n");
    sb.write(wb.join("rust-toolchain.toml"), "[toolchain]\nchannel = \"toolchain-b\"\n");
    let store2 = sb.join("store2");
    let o_u1 = sb.forge_cmd(&wb, &["build", "--llvm", "--offline"], &[("FORGE_CARGO", direct_cargo.to_str().unwrap()), ("FORGE_RUSTC", unwrap_rustc.to_str().unwrap()), ("FORGE_STORE", store2.to_str().unwrap()), ("FORGE_VERBOSE", "1"), ("FORGE_NATIVE_CACHE", "0")]).output().unwrap();
    assert!(o_u1.status.success() && !poison.exists(), "{}", stderr(&o_u1));
    fs::remove_dir_all(wb.join("target")).unwrap();
    let o_u2 = sb.forge_cmd(&wb, &["build", "--llvm", "--offline"], &[("FORGE_CARGO", direct_cargo.to_str().unwrap()), ("FORGE_RUSTC", direct_rustc.to_str().unwrap()), ("FORGE_STORE", store2.to_str().unwrap()), ("FORGE_VERBOSE", "1"), ("FORGE_NATIVE_CACHE", "0")]).output().unwrap();
    assert!(o_u2.status.success() && stderr(&o_u2).contains("hit ep ") && stderr(&o_u2).contains("hit app_b "), "{}", stderr(&o_u2));
}

// ---- `--explain-misses` & `forge store explain` ----

#[test]
fn explain_misses_opt_in_diffing_escaping_and_build_script_probes() {
    let sb = Sandbox::new("explain");
    let store = sb.join("store");
    let files = &[
        ("Cargo.toml", "[workspace]\nmembers=[\"base\",\"app\"]\nresolver=\"2\"\n"),
        ("base/Cargo.toml", "[package]\nname=\"base\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[features]\nextra=[]\n"),
        ("base/src/lib.rs", "pub fn value() -> u32 { if cfg!(feature = \"extra\") { 2 } else { 1 } }\n"),
        ("app/Cargo.toml", "[package]\nname=\"app\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[dependencies]\nbase={path=\"../base\"}\n"),
        ("app/src/lib.rs", "pub fn twice() -> u32 { base::value() * 2 }\n"),
    ];
    let (a, b) = (sb.write_files("a", files), sb.write_files("b", files));
    let build = |cwd: &Path, args: &[&str], env: &[(&str, &str)]| -> (Vec<String>, String) {
        let _ = fs::remove_dir_all(cwd.join("target"));
        let mut cmd = sb.forge_cmd(cwd, &[&["build", "--llvm"], args].concat(), &[]);
        cmd.env("RUSTFLAGS", "").env("FORGE_STORE", &store).env("FORGE_NATIVE_CACHE", "0").env_remove("SOURCE_DATE_EPOCH").envs(env.iter().copied());
        let out = cmd.output().unwrap();
        let e = stderr(&out);
        assert!(out.status.success(), "{e}");
        let summary = e.lines().find(|l| l.contains("from the store")).unwrap().to_owned();
        let why = e.lines().skip_while(|l| !l.contains("--explain-misses")).skip(1).map(|l| l.trim_start_matches("forge:").trim().to_owned()).collect();
        (why, summary)
    };
    let explain = |args: &[&str]| Command::new(FORGE).args([&["store", "explain"], args].concat()).env("FORGE_HOME", sb.home()).env("FORGE_STORE", &store).output().unwrap();
    let key_files = || -> Vec<PathBuf> {
        let mut out = Vec::new();
        for pkg in fs::read_dir(store.join("v2/keys")).into_iter().flatten().flatten() {
            for f in fs::read_dir(pkg.path()).into_iter().flatten().flatten() { out.push(f.path()); }
        }
        out
    };

    // 1. Key records are opt-in; reused units record their key once `--explain-misses` is passed.
    let (why, sum) = build(&a, &[], &[]);
    assert!(why.is_empty() && sum.contains("0 units from the store, 2 compiled") && key_files().is_empty());
    assert!(stdout(&explain(&["base"])).contains("no stored unit of base has a key record"));
    let (why, sum) = build(&b, &["--explain-misses"], &[]);
    assert!(why.is_empty() && sum.contains("2 units from the store") && key_files().len() == 2);

    // 2. Miss reasons: cfg, features, env (secret value never printed), and source edit.
    assert_eq!(build(&b, &["--explain-misses"], &[("RUSTFLAGS", "--cfg forge_explain"), ("FORGE_SINGLE_FLIGHT", "0")]).0, ["2  cfg: added forge_explain"]);
    assert_eq!(build(&b, &["--explain-misses", "--features", "base/extra"], &[]).0, ["1  only dependencies differ: base changed", "1  features: added feature=\"extra\""]);
    let (why_env, _) = build(&b, &[], &[("FORGE_EXPLAIN_MISSES", "1"), ("SOURCE_DATE_EPOCH", "1700000000")]);
    assert!(why_env == ["2  env: added SOURCE_DATE_EPOCH"] && !why_env.concat().contains("1700000000"));
    fs::write(b.join("base/src/lib.rs"), "pub fn value() -> u32 { 3 }\n").unwrap();
    assert_eq!(build(&b, &["--explain-misses"], &[]).0, ["1  only dependencies differ: base changed", "1  sources or env!() values: src/lib.rs changed"]);

    // 3. `forge store explain` reports variants, validates specs, and escapes terminal control sequences.
    let rep = stdout(&explain(&["base"]));
    assert!(rep.starts_with("base 0.1.0 `base` (lib, src/lib.rs): 4 stored variants\n"), "{rep}");
    assert_eq!(explain(&["@0.1.0"]).status.code(), Some(2));
    let rec = key_files().into_iter().find(|p| fs::read_to_string(p).unwrap().contains("unit\tbase\t")).unwrap();
    let injected = fs::read_to_string(&rec).unwrap().replace("end\n", "item\tcfg\tx\x1b]8;;https://evil\x07click\x1b]8;;\x07\t0123456789abcdef\t\nend\n");
    fs::write(&rec, injected).unwrap();
    let esc_rep = stdout(&explain(&["base"]));
    assert!(!esc_rep.chars().any(|c| c.is_control() && c != '\n') && esc_rep.contains("\\u{1b}]8;;https://evil"), "{esc_rep:?}");

    // 4. Build-script feature probes compiled into OUT_DIR/probe are stored & reused without weakening watched-dir tracking.
    let probe = sb.write_files("probe", &[
        ("Cargo.toml", "[package]\nname=\"probe-pkg\"\nversion=\"0.1.0\"\nedition=\"2021\"\n"),
        ("src/lib.rs", "pub fn value() -> u32 { 42 }\n"),
        ("src/probe.rs", "pub fn p() -> u32 { 1 }\n"),
        ("watched/item.txt", "v1\n"),
        ("build.rs", r#"use std::{env, fs, path::Path, process::Command};
fn main() {
    println!("cargo:rerun-if-changed=src/probe.rs");
    println!("cargo:rerun-if-changed=watched");
    let sub = Path::new(&env::var_os("OUT_DIR").unwrap()).join("probe");
    fs::create_dir_all(&sub).unwrap();
    let rustc = env::var_os("RUSTC").unwrap();
    let mut cmd = match env::var_os("RUSTC_WRAPPER").filter(|w| !w.is_empty()) { Some(w) => { let mut c = Command::new(w); c.arg(rustc); c } None => Command::new(rustc) };
    assert!(cmd.args(["--cfg=probe_sub","--edition=2021","--crate-name=probe_pkg","--crate-type=lib","--cap-lints=allow","--emit=dep-info,metadata","--out-dir"]).arg(&sub).arg("src/probe.rs").status().unwrap().success());
    fs::remove_dir_all(&sub).unwrap();
}"#),
    ]);
    let run_p = |t: &str| {
        let mut cmd = sb.forge_cmd(&probe, &["build", "--llvm", "--explain-misses"], &[("CARGO_TARGET_DIR", sb.join(t).to_str().unwrap())]);
        cmd.env("FORGE_STORE", &store).env("FORGE_NATIVE_CACHE", "0");
        stderr(&cmd.output().unwrap())
    };
    assert!(run_p("tp1").contains("0 units from the store, 3 compiled (3 added to the store)"));
    let ep2 = run_p("tp2");
    assert!(ep2.contains("3 units from the store") && ep2.contains(" 0 compiled"), "{ep2}");
    fs::write(probe.join("watched/item.txt"), "v2\n").unwrap();
    std::thread::sleep(Duration::from_millis(50));
    let ep3 = run_p("tp3");
    assert!(ep3.contains("2 units from the store") && ep3.contains("OUT_DIR changed"), "{ep3}");
}
