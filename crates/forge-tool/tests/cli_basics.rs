//! Core CLI basics: help, version, signal/SIGPIPE exit, pass-through flags,
//! cargo aliases, `forge du`, toolchain pin, and `rforge`/`--bin-name`.

mod common;

use common::{FORGE, Sandbox, combined, stderr, stdout};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[test]
fn help_usage_and_plus_toolchain_dispatch() {
    let sb = Sandbox::new("help");
    let no_cargo = sb.join("no-such-cargo");
    let call = |args: &[&str]| {
        let mut cmd = Command::new(FORGE);
        common::clean_env(&mut cmd);
        cmd.args(args)
            .current_dir(sb.path())
            .env("FORGE_HOME", sb.home())
            .env("FORGE_CARGO", &no_cargo)
            .env("FORGE_OFFLINE", "1")
            .output()
            .unwrap()
    };

    for args in [&["--help"][..], &["-h"], &["help"], &["+nightly-2026-11-13", "--help"]] {
        let out = call(args);
        let (s, e) = (stdout(&out), stderr(&out));
        assert_eq!(out.status.code(), Some(0), "{args:?}: {e}");
        assert!(e.is_empty(), "{args:?}: {e}");
        for needle in ["usage:", "forge gen out.fir", "FORGE_TURBO=true|1", "FORGE_FAST_NOOP=1|shadow|0", "FORGE_CGU_CACHE=1|verify|0", "FORGE_LINKER=auto|wild|mold|lld|system"] {
            assert!(s.contains(needle), "{args:?}: missing {needle}\n{s}");
        }
    }

    // Bad option exits 2 on stderr.
    for (args, needle) in [
        (&["gen", "--bogus"][..], "usage:"),
        (&["store", "s3", "check", "--bogus"], "usage: forge store s3 check"),
        (&["audit", "--frobnicate"], "usage: forge audit"),
        (&["size", "--bogus"], "unknown option --bogus"),
        (&["self-update", "--bogus"], "unknown argument: --bogus"),
        (&["+nightly-2026-11-13", "doctor", "--json"], "usage: forge doctor"),
    ] {
        let out = call(args);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {}", combined(&out));
        assert!(out.stdout.is_empty() && stderr(&out).contains(needle), "{args:?}: {}", combined(&out));
    }

    // `forge help <cmd>` matches `forge <cmd> --help` without touching cargo.
    for cmd in ["store", "worktree", "du", "dist", "cross", "setup", "doctor", "self-update", "audit", "unused", "outdated", "size", "bloat", "timings", "watch", "docker"] {
        let a = call(&["help", cmd]);
        let b = call(&[cmd, "--help"]);
        assert_eq!((a.status.code(), a.stdout, a.stderr), (b.status.code(), b.stdout, b.stderr), "help {cmd}");
    }

    // Store subcommand `--help` never runs gc.
    let blob = sb.write("home/store/v2/blobs/ab/keep", b"keep");
    for (args, prefix) in [
        (&["store", "gc", "--all", "-h"][..], "usage: forge store gc"),
        (&["store", "verify", "--help"], "usage: forge store verify"),
        (&["store", "s3", "check", "--help"], "usage: forge store s3 check"),
        (&["+nightly-2026-11-13", "help", "doctor"], "usage: forge doctor"),
    ] {
        let out = call(args);
        assert_eq!(out.status.code(), Some(0), "{args:?}: {}", combined(&out));
        assert!(stdout(&out).starts_with(prefix) && out.stderr.is_empty(), "{args:?}: {}", combined(&out));
        assert!(blob.exists(), "{args:?} mutated store");
    }

    // Leading `+TOOLCHAIN` reaches built-ins; bare `+` does not.
    let sp = call(&["+nightly-2026-11-13", "store", "path"]);
    assert_eq!(sp.status.code(), Some(0));
    assert!(stdout(&sp).trim().ends_with("store"));
    let rustup = sb.join("empty-rustup");
    fs::create_dir_all(&rustup).unwrap();
    let missing = Command::new(FORGE)
        .args(["+forge-test-missing-tc", "doctor"])
        .current_dir(sb.path())
        .env("FORGE_HOME", sb.home())
        .env("RUSTUP_HOME", &rustup)
        .env_remove("FORGE_CARGO")
        .env_remove("FORGE_RUSTC")
        .env_remove("RUSTUP_TOOLCHAIN")
        .output()
        .unwrap();
    assert_eq!(missing.status.code(), Some(1));
    assert!(stdout(&missing).contains("FAIL  toolchain  toolchain `forge-test-missing-tc` not found"));
    for args in [&["+"][..], &["+", "doctor"], &["--", "+nightly", "build"]] {
        let out = call(args);
        assert_ne!(out.status.code(), Some(0), "{args:?}");
    }
}

#[test]
fn version_outputs_and_wrapper_forwarding() {
    let sb = Sandbox::new("version");
    let run = |args: &[&str], env: &[(&str, &Path)]| {
        let mut cmd = Command::new(FORGE);
        common::clean_env(&mut cmd);
        cmd.current_dir(sb.path()).args(args).env("FORGE_HOME", sb.home()).env("FORGE_STORE", sb.join("store"));
        for (k, v) in env {
            cmd.env(k, v);
        }
        cmd.output().unwrap()
    };
    let ok_out = |args: &[&str], env: &[(&str, &Path)]| {
        let out = run(args, env);
        let (s, e) = (stdout(&out), stderr(&out));
        assert!(out.status.success() && e.is_empty(), "{args:?}: {}\nstdout={s}\nstderr={e}", out.status);
        s
    };

    let missing = sb.join("no-such-cargo");
    let forge_lines = ok_out(&["--forge-version"], &[("FORGE_CARGO", &missing)]);
    let first = format!("{}\n", forge_lines.lines().next().unwrap());
    assert!((forge_lines.starts_with("forge v") || forge_lines.starts_with("forge nightly")) && forge_lines.contains("\nhost ") && !forge_lines.contains("cargo "));
    assert_eq!(ok_out(&["--forge-version"], &[]), forge_lines);
    for args in [&["--version"][..], &["-V"], &["+nightly", "-V"]] {
        assert_eq!(ok_out(args, &[("FORGE_CARGO", &missing)]), first, "{args:?}");
    }
    assert_eq!(ok_out(&["-vV"], &[("FORGE_CARGO", &missing)]), forge_lines);

    // Real cargo version comes second.
    let v = ok_out(&["--version"], &[]);
    assert!(v.strip_prefix(&first).is_some_and(|r| r.starts_with("cargo ") && r.lines().count() == 1), "{v}");
    let vv = ok_out(&["-vV"], &[]);
    assert!(vv.strip_prefix(&forge_lines).is_some_and(|r| r.starts_with("cargo ") && r.contains("\nrelease: ")), "{vv}");

    #[cfg(unix)]
    {
        let cargo = sb.join("cargo");
        common::fake_script(&cargo, r#"printf 'cargo 9.9.9 (fake)\nargs: %s\n' "$*""#);
        let env = [("FORGE_CARGO", cargo.as_path())];
        for args in [&["--version"][..], &["+nightly", "--version"], &["+1.100.1", "-V"]] {
            assert_eq!(ok_out(args, &env), format!("{first}cargo 9.9.9 (fake)\nargs: {}\n", args.join(" ")));
        }
        assert_eq!(ok_out(&["+nightly", "-vV"], &env), format!("{forge_lines}cargo 9.9.9 (fake)\nargs: +nightly -vV\n"));
        let out = run(&["--version", "--color", "never"], &env);
        assert!(out.status.success() && stdout(&out) == "cargo 9.9.9 (fake)\nargs: --version --color never\n");

        // Failing cargo still prints Forge's version and forwards cargo's stderr.
        let bad_cargo = sb.join("bad-cargo");
        common::fake_script(&bad_cargo, "echo \"error: toolchain '${1#+}' is not installed\" >&2\nexit 1");
        let out = run(&["+nope", "--version"], &[("FORGE_CARGO", &bad_cargo)]);
        assert_eq!((out.status.code(), stdout(&out), stderr(&out)), (Some(0), first, "error: toolchain 'nope' is not installed\n".into()));

        // As RUSTDOC or RUSTC_WRAPPER, version queries stay rustdoc's / rustc's.
        let marker = sb.join("cargo-ran");
        let trap_cargo = sb.join("trap-cargo");
        common::fake_script(&trap_cargo, &format!("touch '{}'", marker.display()));
        let rustdoc = sb.join("rustdoc");
        common::fake_script(&rustdoc, r#"printf 'rustdoc 9.9.9\nargs: %s\n' "$*""#);
        let rustc = sb.join("rustc");
        common::fake_script(&rustc, r#"printf 'rustc 9.9.9\nargs: %s\n' "$*""#);
        assert_eq!(ok_out(&["-vV"], &[("__FORGE_RUSTDOC", &rustdoc), ("FORGE_CARGO", &trap_cargo)]), "rustdoc 9.9.9\nargs: -vV\n");
        assert_eq!(ok_out(&[rustc.to_str().unwrap(), "-vV"], &[("__FORGE_WRAPPER", Path::new("1")), ("FORGE_CARGO", &trap_cargo)]), "rustc 9.9.9\nargs: -vV\n");
        assert!(!marker.exists());
    }
}

#[cfg(unix)]
#[test]
fn signal_exit_sigpipe_and_pass_through_flags() {
    use std::os::fd::OwnedFd;
    use std::os::unix::net::UnixStream;
    use std::os::unix::process::ExitStatusExt;
    use std::process::Stdio;

    // 1. Closed stdout ends via SIGPIPE without panicking.
    let (out_fd, reader) = UnixStream::pair().unwrap();
    drop(reader);
    let piped = Command::new(FORGE).arg("--forge-version").stdout(Stdio::from(OwnedFd::from(out_fd))).stderr(Stdio::piped()).output().unwrap();
    assert!(!stderr(&piped).contains("panicked") && piped.status.signal() == Some(13), "{:?} {}", piped.status, stderr(&piped));

    // 2. Pass-through flags: built-ins strip forge flags; third-party subcommands receive all args.
    let sb = Sandbox::new("passthrough");
    let echo_cargo = sb.join("cargo");
    common::fake_script(&echo_cargo, "for a in \"$@\"; do echo \"$a\"; done");
    let cargo_args = |args: &[&str]| -> Vec<String> {
        let mut cmd = Command::new(FORGE);
        common::clean_env(&mut cmd);
        let out = cmd.args(args).current_dir(sb.path()).env("FORGE_CARGO", &echo_cargo).env("FORGE_HOME", sb.home()).output().unwrap();
        assert!(out.status.success(), "{}", stderr(&out));
        stdout(&out).lines().map(str::to_owned).collect()
    };
    assert_eq!(cargo_args(&["--llvm", "clean", "-q", "-p", "a"]), ["clean", "-q", "-p", "a"]);
    assert_eq!(cargo_args(&["--power", "eco", "--no-store", "tree", "-q", "--llvm"]), ["tree", "-q"]);
    assert_eq!(cargo_args(&["--power=eco", "-q", "uninstall", "x", "--", "--llvm"]), ["-q", "uninstall", "x", "--", "--llvm"]);
    assert_eq!(cargo_args(&["-q", "frobnicate", "--llvm", "--power", "eco"]), ["-q", "frobnicate", "--llvm", "--power", "eco"]);

    // 3. `forge run` propagates signal death as 128 + signo.
    let app = sb.write_crate(
        "sigapp",
        "app",
        "src/main.rs",
        "fn main() { match std::env::args().nth(1).as_deref() { Some(\"abort\") => std::process::abort(), _ => { std::process::Command::new(\"kill\").args([\"-TERM\", &std::process::id().to_string()]).status().unwrap(); loop { std::thread::park() } } } }\n",
        "",
    );
    let target = sb.join("target");
    for (how, code) in [("abort", 134), ("term", 143)] {
        let out = sb.run_forge(&app, &["--llvm", "run", "--offline", "-q", "--", how], &[("CARGO_TARGET_DIR", target.to_str().unwrap())]);
        assert_eq!(out.status.code(), Some(code), "{how}: {}", stderr(&out));
    }
}

#[test]
fn cargo_aliases_expand_stop_at_double_dash_and_reject_cycles_or_empty() {
    let sb = Sandbox::new("alias");
    let make = |name: &str, cfg: &str| {
        let dir = sb.write_crate(
            name,
            "app",
            "src/main.rs",
            "fn main() { let a: Vec<String> = std::env::args().skip(1).collect(); println!(\"release {} args {a:?}\", !cfg!(debug_assertions)); }\n",
            "",
        );
        sb.write(dir.join(".cargo/config.toml"), cfg);
        dir
    };
    let target = sb.join("target");
    let t_str = target.to_str().unwrap();

    // String, list, chained, and `--`-terminated aliases.
    let p1 = make("ok", "[alias]\nrr = \"run --release\"\nrq = [\"rr\", \"-q\"]\nbr = [\"build\", \"--release\"]\nxtv = [\"run\", \"--\"]\n");
    let out = sb.run_forge(&p1, &["--llvm", "br", "--offline"], &[("CARGO_TARGET_DIR", t_str)]);
    assert!(out.status.success() && stderr(&out).contains("compiling with LLVM"), "{}", stderr(&out));
    for alias in ["rr", "rq"] {
        let out = sb.run_forge(&p1, &["--llvm", alias, "--offline"], &[("CARGO_TARGET_DIR", t_str)]);
        assert!(out.status.success() && stdout(&out).trim() == "release true args []", "{alias}: {}", combined(&out));
    }
    let out = sb.run_forge(&p1, &["xtv", "--llvm", "foo"], &[("CARGO_TARGET_DIR", t_str)]);
    assert!(out.status.success() && stdout(&out).trim() == "release false args [\"--llvm\", \"foo\"]" && !stderr(&out).contains("compiling with LLVM: --llvm"), "{}", combined(&out));
    let out = sb.run_forge(&p1, &["--llvm", "xtv", "--llvm", "foo"], &[("CARGO_TARGET_DIR", t_str)]);
    assert!(out.status.success() && stdout(&out).trim() == "release false args [\"--llvm\", \"foo\"]" && stderr(&out).contains("compiling with LLVM: --llvm"), "{}", combined(&out));

    // Cyclic and empty aliases fail safely via Cargo.
    let p2 = make("bad", "[alias]\naa = \"bb\"\nbb = \"aa\"\nempty = \"\"\nempty_arr = []\n");
    let cyc = sb.run_forge(&p2, &["aa"], &[("CARGO_TARGET_DIR", t_str)]);
    assert!(!cyc.status.success() && stderr(&cyc).contains("recursive"), "{}", stderr(&cyc));
    for (alias, next) in [("empty", "run"), ("empty_arr", "build")] {
        let out = sb.run_forge(&p2, &[alias, next], &[("CARGO_TARGET_DIR", t_str)]);
        assert!(!out.status.success() && stdout(&out).trim().is_empty() && stderr(&out).contains("is empty"), "{}", combined(&out));
    }
}

#[cfg(unix)]
#[test]
fn du_counts_hardlinks_repeats_and_nested_dirs_once() {
    let sb = Sandbox::new_canon("du");
    let du = |dirs: &[&Path]| -> Vec<String> {
        let out = Command::new(FORGE).arg("du").args(dirs).env("FORGE_HOME", sb.home()).env("FORGE_STORE", sb.join("store")).output().unwrap();
        assert!(out.status.success(), "{}", stderr(&out));
        let s = stdout(&out);
        let lines: Vec<&str> = s.lines().filter(|l| !l.starts_with(' ')).collect();
        assert_eq!(lines.len(), dirs.len(), "{s}");
        dirs.iter().zip(lines).map(|(d, l)| l.strip_prefix(&format!("{}: ", d.display())).unwrap().to_owned()).collect()
    };
    fn sizes(r: &str) -> (&str, &str, &str) {
        let (a, rest) = r.split_once(" allocated across files, ").unwrap();
        let (sh, rest) = rest.split_once(" shared with clones, ").unwrap();
        (a, sh, rest.strip_suffix(" exclusive to individual files").unwrap())
    }
    let nothing = ("0 B", "0 B", "0 B");

    let (a, b) = (sb.join("a"), sb.join("b"));
    fs::create_dir_all(&a).unwrap();
    fs::create_dir_all(&b).unwrap();
    fs::write(a.join("file"), vec![7u8; 128 * 1024]).unwrap();
    fs::hard_link(a.join("file"), b.join("file")).unwrap();
    let r = du(&[&a, &b]);
    let (alloc, shared, excl) = sizes(&r[0]);
    assert!(alloc != "0 B" && (shared, excl) == (alloc, "0 B") && sizes(&r[1]) == nothing, "{r:?}");

    // Repeated operand.
    let c = sb.join("c");
    fs::create_dir_all(&c).unwrap();
    fs::write(c.join("file"), vec![8u8; 128 * 1024]).unwrap();
    let r = du(&[&c, &c]);
    assert_eq!(r[0], du(&[&c])[0]);
    assert_eq!(sizes(&r[1]), nothing);

    // Nested directory operand.
    let (outer, inner) = (sb.join("outer"), sb.join("outer/inner"));
    fs::create_dir_all(&inner).unwrap();
    fs::write(outer.join("top"), vec![9u8; 64 * 1024]).unwrap();
    fs::write(inner.join("deep"), vec![10u8; 1024 * 1024]).unwrap();
    let (oa, ia) = (du(&[&outer]).remove(0), du(&[&inner]).remove(0));
    let r = du(&[&outer, &inner]);
    assert!(r[0] == oa && sizes(&r[1]) == nothing, "{r:?}");
    let r = du(&[&inner, &outer]);
    assert!(r[0] == ia && sizes(&r[1]).0 != "0 B" && sizes(&r[1]).0 != sizes(&oa).0, "{r:?}");
}

#[test]
fn e2e_scripts_use_the_pinned_toolchain() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests");
    let mut offenders = Vec::new();
    let mut scripts = 0;
    for entry in fs::read_dir(&tests).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "sh") {
            continue;
        }
        scripts += 1;
        for (n, line) in fs::read_to_string(&path).unwrap().lines().enumerate() {
            let code = line.split('#').next().unwrap_or("");
            if code.contains("+nightly") || code.contains("TOOLCHAIN=${TOOLCHAIN:-nightly}") {
                offenders.push(format!("{}:{}: {}", path.display(), n + 1, line.trim()));
            }
        }
    }
    assert!(scripts > 10 && offenders.is_empty(), "scripts={scripts} offenders:\n{}", offenders.join("\n"));
}

#[cfg(unix)]
mod bin_name {
    use super::*;
    use std::os::unix::fs::symlink;

    #[cfg(not(target_os = "linux"))]
    const PLUGIN: &str = "librustc_codegen_forge.dylib";
    #[cfg(target_os = "linux")]
    const PLUGIN: &str = "librustc_codegen_forge.so";
    const DLL: &str = std::env::consts::DLL_EXTENSION;
    const PINNED: &str = "nightly-2026-11-13";
    #[cfg(not(any(all(target_os = "linux", target_env = "gnu", any(target_arch = "aarch64", target_arch = "x86_64")), all(target_os = "macos", target_arch = "x86_64"))))]
    const HOST: &str = "aarch64-apple-darwin";
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    const HOST: &str = "x86_64-apple-darwin";
    #[cfg(all(target_os = "linux", target_env = "gnu", target_arch = "aarch64"))]
    const HOST: &str = "aarch64-unknown-linux-gnu";
    #[cfg(all(target_os = "linux", target_env = "gnu", target_arch = "x86_64"))]
    const HOST: &str = "x86_64-unknown-linux-gnu";

    fn setup_bin_sandbox(tag: &str) -> Sandbox {
        let sb = Sandbox::new_canon(tag);
        let primary: u32 = String::from_utf8(Command::new("id").arg("-g").output().unwrap().stdout).unwrap().trim().parse().unwrap();
        std::os::unix::fs::chown(sb.path(), None, Some(primary)).unwrap();
        sb.write_crate("project", "demo", "src/lib.rs", "", "");
        fs::create_dir_all(sb.join("path")).unwrap();
        sb.write(PLUGIN, format!("\0@rpath/librustc_driver-0011223344556677.{DLL}\0"));
        fs::create_dir_all(sb.join("src-bin")).unwrap();
        assert!(Command::new("cp").arg(FORGE).arg(sb.join("src-bin/forge")).status().unwrap().success());
        let tc = sb.join(format!("rustup/toolchains/{PINNED}-{HOST}"));
        let ver = format!("rustc 1.102.0-nightly (8eb778d04)\\ncommit-hash: 8eb778d04\\nhost: {HOST}\\nrelease: 1.102.0-nightly\\n");
        common::fake_script(&tc.join("bin/rustc"), &format!("if [ \"$1\" = -vV ]; then printf '{ver}'; exit 0; fi\necho \"rustc $*\""));
        common::fake_script(&tc.join("bin/cargo"), "if [ \"$1\" = -vV ]; then echo 'cargo 1.102.0-nightly'; exit 0; fi\necho \"wrapper=$RUSTC_WRAPPER\"\nexec \"$RUSTC_WRAPPER\" \"$RUSTC\" --crate-name demo --edition=2021 src/lib.rs --crate-type lib --emit=link -C metadata=0 --out-dir \"$PWD/target\"");
        sb.write(tc.join(format!("lib/librustc_driver-0011223344556677.{DLL}")), "");
        sb
    }

    fn run_bin(sb: &Sandbox, exe: &Path, args: &[&str], env: &[(&str, &str)]) -> (i32, String, String) {
        let mut cmd = Command::new(exe);
        common::clean_env(&mut cmd);
        cmd.args(args)
            .current_dir(sb.join("project"))
            .env("FORGE_HOME", sb.home())
            .env("RUSTUP_HOME", sb.join("rustup"))
            .env("CARGO_HOME", sb.join("cargo-home"))
            .env("PATH", format!("{}:/usr/bin:/bin", sb.join("path").display()))
            .env("SHELL", "/bin/zsh")
            .env("__FORGE_ROSETTA", "0")
            .envs(env.iter().copied());
        let out = (0..20).find_map(|_| match cmd.output() {
            Ok(o) => Some(o),
            Err(e) if e.kind() == std::io::ErrorKind::ExecutableFileBusy => { std::thread::sleep(std::time::Duration::from_millis(10)); None }
            Err(e) => panic!("{e}"),
        }).unwrap();
        (out.status.code().unwrap(), stdout(&out), stderr(&out))
    }

    #[test]
    fn rforge_symlink_custom_bin_name_and_self_update() {
        // Default setup installs `bin/forge` + `bin/rforge -> forge`.
        let sb = setup_bin_sandbox("rforge");
        let (code, s, e) = run_bin(&sb, &sb.join("src-bin/forge"), &["setup", "--backend", sb.join(PLUGIN).to_str().unwrap()], &[]);
        assert_eq!(code, 0, "{s}{e}");
        let rforge = sb.home().join("bin/rforge");
        assert!(sb.home().join("bin/forge").is_file() && fs::read_link(&rforge).unwrap() == Path::new("forge") && !sb.home().join("bin-name").exists());
        let (code, s, e) = run_bin(&sb, &rforge, &["build", "--no-store"], &[]);
        assert!(code == 0 && s.contains("wrapper=") && s.contains("rustc "), "{s}{e}");
        // Foundry collision warns on `forge` while noting `rforge`.
        let foundry = sb.join("foundry");
        common::fake_script(&foundry.join("forge"), "echo 'foundry'; exit 1");
        let path = format!("{}:{}:{}:/usr/bin:/bin", foundry.display(), sb.home().join("bin").display(), sb.join("path").display());
        let (code, s, _) = run_bin(&sb, &rforge, &["doctor"], &[("PATH", &path)]);
        assert!(code == 0 && s.contains("warn  PATH") && s.contains("`rforge` resolves to"), "{s}");

        // Renamed binary `forge-rust` preserves its name and never creates `bin/forge`.
        let custom = setup_bin_sandbox("forge-rust");
        let src_custom = custom.join("src-bin/forge-rust");
        assert!(Command::new("cp").arg(FORGE).arg(&src_custom).status().unwrap().success());
        let (code, s, e) = run_bin(&custom, &src_custom, &["setup", "--backend", custom.join(PLUGIN).to_str().unwrap()], &[]);
        assert_eq!(code, 0, "{s}{e}");
        let installed = custom.home().join("bin/forge-rust");
        assert!(installed.is_file() && !custom.home().join("bin/forge").exists() && fs::read_to_string(custom.home().join("bin-name")).unwrap().trim() == "forge-rust");
        let foundry = custom.join("foundry");
        common::fake_script(&foundry.join("forge"), "echo 'foundry'; exit 1");
        let cpath = format!("{}:{}:{}:/usr/bin:/bin", foundry.display(), custom.home().join("bin").display(), custom.join("path").display());
        let (code, s, _) = run_bin(&custom, &installed, &["doctor"], &[("PATH", &cpath)]);
        assert!(code == 0 && s.contains(&format!("pass  PATH       {}", installed.display())), "{s}");

        // self-update preserves custom bin-name and rejects releases without `--supports-bin-name`.
        #[cfg(any(all(target_os = "linux", target_env = "gnu", any(target_arch = "aarch64", target_arch = "x86_64")), all(target_os = "macos", target_arch = "aarch64")))]
        {
            let make_rel = |sb: &Sandbox, ver: &str, supports_bin_name: bool| -> PathBuf {
                let rel = sb.join(format!("rel-{ver}"));
                sb.write(rel.join("backend").join(PLUGIN), "new plugin");
                sb.write(rel.join("manifest.json"), "{}");
                let probe = if supports_bin_name { "0" } else { "2" };
                common::fake_script(&rel.join("bin/forge"), &format!(
                    "[ \"$1\" = --forge-version ] && exit 0\n[ \"$1\" = setup ] && [ \"$2\" = --supports-bin-name ] && exit {probe}\n[ \"$1\" = setup ] && exit 0\nexit 2"
                ));
                let asset = format!("forge-{ver}-{HOST}.tar.gz");
                assert!(Command::new("tar").current_dir(&rel).args(["-czf", &asset, "bin", "backend", "manifest.json"]).status().unwrap().success());
                let hash = if cfg!(target_os = "macos") { "shasum -a 256" } else { "sha256sum" };
                common::fake_script(&sb.join("path/curl"), &format!("for url do :; done\ncd \"$RELEASE\" || exit 1\ncase \"${{url##*/}}\" in SHA256SUMS.txt) {hash} {asset};; {asset}) cat {asset};; *) exit 1;; esac"));
                rel
            };
            let rel = make_rel(&custom, "v1.2.3", true);
            let (code, s, e) = run_bin(&custom, &installed, &["self-update", "--version", "v1.2.3", "--force"], &[("RELEASE", rel.to_str().unwrap())]);
            assert!(code == 0 && fs::read(&installed).unwrap() == fs::read(rel.join("bin/forge")).unwrap() && !custom.home().join("bin/forge").exists(), "{s}{e}");

            let old = make_rel(&custom, "v0.2.2", false);
            assert!(Command::new("cp").arg(FORGE).arg(&installed).status().unwrap().success());
            let before = fs::read(&installed).unwrap();
            let (code, _, e) = run_bin(&custom, &installed, &["self-update", "--version", "v0.2.2", "--force"], &[("RELEASE", old.to_str().unwrap())]);
            assert!(code != 0 && e.contains("does not support custom binary name") && fs::read(&installed).unwrap() == before, "{e}");

            // Default install via rforge symlink keeps rforge symlink on self-update.
            let def = setup_bin_sandbox("su-def");
            fs::create_dir_all(def.home().join("bin")).unwrap();
            assert!(Command::new("cp").arg(FORGE).arg(def.home().join("bin/forge")).status().unwrap().success());
            symlink("forge", def.home().join("bin/rforge")).unwrap();
            let rel = make_rel(&def, "v1.2.3", true);
            let (code, s, e) = run_bin(&def, &def.home().join("bin/rforge"), &["self-update", "--version", "v1.2.3", "--force"], &[("RELEASE", rel.to_str().unwrap())]);
            assert!(code == 0 && fs::read_link(def.home().join("bin/rforge")).unwrap() == Path::new("forge"), "{s}{e}");
        }
    }

    #[test]
    fn install_sh_syntax_and_bin_name_validation() {
        let install_sh = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../install.sh");
        let syntax = Command::new("sh").arg("-n").arg(&install_sh).output().unwrap();
        assert!(syntax.status.success(), "{}", stderr(&syntax));

        for bad in ["", ".hidden", "../evil", "foo bar", "cc", "cargo", "NUL.EXE"] {
            let out = Command::new("sh").arg(&install_sh).args(["--bin-name", bad]).env_remove("FORGE_BIN_NAME").output().unwrap();
            assert!(!out.status.success() && stderr(&out).contains("invalid binary name"), "flag {bad:?}: {}", stderr(&out));
            if !bad.is_empty() {
                let out = Command::new("sh").arg(&install_sh).env("FORGE_BIN_NAME", bad).output().unwrap();
                assert!(!out.status.success() && stderr(&out).contains("invalid binary name"), "env {bad:?}: {}", stderr(&out));
            }
        }

        #[cfg(any(all(target_os = "linux", target_env = "gnu", any(target_arch = "aarch64", target_arch = "x86_64")), all(target_os = "macos", target_arch = "aarch64")))]
        {
            let sb = setup_bin_sandbox("install-sh");
            let rel = sb.join("release");
            fs::create_dir_all(rel.join("bin")).unwrap();
            fs::create_dir_all(rel.join("backend")).unwrap();
            assert!(Command::new("cp").arg(FORGE).arg(rel.join("bin/forge")).status().unwrap().success());
            fs::copy(sb.join(PLUGIN), rel.join("backend").join(PLUGIN)).unwrap();
            sb.write(rel.join("manifest.json"), "{}");
            let asset = format!("forge-v9.9.9-{HOST}.tar.gz");
            assert!(Command::new("tar").current_dir(&rel).args(["-czf", &asset, "bin", "backend", "manifest.json"]).status().unwrap().success());
            let hash = if cfg!(target_os = "macos") { "shasum -a 256" } else { "sha256sum" };
            common::fake_script(&sb.join("path/curl"), &format!("while [ $# -gt 0 ]; do case \"$1\" in -o) out=$2; shift 2;; *) url=$1; shift;; esac; done\ncd \"$RELEASE\" || exit 1\ncase \"${{url##*/}}\" in SHA256SUMS.txt) {hash} {asset} > \"$out\";; {asset}) cp {asset} \"$out\";; *) exit 1;; esac"));
            let foundry = sb.join("foundry");
            common::fake_script(&foundry.join("forge"), "exit 2");
            let path = format!("{}:{}:/usr/bin:/bin", sb.join("path").display(), foundry.display());
            let run_sh = |home: &Path, args: &[&str], env: &[(&str, &str)]| {
                let out = Command::new("sh").arg(&install_sh).args(args)
                    .env_remove("FORGE_BIN_NAME").env_remove("FORGE_BACKEND")
                    .env("FORGE_HOME", home).env("RUSTUP_HOME", sb.join("rustup")).env("CARGO_HOME", sb.join("cargo-home"))
                    .env("RELEASE", &rel).env("PATH", &path).env("SHELL", "/bin/zsh").envs(env.iter().copied()).output().unwrap();
                (out.status.code().unwrap(), stdout(&out), stderr(&out))
            };
            // Default -> collision warning + `forge` + `rforge -> forge`; switching to `--bin-name rforge` cleans `bin/forge`.
            let h = sb.join("h-default");
            let (c, s, e) = run_sh(&h, &["--version", "v9.9.9"], &[]);
            assert!(c == 0 && h.join("bin/forge").is_file() && fs::read_link(h.join("bin/rforge")).unwrap() == Path::new("forge") && e.contains("another 'forge' binary was found"), "{s}{e}");
            let (c, s, e) = run_sh(&h, &["--version", "v9.9.9", "--bin-name", "rforge"], &[]);
            assert!(c == 0 && h.join("bin/rforge").is_file() && !h.join("bin/forge").exists() && fs::read_to_string(h.join("bin-name")).unwrap().trim() == "rforge", "{s}{e}");
            // Case-insensitive `FORGE_BIN_NAME=FORGE` normalizes to default.
            let h2 = sb.join("h-case");
            let (c, s, e) = run_sh(&h2, &["--version", "v9.9.9"], &[("FORGE_BIN_NAME", "FORGE")]);
            assert!(c == 0 && h2.join("bin/forge").is_file() && !h2.join("bin-name").exists(), "{s}{e}");
        }
    }
}
