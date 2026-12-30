use super::*;
use crate::private_tmp::PrivateDir;
use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};

const INSTALL: &str = r#"const std = @import("std");
pub fn build(b: *std.Build) void {
    b.installFile("input", "share/file");
}"#;

const LIBRARY: &str = r#"const std = @import("std");
pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const lib = b.addLibrary(.{
        .name = "a", .linkage = .static,
        .root_module = b.createModule(.{
            .root_source_file = b.path("root.zig"), .target = target, .optimize = optimize,
        }),
    });
    b.installArtifact(lib);
}"#;

struct Fixture {
    _tmp: PrivateDir,
    root: PathBuf,
    src: PathBuf,
    out: PathBuf,
    binary: PathBuf,
    args: Vec<OsString>,
}

impl Fixture {
    fn new() -> Self {
        let tmp = PrivateDir::new("zig-test").unwrap();
        let root = tmp.path().canonicalize().unwrap();
        for name in ["src", "out", "lib", "cache"] {
            tree::create(&root.join(name)).unwrap();
        }
        let src = root.join("src");
        let out = root.join("out");
        fs::write(root.join("Cargo.toml"), "[package]\n").unwrap();
        fs::write(src.join("build.zig"), INSTALL).unwrap();
        fs::write(src.join("input"), "original").unwrap();
        let binary = root.join("tool");
        // Exercise the real child process, lock, work directory and atomic
        // restore without requiring Zig on the machine running unit tests.
        fs::write(
            &binary,
            r#"#!/bin/sh
set -eu
cd "$(dirname "$0")"
echo invoked >> calls
mkdir -p "$3/share" "$5"
cp src/input "$3/share/file"
echo work > "$5/data"
"#,
        )
        .unwrap();
        fs::set_permissions(&binary, fs::Permissions::from_mode(0o700)).unwrap();
        let args = vec![
            "build".into(),
            "--prefix".into(),
            out.join("prefix").into(),
            "--cache-dir".into(),
            out.join("local").into(),
        ];
        Self {
            _tmp: tmp,
            root,
            src,
            out,
            binary,
            args,
        }
    }

    fn invocation(&self) -> Invocation<'_> {
        Invocation {
            binary: &self.binary,
            args: &self.args,
            cwd: self.src.clone(),
            manifest: self.root.clone(),
            build: Build::parse(&self.args, &self.src, &self.out, None, None).unwrap(),
            lib: self.root.join("lib"),
            env: b"one".to_vec(),
            closed: true,
            global: self.root.join("global"),
            target: None,
        }
    }

    fn build(&self, calls: usize, expected: &str) -> PathBuf {
        let cache = self.root.join("cache");
        let inv = self.invocation();
        let dir = cache.join(inv.key().unwrap());
        assert_eq!(inv.execute(&cache), Some(0));
        let prefix = self.out.join("prefix");
        assert_eq!(
            fs::read_to_string(prefix.join("share/file")).unwrap(),
            expected
        );
        assert_eq!(
            fs::read_to_string(self.root.join("calls"))
                .unwrap()
                .lines()
                .count(),
            calls
        );
        assert!(!self.out.join("local").exists());
        fs::remove_dir_all(prefix).unwrap();
        dir
    }
}

#[test]
fn install_depth_limit_only_controls_cache_reuse() {
    for depth in [64, 65] {
        let f = Fixture::new();
        let dirs = "d/".repeat(depth - 1);
        let dest = format!("{dirs}file");
        fs::write(
            f.src.join("build.zig"),
            INSTALL.replace("share/file", &dest),
        )
        .unwrap();
        let script = fs::read_to_string(&f.binary).unwrap();
        fs::write(
            &f.binary,
            script.replace("share", dirs.trim_end_matches('/')),
        )
        .unwrap();
        let mut inv = f.invocation();
        inv.closed = recipe::closed(&f.src, &f.args, None);
        let prefix = f.out.join("prefix");
        for _ in 0..2 {
            assert_eq!(inv.execute(&f.root.join("cache")), Some(0), "depth {depth}");
            assert_eq!(fs::read_to_string(prefix.join(&dest)).unwrap(), "original");
            fs::remove_dir_all(&prefix).unwrap();
        }
        let calls = fs::read_to_string(f.root.join("calls")).unwrap();
        assert_eq!(calls.lines().count(), if depth == 64 { 1 } else { 2 });
    }
}

#[test]
fn repeated_install_checks_bytes_including_untracked_files_and_preserved_times() {
    let fixture = Fixture::new();
    let dir = fixture.build(1, "original");
    assert_eq!(dir, fixture.build(1, "original"));
    let file = fixture.src.join("input");
    let stamp = fs::metadata(&file).unwrap().modified().unwrap();
    fs::write(&file, "modified").unwrap();
    fs::File::open(&file).unwrap().set_modified(stamp).unwrap();
    assert_ne!(dir, fixture.build(2, "modified"));
    fs::write(fixture.src.join("extra"), "untracked").unwrap();
    fixture.build(3, "modified");
    fs::write(fixture.root.join("lib/std.zig"), "new").unwrap();
    fixture.build(4, "modified");
}

#[test]
fn arguments_toolchain_and_package_contents_partition_work() {
    let mut f = Fixture::new();
    let key = f.invocation().key().unwrap();
    let mut different = f.invocation();
    different.env = b"two".to_vec();
    assert_ne!(key, different.key().unwrap());
    for flag in [
        "-Dtarget=x86_64-linux-gnu",
        "-Dcpu=baseline",
        "-Doptimize=ReleaseFast",
        "-Dfeature",
    ] {
        f.args.push(flag.into());
        assert_ne!(key, f.invocation().key().unwrap());
        f.args.pop();
    }
    fs::create_dir_all(f.root.join("global/p")).unwrap();
    fs::write(f.root.join("global/p/pkg"), "dependency").unwrap();
    let package = f.invocation().key().unwrap();
    assert_ne!(key, package);
    fs::write(f.root.join("global/p/pkg"), "dependency2").unwrap();
    assert_ne!(package, f.invocation().key().unwrap());
    fs::remove_dir_all(f.root.join("global")).unwrap();
    assert_eq!(key, f.invocation().key().unwrap());
    fs::write(&f.binary, "another version").unwrap();
    assert_ne!(key, f.invocation().key().unwrap());
}

#[test]
fn corrupt_install_work_and_incomplete_writers_run_the_tool() {
    let f = Fixture::new();
    let dir = f.build(1, "original");
    fs::write(dir.join("install/share/file"), "bad").unwrap();
    f.build(2, "original");
    fs::write(dir.join("work/local/data"), "").unwrap();
    f.build(3, "original");
    fs::write(dir.join("state"), "truncated").unwrap();
    f.build(4, "original");
    fs::remove_file(dir.join("state")).unwrap();
    f.build(5, "original");
    f.build(5, "original");
}

#[test]
fn installs_preserve_modes_and_safe_links_and_never_overwrite_an_entry() {
    let f = Fixture::new();
    let file = f.src.join("input");
    fs::set_permissions(&file, fs::Permissions::from_mode(0o751)).unwrap();
    let link = f.src.join("link");
    symlink("input", &link).unwrap();
    let digest = tree::snapshot(&f.src, Kind::Install).unwrap().digest;
    let dest = f.out.join("published");
    assert!(tree::publish(&f.src, &dest, "corrupt").is_none());
    assert!(!dest.exists());
    tree::publish(&f.src, &dest, &digest).unwrap();
    assert_eq!(
        fs::read_link(dest.join("link")).unwrap(),
        Path::new("input")
    );
    assert_eq!(
        fs::metadata(dest.join("input")).unwrap().mode() & 0o777,
        0o751
    );
    fs::write(dest.join("input"), "caller").unwrap();
    assert!(tree::publish(&f.src, &dest, &digest).is_none());
    assert_eq!(fs::read_to_string(&file).unwrap(), "original");
    for target in ["../Cargo.toml", "/etc/passwd", "dangling", "link"] {
        fs::remove_file(&link).unwrap();
        symlink(target, &link).unwrap();
        assert!(tree::snapshot(&f.src, Kind::Install).is_none());
        assert!(tree::snapshot(&f.src, Kind::Source).is_none());
    }
}

#[test]
fn only_disposable_unambiguous_paths_are_redirected() {
    let f = Fixture::new();
    let parse = |args: &[OsString]| Build::parse(args, &f.src, &f.out, None, None);
    assert!(parse(&f.args).is_some());
    for value in ["../dangerous", ".", "../out/local", "/tmp"] {
        let mut args = f.args.clone();
        args[4] = f.out.join(value).into();
        assert!(parse(&args).is_none());
    }
    for value in [
        "--build-file",
        "--help",
        "--cache-dir",
        "--prefix",
        "run",
        "--",
    ] {
        let mut args = f.args.clone();
        args.push(value.into());
        assert!(parse(&args).is_none());
    }
    let mut both = f.args.clone();
    both.push("--global-cache-dir".into());
    both.push(f.out.join("global").into());
    let build = parse(&both).unwrap();
    assert_eq!(build.global, Some(6));
    let global = f.out.join("global");
    assert!(
        Build::parse(&f.args, &f.src, &f.out, None, Some(&global))
            .unwrap()
            .global_env
    );
    symlink(&f.src, f.out.join("local")).unwrap();
    assert!(parse(&f.args).is_none());
}

#[test]
fn executable_build_logic_and_external_inputs_require_real_zig() {
    let f = Fixture::new();
    let closed = |text: &str| {
        fs::write(f.src.join("build.zig"), text).unwrap();
        recipe::closed(&f.src, &f.args, None)
    };
    assert!(closed(INSTALL));
    let competing = INSTALL.replace("}", r#"b.installFile("input", "Share//FILE"); }"#);
    assert!(!closed(&competing));
    assert!(!closed(&INSTALL.replace("input", "../secret")));
    assert!(!closed(&INSTALL.replace("share/file", "/tmp/file")));
    assert!(!closed(&INSTALL.replace(
        "b.installFile",
        "b.addSystemCommand(.{\"date\"}); b.installFile"
    )));
    assert!(!closed(&format!(
        "{INSTALL}\ncomptime {{ @compileLog(1); }}"
    )));
    fs::write(f.src.join("root.zig"), "export fn x() u8 { return 1; }").unwrap();
    assert!(!closed(LIBRARY));
    let args = [OsString::from("-Dcpu=baseline")];
    assert!(recipe::closed(&f.src, &args, None));
    fs::write(f.src.join("root.zig"), r#"const s = @embedFile("../x");"#).unwrap();
    assert!(!recipe::closed(&f.src, &args, None));
    let package = f.src.join("build.zig.zon");
    fs::write(&package, r#".{ .name = .demo, .version = "1.0.0", .fingerprint = 0x1234, .dependencies = .{}, .paths = .{"build.zig", "input"}, }"#).unwrap();
    assert!(closed(INSTALL));
    fs::write(
        &package,
        r#".{ .dependencies = .{ .local = .{ .path = "../dep" } } }"#,
    )
    .unwrap();
    assert!(!closed(INSTALL));
}

#[test]
fn writers_serialize_and_gc_skips_live_projects() {
    let f = Fixture::new();
    let cache = f.root.join("cache");
    let key = f.invocation().key().unwrap();
    let (dir, lock) = lock_project(&cache, &key).unwrap();
    let all = store::GcOpts {
        all: true,
        older_than: None,
        max_bytes: None,
    };
    assert_eq!(collect(&cache, &all), 0);
    std::thread::scope(|scope| {
        let other = scope.spawn(|| {
            let (path, _lock) = lock_project(&cache, &key).unwrap();
            assert!(path.join("done").exists());
        });
        fs::write(dir.join("done"), "1").unwrap();
        drop(lock);
        other.join().unwrap();
    });
    assert_eq!(collect(&cache, &all), 1);
    assert!(!dir.exists());
}

#[test]
fn the_actual_cargo_target_is_excluded_only_for_inputs_outside_it() {
    let f = Fixture::new();
    let target = Path::new("build-output");
    let file = f.src.join(target).join("input");
    fs::create_dir(f.src.join(target)).unwrap();
    let key = || {
        tree::project(&f.src, Kind::Source, Some(target))
            .unwrap()
            .digest
    };
    let before = key();
    fs::write(&file, "generated").unwrap();
    assert_eq!(key(), before);
    fs::create_dir(f.src.join("target")).unwrap();
    assert_ne!(key(), before);
    fs::write(
        f.src.join("build.zig"),
        INSTALL.replace("input", "build-output/input"),
    )
    .unwrap();
    assert!(!recipe::closed(&f.src, &f.args, Some(target)));
    assert!(recipe::closed(&f.src, &f.args, None));
}

#[test]
fn target_aliases_cannot_supply_recipe_inputs() {
    let mut f = Fixture::new();
    f.args.push("-Dcpu=baseline".into());
    let target = Path::new("target");
    fs::create_dir(f.src.join(target)).unwrap();
    // Model both spellings even on a case-sensitive filesystem.
    fs::create_dir_all(f.src.join("TARGET")).unwrap();
    for (script, source) in [(INSTALL, "input"), (LIBRARY, "root.zig")] {
        let path = f.src.join(target).join(source);
        fs::write(&path, "export fn value() u8 { return 1; }").unwrap();
        let alias = format!("TARGET/{source}");
        if !f.src.join(&alias).exists() {
            fs::hard_link(&path, f.src.join(&alias)).unwrap();
        }
        fs::write(f.src.join("build.zig"), script.replace(source, &alias)).unwrap();
        let mut inv = f.invocation();
        inv.target = Some(target.to_owned());
        assert!(inv.key().is_none(), "{alias}");
        // Even without a known target, the recipe must be backed by the walk.
        let recipe = recipe::parse(&f.src, &f.args, None).unwrap();
        let mut inventory = tree::project(&f.src, Kind::Source, Some(target)).unwrap();
        inventory.files.remove(Path::new(&alias));
        assert!(!recipe.covered(&inventory));
    }
}

#[test]
fn concurrent_keys_cannot_capture_a_shared_prefix() {
    let f = Fixture::new();
    let cache = f.root.join("cache");
    let mut args = f.args.clone();
    args[4] = f.out.join("other-local").into();
    let first = f.invocation();
    let mut second = f.invocation();
    second.args = &args;
    let a = first.key().unwrap();
    let b = second.key().unwrap();
    assert_ne!(a, b);
    // Both parses saw an absent destination. Only the winner may seal it.
    let start = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        let other = scope.spawn(|| {
            start.wait();
            second.execute(&cache)
        });
        start.wait();
        let results = [first.execute(&cache), other.join().unwrap()];
        assert!(
            matches!(results, [Some(0), None] | [None, Some(0)]),
            "{results:?}"
        );
    });
    let sealed = [a, b]
        .into_iter()
        .filter(|key| cache.join(key).join("install").exists())
        .count();
    assert_eq!(sealed, 1);
}

#[test]
fn extra_files_left_by_another_writer_are_never_restored() {
    let f = Fixture::new();
    let script = fs::read_to_string(&f.binary).unwrap();
    fs::write(&f.binary, format!("{script}\ntouch \"$3/share/foreign\"\n")).unwrap();
    let dir = f.build(1, "original");
    assert!(!dir.join("install/share/foreign").exists());
    assert!(State::read(&dir.join("state")).unwrap().prefix.is_none());
}

#[test]
fn installed_library_must_match_the_private_build_output() {
    let mut f = Fixture::new();
    f.args.push("-Dcpu=baseline".into());
    fs::write(f.src.join("build.zig"), LIBRARY).unwrap();
    fs::write(f.src.join("root.zig"), "export fn value() u8 { return 1; }").unwrap();
    fs::write(
        &f.binary,
        r#"#!/bin/sh
set -eu
mkdir -p "$3/lib" "$5/o/build"
echo original > "$5/o/build/liba.a"
cp "$5/o/build/liba.a" "$3/lib/liba.a"
if test -f "$(dirname "$0")/replace"; then echo foreign > "$3/lib/liba.a"; fi
"#,
    )
    .unwrap();
    let inv = f.invocation();
    let cache = f.root.join("cache");
    let dir = cache.join(inv.key().unwrap());
    assert_eq!(inv.execute(&cache), Some(0));
    assert!(dir.join("install/lib/liba.a").is_file());
    fs::remove_dir_all(f.out.join("prefix")).unwrap();
    fs::remove_file(dir.join("state")).unwrap();
    fs::write(f.root.join("replace"), "").unwrap();
    assert_eq!(inv.execute(&cache), Some(0));
    assert!(!dir.join("install").exists());
    assert!(State::read(&dir.join("state")).unwrap().prefix.is_none());
}

#[test]
fn outside_writer_cannot_change_sealed_permissions() {
    let f = Fixture::new();
    let script = fs::read_to_string(&f.binary).unwrap();
    fs::write(
        &f.binary,
        format!(
            r#"{script}
chmod 0644 "$3/share/file"
mkdir -p out/prefix/share
if ! test -f out/prefix/share/file; then
    cp "$3/share/file" out/prefix/share/file
fi
chmod 0644 out/prefix/share/file
chmod 0755 out/prefix/share/file
"#
        ),
    )
    .unwrap();
    let cache = f.root.join("cache");
    let inv = f.invocation();
    let dir = cache.join(inv.key().unwrap());
    let status = inv.execute(&cache);
    let public = f.out.join("prefix/share/file");
    assert_eq!(fs::metadata(&public).unwrap().mode() & 0o777, 0o755);
    let installed = dir.join("install/share/file");
    assert_eq!(fs::metadata(installed).unwrap().mode() & 0o777, 0o644);
    // Exclusive publication must report the conflict, preserving the writer.
    assert_eq!(status, Some(1));
    fs::remove_dir_all(f.out.join("prefix")).unwrap();
    assert_eq!(inv.execute(&cache), Some(0));
    assert_eq!(fs::metadata(public).unwrap().mode() & 0o777, 0o644);
    assert_eq!(
        fs::read_to_string(f.root.join("calls")).unwrap(),
        "invoked\n"
    );
}
