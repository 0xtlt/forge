//! `forge` with a stand-in for cargo: what it is told, and what the wrapper
//! gives the rustc it runs.
#![cfg(unix)]

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{Duration, Instant};

const FORGE: &str = env!("CARGO_BIN_EXE_forge");

struct Fixture(PathBuf);

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn script(path: &Path, text: &str) {
    common::write_executable(path, text);
}

impl Fixture {
    /// `rustc`: what the stand-in runs for a compilation.
    fn new(name: &str, cargo: &str, rustc: &str) -> Fixture {
        let dir = std::env::temp_dir().join(format!("forge-power-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("project")).unwrap();
        fs::write(dir.join("project/Cargo.toml"), "[package]\nname = \"p\"\nversion = \"0.1.0\"\n").unwrap();
        script(&dir.join("cargo"), &format!("#!/bin/sh\nif [ \"$1\" = -vV ]; then echo 'cargo 1.90.0'; exit 0; fi\n{cargo}\n"));
        let version = "rustc 1.90.0 (0 2026-01-01)\\nhost: none\\nrelease: 1.90.0\\n";
        script(&dir.join("rustc"), &format!("#!/bin/sh\nif [ \"$1\" = -vV ]; then printf '{version}'; exit 0; fi\n{rustc}\n"));
        Fixture(dir)
    }

    fn forge(&self, args: &[&str], env: &[(&str, &str)]) -> Command {
        let mut cmd = Command::new(FORGE);
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            if ["FORGE_", "__FORGE_", "CARGO", "RUSTUP"].iter().any(|p| name.starts_with(p)) || ["MAKEFLAGS", "MFLAGS"].contains(&name.as_str()) {
                cmd.env_remove(name);
            }
        }
        cmd.args(args)
            .current_dir(self.0.join("project"))
            .env("FORGE_CARGO", self.0.join("cargo"))
            .env("FORGE_RUSTC", self.0.join("rustc"))
            .env("FORGE_HOME", self.0.join("home"))
            .env("CARGO_HOME", self.0.join("cargo-home"))
            .env("FORGE_NATIVE_CACHE", "0")
            .envs(env.iter().copied());
        cmd
    }

    fn run(&self, args: &[&str], env: &[(&str, &str)]) -> (String, Output) {
        let out = self.forge(args, env).output().unwrap();
        (String::from_utf8_lossy(&out.stdout).into_owned(), out)
    }
}

/// Prints its arguments, then the settings of the scheduler.
const SAY: &str = "echo \"$@\"; echo \"slots=$__FORGE_SCHEDULER_SLOTS jobs=$__FORGE_SCHEDULER_JOBS clamp=$__FORGE_CLAMP dyld=$DYLD_FALLBACK_LIBRARY_PATH\"";

fn arguments(out: &(String, Output)) -> &str {
    assert!(out.1.status.success(), "{}", String::from_utf8_lossy(&out.1.stderr));
    out.0.lines().next().unwrap()
}

#[test]
fn cargo_gets_the_jobs_of_the_mode_unless_the_user_chose() {
    let f = Fixture::new("jobs", SAY, "");
    let cores = std::thread::available_parallelism().unwrap().get();
    let max = f.run(&["build", "--power", "max", "--release"], &[]);
    assert_eq!(arguments(&max), format!("build -j {cores} --release"));
    assert!(max.0.contains(&format!("slots={cores} jobs={cores} clamp= ")), "{}", max.0);
    // The variable, and the flag that wins over it.
    assert_eq!(arguments(&f.run(&["build"], &[("FORGE_POWER", "max")])), format!("build -j {cores}"));
    let eco = f.run(&["--power=eco", "check"], &[("FORGE_POWER", "max")]);
    let jobs: usize = arguments(&eco).strip_prefix("check -j ").unwrap().parse().unwrap();
    assert!(jobs == 1 || jobs <= cores / 2);
    // Not in the program's arguments.
    let power = [("FORGE_POWER", "max")];
    assert_eq!(arguments(&f.run(&["run", "--", "--power", "eco", "-j", "1"], &power)), format!("run -j {cores} -- --power eco -j 1"));
    // The user's number: cargo's command line is left alone.
    for args in [&["build", "-j", "3"][..], &["build", "-j3"], &["build", "--jobs=3"], &["build", "--jobs", "3"]] {
        let out = f.run(args, &power);
        assert_eq!(arguments(&out), args.join(" "));
        assert!(out.0.contains(&format!("slots={} jobs=3 ", cores.max(3))), "{}", out.0);
    }
    assert_eq!(arguments(&f.run(&["build"], &[power[0], ("CARGO_BUILD_JOBS", "3")])), "build");
    assert_eq!(arguments(&f.run(&["build"], &[power[0], ("FORGE_JOBS", "3")])), "build -j 3");
    assert_eq!(arguments(&f.run(&["build"], &[power[0], ("MAKEFLAGS", "-j --jobserver-auth=fifo:/x")])), "build");
    fs::create_dir(f.0.join("project/.cargo")).unwrap();
    fs::write(f.0.join("project/.cargo/config.toml"), "[build]\njobs = 2\n").unwrap();
    assert_eq!(arguments(&f.run(&["build"], &power)), "build");
    // Nothing is left of any of these builds.
    assert_eq!(fs::read_dir(f.0.join("home/scheduler/builds")).unwrap().count(), 0);
}

#[cfg(target_os = "linux")]
#[test]
fn headless_linux_containers_use_full_cores_in_auto_mode() {
    let say = "echo \"$@\"; echo \"threads=$__FORGE_THREADS llvm=$__FORGE_LLVM_THREADS\"";
    let f = Fixture::new("linux-headless", say, "");
    // Forge only exports `__FORGE_THREADS` / `__FORGE_LLVM_THREADS` on nightly toolchains.
    let nightly = "rustc 1.90.0-nightly (0 2026-01-01)\\nhost: none\\nrelease: 1.90.0-nightly\\n";
    script(&f.0.join("rustc"), &format!("#!/bin/sh\nif [ \"$1\" = -vV ]; then printf '{nightly}'; exit 0; fi\n"));
    let cores = std::thread::available_parallelism().unwrap().get();
    let run = |extra: &[(&str, &str)]| {
        let mut cmd = f.forge(&["build"], &[]);
        for name in [
            "CI",
            "GITHUB_ACTIONS",
            "GITLAB_CI",
            "BUILDKITE",
            "CIRCLECI",
            "JENKINS_URL",
            "TF_BUILD",
            "TRAVIS",
            "BITBUCKET_BUILD_NUMBER",
            "DISPLAY",
            "WAYLAND_DISPLAY",
            "WSL_DISTRO_NAME",
            "WSL_INTEROP",
            "container",
        ] {
            cmd.env_remove(name);
        }
        cmd.envs(extra.iter().copied());
        let out = cmd.output().unwrap();
        (String::from_utf8_lossy(&out.stdout).into_owned(), out)
    };
    let headless = run(&[("container", "docker")]);
    let headless_args = arguments(&headless);
    // Skip on battery-powered Linux laptops where `auto` enters `eco` mode.
    let eco = run(&[("container", "docker"), ("FORGE_POWER", "eco")]);
    if cores > 1 && headless_args == arguments(&eco) && headless.0.contains("threads= llvm=") {
        return;
    }
    let max_threads = cores.min(4);
    let expected_headless = if max_threads > 1 {
        format!("threads={max_threads} llvm={max_threads}")
    } else {
        "threads= llvm=".to_string()
    };
    assert_eq!(headless_args, format!("build -j {cores}"));
    assert!(headless.0.contains(&expected_headless), "{}", headless.0);

    let podman = run(&[("container", "podman")]);
    assert_eq!(arguments(&podman), format!("build -j {cores}"));
    assert!(podman.0.contains(&expected_headless), "{}", podman.0);

    let reserved = if cores <= 4 { 0 } else { (cores / 4).min(4) };
    let desktop_jobs = cores.saturating_sub(reserved).max(1);
    let desktop_threads = desktop_jobs.min(2);
    // LLVM thread count 1 omits `__FORGE_LLVM_THREADS`.
    let expected_desktop = if desktop_threads > 1 {
        format!("threads={desktop_threads} llvm=")
    } else {
        "threads= llvm=".to_string()
    };
    for env in [
        [("container", "docker"), ("DISPLAY", ":0")],
        [("container", "docker"), ("WAYLAND_DISPLAY", "wayland-0")],
        [("container", "docker"), ("WSL_DISTRO_NAME", "Ubuntu")],
    ] {
        let out = run(&env);
        assert_eq!(arguments(&out), format!("build -j {desktop_jobs}"), "{env:?}");
        assert!(out.0.contains(&expected_desktop), "{env:?}: {}", out.0);
    }
}

/// What the wrapper gives each unit cargo compiles: one front-end thread
/// for build scripts and small crates, the mode's for every other unit.
/// `FORGE_THREADS` is for every unit, and a unit's own `-Zthreads` stands.
#[test]
fn build_scripts_and_small_crates_get_one_frontend_thread() {
    let cores = std::thread::available_parallelism().unwrap().get();
    let max = cores.min(4);
    // A build script, a small dependency, a medium dependency (200 kB), a large
    // one (1.1 MB), a small crate of the workspace, and one with its own number
    // of threads.
    let units = [
        ("script", "", "--crate-name build_script_build large/build.rs --crate-type bin --emit=dep-info,link"),
        ("small", "", "--crate-name small small/src/lib.rs --crate-type lib --emit=dep-info,metadata,link --cap-lints allow"),
        ("medium", "", "--crate-name medium medium/src/lib.rs --crate-type lib --emit=dep-info,metadata,link --cap-lints allow"),
        ("large", "", "--crate-name large large/src/lib.rs --crate-type lib --emit=dep-info,metadata,link --cap-lints allow"),
        ("primary_med", "CARGO_PRIMARY_PACKAGE=1", "--crate-name primary_med medium/src/lib.rs --crate-type lib --emit=dep-info,metadata,link"),
        ("primary_derive", "CARGO_PRIMARY_PACKAGE=1", "--crate-name primary_derive derive_heavy/src/lib.rs --crate-type lib --emit=dep-info,metadata,link"),
        ("dep_derive", "", "--crate-name dep_derive derive_heavy/src/lib.rs --crate-type lib --emit=dep-info,metadata,link --cap-lints allow"),
        ("large_bin", "CARGO_BIN_NAME=large_bin", "--crate-name large_bin large_bin/src/main.rs --crate-type bin --emit=dep-info,link"),
        ("p", "CARGO_PRIMARY_PACKAGE=1", "--crate-name p src/lib.rs --crate-type lib --emit=dep-info,metadata,link"),
        ("own", "", "--crate-name own small/src/lib.rs --crate-type lib --emit=dep-info,metadata,link --cap-lints allow -Zthreads=3"),
    ];
    let sources = "mkdir -p src small/src medium/src large/src derive_heavy/src large_bin/src && : > src/lib.rs && : > small/src/lib.rs && head -c 200000 /dev/zero > medium/src/lib.rs && head -c 1100000 /dev/zero > large/src/lib.rs && head -c 1100000 /dev/zero > large_bin/src/main.rs && { for i in $(seq 1 32); do printf '#[derive(Serialize, Deserialize)]\\npub struct S%d;\\n' \"$i\"; done; head -c 40000 /dev/zero; } > derive_heavy/src/lib.rs";
    let cargo: Vec<String> = units
        .iter()
        .map(|(name, env, args)| format!("{env} \"$RUSTC_WRAPPER\" \"$RUSTC\" {args} --out-dir \"$PWD/target\" | sed 's/^/{name}: /'"))
        .collect();
    let f = Fixture::new("adaptive-threads", &format!("{sources}\n{}", cargo.join("\n")), "echo \"$@\"");
    let nightly = "rustc 1.90.0-nightly (0 2026-01-01)\\nhost: none\\nrelease: 1.90.0-nightly\\n";
    script(&f.0.join("rustc"), &format!("#!/bin/sh\nif [ \"$1\" = -vV ]; then printf '{nightly}'; exit 0; fi\necho \"$@\"\n"));
    let threads = |env: &[(&str, &str)]| {
        let (stdout, out) = f.run(&["build", "--llvm", "--no-store"], env);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        units.map(|(name, _, _)| {
            let line = stdout.lines().find(|l| l.starts_with(&format!("{name}: "))).unwrap_or_else(|| panic!("{name}: {stdout}"));
            let flags: Vec<&str> = line.split_whitespace().filter(|a| a.starts_with("-Zthreads=")).collect();
            assert!(flags.len() <= 1, "{line}");
            (name, flags.first().map(|f| f["-Zthreads=".len()..].to_string()))
        })
    };
    let n = (max > 1).then(|| max.to_string());
    let three = Some("3".to_string());
    assert_eq!(
        threads(&[("FORGE_POWER", "max")]),
        [("script", None), ("small", None), ("medium", n.clone()), ("large", n.clone()), ("primary_med", n.clone()), ("primary_derive", n.clone()), ("dep_derive", None), ("large_bin", n.clone()), ("p", None), ("own", three.clone())]
    );
    // Small graphs (< 40 Cargo.lock packages) keep the 150 kB threshold even
    // at <= 4 jobs so single-crate critical-path libraries keep parallel threads.
    assert_eq!(
        threads(&[("FORGE_POWER", "max"), ("FORGE_JOBS", "4")]),
        [("script", None), ("small", None), ("medium", n.clone()), ("large", n.clone()), ("primary_med", n.clone()), ("primary_derive", n.clone()), ("dep_derive", None), ("large_bin", n.clone()), ("p", None), ("own", three.clone())]
    );
    // When a <= 4 core workspace also has >= 40 packages in Cargo.lock,
    // transitive library dependencies drop to one thread so Cargo's -j
    // saturates the machine without parallel-frontend CPU bloat, while large
    // (>= 150 kB) or derive-heavy primary packages and final binaries keep parallel threads.
    let lock: String = (0..40).map(|i| format!("[[package]]\nname = \"p{i}\"\nversion = \"0.1.0\"\n\n")).collect();
    std::fs::write(f.0.join("project/Cargo.lock"), &lock).unwrap();
    assert_eq!(
        threads(&[("FORGE_POWER", "max"), ("FORGE_JOBS", "4")]),
        [("script", None), ("small", None), ("medium", None), ("large", None), ("primary_med", n.clone()), ("primary_derive", n.clone()), ("dep_derive", None), ("large_bin", n.clone()), ("p", None), ("own", three.clone())]
    );
    if cores > 4 {
        // Hosts with > 4 effective cores ignore the low-core Cargo.lock cap.
        assert_eq!(
            threads(&[("FORGE_POWER", "max")]),
            [("script", None), ("small", None), ("medium", n.clone()), ("large", n.clone()), ("primary_med", n.clone()), ("primary_derive", n.clone()), ("dep_derive", None), ("large_bin", n), ("p", None), ("own", three.clone())]
        );
    }
    let _ = std::fs::remove_file(f.0.join("project/Cargo.lock"));
    // The user's number, for every unit.
    let two = Some("2".to_string());
    assert_eq!(
        threads(&[("FORGE_POWER", "max"), ("FORGE_THREADS", "2")]),
        [("script", two.clone()), ("small", two.clone()), ("medium", two.clone()), ("large", two.clone()), ("primary_med", two.clone()), ("primary_derive", two.clone()), ("dep_derive", two.clone()), ("large_bin", two.clone()), ("p", two), ("own", three.clone())]
    );
    // One thread for every unit: none says so.
    let none: [(&str, Option<String>); 10] = [("script", None), ("small", None), ("medium", None), ("large", None), ("primary_med", None), ("primary_derive", None), ("dep_derive", None), ("large_bin", None), ("p", None), ("own", three)];
    assert_eq!(threads(&[("FORGE_POWER", "max"), ("FORGE_THREADS", "1")]), none);
    assert_eq!(threads(&[("FORGE_POWER", "eco")]), none);
}

#[test]
fn wrong_settings_are_refused() {
    let f = Fixture::new("refused", SAY, "");
    for (args, env, what) in [
        (&["build", "--power", "fast"][..], ("X", ""), "--power: `fast`"),
        (&["build", "--power"], ("X", ""), "--power"),
        (&["build"], ("FORGE_POWER", "fast"), "FORGE_POWER: `fast`"),
        (&["build"], ("FORGE_JOBS", "all"), "FORGE_JOBS: `all`"),
        (&["build"], ("FORGE_THREADS", "all"), "FORGE_THREADS: `all`"),
    ] {
        let (_, out) = f.run(args, &[env]);
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.code() == Some(101) && err.contains(what), "{args:?}: {err}");
    }
}

#[test]
fn the_scheduler_can_be_turned_off() {
    let f = Fixture::new("off", SAY, "");
    let out = f.run(&["build"], &[("FORGE_POWER", "max"), ("FORGE_SCHEDULER", "0"), ("__FORGE_SCHEDULER_SLOTS", "9")]);
    assert!(arguments(&out).starts_with("build -j ") && out.0.contains("slots= jobs= "), "{}", out.0);
    assert!(!f.0.join("home/scheduler").exists());
}

#[cfg(target_os = "macos")]
#[test]
fn eco_clamps_cargo_but_not_the_programs_it_runs() {
    if !Path::new("/usr/sbin/taskpolicy").exists() {
        return;
    }
    // The process's own parent is `forge` either way: both helpers replace
    // themselves. What is seen is that cargo starts, with its environment.
    let f = Fixture::new("clamp", SAY, "");
    let build = f.run(&["build"], &[("FORGE_POWER", "eco"), ("FORGE_JOBS", "2")]);
    assert_eq!(arguments(&build), "build -j 2");
    assert!(build.0.contains("clamp= "), "{}", build.0);
    let test = f.run(&["test"], &[("FORGE_POWER", "eco"), ("FORGE_JOBS", "2")]);
    assert!(test.0.contains("clamp=1 "), "{}", test.0);
    let max = f.run(&["test"], &[("FORGE_POWER", "max")]);
    assert!(max.0.contains("clamp= "), "{}", max.0);
}

/// A cargo that runs four rustcs at once through the wrapper, and a rustc
/// that notes when it starts and ends.
#[test]
fn concurrent_builds_run_no_more_compilers_than_the_budget() {
    let cargo = r#"
for i in 1 2 3 4; do
  "$RUSTC_WRAPPER" "$RUSTC" --crate-name c$i src/lib.rs --emit=metadata --out-dir "$PWD/out" &
done
wait"#;
    let rustc = r#"
echo "+ $CARGO_MAKEFLAGS" >> "$LOG"
sleep 0.05
echo "-" >> "$LOG""#;
    let f = Fixture::new("shared", cargo, rustc);
    let log = f.0.join("log");
    let env = [("FORGE_POWER", "eco"), ("FORGE_JOBS", "2"), ("LOG", log.to_str().unwrap())];
    // What `eco` gives the machine here, or the two jobs asked for.
    let probe = Fixture::new("shared-probe", SAY, "");
    let said = probe.run(&["build"], &env[..2]).0;
    let slots: usize = said.split("slots=").nth(1).unwrap().split(' ').next().unwrap().parse().unwrap();
    let mut builds: Vec<_> = (0..4).map(|_| f.forge(&["test", "--no-store"], &env).spawn().unwrap()).collect();
    for build in &mut builds {
        build.wait().unwrap();
    }
    let log = fs::read_to_string(log).unwrap();
    let (mut active, mut peak, mut total) = (0usize, 0, 0);
    for line in log.lines() {
        if line.starts_with('+') {
            assert!(line.contains("--jobserver-auth=fifo:"), "{line}");
            (active, total) = (active + 1, total + 1);
            peak = peak.max(active);
        } else {
            active -= 1;
        }
    }
    assert_eq!((total, active), (16, 0));
    assert!(peak <= slots, "{peak} compilers at once, for {slots} slots");
    assert_eq!(fs::read_dir(f.0.join("home/scheduler/builds")).unwrap().count(), 0);
}

#[test]
fn a_killed_build_keeps_what_its_compiler_uses_and_then_blocks_nobody() {
    let cargo = r#"
echo $$ >> "$LOG.cargo"
"$RUSTC_WRAPPER" "$RUSTC" --crate-name c src/lib.rs --emit=metadata --out-dir "$PWD/out""#;
    let rustc = "echo $PPID $$ >> \"$LOG\"\nif [ -n \"$HANG\" ]; then exec sleep 60; fi";
    let f = Fixture::new("killed", cargo, rustc);
    let log = f.0.join("log");
    let env = [("FORGE_POWER", "max"), ("FORGE_JOBS", "1"), ("LOG", log.to_str().unwrap())];
    let mut hung = f.forge(&["build", "--no-store"], &env).env("HANG", "1").spawn().unwrap();
    let t = Instant::now();
    while !fs::read_to_string(&log).is_ok_and(|t| t.ends_with('\n')) {
        assert!(t.elapsed() < Duration::from_secs(20));
        std::thread::sleep(Duration::from_millis(5));
    }
    let slots = f.0.join("home/scheduler/slots");
    let noted = fs::read_to_string(&log).unwrap();
    let (wrapper, rustc) = noted.trim().split_once(' ').unwrap();
    let slot = fs::read_dir(&slots).unwrap().flatten().map(|e| e.path())
        .find(|path| fs::read_to_string(path).is_ok_and(|t| t.lines().any(|l| l == wrapper)))
        .expect("the wrapper has no slot");
    let locked = || fs::File::open(&slot).unwrap().try_lock().is_err();
    let builds = || fs::read_dir(f.0.join("home/scheduler/builds")).unwrap().map(|e| e.unwrap().path()).collect::<Vec<_>>();
    // Starts a build, which looks for what dead ones left.
    let another = || assert!(f.forge(&["build", "--no-store"], &env).status().unwrap().success());
    let dir = builds();
    assert_eq!(dir.len(), 1);
    // The shell's `kill`: a slim Linux image has no `/bin/kill`.
    let kill = |pid: &str| assert!(Command::new("sh").args(["-c", &format!("kill -9 {pid}")]).status().unwrap().success());
    // The front-end: nobody cleans up. Cargo and the wrapper go on.
    hung.kill().unwrap();
    hung.wait().unwrap();
    if std::thread::available_parallelism().unwrap().get() > 1 {
        another();
    }
    assert!(locked());
    assert_eq!(builds(), dir);
    // Cargo, then the wrapper: their compiler goes on.
    kill(fs::read_to_string(log.with_extension("cargo")).unwrap().lines().next().unwrap());
    kill(wrapper);
    std::thread::sleep(Duration::from_millis(100));
    if std::thread::available_parallelism().unwrap().get() > 1 {
        another();
    }
    assert!(locked(), "the slot of a compiler that runs is free");
    assert_eq!(builds(), dir);
    kill(rustc);
    let t = Instant::now();
    while locked() {
        assert!(t.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(5));
    }
    another();
    assert!(t.elapsed() < Duration::from_secs(10));
    assert_eq!(builds(), Vec::<PathBuf>::new());
}

/// Not a test of its own: a rustc that takes what tokens it can for a while.
#[cfg(any(target_vendor = "apple", target_os = "linux"))]
#[test]
fn helper_takes_tokens() {
    use std::io::{Read, Write};
    use std::os::unix::fs::OpenOptionsExt;
    let Some(log) = std::env::var_os("FORGE_TEST_TOKENS") else { return };
    let flags = std::env::var("CARGO_MAKEFLAGS").unwrap();
    let fifo = flags.split("--jobserver-auth=fifo:").nth(1).unwrap().split(' ').next().unwrap();
    let mut file = fs::File::options().read(true).write(true).custom_flags(libc::O_NONBLOCK).open(fifo).unwrap();
    let (t, mut tokens) = (Instant::now(), 0);
    while t.elapsed() < Duration::from_millis(500) {
        tokens += file.read(&mut [0]).unwrap_or(0);
        std::thread::sleep(Duration::from_millis(2));
    }
    file.write_all(&vec![b'+'; tokens]).unwrap();
    fs::write(log, format!("{fifo} {tokens}")).unwrap();
}

#[cfg(any(target_vendor = "apple", target_os = "linux"))]
#[test]
fn a_jobserver_from_outside_bounds_the_threads_too() {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    // What cargo does: the jobserver it inherited, or one of its own.
    let cargo = r#"
export CARGO_MAKEFLAGS="${MAKEFLAGS:--j --jobserver-fds=8,9 --jobserver-auth=8,9}"
"$RUSTC_WRAPPER" "$RUSTC" --crate-name c src/lib.rs --emit=metadata --out-dir "$PWD/out""#;
    let f = Fixture::new("jobserver", cargo, "echo \"$CARGO_MAKEFLAGS\" > \"$LOG\"\ncase \"$CARGO_MAKEFLAGS\" in *fifo:*) exec \"$PROBE\" --exact helper_takes_tokens;; esac");
    let (log, tokens) = (f.0.join("log"), f.0.join("tokens"));
    let exe = std::env::current_exe().unwrap();
    let env = [("FORGE_POWER", "max"), ("FORGE_JOBS", "4"), ("LOG", log.to_str().unwrap()), ("PROBE", exe.to_str().unwrap()), ("FORGE_TEST_TOKENS", tokens.to_str().unwrap())];
    let run = |makeflags: Option<&str>| {
        let mut cmd = f.forge(&["build", "--no-store"], &env);
        let out = cmd.envs(makeflags.map(|m| ("MAKEFLAGS", m))).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        fs::read_to_string(&log).unwrap().trim().to_string()
    };
    let counted = || {
        let text = fs::read_to_string(&tokens).unwrap();
        let (fifo, count) = text.rsplit_once(' ').unwrap();
        (PathBuf::from(fifo), count.parse::<usize>().unwrap())
    };
    // `make -j` with every job taken, as a FIFO.
    let fifo = f.0.join("make");
    assert!(Command::new("mkfifo").arg(&fifo).status().unwrap().success());
    let mut make = fs::File::options().read(true).write(true).custom_flags(libc::O_NONBLOCK).open(&fifo).unwrap();
    let flags = format!("-j8 --jobserver-auth=fifo:{}", fifo.display());
    assert_eq!(run(Some(&flags)), flags);
    assert_eq!(counted(), (fifo.clone(), 0));
    // With one job to spare.
    make.write_all(b"+").unwrap();
    run(Some(&flags));
    assert_eq!(counted(), (fifo.clone(), 1));
    // Not under make: the machine's.
    let own = run(None);
    assert!(own.contains("--jobserver-auth=fifo:"), "{own}");
    assert_ne!(counted().0, fifo);
    assert!(counted().1 >= std::thread::available_parallelism().unwrap().get().min(2) - 1);
}

/// Not a test of its own: a rustc that takes the one token of a pipe, and
/// gives it back.
#[cfg(any(target_vendor = "apple", target_os = "linux"))]
#[test]
fn helper_takes_the_token_of_a_pipe() {
    use std::io::{Read, Write};
    use std::os::fd::FromRawFd;
    let Some(log) = std::env::var_os("FORGE_TEST_PIPE") else { return };
    let flags = std::env::var("CARGO_MAKEFLAGS").unwrap();
    let (read, write) = flags.split("--jobserver-auth=").nth(1).unwrap().split_once(',').unwrap();
    // SAFETY: nothing else in this process uses the pipe it inherited.
    let file = |fd: &str| unsafe { fs::File::from_raw_fd(fd.parse().unwrap()) };
    let (mut read, mut write) = (file(read), file(write));
    let mut token = [0];
    read.read_exact(&mut token).unwrap();
    write.write_all(&token).unwrap();
    fs::write(log, token).unwrap();
}

#[cfg(any(target_vendor = "apple", target_os = "linux"))]
#[test]
fn a_pipe_from_outside_is_a_jobserver_while_it_is_open() {
    use std::io::{Read, Write};
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    // What cargo does: the pipe it inherited, or (it is closed) its own.
    let cargo = r#"
echo "$@"
[ -n "$CLOSED" ] && MAKEFLAGS="-j --jobserver-auth=8,9"
export CARGO_MAKEFLAGS="$MAKEFLAGS"
"$RUSTC_WRAPPER" "$RUSTC" --crate-name c src/lib.rs --emit=metadata --out-dir "$PWD/out""#;
    let rustc = "echo \"$CARGO_MAKEFLAGS\" > \"$LOG\"\n[ -n \"$CLOSED\" ] || exec \"$PROBE\" --exact helper_takes_the_token_of_a_pipe > /dev/null";
    let f = Fixture::new("pipe", cargo, rustc);
    let (log, taken) = (f.0.join("log"), f.0.join("taken"));
    let exe = std::env::current_exe().unwrap();
    let env = [("FORGE_POWER", "max"), ("FORGE_JOBS", "4"), ("LOG", log.to_str().unwrap()), ("PROBE", exe.to_str().unwrap()), ("FORGE_TEST_PIPE", taken.to_str().unwrap())];
    let run = |flags: &str, closed: &str| {
        let out = f.run(&["build", "--no-store"], &[&env[..], &[("MAKEFLAGS", flags), ("CLOSED", closed)]].concat());
        (arguments(&out).to_string(), fs::read_to_string(&log).unwrap().trim().to_string())
    };
    // `make -j`'s pipe: programs inherit it, which those of std are not. The
    // numbers are far from those this process is given meanwhile.
    let (mut read, mut write) = std::io::pipe().unwrap();
    let inheritable = |fd: i32| {
        // SAFETY: a new descriptor, which is ours.
        let new = unsafe { libc::fcntl(fd, libc::F_DUPFD, 150) };
        assert!(new >= 150);
        unsafe { OwnedFd::from_raw_fd(new) }
    };
    let ends = [inheritable(read.as_raw_fd()), inheritable(write.as_raw_fd())];
    let flags = format!("-j8 --jobserver-auth={},{}", ends[0].as_raw_fd(), ends[1].as_raw_fd());
    write.write_all(b"t").unwrap();
    // Cargo is not told how many jobs, and rustc keeps make's jobserver: its
    // token is there to be taken, and back.
    assert_eq!(run(&flags, ""), ("build".to_string(), flags.clone()));
    assert_eq!(fs::read(&taken).unwrap(), b"t");
    let mut back = [0];
    read.read_exact(&mut back).unwrap();
    assert_eq!(&back, b"t");
    // The same variable, in a recipe make closed the pipe for: no jobserver
    // from outside, and the machine's for rustc.
    drop(ends);
    let (args, own) = run(&flags, "1");
    assert_eq!(args, "build -j 4");
    assert!(own.contains("--jobserver-auth=fifo:"), "{own}");
}

/// The toolchain of these tests.
fn real(tool: &str) -> PathBuf {
    Path::new(env!("CARGO")).with_file_name(tool)
}

#[test]
fn cargo_s_own_configuration_says_how_many_jobs() {
    let cargo = format!("case \"$*\" in *'config get'*) exec '{}' \"$@\";; esac\n{SAY}", env!("CARGO"));
    let f = Fixture::new("config", &cargo, "");
    let cores = std::thread::available_parallelism().unwrap().get();
    let write = |path: &str, text: &str| {
        let path = f.0.join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    };
    let check = |args: &[&str], env: &[(&str, &str)], jobs: usize| {
        let env: Vec<_> = [("FORGE_POWER", "max")].iter().chain(env).copied().collect();
        let out = f.run(args, &env);
        // Not told: it would be told another number, or the same one.
        assert_eq!(arguments(&out), args.join(" "));
        assert!(out.0.contains(&format!("slots={} jobs={jobs} ", cores.max(jobs))), "{args:?}: {}", out.0);
    };
    // `--config`: a file, an expression, the last one, and before a variable.
    write("project/two.toml", "[build]\njobs = 2\n");
    check(&["build", "--config", "two.toml"], &[], 2);
    check(&["--config=two.toml", "build"], &[], 2);
    check(&["build", "--config", "build.jobs=3"], &[], 3);
    check(&["build", "--config", "two.toml", "--config", "build.jobs=3"], &[], 3);
    check(&["build", "--config", "two.toml"], &[("CARGO_BUILD_JOBS", "5")], 2);
    // ...but not one that says nothing about it.
    write("project/other.toml", "[net]\noffline = true\n");
    let out = f.run(&["build", "--config", "other.toml"], &[("FORGE_POWER", "max")]);
    assert_eq!(arguments(&out), format!("build -j {cores} --config other.toml"));
    check(&["build", "--config", "other.toml"], &[("CARGO_BUILD_JOBS", "5")], 5);
    // What cargo refuses is its own to say.
    let out = f.run(&["build", "--config", "missing.toml"], &[("FORGE_POWER", "max")]);
    assert_eq!(arguments(&out), "build --config missing.toml");
    // `-C`: that directory's configuration, and paths relative to it.
    write("elsewhere/.cargo/config.toml", "[build]\njobs = 4\n");
    write("elsewhere/six.toml", "[build]\njobs = 6\n");
    check(&["-C", "../elsewhere", "-Zunstable-options", "build"], &[], 4);
    check(&["-C", "../elsewhere", "-Zunstable-options", "build", "--config", "six.toml"], &[], 6);
    write("project/.cargo/config.toml", "[build]\njobs = 2\n");
    check(&["-C", "../elsewhere", "-Zunstable-options", "build"], &[], 4);
    check(&["build"], &[], 2);
    // `include`, and a file's own value that wins over it.
    write("project/.cargo/included.toml", "[build]\njobs = 7\n");
    write("project/.cargo/config.toml", "include = [{ path = \"included.toml\" }]\n");
    check(&["build"], &[], 7);
    check(&["build"], &[("CARGO_BUILD_JOBS", "5")], 5);
    write("project/.cargo/config.toml", "include = [{ path = \"included.toml\" }]\n[build]\njobs = 2\n");
    check(&["build"], &[], 2);
}

#[test]
fn warns_when_overriding_build_rustc_wrapper_from_cargo_config() {
    let f = Fixture::new("wrapper-note", SAY, "");
    fs::create_dir(f.0.join("project/.cargo")).unwrap();
    fs::write(f.0.join("project/.cargo/config.toml"), "[build]\nrustc-wrapper = \"sccache\"\n").unwrap();
    let default_store = f.0.join("home/store");
    let default_native = std::path::absolute(f.0.join("home/native-cache")).unwrap();

    // Fixture sets FORGE_NATIVE_CACHE=0: note lists only the active store path.
    let (_, out) = f.run(&["build"], &[("FORGE_POWER", "max")]);
    assert!(out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains(&format!(
            "replacing build.rustc-wrapper=sccache for this build (first build populates {})",
            default_store.display()
        )),
        "{err}"
    );
    assert!(!err.contains("native-cache"), "{err}");

    // With built-in native cache enabled, note includes both configured paths.
    let (_, out) = f.run(&["build"], &[("FORGE_POWER", "max"), ("FORGE_NATIVE_CACHE", "1")]);
    assert!(out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains(&format!(
            "replacing build.rustc-wrapper=sccache for this build (first build populates {} and {})",
            default_store.display(),
            default_native.display(),
        )),
        "{err}"
    );

    // FORGE_STORE overrides the store path shown in the note.
    let custom_store = f.0.join("custom-store");
    let (_, out) = f.run(&["build"], &[("FORGE_POWER", "max"), ("FORGE_STORE", custom_store.to_str().unwrap())]);
    assert!(out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains(&format!(
            "replacing build.rustc-wrapper=sccache for this build (first build populates {})",
            custom_store.display()
        )),
        "{err}"
    );

    // --no-store omits the store population hint.
    let (_, out) = f.run(&["build", "--no-store"], &[("FORGE_POWER", "max")]);
    assert!(out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("replacing build.rustc-wrapper=sccache for this build"), "{err}");
    assert!(!err.contains("populates"), "{err}");

    // Quiet mode suppresses the note and skips `cargo config get` for build.rustc-wrapper.
    let log = f.0.join("config-calls");
    let spy = format!(
        "if [ \"$1\" = config ] || [ \"$3\" = config ]; then echo \"$@\" >> \"{}\"; exit 1; fi\n{SAY}",
        log.display()
    );
    script(
        &f.0.join("cargo"),
        &format!("#!/bin/sh\nif [ \"$1\" = -vV ]; then echo 'cargo 1.90.0'; exit 0; fi\n{spy}\n"),
    );
    let (_, out) = f.run(&["build", "-q", "-j", "2", "--config", "build.rustc-wrapper=\"sccache\""], &[("FORGE_POWER", "max")]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(!String::from_utf8_lossy(&out.stderr).contains("replacing "));
    assert!(!fs::read_to_string(&log).unwrap_or_default().contains("build.rustc-wrapper"));

    // Explicit RUSTC_WRAPPER="" disables config's wrapper, so no override note is printed.
    let (_, out) = f.run(&["build"], &[("FORGE_POWER", "max"), ("RUSTC_WRAPPER", "")]);
    assert!(out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!err.contains("replacing "), "{err}");
}

/// With real tools: the number of front-end threads is in a unit's key in
/// the store, and not in cargo's fingerprint.
#[test]
fn another_number_of_threads_compiles_nothing_again_and_has_its_own_key() {
    let version = Command::new(real("rustc")).arg("-vV").output().unwrap();
    if !String::from_utf8_lossy(&version.stdout).contains("nightly") {
        // No `-Zthreads`.
        return;
    }
    let f = Fixture::new("fingerprint", "", "");
    fs::create_dir(f.0.join("project/src")).unwrap();
    fs::write(f.0.join("project/src/lib.rs"), "pub fn one() -> u32 { 1 }\n").unwrap();
    let target = f.0.join("project/target");
    // The output, and what went into each key (a file per unit and key).
    let build = |threads: &str, trace: &str| {
        let traces = f.0.join(trace);
        fs::create_dir(&traces).unwrap();
        let out = f.forge(&["build", "--release", "--llvm", "--offline"], &[("FORGE_THREADS", threads), ("FORGE_VERBOSE", "1")])
            .env("FORGE_CARGO", real("cargo")).env("FORGE_RUSTC", real("rustc"))
            .env("FORGE_KEY_TRACE", &traces).env("FORGE_STORE", f.0.join("store"))
            .output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{err}");
        let mut keys: Vec<(String, String)> = fs::read_dir(traces).unwrap().flatten()
            .map(|e| (e.file_name().into_string().unwrap(), fs::read_to_string(e.path()).unwrap())).collect();
        keys.sort();
        (err, keys)
    };
    let (err, one) = build("1", "cold-1");
    assert!(err.contains("Compiling p ") && err.contains("miss p "), "{err}");
    assert!(!one.is_empty());
    // A warm target directory: cargo does not even start rustc.
    for (threads, trace) in [("4", "warm-4"), ("2", "warm-2"), ("1", "warm-1")] {
        let (err, keys) = build(threads, trace);
        assert!(!err.contains("Compiling") && !err.contains("miss p ") && !err.contains("hit p "), "{err}");
        assert_eq!(keys, []);
    }
    // A clean one, with the same store.
    let clean = |threads: &str, trace: &str| {
        fs::remove_dir_all(&target).unwrap();
        build(threads, trace)
    };
    let (err, four) = clean("4", "clean-4");
    assert!(err.contains("miss p ") && !err.contains("hit p "), "{err}");
    let threads = |keys: &[(String, String)], flag: &str| keys.iter().any(|(_, text)| text.contains(flag));
    assert!(threads(&four, "-Zthreads=4") && !threads(&one, "-Zthreads="), "{one:?} {four:?}");
    assert!(four.iter().all(|(name, _)| one.iter().all(|(other, _)| name != other)), "{one:?} {four:?}");
    // Each finds its own.
    for (n, trace, expected) in [("1", "clean-1", &one), ("4", "again-4", &four)] {
        let (err, keys) = clean(n, trace);
        assert!(err.contains("hit p ") && !err.contains("miss p "), "{err}");
        assert_eq!(&keys, expected);
    }
}

#[test]
fn the_code_does_not_depend_on_the_number_of_threads() {
    let f = Fixture::new("threads", "", "");
    let module = f.0.join("m.fir");
    let tool = |args: &[&str], threads: &str| {
        assert!(f.forge(args, &[("FORGE_CODEGEN_THREADS", threads)]).stderr(std::process::Stdio::null()).status().unwrap().success());
    };
    let path = |name: &str| f.0.join(name).to_str().unwrap().to_string();
    tool(&["gen", module.to_str().unwrap(), "3000"], "1");
    for level in ["-O0", "-O2"] {
        let object = |threads: &str, jobs: &str| {
            let out = path(&format!("{level}-{threads}-{jobs}.o"));
            // `-j 0`: the pools' own limit.
            tool(&["compile", module.to_str().unwrap(), "-o", &out, level, "-j", jobs], threads);
            fs::read(out).unwrap()
        };
        let one = object("1", "0");
        assert!(one == object("8", "0") && one == object("1", "8"), "{level}");
    }
}
