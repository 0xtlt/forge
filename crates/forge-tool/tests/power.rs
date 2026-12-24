//! Power/scheduler/jobserver budgets, adaptive `-Zthreads` (nightly + stable),
//! PGO host-code isolation, and `FORGE_TIME=1` side-channel isolation.
#![cfg(unix)]

mod common;

use common::{FORGE, Sandbox, stderr, stdout};
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::time::{Duration, Instant};

const SAY: &str = "echo \"$@\"; echo \"slots=$__FORGE_SCHEDULER_SLOTS jobs=$__FORGE_SCHEDULER_JOBS clamp=$__FORGE_CLAMP\"";

struct PowerFix {
    sb: Sandbox,
}

impl PowerFix {
    fn new(tag: &str, cargo: &str, rustc: &str, rustc_ver: Option<&str>) -> Self {
        let sb = Sandbox::new(tag);
        sb.write("project/Cargo.toml", "[package]\nname = \"p\"\nversion = \"0.1.0\"\n");
        common::fake_script(&sb.join("cargo"), &format!("if [ \"$1\" = -vV ]; then echo 'cargo 1.90.0'; exit 0; fi\n{cargo}"));
        let ver = rustc_ver.unwrap_or("rustc 1.90.0 (0 2026-01-01)\\nhost: none\\nrelease: 1.90.0\\n");
        common::fake_script(&sb.join("rustc"), &format!("if [ \"$1\" = -vV ]; then printf '{ver}'; exit 0; fi\n{rustc}"));
        Self { sb }
    }

    fn cmd(&self, args: &[&str], env: &[(&str, &str)]) -> Command {
        let mut cmd = Command::new(FORGE);
        common::clean_env(&mut cmd);
        cmd.env_remove("MAKEFLAGS").env_remove("MFLAGS")
            .args(args).current_dir(self.sb.join("project"))
            .env("FORGE_CARGO", self.sb.join("cargo")).env("FORGE_RUSTC", self.sb.join("rustc"))
            .env("FORGE_HOME", self.sb.home()).env("CARGO_HOME", self.sb.join("cargo-home"))
            .env("FORGE_NATIVE_CACHE", "0").envs(env.iter().copied());
        cmd
    }

    fn run(&self, args: &[&str], env: &[(&str, &str)]) -> (String, Output) {
        let out = self.cmd(args, env).output().unwrap();
        (stdout(&out), out)
    }
}

fn first_line(out: &(String, Output)) -> &str {
    assert!(out.1.status.success(), "{}", stderr(&out.1));
    out.0.lines().next().unwrap()
}

#[test]
fn power_jobs_config_validation_scheduler_and_wrapper_warning() {
    let cores = std::thread::available_parallelism().unwrap().get();
    let f = PowerFix::new("jobs", SAY, "", None);

    // 1. Mode budgets (`--power`, `FORGE_POWER`), explicit `-j` / env / MAKEFLAGS / config.
    let max = f.run(&["build", "--power", "max", "--release"], &[]);
    assert_eq!(first_line(&max), format!("build -j {cores} --release"));
    assert!(max.0.contains(&format!("slots={cores} jobs={cores} clamp=\n")), "{}", max.0);
    let eco_jobs: usize = first_line(&f.run(&["--power=eco", "check"], &[("FORGE_POWER", "max")])).strip_prefix("check -j ").unwrap().parse().unwrap();
    assert!(eco_jobs == 1 || eco_jobs <= cores / 2);
    assert_eq!(first_line(&f.run(&["run", "--", "--power", "eco", "-j", "1"], &[("FORGE_POWER", "max")])), format!("run -j {cores} -- --power eco -j 1"));
    assert_eq!(first_line(&f.run(&["build", "-j3"], &[("FORGE_POWER", "max")])), "build -j3");
    assert_eq!(first_line(&f.run(&["build"], &[("FORGE_POWER", "max"), ("FORGE_JOBS", "3")])), "build -j 3");
    assert_eq!(first_line(&f.run(&["build"], &[("FORGE_POWER", "max"), ("CARGO_BUILD_JOBS", "3")])), "build");
    assert_eq!(first_line(&f.run(&["build"], &[("FORGE_POWER", "max"), ("MAKEFLAGS", "-j --jobserver-auth=fifo:/x")])), "build");

    // Bad settings exit 101; `FORGE_SCHEDULER=0` disables scheduler.
    for (args, env, needle) in [
        (&["build", "--power", "fast"][..], ("X", ""), "--power: `fast`"),
        (&["build"], ("FORGE_JOBS", "all"), "FORGE_JOBS: `all`"),
        (&["build"], ("FORGE_THREADS", "all"), "FORGE_THREADS: `all`"),
    ] {
        let (_, out) = f.run(args, &[env]);
        assert!(out.status.code() == Some(101) && stderr(&out).contains(needle));
    }
    let off = f.run(&["build"], &[("FORGE_POWER", "max"), ("FORGE_SCHEDULER", "0")]);
    assert!(first_line(&off).starts_with("build -j ") && off.0.contains("slots= jobs= "));

    // 2. Cargo config `build.jobs` (`--config`, `-C`, `include`) and `build.rustc-wrapper` override note.
    let cfg_f = PowerFix::new("cfg", &format!("case \"$*\" in *'config get'*) exec '{}' \"$@\";; esac\n{SAY}", common::toolchain_cargo().display()), "", None);
    cfg_f.sb.write("project/two.toml", "[build]\njobs = 2\n");
    let out = cfg_f.run(&["build", "--config", "two.toml"], &[("FORGE_POWER", "max")]);
    assert!(first_line(&out) == "build --config two.toml" && out.0.contains(&format!("slots={} jobs=2 ", cores.max(2))));
    cfg_f.sb.write("project/.cargo/config.toml", "[build]\nrustc-wrapper = \"sccache\"\n");
    let (_, w_out) = cfg_f.run(&["build"], &[("FORGE_POWER", "max")]);
    assert!(stderr(&w_out).contains("replacing build.rustc-wrapper=sccache"));
    let (_, q_out) = cfg_f.run(&["build", "-q"], &[("FORGE_POWER", "max")]);
    assert!(!stderr(&q_out).contains("replacing "));
    let (_, empty_w) = cfg_f.run(&["build"], &[("FORGE_POWER", "max"), ("RUSTC_WRAPPER", "")]);
    assert!(!stderr(&empty_w).contains("replacing "));

    // 3. Linux headless container detection in auto mode.
    #[cfg(target_os = "linux")]
    {
        let nf = PowerFix::new("headless", "echo \"$@\"; echo \"threads=$__FORGE_THREADS llvm=$__FORGE_LLVM_THREADS\"", "", Some("rustc 1.90.0-nightly (0 2026-01-01)\\nhost: none\\nrelease: 1.90.0-nightly\\n"));
        let run_c = |extra: &[(&str, &str)]| {
            let mut cmd = nf.cmd(&["build"], &[]);
            for v in ["DISPLAY", "WAYLAND_DISPLAY", "WSL_DISTRO_NAME", "WSL_INTEROP", "container"] { cmd.env_remove(v); }
            cmd.envs(extra.iter().copied());
            let o = cmd.output().unwrap();
            (stdout(&o), o)
        };
        let headless = run_c(&[("container", "docker")]);
        let eco = run_c(&[("container", "docker"), ("FORGE_POWER", "eco")]);
        if !(cores > 1 && first_line(&headless) == first_line(&eco) && headless.0.contains("threads= llvm=")) {
            assert_eq!(first_line(&headless), format!("build -j {cores}"));
            let reserved = if cores <= 4 { 0 } else { (cores / 4).min(4) };
            let desk_jobs = cores.saturating_sub(reserved).max(1);
            assert_eq!(first_line(&run_c(&[("container", "docker"), ("DISPLAY", ":0")])), format!("build -j {desk_jobs}"));
        }
    }
}

#[test]
fn adaptive_frontend_threads_and_deterministic_codegen_threads() {
    let cores = std::thread::available_parallelism().unwrap().get();
    let max = cores.min(4);
    let units = [
        ("script", "", "--crate-name build_script_build large/build.rs --crate-type bin --emit=dep-info,link"),
        ("small", "", "--crate-name small small/src/lib.rs --crate-type lib --emit=dep-info,metadata,link --cap-lints allow"),
        ("medium", "", "--crate-name medium medium/src/lib.rs --crate-type lib --emit=dep-info,metadata,link --cap-lints allow"),
        ("primary_med", "CARGO_PRIMARY_PACKAGE=1", "--crate-name primary_med medium/src/lib.rs --crate-type lib --emit=dep-info,metadata,link"),
        ("own", "", "--crate-name own small/src/lib.rs --crate-type lib --emit=dep-info,metadata,link --cap-lints allow -Zthreads=3"),
    ];
    let setup = "mkdir -p small/src medium/src large && : > small/src/lib.rs && head -c 200000 /dev/zero > medium/src/lib.rs";
    let calls: Vec<String> = units.iter().map(|(n, e, a)| format!("{e} \"$RUSTC_WRAPPER\" \"$RUSTC\" {a} --out-dir \"$PWD/target\" | sed 's/^/{n}: /'")).collect();
    let f = PowerFix::new("adapt", &format!("{setup}\n{}", calls.join("\n")), "echo \"$@\"", Some("rustc 1.90.0-nightly (0 2026-01-01)\\nhost: none\\nrelease: 1.90.0-nightly\\n"));
    let threads = |env: &[(&str, &str)]| {
        let (s, o) = f.run(&["build", "--llvm", "--no-store"], env);
        assert!(o.status.success(), "{}", stderr(&o));
        units.map(|(n, _, _)| {
            let line = s.lines().find(|l| l.starts_with(&format!("{n}: "))).unwrap();
            (n, line.split_whitespace().find_map(|a| a.strip_prefix("-Zthreads=")).map(str::to_owned))
        })
    };
    let n = (max > 1).then(|| max.to_string());
    let three = Some("3".into());
    assert_eq!(threads(&[("FORGE_POWER", "max")]), [("script", None), ("small", None), ("medium", n.clone()), ("primary_med", n.clone()), ("own", three.clone())]);
    // >= 40 packages at <= 4 jobs caps transitive deps to 1 thread while keeping large primary packages parallel.
    f.sb.write("project/Cargo.lock", (0..40).map(|i| format!("[[package]]\nname=\"p{i}\"\nversion=\"0.1.0\"\n\n")).collect::<String>());
    assert_eq!(threads(&[("FORGE_POWER", "max"), ("FORGE_JOBS", "4")]), [("script", None), ("small", None), ("medium", None), ("primary_med", n), ("own", three.clone())]);
    assert_eq!(threads(&[("FORGE_POWER", "max"), ("FORGE_THREADS", "2")]), [("script", Some("2".into())), ("small", Some("2".into())), ("medium", Some("2".into())), ("primary_med", Some("2".into())), ("own", three.clone())]);
    assert_eq!(threads(&[("FORGE_POWER", "eco")]), [("script", None), ("small", None), ("medium", None), ("primary_med", None), ("own", three)]);

    // Real nightly: `-Zthreads` keys store separately without invalidating Cargo's warm target.
    if stdout(&Command::new(common::toolchain_rustc()).arg("-vV").output().unwrap()).contains("nightly") {
        let sb = Sandbox::new("thr-key");
        let proj = sb.write_crate("p", "p", "src/lib.rs", "pub fn one() -> u32 { 1 }\n", "");
        let store = sb.join("store");
        let build = |t: &str| {
            let out = sb.forge_cmd(&proj, &["build", "--release", "--llvm", "--offline", "--explain-misses"], &[("FORGE_THREADS", t), ("FORGE_VERBOSE", "1"), ("FORGE_STORE", store.to_str().unwrap())]).output().unwrap();
            assert!(out.status.success(), "{}", stderr(&out));
            stderr(&out)
        };
        assert!(build("1").contains("miss p "));
        assert!(!build("4").contains("Compiling"));
        fs::remove_dir_all(proj.join("target")).unwrap();
        let e4 = build("4");
        assert!(e4.contains("miss p ") && e4.contains("-Zthreads=4"));
        for t in ["1", "4"] {
            fs::remove_dir_all(proj.join("target")).unwrap();
            assert!(build(t).contains("hit p "));
        }
    }

    // Codegen output is deterministic across thread counts.
    let sb = Sandbox::new("det-thr");
    let m = sb.join("m.fir");
    let tool = |args: &[&str], thr: &str| assert!(Command::new(FORGE).args(args).env("FORGE_CODEGEN_THREADS", thr).stderr(std::process::Stdio::null()).status().unwrap().success());
    tool(&["gen", m.to_str().unwrap(), "3000"], "1");
    for lvl in ["-O0", "-O2"] {
        let obj = |t: &str, j: &str| { let p = sb.join(format!("{lvl}-{t}-{j}.o")); tool(&["compile", m.to_str().unwrap(), "-o", p.to_str().unwrap(), lvl, "-j", j], t); fs::read(p).unwrap() };
        let one = obj("1", "0");
        assert!(one == obj("8", "0") && one == obj("1", "8"), "{lvl}");
    }
}

#[test]
fn scheduler_bounds_concurrent_builds_recovers_killed_build_and_honours_external_jobserver() {
    // 1. Concurrent builds never exceed slot budget.
    let f = PowerFix::new("conc", "for i in 1 2 3 4; do \"$RUSTC_WRAPPER\" \"$RUSTC\" --crate-name c$i src/lib.rs --emit=metadata --out-dir \"$PWD/out\" & done\nwait", "echo \"+ $CARGO_MAKEFLAGS\" >> \"$LOG\"; sleep 0.05; echo - >> \"$LOG\"", None);
    let log = f.sb.join("log");
    let probe = PowerFix::new("conc-probe", SAY, "", None).run(&["build"], &[("FORGE_POWER", "eco"), ("FORGE_JOBS", "2")]).0;
    let slots: usize = probe.split("slots=").nth(1).unwrap().split(' ').next().unwrap().parse().unwrap();
    let env = [("FORGE_POWER", "eco"), ("FORGE_JOBS", "2"), ("LOG", log.to_str().unwrap())];
    let mut kids: Vec<_> = (0..4).map(|_| f.cmd(&["test", "--no-store"], &env).spawn().unwrap()).collect();
    for k in &mut kids { assert!(k.wait().unwrap().success()); }
    let (mut active, mut peak, mut total) = (0usize, 0, 0);
    for l in fs::read_to_string(&log).unwrap().lines() {
        if l.starts_with('+') { assert!(l.contains("--jobserver-auth=fifo:")); active += 1; total += 1; peak = peak.max(active); } else { active -= 1; }
    }
    assert!(total == 16 && active == 0 && peak <= slots, "total={total} active={active} peak={peak} slots={slots}");

    // 2. Killing front-end/cargo/wrapper leaves compiler's slot held until compiler dies, then cleans up.
    let kf = PowerFix::new("kill", "echo $$ >> \"$LOG.c\"\n\"$RUSTC_WRAPPER\" \"$RUSTC\" --crate-name c src/lib.rs --emit=metadata --out-dir \"$PWD/out\"", "echo $PPID $$ >> \"$LOG\"; if [ -n \"$HANG\" ]; then exec sleep 60; fi", None);
    let klog = kf.sb.join("log");
    let kenv = [("FORGE_POWER", "max"), ("FORGE_JOBS", "1"), ("LOG", klog.to_str().unwrap())];
    let mut hung = kf.cmd(&["build", "--no-store"], &kenv).env("HANG", "1").spawn().unwrap();
    let t = Instant::now();
    while !fs::read_to_string(&klog).is_ok_and(|s| s.ends_with('\n')) { assert!(t.elapsed() < Duration::from_secs(20)); std::thread::sleep(Duration::from_millis(5)); }
    let noted = fs::read_to_string(&klog).unwrap();
    let (wrapper_pid, rustc_pid) = noted.trim().split_once(' ').unwrap();
    let slot = fs::read_dir(kf.sb.home().join("scheduler/slots")).unwrap().flatten().map(|e| e.path()).find(|p| fs::read_to_string(p).is_ok_and(|s| s.lines().any(|l| l == wrapper_pid))).unwrap();
    let locked = || fs::File::open(&slot).unwrap().try_lock().is_err();
    let kill = |pid: &str| { let _ = Command::new("sh").args(["-c", &format!("kill -9 {pid}")]).status(); };
    hung.kill().unwrap();
    let _ = hung.wait();
    kill(fs::read_to_string(klog.with_extension("c")).unwrap().trim());
    kill(wrapper_pid);
    std::thread::sleep(Duration::from_millis(80));
    assert!(locked(), "compiler's slot must remain locked while rustc lives");
    kill(rustc_pid);
    let t = Instant::now();
    while locked() { assert!(t.elapsed() < Duration::from_secs(10)); std::thread::sleep(Duration::from_millis(5)); }
    assert!(kf.cmd(&["build", "--no-store"], &kenv).status().unwrap().success());
    assert_eq!(fs::read_dir(kf.sb.home().join("scheduler/builds")).unwrap().count(), 0);

    // 3. External FIFO jobserver is preserved rather than replaced by Forge's broker.
    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    {
        let jf = PowerFix::new("js", "export CARGO_MAKEFLAGS=\"${MAKEFLAGS:--j --jobserver-auth=8,9}\"\n\"$RUSTC_WRAPPER\" \"$RUSTC\" --crate-name c src/lib.rs --emit=metadata --out-dir \"$PWD/out\"", "echo \"$CARGO_MAKEFLAGS\" > \"$LOG\"", None);
        let jlog = jf.sb.join("log");
        let fifo = jf.sb.join("make");
        assert!(Command::new("mkfifo").arg(&fifo).status().unwrap().success());
        let flags = format!("-j8 --jobserver-auth=fifo:{}", fifo.display());
        assert!(jf.cmd(&["build", "--no-store"], &[("FORGE_POWER", "max"), ("FORGE_JOBS", "4"), ("LOG", jlog.to_str().unwrap()), ("MAKEFLAGS", &flags)]).status().unwrap().success());
        assert_eq!(fs::read_to_string(&jlog).unwrap().trim(), flags);
        assert!(jf.cmd(&["build", "--no-store"], &[("FORGE_POWER", "max"), ("FORGE_JOBS", "4"), ("LOG", jlog.to_str().unwrap())]).status().unwrap().success());
        let own = fs::read_to_string(&jlog).unwrap();
        assert!(own.contains("--jobserver-auth=fifo:") && !own.contains(&fifo.display().to_string()));
    }
}

#[test]
fn pgo_host_code_isolation_and_forge_time_side_channel() {
    let Some(plugin) = std::env::var_os("FORGE_BACKEND").map(PathBuf::from).filter(|p| p.is_file()) else { return };

    // 1. PGO: proc-macros and build scripts write no `.fprof`, share store with non-PGO builds, and bad PGO settings fail fast.
    let sb = Sandbox::new("pgo-host");
    let ws = sb.write_files("ws", &[
        ("Cargo.toml", "[workspace]\nmembers=[\"app\",\"helper\",\"mac\"]\nresolver=\"2\"\n"),
        ("helper/Cargo.toml", "[package]\nname=\"helper\"\nversion=\"0.1.0\"\nedition=\"2021\"\n"),
        ("helper/src/lib.rs", "#[inline(never)] pub fn helper_sum(n: u32) -> u32 { (0..n).fold(0, |t, i| if i % 3 == 0 { t + i } else { t ^ i }) }\n"),
        ("mac/Cargo.toml", "[package]\nname=\"mac\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[lib]\nproc-macro=true\n[dependencies]\nhelper={path=\"../helper\"}\n"),
        ("mac/src/lib.rs", "use proc_macro::TokenStream;\n#[proc_macro] pub fn from_macro(_: TokenStream) -> TokenStream { format!(\"{}u32\", helper::helper_sum(9)).parse().unwrap() }\n"),
        ("app/Cargo.toml", "[package]\nname=\"app\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[dependencies]\nmac={path=\"../mac\"}\nhelper={path=\"../helper\"}\n[build-dependencies]\nhelper={path=\"../helper\"}\n"),
        ("app/build.rs", "fn main() { println!(\"cargo:rerun-if-changed=build.rs\"); println!(\"cargo:rustc-env=FROM_SCRIPT={}\", helper::helper_sum(7)); }\n"),
        ("app/src/main.rs", "fn main() { let n: u32 = env!(\"FROM_SCRIPT\").parse().unwrap(); println!(\"{}\", mac::from_macro!() + helper::helper_sum(n)); }\n"),
    ]);
    let run_pgo = |args: &[&str], env: &[(&str, &str)]| {
        let mut cmd = sb.forge_cmd(&ws, args, env);
        cmd.arg("--offline").env("FORGE_BACKEND", &plugin).env("FORGE_NATIVE_CACHE", "0");
        cmd.output().unwrap()
    };
    let prof = sb.join("prof");
    let prof_s = prof.to_str().unwrap();
    assert!(run_pgo(&["build", "--release"], &[]).status.success());
    fs::remove_dir_all(ws.join("target")).unwrap();
    let gen_out = run_pgo(&["build", "--release"], &[("FORGE_PGO_GEN", prof_s), ("FORGE_VERBOSE", "1")]);
    assert!(gen_out.status.success() && fs::read_dir(&prof).is_err(), "build wrote profiles:\n{}", stderr(&gen_out));
    let mut misses: Vec<_> = stderr(&gen_out).lines().filter_map(|l| l.trim().strip_prefix("forge:   miss ")?.split(' ').next().map(str::to_owned)).collect();
    misses.sort();
    assert_eq!(misses, ["app", "helper"]);
    assert!(Command::new(ws.join("target/release/app")).status().unwrap().success());
    assert!(forge::ir::pgo::PgoProfile::load(&prof).unwrap().iter().any(|f| f.name.contains("helper_sum")));
    let bad = run_pgo(&["build", "--release"], &[("FORGE_PGO_GEN", prof_s), ("FORGE_PGO_USE", prof_s)]);
    assert!(bad.status.code() == Some(101) && stderr(&bad).contains("cannot be set at the same time"));

    // 2. `FORGE_TIME=1`: plugin timings reach stderr without leaking into Cargo fingerprints or store replays,
    //    while proc-macro lines starting with `[forge]` are preserved verbatim.
    let tsb = Sandbox::new("forge-time");
    let tws = tsb.write_files("ws", &[
        ("Cargo.toml", "[workspace]\nmembers=[\"app\",\"dep\",\"mac\"]\nresolver=\"2\"\n[profile.dev]\npanic=\"abort\"\n"),
        ("mac/Cargo.toml", "[package]\nname=\"mac\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[lib]\nproc-macro=true\n"),
        ("mac/src/lib.rs", "use proc_macro::TokenStream;\n#[proc_macro] pub fn noisy(_: TokenStream) -> TokenStream { eprintln!(\"[forge] proc-macro line\"); \"pub fn noisy() -> u32 { let unused_in_macro = 1; 7 }\".parse().unwrap() }\n"),
        ("dep/Cargo.toml", "[package]\nname=\"dep\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[dependencies]\nmac={path=\"../mac\"}\n"),
        ("dep/src/lib.rs", "mac::noisy!(); pub fn twice(x: u32) -> u32 { let unused = 1; x * 2 + noisy() }\n"),
        ("app/Cargo.toml", "[package]\nname=\"app\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[dependencies]\ndep={path=\"../dep\"}\n"),
        ("app/src/main.rs", "fn main() { println!(\"{}\", dep::twice(10)); }\n"),
    ]);
    let tbuild = |args: &[&str], timed: bool| {
        let mut cmd = tsb.forge_cmd(&tws, args, if timed { &[("FORGE_TIME", "1")][..] } else { &[] });
        cmd.arg("--offline").env("FORGE_BACKEND", &plugin).env("FORGE_NATIVE_CACHE", "0");
        let o = cmd.output().unwrap();
        assert!(o.status.success(), "{}", stderr(&o));
        stderr(&o)
    };
    let timed = tbuild(&["build"], true);
    assert!(timed.contains("[forge] cgu ") && timed.contains("[forge] proc-macro line"));
    let fresh = tbuild(&["build"], false);
    assert!(!fresh.contains("Compiling ") && !fresh.contains("[forge] cgu ") && fresh.contains("[forge] proc-macro line"));
    tbuild(&["clean"], false);
    let replay = tbuild(&["build"], false);
    assert!(!replay.contains("[forge] cgu ") && replay.contains("[forge] proc-macro line"));
}

#[test]
fn stable_toolchain_parallel_frontend_gating() {
    let Some(plugin) = std::env::var_os("FORGE_STABLE_BACKEND").map(PathBuf::from).filter(|p| p.is_file()) else { return };
    let Some(tc) = std::env::var("FORGE_STABLE_TOOLCHAIN").ok().filter(|t| !t.is_empty()) else { return };
    let rustc = PathBuf::from(stdout(&Command::new("rustup").args(["which", "--toolchain", &tc, "rustc"]).output().unwrap()).trim());
    let sb = Sandbox::new("stable-thr");
    let big = format!("pub fn f(x: u64) -> u64 {{ x + 1 }}\n// {}\n", "a".repeat(1_050_000));
    let ws = sb.write_files("ws", &[
        ("Cargo.toml", "[workspace]\nmembers=[\"big\",\"small\"]\nresolver=\"2\"\n"),
        ("big/Cargo.toml", "[package]\nname=\"big\"\nversion=\"0.1.0\"\nedition=\"2021\"\n"),
        ("big/src/lib.rs", &big),
        ("small/Cargo.toml", "[package]\nname=\"small\"\nversion=\"0.1.0\"\nedition=\"2021\"\n"),
        ("small/src/lib.rs", "pub fn s() -> u64 { 1 }\n"),
    ]);
    let calls = sb.join("calls");
    let shim = sb.join("bin/rustc");
    common::fake_script(&shim, &format!(
        "thr=$(printf '%s\\n' \"$@\" | grep -- '^-Zthreads' | tr '\\n' ' ')\n\
         crate=$(printf '%s\\n' \"$@\" | grep -A1 -x -- --crate-name | tail -1)\n\
         case \" $* \" in *codegen-backend=*) be=forge;; *) be=llvm;; esac\n\
         [ -n \"$crate\" ] && echo \"$crate $be boot=${{RUSTC_BOOTSTRAP:-unset}} thr=${{thr:-none}}\" >> {calls:?}\nexec {rustc:?} \"$@\""
    ));
    let run = |args: &[&str], env: &[(&str, &str)]| {
        let _ = fs::remove_file(&calls);
        let _ = fs::remove_dir_all(ws.join("target"));
        let mut cmd = sb.forge_cmd(&ws, args, env);
        cmd.arg("--offline").env("FORGE_BACKEND", &plugin).env("FORGE_CARGO", rustc.with_file_name("cargo")).env("FORGE_RUSTC", &shim).env("FORGE_POWER", "max").env("FORGE_NATIVE_CACHE", "0");
        assert!(cmd.output().unwrap().status.success());
        fs::read_to_string(&calls).unwrap_or_default()
    };
    let c1 = run(&["build"], &[]);
    assert!(c1.contains("small forge boot=1 thr=none") && (std::thread::available_parallelism().map_or(1, usize::from) <= 1 || c1.contains("big forge boot=1 thr=-Zthreads=")), "{c1}");
    assert!(!run(&["build", "--llvm"], &[]).contains("boot=1"));
    assert!(!run(&["build"], &[("RUSTC_BOOTSTRAP", "-1")]).contains("-Zthreads="));
}
