//! End-to-end integration tests for rustc frontend/I/O flag reductions,
//! job-bounded frontend threads, and non-blocking background S3 uploads.

#[cfg(unix)]
mod common;

use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const FORGE: &str = env!("CARGO_BIN_EXE_forge");
const TEST_BUCKET: &str = "forge-async-s3-test";
const TEST_AKID: &str = "AKIAFORGETESTASYNC01";
const TEST_SECRET: &str = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYFORGEASYNC";

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("forge-flags-async-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_file(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, content).unwrap();
}

fn write_trusted_config(home: &Path, toml: &str) {
    fs::create_dir_all(home).unwrap();
    #[cfg(unix)]
    fs::set_permissions(home, fs::Permissions::from_mode(0o700)).unwrap();
    let cfg = home.join("config.toml");
    fs::write(&cfg, toml).unwrap();
    #[cfg(unix)]
    fs::set_permissions(&cfg, fs::Permissions::from_mode(0o600)).unwrap();
}

fn real_tool(name: &str) -> PathBuf {
    let cargo = PathBuf::from(env!("CARGO"));
    if name == "cargo" {
        return cargo;
    }
    if name == "rustc"
        && let Some(r) = std::env::var_os("RUSTC")
    {
        return PathBuf::from(r);
    }
    cargo.with_file_name(format!("{name}{}", std::env::consts::EXE_SUFFIX))
}

fn is_nightly_rustc(rustc: &Path) -> bool {
    let output = Command::new(rustc).arg("-vV").output().unwrap();
    assert!(output.status.success(), "{}", combined(&output));
    String::from_utf8_lossy(&output.stdout).contains("nightly")
}

fn forge_cmd(home: &Path, cwd: &Path) -> Command {
    let mut cmd = Command::new(FORGE);
    for (name, _) in std::env::vars_os() {
        let name = name.to_string_lossy().into_owned();
        let strip = ["FORGE_", "__FORGE_", "CARGO", "RUSTFLAGS", "MAKEFLAGS", "MFLAGS", "AWS_"]
            .iter()
            .any(|p| name.starts_with(p));
        if strip && !matches!(name.as_str(), "CARGO_HOME" | "RUSTUP_HOME") {
            cmd.env_remove(name);
        }
    }
    cmd.current_dir(cwd)
        .env("FORGE_HOME", home)
        .env("FORGE_NATIVE_CACHE", "0")
        .env("CARGO_INCREMENTAL", "0")
        .env("AWS_SHARED_CREDENTIALS_FILE", home.join("no-aws-creds"))
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("DYLD_LIBRARY_PATH");
    // Windows debug info can embed the target directory in an rlib, making
    // the fixture ineligible for both local reuse and S3 publication.
    #[cfg(windows)]
    cmd.env("CARGO_PROFILE_DEV_DEBUG", "0");
    cmd
}

fn combined(out: &Output) -> String {
    format!(
        "status: {:?}\n--- stdout ---\n{}\n--- stderr ---\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    )
}

fn find_depinfo(dir: &Path, prefix: &str) -> Option<PathBuf> {
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for entry in fs::read_dir(&d).ok()?.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|e| e == "d")
                && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(prefix))
            {
                return Some(p);
            }
        }
    }
    None
}

#[test]
fn dep_info_omit_d_target_reduces_depinfo_and_respects_user_override() {
    let real_rustc = real_tool("rustc");
    if !is_nightly_rustc(&real_rustc) {
        return;
    }
    let tmp = TempDir::new("dep-info-omit");
    let home = tmp.path().join("home");
    let store = tmp.path().join("store");
    let proj = tmp.path().join("proj");
    write_file(
        &proj.join("Cargo.toml"),
        "[package]\nname = \"omit_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_file(&proj.join("src/lib.rs"), "pub fn val() -> u32 { 42 }\n");

    // 1. Default build on nightly injects `-Zdep-info-omit-d-target`.
    let target1 = tmp.path().join("target1");
    let out1 = forge_cmd(&home, &proj)
        .args(["build", "--llvm", "--offline"])
        .env("FORGE_STORE", &store)
        .env("FORGE_CARGO", real_tool("cargo"))
        .env("FORGE_RUSTC", &real_rustc)
        .env("CARGO_TARGET_DIR", &target1)
        .env("FORGE_VERBOSE", "1")
        .output()
        .unwrap();
    assert!(out1.status.success(), "{}", combined(&out1));
    let dep1 = find_depinfo(&target1, "omit_demo-").expect("dep-info file");
    let text1 = fs::read_to_string(&dep1).unwrap();
    assert!(
        !text1.lines().any(|l| l.contains(".d: ")),
        "expected omitted .d target rule in:\n{text1}"
    );
    assert!(
        text1.lines().any(|l| l.contains("libomit_demo-") && l.contains(": ")),
        "expected artifact target rule in:\n{text1}"
    );

    // 2. Clean target with same settings gets a store hit.
    let target2 = tmp.path().join("target2");
    let out2 = forge_cmd(&home, &proj)
        .args(["build", "--llvm", "--offline"])
        .env("FORGE_STORE", &store)
        .env("FORGE_CARGO", real_tool("cargo"))
        .env("FORGE_RUSTC", &real_rustc)
        .env("CARGO_TARGET_DIR", &target2)
        .env("FORGE_VERBOSE", "1")
        .output()
        .unwrap();
    let log2 = combined(&out2);
    assert!(out2.status.success(), "{log2}");
    assert!(log2.contains("hit omit_demo "), "expected store hit:\n{log2}");

    // 3. Explicit `-Zdep-info-omit-d-target=no` overrides Forge, keeps `.d:` rule,
    //    and uses a distinct store key (miss instead of colliding with #1).
    let target3 = tmp.path().join("target3");
    let out3 = forge_cmd(&home, &proj)
        .args(["build", "--llvm", "--offline"])
        .env("FORGE_STORE", &store)
        .env("FORGE_CARGO", real_tool("cargo"))
        .env("FORGE_RUSTC", &real_rustc)
        .env("CARGO_TARGET_DIR", &target3)
        .env("RUSTFLAGS", "-Zdep-info-omit-d-target=no")
        .env("FORGE_VERBOSE", "1")
        .output()
        .unwrap();
    let log3 = combined(&out3);
    assert!(out3.status.success(), "{log3}");
    assert!(log3.contains("miss omit_demo "), "explicit override must have its own store key:\n{log3}");
    let dep3 = find_depinfo(&target3, "omit_demo-").expect("dep-info file");
    let text3 = fs::read_to_string(&dep3).unwrap();
    assert!(
        text3.lines().any(|l| l.contains(".d: ")),
        "explicit =no must restore .d target rule:\n{text3}"
    );
}

/// The trace includes the flags Forge adds to each rustc invocation.
fn key_trace(dir: &Path, name: &str, log: &str) -> String {
    let prefix = format!("{name}-");
    let trace = fs::read_dir(dir).unwrap().flatten()
        .find(|e| e.file_name().to_string_lossy().starts_with(&prefix))
        .unwrap_or_else(|| panic!("no key trace for {name}:\n{log}"));
    fs::read_to_string(trace.path()).unwrap()
}

/// Exercise the same monomorphization in two libraries and their final link.
/// The end-to-end job supplies the backend. A local workspace build places it
/// alongside the CLI.
#[test]
fn release_lto_shares_generics_for_size_or_by_opt_in() {
    let backend = std::env::var_os("FORGE_BACKEND").map(PathBuf::from).unwrap_or_else(|| {
        Path::new(FORGE).with_file_name(format!(
            "{}rustc_codegen_forge{}",
            std::env::consts::DLL_PREFIX,
            std::env::consts::DLL_SUFFIX
        ))
    });
    if !backend.is_file() && std::env::var_os("FORGE_BACKEND").is_none() {
        eprintln!("no local Forge backend, skipping release LTO test");
        return;
    }
    let tmp = TempDir::new("share-generics");
    let proj = tmp.path().join("proj");
    let target = tmp.path().join("target");
    write_file(
        &proj.join("Cargo.toml"),
        r#"[package]
name = "share_app"
version = "0.1.0"
edition = "2021"
[dependencies]
share_base = { path = "base" }
share_user = { path = "user" }
"#,
    );
    write_file(
        &proj.join("base/Cargo.toml"),
        "[package]\nname = \"share_base\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_file(
        &proj.join("base/src/lib.rs"),
        "#[inline(never)] pub fn twice<T: Copy + std::ops::Add<Output = T>>(x: T) -> T { x + x }\n\
         pub fn from_base(x: u64) -> u64 { twice(x) }\n",
    );
    write_file(
        &proj.join("user/Cargo.toml"),
        "[package]\nname = \"share_user\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\
         [dependencies]\nshare_base = { path = \"../base\" }\n",
    );
    write_file(
        &proj.join("user/src/lib.rs"),
        "pub fn combined(x: u64) -> u64 { share_base::twice(x) + share_base::from_base(x) }\n",
    );
    write_file(
        &proj.join("src/main.rs"),
        r#"fn main() {
    let x = std::hint::black_box(7_u64);
    println!("{}", share_user::combined(x) + share_base::twice(x));
}
"#,
    );
    let rustc = real_tool("rustc");
    let build = |case: &str, settings: &[(&str, &str)], share: bool| {
        let traces = tmp.path().join(case);
        fs::create_dir(&traces).unwrap();
        let mut cmd = forge_cmd(&tmp.path().join("home"), &proj);
        #[cfg(windows)]
        cmd.env("FORGE_EXPERIMENTAL_WINDOWS", "1");
        let out = cmd
            .args(["build", "--release", "--offline", "--no-llvm-fallback"])
            .env("FORGE_BACKEND", &backend)
            .env("FORGE_STORE", tmp.path().join("store"))
            .env("FORGE_CARGO", real_tool("cargo"))
            .env("FORGE_RUSTC", &rustc)
            .env("CARGO_TARGET_DIR", &target)
            .env("CARGO_BUILD_JOBS", "4")
            .env("FORGE_KEY_TRACE", &traces)
            .env("FORGE_TIME", "1")
            .envs(settings.iter().copied())
            .output()
            .unwrap();
        let log = combined(&out);
        let lto = log.contains(": whole program of ") || log.contains(": whole program from the store, ");
        assert!(out.status.success() && lto, "{case}\n{log}");
        for name in ["share_base", "share_user", "share_app"] {
            // MSVC links with LIB have no key.
            if name == "share_app" && cfg!(target_env = "msvc") {
                continue;
            }
            let flags = key_trace(&traces, name, &log);
            let sharing = flags.lines().find(|l| l.starts_with("-Zshare-generics"));
            assert_eq!(sharing, share.then_some("-Zshare-generics=yes"), "{case} {name}\n{flags}");
            assert!(!flags.lines().any(|l| l.starts_with("-Zmir-opt-level=")), "{case} {name}\n{flags}");
        }
        let exe = target.join(format!("release/share_app{}", std::env::consts::EXE_SUFFIX));
        let run = Command::new(exe).output().unwrap();
        assert!(run.status.success(), "{}", combined(&run));
        assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "42");
        log.contains(": whole-program key in ")
    };
    // Same target and store. Toggling just the opt-in must rerun the wrapper
    // and leave the whole-program cache available wherever it was before.
    let opt_in = ("FORGE_EXPERIMENTAL_SHARE_GENERICS", "1");
    let cached = build("speed", &[], false);
    assert_eq!(build("opt-in", &[opt_in], true), cached, "sharing changed cache eligibility");
    build("abort", &[("CARGO_PROFILE_RELEASE_OPT_LEVEL", "2"), ("CARGO_PROFILE_RELEASE_PANIC", "abort")], false);
    build("size", &[("CARGO_PROFILE_RELEASE_OPT_LEVEL", "z"), ("CARGO_PROFILE_RELEASE_LTO", "thin")], true);
    if is_nightly_rustc(&rustc) {
        build("override", &[opt_in, ("RUSTFLAGS", "-Zshare-generics=no -Zmir-opt-level=2")], false);
    }
}

#[test]
fn job_limit_clamps_frontend_threads_without_oversubscription() {
    let rustc = real_tool("rustc");
    if !is_nightly_rustc(&rustc) {
        return;
    }
    let tmp = TempDir::new("job-clamp-threads");
    let home = tmp.path().join("home");
    let proj = tmp.path().join("proj");
    write_file(&proj.join("Cargo.toml"), "[package]\nname = \"big\"\nversion = \"0.1.0\"\nedition = \"2021\"\n");
    write_file(&proj.join("src/lib.rs"), &" ".repeat(200_000));

    let run = |label: &str, extra: &[(&str, &str)]| {
        let traces = tmp.path().join(label);
        fs::create_dir(&traces).unwrap();
        let out = forge_cmd(&home, &proj)
            .args(["build", "--llvm", "--offline"])
            .env("FORGE_CARGO", real_tool("cargo"))
            .env("FORGE_RUSTC", &rustc)
            .env("FORGE_POWER", "max")
            .env("FORGE_STORE", tmp.path().join("store"))
            .env("CARGO_TARGET_DIR", tmp.path().join(format!("target-{label}")))
            .env("FORGE_KEY_TRACE", &traces)
            .envs(extra.iter().copied())
            .output()
            .unwrap();
        let log = combined(&out);
        assert!(out.status.success(), "{log}");
        key_trace(&traces, "big", &log)
    };

    let one = run("one", &[("FORGE_JOBS", "1")]);
    assert!(!one.contains("-Zthreads="), "{one}");
    assert_eq!(one, run("cargo", &[("CARGO_BUILD_JOBS", "1")]));
    if std::thread::available_parallelism().is_ok_and(|n| n.get() >= 2) {
        let two = run("two", &[("FORGE_JOBS", "2")]);
        assert!(two.lines().any(|line| line == "-Zthreads=2"), "{two}");
        assert_ne!(one, two);
    }
    // Pinning the frontend count keeps K1 stable across different job limits.
    let pinned = run("pinned", &[("FORGE_JOBS", "1"), ("FORGE_THREADS", "3")]);
    assert!(pinned.lines().any(|line| line == "-Zthreads=3"), "{pinned}");
    assert_eq!(pinned, run("other", &[("FORGE_JOBS", "2"), ("FORGE_THREADS", "3")]));
}

struct DelayedS3State {
    objects: HashMap<String, Vec<u8>>,
    put_finished_ms: Vec<(String, u128)>,
    put_delay: Duration,
    epoch: Instant,
}

struct DelayedS3Server {
    addr: String,
    state: Arc<Mutex<DelayedS3State>>,
    shutdown: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl DelayedS3Server {
    fn start(put_delay: Duration, epoch: Instant) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        listener.set_nonblocking(true).unwrap();
        let state = Arc::new(Mutex::new(DelayedS3State {
            objects: HashMap::new(),
            put_finished_ms: Vec::new(),
            put_delay,
            epoch,
        }));
        let shutdown = Arc::new(AtomicBool::new(false));
        let st = Arc::clone(&state);
        let sd = Arc::clone(&shutdown);
        let handle = thread::spawn(move || {
            while !sd.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let st_conn = Arc::clone(&st);
                        thread::spawn(move || {
                            let _ = handle_delayed_s3(stream, &st_conn);
                        });
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });
        Self {
            addr,
            state,
            shutdown,
            handle: Some(handle),
        }
    }

    fn endpoint(&self) -> String {
        format!("http://{}", self.addr)
    }

    #[cfg(unix)]
    fn set_delay(&self, delay: Duration) {
        self.state.lock().unwrap().put_delay = delay;
    }

    fn put_times(&self) -> Vec<(String, u128)> {
        self.state.lock().unwrap().put_finished_ms.clone()
    }

    #[cfg(unix)]
    fn clear_put_times(&self) {
        self.state.lock().unwrap().put_finished_ms.clear();
    }

    #[cfg(unix)]
    fn clear_objects(&self) {
        self.state.lock().unwrap().objects.clear();
    }

    fn unit_count(&self) -> usize {
        self.state
            .lock()
            .unwrap()
            .objects
            .keys()
            .filter(|k| k.contains("v2/units/"))
            .count()
    }
}

impl Drop for DelayedS3Server {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(&self.addr);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn handle_delayed_s3(mut stream: TcpStream, state: &Arc<Mutex<DelayedS3State>>) -> std::io::Result<()> {
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;
    let mut raw = Vec::new();
    let mut buf = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut buf)?;
        if n == 0 {
            return Ok(());
        }
        raw.extend_from_slice(&buf[..n]);
        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };
    let head = String::from_utf8_lossy(&raw[..header_end]).into_owned();
    let mut lines = head.split("\r\n");
    let req_line = lines.next().unwrap_or_default();
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();
    let content_len: usize = lines
        .find_map(|l| {
            let (k, v) = l.split_once(':')?;
            k.eq_ignore_ascii_case("content-length").then(|| v.trim().parse().ok()).flatten()
        })
        .unwrap_or(0);
    let mut body = raw[header_end..].to_vec();
    if body.len() < content_len {
        let start = body.len();
        body.resize(content_len, 0);
        stream.read_exact(&mut body[start..])?;
    } else {
        body.truncate(content_len);
    }
    let key = path
        .split('?')
        .next()
        .unwrap_or("")
        .strip_prefix(&format!("/{TEST_BUCKET}/"))
        .unwrap_or("")
        .to_string();

    if method == "PUT" {
        let delay = state.lock().unwrap().put_delay;
        if !delay.is_zero() {
            thread::sleep(delay);
        }
        let mut st = state.lock().unwrap();
        let elapsed_ms = st.epoch.elapsed().as_millis();
        st.objects.insert(key.clone(), body);
        st.put_finished_ms.push((key, elapsed_ms));
        drop(st);
        stream.write_all(b"HTTP/1.1 200 OK\r\nETag: \"ok\"\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")?;
        return stream.flush();
    }

    let (status, resp_body) = {
        let st = state.lock().unwrap();
        match method.as_str() {
            "HEAD" => match st.objects.get(&key) {
                Some(data) => (format!("200 OK\r\nContent-Length: {}", data.len()), Vec::new()),
                None => ("404 Not Found\r\nContent-Length: 0".into(), Vec::new()),
            },
            "GET" => match st.objects.get(&key) {
                Some(data) => (format!("200 OK\r\nContent-Length: {}", data.len()), data.clone()),
                None => ("404 Not Found\r\nContent-Length: 0".into(), Vec::new()),
            },
            _ => ("405 Method Not Allowed\r\nContent-Length: 0".into(), Vec::new()),
        }
    };
    let resp = format!("HTTP/1.1 {status}\r\nConnection: close\r\n\r\n");
    stream.write_all(resp.as_bytes())?;
    if !resp_body.is_empty() {
        stream.write_all(&resp_body)?;
    }
    stream.flush()
}

#[cfg(unix)]
#[test]
fn async_s3_upload_does_not_block_downstream_compilation_and_sync_mode_works() {
    let epoch = Instant::now();
    let server = DelayedS3Server::start(Duration::from_millis(350), epoch);
    let tmp = TempDir::new("async-s3-overlap");
    let real_cargo = real_tool("cargo");
    let real_rustc = real_tool("rustc");

    let proj = tmp.path().join("ws");
    write_file(
        &proj.join("Cargo.toml"),
        "[workspace]\nmembers = [\"dep_a\", \"dep_b\"]\nresolver = \"2\"\n",
    );
    write_file(
        &proj.join("dep_a/Cargo.toml"),
        "[package]\nname = \"dep_a\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_file(&proj.join("dep_a/src/lib.rs"), "pub fn a() -> u32 { 10 }\n");
    write_file(
        &proj.join("dep_b/Cargo.toml"),
        "[package]\nname = \"dep_b\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\ndep_a = { path = \"../dep_a\" }\n",
    );
    write_file(&proj.join("dep_b/src/lib.rs"), "pub fn b() -> u32 { dep_a::a() + 32 }\n");

    let home = tmp.path().join("home");
    write_trusted_config(
        &home,
        &format!(
            "[store.s3]\nbucket = \"{TEST_BUCKET}\"\nregion = \"us-east-1\"\nendpoint = \"{}\"\n",
            server.endpoint()
        ),
    );

    // Spy rustc records compiled crates and pings a local TCP listener in this
    // test process when `dep_b` starts compiling so we capture exact timestamps
    // without external utilities.
    let event_log = tmp.path().join("events.log");
    let spy_rustc = tmp.path().join("bin/rustc");
    let notify_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let notify_addr = notify_listener.local_addr().unwrap();
    notify_listener.set_nonblocking(true).unwrap();
    let dep_b_starts: Arc<Mutex<Vec<u128>>> = Arc::new(Mutex::new(Vec::new()));
    let dep_b_starts_srv = Arc::clone(&dep_b_starts);
    let stop_notify = Arc::new(AtomicBool::new(false));
    let stop_notify_srv = Arc::clone(&stop_notify);
    let notify_thread = thread::spawn(move || {
        while !stop_notify_srv.load(Ordering::Relaxed) {
            if let Ok((_stream, _)) = notify_listener.accept() {
                dep_b_starts_srv.lock().unwrap().push(epoch.elapsed().as_millis());
            } else {
                thread::sleep(Duration::from_millis(2));
            }
        }
    });

    let self_exe = std::env::current_exe().unwrap();
    common::write_executable(
        &spy_rustc,
        &format!(
            "#!/bin/sh\n\
             crate=''\n\
             prev=''\n\
             for arg in \"$@\"; do\n\
             \x20 if [ \"$prev\" = \"--crate-name\" ]; then crate=\"$arg\"; fi\n\
             \x20 prev=\"$arg\"\n\
             done\n\
             if [ \"$crate\" = \"dep_a\" ] || [ \"$crate\" = \"dep_b\" ]; then\n\
             \x20 echo \"$crate\" >> {log:?}\n\
             fi\n\
             if [ \"$crate\" = \"dep_b\" ]; then\n\
             \x20 FORGE_TEST_PING={addr:?} {exe:?} --exact helper_ping_notify --nocapture >/dev/null 2>&1 || true\n\
             fi\n\
             exec {real:?} \"$@\"\n",
            log = event_log,
            addr = notify_addr.to_string(),
            exe = self_exe,
            real = real_rustc,
        ),
    );

    let run_build = |store: &Path, target: &Path, extra: &[(&str, &str)]| -> Output {
        let mut cmd = forge_cmd(&home, &proj);
        cmd.args(["build", "--llvm", "-j", "1"])
            .env("FORGE_STORE", store)
            .env("FORGE_CARGO", &real_cargo)
            .env("FORGE_RUSTC", &spy_rustc)
            .env("CARGO_TARGET_DIR", target)
            .env("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID)
            .env("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET)
            .env("FORGE_VERBOSE", "1");
        for &(k, v) in extra {
            cmd.env(k, v);
        }
        cmd.output().unwrap()
    };

    // 1. Default ASYNC upload mode (with `-j 1` so Cargo only starts `dep_b`
    //    after `dep_a`'s wrapper process exits!):
    //    Even with a 350ms S3 PUT delay (at least 700ms for blob + manifest),
    //    `dep_b` MUST start compiling BEFORE `dep_a`'s unit manifest PUT finishes!
    let store1 = tmp.path().join("store1");
    let target1 = tmp.path().join("target1");
    let out1 = run_build(&store1, &target1, &[]);
    assert!(out1.status.success(), "{}", combined(&out1));
    assert_eq!(server.unit_count(), 2, "both dep_a and dep_b must finish uploading before forge exits");
    let dep_b_start_async = *dep_b_starts.lock().unwrap().first().expect("dep_b start timestamp");
    let first_unit_put_async = server
        .put_times()
        .into_iter()
        .filter(|(k, _)| k.contains("v2/units/"))
        .map(|(_, t)| t)
        .min()
        .expect("unit manifest PUT timestamp");
    assert!(
        dep_b_start_async < first_unit_put_async,
        "async upload must unblock dep_b ({dep_b_start_async}ms) BEFORE dep_a unit manifest PUT finishes ({first_unit_put_async}ms)"
    );

    // 2. Fresh L1 store hits S3 for BOTH crates with ZERO rustc invocations!
    server.set_delay(Duration::ZERO);
    let _ = fs::remove_file(&event_log);
    let store2 = tmp.path().join("store2");
    let target2 = tmp.path().join("target2");
    let out2 = run_build(&store2, &target2, &[]);
    let log2 = combined(&out2);
    assert!(out2.status.success(), "{log2}");
    assert!(!event_log.exists(), "expected zero rustc invocations on L2 S3 hit:\n{log2}");
    assert!(log2.contains("remote S3: 2 hits"), "expected 2 S3 hits:\n{log2}");

    // 3. Deterministic SYNC upload mode (`FORGE_STORE_S3_SYNC_UPLOAD=1`):
    //    `dep_b` MUST start AFTER `dep_a`'s unit manifest PUT finishes!
    server.clear_objects();
    server.clear_put_times();
    server.set_delay(Duration::from_millis(200));
    dep_b_starts.lock().unwrap().clear();
    let store3 = tmp.path().join("store3");
    let target3 = tmp.path().join("target3");
    let out3 = run_build(&store3, &target3, &[("FORGE_STORE_S3_SYNC_UPLOAD", "1")]);
    assert!(out3.status.success(), "{}", combined(&out3));
    assert_eq!(server.unit_count(), 2);
    let dep_b_start_sync = *dep_b_starts.lock().unwrap().first().expect("dep_b sync start timestamp");
    let first_unit_put_sync = server
        .put_times()
        .into_iter()
        .filter(|(k, _)| k.contains("v2/units/"))
        .map(|(_, t)| t)
        .min()
        .expect("unit manifest sync PUT timestamp");
    assert!(
        dep_b_start_sync >= first_unit_put_sync,
        "sync upload mode must complete dep_a unit PUT ({first_unit_put_sync}ms) BEFORE dep_b starts ({dep_b_start_sync}ms)"
    );

    stop_notify.store(true, Ordering::Relaxed);
    let _ = TcpStream::connect(notify_addr);
    let _ = notify_thread.join();
}

/// Offline environment variables (`FORGE_OFFLINE=1` and `CARGO_NET_OFFLINE=true`)
/// must suppress starting the background S3 uploader (zero network requests).
#[test]
fn offline_env_vars_skip_background_s3_uploader() {
    let real_rustc = real_tool("rustc");
    let real_cargo = real_tool("cargo");
    let server = DelayedS3Server::start(Duration::ZERO, Instant::now());

    let tmp = TempDir::new("offline-env-s3");
    let home = tmp.path().join("home");
    let proj = tmp.path().join("proj");

    write_trusted_config(
        &home,
        &format!(
            "[store.s3]\nbucket = {TEST_BUCKET:?}\nendpoint = {:?}\nallow_http = true\npath_style = true\n",
            server.endpoint()
        ),
    );
    write_file(
        &proj.join("Cargo.toml"),
        "[package]\nname = \"offline_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_file(&proj.join("src/lib.rs"), "pub fn ok() -> u32 { 7 }\n");

    // Unix can also verify the private queue variable with a shell script.
    #[cfg(unix)]
    let queue_log = tmp.path().join("queue-env.log");
    #[cfg(unix)]
    let spy_cargo = tmp.path().join("spy-cargo");
    #[cfg(not(unix))]
    let spy_cargo = real_cargo;
    #[cfg(unix)]
    common::write_executable(
        &spy_cargo,
        &format!(
            "#!/bin/sh\n\
             if [ -n \"${{__FORGE_S3_UPLOAD_QUEUE:-}}\" ]; then\n\
               printf '%s\\n' \"$__FORGE_S3_UPLOAD_QUEUE\" >> {log:?}\n\
             fi\n\
             exec {real:?} \"$@\"\n",
            log = queue_log,
            real = real_cargo,
        ),
    );

    for (idx, (var, val)) in [("FORGE_OFFLINE", "1"), ("CARGO_NET_OFFLINE", "true")].into_iter().enumerate() {
        #[cfg(unix)]
        let _ = fs::remove_file(&queue_log);
        let store = tmp.path().join(format!("store-{idx}"));
        let target = tmp.path().join(format!("target-{idx}"));
        let out = forge_cmd(&home, &proj)
            .args(["build", "--llvm"])
            .env("FORGE_STORE", &store)
            .env("FORGE_CARGO", &spy_cargo)
            .env("FORGE_RUSTC", &real_rustc)
            .env("CARGO_TARGET_DIR", &target)
            .env("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID)
            .env("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET)
            .env(var, val)
            .output()
            .unwrap();
        assert!(out.status.success(), "{var}={val}: {}", combined(&out));
        #[cfg(unix)]
        assert!(
            !queue_log.exists(),
            "{var}={val} must not start BackgroundUploader or set __FORGE_S3_UPLOAD_QUEUE: {:?}",
            fs::read_to_string(&queue_log)
        );
        assert_eq!(server.unit_count(), 0, "{var}={val} must not upload any units to S3");
        assert!(server.put_times().is_empty(), "{var}={val} must not send any PUTs to S3");
    }

    // Positive control: without offline env vars, `BackgroundUploader` starts and sets `__FORGE_S3_UPLOAD_QUEUE`.
    #[cfg(unix)]
    let _ = fs::remove_file(&queue_log);
    let store_online = tmp.path().join("store-online");
    let target_online = tmp.path().join("target-online");
    let out_online = forge_cmd(&home, &proj)
        .args(["build", "--llvm"])
        .env("FORGE_STORE", &store_online)
        .env("FORGE_VERBOSE", "1")
        .env("FORGE_CARGO", &spy_cargo)
        .env("FORGE_RUSTC", &real_rustc)
        .env("CARGO_TARGET_DIR", &target_online)
        .env("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID)
        .env("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET)
        .output()
        .unwrap();
    assert!(out_online.status.success(), "online: {}", combined(&out_online));
    #[cfg(unix)]
    assert!(
        queue_log.exists() && !fs::read_to_string(&queue_log).unwrap().trim().is_empty(),
        "online build must start BackgroundUploader and pass __FORGE_S3_UPLOAD_QUEUE to cargo"
    );
    assert_eq!(server.unit_count(), 1, "online build must upload the unit to S3:\n{}", combined(&out_online));
}

/// Notify the local listener when the dependent crate starts compiling.
#[cfg(unix)]
#[test]
fn helper_ping_notify() {
    let Some(addr) = std::env::var("FORGE_TEST_PING").ok().filter(|s| !s.is_empty()) else {
        return;
    };
    let _ = TcpStream::connect(addr);
}
