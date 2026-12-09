//! End-to-end integration tests for the native S3-compatible remote build cache (L2 store).

use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

const TEST_BUCKET: &str = "forge-e2e-cache";
const TEST_PREFIX: &str = "ci/e2e";
const TEST_AKID: &str = "AKIAFORGETEST1234567";
const TEST_SECRET: &str = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYFORGESECRET";
const TEST_TOKEN: &str = "FwoGZXIvYXdzEBYaDForgeSessionToken";

#[derive(Clone, Debug)]
struct RecordedRequest {
    method: String,
    path: String,
    headers: HashMap<String, String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(unix), allow(dead_code))]
enum ServerBehavior {
    Normal,
    /// Tamper with the decompressed bytes of every blob GET (preserving exact
    /// size & valid LZ4 framing) so only BLAKE3 verification catches it.
    TamperBlobs,
    /// Return a fixed HTTP status (e.g. 503 or 403) for every request.
    ForceStatus(u16),
}

struct MockS3State {
    objects: HashMap<String, Vec<u8>>,
    requests: Vec<RecordedRequest>,
    behavior: ServerBehavior,
    require_auth: bool,
}

struct MockS3Server {
    addr: String,
    state: Arc<Mutex<MockS3State>>,
    shutdown: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl MockS3Server {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock S3 listener");
        let addr = listener.local_addr().unwrap().to_string();
        listener.set_nonblocking(true).unwrap();

        let state = Arc::new(Mutex::new(MockS3State {
            objects: HashMap::new(),
            requests: Vec::new(),
            behavior: ServerBehavior::Normal,
            require_auth: true,
        }));
        let shutdown = Arc::new(AtomicBool::new(false));

        let st = Arc::clone(&state);
        let sd = Arc::clone(&shutdown);
        let handle = thread::spawn(move || {
            while !sd.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = handle_http_connection(stream, &st);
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

    fn set_behavior(&self, b: ServerBehavior) {
        self.state.lock().unwrap().behavior = b;
    }

    #[cfg_attr(not(unix), allow(dead_code))]
    fn clear_requests(&self) {
        self.state.lock().unwrap().requests.clear();
    }

    fn requests(&self) -> Vec<RecordedRequest> {
        self.state.lock().unwrap().requests.clone()
    }

    #[cfg_attr(not(unix), allow(dead_code))]
    fn object_keys(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.state.lock().unwrap().objects.keys().cloned().collect();
        keys.sort();
        keys
    }
}

impl Drop for MockS3Server {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(&self.addr);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn handle_http_connection(mut stream: TcpStream, state: &Arc<Mutex<MockS3State>>) -> std::io::Result<()> {
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;

    let mut raw = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            return Ok(());
        }
        raw.extend_from_slice(&chunk[..n]);
        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
        if raw.len() > 1 << 20 {
            return Ok(());
        }
    };

    let head_text = String::from_utf8_lossy(&raw[..header_end]).into_owned();
    let mut lines = head_text.split("\r\n");
    let req_line = lines.next().unwrap_or_default();
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();

    let mut headers = HashMap::new();
    for line in lines {
        if line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let content_len: usize = headers
        .get("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let mut body = raw[header_end..].to_vec();
    if body.len() < content_len {
        let missing = content_len - body.len();
        let start = body.len();
        body.resize(content_len, 0);
        stream.read_exact(&mut body[start..start + missing])?;
    } else if body.len() > content_len {
        body.truncate(content_len);
    }

    let (status, reason, resp_body) = {
        let mut st = state.lock().unwrap();
        st.requests.push(RecordedRequest {
            method: method.clone(),
            path: path.clone(),
            headers: headers.clone(),
        });

        match st.behavior {
            ServerBehavior::ForceStatus(code) => (code, status_reason(code), Vec::new()),
            ServerBehavior::Normal | ServerBehavior::TamperBlobs => {
                let auth_ok = !st.require_auth
                    || headers.get("authorization").is_some_and(|a| {
                        a.starts_with(&format!("AWS4-HMAC-SHA256 Credential={TEST_AKID}/"))
                            && a.contains("SignedHeaders=")
                            && a.contains("Signature=")
                    });
                let amz_headers_ok = headers.contains_key("x-amz-date")
                    && headers.get("x-amz-content-sha256").is_some_and(|h| {
                        h.len() == 64
                            && h.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                            && (method == "PUT"
                                || h == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
                    });

                if !auth_ok || !amz_headers_ok {
                    (
                        403,
                        "Forbidden",
                        b"<Error><Code>AccessDenied</Code></Error>".to_vec(),
                    )
                } else {
                    let bucket_root = format!("/{TEST_BUCKET}");
                    if path == bucket_root || path == format!("{bucket_root}/") {
                        if method == "HEAD" {
                            (200, "OK", Vec::new())
                        } else {
                            (405, "Method Not Allowed", Vec::new())
                        }
                    } else if let Some(key) = path.strip_prefix(&format!("{bucket_root}/")) {
                        match method.as_str() {
                            "PUT" => {
                                st.objects.insert(key.to_string(), body);
                                (200, "OK", Vec::new())
                            }
                            "HEAD" => {
                                if st.objects.contains_key(key) {
                                    (200, "OK", Vec::new())
                                } else {
                                    (404, "Not Found", Vec::new())
                                }
                            }
                            "GET" => match st.objects.get(key) {
                                Some(data) => {
                                    if st.behavior == ServerBehavior::TamperBlobs
                                        && key.contains("/v2/blobs/")
                                    {
                                        // Decompress, flip 1 bit while keeping identical length, and re-compress.
                                        let mut plain = lz4_flex::block::decompress_size_prepended(data)
                                            .expect("valid lz4 blob in mock S3");
                                        if let Some(first) = plain.first_mut() {
                                            *first ^= 0xff;
                                        } else {
                                            plain.push(0x42);
                                        }
                                        let tampered = lz4_flex::block::compress_prepend_size(&plain);
                                        (200, "OK", tampered)
                                    } else {
                                        (200, "OK", data.clone())
                                    }
                                }
                                None => (
                                    404,
                                    "Not Found",
                                    b"<Error><Code>NoSuchKey</Code></Error>".to_vec(),
                                ),
                            },
                            _ => (405, "Method Not Allowed", Vec::new()),
                        }
                    } else {
                        (
                            404,
                            "Not Found",
                            b"<Error><Code>NoSuchBucket</Code></Error>".to_vec(),
                        )
                    }
                }
            }
        }
    };

    let wire_len = resp_body.len();
    let header_bytes = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Length: {wire_len}\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(header_bytes.as_bytes())?;
    if method != "HEAD" && !resp_body.is_empty() {
        stream.write_all(&resp_body)?;
    }
    stream.flush()?;
    Ok(())
}

fn status_reason(code: u16) -> &'static str {
    match code {
        200 => "OK",
        403 => "Forbidden",
        404 => "Not Found",
        503 => "Service Unavailable",
        _ => "Error",
    }
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("forge-s3-e2e-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let dir = dir.canonicalize().unwrap_or(dir);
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

fn combined(out: &Output) -> String {
    format!(
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

fn write_trusted_config(home: &Path, text: &str) {
    fs::create_dir_all(home).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(home, fs::Permissions::from_mode(0o700)).unwrap();
    }
    let cfg = home.join("config.toml");
    fs::write(&cfg, text).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&cfg, fs::Permissions::from_mode(0o600)).unwrap();
    }
}

fn forge_cmd(home: &Path, cwd: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
    cmd.current_dir(cwd)
        .env("FORGE_HOME", home)
        .env_remove("FORGE_STORE")
        .env_remove("FORGE_OFFLINE")
        .env_remove("FORGE_STORE_S3_BUCKET")
        .env_remove("FORGE_STORE_S3_REGION")
        .env_remove("FORGE_STORE_S3_ENDPOINT")
        .env_remove("FORGE_STORE_S3_PREFIX")
        .env_remove("FORGE_STORE_S3_PATH_STYLE")
        .env_remove("FORGE_STORE_S3_READ_ONLY")
        .env_remove("FORGE_STORE_S3_ALLOW_HTTP")
        .env_remove("FORGE_STORE_S3_TIMEOUT_SECS")
        .env_remove("FORGE_STORE_S3_ACCESS_KEY_ID")
        .env_remove("FORGE_STORE_S3_SECRET_ACCESS_KEY")
        .env_remove("FORGE_STORE_S3_SESSION_TOKEN")
        .env_remove("AWS_ACCESS_KEY_ID")
        .env_remove("AWS_SECRET_ACCESS_KEY")
        .env_remove("AWS_SESSION_TOKEN")
        .env_remove("AWS_REGION")
        .env_remove("AWS_DEFAULT_REGION")
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env_remove("CARGO_TARGET_DIR")
        .env_remove("CARGO_BUILD_TARGET_DIR");
    cmd
}

#[test]
fn s3_check_and_status_cli_verify_connection_and_never_leak_secrets() {
    let server = MockS3Server::start();
    let tmp = TempDir::new("cli");
    let home = tmp.path().join("forge-home");
    write_trusted_config(
        &home,
        &format!(
            "[store.s3]\nbucket = \"{TEST_BUCKET}\"\nregion = \"us-east-1\"\nendpoint = \"{}\"\nprefix = \"{TEST_PREFIX}\"\n",
            server.endpoint()
        ),
    );

    // 1. `forge store s3 check` executes a real signed HEAD against bucket root and reports OK.
    let out = forge_cmd(&home, tmp.path())
        .args(["store", "s3", "check"])
        .env("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID)
        .env("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET)
        .env("FORGE_STORE_S3_SESSION_TOKEN", TEST_TOKEN)
        .output()
        .unwrap();
    let text = combined(&out);
    assert!(out.status.success(), "{text}");
    assert!(text.contains(TEST_BUCKET), "{text}");
    assert!(text.contains("ok (HTTP 200; read-write ready)"), "{text}");
    assert!(text.contains("with session token"), "{text}");
    // Secret material must NEVER appear anywhere in stdout or stderr.
    assert!(!text.contains(TEST_SECRET), "secret leaked: {text}");
    assert!(!text.contains(TEST_TOKEN), "session token leaked: {text}");
    assert!(!text.contains(TEST_AKID), "access key id leaked: {text}");

    // Verify server received signed HEAD with x-amz-security-token.
    let reqs = server.requests();
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].method, "HEAD");
    assert_eq!(reqs[0].path, format!("/{TEST_BUCKET}"));
    assert_eq!(reqs[0].headers.get("x-amz-security-token").map(String::as_str), Some(TEST_TOKEN));

    // 2. `forge store status` shows active S3 remote without printing keys.
    let out = forge_cmd(&home, tmp.path())
        .args(["store", "status"])
        .env("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID)
        .env("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET)
        .output()
        .unwrap();
    let text = combined(&out);
    assert!(out.status.success(), "{text}");
    assert!(text.contains(&format!("s3://{TEST_BUCKET}/{TEST_PREFIX}")), "{text}");
    assert!(text.contains("read-write"), "{text}");
    assert!(text.contains("credentials: yes"), "{text}");
    assert!(!text.contains(TEST_SECRET), "secret leaked: {text}");
    assert!(!text.contains(TEST_AKID), "access key id leaked: {text}");

    // 3. `forge store s3 check` fails cleanly on HTTP 403 Forbidden.
    server.set_behavior(ServerBehavior::ForceStatus(403));
    let out = forge_cmd(&home, tmp.path())
        .args(["store", "s3", "check"])
        .env("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID)
        .env("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET)
        .output()
        .unwrap();
    let text = combined(&out);
    assert!(!out.status.success(), "{text}");
    assert!(text.contains("HTTP 403"), "{text}");
    assert!(!text.contains(TEST_SECRET), "secret leaked: {text}");
}

#[cfg(unix)]
mod e2e_builds {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn write_file(path: &Path, text: &str) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }

    fn write_counting_rustc(bin_dir: &Path, real_rustc: &Path, compile_log: &Path, leak_log: &Path) -> PathBuf {
        let script = bin_dir.join("rustc");
        let body = format!(
            "#!/bin/sh\n\
             is_target=0\n\
             prev=''\n\
             for arg in \"$@\"; do\n\
             \x20 if [ \"$prev\" = \"--crate-name\" ] && [ \"$arg\" = \"s3_demo\" ]; then\n\
             \x20   is_target=1\n\
             \x20 fi\n\
             \x20 prev=\"$arg\"\n\
             done\n\
             if [ \"$is_target\" = \"1\" ]; then\n\
             \x20 if [ -n \"${{FORGE_STORE_S3_SECRET_ACCESS_KEY:-}}\" ] || [ -n \"${{AWS_SECRET_ACCESS_KEY:-}}\" ] || [ -n \"${{FORGE_STORE_S3_BUCKET:-}}\" ]; then\n\
             \x20   echo 'LEAKED' >> {leak:?}\n\
             \x20 fi\n\
             \x20 printf '%s\\n' \"$$\" >> {log:?}\n\
             fi\n\
             exec {real:?} \"$@\"\n",
            leak = leak_log,
            log = compile_log,
            real = real_rustc,
        );
        write_file(&script, &body);
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
        script
    }

    fn count_lines(path: &Path) -> usize {
        fs::read_to_string(path)
            .map(|s| s.lines().filter(|l| !l.trim().is_empty()).count())
            .unwrap_or(0)
    }

    fn create_demo_crate(root: &Path, body: &str) {
        write_file(
            &root.join("Cargo.toml"),
            "[package]\nname = \"s3_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        );
        write_file(&root.join("src/lib.rs"), body);
    }

    fn find_rlib(dir: &Path) -> Option<PathBuf> {
        let mut stack = vec![dir.to_path_buf()];
        while let Some(d) = stack.pop() {
            for entry in fs::read_dir(&d).ok()?.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().is_some_and(|e| e == "rlib") {
                    return Some(p);
                }
            }
        }
        None
    }

    fn run_build(
        home: &Path,
        store: &Path,
        project: &Path,
        target: &Path,
        real_cargo: &Path,
        fake_rustc: &Path,
        extra_env: &[(&str, &str)],
    ) -> Output {
        let mut cmd = forge_cmd(home, project);
        cmd.args(["build", "--llvm"])
            .env("FORGE_STORE", store)
            .env("FORGE_CARGO", real_cargo)
            .env("FORGE_RUSTC", fake_rustc)
            .env("CARGO_TARGET_DIR", target);
        for &(k, v) in extra_env {
            cmd.env(k, v);
        }
        cmd.output().unwrap()
    }

    #[test]
    fn full_s3_remote_cache_lifecycle_hit_readonly_tamper_offline_and_target_cpu_native() {
        let server = MockS3Server::start();
        let tmp = TempDir::new("builds");
        let real_cargo = PathBuf::from(env!("CARGO"));
        let real_rustc = std::env::var_os("RUSTC")
            .map(PathBuf::from)
            .unwrap_or_else(|| real_cargo.with_file_name("rustc"));

        let compile_log = tmp.path().join("rustc-invocations.log");
        let leak_log = tmp.path().join("env-leaks.log");
        let fake_rustc = write_counting_rustc(&tmp.path().join("bin"), &real_rustc, &compile_log, &leak_log);

        let src_v1 = "pub fn answer(x: u64) -> u64 { x.wrapping_mul(17).wrapping_add(42) }\n";
        let proj_a = tmp.path().join("checkout-a");
        let proj_b = tmp.path().join("checkout-b");
        let proj_c = tmp.path().join("checkout-c");
        let proj_d = tmp.path().join("checkout-d");
        let proj_e = tmp.path().join("checkout-e");
        let proj_native = tmp.path().join("checkout-native");
        for p in [&proj_a, &proj_b, &proj_c, &proj_d, &proj_e, &proj_native] {
            create_demo_crate(p, src_v1);
        }

        let home = tmp.path().join("forge-home");
        write_trusted_config(
            &home,
            &format!(
                "[store.s3]\nbucket = \"{TEST_BUCKET}\"\nregion = \"us-east-1\"\nendpoint = \"{}\"\nprefix = \"{TEST_PREFIX}\"\n",
                server.endpoint()
            ),
        );

        let creds = [
            ("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID),
            ("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET),
        ];

        // -------------------------------------------------------------------
        // Build 1: Empty L1 store A + writable S3 -> compiles locally & uploads
        // -------------------------------------------------------------------
        let store_a = tmp.path().join("store-a");
        let target_a = tmp.path().join("target-a");
        let out1 = run_build(&home, &store_a, &proj_a, &target_a, &real_cargo, &fake_rustc, &creds);
        assert!(out1.status.success(), "Build 1 failed:\n{}", combined(&out1));
        assert_eq!(count_lines(&compile_log), 1, "Build 1 must invoke rustc once");
        assert!(!leak_log.exists(), "rustc child must never inherit S3/AWS secret env vars");

        // Verify PUT ordering: every blob PUT occurred strictly BEFORE the unit manifest PUT!
        let reqs1 = server.requests();
        let put_paths: Vec<&str> = reqs1
            .iter()
            .filter(|r| r.method == "PUT")
            .map(|r| r.path.as_str())
            .collect();
        let first_unit_put = put_paths
            .iter()
            .position(|p| p.contains("/v2/units/") && p.ends_with(".json.lz4"))
            .unwrap_or_else(|| panic!("expected a unit manifest PUT, got: {put_paths:?}"));
        let last_blob_put = put_paths
            .iter()
            .rposition(|p| p.contains("/v2/blobs/") && p.ends_with(".lz4"))
            .unwrap_or_else(|| panic!("expected at least one blob PUT, got: {put_paths:?}"));
        assert!(
            last_blob_put < first_unit_put,
            "all blob PUTs must complete before unit manifest PUT: {put_paths:?}"
        );
        // Verify stored keys live under prefix/v2/...
        let keys = server.object_keys();
        assert!(keys.iter().any(|k| k.starts_with(&format!("{TEST_PREFIX}/v2/units/"))), "{keys:?}");
        assert!(keys.iter().any(|k| k.starts_with(&format!("{TEST_PREFIX}/v2/blobs/"))), "{keys:?}");

        // -------------------------------------------------------------------
        // Build 2: Fresh empty L1 store B + same S3 -> L2 S3 HIT (zero rustc!)
        // -------------------------------------------------------------------
        server.clear_requests();
        let store_b = tmp.path().join("store-b");
        let target_b = tmp.path().join("target-b");
        let out2 = run_build(&home, &store_b, &proj_b, &target_b, &real_cargo, &fake_rustc, &creds);
        let text2 = combined(&out2);
        assert!(out2.status.success(), "Build 2 failed:\n{text2}");
        assert_eq!(
            count_lines(&compile_log),
            1,
            "Build 2 must be an L2 S3 hit with ZERO rustc recompilation!\n{text2}\nreqs: {:?}",
            server.requests()
        );
        assert!(text2.contains("remote S3: 1 hit"), "expected remote S3 hit summary:\n{text2}");
        // Verify L1 store B was populated atomically with unit manifest + blobs,
        // and the restored `.rlib` artifact matches Build 1 byte-for-byte.
        assert!(store_b.join("v2/units").exists(), "L1 store B units dir should be populated");
        assert!(store_b.join("v2/blobs").exists(), "L1 store B blobs dir should be populated");
        let rlib_a = find_rlib(&target_a).expect("Build 1 .rlib");
        let rlib_b = find_rlib(&target_b).expect("Build 2 .rlib");
        assert_eq!(
            fs::read(&rlib_a).unwrap(),
            fs::read(&rlib_b).unwrap(),
            "L2 S3 hit must restore outputs byte-for-byte identically"
        );

        // Verify `forge store status` on store B reflects the remote S3 hit stats.
        let status_out = forge_cmd(&home, &proj_b)
            .args(["store", "status"])
            .env("FORGE_STORE", &store_b)
            .env("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID)
            .env("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET)
            .output()
            .unwrap();
        let status_text = combined(&status_out);
        assert!(status_out.status.success(), "{status_text}");
        assert!(status_text.contains("remote stats     1 hits"), "{status_text}");
        assert!(!status_text.contains(TEST_SECRET), "{status_text}");

        // -------------------------------------------------------------------
        // Build 3: read_only = true -> fetches cleanly on hit, zero PUTs on miss
        // -------------------------------------------------------------------
        server.clear_requests();
        let store_c = tmp.path().join("store-c");
        let target_c = tmp.path().join("target-c");
        let ro_env = [
            ("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID),
            ("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET),
            ("FORGE_STORE_S3_READ_ONLY", "true"),
        ];
        // 3a. Hit in read-only mode (zero rustc, zero PUT).
        let out3a = run_build(&home, &store_c, &proj_c, &target_c, &real_cargo, &fake_rustc, &ro_env);
        assert!(out3a.status.success(), "Build 3a failed:\n{}", combined(&out3a));
        assert_eq!(count_lines(&compile_log), 1, "Build 3a should hit S3 in read-only mode");
        assert!(
            server.requests().iter().all(|r| r.method != "PUT"),
            "read-only hit must issue zero PUTs"
        );

        // 3b. Edit source -> miss in read-only mode -> compiles locally, ZERO PUTs!
        server.clear_requests();
        write_file(
            &proj_c.join("src/lib.rs"),
            "pub fn answer(x: u64) -> u64 { x.wrapping_mul(99).wrapping_add(1) }\n",
        );
        let out3b = run_build(&home, &store_c, &proj_c, &target_c, &real_cargo, &fake_rustc, &ro_env);
        assert!(out3b.status.success(), "Build 3b failed:\n{}", combined(&out3b));
        assert_eq!(count_lines(&compile_log), 2, "Build 3b must compile locally on miss");
        assert!(
            server.requests().iter().all(|r| r.method != "PUT"),
            "read-only miss must issue ZERO PUTs, got: {:?}",
            server.requests()
        );

        // -------------------------------------------------------------------
        // Build 4: Tampered blob bytes -> BLAKE3 rejects & falls back to rustc
        // -------------------------------------------------------------------
        server.clear_requests();
        server.set_behavior(ServerBehavior::TamperBlobs);
        let store_d = tmp.path().join("store-d");
        let target_d = tmp.path().join("target-d");
        let out4 = run_build(&home, &store_d, &proj_d, &target_d, &real_cargo, &fake_rustc, &ro_env);
        let text4 = combined(&out4);
        assert!(out4.status.success(), "Build 4 must succeed via local fallback:\n{text4}");
        assert_eq!(
            count_lines(&compile_log),
            3,
            "Build 4 must reject tampered S3 blob and compile locally!\n{text4}"
        );
        assert!(
            text4.contains("BLAKE3 verification"),
            "expected BLAKE3 verification failure warning:\n{text4}"
        );

        // -------------------------------------------------------------------
        // Build 5: Mock S3 returns 503 AND completely offline port -> fail-open!
        // -------------------------------------------------------------------
        server.clear_requests();
        server.set_behavior(ServerBehavior::ForceStatus(503));
        let store_e = tmp.path().join("store-e");
        let target_e = tmp.path().join("target-e");
        let out5 = run_build(&home, &store_e, &proj_e, &target_e, &real_cargo, &fake_rustc, &creds);
        let text5 = combined(&out5);
        assert!(out5.status.success(), "Build 5a must fail-open cleanly on 503:\n{text5}");
        assert_eq!(count_lines(&compile_log), 4, "Build 5a must compile locally when S3 returns 503");
        assert!(text5.contains("HTTP 503"), "expected concise 503 warning:\n{text5}");

        // Closed localhost port (connection refused): must also fail-open cleanly.
        let closed_port = {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().port()
        };
        let store_offline = tmp.path().join("store-offline");
        let target_offline = tmp.path().join("target-offline");
        let offline_ep = format!("http://127.0.0.1:{closed_port}");
        let offline_env = [
            ("FORGE_STORE_S3_ENDPOINT", offline_ep.as_str()),
            ("FORGE_STORE_S3_TIMEOUT_SECS", "5"),
            ("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID),
            ("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET),
        ];
        let out5b = run_build(&home, &store_offline, &proj_e, &target_offline, &real_cargo, &fake_rustc, &offline_env);
        let text5b = combined(&out5b);
        assert!(out5b.status.success(), "Build 5b must fail-open cleanly when offline:\n{text5b}");
        assert_eq!(count_lines(&compile_log), 5, "Build 5b must compile locally when S3 is offline");

        // -------------------------------------------------------------------
        // Build 6: `-C target-cpu=native` skips S3 fetch AND upload completely!
        // -------------------------------------------------------------------
        server.set_behavior(ServerBehavior::Normal);
        server.clear_requests();
        let store_native = tmp.path().join("store-native");
        let target_native = tmp.path().join("target-native");
        let native_env = [
            ("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID),
            ("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET),
            ("RUSTFLAGS", "-C target-cpu=native"),
        ];
        let out6 = run_build(&home, &store_native, &proj_native, &target_native, &real_cargo, &fake_rustc, &native_env);
        assert!(out6.status.success(), "Build 6 failed:\n{}", combined(&out6));
        assert_eq!(count_lines(&compile_log), 6, "Build 6 must compile locally");
        assert!(
            server.requests().is_empty(),
            "-C target-cpu=native must make ZERO S3 requests, got: {:?}",
            server.requests()
        );
        assert!(!leak_log.exists(), "rustc child must never inherit S3/AWS secret env vars");
    }
}
