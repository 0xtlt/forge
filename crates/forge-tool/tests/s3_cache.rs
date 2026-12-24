//! End-to-end integration tests for the S3-compatible remote build cache (L2 store).

mod common;

use common::{FORGE, Sandbox, combined, stdout};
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
struct Req {
    method: String,
    path: String,
    headers: HashMap<String, String>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(unix), allow(dead_code))]
enum Behavior {
    Normal,
    TamperBlobs,
    ForceStatus(u16),
    ForbiddenOnMissingKey,
}

struct MockState {
    objects: HashMap<String, Vec<u8>>,
    requests: Vec<Req>,
    behavior: Behavior,
}

struct MockS3 {
    addr: String,
    state: Arc<Mutex<MockState>>,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl MockS3 {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        listener.set_nonblocking(true).unwrap();
        let state = Arc::new(Mutex::new(MockState { objects: HashMap::new(), requests: Vec::new(), behavior: Behavior::Normal }));
        let stop = Arc::new(AtomicBool::new(false));
        let (st, sd) = (Arc::clone(&state), Arc::clone(&stop));
        let handle = thread::spawn(move || {
            while !sd.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((s, _)) => { let _ = handle_conn(s, &st); }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(5)),
                    Err(_) => break,
                }
            }
        });
        Self { addr, state, stop, handle: Some(handle) }
    }
    fn endpoint(&self) -> String { format!("http://{}", self.addr) }
    fn set_behavior(&self, b: Behavior) { self.state.lock().unwrap().behavior = b; }
    #[cfg_attr(not(unix), allow(dead_code))]
    fn clear_requests(&self) { self.state.lock().unwrap().requests.clear(); }
    fn requests(&self) -> Vec<Req> { self.state.lock().unwrap().requests.clone() }
    #[cfg_attr(not(unix), allow(dead_code))]
    fn keys(&self) -> Vec<String> { let mut k: Vec<_> = self.state.lock().unwrap().objects.keys().cloned().collect(); k.sort(); k }
    #[cfg_attr(not(unix), allow(dead_code))]
    fn delete_blobs(&self) { self.state.lock().unwrap().objects.retain(|k, _| !k.contains("/v2/blobs/")); }
    #[cfg_attr(not(unix), allow(dead_code))]
    fn clear_objects(&self) { self.state.lock().unwrap().objects.clear(); }
    fn seed(&self, key: &str, data: &[u8]) { self.state.lock().unwrap().objects.insert(key.into(), data.to_vec()); }
}

impl Drop for MockS3 {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(&self.addr);
        if let Some(h) = self.handle.take() { let _ = h.join(); }
    }
}

fn handle_conn(mut stream: TcpStream, state: &Arc<Mutex<MockState>>) -> std::io::Result<()> {
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;
    let mut raw = Vec::new();
    let mut buf = [0u8; 4096];
    let head_end = loop {
        let n = stream.read(&mut buf)?;
        if n == 0 { return Ok(()); }
        raw.extend_from_slice(&buf[..n]);
        if let Some(p) = raw.windows(4).position(|w| w == b"\r\n\r\n") { break p + 4; }
        if raw.len() > 1 << 20 { return Ok(()); }
    };
    let head = String::from_utf8_lossy(&raw[..head_end]).into_owned();
    let mut lines = head.split("\r\n");
    let mut req = lines.next().unwrap_or_default().split_whitespace();
    let (method, path) = (req.next().unwrap_or("").to_string(), req.next().unwrap_or("").to_string());
    let headers: HashMap<String, String> = lines
        .take_while(|l| !l.is_empty())
        .filter_map(|l| l.split_once(':').map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string())))
        .collect();
    let clen: usize = headers.get("content-length").and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut body = raw[head_end..].to_vec();
    if body.len() < clen {
        let start = body.len();
        body.resize(clen, 0);
        stream.read_exact(&mut body[start..])?;
    } else {
        body.truncate(clen);
    }

    let (status, resp_body, head_len, extra) = {
        let mut st = state.lock().unwrap();
        st.requests.push(Req { method: method.clone(), path: path.clone(), headers: headers.clone() });
        let (req_path, query) = path.split_once('?').unwrap_or((path.as_str(), ""));
        let auth_ok = headers.get("authorization").is_some_and(|a| {
            a.starts_with(&format!("AWS4-HMAC-SHA256 Credential={TEST_AKID}/")) && a.contains("SignedHeaders=") && a.contains("Signature=")
        }) && headers.contains_key("x-amz-date")
            && headers.get("x-amz-content-sha256").is_some_and(|h| {
                h.len() == 64 && (method == "PUT" || h == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
            });
        match st.behavior {
            Behavior::ForceStatus(c) => (c, Vec::new(), None, ""),
            _ if !auth_ok => (403, b"<Error><Code>AccessDenied</Code></Error>".to_vec(), None, ""),
            _ => {
                let root = format!("/{TEST_BUCKET}");
                if req_path == root || req_path == format!("{root}/") {
                    if method == "HEAD" {
                        (200, Vec::new(), None, "")
                    } else if method == "GET" && query.contains("list-type=2") {
                        let xml = format!("<?xml version=\"1.0\"?><ListBucketResult xmlns=\"http://s3.amazonaws.com/doc/2006-03-01/\"><Name>{TEST_BUCKET}</Name><KeyCount>0</KeyCount><MaxKeys>1000</MaxKeys><IsTruncated>false</IsTruncated></ListBucketResult>");
                        (200, xml.into_bytes(), None, "Content-Type: application/xml\r\n")
                    } else {
                        (405, Vec::new(), None, "")
                    }
                } else if let Some(key) = req_path.strip_prefix(&format!("{root}/")) {
                    match method.as_str() {
                        "PUT" => { st.objects.insert(key.into(), body); (200, Vec::new(), None, "ETag: \"m\"\r\n") }
                        "HEAD" => match st.objects.get(key) {
                            Some(d) => (200, Vec::new(), Some(d.len()), "ETag: \"m\"\r\n"),
                            None if st.behavior == Behavior::ForbiddenOnMissingKey => (403, Vec::new(), None, ""),
                            None => (404, Vec::new(), None, ""),
                        },
                        "GET" => match st.objects.get(key) {
                            Some(d) if st.behavior == Behavior::TamperBlobs && key.contains("/v2/blobs/") => {
                                let mut plain = zstd::stream::decode_all(d.as_slice()).unwrap();
                                if let Some(b) = plain.first_mut() { *b ^= 0xff; } else { plain.push(0x42); }
                                (200, zstd::bulk::compress(&plain, 3).unwrap(), None, "ETag: \"m\"\r\n")
                            }
                            Some(d) => (200, d.clone(), None, "ETag: \"m\"\r\n"),
                            None => (404, b"<Error><Code>NoSuchKey</Code></Error>".to_vec(), None, ""),
                        },
                        _ => (405, Vec::new(), None, ""),
                    }
                } else {
                    (404, b"<Error><Code>NoSuchBucket</Code></Error>".to_vec(), None, "")
                }
            }
        }
    };
    let wire_len = head_len.unwrap_or(resp_body.len());
    stream.write_all(format!("HTTP/1.1 {status} X\r\n{extra}Content-Length: {wire_len}\r\nConnection: close\r\n\r\n").as_bytes())?;
    if method != "HEAD" && !resp_body.is_empty() { stream.write_all(&resp_body)?; }
    stream.flush()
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

fn s3_forge_cmd(home: &Path, cwd: &Path) -> Command {
    let mut cmd = Command::new(FORGE);
    common::clean_env(&mut cmd);
    for (k, _) in std::env::vars_os() {
        if k.to_string_lossy().starts_with("AWS_") { cmd.env_remove(&k); }
    }
    cmd.current_dir(cwd)
        .env("FORGE_HOME", home)
        .env("CARGO_HOME", home.join("cargo-home"))
        .env("AWS_SHARED_CREDENTIALS_FILE", home.join("no-aws-credentials"));
    cmd
}

#[test]
fn s3_check_status_secret_redaction_probe_errors_and_invalid_config_preservation() {
    let server = MockS3::start();
    let sb = Sandbox::new_canon("s3-cli");
    let home = sb.join("forge-home");
    write_trusted_config(&home, &format!("[store.s3]\nbucket = \"{TEST_BUCKET}\"\nregion = \"us-east-1\"\nendpoint = \"{}\"\nprefix = \"{TEST_PREFIX}\"\n", server.endpoint()));

    // 1. `s3 check` succeeds with session token and redacts all secrets.
    let out = s3_forge_cmd(&home, sb.path())
        .args(["store", "s3", "check"])
        .env("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID)
        .env("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET)
        .env("FORGE_STORE_S3_SESSION_TOKEN", TEST_TOKEN)
        .output().unwrap();
    let text = combined(&out);
    assert!(out.status.success() && text.contains("ok (HTTP 200; read-write ready)") && text.contains("missing-key      ok (HTTP 404; s3:ListBucket confirmed)") && text.contains("with session token"), "{text}");
    assert!(!text.contains(TEST_SECRET) && !text.contains(TEST_TOKEN) && !text.contains(TEST_AKID), "secret leaked:\n{text}");
    let reqs = server.requests();
    assert_eq!(reqs.len(), 2);
    assert_eq!(reqs[0].headers.get("x-amz-security-token").map(String::as_str), Some(TEST_TOKEN));
    assert_eq!(reqs[1].path, format!("/{TEST_BUCKET}/{TEST_PREFIX}/v2/.forge-s3-check-missing"));

    // 2. `store status` shows active S3 remote without leaking credentials.
    let st = combined(&s3_forge_cmd(&home, sb.path()).args(["store", "status"]).env("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID).env("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET).output().unwrap());
    assert!(st.contains(&format!("s3://{TEST_BUCKET}/{TEST_PREFIX}")) && st.contains("credentials: yes") && !st.contains(TEST_SECRET) && !st.contains(TEST_AKID), "{st}");

    // 3. Missing-key 403 (no ListBucket), bucket 403, and present missing-key probe (200) all fail cleanly.
    for (setup, needle) in [
        (Behavior::ForbiddenOnMissingKey, "s3:ListBucket"),
        (Behavior::ForceStatus(403), "HTTP 403"),
    ] {
        server.set_behavior(setup);
        let out = s3_forge_cmd(&home, sb.path()).args(["store", "s3", "check"]).env("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID).env("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET).output().unwrap();
        let text = combined(&out);
        assert!(!out.status.success() && text.contains(needle) && !text.contains(TEST_SECRET), "{text}");
    }
    server.set_behavior(Behavior::Normal);
    server.seed(&format!("{TEST_PREFIX}/v2/.forge-s3-check-missing"), b"present");
    let out = s3_forge_cmd(&home, sb.path()).args(["store", "s3", "check"]).env("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID).env("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET).output().unwrap();
    let text = combined(&out);
    assert!(!out.status.success() && text.contains("HTTP 200") && !text.contains("s3:ListBucket confirmed"), "{text}");

    // 4. Invalid `[store.s3]` does not break `store path`/`status`, and `config set/unset` refuse to clobber config.toml.
    let custom_store = sb.join("custom-local-store");
    let bad_toml = format!("[store]\npath = {:?}\nmax_size = \"4G\"\n\n[store.s3]\nbucket = \"my-cache\"\nendpoint = \"https://minio.example.com\"\ntimeout_secs = 900\n", custom_store.to_string_lossy().as_ref());
    write_trusted_config(&home, &bad_toml);
    assert_eq!(stdout(&s3_forge_cmd(&home, sb.path()).args(["store", "path"]).output().unwrap()).trim(), custom_store.to_string_lossy());
    assert!(combined(&s3_forge_cmd(&home, sb.path()).args(["store", "status"]).output().unwrap()).contains("invalid config"));
    for args in [&["store", "config", "set", "--max-size", "8G"][..], &["store", "config", "unset"]] {
        let out = s3_forge_cmd(&home, sb.path()).args(args).output().unwrap();
        assert!(!out.status.success() && combined(&out).contains("invalid [store.s3]"));
    }
    assert_eq!(fs::read_to_string(home.join("config.toml")).unwrap(), bad_toml);
}

#[cfg(unix)]
mod e2e_builds {
    use super::*;

    fn count_lines(p: &Path) -> usize {
        fs::read_to_string(p).map(|s| s.lines().filter(|l| !l.trim().is_empty()).count()).unwrap_or(0)
    }

    fn find_rlib(dir: &Path) -> Option<PathBuf> {
        let mut stack = vec![dir.to_path_buf()];
        while let Some(d) = stack.pop() {
            for e in fs::read_dir(&d).ok()?.flatten() {
                let p = e.path();
                if p.is_dir() { stack.push(p); } else if p.extension().is_some_and(|x| x == "rlib") { return Some(p); }
            }
        }
        None
    }

    fn counting_rustc(sb: &Sandbox, name: &str, targets: &[(&str, &Path)], leak: &Path) -> PathBuf {
        let mut cases = String::new();
        for (crate_name, log) in targets {
            cases.push_str(&format!(
                "if [ \"$crate\" = \"{crate_name}\" ]; then\n  if [ -n \"${{FORGE_STORE_S3_SECRET_ACCESS_KEY:-}}\" ] || [ -n \"${{FORGE_STORE_S3_BUCKET:-}}\" ]; then echo LEAK >> {leak:?}; fi\n  printf '%s\\n' \"$$\" >> {log:?}\nfi\n"
            ));
        }
        let p = sb.join(format!("bin-{name}/rustc"));
        common::fake_script(&p, &format!("crate=''; prev=''\nfor a in \"$@\"; do [ \"$prev\" = --crate-name ] && crate=\"$a\"; prev=\"$a\"; done\n{cases}exec {:?} \"$@\"", common::toolchain_rustc()));
        p
    }

    fn run_build(home: &Path, store: &Path, proj: &Path, target: &Path, rustc: &Path, args: &[&str], env: &[(&str, &str)]) -> Output {
        let mut cmd = s3_forge_cmd(home, proj);
        cmd.args(args)
            .env("FORGE_STORE", store)
            .env("FORGE_CARGO", common::toolchain_cargo())
            .env("FORGE_RUSTC", rustc)
            .env("CARGO_TARGET_DIR", target)
            .envs(env.iter().copied());
        cmd.output().unwrap()
    }

    #[test]
    fn s3_full_lifecycle_hit_readonly_tamper_failopen_native_expiry_offline_and_explain() {
        let server = MockS3::start();
        let sb = Sandbox::new_canon("s3-builds");
        let (log, leak) = (sb.join("runs.log"), sb.join("leaks.log"));
        let rustc = counting_rustc(&sb, "rustc", &[("s3_demo", &log)], &leak);
        let src = "pub fn answer(x: u64) -> u64 { x.wrapping_mul(17).wrapping_add(42) }\n";
        let pa = sb.write_crate("a", "s3_demo", "src/lib.rs", src, "");
        let pb = sb.write_crate("b", "s3_demo", "src/lib.rs", src, "");
        let pc = sb.write_crate("c", "s3_demo", "src/lib.rs", src, "");

        let home = sb.join("home");
        write_trusted_config(&home, &format!("[store.s3]\nbucket = \"{TEST_BUCKET}\"\nregion = \"us-east-1\"\nendpoint = \"{}\"\nprefix = \"{TEST_PREFIX}\"\n", server.endpoint()));
        let creds = [("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID), ("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET)];

        // 1. Cold build compiles once, uploads blobs strictly before manifest, leaks no secrets.
        let (sa, ta) = (sb.join("sa"), sb.join("ta"));
        let out1 = run_build(&home, &sa, &pa, &ta, &rustc, &["build", "--llvm"], &creds);
        assert!(out1.status.success() && count_lines(&log) == 1 && !leak.exists(), "{}", combined(&out1));
        let puts: Vec<_> = server.requests().into_iter().filter(|r| r.method == "PUT").map(|r| r.path).collect();
        let first_u = puts.iter().position(|p| p.contains("/v2/units/") && p.ends_with(".json.zst")).unwrap();
        let last_b = puts.iter().rposition(|p| p.contains("/v2/blobs/") && p.ends_with(".zst")).unwrap();
        assert!(last_b < first_u, "{puts:?}");

        // 2. Fresh store hits L2 S3 (0 rustc), restores identical rlib, records keys ONLY with `--explain-misses`.
        let key_records = |s: &Path| -> usize { fs::read_dir(s.join("v2/keys")).into_iter().flatten().flatten().map(|p| fs::read_dir(p.path()).map_or(0, |r| r.count())).sum() };
        server.clear_requests();
        let (s_b, tb) = (sb.join("sb"), sb.join("tb"));
        let out2 = run_build(&home, &s_b, &pb, &tb, &rustc, &["build", "--llvm"], &creds);
        assert!(out2.status.success() && count_lines(&log) == 1 && combined(&out2).contains("remote S3: 1 hit"), "{}", combined(&out2));
        assert_eq!(fs::read(find_rlib(&ta).unwrap()).unwrap(), fs::read(find_rlib(&tb).unwrap()).unwrap());
        assert_eq!((key_records(&sa), key_records(&s_b)), (0, 0));
        let sc = sb.join("sc-explain");
        assert!(run_build(&home, &sc, &pb, &sb.join("tc-explain"), &rustc, &["build", "--llvm"], &[creds[0], creds[1], ("FORGE_EXPLAIN_MISSES", "1")]).status.success());
        assert_eq!((count_lines(&log), key_records(&sc)), (1, 1));

        // 3. Read-only mode: hit works with 0 PUTs; edited miss compiles locally with 0 PUTs.
        let ro = [creds[0], creds[1], ("FORGE_STORE_S3_READ_ONLY", "true")];
        server.clear_requests();
        assert!(run_build(&home, &sb.join("sro"), &pc, &sb.join("tro"), &rustc, &["build", "--llvm"], &ro).status.success());
        assert!(count_lines(&log) == 1 && server.requests().iter().all(|r| r.method != "PUT"));
        fs::write(pc.join("src/lib.rs"), "pub fn answer(x: u64) -> u64 { x.wrapping_mul(99) }\n").unwrap();
        server.clear_requests();
        assert!(run_build(&home, &sb.join("sro"), &pc, &sb.join("tro"), &rustc, &["build", "--llvm"], &ro).status.success());
        assert!(count_lines(&log) == 2 && server.requests().iter().all(|r| r.method != "PUT"));

        // 4. Tampered blob fails BLAKE3 and falls back to local compile.
        server.set_behavior(Behavior::TamperBlobs);
        let out4 = run_build(&home, &sb.join("sd"), &pb, &sb.join("td"), &rustc, &["build", "--llvm"], &ro);
        assert!(out4.status.success() && count_lines(&log) == 3 && combined(&out4).contains("BLAKE3 verification"), "{}", combined(&out4));

        // 5. 503 and refused port both fail-open cleanly.
        server.set_behavior(Behavior::ForceStatus(503));
        let out5 = run_build(&home, &sb.join("se"), &pb, &sb.join("te"), &rustc, &["build", "--llvm"], &creds);
        assert!(out5.status.success() && count_lines(&log) == 4 && combined(&out5).contains("HTTP 503"));
        let closed_port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let closed_ep = format!("http://127.0.0.1:{closed_port}");
        assert!(run_build(&home, &sb.join("soff"), &pb, &sb.join("toff"), &rustc, &["build", "--llvm"], &[creds[0], creds[1], ("FORGE_STORE_S3_ENDPOINT", &closed_ep), ("FORGE_STORE_S3_TIMEOUT_SECS", "5")]).status.success());
        assert_eq!(count_lines(&log), 5);

        // 6. `-C target-cpu=native`, `--offline`, and `CARGO_NET_OFFLINE=true` make ZERO S3 requests.
        server.set_behavior(Behavior::Normal);
        for (tag, args, extra) in [
            ("native", &["build", "--llvm"][..], vec![creds[0], creds[1], ("RUSTFLAGS", "-C target-cpu=native")]),
            ("flag-off", &["build", "--llvm", "--offline"][..], vec![creds[0], creds[1]]),
            ("env-off", &["build", "--llvm"][..], vec![creds[0], creds[1], ("CARGO_NET_OFFLINE", "true")]),
        ] {
            server.clear_requests();
            assert!(run_build(&home, &sb.join(format!("s-{tag}")), &pa, &sb.join(format!("t-{tag}")), &rustc, args, &extra).status.success());
            assert!(server.requests().is_empty(), "{tag}: {:?}", server.requests());
        }

        // 7. S3 blob lifecycle expiration: repairs missing blobs on miss and subsequent fresh store hits.
        server.delete_blobs();
        let before = count_lines(&log);
        assert!(run_build(&home, &sb.join("slc1"), &pb, &sb.join("tlc1"), &rustc, &["build", "--llvm"], &creds).status.success());
        assert_eq!(count_lines(&log), before + 1);
        assert!(run_build(&home, &sb.join("slc2"), &pb, &sb.join("tlc2"), &rustc, &["build", "--llvm"], &creds).status.success());
        assert_eq!(count_lines(&log), before + 1);
        server.clear_objects();
        let _ = fs::remove_dir_all(sa.join("v2/units"));
        assert!(run_build(&home, &sa, &pa, &sb.join("tlc3"), &rustc, &["build", "--llvm"], &creds).status.success());
        assert!(!sa.join("v2/s3-uploaded").exists() && !server.keys().is_empty());
    }

    #[test]
    fn aws_env_preserved_for_option_env_and_s3_skips_binary_links() {
        // 1. User `AWS_ACCESS_KEY_ID` reaches `option_env!` and participates in local cache key.
        let sb = Sandbox::new_canon("s3-aws-and-bin");
        let (log, leak) = (sb.join("aws.log"), sb.join("leak.log"));
        let rustc = counting_rustc(&sb, "rustc-aws", &[("aws_env_demo", &log)], &leak);
        for d in ["p1", "p2"] {
            sb.write_crate(d, "aws_env_demo", "src/lib.rs", "pub fn key() -> &'static str { option_env!(\"AWS_ACCESS_KEY_ID\").unwrap_or(\"<unset>\") }\n", "");
            sb.write(format!("{d}/src/main.rs"), "fn main() { println!(\"{}\", aws_env_demo::key()); }\n");
        }
        let (home, store) = (sb.home(), sb.join("store"));
        let (t1, t2, t3) = (sb.join("t1"), sb.join("t2"), sb.join("t3"));
        let o1 = run_build(&home, &store, &sb.join("p1"), &t1, &rustc, &["build", "--llvm"], &[("AWS_ACCESS_KEY_ID", "AKIA_ONE")]);
        assert!(o1.status.success(), "{}", combined(&o1));
        assert_eq!(stdout(&Command::new(t1.join("debug/aws_env_demo")).output().unwrap()).trim(), "AKIA_ONE");
        let c1 = count_lines(&log);
        let o2 = run_build(&home, &store, &sb.join("p2"), &t2, &rustc, &["build", "--llvm"], &[("AWS_ACCESS_KEY_ID", "AKIA_ONE")]);
        assert!(o2.status.success(), "{}", combined(&o2));
        assert_eq!(count_lines(&log), c1);
        let o3 = run_build(&home, &store, &sb.join("p2"), &t3, &rustc, &["build", "--llvm"], &[("AWS_ACCESS_KEY_ID", "AKIA_TWO")]);
        assert!(o3.status.success(), "{}", combined(&o3));
        assert!(count_lines(&log) > c1 && stdout(&Command::new(t3.join("debug/aws_env_demo")).output().unwrap()).trim() == "AKIA_TWO");

        // 2. S3 caches library `.rlib` units but never uploads final binary links.
        let server = MockS3::start();
        let s3_home = sb.join("s3-home");
        write_trusted_config(&s3_home, &format!("[store.s3]\nbucket = \"{TEST_BUCKET}\"\nregion = \"us-east-1\"\nendpoint = \"{}\"\nprefix = \"{TEST_PREFIX}\"\n", server.endpoint()));
        let (lib_log, bin_log) = (sb.join("lib.log"), sb.join("bin.log"));
        let r2 = counting_rustc(&sb, "rustc-mixed", &[("s3_lib_part", &lib_log), ("s3_bin_part", &bin_log)], &leak);
        for d in ["ma", "mb"] {
            sb.write_files(d, &[
                ("Cargo.toml", "[package]\nname=\"s3_mixed\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[lib]\nname=\"s3_lib_part\"\npath=\"src/lib.rs\"\n[[bin]]\nname=\"s3_bin_part\"\npath=\"src/main.rs\"\n"),
                ("src/lib.rs", "pub fn greet() -> &'static str { \"hello-rlib\" }\n"),
                ("src/main.rs", "fn main() { println!(\"{}\", s3_lib_part::greet()); }\n"),
            ]);
        }
        let creds = [("FORGE_STORE_S3_ACCESS_KEY_ID", TEST_AKID), ("FORGE_STORE_S3_SECRET_ACCESS_KEY", TEST_SECRET)];
        assert!(run_build(&s3_home, &sb.join("sma"), &sb.join("ma"), &sb.join("tma"), &r2, &["build", "--llvm"], &creds).status.success());
        assert_eq!(server.keys().into_iter().filter(|k| k.contains("/v2/units/")).count(), 1);
        server.clear_requests();
        let tmb = sb.join("tmb");
        assert!(run_build(&s3_home, &sb.join("smb"), &sb.join("mb"), &tmb, &r2, &["build", "--llvm"], &creds).status.success());
        assert_eq!((count_lines(&lib_log), count_lines(&bin_log)), (1, 2));
        assert!(server.requests().iter().all(|r| r.method != "PUT"));
        assert_eq!(stdout(&Command::new(tmb.join("debug/s3_bin_part")).output().unwrap()).trim(), "hello-rlib");
    }
}
