//! Real opt-in integration, separate from synthetic ELF/LLD parser fixtures.
//! Requires an existing matched Rust 1.100.1 distribution, plugin, executable
//! and independently approved pins JSON (the `pins` object, including the
//! host's CRT, std, shared libraries and symbols.o when present). No discovery
//! run, package downloads, scripts, installed Forge home or shared store.
use super::*;

#[test]
#[ignore = "requires explicit offline native toolchain and reference pins"]
fn native_stripped_direct_build_and_original_verification() {
    let path = |key: &str| PathBuf::from(std::env::var_os(key).expect(key)).canonicalize().unwrap();
    let forge = path("FORGE_RECEIPT_TEST_BIN");
    let tools = path("FORGE_RECEIPT_TEST_SYSROOT");
    let plugin = path("FORGE_RECEIPT_TEST_PLUGIN");
    let pins: Value = serde_json::from_slice(&fs::read(path("FORGE_RECEIPT_TEST_PINS")).unwrap()).unwrap();
    assert_eq!(pins["forge"],sha(&forge).unwrap());
    assert_eq!(pins["plugin"],sha(&plugin).unwrap());
    assert_eq!(pins["rustc"],sha(&tools.join("bin/rustc")).unwrap());
    let tmp = PrivateDir::new("native-receipt").unwrap();
    let root = tmp.path().canonicalize().unwrap();
    let migrations = root.join("src/migrations");
    fs::create_dir_all(&migrations).unwrap();
    fs::write(root.join("Cargo.toml"), r#"[package]
name = "receipt-probe"
version = "0.0.0"
edition = "2024"
[workspace]
[profile.stripped]
inherits = "release"
strip = true
lto = false
incremental = false
panic = "abort"
"#).unwrap();
    fs::write(root.join("src/lib.rs"), format!("#[unsafe(no_mangle)]\npub static receipt_probe_MIGRATION_0: [u8; {}] = *include_bytes!(\"migrations/001.sql\");\n",SQL.len())).unwrap();
    fs::write(root.join("src/main.rs"), "fn main() { std::hint::black_box(&receipt_probe::receipt_probe_MIGRATION_0); }\n").unwrap();
    fs::write(migrations.join("001.sql"), SQL).unwrap();
    let request = root.join("request");
    let exe = root.join("target").join(TARGET).join("stripped/receipt-probe");
    let value = json!({"build_id":sha256::hex_of(root.as_os_str().as_encoded_bytes()),"executable":exe,"linker":"rust-lld-gnu","pins":pins,
        "inventories":[{"crate":"receipt_probe","directory":migrations,"mode":"direct-static","files":{"001.sql":sha256::hex_of(SQL)}}]});
    fs::write(&request,value.to_string()).unwrap();
    let request_pin = sha(&request).unwrap();
    let invoke = || {
        let mut cmd = Command::new(&forge);
        cmd.current_dir(&root).env_clear().env("PATH","/usr/bin:/bin").env("HOME",&root).env("TMPDIR",&root)
            .env("FORGE_HOME",root.join("forge")).env("FORGE_STORE",root.join("store")).env("FORGE_NATIVE_CACHE","0")
            .env("FORGE_BACKEND",&plugin).env("FORGE_CARGO",tools.join("bin/cargo")).env("FORGE_RUSTC",tools.join("bin/rustc"))
            .env("CARGO_HOME",root.join("cargo")).env("CARGO_NET_OFFLINE","true").env("CARGO_TARGET_DIR",root.join("target"))
            .env("FORGE_LTO","0").env("FORGE_LAZY_LIBS","0");
        cmd
    };
    let build = ["build","--offline","--no-store","--no-llvm-fallback","--target",TARGET,"--profile","stripped","--bin","receipt-probe"];
    let result = invoke().env("FORGE_RECEIPT_REQUEST",&request).args(build).status().unwrap();
    assert!(result.success());
    let receipt = root.join("request.receipt.json");
    let receipt_pin = sha(&receipt).unwrap();
    let exe_pin = sha(&exe).unwrap();
    let verify = || {
        let mut cmd = invoke();
        cmd.args(["verify-receipt","--original-build-only"]).arg(&request).args([&request_pin,&receipt_pin,&exe_pin]);
        cmd
    };
    let verified = verify().output().unwrap();
    assert!(verified.status.success(),"{}",String::from_utf8_lossy(&verified.stderr));
    assert_eq!(verified.stdout,format!("{exe_pin}\n").as_bytes());
    assert!(!invoke().arg("verify-receipt").arg(&request).args([&request_pin,&receipt_pin,&exe_pin]).output().unwrap().status.success());
    assert!(!verify().args(["--features", "different"]).output().unwrap().status.success());
    // A changed ambient optimization setting cannot request a different build.
    let original = verify().env("FORGE_OPT", "0").output().unwrap();
    assert!(original.status.success());
    assert_eq!(original.stdout, verified.stdout);
    let pgo = verify().env("FORGE_PGO_USE", "private_fixture_value").output().unwrap();
    assert!(!pgo.status.success());
    assert!(!String::from_utf8_lossy(&pgo.stderr).contains("private_fixture_value"));
    fs::write(migrations.join("002.sql"),b"SELECT 2;").unwrap();
    assert!(!verify().output().unwrap().status.success());
    fs::remove_file(migrations.join("002.sql")).unwrap();
    assert!(verify().output().unwrap().status.success());
    fs::write(&exe,b"replaced after link").unwrap();
    assert!(!verify().output().unwrap().status.success());

    // Fresh trees so that an existing output cannot explain a refusal.
    for (directive, bytes) in [("include", &b"nop\n"[..]), ("incbin", &b"\x90"[..])] {
        let input = root.join(directive);
        fs::write(&input, bytes).unwrap();
        let asm = format!(".{directive} \"{}\"", input.display());
        let (global, inline) = if directive == "include" {
            (format!("core::arch::global_asm!({asm:?});"), String::new())
        } else {
            (String::new(), format!("unsafe {{ core::arch::asm!({asm:?}); }}"))
        };
        fs::write(root.join("src/main.rs"), format!("{global}\nfn main() {{ {inline} std::hint::black_box(&receipt_probe::receipt_probe_MIGRATION_0); }}\n")).unwrap();
        let target = root.join(format!("target-{directive}"));
        let path = root.join(format!("request-{directive}"));
        let mut req = value.clone();
        req["build_id"] = json!(sha256::hex_of(path.as_os_str().as_encoded_bytes()));
        req["executable"] = json!(target.join(TARGET).join("stripped/receipt-probe"));
        fs::write(&path,req.to_string()).unwrap();
        let result = invoke().env("CARGO_TARGET_DIR", &target).env("FORGE_RECEIPT_REQUEST", &path).args(build).output().unwrap();
        assert!(result.status.success(), "{directive}");
        assert!(String::from_utf8_lossy(&result.stderr).contains("external assembly inputs are untracked"));
        let receipt: Value = serde_json::from_slice(&fs::read(path.with_extension("receipt.json")).unwrap()).unwrap();
        assert_eq!(receipt["status"], "unavailable");
    }
}
