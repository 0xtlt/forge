//! Dependency hygiene (`forge audit`, `forge unused`, `forge outdated`) and `forge cache doctor`.

mod common;

use common::{FORGE, Sandbox, combined, stderr, stdout};
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn json(out: &Output) -> Value {
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| panic!("{e}:\n{}", combined(out)))
}

fn run_dep(sb: &Sandbox, cwd: &Path, args: &[&str], env: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(FORGE);
    cmd.args(args)
        .current_dir(cwd)
        .env("FORGE_HOME", sb.join("forge-home"))
        .env("CARGO_HOME", sb.join("cargo-home"))
        .env("NO_COLOR", "1")
        .env("FORGE_ADVISORY_DB_URL", "file:///nonexistent")
        .env("FORGE_INDEX_URL", "file:///nonexistent")
        .envs(env.iter().copied());
    cmd.output().unwrap()
}

// ---- forge audit, unused, outdated ----

const AUDIT_LOCK: &str = r#"version = 4
[[package]]
name = "app"
version = "0.1.0"
dependencies = ["helper", "old-time 0.1.40", "smallvec"]
[[package]]
name = "helper"
version = "0.2.0"
dependencies = ["unmaintained-thing"]
[[package]]
name = "old-time"
version = "0.1.40"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "1111111111111111111111111111111111111111111111111111111111111111"
[[package]]
name = "old-time"
version = "0.3.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "2222222222222222222222222222222222222222222222222222222222222222"
[[package]]
name = "smallvec"
version = "1.6.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "3333333333333333333333333333333333333333333333333333333333333333"
[[package]]
name = "unmaintained-thing"
version = "1.0.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "4444444444444444444444444444444444444444444444444444444444444444"
"#;

fn advisory(id: &str, pkg: &str, extra: &str, vers: &str, title: &str) -> String {
    format!("```toml\n[advisory]\nid = \"{id}\"\npackage = \"{pkg}\"\ndate = \"2024-01-01\"\n{extra}\n[versions]\n{vers}\n```\n\n# {title}\n")
}

#[test]
fn audit_vulnerabilities_ignores_licenses_sboms_malformed_and_git_refresh() {
    let sb = Sandbox::new_canon("audit");
    sb.write("proj/Cargo.lock", AUDIT_LOCK);
    sb.write("proj/Cargo.toml", "[package]\nname=\"app\"\nversion=\"0.1.0\"\nlicense=\"MIT\"\n[dependencies]\nhelper={path=\"helper\"}\n");
    sb.write("proj/helper/Cargo.toml", "[package]\nname=\"helper\"\nversion=\"0.2.0\"\nlicense=\"GPL-3.0-only\"\n");
    sb.write("db/crates/smallvec/RUSTSEC-2021-0003.md", advisory("RUSTSEC-2021-0003", "smallvec", "aliases=[\"CVE-2021-25900\"]\ncvss=\"CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H\"", "patched=[\">= 1.6.1\"]", "Buffer overflow"));
    sb.write("db/crates/old-time/RUSTSEC-2020-0071.md", advisory("RUSTSEC-2020-0071", "old-time", "cvss=\"CVSS:3.1/AV:L/AC:H/PR:N/UI:N/S:U/C:N/I:N/A:H\"", "patched=[\">= 0.2.23\"]", "Segfault"));
    sb.write("db/crates/unmaintained-thing/RUSTSEC-2023-0001.md", advisory("RUSTSEC-2023-0001", "unmaintained-thing", "informational=\"unmaintained\"", "patched=[]", "Unmaintained"));
    sb.write("db/crates/smallvec/RUSTSEC-2022-0099.md", advisory("RUSTSEC-2022-0099", "smallvec", "withdrawn=\"2022-02-02\"", "patched=[]", "Withdrawn"));
    let src = "cargo-home/registry/src/index.crates.io-0000000000000000";
    sb.write(format!("{src}/smallvec-1.6.0/Cargo.toml"), "[package]\nname=\"smallvec\"\nversion=\"1.6.0\"\nlicense=\"MIT OR Apache-2.0\"\n");
    sb.write(format!("{src}/old-time-0.1.40/Cargo.toml"), "[package]\nname=\"old-time\"\nversion=\"0.1.40\"\nlicense=\"MPL-2.0\"\n");
    sb.write(format!("{src}/old-time-0.3.0/Cargo.toml"), "[package]\nname=\"old-time\"\nversion=\"0.3.0\"\n");
    sb.write(format!("{src}/unmaintained-thing-1.0.0/Cargo.toml"), "[package]\nname=\"unmaintained-thing\"\nversion=\"1.0.0\"\nlicense-file=\"LICENSE\"\n");

    let (proj, db) = (sb.join("proj"), sb.join("db"));
    let db_s = db.to_str().unwrap();

    // 1. Report + JSON ordering + licenses + ignore by alias & `.cargo/audit.toml` + `--deny-warnings`.
    let out = run_dep(&sb, &proj, &["audit", "--db", db_s, "--no-fetch", "--licenses", "--json"], &[]);
    assert_eq!(out.status.code(), Some(1), "{}", combined(&out));
    let j = json(&out);
    let ids: Vec<_> = j["vulnerabilities"]["list"].as_array().unwrap().iter().map(|v| v["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["RUSTSEC-2021-0003", "RUSTSEC-2020-0071"]);
    assert_eq!(j["licenses"].as_array().unwrap().len(), 4);

    let ign = run_dep(&sb, &proj, &["audit", "--db", db_s, "--no-fetch", "--ignore", "RUSTSEC-2020-0071", "--ignore=CVE-2021-25900"], &[]);
    assert!(ign.status.success() && stdout(&ign).contains("0 vulnerabilities, 1 warning, 2 ignored"));
    assert_eq!(run_dep(&sb, &proj, &["audit", "--db", db_s, "--no-fetch", "--ignore", "RUSTSEC-2020-0071", "--ignore=CVE-2021-25900", "--deny-warnings"], &[]).status.code(), Some(1));
    sb.write("proj/.cargo/audit.toml", "[advisories]\nignore=[\"RUSTSEC-2020-0071\",\"RUSTSEC-2021-0003\",\"RUSTSEC-2023-0001\"]\n");
    assert!(run_dep(&sb, &proj, &["audit", "--db", db_s, "--no-fetch", "--deny-warnings"], &[]).status.success());

    // 2. Deterministic CycloneDX & SPDX SBOM generation.
    let env = [("SOURCE_DATE_EPOCH", "1700000000")];
    let cdx = json(&run_dep(&sb, &proj, &["audit", "--sbom", "cyclonedx", "--no-fetch"], &env));
    assert_eq!((&cdx["bomFormat"], &cdx["metadata"]["timestamp"], cdx["components"].as_array().unwrap().len()), (&serde_json::json!("CycloneDX"), &serde_json::json!("2023-11-14T22:13:20Z"), 5));
    let spdx_p = sb.join("sbom.spdx.json");
    assert!(run_dep(&sb, &proj, &["audit", "--db", db_s, "--no-fetch", "--sbom", "spdx", "--sbom-out", spdx_p.to_str().unwrap()], &env).status.success());
    let spdx: Value = serde_json::from_str(&fs::read_to_string(&spdx_p).unwrap()).unwrap();
    assert_eq!((&spdx["spdxVersion"], spdx["packages"].as_array().unwrap().len()), (&serde_json::json!("SPDX-2.3"), 6));

    // 3. Git clone + fallback to cached copy on offline refresh (unix).
    #[cfg(unix)]
    if Command::new("git").arg("--version").output().is_ok() {
        for args in [&["init", "--quiet"][..], &["add", "."], &["commit", "--quiet", "-m", "db"]] {
            assert!(Command::new("git").args(["-c", "user.name=t", "-c", "user.email=t@x", "-c", "commit.gpgsign=false"]).args(args).current_dir(&db).status().unwrap().success());
        }
        let url = format!("file://{}", db.display());
        assert!(run_dep(&sb, &proj, &["audit", "--json"], &[("FORGE_ADVISORY_DB_URL", &url)]).status.success());
        let _ = fs::remove_file(sb.join("forge-home/advisory-db/.git/forge-fetched"));
        let fallback = run_dep(&sb, &proj, &["audit", "--json"], &[("FORGE_ADVISORY_DB_URL", "file:///nonexistent/db")]);
        assert!(fallback.status.success() && stderr(&fallback).contains("using the cached copy"));
    }

    // 4. Malformed advisory fails cleanly with exit 2.
    sb.write("db/crates/smallvec/RUSTSEC-2099-0001.md", "```toml\n[advisory]\nid=\"RUSTSEC-2099-0001\"\npackage=\"smallvec\"\n");
    let bad = run_dep(&sb, &proj, &["audit", "--db", db_s, "--no-fetch"], &[]);
    assert!(bad.status.code() == Some(2) && stderr(&bad).contains("unterminated"));
}

#[test]
fn unused_and_outdated_classification_and_caches() {
    let sb = Sandbox::new_canon("unused-outdated");

    // 1. `forge unused` detects normal/renamed/dev/workspace unused deps while honouring ignores, doc comments, and lib renames.
    sb.write_files("ws", &[
        ("Cargo.toml", "[workspace]\nmembers=[\"crates/*\"]\nresolver=\"2\"\n[workspace.dependencies]\nserde=\"1\"\nnever-used=\"1\"\nkept-ws=\"1\" # forge-unused: ignore\n"),
        ("crates/app/Cargo.toml", "[package]\nname=\"app\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[package.metadata.forge.unused]\nignored=[\"openssl-sys\"]\n[dependencies]\nserde.workspace=true\nmy_re={package=\"regex\",version=\"1\"}\nopenssl-sys=\"0.9\"\nleft-pad=\"1\" # forge-unused: ignore\nhelper={path=\"../helper\"}\nanyhow=\"1\"\nrenamed-unused={package=\"itoa\",version=\"1\"}\n[dev-dependencies]\ntempfile=\"3\"\n"),
        ("crates/app/src/main.rs", "use serde::Deserialize; use my_re::Regex;\n// anyhow::Result in comment\nfn main() { let _ = Regex::new(\"x\"); gee::x(); }\n"),
        ("crates/helper/Cargo.toml", "[package]\nname=\"helper\"\nversion=\"0.1.0\"\n[lib]\nname=\"gee\"\n"),
        ("crates/helper/src/lib.rs", "pub fn x() {}\n"),
    ]);
    let u_app = run_dep(&sb, &sb.join("ws/crates/app"), &["unused", "--json"], &[]);
    assert_eq!(u_app.status.code(), Some(1));
    let found: Vec<_> = json(&u_app)["packages"][0]["unused"].as_array().unwrap().iter().map(|d| d["name"].as_str().unwrap().to_string()).collect();
    assert_eq!(found, ["anyhow", "renamed-unused", "tempfile"]);
    let u_ws = stdout(&run_dep(&sb, &sb.join("ws"), &["unused"], &[]));
    assert!(u_ws.contains("never-used") && !u_ws.contains("kept-ws"));

    // 2. `forge outdated` classifies from Cargo + Forge offline caches, without lockfile, and via sparse index URL.
    let idx_lines = |name: &str, vs: &[(&str, bool)]| vs.iter().map(|(v, y)| format!("{{\"name\":\"{name}\",\"vers\":\"{v}\",\"deps\":[],\"cksum\":\"00\",\"features\":{{}},\"yanked\":{y}}}\n")).collect::<String>();
    let cargo_cache = |lines: &str| {
        let mut d = vec![3u8, 2, 0, 0, 0];
        d.extend_from_slice(b"etag: \"x\"\0");
        for l in lines.lines() {
            let v: Value = serde_json::from_str(l).unwrap();
            d.extend_from_slice(v["vers"].as_str().unwrap().as_bytes());
            d.push(0);
            d.extend_from_slice(l.as_bytes());
            d.push(0);
        }
        d
    };
    let oproj = sb.write_files("oproj", &[
        ("Cargo.toml", "[package]\nname=\"app\"\nversion=\"0.1.0\"\n[dependencies]\nrand=\"0.8\"\nserde=\"1.0.100\"\n[dev-dependencies]\nab=\"=1.0.0\"\n"),
        ("Cargo.lock", "version=4\n[[package]]\nname=\"ab\"\nversion=\"1.0.0\"\nsource=\"registry+https://github.com/rust-lang/crates.io-index\"\n[[package]]\nname=\"app\"\nversion=\"0.1.0\"\ndependencies=[\"ab\",\"rand\",\"serde\"]\n[[package]]\nname=\"rand\"\nversion=\"0.8.4\"\nsource=\"registry+https://github.com/rust-lang/crates.io-index\"\ndependencies=[\"rand_core\"]\n[[package]]\nname=\"rand_core\"\nversion=\"0.6.0\"\nsource=\"registry+https://github.com/rust-lang/crates.io-index\"\n[[package]]\nname=\"serde\"\nversion=\"1.0.200\"\nsource=\"registry+https://github.com/rust-lang/crates.io-index\"\n"),
    ]);
    let cidx = "cargo-home/registry/index/index.crates.io-1949cf8c6b5b557f/.cache";
    sb.write(format!("{cidx}/ra/nd/rand"), cargo_cache(&idx_lines("rand", &[("0.8.4", false), ("0.8.5", false), ("0.8.6", true), ("0.9.1", false)])));
    sb.write(format!("{cidx}/ra/nd/rand_core"), cargo_cache(&idx_lines("rand_core", &[("0.6.0", false), ("0.6.4", false)])));
    sb.write("forge-home/index-cache/se/rd/serde", idx_lines("serde", &[("1.0.200", false), ("1.0.228", false)]));
    sb.write("forge-home/index-cache/2/ab", idx_lines("ab", &[("1.0.0", false), ("1.1.0", false)]));

    let oj = json(&run_dep(&sb, &oproj, &["outdated", "--offline", "--json"], &[]));
    assert_eq!(oj["outdated_count"], 4);
    let root_only = stdout(&run_dep(&sb, &oproj, &["outdated", "--offline", "--root-deps-only"], &[]));
    assert!(root_only.contains("rand   0.8.4    0.8.5    0.9.1") && !root_only.contains("rand_core"));

    fs::remove_file(oproj.join("Cargo.lock")).unwrap();
    let nolock = json(&run_dep(&sb, &oproj, &["outdated", "--offline", "--json"], &[]));
    assert_eq!(nolock["outdated_count"], 2);
}

// ---- forge cache doctor (Unix) ----

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod cache_doctor {
    use super::*;
    use std::os::unix::fs::{PermissionsExt, symlink};

    fn doctor_cmd(sb: &Sandbox, cwd: &Path) -> Command {
        let mut cmd = Command::new(FORGE);
        common::clean_env(&mut cmd);
        cmd.current_dir(cwd)
            .env("CARGO_HOME", sb.join("cargo"))
            .env("FORGE_HOME", sb.home())
            .env("CARGO_NET_OFFLINE", "true")
            .env("CARGO_BUILD_JOBS", "1")
            .env("FORGE_SCHEDULER", "0");
        cmd
    }

    #[test]
    fn cache_doctor_workspaces_store_links_broken_tools_and_unmet_budget() {
        let sb = Sandbox::new_canon("cdoctor");
        fs::set_permissions(sb.path(), fs::Permissions::from_mode(0o700)).unwrap();
        sb.write_files(".", &[
            ("Cargo.toml", "[workspace]\nresolver='2'\nmembers=['demo']\nexclude=['excluded']\n"),
            ("demo/Cargo.toml", "[package]\nname='demo'\nversion='0.1.0'\nedition='2024'\n"),
            ("demo/src/lib.rs", "pub fn answer() -> u32 { 42 }\n"),
            ("excluded/Cargo.toml", "[package]\nname='excluded'\nversion='0.1.0'\nedition='2024'\n"),
            ("excluded/src/lib.rs", ""),
            ("target/debug/incremental/unverified", "parent"),
            ("excluded/target/debug/incremental/unverified", "preserve me"),
        ]);

        // 1. Symlinked store path measured; cargo-cache plugin forwarded for non-doctor subcommands.
        sb.write("store/blob", [1u8; 17]);
        symlink(sb.join("store"), sb.join("alias")).unwrap();
        let o = doctor_cmd(&sb, sb.path()).env("FORGE_STORE", sb.join("alias")).args(["cache", "doctor", "--max-size=5G"]).output().unwrap();
        assert!(o.status.success() && stdout(&o).contains("17 B logical"), "{}", combined(&o));
        common::fake_script(&sb.join("cargo-cache"), "echo forwarded-\"$1-$2\"");
        let path = std::env::join_paths(std::iter::once(sb.path().to_path_buf()).chain(std::env::split_paths(&std::env::var_os("PATH").unwrap()))).unwrap();
        assert!(stdout(&doctor_cmd(&sb, sb.path()).env("PATH", path).args(["cache", "list"]).output().unwrap()).contains("forwarded-cache-list"));

        // 2. Excluded workspace is independent; member is not a root; unmet budget fails only on `--apply` and preserves unverified files.
        let ex_out = doctor_cmd(&sb, &sb.join("excluded")).args(["cache", "doctor"]).output().unwrap();
        assert!(ex_out.status.success() && stdout(&ex_out).contains(&format!("workspace incremental {}: ", sb.join("excluded").display())));
        let mem = doctor_cmd(&sb, sb.path()).args(["cache", "doctor", "--workspace=demo"]).output().unwrap();
        assert!(!mem.status.success() && combined(&mem).contains("is not a workspace root"));

        let prev = doctor_cmd(&sb, sb.path()).args(["cache", "doctor", "--workspace-max-size=0"]).output().unwrap();
        assert!(prev.status.success() && stdout(&prev).contains("budget unmet"));
        let apply = doctor_cmd(&sb, sb.path()).args(["cache", "doctor", "--workspace-max-size=0", "--apply"]).output().unwrap();
        assert!(!apply.status.success() && stderr(&apply).contains("budget unmet"));
        assert_eq!(fs::read_to_string(sb.join("target/debug/incremental/unverified")).unwrap(), "parent");

        // 3. Broken `FORGE_CARGO` / `FORGE_RUSTC` fails cleanly without falling back to installing rustup toolchains.
        let broken = sb.join("broken/cargo");
        common::fake_script(&broken, "exit 1");
        let bad_tool = doctor_cmd(&sb, sb.path()).env("FORGE_CARGO", &broken).args(["cache", "doctor"]).output().unwrap();
        assert!(!bad_tool.status.success() && combined(&bad_tool).contains("do not point to a working toolchain"));
    }

    #[test]
    fn cache_doctor_real_build_cleanup_preserves_outputs_and_unfinished_sessions() {
        let Some(plugin) = std::env::var_os("FORGE_BACKEND").map(PathBuf::from).filter(|p| p.is_file()) else { return };
        let sb = Sandbox::new_canon("cdoctor-real");
        fs::set_permissions(sb.path(), fs::Permissions::from_mode(0o700)).unwrap();
        sb.write_files(".", &[
            ("Cargo.toml", "[workspace]\nresolver='2'\nmembers=['demo']\n"),
            ("demo/Cargo.toml", "[package]\nname='demo'\nversion='0.1.0'\nedition='2024'\n"),
            ("demo/src/lib.rs", "pub fn answer() -> u32 { 42 }\n"),
            ("demo/src/main.rs", "fn main() { println!(\"{}\", demo::answer()); }\n"),
        ]);
        let run = |args: &[&str]| {
            let out = doctor_cmd(&sb, sb.path()).args(args).env("FORGE_BACKEND", &plugin).output().unwrap();
            assert!(out.status.success(), "forge {args:?}:\n{}", combined(&out));
            stdout(&out)
        };
        let count_sessions = || -> usize {
            fs::read_dir(sb.join("target/debug/incremental")).into_iter().flatten().flatten()
                .flat_map(|k| fs::read_dir(k.path()).into_iter().flatten().flatten())
                .filter(|e| e.path().is_dir()).count()
        };

        run(&["check", "--lib"]);
        assert!(run(&["cache", "doctor", "--max-size=0"]).contains("1 verified inactive sessions"));
        run(&["build"]);
        assert!(run(&["cache", "doctor", "--max-size=0"]).contains("3 verified inactive sessions"));
        run(&["cache", "doctor", "--max-size=0", "--apply"]);
        assert_eq!(count_sessions(), 0);
        assert_eq!(stdout(&Command::new(sb.join("target/debug/demo")).output().unwrap()).trim(), "42");

        // Unfinished `-working` session from a failed compile is never deleted.
        sb.write("demo/src/lib.rs", "pub fn answer() -> u32 { \"no\" }\n");
        assert!(!doctor_cmd(&sb, sb.path()).args(["check"]).env("FORGE_BACKEND", &plugin).output().unwrap().status.success());
        assert_eq!(count_sessions(), 1);
        sb.write("demo/src/lib.rs", "pub fn answer() -> u32 { 7 }\n");
        run(&["check"]);
        assert!(!doctor_cmd(&sb, sb.path()).args(["cache", "doctor", "--max-size=0", "--apply"]).output().unwrap().status.success());
        assert_eq!(count_sessions(), 1);
    }
}
