//! `forge setup`, `forge doctor` and toolchain selection with stand-in toolchains.
#![cfg(unix)]

mod common;

use common::{Sandbox, clean_env, fake_script, write_executable};
use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;

#[cfg(not(target_os = "linux"))]
const PLUGIN: &str = "librustc_codegen_forge.dylib";
#[cfg(target_os = "linux")]
const PLUGIN: &str = "librustc_codegen_forge.so";
const DLL: &str = std::env::consts::DLL_EXTENSION;
const PINNED: &str = "nightly-2026-11-13";

#[cfg(not(any(
    all(target_os = "linux", target_env = "gnu", any(target_arch = "aarch64", target_arch = "x86_64")),
    all(target_os = "macos", target_arch = "x86_64"),
)))]
const HOST: &str = "aarch64-apple-darwin";
#[cfg(all(target_os = "macos", target_arch = "x86_64"))]
const HOST: &str = "x86_64-apple-darwin";
#[cfg(all(target_os = "linux", target_env = "gnu", target_arch = "aarch64"))]
const HOST: &str = "aarch64-unknown-linux-gnu";
#[cfg(all(target_os = "linux", target_env = "gnu", target_arch = "x86_64"))]
const HOST: &str = "x86_64-unknown-linux-gnu";

struct Fixture(Sandbox);
struct Out { code: i32, stdout: String, stderr: String }

fn run_out(prog: &str, args: &[&str]) -> String { String::from_utf8(Command::new(prog).args(args).output().unwrap().stdout).unwrap() }

impl Fixture {
    fn new(name: &str) -> Self {
        let sb = Sandbox::new_canon(name);
        std::os::unix::fs::chown(sb.path(), None, Some(run_out("id", &["-g"]).trim().parse().unwrap())).unwrap();
        sb.write("project/Cargo.toml", "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n");
        sb.write("project/src/lib.rs", "");
        sb.write(PLUGIN, stand_in("0011223344556677", ""));
        for d in ["path", "bin"] { fs::create_dir_all(sb.join(d)).unwrap(); }
        assert!(Command::new("cp").arg(common::FORGE).arg(sb.join("bin/forge")).status().unwrap().success());
        let f = Fixture(sb);
        f.toolchain(PINNED, "8eb778d04", "0011223344556677");
        f.toolchain("nightly", "6181cc4f0", "8899aabbccddeeff");
        f
    }
    fn root(&self) -> &Path { self.0.path() }
    fn exe(&self) -> PathBuf { self.root().join("bin/forge") }
    fn home(&self) -> PathBuf { self.root().join("home") }
    fn installed(&self) -> PathBuf { self.home().join("backend").join(PLUGIN) }
    fn marker(&self) -> PathBuf { self.installed().with_extension("rustc-version") }
    fn tc_dir(&self, name: &str) -> PathBuf { self.root().join("rustup/toolchains").join(format!("{name}-{HOST}")) }
    fn toolchain(&self, name: &str, commit: &str, driver: &str) { self.toolchain_for(HOST, &self.tc_dir(name), commit, driver); }

    fn toolchain_for(&self, host: &str, dir: &Path, commit: &str, driver: &str) {
        let ver = format!("rustc 1.102.0-nightly ({commit})\\ncommit-hash: {commit}\\nhost: {host}\\nrelease: 1.102.0-nightly\\n");
        fake_script(&dir.join("bin/rustc"), &format!("if [ \"$1\" = -vV ]; then printf '{ver}'; exit 0; fi\necho \"rustc $*\""));
        fake_script(&dir.join("bin/cargo"), "if [ \"$1\" = -vV ]; then echo 'cargo 1.102.0-nightly'; exit 0; fi\nif [ \"$1\" = clean ]; then echo \"cargo=$0 clean\"; exit 0; fi\necho \"cargo=$0 toolchain=$RUSTUP_TOOLCHAIN backend=$__FORGE_BACKEND threads=$__FORGE_THREADS\"\nexec \"$RUSTC_WRAPPER\" \"$RUSTC\" --crate-name demo --edition=2021 src/lib.rs --crate-type lib --emit=link -C metadata=0 --out-dir \"$PWD/target\"");
        self.0.write(dir.join("lib").join(format!("librustc_driver-{driver}.{DLL}")), "");
    }

    fn bootstrap_tc(&self, dir: &Path, rel: &str, commit: &str, drv: &str, cargo_extra: &str) {
        let ver = format!("rustc {rel} ({commit})\\ncommit-hash: {commit}\\nhost: {HOST}\\nrelease: {rel}\\n");
        fake_script(&dir.join("bin/rustc"), &format!("if [ \"$1\" = -vV ]; then printf '{ver}'; exit 0; fi\nif [ \"$1\" = --version ]; then echo 'rustc {rel} ({commit})'; exit 0; fi\nif [ \"$1 $2\" = '--print sysroot' ]; then echo '{}'; exit 0; fi\necho \"rustc bootstrap=${{RUSTC_BOOTSTRAP:-unset}} $*\"", dir.display()));
        fake_script(&dir.join("bin/cargo"), &format!("if [ \"$1\" = -vV ]; then echo 'cargo {rel}'; exit 0; fi\necho \"cargo=$0 bootstrap=${{RUSTC_BOOTSTRAP:-unset}} toolchain=${{RUSTUP_TOOLCHAIN:-unset}} net_offline=${{CARGO_NET_OFFLINE:-unset}} backend=$__FORGE_BACKEND\"\n{cargo_extra}\nexec \"$RUSTC_WRAPPER\" \"$RUSTC\" --crate-name demo --edition=2021 src/lib.rs --crate-type lib --emit=link -C metadata=0 --out-dir \"$PWD/target\""));
        self.0.write(dir.join("lib").join(format!("librustc_driver-{drv}.{DLL}")), "");
    }

    fn cmd_in(&self, dir: &Path, exe: &Path, args: &[&str], env: &[(&str, &str)]) -> Command {
        let mut cmd = Command::new(exe);
        clean_env(&mut cmd);
        cmd.args(args).current_dir(dir)
            .env("FORGE_HOME", self.home()).env("RUSTUP_HOME", self.root().join("rustup")).env("CARGO_HOME", self.root().join("cargo-home"))
            .env("PATH", format!("{}:/usr/bin:/bin", self.root().join("path").display()))
            .env("SHELL", "/bin/zsh").env("__FORGE_ROSETTA", "0").envs(env.iter().copied());
        cmd
    }

    fn output(&self, mut cmd: Command) -> Out {
        for tries in 0..=20 {
            match cmd.output() {
                Ok(o) => return Out { code: o.status.code().unwrap(), stdout: common::stdout(&o), stderr: common::stderr(&o) },
                Err(e) if e.kind() == std::io::ErrorKind::ExecutableFileBusy && tries < 20 => std::thread::sleep(std::time::Duration::from_millis(10)),
                Err(e) => panic!("{e}"),
            }
        }
        unreachable!()
    }

    fn forge(&self, args: &[&str], env: &[(&str, &str)]) -> Out { self.output(self.cmd_in(&self.root().join("project"), &self.exe(), args, env)) }
    fn forge_in(&self, dir: &Path, args: &[&str], env: &[(&str, &str)]) -> Out { self.output(self.cmd_in(dir, &self.exe(), args, env)) }
    fn build(&self, env: &[(&str, &str)]) -> Out { self.forge(&["build", "--no-store"], env) }
    fn setup(&self) -> Out { let o = self.forge(&["setup", "--backend", self.root().join(PLUGIN).to_str().unwrap()], &[]); assert_eq!(o.code, 0, "{}", o.stderr); o }
    fn complete_path(&self) -> String { fake_script(&self.root().join("path/ccache"), "exit 1"); format!("{}:{}:/usr/bin:/bin", self.home().join("bin").display(), self.root().join("path").display()) }
    fn doctor(&self, env: &[(&str, &str)]) -> Out { let path = self.complete_path(); let mut all = vec![("PATH", path.as_str())]; all.extend(env); self.forge(&["doctor"], &all) }
    fn setup_no_forge_home(&self, home: &Path) -> String {
        let mut cmd = self.cmd_in(&self.root().join("project"), &self.exe(), &["setup"], &[]);
        cmd.env_remove("FORGE_HOME").env("HOME", home);
        let o = self.output(cmd);
        assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
        o.stdout
    }
}

fn stand_in(driver: &str, extra: &str) -> String { format!("\0@rpath/librustc_driver-{driver}.{DLL}\0{extra}") }
fn marker_text(host: &str, tc: &str) -> String { format!("rustc 1.102.0-nightly (8eb778d04)\ncommit-hash: 8eb778d04\nhost: {host}\nrelease: 1.102.0-nightly\ntoolchain: {tc}\n") }
fn other_host() -> &'static str { if HOST == "x86_64-apple-darwin" { "aarch64-apple-darwin" } else { "x86_64-apple-darwin" } }
fn warnings(out: &Out) -> Vec<&str> { out.stderr.lines().filter(|l| l.starts_with("forge: warning: ")).collect() }
fn line<'a>(out: &'a Out, level: &str, what: &str) -> &'a str { let s = format!("{level}  {what} "); out.stdout.lines().find(|l| l.starts_with(&s)).unwrap_or_else(|| panic!("no `{s}` in:\n{}{}", out.stdout, out.stderr)) }
fn broken(out: &Out, why: &str) { let w = warnings(out); assert!(w.len() == 1 && w[0].contains(why) && w[0].contains("with LLVM (`forge doctor` ") && w[0].contains("`forge setup`") && out.code == 0 && out.stdout.contains(" backend= ") && out.stdout.contains(" -Zthreads=1"), "{}\n{}", out.stdout, out.stderr); }
fn listed(stdout: &str, plugin: &Path) -> usize { let c = plugin.canonicalize().unwrap(); stdout.lines().filter(|l| l.strip_prefix("backend    ").is_some_and(|p| Path::new(p.split(" (").next().unwrap()) == c)).count() }
fn write_plugin(path: &Path, driver: &str, extra: &str) { fs::create_dir_all(path.parent().unwrap()).unwrap(); fs::write(path, stand_in(driver, extra)).unwrap(); }
fn write_marked(path: &Path, driver: &str, extra: &str, host: &str, tc: &str) { write_plugin(path, driver, extra); fs::write(path.with_extension("rustc-version"), marker_text(host, tc)).unwrap(); }
fn set_tc_pin(dir: &Path, pin: Option<&str>) { let tf = dir.join("rust-toolchain.toml"); match pin { Some(ch) => fs::write(&tf, format!("[toolchain]\nchannel = \"{ch}\"\n")).unwrap(), None => { let _ = fs::remove_file(&tf); } } }
fn mkdir_700(dir: &Path) { fs::create_dir_all(dir).unwrap(); fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).unwrap(); }

#[cfg(any(
    all(target_os = "linux", target_env = "gnu", any(target_arch = "aarch64", target_arch = "x86_64")),
    all(target_os = "macos", target_arch = "aarch64"),
))]
mod release_tests {
    use super::*;

    const HASH_CMD: &str = if cfg!(target_os = "macos") { "shasum -a 256" } else { "sha256sum" };
    const V020_SUMS_SIG: &str = "-----BEGIN SSH SIGNATURE-----\nU1NIU0lHAAAAAQAAADMAAAALc3NoLWVkMjU1MTkAAAAg/EpwvFPIRIHTfDkFG98yHBzLRu\nYNXKBI+jogf9SW7Z8AAAAEZmlsZQAAAAAAAAAGc2hhNTEyAAAAUwAAAAtzc2gtZWQyNTUx\nOQAAAEClGIvjJSkuc0FbXvwxUE36LyRQarXExsu02MD/PkivkWQ2MiTPELSCExauDFyq/y\nV53cUfQz38sR8S2rs7bLoB\n-----END SSH SIGNATURE-----\n";

    fn publish_nightly_index(rel: &Path, tag: &str) { fs::write(rel.join("releases?per_page=100&page=1"), serde_json::json!([{"tag_name": tag, "prerelease": true, "draft": false}]).to_string()).unwrap(); }

    fn publish(rel: &Path, tag: &str, plugin: &str, manifest: &str) -> String {
        let tree = rel.join("tree");
        for d in ["bin", "backend"] { fs::create_dir_all(tree.join(d)).unwrap(); }
        for (p, c) in [(PathBuf::from("bin/forge"), ""), (PathBuf::from("backend").join(PLUGIN), plugin), (PathBuf::from("manifest.json"), manifest)] { fs::write(tree.join(p), c).unwrap(); }
        if tag.starts_with("nightly") { publish_nightly_index(rel, tag); }
        let asset = format!("forge-{tag}-{HOST}.tar.gz");
        assert!(Command::new("tar").arg("-czf").arg(rel.join(&asset)).arg("-C").arg(&tree).args(["bin", "backend", "manifest.json"]).status().unwrap().success());
        fs::remove_dir_all(&tree).unwrap();
        let sums = Command::new("sh").args(["-c", &format!("{HASH_CMD} {asset}")]).current_dir(rel).output().unwrap();
        assert!(sums.status.success());
        fs::write(rel.join("SHA256SUMS.txt"), sums.stdout).unwrap();
        asset
    }

    fn mirror(f: &Fixture) -> PathBuf {
        let rel = f.root().join("release");
        fs::create_dir_all(&rel).unwrap();
        fake_script(&f.root().join("path/curl"), &format!("for url do :; done\nname=${{url##*/}}\necho \"$name\" >> \"{}\"\n[ -f \"{1}/$name\" ] || {{ echo 'curl: (22) The requested URL returned error: 404' >&2; exit 22; }}\ncat \"{1}/$name\"", f.root().join("curl.log").display(), rel.display()));
        rel
    }
    fn downloads(f: &Fixture) -> Vec<String> { fs::read_to_string(f.root().join("curl.log")).unwrap_or_default().lines().map(String::from).collect() }
    fn download_left(home: &Path) -> bool { fs::read_dir(home).is_ok_and(|d| d.flatten().any(|e| e.file_name().to_string_lossy().starts_with("forge-setup-download-"))) }

    #[test]
    fn self_update_atomic_rollback_and_nightly_check() {
        let (f, plugin) = (Fixture::new("update-setup"), Path::new("backend").join(PLUGIN));
        let (rel, marker, asset) = (f.root().join("release"), plugin.with_extension("rustc-version"), format!("forge-v1.2.3-{HOST}.tar.gz"));
        f.0.write(rel.join(&plugin), "new plugin");
        f.0.write(rel.join("manifest.json"), "{}");
        fake_script(&rel.join("bin/forge"), &format!("[ \"$1\" = --forge-version ] && exit 0\n[ \"$1\" = setup ] || exit 2\nprintf configured > \"$FORGE_HOME/{}\" || exit 3\nexit \"$SETUP_EXIT\"", marker.display()));
        assert!(Command::new("tar").current_dir(&rel).args(["-czf", &asset, "bin", "backend", "manifest.json"]).status().unwrap().success());
        fake_script(&f.root().join("path/curl"), &format!("for url do :; done\ncd \"$RELEASE\" || exit 1\ncase \"${{url##*/}}\" in SHA256SUMS.txt) {HASH_CMD} {asset};; {asset}) cat {asset};; *) exit 1;; esac"));
        let prev = [(Path::new("bin/forge"), "old exe"), (&plugin, "old plugin"), (&marker, "old marker"), (Path::new("manifest.json"), "old manifest")];
        for (p, old) in prev { f.0.write(f.home().join(p), old); }
        let update = |code| f.forge(&["self-update", "--version", "v1.2.3", "--force"], &[("SETUP_EXIT", code), ("RELEASE", rel.to_str().unwrap())]);
        let failed = update("1");
        assert!(failed.code == 1 && failed.stderr.contains("setup") && prev.iter().all(|(p, old)| fs::read_to_string(f.home().join(p)).unwrap() == *old));
        assert!(update("0").code == 0 && fs::read(f.home().join("bin/forge")).unwrap() == fs::read(rel.join("bin/forge")).unwrap() && fs::read_to_string(f.home().join(plugin)).unwrap() == "new plugin" && fs::read_to_string(f.home().join(marker)).unwrap() == "configured" && fs::read_to_string(f.home().join("manifest.json")).unwrap() == "{}");

        let (f2, tag) = (Fixture::new("nightly-check"), "nightly-2026-12-19-abc123");
        let r2 = mirror(&f2);
        publish_nightly_index(&r2, tag);
        fs::write(r2.join("manifest.json"), r#"{"git_sha":"0123456789abcdef"}"#).unwrap();
        let (o1, o2) = (f2.forge(&["self-update", "--nightly", "--check"], &[]), f2.forge(&["self-update", "--version", tag, "--check"], &[]));
        assert!(o1.code == 0 && o1.stdout.contains(&format!("available  {tag} (0123456789ab)")) && o1.stdout.contains("self-update --nightly") && o2.code == 0 && o2.stdout.contains(&format!("self-update --version {tag}")) && downloads(&f2) == ["releases?per_page=100&page=1", "manifest.json"]);
    }

    #[test]
    fn setup_release_download_verification_hints_and_toolchain_install() {
        // 1. Signature & SHA-256 verification.
        let f = Fixture::new("dl-verify");
        let rel = mirror(&f);
        let asset = publish(&rel, "v1.2.3", &stand_in("0011223344556677", ""), "{}");
        let refused = |o: Out, why: &str| assert!(o.code == 1 && o.stderr.contains(why) && o.stderr.contains("Nothing was installed") && !f.home().join("backend").exists() && !f.home().join("bin").exists() && !f.home().join("manifest.json").exists() && !download_left(&f.home()), "{}", o.stderr);
        refused(f.forge(&["setup", "--version", "v1.2.3"], &[]), "the v1.2.3 release has no signature (SHA256SUMS.txt.sig)");
        fs::write(rel.join("SHA256SUMS.txt.sig"), V020_SUMS_SIG).unwrap();
        refused(f.forge(&["setup", "--version", "v1.2.3"], &[]), "SHA256SUMS.txt of the v1.2.3 release: BAD signature");
        assert!(!downloads(&f).contains(&asset));
        let nightly = publish(&rel, "nightly", &stand_in("0011223344556677", ""), "{}");
        fs::write(rel.join(&nightly), "tampered").unwrap();
        refused(f.forge(&["setup", "--version", "nightly"], &[]), "SHA-256 mismatch");

        // 2. Valid nightly download, install, managed PATH doctor, idempotence, `--download` replace.
        let (f, tag, plugin) = (Fixture::new("dl-ok"), "nightly-2026-12-19-abc123", stand_in("0011223344556677", "nightly plugin"));
        let (rel, manifest) = (mirror(&f), format!("{{\"version\":\"{tag}\",\"rustc_toolchain\":\"{PINNED}\"}}"));
        let asset = publish(&rel, tag, &plugin, &manifest);
        let out = f.forge(&["setup", "--version", "nightly"], &[]);
        assert!(out.code == 0 && downloads(&f) == ["releases?per_page=100&page=1", "SHA256SUMS.txt", asset.as_str()] && out.stdout.contains(&format!("release    {asset} (SHA-256 checked; nightly releases are not signed)\n")) && fs::read_to_string(f.installed()).unwrap() == plugin && fs::read_to_string(f.marker()).unwrap().ends_with(&format!("toolchain: {PINNED}\n")) && fs::read_to_string(f.home().join("manifest.json")).unwrap() == manifest && fs::read(f.home().join("bin/forge")).unwrap() == fs::read(f.exe()).unwrap() && !download_left(&f.home()));
        let managed = format!("{}:{}:/usr/bin:/bin", f.exe().parent().unwrap().display(), f.root().join("path").display());
        let doc = f.forge(&["doctor"], &[("PATH", &managed)]);
        assert!(line(&f.doctor(&[]), "pass", "plugin").contains("built for this rustc") && line(&doc, "pass", "PATH").contains(&format!("{} (this forge; ", f.exe().display())) && line(&doc, "pass", "plugin").contains("built for this rustc"));
        let again = f.forge(&["setup"], &[]);
        f.setup();
        assert!(again.code == 0 && !again.stdout.contains("release ") && downloads(&f).len() == 3);
        fs::write(f.installed(), stand_in("0011223344556677", "older")).unwrap();
        assert!(f.forge(&["setup", "--version", "nightly", "--download"], &[]).code == 0 && fs::read_to_string(f.installed()).unwrap() == plugin && downloads(&f).len() == 6);

        // 3. No plugin / offline / usage / 404 hints.
        let f = Fixture::new("dl-none");
        mirror(&f);
        let src = f.forge(&["setup"], &[]);
        assert!(src.code == 1 && ["built from source", "cargo build --release -p rustc_codegen_forge", "forge setup --backend", "forge setup --version vX.Y.Z", "#install"].iter().all(|h| src.stderr.contains(h)));
        let no_dl_cases: &[(&[&str], &[(&str, &str)], &str)] = &[
            (&["setup", "--no-download"], &[], "--no-download is set"),
            (&["setup", "--offline"], &[], "--no-download is set"),
            (&["setup", "--version", "v1.2.3"], &[("FORGE_OFFLINE", "1")], "not downloading a backend: FORGE_OFFLINE is set"),
            (&["setup"], &[("FORGE_OFFLINE", "1")], "and FORGE_OFFLINE is set"),
            (&["setup"], &[("FORGE_BACKEND", "/nonexistent/plugin")], "FORGE_BACKEND: /nonexistent/plugin is not a file"),
        ];
        for &(args, env, why) in no_dl_cases { let o = f.forge(args, env); assert!(o.code == 1 && o.stderr.contains(why), "{args:?}: {}", o.stderr); }
        for args in [&["setup", "--no-download", "--download"][..], &["setup", "--backend", "x", "--version", "v1.2.3"], &["setup", "--version", "latest"]] { let o = f.forge(args, &[]); assert!(o.code == 2 && o.stderr.contains("usage: forge setup"), "{args:?}"); }
        let o404 = f.forge(&["setup", "--version", "v9.9.9"], &[]);
        assert!(o404.code == 1 && o404.stderr.contains("could not get the backend of the v9.9.9 release") && o404.stderr.contains("404") && o404.stderr.contains("Nothing was installed") && o404.stderr.contains("forge setup --backend") && downloads(&f) == ["SHA256SUMS.txt"] && !download_left(&f.home()));

        // 4. Rustup toolchain install for downloaded backend.
        let f = Fixture::new("dl-tc");
        let (rel, log) = (mirror(&f), f.root().join("rustup.log"));
        fake_script(&f.root().join("path/rustup"), &format!("[ \"$1\" = toolchain ] || exit 1\necho \"$@\" >> \"{}\"", log.display()));
        let asset = publish(&rel, "nightly", &stand_in("abcdefabcdefabcd", ""), r#"{"rustc_toolchain":"1.100.1"}"#);
        let out = f.forge(&["setup", "--version", "nightly"], &[]);
        assert!(out.code == 1 && fs::read_to_string(&log).unwrap() == "toolchain install 1.100.1 --profile minimal --component llvm-tools --component clippy --component rustfmt\n" && out.stderr.contains("installing the 1.100.1 toolchain the backend needs (rustup)") && out.stderr.contains(&format!("backend/{PLUGIN} of {asset} was built for a rustc that is not installed (rustc_driver-abcdefabcdefabcd)")) && out.stderr.contains("(rustup toolchain install 1.100.1 --profile minimal), then run `forge setup --version nightly`") && !f.installed().exists() && !download_left(&f.home()));
    }
}

fn private_primary_group() -> Option<bool> {
    if !cfg!(target_os = "linux") { return Some(false); }
    let listed = |d: &str| fs::read_dir(d).map_or(Vec::new(), |r| r.map(|e| e.unwrap().file_name().into_string().unwrap()).collect());
    let known = ["io.systemd.Multiplexer", "io.systemd.NameServiceSwitch", "io.systemd.DropIn", "io.systemd.DynamicUser", "io.systemd.Machine"];
    let svcs = listed("/run/systemd/userdb");
    if ["/etc/userdb", "/run/userdb", "/run/host/userdb", "/usr/local/lib/userdb", "/usr/lib/userdb"].iter().any(|d| !listed(d).is_empty()) || svcs.iter().any(|s| !known.contains(&s.as_str())) { return None; }
    let id_map = |p: &str| fs::read_to_string(p).is_ok_and(|m| m.split_whitespace().eq(["0", "0", "4294967295"]));
    if !id_map("/proc/self/uid_map") || !id_map("/proc/self/gid_map") { return Some(false); }
    let (user, gid) = (run_out("id", &["-un"]).trim().to_owned(), run_out("id", &["-g"]).trim().to_owned());
    let id: u32 = gid.parse().unwrap();
    if (svcs.iter().any(|s| s == "io.systemd.DynamicUser") && (61184..=65519).contains(&id)) || (svcs.iter().any(|s| s == "io.systemd.Machine") && id >= 0x10000) { return Some(false); }
    let group = run_out("getent", &["group", &gid]);
    let alone = group.trim().rsplit(':').next().unwrap_or("").split(',').filter(|m| !m.is_empty()).all(|m| m == user);
    let others = run_out("getent", &["passwd"]).lines().any(|l| l.split(':').nth(3) == Some(gid.as_str()) && l.split(':').next() != Some(user.as_str()));
    let no_file = |p: &str| fs::symlink_metadata(p).is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound);
    let real_dir = |p: &str| fs::symlink_metadata(p).is_ok_and(|md| md.is_dir());
    let sssd_unused = (no_file("/etc/sssd") || real_dir("/etc/sssd")) && no_file("/etc/sssd/sssd.conf")
        && (no_file("/etc/sssd/conf.d") || (real_dir("/etc/sssd/conf.d") && fs::read_dir("/etc/sssd/conf.d").is_ok_and(|mut d| d.next().is_none())))
        && ["/var/lib/sss", "/var/lib/sss/pipes", "/var/lib/sss/mc"].iter().all(|d| real_dir(d))
        && no_file("/var/lib/sss/pipes/nss") && fs::read_dir("/var/lib/sss/mc").is_ok_and(|mut d| d.next().is_none());
    let local = fs::read_to_string("/etc/nsswitch.conf").map_or(true, |text| {
        ["passwd", "group", "initgroups"].iter().all(|db| {
            let lines: Vec<&str> = text.lines().map(|l| l.split('#').next().unwrap().trim_start()).filter(|l| l.split(|c: char| c.is_whitespace() || c == ':').next().is_some_and(|n| n.eq_ignore_ascii_case(db))).collect();
            match lines[..] {
                [] => true,
                [line] => line[db.len()..].trim_start().strip_prefix(':').is_some_and(|s| {
                    let (mut out, mut act) = (String::new(), false);
                    for c in s.chars() { match (c, act) { ('[', false) => act = true, (']', true) => { act = false; out.push(' '); } ('[' | ']', _) => return false, (_, true) => {} (c, false) => out.push(c) } }
                    !act && out.split_whitespace().all(|w| matches!(w, "files" | "compat" | "altfiles" | "systemd") || (w == "sss" && sssd_unused))
                }),
                _ => false,
            }
        })
    });
    Some(!group.is_empty() && alone && !others && local)
}

fn shared_group() -> Option<u32> {
    let primary: u32 = run_out("id", &["-g"]).trim().parse().unwrap();
    run_out("id", &["-G"]).split_whitespace().filter_map(|g| g.parse().ok()).find(|&g| g != primary && g != 0)
}

fn set_group_write(dir: &Path, writable: bool) {
    let md = fs::symlink_metadata(dir).unwrap();
    if md.file_type().is_symlink() { return; }
    let m = md.permissions().mode() & 0o7777;
    fs::set_permissions(dir, fs::Permissions::from_mode(if writable { m | 0o020 } else { m & !0o020 })).unwrap();
    if md.is_dir() { for e in fs::read_dir(dir).unwrap() { set_group_write(&e.unwrap().path(), writable); } }
}

#[test]
fn trust_and_umask_002_boundaries() {
    let f = Fixture::new("open-dest");
    let backend = f.home().join("backend");
    fs::create_dir_all(&backend).unwrap();
    let primary = fs::metadata(&backend).unwrap().gid();
    let mut cases = vec![(0o777, primary)];
    cases.extend(shared_group().map(|g| (0o775, g)));
    if private_primary_group() == Some(false) { cases.push((0o775, primary)); }
    for (mode, gid) in cases {
        std::os::unix::fs::chown(&backend, None, Some(gid)).unwrap();
        fs::set_permissions(&backend, fs::Permissions::from_mode(mode)).unwrap();
        let out = f.forge(&["setup", "--backend", f.root().join(PLUGIN).to_str().unwrap()], &[]);
        assert!(out.code == 1 && out.stderr.contains("is untrusted") && out.stderr.contains("not installing there") && !backend.join(PLUGIN).exists() && !f.marker().exists() && !f.home().join("bin/forge").exists(), "mode {mode:o} gid {gid}: {}", out.stderr);
    }
    std::os::unix::fs::chown(&backend, None, Some(primary)).unwrap();
    fs::set_permissions(&backend, fs::Permissions::from_mode(0o700)).unwrap();
    f.setup();
    assert!(backend.join(PLUGIN).is_file());

    let f = Fixture::new("umask-002");
    set_group_write(f.root(), true);
    let out = f.forge(&["setup", "--backend", f.root().join(PLUGIN).to_str().unwrap()], &[]);
    match private_primary_group() {
        Some(true) => assert_eq!(out.code, 0, "{}{}", out.stdout, out.stderr),
        Some(false) => { assert!(out.code == 1 && out.stderr.contains("which other users can be in")); return; }
        None => return eprintln!("skipped: systemd-userdb has records or services this test does not look into"),
    }
    set_group_write(&f.home(), true);
    let (plugin, doc, build) = (f.installed(), f.doctor(&[]), f.build(&[]));
    assert!(fs::metadata(&plugin).unwrap().permissions().mode() & 0o020 != 0 && doc.code == 0 && line(&doc, "pass", "plugin").contains("built for this rustc") && build.code == 0 && build.stdout.contains(&format!("backend={} ", plugin.display())));
    if let Some(shared) = shared_group() {
        let b = f.home().join("backend");
        std::os::unix::fs::chown(&b, None, Some(shared)).unwrap();
        let why = format!("the directory {} is writable by group {shared}, which other users can be in", b.display());
        let (doc, build) = (f.doctor(&[]), f.build(&[]));
        assert!(doc.code == 1 && line(&doc, "FAIL", "plugin").contains(&why) && line(&f.doctor(&[("FORGE_ALLOW_UNTRUSTED_BACKEND", "1")]), "warn", "plugin").contains(&why) && build.stderr.contains(&why) && build.stdout.contains("backend= "));
    }
}

#[test]
#[cfg(target_os = "linux")]
fn a_user_namespace_trusts_only_the_unmapped_directories_above_home() {
    let f = Fixture::new("userns");
    let run = |p: &str, a: &[&str]| Command::new(p).args(a).output().ok().filter(|o| o.status.success());
    let home = run("getent", &["passwd", &unsafe { libc::geteuid() }.to_string()]).and_then(|o| String::from_utf8(o.stdout).ok()?.trim().split(':').nth(5).map(PathBuf::from));
    let Some(bwrap) = run("sh", &["-c", "command -v bwrap"]).map(|o| String::from_utf8(o.stdout).unwrap().trim().to_owned()) else { return; };
    let Some(home) = home.map(|h| h.canonicalize().unwrap_or(h)).filter(|h| f.root().starts_with(h) && run(&bwrap, &["--unshare-user", "--ro-bind", "/", "/", "true"]).is_some()) else { return; };
    if f.root().ancestors().skip(1).take_while(|d| d.starts_with(&home)).any(|d| fs::metadata(d).unwrap().mode() & 0o022 != 0) { return; }
    fs::set_permissions(f.root(), fs::Permissions::from_mode(0o700)).unwrap();
    f.setup();
    set_group_write(f.root(), false);
    let root = f.root().to_str().unwrap();
    let sandboxed = |env: &[(&str, &str)]| {
        let (path, exe) = (f.complete_path(), f.exe());
        let mut all = vec![("PATH", path.as_str())];
        all.extend(env);
        f.output(f.cmd_in(&f.root().join("project"), Path::new(&bwrap), &["--unshare-user", "--ro-bind", "/", "/", "--bind", root, root, "--dev", "/dev", "--proc", "/proc", "--", exe.to_str().unwrap(), "doctor"], &all))
    };
    let (ok, usr) = (sandboxed(&[]), sandboxed(&[("FORGE_BACKEND", "/usr/bin/env")]));
    assert!(ok.code == 0 && line(&ok, "pass", "plugin").contains("built for this rustc") && usr.code == 1 && line(&usr, "FAIL", "plugin").contains("the directory /usr belongs to another user outside this user namespace (uid 65534)"));
    let backend = f.home().join("backend");
    let md = fs::metadata(&backend).unwrap();
    fs::set_permissions(&backend, fs::Permissions::from_mode(md.mode() & 0o7777 | 0o020)).unwrap();
    let gw = sandboxed(&[]);
    assert!(gw.code == 1 && line(&gw, "FAIL", "plugin").contains(&format!("the directory {} is writable by group {}, which other users can be in", backend.display(), md.gid())));
    if private_primary_group() == Some(true) { assert_eq!(f.doctor(&[]).code, 0); }
}

#[test]
fn setup_markers_slots_dedup_and_foreign_host_plugins() {
    // 1. Marker recording, PATH/ccache hints, re-run idempotence, floating nightly date manifest, missing rustc.
    let f = Fixture::new("marker");
    let (out, marker, plugin) = (f.setup(), fs::read_to_string(f.marker()).unwrap(), f.installed());
    assert!(marker == marker_text(HOST, PINNED) && out.stdout.contains(&format!("toolchain  {PINNED}\n")) && out.stdout.contains(&format!("export PATH=\"{}:$PATH\"   # in ~/.zshrc", f.home().join("bin").display())) && out.stdout.contains("ccache     not on PATH: C and C++ objects are cached in ") && !out.stdout.contains("brew install"));
    f.setup();
    let complete = f.complete_path();
    let quiet = f.forge(&["setup", "--backend", plugin.to_str().unwrap()], &[("PATH", &complete)]);
    assert!(f.forge(&["setup", "--backend", plugin.to_str().unwrap()], &[("RUSTUP_TOOLCHAIN", "nightly")]).code == 0 && fs::read_to_string(f.marker()).unwrap() == marker && !quiet.stdout.contains("export PATH") && !quiet.stdout.contains("not on PATH"));
    let nightly = f.tc_dir("nightly");
    fs::remove_dir_all(&nightly).unwrap();
    fs::rename(f.tc_dir(PINNED), &nightly).unwrap();
    f.0.write(nightly.join("lib/rustlib/multirust-channel-manifest.toml"), "manifest-version = \"2\"\ndate = \"2026-11-13\"\n");
    assert!(f.setup().stdout.contains("rustup toolchain install nightly-2026-11-13") && fs::read_to_string(f.marker()).unwrap() == marker);
    fs::remove_dir_all(&nightly).unwrap();
    f.toolchain("nightly", "6181cc4f0", "8899aabbccddeeff");
    let miss = f.forge(&["setup", "--backend", f.root().join(PLUGIN).to_str().unwrap()], &[]);
    assert!(miss.code == 1 && miss.stderr.contains("a rustc that is not installed (rustc_driver-0011223344556677)") && fs::read_to_string(f.marker()).unwrap() == marker);

    // 2. Sibling plugin next to forge installs & loses to installed copy; unmarked top plugin preserved.
    let f = Fixture::new("sibling");
    let sibling = f.exe().with_file_name(PLUGIN);
    fs::copy(f.root().join(PLUGIN), &sibling).unwrap();
    assert!(f.forge(&["setup"], &[]).code == 0 && fs::read(f.installed()).unwrap() == fs::read(&sibling).unwrap());
    fs::write(&sibling, stand_in("deadbeefdeadbeef", "")).unwrap();
    assert!(line(&f.doctor(&[]), "pass", "plugin").contains("built for this rustc"));

    let f = Fixture::new("unmarked-top");
    let b = f.home().join("backend");
    mkdir_700(&b);
    let (top, stable_bytes) = (b.join(PLUGIN), stand_in("1122334455667788", ""));
    fs::write(&top, &stable_bytes).unwrap();
    f.setup();
    assert!(fs::read_to_string(&top).unwrap() == stable_bytes && b.join(PINNED).join(PLUGIN).is_file() && b.join(PINNED).join(PLUGIN).with_extension("rustc-version").is_file());

    // 3. Slot listing dedup (no FORGE_HOME, competing plugins, with FORGE_HOME) and nothing-to-install errors.
    let (other, fresh) = (other_host(), stand_in("0011223344556677", "new"));
    let foreign_name = format!("{PINNED}-{other}");
    let f = Fixture::new("slots");
    f.toolchain_for(other, &f.root().join("rustup/toolchains").join(&foreign_name), "8eb778d04", "ffeeddccbbaa9988");
    let home = f.root().join("user");
    let (top, slot) = (home.join(".forge/backend").join(PLUGIN), home.join(".forge/backend").join(PINNED).join(PLUGIN));
    write_marked(&slot, "0011223344556677", "", HOST, PINNED);
    write_marked(&top, "ffeeddccbbaa9988", "", other, &foreign_name);
    fs::write(f.exe().with_file_name(PLUGIN), &fresh).unwrap();
    let stdout = f.setup_no_forge_home(&home);
    assert!(listed(&stdout, &top) == 1 && listed(&stdout, &slot) == 1 && !stdout.contains("another machine") && fs::read_to_string(&top).unwrap() == fresh && fs::read_to_string(top.with_extension("rustc-version")).unwrap().contains(&format!("host: {HOST}\n")));

    let f2 = Fixture::new("two-new");
    let (home2, fresh2, bundled) = (f2.root().join("user"), stand_in("0011223344556677", "next to forge"), f2.root().join("backend").join(PLUGIN));
    fs::write(f2.exe().with_file_name(PLUGIN), &fresh2).unwrap();
    write_plugin(&bundled, "0011223344556677", "bundled");
    let (s2, top2) = (f2.setup_no_forge_home(&home2), home2.join(".forge/backend").join(PLUGIN));
    assert!(fs::read_to_string(&top2).unwrap() == fresh2 && listed(&s2, &top2) == 1 && s2.contains(&format!("backend    {} (skipped: ", bundled.canonicalize().unwrap().display())));

    let f3 = Fixture::new("fh-order");
    f3.setup();
    fs::write(f3.exe().with_file_name(PLUGIN), &fresh).unwrap();
    let (o3, top3) = (f3.forge(&["setup"], &[]), f3.installed());
    assert!(o3.code == 0 && listed(&o3.stdout, &top3) == 1 && fs::read_to_string(&top3).unwrap() == fresh && fs::read_to_string(f3.marker()).unwrap().contains(&format!("host: {HOST}\n")));

    let f4 = Fixture::new("nothing");
    let (top4, gone) = (f4.installed(), f4.home().join("backend/gone").join(PLUGIN));
    write_marked(&top4, "ffeeddccbbaa9988", "", other, &foreign_name);
    write_plugin(&gone, "9999999999999999", "");
    let o = f4.forge(&["setup"], &[]);
    assert!(o.code == 1 && o.stderr.contains("was built for another machine") && o.stderr.contains("rustc that is not installed"));
    fs::remove_dir_all(gone.parent().unwrap()).unwrap();
    let o = f4.forge(&["setup"], &[]);
    assert!(o.code == 1 && o.stderr.contains(&format!("{} was built for another machine", top4.display())) && !o.stderr.contains("not installed") && !o.stderr.contains("no Rust toolchain"));

    // 4. Foreign-host plugin in top vs per-toolchain slot vs sibling next to forge.
    let f5 = Fixture::new("foreign");
    f5.toolchain_for(other, &f5.root().join("rustup/toolchains").join(&foreign_name), "8eb778d04", "ffeeddccbbaa9988");
    f5.setup();
    let (top5, slot5) = (f5.installed(), f5.home().join("backend").join(PINNED).join(PLUGIN));
    fs::create_dir_all(slot5.parent().unwrap()).unwrap();
    fs::rename(&top5, &slot5).unwrap();
    fs::rename(f5.marker(), slot5.with_extension("rustc-version")).unwrap();
    write_marked(&top5, "ffeeddccbbaa9988", "", other, &foreign_name);
    let (d5, b5) = (f5.doctor(&[]), f5.build(&[]));
    assert!(d5.code == 0 && line(&d5, "pass", "toolchain").contains(&format!("{PINNED} (pinned by `forge setup`)")) && line(&d5, "warn", "plugin").contains(&slot5.display().to_string()) && line(&d5, "warn", "plugin").contains("is for another machine") && d5.stdout.contains(&format!("rm {} ", top5.display())) && b5.code == 0 && warnings(&b5).is_empty() && b5.stdout.contains(&format!("backend={}", slot5.display())));
    f5.setup();
    assert!(fs::read_to_string(f5.marker()).unwrap().contains(&format!("host: {HOST}\n")) && f5.doctor(&[]).code == 0);

    let f6 = Fixture::new("foreign-sibling");
    f6.setup();
    let sib = f6.exe().with_file_name(PLUGIN);
    let sib_m = sib.with_extension("rustc-version");
    write_marked(&sib, "ffeeddccbbaa9988", "", other, &foreign_name);
    let d6 = f6.doctor(&[]);
    assert!(d6.code == 0 && line(&d6, "warn", "plugin").contains(&sib.display().to_string()) && !d6.stdout.contains("rm -r") && d6.stdout.contains(&format!("rm {} {}", sib.display(), sib_m.display())));
    fs::remove_file(f6.marker()).unwrap();
    let unm = f6.doctor(&[]);
    assert!(unm.code == 0 && line(&unm, "warn", "plugin").contains("has no marker") && unm.stdout.contains("forge setup"));
    f6.setup();
    for p in [&sib, &sib_m] { fs::remove_file(p).unwrap(); }
    let sdir = f6.home().join("backend").join(&foreign_name);
    write_marked(&sdir.join(PLUGIN), "ffeeddccbbaa9988", "", other, &foreign_name);
    let sd = f6.doctor(&[]);
    assert!(sd.code == 0 && line(&sd, "warn", "plugin").contains("is for another machine") && sd.stdout.contains(&format!("rm -r {}", sdir.display())));
}

#[test]
fn toolchain_precedence_notices_launcher_and_broken_hosts() {
    let f = Fixture::new("tc-rules");
    f.setup();
    let (plugin, def) = (f.installed(), f.build(&[]));

    // 1. Newer nightly does not disable plugin; check uses same rustc; explicit overrides; old marker works.
    assert!(def.stdout.contains(&format!("toolchain={PINNED}-{HOST} backend={} ", plugin.display())) && !def.stderr.contains("LLVM") && f.forge(&["check", "--no-store"], &[]).stdout.contains(&format!("toolchain={PINNED}-")) && f.build(&[("RUSTUP_TOOLCHAIN", "stable")]).stdout.contains(&format!("toolchain={PINNED}-")));
    let overrides: &[(&[&str], &[(&str, &str)])] = &[(&["+nightly", "build", "--no-store"], &[]), (&["build", "--no-store"], &[("RUSTUP_TOOLCHAIN", "nightly")])];
    for &(args, env) in overrides { assert!(f.forge(args, env).stdout.contains(&format!("toolchain=nightly-{HOST} backend= "))); }
    let orig_m = fs::read_to_string(f.marker()).unwrap();
    fs::write(f.marker(), orig_m.replace(&format!("toolchain: {PINNED}\n"), "")).unwrap();
    assert!(f.build(&[]).stdout.contains(&format!("toolchain={PINNED}-")));
    fs::write(f.marker(), &orig_m).unwrap();

    // 2. External rustc launcher resolves via `--print sysroot`; different vs matching pass-through cargo notices.
    let (tc, launcher) = (f.tc_dir(PINNED), f.root().join("launcher/rustc"));
    fake_script(&launcher, &format!("[ \"$1 $2\" = '--print sysroot' ] && echo '{0}' && exit 0\nexec '{0}/bin/rustc' \"$@\"", tc.display()));
    let tc_cargo = tc.join("bin/cargo");
    let lenv = [("FORGE_CARGO", tc_cargo.to_str().unwrap()), ("FORGE_RUSTC", launcher.to_str().unwrap())];
    let lo = f.build(&lenv);
    assert!(warnings(&lo).is_empty() && lo.stdout.contains(&format!("backend={} ", plugin.display())) && f.doctor(&lenv).code == 0);

    let pt = f.root().join("cargo-home/bin/cargo");
    fake_script(&pt, "echo 'pass-through clean'; exit 0");
    let notice = format!("forge: compiling commands use {}; pass-through commands use {}", tc_cargo.display(), pt.display());
    for args in [&["build", "--no-store"][..], &["clean"]] { assert_eq!(f.forge(args, &[]).stderr.matches(&notice).count(), 1); }
    for args in [&["build", "--no-store", "--quiet"][..], &["clean", "--quiet"]] { assert!(!f.forge(args, &[]).stderr.contains(&notice)); }
    fs::remove_file(&pt).unwrap();
    fs::hard_link(&tc_cargo, &pt).unwrap();
    for args in [&["build", "--no-store"][..], &["clean"]] { assert!(!f.forge(args, &[]).stderr.contains("compiling commands use")); }
    fs::remove_file(&pt).unwrap();

    // 3. `+toolchain` doctor & broken cargo/rustc & wrong host diagnostics.
    let plus_p = format!("+{PINNED}");
    let (d1, d2, d3) = (f.forge(&[&plus_p, "doctor"], &[("RUSTUP_TOOLCHAIN", "nightly")]), f.forge(&["+nightly", "doctor"], &[("RUSTUP_TOOLCHAIN", PINNED)]), f.forge(&["+does-not-exist", "doctor"], &[]));
    assert!(d1.code == 0 && line(&d1, "pass", "toolchain").contains(&format!("{PINNED} (+toolchain)")) && line(&d1, "pass", "plugin").contains("built for this rustc") && d1.stderr.is_empty());
    assert!(d2.code == 1 && line(&d2, "pass", "toolchain").contains("nightly (+toolchain)") && line(&d2, "FAIL", "plugin").contains("built for") && d2.stdout.contains("+toolchain, RUSTUP_TOOLCHAIN, FORGE_CARGO"));
    assert!(d3.code == 1 && line(&d3, "FAIL", "toolchain").contains("toolchain `does-not-exist` not found") && d3.stderr.is_empty() && f.forge(&[&plus_p, "doctor", "--json"], &[]).code == 2 && f.forge(&[&plus_p, "build", "--no-store"], &[("RUSTUP_TOOLCHAIN", "nightly")]).stdout.contains(&format!("toolchain={PINNED}-{HOST} ")));

    let cargo_text = fs::read_to_string(&tc_cargo).unwrap();
    let check_unusable = |tool: &str| {
        let o = f.build(&[]);
        broken(&o, "built for");
        assert!(o.stdout.contains(&format!("toolchain=nightly-{HOST} ")) && f.build(&[("RUSTUP_TOOLCHAIN", PINNED)]).code == 101 && line(&f.doctor(&[]), "FAIL", "toolchain").contains(&format!("the pinned {PINNED} has no working {tool}")) && line(&f.doctor(&[("RUSTUP_TOOLCHAIN", PINNED)]), "FAIL", "toolchain").contains(&format!("toolchain `{PINNED}` has no working {tool}")) && line(&f.doctor(&[("FORGE_CARGO", tc_cargo.to_str().unwrap())]), "FAIL", "toolchain").contains("do not point to a working toolchain") && line(&f.forge(&["+nightly", "doctor"], &[]), "pass", "toolchain").contains("nightly (+toolchain)") && line(&f.forge(&[&plus_p, "doctor"], &[]), "FAIL", "toolchain").contains(&format!("toolchain `{PINNED}` has no working {tool}")));
    };
    fs::remove_file(&tc_cargo).unwrap();
    check_unusable("cargo");
    fs::write(&tc_cargo, &cargo_text).unwrap();
    fs::set_permissions(&tc_cargo, fs::Permissions::from_mode(0o644)).unwrap();
    check_unusable("cargo");
    for body in ["echo 'cargo 1.102.0-nightly'; exit 1", "echo hello"] { fake_script(&tc_cargo, body); check_unusable("cargo"); }
    write_executable(&tc_cargo, &cargo_text);
    assert_eq!(f.doctor(&[]).code, 0);
    let tc_rustc = tc.join("bin/rustc");
    let rustc_text = fs::read_to_string(&tc_rustc).unwrap();
    fs::remove_file(&tc_rustc).unwrap();
    check_unusable("rustc");
    write_executable(&tc_rustc, &rustc_text);

    for host in ["aarch64-apple-darwin", "x86_64-apple-darwin", "aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu"].into_iter().filter(|&h| h != HOST) {
        let name = format!("nightly-2026-11-13-{host}");
        let dir = f.root().join("rustup/toolchains").join(&name);
        f.toolchain_for(host, &dir, "8eb778d04", "0011223344556677");
        let (env, want) = ([("RUSTUP_TOOLCHAIN", name.as_str())], format!("requires a {HOST} host (host is {host})"));
        let o = f.build(&env);
        assert!(line(&f.doctor(&env), "FAIL", "toolchain").contains(&want) && o.code == 0 && warnings(&o).is_empty() && o.stdout.contains(" backend= ") && o.stderr.contains(&want));
        fs::remove_dir_all(&dir).unwrap();
    }

    // 4. Selection precedence: FORGE_CARGO > +toolchain > RUSTUP_TOOLCHAIN > pinned > nightly; wrong-host pinned warns.
    for (n, c) in [("nightly-2026-11-20", "aaaaaaaaa"), ("nightly-2026-11-21", "bbbbbbbbb"), ("nightly-2026-11-22", "ccccccccc")] { f.toolchain(n, c, &c.repeat(2)[..16]); }
    let c20 = f.tc_dir("nightly-2026-11-20").join("bin/cargo");
    let (fc, arg, var) = (("FORGE_CARGO", c20.to_str().unwrap()), "+nightly-2026-11-21", ("RUSTUP_TOOLCHAIN", "nightly-2026-11-22"));
    let prec_cases: &[(&[&str], &[(&str, &str)], &str)] = &[
        (&[arg], &[fc, var], "nightly-2026-11-20"), (&[arg], &[var], "nightly-2026-11-21"), (&[], &[var], "nightly-2026-11-22"),
        (&[], &[], PINNED), (&[], &[fc, var], "nightly-2026-11-20"), (&[arg], &[fc], "nightly-2026-11-20"),
    ];
    for &(args, env, want) in prec_cases {
        let out = f.forge(&[args, &["build", "--no-store"]].concat(), env);
        assert!(out.code == 0 && out.stdout.starts_with(&format!("cargo={} toolchain={want}-{HOST} ", f.tc_dir(want).join("bin/cargo").display())), "{}", out.stdout);
    }
    let other_linux = if HOST == "x86_64-unknown-linux-gnu" { "aarch64-unknown-linux-gnu" } else { "x86_64-unknown-linux-gnu" };
    f.toolchain_for(other_linux, &f.tc_dir(PINNED), "8eb778d04", "0011223344556677");
    broken(&f.build(&[]), &format!("requires a {HOST} host"));
    for n in ["nightly-2026-11-20", "nightly-2026-11-21", "nightly-2026-11-22"] { fs::remove_dir_all(f.tc_dir(n)).unwrap(); }
    fs::remove_dir_all(f.tc_dir(PINNED)).unwrap();
    assert!(f.build(&[]).stdout.contains(&format!("toolchain=nightly-{HOST} ")));
}

#[test]
fn doctor_diagnostics_and_forge_backend_layouts() {
    let f = Fixture::new("doctor");
    let proj = f.root().join("project");
    let miss = f.doctor(&[]);
    assert!(miss.code == 1 && line(&miss, "FAIL", "plugin").contains("not installed") && line(&miss, "FAIL", "plugin").contains("FORGE_HOME") && line(&miss, "FAIL", "plugin").contains("FORGE_STORE") && miss.stdout.contains("Forge is broken: 1 failed"));
    broken(&f.forge(&["build", "--no-store"], &[]), "the Forge plugin is missing under FORGE_HOME (use FORGE_STORE to move only the build store)");

    // Complete healthy install.
    f.setup();
    let ok = f.doctor(&[]);
    assert!(ok.code == 0 && ok.stdout.ends_with("Forge works (0 warnings).\n") && line(&ok, "pass", "host").contains(&format!("{HOST}: ")) && line(&ok, "pass", "host").ends_with(PLUGIN) && line(&ok, "pass", "toolchain").contains(&format!("{PINNED} (pinned by `forge setup`): rustc 1.102.0-nightly (8eb778d04)")) && line(&ok, "pass", "plugin").contains("built for this rustc") && line(&ok, "pass", "store").contains(&format!("{}: 0 units", f.home().join("store").display())));
    line(&ok, "pass", "PATH");
    line(&ok, "pass", "ccache");
    if HOST.contains("-linux-") { assert!(line(&ok, "pass", "host").contains("native Linux host")); line(&ok, "pass", "linker"); }
    set_tc_pin(&proj, Some(PINNED));
    line(&f.doctor(&[]), "pass", "project");
    set_tc_pin(&proj, Some("1.90"));
    assert!(line(&f.doctor(&[]), "warn", "project").contains(&format!("asks for 1.90; `forge` builds with {PINNED}")));
    set_tc_pin(&proj, None);
    assert_eq!(f.forge(&["doctor", "--fix"], &[]).code, 2);
    if cfg!(target_os = "macos") {
        let r = f.doctor(&[("__FORGE_ROSETTA", "1")]);
        assert!(r.code == 0 && line(&r, "warn", "host").contains(&format!("{HOST} under Rosetta")) && r.stdout.contains("rustup set default-host aarch64-apple-darwin"));
    }

    // Warnings: missing PATH/ccache, native-cache toggles, shadowing forge, renamed tc, missing marker.
    let _ = fs::remove_file(f.root().join("path/ccache"));
    let (warn, built_in) = (f.forge(&["doctor"], &[]), f.home().join("native-cache").display().to_string());
    assert!(warn.code == 0 && line(&warn, "warn", "PATH").contains("is not on PATH") && warn.stdout.contains("export PATH=") && warn.stdout.ends_with("Forge works (1 warning).\n") && line(&warn, "pass", "ccache").contains("not on PATH") && line(&warn, "pass", "ccache").ends_with(&built_in));
    assert!(line(&f.doctor(&[("FORGE_NATIVE_CACHE", "1")]), "pass", "ccache").ends_with(&built_in) && line(&f.forge(&["doctor"], &[("FORGE_NATIVE_CACHE", "0")]), "pass", "ccache").contains("off"));
    let other_forge = f.root().join("path/forge");
    fake_script(&other_forge, "exit 0");
    assert!(line(&f.forge(&["doctor"], &[]), "warn", "PATH").contains(&format!("`forge` is {}, not ", other_forge.display())));
    fs::remove_file(&other_forge).unwrap();
    let (pinned, custom) = (f.tc_dir(PINNED), f.tc_dir("custom"));
    fs::rename(&pinned, &custom).unwrap();
    assert!(line(&f.doctor(&[]), "warn", "toolchain").contains(&format!("custom (the one the plugin links against): rustc 1.102.0-nightly (8eb778d04); the pinned {PINNED} is not installed")));
    fs::rename(&custom, &pinned).unwrap();
    let saved_m = fs::read_to_string(f.marker()).unwrap();
    fs::remove_file(f.marker()).unwrap();
    assert!(line(&f.doctor(&[]), "warn", "plugin").contains("has no marker"));
    fs::write(f.marker(), &saved_m).unwrap();

    // FORGE_BACKEND flat dir, multi-toolchain dir, and empty dir.
    let bytes = fs::read(f.installed()).unwrap();
    let (flat, multi, empty) = (f.root().join("flat-b"), f.root().join("multi-b"), f.root().join("empty-b"));
    for d in [&flat, &multi, &multi.join(PINNED), &multi.join("1.99.1"), &empty] { mkdir_700(d); }
    for p in [flat.join(PLUGIN), multi.join(PINNED).join(PLUGIN)] { fs::write(&p, &bytes).unwrap(); fs::write(p.with_extension("rustc-version"), &saved_m).unwrap(); }
    fs::write(multi.join("1.99.1").join(PLUGIN), b"\0@rpath/librustc_driver-0011223344556677.dylib\0").unwrap();
    for (dir, want) in [(&flat, flat.join(PLUGIN)), (&multi, multi.join(PINNED).join(PLUGIN))] {
        let env = [("FORGE_BACKEND", dir.to_str().unwrap())];
        let (d, b, c) = (f.doctor(&env), f.build(&env), want.canonicalize().unwrap());
        assert!(d.code == 0 && line(&d, "pass", "plugin").contains(&want.display().to_string()) && b.code == 0 && warnings(&b).is_empty() && b.stdout.contains(&format!("backend={} ", c.display())) && b.stdout.contains(&format!("-Zcodegen-backend={}", c.display())));
    }
    let (e_want, e_env) = (format!("FORGE_BACKEND: no {PLUGIN} found in {}", empty.display()), [("FORGE_BACKEND", empty.to_str().unwrap())]);
    assert!(line(&f.doctor(&e_env), "FAIL", "plugin").contains(&e_want) && f.forge(&["build", "--no-store", "--no-llvm-fallback"], &e_env).code == 101 && f.forge(&["setup"], &e_env).stderr.contains(&e_want));
    broken(&f.build(&e_env), &e_want);

    // Failures: bad FORGE_BACKEND, mismatching rustc, missing pinned tc, replaced plugin, unwritable store, no tc.
    assert!(line(&f.doctor(&[("FORGE_BACKEND", "/nowhere")]), "FAIL", "plugin").contains("FORGE_BACKEND: /nowhere is not a file"));
    let mm = f.doctor(&[("RUSTUP_TOOLCHAIN", "nightly")]);
    assert!(mm.code == 1 && line(&mm, "pass", "toolchain").contains("nightly (RUSTUP_TOOLCHAIN)") && line(&mm, "FAIL", "plugin").contains("not `rustc 1.102.0-nightly (6181cc4f0)`"));
    fs::rename(&pinned, f.root().join("away")).unwrap();
    let away = f.doctor(&[]);
    assert!(away.code == 1 && line(&away, "FAIL", "plugin").contains("built for") && line(&away, "warn", "toolchain").contains("nightly (floating)") && away.stdout.contains("rustup toolchain install nightly-2026-11-13"));
    fs::rename(f.root().join("away"), &pinned).unwrap();
    fs::write(f.installed(), "rustc_driver-8899aabbccddeeff").unwrap();
    let sw = f.doctor(&[]);
    assert!(sw.code == 1 && line(&sw, "FAIL", "plugin").contains("links against another rustc than its marker says") && sw.stdout.contains("\n                 forge setup\n"));
    for args in [&["build", "--no-store"][..], &["-q", "test", "--no-store"]] { broken(&f.forge(args, &[]), "links against another rustc than its marker says"); }
    f.setup();
    f.0.write("file", "");
    assert!(warnings(&f.build(&[])).is_empty() && line(&f.doctor(&[("FORGE_STORE", f.root().join("file").to_str().unwrap())]), "FAIL", "store").contains("cannot write"));
    fs::remove_dir_all(f.root().join("rustup")).unwrap();
    assert!(line(&f.doctor(&[("CARGO_HOME", f.root().join("cargo-home").to_str().unwrap())]), "FAIL", "toolchain").contains("no Rust toolchain found"));
}

#[test]
fn stable_multi_toolchain_bootstrap_and_store_hit() {
    // 1. Stable-only with scoped RUSTC_BOOTSTRAP=1 (unset on cargo/build.rs/--print/LLVM proc-macro).
    let f = Fixture::new("stable-only");
    fs::remove_dir_all(f.root().join("rustup/toolchains")).unwrap();
    let p100 = f.root().join("p100").join(PLUGIN);
    write_plugin(&p100, "1122334455667788", "");
    f.bootstrap_tc(&f.tc_dir("1.100.1"), "1.100.1", "20ddd0171", "1122334455667788", "echo \"build_rs bootstrap=${RUSTC_BOOTSTRAP:-unset} rustc=$($RUSTC --version)\"\n\"$RUSTC_WRAPPER\" \"$RUSTC\" --print cfg\n\"$RUSTC_WRAPPER\" \"$RUSTC\" --crate-name pm --edition=2021 src/lib.rs --crate-type proc-macro --emit=link -C metadata=1 --out-dir \"$PWD/target\"");
    assert!(f.forge(&["setup", "--backend", p100.to_str().unwrap()], &[]).stdout.contains("toolchain  1.100.1\n") && f.doctor(&[]).stdout.ends_with("Forge works (0 warnings).\n"));
    let backend = format!("-Zcodegen-backend={}", f.home().join("backend").join(PLUGIN).display());
    let host_macros = cfg!(any(target_os = "macos", all(target_os = "linux", target_env = "gnu")));
    for no_hm in [true, false] {
        let b = f.forge(if no_hm { &["build", "--no-store", "--no-host-macros"] } else { &["build", "--no-store"] }, &[]);
        let (pm, demo) = (b.stdout.lines().find(|l| l.contains("--crate-name pm ")).unwrap_or_default(), b.stdout.lines().find(|l| l.contains("--crate-name demo ")).unwrap_or_default());
        assert!(b.code == 0 && warnings(&b).is_empty() && b.stdout.contains(&format!("bootstrap=unset toolchain=1.100.1-{HOST}")) && b.stdout.contains("build_rs bootstrap=unset rustc=rustc 1.100.1") && b.stdout.contains("rustc bootstrap=unset --print cfg"));
        assert_eq!(pm.starts_with("rustc bootstrap=1 ") && pm.contains(&backend), !no_hm && host_macros, "{pm}");
        assert!(demo.starts_with("rustc bootstrap=1 ") && demo.contains(&backend), "{demo}");
    }

    // 2. Multi-toolchain (`1.100.1` + `1.99.1` + `nightly`) automatic selection & RUSTC_BOOTSTRAP=-1 fallback.
    let f = Fixture::new("multi-tc");
    let proj = f.root().join("project");
    let (p100, p99) = (f.root().join("p100").join(PLUGIN), f.root().join("p99").join(PLUGIN));
    write_plugin(&p100, "1122334455667788", "");
    write_plugin(&p99, "9988776655443322", "");
    for (n, rel, c, d) in [("1.100.1", "1.100.1", "20ddd0171", "1122334455667788"), ("1.99.1", "1.99.1", "58cf8f9c3", "9988776655443322"), (PINNED, "1.102.0-nightly", "8eb778d04", "0011223344556677")] {
        f.bootstrap_tc(&f.tc_dir(n), rel, c, d, "");
    }
    assert_eq!(f.forge(&["setup", "--backend", p100.to_str().unwrap(), "--backend", p99.to_str().unwrap(), "--backend", f.root().join(PLUGIN).to_str().unwrap()], &[]).code, 0);
    let (s100, s99, sn) = (f.home().join("backend").join(PLUGIN), f.home().join("backend/1.99.1").join(PLUGIN), f.home().join("backend").join(PINNED).join(PLUGIN));
    assert!(s100.is_file() && s99.is_file() && sn.is_file());
    let plus_p = format!("+{PINNED}");
    let multi_cases: &[(Option<&str>, &[&str], &[(&str, &str)], &str, &PathBuf, &str)] = &[
        (None, &["build", "--no-store"], &[], "1.100.1", &s100, "1"),
        (Some("1.99.1"), &["build", "--no-store"], &[], "1.99.1", &s99, "1"),
        (None, &["build", "--no-store"], &[("RUSTUP_TOOLCHAIN", "1.99.1")], "1.99.1", &s99, "1"),
        (None, &["+1.99.1", "build", "--no-store"], &[], "1.99.1", &s99, "1"),
        (Some(PINNED), &["build", "--no-store"], &[], PINNED, &sn, "unset"),
        (None, &[plus_p.as_str(), "build", "--no-store"], &[], PINNED, &sn, "unset"),
    ];
    for &(pin, args, env, tc, slot, boot) in multi_cases {
        set_tc_pin(&proj, pin);
        let b = f.forge(args, env);
        assert!(b.code == 0 && warnings(&b).is_empty() && b.stdout.contains(&format!("toolchain={tc}-{HOST}")) && b.stdout.contains(&format!("backend={}", slot.display())) && b.stdout.contains(&format!("rustc bootstrap={boot} --crate-name demo ")) && b.stdout.contains(&format!("-Zcodegen-backend={}", slot.display())), "{args:?}: {}", b.stdout);
    }
    set_tc_pin(&proj, Some("1.99.1"));
    let doc = f.doctor(&[]);
    assert!(doc.code == 0 && line(&doc, "pass", "toolchain").contains("1.99.1") && line(&doc, "pass", "plugin").contains("1.100.1") && line(&doc, "pass", "plugin").contains(PINNED));
    set_tc_pin(&proj, None);
    fs::remove_dir_all(f.tc_dir(PINNED)).unwrap();
    let re = f.forge(&["setup"], &[]);
    assert!(re.code == 0 && re.stdout.contains("toolchain  1.100.1\n") && re.stdout.contains("skipped") && f.doctor(&[]).stdout.ends_with("Forge works (0 warnings).\n"));

    // 3. RUSTC_BOOTSTRAP=-1 fallback (env and cargo-injected) + default store ingest & cache hit.
    let f = Fixture::new("boot-and-store");
    f.setup();
    let b1 = f.forge(&["build", "--no-store"], &[("RUSTC_BOOTSTRAP", "-1")]);
    assert!(b1.code == 0 && warnings(&b1).is_empty() && b1.stderr.contains("RUSTC_BOOTSTRAP=-1 disables -Zcodegen-backend") && !b1.stdout.contains("-Zcodegen-backend=") && !b1.stdout.contains("-Zthreads="));
    fake_script(&f.tc_dir(PINNED).join("bin/cargo"), "if [ \"$1\" = -vV ]; then echo 'cargo 1.102.0-nightly'; exit 0; fi\nexport RUSTC_BOOTSTRAP=-1\nexec \"$RUSTC_WRAPPER\" \"$RUSTC\" --crate-name demo --edition=2021 src/lib.rs --crate-type lib --emit=link -C metadata=0 --out-dir \"$PWD/target\"");
    let b2 = f.forge(&["build", "--no-store"], &[]);
    assert!(b2.code == 0 && warnings(&b2).is_empty() && !b2.stdout.contains("-Zcodegen-backend=") && !b2.stdout.contains("-Zthreads="));

    let f = Fixture::new("stable-store");
    fs::remove_dir_all(f.root().join("rustup/toolchains")).unwrap();
    let (plugin, dir, log) = (f.root().join("p").join(PLUGIN), f.tc_dir("1.100.1"), f.root().join("runs.log"));
    write_plugin(&plugin, "1122334455667788", "");
    fake_script(&dir.join("bin/rustc"), &format!("if [ \"$1\" = -vV ]; then printf 'rustc 1.100.1 (20ddd0171 2026-11-25)\\ncommit-hash: 20ddd0171\\nhost: {HOST}\\nrelease: 1.100.1\\n'; exit 0; fi\ncase \" $* \" in *' --crate-name=forge_threads_probe '*) exit 0;; esac\necho run >> '{}'\nout=''; p=''; for a in \"$@\"; do [ \"$p\" = --out-dir ] && out=\"$a\"; p=\"$a\"; done\nprintf 'compiled-1.100.1' > \"$out/libdemo.rlib\"\nprintf '%s/libdemo.rlib: src/lib.rs\\n' \"$out\" > \"$out/demo.d\"\necho \"rustc bootstrap=${{RUSTC_BOOTSTRAP:-unset}} $*\"", log.display()));
    fake_script(&dir.join("bin/cargo"), "if [ \"$1\" = -vV ]; then echo 'cargo 1.100.1'; exit 0; fi\nmkdir -p \"$PWD/target/debug/deps\"\nprintf 'Signature: 8a477f597d28d172789f06886806bc55\\n' > \"$PWD/target/CACHEDIR.TAG\"\nexec \"$RUSTC_WRAPPER\" \"$RUSTC\" --crate-name demo --edition=2021 src/lib.rs --crate-type lib --emit=dep-info,link -C metadata=0 --out-dir \"$PWD/target/debug/deps\"");
    f.0.write(dir.join("lib").join(format!("librustc_driver-1122334455667788.{DLL}")), "");
    assert_eq!(f.forge(&["setup", "--backend", plugin.to_str().unwrap()], &[]).code, 0);
    let art = f.root().join("project/target/debug/deps/libdemo.rlib");
    let first = f.forge(&["build"], &[]);
    assert!(first.code == 0 && warnings(&first).is_empty() && first.stdout.contains("rustc bootstrap=1 --crate-name demo ") && first.stderr.contains("0 units from the store, 1 compiled (1 added to the store)") && fs::read_to_string(&log).unwrap().lines().count() == 1 && fs::read_to_string(&art).unwrap() == "compiled-1.100.1");
    fs::remove_dir_all(f.root().join("project/target/debug/deps")).unwrap();
    let second = f.forge(&["build"], &[]);
    assert!(second.code == 0 && warnings(&second).is_empty() && fs::read_to_string(&log).unwrap().lines().count() == 1 && second.stderr.contains("1 unit from the store") && second.stderr.contains("0 compiled (0 added to the store)") && fs::read_to_string(&art).unwrap() == "compiled-1.100.1");
}

#[test]
fn offline_self_update_and_no_rustup_toolchains() {
    let f = Fixture::new("offline-su");
    let canary = f.root().join("net");
    for tool in ["curl", "rustup"] { fake_script(&f.root().join("path").join(tool), &format!("echo {tool} >> '{}'\nexit 99", canary.display())); }
    for args in [&["self-update"][..], &["self-update", "--check"], &["self-update", "--nightly"], &["self-update", "--version", "v0.1.5"]] {
        let o = f.forge(args, &[("FORGE_OFFLINE", "1")]);
        assert!(o.code == 1 && o.stderr.contains("FORGE_OFFLINE"));
    }
    assert!(!canary.exists() && f.forge(&["self-update", "--help"], &[("FORGE_OFFLINE", "1")]).code == 0);

    // No-rustup system toolchains (`1.100.1` and `1.99.1`): FORGE_BACKEND, +ver, unpacked 3-plugin backend, RUSTC/CARGO env.
    let f = Fixture::new("no-rustup");
    fs::remove_dir_all(f.root().join("rustup")).unwrap();
    let (s100, s99, p100, p_dir, proj) = (f.root().join("sys100"), f.root().join("sys99"), f.root().join("rel").join(PLUGIN), f.root().join("path"), f.root().join("project"));
    f.bootstrap_tc(&s100, "1.100.1", "20ddd0171", "1122334455667788", "");
    f.bootstrap_tc(&s99, "1.99.1", "58cf8f9c3", "9988776655443322", "");
    write_plugin(&p100, "1122334455667788", "");
    let path100 = format!("{}:{}", s100.join("bin").display(), p_dir.display());
    for args in [&["build", "--no-store"][..], &["+1.100.1", "test", "--no-store"]] {
        let o = f.forge(args, &[("PATH", &path100), ("FORGE_OFFLINE", "1"), ("FORGE_BACKEND", p100.to_str().unwrap())]);
        let tc_ok = args[0].starts_with('+') || o.stdout.contains("toolchain=unset ");
        assert!(o.code == 0 && warnings(&o).is_empty() && tc_ok && o.stdout.contains("net_offline=true") && o.stdout.contains(&format!("backend={}", p100.display())) && o.stdout.contains("rustc bootstrap=1 --crate-name demo "), "stdout={} stderr={}", o.stdout, o.stderr);
    }
    let hb = f.home().join("backend");
    for d in [f.home(), hb.clone(), hb.join("1.99.1"), hb.join(PINNED)] { mkdir_700(&d); }
    let slot99 = hb.join("1.99.1").join(PLUGIN);
    write_plugin(&hb.join(PLUGIN), "1122334455667788", "");
    write_plugin(&slot99, "9988776655443322", "");
    write_plugin(&hb.join(PINNED).join(PLUGIN), "0011223344556677", "");
    fake_script(&p_dir.join("ccache"), "exit 1");
    fake_script(&p_dir.join("cc"), "exit 0");
    for (sys, pin, slot) in [(&s99, Some("1.99.1"), &slot99), (&s100, None, &hb.join(PLUGIN))] {
        set_tc_pin(&proj, pin);
        let path = format!("{}:{}", sys.join("bin").display(), p_dir.display());
        let (b, s, d) = (f.forge(&["build", "--no-store"], &[("PATH", &path), ("FORGE_OFFLINE", "1")]), f.forge(&["setup"], &[("PATH", &path), ("FORGE_OFFLINE", "1")]), f.forge(&["doctor"], &[("PATH", &format!("{}:{path}", f.home().join("bin").display())), ("FORGE_OFFLINE", "1")]));
        assert!(b.code == 0 && warnings(&b).is_empty() && b.stdout.contains("net_offline=true") && b.stdout.contains(&format!("backend={}", slot.display())) && s.code == 0 && slot.with_extension("rustc-version").is_file() && s.stdout.contains("(not rustup's)") && s.stdout.contains("skipped: matching rustc not installed") && d.code == 0 && line(&d, "pass", "toolchain").contains("PATH / environment") && line(&d, "pass", "plugin").contains("built for this rustc"));
    }
    let env_only = f.forge(&["build", "--no-store"], &[("PATH", &p_dir.display().to_string()), ("FORGE_OFFLINE", "1"), ("RUSTC", s100.join("bin/rustc").to_str().unwrap()), ("CARGO", s100.join("bin/cargo").to_str().unwrap())]);
    assert!(env_only.code == 0 && warnings(&env_only).is_empty() && env_only.stdout.contains(&format!("backend={}", hb.join(PLUGIN).display())));
}

#[test]
fn lto_modes_and_directory_flag_context() {
    let f = Fixture::new("lto");
    f.setup();
    fake_script(&f.tc_dir(PINNED).join("bin/cargo"), "if [ \"$1\" = -vV ]; then echo 'cargo 1.97.0-nightly'; exit 0; fi\necho \"lto=${FORGE_LTO:-unset} rel_lto=${CARGO_PROFILE_RELEASE_LTO:-unset} dist_lto=${CARGO_PROFILE_DIST_LTO:-unset} test_lto=${CARGO_PROFILE_TEST_LTO:-unset} bench_lto=${CARGO_PROFILE_BENCH_LTO:-unset}\"");
    let set_p = |p: &str| f.0.write("project/Cargo.toml", format!("[package]\nname = \"demo\"\nversion = \"0.1.0\"\n{p}"));
    set_p("[profile.release]\nlto = \"off\"\n[profile.dist]\ninherits = \"release\"\n");
    let def = f.forge(&["build", "--release", "--no-store"], &[]);
    assert!(def.code == 0 && warnings(&def).iter().any(|w| w.starts_with("forge: warning: profile `release` sets lto = \"off\"") && w.contains("`lto = false`") && w.contains("FORGE_LTO=local")) && def.stdout.contains("lto=unset rel_lto=unset"));
    assert!(warnings(&f.forge(&["build", "--profile", "dist", "--no-store"], &[])).iter().any(|w| w.starts_with("forge: warning: profile `dist` sets")));
    let lto_cases: &[(&[&str], &[(&str, &str)], &str)] = &[
        (&["build", "--release", "--no-store"], &[("FORGE_LTO", "0")], "lto=0 rel_lto=unset"),
        (&["build", "--release", "--no-store"], &[("FORGE_LTO", "1")], "lto=1 rel_lto=false"),
        (&["build", "--release", "--no-store"], &[("FORGE_LTO", "auto")], "lto=auto rel_lto=false"),
        (&["build", "--release", "--no-store"], &[("FORGE_LTO", "local")], "lto=unset rel_lto=false"),
        (&["build", "--profile", "dist", "--no-store"], &[("FORGE_LTO", "local")], "lto=unset rel_lto=unset dist_lto=false"),
        (&["test", "--release", "--no-store"], &[("FORGE_LTO", "local")], "lto=unset rel_lto=false dist_lto=unset test_lto=false bench_lto=false"),
        (&["build", "--llvm", "--release", "--no-store"], &[("FORGE_LTO", "local")], "lto=unset rel_lto=unset"),
    ];
    for &(args, env, want) in lto_cases {
        let o = f.forge(args, env);
        assert!(o.code == 0 && warnings(&o).is_empty() && o.stdout.contains(want), "{args:?}: {}", o.stdout);
    }
    set_p("");
    assert_eq!(warnings(&f.forge(&["build", "--release", "--no-store"], &[("CARGO_PROFILE_RELEASE_LTO", "off")])).len(), 1);
    set_p("[profile.release]\nlto = false\n[profile.dev]\nlto = \"off\"\n");
    let no_warn: &[(&[&str], &[(&str, &str)])] = &[(&["build", "--release", "--no-store"], &[]), (&["build", "--no-store"], &[]), (&["build", "--release", "--no-store"], &[("CARGO_PROFILE_RELEASE_LTO", "off"), ("FORGE_LTO", "0")])];
    for &(a, e) in no_warn { assert!(warnings(&f.forge(a, e)).is_empty()); }

    // `-C` target project context (toolchain, profile, config, canonicalization, test --fast) & eager notes.
    let f = Fixture::new("dir-flag");
    f.setup();
    let (p100, sdir, proj, other) = (f.root().join("p100").join(PLUGIN), f.tc_dir("1.100.1"), f.root().join("project"), f.root().join("other"));
    write_plugin(&p100, "1122334455667788", "");
    fake_script(&sdir.join("bin/rustc"), &format!("if [ \"$1\" = -vV ]; then printf 'rustc 1.100.1 (20ddd0171 2026-11-25)\\ncommit-hash: 20ddd0171\\nhost: {HOST}\\nrelease: 1.100.1\\n'; exit 0; fi\necho \"rustc $*\""));
    fake_script(&sdir.join("bin/cargo"), "if [ \"$1\" = -vV ]; then echo 'cargo 1.100.1'; exit 0; fi\nprev=''; for a in \"$@\"; do [ \"$prev\" = get ] && { echo \"error: config value \\`$a\\` is not set\" >&2; exit 1; }; prev=$a; done\ncase \" $* \" in *\" metadata \"*) echo '{\"packages\":[]}'; exit 0;; esac\necho \"toolchain=$RUSTUP_TOOLCHAIN lto=${FORGE_LTO:-unset} rel_lto=${CARGO_PROFILE_RELEASE_LTO:-unset} unwind=${__FORGE_UNWIND:-unset} rustdocflags=${CARGO_ENCODED_RUSTDOCFLAGS:-unset}\"");
    f.0.write(sdir.join("lib").join(format!("librustc_driver-1122334455667788.{DLL}")), "");
    assert_eq!(f.forge(&["setup", "--backend", p100.to_str().unwrap()], &[]).code, 0);

    fs::create_dir_all(&other).unwrap();
    set_tc_pin(&proj, Some(PINNED));
    set_tc_pin(&other, Some("1.100.1"));
    f.0.write("other/Cargo.toml", "[package]\nname = \"other\"\nversion = \"0.1.0\"\n[profile.release]\npanic = \"abort\"\nlto = \"off\"\n");
    f.0.write("other/.cargo/config.toml", "[build]\nrustdocflags = [\"--cfg\", \"docsrs\"]\n");
    let b = f.forge(&["-Z", "unstable-options", "-C", "../other", "build", "--release", "--no-store"], &[]);
    assert!(b.code == 0 && b.stdout.contains(&format!("toolchain=1.100.1-{HOST}")) && b.stdout.contains("lto=unset") && b.stdout.contains("rel_lto=unset") && b.stdout.contains("unwind=unset"));
    f.0.write("project/nested/Cargo.toml", "[workspace]\n[profile.release]\nlto = true\n");
    f.0.write("project/Cargo.toml", "[package]\nname = \"caller\"\nversion = \"0.1.0\"\n[profile.release]\nlto = \"off\"\n");
    assert!(!f.forge(&["-Z", "unstable-options", "-C", "nested/..", "build", "--release", "--no-store"], &[]).stdout.contains("FORGE_LTO=1"));
    let t = f.forge(&["-Z", "unstable-options", "-C", "../other", "test", "--release", "--no-store"], &[]);
    assert!(t.code == 0 && t.stdout.contains("rustdocflags=unset") && t.stderr.contains("rustdocflags are set in a cargo config"));

    set_tc_pin(&proj, Some("1.100.1"));
    set_tc_pin(&other, Some(PINNED));
    let (tb, pc) = (f.root().join("other-test"), f.tc_dir(PINNED).join("bin/cargo"));
    fake_script(&tb, "case \"$*\" in \"--list --format terse\") echo 'checks_cargo: test'; exit 0;; \"--list --format terse --ignored\") exit 0;; esac\necho \"CARGO=$CARGO\"\ncase \"$CARGO\" in *nightly-2026-11-13*) exit 0;; *) exit 1;; esac");
    fake_script(&pc, &format!("if [ \"$1\" = -vV ]; then echo 'cargo 1.102.0-nightly'; exit 0; fi\nprev=''; for a in \"$@\"; do [ \"$prev\" = get ] && {{ echo \"error: config value \\`$a\\` is not set\" >&2; exit 1; }}; prev=$a; done\ncase \" $* \" in *\" metadata \"*) echo '{{\"packages\":[]}}'; exit 0;; esac\necho '{{\"reason\":\"compiler-artifact\",\"package_id\":\"path+file://{0}#0.1.0\",\"manifest_path\":\"{1}\",\"target\":{{\"kind\":[\"lib\"],\"name\":\"other\"}},\"profile\":{{\"test\":true}},\"executable\":\"{2}\"}}'", other.display(), other.join("Cargo.toml").display(), tb.display()));
    assert!(f.forge(&["-Z", "unstable-options", "-C", "../other", "test", "--fast", "--no-capture"], &[]).stdout.contains(&format!("CARGO={}", pc.display())));

    let f2 = Fixture::new("eager-dir");
    f2.setup();
    fake_script(&f2.tc_dir(PINNED).join("bin/cargo"), "if [ \"$1\" = -vV ]; then echo 'cargo 1.102.0-nightly'; exit 0; fi\necho \"lazy=${FORGE_LAZY_LIBS:-unset}\"\nif [ -z \"$FORGE_LAZY_LIBS\" ] && [ \"${FAIL_ON_UNSET:-0}\" = 1 ]; then printf 'eager\\tdemo\\n' >> \"$__FORGE_SESSION\"; exit 1; fi");
    let eager_cases: &[(&str, &[&str])] = &[("other", &["-Z", "unstable-options", "-C", "../other", "build", "--no-store"]), ("third", &["build", "--manifest-path", "../third/Cargo.toml", "--no-store"])];
    for &(name, args) in eager_cases {
        let dir = f2.root().join(name);
        f2.0.write(dir.join("Cargo.toml"), "[package]\nname = \"other\"\nversion = \"0.1.0\"\n");
        f2.0.write(dir.join("src/lib.rs"), "");
        assert_eq!(f2.forge(args, &[("FAIL_ON_UNSET", "1")]).stdout.lines().collect::<Vec<_>>(), vec!["lazy=unset", "lazy=0"]);
        assert!(f2.forge_in(&dir, &["build", "--no-store"], &[]).stdout.trim() == "lazy=0" && f2.forge(&["build", "--no-store"], &[]).stdout.trim() == "lazy=unset");
    }
}

fn tree(dir: &Path) -> Vec<PathBuf> {
    let (mut paths, mut dirs) = (Vec::new(), vec![dir.to_path_buf()]);
    while let Some(d) = dirs.pop() { for p in fs::read_dir(&d).unwrap().map(|e| e.unwrap().path()) { if p.is_dir() { dirs.push(p.clone()); } paths.push(p); } }
    paths.sort();
    paths
}

#[test]
fn llvm_fallback_warnings_and_no_llvm_fallback() {
    let f = Fixture::new("strict");
    f.setup();
    let nightly = ("RUSTUP_TOOLCHAIN", "nightly");

    // 1. Accidental LLVM build warnings & -Zthreads=1; whole-build --no-llvm-fallback.
    broken(&f.build(&[nightly]), "built for `rustc 1.102.0-nightly (8eb778d04)`, not `rustc 1.102.0-nightly (6181cc4f0)`");
    broken(&f.forge(&["-q", "test", "--no-store"], &[nightly]), "built for");
    broken(&f.build(&[("FORGE_BACKEND", "/nowhere")]), "the Forge plugin is missing");
    let ct = f.build(&[nightly, ("FORGE_THREADS", "3")]);
    assert!(warnings(&ct).len() == 1 && ct.stdout.contains(" -Zthreads=3"));
    for a in [&["build", "--no-store", "--llvm"][..], &["check", "--no-store"]] { let o = f.forge(a, &[nightly]); assert!(warnings(&o).is_empty() && !o.stdout.contains("-Zthreads=1")); }
    let whole_ref: &[(&[&str], &[(&str, &str)])] = &[
        (&["build", "--no-store", "--no-llvm-fallback"], &[nightly]),
        (&["-q", "test", "--no-store"], &[nightly, ("FORGE_NO_LLVM_FALLBACK", "1")]),
        (&["build", "--no-store", "--no-llvm-fallback"], &[("FORGE_BACKEND", "/nowhere")]),
    ];
    for &(a, e) in whole_ref { let o = f.forge(a, e); assert!(o.code == 101 && !o.stdout.contains("cargo=") && warnings(&o).is_empty() && o.stderr.starts_with("forge: error: this build would compile everything with LLVM (") && o.stderr.contains("), and --no-llvm-fallback forbids that")); }
    assert!(f.forge(&["build", "--no-store", "--llvm", "--no-llvm-fallback"], &[]).stderr.trim() == "forge: error: --llvm and --no-llvm-fallback contradict each other" && f.forge(&["check", "--no-store", "--no-llvm-fallback"], &[nightly]).code == 0 && f.forge(&["check", "--no-store", "--no-llvm-fallback"], &[("RUSTC_BOOTSTRAP", "-1")]).code == 0);
    broken(&f.build(&[nightly, ("FORGE_NO_LLVM_FALLBACK", "0")]), "built for");
    let ok = f.forge(&["build", "--no-store", "--no-llvm-fallback"], &[]);
    assert!(ok.code == 0 && warnings(&ok).is_empty() && ok.stdout.contains("-Zcodegen-backend=") && !ok.stdout.contains("--no-llvm-fallback"));

    // 2. Seeded target dir untouched on refusal, cleared on allowed build.
    let target = f.root().join("project/target");
    let _ = fs::remove_dir_all(&target);
    let (host_s, wasm_s) = (f.0.write("project/target/debug/.forge-seeded", ""), f.0.write("project/target/wasm32-unknown-unknown/debug/.forge-seeded", ""));
    let (before, wasm_strict) = (tree(&target), ["build", "--target", "wasm32-unknown-unknown", "--no-llvm-fallback"]);
    let seed_cases: &[(&[&str], &[(&str, &str)])] = &[(&["build", "--no-llvm-fallback"], &[nightly]), (&wasm_strict, &[("RUSTFLAGS", "-Cpanic=unwind")])];
    for &(a, e) in seed_cases { let o = f.forge(a, e); assert!(o.code == 101 && !o.stdout.contains("cargo=") && tree(&target) == before); }
    assert!(f.forge(&wasm_strict, &[]).code == 0 && !wasm_s.exists() && host_s.exists());

    // 3. Unit-level refusals before cargo (wasm32 unwind, rustdocflags backend & config).
    let run_s = |a: &[&str], e: &[(&str, &str)]| f.forge(&[a, &["--no-store", "--no-llvm-fallback"]].concat(), e);
    let ref_u = |o: Out, why: &str| assert!(o.code == 101 && !o.stdout.contains("cargo=") && o.stderr.trim() == format!("forge: error: {why}, and --no-llvm-fallback forbids that (drop the option to allow LLVM)"), "{}", o.stderr);
    let built = |o: Out| assert!(o.code == 0 && o.stdout.contains("cargo=") && !o.stderr.contains("error"), "{}{}", o.stdout, o.stderr);
    let wasm = ["build", "--target", "wasm32-unknown-unknown"];
    let wasm_ok: &[(&[&str], &[(&str, &str)])] = &[
        (&wasm, &[]), (&["test", "--no-run", "--target", "wasm32-unknown-unknown"], &[]), (&wasm, &[("CARGO_PROFILE_DEV_PANIC", "unwind")]),
        (&wasm, &[("CARGO_PROFILE_DEV_PANIC", "abort")]), (&wasm, &[("RUSTFLAGS", "-Ctarget-feature=-exception-handling")]),
        (&wasm, &[("RUSTFLAGS", "-Cpanic=unwind -Cpanic=abort")]), (&wasm, &[("RUSTFLAGS", "-Cpanic=unwind -Ctarget-feature=+exception-handling")]),
        (&wasm, &[("RUSTFLAGS", "-Cpanic=unwind -Ctarget-cpu=bleeding-edge")]),
    ];
    for &(a, e) in wasm_ok { built(run_s(a, e)); }
    for rf in ["-Cpanic=unwind", "-Cpanic=unwind -Ctarget-feature=-exception-handling"] { ref_u(run_s(&wasm, &[("RUSTFLAGS", rf)]), "wasm32 units with -Cpanic=unwind without -Ctarget-feature=+exception-handling use LLVM"); }
    let (cr, fb_flag) = (("RUSTDOCFLAGS", "-Zcodegen-backend=cranelift"), format!("-Zcodegen-backend={}", f.installed().display()));
    ref_u(run_s(&["test"], &[cr]), "rustdocflags select another codegen backend (-Zcodegen-backend): doc tests are compiled with it");
    built(run_s(&["test", "--no-run"], &[cr]));
    built(run_s(&["test"], &[("RUSTDOCFLAGS", &fb_flag)]));
    assert!(f.forge(&["test", "--no-store"], &[cr]).stderr.is_empty());
    f.0.write("project/.cargo/config.toml", "[build]\nrustdocflags = [\"--cfg\", \"docsrs\"]\n");
    let doc_why = "rustdocflags are set in a cargo config: doc tests are compiled with LLVM";
    for a in [&["test"][..], &["test", "--doc"], &["test", "--lib", "--doc"]] { ref_u(run_s(a, &[]), doc_why); }
    for a in [&["test", "--no-run"][..], &["test", "--lib"], &["test", "--tests"], &["test", "--bin", "demo"], &["bench"]] { built(run_s(a, &[])); }
    assert!(run_s(&["test", "--fast"], &[]).code == 0 && f.forge(&["test", "--no-store"], &[]).stderr.contains(&format!("forge: {doc_why}")));
    fs::remove_dir_all(f.root().join("project/.cargo")).unwrap();

    // 4. RUSTFLAGS per-unit refusals inside wrapper keep seeded marker intact.
    let _ = fs::remove_dir_all(&target);
    fake_script(&f.tc_dir(PINNED).join("bin/cargo"), "if [ \"$1\" = -vV ]; then echo 'cargo 1.102.0-nightly'; exit 0; fi\necho cargo=\nexec \"$RUSTC_WRAPPER\" \"$RUSTC\" --crate-name demo --edition=2021 src/lib.rs --crate-type lib --emit=link -C metadata=0 --out-dir \"$PWD/target\" $DEMO_FLAGS");
    let seed_dbg = f.0.write("project/target/debug/.forge-seeded", "");
    let ran = |o: &Out| o.stdout.lines().any(|l| l.starts_with("rustc "));
    let wrap_ref: &[(&[&str], &[(&str, &str)], &str)] = &[
        (&["build", "--no-llvm-fallback"], &[("DEMO_FLAGS", "-Zcodegen-backend=cranelift")], "would be compiled with the codegen backend its flags select (-Zcodegen-backend=cranelift)"),
        (&["build", "--target", "wasm32-unknown-unknown", "--no-llvm-fallback"], &[("CARGO_PROFILE_DEV_PANIC", "abort"), ("DEMO_FLAGS", "--target wasm32-unknown-unknown -C panic=abort -C panic=unwind")], "would be compiled with LLVM, as it unwinds (-C panic=unwind) and Forge compiles wasm32 code that unwinds only with -Ctarget-feature=+exception-handling"),
    ];
    for &(a, e, why) in wrap_ref { let o = f.forge(a, e); assert!(o.code == 101 && o.stdout.contains("cargo=") && !ran(&o) && seed_dbg.exists() && o.stderr.contains(&format!("forge: error: `demo` {why}, and --no-llvm-fallback forbids that (drop the option to allow LLVM)\n")), "{}", o.stderr); }
    let (cr_ok, own) = (f.forge(&["build"], &[("DEMO_FLAGS", "-Zcodegen-backend=cranelift")]), f.forge(&["build", "--no-llvm-fallback"], &[("DEMO_FLAGS", &fb_flag)]));
    assert!(cr_ok.code == 0 && ran(&cr_ok) && cr_ok.stdout.matches("-Zcodegen-backend=").count() == 1 && own.code == 0 && ran(&own) && own.stdout.contains(&fb_flag));
    for a in [&["build", "--no-llvm-fallback"][..], &["build"]] { let o = f.forge(a, &[("CARGO_PROFILE_DEV_PANIC", "abort"), ("DEMO_FLAGS", "-C panic=abort -C panic=unwind")]); assert!(o.code == 0 && ran(&o) && o.stdout.contains(&fb_flag)); }

    // 5. Backend crate failure: refused without recording llvm-only, retried after fallback, and removed pinned tc warns.
    fake_script(&f.tc_dir(PINNED).join("bin/rustc"), &format!("if [ \"$1\" = -vV ]; then printf 'rustc 1.102.0-nightly (8eb778d04)\\ncommit-hash: 8eb778d04\\nhost: {HOST}\\nrelease: 1.102.0-nightly\\n'; exit 0; fi\ncase \"$*\" in *-Zcodegen-backend=*) echo '{{\"$message_type\":\"diagnostic\",\"message\":\"forge failed to compile demo.cgu.0: unsupported construct\"}}' >&2; exit 1;; esac\necho \"rustc $*\""));
    let markers = || fs::read_dir(f.home().join("store/v2/llvm-only")).map_or(0, |d| d.count());
    let err = "forge: error: the Forge backend cannot compile `demo` yet (forge failed to compile demo.cgu.0: unsupported construct): LLVM would compile it, and --no-llvm-fallback forbids that";
    let check_s = || { let o = f.forge(&["build", "--no-store", "--no-llvm-fallback"], &[]); assert!(o.code != 0 && o.stdout.matches("cargo=").count() == 1 && warnings(&o).is_empty() && o.stderr.matches(err).count() == 1); };
    check_s();
    assert_eq!(markers(), 0);
    let fb = f.build(&[]);
    assert!(fb.code == 0 && fb.stdout.matches("cargo=").count() == 2 && warnings(&fb).iter().any(|w| w.ends_with("using LLVM for that crate and continuing the build")) && markers() == 1);
    check_s();
    assert_eq!(markers(), 1);
    fs::remove_dir_all(f.tc_dir(PINNED)).unwrap();
    broken(&f.build(&[]), "built for");
}
