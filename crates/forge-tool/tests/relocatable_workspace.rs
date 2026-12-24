//! Two checkouts of one workspace share unchanged crates and portable incremental
//! sessions, and never leak or reuse checkout- or target-specific paths.
//! Compiles with LLVM, or with the plugin `FORGE_BACKEND` names.

mod common;

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const FILES: &[(&str, &str)] = &[
    ("Cargo.toml", "[workspace]\nmembers = [\"crates/*\"]\nresolver = \"2\"\n"),
    ("crates/base/Cargo.toml", "[package]\nname = \"base\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
    ("crates/base/src/lib.rs", "pub mod part;\npub fn source() -> &'static str { file!() }\npub fn old_code() { let unused = 1; }\n"),
    ("crates/base/src/part.rs", "pub fn part() -> &'static str { \"part one\" }\n"),
    ("crates/generated/Cargo.toml", "[package]\nname = \"generated\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
    ("crates/generated/build.rs", "fn main() { std::fs::write(format!(\"{}/gen.rs\", std::env::var(\"OUT_DIR\").unwrap()), \"pub fn number() -> u32 { 42 }\").unwrap(); println!(\"cargo:rerun-if-changed=build.rs\"); }\n"),
    ("crates/generated/src/lib.rs", "include!(concat!(env!(\"OUT_DIR\"), \"/gen.rs\"));\n"),
    ("crates/tool/Cargo.toml", "[package]\nname = \"tool\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nbase = { path = \"../base\" }\ngenerated = { path = \"../generated\" }\n"),
    ("crates/tool/src/main.rs", "fn main() { println!(\"{} {} {}\", base::source(), base::part::part(), generated::number()); }\n"),
    ("crates/place/Cargo.toml", "[package]\nname = \"place\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
    ("crates/place/src/lib.rs", "#[inline(never)] pub fn place() -> String { env!(\"CARGO_MANIFEST_DIR\").to_string() }\n"),
    ("crates/middle/Cargo.toml", "[package]\nname = \"middle\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nplace = { path = \"../place\" }\n"),
    ("crates/middle/src/lib.rs", "#[inline(never)] pub fn place() -> String { place::place() }\n"),
    ("crates/length/Cargo.toml", "[package]\nname = \"length\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
    ("crates/length/src/lib.rs", "pub const LENGTH: usize = env!(\"CARGO_MANIFEST_DIR\").len();\n"),
    ("crates/reader/Cargo.toml", "[package]\nname = \"reader\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n"),
    ("crates/reader/src/lib.rs", "#[proc_macro]\npub fn note(_: proc_macro::TokenStream) -> proc_macro::TokenStream {\n    let dir = std::env::var(\"CARGO_MANIFEST_DIR\").unwrap();\n    format!(\"{:?}\", std::fs::read_to_string(format!(\"{dir}/note.txt\")).unwrap().trim()).parse().unwrap()\n}\n"),
    ("crates/locate/Cargo.toml", "[package]\nname = \"locate\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nmiddle = { path = \"../middle\" }\nlength = { path = \"../length\" }\nreader = { path = \"../reader\" }\n"),
    ("crates/locate/note.txt", "note A\n"),
    ("crates/locate/src/main.rs", "fn main() { println!(\"{} {} {}\", middle::place(), length::LENGTH, reader::note!()); }\n"),
];

const MULTI_MOD: &[(&str, &str)] = &[
    ("Cargo.toml", "[workspace]\nmembers = [\"crates/*\"]\nresolver = \"2\"\n"),
    ("crates/big/Cargo.toml", "[package]\nname = \"big\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
    ("crates/big/src/lib.rs", "pub mod a;\npub mod b;\npub fn origin() -> &'static str { file!() }\n"),
    ("crates/big/src/a.rs", "#[inline(never)] pub fn fa(x: u32) -> u32 { x + 1 }\n"),
    ("crates/big/src/b.rs", "#[inline(never)] pub fn fb(x: u32) -> u32 { x * 3 + 7 }\n"),
    ("crates/app/Cargo.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nbig = { path = \"../big\" }\n"),
    ("crates/app/src/main.rs", "fn main() { println!(\"{} {} {}\", big::origin(), big::a::fa(10), big::b::fb(10)); }\n"),
];

struct RelocSandbox(common::Sandbox);

impl RelocSandbox {
    fn new(name: &str) -> Self { Self(common::Sandbox::new(&format!("relocate-{name}"))) }
    fn path(&self) -> &Path { self.0.path() }
    fn join(&self, rel: impl AsRef<Path>) -> PathBuf { self.0.join(rel) }
    fn checkout(&self, name: &str) -> PathBuf { self.0.write_files(name, FILES) }
    fn multi_mod(&self, name: impl AsRef<Path>) -> PathBuf { self.0.write_files(name, MULTI_MOD) }

    #[cfg(target_os = "macos")]
    fn proc_macro_checkout(&self, name: &str, more: &str) -> PathBuf {
        let mac = format!("#[proc_macro]\npub fn seven(_: proc_macro::TokenStream) -> proc_macro::TokenStream {{ \"7\".parse().unwrap() }}\n{more}");
        self.0.write_files(name, &[
            ("Cargo.toml", "[workspace]\nmembers = [\"app\", \"dep\", \"mac\"]\nresolver = \"2\"\n"),
            ("mac/Cargo.toml", "[package]\nname = \"mac\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n"),
            ("mac/src/lib.rs", &mac),
            ("dep/Cargo.toml", "[package]\nname = \"dep\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nmac = { path = \"../mac\" }\n"),
            ("dep/src/lib.rs", "pub fn number() -> u32 { mac::seven!() }\n"),
            ("app/Cargo.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\ndep = { path = \"../dep\" }\n"),
            ("app/src/main.rs", "fn main() { println!(\"{}\", dep::number()); }\n"),
        ])
    }

    fn forge(&self, cwd: &Path, args: &[&str], env: &[(&str, &str)]) -> Output {
        let backend = std::env::var_os("FORGE_BACKEND");
        let mut cmd = Command::new(common::FORGE);
        common::clean_env(&mut cmd);
        cmd.args(args).current_dir(cwd);
        match backend {
            Some(plugin) => { cmd.env("FORGE_BACKEND", plugin); #[cfg(windows)] cmd.env("FORGE_EXPERIMENTAL_WINDOWS", "1"); }
            None => { cmd.arg("--llvm"); }
        }
        cmd.env("FORGE_CARGO", common::toolchain_cargo()).env("FORGE_HOME", self.join("home")).env("CARGO_HOME", self.join("home/cargo-home"))
            .env("FORGE_VERBOSE", "1").env("FORGE_NATIVE_CACHE", "0").env("CARGO_NET_OFFLINE", "true")
            .envs(env.iter().copied()).output().unwrap()
    }

    #[cfg(unix)]
    fn forge_cmd(&self, cwd: &Path, args: &[&str], env: &[(&str, &str)]) -> Output {
        let mut cmd = Command::new(common::FORGE);
        common::clean_env(&mut cmd);
        cmd.args(args).current_dir(cwd).env("FORGE_HOME", self.join("home")).env("CARGO_HOME", self.join("home/cargo-home")).env("FORGE_NATIVE_CACHE", "0").envs(env.iter().copied()).output().unwrap()
    }

    fn build(&self, cwd: &Path, args: &[&str], env: &[(&str, &str)]) -> (BTreeSet<String>, Vec<(String, String)>) {
        let out = self.forge(cwd, args, env);
        let log = common::stderr(&out);
        assert!(out.status.success(), "{log}");
        let (mut hits, mut misses) = (BTreeSet::new(), Vec::new());
        for line in log.lines().filter_map(|l| l.strip_prefix("forge:   ")) {
            let f: Vec<&str> = line.splitn(5, ' ').collect();
            match f[0] { "hit" => { hits.insert(f[1].into()); } "miss" => misses.push((f[1].into(), f[4].into())), _ => {} }
        }
        misses.sort();
        (hits, misses)
    }
}

fn set(names: &[&str]) -> BTreeSet<String> { names.iter().map(|n| (*n).to_string()).collect() }
fn names(misses: &[(String, String)]) -> BTreeSet<String> { misses.iter().map(|(n, _)| n.clone()).collect() }
fn norm_slashes(s: &str) -> String { s.replace('\\', "/") }
fn contains_bytes(hay: &[u8], needle: &[u8]) -> bool { !needle.is_empty() && hay.windows(needle.len()).any(|w| w == needle) }

fn plain_canonical(path: &Path) -> PathBuf {
    let canon = path.canonicalize().unwrap();
    #[cfg(windows)]
    if let Some(rest) = canon.to_str().and_then(|s| s.strip_prefix(r"\\?\")) && !rest.starts_with(r"UNC\") { return PathBuf::from(rest); }
    canon
}

fn cwd_spelling(path: &Path) -> PathBuf {
    #[cfg(unix)] { path.canonicalize().unwrap() }
    #[cfg(windows)] { path.to_path_buf() }
}

fn run(program: &Path) -> String {
    let mut name = program.as_os_str().to_os_string();
    name.push(std::env::consts::EXE_SUFFIX);
    let out = Command::new(name).output().unwrap();
    assert!(out.status.success(), "{}", common::stderr(&out));
    common::stdout(&out).trim().to_string()
}

fn portable_sessions_available() -> bool {
    std::env::var_os("FORGE_BACKEND").is_some()
        || Command::new(common::toolchain_rustc()).arg("-vV").output().is_ok_and(|o| { let v = common::stdout(&o); v.contains("nightly") || v.contains("dev") })
}

fn pack_fates(log: &str) -> Vec<(String, String)> {
    log.lines().filter_map(|l| l.strip_prefix("forge:   incr-pack ")).map(|l| { let f: Vec<&str> = l.splitn(4, ' ').collect(); (f[0].into(), f[3].into()) }).collect()
}

fn find_hashed_rlib(dir: &Path, name: &str) -> Option<PathBuf> {
    let prefix = format!("lib{name}-");
    fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).find_map(|p| {
        if p.is_dir() { return (!p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with('.'))).then(|| find_hashed_rlib(&p, name)).flatten(); }
        (p.extension()? == "rlib" && p.file_stem()?.to_str()?.starts_with(&prefix)).then_some(p)
    })
}

fn finalized_sessions_under(incr_root: &Path) -> Vec<(String, String, PathBuf)> {
    let mut found = Vec::new();
    for ce in fs::read_dir(incr_root).into_iter().flatten().flatten().filter(|e| e.file_type().is_ok_and(|t| t.is_dir())) {
        let crate_dir = ce.file_name().to_string_lossy().into_owned();
        if crate_dir.starts_with('.') { continue; }
        for s in fs::read_dir(ce.path()).into_iter().flatten().flatten() {
            let n = s.file_name().to_string_lossy().into_owned();
            if s.file_type().is_ok_and(|t| t.is_dir()) && n.starts_with("s-") && !n.ends_with(".lock") && !n.ends_with("-working") {
                found.push((crate_dir.clone(), n, s.path()));
            }
        }
    }
    found.sort();
    found
}

fn collect_store_records(store_root: &Path, kind: &str) -> Vec<String> {
    fs::read_dir(store_root.join("v2").join(kind)).into_iter().flatten().flatten()
        .flat_map(|s| fs::read_dir(s.path()).into_iter().flatten().flatten())
        .flat_map(|k1| fs::read_dir(k1.path()).into_iter().flatten().flatten())
        .filter_map(|k2| fs::read_to_string(k2.path()).ok())
        .collect()
}

fn collect_store_incr_packs(store_root: &Path) -> Vec<PathBuf> {
    let mut out: Vec<_> = fs::read_dir(store_root.join("v2/incr-packs")).into_iter().flatten().flatten()
        .flat_map(|s| fs::read_dir(s.path()).into_iter().flatten().flatten())
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file())).map(|e| e.path()).collect();
    out.sort();
    out
}

fn pending_ptrs_under(incr_root: &Path) -> Vec<String> {
    let mut out: Vec<_> = fs::read_dir(incr_root.join(".forge-pending")).into_iter().flatten().flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| n.ends_with(".ptr")).collect();
    out.sort();
    out
}

fn assert_no_pack_names(store_root: &Path, dir: &Path) {
    let real = plain_canonical(dir);
    for pack in collect_store_incr_packs(store_root) {
        let data = zstd::stream::decode_all(fs::read(pack).unwrap().as_slice()).unwrap();
        for path in [dir, &real] {
            let p = path.to_str().unwrap();
            for s in [p.to_string(), norm_slashes(p), p.replace('\\', r"\\")] {
                let wide: Vec<u8> = s.encode_utf16().flat_map(u16::to_le_bytes).collect();
                assert!(!contains_bytes(&data, s.as_bytes()) && !contains_bytes(&data, &wide), "pack names {s}");
            }
        }
    }
}

#[cfg(unix)]
fn find_dylib(dir: &Path, name: &str) -> Option<PathBuf> {
    fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).find_map(|p| {
        if p.is_dir() { return find_dylib(&p, name); }
        let ext = p.extension()?.to_str()?;
        if !matches!(ext, "so" | "dylib" | "dll") || p.file_stem()?.to_str()?.split('-').next()? != format!("lib{name}") { return None; }
        p.parent()?.join(".forge-ids").join(format!("{}.manifest-reader", p.file_name()?.to_string_lossy())).is_file().then_some(p)
    })
}

#[cfg(unix)]
fn session_object_files(incr_root: &Path, name: &str) -> BTreeSet<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    let prefix = format!("{name}-");
    finalized_sessions_under(incr_root).into_iter().filter(|(c, _, _)| c.starts_with(&prefix))
        .flat_map(|(_, _, s)| fs::read_dir(s).unwrap().flatten())
        .filter(|e| e.path().extension().is_some_and(|x| x == "o") && e.metadata().is_ok_and(|m| m.is_file()))
        .map(|e| { let m = e.metadata().unwrap(); (m.dev(), m.ino()) })
        .collect()
}

#[cfg(target_os = "macos")]
fn dwarfdump_bin() -> PathBuf {
    Command::new(common::toolchain_rustc()).args(["--print", "sysroot"]).output().ok().filter(|o| o.status.success())
        .and_then(|o| fs::read_dir(PathBuf::from(common::stdout(&o).trim()).join("lib/rustlib")).ok())
        .into_iter().flatten().flatten().map(|e| e.path().join("bin/llvm-dwarfdump")).find(|p| p.is_file())
        .unwrap_or_else(|| PathBuf::from("dwarfdump"))
}

#[cfg(target_os = "macos")]
fn extract_first_object(rlib: &Path) -> PathBuf {
    let bytes = fs::read(rlib).unwrap();
    assert!(bytes.starts_with(b"!<arch>\n"));
    let mut i = 8;
    while i + 60 <= bytes.len() {
        let name = std::str::from_utf8(&bytes[i..i + 16]).unwrap().trim_end();
        let size: usize = std::str::from_utf8(&bytes[i + 48..i + 58]).unwrap().trim_end().parse().unwrap();
        let (ds, de) = (i + 60, i + 60 + size);
        let slice = if name.ends_with(".o") { Some(&bytes[ds..de]) } else if let Some(rest) = name.strip_prefix("#1/") {
            let nlen: usize = rest.trim().parse().unwrap();
            std::str::from_utf8(&bytes[ds..ds + nlen]).unwrap().trim_end_matches('\0').ends_with(".o").then_some(&bytes[ds + nlen..de])
        } else { None };
        if let Some(s) = slice { let out = rlib.with_extension("o"); fs::write(&out, s).unwrap(); return out; }
        i = de + (de & 1);
    }
    panic!("no object file in {}", rlib.display());
}

#[cfg(target_os = "macos")]
fn table_files(dump: &str) -> Vec<String> {
    let quoted = |l: &str| l.split('"').nth(1).unwrap_or_default().to_owned();
    let (mut dirs, mut files, mut name) = (Vec::new(), Vec::new(), String::new());
    for line in dump.lines().map(str::trim) {
        if line.starts_with("debug_line[") { dirs = vec![(0, String::new())]; }
        else if let Some(r) = line.strip_prefix("include_directories[") {
            let idx: usize = r.split(']').next().unwrap().trim().parse().unwrap();
            dirs.retain(|(i, _)| *i != idx); dirs.push((idx, quoted(line)));
        } else if line.starts_with("name:") { name = quoted(line); }
        else if let Some(idx) = line.strip_prefix("dir_index:") {
            let idx: usize = idx.trim().parse().unwrap();
            let dir = dirs.iter().find(|(i, _)| *i == idx).map_or("", |(_, d)| d);
            let joined = if dir.is_empty() || dir == "." { name.clone() } else { Path::new(dir).join(&name).to_str().unwrap().to_owned() };
            files.push(joined.strip_prefix("./").unwrap_or(&joined).to_owned());
        }
    }
    files
}

#[test]
fn a_second_checkout_reuses_unchanged_crates_and_never_another_s_path() {
    let sb = RelocSandbox::new("release");
    let (a, b) = (sb.checkout("first"), sb.checkout("second-checkout"));
    fs::write(b.join("crates/locate/note.txt"), "note B\n").unwrap();

    let (hits, misses) = sb.build(&a, &["build", "--release"], &[]);
    assert!(hits.is_empty());
    let fate = |n: &str| misses.iter().find(|(k, _)| k == n).unwrap_or_else(|| panic!("{n}: {misses:?}")).1.as_str();
    let msvc = cfg!(target_env = "msvc");
    let reader_shared = !msvc || { let f = fate("reader"); assert!(matches!(f, "stored" | "output embeds the target directory")); f == "stored" };
    let mut shared = vec!["base", "generated", "build_script_build"];
    if !msvc { shared.push("tool"); }
    if reader_shared { shared.push("reader"); }
    for &n in &shared { assert_eq!(fate(n), "stored", "{n}"); }
    assert!(fate("place") == "stored for this checkout only" && fate("length") != "stored");
    if msvc { assert!(fate("tool") == "output embeds the target directory" && fate("locate") == "output embeds the target directory"); }
    else { assert_eq!(fate("locate"), "stored for this checkout only"); }

    // Fresh target dir in checkout A reuses checkout-scoped units too.
    let fresh_a = sb.join("fresh-a-target");
    let (hits_a, misses_a) = sb.build(&a, &["build", "--release"], &[("CARGO_TARGET_DIR", fresh_a.to_str().unwrap())]);
    if msvc {
        let mut eh = vec!["base", "generated", "build_script_build", "place", "middle", "length"];
        let mut em = vec!["tool", "locate"];
        if reader_shared { eh.push("reader"); } else { em.push("reader"); }
        assert!(hits_a == set(&eh) && names(&misses_a) == set(&em) && misses_a.iter().all(|(_, w)| w == "output embeds the target directory"));
    } else { assert!(hits_a.is_superset(&set(&["place", "middle", "length", "locate"])) && misses_a.is_empty()); }

    // Checkout B via non-canonical `--manifest-path` shares relocatable crates, never checkout-scoped ones.
    let manifest = b.join("Cargo.toml");
    let build_b = ["build", "--release", "--manifest-path", manifest.to_str().unwrap()];
    let (hits, misses) = sb.build(sb.path(), &build_b, &[]);
    if msvc {
        let mut em = vec!["place", "middle", "length", "tool", "locate"];
        if !reader_shared { em.push("reader"); }
        assert!(hits == set(&shared) && names(&misses) == set(&em));
    } else { assert!(hits.is_superset(&set(&shared)) && names(&misses) == set(&["place", "middle", "length", "locate"])); }

    assert_eq!(norm_slashes(&run(&a.join("target/release/tool"))), "crates/base/src/lib.rs part one 42");
    assert_eq!(norm_slashes(&run(&b.join("target/release/tool"))), "crates/base/src/lib.rs part one 42");
    let a_cwd = cwd_spelling(&a);
    assert_eq!(run(&a.join("target/release/locate")), format!("{} {} note A", a_cwd.join("crates/place").display(), a_cwd.join("crates/length").as_os_str().len()));
    assert_eq!(run(&b.join("target/release/locate")), format!("{} {} note B", b.join("crates/place").display(), b.join("crates/length").as_os_str().len()));

    assert_eq!(sb.build(sb.path(), &build_b, &[]), (set(&[]), vec![]));
    fs::write(b.join("crates/base/src/part.rs"), "pub fn part() -> &'static str { \"part two\" }\n").unwrap();
    let (h, m) = sb.build(sb.path(), &build_b, &[]);
    assert!(h.is_empty() && names(&m) == set(&["base", "tool"]) && norm_slashes(&run(&b.join("target/release/tool"))) == "crates/base/src/lib.rs part two 42");
    assert_eq!(sb.build(&a, &["build", "--release"], &[]), (set(&[]), vec![]));
    fs::write(a.join("crates/base/src/part.rs"), "pub fn part() -> &'static str { \"part two\" }\n").unwrap();
    let (h, m) = sb.build(&a, &["build", "--release"], &[]);
    if msvc { assert!(h == set(&["base"]) && m == vec![("tool".into(), "output embeds the target directory".into())]); }
    else { assert_eq!((h, m), (set(&["base", "tool"]), vec![])); }
    assert_eq!(norm_slashes(&run(&a.join("target/release/tool"))), "crates/base/src/lib.rs part two 42");
    assert!(sb.build(&sb.checkout("third"), &["build", "--release"], &[("FORGE_RELOCATE_WORKSPACE", "0")]).0.is_empty());
}

#[test]
#[cfg(unix)]
fn warm_store_tracks_added_renamed_and_removed_migrations() {
    use std::os::unix::fs::MetadataExt;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};
    let settle = |paths: Vec<PathBuf>| {
        let deadline = paths.into_iter().map(|p| {
            let md = fs::metadata(p).unwrap();
            UNIX_EPOCH + Duration::new(md.ctime() as u64, md.ctime_nsec() as u32) + if md.ctime_nsec() == 0 { Duration::from_secs(2) } else { Duration::from_millis(20) }
        }).max().unwrap();
        if let Ok(rem) = deadline.duration_since(SystemTime::now()) { std::thread::sleep(rem + Duration::from_millis(1)); }
    };

    let sb = RelocSandbox::new("directory-watch");
    let root = sb.checkout("checkout").canonicalize().unwrap();
    let (pkg, mig) = (root.join("crates/generated"), root.join("migrations"));
    fs::create_dir(&mig).unwrap(); fs::create_dir(pkg.join("schema")).unwrap();
    fs::write(mig.join("0042_base.sql"), "select 42;").unwrap();
    fs::write(pkg.join("Cargo.toml"), "[package]\nname = \"generated\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nreader = { path = \"../reader\" }\n").unwrap();
    fs::write(pkg.join("build.rs"), "fn main() { use std::io::Write; writeln!(std::fs::OpenOptions::new().create(true).append(true).open(\"runs.log\").unwrap(), \"run\").unwrap(); println!(\"cargo:rerun-if-changed=schema\"); println!(\"cargo::rerun-if-changed=../../migrations\"); }\n").unwrap();
    fs::write(root.join("crates/reader/src/lib.rs"), "#[proc_macro]\npub fn migrations(_: proc_macro::TokenStream) -> proc_macro::TokenStream {\n    let p = std::env::var(\"CARGO_MANIFEST_DIR\").unwrap();\n    let mut n: Vec<_> = std::fs::read_dir(format!(\"{p}/../../migrations\")).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();\n    n.sort(); format!(\"{:?}\", n.join(\",\")).parse().unwrap()\n}\n").unwrap();
    fs::write(pkg.join("src/lib.rs"), "pub const MIGRATIONS: &str = reader::migrations!();\n").unwrap();
    fs::write(root.join("crates/tool/src/main.rs"), "fn main() { println!(\"{}\", generated::MIGRATIONS); }\n").unwrap();

    let build = |runs: usize, expected: &str, reuse: bool| {
        if !reuse {
            let mut ps = vec![pkg.join("schema"), mig.clone()];
            ps.extend(fs::read_dir(&mig).unwrap().map(|e| e.unwrap().path()));
            settle(ps);
        }
        let (hits, misses) = sb.build(&root, &["build", "--release", "-p", "tool"], &[]);
        let log = pkg.join("runs.log");
        assert!(fs::read_to_string(&log).unwrap().lines().count() == runs && run(&root.join("target/release/tool")) == expected && hits.contains("generated") == reuse);
        if !reuse { assert!(misses.iter().any(|(n, f)| n == "generated" && f.starts_with("stored"))); settle(vec![log]); }
    };
    build(1, "0042_base.sql", false);
    let added = mig.join("0043_events.sql"); fs::write(&added, "select 43;").unwrap(); build(2, "0042_base.sql,0043_events.sql", false);
    let renamed = mig.join("0043_renamed.sql"); fs::rename(added, &renamed).unwrap(); build(3, "0042_base.sql,0043_renamed.sql", false);
    fs::remove_file(renamed).unwrap(); build(4, "0042_base.sql", true);
}

#[test]
fn dev_builds_store_hits_cold_incremental_and_user_incr_dir() {
    let sb = RelocSandbox::new("dev");
    let (a, b) = (sb.checkout("first"), sb.checkout("with space/second"));
    let args = ["build", "-p", "tool"];
    let (h, m) = sb.build(&a, &args, &[]);
    assert!(h.is_empty() && m.contains(&("base".into(), "stored".into())));
    let (h, m) = sb.build(&b, &args, &[]);
    assert!(h.contains("base") && !names(&m).contains("base") && norm_slashes(&run(&b.join("target/debug/tool"))) == "crates/base/src/lib.rs part one 42");
    assert_eq!(sb.build(&b, &args, &[]), (set(&[]), vec![]));

    fs::write(b.join("crates/base/src/part.rs"), "pub fn part() -> &'static str { \"part two\" }\n").unwrap();
    let (h, m) = sb.build(&b, &args, &[]);
    assert!(h.is_empty() && names(&m) == set(&["base", "tool"]) && m.iter().all(|(_, w)| w == "incremental") && norm_slashes(&run(&b.join("target/debug/tool"))) == "crates/base/src/lib.rs part two 42");

    let (enc_dir, plain_dir) = (sb.join("incremental dir"), sb.join("one"));
    let (enc_val, plain_val) = (format!("-C\x1fincremental={}", enc_dir.display()), format!("-Cincremental={}", plain_dir.display()));
    for (tag, env, dir) in [
        ("chosen", ("CARGO_INCREMENTAL", "1"), None), ("off", ("FORGE_RELOCATE_WORKSPACE", "0"), None),
        ("enc", ("CARGO_ENCODED_RUSTFLAGS", enc_val.as_str()), Some(&enc_dir)), ("plain", ("RUSTFLAGS", plain_val.as_str()), Some(&plain_dir)),
    ] {
        assert_eq!(sb.build(&sb.checkout(tag), &["build", "-p", "base"], &[env]), (set(&[]), vec![("base".into(), "incremental".into())]));
        if let Some(d) = dir { assert!(fs::read_dir(d).unwrap().next().is_some()); }
    }

    #[cfg(unix)]
    {
        let sb2 = RelocSandbox::new("dev-cold-incremental");
        let (ca, cb) = (sb2.checkout("first"), sb2.checkout("second"));
        let has_incr = |r: &Path| fs::read_dir(r.join("target/debug/incremental")).ok().and_then(|mut x| x.next()).is_some();
        let (h, m) = sb2.build(&ca, &["build"], &[]);
        assert!(h.is_empty() && m.contains(&("locate".into(), "incremental".into())) && has_incr(&ca));
        for n in ["base", "generated", "build_script_build", "tool", "middle"] { assert!(m.contains(&(n.into(), "stored".into()))); }
        fs::remove_dir_all(ca.join("target")).unwrap();
        let (hc, mc) = sb2.build(&ca, &["build"], &[]);
        assert!(hc.is_superset(&set(&["base", "generated", "build_script_build", "tool", "place", "middle", "length"])) && mc.contains(&("locate".into(), "incremental".into())) && has_incr(&ca));
        let (hb, mb) = sb2.build(&cb, &["build"], &[]);
        assert!(hb.is_superset(&set(&["base", "generated", "build_script_build", "tool"])) && mb.contains(&("locate".into(), "incremental".into())) && has_incr(&cb));
        let cc = sb2.checkout("reloc-blocked");
        assert!(sb2.build(&cc, &["build", "-p", "base"], &[("RUSTFLAGS", "--remap-path-prefix=/nonexistent=/mapped")]) == (set(&[]), vec![("base".into(), "incremental".into())]) && has_incr(&cc));
    }
}

#[test]
fn generated_sources_out_dir_sharing_and_relocation_toggle() {
    let sb = RelocSandbox::new("generated");
    let name_gen = |root: &Path| {
        fs::write(root.join("crates/generated/build.rs"), "fn main() { std::fs::write(format!(\"{}/gen.rs\", std::env::var(\"OUT_DIR\").unwrap()), \"pub fn number() -> u32 { 42 }\\npub fn source() -> &'static str { file!() }\").unwrap(); println!(\"cargo:rerun-if-changed=build.rs\"); }\n").unwrap();
        fs::write(root.join("crates/tool/src/main.rs"), "fn main() { println!(\"{} {}\", generated::source(), base::part::part()); }\n").unwrap();
    };
    let checkouts = [("inside", None), ("outside", Some("elsewhere")), ("with space", None), ("spaced out", Some("some where"))].map(|(n, t)| {
        let r = sb.checkout(n); name_gen(&r);
        let td = t.map_or_else(|| r.join("target"), |d| sb.join(d));
        (r, td)
    });
    for first in [0, 1] {
        let home = sb.join(format!("home-{first}"));
        for (i, (root, target)) in checkouts.iter().cycle().skip(first).take(checkouts.len()).enumerate() {
            let _ = fs::remove_dir_all(target);
            let env = [("FORGE_HOME", home.to_str().unwrap()), ("CARGO_TARGET_DIR", target.to_str().unwrap())];
            for pkg in [&["build", "--release", "-p", "generated"][..], &["build", "--release"]] {
                let (h, m) = sb.build(root, pkg, &env);
                if i == 0 { assert!(m.iter().all(|(n, w)| n != "generated" || w == "stored")); } else { assert!(!names(&m).contains("generated"), "{h:?} {m:?}"); }
                assert_eq!(sb.build(root, pkg, &env), (set(&[]), vec![]));
            }
            assert_eq!(norm_slashes(&run(&target.join("release/tool"))), "/forge-out-dir/generated/gen.rs part one");
        }
    }

    let ext = sb.0.write_files("ext_gen", &[
        ("Cargo.toml", "[package]\nname = \"ext_gen\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
        ("build.rs", "fn main() { std::fs::write(format!(\"{}/gen.rs\", std::env::var(\"OUT_DIR\").unwrap()), \"pub fn source() -> &'static str { file!() }\").unwrap(); println!(\"cargo:rerun-if-changed=build.rs\"); }\n"),
        ("src/lib.rs", "include!(concat!(env!(\"OUT_DIR\"), \"/gen.rs\"));\n"),
    ]);
    let mk_app = |n: &str| sb.0.write_files(n, &[
        ("Cargo.toml", &format!("[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\next_gen = {{ path = {:?} }}\n[workspace]\n", ext.to_str().unwrap())),
        ("src/main.rs", "fn main() { println!(\"{}\", ext_gen::source()); }\n"),
    ]);
    let (ea, eb) = (mk_app("ext-plain"), mk_app("with space/ext-app"));
    let (ha, ma) = sb.build(&ea, &["build", "--release"], &[]);
    assert!(ha.is_empty() && ma.contains(&("ext_gen".into(), "stored".into())));
    assert!(sb.build(&eb, &["build", "--release"], &[]).0.contains("ext_gen") && sb.build(&eb, &["build", "--release"], &[]) == (set(&[]), vec![]));
    assert_eq!(norm_slashes(&run(&eb.join("target/release/app"))), "/forge-out-dir/ext_gen/gen.rs");

    let ws = sb.checkout("toggle-ws");
    name_gen(&ws);
    let (args, tool) = (["build", "--release", "-p", "tool", "-p", "generated"], ws.join("target/release/tool"));
    for round in 0..2 {
        let (h, m) = sb.build(&ws, &args, &[]);
        assert!(h.contains("generated") == (round > 0) && names(&m).contains("generated") == (round == 0));
        assert!(norm_slashes(&run(&tool)) == "/forge-out-dir/generated/gen.rs part one" && sb.build(&ws, &args, &[]) == (set(&[]), vec![]));
        let (_, m) = sb.build(&ws, &args, &[("FORGE_RELOCATE_WORKSPACE", "0")]);
        assert!(names(&m).contains("generated") && norm_slashes(&run(&tool)).starts_with(&norm_slashes(cwd_spelling(&ws).to_str().unwrap())));
        assert_eq!(sb.build(&ws, &args, &[("FORGE_RELOCATE_WORKSPACE", "0")]), (set(&[]), vec![]));
    }
    sb.build(&ws, &args, &[]);
    assert_eq!(sb.build(&ws, &args, &[("FORGE_RELOCATE_WORKSPACE", "1")]), (set(&[]), vec![]));
}

#[test]
#[cfg(unix)]
fn max_size_evicts_programs_and_test_harnesses_before_the_libraries_checkouts_share() {
    struct Unit { path: PathBuf, crate_name: String, final_link: bool, blobs: BTreeSet<String> }
    let stored_units = |store: &Path| {
        let mut units: Vec<_> = fs::read_dir(store.join("v2/units")).unwrap().flatten()
            .flat_map(|s| fs::read_dir(s.path()).unwrap().flatten())
            .flat_map(|k1| fs::read_dir(k1.path()).unwrap().flatten())
            .map(|k2| {
                let text = fs::read_to_string(k2.path()).unwrap();
                let blobs = text.lines().filter(|l| ["out\t", "dep\t", "stderr\t", "stdout\t"].iter().any(|k| l.starts_with(k)))
                    .filter_map(|l| l.split('\t').nth(1)).filter(|id| id.len() == 64 && id.bytes().all(|b| b.is_ascii_hexdigit())).map(str::to_owned).collect();
                Unit { path: k2.path(), crate_name: text.lines().find_map(|l| l.strip_prefix("crate\t")).unwrap().to_owned(), final_link: text.lines().any(|l| l == "final-link"), blobs }
            }).collect();
        units.sort_by(|a, b| a.path.cmp(&b.path));
        units
    };
    fn bytes_under(dir: &Path) -> u64 { fs::read_dir(dir).into_iter().flatten().flatten().map(|e| if e.file_type().unwrap().is_dir() { bytes_under(&e.path()) } else { e.metadata().unwrap().len() }).sum() }
    let lto_bytes = |store: &Path| -> u64 {
        fs::read_dir(store.join("v2/lto")).into_iter().flatten().flatten().filter(|d| d.file_type().unwrap().is_dir())
            .flat_map(|d| fs::read_dir(d.path()).unwrap().flatten())
            .filter(|e| e.file_type().unwrap().is_file() && e.path().extension().is_some_and(|x| ["o", "bodies", "codegen", "early", "pruned", "library", "linked-drop"].iter().any(|k| x == *k)))
            .map(|e| e.metadata().unwrap().len()).sum()
    };
    let footprint = |store: &Path, units: &[&Unit]| -> u64 {
        let blobs: BTreeSet<&String> = units.iter().flat_map(|u| &u.blobs).collect();
        units.iter().map(|u| fs::metadata(&u.path).unwrap().len()).sum::<u64>()
            + blobs.iter().map(|id| fs::metadata(store.join("v2/blobs").join(&id[..2]).join(id)).unwrap().len()).sum::<u64>()
    };
    let set_mtime = |p: &Path, s: u64| fs::File::options().write(true).open(p).unwrap().set_modified(std::time::SystemTime::now() - std::time::Duration::from_secs(s)).unwrap();

    let sb = RelocSandbox::new("gc-final-links");
    let (a, b, store) = (sb.checkout("first"), sb.checkout("second"), sb.join("home/store"));
    let tests = ["build", "--release", "--tests", "-p", "base"];
    sb.build(&a, &["build", "--release"], &[]);
    assert_eq!(sb.build(&a, &tests, &[]).1, [("base".into(), "stored".into())]);

    let units = stored_units(&store);
    let marked = |fl: bool| units.iter().filter(|u| u.final_link == fl).map(|u| u.crate_name.clone()).collect::<BTreeSet<_>>();
    assert!(marked(true) == set(&["base", "locate", "tool"]) && marked(false).is_superset(&set(&["base", "generated", "build_script_build", "reader", "place", "middle"])));
    assert!(sb.build(&b, &["build", "--release"], &[]).0.is_superset(&set(&["base", "generated", "build_script_build", "tool", "reader"])) && sb.build(&b, &tests, &[]) == (set(&["base"]), vec![]));

    let units = stored_units(&store);
    let (finals, libs): (Vec<&Unit>, Vec<&Unit>) = units.iter().partition(|u| u.final_link);
    for (i, u) in finals.iter().enumerate() { set_mtime(&u.path, 60 - i as u64); }
    for (i, u) in libs.iter().enumerate() { set_mtime(&u.path, 3600 + i as u64); }
    let objs = lto_bytes(&store);
    let (total, kept) = (footprint(&store, &units.iter().collect::<Vec<_>>()) + objs, footprint(&store, &libs) + objs);
    let gc = |max: u64| {
        assert!(sb.forge_cmd(&a, &["store", "gc", "--max-size", &max.to_string()], &[]).status.success());
        (finals.iter().filter(|u| u.path.exists()).count(), libs.iter().filter(|u| u.path.exists()).count())
    };
    assert!(gc(total - 1) == (finals.len() - 1, libs.len()) && !finals[0].path.exists() && gc(kept) == (0, libs.len()));
    assert_eq!(["units", "blobs", "incr"].iter().map(|d| bytes_under(&store.join("v2").join(d))).sum::<u64>() + lto_bytes(&store), kept);

    let fresh = sb.join("fresh-target");
    let (h, m) = sb.build(&b, &["build", "--release"], &[("CARGO_TARGET_DIR", fresh.to_str().unwrap())]);
    assert!(h.is_superset(&set(&["base", "generated", "build_script_build", "reader", "place", "middle"])) && names(&m) == set(&["locate", "tool"]));
    assert!(run(&fresh.join("release/tool")) == "crates/base/src/lib.rs part one 42" && stored_units(&store).into_iter().filter(|u| u.final_link).map(|u| u.crate_name).collect::<BTreeSet<_>>() == set(&["locate", "tool"]));
}

#[test]
#[cfg(target_os = "macos")]
fn debug_info_names_the_workspace_not_the_checkout() {
    let sb = RelocSandbox::new("dwarf");
    let root = sb.checkout("ws").canonicalize().unwrap();
    fs::write(root.join("crates/base/src/lib.rs"), "pub mod part { pub fn part() -> &'static str { \"part one\" } }\npub fn source() -> &'static str { file!() }\n").unwrap();
    let link = root.parent().unwrap().join("link");
    std::os::unix::fs::symlink(&root, &link).unwrap();
    let dwarfdump = dwarfdump_bin();

    let inspect = |name: &str, expected_src: Option<&str>| {
        let rlib = sb.join("inspected.rlib");
        fs::copy(find_hashed_rlib(&root.join("target/debug"), name).unwrap(), &rlib).unwrap();
        let obj = extract_first_object(&rlib);
        let dump = |sec: &str| { let o = Command::new(&dwarfdump).arg(sec).arg(&obj).output().unwrap(); assert!(o.status.success()); common::stdout(&o) };
        let (info, lines) = (dump("--debug-info"), dump("--debug-line"));
        let dirs: BTreeSet<&str> = info.lines().filter_map(|l| l.trim().strip_prefix("DW_AT_comp_dir")).collect();
        assert_eq!(dirs, BTreeSet::from(["\t(\".\")"]), "{info}");
        if std::env::var_os("FORGE_BACKEND").is_some() { assert!(info.contains("forge (rustc_codegen_forge)"), "{info}"); }
        if let Some(src) = expected_src { assert!(table_files(&lines).iter().any(|f| f == src), "{src}: {lines}"); }
        for p in [&root, &link] { let s = p.to_str().unwrap(); assert!(!info.contains(s) && !lines.contains(s)); }
        assert!(!info.contains("/forge-workspace") && !lines.contains("/forge-workspace"));
    };

    for (i, spelled) in [&root, &link].into_iter().enumerate() {
        let home = sb.join(format!("home-{i}"));
        let manifest = spelled.join("Cargo.toml");
        let _ = fs::remove_dir_all(root.join("target"));
        let (_, m) = sb.build(sb.path(), &["build", "-p", "tool", "--manifest-path", manifest.to_str().unwrap()], &[("FORGE_HOME", home.to_str().unwrap())]);
        for (n, src) in [("base", "crates/base/src/lib.rs"), ("generated", "/forge-out-dir/generated/gen.rs")] { assert!(m.contains(&(n.into(), "stored".into()))); inspect(n, Some(src)); }
    }
    let _ = fs::remove_dir_all(root.join("target"));
    assert!(sb.build(&root, &["build", "-p", "base"], &[("FORGE_HOME", sb.join("home-incr").to_str().unwrap()), ("FORGE_STORE_INCREMENTAL", "1")]).1.contains(&("base".into(), "stored".into())));
    inspect("base", None);
}

#[test]
#[cfg(target_os = "macos")]
fn macos_proc_macro_debug_map_drivers_and_direct_linkers() {
    let sb = RelocSandbox::new("debug-proc-macro");
    let all = ["app", "dep", "mac"];
    let stored = all.iter().map(|n| ((*n).into(), "stored".into())).collect::<Vec<_>>();
    let a = sb.proc_macro_checkout("first", "");
    assert_eq!(sb.build(&a, &["build"], &[]), (set(&[]), stored));
    let dylib = fs::read(find_dylib(&a.join("target/debug"), "mac").unwrap()).unwrap();
    assert!(contains_bytes(&dylib, b"\0target/debug/"));
    let a_real = a.canonicalize().unwrap();
    for r in [&a, &a_real] { assert!(!contains_bytes(&dylib, r.to_str().unwrap().as_bytes())); }

    fs::remove_dir_all(a.join("target")).unwrap();
    let b = sb.proc_macro_checkout("second", "");
    assert!(sb.build(&a, &["build"], &[]) == (set(&all), vec![]) && sb.build(&b, &["build"], &[]) == (set(&all), vec![]) && run(&b.join("target/debug/app")) == "7");
    let (h, m) = sb.build(&b, &["build"], &[("CARGO_TARGET_DIR", "target-alt")]);
    assert!(!h.contains("mac") && m.contains(&("mac".into(), "stored".into())));

    let real = sb.path().canonicalize().unwrap();
    let (one, two) = (real.join("one"), real.join("two"));
    assert!(sb.build(&a, &["build"], &[("CARGO_TARGET_DIR", one.to_str().unwrap())]).1.contains(&("mac".into(), "stored".into())));
    assert!(sb.build(&b, &["build"], &[("CARGO_TARGET_DIR", two.to_str().unwrap())]) == (set(&all), vec![]) && run(&two.join("debug/app")) == "7");

    let target = real.join("third/target");
    let c = sb.proc_macro_checkout("third", &format!("#[proc_macro]\npub fn at(_: proc_macro::TokenStream) -> proc_macro::TokenStream {{ {:?}.parse().unwrap() }}\n", target.to_str().unwrap()));
    for _ in 0..2 {
        let (h, m) = sb.build(&c, &["build"], &[]);
        assert!(!h.contains("mac") && m.contains(&("mac".into(), "output embeds the target directory".into())));
        fs::remove_dir_all(c.join("target")).unwrap();
    }

    let libdir = PathBuf::from(common::stdout(&Command::new(common::toolchain_rustc()).args(["--print", "target-libdir"]).output().unwrap()).trim());
    let lld = libdir.parent().unwrap().join("bin/gcc-ld/ld64.lld");
    for (name, extra) in [("clang", format!("\x1f-Clink-arg=-fuse-ld={}", lld.display())), ("clang-21", String::new())] {
        let s = RelocSandbox::new(name);
        let (x, y, driver) = (s.proc_macro_checkout("first", ""), s.proc_macro_checkout("second-checkout", ""), s.join(name));
        common::fake_script(&driver, "printf '%s\\n' \"$@\" >> link-args\nexec /usr/bin/clang \"$@\"");
        let flags = format!("-Clinker={}{extra}", driver.display());
        for (prof, dir) in [("dev", "debug"), ("release", "release")] {
            s.build(&x, &["build", "--profile", prof], &[("CARGO_ENCODED_RUSTFLAGS", flags.as_str())]);
            assert!(s.build(&y, &["build", "--profile", prof], &[("CARGO_ENCODED_RUSTFLAGS", flags.as_str())]) == (set(&all), vec![]) && run(&y.join("target").join(dir).join("app")) == "7");
        }
        let log = fs::read_to_string(x.join("link-args")).unwrap();
        assert!(log.lines().any(|l| l.starts_with("-Wl,-install_name,@rpath/libmac-")) && log.lines().any(|l| l == "-Wl,-S") && log.lines().any(|l| l == "-Wl,-oso_prefix,."));
    }

    for linker in ["rust-lld", "ld"] {
        let s = RelocSandbox::new(linker);
        let ws = s.proc_macro_checkout("direct", "");
        fs::write(ws.join("app/build.rs"), "fn main() {}\n").unwrap();
        s.build(&ws, &["build", "--release"], &[("RUSTFLAGS", &format!("-Clinker={linker}"))]);
        assert_eq!(run(&ws.join("target/release/app")), "7");
    }
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires FORGE_BACKEND, Zig, cargo-zigbuild and both Darwin targets runnable"]
fn macos_zig_drivers_link_both_architectures() {
    assert!(std::env::var_os("FORGE_BACKEND").is_some());
    for arch in ["aarch64", "x86_64"] {
        let target = format!("{arch}-apple-darwin");
        for command in ["zigbuild", "build"] {
            let s = RelocSandbox::new(&format!("{command}-{arch}"));
            let (ws, wrapper) = (s.proc_macro_checkout("zig", ""), s.join("zig-cc"));
            let key = format!("CARGO_TARGET_{}_LINKER", target.to_uppercase().replace('-', "_"));
            let mut env = Vec::new();
            if command == "build" { common::fake_script(&wrapper, &format!("exec zig cc -target {arch}-macos \"$@\"")); env.push((key.as_str(), wrapper.to_str().unwrap())); }
            for (prof, dir) in [("dev", "debug"), ("release", "release")] {
                s.build(&ws, &[command, "--target", &target, "--profile", prof], &env);
                assert_eq!(run(&ws.join("target").join(&target).join(dir).join("app")), "7");
            }
        }
    }
}

#[test]
#[cfg(unix)]
fn fourth_worktree_hardlink_noop_rebuild_is_fresh() {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    use std::time::{Duration, SystemTime};
    fn set_tree_mtime(root: &Path, t: SystemTime) {
        for e in fs::read_dir(root).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() { set_tree_mtime(&p, t); } else if let Ok(f) = fs::File::options().write(true).open(&p) { let _ = f.set_modified(t); }
        }
    }
    const MINI: &[(&str, &str)] = &[
        ("Cargo.toml", "[workspace]\nmembers = [\"crates/*\"]\nresolver = \"2\"\n"),
        ("crates/mylib/Cargo.toml", "[package]\nname = \"mylib\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
        ("crates/mylib/src/lib.rs", "pub fn answer() -> u32 { 42 }\n"),
        ("crates/app/Cargo.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nmylib = { path = \"../mylib\" }\n"),
        ("crates/app/src/main.rs", "fn main() { println!(\"{}\", mylib::answer()); }\n"),
    ];
    let sb = RelocSandbox::new("wt4-hardlink-fresh");
    let old = SystemTime::now() - Duration::from_secs(30);
    let [wt1, wt2, wt3, wt4] = ["wt1", "wt2", "wt3", "wt4"].map(|n| { let r = sb.0.write_files(n, MINI); set_tree_mtime(&r, old); r });
    let env = [("FORGE_STORE_LINK_MODE", "hardlink")];

    let (h1, m1) = sb.build(&wt1, &["build"], &env);
    assert!(h1.is_empty() && names(&m1).is_superset(&set(&["mylib", "app"])));
    std::thread::sleep(Duration::from_millis(50));
    let (h2, m2) = sb.build(&wt2, &["build"], &env);
    assert!(h2.is_superset(&set(&["mylib", "app"])) && m2.is_empty());
    let rlib2 = fs::symlink_metadata(find_hashed_rlib(&wt2.join("target/debug"), "mylib").unwrap()).unwrap();
    let bin2 = fs::symlink_metadata(wt2.join("target/debug/app")).unwrap();
    assert!(rlib2.permissions().mode() & 0o777 == 0o444 && rlib2.nlink() >= 2 && bin2.permissions().mode() & 0o777 == 0o755);
    let mut seen_bins = BTreeSet::from([bin2.ino()]);

    std::thread::sleep(Duration::from_millis(1100));
    for (idx, wt) in [(3u64, &wt3), (4u64, &wt4)] {
        let (h, m) = sb.build(wt, &["build"], &env);
        let rmd = fs::symlink_metadata(find_hashed_rlib(&wt.join("target/debug"), "mylib").unwrap()).unwrap();
        let bmd = fs::symlink_metadata(wt.join("target/debug/app")).unwrap();
        assert!(h.is_superset(&set(&["mylib", "app"])) && m.is_empty() && rmd.ino() == rlib2.ino() && rmd.nlink() >= idx && rmd.permissions().mode() & 0o777 == 0o444);
        assert!(seen_bins.insert(bmd.ino()) && bmd.permissions().mode() & 0o777 == 0o755 && sb.build(wt, &["build"], &env) == (set(&[]), vec![]) && run(&wt.join("target/debug/app")) == "42");
    }
}

#[test]
#[cfg(unix)]
fn rust_dylib_reexporting_manifest_reader_is_tracked_and_invalidates() {
    let mk = |sb: &RelocSandbox, name: &str, ver: &str| sb.0.write_files(name, &[
        ("Cargo.toml", "[workspace]\nmembers = [\"crates/*\"]\nresolver = \"2\"\n"),
        ("crates/reader/Cargo.toml", "[package]\nname = \"reader\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n"),
        ("crates/reader/src/lib.rs", "#[proc_macro]\npub fn manifest_ver(_: proc_macro::TokenStream) -> proc_macro::TokenStream {\n    let d = std::env::var(\"CARGO_MANIFEST_DIR\").unwrap();\n    let t = std::fs::read_to_string(format!(\"{d}/Cargo.toml\")).unwrap();\n    format!(\"{:?}\", t.lines().find(|l| l.starts_with(\"version\")).unwrap_or(\"unknown\").trim()).parse().unwrap()\n}\n"),
        ("crates/reexport_dylib/Cargo.toml", "[package]\nname = \"reexport_dylib\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\ncrate-type = [\"dylib\"]\n[dependencies]\nreader = { path = \"../reader\" }\n"),
        ("crates/reexport_dylib/src/lib.rs", "pub use reader::manifest_ver;\n"),
        ("crates/consumer/Cargo.toml", &format!("[package]\nname = \"consumer\"\nversion = \"{ver}\"\nedition = \"2021\"\n[dependencies]\nreexport_dylib = {{ path = \"../reexport_dylib\" }}\n")),
        ("crates/consumer/src/lib.rs", "pub fn ver() -> &'static str { reexport_dylib::manifest_ver!() }\n"),
        ("crates/app/Cargo.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nconsumer = { path = \"../consumer\" }\n"),
        ("crates/app/src/main.rs", "fn main() { println!(\"{}\", consumer::ver()); }\n"),
    ]);
    let sb = RelocSandbox::new("dylib-reexport-mr");
    let (a, b, env) = (mk(&sb, "co-a", "0.1.0"), mk(&sb, "co-b", "0.2.0"), [("RUSTFLAGS", "-C prefer-dynamic")]);
    let run_app = |cwd: &Path| { let o = sb.forge(cwd, &["run", "--release", "-p", "app"], &env); assert!(o.status.success(), "{}", common::stderr(&o)); common::stdout(&o).trim().to_string() };

    let (ha, ma) = sb.build(&a, &["build", "--release"], &env);
    assert!(ha.is_empty() && ma.contains(&("reader".into(), "stored".into())) && ma.contains(&("consumer".into(), "stored for this checkout only".into())));
    let dylib = find_dylib(&a.join("target/release"), "reexport_dylib").unwrap();
    let sidecar = dylib.parent().unwrap().join(".forge-ids").join(format!("{}.manifest-reader", dylib.file_name().unwrap().to_string_lossy()));
    assert!(fs::read_to_string(&sidecar).unwrap().starts_with("2\t1\t") && run_app(&a) == "version = \"0.1.0\"");
    assert!(names(&sb.build(&b, &["build", "--release"], &env).1).contains("consumer") && run_app(&b) == "version = \"0.2.0\"");
    let bm = b.join("crates/consumer/Cargo.toml");
    fs::write(&bm, fs::read_to_string(&bm).unwrap().replace("0.2.0", "0.3.0")).unwrap();
    assert_eq!(run_app(&b), "version = \"0.3.0\"");
}

#[test]
#[cfg(unix)]
fn portable_incremental_warm_first_edit_and_store_gc() {
    if !portable_sessions_available() { return; }
    let use_llvm_only = std::env::var_os("FORGE_BACKEND").is_none();
    let sb = RelocSandbox::new("portable-incr-e2e");
    let (wt1, wt2, wt3) = (sb.multi_mod("wt1"), sb.multi_mod("wt2"), sb.multi_mod("wt3"));
    let (on, store) = ([("FORGE_STORE_INCREMENTAL", "1")], sb.join("home/store"));

    let (h1, m1) = sb.build(&wt1, &["build"], &on);
    assert!(h1.is_empty() && m1.contains(&("big".into(), "stored".into())) && m1.contains(&("app".into(), "stored".into())));
    let (big_dir, wt1_big_sess, _) = finalized_sessions_under(&wt1.join("target/debug/incremental")).into_iter().find(|(c, _, _)| c.starts_with("big-")).unwrap();
    assert!(collect_store_records(&store, "units").iter().all(|t| !t.contains("incr-dir\t") && !t.contains("incr\t")));
    let mut shas = Vec::new();
    for text in collect_store_records(&store, "incr") {
        assert!(text.starts_with("forge-incr\t2\n"), "{text}");
        for rest in text.lines().filter_map(|l| l.strip_prefix("pack\t")) {
            let p: Vec<&str> = rest.split('\t').collect();
            let (comp, raw, cnt): (u64, u64, u32) = (p[1].parse().unwrap(), p[2].parse().unwrap(), p[3].parse().unwrap());
            assert!(comp > 0 && comp < raw && cnt > 0);
            shas.push(p[0].to_string());
        }
    }
    assert!(!shas.is_empty());
    for sha in &shas {
        let pack = store.join("v2/incr-packs").join(&sha[..2]).join(format!("{sha}.zst"));
        assert!(pack.is_file() && !store.join("v2/blobs").join(&sha[..2]).join(sha).exists() && zstd::stream::decode_all(fs::read(&pack).unwrap().as_slice()).unwrap().starts_with(b"FINCR002"));
    }
    assert_no_pack_names(&store, &wt1);

    // Cold build in wt2 hits store lazily (only `.forge-pending/*.ptr`); Edit 1 materializes & reuses unchanged `fb` CGU with zero path leaks.
    let (h2, m2) = sb.build(&wt2, &["build"], &on);
    let wt2_incr = wt2.join("target/debug/incremental");
    assert!(h2.is_superset(&set(&["big", "app"])) && m2.is_empty() && run(&wt2.join("target/debug/app")) == "crates/big/src/lib.rs 11 37");
    assert!(finalized_sessions_under(&wt2_incr).is_empty() && pending_ptrs_under(&wt2_incr).iter().any(|p| p.starts_with("big")));

    fs::write(wt2.join("crates/big/src/a.rs"), "#[inline(never)] pub fn fa(x: u32) -> u32 { x + 99 }\n").unwrap();
    let edit_env: &[(&str, &str)] = if use_llvm_only { &[("FORGE_STORE_INCREMENTAL", "1"), ("RUSTC_LOG", "rustc_codegen_ssa::base=info")] } else { &on };
    let out = sb.forge(&wt2, &["build"], edit_env);
    let err = common::stderr(&out);
    assert!(out.status.success() && !err.contains("could not create session directory lock file") && !err.contains("completely ignoring cache"), "{err}");
    if use_llvm_only { assert!(err.contains("codegen_instance(fa)") && !err.contains("codegen_instance(fb)"), "{err}"); }
    assert!(!pending_ptrs_under(&wt2_incr).iter().any(|p| p.starts_with("big")));
    assert!(finalized_sessions_under(&wt2_incr).into_iter().find(|(c, _, _)| c == &big_dir).unwrap().1 != wt1_big_sess && run(&wt2.join("target/debug/app")) == "crates/big/src/lib.rs 109 37");
    let wt1_real = wt1.canonicalize().unwrap();
    for art in [find_hashed_rlib(&wt2.join("target/debug"), "big").unwrap(), wt2.join("target/debug/app")] {
        let data = fs::read(&art).unwrap();
        assert!(!contains_bytes(&data, wt1.to_str().unwrap().as_bytes()) && !contains_bytes(&data, wt1_real.to_str().unwrap().as_bytes()));
    }

    // Store hit never clobbers an existing local finalized session in wt3.
    let local_sess = wt3.join("target/debug/incremental").join(&big_dir).join("s-existing-1-0000");
    fs::create_dir_all(&local_sess).unwrap(); fs::write(local_sess.join("sentinel.bin"), b"keep").unwrap(); fs::write(wt3.join("target/debug/.forge-seeded"), b"").unwrap();
    let (h3, m3) = sb.build(&wt3, &["build"], &on);
    assert!(h3.is_superset(&set(&["big", "app"])) && m3.is_empty() && fs::read(local_sess.join("sentinel.bin")).unwrap() == b"keep");
    assert!(!wt3.join("target/debug/incremental").join(&big_dir).join(&wt1_big_sess).exists() && !pending_ptrs_under(&wt3.join("target/debug/incremental")).iter().any(|p| p.starts_with("big")));

    // `store verify` and `store gc --max-size 0` leave 0 orphans.
    assert!(sb.forge_cmd(&wt2, &["store", "verify"], &on).status.success() && sb.forge_cmd(&wt2, &["store", "gc", "--max-size", "0"], &on).status.success());
    let blobs: usize = fs::read_dir(store.join("v2/blobs")).into_iter().flatten().flatten().flat_map(|s| fs::read_dir(s.path()).into_iter().flatten().flatten()).filter(|e| e.file_type().is_ok_and(|t| t.is_file())).count();
    assert!(blobs == 0 && collect_store_records(&store, "units").is_empty() && collect_store_records(&store, "incr").is_empty() && collect_store_incr_packs(&store).is_empty());

    // `--no-llvm-fallback` refusal preserves `.forge-seeded` and stages no pending pointer (nightly).
    if Command::new(common::toolchain_rustc()).arg("-vV").output().is_ok_and(|o| { let s = common::stdout(&o); s.contains("nightly") || s.contains("dev") }) {
        let s = RelocSandbox::new("strict-pending");
        let (p1, p2, plugin) = (s.multi_mod("wt1"), s.multi_mod("wt2"), s.0.write("backend/plugin", "never loaded"));
        let cargo = common::toolchain_cargo().to_string_lossy().into_owned();
        let env = [("FORGE_BACKEND", plugin.to_str().unwrap()), ("FORGE_ALLOW_UNTRUSTED_BACKEND", "1"), ("FORGE_CARGO", cargo.as_str()),
            ("FORGE_STORE_INCREMENTAL", "1"), ("RUSTFLAGS", "-Zcodegen-backend=llvm"), ("FORGE_VERBOSE", "1"), ("CARGO_NET_OFFLINE", "true")];
        assert_eq!(s.forge_cmd(&p1, &["build"], &env).status.code(), Some(0));
        let prof = p2.join("target/debug"); fs::create_dir_all(&prof).unwrap(); fs::write(prof.join(".forge-seeded"), "").unwrap();
        let r = s.forge_cmd(&p2, &["build", "--no-llvm-fallback"], &env);
        let rlog = common::stderr(&r);
        assert!(r.status.code() == Some(101) && rlog.contains("and --no-llvm-fallback forbids that") && !rlog.contains("forge:   hit ") && prof.join(".forge-seeded").is_file() && pending_ptrs_under(&prof.join("incremental")).is_empty());
        let ok = s.forge_cmd(&p2, &["build"], &env);
        assert!(ok.status.code() == Some(0) && common::stderr(&ok).contains("forge:   hit big ") && !prof.join(".forge-seeded").exists() && pending_ptrs_under(&prof.join("incremental")).iter().any(|p| p.starts_with("big")));
    }
}

#[test]
#[cfg(unix)]
fn portable_incremental_modes_boundaries_and_stable_bootstrap_guard() {
    let can_remap = portable_sessions_available();
    let sb = RelocSandbox::new("store-incr-modes");
    let [wt1, wt2, wt3, wt4, wt5, wt_off, wt_ci, wt_zero] = ["wt1", "wt2", "wt3", "wt4", "wt5", "wt-off", "wt-ci", "wt-zero"].map(|n| sb.multi_mod(n));

    // Default outside CI stores packs when remap is available; wt2 gets lazy ptr; `=0` hits without staging ptr.
    assert!(sb.build(&wt1, &["build"], &[]).1.contains(&("big".into(), "stored".into())));
    assert_eq!(!collect_store_records(&sb.join("home/store"), "incr").is_empty(), can_remap);
    assert!(sb.build(&wt2, &["build"], &[]).0.contains("big"));
    assert_eq!(pending_ptrs_under(&wt2.join("target/debug/incremental")).iter().any(|p| p.starts_with("big")), can_remap);
    let (h5, m5) = sb.build(&wt5, &["build"], &[("FORGE_STORE_INCREMENTAL", "0")]);
    assert!(h5.is_superset(&set(&["big", "app"])) && m5.is_empty() && pending_ptrs_under(&wt5.join("target/debug/incremental")).is_empty());

    // Cold `=0`, CI default (`GITHUB_ACTIONS=true`), and `FORGE_STORE_INCR_MAX_SIZE=0` store no packs; CI + `=1` stores packs.
    for (wt, hname, extra) in [
        (&wt_off, "home-off", vec![("FORGE_STORE_INCREMENTAL", "0")]),
        (&wt_ci, "home-ci", vec![("GITHUB_ACTIONS", "true")]),
        (&wt_zero, "home-zero", vec![("FORGE_STORE_INCR_MAX_SIZE", "0"), ("FORGE_STORE_INCREMENTAL", "1")]),
    ] {
        let h = sb.join(hname);
        let mut env = vec![("FORGE_HOME", h.to_str().unwrap())]; env.extend(extra);
        assert!(sb.build(wt, &["build"], &env).1.contains(&("big".into(), "stored".into())) && collect_store_incr_packs(&h.join("store")).is_empty());
    }
    let home2 = sb.join("home2");
    let h2s = home2.to_str().unwrap();
    sb.build(&wt3, &["build"], &[("FORGE_HOME", h2s), ("GITHUB_ACTIONS", "true"), ("FORGE_STORE_INCREMENTAL", "1")]);
    assert_eq!(!collect_store_incr_packs(&home2.join("store")).is_empty(), can_remap);
    let (h4, m4) = sb.build(&wt4, &["build"], &[("FORGE_HOME", h2s), ("GITHUB_ACTIONS", "true")]);
    assert!(h4.is_superset(&set(&["big", "app"])) && m4.is_empty() && pending_ptrs_under(&wt4.join("target/debug/incremental")).is_empty());

    // Non-workspace dependencies never enter `v2/incr/`.
    if can_remap {
        let s = RelocSandbox::new("ws-only-incr");
        let ext = s.0.write_crate("ext_dep", "ext_dep", "src/lib.rs", "pub fn ext_val() -> u32 { 7 }\n", "");
        let ws = s.0.write_crate("ws", "ws_app", "src/main.rs", "fn main() { println!(\"{}\", ext_dep::ext_val()); }\n", &format!("[dependencies]\next_dep = {{ path = \"{}\" }}\n", ext.display()));
        let (_, m) = s.build(&ws, &["build"], &[]);
        let recs = collect_store_records(&s.join("home/store"), "incr");
        assert!(m.contains(&("ws_app".into(), "stored".into())) && m.contains(&("ext_dep".into(), "stored".into())));
        assert!(recs.iter().any(|r| r.contains("crate-dir\tws_app-")) && recs.iter().all(|r| !r.contains("ext_dep")) && collect_store_incr_packs(&s.join("home/store")).len() == 1);
    }

    // Stable `--llvm` with `FORGE_STORE_INCREMENTAL=1` never enables `RUSTC_BOOTSTRAP=1`.
    if let Some(cargo) = Command::new("rustup").args(["which", "--toolchain", "1.100.1", "cargo"]).output().ok()
        .filter(|o| o.status.success()).map(|o| common::stdout(&o).trim().to_string()).filter(|s| !s.is_empty())
    {
        let s = RelocSandbox::new("stable-no-bootstrap");
        let ws = s.0.write_crate("ws", "unstable_check", "src/lib.rs", "#![feature(specialization)]\npub trait Foo { fn f(&self) -> i32; }\nimpl<T> Foo for T { default fn f(&self) -> i32 { 1 } }\n", "");
        let o = s.forge(&ws, &["build", "--llvm"], &[("FORGE_CARGO", &cargo), ("FORGE_STORE_INCREMENTAL", "1")]);
        let e = common::stderr(&o);
        assert!(!o.status.success() && (e.contains("E0554") || e.contains("may not be used on the stable release channel")), "{e}");
    }
}

#[test]
#[cfg(unix)]
fn automatic_chunks_repair_and_restore_across_checkouts() {
    use std::collections::BTreeMap;
    use std::os::unix::fs::PermissionsExt;
    if !portable_sessions_available() || std::env::var_os("FORGE_BACKEND").is_some() { return; }

    let sb = RelocSandbox::new("repair-incremental");
    let store = sb.join("home/store");
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let data: Vec<u8> = std::iter::repeat_with(|| { state ^= state << 13; state ^= state >> 7; state ^= state << 17; state.to_le_bytes() }).take(1 << 20).flatten().collect();
    let edit = |r: &Path, rev: u8| fs::write(r.join("crates/big/src/a.rs"), format!("#[inline(never)] pub fn fa(x: u32) -> u32 {{ x + {rev} }}\n")).unwrap();
    let checkout = |name: &str, rev: u8| {
        let r = sb.multi_mod(name);
        fs::write(r.join("crates/big/src/data.bin"), &data).unwrap();
        fs::write(r.join("crates/big/src/b.rs"), "#[used]\npub static DATA: [u8; 8 << 20] = *include_bytes!(\"data.bin\");\n").unwrap();
        edit(&r, rev); r
    };
    let build = |r: &Path| { let o = sb.forge(r, &["build", "-p", "big"], &[]); let l = common::stderr(&o); assert!(o.status.success() && !l.contains("completely ignoring cache"), "{l}"); l };
    let block_ids = |rec: &str| -> BTreeSet<String> { rec.lines().filter_map(|l| l.strip_prefix("chunk\t")).map(str::to_owned).collect() };
    let block_path = |id: &str| store.join("v2/incr-packs").join(&id[..2]).join(format!("{id}.chunk"));

    let (mut revisions, mut damaged) = (Vec::new(), BTreeMap::new());
    for rev in 1..=3 {
        assert_eq!(pack_fates(&build(&checkout(&format!("cold-{rev}"), rev))), [("big".into(), "stored".into())]);
        let recs = collect_store_records(&store, "incr");
        assert!(recs.len() == usize::from(rev) && recs.iter().all(|r| r.starts_with("forge-incr\t3\n")));
        revisions.push(recs.iter().map(|r| block_ids(r)).find(|ids| !revisions.contains(ids)).unwrap());
        if rev == 2 {
            for id in revisions[0].intersection(&revisions[1]) {
                let frame = fs::read(block_path(id)).unwrap();
                if frame.len() > 1 << 20 { fs::write(block_path(id), []).unwrap(); damaged.insert(id.clone(), frame); }
            }
            assert!(damaged.len() >= 6);
        }
    }
    let mut repaired = Vec::new();
    for (id, frame) in &damaged {
        let bp = block_path(id); let now = fs::read(&bp).unwrap();
        if revisions[2].contains(id) { assert_eq!(now, *frame); repaired.push(bp); } else { assert!(now.is_empty()); fs::write(&bp, frame).unwrap(); }
    }
    assert!(repaired.len() >= 6);

    for rev in [1, 3] {
        let r = checkout(&format!("hit-{rev}"), rev);
        assert!(build(&r).contains("forge:   hit big "));
        let incr = r.join("target/debug/incremental");
        assert_eq!(pending_ptrs_under(&incr).len(), 1);
        edit(&r, rev + 10);
        assert!(pack_fates(&build(&r)) == [("big".into(), "restored".into())] && pending_ptrs_under(&incr).is_empty() && finalized_sessions_under(&incr).len() == 1);
    }

    let blocked = repaired.iter().find(|b| {
        let raw = zstd::stream::decode_all(fs::read(b).unwrap().as_slice()).unwrap();
        data.windows(16).position(|w| w == &raw[..16]).is_some_and(|at| data[at..].starts_with(&raw))
    }).unwrap();
    fs::set_permissions(blocked, fs::Permissions::from_mode(0o000)).unwrap();
    if fs::read(blocked).is_ok() { return; }
    let known = collect_store_records(&store, "incr").len();
    for rev in [21, 22] { assert_eq!(pack_fates(&build(&checkout(&format!("cold-{rev}"), rev))), [("big".into(), "stored".into())]); }
    let recs = collect_store_records(&store, "incr");
    assert!(recs.len() == known + 2 && recs.iter().filter(|r| r.starts_with("forge-incr\t2\n")).count() == 2 && blocked.metadata().unwrap().permissions().mode() & 0o777 == 0);
    let r = checkout("hit-22", 22); build(&r); edit(&r, 32);
    assert_eq!(pack_fates(&build(&r)), [("big".into(), "restored".into())]);
}

#[test]
fn outside_target_dirs_share_packs_warm_edits_and_block_leaks() {
    if !portable_sessions_available() { return; }
    let sb = RelocSandbox::new("outside-target-packs");
    let outside = plain_canonical(sb.path());
    let (wt1, wt2) = (sb.multi_mod(outside.join("wt1")), sb.multi_mod(outside.join("wt2")));
    let (t1, t2, store) = (outside.join("ext1"), sb.join("ext2"), sb.join("home/store"));
    for wt in [&wt1, &wt2] { let m = wt.join("Cargo.toml"); fs::write(&m, format!("{}[profile.dev]\ndebug = false\n", fs::read_to_string(&m).unwrap())).unwrap(); }
    let build = |cwd: &Path, target: &Path, extra: &[(&str, &str)]| {
        let mut env = vec![("FORGE_STORE_INCREMENTAL", "1"), ("CARGO_TARGET_DIR", target.to_str().unwrap())]; env.extend_from_slice(extra);
        let o = sb.forge(cwd, &["build", "-p", "big"], &env); let l = common::stderr(&o);
        assert!(o.status.success() && !l.contains("completely ignoring cache"), "{l}"); l
    };

    let log = build(&wt1, &t1, &[]);
    assert!(pack_fates(&log) == [("big".into(), "stored".into())] && log.contains("forge: incremental packs: 1 stored ("));
    assert!(collect_store_incr_packs(&store).len() == 1 && collect_store_records(&store, "incr").len() == 1);
    for d in [&wt1, &t1] { assert_no_pack_names(&store, d); }

    assert!(build(&wt2, &t2, &[]).contains("forge:   hit big "));
    let incr2 = t2.join("debug/incremental");
    assert!(finalized_sessions_under(&incr2).is_empty() && pending_ptrs_under(&incr2).len() == 1);

    fs::write(wt2.join("crates/big/src/a.rs"), "#[inline(never)] pub fn fa(x: u32) -> u32 { x + 99 }\n").unwrap();
    let log = build(&wt2, &t2, &[("FORGE_TIME", "1")]);
    assert!(pack_fates(&log) == [("big".into(), "restored".into())] && pending_ptrs_under(&incr2).is_empty() && finalized_sessions_under(&incr2).len() == 1);
    let (home3, t3) = (outside.join("other-home"), sb.join("ext3"));
    let all = build(&wt2, &t3, &[("FORGE_TIME", "1"), ("FORGE_HOME", home3.to_str().unwrap())]);
    assert_eq!(pack_fates(&all), [("big".into(), "stored".into())]);
    for d in [&wt2, &t3] { assert_no_pack_names(&home3.join("store"), d); }
    if std::env::var_os("FORGE_BACKEND").is_some() {
        let cgus = |l: &str| l.lines().filter_map(|x| x.strip_prefix("[forge] cgu ")?.split_once(':').map(|(c, _)| c.to_string())).collect::<BTreeSet<_>>().len();
        assert!(cgus(&log) == 1 && cgus(&all) > 1);
    }
    assert!(!build(&wt2, &t2, &[]).contains("forge:   miss "));

    #[cfg(unix)]
    {
        let use_llvm_only = std::env::var_os("FORGE_BACKEND").is_none();
        // Verify warm Edit 1 on wt1 reuses unchanged cold `.o` objects in external target dir.
        let cold_o = session_object_files(&t1.join("debug/incremental"), "big");
        assert!(!cold_o.is_empty());
        fs::write(wt1.join("crates/big/src/a.rs"), "#[inline(never)] pub fn fa(x: u32) -> u32 { x + 77 }\n").unwrap();
        build(&wt1, &t1, &[]);
        if use_llvm_only { assert!(!cold_o.is_disjoint(&session_object_files(&t1.join("debug/incremental"), "big"))); }

        // Sessions naming checkout, external target dir, or OUT_DIR are skipped with clear reasons & surfaced in `forge timings`.
        let sl = RelocSandbox::new("outside-target-leaks");
        let out_l = sl.path().canonicalize().unwrap();
        let (ws, target) = (sl.multi_mod(out_l.join("ws")), out_l.join("ext"));
        for (n, code) in [
            ("place", "#[inline(never)] pub fn place() -> String { env!(\"CARGO_MANIFEST_DIR\").to_string() }\n"),
            ("place_length", "pub const LENGTH: usize = env!(\"CARGO_MANIFEST_DIR\").len();\n"),
            ("mark", "#[inline(never)] pub fn mark() -> String { env!(\"MARK\").to_string() }\n"),
            ("mark_length", "pub const LENGTH: usize = env!(\"MARK\").len();\n"),
            ("generated", "include!(concat!(env!(\"OUT_DIR\"), \"/gen.rs\"));\n"),
        ] { sl.0.write_crate(ws.join("crates").join(n), n, "src/lib.rs", code, ""); }
        fs::write(ws.join("crates/generated/build.rs"), FILES.iter().find(|(f, _)| *f == "crates/generated/build.rs").unwrap().1).unwrap();
        let mark = target.join("mark");
        let env = [("FORGE_STORE_INCREMENTAL", "1"), ("CARGO_TARGET_DIR", target.to_str().unwrap()), ("MARK", mark.to_str().unwrap())];
        let o = sl.forge(&ws, &["build"], &env); let log = common::stderr(&o); assert!(o.status.success(), "{log}");
        let fates = pack_fates(&log);
        let fate = |n: &str| fates.iter().find(|(k, _)| k == n).unwrap().1.as_str();
        let out_dir_msg = "the crate has a build script, and its OUT_DIR is in the target directory";
        assert_eq!(fate("big"), "stored");
        for n in ["place", "place_length"] { assert_eq!(fate(n), format!("skipped: the session names {}", ws.display())); }
        for n in ["mark", "mark_length"] { assert_eq!(fate(n), "skipped: the crate is not stored (output embeds the target directory)"); }
        assert!(fate("generated") == format!("skipped: {out_dir_msg}") && log.contains(&format!("forge:      1  {out_dir_msg}: generated")));
        for d in [&ws, &target] { assert_no_pack_names(&sl.join("home/store"), d); }
        let sess = finalized_sessions_under(&target.join("debug/incremental"));
        for n in ["place_length", "generated"] { assert!(sess.iter().any(|(c, _, _)| c.starts_with(&format!("{n}-")))); }

        let (cargo, backend) = (common::toolchain_cargo().to_string_lossy().into_owned(), std::env::var("FORGE_BACKEND").ok());
        for (sub, says) in [("timings", true), ("build", false)] {
            let (h, td) = (out_l.join(format!("{sub}-home")), out_l.join(format!("{sub}-ext")));
            let mut e = env.to_vec();
            e.extend([("FORGE_HOME", h.to_str().unwrap()), ("CARGO_TARGET_DIR", td.to_str().unwrap()), ("CARGO_NET_OFFLINE", "true"), ("FORGE_CARGO", &cargo)]);
            let mut a = vec![sub];
            match &backend { Some(p) => e.push(("FORGE_BACKEND", p)), None => a.push("--llvm") }
            assert_eq!(common::stderr(&sl.forge_cmd(&ws, &a, &e)).contains("forge: incremental packs: "), says);
        }

        // Untracked `build.rs` watching workspace still warms local Edit 1.
        let wu = sl.multi_mod("untracked");
        fs::write(wu.join("crates/big/build.rs"), "fn main() { println!(\"cargo:rerun-if-changed=../..\"); }\n").unwrap();
        let eu: &[(&str, &str)] = if use_llvm_only { &[("FORGE_STORE_INCREMENTAL", "1")] } else { &[] };
        assert!(sl.build(&wu, &["build"], eu).1.contains(&("big".into(), "untracked build input".into())));
        let cold_u = session_object_files(&wu.join("target/debug/incremental"), "big");
        fs::write(wu.join("crates/big/src/a.rs"), "#[inline(never)] pub fn fa(x: u32) -> u32 { x + 99 }\n").unwrap();
        let o = sl.forge(&wu, &["build"], eu);
        assert!(o.status.success() && !common::stderr(&o).contains("completely ignoring cache") && run(&wu.join("target/debug/app")) == "crates/big/src/lib.rs 109 37");
        if use_llvm_only { assert!(!cold_u.is_disjoint(&session_object_files(&wu.join("target/debug/incremental"), "big"))); }
    }
}

#[test]
#[cfg(unix)]
fn cargo_config_build_dir_and_target_dir_resolution() {
    let expect_packs = portable_sessions_available();
    enum Cfg { Home(&'static str), Ws(&'static str), ExternalHash, Env(&'static str, &'static str), ExtTarget }
    for (label, cfg) in [
        ("comment-home", Cfg::Home("[build]\n# build-dir = \"x\"\n# target-dir = \"/unused\"\n")),
        ("bd-ws-literal", Cfg::Ws("[build]\nbuild-dir = \"custom-bd\"\n")),
        ("bd-ws-hash", Cfg::Home("[build]\nbuild-dir = \"{workspace-root}/bd/{workspace-path-hash}\"\n")),
        ("bd-ext-hash", Cfg::ExternalHash),
        ("bd-env", Cfg::Env("CARGO_BUILD_BUILD_DIR", "{workspace-root}/env-bd")),
        ("td-config", Cfg::Ws("[build]\ntarget-dir = \"custom-td\"\n")),
        ("td-env-out", Cfg::ExtTarget),
    ] {
        let sb = RelocSandbox::new(label);
        let base = plain_canonical(sb.path());
        let cargo_home = base.join("cargo-home"); fs::create_dir_all(&cargo_home).unwrap();
        let (wt1, wt2) = (sb.multi_mod(base.join("wt1")), sb.multi_mod(base.join("wt2")));
        let mut owned = vec![("CARGO_HOME", cargo_home.to_string_lossy().into_owned()), ("FORGE_STORE_INCREMENTAL", "1".into())];
        match cfg {
            Cfg::Home(t) => fs::write(cargo_home.join("config.toml"), t).unwrap(),
            Cfg::Ws(t) => for w in [&wt1, &wt2] { fs::create_dir_all(w.join(".cargo")).unwrap(); fs::write(w.join(".cargo/config.toml"), t).unwrap(); },
            Cfg::ExternalHash => fs::write(cargo_home.join("config.toml"), format!("[build]\nbuild-dir = \"{}/ext-bd/{{workspace-path-hash}}\"\n", base.display())).unwrap(),
            Cfg::Env(k, v) => owned.push((k, v.into())),
            Cfg::ExtTarget => owned.push(("CARGO_TARGET_DIR", base.join("ext-td").to_string_lossy().into_owned())),
        }
        let env: Vec<(&str, &str)> = owned.iter().map(|(k, v)| (*k, v.as_str())).collect();
        let out = sb.forge(&wt1, &["build"], &env);
        let err = common::stderr(&out);
        assert!(out.status.success() && !err.contains("incremental packs off:") && err.lines().any(|l| l.starts_with("forge:   miss big ") && l.ends_with(" stored")), "{label}:\n{err}");
        if expect_packs {
            assert!(!collect_store_incr_packs(&sb.join("home/store")).is_empty(), "{label}");
            if label == "bd-ws-hash" { assert!(fs::read_dir(sb.join("home/cache")).unwrap().flatten().any(|e| e.file_name().to_string_lossy().starts_with("build-dir-v1-"))); }
            if matches!(label, "comment-home" | "bd-ext-hash" | "td-config") {
                let (h2, m2) = sb.build(&wt2, &["build"], &env);
                assert!(h2.is_superset(&set(&["big", "app"])) && m2.is_empty(), "{label}");
            }
        }
        if matches!(label, "bd-ws-literal" | "bd-ext-hash") {
            fs::write(wt1.join("crates/big/src/a.rs"), "#[inline(never)] pub fn fa(x: u32) -> u32 { x + 42 }\n").unwrap();
            let (h, m) = sb.build(&wt1, &["build"], &env);
            assert!(h.is_empty() && m.iter().all(|(_, w)| w == "incremental"), "{label}: {m:?}");
        }
    }

    let sb = RelocSandbox::new("unresolved-bd-note");
    let ch = sb.join("cargo-home"); fs::create_dir_all(&ch).unwrap();
    fs::write(ch.join("config.toml"), "[build]\nbuild-dir = \"{unknown-var}/bd\"\n").unwrap();
    let (ws, env) = (sb.multi_mod("ws"), [("CARGO_HOME", ch.to_str().unwrap())]);
    let o = sb.forge(&ws, &["build"], &env); let err = common::stderr(&o);
    let notes: Vec<_> = err.lines().filter(|l| l.starts_with("forge: incremental packs off:")).collect();
    assert!(!o.status.success() && notes.len() == 1 && notes[0].contains("config.toml"), "{err}");
    assert!(!common::stderr(&sb.forge(&ws, &["build", "-q"], &env)).contains("forge: incremental packs off:"));
}

#[test]
fn warm_incremental_error_unmaps_included_workspace_path() {
    if !portable_sessions_available() { return; }
    let sb = RelocSandbox::new("warm-incr-diag-unmap");
    let outside = plain_canonical(sb.path());

    for (label, ext_target, with_bs) in [("ext-plain", true, false), ("int-plain", false, false), ("ext-bs", true, true), ("int-bs", false, true)] {
        let ws = sb.0.write_crate(format!("ws-{label}"), "incl_diag", "src/lib.rs", "include!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/src/included.rs\"));\n", "");
        let included = ws.join("src/included.rs");
        fs::write(&included, "pub fn answer() -> u32 { 42 }\n").unwrap();
        if with_bs { fs::write(ws.join("build.rs"), "fn main() { println!(\"cargo:rerun-if-changed=build.rs\"); }\n").unwrap(); }
        let (target, home) = (outside.join(format!("target-{label}")), sb.join(format!("home-{label}")));
        let mut env = vec![("FORGE_STORE_INCREMENTAL", "1"), ("FORGE_HOME", home.to_str().unwrap())];
        if ext_target { env.push(("CARGO_TARGET_DIR", target.to_str().unwrap())); }

        assert!(sb.forge(&ws, &["build"], &env).status.success());
        let prof_dir = if ext_target { target.join("debug") } else { ws.join("target/debug") };
        if with_bs { assert!(finalized_sessions_under(&prof_dir.join("incremental")).iter().any(|(c, _, _)| c.starts_with("incl_diag-"))); }

        fs::write(&included, "pub fn answer() -> u32 { \"not-a-u32\" }\n").unwrap();
        let exp_norm = norm_slashes(cwd_spelling(&included).to_str().unwrap());
        let human = sb.forge(&ws, &["build"], &env); let herr = common::stderr(&human);
        assert!(!human.status.success() && !herr.contains("/forge-workspace") && (norm_slashes(&herr).contains("./src/included.rs") || norm_slashes(&herr).contains(&exp_norm)), "{label}:\n{herr}");

        let jout = sb.forge(&ws, &["build", "--message-format=json"], &env);
        let (jstd, jerr) = (common::stdout(&jout), common::stderr(&jout));
        assert!(!jout.status.success() && !jstd.contains("/forge-workspace") && !jerr.contains("/forge-workspace"));
        let saw_span = jstd.lines().filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
            .filter(|v| v.get("reason").and_then(|x| x.as_str()) == Some("compiler-message"))
            .flat_map(|v| v.pointer("/message/spans").and_then(|x| x.as_array()).cloned().unwrap_or_default())
            .filter_map(|s| s.get("file_name").and_then(|x| x.as_str()).map(str::to_owned))
            .fold(false, |seen, f| {
                assert!(!f.contains("/forge-workspace"));
                let fnm = norm_slashes(&f);
                if fnm.ends_with("src/included.rs") { assert!(fnm == "./src/included.rs" || fnm == exp_norm, "{f}"); true } else { seen }
            });
        assert!(saw_span, "{label}: missing JSON span");

        fs::write(&included, "pub fn answer() -> &'static str { file!() }\n").unwrap();
        assert!(sb.forge(&ws, &["build"], &env).status.success());
        if with_bs {
            let data = fs::read(find_hashed_rlib(&prof_dir, "incl_diag").unwrap()).unwrap();
            let wr = plain_canonical(&ws);
            assert!(contains_bytes(&data, b"./src/included.rs") || contains_bytes(&data, br".\src/included.rs") || contains_bytes(&data, br".\src\included.rs"));
            assert!(!contains_bytes(&data, ws.to_str().unwrap().as_bytes()) && !contains_bytes(&data, wr.to_str().unwrap().as_bytes()));
        }
        let (mut saw_dep, mut stack) = (false, vec![prof_dir]);
        while let Some(d) = stack.pop() {
            for e in fs::read_dir(d).into_iter().flatten().flatten() {
                let p = e.path();
                if p.is_dir() { stack.push(p); }
                else if p.extension().is_some_and(|x| x == "d") && p.file_name().is_some_and(|n| n.to_string_lossy().contains("incl_diag")) {
                    let t = fs::read_to_string(&p).unwrap();
                    assert!(!t.contains("/forge-workspace"));
                    if norm_slashes(&t).contains(&exp_norm) { saw_dep = true; }
                }
            }
        }
        assert!(saw_dep, "{label}: missing real path in dep-info");
    }
}

#[test]
#[cfg(unix)]
fn zero_config_debug_paths_across_worktrees_and_warm_edits() {
    const DBG: &[(&str, &str)] = &[
        ("Cargo.toml", "[workspace]\nmembers = [\"crates/*\"]\nresolver = \"2\"\n"),
        ("crates/base/Cargo.toml", "[package]\nname = \"base\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
        ("crates/base/src/lib.rs", "#[inline(never)]\npub fn compute(x: i32) -> i32 {\n    let doubled = x * 2; // COLD_BASE_LINE\n    doubled + 1\n}\n"),
        ("crates/tool/Cargo.toml", "[package]\nname = \"tool\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nbase = { path = \"../base\" }\n"),
        ("crates/tool/src/main.rs", "fn main() {\n    let val = base::compute(21); // COLD_MAIN_LINE\n    println!(\"{val}\");\n}\n"),
    ];
    let sb = RelocSandbox::new("zero-config-debug");
    let (wt1, wt2) = (sb.0.write_files("wt1", DBG), sb.0.write_files("wt2", DBG));
    let (wt1_real, wt2_real) = (wt1.canonicalize().unwrap(), wt2.canonicalize().unwrap());

    let (h1, m1) = sb.build(&wt1, &["build"], &[]);
    assert!(h1.is_empty() && m1.contains(&("base".into(), "stored".into())) && m1.contains(&("tool".into(), "stored".into())));
    let (h2, m2) = sb.build(&wt2, &["build"], &[]);
    assert!(h2.is_superset(&set(&["base", "tool"])) && m2.is_empty() && run(&wt2.join("target/debug/tool")) == "43");

    let (mut checked_rlib, mut checked_rmeta, mut stack) = (false, false, vec![wt2.join("target/debug")]);
    while let Some(dir) = stack.pop() {
        for e in fs::read_dir(dir).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() { if !p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with('.')) { stack.push(p); } continue; }
            if !p.file_name().unwrap().to_string_lossy().starts_with("libbase-") { continue; }
            match p.extension().and_then(|x| x.to_str()) { Some("rlib") => checked_rlib = true, Some("rmeta") => checked_rmeta = true, _ => continue }
            let data = fs::read(&p).unwrap();
            for bad in [wt1.to_str().unwrap(), wt1_real.to_str().unwrap(), wt2.to_str().unwrap(), wt2_real.to_str().unwrap(), "/forge-workspace"] {
                assert!(!contains_bytes(&data, bad.as_bytes()), "`{bad}` leaked into {}", p.display());
            }
        }
    }
    assert!(checked_rlib && checked_rmeta);

    #[cfg(target_os = "macos")]
    {
        let oso_entries = |bin: &Path| -> Vec<String> {
            let o = Command::new("nm").args(["-pa"]).arg(bin).output().unwrap(); assert!(o.status.success());
            common::stdout(&o).lines().filter(|l| l.contains(" OSO ")).filter_map(|l| l.split_whitespace().last())
                .filter(|p| !p.contains("/.rustup/") && !p.contains("/lib/rustlib/")).map(ToOwned::to_owned).collect()
        };
        let check_dsym = |cwd: &Path, bin: &Path, out_d: &Path| {
            let _ = fs::remove_dir_all(out_d);
            let o = Command::new("dsymutil").arg(bin).arg("-o").arg(out_d).current_dir(cwd).output().unwrap();
            let e = common::stderr(&o); assert!(o.status.success() && !e.contains("unable to open object file") && !e.contains("warning:"), "{e}");
        };
        let check_lldb = |cwd: &Path, bin: &Path, marker: &str| {
            let o = Command::new("lldb").args([
                "-b", "--no-lldbinit", "-o", &format!("breakpoint set --file {} --line 3", wt2_real.join("crates/base/src/lib.rs").display()),
                "-o", &format!("breakpoint set --file {} --line 2", wt2_real.join("crates/tool/src/main.rs").display()),
                "-o", "process launch", "-o", "continue", "-o", "source list", "-o", "continue",
            ]).arg(bin).current_dir(cwd).output().unwrap();
            let s = common::stdout(&o); assert!(o.status.success() && !s.contains("no locations (pending)") && s.contains(marker), "{s}\n{}", common::stderr(&o));
        };

        let wt2_bin = wt2_real.join("target/debug/tool");
        let cold_osos = oso_entries(&wt2_bin);
        assert!(!cold_osos.is_empty() && cold_osos.iter().all(|e| e.starts_with("target/debug/") && wt2_real.join(e.split('(').next().unwrap()).exists()));
        check_dsym(&wt2_real, Path::new("target/debug/tool"), &sb.join("cold.dSYM"));
        check_lldb(&wt2_real, Path::new("target/debug/tool"), "COLD_BASE_LINE");

        let alt = wt2_real.join("target-alt");
        let (ah, am) = sb.build(&wt2_real, &["build"], &[("CARGO_TARGET_DIR", alt.to_str().unwrap())]);
        let alt_osos = oso_entries(&alt.join("debug/tool"));
        assert!(ah.contains("base") && am.iter().any(|m| m.0 == "tool") && !alt_osos.is_empty() && alt_osos.iter().all(|e| e.starts_with("target-alt/debug/")));
        check_dsym(&wt2_real, Path::new("target-alt/debug/tool"), &sb.join("alt.dSYM"));

        fs::write(wt2_real.join("crates/base/src/lib.rs"), "#[inline(never)]\npub fn compute(x: i32) -> i32 {\n    let doubled = x * 3; // WARM_BASE_LINE\n    doubled + 1\n}\n").unwrap();
        fs::write(wt2_real.join("crates/tool/src/main.rs"), "fn main() {\n    let val = base::compute(21); // WARM_MAIN_LINE\n    println!(\"{val}\");\n}\n").unwrap();
        let (wh, wm) = sb.build(&wt2_real, &["build"], &[]);
        assert!(wh.is_empty() && names(&wm) == set(&["base", "tool"]) && wm.iter().all(|(_, w)| w == "incremental") && run(&wt2_bin) == "64");
        let (warm_osos, abs_pfx) = (oso_entries(&wt2_bin), format!("{}/target/debug/", wt2_real.display()));
        assert!(!warm_osos.is_empty() && warm_osos.iter().all(|e| e.starts_with(&abs_pfx) && Path::new(e.split('(').next().unwrap()).exists()));
        check_dsym(sb.path(), &wt2_bin, &sb.join("warm.dSYM"));
        check_lldb(&wt2_real, Path::new("target/debug/tool"), "WARM_BASE_LINE");
    }
}
