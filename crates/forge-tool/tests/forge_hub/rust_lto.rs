//! Native callers, with the same optimized source as a positive control.
use super::*;
use object::{Object, ObjectSection, ObjectSymbol, RelocationTarget};
use std::collections::BTreeSet;

const RUST: &str = r#"
pub fn gain(x:u32)->u32 { x.wrapping_mul(3).wrapping_add(7) }
#[unsafe(no_mangle)] pub static OUTSIDE: u32 = 31;
#[unsafe(no_mangle)] pub extern "C" fn callback() { println!("callback {}", OUTSIDE); }
"#;

fn cpp() -> Project {
    let p = pair("cpp", "rust");
    p.put("api.forge", "fn gain(x:u32)->u32");
    p.put("lib.rs", RUST);
    p.put(
        "main.cxx",
        r#"
#include "forge/dsp.hpp"
#include <cstdio>
#include <cstdlib>
extern "C" const unsigned OUTSIDE;
extern "C" void callback();
extern "C" __attribute__((used,noinline)) unsigned probe(unsigned x) { return dsp::gain(x)+1; }
int main(int argc, char **) {
    if (std::atexit(callback)) return 1;
    unsigned value = probe(argc);
    if (value != unsigned(argc)*3+8) return 2;
    std::printf("%u\n", value + OUTSIDE);
    std::fflush(stdout);
}
"#,
    );
    p
}

fn run(p: &Project, args: &[&str]) -> Output {
    let mut cmd = p.command();
    cmd.env("CXX", "clang++");
    if p.0.join("override").exists() {
        cmd.env("RUSTC", p.0.join("override"));
    }
    cmd.args(args).output().unwrap()
}

fn good(p: &Project, args: &[&str]) -> String {
    let out = run(p, args);
    let log = text(&out.stderr);
    assert!(out.status.success(), "{args:?} {log}");
    assert_eq!(text(&out.stdout), "42\ncallback 31\n", "{log}");
    log
}

fn binary(p: &Project) -> PathBuf {
    p.dir().join("release/player/bin/player")
}

fn plan(p: &Project) -> serde_json::Value {
    serde_json::from_slice(&fs::read(binary(p).with_file_name("link.json")).unwrap()).unwrap()
}

fn symbols(p: &Project) -> BTreeSet<String> {
    let data = fs::read(binary(p)).unwrap();
    let file = object::File::parse(&*data).unwrap();
    file.symbols()
        .filter(|s| s.is_definition() && s.is_global())
        .filter_map(|s| s.name().ok())
        .map(|s| s.trim_start_matches('_').to_owned())
        .filter(|s| matches!(s.as_str(), "callback" | "OUTSIDE") || s.contains("_m3dsp_f4gain_"))
        .collect()
}

// Bound the instructions by the next text symbol on Mach-O and st_size
// on ELF. Inspect the relocations in the control object too: a stripped
// name in the final disassembly alone would say nothing about inlining.
fn instructions(p: &Project, caller: &str, control: Option<&str>) -> Vec<u32> {
    let path = if control.is_some() {
        p.dir().join("release/player/obj/app.o")
    } else {
        binary(p)
    };
    symbol_code(&fs::read(path).unwrap(), caller, control)
}

fn symbol_code(bytes: &[u8], caller: &str, control: Option<&str>) -> Vec<u32> {
    let file = object::File::parse(bytes).unwrap();
    let matches =
        |s: &str| s.trim_start_matches('_') == caller || s.contains(&format!("fh1_app{}{caller}y", caller.len()));
    let sym = file.symbols().find(|s| s.name().is_ok_and(matches)).unwrap();
    let section = file.section_by_index(sym.section_index().unwrap()).unwrap();
    let start = sym.address();
    let end = if sym.size() > 0 {
        start + sym.size()
    } else {
        file.symbols()
            .filter(|s| s.section_index() == sym.section_index() && s.address() > start)
            .map(|s| s.address())
            .min()
            .unwrap_or(section.address() + section.size())
    };
    let relocs = section
        .relocations()
        .filter(|(at, _)| (start..end).contains(&(section.address() + at)))
        .filter_map(|(_, r)| match r.target() {
            RelocationTarget::Symbol(id) => Some(file.symbol_by_index(id).unwrap().name().unwrap()),
            _ => None,
        })
        .collect::<Vec<_>>();
    if let Some(name) = control {
        assert!(relocs.iter().any(|r| r.contains(name)), "{caller} {relocs:?}");
    } else {
        assert!(relocs.is_empty(), "{caller} {relocs:?}");
    }
    section
        .data_range(start, end - start)
        .unwrap()
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}

fn straight_line(p: &Project, caller: &str) {
    let mut code = instructions(p, caller, None);
    while matches!(code.last(), Some(0 | 0xd503201f)) {
        code.pop();
    }
    assert_eq!(code.last(), Some(&0xd65f03c0), "{caller}: {code:x?}");
    assert!(code.len() > 1);
    // A64 branch/system class includes B, BL, BR, BLR, conditional branches
    // and returns. There may be no transfer before the final RET.
    assert!(
        !code[..code.len() - 1].iter().any(|w| w & 0x1c00_0000 == 0x1400_0000),
        "{caller}: {code:x?}"
    );
}

#[test]
fn cpp_rust_inline_with_opaque_std_exports_and_runtime_callback() {
    let p = cpp();
    good(&p, &["run"]);
    let manifest = fs::read_to_string(p.0.join("forge.toml")).unwrap();
    let policy = |mode: &str| p.put("forge.toml", &format!("{manifest}\n[profile.release]\nlto='{mode}'\n"));
    policy("off");
    good(&p, &["run", "--release"]);
    assert!(plan(&p).get("rust_index").is_none());
    let control = instructions(&p, "probe", Some("_m3dsp_f4gain_"));
    assert!(control.iter().any(|w| w & 0xfc00_0000 == 0x9400_0000));
    let native = symbols(&p);
    assert!(
        native.contains("OUTSIDE") && native.contains("callback") && native.len() == 3,
        "{native:?}"
    );

    policy("required");
    let args = ["run", "--release", "--require-inline", "app.probe=dsp.gain"];
    let log = good(&p, &args);
    assert!(log.contains("indexed Rust member"), "{log}");
    let link = plan(&p);
    assert_eq!(link["lto"], "fused");
    let index = fs::read(link["rust_index"]["path"].as_str().unwrap()).unwrap();
    assert_eq!(blake3::hash(&index).to_hex().as_str(), link["rust_index"]["digest"]);
    let contents: serde_json::Value = serde_json::from_slice(&index).unwrap();
    let entries = contents["entries"].as_object().unwrap();
    assert_eq!(entries.len(), 1);
    assert!(
        entries.values().next().unwrap()["member"]
            .as_str()
            .unwrap()
            .contains("fh1_module_dsp")
    );
    assert_eq!(symbols(&p), native);
    straight_line(&p, "probe");
    let out = Command::new(binary(&p)).arg("sample").output().unwrap();
    assert_eq!(text(&out.stdout), "45\ncallback 31\n");
    let hit = good(&p, &args);
    assert!(hit.contains("as one, from the cache"), "{hit}");
    p.put("lib.rs", &RUST.replace("add(7)", "add(8)"));
    let changed = run(&p, &["run", "--release"]);
    assert_eq!(changed.status.code(), Some(2), "{}", text(&changed.stderr));
    assert_ne!(plan(&p)["rust_index"]["digest"], link["rust_index"]["digest"]);
    assert!(!text(&changed.stderr).contains("as one, from the cache"));
}

#[test]
fn incompatible_options_and_assembly_remain_native() {
    for (flag, reason) in [
        ("-Ctarget-cpu=neoverse-n1", "CPU or target features"),
        ("-Ctarget-feature=+crc", "CPU or target features"),
        ("-Cforce-frame-pointers=yes", "frame-pointer policy"),
        ("", "inline assembly"),
    ] {
        let p = cpp();
        if flag.is_empty() {
            p.put(
                "lib.rs",
                &RUST.replace("{ x.wrapping", "{ unsafe { core::arch::asm!(\"nop\") }; x.wrapping"),
            );
        } else {
            p.script("override", &format!("exec rustc \"$@\" {flag}"));
        }
        good(&p, &["run", "--release", "--no-lto"]);
        let log = good(&p, &["run", "--release"]);
        assert!(
            log.contains(reason) && log.contains("native LTO fallback") && !log.contains("indexed Rust member"),
            "{log}"
        );
        assert!(plan(&p)["lto"].as_str().unwrap().starts_with("native:"));
        let missed = run(&p, &["build", "--release", "--require-inline", "app.probe=dsp.gain"]);
        assert!(!missed.status.success(), "{missed:?}");
        let manifest = fs::read_to_string(p.0.join("forge.toml")).unwrap();
        p.put(
            "forge.toml",
            &format!("{manifest}\n[profile.release]\nlto='required'\n"),
        );
        let required = run(&p, &["build", "--release"]);
        assert!(
            !required.status.success() && text(&required.stderr).contains(reason),
            "{required:?}"
        );
    }
}

#[cfg(target_os = "macos")]
#[test]
fn swift_rust_zig_c_and_direct_zig_in_the_same_image() {
    let p = reference();
    let source = include_str!("player/app/main.swift");
    p.put(
        "app/main.swift",
        &format!("{source}\nprecondition(probe(x) == x &* 3 &+ 1 && chain(x) == x &* 3 &+ 7)\n"),
    );
    assert_eq!(text(&p.ok(&["run", "--release", "--no-lto"]).stdout), "14\n");
    for (caller, target) in [("probe", "_m3dsp_f4gain_"), ("chain", "_m4core_f5score_")] {
        let words = instructions(&p, caller, Some(target));
        assert!(words.iter().any(|w| w & 0x7c00_0000 == 0x1400_0000), "{words:x?}");
    }
    let out = p.ok(&[
        "run",
        "--release",
        "--require-inline",
        "app.probe=dsp.gain",
        "--require-inline",
        "app.chain=core.score",
    ]);
    assert!(
        text(&out.stderr).contains("indexed Rust member"),
        "{}",
        text(&out.stderr)
    );
    assert_eq!(text(&out.stdout), "14\n");
    for caller in ["probe", "chain"] {
        straight_line(&p, caller);
    }
    for n in 1..=4 {
        let out = Command::new(binary(&p)).args(vec!["sample"; n]).output().unwrap();
        assert_eq!(text(&out.stdout), format!("{}\n", 14 + 6 * n));
    }
}

#[test]
fn c_root_keeps_an_opaque_member_and_its_references_into_the_fused_member() {
    let p = Project::new();
    p.put(
        "forge.toml",
        r#"
[hub]
schema=1
package='demo'
major=1
default='player'
[modules.hot]
lang='rust'
root='hot.rs'
exports=['fn gain(x:u32)->u32']
[modules.cold]
lang='rust'
root='cold.rs'
exports=['fn value(x:u32)->u32']
[modules.app]
lang='c'
sources=['main.c']
deps=['hot','cold']
[targets.player]
kind='bin'
entry='app'
"#,
    );
    p.put(
        "hot.rs",
        r#"
pub fn gain(x:u32) -> u32 { x.wrapping_mul(3) }
#[unsafe(no_mangle)] pub static OFFSET: u32 = 7;
#[unsafe(no_mangle)] pub extern "C" fn from_native(x:u32) -> u32 { x.wrapping_add(1) }
"#,
    );
    p.put(
        "cold.rs",
        r#"
unsafe extern "C" { fn from_native(x:u32) -> u32; static OFFSET:u32; }
pub fn value(x:u32) -> u32 {
    unsafe { core::arch::asm!("nop"); from_native(x).wrapping_add(OFFSET) }
}
"#,
    );
    p.put(
        "main.c",
        r#"
#include <stdio.h>
__attribute__((used,noinline)) unsigned probe(unsigned x) {return hot_gain(x)+1;}
int main(int argc, char **argv) {printf("%u\n", probe(argc) + cold_value(argc));}
"#,
    );
    for args in [
        &["run", "--release", "--no-lto"][..],
        &[
            "run",
            "--release",
            "--require-inline",
            "app.probe=hot.gain",
            "--no-store",
        ],
    ] {
        let out = p.command().env("CC", "clang").args(args).output().unwrap();
        let log = text(&out.stderr);
        assert!(out.status.success(), "{log}");
        assert_eq!(text(&out.stdout), "13\n");
        if args.contains(&"--require-inline") {
            assert!(
                log.contains("inline assembly") && log.contains("indexed Rust member"),
                "{log}"
            );
            straight_line(&p, "probe");
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
fn rust_release_keeps_apple_silicon_features() {
    let p = cpp();
    let features = r#"
#[cfg(not(target_feature = "aes"))]
compile_error!("missing baseline AES");
const BASELINE: bool = cfg!(all(target_feature = "lse", target_feature = "dotprod"));
"#;
    let source = RUST.replace("u32 = 31", "u32 = if BASELINE { 31 } else { 0 }");
    p.put("lib.rs", &format!("{features}{source}"));
    good(&p, &["run"]);
    good(&p, &["run", "--release", "--require-inline", "app.probe=dsp.gain"]);
    assert_eq!(plan(&p)["lto"], "fused");
}

fn save_original_rlib(p: &Project) {
    // Snapshot the rlib before the producer can touch it.
    p.script(
        "override",
        r#"
set -e
rustc "$@"
for arg in "$@"; do
    case "$arg" in /*/libfh1_module_dsp.rlib) cp "$arg" original.rlib;; esac
done
"#,
    );
}

#[test]
fn native_fallback_links_the_original_rustc_member() {
    use object::read::archive::ArchiveFile;
    let (lang, file, header, gain) = if cfg!(target_os = "macos") {
        ("objc", "main.m", "#import \"ForgeDsp.h\"", "FHDspGain")
    } else {
        ("c", "main.c", "", "dsp_gain")
    };
    let p = pair(lang, "rust");
    p.put("api.forge", "fn gain(x:u32)->u32");
    p.put(
        "lib.rs",
        "pub fn gain(x:u32)->u32 { x.wrapping_mul(3).wrapping_add(7) }",
    );
    p.put(file, &format!("{header}\nint main(void) {{ return {gain}(5) != 22; }}"));
    save_original_rlib(&p);
    let mut cmd = p.command();
    if cfg!(target_os = "linux") {
        cmd.env("CC", "gcc");
    }
    let out = cmd
        .env("RUSTC", p.0.join("override"))
        .args(["run", "--release"])
        .output()
        .unwrap();
    let log = text(&out.stderr);
    assert!(out.status.success() && log.contains("native LTO fallback"), "{log}");
    let link = plan(&p);
    let original = fs::read(p.0.join("original.rlib")).unwrap();
    let used = fs::read(p.dir().join("release/player/obj/libfh1_module_dsp.rlib")).unwrap();
    assert_eq!(blake3::hash(&original), blake3::hash(&used));
    let index: serde_json::Value =
        serde_json::from_slice(&fs::read(link["rust_index"]["path"].as_str().unwrap()).unwrap()).unwrap();
    let entries = index["entries"].as_object().unwrap();
    assert_eq!(entries.len(), 1, "{log}");
    let unit = entries.values().next().unwrap();
    let archive = &link["rust_index"]["archive"];
    assert!(link["arguments"].as_array().unwrap().contains(archive));
    let runtime = fs::read(archive.as_str().unwrap()).unwrap();
    let member = |bytes: &[u8]| {
        ArchiveFile::parse(bytes)
            .unwrap()
            .members()
            .map(Result::unwrap)
            .find(|m| m.name() == unit["member"].as_str().unwrap().as_bytes())
            .unwrap()
            .data(bytes)
            .unwrap()
            .to_vec()
    };
    let native = member(&original);
    assert_eq!(blake3::hash(&native).to_hex().as_str(), unit["object"]);
    assert_eq!(blake3::hash(&native), blake3::hash(&member(&runtime)));
    let name = symbols(&p).into_iter().find(|s| s.contains("_m3dsp_f4gain_")).unwrap();
    // This leaf has no relocations. Its instructions survive linking verbatim.
    let code = symbol_code(&native, &name, None);
    assert!(!code.is_empty());
    assert!(instructions(&p, &name, None).starts_with(&code));
}

fn capture_timeout(mode: &str, require_inline: bool) {
    let p = cpp();
    let manifest = fs::read_to_string(p.0.join("forge.toml")).unwrap();
    p.put("forge.toml", &format!("{manifest}\n[profile.release]\nlto='{mode}'\n"));
    save_original_rlib(&p);
    let mut args = vec!["run", "--release", "--explain-misses"];
    if require_inline {
        args.extend(["--require-inline", "app.probe=dsp.gain"]);
    }
    let out = p
        .command()
        .env("CXX", "clang++")
        .env("RUSTC", p.0.join("override"))
        .env_remove("FORGE_CC_TIMEOUT")
        .env("FORGE_NATIVE_TIMEOUT", "0")
        .args(&args)
        .output()
        .unwrap();
    let log = text(&out.stderr);
    assert!(
        log.lines().any(|line| line.contains("dsp") && line.contains("Rust IR capture failed: timeout: more than 0 s")),
        "{log}"
    );
    let rlib = p.dir().join("release/player/obj/libfh1_module_dsp.rlib");
    if mode == "auto" && !require_inline {
        assert!(out.status.success() && log.contains("dsp stays native"), "{log}");
        assert_eq!(text(&out.stdout), "42\ncallback 31\n");
        assert!(plan(&p)["lto"].as_str().unwrap().starts_with("native:"));
        assert!(plan(&p).get("rust_index").is_none());
        assert_eq!(fs::read(&rlib).unwrap(), fs::read(p.0.join("original.rlib")).unwrap());
    } else {
        assert!(!out.status.success() && log.contains("required Rust IR capture"), "{log}");
        assert!(!binary(&p).exists());
    }
    assert!(!rlib.with_added_extension("hub-ir").exists());
    assert!(!rlib.with_added_extension("manifest").exists());

    // Retry the same action, changing only the worker timeout.
    let log = good(&p, &args);
    assert!(log.contains("hub compile dsp ") && log.contains("indexed Rust member"), "{log}");
    assert_eq!(plan(&p)["lto"], "fused");
    straight_line(&p, "probe");
    p.ok(&["clean"]);
    good(&p, &args);
    assert_eq!(plan(&p)["lto"], "fused");
}

#[test]
fn auto_retries_rust_capture_after_native_fallback() {
    capture_timeout("auto", false);
}

#[test]
fn required_retries_rust_capture_after_timeout() {
    capture_timeout("required", false);
}

#[test]
fn require_inline_retries_rust_capture_after_timeout() {
    capture_timeout("auto", true);
}

#[test]
fn shared_c_provider_uses_rust_and_owned_bytes_with_forge_alloc() {
    let p = Project::new();
    p.put(
        "forge.toml",
        r#"
[hub]
schema=1
package='demo'
major=1
default='signal'
[profile.release]
lto='required'
[modules.hot]
lang='rust'
root='hot.rs'
exports=['fn gain(x:u32)->u32']
[modules.dsp]
lang='c'
sources=['lib.c']
exports=['fn sample(x:u32)->OwnedBytes']
deps=['hot']
[targets.signal]
kind='cdylib'
public=['dsp']
"#,
    );
    p.put("hot.rs", "pub fn gain(x:u32)->u32 { x.wrapping_mul(3) }");
    p.put(
        "lib.c",
        r#"
static OwnedBytes sample(uint32_t x) {
    OwnedBytes b;
    if (!fh1_alloc(&b, 1, 1, 1)) abort();
    *(uint8_t *)b.data = hot_gain(x);
    return b;
}
"#,
    );
    let out = p
        .command()
        .env("CC", "clang")
        .args(["build", "--release", "--allocator=forge"])
        .output()
        .unwrap();
    let log = text(&out.stderr);
    assert!(out.status.success() && log.contains("indexed Rust member"), "{log}");
    let dir = p.dir().join("release/signal/lib");
    let link: serde_json::Value = serde_json::from_slice(&fs::read(dir.join("link.json")).unwrap()).unwrap();
    assert_eq!(link["lto"], "fused");
    assert_eq!(link["allocator"], "forge");
    p.put(
        "client.c",
        r#"
#include "dsp.h"
#include <assert.h>
int main(void) {
    OwnedBytes b = dsp_sample(14);
    assert(b.len == 1 && *(uint8_t *)b.data == 42 && b.owner == dsp_fh1.domain());
    dsp_fh1.destroy(&b);
    assert(dsp_fh1.live() == 0);
}
"#,
    );
    let exe = p.0.join("client");
    assert!(
        cc().arg("-I")
            .arg(&dir)
            .arg(p.0.join("client.c"))
            .arg(dir.join(format!("libsignal{}", std::env::consts::DLL_SUFFIX)))
            .args(["-Xlinker", "-rpath", "-Xlinker"])
            .arg(&dir)
            .arg("-o")
            .arg(&exe)
            .status()
            .unwrap()
            .success()
    );
    assert!(Command::new(exe).status().unwrap().success());
}
