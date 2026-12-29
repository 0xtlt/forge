use super::*;

pub(super) const API: &str = r#"
resource Meter
record AlignedRecord { value:u64 }
enum Fault { invalid=9 }
fn make_bytes()->OwnedBytes
fn pass_bytes(b:OwnedBytes)->OwnedBytes
fn make_text()->OwnedString
fn pass_text(b:OwnedString)->OwnedString
fn make_vec()->OwnedVec<AlignedRecord>
fn pass_vec(b:OwnedVec<AlignedRecord>)->OwnedVec<AlignedRecord>
fn create_meter()->Own<Meter>
fn relay_meter(m:Own<Meter>)->Own<Meter>
fn read_meter(m:Borrow<Meter>)->u64
fn fail_after(b:OwnedBytes,m:Own<Meter>)->Result<OwnedBytes,Fault>
fn domain_address()->usize
"#;
pub(super) fn source(lang: &str, entry: bool) -> (&'static str, &'static str) {
    let (ext, _) = super::source(lang, entry);
    let src = match (lang, entry) {
        ("c", false) => include_str!("owned/lib.c"),
        ("c", true) => include_str!("owned/main.c"),
        ("rust", false) => include_str!("owned/lib.rs"),
        ("rust", true) => include_str!("owned/main.rs"),
        ("zig", false) => include_str!("owned/lib.zig"),
        ("zig", true) => include_str!("owned/main.zig"),
        ("cpp", false) => include_str!("owned/lib.cpp"),
        ("cpp", true) => include_str!("owned/main.cpp"),
        ("swift", false) => include_str!("owned/lib.swift"),
        ("swift", true) => include_str!("owned/main.swift"),
        ("objc" | "objcpp", false) => include_str!("owned/lib.m"),
        ("objc" | "objcpp", true) => include_str!("owned/main.m"),
        _ => unreachable!(),
    };
    (ext, src)
}
fn pair(client: &str, provider: &str) -> Project {
    super::project(client, provider, API, source)
}
fn directions(client: &str) {
    for provider in ["c", "rust", "zig", "cpp", "swift", "objc", "objcpp"] {
        if provider == client
            || (!cfg!(target_os = "macos")
                && matches!(provider, "swift" | "objc" | "objcpp" | "zig")
                && (provider != "zig" || !has_zig()))
        {
            continue;
        }
        eprintln!("owned {client} -> {provider}");
        pair(client, provider).ok(&["run", "--no-store"]);
    }
}
#[test]
fn from_c() {
    directions("c")
}
#[test]
fn from_rust() {
    directions("rust")
}
#[test]
fn from_zig() {
    if cfg!(target_os = "macos") || has_zig() {
        directions("zig")
    }
}
#[test]
fn from_cpp() {
    directions("cpp")
}
#[test]
#[cfg(target_os = "macos")]
fn from_swift() {
    directions("swift")
}
#[test]
#[cfg(target_os = "macos")]
fn from_objc() {
    directions("objc")
}
#[test]
#[cfg(target_os = "macos")]
fn from_objcpp() {
    directions("objcpp")
}

#[test]
fn allocator_profiles() {
    let p = pair("c", "rust");
    let mut ids = std::collections::BTreeSet::new();
    let mut contracts = std::collections::BTreeSet::new();
    let mut archives = vec![];
    for policy in ["system", "forge", "forge-hardened"] {
        p.ok(&["run", "--allocator", policy]);
        let plan: serde_json::Value =
            serde_json::from_slice(&fs::read(p.dir().join("dev/player/bin/link.json")).unwrap()).unwrap();
        assert_eq!(plan["allocator"], policy);
        ids.insert(plan["alloc_id"].as_str().unwrap().to_owned());
        contracts.insert(plan["contracts"]["dsp"].as_str().unwrap().to_owned());
        let inputs = plan["objects"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str())
            .filter(|s| s.contains("libforge_alloc_"))
            .collect::<Vec<_>>();
        if policy == "system" {
            assert!(inputs.is_empty());
            continue;
        }
        assert_eq!(inputs.len(), 1);
        let path = PathBuf::from(inputs[0]);
        for provider in ["c", "cpp", "zig", "swift", "objc", "objcpp"] {
            if (!cfg!(target_os = "macos") && matches!(provider, "swift" | "objc" | "objcpp"))
                || (provider == "zig" && !cfg!(target_os = "macos") && !has_zig())
            {
                continue;
            }
            let q = pair("c", provider);
            let out = q
                .command()
                .env("FORGE_ALLOC_ARCHIVE", &path)
                .args(["run", "--allocator", policy])
                .output()
                .unwrap();
            assert!(out.status.success(), "{policy} {provider}: {}", text(&out.stderr));
        }
        archives.push(path);
    }
    assert_eq!(ids.len(), 3);
    assert_eq!(contracts.len(), 1);
    for (path, wrong) in archives.iter().zip(["forge-hardened", "forge"]) {
        let o = p
            .command()
            .env("FORGE_ALLOC_ARCHIVE", path)
            .args(["build", "--allocator", wrong])
            .output()
            .unwrap();
        assert!(
            !o.status.success() && text(&o.stderr).contains("layout_id mismatch"),
            "{o:?}"
        );
    }
}

#[test]
fn lifetime_and_provenance() {
    use std::os::unix::process::ExitStatusExt;
    let p = pair("c", "c");
    p.put("main.c", include_str!("owned/edges.c"));
    for policy in ["system", "forge", "forge-hardened"] {
        p.ok(&["run", "--allocator", policy]);
        for case in [
            "moved",
            "stale",
            "closing",
            "wrong-type",
            "version",
            "size",
            "null",
            "unaligned",
            "wrap",
            "short",
            "large",
            "stride",
            "capacity",
            "alignment",
            "natural",
            "release",
            "owner",
            "utf8",
            "forged-cap",
            "forged-align",
            "copy",
        ] {
            if policy != "forge-hardened" && matches!(case, "forged-cap" | "forged-align" | "copy") {
                continue;
            }
            let out = Command::new(player(&p)).current_dir(&p.0).arg(case).output().unwrap();
            assert_eq!(out.status.signal(), Some(6), "{policy} {case} {out:?}");
        }
    }
}

#[test]
fn concurrent_registry_growth_and_reuse() {
    let p = pair("c", "c");
    p.put("main.c", include_str!("owned/registry.c"));
    for policy in ["system", "forge-hardened"] {
        p.ok(&["run", "--allocator", policy]);
    }
}

#[test]
fn shared_library_keeps_allocator_private() {
    use object::Object;
    let p = pair("c", "c");
    let manifest = fs::read_to_string(p.0.join("forge.toml")).unwrap();
    p.put(
        "forge.toml",
        &format!("{manifest}\n[targets.signal]\nkind='cdylib'\npublic=['dsp']\n"),
    );
    p.ok(&["build", "--target", "signal", "--allocator=forge-hardened"]);
    let dir = p.dir().join("dev/signal/lib");
    let lib = dir.join(format!("libsignal{}", std::env::consts::DLL_SUFFIX));
    let bytes = fs::read(&lib).unwrap();
    let exports = object::File::parse(&*bytes).unwrap().exports().unwrap();
    for export in exports {
        let name = text(export.name());
        assert!(
            !name.contains("fa_v1_") && !name.contains("__forge_v1") && !name.ends_with("_impl"),
            "{name}"
        );
    }
    p.put(
        "main.c",
        &include_str!("owned/main.c")
            .replace("fh1_close", "dsp_Meter_close")
            .replace("fh1_", "dsp_fh1."),
    );
    let exe = p.0.join("client");
    assert!(
        cc().arg("-include")
            .arg(dir.join("dsp.h"))
            .arg(p.0.join("main.c"))
            .arg(&lib)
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

#[test]
fn private_archive_without_sdk_is_rejected() {
    let p = pair("c", "c");
    let target = p.0.join("private");
    let build = Command::new(env!("CARGO"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args([
            "rustc",
            "--locked",
            "--offline",
            "--release",
            "-p",
            "forge-allocator-abi",
            "--lib",
            "--crate-type",
            "staticlib",
            "--no-default-features",
            "--features",
            "private-shims,panic-abort",
            "--config",
            "profile.release.panic='abort'",
            "--config",
            "profile.release.lto='fat'",
            "--config",
            "profile.release.codegen-units=1",
            "--target-dir",
        ])
        .arg(&target)
        .env_remove("RUSTC_WRAPPER")
        .env_remove("RUSTC_WORKSPACE_WRAPPER")
        .output()
        .unwrap();
    assert!(build.status.success(), "{}", text(&build.stderr));
    let out = p
        .command()
        .env("FORGE_ALLOC_ARCHIVE", target.join("release/libforge_allocator_abi.a"))
        .args(["build", "--allocator=forge"])
        .output()
        .unwrap();
    assert!(
        !out.status.success() && text(&out.stderr).contains("fa_v1_default_domain"),
        "{out:?}"
    );
    assert!(!player(&p).exists());
}

// Compare live owners in one process. Comparing layout IDs or addresses
// printed by different programs would not show duplicate domains.
#[cfg(target_os = "macos")]
#[test]
fn one_domain_for_all_native_producers() {
    let p = Project::new();
    let mut manifest = String::from("[hub]\nschema=1\npackage='image'\nmajor=1\ndefault='app'\n");
    let mut app = String::from(
        "#include <assert.h>\nint main(int argc,char **argv){\nvoid *domain=fh1_domain();assert((domain!=NULL)==(argc==2));\n",
    );
    let mut deps = vec![];
    for (name, lang, ext, body) in [
        (
            "alpha",
            "c",
            "c",
            "static OwnedBytes give(void){OwnedBytes b;if(!fh1_alloc(&b,1,16,1))abort();*(char *)b.data=42;return b;}",
        ),
        (
            "beta",
            "cpp",
            "cpp",
            "static beta::OwnedBytes give(){uint8_t b[]={42};return *beta::OwnedBytes::copy_from(b,16);}",
        ),
        (
            "gamma",
            "rust",
            "rs",
            "pub fn give()->crate::exports::OwnedBytes{crate::exports::OwnedBytes::copy_from(&[42],16).unwrap()}",
        ),
        (
            "delta",
            "zig",
            "zig",
            "const B=@import(\"root\").OwnedBytes; pub fn give() B { return B.copyFrom(&.{42},16).?; }",
        ),
        (
            "epsilon",
            "swift",
            "swift",
            "func give()->EpsilonOwnedBytes{ .init(copying:[42],capacity:16)! }",
        ),
        (
            "eta",
            "objc",
            "m",
            "static FH1Owner *give(void){fa_buffer_v1 b;if(!fh1_alloc(&b,1,16,1))abort();*(char *)b.data=42;return [[FH1Owner alloc] initWithBuffer:b];}",
        ),
        (
            "theta",
            "objcpp",
            "mm",
            "static FH1Owner *give(void){fa_buffer_v1 b;if(!fh1_alloc(&b,1,16,1))abort();*(char *)b.data=42;return [[FH1Owner alloc] initWithBuffer:b];}",
        ),
    ] {
        let file = format!("{name}.{ext}");
        p.put(&file, body);
        let source = if matches!(lang, "rust" | "zig") {
            format!("root='{file}'")
        } else {
            format!("sources=['{file}']")
        };
        manifest.push_str(&format!(
            "[modules.{name}]\nlang='{lang}'\n{source}\nexports=['fn give()->OwnedBytes']\n"
        ));
        deps.push(format!("'{name}'"));
        app.push_str(&format!(
            "fa_buffer_v1 {name}={name}_give();assert({name}.owner==domain && *(char*){name}.data==42);\n"
        ));
    }
    app.push_str("assert(fh1_live()==7);\n");
    for name in &deps {
        app.push_str(&format!("fh1_destroy(&{});\n", name.trim_matches('\'')));
    }
    app.push_str("assert(!fh1_live());}\n");
    manifest.push_str(&format!(
        "[modules.client]\nlang='c'\nsources=['client.c']\ndeps=[{}]\n[targets.app]\nkind='bin'\nentry='client'\n",
        deps.join(",")
    ));
    p.put("client.c", &app);
    p.put("forge.toml", &manifest);
    p.ok(&["run", "--allocator=system"]);
    for policy in ["forge", "forge-hardened"] {
        p.ok(&["run", "--allocator", policy, "--", "expect-domain"]);
    }
}

#[test]
fn independent_shared_runtimes() {
    use object::Object;
    let p = Project::new();
    let mut manifest = String::from("[hub]\nschema=1\npackage='images'\nmajor=1\ndefault='a'\n");
    for name in ["a", "b"] {
        manifest.push_str(&format!(
            "[modules.{name}]\nlang='c'\nsources=['{name}.c']\niface='api.forge'\n[targets.{name}]\nkind='cdylib'\npublic=['{name}']\n"
        ));
        p.put(
            &format!("{name}.c"),
            &include_str!("owned/lib.c").replace("dsp_", &format!("{name}_")),
        );
    }
    p.put("forge.toml", &manifest);
    p.put("api.forge", API);
    p.put(
        "client.c",
        r#"
#include "a.h"
#include "b.h"
#include <assert.h>
int main(void) {
    a_Meter x = a_create_meter();
    b_Meter y = b_create_meter();
    OwnedBytes first = a_make_bytes(), second = b_make_bytes();
    assert(x == y && a_fh1.live() == 2 && b_fh1.live() == 2);
    assert(!first.owner && second.owner && second.owner == b_fh1.domain());
    assert(b_read_meter(y) == 42 && *(unsigned char *)second.data == 42);
    b_Meter_close(&y);
    b_fh1.destroy(&second);
    assert(!y && !second.data && !b_fh1.live() && a_fh1.live() == 2);
    assert(a_read_meter(x) == 42 && *(unsigned char *)first.data == 42);
    assert(*(uint64_t *)a_Meter_borrow(x) == 42);
    a_Meter_end(x);
    a_Meter_close(&x);
    a_fh1.destroy(&first);
    assert(!a_fh1.live() && !b_fh1.live());
}
"#,
    );
    let mut cmd = cc();
    let exe = p.0.join("client");
    cmd.arg(p.0.join("client.c"));
    for (name, policy) in [("a", "system"), ("b", "forge-hardened")] {
        p.ok(&["build", "--target", name, "--allocator", policy]);
        let dir = p.dir().join(format!("dev/{name}/lib"));
        let lib = dir.join(format!("lib{name}{}", std::env::consts::DLL_SUFFIX));
        let bytes = fs::read(&lib).unwrap();
        for export in object::File::parse(&*bytes).unwrap().exports().unwrap() {
            let symbol = text(export.name());
            assert!(symbol.trim_start_matches('_').starts_with("fh1_p6images_"), "{symbol}");
        }
        cmd.arg("-I")
            .arg(&dir)
            .arg(lib)
            .args(["-Xlinker", "-rpath", "-Xlinker"])
            .arg(dir);
    }
    assert!(cmd.arg("-o").arg(&exe).status().unwrap().success());
    assert!(Command::new(exe).status().unwrap().success());
}

fn chain(client: &str, middle: &str, provider: &str) {
    let p = super::project(client, provider, API, go::ownership);
    let mid = match middle {
        "go" => {
            r#"package middle
import (
    "forge.local/hub/dsp"
    "forge.local/hub/mid"
)
func Forward(b mid.OwnedBytes, t mid.OwnedString, v mid.OwnedVec[dsp.AlignedRecord]) uint64 {
    x := dsp.PassBytes(b)
    defer x.Close()
    y := dsp.PassText(t)
    defer y.Close()
    z := dsp.PassVec(v)
    defer z.Close()
    if x.Copy()[0]!=42 || y.String()!="A\x00B" {panic("payload")}
    return z.Copy()[0].Value
}
func Peek(m mid.BorrowDspMeter) uint64 { return dsp.ReadMeter(m) }
func Inspect(m mid.BorrowDspMeter) uint64 { return dsp.ReadMeter(m) }
func Transfer(m mid.DspMeter) mid.DspMeter { return dsp.RelayMeter(m) }
"#
        }
        "rust" => {
            r#"
use crate::{dsp, exports::*};
pub fn forward(b:OwnedBytes, t:OwnedString, v:OwnedVec<dsp::AlignedRecord>) -> u64 {
    assert_eq!(dsp::pass_bytes(b).as_slice(), &[42]);
    assert_eq!(dsp::pass_text(t).as_str(), "A\0B");
    dsp::pass_vec(v).as_slice()[0].value
}
pub fn peek(m:&dsp::Meter) -> u64 { dsp::read_meter(m) }
pub fn inspect(m:&dsp::Meter) -> u64 { unsafe { *m.context().cast::<u64>() } }
pub fn transfer(m:Own<dsp::Meter>) -> Own<dsp::Meter> { dsp::relay_meter(m) }
"#
        }
        "swift" => {
            r#"
func forward(_ b:MidOwnedBytes, _ t:MidOwnedString, _ v:MidOwnedVec<DspAlignedRecord>) -> UInt64 {
    dspPassBytes(b).withBuffer { precondition($0[0] == 42) }
    precondition(dspPassText(t).string() == "A\0B")
    return dspPassVec(v).withBuffer { $0[0].value }
}
func peek(_ m:DspMeterBorrow) -> UInt64 { dspReadMeter(m) }
func inspect(_ m:DspMeterBorrow) -> UInt64 { m.context!.load(as:UInt64.self) }
func transfer(_ m:DspMeter) -> DspMeter { dspRelayMeter(m) }
"#
        }
        "zig" => {
            r#"
const api = @import("root");
const d = @import("forge/dsp.zig");
const check = @import("std").debug.assert;
pub fn forward(b:*api.OwnedBytes, t:*api.OwnedString, v:*api.OwnedVec(d.AlignedRecord)) u64 {
    var bytes = d.pass_bytes(b);
    defer bytes.deinit();
    check(bytes.slice()[0] == 42);
    var text = d.pass_text(t);
    defer text.deinit();
    check(@import("std").mem.eql(u8, text.slice(), "A\x00B"));
    var vec = d.pass_vec(v);
    defer vec.deinit();
    return vec.slice()[0].value;
}
pub fn peek(m:d.Borrow(d.Meter)) u64 { return d.read_meter(m); }
pub fn inspect(m:d.Borrow(d.Meter)) u64 {
    const p:*u64 = @ptrCast(@alignCast(m.context().?));
    return p.*;
}
pub fn transfer(m:*d.Own(d.Meter)) d.Own(d.Meter) { return d.relay_meter(m); }
"#
        }
        "cpp" => {
            r#"
#include <cassert>
uint64_t forward(dsp::OwnedBytes b, dsp::OwnedString t, dsp::OwnedVec<dsp::AlignedRecord> v) {
    assert(dsp::pass_bytes(std::move(b)).view()[0] == 42);
    assert(dsp::pass_text(std::move(t)).view()[1] == 0);
    return dsp::pass_vec(std::move(v)).view()[0].value;
}
uint64_t peek(dsp::MeterBorrow m) { return dsp::read_meter(m); }
uint64_t inspect(dsp_Meter m) { return *static_cast<uint64_t *>(dsp_Meter_context(m)); }
dsp::Meter transfer(dsp::Meter m) { return dsp::relay_meter(std::move(m)); }
"#
        }
        _ => unreachable!(),
    };
    let main = match client {
        "c" => {
            r#"
#include <assert.h>
int main(void) {
    dsp_Meter m = dsp_create_meter();
    assert(mid_peek(m) == 42);
    OwnedBytes b = dsp_make_bytes();
    OwnedString t = dsp_make_text();
    OwnedVec v = dsp_make_vec();
    assert(mid_forward(&b,&t,&v) == 42);
    dsp_Meter h = mid_transfer(&m);
    assert(!m && dsp_read_meter(h) == 42);
    fh1_close(&h);
    assert(!fh1_live());
}
"#
        }
        "go" => {
            r#"package main
import (
    "forge.local/hub/dsp"
    "forge.local/hub/mid"
)
func main(){
    if mid.Forward(dsp.MakeBytes(),dsp.MakeText(),dsp.MakeVec())!=42 {panic("forward")}
    m := dsp.CreateMeter()
    if mid.Peek(m)!=42 || mid.Inspect(m)!=42 {panic("borrow")}
    h := mid.Transfer(m)
    if dsp.ReadMeter(h)!=42 {panic("transfer")}
    h.Close()
    if dsp.Live()!=0 {panic("live")}
}
"#
        }
        "rust" => {
            r#"
use crate::{dsp, mid};
fn main() {
    assert_eq!(mid::forward(dsp::make_bytes(), dsp::make_text(), dsp::make_vec()), 42);
    let m = dsp::create_meter();
    assert_eq!(mid::peek(&m), 42);
    assert_eq!(mid::inspect(&m), 42);
    assert_eq!(dsp::read_meter(&mid::transfer(m)), 42);
    assert_eq!(unsafe { dsp::fh1_live() }, 0);
}
"#
        }
        "swift" => {
            r#"
precondition(midForward(dspMakeBytes(), dspMakeText(), dspMakeVec()) == 42)
let m = dspCreateMeter()
precondition(midPeek(m) == 42)
precondition(midInspect(m) == 42)
let h = midTransfer(m)
precondition(dspReadMeter(h) == 42)
h.close()
precondition(fh1_live() == 0)
"#
        }
        "zig" => {
            r#"
const d = @import("forge/dsp.zig");
const mid = @import("forge/mid.zig");
const check = @import("std").debug.assert;
pub fn main() void {
    var b = d.make_bytes();
    var t = d.make_text();
    var v = d.make_vec();
    check(mid.forward(&b, &t, &v) == 42);
    var m = d.create_meter();
    check(mid.peek(&m) == 42);
    check(mid.inspect(m) == 42);
    var h = mid.transfer(&m);
    check(d.read_meter(&h) == 42);
    h.deinit();
    check(d.fh1_live() == 0);
}
"#
        }
        _ => unreachable!(),
    };
    if client == "go" {
        p.put("gopkg/module.go", main);
    } else {
        p.put(&format!("main.{}", source(client, true).0), main);
    }
    let spec = if middle == "go" {
        go::put_go(&p, "middle", mid);
        "go_mod='middle/go.mod'\npackage='.'".into()
    } else {
        let file = format!("mid.{}", source(middle, false).0);
        p.put(&file, mid);
        if matches!(middle, "swift" | "cpp") {
            format!("sources=['{file}']")
        } else {
            format!("root='{file}'")
        }
    };
    let manifest = fs::read_to_string(p.0.join("forge.toml"))
        .unwrap()
        .replace("deps=['dsp']", "deps=['mid','dsp']");
    p.put(
        "forge.toml",
        &format!(
            "{manifest}
[modules.mid]
lang='{middle}'
{spec}
deps=['dsp']
iface='mid.forge'
"
        ),
    );
    p.put(
        "mid.forge",
        "fn forward(b:OwnedBytes,t:OwnedString,v:OwnedVec<dsp.AlignedRecord>)->u64
fn peek(m:Borrow<dsp.Meter>)->u64
fn inspect(m:Borrow<dsp.Meter>)->u64
fn transfer(m:Own<dsp.Meter>)->Own<dsp.Meter>",
    );
    p.ok(&["run", "--no-store"]);
    if middle == "go" {
        p.put("middle/lib.go", &format!("{mid}\nvar _ = mid.NewDspMeter\n"));
        p.fail(&["build"], "undefined: mid.NewDspMeter");
    }
}

#[test]
fn go_middle_forwarding_chain() {
    if go::enabled() {
        chain("c", "go", "c");
    }
}

#[test]
fn go_client_forwarding_chain() {
    if go::enabled() {
        chain("go", "rust", "c");
        chain("go", "go", "c");
    }
}

#[test]
fn forwarding_chain() {
    chain("rust", "cpp", "c");
    if cfg!(target_os = "macos") {
        chain("rust", "swift", "zig");
        chain("swift", "zig", "rust");
        chain("zig", "rust", "swift");
    } else if has_zig() {
        chain("rust", "zig", "c");
        chain("zig", "rust", "c");
    } else {
        chain("rust", "rust", "c");
    }
}

#[cfg(target_os = "macos")]
#[test]
fn swift_owned_variant_vectors() {
    let p = pair("swift", "swift");
    p.put(
        "api.forge",
        "variant Shape { dot = 1, num(f32) = 2 }
record WrapperRecord { shape:Shape }
fn shapes(x:OwnedVec<Shape>)->OwnedVec<Shape>
fn wrappers(x:OwnedVec<WrapperRecord>)->OwnedVec<WrapperRecord>",
    );
    p.put(
        "lib.swift",
        r#"
func shapes(_ x:DspOwnedVec<dsp_Shape>) -> DspOwnedVec<dsp_Shape> { x }
func wrappers(_ x:DspOwnedVec<DspWrapperRecord>) -> DspOwnedVec<DspWrapperRecord> { x }
"#,
    );
    p.put(
        "main.swift",
        r#"
if CommandLine.arguments.contains("--non-pod") {
    final class Reference {}
    _ = DspOwnedVec(copying: [Reference()], capacity: 1)
}
func checkScalar<T: Equatable>(_ value: T) {
    let v = DspOwnedVec(copying: [value], capacity: 1)!
    v.withBuffer { precondition($0[0] == value) }
    v.close()
}
checkScalar(true)
checkScalar(Int8(-1))
checkScalar(Int16(-1))
checkScalar(Int32(-1))
checkScalar(Int64(-1))
checkScalar(Int(-1))
checkScalar(UInt8(1))
checkScalar(UInt16(1))
checkScalar(UInt32(1))
checkScalar(UInt64(1))
checkScalar(UInt(1))
checkScalar(Float(1))
checkScalar(Double(1))
let dot = DspShape.dot.wire
let num = DspShape.num(42).wire
let shapes = dspShapes(DspOwnedVec(copying:[dot, num], capacity:3)!)
shapes.withBuffer {
    precondition($0.count == 2 && $0[0].tag == 1 && $0[1].tag == 2 && $0[1].payload.num == 42)
}
shapes.close()
let wrappers = dspWrappers(DspOwnedVec(copying:[DspWrapperRecord(shape:num)], capacity:2)!)
wrappers.withBuffer {
    precondition($0.count == 1 && $0[0].shape.tag == 2 && $0[0].shape.payload.num == 42)
}
wrappers.close()
precondition(fh1_live() == 0)
"#,
    );
    for policy in ["system", "forge-hardened"] {
        p.ok(&["run", "--allocator", policy]);
    }
    let out = Command::new(player(&p)).arg("--non-pod").output().unwrap();
    assert!(!out.status.success());
    assert!(text(&out.stderr).contains("OwnedVec requires trivial value elements"));
}

#[test]
fn same_package_shared_runtimes() {
    let p = Project::new();
    p.put(
        "forge.toml",
        r#"
[hub]
schema=1
package='images'
major=1
default='core'
[modules.dsp]
lang='c'
sources=['dsp.c']
exports=['resource Meter','fn create()->Own<Meter>','fn read(m:Borrow<Meter>)->u64','fn finish(m:Own<Meter>)->unit']
[modules.mix]
lang='c'
sources=['mix.c']
deps=['dsp']
exports=['fn probe()->u64']
[targets.core]
kind='cdylib'
public=['dsp']
[targets.full]
kind='cdylib'
public=['dsp','mix']
"#,
    );
    p.put(
        "dsp.c",
        r#"
static uint64_t sample = 42;
static void dispose(void *p) { if (p != &sample) abort(); }
static dsp_Meter create(void) { return dsp_Meter_create(&sample, dispose); }
static uint64_t read(dsp_Meter m) { return *(uint64_t *)dsp_Meter_context(m); }
static void finish(dsp_Meter *m) { fh1_close(m); }
"#,
    );
    p.put(
        "mix.c",
        r#"
#include <assert.h>
static uint64_t probe(void) {
    dsp_Meter m = dsp_create();
    assert(fh1_live() == 1);
    uint64_t value = dsp_read(m);
    dsp_finish(&m);
    assert(!m && !fh1_live());
    return value;
}
"#,
    );
    p.put(
        "client.c",
        r#"
#include "dsp.h"
#include "mix.h"
#include <assert.h>
int main(void) {
    dsp_Meter m = dsp_create();
    assert(dsp_fh1.live() == 1);
    assert(mix_probe() == 42);
    assert(dsp_fh1.live() == 1 && dsp_read(m) == 42);
    dsp_finish(&m);
    assert(!m && !dsp_fh1.live());
}
"#,
    );
    // Link core first so ELF resolves the client's dsp symbols to core.
    let mut cmd = cc();
    cmd.arg(p.0.join("client.c"));
    for name in ["core", "full"] {
        p.ok(&["build", "--target", name, "--allocator=system"]);
        let dir = p.dir().join(format!("dev/{name}/lib"));
        cmd.arg("-I")
            .arg(&dir)
            .arg(dir.join(format!("lib{name}{}", std::env::consts::DLL_SUFFIX)))
            .args(["-Xlinker", "-rpath", "-Xlinker"])
            .arg(dir);
    }
    let exe = p.0.join("client");
    assert!(cmd.arg("-o").arg(&exe).status().unwrap().success());
    assert!(Command::new(exe).status().unwrap().success());
}
