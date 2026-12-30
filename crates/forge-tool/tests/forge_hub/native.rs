//! Each direction builds its own acyclic graph. Both Objective-C dialects
//! participate independently, including mixed ARC and C++ exception fences.
use super::*;

const API: &str = r#"
record Wide { a:u64, b:u64, c:u64 }
variant Item { none=0, wide(Wide)=7, number(u32)=12 }
enum Fault { empty=1, invalid=9 }
fn swap(x:Wide)->Wide
fn echo(x:Item)->Item
fn pick(x:Slice<u32>)->Result<Option<u32>,Fault>
"#;

fn source(lang: &str, entry: bool) -> (&'static str, &'static str) {
    match (lang, entry) {
        ("c", false) => (
            "c",
            r#"
static dsp_Wide swap(dsp_Wide x){return (dsp_Wide){x.c,x.b,x.a};}
static dsp_Item echo(dsp_Item x){return x;}
static uint32_t pick(const uint32_t *p,size_t n,uint8_t *has,uint32_t *out){
    if (!n) return dsp_Fault_empty; *has=p[0]!=0; if (*has) *out=p[0]; return 0;
}"#,
        ),
        ("c", true) => (
            "c",
            r#"
#include <assert.h>
int main(void){
    dsp_Wide x=dsp_swap((dsp_Wide){1,2,3});
    assert(x.a==3&&x.c==1);
    dsp_Item y=dsp_echo((dsp_Item){.tag=7,.payload.wide=x});
    assert(y.tag==7&&y.payload.wide.a==3);
    uint8_t has; uint32_t v=88, n=0;
    assert(dsp_pick(NULL,0,&has,&v)==1&&v==88);
    assert(!dsp_pick(&n,1,&has,&v)&&!has&&v==88);
    n=42; assert(!dsp_pick(&n,1,&has,&v)&&has&&v==42);
}"#,
        ),
        ("cpp", false) => (
            "cc",
            r#"
dsp::Wide swap(dsp::Wide x){return {x.c,x.b,x.a};}
dsp::Item echo(dsp::Item x){return x;}
std::expected<std::optional<uint32_t>,dsp::Fault> pick(std::span<const uint32_t> x){
    if(x.empty())return std::unexpected(dsp::Fault_empty);
    if(!x[0])return std::nullopt;
    return x[0];
}"#,
        ),
        ("cpp", true) => (
            "cxx",
            r#"
#include "forge/dsp.hpp"
#include <cassert>
int main(){
    auto x=dsp::swap({1,2,3});
    assert(x.a==3 && x.c==1);
    auto y=dsp::echo(dsp::Item_wide(x));
    assert(y.tag==7 && y.payload.wide.a==3);
    uint32_t v[]={0,42};
    assert(dsp::pick({}).error()==dsp::Fault_empty);
    assert(!dsp::pick(v)->has_value());
    assert(**dsp::pick({v+1,1})==42);
}"#,
        ),
        ("swift", false) => (
            "swift",
            r#"
func swap(_ x:DspWide) -> DspWide { DspWide(a:x.c,b:x.b,c:x.a) }
func echo(_ x:DspItem) -> DspItem { x }
func pick(_ x:UnsafeBufferPointer<UInt32>) throws(DspFault) -> UInt32? {
    guard let v=x.first else {throw .empty}
    return v==0 ? nil : v
}"#,
        ),
        ("swift", true) => (
            "swift",
            r#"
let x = dspSwap(DspWide(a:1,b:2,c:3))
precondition(x.a==3 && x.c==1)
guard case .wide(let y) = dspEcho(.wide(x)) else {fatalError()}
precondition(y.a==3)
do { _ = try dspPick(.init(start:nil,count:0)); fatalError() }
catch { precondition(error == .empty) }
let a = [UInt32(0)].withUnsafeBufferPointer { try! dspPick($0) }
let b = [UInt32(42)].withUnsafeBufferPointer { try! dspPick($0) }
precondition(a==nil && b==42)
"#,
        ),
        ("rust", false) => (
            "rs",
            r#"
use crate::exports::*;
pub fn swap(x:Wide)->Wide {Wide{a:x.c,b:x.b,c:x.a}}
pub fn echo(x:Item)->Item {x}
pub fn pick(x:&[u32])->Result<Option<u32>,Fault>{
    match x.first(){None=>Err(Fault::empty),Some(0)=>Ok(None),Some(&v)=>Ok(Some(v))}
}"#,
        ),
        ("rust", true) => (
            "rs",
            r#"
use crate::dsp::*;
fn main(){
    let x=swap(Wide{a:1,b:2,c:3});
    assert_eq!((x.a,x.c),(3,1));
    assert_eq!(echo(Item::wide(x)),Item::wide(x));
    assert_eq!(pick(&[]),Err(Fault::empty));
    assert_eq!(pick(&[0]),Ok(None));
    assert_eq!(pick(&[42]),Ok(Some(42)));
}"#,
        ),
        ("zig", false) => (
            "zig",
            r#"
const api=@import("root");
pub fn swap(x: api.Wide) api.Wide {return .{.a=x.c,.b=x.b,.c=x.a};}
pub fn echo(x: api.Item) api.Item {return x;}
pub fn pick(x: []const u32) api.FaultError!?u32 {
    if (x.len==0) return error.empty;
    if (x[0]==0) return null;
    return x[0];
}"#,
        ),
        ("zig", true) => (
            "zig",
            r#"
const dsp=@import("forge/dsp.zig");
const check=@import("std").debug.assert;
pub fn main() void {
    const x=dsp.swap(.{.a=1,.b=2,.c=3});
    check(x.a==3 and x.c==1);
    const y=dsp.echo(dsp.Item.wide(x));
    check(y.tag==7 and y.payload.wide.a==3);
    if (dsp.pick(&.{})) |_| unreachable else |err| check(err==error.empty);
    check((dsp.pick(&.{0}) catch unreachable)==null);
    check((dsp.pick(&.{42}) catch unreachable).?==42);
}"#,
        ),
        ("objc" | "objcpp", false) => (
            if lang == "objc" { "m" } else { "mm" },
            r#"
static __weak NSObject *previous;
static dsp_Wide swap(dsp_Wide x){
    previous=[NSMutableArray arrayWithCapacity:4];
    return (dsp_Wide){x.c,x.b,x.a};
}
static dsp_Item echo(dsp_Item x){if(previous)abort();return x;}
static BOOL pick(FHDspU32View x,BOOL *has,uint32_t *out,NSError **err){
    if (!x.count) {
        *err=[NSError errorWithDomain:FHDspErrorDomain code:dsp_Fault_empty userInfo:nil];
        return NO;
    }
    *has=x.data[0]!=0; if (*has) *out=x.data[0]; return YES;
}"#,
        ),
        ("objc" | "objcpp", true) => (
            if lang == "objc" { "m" } else { "mm" },
            r#"
#import "ForgeDsp.h"
#include <assert.h>
int main(void){ @autoreleasepool {
    dsp_Wide x=FHDspSwap((dsp_Wide){1,2,3});
    assert(x.a==3&&x.c==1);
    dsp_Item item={}; item.tag=7; item.payload.wide=x;
    dsp_Item y=FHDspEcho(item);
    assert(y.tag==7&&y.payload.wide.a==3);
    NSError *err=nil; BOOL has; uint32_t v=88,n=0;
    assert(!FHDspPick((FHDspU32View){NULL,0},&has,&v,&err));
    assert(err.code==1 && [err.domain isEqualToString:@"demo/1/dsp"] && v==88);
    assert(FHDspPick((FHDspU32View){&n,1},&has,&v,NULL)&&!has&&v==88);
    n=42;assert(FHDspPick((FHDspU32View){&n,1},&has,&v,NULL)&&has&&v==42);
}}"#,
        ),
        _ => unreachable!(),
    }
}
fn pair(client: &str, provider: &str) -> Project {
    project(client, provider, API, source)
}

// A separate libtest case for each ordered pair. Keep the value and
// ownership matrices in sync and give nextest independent units of work.
macro_rules! directions {
    ($module:ident, $client:literal, $($provider:ident),+) => {
        mod $module {
            $(
                #[test]
                fn $provider() {
                    super::direction($client, stringify!($provider));
                }
            )+
        }
    };
}

macro_rules! native_matrix {
    () => {
        directions!(from_c, "c", cpp, rust, zig);
        directions!(from_cpp, "cpp", c, rust, zig);
        directions!(from_rust, "rust", c, cpp, zig);
        directions!(from_zig, "zig", c, cpp, rust);
        #[cfg(target_os = "macos")]
        mod darwin {
            use super::direction;
            directions!(from_c, "c", swift, objc, objcpp);
            directions!(from_cpp, "cpp", swift, objc, objcpp);
            directions!(from_rust, "rust", swift, objc, objcpp);
            directions!(from_zig, "zig", swift, objc, objcpp);
            directions!(from_swift, "swift", c, cpp, rust, zig, objc, objcpp);
            directions!(from_objc, "objc", c, cpp, rust, zig, swift, objcpp);
            directions!(from_objcpp, "objcpp", c, cpp, rust, zig, swift, objc);
        }
    };
}

#[path = "go.rs"]
mod go;

#[path = "owned.rs"]
mod owned;

fn project(client: &str, provider: &str, api: &str, source: fn(&str, bool) -> (&'static str, &'static str)) -> Project {
    let p = Project::new();
    let module = |lang: &str, entry| {
        let (ext, src) = source(lang, entry);
        if lang == "go" {
            fs::create_dir(p.0.join("gopkg")).unwrap();
            p.put("gopkg/go.mod", "module example.org/hubtest\n\ngo 1.24\n");
            p.put("gopkg/module.go", src);
            return "lang='go'\ngo_mod='gopkg/go.mod'\npackage='.'".into();
        }
        let file = format!("{}.{ext}", if entry { "main" } else { "lib" });
        p.put(&file, src);
        let spec = if matches!(lang, "zig" | "rust") {
            format!("root='{file}'")
        } else {
            format!("sources=['{file}']")
        };
        format!("lang='{lang}'\n{spec}")
    };
    p.put("api.forge", api);
    p.put(
        "forge.toml",
        &format!(
            r#"
[hub]
schema=1
package='demo'
major=1
default='player'
[modules.dsp]
{}
iface='api.forge'
[modules.app]
{}
deps=['dsp']
[targets.player]
kind='bin'
entry='app'
"#,
            module(provider, false),
            module(client, true)
        ),
    );
    p
}
fn direction(client: &str, provider: &str) {
    if (client == "zig" || provider == "zig") && !has_zig() {
        return;
    }
    pair(client, provider).ok(&["run"]);
}

native_matrix!();

fn reference() -> Project {
    let p = Project::new();
    for file in [
        "forge.toml",
        "app/main.swift",
        "core/core.rs",
        "util/bias.c",
        "dsp/main.zig",
    ] {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/forge_hub/player")
            .join(file);
        fs::create_dir_all(p.0.join(file).parent().unwrap()).unwrap();
        fs::copy(path, p.0.join(file)).unwrap();
    }
    p
}

#[cfg(target_os = "macos")]
#[test]
fn zig_body_change_relinks_without_swift_or_rust_compilations() {
    let p = reference();
    p.count_compilers(true);
    p.script(
        "swiftc",
        r#"case " $* " in *" -c "*) echo swiftc >> "$0.count";; esac
exec /usr/bin/swiftc "$@""#,
    );
    let run = || {
        let out = p
            .command()
            .env("FORGE_SWIFT_BIN", p.0.join("swiftc"))
            .args(["run", "--explain-misses"])
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", text(&out.stderr));
        out
    };
    assert_eq!(text(&run().stdout), "14\n");
    let counts = || ["counts", "swiftc.count"].map(|file| fs::read_to_string(p.0.join(file)).unwrap());
    let first = counts();
    assert!(first[0].contains("rustc") && first[1].contains("swiftc"));
    assert_eq!(
        text(&Command::new(player(&p)).arg("sample").output().unwrap().stdout),
        "20\n"
    );
    p.put(
        "dsp/main.zig",
        &include_str!("player/dsp/main.zig").replace("*% 3", "*% 4"),
    );
    let second = run();
    assert_eq!(text(&second.stdout), "16\n");
    let log = text(&second.stderr);
    assert_eq!(log.matches("hub compile ").count(), 1, "{log}");
    assert!(
        log.contains("hub compile dsp ") && log.contains("hub local app ") && log.contains("hub local core "),
        "{log}"
    );
    assert_eq!(counts(), first);
}

#[cfg(target_os = "macos")]
fn probe(p: &Project) -> String {
    let binary = p.dir().join("release/player/bin/player");
    let out = Command::new("otool").arg("-tvV").arg(binary).output().unwrap();
    assert!(out.status.success());
    let asm = text(&out.stdout);
    let mut lines = asm.lines();
    lines
        .find(|l| l.starts_with('_') && l.contains("5probe") && l.ends_with(':'))
        .expect("retained Swift probe");
    let body = lines.take_while(|l| !l.ends_with(':')).collect::<Vec<_>>().join("\n");
    assert!(body.contains("ret"), "{body}");
    body
}

#[cfg(target_os = "macos")]
#[test]
fn optimized_swift_probe_inlines_zig_with_positive_control() {
    let p = reference();
    let control = p.ok(&["run", "--release", "--no-lto"]);
    assert_eq!(text(&control.stdout), "14\n");
    let before = probe(&p);
    // The linker can label the same address with Zig's local _root.fh1_ alias.
    assert!(
        before.lines().any(|line| {
            let op = line.split_whitespace().nth(1).unwrap_or("");
            (op == "bl" || op.starts_with("call")) && line.contains("fh1_p4demo_v1_m3dsp_f4gain_")
        }),
        "{before}"
    );
    let release = p.ok(&["run", "--release", "--require-inline", "app.probe=dsp.gain"]);
    assert_eq!(text(&release.stdout), "14\n");
    assert!(
        text(&release.stderr).contains("objects as one"),
        "{}",
        text(&release.stderr)
    );
    let after = probe(&p);
    assert!(!after.contains("fh1_"), "{after}");
    let ops = after
        .lines()
        .filter_map(|l| l.split_whitespace().nth(1))
        .collect::<Vec<_>>();
    assert!(
        !ops.iter()
            .any(|op| op.starts_with(['b', 'j']) || op.starts_with("call")),
        "{after}"
    );
    assert!(
        ops.iter()
            .any(|op| op.starts_with("add") || op.starts_with("lea") || op.starts_with("mul")),
        "{after}"
    );
    assert_eq!(
        text(
            &Command::new(p.dir().join("release/player/bin/player"))
                .arg("sample")
                .output()
                .unwrap()
                .stdout
        ),
        "20\n"
    );
}

#[test]
fn cdylib_exposes_only_selected_contract() {
    use object::Object;
    if !has_zig() {
        return;
    }
    let p = reference();
    let manifest = fs::read_to_string(p.0.join("forge.toml")).unwrap();
    // Only the Swift executable in this fixture needs a macOS deployment target.
    let manifest = manifest.replace("minimum_os = \"14.0\"", "");
    p.put(
        "forge.toml",
        &format!("{manifest}\n[targets.signal]\nkind='cdylib'\npublic=['core']\n"),
    );
    for mode in [
        vec!["build", "--target", "signal"],
        vec!["build", "--target", "signal", "--release"],
    ] {
        p.ok(&mode);
        let dir = p
            .dir()
            .join(if mode.len() == 3 { "dev" } else { "release" })
            .join("signal/lib");
        let lib = dir.join(format!("libsignal{}", std::env::consts::DLL_SUFFIX));
        let bytes = fs::read(&lib).unwrap();
        let names = object::File::parse(&*bytes)
            .unwrap()
            .exports()
            .unwrap()
            .iter()
            .map(|symbol| text(symbol.name()))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            names.contains("_m4core_f5score_") && names.contains("_m4core_contract_"),
            "{names}"
        );
        assert_eq!(names.lines().count(), 2, "{names}");
        p.put(
            "client.c",
            "#include \"core.h\"\nint main(void){return core_score(2)!=13;}",
        );
        let client = p.0.join("client");
        assert!(
            cc().arg("-I")
                .arg(&dir)
                .arg(p.0.join("client.c"))
                .arg(&lib)
                .arg("-Xlinker")
                .arg("-rpath")
                .arg("-Xlinker")
                .arg(&dir)
                .arg("-o")
                .arg(&client)
                .status()
                .unwrap()
                .success()
        );
        assert!(Command::new(client).status().unwrap().success());
    }
}

fn terminates(p: &Project) {
    use std::os::unix::process::ExitStatusExt;
    for release in [false, true] {
        let path = if release {
            p.ok(&["build", "--release"]);
            p.dir().join("release/player/bin/player")
        } else {
            p.ok(&["build"]);
            player(p)
        };
        let out = Command::new(path).current_dir(&p.0).output().unwrap();
        assert!(out.status.signal().is_some_and(|s| matches!(s, 4..=6)), "{out:?}");
        assert!(!p.0.join("resumed").exists());
    }
}

#[test]
fn invalid_tag_aborts_before_entering_rust() {
    let p = pair("c", "rust");
    p.put(
        "main.c",
        "int main(void){dsp_Item bad={.tag=8};dsp_echo(bad);return 0;}",
    );
    p.put(
        "lib.rs",
        &source("rust", false).1.replace(
            "->Item {x}",
            "->Item {std::fs::write(\"resumed\",b\"invalid\").unwrap();x}",
        ),
    );
    terminates(&p);
}
#[cfg(target_os = "macos")]
#[test]
fn foreign_failures_never_unwind_into_the_client() {
    for (provider, body) in [
        ("cpp", "uint32_t fail(){ throw 42; }"),
        (
            "objc",
            "uint32_t fail(void){ @throw [NSException exceptionWithName:@\"Fault\" reason:nil userInfo:nil]; }",
        ),
        ("objcpp", "uint32_t fail(){ throw 42; }"),
        (
            "objcpp",
            "uint32_t fail(){ @throw [NSException exceptionWithName:@\"Fault\" reason:nil userInfo:nil]; }",
        ),
        ("rust", "pub fn fail()->u32 { panic!(\"fault\") }"),
        ("swift", "func fail() -> UInt32 { fatalError(\"fault\") }"),
        ("zig", "pub fn fail() u32 { @trap(); }"),
        ("c", "uint32_t fail(void) { abort(); }"),
    ] {
        eprintln!("terminal failure in {provider}");
        let p = pair("objcpp", provider);
        p.put("api.forge", "fn fail()->u32");
        p.put(&format!("lib.{}", source(provider, false).0), body);
        p.put(
            "main.mm",
            r#"
#include <cstdio>
int main() { try { @try { FHDspFail(); } @catch (...) {} } catch (...) {}
    fclose(fopen("resumed","w")); return 0; }
"#,
        );
        terminates(&p);
    }
}

#[cfg(target_os = "macos")]
#[test]
fn unknown_swift_plan_falls_back_to_the_original_driver() {
    let p = pair("swift", "c");
    p.put("api.forge", "fn gain(x:u32)->u32");
    p.put("lib.c", "uint32_t gain(uint32_t x){return x*3;}");
    p.put("main.swift", "print(dspGain(7))");
    p.script(
        "swiftc",
        r#"case " $* " in
    *" -c "*) exec /usr/bin/swiftc "$@";;
    *" -### "*) echo '/usr/bin/clang -unrecognized-link-input'; exit 0;;
esac
case " $* " in *" -o "*) echo linked >> "$0.links";; esac
exec /usr/bin/swiftc "$@""#,
    );
    let build = || {
        p.command()
            .env("FORGE_SWIFT_BIN", p.0.join("swiftc"))
            .args(["run", "--release"])
            .output()
            .unwrap()
    };
    let auto = build();
    assert!(auto.status.success(), "{}", text(&auto.stderr));
    assert_eq!(text(&auto.stdout), "21\n");
    let log = text(&auto.stderr);
    assert!(
        log.contains("native LTO fallback") && log.contains("-unrecognized-link-input"),
        "{log}"
    );
    let manifest = fs::read_to_string(p.0.join("forge.toml")).unwrap();
    p.put(
        "forge.toml",
        &format!("{manifest}\n[profile.release]\nlto='required'\n"),
    );
    let required = build();
    assert!(
        !required.status.success() && text(&required.stderr).contains("required native LTO"),
        "{required:?}"
    );
    assert_eq!(fs::read_to_string(p.0.join("swiftc.links")).unwrap(), "linked\n");
}

#[cfg(target_os = "macos")]
#[test]
fn categories_and_cpp_constructors_are_retained_in_release() {
    let p = pair("swift", "objcpp");
    p.put("api.forge", "fn answer()->u32");
    p.put(
        "lib.mm",
        r#"
@interface NSObject (HubAnswer)
- (uint32_t)answerForHub;
@end
static uint32_t value;
struct Init { Init() { value=41; } };
static Init init;
@implementation NSObject (HubAnswer)
- (uint32_t)answerForHub { return value+1; }
@end
uint32_t answer(){return [[NSObject new] answerForHub];}
"#,
    );
    p.put("main.swift", "print(dspAnswer())");
    assert_eq!(text(&p.ok(&["run", "--release"]).stdout), "42\n");
}

#[cfg(target_os = "macos")]
#[test]
fn cpp_and_swift_bridge_optional_views_and_unit_errors() {
    let contract = r#"
enum Fault { empty=1 }
fn tiny(n:i8, yes:bool)->i16
fn valid(data:StrView)->Result<unit,Fault>
fn first(data:BytesView)->Option<u8>
"#;
    let p = pair("cpp", "swift");
    p.put("api.forge", contract);
    p.put(
        "lib.swift",
        r#"
func tiny(_ n:Int8,_ yes:Bool)->Int16 { yes ? Int16(n) : 0 }
func valid(_ data:UnsafeBufferPointer<UInt8>) throws(DspFault) {
    if data.isEmpty { throw .empty }
}
func first(_ data:UnsafeBufferPointer<UInt8>)->UInt8? { data.first }
"#,
    );
    p.put(
        "main.cxx",
        r#"
#include <cassert>
int main() {
    assert(dsp::tiny(-128,true)==-128);
    assert(dsp::valid("").error()==dsp::Fault_empty);
    assert(dsp::valid("hello"));
    uint8_t bytes[]={255};
    assert(!dsp::first({}) && *dsp::first(bytes)==255);
}"#,
    );
    p.ok(&["run"]);
    let p = pair("swift", "cpp");
    p.put("api.forge", contract);
    p.put(
        "lib.cc",
        r#"
int16_t tiny(int8_t n,bool yes){return yes?n:0;}
std::expected<void,dsp::Fault> valid(std::string_view s) {
    if(s.empty()) return std::unexpected(dsp::Fault_empty);
    return {};
}
std::optional<uint8_t> first(std::span<const uint8_t> x){
    if(x.empty())return std::nullopt;
    return x[0];
}"#,
    );
    p.put(
        "main.swift",
        r#"
precondition(dspTiny(-128,true) == -128)
let empty = UnsafeBufferPointer<UInt8>(start:nil,count:0)
do { try dspValid(empty); fatalError() } catch { precondition(error == .empty) }
precondition(dspFirst(empty)==nil)
[UInt8(65)].withUnsafeBufferPointer { try! dspValid($0); precondition(dspFirst($0)==65) }
"#,
    );
    p.ok(&["run"]);
}

#[cfg(target_os = "macos")]
#[test]
fn swift_cdylib_keeps_its_public_validators() {
    let p = pair("c", "swift");
    let manifest = fs::read_to_string(p.0.join("forge.toml")).unwrap();
    p.put(
        "forge.toml",
        &format!("{manifest}\n[targets.service]\nkind='cdylib'\npublic=['dsp']\n"),
    );
    p.ok(&["build", "--target", "service", "--release"]);
    let dir = p.dir().join("release/service/lib");
    let client = p.0.join("client");
    assert!(
        cc().arg("-include")
            .arg(dir.join("dsp.h"))
            .arg(p.0.join("main.c"))
            .arg(dir.join("libservice.dylib"))
            .arg("-Xlinker")
            .arg("-rpath")
            .arg("-Xlinker")
            .arg(dir)
            .arg("-o")
            .arg(&client)
            .status()
            .unwrap()
            .success()
    );
    assert!(Command::new(client).status().unwrap().success());
}

#[test]
fn cpp_imported_enum_and_variant_in_provider_and_client() {
    let p = Project::new();
    p.put(
        "forge.toml",
        r#"
[hub]
schema=1
package='demo'
major=1
default='player'
[modules.dsp]
lang='c'
sources=['dsp.c']
exports=['enum Color { red=0, blue=1 }', 'variant Item { none=0, number(u32)=1 }', 'fn echo(x:Item)->Item']
[modules.mid]
lang='cpp'
sources=['mid.cc']
deps=['dsp']
exports=['enum Fault { invalid=1 }', 'fn conv(x:dsp.Item,c:dsp.Color)->Result<dsp.Item,Fault>']
[modules.app]
lang='cpp'
sources=['main.cc']
deps=['mid']
[targets.player]
kind='bin'
entry='app'
"#,
    );
    p.put("dsp.c", "static dsp_Item echo(dsp_Item x){return x;}");
    p.put(
        "mid.cc",
        r#"
std::expected<mid::dsp_Item,mid::Fault> conv(mid::dsp_Item x,mid::dsp_Color c){
    if(c!=dsp::Color_red) return std::unexpected(mid::Fault_invalid);
    return dsp::echo(x);
}"#,
    );
    p.put(
        "main.cc",
        r#"
#include "forge/mid.hpp"
#include <cassert>
int main(){
    mid::dsp_Item x{};
    x.tag=dsp_Item_number;
    x.payload.number=42;
    mid::dsp_Color c=dsp_Color_red;
    auto y=mid::conv(x,c);
    assert(y && y->tag==dsp_Item_number && y->payload.number==42);
    assert(mid::conv(x,dsp_Color_blue).error()==mid::Fault_invalid);
}"#,
    );
    p.ok(&["run"]);
}

#[test]
fn cpp_recompiles_when_an_earlier_include_directory_gains_a_header() {
    let p = Project::new();
    p.put(
        "forge.toml",
        r#"
[hub]
schema=1
package='demo'
major=1
default='player'
[modules.app]
lang='cpp'
sources=['main.cc']
[targets.player]
kind='bin'
entry='app'
"#,
    );
    p.put(
        "main.cc",
        "#include <k.h>\n#include <stdio.h>\nint main(){printf(\"%d\\n\",K);}",
    );
    let dirs = ["a", "b"].map(|name| p.0.join(name));
    for dir in &dirs {
        fs::create_dir(dir).unwrap();
    }
    let run = || {
        let out = p
            .command()
            .env("CPLUS_INCLUDE_PATH", std::env::join_paths(&dirs).unwrap())
            .args(["run", "--explain-misses"])
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", text(&out.stderr));
        out
    };
    p.put("b/k.h", "#define K 3");
    let first = run();
    assert_eq!(text(&first.stdout), "3\n");
    // A freshly written header can still be inside the store's settle
    // window on Linux. Populate the cache once it is eligible.
    if text(&first.stderr).contains("hub uncached app ") {
        assert_eq!(text(&run().stdout), "3\n");
    }
    let warm = text(&run().stderr);
    assert!(warm.contains("hub local app "), "{warm}");
    p.put("a/k.h", "#define K 4");
    let rebuilt = run();
    assert!(text(&rebuilt.stderr).contains("hub compile app "), "{rebuilt:?}");
    assert_eq!(text(&rebuilt.stdout), "4\n");
}

#[test]
fn multifile_archives_require_the_declared_provider() {
    for (lang, ext) in [("cpp", "cc"), ("objc", "m"), ("objcpp", "mm")] {
        if lang != "cpp" && !cfg!(target_os = "macos") {
            continue;
        }
        let p = Project::new();
        p.put(
            "forge.toml",
            &format!(
                r#"
[hub]
schema=1
package='demo'
major=1
default='signal'
[modules.dsp]
lang='{lang}'
sources=['lib.{ext}','other.{ext}']
header='lib.h'
exports=['fn gain(x:u32)->u32']
[targets.signal]
kind='staticlib'
public=['dsp']
"#
            ),
        );
        p.put("lib.h", "uint32_t gain(uint32_t);");
        p.put(&format!("other.{ext}"), "void unrelated(void){}");
        let lib = format!("lib.{ext}");
        // A different overload cannot satisfy the shim's reference.
        p.put(
            &lib,
            if lang == "objc" {
                ""
            } else {
                "uint32_t gain(){return 1;}"
            },
        );
        p.fail(&["build"], "missing Hub definition");
        assert!(!p.dir().join("dev/signal/lib/libsignal.a").exists());
        p.put(&lib, "uint32_t gain(uint32_t x){return x+1;}");
        p.ok(&["build"]);
    }
}

#[cfg(target_os = "macos")]
#[test]
fn swift_cache_tracks_the_frontend_selected_by_the_driver() {
    let p = pair("swift", "c");
    fs::create_dir_all(p.0.join("usr/bin")).unwrap();
    p.script(
        "swiftc",
        r#"if [ "$1" = -print-target-info ]; then
    printf '{"paths":{"runtimeResourcePath":"%s/usr/lib/swift"}}\n' "$(dirname "$0")"
    exit 0
fi
exec /usr/bin/swiftc "$@""#,
    );
    let check = || {
        let out = p
            .command()
            .env("FORGE_SWIFT_BIN", p.0.join("swiftc"))
            .args(["check", "--explain-misses"])
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", text(&out.stderr));
        text(&out.stderr)
    };
    p.put("usr/bin/swift-frontend", "version 1");
    assert!(check().contains("hub compile app "));
    assert!(check().contains("hub local app "));
    p.put("usr/bin/swift-frontend", "version 2");
    assert!(check().contains("hub compile app "));
}

#[cfg(all(target_arch = "aarch64", any(target_os = "macos", target_env = "gnu")))]
#[path = "rust_lto.rs"]
mod rust_lto;

#[test]
fn edited_links_reuse_function_snapshots_across_private_outputs() {
    let p = Project::new();
    p.put(
        "forge.toml",
        r#"
[hub]
schema=1
package='demo'
major=1
default='player'
[profile.release]
lto='required'
[modules.app]
lang='c'
sources=['main.c','leaves.c']
header='leaves.h'
[targets.player]
kind='bin'
entry='app'
[targets.other]
kind='bin'
entry='app'
"#,
    );
    p.cc_driver(
        r#"
for arg do
    case "$arg" in */forge-link-*/player) echo "$arg" >> stages;; esac
done
exec clang "$@"
"#,
    );
    // Reach the normal 512-function threshold, with one large unchanged
    // body and a live table so the optimizer cannot discard the leaves.
    let mut leaves = String::new();
    let mut table = String::from("unsigned (*const table[])(unsigned) = {");
    for i in 0..512 {
        leaves.push_str(&format!("unsigned f{i}(unsigned x) {{ return x+{i}; }}\n"));
        table.push_str(&format!("f{i},"));
    }
    leaves.push_str(&table);
    leaves.push_str("};\n__attribute__((noinline)) unsigned mix(unsigned x) {");
    leaves.push_str(&"x ^= x >> 7; x *= 31;".repeat(16));
    leaves.push_str("return x; }");
    p.put("leaves.c", &leaves);
    p.put("leaves.h", "extern unsigned (*const table[])(unsigned); unsigned mix(unsigned);");
    let link = |product: &str, edit: u32| {
        p.put(
            "main.c",
            &format!(
                r#"
#include "leaves.h"
int main(int argc, char **argv) {{ return (mix(table[argc & 511](argc)) + {edit}) & 127; }}
"#
            ),
        );
        let log = text(&p.ok(&["build", "--release", "--target", product]).stderr);
        assert!(log.contains("as one, optimized by Forge"), "{log}");
        log
    };
    let cold = link("player", 1);
    assert!(cold.contains("bodies 0/1"), "{cold}");
    let edited = link("player", 2);
    assert!(edited.contains("bodies 1/1"), "{edited}");
    let paths = fs::read_to_string(p.0.join("stages")).unwrap();
    let stages = paths.lines().collect::<std::collections::BTreeSet<_>>();
    assert_eq!(stages.len(), 2, "{paths}");
    assert!(stages.iter().all(|s| !std::path::Path::new(s).exists()));
    let other = link("other", 3);
    assert!(other.contains("bodies 0/1"), "{other}");
}

#[cfg(target_os = "macos")]
#[test]
fn native_cpp23_entry_shares_only_the_unwrapped_misses() {
    let p = Project::new();
    let names = (0..17).map(|i| format!("'unit{i}.cpp'")).collect::<Vec<_>>().join(",");
    p.put("forge.toml", &format!(r#"
[hub]
schema=1
package='demo'
major=1
default='app'
[modules.app]
lang='cpp'
standard='c++23'
sources=[{names}]
header='app.hpp'
[targets.app]
kind='bin'
entry='app'
"#));
    p.put("app.hpp", "#pragma once\n");
    let prefix = "#include <algorithm>\n#include <vector>\nstatic_assert(__COUNTER__ == 0);\n";
    p.put("unit0.cpp", &format!("{prefix}int f1(); int main() {{ return f1() != 1; }}"));
    for i in 1..17 {
        p.put(&format!("unit{i}.cpp"), &format!("{prefix}int f{i}() {{ return {i}; }}"));
    }
    let run = || text(&p.ok(&["run", "--release", "--explain-misses"]).stderr);
    let cold = run();
    assert!(!cold.contains("hub candidate app") && cold.contains("hub built precompiled system headers"), "{cold}");
    assert_eq!(cold.matches("hub pch app").count(), 17, "{cold}");
    let off = text(&p.ok(&["run", "--release", "--no-lto", "--explain-misses"]).stderr);
    for hit in [run(), off] {
        assert_eq!(hit.matches("hub local app").count(), 17, "{hit}");
        assert!(!hit.contains("precompiled") && !hit.contains("hub compile app"), "{hit}");
    }
    p.put("unit1.cpp", &format!("{prefix}int f1() {{ return 2-1; }}"));
    let changed = run();
    assert!(changed.contains("hub reusing precompiled system headers") && changed.contains("hub pch app.1") && changed.contains("hub local app.2"), "{changed}");
}

#[cfg(target_os = "macos")]
#[test]
fn edited_hub_links_rebind_both_private_maps() {
    let p = pair("c", "c");
    let manifest = fs::read_to_string(p.0.join("forge.toml")).unwrap();
    p.put("forge.toml", &format!("{manifest}\n[profile.release]\nlto='required'\n"));
    p.put("api.forge", "fn gain(x:u32)->u32");
    p.put("main.c", "#include <stdio.h>\nint main(void){printf(\"%u\\n\",dsp_gain(7));}");
    let link = |factor| {
        p.put("lib.c", &format!("uint32_t gain(uint32_t x){{return x*{factor};}}"));
        let out = p.command().env("CC", "/usr/bin/cc").args(["run", "--release"]).output().unwrap();
        let log = text(&out.stderr);
        assert!(out.status.success() && !log.contains("native LTO fallback"), "{log}");
        assert_eq!(text(&out.stdout), format!("{}\n", 7 * factor));
        log
    };
    let cold = link(3);
    assert_eq!(cold.matches("resolved link plan").count(), 2, "{cold}");
    let warm = link(4);
    assert!(warm.contains("cached reference link plan") && warm.contains("cached final link plan"), "{warm}");
}
