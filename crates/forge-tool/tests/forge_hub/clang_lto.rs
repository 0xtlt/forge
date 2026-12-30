//! Exercise the real frontends, both executable links and the published plan.
use super::*;
use serde_json::Value;

const GAIN: &str = "uint32_t gain(uint32_t x) noexcept {return x*7u+17u;}";
const C_PROBE: &str = r#"
#include <stdio.h>
__attribute__((used,noinline)) unsigned probe(unsigned x){return dsp_gain(x)+1;}
int main(int argc, char **argv){printf("%u\n",probe(argc));}
"#;
const SWIFT: &str = r#"
@inline(never) func probe(_ x:UInt32) -> UInt32 { dspGain(x) &+ 1 }
let seed = UInt32(truncatingIfNeeded: CommandLine.arguments.count)
"#;
const OFF: &[&str] = &["run", "--release", "--no-lto"];
const PROVE: &[&str] = &["run", "--release", "--require-inline", "app.probe=dsp.gain"];

fn setup(client: &str, provider: &str) -> Project {
    let p = Project::new();
    let app = match client {
        "swift" => "sources=['main.swift']",
        "zig" => "root='main.zig'",
        "rust" => "root='main.rs'",
        _ => "sources=['main.c']",
    };
    let ext = match provider {
        "objc" => "m",
        "objcpp" => "mm",
        _ => "cpp",
    };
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
lang='{provider}'
sources=['lib.{ext}']
exports=['fn gain(x:u32)->u32']
[modules.app]
lang='{client}'
{app}
deps=['dsp']
[targets.player]
kind='bin'
entry='app'
"#
        ),
    );
    p.put(&format!("lib.{ext}"), &GAIN.replace(" noexcept", if provider == "objc" { "" } else { " noexcept" }));
    match client {
        "zig" => p.put(
            "main.zig",
            r#"
const dsp = @import("forge/dsp.zig");
export fn probe(x:u32) u32 { return dsp.gain(x) +% 1; }
pub export fn main(argc:c_int, _: [*][*:0]u8) c_int {
    const x:u32 = @bitCast(argc);
    return @intFromBool(@call(.never_inline,probe,.{x}) != 25);
}
"#,
        ),
        "rust" => p.put(
            "main.rs",
            r#"
#[unsafe(no_mangle)] #[inline(never)]
pub extern "C" fn probe(x:u32) -> u32 { crate::dsp::gain(x).wrapping_add(1) }
fn main() -> std::process::ExitCode { std::process::ExitCode::from(u8::from(probe(1)!=25)) }
"#,
        ),
        "swift" => p.put("main.swift", &format!("{SWIFT}\nprint(probe(seed))")),
        _ => p.put("main.c", C_PROBE),
    }
    p
}

fn required(p: &Project) {
    let spec = fs::read_to_string(p.0.join("forge.toml")).unwrap();
    p.put("forge.toml", &format!("{spec}\n[profile.release]\nlto='required'\n"));
}

fn binary(p: &Project) -> PathBuf {
    p.dir().join("release/player/bin/player")
}

fn plan(p: &Project) -> Value {
    serde_json::from_slice(&fs::read(binary(p).with_file_name("link.json")).unwrap()).unwrap()
}

fn invoke(p: &Project, args: &[&str]) -> Output {
    p.command().env("CC", "clang").env("CXX", "clang++").args(args).output().unwrap()
}

fn run(p: &Project, args: &[&str]) -> Output {
    let out = invoke(p, args);
    assert!(out.status.success(), "{args:?}: {}", text(&out.stderr));
    out
}

fn probe(p: &Project) -> String {
    let out = if cfg!(target_os = "macos") {
        Command::new("otool").arg("-tvV").arg(binary(p)).output().unwrap()
    } else {
        Command::new("objdump").args(["-d", "--no-show-raw-insn"]).arg(binary(p)).output().unwrap()
    };
    assert!(out.status.success());
    let asm = text(&out.stdout);
    let mut lines = asm.lines();
    let label = lines
        .find(|l| matches!(*l, "_probe:" | "_src.main.probe:") || l.ends_with(" <probe>:") || l.starts_with("_$s7fh1_app5probe") && l.ends_with(':'))
        .expect("retained probe");
    // On Darwin, otool can print Zig's local alias at the exported address.
    if label == "_src.main.probe:" {
        let nm = Command::new("nm").arg("-g").arg(binary(p)).output().unwrap();
        assert!(nm.status.success());
        let addr = lines.clone().next().unwrap().split_whitespace().next().unwrap();
        assert!(text(&nm.stdout).lines().any(|l| l == format!("{addr} T _probe")), "retained probe");
    }
    let body = lines.take_while(|l| !l.ends_with(':')).collect::<Vec<_>>().join("\n");
    assert!(body.contains("ret"), "{body}");
    body
}

fn check_cpp(client: &str) {
    let p = setup(client, "cpp");
    required(&p);
    let control = run(&p, OFF);
    if client == "c" || client == "swift" {
        assert_eq!(text(&control.stdout), "25\n");
    }
    assert!(probe(&p).contains("_m3dsp_f4gain_"));
    let out = run(&p, PROVE);
    assert_eq!(out.stdout, control.stdout);
    let code = probe(&p);
    assert!(!code.contains("_m3dsp_f4gain_") && !code.contains("\tbl\t"), "{code}");
    let link = plan(&p);
    assert_eq!(link["lto"], "fused");
    let units = link["bodies"].as_array().unwrap();
    for lang in [client, "cpp"] {
        assert!(
            units.iter().any(|u| u["language"] == lang && u["status"] == "merged" && (lang == "rust" || u["ir"] == true)),
            "{link}"
        );
    }
    assert!(units.iter().any(|u| u["language"] == "contract" && u["status"] == "native" && u["ir"] == false));
}

#[test]
fn c_to_cpp() {
    check_cpp("c")
}

#[test]
fn rust_to_cpp() {
    check_cpp("rust")
}

#[test]
fn zig_to_cpp() {
    if has_zig() {
        check_cpp("zig")
    }
}

#[cfg(target_os = "macos")]
#[test]
fn swift_to_cpp() {
    check_cpp("swift")
}

#[cfg(target_os = "macos")]
#[test]
fn swift_class_metadata_imports_cpp_without_moving_owner() {
    let p = setup("swift", "cpp");
    p.put("main.swift", &format!("{SWIFT}\nfinal class Box {{ let x:UInt32; init(_ x:UInt32){{ self.x=x }} }}\nlet box=Box(seed)\nprint(probe(box.x))"));
    required(&p);
    let baseline = run(&p, OFF);
    assert!(probe(&p).contains("_f4gain_"));
    for _ in 0..2 {
        assert_eq!(run(&p, PROVE).stdout, baseline.stdout);
        let link = plan(&p);
        assert_eq!(link["lto"], "imported");
        assert!(link["edges"].as_array().unwrap().iter().any(|e| e["provider"] == "dsp" && e["status"] == "imported"));
        assert!(!probe(&p).contains("_f4gain_"));
    }
}

#[test]
fn throwing_cpp_stays_native_and_required_preserves_product() {
    let p = setup("c", "cpp");
    p.put("lib.cpp", "uint32_t gain(uint32_t x) { if(x==17) throw x; return x*7u+17u; }");
    let baseline = run(&p, OFF);
    assert_eq!(run(&p, &["run", "--release"]).stdout, baseline.stdout);
    let link = plan(&p);
    assert!(
        link["bodies"]
            .as_array()
            .unwrap()
            .iter()
            .any(|u| u["language"] == "cpp" && u["status"] == "native" && u["ir"] == false && u["reason"].is_string()),
        "{link}"
    );
    assert!(probe(&p).contains("_f4gain_"));
    let saved = fs::read(binary(&p)).unwrap();
    let missing = invoke(&p, PROVE);
    assert!(!missing.status.success() && text(&missing.stderr).contains("could not prove inline"), "{missing:?}");
    required(&p);
    let rejected = invoke(&p, &["build", "--release"]);
    assert!(!rejected.status.success() && text(&rejected.stderr).contains("required native LTO: dsp"), "{rejected:?}");
    assert_eq!(fs::read(binary(&p)).unwrap(), saved);
}

#[cfg(target_os = "macos")]
#[test]
fn objc_leaves_retain_the_pool_and_native_provider() {
    for client in ["c", "swift"] {
        for lang in ["objc", "objcpp"] {
            let p = setup(client, lang);
            required(&p);
            let before = run(&p, OFF);
            assert!(probe(&p).contains("_f4gain_"));
            let after = run(&p, &["run", "--release"]);
            assert_eq!(before.stdout, after.stdout);
            assert_eq!(text(&after.stdout), "25\n");
            let link = plan(&p);
            assert_eq!(link["lto"], "imported");
            assert!(
                link["bodies"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|u| u["language"] == lang && u["ir"] == true && u["status"] == "native")
            );
            let code = probe(&p);
            assert!(!code.contains("_f4gain_"), "{code}");
            let push = code.find("objc_autoreleasePoolPush").unwrap();
            assert!(code.find("objc_autoreleasePoolPop").unwrap() > push);
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
fn observable_autorelease_is_drained_on_each_return() {
    let p = setup("c", "objc");
    p.put(
        "lib.m",
        r#"
volatile unsigned drops;
@interface Token : NSObject
@end
@implementation Token
- (void)dealloc { ++drops; }
@end
// Hand an actual +1 to the runtime. An unused +0 factory result can
// instead be claimed and released immediately by the ARC caller.
extern void *enqueue(void *) __asm__("_objc_autorelease");
uint32_t gain(uint32_t x) {
    unsigned before = drops;
    enqueue((__bridge_retained void *)[Token new]);
    if (drops != before) abort();
    return x + before;
}
"#,
    );
    p.put(
        "main.c",
        r#"
extern volatile unsigned drops;
int main(void) {
    if (dsp_gain(7) != 7 || drops != 1) return 1;
    if (dsp_gain(7) != 8 || drops != 2) return 2;
    return 0;
}
"#,
    );
    run(&p, OFF);
    run(&p, &["run", "--release"]);
    assert!(
        plan(&p)["bodies"]
            .as_array()
            .unwrap()
            .iter()
            .any(|u| u["language"] == "objc" && u["status"] == "native" && u["ir"] == false)
    );
    required(&p);
    p.fail(&["build", "--release"], "required native LTO: dsp");
}

#[cfg(target_os = "macos")]
#[test]
fn odr_guard_constructor_order_personalities_and_archived_category() {
    let p = setup("c", "cpp");
    let spec = fs::read_to_string(p.0.join("forge.toml")).unwrap().replace("deps=['dsp']", "deps=['dsp','state','events']");
    p.put(
        "forge.toml",
        &format!(
            r#"{spec}
[modules.state]
lang='cpp'
header='state.hpp'
sources=['first.cpp','second.cpp']
exports=['fn check(x:u32)->u32']
[modules.events]
lang='objc'
header='events.h'
sources=['events.m','category.m']
exports=['fn answer()->u32']
[targets.events]
kind='staticlib'
public=['events']
"#
        ),
    );
    p.put(
        "state.hpp",
        r#"
#pragma once
unsigned check(unsigned);
unsigned seed();
extern volatile unsigned order;
template<class T> __attribute__((noinline)) T *cell() {
    static T value = seed();
    return &value;
}
unsigned *other();
"#,
    );
    p.put(
        "first.cpp",
        r#"
volatile unsigned order;
__attribute__((constructor)) static void first() { order = order*10+1; }
static unsigned initializations;
unsigned seed() { ++initializations; return 31; }
static __attribute__((noinline)) unsigned risky(unsigned x) {
    if (x) throw int(x);
    return 12;
}
unsigned check(unsigned x) {
    if (order != 12 || cell<unsigned>() != other() || initializations != 1) abort();
    if (x) {
        if (*cell<unsigned>() != 31) abort();
        *other() += 11;
    }
    if (*cell<unsigned>() != 42) abort();
    try { return risky(x); } catch (int n) { return n+40; }
}
"#,
    );
    p.put(
        "second.cpp",
        r#"
__attribute__((constructor)) static void second() { order = order*10+2; }
unsigned *other() { return cell<unsigned>(); }
"#,
    );
    p.put(
        "events.h",
        r#"
#pragma once
uint32_t answer(void);
@interface NSObject (HubAnswer)
- (uint32_t)hubAnswer;
@end
"#,
    );
    p.put(
        "category.m",
        r#"
@implementation NSObject (HubAnswer)
- (uint32_t)hubAnswer { return 42; }
@end
"#,
    );
    p.put(
        "events.m",
        r#"
uint32_t answer(void) {
    NSObject *obj = [NSObject new];
    if (![obj respondsToSelector:@selector(hubAnswer)]) return 0;
    @try { @throw obj; }
    @catch (NSObject *caught) { return [caught hubAnswer] == 42 ? 7 : 0; }
}
"#,
    );
    p.put(
        "main.c",
        &format!(
            "{}\nint main(void) {{ return probe(1)!=25 || state_check(1)!=41 || state_check(0)!=12 || events_answer()!=7; }}",
            C_PROBE.split_once("int main").unwrap().0
        ),
    );
    run(&p, OFF);
    run(&p, PROVE);
    let nm = Command::new("nm").arg(binary(&p)).output().unwrap();
    assert!(nm.status.success());
    let symbols = text(&nm.stdout);
    for expected in ["___gxx_personality_v0", "___objc_personality_v0", "__ZGVZ4cellIjEPT_vE5value", "__ZZ4cellIjEPT_vE5value"]
    {
        assert_eq!(symbols.lines().filter(|s| s.ends_with(expected)).count(), 1, "{symbols}");
    }
    assert_eq!(plan(&p)["lto"], "fused");
    run(&p, &["build", "--release", "--target", "events"]);
    let dir = p.dir().join("release/events/lib");
    let plan: Value = serde_json::from_slice(&fs::read(dir.join("link.json")).unwrap()).unwrap();
    let flags: Vec<_> = plan["libraries"].as_array().unwrap().iter().map(|s| s.as_str().unwrap()).collect();
    assert!(flags.contains(&"-Wl,-ObjC"));
    p.put("client.c", "#include <events.h>\nint main(void){return events_answer()!=7;}");
    // No conventional symbol pulls in category.m. The negative control
    // must miss it, and replaying the published flags must load it.
    for load in [false, true] {
        let client = p.0.join("client");
        let out = cc()
            .arg("-I")
            .arg(&dir)
            .arg(p.0.join("client.c"))
            .arg(dir.join("libevents.a"))
            .args(flags.iter().filter(|&&s| load || s != "-Wl,-ObjC"))
            .arg("-o")
            .arg(&client)
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", text(&out.stderr));
        assert_eq!(Command::new(client).status().unwrap().code(), Some(i32::from(!load)));
    }
}

fn rust_leaf(lang: &str, extra: &str) -> Project {
    let p = Project::new();
    let ext = if lang == "cpp" { "cpp" } else { "c" };
    p.put(
        "forge.toml",
        &format!(
            r#"
[hub]
schema=1
package='demo'
major=1
default='player'
[modules.rs]
lang='rust'
root='lib.rs'
exports=['fn mix(x:u32)->u32']
[modules.app]
lang='{lang}'
sources=['main.{ext}']
deps=['rs'{extra}]
[targets.player]
kind='bin'
entry='app'
"#
        ),
    );
    p.put("lib.rs", "pub fn mix(x:u32)->u32 { x.wrapping_mul(7).wrapping_add(17) }");
    p
}

fn check_rust_fusion(p: &Project) {
    let args = ["run", "--release", "--require-inline", "app.probe=rs.mix"];
    let control = run(p, OFF);
    assert!(probe(p).contains("_m2rs_f3mix_"));
    for _ in 0..2 {
        assert_eq!(run(p, &args).stdout, control.stdout);
        assert_eq!(plan(p)["lto"], "fused");
        assert!(!probe(p).contains("_m2rs_f3mix_"));
    }
}

#[test]
fn cpp_template_entry_fuses_rust() {
    let p = rust_leaf("cpp", "");
    required(&p);
    p.put(
        "main.cpp",
        r#"
#include <algorithm>
#include <vector>
extern "C" __attribute__((used,noinline)) unsigned probe(unsigned x) { return rs::mix(x)+1; }
int main(int argc, char **) {
    std::vector<unsigned> v;
    for (unsigned i = argc + 32; i; --i) v.push_back(i);
    std::sort(v.begin(), v.end());
    return probe(v.front()) != 25 || v.back() != unsigned(argc + 32);
}
"#,
    );
    check_rust_fusion(&p);
    let bytes = fs::read(p.dir().join("release/player/obj/app.o")).unwrap();
    assert!(!forge_lto::program::Symbols::read(&bytes).unwrap().weak.is_empty());
}

#[cfg(target_os = "macos")]
#[test]
fn objc_leaf_does_not_displace_rust_fusion() {
    let p = rust_leaf("c", ",'extra'");
    let spec = fs::read_to_string(p.0.join("forge.toml")).unwrap();
    p.put(
        "forge.toml",
        &format!("{spec}\n[modules.extra]\nlang='objc'\nsources=['extra.m']\nexports=['fn gain(x:u32)->u32']"),
    );
    p.put(
        "main.c",
        r#"
#include <stdio.h>
__attribute__((used,noinline)) unsigned probe(unsigned x) { return rs_mix(x)+1; }
int main(int argc, char **argv) {
    printf("%u\n", extra_gain(argc));
    return probe(argc) != 25;
}
"#,
    );
    for rounds in [1, 18] {
        let mix = "x ^= x >> 13; x *= 0x85ebca6bu;".repeat(rounds);
        p.put("extra.m", &format!("uint32_t gain(uint32_t x) {{ {mix} return x; }}"));
        check_rust_fusion(&p);
        let link = plan(&p);
        assert!(link["bodies"].as_array().unwrap().iter().any(|b| {
            b["language"] == "objc" && b["ir"] == true && b["status"] == "native"
        }), "{link}");
    }
}

#[test]
fn rejected_provider_is_private_and_cached_with_its_headers() {
    for (lang, file) in [("cpp", "lib.cpp"), ("objc", "lib.m")] {
        if lang == "objc" && !cfg!(target_os = "macos") {
            continue;
        }
        let p = setup("c", lang);
        let spec = fs::read_to_string(p.0.join("forge.toml")).unwrap();
        let args = ["run", "--release", "--explain-misses"];
        required(&p);
        run(&p, &args);
        let object = p.dir().join("release/player/obj/dsp.o");
        let accepted = fs::read(&object).unwrap();
        p.put(file, "#include \"gain.h\"\n");
        p.put(
            "gain.h",
            "#warning native_provider\nvolatile unsigned offset = 17;\nuint32_t gain(uint32_t x){return x*7u+offset;}",
        );
        let fail = || {
            let out = invoke(&p, &args);
            let log = text(&out.stderr);
            assert!(!out.status.success() && log.contains("required native LTO: dsp:"), "{log}");
            log
        };
        assert!(fail().contains("hub candidate dsp "));
        assert_eq!(fs::read(&object).unwrap(), accepted);
        p.put("forge.toml", &spec);
        let build = || text(&run(&p, &args).stderr);
        let cold = build();
        assert_eq!(cold.matches("warning: native_provider").count(), 1, "{cold}");
        assert!(cold.contains("hub candidate dsp "), "{cold}");
        let native = fs::read(&object).unwrap();
        assert!(forge::read_ir_payload(&native).is_none());
        let warm = build();
        assert!(warm.contains("hub local dsp ") && !warm.contains("hub candidate dsp "), "{warm}");
        fs::remove_file(&object).unwrap();
        required(&p);
        assert!(!fail().contains("hub candidate dsp "));
        assert!(!object.exists());
        p.put("forge.toml", &spec);
        let restored = build();
        assert!(restored.contains("hub restore dsp ") && !restored.contains("hub candidate dsp "), "{restored}");
        assert_eq!(fs::read(&object).unwrap(), native);
        p.put("gain.h", "uint32_t gain(uint32_t x){return x*7u+17u;}");
        let edited = build();
        assert!(edited.contains("hub candidate dsp "), "{edited}");
        let updated = fs::read(&object).unwrap();
        assert!(forge::read_ir_payload(&updated).is_some());
        p.put("gain.h", "#error invalid_provider\n");
        let invalid = invoke(&p, &args);
        let log = text(&invalid.stderr);
        assert!(!invalid.status.success());
        assert_eq!(log.matches("error: invalid_provider").count(), 1, "{log}");
        assert_eq!(fs::read(&object).unwrap(), updated);
    }
}

#[cfg(target_os = "macos")]
#[test]
fn objc_leaf_keeps_c_and_zig_in_the_same_link() {
    if !has_zig() {
        return;
    }
    let p = setup("c", "objc");
    let spec = fs::read_to_string(p.0.join("forge.toml")).unwrap().replace("deps=['dsp']", "deps=['mid','dsp']");
    p.put(
        "forge.toml",
        &format!(
            r#"{spec}
[modules.mid]
lang='c'
sources=['mid.c']
exports=['fn mix(x:u32)->u32']
deps=['zl']
[modules.zl]
lang='zig'
root='leaf.zig'
exports=['fn mix(x:u32)->u32']
"#
        ),
    );
    p.put("leaf.zig", "pub fn mix(x:u32) u32 { return x *% 7 +% 17; }");
    p.put("mid.c", "uint32_t mix(uint32_t x){return zl_mix(x);}");
    p.put(
        "main.c",
        r#"
__attribute__((used,noinline)) unsigned probe(unsigned x){return mid_mix(x)+1;}
int main(int argc, char **argv){return probe(argc)!=25 || dsp_gain(argc)!=24;}
"#,
    );
    run(&p, &["run", "--release", "--require-inline", "app.probe=mid.mix"]);
    let link = plan(&p);
    assert_eq!(link["lto"], "fused");
    let units = link["bodies"].as_array().unwrap();
    for name in ["app", "mid", "zl"] {
        assert!(units.iter().any(|u| u["module"] == name && u["status"] == "merged"), "{link}");
    }
}
