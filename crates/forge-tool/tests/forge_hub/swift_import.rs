//! Exercise the actual Swift driver, ownership shims and both links.
use super::*;
use object::{Object, ObjectSection, ObjectSymbol};
use serde_json::Value;

const GAIN: &str = "uint32_t gain(uint32_t x){return x*7u+17u;}";
const FAULT: &str = "enum Fault { empty=1, invalid=9 }\nfn safe(x:u32)->Result<u32,Fault>";
const SAFE: &str = "uint32_t safe(uint32_t x,uint32_t*out){if(!x)return 1;*out=x;return 0;}";
const THROW: &str = r#"
do { _ = try dspSafe(0); fatalError() } catch { precondition(error == .empty) }
precondition((try? dspSafe(42)) == 42)
"#;
const HOT: &str = r#"
@inline(never) func hot(_ x:UInt32) -> UInt32 {
    var s:UInt32 = 0
    for i in 0..<32 { s &+= dspGain(UInt32(i) ^ x) }
    return s
}
"#;
const PROVE: &[&str] = &["run", "--release", "--require-inline", "app.probe=dsp.gain"];

fn setup(provider: &str, api: &str, lib: &str, swift: &str, hot: &str) -> Project {
    let p = Project::new();
    let spec = if provider == "c" { "sources=['lib.c']" } else { "root='lib.zig'" };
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
{spec}
iface='api.forge'
[modules.app]
lang='swift'
sources=['main.swift']
deps=['dsp']
[targets.player]
kind='bin'
entry='app'
"#
        ),
    );
    p.put("api.forge", &format!("fn gain(x:u32)->u32\n{api}\n"));
    p.put(&format!("lib.{provider}"), lib);
    p.put(
        "main.swift",
        &format!(
            r#"
{hot}
@inline(never) func probe(_ x:UInt32) -> UInt32 {{ dspGain(x) &+ 1 }}
let seed = UInt32(truncatingIfNeeded: CommandLine.arguments.count)
{swift}
print(probe(seed), hot(seed))
"#
        ),
    );
    p
}

fn plan(p: &Project) -> Value {
    serde_json::from_slice(&fs::read(p.dir().join("release/player/bin/link.json")).unwrap()).unwrap()
}

fn check_calls(p: &Project, present: bool) {
    let bin = p.dir().join("release/player/bin/player");
    let out = Command::new("otool").arg("-tvV").arg(&bin).output().unwrap();
    assert!(out.status.success());
    let asm = text(&out.stdout);
    for label in ["5probe", "3hot"] {
        let mut lines = asm.lines();
        lines.find(|l| l.starts_with(&format!("_$s7fh1_app{label}")) && l.ends_with(':')).expect("retained caller");
        let body: Vec<_> = lines.take_while(|l| !l.ends_with(':')).collect();
        assert!(!body.is_empty());
        let calls =
            body.iter().any(|line| matches!(line.split_whitespace().nth(1), Some("bl" | "b")) && line.contains("_f4gain_"));
        assert_eq!(calls, present, "{label}: {body:?}");
    }
    let bytes = fs::read(bin).unwrap();
    let file = object::File::parse(&*bytes).unwrap();
    assert!(file.symbols().any(|s| s.is_definition() && s.name().unwrap().contains("_f4gain_")));
}

fn paired(p: &Project, metadata: &str) -> String {
    let control = p.ok(&["run", "--release", "--no-lto"]);
    check_calls(p, true);
    let optimized = p.ok(PROVE);
    assert_eq!(optimized.stdout, control.stdout);
    check_calls(p, false);
    let bytes = fs::read(p.dir().join("release/player/obj/app.o")).unwrap();
    let file = object::File::parse(&*bytes).unwrap();
    assert!(file.section_by_name(metadata).unwrap().size() > 0);
    let link = plan(p);
    assert_eq!(link["lto"], "imported");
    let units = link["bodies"].as_array().unwrap();
    assert!(units.iter().any(|b| b["module"] == "app" && b["status"] == "imported"));
    assert!(units.iter().any(|b| b["module"] == "dsp" && b["ir"] == true && b["status"] == "native"));
    assert!(units.iter().any(|b| b["language"] == "contract" && b["status"] == "native"));
    assert!(!link["roots"].as_array().unwrap().is_empty());
    let edges = link["edges"].as_array().unwrap();
    for caller in ["5probe", "3hot"] {
        assert!(
            edges.iter().any(|e| e["status"] == "imported"
                && e["caller"].as_str().unwrap().contains(caller)
                && e["callee"].as_str().unwrap().contains("_f4gain_")),
            "{edges:?}"
        );
    }
    text(&optimized.stdout)
}

#[test]
fn plain_caller_still_merges_both_units() {
    let p = setup("c", "", GAIN, "", HOT);
    assert_eq!(text(&p.ok(PROVE).stdout), "25 4016\n");
    let link = plan(&p);
    assert_eq!(link["lto"], "fused");
    let units = link["bodies"].as_array().unwrap();
    assert_eq!(units.iter().filter(|u| u["status"] == "merged").count(), 2);
    assert!(
        link["edges"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["status"] == "merged" && e["caller"].as_str().unwrap().contains("5probe"))
    );
}

#[test]
fn typed_error_and_changed_provider() {
    let p = setup("c", FAULT, &format!("{GAIN}\n{SAFE}"), THROW, HOT);
    assert_eq!(paired(&p, "__swift5_fieldmd"), "25 4016\n");
    let before = plan(&p);
    assert!(
        before["edges"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["status"] == "native" && e["callee"].as_str().unwrap().contains("_f4safe_") && e["reason"].is_string())
    );
    p.fail(&["build", "--release", "--require-inline", "app.probe=dsp.safe"], "could not prove imported site");
    assert!(text(&p.ok(PROVE).stderr).contains("direct calls (cached)"));
    p.put("lib.c", &format!("{}\n{SAFE}", GAIN.replace("*7u", "*9u")));
    assert_eq!(text(&p.ok(PROVE).stdout), "27 5008\n");
    assert_ne!(before["key"], plan(&p)["key"]);
    check_calls(&p, false);
    let manifest = fs::read_to_string(p.0.join("forge.toml")).unwrap();
    p.put("forge.toml", &format!("{manifest}\n[profile.release]\nlto='required'\n"));
    assert_eq!(text(&p.ok(PROVE).stdout), "27 5008\n");
}

#[test]
fn typed_error_and_zig() {
    let lib = r#"
const api = @import("root");
pub fn safe(x:u32) api.FaultError!u32 { if (x==0) return error.empty; return x; }
pub fn gain(x:u32) u32 { return x *% 7 +% 17; }
"#;
    let p = setup("zig", FAULT, lib, THROW, HOT);
    assert_eq!(paired(&p, "__swift5_fieldmd"), "25 4016\n");
}

#[test]
fn owned_buffer_transfer_and_close_during_borrow() {
    let api = r#"
resource Meter
fn pass_bytes(b:OwnedBytes)->OwnedBytes
fn create_meter()->Own<Meter>
fn relay_meter(m:Own<Meter>)->Own<Meter>
fn disposed()->u32
"#;
    let lib = r#"
static OwnedBytes pass_bytes(OwnedBytes *b) { return fh1_move(b); }
static uint32_t drops;
static void dispose(void *p) { if (p != &drops) abort(); ++drops; }
static dsp_Meter create_meter(void) { return dsp_Meter_create(&drops, dispose); }
static dsp_Meter relay_meter(dsp_Meter *m) { return fh1_take(m); }
static uint32_t disposed(void) { return drops; }
"#;
    let swift = r#"
let b = dspPassBytes(DspOwnedBytes(copying:[42],capacity:4)!)
b.withBuffer { precondition($0[0]==42); b.close(); precondition($0[0]==42) }
b.close()
let meter = dspRelayMeter(dspCreateMeter())
precondition(dspDisposed()==0)
meter.close()
meter.close()
precondition(dspDisposed()==1 && fh1_live()==0)
"#;
    let p = setup("c", api, &format!("{GAIN}\n{lib}"), swift, HOT);
    assert_eq!(paired(&p, "__objc_const"), "25 4016\n");
}

#[test]
fn typed_error_and_reflection_across_modules() {
    let owner = r#"
var drops = 0
final class Owner {
    let x:UInt32
    init(_ n:UInt32) { x=n }
    deinit { drops += 1 }
}
@inline(never) func consume(_ p:UnsafeMutableRawPointer) {
    let box = Unmanaged<Owner>.fromOpaque(p).takeRetainedValue()
    withExtendedLifetime(box) { mirrorCheck(UInt(bitPattern:p), box.x) }
}
consume(Unmanaged.passRetained(Owner(seed)).toOpaque())
precondition(drops == 1)
"#;
    let p = setup("c", FAULT, &format!("{GAIN}\n{SAFE}"), &format!("{THROW}\n{owner}"), HOT);
    let manifest = fs::read_to_string(p.0.join("forge.toml")).unwrap().replace("deps=['dsp']", "deps=['dsp','mirror']");
    p.put("forge.toml", &format!("{manifest}\n[modules.mirror]\nlang='swift'\nsources=['reflect.swift']\nexports=['fn check(p:usize, seed:u32)->unit']\n"));
    p.put(
        "reflect.swift",
        r#"
func check(_ p:UInt, _ seed:UInt32) {
    let box = Unmanaged<AnyObject>.fromOpaque(UnsafeMutableRawPointer(bitPattern:p)!).takeUnretainedValue()
    let fields = Array(Mirror(reflecting: box).children)
    precondition(fields.count == 1 && fields[0].label == "x")
    precondition((fields[0].value as? UInt32) == seed)
}
"#,
    );
    assert_eq!(paired(&p, "__objc_const"), "25 4016\n");
}

#[test]
fn foundation_json() {
    let hot = r##"
import Foundation
struct Row: Decodable { let id:UInt32; let label:String; let values:[UInt32] }
let doc = Data(("[" + (0..<32).map { "{\"id\":\($0),\"label\":\"row-\($0)\",\"values\":[21,34,55]}" }.joined(separator:",") + "]").utf8)
@inline(never) func hot(_ x:UInt32) -> UInt32 {
    let rows = try! JSONDecoder().decode([Row].self,from:doc)
    let costs = rows.map { $0.id &+ UInt32($0.label.utf8.count) &+ $0.values[2] }
    var s:UInt32 = 0
    for j in 0..<32 {
        for v in costs { s &+= dspGain(v ^ (x &+ UInt32(j))) }
    }
    return s
}
"##;
    let p = setup("c", "", GAIN, "", hot);
    paired(&p, "__swift5_fieldmd");
}

#[test]
fn local_state_stays_native_and_required_preserves_product() {
    let lib = "uint32_t gain(uint32_t x){static volatile uint32_t m=7;return x*m+17u;}";
    let p = setup("c", FAULT, &format!("{lib}\n{SAFE}"), THROW, HOT);
    assert_eq!(text(&p.ok(&["run", "--release"]).stdout), "25 4016\n");
    let fallback = plan(&p);
    assert!(fallback["lto"].as_str().unwrap().starts_with("native:"));
    assert!(fallback["edges"].as_array().unwrap().iter().all(|e| e["status"] == "native" && e["reason"].is_string()));
    check_calls(&p, true);
    let binary = p.dir().join("release/player/bin/player");
    let original = fs::read(&binary).unwrap();
    p.fail(PROVE, "no Swift leaf import");
    let manifest = fs::read_to_string(p.0.join("forge.toml")).unwrap();
    p.put("forge.toml", &format!("{manifest}\n[profile.release]\nlto='required'\n"));
    p.fail(&["build", "--release"], "no Swift leaf import");
    assert_eq!(fs::read(binary).unwrap(), original);
}
