use super::*;
const API: &str = r#"
record Sample { a:u8, b:u64, c:u16 }
enum Fault { empty=1, invalid=2 }
fn run(x:Sample, s:StrView, xs:Slice<i16>)->Result<Option<Sample>,Fault>
fn gain(n:u32)->i32
"#;
fn resolve(s: &str) -> Result<Interface, String> {
    Interface::resolve("demo", 1, "dsp", Target::new("x86_64-unknown-linux-gnu", 64), parse(s)?)
}
fn api() -> Interface {
    resolve(API).unwrap()
}

#[test]
fn one_grammar_and_stable_order() {
    let lines = API.lines().map(String::from).collect::<Vec<_>>();
    assert_eq!(parse(API), inline(&lines));
    let reversed = lines.into_iter().rev().collect::<Vec<_>>().join("\n");
    let other = resolve(&format!("// comment\n{reversed}")).unwrap();
    assert_eq!(api().json(), other.json());
    let renamed = resolve(&API.replace("gain(n:", "gain(value:")).unwrap();
    assert_eq!(api().abi_hash, renamed.abi_hash);
    assert_ne!(api().api_hash, renamed.api_hash);
}
#[test]
fn canonical_json_rejects_bad_hash_or_version() {
    let i = api();
    assert_eq!(Interface::from_json(&i.json()).unwrap(), i);
    for bad in [
        i.json().replace("fh1", "fh2"),
        i.json().replace(&i.abi_hash, "bad"),
        i.json().replacen("\"schema\": 1", "\"schema\": 1,\"schema\": 1", 1),
    ] {
        assert!(Interface::from_json(&bad).is_err())
    }
}
#[test]
fn invalid_contracts() {
    for s in [
        "fn f()->Option<u32> fn try_f()->u32",
        "fn f()->u32 fn f()->u8",
        "record R {x:u32,x:i32}",
        "enum E {a=0,b=0}",
        "enum E {a=1,a=3}",
        "record R{x:T} record T{x:R}",
        "record R{x:Slice<u8>}",
        "fn f(x:unit)->unit",
        "fn f()->Option<unit>",
        "fn f()->BytesView",
        "fn f(x:Slice<Slice<u32>>)->unit",
        "fn f()->Result<u32,u8>",
        "enum E {bad=0} fn f()->Result<unit,E>",
        "enum E {bad=2147483648} fn f()->Result<u32,E>",
        "fn f()->Option<Option<u32>>",
        "fn f()->Missing",
        "fn f()->Own<R>",
        "resource R fn f()->Borrow<R>",
        "resource R fn f()->OwnedVec<R>",
        "resource R fn f()->OwnedVec<Own<R>>",
        "fn f()->OwnedVec<OwnedBytes>",
        "fn f()->OwnedVec<unit>",
        "record Empty {} fn f()->OwnedVec<Empty>",
        "record Bad { data: OwnedString }",
        "fn f(in:u32)->unit",
        "fn f(u16:u32)->unit",
        "fn f(anyopaque:u32)->unit",
        "fn f(x:u32,x:i32)->u8",
    ] {
        assert!(resolve(s).is_err(), "{s}")
    }
    assert!(resolve("async fn run()->unit").unwrap_err().contains("unsupported"));
}
#[test]
fn layout_and_width() {
    let i = api();
    assert_eq!(
        i.layouts["Sample"],
        Layout {
            size: 24,
            align: 8,
            offsets: vec![0, 8, 16]
        }
    );
    let c = parse("record Row { x:u8, size:usize }").unwrap();
    let i = Interface::resolve("demo", 1, "m", Target::new("arm", 32), c).unwrap();
    assert_eq!(
        i.layouts["Row"],
        Layout {
            size: 8,
            align: 4,
            offsets: vec![0, 4]
        }
    );
}
#[test]
fn physical_signatures() {
    let i = api();
    let l = &i.lowered["run"];
    assert_eq!(l.returns, "u32");
    assert!(l.presence() && l.out && !l.unwind);
    assert_eq!(
        l.params.iter().map(|p| (&*p.ty, p.mode)).collect::<Vec<_>>(),
        [
            ("Sample", Mode::Read),
            ("u8", Mode::Read),
            ("usize", Mode::Value),
            ("i16", Mode::Read),
            ("usize", Mode::Value),
            ("u8", Mode::Write),
            ("Sample", Mode::Write)
        ]
    );
    assert_eq!(
        i.lowered["gain"].symbol,
        format!("fh1_p4demo_v1_m3dsp_f4gain_h{}", i.abi_hash)
    );
    assert_eq!(i.sentinel, format!("fh1_p4demo_v1_m3dsp_contract_h{}", i.abi_hash));
    let i = resolve("fn f(a:bool,b:i8,c:u16)->i16 fn g()->unit").unwrap();
    let f = &i.lowered["f"];
    assert_eq!(
        f.params.iter().map(|p| &*p.ty).collect::<Vec<_>>(),
        ["u32", "i32", "u32"]
    );
    assert_eq!(f.returns, "i32");
    assert_eq!(i.lowered["g"].returns, "unit");
}
#[test]
fn every_contract_dimension_changes_the_guard() {
    let i = api();
    for (from, to) in [
        ("gain", "loss"),
        ("n:u32", "n:i32"),
        ("->i32", "->u32"),
        ("a:u8", "x:u8"),
        ("b:u64", "b:i64"),
        ("b:u64, c:u16", "c:u16, b:u64"),
        ("Sample", "Frame"),
        ("Fault", "ErrorCode"),
        ("empty=1", "missing=1"),
        ("empty=1", "empty=3"),
        ("StrView", "BytesView"),
        ("Slice<i16>", "Slice<u16>"),
        ("Option<Sample>", "Sample"),
        ("Result<Option<Sample>,Fault>", "Option<Sample>"),
        ("x:Sample, s:StrView", "s:StrView, x:Sample"),
    ] {
        let other = resolve(&API.replace(from, to)).unwrap();
        assert_ne!(i.sentinel, other.sentinel, "{from} -> {to}")
    }
    let changes: &[fn(&mut Interface)] = &[
        |i| i.id = "demo/2/dsp".into(),
        |i| i.id = "demo/1/other".into(),
        |i| i.id = "app/1/dsp".into(),
        |i| i.schema += 1,
        |i| i.abi = "fh2".into(),
        |i| i.target.triple = "aarch64-apple-darwin".into(),
        |i| i.target.cpu = "native".into(),
        |i| i.target.minimum_os = "14.0".into(),
        |i| i.target.pointer_bits = 32,
        |i| i.target.endian = "big".into(),
        |i| i.target.convention = "different".into(),
        |i| i.layouts.get_mut("Sample").unwrap().size += 8,
        |i| i.layouts.get_mut("Sample").unwrap().align = 4,
        |i| i.layouts.get_mut("Sample").unwrap().offsets[1] += 1,
        |i| i.lowered.get_mut("run").unwrap().params[0].mode = Mode::Value,
        |i| i.lowered.get_mut("run").unwrap().params[1].ty = "i8".into(),
        |i| i.lowered.get_mut("run").unwrap().unwind = true,
        |i| i.lowered.get_mut("run").unwrap().error = None,
        |i| i.lowered.get_mut("run").unwrap().value = "u32".into(),
        |i| i.lowered.get_mut("run").unwrap().out = false,
        |i| i.lowered.get_mut("run").unwrap().optional = false,
        |i| i.lowered.get_mut("run").unwrap().returns = "i32".into(),
    ];
    for change in changes {
        let mut other = i.clone();
        change(&mut other);
        assert_ne!(i.abi_hash, other.fingerprint())
    }
}
#[test]
fn generators_and_diff_are_deterministic() {
    let i = api();
    for lang in [
        Language::C,
        Language::Rust,
        Language::Zig,
        Language::Cpp,
        Language::Swift,
        Language::Go,
        Language::Blood,
        Language::ObjC,
        Language::ObjCpp,
    ] {
        for side in [Side::Import, Side::Export] {
            let s = i.generate(lang, side);
            assert_eq!(s, api().generate(lang, side));
            assert!(s.contains(&i.lowered["run"].symbol))
        }
    }
    let more = resolve(&format!("{API}fn extra()->unit")).unwrap();
    assert_eq!(i.diff(&more), ["compatible: added function extra"]);
    assert_eq!(more.diff(&i), ["breaking: removed function extra"]);
    assert_eq!(
        i.diff(&resolve(&API.replace("u32", "i32")).unwrap()),
        ["breaking: changed function gain"]
    );
}
#[test]
fn imported_layout_affects_consumer_contract() {
    fn import(dep: &Interface) -> Interface {
        let mut c = parse("fn echo(x:dsp.Sample)->dsp.Sample").unwrap();
        c.imports(&BTreeMap::from([("dsp".into(), dep)])).unwrap();
        Interface::resolve("demo", 1, "util", dep.target.clone(), c).unwrap()
    }
    assert_ne!(
        import(&api()).sentinel,
        import(&resolve(&API.replace("u64", "i64")).unwrap()).sentinel
    )
}

#[test]
fn c_layout_assertions_survive_prior_declarations() {
    let c = api().c_types();
    let record = c.split_once("#ifndef FH1_DEFINED_dsp_Sample").unwrap().1;
    let (definition, checks) = record.split_once("#endif").unwrap();
    assert!(!definition.contains("_Static_assert"));
    assert!(checks.contains("_Static_assert(offsetof(dsp_Sample, c)"));
    assert!(checks.contains("_Static_assert(sizeof(dsp_Sample)"));
}

#[test]
fn reserved_identifiers_are_rejected_by_the_parser() {
    for name in "auto bool char double float crate final box macro align and orelse anytype callconv noalias
         new class this template namespace operator constexpr co_await requires nullptr static_cast xor_eq
         c_int c_ulonglong u1 i7 u128 f80 f128"
        .split_whitespace()
    {
        let source = format!("record Layout {{ size: usize, {name}: usize }}");
        assert!(parse(&source).is_err(), "{source}");
    }
}

#[test]
fn ownership_facade_names_cannot_shadow_generated_helpers() {
    for suffix in ["create", "context", "close", "borrow", "end"] {
        let source = format!("resource meter fn meter_{suffix}()->unit");
        assert!(resolve(&source).unwrap_err().contains("C identifier"), "{source}");
    }
    for name in ["Buffer", "DropFn", "Resource", "MeterBorrow", "meter_borrow"] {
        let source = format!("resource Meter record {name} {{ x:u32 }}");
        assert!(resolve(&source).is_err(), "{source}");
    }
    resolve("resource Meter record Reading { x:u32 } fn meter_read(m:Borrow<Meter>)->Reading").unwrap();
}

#[test]
fn shared_headers_scope_reexported_resource_helpers_to_the_publisher() {
    let dep = resolve("resource Meter").unwrap();
    for module in ["left", "right"] {
        let mut c = parse("fn make()->Own<dsp.Meter>").unwrap();
        c.imports(&BTreeMap::from([("dsp".into(), &dep)])).unwrap();
        let i = Interface::resolve("demo", 1, module, dep.target.clone(), c).unwrap();
        let header = i.shared_header();
        assert!(header.contains(&format!(
            "{module}_dsp_Meter_close(dsp_Meter *h) {{{module}_fh1.close(h);}}"
        )));
        assert!(!header.contains("void fh1_close("));
    }
}

#[test]
fn generated_variant_names_are_reserved_only_for_cases() {
    for name in ["tag", "payload", "v", "init"] {
        let source = format!("variant Item {{ {name}(u32)=1 }}");
        assert!(
            parse(&source)
                .unwrap_err()
                .contains(&format!("reserved variant case Item.{name}"))
        );
        resolve(&format!("record Item {{ {name}:u32 }}")).unwrap();
    }
}

#[test]
fn imported_types_keep_their_c_owner() {
    let target = api().target;
    let dep = Interface::resolve("demo", 1, "a_b", target.clone(), parse("record c {v:u64}").unwrap()).unwrap();
    let mut contract = parse("fn echo(x:a_b.c)->a_b.c").unwrap();
    contract.imports(&BTreeMap::from([("a_b".into(), &dep)])).unwrap();
    let client = Interface::resolve("demo", 1, "a", target.clone(), contract.clone()).unwrap();
    validate_c_symbols([&dep, &client]).unwrap();

    contract.types.extend(parse("record b_c {v:u8}").unwrap().types);
    let error = Interface::resolve("demo", 1, "a", target, contract).unwrap_err();
    assert!(
        error.contains("C identifier a_b_c") && error.contains("a_b.c") && error.contains("a.b_c"),
        "{error}"
    );
}

#[test]
fn variant_layout_fingerprints_and_validation() {
    let source = "record Stereo { left:f32, right:f32 }
        variant Level { silence=0, peak(f32)=1, pair(Stereo)=2 }
        variant Empty { a=23,b=0 }
        variant Aligned { small(u8)=1, big(u64)=2, nested(Level)=3 }
        fn convert(x:Level)->Aligned";
    let i = resolve(source).unwrap();
    assert_eq!(
        i.layouts["Level"],
        Layout {
            size: 12,
            align: 4,
            offsets: vec![0, 4]
        }
    );
    assert_eq!(
        i.layouts["Empty"],
        Layout {
            size: 4,
            align: 4,
            offsets: vec![0]
        }
    );
    assert_eq!(
        i.layouts["Aligned"],
        Layout {
            size: 24,
            align: 8,
            offsets: vec![0, 8]
        }
    );
    assert_eq!(i.lowered["convert"].params[0].mode, Mode::Read);
    assert_eq!(i.lowered["convert"].params[1].mode, Mode::Write);
    assert_eq!(i, resolve(&source.replace("a=23,b=0", "b=0,a=23")).unwrap());
    assert_eq!(i, Interface::from_json(&i.json()).unwrap());
    for (from, to) in [
        ("peak(f32)", "peak(u32)"),
        ("silence=0", "silence=7"),
        ("big(", "large("),
    ] {
        let changed = resolve(&source.replace(from, to)).unwrap();
        assert_ne!(i.abi_hash, changed.abi_hash);
        assert_ne!(i.api_hash, changed.api_hash);
    }
    for bad in [
        "variant V {}",
        "variant V {a=0,a(u32)=1}",
        "variant V {a=0,b=0}",
        "variant V {x(V)=3}",
        "variant V {value(unit)=0}",
        "variant V {value(Slice<u8>)=0}",
        "variant V {value(u64)=4294967296}",
    ] {
        assert!(resolve(bad).is_err(), "{bad}");
    }
}

#[test]
fn ownership_is_in_the_physical_contract() {
    let source = "resource Meter record Row {x:u64} enum Fault{bad=9}
        fn make()->Result<Option<Own<Meter>>,Fault>
        fn push(m:Borrow<Meter>, v:OwnedVec<Row>, s:OwnedString, b:OwnedBytes)->Result<unit,Fault>
        fn relay(m:Own<Meter>)->Own<Meter>
        fn scalar(x:u32)->u32";
    let i = resolve(source).unwrap();
    assert_eq!(
        i.layouts["fa_buffer_v1"],
        Layout {
            size: 56,
            align: 8,
            offsets: vec![0, 4, 8, 16, 24, 32, 40, 48]
        }
    );
    let push = &i.lowered["push"];
    assert_eq!(push.params[0].mode, Mode::Value);
    assert_eq!(push.params[0].ty, "u64");
    assert!(
        push.params[1..]
            .iter()
            .all(|p| p.mode == Mode::Take && p.ty == "fa_buffer_v1")
    );
    assert!(!push.out);
    assert!(i.lowered["make"].presence());
    assert_eq!(i.lowered["relay"].params[0].mode, Mode::Take);
    assert_eq!(i.lowered["relay"].params[1].mode, Mode::Write);
    assert_eq!(Interface::from_json(&i.json()).unwrap(), i);
    for other in ["OwnedBytes", "OwnedVec<u8>"] {
        assert_ne!(
            i.abi_hash,
            resolve(&source.replace("OwnedString", other)).unwrap().abi_hash
        );
    }
    assert!(!i.support().contains(&i.lowered["scalar"].symbol));
    for lang in [
        Language::C,
        Language::Rust,
        Language::Zig,
        Language::Swift,
        Language::Go,
        Language::Cpp,
        Language::ObjC,
        Language::ObjCpp,
    ] {
        assert!(i.generate(lang, Side::Export).contains(&i.lowered["scalar"].symbol));
        assert!(i.generate(lang, Side::Import).contains(&push.symbol));
    }
}

#[test]
fn go_abi_is_private_and_each_export_has_a_panic_fence() {
    let i = api();
    let exports = i.go_exports("example.org/dsp");
    assert_eq!(exports.matches("//export ").count(), i.lowered.len());
    assert_eq!(exports.matches("defer fh1Fence(&done)").count(), i.lowered.len());
    assert!(!exports.contains("static inline"));
    let relay = i.go_relay(true);
    assert!(
        relay.contains("#include \"group.h\"")
            && relay.contains("_Generic(&go_")
            && relay.contains("const dsp_Sample *")
    );
    let client = i.generate(Language::Go, Side::Import);
    assert!(client.contains("func Run(a0 Sample, a1 string, a2 []int16) (Sample, bool, error)"));
    assert!(client.contains("runtime.KeepAlive(a2)") && !client.contains("a2[0]"));
    assert!(
        !client
            .lines()
            .filter(|l| l.starts_with("func "))
            .any(|l| l.contains("C."))
    );
    assert!(go_main(false, &[]).contains("func main() {}"));
    assert!(!go_main(true, &[]).contains("func main()"));
}

#[test]
fn blood_import_export_relay_and_launcher_cover_phase1() {
    let source = r#"
        record Stereo { left: f32, right: f32 }
        record Sample { a: u8, b: u64, flag: bool, c: u16, err: Fault }
        enum Fault { empty = 1, invalid = 2, raw = 7 }
        enum OnlyFrom { from_u32 = 3 }
        variant Empty { a = 23, b = 0 }
        variant Level { silence = 0, peak(f32) = 1, pair(Stereo) = 2 }
        variant Boxed { none = 0, bit(bool) = 1, full(Sample) = 5, nested(Level) = 9 }
        fn run(x: Sample, s: StrView, bs: BytesView, xs: Slice<i16>) -> Result<Option<Sample>, Fault>
        fn scalars(a: bool, b: i8, c: i16, d: u8, e: u16, f: i32, g: u32, h: i64, k: u64, m: f32, n: f64, p: usize, q: isize) -> i16
        fn flip(b: bool) -> bool
        fn ret_enum(e: Fault) -> Fault
        fn ret_variant(v: Boxed, u: Empty) -> Boxed
        fn maybe_u8(x: u8) -> Option<u8>
        fn check_only(x: u32) -> Result<unit, Fault>
        fn noop() -> unit
    "#;
    let i = resolve(source).unwrap();
    i.blood_validate().unwrap();
    assert!(i.blood_has_service());

    // 1. Import package (hub.dsp)
    let import = i.blood_import(None).unwrap();
    assert!(import.starts_with("namespace hub.dsp\n"));
    assert!(import.contains("pub shareable extern service Service {"));
    assert!(import.contains("@repr(transparent) @derive(Copy, Eq)\npub struct Fault {"));
    assert!(import.contains("pub fn Fault.raw() -> Fault { Fault { raw: 7u32 } }"));
    assert!(import.contains("pub fn Fault.from_u32(v: u32) -> Option<Fault>"));
    assert!(import.contains("pub fn OnlyFrom.from_u32() -> OnlyFrom { OnlyFrom { raw: 3u32 } }"));
    assert!(!import.contains("pub fn OnlyFrom.from_u32(v: u32)"));
    assert!(import.contains("pub fn Empty.a() -> Empty { Empty { tag: 23u32 } }"));
    assert!(import.contains("pub fn Empty.is_a(x: Empty) -> bool { x.tag == 23 }"));
    assert!(import.contains("pub fn Boxed.as_full(x: Boxed) -> Option<Sample>"));
    assert!(import.contains("fh1_dec_bool(b,"));
    assert!(import.contains("impl std.Eq for Boxed"));
    assert!(import.contains("pub fn fh1_assert_layouts()"));
    assert!(import.contains("assert std.mem.size_of<Sample>() =="));
    assert!(import.contains("assert std.mem.align_of<Boxed>() =="));
    assert!(import.contains("pub fn run(a0: Sample, a1: str, a2: [u8], a3: [i16]) -> Result<Option<Sample>, Fault> needs { Service }"));
    assert!(import.contains("pub fn noop() needs { Service }"));
    assert!(import.contains("assert raw >= -32768 && raw <= 32767"));

    let import_syms = i.blood_import_ffi_symbols().unwrap();
    for l in i.lowered.values() {
        assert!(import_syms.contains(&l.symbol));
    }
    assert!(import_syms.contains(&format!("{}_check_Sample", i.sentinel)));
    assert!(import_syms.contains(&format!("{}_check_Boxed", i.sentinel)));
    assert!(import_syms.contains(&format!("{}_check_u8", i.sentinel)));

    // 2. Exports types package (hub.exports)
    let exports = i.blood_exports_types(None).unwrap();
    assert!(exports.starts_with("namespace hub.exports\n"));
    assert!(exports.contains("pub struct Sample {"));
    assert!(!exports.contains("extern service"));

    // 3. Bridge package (hub_bridge)
    let dep = Interface::resolve(
        "demo",
        1,
        "util",
        i.target.clone(),
        parse("fn add(a: u32, b: u32) -> u32").unwrap(),
    )
    .unwrap();
    let types_only = Interface::resolve(
        "demo",
        1,
        "defs",
        i.target.clone(),
        parse("record Tag { id: u32 }").unwrap(),
    )
    .unwrap();
    assert!(!types_only.blood_has_service());
    assert!(types_only.blood_import_ffi_symbols().unwrap().is_empty());

    let entry = BloodEntry {
        module: "dsp",
        namespace: "dsp.core",
        function: "fh1_entry_main",
        returns_u8: true,
    };
    let bridge = blood_bridge(
        "dsp.core",
        Some(&i),
        &[&dep, &types_only],
        None,
        Some(&entry),
    )
    .unwrap();
    assert!(bridge.starts_with("namespace hub_bridge\n"));
    assert!(bridge.contains(&format!("@export(\"fh1_blood_{}\")", i.lowered["run"].symbol)));
    assert!(bridge.contains("present: std.ffi.MutPtr<u8>"));
    assert!(bridge.contains("out: std.ffi.MutPtr<hub.exports.Sample>"));
    assert!(bridge.contains("out: std.ffi.MutPtr<u8>"));
    assert!(!bridge.contains("mut out:"));
    assert!(!bridge.contains("mut present:"));
    assert!(bridge.contains("provide { hub.util.Service, std.Unsafe }"));
    assert!(!bridge.contains("hub.defs.Service"));
    assert!(bridge.contains("@export(\"fh1_blood_start_dsp\")"));
    assert!(bridge.contains("provide { std.sys.Host, hub.util.Service }"));
    assert!(bridge.contains("dsp.core.fh1_entry_main()"));

    let bridge_syms = blood_bridge_ffi_symbols(Some(&i), Some("dsp")).unwrap();
    assert_eq!(bridge_syms.len(), i.lowered.len() + 1);
    assert!(bridge_syms.contains(&"fh1_blood_start_dsp".to_owned()));

    // 4. C trap-checking relay
    let relay = i.blood_relay("dsp_rt", Some("fh1_guard_dsp"), &[&dep]).unwrap();
    assert!(relay.contains("extern int32_t dsp_rt_last_trap_code(void);"));
    assert!(relay.contains("if (dsp_rt_last_trap_code() != 0) abort();"));
    assert!(relay.contains(&format!("fh1_blood_{}", i.lowered["run"].symbol)));
    assert!(relay.contains("const void *const fh1_guard_dsp[]"));
    assert!(relay.contains(&dep.sentinel));
    assert!(relay.contains("if (!present) abort();"));
    assert!(relay.contains("if (!out) abort();"));

    // 5. C entry launcher
    let launcher = blood_entry_launcher("dsp", "dsp_rt", Some("fh1_guard_dsp_entry"), &[&dep]).unwrap();
    assert!(launcher.contains("extern uint8_t fh1_blood_start_dsp(void);"));
    assert!(launcher.contains("extern int32_t dsp_rt_last_trap_code(void);"));
    assert!(launcher.contains("if (dsp_rt_last_trap_code() != 0) abort();"));
    assert!(launcher.contains("const void *const fh1_guard_dsp_entry[]"));
    assert!(launcher.contains(&dep.sentinel));
    assert!(launcher.contains("int main(int argc, char **argv)"));
}

#[test]
fn blood_bindings_deduplicate_cross_module_types_and_escape_keywords() {
    let target = api().target;
    let util = Interface::resolve(
        "demo",
        1,
        "util",
        target.clone(),
        parse("record Item { region: u32, view: u64, is: bool } enum Err { fail = 1 }").unwrap(),
    )
    .unwrap();
    let mut mid_c = parse("enum MidErr { bad = 1 } record Wrap { item: util.Item, err: util.Err, service: u32 } fn pass(x: util.Item) -> Result<Wrap, MidErr>").unwrap();
    mid_c.imports(&BTreeMap::from([("util".into(), &util)])).unwrap();
    let mid = Interface::resolve("demo", 1, "mid", target.clone(), mid_c).unwrap();

    let mut own_c = parse("enum AppErr { oops = 2 } fn forward(w: mid.Wrap) -> Result<util.Item, AppErr>").unwrap();
    own_c
        .imports(&BTreeMap::from([("util".into(), &util), ("mid".into(), &mid)]))
        .unwrap();
    let own = Interface::resolve("demo", 1, "app", target, own_c).unwrap();

    let bindings = Bindings::new(&[&util, &mid], Some(&own));
    assert_eq!(bindings.blood_type_deps(&util), BTreeSet::new());
    assert_eq!(bindings.blood_type_deps(&mid), BTreeSet::from(["util".to_owned()]));
    assert_eq!(
        bindings.blood_type_deps(&own),
        BTreeSet::from(["mid".to_owned(), "util".to_owned()])
    );

    let util_src = util.blood_import(Some(&bindings)).unwrap();
    assert!(util_src.contains("pub r#region: u32"));
    assert!(util_src.contains("pub r#view: u64"));
    assert!(util_src.contains("pub r#is: bool"));
    assert!(util_src.contains("pub fn Err.r#fail() -> Err"));

    let mid_src = mid.blood_import(Some(&bindings)).unwrap();
    assert!(!mid_src.contains("pub struct util_Item"));
    assert!(mid_src.contains("pub item: hub.util.Item"));
    assert!(mid_src.contains("pub err: hub.util.Err"));
    assert!(mid_src.contains("pub r#service: u32"));
    assert!(mid_src.contains("-> Result<Wrap, MidErr>"));

    let exports_src = own.blood_exports_types(Some(&bindings)).unwrap();
    assert!(!exports_src.contains("pub struct util_Item"));
    assert!(!exports_src.contains("pub struct mid_Wrap"));

    let bridge_src = blood_bridge("app", Some(&own), &[&util, &mid], Some(&bindings), None).unwrap();
    assert!(bridge_src.contains("a0: hub.mid.Wrap"));
    assert!(bridge_src.contains("out: std.ffi.MutPtr<hub.util.Item>"));
}

#[test]
fn blood_escapes_expression_heads_and_rejects_reserved_types_and_constructors() {
    for word in [
        "fork",
        "race",
        "race_ok",
        "all",
        "scope",
        "quote",
        "with_timeout",
        "copy",
    ] {
        let contract = resolve(&format!(
            "record Item {{ {word}: u32 }} fn {word}(x: Item) -> u32"
        ))
        .unwrap();
        let import = contract.blood_import(None).unwrap();
        assert!(import.contains(&format!("pub r#{word}: u32")), "{import}");
        assert!(import.contains(&format!("pub fn r#{word}(")), "{import}");
        let bridge = blood_bridge("app", Some(&contract), &[], None, None).unwrap();
        assert!(bridge.contains(&format!("app.r#{word}(")), "{bridge}");
    }
    for name in ["Service", "String", "Substring"] {
        let contract = resolve(&format!(
            "record {name} {{ x: u32 }} fn f(x: {name}) -> u32"
        ))
        .unwrap();
        let error = contract.blood_validate().unwrap_err();
        assert!(error.contains(name), "{error}");
        assert!(contract.blood_import(None).is_err());
    }
    for definition in [
        "enum Kind { copy = 1 }",
        "variant Kind { copy(u32) = 1 }",
        "enum Kind { clone = 1 }",
    ] {
        let error = resolve(definition).unwrap().blood_validate().unwrap_err();
        assert!(error.contains("reserved Blood constructor"), "{error}");
    }
}

#[test]
fn blood_rejects_ownership_types_and_invalid_inputs() {
    let owned = resolve(
        "resource Meter record Row { x: u64 } enum Fault { bad = 1 }
         fn make() -> Result<Own<Meter>, Fault>
         fn take_bytes(b: OwnedBytes) -> OwnedString
         fn take_vec(v: OwnedVec<Row>) -> unit",
    )
    .unwrap();
    let err = owned.blood_validate().unwrap_err();
    assert!(err.contains("ownership or resource"), "{err}");
    assert!(owned.blood_import(None).is_err());
    assert!(owned.blood_exports_types(None).is_err());
    assert!(owned.blood_import_ffi_symbols().is_err());
    assert!(owned.blood_relay("dsp_rt", None, &[]).is_err());
    assert!(blood_bridge("dsp", Some(&owned), &[], None, None).is_err());
    assert!(blood_bridge_ffi_symbols(Some(&owned), None).is_err());

    let plain = api();
    assert!(plain.blood_relay("1bad", None, &[]).is_err());
    assert!(plain.blood_relay("", None, &[]).is_err());
    assert!(blood_entry_launcher("dsp", "bad-prefix", None, &[]).is_err());
    assert!(blood_entry_launcher("BadMod", "dsp_rt", None, &[]).is_err());
    let bad_entry = BloodEntry {
        module: "dsp",
        namespace: "dsp",
        function: "main",
        returns_u8: false,
    };
    let err = blood_bridge("dsp", None, &[], None, Some(&bad_entry)).unwrap_err();
    assert!(err.contains("forbids calling 'main'"), "{err}");
}

#[test]
fn blood_pointer_width_32_maps_usize_isize_to_32bit() {
    let c = parse("record Row { x: u8, n: usize, d: isize } fn f(a: usize, b: isize) -> usize").unwrap();
    let i = Interface::resolve("demo", 1, "m", Target::new("armv7-unknown-linux-gnueabihf", 32), c).unwrap();
    let src = i.blood_import(None).unwrap();
    assert!(src.contains("pub n: u32"));
    assert!(src.contains("pub d: i32"));
    assert!(src.contains("pub fn f(a0: u32, a1: i32) -> u32"));
}

#[test]
fn blood_variant_byte_decodes_all_non_numeric_payloads() {
    let source = r#"
        record Pair { left: u32, right: u32 }
        enum Code { ok = 1, bad = 2 }
        variant Inner { empty = 0, val(f64) = 2 }
        variant Shape {
            none = 0,
            point(Pair) = 3,
            code(Code) = 4,
            nested(Inner) = 5,
            flag(bool) = 6,
            count(u64) = 7,
            ratio(f32) = 8,
        }
        fn echo(x: Shape) -> Shape
    "#;
    let i = resolve(source).unwrap();
    let src = i.blood_exports_types(None).unwrap();
    // Non-numeric payloads (Record without bool, Enum, nested Variant, bool) must decode via u.bytes.
    assert!(src.contains("bytes: [u8;"));
    assert!(src.contains("pub fn Shape.as_point(x: Shape) -> Option<Pair> {\n    if x.tag == 3 {\n        let u = fh1_cast_Shape { raw: x.payload }\n        let b = u.bytes\n        .Some(Pair { left: fh1_le_u32(b, 0), right: fh1_le_u32(b, 4) })"));
    assert!(src.contains("pub fn Shape.as_code(x: Shape) -> Option<Code> {\n    if x.tag == 4 {\n        let u = fh1_cast_Shape { raw: x.payload }\n        let b = u.bytes\n        .Some(Code { raw: fh1_le_u32(b, 0) })"));
    assert!(src.contains("pub fn Shape.as_nested(x: Shape) -> Option<Inner> {\n    if x.tag == 5 {\n        let u = fh1_cast_Shape { raw: x.payload }\n        let b = u.bytes\n        .Some(Inner { tag: fh1_le_u32(b, 0), payload: [fh1_le_u64(b, 8)] })"));
    assert!(src.contains("pub fn Shape.as_flag(x: Shape) -> Option<bool> {\n    if x.tag == 6 {\n        let u = fh1_cast_Shape { raw: x.payload }\n        let b = u.bytes\n        .Some(fh1_dec_bool(b, 0))"));
    assert!(!src.contains(".Some(u.point)"));
    assert!(!src.contains(".Some(u.code)"));
    assert!(!src.contains(".Some(u.nested)"));
    assert!(!src.contains(".Some(u.flag)"));
    // Fixed-width numeric scalar payloads still read directly from the union.
    assert!(src.contains(".Some(u.count)"));
    assert!(src.contains(".Some(u.ratio)"));
}

#[test]
fn node_api_and_typescript_share_the_same_contract() {
    let i = resolve(&format!(
        "{API}
        variant Item {{ empty=0, sample(Sample)=5 }}
        fn echo_item(x:Item)->Item
        fn flags(x:Slice<bool>, bytes:BytesView, n:isize)->usize
        fn total(xs:Slice<Item>)->u64
        fn done()->Result<unit,Fault>"
    ))
    .unwrap();
    let files = js_bindings(&[&i], "app.node").unwrap();
    let js = &files["dsp.mjs"];
    assert!(
        js.contains("from 'node:module'") && js.contains("_module.createRequire(import.meta.url)('../app.node').dsp")
    );
    assert!(js.contains("throw new FaultError(value[0])"));
    let types = &files["dsp.d.ts"];
    assert_eq!(types, &files["dsp.d.mts"]);
    for line in [
        "run(x: Sample, s: string, xs: Int16Array): Sample | null",
        "flags(x: Uint8Array, bytes: Uint8Array, n: bigint): bigint",
        "type Item = { tag: 0 } | { tag: 5; payload: Sample }",
        "readonly code: Fault",
        "done(): void",
    ] {
        assert!(types.contains(line), "{types}");
    }
    let addon = node_addon(&[&i]).unwrap();
    assert!(addon.contains("node_api_module_get_api_version_v1(void) { return 8; }"));
    assert!(addon.contains("napi_register_module_v1") && addon.contains("napi_get_typedarray_info"));
    assert!(addon.contains(&i.lowered["run"].symbol));
    assert!(!addon.contains("#include <node") && !addon.contains("v8::"));
    // An array kind unknown to the runtime must never match an expected one.
    assert!(addon.contains("napi_typedarray_type kind = napi_uint8_clamped_array;"));
    // The record slice closes its scope for each element at a single exit.
    assert_eq!(addon.matches("napi_open_handle_scope(env,").count(), 1);
    assert_eq!(addon.matches("napi_close_handle_scope(env,").count(), 1);
    assert!(js_bindings(&[&i], "../bad.node").is_err());
}

#[test]
fn php_ffi_uses_physical_signatures_and_typed_facades() {
    let i = resolve(&format!(
        "{API}
        variant Item {{ empty=0, sample(Sample)=5 }}
        fn echo_item(x:Item)->Item
        fn wide(x:u64)->u64"
    ))
    .unwrap();
    let files = php_bindings(&[&i], "libapp.so").unwrap();
    let init = &files["autoload.php"];
    assert!(init.contains("enum Fault: int") && init.contains("public readonly int|string $b"));
    assert!(init.contains("public static function sample(\\Forge\\dsp\\Sample $value): self"));
    let php = &files["dsp.php"];
    assert!(php.contains("FFI::cdef") && php.contains("__DIR__ . '/../libapp.so'"));
    assert!(php.contains("function wide(int|string $x): int|string"));
    assert!(php.contains("function run(\\Forge\\dsp\\Sample $x, string $s, array $xs): \\Forge\\dsp\\Sample|null"));
    assert!(php.contains("throw new FaultError") && php.contains("uint8_t *fh1_present, dsp_Sample *fh1_out"));
    assert!(php.contains(&i.lowered["run"].symbol) && php.contains("union {"));
    assert!(!php.contains("#include") && !php.contains("#define") && !php.contains("_Static_assert"));
    assert!(php_bindings(&[&i], "lib'app.so").is_err());
}

#[test]
fn script_clients_reject_ownership_before_emission() {
    for spec in [
        "fn f(b:OwnedBytes)->unit",
        "fn f()->OwnedString",
        "fn f()->Option<OwnedVec<u64>>",
        "resource File fn f()->Own<File>",
        "resource File fn f(x:Borrow<File>)->unit",
    ] {
        let i = resolve(spec).unwrap();
        assert!(node_addon(&[&i]).unwrap_err().contains("Phase 1"));
        assert!(js_bindings(&[&i], "app.node").is_err());
        assert!(php_bindings(&[&i], "libapp.dylib").is_err());
    }
}

#[test]
fn script_names_respect_runtime_namespaces_and_keywords() {
    let i = resolve("record Uint8Array { n:u32 } fn bytes(import:BytesView)->Uint8Array").unwrap();
    let files = js_bindings(&[&i], "web.node").unwrap();
    assert!(files["dsp.d.ts"].contains("bytes(_import: globalThis.Uint8Array): Uint8Array"));
    for spec in ["fn import()->unit", "record number { x:u32 }", "fn globalThis()->bool"] {
        let i = resolve(spec).unwrap();
        assert!(validate_js_bindings(&[&i]).unwrap_err().contains("reserved"));
    }
    for spec in [
        "fn echo()->unit",
        "fn assert()->unit",
        "fn Assert()->unit",
        "fn copy(GLOBALS:u32)->u32",
        "enum State { Class=1 }",
        "record State { GLOBALS:u32 }",
        "record State { complex:u32 }",
        "record State { size_t:u64 }",
        "record Point { x:u32 } record State { dsp_Point:Point }",
        "variant State { complex(u32)=1 }",
        "variant State { off_t(u64)=1 }",
        "variant State { Yes=1, yes=2 }",
        "fn get()->unit fn Get()->unit",
    ] {
        let i = resolve(spec).unwrap();
        assert!(validate_php_bindings(&[&i]).is_err(), "{spec}");
    }
    // PHP restricts only the assert function. FFI only sees physical members.
    let i = resolve(
        "record Assert { assert:u32, Complex:u32 }
        enum State { assert=1, complex=2 }
        variant Item { complex=0, size_t=1, assert(u32)=2 }
        fn complex(assert:u32, complex:u32, size_t:u32)->u32",
    )
    .unwrap();
    validate_php_bindings(&[&i]).unwrap();
}

#[test]
fn script_facades_share_imported_nominal_types() {
    let dep = resolve("record Point { x:i32 } record point { x:f32 }").unwrap();
    let import = |name, ty| {
        let mut c = parse(&format!("fn origin()->dsp.{ty}")).unwrap();
        c.imports(&BTreeMap::from([("dsp".into(), &dep)])).unwrap();
        Interface::resolve("demo", 1, name, dep.target.clone(), c).unwrap()
    };
    let a = import("left", "Point");
    let b = import("right", "Point");
    let files = php_bindings(&[&a, &b], "libapp.dylib").unwrap();
    assert_eq!(files["autoload.php"].matches("final class Point").count(), 1);
    for file in ["left.php", "right.php"] {
        assert!(files[file].contains("function origin(): \\Forge\\dsp\\Point"));
    }
    let files = js_bindings(&[&a, &b], "app.node").unwrap();
    for file in ["left.d.mts", "right.d.mts"] {
        assert!(files[file].contains("function origin(): dsp_Point"));
    }
    let b = import("right", "point");
    assert!(
        validate_php_bindings(&[&a, &b])
            .unwrap_err()
            .contains("colliding PHP types")
    );
}
