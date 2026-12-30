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
