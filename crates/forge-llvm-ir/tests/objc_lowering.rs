//! Lowering of what Apple's Clang writes for Objective-C: ARC, exceptions, and
//! the metadata the runtime finds by section.

use forge::{CompileOptions, OptLevel};
use forge_ir::{InstData, Linkage, Module, Personality};
use forge_llvm_ir::{LowerError, LowerOptions, Lowered, ReasonKind, lower_module, parse_module};

const LAYOUT: &str = "target datalayout = \"e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-n32:64-S128-Fn32\"\n";
const INTEL: &str = "target datalayout = \"e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128\"\n\
                     target triple = \"x86_64-apple-macosx15.0.0\"\n";
const LINUX: &str = "target datalayout = \"e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128-Fn32\"\n\
                     target triple = \"aarch64-unknown-linux-gnu\"\n";

/// The module flags of Apple's Clang 21.
const FLAGS: &str = "!llvm.module.flags = !{!900, !901, !902, !903, !904}\n\
                     !900 = !{i32 1, !\"Objective-C Version\", i32 2}\n\
                     !901 = !{i32 1, !\"Objective-C Image Info Version\", i32 0}\n\
                     !902 = !{i32 1, !\"Objective-C Image Info Section\", !\"__DATA,__objc_imageinfo,regular,no_dead_strip\"}\n\
                     !903 = !{i32 1, !\"Objective-C Garbage Collection\", i8 0}\n\
                     !904 = !{i32 1, !\"Objective-C Class Properties\", i32 64}\n";

const DECLS: &str = "declare ptr @objc_msgSend(ptr, ptr, ...)\ndeclare void @use(ptr)\ndeclare i32 @__objc_personality_v0(...)\n\
    declare ptr @llvm.objc.retainAutoreleasedReturnValue(ptr)\ndeclare ptr @llvm.objc.unsafeClaimAutoreleasedReturnValue(ptr)\n\
    declare ptr @llvm.objc.claimAutoreleasedReturnValue(ptr)\ndeclare ptr @llvm.objc.autoreleaseReturnValue(ptr)\n\
    declare void @llvm.objc.release(ptr)\ndeclare void @llvm.objc.clang.arc.noop.use(...)\ndeclare void @llvm.objc.clang.arc.use(...)\n\
    declare ptr @other(ptr)\n";

fn arm64(os: &str) -> String {
    format!("{LAYOUT}target triple = \"arm64-apple-{os}\"\n")
}

fn try_lower(header: &str, body: &str, flags: &str) -> Result<Lowered, LowerError> {
    let src = format!("{header}{DECLS}{body}{flags}");
    let m = parse_module(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    lower_module(&m, &LowerOptions::default())
}

#[track_caller]
fn lower(header: &str, body: &str) -> Module {
    let l = try_lower(header, body, FLAGS).unwrap_or_else(|e| panic!("{e}\n{body}"));
    forge_ir::verify::verify_module(&l.module).unwrap_or_else(|e| panic!("{e}\n{}", forge_ir::print::module_to_string(&l.module)));
    l.module
}

#[track_caller]
fn refused(header: &str, body: &str, flags: &str, kind: ReasonKind, what: &str) {
    match try_lower(header, body, flags) {
        Ok(l) => panic!("accepted:\n{body}\n{}", forge_ir::print::module_to_string(&l.module)),
        Err(LowerError::Unsupported(r)) => {
            assert_eq!(r.kind, kind, "{r}\n{body}");
            assert!(r.to_string().contains(what), "{r}");
        }
        Err(e) => panic!("{e}\n{body}"),
    }
}

/// The functions `f` calls, in the order of its blocks: `*` for a pointer.
fn calls(m: &Module) -> Vec<String> {
    let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
    let name = |i| match *f.inst(i) {
        InstData::Call { callee, .. } => Some(m.decls.func(callee).name.clone()),
        InstData::CallIndirect { .. } => Some("*".to_string()),
        _ => None,
    };
    f.layout_insts().filter_map(|(_, i)| name(i)).collect()
}

fn attached(function: &str) -> String {
    format!(
        "define void @f(ptr %o, ptr %s) {{\n  %r = call ptr @objc_msgSend(ptr %o, ptr %s) [ \"clang.arc.attachedcall\"(ptr @{function}) ]\n\
         \x20 call void (...) @llvm.objc.clang.arc.noop.use(ptr %r)\n  call void @use(ptr %r)\n  call void @llvm.objc.release(ptr %r)\n  ret void\n}}\n"
    )
}

/// The object goes through the runtime right after the call that returns it.
#[test]
fn the_attached_call_comes_right_after_its_call() {
    let retain = "llvm.objc.retainAutoreleasedReturnValue";
    let cases = [
        (arm64("macosx15.0.0"), retain, "objc_claimAutoreleasedReturnValue"),
        (arm64("macosx13.0.0"), retain, "objc_claimAutoreleasedReturnValue"),
        // Before macOS 13 the runtime has no such function.
        (arm64("macosx12.0.0"), retain, "objc_retainAutoreleasedReturnValue"),
        (INTEL.to_string(), retain, "objc_retainAutoreleasedReturnValue"),
        (arm64("macosx15.0.0"), "llvm.objc.unsafeClaimAutoreleasedReturnValue", "objc_unsafeClaimAutoreleasedReturnValue"),
        (arm64("macosx15.0.0"), "llvm.objc.claimAutoreleasedReturnValue", "objc_claimAutoreleasedReturnValue"),
    ];
    for (header, function, called) in cases {
        let m = lower(&header, &attached(function));
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        assert_eq!(calls(&m)[1..], [called, "use", "objc_release"], "{function} in {header}");
        let of_calls: Vec<_> = f.layout_insts().map(|(_, i)| i).filter(|&i| matches!(f.inst(i), InstData::Call { .. } | InstData::CallIndirect { .. })).collect();
        assert_eq!(f.inst_args(of_calls[1])[0], f.first_result(of_calls[0]), "{function}");
        // What is used is what the runtime returned.
        assert_eq!(f.inst_args(of_calls[2])[0], f.first_result(of_calls[1]), "{function}");
    }
}

#[test]
fn other_attached_calls_are_refused() {
    let bundle = ReasonKind::OperandBundle;
    refused(&arm64("macosx15.0.0"), &attached("other"), FLAGS, bundle, "attached call of @other");
    refused(LINUX, &attached("llvm.objc.retainAutoreleasedReturnValue"), "", bundle, "attached call of");
    let number = attached("llvm.objc.retainAutoreleasedReturnValue").replace("%r = call ptr", "%n = call i64").replace("ptr %r", "ptr %o");
    refused(&arm64("macosx15.0.0"), &number, FLAGS, bundle, "attached call of");
    let deopt = attached("llvm.objc.retainAutoreleasedReturnValue").replace("[ \"clang", "[ \"deopt\"(i32 1), \"clang");
    refused(&arm64("macosx15.0.0"), &deopt, FLAGS, bundle, "deopt");
}

/// The runtime takes the object of an `invoke` on its normal edge only, and
/// the handler reads the types of the runtime.
#[test]
fn an_invoke_has_its_attached_call_on_the_normal_edge() {
    let body = "@OBJC_EHTYPE_id = external global i8\n\
        define i32 @f(ptr %o, ptr %s) personality ptr @__objc_personality_v0 {\n\
        \x20 %r = invoke ptr @objc_msgSend(ptr %o, ptr %s) [ \"clang.arc.attachedcall\"(ptr @llvm.objc.retainAutoreleasedReturnValue) ]\n\
        \x20         to label %ok unwind label %pad\n\
        ok:\n  call void @llvm.objc.release(ptr %r)\n  ret i32 0\n\
        pad:\n  %l = landingpad { ptr, i32 } catch ptr @OBJC_EHTYPE_id\n  %e = extractvalue { ptr, i32 } %l, 0\n\
        \x20 call void @use(ptr %e)\n  ret i32 1\n}\n";
    let m = lower(&arm64("macosx15.0.0"), body);
    let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
    assert_eq!(f.personality(), Personality::ObjC);
    let block_of = |name: &str| {
        let calls = |i| matches!(*f.inst(i), InstData::Call { callee, .. } if m.decls.func(callee).name == name);
        f.layout_insts().find(|&(_, i)| calls(i)).unwrap().0
    };
    let claim = block_of("objc_claimAutoreleasedReturnValue");
    assert_eq!(f.successors(claim)[..], [block_of("objc_release")]);
    let pads: Vec<_> = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::LandingPad)).map(|(b, _)| b).collect();
    assert!(pads.len() == 1 && pads[0] != claim && block_of("use") != claim);

    // The table names the routine and the type, and the call is next to the
    // other one in the machine code.
    let options = CompileOptions { triple: "arm64-apple-macosx15.0.0".into(), opt_level: OptLevel::O2, ..Default::default() };
    let object = forge::compile_module(m, &options).unwrap();
    let symbols: Vec<&[u8]> = [&b"___objc_personality_v0\0"[..], b"_OBJC_EHTYPE_id\0", b"_objc_claimAutoreleasedReturnValue\0"].into();
    for symbol in symbols {
        assert!(object.windows(symbol.len()).any(|w| w == symbol), "{}", String::from_utf8_lossy(symbol));
    }
}

/// Clang marks `NSLog` as never tail called: variadic calls are not.
#[test]
fn a_variadic_call_is_never_a_tail_call() {
    let body = "declare void @NSLog(ptr, ...)\ndefine void @f(ptr %s) {\n  notail call void (ptr, ...) @NSLog(ptr %s, i32 1)\n  ret void\n}\n";
    assert_eq!(calls(&lower(&arm64("macosx15.0.0"), body)), ["NSLog"]);
    let fixed = body.replace("(ptr, ...) @NSLog", "@NSLog").replace("(ptr, ...)", "(ptr, i32)");
    refused(&arm64("macosx15.0.0"), &fixed, FLAGS, ReasonKind::MustTail, "notail");
}

/// The sections and their attributes are Clang's, and what it keeps stays.
#[test]
fn metadata_is_kept_where_the_runtime_looks_for_it() {
    let body = "%class = type { ptr, ptr, ptr, ptr, ptr }\n@_objc_empty_cache = external global ptr\n\
        @\"OBJC_CLASS_$_A\" = global %class { ptr null, ptr null, ptr @_objc_empty_cache, ptr null, ptr null }, section \"__DATA, __objc_data\", align 8\n\
        @\"OBJC_LABEL_CLASS_$\" = private global [1 x ptr] [ptr @\"OBJC_CLASS_$_A\"], section \"__DATA,__objc_classlist,regular,no_dead_strip\", align 8\n\
        @OBJC_METH_VAR_NAME_ = private unnamed_addr constant [7 x i8] c\"length\\00\", section \"__TEXT,__objc_methname,cstring_literals\", align 1\n\
        @OBJC_SELECTOR_REFERENCES_ = internal externally_initialized global ptr @OBJC_METH_VAR_NAME_, section \"__DATA,__objc_selrefs,literal_pointers,no_dead_strip\", align 8\n\
        @llvm.compiler.used = appending global [3 x ptr] [ptr @OBJC_METH_VAR_NAME_, ptr @OBJC_SELECTOR_REFERENCES_, ptr @\"OBJC_LABEL_CLASS_$\"], section \"llvm.metadata\"\n\
        define ptr @f() {\n  %s = load ptr, ptr @OBJC_SELECTOR_REFERENCES_, align 8, !invariant.load !0\n  ret ptr %s\n}\n!0 = !{}\n";
    let mut m = lower(&arm64("macosx15.0.0"), body);
    let data = |m: &Module, name: &str| m.decls.datas.iter().find(|d| d.name.contains(name)).unwrap_or_else(|| panic!("{name}")).clone();
    let expected = [
        ("OBJC_CLASS_$_A", "__DATA, __objc_data", Linkage::Export, false),
        ("OBJC_LABEL_CLASS_$", "__DATA,__objc_classlist,regular,no_dead_strip", Linkage::Local, true),
        ("OBJC_METH_VAR_NAME_", "__TEXT,__objc_methname,cstring_literals", Linkage::Local, true),
        ("OBJC_SELECTOR_REFERENCES_", "__DATA,__objc_selrefs,literal_pointers,no_dead_strip", Linkage::Local, true),
        ("objc_imageinfo", "__DATA,__objc_imageinfo,regular,no_dead_strip", Linkage::Local, true),
    ];
    let check = |m: &Module| {
        for (name, section, linkage, used) in expected {
            let d = data(m, name);
            assert_eq!((d.section.as_deref(), d.linkage, d.used || d.compiler_used), (Some(section), linkage, used), "{name}");
        }
        assert_eq!(data(m, "objc_imageinfo").bytes[..], [0, 0, 0, 0, 64, 0, 0, 0]);
    };
    check(&m);
    // (The selector is loaded when the code runs: the runtime changes it.)
    forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O3);
    check(&m);
    let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
    assert!(f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Load { .. })));
}

/// Each file has a copy of the protocols it names and of the types it catches:
/// several files can be one program.
#[test]
fn protocols_and_caught_types_are_copies_of_one_another() {
    let body = "@\"_OBJC_PROTOCOL_$_P\" = weak hidden global [12 x ptr] zeroinitializer, align 8\n\
        @\"_OBJC_LABEL_PROTOCOL_$_P\" = weak hidden global ptr @\"_OBJC_PROTOCOL_$_P\", section \"__DATA,__objc_protolist,coalesced,no_dead_strip\", align 8\n\
        @\"_OBJC_PROTOCOL_REFERENCE_$_P\" = weak hidden global ptr @\"_OBJC_PROTOCOL_$_P\", section \"__DATA,__objc_protorefs,coalesced,no_dead_strip\", align 8\n\
        @\"OBJC_EHTYPE_$_E\" = weak global [3 x ptr] zeroinitializer, align 8\n\
        @\"OBJC_EHTYPE_$_Own\" = global [3 x ptr] zeroinitializer, align 8\n\
        @mine = weak hidden global ptr null, align 8\n\
        @llvm.used = appending global [3 x ptr] [ptr @\"_OBJC_PROTOCOL_$_P\", ptr @\"_OBJC_LABEL_PROTOCOL_$_P\", ptr @\"_OBJC_PROTOCOL_REFERENCE_$_P\"], section \"llvm.metadata\"\n\
        define ptr @f() {\n  %p = load ptr, ptr @\"_OBJC_PROTOCOL_REFERENCE_$_P\", align 8\n  ret ptr %p\n}\n";
    let mut m = lower(&arm64("macosx15.0.0"), body);
    let linkage = |m: &Module, name: &str| m.decls.datas.iter().find(|d| d.name == name).unwrap_or_else(|| panic!("{name}")).linkage;
    for name in ["_OBJC_PROTOCOL_$_P", "_OBJC_LABEL_PROTOCOL_$_P", "_OBJC_PROTOCOL_REFERENCE_$_P"] {
        assert_eq!(linkage(&m, name), Linkage::WeakOdrHidden, "{name}");
    }
    assert_eq!(linkage(&m, "OBJC_EHTYPE_$_E"), Linkage::WeakOdr);
    assert_eq!((linkage(&m, "OBJC_EHTYPE_$_Own"), linkage(&m, "mine")), (Linkage::Export, Linkage::WeakHidden));
    // The runtime writes the reference: the protocol it registered can be
    // another image's.
    forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O3);
    let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
    assert!(f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Load { .. })));
}

/// What a later Clang could say in a module flag and Forge would lose.
#[test]
fn unknown_objective_c_flags_are_refused() {
    let nothing = "define void @f() {\n  ret void\n}\n";
    let header = arm64("macosx15.0.0");
    lower(&header, nothing);
    refused(&header, nothing, &FLAGS.replace("Objective-C Class Properties", "Objective-C New Feature"), ReasonKind::Other, "`Objective-C New Feature`");
    refused(&header, nothing, &FLAGS.replace("\"Objective-C Version\", i32 2", "\"Objective-C Version\", i32 3"), ReasonKind::Other, "ABI other than version 2");
}

const FORWARD: &str = r#"
declare ptr @llvm.objc.retain(ptr)
declare ptr @llvm.objc.loadWeak(ptr)
declare ptr @llvm.objc.storeWeak(ptr, ptr)
declare i64 @"objc_msgSend$order:"(ptr, ptr, ...)
define i64 @forward(ptr %ctx, ptr %a, ptr %b) {
  %x = call ptr @llvm.objc.retain(ptr %a)
  %y = call ptr @llvm.objc.retain(ptr %b)
  %r = call i64 @"objc_msgSend$order:"(ptr %x, ptr undef, ptr %y), !clang.arc.no_objc_arc_exceptions !0
  call void @llvm.objc.release(ptr %y), !clang.imprecise_release !0
  call void @llvm.objc.release(ptr %x), !clang.imprecise_release !0
  ret i64 %r
}
!0 = !{}
"#;

#[track_caller]
fn arc(body: &str, flags: &str, optimized_clang: bool, expect: bool) {
    let opts = LowerOptions { optimized_clang, ..Default::default() };
    let src = format!("{}{DECLS}{body}{flags}", arm64("macosx15.0.0"));
    let mut l = forge_llvm_ir::lower_text(&src, &opts).unwrap_or_else(|e| panic!("{e}\n{body}"));
    let id = l.module.decls.func_by_name("forward").unwrap();
    let f = l.module.bodies[id.index()].as_mut().unwrap();
    let changed = l.objc_forwarders.iter().any(|&(candidate, scalars)| {
        candidate == id && forge_opt::objc::elide_forwarded_parameters(f, &l.module.decls, scalars)
    });
    assert_eq!(changed, expect, "{body}");
    let text = forge_ir::print::function_to_string(f, Some(&l.module.decls));
    assert_eq!(text.matches("call @objc_retain(").count(), if expect { 0 } else { 2 }, "{text}");
    assert_eq!(text.matches("call @objc_release(").count(), if expect { 0 } else { 2 }, "{text}");
    forge_ir::verify::verify_module(&l.module).unwrap();
}

#[test]
fn arc_facts_survive_eager_and_streamed_readers() {
    for padding in [0, 1 << 20] {
        let body = format!("{FORWARD};{}\n", " ".repeat(padding));
        arc(&body, FLAGS, true, true);
        arc(&body.replacen(", !clang.imprecise_release !0", "", 1), FLAGS, true, false);
    }
    arc(FORWARD, FLAGS, false, false);
    arc(FORWARD, "", true, false);
}

#[test]
fn arc_rejects_escaping_weak_throwing_and_other_observable_uses() {
    for insert in [
        "store ptr %x, ptr %ctx",
        "%w = call ptr @llvm.objc.loadWeak(ptr %ctx)",
        "%w = call ptr @llvm.objc.storeWeak(ptr %ctx, ptr %x)",
        "call void @use(ptr %x)",
        "call void (...) @llvm.objc.clang.arc.use(ptr %x)",
    ] {
        arc(&FORWARD.replace("  %r =", &format!("  {insert}\n  %r =")), FLAGS, true, false);
    }
    for body in [
        FORWARD.replace(", !clang.arc.no_objc_arc_exceptions !0", ""),
        FORWARD.replace("ptr undef", "ptr null"),
        FORWARD.replace("ptr %x, ptr undef, ptr %y", "ptr %x, ptr undef, ptr %x"),
        FORWARD.replace("ptr %b) {", "ptr %b) personality ptr @__objc_personality_v0 {"),
        FORWARD.replace("@llvm.objc.retain(", "@objc_retain("),
    ] {
        arc(&body, FLAGS, true, false);
    }
}

fn optimized_arc(header: &str, body: &str, enabled: bool) -> Module {
    let opts = LowerOptions { optimized_clang: enabled, ..Default::default() };
    let src = format!("{header}{DECLS}{body}{FLAGS}");
    let m = forge_llvm_ir::lower_text(&src, &opts).unwrap_or_else(|e| panic!("{e}\n{body}")).module;
    forge_ir::verify::verify_module(&m).unwrap();
    m
}

#[test]
fn arc_self_assignment_requires_a_promoted_slot_and_the_same_object() {
    let body = r#"
declare ptr @llvm.objc.retain(ptr)
define void @f(ptr %a, ptr %b) {
  %slot = alloca ptr, align 8
  store ptr %a, ptr %slot
  %new = call ptr @llvm.objc.retain(ptr %a)
  %old = load ptr, ptr %slot
  store ptr %new, ptr %slot
  call void @llvm.objc.release(ptr %old), !clang.imprecise_release !0
  %next = load ptr, ptr %slot
  call void @use(ptr %next)
  ret void
}
!0 = !{}
"#;
    let header = arm64("macosx15.0.0");
    let m = optimized_arc(&header, body, true);
    assert_eq!(calls(&m), ["use"]);
    let conservative = ["objc_retain", "objc_release", "use"];
    assert_eq!(calls(&optimized_arc(&header, body, false)), conservative);
    for changed in [
        body.replace("retain(ptr %a)", "retain(ptr %b)"),
        body.replace("call void @use(ptr %next)", "call void @use(ptr %new)"),
        body.replace(", !clang.imprecise_release !0", ""),
        body.replace("load ptr, ptr %slot", "load volatile ptr, ptr %slot"),
        body.replace("ptr %b) {", "ptr %b) personality ptr @__objc_personality_v0 {"),
    ] {
        assert_eq!(calls(&optimized_arc(&header, &changed, true)), conservative, "{changed}");
    }
    let weak = "declare ptr @llvm.objc.loadWeak(ptr)\n".to_owned()
        + &body.replace("  %next =", "  %w = call ptr @llvm.objc.loadWeak(ptr %b)\n  %next =");
    assert_eq!(calls(&optimized_arc(&header, &weak, true)), ["objc_retain", "objc_release", "objc_loadWeak", "use"]);
    for (before, after) in [
        ("  %old =", "  call void @use(ptr %a)\n  %old ="),
        ("  %new =", "  call void @use(ptr %slot)\n  %new ="),
    ] {
        let c = calls(&optimized_arc(&header, &body.replace(before, after), true));
        assert!(c.iter().any(|name| name == "objc_retain"));
        assert!(c.iter().any(|name| name == "objc_release"));
    }
}

#[test]
fn arc_tagged_guard_keeps_the_handshake_and_the_heap_release() {
    let precise = attached("llvm.objc.retainAutoreleasedReturnValue");
    let imprecise = precise.replace("release(ptr %r)", "release(ptr %r), !clang.imprecise_release !0") + "!0 = !{}\n";
    for (header, body, enable, guard) in [
        (arm64("macosx15.0.0"), &imprecise, true, true),
        (arm64("macosx12.0.0"), &imprecise, true, false),
        (arm64("macosx15.0.0"), &precise, true, false),
        (arm64("macosx15.0.0"), &imprecise, false, false),
        (INTEL.to_string(), &imprecise, true, false),
    ] {
        let m = optimized_arc(&header, body, enable);
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        assert_eq!(f.layout.len(), if guard { 3 } else { 1 });
        let c = calls(&m);
        assert_eq!(c.len(), 4);
        assert_eq!(c[2..], ["use", "objc_release"]);
        if guard {
            assert_eq!(c[1], "objc_claimAutoreleasedReturnValue");
            let block = f.block_insts(f.layout[0]);
            let send = block.iter().position(|&i| matches!(f.inst(i), InstData::CallIndirect { .. } | InstData::Call { .. })).unwrap();
            assert_eq!(f.inst_args(block[send + 1]).as_slice(), &[f.first_result(block[send])]);
        }
    }
}

#[test]
fn arc_field_replacement_checks_nil_without_removing_the_release() {
    let body = r#"
define void @f(ptr %o, ptr %value) {
  %field = getelementptr inbounds i8, ptr %o, i64 8
  %old = load ptr, ptr %field
  store ptr %value, ptr %field
  call void @llvm.objc.release(ptr %old)
  ret void
}
"#;
    let header = arm64("macosx15.0.0");
    for (source, guarded) in [
        (body.to_owned(), true),
        (body.replace("load ptr", "load volatile ptr"), false),
        (body.replace("store ptr", "store volatile ptr"), false),
        (body.replace("release(ptr %old)", "release(ptr %value)"), false),
        (body.replace("ptr %value) {", "ptr %value) personality ptr @__objc_personality_v0 {"), false),
    ] {
        let m = optimized_arc(&header, &source, true);
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        assert_eq!(f.layout.len(), if guarded { 3 } else { 1 }, "{source}");
        assert_eq!(calls(&m), ["objc_release"]);
        if guarded {
            let text = forge_ir::print::function_to_string(f, Some(&m.decls));
            assert!(text.contains("icmp eq"), "{text}");
        }
    }
}

#[test]
fn arc_forwards_scalars_and_nil_but_never_an_extra_ownership_token() {
    let extra = FORWARD
        .replace("order:", "test:error:count:other:context:")
        .replace("ptr %b) {", "ptr %b, i64 %count) {")
        .replace("ptr %x, ptr undef, ptr %y)", "ptr %ctx, ptr undef, ptr %x, ptr null, i64 %count, ptr %y, ptr null)");
    for ty in ["zeroext i1", "signext i8", "i16", "i32", "i64", "float", "double"] {
        let ret = ty.split_whitespace().last().unwrap();
        let body = extra.replace("i64 @", &format!("{ty} @")).replace("ret i64 %r", &format!("ret {ret} %r"));
        arc(&body, FLAGS, true, true);
    }
    for body in [
        extra.replace("i64 %count, ptr %y", "ptr %a, ptr %y"),
        extra.replace("i64 %count, ptr %y", "ptr %x, ptr %y"),
        extra.replace("ptr %ctx, ptr undef", "ptr %a, ptr undef"),
        extra.replace("  %r =", "  call void @use(ptr %x)\n  %r ="),
        extra.replace("  ret i64", "  call void @use(ptr %x)\n  ret i64"),
        extra.replace("ptr %y, ptr null)", "ptr %b, ptr null)"),
        extra.replace("i64 @", "ptr @").replace("ret i64 %r", "ret ptr %r"),
        extra.replace(", !clang.arc.no_objc_arc_exceptions !0", ""),
    ] {
        arc(&body, FLAGS, true, false);
    }
}

#[test]
fn arc_return_ownership_requires_the_same_object_and_an_unobservable_transfer() {
    let body = r#"
declare ptr @llvm.objc.retain(ptr)
define ptr @f(ptr %a, ptr %b) {
  %slot = alloca ptr, align 8
  %result = alloca ptr, align 8
  store ptr %a, ptr %slot
  %x = load ptr, ptr %slot
  %token = call ptr @llvm.objc.retain(ptr %x)
  store ptr %token, ptr %result
  %old = load ptr, ptr %slot
  call void @llvm.objc.release(ptr %old), !clang.imprecise_release !0
  %r = load ptr, ptr %result
  %v = tail call ptr @llvm.objc.autoreleaseReturnValue(ptr %r)
  ret ptr %v
}
!0 = !{}
"#;
    let header = arm64("macosx15.0.0");
    assert_eq!(calls(&optimized_arc(&header, body, true)), ["objc_autoreleaseReturnValue"]);
    for changed in [
        body.replace("release(ptr %old)", "release(ptr %b)"),
        body.replace("  %old =", "  call void @use(ptr %a)\n  %old ="),
        body.replace("  %old =", "  call void (...) @llvm.objc.clang.arc.use(ptr %token)\n  %old ="),
        body.replace("store ptr %token", "store volatile ptr %token"),
        body.replace("  %old =", "  call void @use(ptr %result)\n  %old ="),
        body.replace("load ptr, ptr %slot", "load volatile ptr, ptr %slot"),
        body.replace(", !clang.imprecise_release !0", ""),
        body.replace("ptr %b) {", "ptr %b) personality ptr @__objc_personality_v0 {"),
        body.replace("@llvm.objc.retain(", "@objc_retain("),
    ] {
        let list = calls(&optimized_arc(&header, &changed, true));
        assert!(list.iter().any(|n| n == "objc_retain") && list.iter().any(|n| n == "objc_release"), "{list:?}\n{changed}");
    }
}

#[test]
fn arc_drops_only_proven_nil_releases() {
    let body = r#"
define void @f(ptr %a) {
  %slot = alloca ptr, align 8
  store ptr null, ptr %slot
  %old = load ptr, ptr %slot
  store ptr %a, ptr %slot
  call void @llvm.objc.release(ptr %old), !clang.imprecise_release !0
  call void @llvm.objc.release(ptr null)
  call void @llvm.objc.release(ptr %a)
  ret void
}
!0 = !{}
"#;
    let header = arm64("macosx15.0.0");
    assert_eq!(calls(&optimized_arc(&header, body, true)), ["objc_release"]);
    assert_eq!(calls(&optimized_arc(&header, &body.replace("store ptr null", "store ptr %a"), true)), ["objc_release"; 2]);
    assert_eq!(calls(&optimized_arc(&header, body, false)), ["objc_release"; 3]);
}

#[test]
fn arc_nil_edge_requires_one_entrance_and_the_tested_value() {
    let header = arm64("macosx15.0.0");
    let body = r#"
define void @f(ptr %a, ptr %b) {
  %nil = icmp eq ptr %a, null
  br i1 %nil, label %empty, label %full
empty:
  call void @llvm.objc.release(ptr %a), !clang.imprecise_release !0
  ret void
full:
  call void @use(ptr %b)
  ret void
}
!0 = !{}
"#;
    assert_eq!(calls(&optimized_arc(&header, body, true)), ["use"]);
    for changed in [
        body.replace("release(ptr %a)", "release(ptr %b)"),
        body.replace("icmp eq", "icmp ne"),
        body.replace("call void @use(ptr %b)\n  ret void", "br label %empty"),
        body.replace("label %empty, label %full", "label %empty, label %empty"),
    ] {
        assert!(calls(&optimized_arc(&header, &changed, true)).iter().any(|name| name == "objc_release"), "{changed}");
    }
}

#[test]
fn arc_preserves_retain_autorelease_on_the_heap() {
    let body = r#"
declare ptr @llvm.objc.retainAutorelease(ptr returned)
define ptr @f(ptr %a) {
  %b = call ptr @llvm.objc.retainAutorelease(ptr %a)
  ret ptr %b
}
"#;
    for (header, enable, guard) in [
        (arm64("macosx15.0.0"), true, true),
        (arm64("macosx12.0.0"), true, false),
        (arm64("macosx15.0.0"), false, false),
        (INTEL.to_string(), true, false),
    ] {
        let m = optimized_arc(&header, body, enable);
        assert_eq!(calls(&m), ["objc_retainAutorelease"]);
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        assert_eq!(f.layout.len(), if guard { 3 } else { 1 });
        if guard {
            let entry = f.layout[0];
            let InstData::Brif { cond, then_dest, else_dest } = *f.inst(f.terminator(entry).unwrap()) else { panic!() };
            let Some(InstData::Icmp { cc: forge_ir::IntCC::Slt, args: [value, zero] }) = f.value_inst_data(cond) else { panic!() };
            assert_eq!(*value, f.block_params(entry)[0]);
            assert_eq!(f.iconst_value(*zero), Some(0));
            assert!(matches!(f.inst(f.block_insts(else_dest.block)[0]), InstData::Call { .. }));
            assert!(matches!(f.inst(f.block_insts(then_dest.block)[0]), InstData::Return { .. }));
        }
    }
}
