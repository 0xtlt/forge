//! Lowering of what Swift 6 writes in its LLVM IR: the registers of its
//! calling convention, the metadata it finds by section, vectors wider than
//! the registers, and what must stay swiftc's.

use forge::{CompileOptions, OptLevel};
use forge_interp::{Interpreter, Val};
use forge_ir::{ArgPurpose, Linkage, Module, Symbol};
use forge_llvm_ir::{LowerError, LowerOptions, Lowered, ReasonKind, lower_module, parse_module};

const ARM64: &str = "target datalayout = \"e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-n32:64-S128-Fn32\"\n\
                     target triple = \"arm64-apple-macosx15.0.0\"\n";
const X86_64: &str = "target datalayout = \"e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128\"\n\
                      target triple = \"x86_64-apple-macosx15.0.0\"\n";

/// The module flags of Swift 6.4.
const FLAGS: &str = "!llvm.module.flags = !{!900, !901, !902, !903, !904, !905, !906, !907}\n\
                     !900 = !{i32 1, !\"Objective-C Version\", i32 2}\n\
                     !901 = !{i32 1, !\"Objective-C Image Info Version\", i32 0}\n\
                     !902 = !{i32 1, !\"Objective-C Image Info Section\", !\"__DATA,__objc_imageinfo,regular,no_dead_strip\"}\n\
                     !903 = !{i32 1, !\"Objective-C Garbage Collection\", i8 0}\n\
                     !904 = !{i32 1, !\"Swift Version\", i32 7}\n\
                     !905 = !{i32 1, !\"Swift ABI Version\", i32 7}\n\
                     !906 = !{i32 1, !\"Swift Major Version\", i8 6}\n\
                     !907 = !{i32 1, !\"Swift Minor Version\", i8 4}\n";

fn try_lower(header: &str, body: &str) -> Result<Lowered, LowerError> {
    let src = format!("{header}{body}{FLAGS}");
    let m = parse_module(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    lower_module(&m, &LowerOptions::default())
}

#[track_caller]
fn lower(header: &str, body: &str) -> Module {
    let l = try_lower(header, body).unwrap_or_else(|e| panic!("{e}\n{body}"));
    forge_ir::verify::verify_module(&l.module).unwrap_or_else(|e| panic!("{e}\n{}", forge_ir::print::module_to_string(&l.module)));
    l.module
}

#[track_caller]
fn refused(body: &str, kind: ReasonKind) {
    for header in [ARM64, X86_64] {
        match try_lower(header, body) {
            Ok(l) => panic!("accepted:\n{body}\n{}", forge_ir::print::module_to_string(&l.module)),
            Err(LowerError::Unsupported(r)) => assert_eq!(r.kind, kind, "{r}\n{body}"),
            Err(e) => panic!("{e}\n{body}"),
        }
    }
}

/// `f(args)` on both targets, before the optimizer and after.
#[track_caller]
fn run(body: &str, args: &[Val]) -> Val {
    let mut results = Vec::new();
    for header in [ARM64, X86_64] {
        let mut m = lower(header, body);
        for _ in 0..2 {
            let r = Interpreter::new(&m).call("f", args).unwrap_or_else(|e| panic!("{e:?}\n{}", forge_ir::print::module_to_string(&m)));
            results.push(r[0]);
            forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O3);
            forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{body}"));
        }
    }
    assert!(results.windows(2).all(|w| w[0] == w[1]), "{results:?}\n{body}");
    results[0]
}

/// A method that throws, and what calls it: `do { try s.take(k) } catch`.
const THROWS: &str = r#"
define internal swiftcc i64 @take(i64 %k, ptr nocapture noundef nonnull swiftself dereferenceable(8) %self, ptr noalias nocapture swifterror dereferenceable(8) %err) noinline {
entry:
  %n = load i64, ptr %self, align 8
  %over = icmp sgt i64 %k, %n
  br i1 %over, label %throws, label %returns
throws:
  %e = inttoptr i64 %k to ptr
  store ptr %e, ptr %err, align 8
  ret i64 undef
returns:
  %left = sub i64 %n, %k
  store i64 %left, ptr %self, align 8
  ret i64 %left
}
define i64 @f(i64 %k) {
entry:
  %s = alloca i64, align 8
  %err = alloca swifterror ptr, align 8
  store i64 10, ptr %s, align 8
  store ptr null, ptr %err, align 8
  %a = call swiftcc i64 @take(i64 %k, ptr swiftself %s, ptr noalias nocapture swifterror dereferenceable(8) %err)
  %e = load ptr, ptr %err, align 8
  %threw = icmp eq ptr %e, null
  br i1 %threw, label %again, label %caught
again:
  %b = call swiftcc i64 @take(i64 3, ptr swiftself %s, ptr noalias nocapture swifterror dereferenceable(8) %err)
  %e2 = load ptr, ptr %err, align 8
  %threw2 = icmp eq ptr %e2, null
  br i1 %threw2, label %done, label %caught
done:
  ret i64 %b
caught:
  %which = phi ptr [ %e, %entry ], [ %e2, %again ]
  store ptr null, ptr %err, align 8
  %code = ptrtoint ptr %which to i64
  %r = sub i64 -1000, %code
  ret i64 %r
}
"#;

/// The form the module has in an object says all of it.
#[track_caller]
fn survives_its_payload(m: &Module) {
    let again = forge_ir::sidecar::decode_wire_module(&forge_ir::sidecar::encode_wire_module(m).unwrap()).unwrap();
    assert_eq!(forge_ir::print::module_to_string(&again), forge_ir::print::module_to_string(m));
}

#[test]
fn methods_and_thrown_errors() {
    assert_eq!(run(THROWS, &[Val::i64(4)]), Val::i64(3));
    assert_eq!(run(THROWS, &[Val::i64(50)]), Val::i64(-1050));
    assert_eq!(run(THROWS, &[Val::i64(8)]), Val::i64(-1003));
    for header in [ARM64, X86_64] {
        let m = lower(header, THROWS);
        let sig = &m.decls.func(m.decls.func_by_name("take").unwrap()).sig;
        let purposes = |ps: &[forge_ir::AbiParam]| ps.iter().map(|p| p.purpose).collect::<Vec<_>>();
        assert_eq!(purposes(&sig.params), [ArgPurpose::Normal, ArgPurpose::SwiftSelf, ArgPurpose::SwiftError]);
        // The error comes back in its register, beside the result.
        assert_eq!(purposes(&sig.returns), [ArgPurpose::Normal, ArgPurpose::SwiftError]);
        survives_its_payload(&m);
    }
}

#[test]
fn results_in_up_to_four_registers() {
    let four = |ty: &str| {
        format!(
            "define swiftcc {{ {ty}, {ty}, {ty}, {ty} }} @g({ty} %a) {{\n  %r = insertvalue {{ {ty}, {ty}, {ty}, {ty} }} undef, {ty} %a, 0\n\
             \x20 %s = insertvalue {{ {ty}, {ty}, {ty}, {ty} }} %r, {ty} %a, 3\n  ret {{ {ty}, {ty}, {ty}, {ty} }} %s\n}}\n"
        )
    };
    for ty in ["i64", "double", "ptr"] {
        for header in [ARM64, X86_64] {
            let m = lower(header, &four(ty));
            assert_eq!(m.decls.funcs[0].sig.returns.len(), 4, "{ty}");
        }
    }
    // Four of each.
    let both = "{ i64, i64, i64, i64, double, double, double, double }";
    refused("declare swiftcc { i64, i64, i64, i64, i64 } @g()\ndefine swiftcc void @f() {\n  %r = call swiftcc { i64, i64, i64, i64, i64 } @g()\n  ret void\n}\n", ReasonKind::AbiAttribute);
    for header in [ARM64, X86_64] {
        let m = lower(header, &format!("declare swiftcc {both} @g()\ndefine swiftcc i64 @f() {{\n  %r = call swiftcc {both} @g()\n  %x = extractvalue {both} %r, 3\n  ret i64 %x\n}}\n"));
        assert_eq!(m.decls.func(m.decls.func_by_name("g").unwrap()).sig.returns.len(), 8);
    }
}

#[test]
fn conventions_that_stay_swiftc_s() {
    use ReasonKind::*;
    let call = |cc: &str, params: &str, args: &str| format!("declare {cc} void @g({params})\ndefine void @f(ptr %p) {{\n  call {cc} void @g({args})\n  ret void\n}}\n");
    refused(&call("swifttailcc", "", ""), CallingConvention);
    refused(&call("swifttailcc", "ptr swiftasync", "ptr swiftasync %p"), CallingConvention);
    refused(&call("swiftcc", "ptr swiftcoro", "ptr swiftcoro %p"), AbiAttribute);
    refused(&call("swiftcorocc", "ptr swiftcoro", "ptr swiftcoro %p"), CallingConvention);
    refused(&call("swiftcc", "ptr swiftasync", "ptr swiftasync %p"), AbiAttribute);
    for cc in ["tailcc", "preserve_mostcc", "preserve_allcc", "preserve_nonecc", "ghccc"] {
        refused(&call(cc, "", ""), CallingConvention);
    }
    refused(&call("swiftcc", "ptr, ...", "ptr %p, ptr %p"), CallingConvention);
    // Swift's registers mean nothing to the C convention.
    refused(&call("", "ptr swiftself", "ptr swiftself %p"), AbiAttribute);
    refused(&call("swiftcc", "<2 x i64> swiftself", "<2 x i64> swiftself zeroinitializer"), AbiAttribute);
    for body in [
        "declare token @llvm.coro.id.retcon.once(i32, i32, ptr, ptr, ptr, ptr)\ndeclare void @p()\ndefine void @f(ptr %b) {\n  %t = call token @llvm.coro.id.retcon.once(i32 32, i32 16, ptr %b, ptr @p, ptr @p, ptr @p)\n  ret void\n}\n",
        "declare ptr @llvm.swift.async.context.addr()\ndefine ptr @f() {\n  %t = call ptr @llvm.swift.async.context.addr()\n  ret ptr %t\n}\n",
    ] {
        for header in [ARM64, X86_64] {
            assert!(try_lower(header, body).is_err(), "{body}");
        }
    }
    let fp128 = "define swiftcc fp128 @f(fp128 %a) {\n  %r = fadd fp128 %a, %a\n  ret fp128 %r\n}\n";
    assert!(try_lower(ARM64, fp128).is_err() && try_lower(X86_64, fp128).is_err());
}

/// `await` as swiftc splits it: `f` runs up to the call and hands over with a
/// jump, and the part after it is a function of its own.
const ASYNC: &str = r#"
declare swiftcc void @swift_task_switch(ptr, i64, i64)
declare ptr @llvm.swift.async.context.addr() #0
declare swiftcc ptr @swift_task_alloc(i64)
define swifttailcc void @f(ptr swiftasync %ctx, i64 %n) "frame-pointer"="all" {
entry:
  %slot = call ptr @llvm.swift.async.context.addr()
  store ptr %ctx, ptr %slot, align 8
  %at = getelementptr i8, ptr %ctx, i64 16
  store i64 %n, ptr %at, align 8
  musttail call swifttailcc void @swift_task_switch(ptr swiftasync %ctx, i64 0, i64 1)
  ret void
}
define internal swifttailcc void @fTY0_(ptr swiftasync %ctx, ptr swiftself %error) {
entry:
  %parent = load ptr, ptr %ctx, align 8
  %resume = load ptr, ptr %parent, align 8
  musttail call swifttailcc void %resume(ptr swiftasync %parent, i64 7, ptr swiftself null)
  ret void
}
@keep = global ptr @fTY0_, align 8
attributes #0 = { nounwind }
"#;

#[test]
fn asynchronous_functions() {
    let body = ASYNC.replace("declare swiftcc void @swift_task_switch(ptr, i64, i64)", "declare swifttailcc void @swift_task_switch(ptr, i64, i64)");
    for header in [ARM64, X86_64] {
        let m = lower(header, &body);
        let sig = |name: &str| &m.decls.func(m.decls.func_by_name(name).unwrap()).sig;
        let purposes = |name: &str| sig(name).params.iter().map(|p| p.purpose).collect::<Vec<_>>();
        assert!(sig("f").is_swift_tail() && sig("fTY0_").is_swift_tail());
        assert_eq!(purposes("f"), [ArgPurpose::SwiftAsync, ArgPurpose::Normal]);
        assert_eq!(purposes("fTY0_"), [ArgPurpose::SwiftAsync, ArgPurpose::SwiftSelf]);
        // Its declaration does not say what its calls do.
        assert_eq!(purposes("swift_task_switch"), [ArgPurpose::SwiftAsync, ArgPurpose::Normal, ArgPurpose::Normal]);
        let text = forge_ir::print::module_to_string(&m);
        assert!(text.contains(&format!("call @{}(", forge_ir::SWIFT_ASYNC_CONTEXT)), "{text}");
        survives_its_payload(&m);
    }
    // For arm64, down to the object.
    let m = lower(ARM64, &body);
    let opts = CompileOptions { triple: "arm64-apple-macosx15.0.0".into(), opt_level: OptLevel::O3, ..CompileOptions::default() };
    assert!(forge::compile_module(m, &opts).is_ok());
}

#[test]
fn asynchronous_code_that_is_not_swiftc_s_is_refused() {
    let sound = ASYNC.replace("declare swiftcc void @swift_task_switch", "declare swifttailcc void @swift_task_switch");
    for (from, to) in [
        // A call that comes back.
        ("musttail call swifttailcc void %resume", "call swifttailcc void %resume"),
        ("  musttail call swifttailcc void @swift_task_switch(ptr swiftasync %ctx, i64 0, i64 1)\n  ret void", "  musttail call swifttailcc void @swift_task_switch(ptr swiftasync %ctx, i64 0, i64 1)\n  store i64 1, ptr %at\n  ret void"),
        // The place of the context, for something else.
        ("store ptr %ctx, ptr %slot, align 8", "store i64 %n, ptr %slot, align 8"),
        ("store ptr %ctx, ptr %slot, align 8", "store ptr %slot, ptr %ctx, align 8"),
        ("ptr swiftself %error)", "ptr swiftcoro %error)"),
    ] {
        assert!(sound.contains(from), "{from}");
        for header in [ARM64, X86_64] {
            assert!(try_lower(header, &sound.replace(from, to)).is_err(), "{to}");
        }
    }
    // Another convention's function cannot hand its frame over.
    refused("declare swifttailcc void @g()\ndefine void @f() {\n  musttail call swifttailcc void @g()\n  ret void\n}\n", ReasonKind::MustTail);
}

/// Two open Swift classes in separate modules can both point private
/// methods at a stub with the same weak symbol. Their aliases differ.
#[test]
fn elf_only_groups_a_swift_method_stub_if_llvm_did() {
    for (header, triple) in [(ARM64, "aarch64-unknown-linux-gnu"), (X86_64, "x86_64-unknown-linux-gnu")] {
        let header = header.lines().next().unwrap().replace("e-m:o", "e-m:e");
        let header = format!("{header}\ntarget triple = \"{triple}\"\n");
        for (weak, hidden) in [("linkonce_odr hidden", true), ("weak_odr", false)] {
            for grouped in [false, true] {
                let key = if grouped { "$dead = comdat any\n" } else { "" };
                let group = if grouped { " comdat" } else { "" };
                let body = format!(
                    "{key}@method = alias void (), ptr @dead\n@second = alias void (), ptr @dead\ndefine {weak} void @dead(){group} {{\n  unreachable\n}}\n"
                );
                let m = lower(&header, &body);
                let d = &m.decls;
                let id = d.func_by_name("dead").unwrap();
                let stub = d.func(id);
                assert!(stub.linkage.is_weak());
                assert_eq!(stub.linkage.is_hidden(), hidden);
                assert_eq!(stub.group(), grouped.then_some("dead"));
                assert_eq!(d.func_aliases.len(), 2);
                for alias in &d.func_aliases {
                    assert_eq!((alias.target, alias.linkage), (id, Linkage::Export));
                }
                let src = format!("{header}{body}");
                let ordinary = lower_module(&parse_module(&src).unwrap(), &LowerOptions::default()).unwrap().module;
                assert_eq!(ordinary.decls.func(id).group(), Some("dead"));
            }
        }
    }
}

/// Two names of one function: a Swift module calls the one from the other, and
/// any other module's alias stays refused.
#[test]
fn another_name_of_a_function_is_a_function() {
    let body = "@other = weak_odr hidden alias void (), ptr @dead\ndefine hidden void @dead() {\n  call void @abort()\n  unreachable\n}\ndeclare void @abort()\n";
    let m = lower(ARM64, body);
    let other = m.decls.func_by_name("other").unwrap();
    assert!(m.bodies[other.index()].is_some() && m.decls.func(other).linkage.is_weak());
    let src = format!("{ARM64}{body}");
    assert!(lower_module(&parse_module(&src).unwrap(), &LowerOptions::default()).is_err());
}

#[test]
fn objective_c_flags_that_forge_does_not_know_are_refused() {
    let with = |flag: &str| format!("{ARM64}define void @f() {{\n  ret void\n}}\n{}!908 = !{{i32 1, !\"{flag}\", i32 1}}\n", FLAGS.replace("!907}", "!907, !908}"));
    let lowered = |flag: &str| lower_module(&parse_module(&with(flag)).unwrap(), &LowerOptions::default());
    assert!(lowered("Objective-C Is Simulated").is_ok());
    let Err(LowerError::Unsupported(why)) = lowered("Objective-C Something New") else { panic!("accepted") };
    assert!(why.to_string().contains("Objective-C Something New"), "{why}");
}

/// What Swift finds by the section it is in, with the distances to what it
/// names.
const METADATA: &str = r#"
%desc = type <{ i32, i32 }>
@"$s1k1SVMn" = constant <{ i32, i32, i32 }> <{ i32 81, i32 trunc (i64 sub (i64 ptrtoint (ptr @name to i64), i64 ptrtoint (ptr getelementptr inbounds (<{ i32, i32, i32 }>, ptr @"$s1k1SVMn", i32 0, i32 1) to i64)) to i32), i32 trunc (i64 sub (i64 ptrtoint (ptr @body to i64), i64 ptrtoint (ptr getelementptr inbounds (<{ i32, i32, i32 }>, ptr @"$s1k1SVMn", i32 0, i32 2) to i64)) to i32) }>, section "__TEXT,__const", align 4
@name = private constant [2 x i8] c"S\00"
@"$s1k1SVHn" = private constant i32 trunc (i64 sub (i64 ptrtoint (ptr @"$s1k1SVMn" to i64), i64 ptrtoint (ptr @"$s1k1SVHn" to i64)) to i32), section "__TEXT, __swift5_types, regular", align 4
@"symbolic _____ 1k1SV" = linkonce_odr hidden constant <{ i8, i32, i8 }> <{ i8 1, i32 trunc (i64 sub (i64 ptrtoint (ptr @"$s1k1SVMn" to i64), i64 ptrtoint (ptr getelementptr inbounds (<{ i8, i32, i8 }>, ptr @"symbolic _____ 1k1SV", i32 0, i32 1) to i64)) to i32), i8 0 }>, section "__TEXT,__swift5_typeref, regular", align 2
@"$s1k1SVMf" = internal constant <{ ptr, i64, ptr }> <{ ptr null, i64 512, ptr @"$s1k1SVMn" }>, align 8
@"$s1k1SVN" = hidden alias i64, getelementptr inbounds (<{ ptr, i64, ptr }>, ptr @"$s1k1SVMf", i32 0, i32 1)
@llvm.used = appending global [3 x ptr] [ptr @body, ptr @"$s1k1SVHn", ptr @"symbolic _____ 1k1SV"], section "llvm.metadata"
define hidden swiftcc ptr @body() {
  ret ptr @"$s1k1SVN"
}
!llvm.linker.options = !{!1, !2}
!1 = !{!"-lswiftCore"}
!2 = !{!"-framework", !"Foundation"}
"#;

#[test]
fn metadata_in_its_sections() {
    for header in [ARM64, X86_64] {
        let m = lower(header, METADATA);
        let d = &m.decls;
        let id = |name: &str| d.data_by_name(name).unwrap_or_else(|| panic!("{name}"));
        let relocs = |name: &str| d.data(id(name)).relocs.iter().map(|r| (r.offset, r.target, r.addend, r.rel32)).collect::<Vec<_>>();
        let descriptor = id("$s1k1SVMn");
        let body = Symbol::Func(d.func_by_name("body").unwrap());
        assert!(matches!(relocs("$s1k1SVMn")[..], [(4, Symbol::Data(_), 0, true), (8, b, 0, true)] if b == body));
        assert_eq!(relocs("\x01l_$s1k1SVHn"), [(0, Symbol::Data(descriptor), 0, true)]);
        assert_eq!(relocs("symbolic _____ 1k1SV"), [(1, Symbol::Data(descriptor), 0, true)]);
        assert_eq!(relocs("$s1k1SVMf"), [(16, Symbol::Data(descriptor), 0, false)]);
        assert_eq!(d.data(id("\x01l_$s1k1SVHn")).section.as_deref(), Some("__TEXT, __swift5_types, regular"));
        assert!(d.data(id("\x01l_$s1k1SVHn")).used && d.data(id("symbolic _____ 1k1SV")).used && !d.data(descriptor).used);
        assert!(d.func(d.func_by_name("body").unwrap()).used);
        let alias = d.data_aliases.iter().find(|a| a.name == "$s1k1SVN").unwrap();
        assert_eq!((alias.target, alias.offset, alias.linkage), (id("$s1k1SVMf"), 8, Linkage::Hidden));
        let of_section = |section: &str| d.datas.iter().filter(|d| d.section.as_deref() == Some(section)).map(|d| d.bytes.clone()).collect::<Vec<_>>();
        assert_eq!(of_section(forge_ir::LINKER_OPTION_SECTION), [b"-lswiftCore\0".to_vec(), b"-framework\0Foundation\0".to_vec()]);
        // Version 0, then ABI 7 of Swift 6.4.
        assert_eq!(of_section("__DATA,__objc_imageinfo,regular,no_dead_strip"), [vec![0, 0, 0, 0, 0, 7, 4, 6]]);

        survives_its_payload(&m);
        let triple = if header == ARM64 { "aarch64-apple-darwin" } else { "x86_64-apple-darwin" };
        let object = forge::compile_module(m, &CompileOptions { triple: triple.into(), opt_level: OptLevel::O2, ..CompileOptions::default() }).unwrap();
        let options = object.windows(11).filter(|w| w == b"-lswiftCore").count();
        assert_eq!(options, 1);
    }
}

#[test]
fn distances_that_are_none() {
    // Between two other objects, to something outside the object it is in, or
    // in another width: no relocation says it.
    for init in [
        "i32 trunc (i64 sub (i64 ptrtoint (ptr @a to i64), i64 ptrtoint (ptr @b to i64)) to i32)",
        "i32 trunc (i64 ptrtoint (ptr @a to i64) to i32)",
        "i64 mul (i64 ptrtoint (ptr @a to i64), i64 2)",
        "i16 trunc (i64 sub (i64 ptrtoint (ptr @a to i64), i64 ptrtoint (ptr @d to i64)) to i16)",
    ] {
        for header in [ARM64, X86_64] {
            let ty = init.split(' ').next().unwrap();
            let body = format!("@a = global i32 1\n@b = global i32 2\n@d = global {ty} {}\n", &init[ty.len() + 1..]);
            assert!(try_lower(header, &body).is_err(), "{body}");
        }
    }
}

/// `%at`: `lanes` integers of `bits` bits in memory, from the bits of `%k`.
fn filled(at: &str, lanes: usize, bits: usize) -> String {
    let mut text = format!("  %{at} = alloca [{lanes} x i{bits}], align 16\n");
    for i in 0..lanes {
        let (odd, mask) = (0x9E37_79B9_7F4A_7C15u64.wrapping_mul(2 * i as u64 + 1) as i64, i * 0x1234_5679);
        text += &format!("  %{at}.m{i} = mul i64 %k, {odd}\n  %{at}.x{i} = xor i64 %{at}.m{i}, {mask}\n");
        let value = if bits == 64 { format!("%{at}.x{i}") } else { format!("%{at}.t{i}") };
        if bits != 64 {
            text += &format!("  {value} = trunc i64 %{at}.x{i} to i{bits}\n");
        }
        text += &format!("  %{at}.p{i} = getelementptr inbounds i{bits}, ptr %{at}, i64 {i}\n  store i{bits} {value}, ptr %{at}.p{i}, align 4\n");
    }
    text
}

/// The lanes of `filled`.
fn lanes(k: u64, count: usize, bits: usize) -> Vec<i64> {
    let lane = |i: usize| k.wrapping_mul(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(2 * i as u64 + 1)) ^ (i as u64 * 0x1234_5679);
    (0..count).map(|i| ((lane(i) << (64 - bits)) as i64) >> (64 - bits)).collect()
}

const K: u64 = 0x0123_4567_89AB_CDEF;

#[track_caller]
fn vectors(decls: &str, lines: &str, want: i64) {
    let body = format!("{decls}define i64 @f(i64 %k) {{\n{}{}{lines}}}\n", filled("a", 8, 32), filled("b", 8, 64));
    assert_eq!(run(&body, &[Val::i64(K as i64)]), Val::i64(want), "{lines}");
}

/// Vectors of 256 and 512 bits, in pieces, against the same on integers.
#[test]
fn vectors_wider_than_the_registers() {
    let (a, b) = (lanes(K, 8, 32), lanes(K, 8, 64));
    let sum = |v: Vec<i64>| v.into_iter().fold(0i64, i64::wrapping_add);
    let each = |f: &dyn Fn(i64, i64) -> i64| sum(a.iter().zip(&b).map(|(&a, &b)| f(a, b)).collect());
    let add = "declare i64 @llvm.vector.reduce.add.v8i64(<8 x i64>)\n";
    let load = "  %x = load <8 x i32>, ptr %a, align 4\n  %y = load <8 x i64>, ptr %b, align 8\n";
    let total = |lines: &str| format!("{load}{lines}  %r = call i64 @llvm.vector.reduce.add.v8i64(<8 x i64> %z)\n  ret i64 %r\n");
    vectors(add, &total("  %s = sext <8 x i32> %x to <8 x i64>\n  %z = add <8 x i64> %s, %y\n"), each(&|a, b| a.wrapping_add(b)));
    vectors(add, &total("  %s = zext <8 x i32> %x to <8 x i64>\n  %z = sub <8 x i64> %y, %s\n"), each(&|a, b| b.wrapping_sub(a as u32 as i64)));
    vectors(
        add,
        &total("  %s = sext <8 x i32> %x to <8 x i64>\n  %c = icmp slt <8 x i64> %s, %y\n  %z = select <8 x i1> %c, <8 x i64> %s, <8 x i64> splat (i64 5)\n"),
        each(&|a, b| if a < b { a } else { 5 }),
    );
    vectors(add, &total("  %t = trunc <8 x i64> %y to <8 x i32>\n  %w = xor <8 x i32> %t, %x\n  %z = sext <8 x i32> %w to <8 x i64>\n"), each(&|a, b| ((a ^ b) as i32).into()));
    // Lanes that count: a mask as integers, from narrower lanes and from as
    // wide ones.
    vectors(add, &total("  %c = icmp sgt <8 x i32> %x, splat (i32 1000)\n  %z = zext <8 x i1> %c to <8 x i64>\n"), each(&|a, _| (a > 1000).into()));
    vectors(add, &total("  %c = icmp ult <8 x i64> %y, splat (i64 -7)\n  %z = sext <8 x i1> %c to <8 x i64>\n"), each(&|_, b| if (b as u64) < -7i64 as u64 { -1 } else { 0 }));
    vectors(
        add,
        &total("  %h = shufflevector <8 x i32> %x, <8 x i32> poison, <4 x i32> <i32 1, i32 2, i32 5, i32 7>\n  %c = icmp slt <4 x i32> %h, zeroinitializer\n  %w = zext <4 x i1> %c to <4 x i64>\n\
                \x20 %z = shufflevector <4 x i64> %w, <4 x i64> <i64 8, i64 16, i64 32, i64 64>, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>\n"),
        [1, 2, 5, 7].iter().map(|&i| i64::from(a[i] < 0)).sum::<i64>() + 120,
    );
    // Shuffles across the pieces, and single lanes.
    vectors(
        add,
        &total(
            "  %v = shufflevector <8 x i64> %y, <8 x i64> poison, <8 x i32> <i32 7, i32 6, i32 5, i32 4, i32 3, i32 2, i32 1, i32 0>\n\
             \x20 %w = insertelement <8 x i64> %v, i64 100, i64 5\n  %s = shl <8 x i64> %w, <i64 0, i64 1, i64 2, i64 3, i64 4, i64 5, i64 6, i64 7>\n\
             \x20 %l = extractelement <8 x i64> %s, i64 6\n  %z = insertelement <8 x i64> %s, i64 %l, i64 0\n",
        ),
        {
            let mut v: Vec<i64> = b.iter().rev().copied().collect();
            v[5] = 100;
            let mut v: Vec<i64> = v.iter().enumerate().map(|(i, x)| x.wrapping_shl(i as u32)).collect();
            v[0] = v[6];
            sum(v)
        },
    );
    // Reductions whose pieces are joined by what the module never declares.
    for (op, want) in [("smax", b.iter().max()), ("smin", b.iter().min())] {
        let decl = format!("declare i64 @llvm.vector.reduce.{op}.v8i64(<8 x i64>)\n");
        vectors(&decl, &format!("{load}  %r = call i64 @llvm.vector.reduce.{op}.v8i64(<8 x i64> %y)\n  ret i64 %r\n"), *want.unwrap());
    }
    let unsigned = b.iter().map(|&b| b as u64).max().unwrap() as i64;
    vectors(
        "declare i64 @llvm.vector.reduce.umax.v8i64(<8 x i64>)\n",
        &format!("{load}  %r = call i64 @llvm.vector.reduce.umax.v8i64(<8 x i64> %y)\n  ret i64 %r\n"),
        unsigned,
    );
    vectors(
        "declare i64 @llvm.vector.reduce.xor.v8i64(<8 x i64>)\ndeclare <8 x i64> @llvm.smax.v8i64(<8 x i64>, <8 x i64>)\n",
        &format!("{load}  %m = call <8 x i64> @llvm.smax.v8i64(<8 x i64> %y, <8 x i64> zeroinitializer)\n  %r = call i64 @llvm.vector.reduce.xor.v8i64(<8 x i64> %m)\n  ret i64 %r\n"),
        b.iter().fold(0, |r, &b| r ^ b.max(0)),
    );
    // Through a loop, as the vectorizer writes it.
    vectors(
        add,
        &format!(
            "  br label %loop\nloop:\n  %i = phi i64 [ 0, %0 ], [ %j, %loop ]\n  %acc = phi <8 x i64> [ zeroinitializer, %0 ], [ %z, %loop ]\n{load}\
             \x20 %s = sext <8 x i32> %x to <8 x i64>\n  %z = add <8 x i64> %acc, %s\n  %j = add i64 %i, 1\n  %c = icmp eq i64 %j, 5\n\
             \x20 br i1 %c, label %done, label %loop\ndone:\n  %r = call i64 @llvm.vector.reduce.add.v8i64(<8 x i64> %z)\n  ret i64 %r\n"
        ),
        sum(a.clone()).wrapping_mul(5),
    );
}

/// The vectors of other languages are taken apart after the lowering, in
/// Forge's IR (`narrow`): no value is wider than a register either way.
#[test]
fn other_languages_vectors_are_taken_apart_too() {
    let body = "define void @f(ptr %a) {\n  %x = load <8 x i64>, ptr %a, align 8\n  %y = add <8 x i64> %x, %x\n  store <8 x i64> %y, ptr %a, align 8\n  ret void\n}\n";
    let src = format!("{ARM64}{body}");
    let other = lower_module(&parse_module(&src).unwrap(), &LowerOptions::default()).unwrap().module;
    forge_ir::verify::verify_module(&other).unwrap();
    for m in [lower(ARM64, body), other] {
        let (_, f) = m.defined_funcs().next().unwrap();
        assert!(f.values.iter().all(|v| v.ty.bits() <= 128));
    }
}

/// LLVM packs the fields of a small enum in one wide integer, of which only
/// the low bits are read.
#[test]
fn the_low_bits_of_a_wide_integer() {
    let wide = |last: &str| format!("define i64 @f(i64 %k) {{\n{}  %x = load i200, ptr %b, align 8\n{last}  ret i64 %r\n}}\n", filled("b", 8, 64));
    assert_eq!(run(&wide("  %r = trunc i200 %x to i64\n"), &[Val::i64(K as i64)]), Val::i64(lanes(K, 8, 64)[0]));
    assert_eq!(run(&wide("  %t = trunc i200 %x to i8\n  %r = zext i8 %t to i64\n"), &[Val::i64(K as i64)]), Val::i64(lanes(K, 8, 64)[0] & 255));
    for other in ["  %s = lshr i200 %x, 64\n  %r = trunc i200 %s to i64\n", "  store i200 %x, ptr %b, align 8\n  %r = add i64 0, 0\n"] {
        refused(&wide(other), ReasonKind::Type);
    }
}

/// Swift keeps values whose size only their metadata says in `alloca`s.
#[test]
fn stack_space_of_a_size_found_at_run_time() {
    let body = "define i64 @f(i64 %k) {\n  %n = and i64 %k, 240\n  %p = alloca i8, i64 %n, align 16\n  %q = alloca i8, i64 %n, align 16\n\
                \x20 store i64 %k, ptr %p, align 8\n  store i64 1, ptr %q, align 8\n  %x = load i64, ptr %p, align 8\n  %y = load i64, ptr %q, align 8\n\
                \x20 %r = add i64 %x, %y\n  ret i64 %r\n}\n";
    assert_eq!(run(body, &[Val::i64(K as i64)]), Val::i64(K as i64 + 1));
}

/// swiftc describes the Clang modules a file uses with units of their own:
/// the object's is the one of the Swift module.
#[test]
fn the_debug_information_is_of_the_swift_module() {
    let body = "define swiftcc void @f() !dbg !20 {\n  ret void, !dbg !21\n}\n!llvm.dbg.cu = !{!0, !10}\n\
         !0 = distinct !DICompileUnit(language: DW_LANG_Swift, file: !1, producer: \"swiftc\", isOptimized: true, runtimeVersion: 6, emissionKind: FullDebug)\n\
         !1 = !DIFile(filename: \"/s/main.swift\", directory: \"/s\")\n\
         !10 = distinct !DICompileUnit(language: DW_LANG_ObjC, file: !11, producer: \"clang\", isOptimized: true, runtimeVersion: 2, emissionKind: FullDebug)\n\
         !11 = !DIFile(filename: \"_SwiftConcurrencyShims\", directory: \"/s\")\n\
         !20 = distinct !DISubprogram(name: \"f\", linkageName: \"f\", scope: !1, file: !1, line: 3, unit: !0)\n\
         !21 = !DILocation(line: 4, column: 2, scope: !20)\n";
    assert_eq!(lower(ARM64, body).decls.debug.expect("no debug information").name, "/s/main.swift");
}

const BROADCAST: &str = r#"
define swiftcc i64 @f(i64 %n) {
start:
  %empty = icmp eq i64 %n, 0
  br i1 %empty, label %done, label %body
body:
  %acc = phi <4 x i32> [ <i32 11, i32 -1, i32 9, i32 7>, %start ], [ %next, %body ]
  %i = phi i64 [ 0, %start ], [ %j, %body ]
  %x = trunc i64 %i to i32
  %one = insertelement <4 x i32> poison, i32 %x, i64 0
  %all = shufflevector <4 x i32> %one, <4 x i32> poison, <4 x i32> zeroinitializer
  %mix = xor <4 x i32> %all, %acc
  %next = mul <4 x i32> %mix, <i32 17, i32 5, i32 31, i32 3>
  %j = add i64 %i, 1
  %end = icmp eq i64 %j, %n
  br i1 %end, label %done, label %body
done:
  %v = phi <4 x i32> [ zeroinitializer, %start ], [ %next, %body ]
  %a = extractelement <4 x i32> %v, i64 0
  %b = extractelement <4 x i32> %v, i64 1
  %c = extractelement <4 x i32> %v, i64 2
  %d = extractelement <4 x i32> %v, i64 3
  %ab = add i32 %a, %b
  %cd = add i32 %c, %d
  %r = xor i32 %ab, %cd
  %z = zext i32 %r to i64
  ret i64 %z
}
"#;

#[test]
fn swift_broadcast_recurrences_use_independent_integer_lanes_on_arm64() {
    for n in [0, 1, 2, 17, 537] {
        let [mut a, mut b, mut c, mut d] = [11u32, u32::MAX, 9, 7];
        for i in 0..n {
            a = (a ^ i).wrapping_mul(17);
            b = (b ^ i).wrapping_mul(5);
            c = (c ^ i).wrapping_mul(31);
            d = (d ^ i).wrapping_mul(3);
        }
        let want = if n == 0 { 0 } else { a.wrapping_add(b) ^ c.wrapping_add(d) };
        assert_eq!(run(BROADCAST, &[Val::i64(n.into())]), Val::i64(want.into()));
    }
    let text = forge_ir::print::module_to_string(&lower(ARM64, BROADCAST));
    assert_eq!(text.matches("imul").count(), 4, "{text}");
}

#[test]
fn keep_other_shuffles_products_and_size_optimized_loops_packed() {
    let vector = |m: &Module| forge_ir::print::module_to_string(m).contains("vimul.i32x4");
    assert!(vector(&lower(X86_64, BROADCAST)));
    let src = format!("{ARM64}{BROADCAST}");
    assert!(vector(&lower_module(&parse_module(&src).unwrap(), &LowerOptions::default()).unwrap().module));
    for body in [
        BROADCAST.replace("i32 17,", "i32 11,"),
        BROADCAST.replace("mul <4", "mul nuw <4"),
        BROADCAST.replace("i32 %x, i64 0", "i32 %x, i64 1"),
        BROADCAST.replace("i64 %n) {", "i64 %n) optsize {"),
        BROADCAST.replace("i64 %n) {", "i64 %n) #1 {") + "attributes #1 = { minsize }\n",
        BROADCAST.replace("i32> zeroinitializer\n  %mix", "i32> <i32 0, i32 0, i32 0, i32 1>\n  %mix"),
    ] {
        assert!(vector(&lower(ARM64, &body)), "{body}");
    }
    let add = BROADCAST.replace("xor <4 x i32> %all, %acc", "add <4 x i32> %acc, %all");
    assert!(!vector(&lower(ARM64, &add)));
    run(&add, &[Val::i64(43)]);
    // The value may also escape to a use other than the exit phi.
    let other = BROADCAST
        .replace(
            "%j = add i64 %i, 1",
            "%lo = extractelement <4 x i32> %next, i64 2\n  %p = and i32 %lo, 1\n  %q = zext i32 %p to i64\n  %t = add i64 %q, 1\n  %j = add i64 %i, %t",
        )
        .replace("icmp eq i64 %j", "icmp uge i64 %j");
    run(&other, &[Val::i64(127)]);
}

#[test]
fn align_swift_literal_storage_without_changing_explicit_layouts() {
    let source = r#"
@literal = private unnamed_addr constant [18 x i8] c"0123456789abcdefg\00"
@fixed = private unnamed_addr constant [18 x i8] c"1123456789abcdefg\00", align 1
@metadata = private unnamed_addr constant [18 x i8] c"2123456789abcdefg\00", section "__TEXT,__swift5_typeref"
@small = private unnamed_addr constant [4 x i8] c"abc\00"
"#;
    for target in [ARM64, X86_64] {
        let alignment = |m: &Module, first| m.decls.datas.iter().find(|d| d.bytes.first() == Some(&first)).unwrap().align;
        let m = lower(target, source);
        assert!(alignment(&m, b'0') >= 16);
        assert_eq!(alignment(&m, b'1'), 1);
        assert_eq!(alignment(&m, b'2'), 1);
        assert_eq!(alignment(&m, b'a'), 1);
        let src = format!("{target}{source}");
        let m = lower_module(&parse_module(&src).unwrap(), &LowerOptions::default()).unwrap().module;
        assert_eq!(alignment(&m, b'0'), 1);
    }
}

#[test]
fn align_the_generic_environment_in_swift_type_references() {
    let source = r#"
@env = linkonce_odr hidden constant <{ i32, i16, i8, [1 x i8], i32, i32, i32 }> <{ i32 4097, i16 1, i8 -128, [1 x i8] zeroinitializer, i32 128, i32 0, i32 0 }>, section "TY"
@short = linkonce_odr hidden constant <{ i32, i32 }> <{ i32 2, i32 0 }>, section "TY"
@exact = linkonce_odr hidden constant <{ i64, i64 }> <{ i64 3, i64 0 }>, section "TY"
@fixed = linkonce_odr hidden constant <{ i8, i32, i8 }> <{ i8 4, i32 0, i8 0 }>, section "TY", align 2
@other = linkonce_odr hidden constant <{ i32, i32 }> <{ i32 5, i32 0 }>, section "OTHER"
"#;
    let alignment = |m: &Module, first| m.decls.datas.iter().find(|d| d.bytes.first() == Some(&first)).unwrap().align;
    for (header, triple) in [(ARM64, "aarch64-unknown-linux-gnu"), (X86_64, "x86_64-unknown-linux-gnu")] {
        let layout = header.lines().next().unwrap().replace("e-m:o", "e-m:e");
        let linux = format!("{layout}\ntarget triple = \"{triple}\"\n");
        for (target, section, other) in [(header, "__TEXT,__swift5_typeref, regular", "__TEXT,__other"), (linux.as_str(), "swift5_typeref", "other")] {
            let body = source.replace("TY", section).replace("OTHER", other);
            let m = lower(target, &body);
            assert_eq!(alignment(&m, 1), 16);
            assert_eq!(alignment(&m, 2), 8);
            assert_eq!(alignment(&m, 3), 8);
            assert_eq!(alignment(&m, 4), 2);
            assert_eq!(alignment(&m, 5), 1);
            let src = format!("{target}{body}");
            let m = lower_module(&parse_module(&src).unwrap(), &LowerOptions::default()).unwrap().module;
            assert_eq!(alignment(&m, 1), 1);
        }
    }
}

#[test]
fn merge_only_anonymous_nul_terminated_swift_literals_on_macho() {
    let source = r#"
@literal = private unnamed_addr constant [18 x i8] c"0123456789abcdefg\00"
@fixed = private unnamed_addr constant [18 x i8] c"1123456789abcdefg\00", align 1
@binary = private unnamed_addr constant [18 x i8] c"21\003456789abcdefg\00"
@bytes = private unnamed_addr constant [18 x i8] c"3123456789abcdefgh"
@unique = private constant [18 x i8] c"4123456789abcdefg\00"
"#;
    for target in [ARM64, X86_64] {
        let m = lower(target, source);
        let section = |first| m.decls.datas.iter().find(|d| d.bytes.first() == Some(&first)).unwrap().section.as_deref();
        assert_eq!(section(b'0'), Some("__TEXT,__cstring,cstring_literals"));
        for first in b"1234" {
            assert_eq!(section(*first), None);
        }
        let src = format!("{target}{source}");
        let other = lower_module(&parse_module(&src).unwrap(), &LowerOptions::default()).unwrap().module;
        assert!(other.decls.datas.iter().all(|d| d.section.is_none()));
    }
}

#[test]
fn swift_channel_reductions_expose_independent_sums() {
    // Each lane selects a byte of the same word. A poison lane in the
    // unselected half of a shuffle must never affect another lane.
    let shifted = r#"
  %word = mul i32 %x, 1808798313
  %green = lshr i32 %word, 8
  %blue = lshr i32 %word, 16
  %one = insertelement <4 x i32> poison, i32 %word, i64 0
  %two = insertelement <4 x i32> %one, i32 %green, i64 1
  %three = insertelement <4 x i32> %two, i32 %blue, i64 2
  %v0 = shufflevector <4 x i32> %three, <4 x i32> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 0>
  %low = and <4 x i32> %v0, <i32 255, i32 255, i32 255, i32 poison>
  %high = lshr <4 x i32> %v0, <i32 0, i32 0, i32 0, i32 24>
  %bytes = shufflevector <4 x i32> %low, <4 x i32> %high, <4 x i32> <i32 0, i32 1, i32 2, i32 7>
  %next = add <4 x i32> %bytes, %acc
"#;
    let mut body = BROADCAST.to_string();
    body.replace_range(body.find("  %one =").unwrap()..body.find("  %j =").unwrap(), shifted);
    for n in [0u32, 1, 2, 15, 16, 17, 1031] {
        let mut sums = [11u32, u32::MAX, 9, 7];
        for i in 0..n {
            for (s, byte) in sums.iter_mut().zip(i.wrapping_mul(1808798313).to_le_bytes()) {
                *s = s.wrapping_add(byte.into());
            }
        }
        let [a, b, c, d] = sums;
        let want = if n == 0 { 0 } else { a.wrapping_add(b) ^ c.wrapping_add(d) };
        assert_eq!(run(&body, &[Val::i64(n.into())]), Val::i64(want.into()));
    }
    let text = |src| forge_ir::print::module_to_string(&lower(ARM64, src));
    assert!(!text(&body).contains("viadd.i32x4"), "{}", text(&body));
    let mixed = body.replace("i32 2, i32 7>", "i32 2, i32 3>");
    assert!(text(&mixed).contains("viadd.i32x4"));
    let permuted = body.replace("i32 0, i32 1, i32 2, i32 7>", "i32 7, i32 2, i32 0, i32 1>");
    run(&permuted, &[Val::i64(123)]);
}

#[test]
fn separate_wrapping_sums_of_shifted_and_multiplied_vectors_on_arm64() {
    let mut body = BROADCAST.to_string();
    body.replace_range(
        body.find("  %mix =").unwrap()..body.find("  %j =").unwrap(),
        r#"  %input = xor <4 x i32> %all, <i32 29, i32 -1, i32 47000, i32 2>
  %sq = mul <4 x i32> %input, %input
  %shift = lshr <4 x i32> %input, splat (i32 9)
  %part = add <4 x i32> %shift, %acc
  %next = add <4 x i32> %part, %sq
"#,
    );
    for n in [0u32, 1, 2, 17, 537] {
        let mut lanes = [11u32, u32::MAX, 9, 7];
        for i in 0..n {
            for (acc, mask) in lanes.iter_mut().zip([29, u32::MAX, 47000, 2]) {
                let x = i ^ mask;
                *acc = acc.wrapping_add(x.wrapping_mul(x)).wrapping_add(x >> 9);
            }
        }
        let [a, b, c, d] = lanes;
        let want = if n == 0 { 0 } else { a.wrapping_add(b) ^ c.wrapping_add(d) };
        assert_eq!(run(&body, &[Val::i64(n.into())]), Val::i64(want.into()));
    }
    let adds = |header, s: &str| forge_ir::print::module_to_string(&lower(header, s)).matches("viadd.i32x4").count();
    assert!(adds(ARM64, &body) > 2);
    assert_eq!(adds(X86_64, &body), 2);
    for other in [body.replace("part = add", "part = add nsw"), body.replace("next = add", "next = add nuw"), body.replace("i64 %n) {", "i64 %n) optsize {")] {
        assert_eq!(adds(ARM64, &other), 2);
    }
}

#[test]
fn nullable_fields_in_swift_class_destruction_skip_releasing_nil() {
    let code = r#"
declare void @swift_release(ptr)
declare void @swift_deallocClassInstance(ptr, i64, i64)

define hidden swiftcc void @destroy(ptr swiftself %this) {
entry:
  %slot = getelementptr inbounds i8, ptr %this, i64 16
  %bits = load i64, ptr %slot
  %child = inttoptr i64 %bits to ptr
  tail call void @swift_release(ptr %child)
  tail call void @swift_deallocClassInstance(ptr %this, i64 24, i64 7)
  ret void
}
"#;
    let text = |header, s: &str| forge_ir::print::module_to_string(&lower(header, s));
    let out = text(ARM64, code);
    assert!(out.contains("brif"), "{out}");
    assert!(!text(X86_64, code).contains("brif"));
    for other in [
        code.replace("swift_deallocClassInstance", "other"),
        code.replace("swift_release", "release"),
        code.replace("%this) {", "%this) optsize {"),
        code.replace("ptr %child)", "ptr %this)"),
        code.replace("declare void @swift_release(ptr)", "define void @swift_release(ptr %p) { ret void }"),
    ] {
        assert!(!text(ARM64, &other).contains("brif"), "{other}");
    }
}

#[test]
fn preserve_darwin_linker_private_names_only_for_private_swift_definitions() {
    let source = r#"
@storage = private global i64 0
@internal = internal global i64 0
@external = global i64 0
@"\01l_verbatim" = private global i64 0
define private i64 @helper() {
  %value = load i64, ptr @storage
  ret i64 %value
}
define i64 @exposed() {
  %result = call i64 @helper()
  ret i64 %result
}
"#;
    for target in [ARM64, X86_64] {
        let m = lower(target, source);
        let d = &m.decls;
        assert!(d.data_by_name("\x01l_storage").is_some());
        assert!(d.data_by_name("\x01l_verbatim").is_some());
        assert!(d.data_by_name("internal").is_some() && d.data_by_name("external").is_some());
        assert!(d.func_by_name("\x01l_helper").is_some() && d.func_by_name("exposed").is_some());
        let src = format!("{target}{source}");
        let other = lower_module(&parse_module(&src).unwrap(), &LowerOptions::default()).unwrap().module;
        assert!(other.decls.func_by_name("helper").is_some() && other.decls.data_by_name("storage").is_some());
    }
}

// Swift's upper-bound search over an implicit, sorted array of indices.
const BOUNDED: &str = r#"
@size = internal global i64 1027
declare { i64, i1 } @llvm.sadd.with.overflow.i64(i64, i64)
declare void @llvm.trap()
define swiftcc i64 @f(i64 %key) {
entry:
  %count = load i64, ptr @size, align 8, !range !1
  %empty = icmp eq i64 %count, 0
  br i1 %empty, label %exit, label %pre
pre:
  br label %header
header:
  %hi = phi i64 [ %count, %pre ], [ %right, %body ]
  %lo = phi i64 [ 0, %pre ], [ %left, %body ]
  %diff = sub i64 %hi, %lo
  %half = sdiv i64 %diff, 2
  %sum = tail call { i64, i1 } @llvm.sadd.with.overflow.i64(i64 %half, i64 %lo)
  %mid = extractvalue { i64, i1 } %sum, 0
  %overflow = extractvalue { i64, i1 } %sum, 1
  br i1 %overflow, label %error, label %check
check:
  %ok = icmp ult i64 %mid, %count
  br i1 %ok, label %body, label %error
body:
  %before = icmp slt i64 %key, %mid
  %next = add nuw i64 %mid, 1
  %right = select i1 %before, i64 %mid, i64 %hi
  %left = select i1 %before, i64 %lo, i64 %next
  %more = icmp slt i64 %left, %right
  br i1 %more, label %header, label %exit
exit:
  %result = phi i64 [ 0, %entry ], [ %left, %body ]
  ret i64 %result
error:
  call void @llvm.trap()
  unreachable
}
!1 = !{i64 0, i64 9223372036854775807}
"#;

#[test]
fn prove_a_swift_midpoint_only_inside_a_nonempty_bounded_interval() {
    let divides = |m: &Module| forge_ir::print::module_to_string(m).contains(" = sdiv ");
    for target in [ARM64, X86_64] {
        let mut m = lower(target, BOUNDED);
        assert!(!divides(&m));
        forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O3);
        let optimized = forge_ir::print::module_to_string(&m);
        assert!(!optimized.contains(" = sadd_overflow ") && !optimized.contains(" = icmp ult "), "{optimized}");
        let reversed = BOUNDED
            .replace(
                "  %hi = phi i64 [ %count, %pre ], [ %right, %body ]\n  %lo = phi i64 [ 0, %pre ], [ %left, %body ]",
                "  %lo = phi i64 [ %left, %body ], [ 0, %pre ]\n  %hi = phi i64 [ %right, %body ], [ %count, %pre ]",
            )
            .replace(
                "  %right = select i1 %before, i64 %mid, i64 %hi\n  %left = select i1 %before, i64 %lo, i64 %next",
                "  %left = select i1 %before, i64 %lo, i64 %next\n  %right = select i1 %before, i64 %mid, i64 %hi",
            );
        assert_ne!(reversed, BOUNDED);
        assert!(!divides(&lower(target, &reversed)));
        for unknown in [
            BOUNDED.replace(", !range !1", ""),
            BOUNDED.replace("i64 %key) {", "i64 %key) optsize {"),
            BOUNDED.replace("i64 %key) {", "i64 %key) minsize {"),
            BOUNDED.replace("error:\n  call void @llvm.trap()\n  unreachable", "error:\n  br label %pre"),
            BOUNDED.replace("!{i64 0, i64 9223372036854775807}", "!{i64 0, i64 -1}"),
            BOUNDED.replace("i64 9223372036854775807}", "i64 2048, i64 -4, i64 -1}"),
            BOUNDED.replace("icmp eq i64 %count", "icmp ne i64 %count"),
            BOUNDED.replace("label %exit, label %pre", "label %pre, label %pre"),
            BOUNDED.replace("icmp slt i64 %left", "icmp sle i64 %left"),
            BOUNDED.replace("i64 %mid, 1", "i64 %mid, 2"),
            BOUNDED.replace("i64 %lo, i64 %next", "i64 %key, i64 %next"),
            BOUNDED.replace("i64 %mid, %count", "i64 %mid, %key"),
            BOUNDED.replace("i64 %diff, 2", "i64 %diff, 3"),
        ] {
            assert!(divides(&lower(target, &unknown)), "{unknown}");
        }
        let other = format!("{target}{BOUNDED}");
        assert!(divides(&lower_module(&parse_module(&other).unwrap(), &LowerOptions::default()).unwrap().module));
    }
    for count in [0_i64, 1, 2, 1027, i64::MAX - 1] {
        let body = BOUNDED.replace("global i64 1027", &format!("global i64 {count}"));
        for key in [i64::MIN, -1, 0, count / 2, count - 1, count, i64::MAX] {
            let expected = key.saturating_add(1).clamp(0, count);
            assert_eq!(run(&body, &[Val::i64(key)]), Val::i64(expected), "count {count}, key {key}");
        }
    }
}

// Swift has already factored identical methods into a shared helper. The
// methods still need distinct entry points, even when their bodies match.
#[test]
fn keep_a_shared_swift_implementation_behind_its_forwarding_methods() {
    let source = r#"
define internal swiftcc i64 @shared(i64 %v) {
  %a = mul i64 %v, 123
  %b = xor i64 %a, %v
  %c = mul i64 %b, 45
  ret i64 %c
}
define swiftcc i64 @first(i64 %x) {
  %r = tail call swiftcc i64 @shared(i64 %x)
  ret i64 %r
}
define swiftcc i64 @second(i64 %x) {
  %r = tail call swiftcc i64 @shared(i64 %x)
  ret i64 %r
}
"#;
    let shared = |mut m: Module| {
        forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O3);
        forge_ir::verify::verify_module(&m).unwrap();
        assert_ne!(m.decls.func_by_name("first").unwrap(), m.decls.func_by_name("second").unwrap());
        for name in ["first", "second"] {
            let got = Interpreter::new(&m).call(name, &[Val::i64(7)]).unwrap();
            assert_eq!(got[0], Val::i64(((7 * 123) ^ 7) * 45));
        }
        forge_ir::print::module_to_string(&m).matches("call @shared(").count() == 2
    };
    for target in [ARM64, X86_64] {
        assert!(shared(lower(target, source)));
        let extra =
            format!("{source}\ndefine swiftcc i64 @another(i64 %x) {{\n  %r = call swiftcc i64 @shared(i64 %x)\n  %s = add i64 %r, 1\n  ret i64 %s\n}}\n");
        assert!(!shared(lower(target, &extra)));
        assert!(!shared(lower(target, &source.replace("i64 @shared(i64 %v) {", "i64 @shared(i64 %v) alwaysinline {"))));
        let other = format!("{target}{source}");
        assert!(!shared(lower_module(&parse_module(&other).unwrap(), &LowerOptions::default()).unwrap().module));
    }
}

#[test]
fn keep_a_nontrivial_entry_shared_by_swift_accessor_thunks() {
    use forge_ir::InlineHint;
    let src = r#"
define internal swiftcc i64 @getter(i64 %v) {
  %empty = icmp eq i64 %v, 0
  br i1 %empty, label %none, label %some
none:
  ret i64 -1
some:
  %r = mul i64 %v, 17
  ret i64 %r
}
define swiftcc i64 @item(i64 %x) {
  %r = tail call swiftcc i64 @getter(i64 %x)
  ret i64 %r
}
define swiftcc i64 @second(i64 %x) {
  %r = tail call swiftcc i64 @item(i64 %x)
  ret i64 %r
}
define swiftcc void @modify(ptr %slot, ptr %storage) {
  %v = load i64, ptr %storage, align 8
  %r = call swiftcc i64 @item(i64 %v)
  store i64 %r, ptr %slot, align 8
  ret void
}
"#;
    let policy = |m: &Module| m.decls.func(m.decls.func_by_name("item").unwrap()).inline;
    for target in [ARM64, X86_64] {
        let mut m = lower(target, src);
        assert_eq!(policy(&m), InlineHint::Never);
        for _ in 0..2 {
            for name in ["item", "second"] {
                for (input, expected) in [(0, -1), (7, 119), (i64::MAX, i64::MAX.wrapping_mul(17))] {
                    let got = Interpreter::new(&m).call(name, &[Val::i64(input)]).unwrap();
                    assert_eq!(got[0], Val::i64(expected));
                }
            }
            forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O3);
            forge_ir::verify::verify_module(&m).unwrap();
        }
        let ordinary = format!("{src}\ndefine swiftcc i64 @extra(i64 %v) {{\n  %r = call swiftcc i64 @item(i64 %v)\n  %s = mul i64 %r, 5\n  ret i64 %s\n}}\n");
        assert_eq!(policy(&lower(target, &ordinary)), InlineHint::None);
        let explicit = src.replace("@item(i64 %x) {", "@item(i64 %x) alwaysinline {");
        assert_eq!(policy(&lower(target, &explicit)), InlineHint::Always);
    }
}

#[test]
fn the_base_case_of_a_recursive_swift_initializer_stays_out_of_the_recursive_frame() {
    // All nodes share storage here so a repeated or missing prefix store
    // would be visible, even if the initializer returns the right address.
    let src = r#"
define hidden swiftcc ptr @make(i64 %tag, i64 %depth, ptr swiftself %p) nounwind {
entry:
  %old = load i64, ptr %p, align 8
  %new = add i64 %old, %tag
  store i64 %new, ptr %p, align 8
  %stop = icmp eq i64 %depth, 0
  br i1 %stop, label %leaf, label %recursive
leaf:
  %pad = getelementptr i8, ptr %p, i64 8
  call void @llvm.memset.p0.i64(ptr align 8 %pad, i8 0, i64 8, i1 false)
  br label %done
recursive:
  %d = sub i64 %depth, 1
  %l = add i64 %tag, 1
  %r = add i64 %tag, 2
  %left = call swiftcc ptr @make(i64 %l, i64 %d, ptr swiftself %p)
  %right = call swiftcc ptr @make(i64 %r, i64 %d, ptr swiftself %left)
  br label %done
done:
  ret ptr %p
}
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)
define i64 @f(i64 %depth) {
  %s = alloca [2 x i64], align 8
  %pad = getelementptr i8, ptr %s, i64 8
  store i64 0, ptr %s, align 8
  store i64 -1, ptr %pad, align 8
  %out = call swiftcc ptr @make(i64 3, i64 %depth, ptr swiftself %s)
  %value = load i64, ptr %out, align 8
  %extra = load i64, ptr %pad, align 8
  %sum = add i64 %value, %extra
  ret i64 %sum
}
"#;
    let split = |target, text: &str| {
        let m = lower(target, text);
        let id = m.decls.func_by_name("make").unwrap();
        m.body(id).unwrap().insts.iter().all(|i| !matches!(i, forge_ir::InstData::Call { callee, .. } if *callee == id))
    };
    for (depth, expected) in [(0, 3), (1, 12), (2, 36), (3, 96)] {
        assert_eq!(run(src, &[Val::i64(depth)]), Val::i64(expected));
    }
    assert!(split(ARM64, src));
    assert!(!split(X86_64, src));
    // The unchecked build sinks its last field store behind a phi.
    let sink = src.replace(
        "done:\n  ret ptr %p",
        "done:\n  %last = phi i64 [ 11, %leaf ], [ 37, %recursive ]\n  %field = getelementptr i8, ptr %p, i64 8\n  store i64 %last, ptr %field, align 8\n  ret ptr %p",
    );
    assert_eq!(run(&sink, &[Val::i64(0)]), Val::i64(14));
    assert_eq!(run(&sink, &[Val::i64(2)]), Val::i64(73));
    assert!(split(ARM64, &sink));
    for text in [
        src.replace("nounwind", "nounwind noinline"),
        src.replace("nounwind", "nounwind optsize"),
        src.replace("hidden ", ""),
        src.replace("%depth, 0", "%old, 0"),
        src.replace("ptr swiftself", "ptr"),
        src.replace("load i64, ptr %p,", "load volatile i64, ptr %p,"),
    ] {
        assert!(!split(ARM64, &text), "{text}");
    }
}

const SWIFT_SCOPES: &str = r#"
declare ptr @llvm.stacksave.p0()
declare void @llvm.stackrestore.p0(ptr)
define i64 @f(i64 %size) {
entry:
  %outer = call ptr @llvm.stacksave.p0()
  %v = alloca i8, i64 %size, align 16
  store i64 5, ptr %v, align 8
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %join ]
  %acc = phi i64 [ 0, %entry ], [ %sum, %join ]
  %inner = tail call ptr @llvm.stacksave.p0()
  %n = add i64 %i, 8
  %p = alloca i8, i64 %n, align 16
  %q = alloca i8, i64 %size, align 16
  store i64 %i, ptr %p, align 8
  store i64 %acc, ptr %q, align 8
  %x = load i64, ptr %p, align 8
  %y = load i64, ptr %q, align 8
  %sum = add i64 %x, %y
  %odd = trunc i64 %i to i1
  br i1 %odd, label %left, label %right
left:
  call void @llvm.stackrestore.p0(ptr %inner)
  br label %join
right:
  call void @llvm.stackrestore.p0(ptr %inner)
  br label %join
join:
  %next = add i64 %i, 1
  %again = icmp ult i64 %next, 100
  br i1 %again, label %loop, label %end
end:
  %z = load i64, ptr %v, align 8
  %result = add i64 %sum, %z
  call void @llvm.stackrestore.p0(ptr %outer)
  ret i64 %result
}
"#;

#[test]
fn nested_swift_temporary_buffers_restore_on_every_back_edge() {
    for size in [8, 63, 64, 65, 257] {
        assert_eq!(run(SWIFT_SCOPES, &[Val::i64(size)]), Val::i64(4955));
    }
    for broken in [
        SWIFT_SCOPES.replacen("  call void @llvm.stackrestore.p0(ptr %inner)", "", 1),
        SWIFT_SCOPES.replace("ptr %inner)", "ptr %outer)"),
        SWIFT_SCOPES.replace("ptr %inner)", "ptr %q)"),
        SWIFT_SCOPES.replace("%i, ptr %p", "%i, ptr %inner"),
        SWIFT_SCOPES.replace("  %inner = tail call ptr @llvm.stacksave.p0()", "").replace("  call void @llvm.stackrestore.p0(ptr %inner)", ""),
        SWIFT_SCOPES.replace("i64 %n, align 16", "i64 %n, align 32"),
        SWIFT_SCOPES.replace("%p = alloca", "%escaped = ptrtoint ptr %inner to i64\n  %p = alloca"),
    ] {
        refused(&broken, ReasonKind::DynamicAlloca);
    }
}

#[test]
fn inserting_swift_flags_keeps_the_other_mask_bits() {
    let source = r#"
define i64 @f(i64 %v) {
entry:
  %flag = trunc i64 %v to i1
  %mask = bitcast i64 %v to <64 x i1>
  %new = insertelement <64 x i1> %mask, i1 %flag, i64 63
  %cleared = insertelement <64 x i1> %new, i1 false, i32 0
  %out = bitcast <64 x i1> %cleared to i64
  ret i64 %out
}
"#;
    for x in [0_i64, 1, i64::MAX, i64::MIN, -1, -2, 0x1234_5678_9090_3210] {
        assert_eq!(run(source, &[Val::i64(x)]), Val::i64((x & i64::MAX & !1) | (x << 63)));
    }
    refused(&source.replace("i64 63", "i64 %v"), ReasonKind::VectorMask);
    refused(&source.replace("i64 63", "i64 64"), ReasonKind::VectorMask);
    let joined = r#"
define i64 @f(i64 %v) {
entry:
  %flag = trunc i64 %v to i1
  br i1 %flag, label %first, label %second
first:
  %a = insertelement <8 x i1> poison, i1 %flag, i64 0
  %b = insertelement <8 x i1> %a, i1 true, i64 7
  br label %exit
second:
  %vec = bitcast i64 %v to <8 x i8>
  %bits = trunc <8 x i8> %vec to <8 x i1>
  %c = insertelement <8 x i1> %bits, i1 true, i64 3
  br label %exit
exit:
  %m = phi <8 x i1> [ %b, %first ], [ %c, %second ]
  %w = zext <8 x i1> %m to <8 x i8>
  %out = bitcast <8 x i8> %w to i64
  ret i64 %out
}
"#;
    for (x, expected) in [(7, 0x0100_0000_0000_0001), (0x1234_5779_86ff_fefe, 0x0000_0101_0101_0000)] {
        assert_eq!(run(joined, &[Val::i64(x)]), Val::i64(expected));
    }
}

#[test]
fn a_boolean_parameter_is_passed_on_without_a_mask() {
    let masks = |src: &str| {
        let mut m = lower(ARM64, src);
        forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O3);
        forge_ir::verify::verify_module(&m).unwrap();
        forge_ir::print::module_to_string(&m).matches(" = band ").count()
    };
    let src = "declare swiftcc void @work(i1)
define swiftcc void @twice(i1 %flag) {
  call swiftcc void @work(i1 %flag)
  call swiftcc void @work(i1 %flag)
  ret void
}
";
    // The high bits of an argument mean nothing to either callee.
    assert_eq!(masks(src), 0);
    // They do where the callee counts on zeros, and in the function itself.
    let extended = src.replace("@work(i1)", "@work(i1 zeroext)").replace("@work(i1 %flag)", "@work(i1 zeroext %flag)");
    assert_eq!(masks(&extended), 1);
    assert_eq!(masks(&extended.replace("@twice(i1 %flag)", "@twice(i1 zeroext %flag)")), 0);
    assert_eq!(masks(&src.replace("  ret void", "  %w = zext i1 %flag to i64\n  store i64 %w, ptr @word\n  ret void").replace("declare", "@word = external global i64\ndeclare")), 1);
    // The same with an integer that a register does not fill.
    let odd = src.replace("i1", "i24");
    assert_eq!(masks(&odd), 0);
}

#[test]
fn keep_a_shared_swift_helper_with_different_constant_callbacks() {
    let source = r#"
define internal swiftcc i64 @forward(i64 %v) {
  %r = add i64 %v, 3
  ret i64 %r
}
define internal swiftcc i64 @reverse(i64 %v) {
  %r = sub i64 %v, 5
  ret i64 %r
}
define internal swiftcc i64 @shared(i64 %v, i1 %flag, ptr %callback) {
  br i1 %flag, label %call, label %other
call:
  %r = tail call swiftcc i64 %callback(i64 %v)
  ret i64 %r
other:
  ret i64 %v
}
define swiftcc i64 @first(i64 %v, i1 %flag) {
  %r = tail call swiftcc i64 @shared(i64 %v, i1 %flag, ptr @forward)
  ret i64 %r
}
define swiftcc i64 @second(i64 %v, i1 %flag) {
  %r = tail call swiftcc i64 @shared(i64 %v, i1 %flag, ptr @reverse)
  ret i64 %r
}
"#;
    let shared = |mut m: Module, check: bool| {
        forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O3);
        forge_ir::verify::verify_module(&m).unwrap();
        if check {
            for (name, value) in [("first", 10), ("second", 2)] {
                for (flag, expected) in [(0, 7), (1, value)] {
                    let got = Interpreter::new(&m).call(name, &[Val::i64(7), Val::i8(flag)]).unwrap();
                    assert_eq!(got[0], Val::i64(expected));
                }
            }
        }
        forge_ir::print::module_to_string(&m).matches("call @shared(").count() == 2
    };
    for target in [ARM64, X86_64] {
        assert!(shared(lower(target, source), true));
        let unmasked = source.replace("i1 %flag", "i64 %flag").replace("br i64 %flag", "%c = icmp eq i64 %flag, 1\n  br i1 %c");
        assert!(shared(lower(target, &unmasked), false));
        // The callee reads one bit of the flag, whatever comes with it.
        let m = lower(target, source);
        for flag in [2, -2] {
            assert_eq!(Interpreter::new(&m).call("first", &[Val::i64(7), Val::i8(flag)]).unwrap()[0], Val::i64(7));
        }
        let other_value = source.replace("i64 %v, i1 %flag, ptr @reverse", "i64 4, i1 %flag, ptr @reverse");
        assert!(!shared(lower(target, &other_value), false));
        let inlined = source.replace("ptr %callback) {", "ptr %callback) alwaysinline {");
        assert!(!shared(lower(target, &inlined), true));
    }
}

#[test]
fn keep_a_swift_setter_that_prepares_a_value_before_calling_its_callback() {
    let source = r#"
define internal swiftcc i64 @prepare(i64 %v) noinline {
  %r = add i64 %v, 3
  ret i64 %r
}
define internal swiftcc i64 @west(i64 %v) {
  %r = sub i64 %v, 1
  ret i64 %r
}
define internal swiftcc i64 @east(i64 %v) {
  %r = add i64 %v, 1
  ret i64 %r
}
define internal swiftcc i64 @shared(i64 %v, ptr %callback) {
  %w = call swiftcc i64 @prepare(i64 %v)
  %r = tail call swiftcc i64 %callback(i64 %w)
  ret i64 %r
}
define swiftcc i64 @left(i64 %v) {
  %r = tail call swiftcc i64 @shared(i64 %v, ptr @west)
  ret i64 %r
}
define swiftcc i64 @right(i64 %v) {
  %r = tail call swiftcc i64 @shared(i64 %v, ptr @east)
  ret i64 %r
}
"#;
    let check = |mut m: Module, share: bool, value: i64| {
        forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O3);
        forge_ir::verify::verify_module(&m).unwrap();
        for (entry, expected) in [("left", value - 1), ("right", value + 1)] {
            let got = Interpreter::new(&m).call(entry, &[Val::i64(7)]).unwrap();
            assert_eq!(got[0], Val::i64(expected));
        }
        assert_eq!(forge_ir::print::module_to_string(&m).matches("call @shared(").count(), if share { 2 } else { 0 });
    };
    for target in [ARM64, X86_64] {
        check(lower(target, source), true, 10);
        let small = source.replace("  %w = call swiftcc i64 @prepare(i64 %v)\n", "").replace("%w)", "%v)");
        check(lower(target, &small), false, 7);
        let explicit = source.replace("ptr %callback) {", "ptr %callback) alwaysinline {");
        check(lower(target, &explicit), false, 10);
    }
}

#[test]
fn share_swift_witness_initialization_without_sharing_the_slots() {
    use forge_ir::{AtomicOrdering, InstData as I};
    let accessor = |name: &str, descriptor: u32, metadata: u32| {
        format!(
            r#"
@{name}_slot = linkonce_odr hidden global ptr null, align 8
@{name}_desc = internal constant i64 {descriptor}, align 8
@{name}_type = internal constant i64 {metadata}, align 8
define linkonce_odr hidden ptr @{name}() noinline nounwind {{
entry:
  %old = load ptr, ptr @{name}_slot, align 8
  %empty = icmp eq ptr %old, null
  br i1 %empty, label %initialize, label %done
initialize:
  %new = tail call ptr @swift_getWitnessTable(ptr @{name}_desc, ptr @{name}_type, ptr undef)
  store atomic ptr %new, ptr @{name}_slot release, align 8
  br label %done
done:
  %table = phi ptr [ %old, %entry ], [ %new, %initialize ]
  ret ptr %table
}}
"#
        )
    };
    let lookup = "declare ptr @swift_getWitnessTable(ptr, ptr, ptr) nounwind\n";
    let first = accessor("first", 3, 11);
    let second = accessor("second", 7, 13);
    let source = format!("{lookup}{first}{second}");
    let count = |m: &Module| {
        let runtime = m.decls.func_by_name("swift_getWitnessTable").unwrap();
        m.defined_funcs()
            .flat_map(|(_, f)| f.layout.iter().flat_map(|&bb| f.block_insts(bb).iter().map(|&i| f.inst(i))))
            .filter(|op| matches!(op, I::Call { callee, .. } if *callee == runtime))
            .count()
    };
    for header in [ARM64, X86_64] {
        let mut m = lower(header, &source);
        assert_eq!(count(&m), if header == ARM64 { 1 } else { 2 });
        // The conformance descriptors normally retain these ODR definitions.
        for name in ["first", "second"] {
            let id = m.decls.func_by_name(name).unwrap();
            m.decls.funcs[id.index()].used = true;
        }
        survives_its_payload(&m);
        for _ in 0..2 {
            let calls = std::cell::Cell::new(0);
            let mut interp = Interpreter::new(&m);
            interp.register_host("swift_getWitnessTable", |mem, args| {
                assert_eq!(args[2], Val::i64(0));
                calls.set(calls.get() + 1);
                let desc = mem.read_uint(args[0].bits as u64, 8)?;
                let ty = mem.read_uint(args[1].bits as u64, 8)?;
                Ok(vec![Val::i64((desc * 100 + ty) as i64)])
            });
            for name in ["second", "first", "first", "second"] {
                let value = if name == "first" { 311 } else { 713 };
                assert_eq!(interp.call(name, &[]).unwrap(), [Val::i64(value)]);
            }
            assert_eq!(calls.get(), 2);
            drop(interp);
            forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O3);
            forge_ir::verify::verify_module(&m).unwrap();
        }
    }
    let one = lower(ARM64, &format!("{lookup}{first}"));
    assert_eq!(one.defined_funcs().count(), 1);
    let old = lower(ARM64, &source.replace("release, align", "seq_cst, align"));
    assert_eq!(count(&old), 2);
    assert!(old.defined_funcs().all(|(_, f)| f.insts.iter().any(|op| matches!(op, I::AtomicStore { order: AtomicOrdering::SeqCst, .. }))));
    for changed in [
        second.replace("ptr undef", "ptr @second_slot"),
        second.replace("ptr @second_slot release", "ptr @first_slot release"),
        second.replace("load ptr", "load volatile ptr"),
        second.replace("noinline ", ""),
        second.replace("linkonce_odr hidden ptr @second", "internal ptr @second"),
    ] {
        assert_eq!(count(&lower(ARM64, &format!("{lookup}{first}{changed}"))), 2);
    }
    let src = format!("{ARM64}{source}");
    let ordinary = lower_module(&parse_module(&src).unwrap(), &LowerOptions::default()).unwrap().module;
    assert_eq!(count(&ordinary), 2);
}

#[test]
fn keep_a_swift_protocol_initializer_out_of_its_result_adapter() {
    use forge_ir::InlineHint;
    let src = r#"
define swiftcc i64 @make(i64 %v) {
entry:
  %ok = icmp sgt i64 %v, 0
  br i1 %ok, label %some, label %none
some:
  %r = mul i64 %v, 19
  ret i64 %r
none:
  ret i64 -1
}
define linkonce_odr hidden swiftcc void @witness(ptr noalias sret(i64) %out, i64 %v) {
entry:
  %r = call swiftcc i64 @make(i64 %v)
  store i64 %r, ptr %out, align 8
  ret void
}
define i64 @f(i64 %v) {
entry:
  %p = alloca i64, align 8
  call swiftcc void @witness(ptr noalias sret(i64) %p, i64 %v)
  %r = load i64, ptr %p, align 8
  ret i64 %r
}
"#;
    let hint = |s: &str| {
        let m = lower(ARM64, s);
        m.decls.func(m.decls.func_by_name("make").unwrap()).inline
    };
    assert_eq!(hint(src), InlineHint::Never);
    for value in [-7, 0, 9, i64::MAX] {
        assert_eq!(run(src, &[Val::i64(value)]), Val::i64(if value > 0 { value.wrapping_mul(19) } else { -1 }));
    }
    for ordinary in [
        src.replace("linkonce_odr hidden ", ""),
        src.replace("noalias sret(i64) ", ""),
        src.replace("define swiftcc i64 @make", "define internal swiftcc i64 @make"),
        format!("{src}\ndefine i64 @other(i64 %x) {{\n  %r = call swiftcc i64 @make(i64 %x)\n  %s = mul i64 %r, 3\n  ret i64 %s\n}}\n"),
    ] {
        assert_eq!(hint(&ordinary), InlineHint::None);
    }
    assert_eq!(hint(&src.replace("@make(i64 %v) {", "@make(i64 %v) alwaysinline {")), InlineHint::Always);
}

#[test]
fn reduce_masks_of_a_broadcast_swift_integer_before_splitting_vectors() {
    // Swift can group four bytes of a six-byte discriminator this way.
    let src = r#"
declare i48 @llvm.vector.reduce.or.v4i48(<4 x i48>)
define i64 @f(i64 %input) {
entry:
  %x = trunc i64 %input to i48
  %one = insertelement <4 x i48> poison, i48 %x, i64 0
  %all = shufflevector <4 x i48> %one, <4 x i48> poison, <4 x i32> zeroinitializer
  %parts = and <4 x i48> %all, <i48 255, i48 65280, i48 16711680, i48 4278190080>
  %high = and i64 %input, -281474976710656
  %mixed = call i48 @llvm.vector.reduce.or.v4i48(<4 x i48> %parts)
  %low = zext i48 %mixed to i64
  %r = or i64 %low, %high
  ret i64 %r
}
"#;
    let overlap = src.replace("i48 4278190080", "i48 -65281");
    for x in [0, -1, 0x1234_5678_9abc_def0_i64, i64::MIN, i64::MAX, 1 << 47, 1 << 40] {
        assert_eq!(run(src, &[Val::i64(x)]), Val::i64(x & !0x0000_ffff_0000_0000));
        assert_eq!(run(&overlap, &[Val::i64(x)]), Val::i64(x));
    }
    for other in [
        src.replace("%x, i64 0", "%x, i64 1"),
        src.replace("i48 65280", "i48 poison"),
        src.replace("<4 x i32> zeroinitializer", "<4 x i32> <i32 0, i32 0, i32 1, i32 0>"),
        src.replace("  %high =", "  %used = extractelement <4 x i48> %all, i64 1\n  %high ="),
        src.replace("reduce.or", "reduce.xor"),
        src.replace("  %parts = and", "  %parts = xor"),
    ] {
        refused(&other, ReasonKind::WideVector);
    }
}

#[test]
fn keep_swift_accessors_that_supply_storage_and_an_initializer() {
    use forge_ir::InlineHint;
    let src = r#"
@a = internal global [2 x i64] [i64 4, i64 11], align 8
@b = internal global [2 x i64] [i64 0, i64 23], align 8
define internal swiftcc i64 @double(i64 %v) {
  %r = add i64 %v, %v
  ret i64 %r
}
define internal swiftcc i64 @shared(ptr %word, ptr %slot, ptr %callback) {
  %x = load i64, ptr %word, align 8
  %c = icmp eq i64 %x, 0
  br i1 %c, label %init, label %done
init:
  %y = load i64, ptr %slot, align 8
  %z = tail call swiftcc i64 %callback(i64 %y)
  ret i64 %z
done:
  ret i64 %x
}
define swiftcc i64 @first() {
  %v = tail call swiftcc i64 @shared(ptr @a, ptr getelementptr (i8, ptr @a, i64 8), ptr @double)
  ret i64 %v
}
define swiftcc i64 @second() {
  %v = tail call swiftcc i64 @shared(ptr @b, ptr getelementptr (i8, ptr @b, i64 8), ptr @double)
  ret i64 %v
}
"#;
    let shared = |m: &Module| m.decls.func(m.decls.func_by_name("shared").unwrap()).inline == InlineHint::Never;
    for target in [ARM64, X86_64] {
        let mut m = lower(target, src);
        assert!(shared(&m));
        for optimize in [false, true] {
            if optimize {
                forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O3);
                forge_ir::verify::verify_module(&m).unwrap();
            }
            for (name, value) in [("first", 4), ("second", 46)] {
                assert_eq!(Interpreter::new(&m).call(name, &[]).unwrap()[0], Val::i64(value));
            }
        }
        assert!(!shared(&lower(target, &src.replace("ptr @a, ptr getelementptr", "ptr null, ptr getelementptr"))));
        assert!(!shared(&lower(target, &src.replace("ptr %callback) {", "ptr %callback) alwaysinline {"))));
    }
}

#[test]
fn keep_a_swift_key_path_getter_with_an_indirect_result() {
    let source = r#"
define internal swiftcc i64 @west(i64 %v) {
  %r = sub i64 %v, 1
  ret i64 %r
}
define internal swiftcc i64 @east(i64 %v) {
  %r = add i64 %v, 1
  ret i64 %r
}
define internal swiftcc void @shared(ptr noalias sret(i64) %out, ptr %input, ptr %getter) {
  %v = load i64, ptr %input, align 8
  %w = call swiftcc i64 %getter(i64 %v)
  store i64 %w, ptr %out, align 8
  ret void
}
define swiftcc void @left(ptr noalias sret(i64) %out, ptr %input) {
  tail call swiftcc void @shared(ptr noalias sret(i64) %out, ptr %input, ptr @west)
  ret void
}
define swiftcc void @right(ptr noalias sret(i64) %out, ptr %input) {
  tail call swiftcc void @shared(ptr noalias sret(i64) %out, ptr %input, ptr @east)
  ret void
}
define swiftcc i64 @read(i64 %v) {
  %data = alloca i64, align 8
  %result = alloca i64, align 8
  store i64 %v, ptr %data, align 8
  call swiftcc void @left(ptr noalias sret(i64) %result, ptr %data)
  %a = load i64, ptr %result, align 8
  call swiftcc void @right(ptr noalias sret(i64) %result, ptr %data)
  %b = load i64, ptr %result, align 8
  %pair = mul i64 %a, %b
  ret i64 %pair
}
"#;
    for target in [ARM64, X86_64] {
        for (src, share) in
            [(source.to_owned(), true), (source.replace("sret(i64) ", ""), false), (source.replace("ptr %getter) {", "ptr %getter) alwaysinline {"), false)]
        {
            let mut m = lower(target, &src);
            let d = m.decls.func(m.decls.func_by_name("shared").unwrap());
            assert_eq!(d.inline == forge_ir::InlineHint::Never, share);
            for optimize in [false, true] {
                if optimize {
                    forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O3);
                    forge_ir::verify::verify_module(&m).unwrap();
                }
                for v in [0, -7, 42, i64::MAX] {
                    let result = Interpreter::new(&m).call("read", &[Val::i64(v)]).unwrap();
                    assert_eq!(result[0], Val::i64(v.wrapping_mul(v).wrapping_sub(1)));
                }
            }
        }
    }
}

#[test]
fn keep_dynamic_swift_releases_but_skip_the_immortal_empty_array() {
    let source = r#"
@_swiftEmptyArrayStorage = external global i8, align 8
declare void @swift_release(ptr) nounwind
define hidden swiftcc void @drop(i1 %skip, i1 %live, ptr %object) {
entry:
  br i1 %skip, label %done, label %check
check:
  br i1 %live, label %use, label %done
use:
  br label %done
done:
  %owner = phi ptr [ @_swiftEmptyArrayStorage, %entry ], [ @_swiftEmptyArrayStorage, %check ], [ %object, %use ]
  tail call void @swift_release(ptr %owner)
  ret void
}
"#;
    let branches = |m: &Module| forge_ir::print::module_to_string(m).matches("brif ").count();
    let mut m = lower(ARM64, source);
    assert_eq!(branches(&m), 3);
    forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O3);
    forge_ir::verify::verify_module(&m).unwrap();
    assert_eq!(forge_ir::print::module_to_string(&m).matches("call @swift_release(").count(), 1);
    assert_eq!(branches(&lower(X86_64, source)), 2);
    let plain = format!("{ARM64}{source}");
    let no_flag = parse_module(&plain).unwrap();
    assert_eq!(branches(&lower_module(&no_flag, &LowerOptions::default()).unwrap().module), 2);
    for other in [
        source.replace("swift_release", "observe"),
        source.replace("_swiftEmptyArrayStorage", "other"),
        source.replace("external global i8", "global i8 0"),
        source.replace("@_swiftEmptyArrayStorage, %entry", "%object, %entry"),
        source.replace("%object) {", "%object) optsize {"),
        source.replace("declare void @swift_release(ptr) nounwind", "define void @swift_release(ptr %x) nounwind { ret void }"),
    ] {
        assert_eq!(branches(&lower(ARM64, &other)), 2, "{other}");
    }
}

#[test]
fn keep_the_shared_front_of_a_swift_switch_in_its_dispatcher() {
    use forge_ir::InlineHint;
    let dispatcher = |count: usize| {
        let cases = (0..count).map(|i| format!("i64 {i}, label %arm{i}")).collect::<Vec<_>>().join("\n");
        let bodies = (0..count)
            .map(|i| format!("arm{i}:\n  %r{i} = tail call swiftcc i64 @visit{i}(i64 %tag, ptr swiftself %this)\n  ret i64 %r{i}"))
            .collect::<Vec<_>>()
            .join("\n");
        let declarations = (0..count).map(|i| format!("declare swiftcc i64 @visit{i}(i64, ptr swiftself)")).collect::<Vec<_>>().join("\n");
        format!(
            r#"
{declarations}
define swiftcc i64 @dispatch(i64 %tag, ptr swiftself %this) {{
entry:
  %token = icmp slt i64 %tag, 0
  br i1 %token, label %arm0, label %choose
choose:
  switch i64 %tag, label %bad [ {cases} ]
bad:
  unreachable
{bodies}
}}
"#
        )
    };
    let hint = |m: &Module| m.decls.func(m.decls.func_by_name("dispatch").unwrap()).inline;
    let source = dispatcher(64);
    assert_eq!(hint(&lower(ARM64, &source)), InlineHint::Never);
    assert_eq!(hint(&lower(X86_64, &source)), InlineHint::None);
    assert_eq!(hint(&lower(ARM64, &dispatcher(3))), InlineHint::None);
    let plain = format!("{ARM64}{source}");
    assert_eq!(hint(&lower_module(&parse_module(&plain).unwrap(), &LowerOptions::default()).unwrap().module), InlineHint::None);
    for other in [
        source.replace("label %arm0, label %choose", "label %bad, label %choose"),
        source.replace("@visit0(i64 %tag", "@visit0(i64 1"),
        source.replace("ptr swiftself %this) {", "ptr swiftself %this) optsize {"),
    ] {
        assert_eq!(hint(&lower(ARM64, &other)), InlineHint::None);
    }
    let force = source.replace("ptr swiftself %this) {", "ptr swiftself %this) alwaysinline {");
    assert_eq!(hint(&lower(ARM64, &force)), InlineHint::Always);
}

#[test]
fn string_iteration_checks_storage_and_bounds_before_reading_two_ascii_bytes() {
    let source = r#"
declare swiftcc { i64, ptr } @"$sSSySJSS5IndexVcig"(i64, i64, ptr)
declare swiftcc i64 @"$sSS5index5afterSS5IndexVAD_tF"(i64, i64, ptr)
define swiftcc { i64, ptr } @scan(i64 %bits, ptr %object, i64 %end) {
entry:
  br label %body
body:
  %i = phi i64 [ 15, %entry ], [ %next, %body ]
  %ch = call swiftcc { i64, ptr } @"$sSSySJSS5IndexVcig"(i64 %i, i64 %bits, ptr %object)
  %next = call swiftcc i64 @"$sSS5index5afterSS5IndexVAD_tF"(i64 %i, i64 %bits, ptr %object)
  %more = icmp ult i64 %next, %end
  br i1 %more, label %body, label %exit
exit:
  ret { i64, ptr } %ch
}
"#;
    let reads = |m: &Module| {
        m.bodies
            .iter()
            .flatten()
            .flat_map(|f| f.layout_insts().map(move |(_, i)| f.inst(i)))
            .filter(|i| matches!(i, forge_ir::InstData::Load { ty: forge_ir::Type::I16, offset: 32, flags, .. } if *flags == forge_ir::MemFlags::default()))
            .count()
    };
    let mut m = lower(ARM64, source);
    assert_eq!(reads(&m), 1);
    let ir = forge_ir::print::module_to_string(&m);
    assert_eq!(ir.matches("brif ").count(), 3);
    assert!(ir.contains("icmp ult"));
    assert!(ir.contains("iconst.i64 -2233785415175766016"));
    forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O3);
    forge_ir::verify::verify_module(&m).unwrap();
    let ir = forge_ir::print::module_to_string(&m);
    assert_eq!(ir.matches("call @$sSSySJSS5IndexVcig(").count(), 1);
    assert_eq!(ir.matches("call @$sSS5index5afterSS5IndexVAD_tF(").count(), 1);
    assert_eq!(reads(&lower(X86_64, source)), 0);
    let linux = ARM64.replace("e-m:o", "e-m:e").replace("arm64-apple-macosx15.0.0", "aarch64-unknown-linux-gnu");
    assert_eq!(reads(&lower(&linux, source)), 0);
    for flag in ["", "!llvm.module.flags = !{!0}\n!0 = !{i32 1, !\"Swift Version\", i32 99}\n"] {
        let ir = format!("{ARM64}{source}{flag}");
        let m = parse_module(&ir).unwrap();
        assert_eq!(reads(&lower_module(&m, &LowerOptions::default()).unwrap().module), 0);
    }
    for other in [
        source.replace("$sSSySJSS5IndexVcig", "other"),
        source.replace("call swiftcc { i64, ptr }", "call { i64, ptr }").replace("declare swiftcc { i64, ptr }", "declare { i64, ptr }"),
        source.replace("i64 %end) {", "i64 %end) optsize {"),
        source.replace("i64 %i, i64 %bits", "i64 15, i64 %bits"),
        source.replace(
            "declare swiftcc { i64, ptr } @\"$sSSySJSS5IndexVcig\"(i64, i64, ptr)",
            "define swiftcc { i64, ptr } @\"$sSSySJSS5IndexVcig\"(i64 %a, i64 %b, ptr %c) { ret { i64, ptr } zeroinitializer }",
        ),
    ] {
        assert_eq!(reads(&lower(ARM64, &other)), 0, "{other}");
    }
}

#[test]
fn guarded_swift_defaults_preserve_overrides_and_their_side_effects() {
    let source = r#"
@state = internal global i64 0
%table = type <{ [120 x i8], ptr, ptr }>
@"$s1M1VCMf" = hidden global %table <{ [120 x i8] zeroinitializer, ptr @"$s1M1VC4will", ptr @"$s1M1VC4read" }>, align 8
@"$s1M1VCN" = hidden alias i64, getelementptr inbounds (i8, ptr @"$s1M1VCMf", i64 24)
@other = hidden global %table <{ [120 x i8] zeroinitializer, ptr @overridden, ptr @answer }>, align 8
@base = internal global ptr @"$s1M1VCN"
@derived = internal global ptr getelementptr inbounds (i8, ptr @other, i64 24)

define swiftcc void @"$s1M1VC4will"(i64 %x, ptr swiftself %self) nounwind {
  ret void
}
define swiftcc { i64, i64 } @"$s1M1VC4read"(i64 %x, ptr swiftself %self) nounwind {
  ret { i64, i64 } zeroinitializer
}
define swiftcc void @overridden(i64 %x, ptr swiftself %self) nounwind {
  store i64 %x, ptr @state
  ret void
}
define swiftcc { i64, i64 } @answer(i64 %x, ptr swiftself %self) nounwind {
  %value = load i64, ptr @state
  %result = insertvalue { i64, i64 } { i64 0, i64 7 }, i64 %value, 0
  ret { i64, i64 } %result
}
define swiftcc i64 @"$s1M1VC4scan"(i64 %arg, ptr swiftself %self) {
  %class = load ptr, ptr %self, align 8
  %a = getelementptr inbounds i8, ptr %class, i64 96
  %b = getelementptr inbounds i8, ptr %class, i64 104
  %first = load ptr, ptr %a, align 8
  %second = load ptr, ptr %b, align 8
  call swiftcc void %first(i64 %arg, ptr swiftself %self)
  %pair = call swiftcc { i64, i64 } %second(i64 %arg, ptr swiftself %self)
  %lo = extractvalue { i64, i64 } %pair, 0
  %hi = extractvalue { i64, i64 } %pair, 1
  %sum = add i64 %lo, %hi
  ret i64 %sum
}
define i64 @f(i64 %x) {
  %flag = icmp eq i64 %x, 0
  %instance = select i1 %flag, ptr @base, ptr @derived
  %result = call swiftcc i64 @"$s1M1VC4scan"(i64 35, ptr swiftself %instance)
  ret i64 %result
}
"#;
    let guards = |m: &Module| forge_ir::print::module_to_string(m).matches("brif ").count();
    let mut m = lower(ARM64, source);
    assert_eq!(guards(&m), 2);
    assert_eq!(forge_ir::print::module_to_string(&m).matches("call_indirect ").count(), 2);
    for _ in 0..2 {
        for (input, expected) in [(0, 0), (1, 42)] {
            let result = Interpreter::new(&m).call("f", &[Val::i64(input)]).unwrap();
            assert_eq!(result, [Val::i64(expected)]);
        }
        forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O3);
        forge_ir::verify::verify_module(&m).unwrap();
    }
    assert_eq!(guards(&lower(X86_64, source)), 0);
    for other in [
        source.replace("1VCMf", "1VCMd"),
        source.replace("1VC4scan", "1WC4scan"),
        source.replace("ret { i64, i64 } zeroinitializer", "ret { i64, i64 } { i64 9, i64 0 }"),
        source.replacen("  ret void", "  store i64 5, ptr @state\n  ret void", 1),
        source.replacen("nounwind", "nounwind noinline", 1),
        source.replacen("define swiftcc void", "define weak swiftcc void", 1),
        source.replace("i64 %arg, ptr swiftself %self) {", "i64 %arg, ptr swiftself %self) optsize {"),
    ] {
        assert_eq!(guards(&lower(ARM64, &other)), 0, "{other}");
    }
}

#[test]
fn scoped_fixed_swift_buffers_can_be_reused_after_restore() {
    let source = r#"
declare ptr @llvm.stacksave.p0()
declare void @llvm.stackrestore.p0(ptr)
define i64 @f(i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %token = call ptr @llvm.stacksave.p0()
  %p = alloca [68 x i8], align 8
  %end = getelementptr i8, ptr %p, i64 60
  store i64 %i, ptr %end, align 4
  %x = load i64, ptr %end, align 4
  call void @llvm.stackrestore.p0(ptr %token)
  %next = add i64 %x, 1
  %again = icmp ult i64 %next, %n
  br i1 %again, label %loop, label %exit
exit:
  ret i64 %next
}
"#;
    assert_eq!(run(source, &[Val::i64(100)]), Val::i64(100));
    for broken in [
        source.replace("[68 x i8]", "[4096 x i8]"),
        source.replace("[68 x i8], align 8", "[68 x i8], align 32"),
        source.replace("  %token = call ptr @llvm.stacksave.p0()", "").replace("  call void @llvm.stackrestore.p0(ptr %token)", ""),
    ] {
        refused(&broken, ReasonKind::DynamicAlloca);
    }
}

#[test]
fn swift_restore_may_choose_the_innermost_stack_pointer_with_a_phi() {
    let source = r#"
declare ptr @llvm.stacksave.p0()
declare void @llvm.stackrestore.p0(ptr)
define i64 @f(i64 %size) {
entry:
  %outer = call ptr @llvm.stacksave.p0()
  %v = alloca i8, i64 %size, align 16
  store i64 5, ptr %v, align 8
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %join ]
  %acc = phi i64 [ 0, %entry ], [ %sum, %join ]
  %inner = call ptr @llvm.stacksave.p0()
  %p = alloca i8, i64 %size, align 16
  store i64 %i, ptr %p, align 8
  %odd = trunc i64 %i to i1
  br i1 %odd, label %left, label %right
left:
  call void @llvm.stackrestore.p0(ptr %inner)
  %other = call ptr @llvm.stacksave.p0()
  %r = alloca i8, i64 %size, align 16
  store i64 123, ptr %r, align 8
  %x = load i64, ptr %r, align 8
  br label %join
right:
  %y = load i64, ptr %p, align 8
  br label %join
join:
  %token = phi ptr [ %other, %left ], [ %inner, %right ]
  %live = phi i64 [ %x, %left ], [ %y, %right ]
  call void @llvm.stackrestore.p0(ptr %token)
  %sum = add i64 %acc, %live
  %next = add i64 %i, 1
  %again = icmp ult i64 %next, 100
  br i1 %again, label %loop, label %exit
exit:
  %last = load i64, ptr %v, align 8
  %result = add i64 %last, %sum
  call void @llvm.stackrestore.p0(ptr %outer)
  ret i64 %result
}
"#;
    for size in [8, 65, 4096] {
        assert_eq!(run(source, &[Val::i64(size)]), Val::i64(8605));
    }
    for broken in [
        source.replace("%other, %left", "%inner, %left"),
        source.replace("%inner, %right", "%outer, %right"),
        source.replace("%other, %left", "%v, %left"),
        source.replace("  %next =", "  %bad = ptrtoint ptr %token to i64\n  %next ="),
        source.replace("  call void @llvm.stackrestore.p0(ptr %token)", "  store i64 1, ptr %v\n  call void @llvm.stackrestore.p0(ptr %token)"),
    ] {
        refused(&broken, ReasonKind::DynamicAlloca);
    }
}

#[test]
fn shuffled_swift_comparison_masks_keep_both_halves_of_an_i128() {
    let list = |lanes: usize, first: usize| (first..first + lanes).map(|i| format!("i32 {i}")).collect::<Vec<_>>().join(", ");
    let indices = (0..128).map(|i| format!("i32 {}", if i < 112 { i } else { 112 + i - 16 })).collect::<Vec<_>>().join(", ");
    let source = format!(
        r#"
define i64 @f(i32 %v) {{
entry:
  %a = insertelement <112 x i32> poison, i32 %v, i64 0
  %x = shufflevector <112 x i32> %a, <112 x i32> poison, <112 x i32> zeroinitializer
  %low = icmp eq <112 x i32> %x, <{}>
  %high = icmp eq <112 x i32> %x, <{}>
  %mixed = shufflevector <112 x i1> %low, <112 x i1> %high, <128 x i32> <{indices}>
  %b = insertelement <128 x i32> poison, i32 %v, i64 0
  %y = shufflevector <128 x i32> %b, <128 x i32> poison, <128 x i32> zeroinitializer
  %extra = icmp eq <128 x i32> %y, <{}>
  %all = or <128 x i1> %mixed, %extra
  %bits = bitcast <128 x i1> %all to i128
  %lo = trunc i128 %bits to i64
  %shifted = lshr i128 %bits, 64
  %hi = trunc i128 %shifted to i64
  %scaled = mul i64 %lo, 7
  %result = add i64 %scaled, %hi
  ret i64 %result
}}
"#,
        list(112, 0),
        list(112, 16),
        list(128, 256)
    );
    for header in [ARM64, X86_64] {
        let mut m = lower(header, &source);
        for _ in 0..2 {
            for i in 0_i32..=384 {
                let one = 1u64 << (i % 64);
                let want = match i {
                    0..=63 | 256..=319 => one.wrapping_mul(7),
                    64..=127 | 320..=383 => one,
                    _ => 0,
                };
                let result = Interpreter::new(&m).call("f", &[Val::i32(i)]).unwrap();
                assert_eq!(result[0], Val::i64(want as i64), "lane {i}");
            }
            forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O3);
            forge_ir::verify::verify_module(&m).unwrap();
        }
    }
}

const SWIFT_WORD: &str = r#"
declare swiftcc void @"$ss6HasherV5_seedABSi_tcfC"(ptr noalias sret([72 x i8]), i64)
declare swiftcc void @"$ss6HasherV8_combineyySuF"(i64, ptr swiftself)
declare swiftcc i64 @"$ss6HasherV9_finalizeSiyF"(ptr swiftself)
declare void @observe(ptr)
define swiftcc i64 @f(i64 %seed, i64 %word) {
entry:
  %state = alloca [72 x i8], align 8
  call swiftcc void @"$ss6HasherV5_seedABSi_tcfC"(ptr noalias sret([72 x i8]) %state, i64 %seed)
  call swiftcc void @"$ss6HasherV8_combineyySuF"(i64 %word, ptr swiftself %state)
  %answer = call swiftcc i64 @"$ss6HasherV9_finalizeSiyF"(ptr swiftself %state)
  ret i64 %answer
}
"#;

#[test]
fn use_the_swift_word_overload_only_for_a_private_single_input() {
    let calls = |m: &Module| {
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let mut names = Vec::new();
        for &block in &f.layout {
            for &i in f.block_insts(block) {
                if let forge_ir::InstData::Call { callee, args } = *f.inst(i) {
                    let name = &m.decls.func(callee).name;
                    if name.contains("5_hash4seed") {
                        assert_eq!(f.list(args), f.block_params(f.layout[0]));
                    }
                    names.push(name.clone());
                }
            }
        }
        names
    };
    let hash = "$ss6HasherV5_hash4seed_S2i_SutFZ";
    let combine = r#"  call swiftcc void @"$ss6HasherV8_combineyySuF"(i64 %word, ptr swiftself %state)"#;
    for target in [ARM64, X86_64] {
        assert_eq!(calls(&lower(target, SWIFT_WORD)), [hash]);
        let word64 = SWIFT_WORD.replace("8_combineyySuF", "8_combineyys6UInt64VF");
        assert_eq!(calls(&lower(target, &word64)), ["$ss6HasherV5_hash4seed_S2i_s6UInt64VtFZ"]);
        let declared = format!("declare swiftcc i64 @\"{hash}\"(i64, i64)\n{SWIFT_WORD}");
        assert_eq!(calls(&lower(target, &declared)), [hash]);
        let twice = SWIFT_WORD.replace(combine, &format!("{combine}\n{combine}"));
        let escaped = SWIFT_WORD.replace("  ret i64", "  call void @observe(ptr %state)\n  ret i64");
        let alias = SWIFT_WORD.replace("  ret i64", "  %ptr = getelementptr i8, ptr %state, i64 1\n  call void @observe(ptr %ptr)\n  ret i64");
        let defined = SWIFT_WORD.replace(
            r#"declare swiftcc void @"$ss6HasherV8_combineyySuF"(i64, ptr swiftself)"#,
            r#"define swiftcc void @"$ss6HasherV8_combineyySuF"(i64, ptr swiftself) { ret void }"#,
        );
        for body in [
            twice,
            escaped,
            alias,
            defined,
            SWIFT_WORD.replace("ptr swiftself", "ptr"),
            SWIFT_WORD.replace("8_combineyySuF", "8_other"),
            declared.replace("declare swiftcc i64", "declare extern_weak swiftcc i64"),
            format!("declare swiftcc i32 @\"{hash}\"(i32)\n{SWIFT_WORD}"),
            SWIFT_WORD.replace("  %answer =", "  call void @observe(ptr %state)\n  %answer ="),
        ] {
            let actual = calls(&lower(target, &body));
            assert!(actual.len() >= 3 && !actual.iter().any(|name| name == hash), "{body}\n{actual:?}");
        }
    }
}

#[test]
fn materialize_the_swift_array_base_before_an_arm_indexed_loop() {
    let source = r#"
@storage = internal global [8 x i64] [i64 101, i64 102, i64 103, i64 104, i64 1, i64 3, i64 9, i64 27]
define swiftcc i64 @f(i64 %n) {
entry:
  %base = getelementptr i8, ptr @storage, i64 32
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %acc = phi i64 [ 0, %entry ], [ %total, %loop ]
  %p = getelementptr i64, ptr %base, i64 %i
  %x = load i64, ptr %p, align 8
  %total = add i64 %acc, %x
  %next = add i64 %i, 1
  %more = icmp slt i64 %next, %n
  br i1 %more, label %loop, label %exit
exit:
  ret i64 %total
}
"#;
    for (header, attrs, offset) in [(ARM64, "", 0), (X86_64, "", 32), (ARM64, "optsize", 32), (ARM64, "minsize", 32)] {
        let text = source.replace("%n) {", &format!("%n) {attrs} {{"));
        let m = lower(header, &text);
        for (len, sum) in [(1, 1), (2, 4), (3, 13), (4, 40)] {
            let got = Interpreter::new(&m).call("f", &[Val::i64(len)]).unwrap();
            assert_eq!(got, [Val::i64(sum)]);
        }
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let loads = f.insts.iter().filter_map(|i| match i {
            forge_ir::InstData::Load { offset, .. } => Some(*offset),
            _ => None,
        });
        assert_eq!(loads.collect::<Vec<_>>(), [offset]);
    }
}
