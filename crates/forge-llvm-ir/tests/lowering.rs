//! Lowering of LLVM IR snippets: every accepted module must verify, the
//! results are checked with the interpreter, and every construct outside the
//! supported subset must be refused with its own reason.

use forge_interp::{Interpreter, Val};
use forge_ir::{ArgExt, ArgPurpose, DataKind, InstData, Linkage, MemFlags, Module, Type};
use forge_llvm_ir::ast::Constant;
use forge_llvm_ir::{LowerError, LowerOptions, Lowered, ReasonKind, lower_module, parse_module};

mod x86_model;

#[test]
fn annotated_bit_operations_keep_the_bmi2_requirement() {
    for op in ["pext", "pdep"] {
        for bits in [32, 64] {
            let body = format!(r#"
                declare i{bits} @llvm.{op}.i{bits}(i{bits}, i{bits})
                define i{bits} @f(i{bits} %x, i{bits} %mask) "target-features"="+bmi2" {{
                    %v = call i{bits} @llvm.{op}.i{bits}(i{bits} %x, /* mask */ i{bits} %mask)
                    ret i{bits} %v
                }}
            "#);
            let generic = lower_for(LINUX_X86, &body);
            let old = lower_for(LINUX_X86, &body.replace(&format!("llvm.{op}.i"), &format!("llvm.x86.bmi.{op}.")));
            assert_eq!(forge_ir::print::module_to_string(&generic), forge_ir::print::module_to_string(&old));
            assert!(try_lower(LINUX_X86, &body.replace("+bmi2", "-bmi2")).is_err());
        }
    }
    assert!(parse_module("/* unfinished").is_err());
}

#[test]
fn large_text_units_preserve_calls_aliases_and_object_bytes() {
    let src = format!(
        "{LINUX_X86};{}\n{}",
        "}".repeat(1 << 20),
        r#"
        define i64 @f(i64 %n, i64 %alias) {
            %a = alloca i64, align 8
            %b = alloca i64, align 8
            store i64 %n, ptr %a
            store i64 123, ptr %b
            %same = icmp ne i64 %alias, 0
            %q = select i1 %same, ptr %a, ptr %b
            %r = call i64 @write_read(ptr %a, ptr %q)
            ret i64 %r
        }
        declare void @unused()
        define internal i64 @write_read(ptr %p, ptr %q) {
            %n = load i64, ptr %p
            %x = mul i64 %n, -5
            store i64 %x, ptr %q
            %y = load i64, ptr %p
            %r = add i64 %y, -1
            ret i64 %r
        }
        "#,
    );
    let opts = LowerOptions::default();
    let full = lower_module(&parse_module(&src).unwrap(), &opts).unwrap();
    let small = forge_llvm_ir::lower_text(&src, &opts).unwrap();
    forge_ir::verify::verify_module(&small.module).unwrap();
    for n in [i64::MIN, -1, 0, 29, i64::MAX] {
        for alias in [0, 1] {
            let args = [Val::i64(n), Val::i64(alias)];
            let result = Interpreter::new(&small.module).call("f", &args).unwrap();
            let value = if alias == 0 { n } else { n.wrapping_mul(-5) };
            assert_eq!(result[0], Val::i64(value.wrapping_sub(1)));
        }
    }
    let compile = |l: Lowered| {
        let opts = forge::CompileOptions {
            triple: l.triple,
            opt_level: forge::OptLevel::O2,
            ..Default::default()
        };
        forge::compile_module(l.module, &opts).unwrap()
    };
    assert_eq!(compile(small), compile(full));
}

#[test]
fn compact_call_lists_keep_index_order_and_last_argument() {
    let body = r#"
        define i32 @read(ptr %p, i32 %a, i32 %b, i32 %c, i32 %d) {
            %v = load i32, ptr %p
            %w = sub i32 %v, %a
            %x = mul i32 %w, %b
            %y = add i32 %x, %c
            %z = xor i32 %y, %d
            ret i32 %z
        }
        define i32 @f(i32 %n) {
            %buf = alloca [3 x [2 x i32]], align 4
            %p = getelementptr i32, ptr %buf, i64 5
            store i32 %n, ptr %p
            br label %tail
        tail:
            %q = getelementptr [3 x [2 x i32]], ptr %buf, i64 0, i64 2, i64 1
            %r = call i32 @read(ptr nonnull align 4 %q, i32 3, i32 7, i32 11, i32 -37)
            ret i32 %r
        }
    "#;
    for n in [i32::MIN, -1, 0, 3, i32::MAX] {
        let expected = n.wrapping_sub(3).wrapping_mul(7).wrapping_add(11) ^ -37;
        assert_eq!(run(body, &[Val::i32(n)]), Val::i32(expected));
    }
}

const DARWIN: &str = "target datalayout = \"e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-n32:64-S128-Fn32\"\n\
                      target triple = \"arm64-apple-macosx15.0.0\"\n";
const DARWIN_X86: &str = "target datalayout = \"e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128\"\n\
                          target triple = \"x86_64-apple-macosx12.0.0\"\n";
const LINUX_X86: &str = "target datalayout = \"e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128\"\n\
                         target triple = \"x86_64-unknown-linux-gnu\"\n";
const LINUX_ARM: &str = "target datalayout = \"e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128-Fn32\"\n\
                         target triple = \"aarch64-unknown-linux-gnu\"\n";

fn try_lower(header: &str, body: &str) -> Result<Lowered, LowerError> {
    let src = format!("{header}{body}");
    let m = parse_module(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    lower_module(&m, &LowerOptions::default())
}

fn lower_for(header: &str, body: &str) -> Module {
    let l = try_lower(header, body).unwrap_or_else(|e| panic!("{e}\n{body}"));
    let text = forge_ir::print::module_to_string(&l.module);
    forge_ir::verify::verify_module(&l.module).unwrap_or_else(|e| panic!("{e}\n{body}\n{text}"));
    l.module
}

fn lower(body: &str) -> Module {
    lower_for(DARWIN, body)
}

/// Lowers for both architectures, runs `f` on `args` before and after
/// optimization, and returns its result.
#[track_caller]
fn run(body: &str, args: &[Val]) -> Val {
    let mut results = Vec::new();
    for header in [DARWIN, LINUX_X86] {
        let mut m = lower_for(header, body);
        for _ in 0..2 {
            let r = Interpreter::new(&m).call("f", args).unwrap_or_else(|e| panic!("{e:?}\n{}", forge_ir::print::module_to_string(&m)));
            results.push(r[0]);
            forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O2);
        }
    }
    assert!(results.windows(2).all(|w| w[0] == w[1]), "{results:?}\n{body}");
    results[0]
}

/// [`run`] on one target, which must verify after each pass too.
#[track_caller]
fn run_on(header: &str, body: &str, args: &[Val]) -> Val {
    let mut m = lower_for(header, body);
    let before = Interpreter::new(&m).call("f", args).unwrap()[0];
    forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O2);
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{body}"));
    assert_eq!(Interpreter::new(&m).call("f", args).unwrap()[0], before, "{body}");
    before
}

fn insts(m: &Module) -> Vec<InstData> {
    m.defined_funcs().flat_map(|(_, f)| f.layout_insts().map(|(_, i)| *f.inst(i)).collect::<Vec<_>>()).collect()
}

/// Number of stack slots.
fn slots(m: &Module) -> usize {
    m.defined_funcs().map(|(_, f)| f.slots.len()).sum()
}

/// `f(a, b)` with the body `%r = <op> <ty> %a, %b`.
#[track_caller]
fn bin(op: &str, ty: &str, a: Val, b: Val) -> Val {
    run(&format!("define {ty} @f({ty} %a, {ty} %b) {{\n  %r = {op} {ty} %a, %b\n  ret {ty} %r\n}}\n"), &[a, b])
}

#[test]
fn module_flags_and_decls() {
    let m = lower(
        "@g = global i32 7, align 4\n\
         @c = private unnamed_addr constant [3 x i8] c\"ab\\00\", align 1\n\
         @z = internal global [40 x i32] zeroinitializer, align 16\n\
         @t = thread_local global i32 3, align 4\n\
         @p = global ptr getelementptr inbounds (i8, ptr @g, i64 2), align 8\n\
         @fp = constant ptr @f, align 8\n\
         @h = hidden global i8 1\n\
         @w = weak global i8 1\n\
         @e = external global i64\n\
         @alias = alias i32, ptr @g\n\
         @llvm.used = appending global [1 x ptr] [ptr @z], section \"llvm.metadata\"\n\
         @_ZN1aE = internal global i32 5\n\
         define internal void @_Rlocal() nounwind { ret void }\n\
         define available_externally i32 @ext() nounwind { ret i32 1 }\n\
         define void @f() nounwind {\n  call void @_Rlocal()\n  ret void\n}\n",
    );
    let d = &m.decls;
    assert!(!d.unwind && d.unreachable_traps && !d.no_trap_after_noreturn && d.commute_float_nans && d.aarch64 && !d.x86_64);
    let data = |n: &str| &d.datas[d.data_by_name(n).unwrap_or_else(|| panic!("{n}")).index()];
    assert_eq!((data("g").linkage, data("g").kind, data("g").bytes.as_slice()), (Linkage::Export, DataKind::Writable, &[7, 0, 0, 0][..]));
    assert_eq!((data("z").linkage, data("z").kind, data("z").align), (Linkage::Local, DataKind::Zeroed, 16));
    assert_eq!((data("h").linkage, data("w").linkage, data("e").linkage), (Linkage::Hidden, Linkage::Weak, Linkage::Import));
    assert!(data("z").used);
    assert_eq!(data("t").kind, DataKind::ThreadLocal);
    let p = data("p");
    assert_eq!((p.relocs.len(), p.relocs[0].offset, p.relocs[0].addend), (1, 0, 2));
    assert_eq!(data("fp").relocs[0].target, forge_ir::Symbol::Func(d.func_by_name("f").unwrap()));
    assert_eq!(d.data_aliases.len(), 1);
    // C locals that look like Rust symbols are renamed.
    assert!(d.data_by_name("__forge_c._ZN1aE").is_some() && d.func_by_name("__forge_c._Rlocal").is_some());
    assert!(d.data_by_name("_ZN1aE").is_none() && d.func_by_name("_Rlocal").is_none());
    // The optimizer may read it; the object never defines it.
    let ext = &d.funcs[d.func_by_name("ext").unwrap().index()];
    assert_eq!(ext.linkage, Linkage::AvailableExternally);
    assert!(m.body(d.func_by_name("ext").unwrap()).is_some());
}

/// zig names what it exports with aliases of private objects: one symbol, under
/// the exported name, and a weak one is never read through its private name
/// (the linker defines `_mh_execute_header` itself).
#[test]
fn exported_aliases_are_the_object() {
    let m = lower(
        "@kernel.counter = internal unnamed_addr global i32 7, align 4\n\
         @kernel.table = internal constant [2 x ptr] [ptr @counter, ptr @header], align 8\n\
         @c.dummy = internal unnamed_addr constant i32 5, align 4\n\
         @c.both = internal constant i32 6, align 4\n\
         @counter = alias i32, ptr @kernel.counter\n\
         @near = internal alias i32, ptr @kernel.counter\n\
         @header = weak_odr alias i32, ptr @c.dummy\n\
         @both = weak_odr alias i32, ptr @c.both\n\
         define ptr @f() {\n  ret ptr @header\n}\n\
         define ptr @g() {\n  ret ptr @c.both\n}\n\
         define ptr @h() {\n  ret ptr @both\n}\n\
         define ptr @t() {\n  ret ptr @kernel.table\n}\n\
         define i32 @n() {\n  %v = load i32, ptr @near, align 4\n  ret i32 %v\n}\n",
    );
    let d = &m.decls;
    let id = |n: &str| d.data_by_name(n).unwrap_or_else(|| panic!("{n}"));
    let data = |n: &str| &d.datas[id(n).index()];
    assert_eq!((data("counter").linkage, data("counter").bytes.as_slice()), (Linkage::Export, &[7, 0, 0, 0][..]));
    assert_eq!((data("header").linkage, data("header").bytes.as_slice()), (Linkage::WeakOdr, &[5, 0, 0, 0][..]));
    assert!(d.data_by_name("kernel.counter").is_none() && d.data_by_name("near").is_none());
    assert_eq!(d.datas.iter().filter(|d| d.bytes == [5, 0, 0, 0]).count(), 1);
    let table: Vec<_> = data("kernel.table").relocs.iter().map(|r| r.target).collect();
    assert_eq!(table, [forge_ir::Symbol::Data(id("counter")), forge_ir::Symbol::Data(id("header"))]);
    // Both names of `@c.both` are used: the alias stays one.
    assert_eq!(d.data_aliases.iter().map(|a| a.name.as_str()).collect::<Vec<_>>(), ["both"]);
    assert_eq!(data("both").linkage, Linkage::Import);
    let reads = |f: &str, n: &str| {
        let mut found = false;
        m.body(d.func_by_name(f).unwrap()).unwrap().for_each_symbol(|s| found |= s == forge_ir::Symbol::Data(id(n)));
        assert!(found, "{f} does not read {n}");
    };
    for (f, n) in [("f", "header"), ("g", "c.both"), ("h", "both"), ("n", "counter")] {
        reads(f, n);
    }
}

/// Zig's own LLVM IR (`zig build-obj --verbose-llvm-ir`): its macOS triple
/// ends with the `unknown` environment, an exported function is an alias of
/// an internal one, and the printer leaves out the comma before
/// `!unpredictable`.
#[test]
fn zig_ir() {
    let header = "target datalayout = \"e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-n32:64-S128-Fn32\"\n\
                  target triple = \"aarch64-apple-macosx15.0.0-unknown\"\n";
    let body = "@f = alias i32 (i32), ptr @root.f\n\
        define internal i32 @root.f(i32 %0) unnamed_addr align 4 {\n\
        Entry:\n  %1 = icmp ult i32 %0, 40\n  br i1 %1, label %Then, label %Else!unpredictable !{}, !dbg !1\n\
        Then:\n  %2 = call fastcc i32 @root.pick(i32 %0)\n  ret i32 %2\n\
        Else:\n  ret i32 0\n}\n\
        define internal fastcc i32 @root.pick(i32 %0) unnamed_addr align 4 {\n\
        Entry:\n  switch i32 %0, label %Default [\n    i32 1, label %One\n  ]!unpredictable !{}\n\
        One:\n  ret i32 7\n\
        Default:\n  %1 = trunc i32 %0 to i5\n  %2 = zext i5 %1 to i32\n  ret i32 %2\n}\n\
        !1 = !DILocation(line: 1, column: 1, scope: null)\n";
    let l = try_lower(header, body).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!((l.triple.as_str(), l.defined_globals.as_slice()), ("aarch64-apple-macosx15.0.0", &["f".to_string()][..]));
    forge_ir::verify::verify_module(&l.module).unwrap();
    for (arg, want) in [(1, 7), (3, 3), (33, 1), (40, 0)] {
        assert_eq!(Interpreter::new(&l.module).call("f", &[Val::i32(arg)]).unwrap()[0], Val::i32(want), "f({arg})");
    }
}

/// Swift inserts into a full vector, Zig into a one-lane vector. Both
/// broadcast the scalar using a shuffle.
#[test]
fn shuffles_of_an_inserted_lane_are_splats() {
    for (lanes, inserted, left, right, mask) in [
        (1, 0, "%v", "poison", "zeroinitializer"),
        (4, 0, "%v", "poison", "zeroinitializer"),
        (4, 2, "%v", "poison", "splat (i32 2)"),
        (4, 2, "poison", "%v", "<i32 6, i32 6, i32 6, i32 6>"),
    ] {
        let body = format!(
            "define i32 @f(i32 %x) {{\n\
            %v = insertelement <{lanes} x i32> poison, i32 %x, i64 {inserted}\n\
            %s = shufflevector <{lanes} x i32> {left}, <{lanes} x i32> {right}, <4 x i32> {mask}\n\
            %r = extractelement <4 x i32> %s, i64 3\n\
            ret i32 %r\n}}\n"
        );
        assert_eq!(run(&body, &[Val::i32(-123)]), Val::i32(-123));
        let code = insts(&lower(&body));
        assert!(code.iter().any(|i| matches!(i, InstData::Splat { .. })), "{body}");
        assert!(!code.iter().any(|i| matches!(i, InstData::Shuffle { .. })), "{body}");
    }

    // Only the lane actually inserted can bypass the original vector.
    for mask in ["splat (i32 1)", "<i32 2, i32 2, i32 2, i32 1>"] {
        let body = format!(
            "define i32 @f(i32 %x) {{\n\
            %v = insertelement <4 x i32> zeroinitializer, i32 %x, i64 2\n\
            %s = shufflevector <4 x i32> %v, <4 x i32> poison, <4 x i32> {mask}\n\
            %r = extractelement <4 x i32> %s, i64 3\n\
            ret i32 %r\n}}\n"
        );
        assert_eq!(run(&body, &[Val::i32(-123)]), Val::i32(0));
    }
}

/// Swift builds a vector from the shifted words, masks three lanes and
/// takes the high byte by itself. Each chosen lane is a zero-extended byte.
#[test]
fn shuffles_of_masked_words_can_extract_bytes_directly() {
    let snippet = "\
        %a = lshr i32 %x, 8\n\
        %b = lshr i32 %x, 16\n\
        %v = insertelement <4 x i32> poison, i32 %x, i64 0\n\
        %w = insertelement <4 x i32> %v, i32 %a, i64 1\n\
        %z = insertelement <4 x i32> %w, i32 %b, i64 2\n\
        %u = shufflevector <4 x i32> %z, <4 x i32> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 0>\n\
        %lo = and <4 x i32> %u, <i32 255, i32 255, i32 255, i32 poison>\n\
        %hi = lshr <4 x i32> %u, <i32 255, i32 255, i32 255, i32 24>\n\
        %vec = shufflevector <4 x i32> %lo, <4 x i32> %hi, <4 x i32> <i32 0, i32 1, i32 2, i32 7>\n";
    let check = |code: &str, lane: usize, expected: i32, folded: bool| {
        let body = format!("define i32 @f(i32 %x, i32 %y) {{\n{code}%r = extractelement <4 x i32> %vec, i64 {lane}\nret i32 %r\n}}\n");
        let ir = insts(&lower(&body));
        let widened = ir.iter().any(|i| matches!(i, InstData::Shuffle { idx, .. } if idx.as_chunks::<4>().0.iter().all(|c| c[0] < 4 && c[1..] == [16; 3])));
        assert_eq!(widened, folded, "{body}");
        assert_eq!(run(&body, &[Val::i32(0xf39275ae_u32 as i32), Val::i32(0x6543210)]), Val::i32(expected), "{body}");
    };
    for (lane, byte) in [0xae, 0x75, 0x92, 0xf3].into_iter().enumerate() {
        check(snippet, lane, byte, true);
    }
    let reordered = snippet.replace("i32 2, i32 7>", "i32 7, i32 2>");
    check(&reordered, 2, 0xf3, true);
    check(&reordered, 3, 0x92, true);
    // A different source word, a wider field or a shift not on a byte
    // boundary must preserve the original operations.
    check(&snippet.replace("%x, 16", "%y, 16"), 2, 0x54, false);
    check(&snippet.replace("255, i32 poison", "511, i32 poison"), 2, 0x192, false);
    check(&snippet.replace("i32 24>", "i32 23>"), 3, 0x1e7, false);
    check(&snippet.replace("%x, 8", "%x, 9"), 1, 0x3a, false);
}

/// What Zig writes for its vectors: `@splat` of a byte through a `<1 x i8>`,
/// and `std.simd.firstTrue` and `countTrues`, which take a `<N x i1>` and
/// reduce `<N x iK>` lanes narrower than a byte.
#[test]
fn zig_vectors() {
    let body = "@s = private constant [16 x i8] c\"zig and forge ok\"\n\
        define i32 @f(i8 %b) {\n\
        %v = insertelement <1 x i8> poison, i8 %b, i32 0\n\
        %s = shufflevector <1 x i8> %v, <1 x i8> poison, <16 x i32> zeroinitializer\n\
        %x = load <16 x i8>, ptr @s, align 1\n\
        %m = icmp eq <16 x i8> %x, %s\n\
        %any = call i1 @llvm.vector.reduce.or.v16i1(<16 x i1> %m)\n\
        br i1 %any, label %found, label %none\n\
        found:\n\
        %first = call fastcc i32 @first(<16 x i1> %m)\n\
        %count = call fastcc i5 @count(<16 x i1> %m)\n\
        %c = zext i5 %count to i32\n\
        %hi = shl i32 %c, 8\n\
        %r = or i32 %first, %hi\n\
        ret i32 %r\n\
        none:\n\
        ret i32 -1\n\
        }\n\
        define internal fastcc i32 @first(<16 x i1> %m) {\n\
        %i = select <16 x i1> %m, <16 x i4> <i4 0, i4 1, i4 2, i4 3, i4 4, i4 5, i4 6, i4 7, i4 -8, i4 -7, i4 -6, i4 -5, i4 -4, i4 -3, i4 -2, i4 -1>, <16 x i4> <i4 -1, i4 -1, i4 -1, i4 -1, i4 -1, i4 -1, i4 -1, i4 -1, i4 -1, i4 -1, i4 -1, i4 -1, i4 -1, i4 -1, i4 -1, i4 -1>\n\
        %u = call i4 @llvm.vector.reduce.umin.v16i4(<16 x i4> %i)\n\
        %r = zext i4 %u to i32\n\
        ret i32 %r\n\
        }\n\
        define internal fastcc i5 @count(<16 x i1> %m) {\n\
        %ones = select <16 x i1> %m, <16 x i5> splat (i5 1), <16 x i5> zeroinitializer\n\
        %n = call i5 @llvm.vector.reduce.add.v16i5(<16 x i5> %ones)\n\
        ret i5 %n\n\
        }\n\
        declare i1 @llvm.vector.reduce.or.v16i1(<16 x i1>)\n\
        declare i4 @llvm.vector.reduce.umin.v16i4(<16 x i4>)\n\
        declare i5 @llvm.vector.reduce.add.v16i5(<16 x i5>)\n";
    let arm = lower_for(DARWIN, body);
    assert!(!insts(&arm).iter().any(|i| matches!(i, InstData::VBitmask { .. })));
    let m = lower(body);
    // `o` first at 9, two of them; `z` at 0; no `#`.
    assert_eq!(Interpreter::new(&m).call("f", &[Val::i8(b'o' as i8)]).unwrap()[0], Val::i32(9 | 2 << 8));
    assert_eq!(Interpreter::new(&m).call("f", &[Val::i8(b'z' as i8)]).unwrap()[0], Val::i32(1 << 8));
    assert_eq!(Interpreter::new(&m).call("f", &[Val::i8(b'#' as i8)]).unwrap()[0], Val::i32(-1));
    // Another module's code could call these: not with this convention.
    let public = body.replace("define internal fastcc i32 @first", "define fastcc i32 @first");
    let e = try_lower(DARWIN, &public).unwrap_err();
    assert_eq!(e.reason().map(|r| r.kind), Some(ReasonKind::VectorMask), "{e}");
    // Nor through an alias that names them outside the module.
    let any = "define internal fastcc i1 @any(<4 x i1> %m) {\n\
        %r = call i1 @llvm.vector.reduce.or.v4i1(<4 x i1> %m)\n\
        ret i1 %r\n\
        }\n\
        declare i1 @llvm.vector.reduce.or.v4i1(<4 x i1>)\n";
    for header in [DARWIN, LINUX_ARM] {
        try_lower(header, any).unwrap_or_else(|e| panic!("{e}"));
        let local = format!("{any}@any_here = internal alias i1 (<4 x i1>), ptr @any\n");
        try_lower(header, &local).unwrap_or_else(|e| panic!("{e}"));
        let aliased = format!("{any}@any_alias = alias i1 (<4 x i1>), ptr @any\n");
        let e = try_lower(header, &aliased).unwrap_err();
        assert_eq!(e.reason().map(|r| r.kind), Some(ReasonKind::VectorMask), "{e}");
    }
    // A narrow lane is only read by a select and a reduction.
    let stored = body.replace("%u = call i4", "store <16 x i4> %i, ptr null\n        %u = call i4");
    assert!(try_lower(DARWIN, &stored).is_err());
}

/// Clang marks `nounwind` every function it compiles without `-fexceptions`.
/// The others let through what the functions they call throw.
#[test]
fn what_clang_does_not_mark_may_unwind() {
    for (attr, unwinds) in [("", true), ("nounwind", false)] {
        let body = format!(
            "declare void @other()\ndeclare void @never() nounwind\ndefine void @f(ptr %callback) {attr} {{\n  call void %callback()\n  call void @other()\n  call void @never()\n  ret void\n}}\n"
        );
        let m = lower(&body);
        let nounwind = ["f", "other", "never"].map(|n| m.decls.funcs[m.decls.func_by_name(n).unwrap().index()].nounwind);
        assert_eq!((m.decls.unwind, nounwind), (unwinds, [!unwinds, false, true]), "{attr:?}");
        // The unwinder needs `f`'s unwind table then, `uwtable` or not.
        assert_eq!(try_lower(DARWIN, &body).unwrap().unwind_tables, unwinds, "{attr:?}");
    }
}

#[test]
fn constructors_and_defined_symbols() {
    let with_priority = |p: u32| {
        format!(
            "@llvm.global_ctors = appending global [2 x {{ i32, ptr, ptr }}] [{{ i32, ptr, ptr }} {{ i32 65535, ptr @a, ptr null }}, \
             {{ i32, ptr, ptr }} {{ i32 {p}, ptr @b, ptr null }}]\n\
             define internal void @a() {{ ret void }}\ndefine internal void @b() {{ ret void }}\ndefine void @f() {{ ret void }}\n"
        )
    };
    let l = try_lower(DARWIN, &with_priority(65535)).unwrap();
    assert_eq!(l.defined_globals, ["f"]);
    let d = &l.module.decls;
    let init: Vec<_> = d.datas.iter().filter(|d| d.kind == DataKind::MachOInitFuncs).collect();
    let order: Vec<_> = init.iter().flat_map(|i| i.relocs.iter().map(|r| r.target)).collect();
    let func = |n: &str| forge_ir::Symbol::Func(d.func_by_name(n).unwrap());
    assert_eq!(order, [func("a"), func("b")]);

    // Mach-O runs constructors in the order of the section: by priority.
    let l = try_lower(DARWIN, &with_priority(101)).unwrap();
    let d = &l.module.decls;
    let init = d.datas.iter().filter(|d| d.kind == DataKind::MachOInitFuncs);
    let order: Vec<_> = init.flat_map(|i| i.relocs.iter().map(|r| r.target)).collect();
    assert_eq!(order, ["b", "a"].map(|n| forge_ir::Symbol::Func(d.func_by_name(n).unwrap())));
    let l = try_lower(LINUX_X86, &with_priority(101)).unwrap();
    let sections: Vec<_> = l.module.decls.datas.iter().filter_map(|d| d.section.clone()).collect();
    assert!(sections.iter().any(|s| s.contains(".init_array.00101")) && sections.iter().any(|s| s.contains(".init_array")), "{sections:?}");
}

#[test]
fn defined_symbols_are_those_of_the_source() {
    let l = try_lower(
        LINUX_X86,
        "$w = comdat any\n\
         @data = global i32 1\n\
         @zero = constant i32 0\n\
         @hid = hidden global i8 1\n\
         @weak = weak global i8 1\n\
         @mine = internal global i32 2\n\
         @.str = private unnamed_addr constant [2 x i8] c\"a\\00\"\n\
         @away = external global i64\n\
         @maybe = extern_weak global i64\n\
         @copy = available_externally global i32 3\n\
         @alias = alias i32, ptr @data\n\
         @mine2 = internal alias i32, ptr @data\n\
         @llvm.compiler.used = appending global [1 x ptr] [ptr @mine], section \"llvm.metadata\"\n\
         define void @f() { ret void }\n\
         define hidden void @g() { ret void }\n\
         define linkonce_odr void @w() comdat { ret void }\n\
         define internal void @s() { ret void }\n\
         define available_externally void @ext() { ret void }\n\
         define void @\"\\01exact\"() { ret void }\n\
         declare void @puts()\n",
    )
    .unwrap();
    assert_eq!(l.defined_globals, ["\u{1}exact", "alias", "data", "f", "g", "hid", "weak", "zero"]);
    // An object without a use of it may leave it out.
    assert_eq!(l.discardable_globals, ["w"]);
}

/// `alwaysinline available_externally` bodies are called through a private
/// copy; other `available_externally` bodies keep their linkage (see
/// `available_externally_bodies`).
#[test]
fn inline_only_definitions() {
    let m = lower(
        "define available_externally i32 @must(i32 %a) alwaysinline {\n  %r = add i32 %a, 1\n  ret i32 %r\n}\n\
         define i32 @f(i32 %a) {\n  %r = call i32 @must(i32 %a)\n  ret i32 %r\n}\n\
         define ptr @addr() {\n  ret ptr @must\n}\n",
    );
    let d = &m.decls;
    let (copy, import) = (d.func_by_name("__forge_c.inline.must").unwrap(), d.func_by_name("must").unwrap());
    assert_eq!((d.funcs[copy.index()].linkage, d.funcs[import.index()].linkage), (Linkage::Local, Linkage::Import));
    assert_eq!(Interpreter::new(&m).call("f", &[Val::i32(4)]).unwrap(), [Val::i32(5)]);
    assert!(insts(&m).iter().any(|i| matches!(i, InstData::SymbolAddr { sym, .. } if *sym == forge_ir::Symbol::Func(import))));
}

#[test]
fn integer_arithmetic() {
    let i = Val::i32;
    assert_eq!(bin("add nsw", "i32", i(5), i(-7)), i(-2));
    assert_eq!(bin("sub", "i32", i(5), i(-7)), i(12));
    assert_eq!(bin("mul", "i64", Val::i64(-3), Val::i64(1 << 40)), Val::i64(-3 << 40));
    assert_eq!(bin("sdiv", "i32", i(-7), i(2)), i(-3));
    assert_eq!(bin("udiv", "i32", i(-7), i(2)), i(0x7fff_fffc));
    assert_eq!(bin("srem", "i32", i(-7), i(2)), i(-1));
    assert_eq!(bin("urem", "i16", Val::i16(-1), Val::i16(10)), Val::i16(5));
    assert_eq!(bin("and", "i8", Val::i8(0x3c), Val::i8(0x0f)), Val::i8(0x0c));
    assert_eq!(bin("or disjoint", "i8", Val::i8(0x30), Val::i8(0x0f)), Val::i8(0x3f));
    assert_eq!(bin("xor", "i128", Val::i128(-1), Val::i128(1)), Val::i128(-2));
    assert_eq!(bin("shl", "i32", i(3), i(4)), i(48));
    assert_eq!(bin("lshr", "i32", i(-16), i(2)), i(0x3fff_fffc));
    assert_eq!(bin("ashr exact", "i32", i(-16), i(2)), i(-4));
}

#[test]
fn exact_pointer_differences() {
    for (op, divisor, value, expected, shift) in [
        ("sdiv exact", 8, -24, -3, true),
        ("sdiv exact", 8, 24, 3, true),
        ("sdiv", 8, -25, -3, false),
        ("sdiv exact", -8, 24, -3, false),
        ("sdiv exact", 12, -24, -2, true),
        ("sdiv exact", 7, 21, 3, true),
        ("sdiv", 12, -25, -2, false),
    ] {
        let body = format!("define i64 @f(i64 %x) {{ %r = {op} i64 %x, {divisor}\nret i64 %r }}");
        assert_eq!(run(&body, &[Val::i64(value)]), Val::i64(expected));
        let shifted = insts(&lower(&body)).iter().any(|i| matches!(i, InstData::Binary { op: forge_ir::BinaryOp::Sshr, .. }));
        assert_eq!(shifted, shift, "{body}");
    }
    // The size of any structure, and distances as far as they go.
    for divisor in [3, 5, 24, 40, 48, 56, 152, 641, 0x7fff_ffff, (1 << 62) + 1, i64::MAX] {
        let body = format!("define i64 @f(i64 %x) {{ %r = sdiv exact i64 %x, {divisor}\nret i64 %r }}");
        for quotient in [0, 1, -1, 12_345, -12_345, i64::MAX / divisor, i64::MIN / divisor] {
            // A wrapped product need not divide exactly, and would give the
            // instruction a poison result. Always include both valid extremes.
            if let Some(dividend) = quotient.checked_mul(divisor) {
                assert_eq!(run(&body, &[Val::i64(dividend)]), Val::i64(quotient), "{quotient} * {divisor}");
            }
        }
    }
}

/// A count of zeros whose operand is not zero, for which x86-64 needs no test.
#[test]
fn counts_of_zeros_that_are_never_of_zero() {
    let nonnull = |header: &str, op: &str, ty: &str, poison: bool| {
        let body = format!("define {ty} @f({ty} %x) {{\n  %r = call {ty} @llvm.{op}.{ty}({ty} %x, i1 {poison})\n  ret {ty} %r\n}}\ndeclare {ty} @llvm.{op}.{ty}({ty}, i1)\n");
        let has = insts(&lower_for(header, &body)).iter().any(|i| matches!(i, InstData::Unary { op: forge_ir::UnaryOp::NonNull, .. }));
        (has, body)
    };
    for op in ["ctlz", "cttz"] {
        for (ty, bits) in [("i32", 32), ("i64", 64)] {
            assert!(nonnull(LINUX_X86, op, ty, true).0);
            assert!(!nonnull(LINUX_X86, op, ty, false).0 && !nonnull(DARWIN, op, ty, true).0);
            let (_, body) = nonnull(LINUX_X86, op, ty, true);
            for k in [0, 1, bits / 2, bits - 1] {
                let x = 1u64 << k | if op == "ctlz" { 1 } else { 1 << (bits - 1) };
                let want = if op == "ctlz" { bits - 1 - k } else { k };
                let val = |x: u64| if bits == 32 { Val::i32(x as i32) } else { Val::i64(x as i64) };
                assert_eq!(run_on(LINUX_X86, &body, &[val(x)]), val(want), "{op} {ty} {x:#x}");
            }
        }
        // (No instruction of its own for them.)
        assert!(!nonnull(LINUX_X86, op, "i16", true).0);
    }
}

/// Odd widths live zero-extended in the next legal integer.
#[test]
fn odd_width_integers() {
    // i24: (a + b) >> 4 signed, returned sign-extended.
    let shifted = |op: &str, a: i32, b: i32| {
        run(
            &format!(
                "define i32 @f(i32 %a, i32 %b) {{\n  %x = trunc i32 %a to i24\n  %y = trunc i32 %b to i24\n  %s = add i24 %x, %y\n  \
                 %t = {op} i24 %s, 4\n  %r = {} i24 %t to i32\n  ret i32 %r\n}}\n",
                if op == "ashr" { "sext" } else { "zext" }
            ),
            &[Val::i32(a), Val::i32(b)],
        )
    };
    assert_eq!(shifted("ashr", 0x7f_ffff, 1), Val::i32(-0x8_0000));
    assert_eq!(shifted("lshr", 0x7f_ffff, 1), Val::i32(0x8_0000));
    assert_eq!(shifted("shl", 0x10_0000, 0), Val::i32(0));
    let cmp = |op: &str, pred: &str| {
        let body = format!(
            "define i32 @f(i64 %a, i64 %b) {{\n  %x = trunc i64 %a to i40\n  %y = trunc i64 %b to i40\n  %q = {op} i40 %x, %y\n  \
             %c = icmp {pred} i40 %q, 0\n  %r = zext i1 %c to i32\n  ret i32 %r\n}}\n"
        );
        run(&body, &[Val::i64(-6), Val::i64(4)])
    };
    assert_eq!((cmp("sdiv", "slt"), cmp("sdiv", "ugt"), cmp("udiv", "slt"), cmp("srem", "slt")), (Val::i32(1), Val::i32(1), Val::i32(0), Val::i32(1)));

    // Loads and stores of i24/i40/i48/i56 touch exactly their own bytes.
    for (bits, bytes) in [(24, 3), (40, 5), (48, 6), (56, 7)] {
        let body = format!(
            "@g = global [10 x i8] c\"\\F1\\F2\\F3\\F4\\F5\\F6\\F7\\F8\\F9\\FA\", align 1\n\
             define i64 @f(i64 %v) {{\n  %p = getelementptr i8, ptr @g, i64 1\n  %old = load i{bits}, ptr %p, align 1\n  \
             %n = trunc i64 %v to i{bits}\n  store i{bits} %n, ptr %p, align 1\n  %r = zext i{bits} %old to i64\n  ret i64 %r\n}}\n"
        );
        let m = lower(&body);
        let mut it = Interpreter::new(&m);
        let before: Vec<u8> = (0xf1..=0xfa).collect();
        let mut want = [0u8; 8];
        want[..bytes].copy_from_slice(&before[1..=bytes]);
        assert_eq!(it.call("f", &[Val::i64(0x1122_3344_5566_7788)]).unwrap(), [Val::u64(u64::from_le_bytes(want))], "i{bits}");
        let mut after = before.clone();
        after[1..=bytes].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes()[..bytes]);
        assert_eq!(it.data_bytes(m.decls.data_by_name("g").unwrap()), after, "i{bits}");
    }
}

#[test]
fn comparisons() {
    for (pred, want) in [
        ("eq", 0), ("ne", 1), ("slt", 1), ("sle", 1), ("sgt", 0), ("sge", 0), ("ult", 0), ("ule", 0), ("ugt", 1), ("uge", 1),
    ] {
        let body = format!("define i32 @f(i32 %a, i32 %b) {{\n  %c = icmp {pred} i32 %a, %b\n  %r = select i1 %c, i32 1, i32 0\n  ret i32 %r\n}}\n");
        assert_eq!(run(&body, &[Val::i32(-1), Val::i32(1)]), Val::i32(want), "{pred}");
    }
    // Columns: less, equal, greater, unordered.
    for (pred, want) in [
        ("false", [0, 0, 0, 0]), ("oeq", [0, 1, 0, 0]), ("ogt", [0, 0, 1, 0]), ("oge", [0, 1, 1, 0]), ("olt", [1, 0, 0, 0]), ("ole", [1, 1, 0, 0]),
        ("one", [1, 0, 1, 0]), ("ord", [1, 1, 1, 0]), ("uno", [0, 0, 0, 1]), ("ueq", [0, 1, 0, 1]), ("ugt", [0, 0, 1, 1]), ("uge", [0, 1, 1, 1]),
        ("ult", [1, 0, 0, 1]), ("ule", [1, 1, 0, 1]), ("une", [1, 0, 1, 1]), ("true", [1, 1, 1, 1]),
    ] {
        let body = format!("define i32 @f(double %a, double %b) {{\n  %c = fcmp {pred} double %a, %b\n  %r = zext i1 %c to i32\n  ret i32 %r\n}}\n");
        for (k, b) in [2.0, 1.0, 0.0, f64::NAN].into_iter().enumerate() {
            assert_eq!(run(&body, &[Val::f64(1.0), Val::f64(b)]), Val::i32(want[k]), "{pred} 1, {b}");
        }
    }
}

#[test]
fn floats_and_casts() {
    let f = Val::f64;
    assert_eq!(bin("fadd", "double", f(1.5), f(2.0)), f(3.5));
    assert_eq!(bin("fsub fast", "double", f(1.5), f(2.0)), f(-0.5));
    assert_eq!(bin("fmul", "float", Val::f32(1.5), Val::f32(2.0)), Val::f32(3.0));
    assert_eq!(bin("fdiv", "double", f(1.0), f(4.0)), f(0.25));
    let cast = |op: &str, from: &str, to: &str, v: Val| {
        run(&format!("define {to} @f({from} %a) {{\n  %r = {op} {from} %a to {to}\n  ret {to} %r\n}}\n"), &[v])
    };
    assert_eq!(cast("fptosi", "double", "i32", f(-3.9)), Val::i32(-3));
    assert_eq!(cast("fptoui", "double", "i64", f(3.9)), Val::i64(3));
    assert_eq!(cast("sitofp", "i32", "double", Val::i32(-2)), f(-2.0));
    assert_eq!(cast("uitofp", "i32", "double", Val::i32(-1)), f(4294967295.0));
    assert_eq!(cast("fptrunc", "double", "float", f(0.5)), Val::f32(0.5));
    assert_eq!(cast("fpext", "float", "double", Val::f32(0.5)), f(0.5));
    assert_eq!(cast("sext", "i8", "i64", Val::i8(-5)), Val::i64(-5));
    assert_eq!(cast("zext", "i8", "i64", Val::i8(-5)), Val::i64(251));
    assert_eq!(cast("trunc", "i64", "i16", Val::i64(0x1_8001)), Val::i16(-32767));
    assert_eq!(cast("bitcast", "double", "i64", f(1.0)), Val::i64(0x3ff0_0000_0000_0000));
    assert_eq!(cast("ptrtoint", "ptr", "i64", Val::i64(77)), Val::i64(77));
    assert_eq!(cast("inttoptr", "i32", "ptr", Val::i32(-1)), Val::u64(0xffff_ffff));
    let neg = run("define double @f(double %a) {\n  %r = fneg double %a\n  ret double %r\n}\n", &[f(0.0)]);
    assert_eq!(neg.as_f64().to_bits(), (-0.0f64).to_bits());
    // `frem` is the C library's `fmod`.
    let m = lower("define double @f(double %a, double %b) {\n  %r = frem double %a, %b\n  ret double %r\n}\n\
                   define float @g(float %a, float %b) {\n  %r = frem float %a, %b\n  ret float %r\n}\n");
    assert!(m.decls.func_by_name("fmod").is_some() && m.decls.func_by_name("fmodf").is_some());
}

#[test]
fn control_flow_and_phis() {
    let sum = "define i32 @f(i32 %n) {\nentry:\n  br label %loop\nloop:\n  %i = phi i32 [ 0, %entry ], [ %i1, %loop ]\n  \
               %a = phi i32 [ 1, %entry ], [ %b, %loop ]\n  %b = phi i32 [ 2, %entry ], [ %s, %loop ]\n  %s = add i32 %a, %b\n  \
               %i1 = add i32 %i, 1\n  %c = icmp ult i32 %i1, %n\n  br i1 %c, label %loop, label %done\ndone:\n  ret i32 %a\n}\n";
    assert_eq!(run(sum, &[Val::i32(6)]), Val::i32(13));
    let switch = "define i32 @f(i64 %x) {\n  switch i64 %x, label %d [\n    i64 1, label %a\n    i64 4294967297, label %b\n    i64 -3, label %a\n  ]\n\
                  a:\n  br label %d\nb:\n  ret i32 9\nd:\n  %r = phi i32 [ 0, %0 ], [ 5, %a ]\n  ret i32 %r\n}\n";
    for (x, want) in [(1, 5), (1 << 32 | 1, 9), (-3, 5), (2, 0)] {
        assert_eq!(run(switch, &[Val::i64(x)]), Val::i32(want), "{x}");
    }
    // An aggregate phi, unreachable blocks and code after a trap.
    let agg = "define i64 @f(i1 %c) {\n  br i1 %c, label %a, label %b\na:\n  br label %j\nb:\n  br label %j\ndead:\n  br label %j\n\
               j:\n  %p = phi { i64, i32 } [ { i64 10, i32 1 }, %a ], [ { i64 20, i32 2 }, %b ], [ undef, %dead ]\n  \
               %x = extractvalue { i64, i32 } %p, 0\n  %y = extractvalue { i64, i32 } %p, 1\n  %z = zext i32 %y to i64\n  \
               %r = add i64 %x, %z\n  ret i64 %r\n}\ndeclare void @llvm.trap()\ndeclare void @abort() noreturn\n\
               define i32 @g(i32 %a) {\n  call void @llvm.trap()\n  %r = add i32 %a, 1\n  ret i32 %r\n}\n\
               define i32 @h() {\n  call void @abort()\n  unreachable\n}\n";
    assert_eq!(run(agg, &[Val::i8(1)]), Val::i64(11));
    assert_eq!(run(agg, &[Val::i8(0)]), Val::i64(22));
    let m = lower(agg);
    assert!(Interpreter::new(&m).call("g", &[Val::i32(1)]).is_err());
}

#[test]
fn memory_and_addresses() {
    let gep = "%S = type { i8, [3 x i32], { i16, i64 } }\n\
               @g = global [4 x %S] zeroinitializer, align 8\n\
               define i64 @f(i64 %i, i32 %j) {\n  %p = getelementptr inbounds [4 x %S], ptr @g, i64 0, i64 %i, i32 1, i32 %j\n  \
               %a = ptrtoint ptr %p to i64\n  %b = ptrtoint ptr @g to i64\n  %r = sub i64 %a, %b\n  ret i64 %r\n}\n";
    assert_eq!(run(gep, &[Val::i64(2), Val::i32(-1)]), Val::i64(2 * 32 + 4 - 4));
    // Promoted scalars, an escaping slot, and a store of `i1`.
    let locals = "define i32 @f(i32 %a) {\n  %x = alloca i32, align 4\n  %arr = alloca [4 x i32], align 16\n  %b = alloca i8, align 1\n  \
                  store i32 %a, ptr %x, align 4\n  %v = load i32, ptr %x, align 4\n  %p = getelementptr [4 x i32], ptr %arr, i64 0, i64 2\n  \
                  store i32 %v, ptr %p, align 8\n  %q = load i32, ptr %p, align 8\n  %c = icmp eq i32 %q, 8\n  %z = zext i1 %c to i8\n  \
                  store i8 %z, ptr %b, align 1\n  %l = load i8, ptr %b, align 1\n  %t = trunc i8 %l to i1\n  \
                  %r = select i1 %t, i32 %q, i32 0\n  ret i32 %r\n}\n";
    assert_eq!(run(locals, &[Val::i32(8)]), Val::i32(8));
    assert_eq!(run(locals, &[Val::i32(9)]), Val::i32(0));
    let l = try_lower(DARWIN, locals).unwrap();
    assert_eq!((l.stats.promoted_allocas, l.stats.stack_slots), (2, 1));
}

#[test]
fn memory_flags() {
    let m = lower(
        "define void @f(ptr %p) {\n  %a = load i32, ptr %p, align 4\n  %b = load i32, ptr %p, align 1\n  %c = load volatile i32, ptr %p, align 4\n  \
         %d = load <4 x i32>, ptr %p, align 16\n  store volatile i32 %a, ptr %p, align 2\n  %q = getelementptr i8, ptr %p, i64 40\n  \
         store i32 %b, ptr %q, align 4\n  ret void\n}\n",
    );
    let flags: Vec<MemFlags> =
        insts(&m).iter().filter_map(|i| if let InstData::Load { flags, .. } | InstData::Store { flags, .. } = i { Some(*flags) } else { None }).collect();
    let of = |f: MemFlags| (f.contains(MemFlags::ALIGNED), f.contains(MemFlags::ALIGN16), f.contains(MemFlags::VOLATILE));
    assert_eq!(
        flags.iter().map(|&f| of(f)).collect::<Vec<_>>(),
        [(true, false, false), (false, false, false), (true, false, true), (true, true, false), (false, false, true), (true, false, false)]
    );
    assert!(flags.iter().all(|f| !f.contains(MemFlags::NOTRAP)), "a C access may trap");
    assert!(insts(&m).iter().any(|i| matches!(i, InstData::Store { offset: 40, .. })), "constant offsets fold into the access");
}

#[test]
fn aggregates_undef_and_freeze() {
    let body = "define i32 @f(i32 %a) {\n  %s = insertvalue { i32, { i64, i32 } } undef, i32 %a, 0\n  \
                %t = insertvalue { i32, { i64, i32 } } %s, i32 5, 1, 1\n  %x = extractvalue { i32, { i64, i32 } } %t, 0\n  \
                %u = extractvalue { i32, { i64, i32 } } %t, 1\n  %y = extractvalue { i64, i32 } %u, 1\n  %z = add i32 %x, %y\n  \
                %w = freeze i32 %z\n  ret i32 %w\n}\n";
    assert_eq!(run(body, &[Val::i32(3)]), Val::i32(8));
    lower("define i32 @f() {\n  %a = freeze i32 undef\n  %b = add i32 %a, poison\n  ret i32 %b\n}\n");
}

/// `restrict` reaches the optimizer, but not the attribute of an argument
/// that the calling convention copies.
#[test]
fn noalias_parameters() {
    let triple = "{ i64, i64, i64 }";
    for header in [DARWIN, LINUX_X86] {
        // (AArch64 has no `byval`.)
        let by_value = if header == LINUX_X86 { format!("ptr noalias byval({triple}) align 8 %s") } else { "i64 %s".to_string() };
        let m = lower_for(
            header,
            &format!(
                "define void @f(ptr noalias %d, i32 %n, ptr %a, ptr noalias noundef %b) {{\n  ret void\n}}\n\
                 define void @g(ptr noalias sret({triple}) %r, {by_value}, ptr noalias %p) {{\n  ret void\n}}\n"
            ),
        );
        let of = |name: &str| m.body(m.decls.func_by_name(name).unwrap()).unwrap().noalias_args.clone();
        assert_eq!(of("f"), [0, 3]);
        // `%p` alone, the last one.
        let g = m.body(m.decls.func_by_name("g").unwrap()).unwrap();
        let params = g.block_params(g.entry_block().unwrap()).len() as u32;
        assert_eq!(of("g"), [params - 1]);
    }
}

/// The extension of a sum that does not overflow (`nsw`) is made from the
/// extension of what it is the sum of, so that `a[i + 1]` is next to `a[i]`.
/// Not where the sum may wrap.
#[test]
fn extensions_of_exact_sums() {
    let f = |sum: &str, ext: &str| format!("define i64 @f(i32 %a) {{\n  %s = {sum}\n  %e = {ext}\n  ret i64 %e\n}}\n");
    let extended = |body: &str| {
        let m = lower(body);
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let mut args = f.layout_insts().filter_map(|(_, i)| match *f.inst(i) {
            InstData::Unary { op: forge_ir::UnaryOp::Sext | forge_ir::UnaryOp::Uext, arg, .. } => Some(arg),
            _ => None,
        });
        let arg = args.next().expect("an extension");
        assert!(args.next().is_none());
        f.block_params(f.entry_block().unwrap()).contains(&arg)
    };
    let sext = "sext i32 %s to i64";
    for (sum, want) in [
        ("add nsw i32 %a, 1", 8),
        ("add nuw nsw i32 -3, %a", 4),
        ("sub nsw i32 %a, 9", -2),
        ("mul nsw i32 %a, 4", 28),
    ] {
        assert!(extended(&f(sum, sext)), "{sum}");
        assert_eq!(run(&f(sum, sext), &[Val::i32(7)]), Val::i64(want), "{sum}");
        assert_eq!(run(&f(sum, sext), &[Val::i32(-7)]), Val::i64(want - if sum.starts_with("mul") { 56 } else { 14 }), "{sum}");
    }
    let min = Val::i32(i32::MIN);
    for (sum, ext, want) in [
        // These wrap.
        ("add i32 %a, -1", sext, i64::from(i32::MAX)),
        ("add nuw i32 %a, -1", sext, i64::from(i32::MAX)),
        ("sub i32 %a, 1", sext, i64::from(i32::MAX)),
        ("mul i32 %a, 2", sext, 0),
        // The sign is not what `nsw` says about this one.
        ("add nsw i32 %a, 1", "zext i32 %s to i64", 0x8000_0001),
    ] {
        assert!(!extended(&f(sum, ext)), "{sum}");
        assert_eq!(run(&f(sum, ext), &[min]), Val::i64(want), "{sum}");
    }
    // Once frozen, the sum is one number for every reader, whatever it is.
    let frozen = "define i1 @f(i32 %a) {\n  %s = add nsw i32 %a, 1\n  %z = freeze i32 %s\n  %e = sext i32 %z to i64\n  \
                  %t = trunc i64 %e to i32\n  %n = icmp slt i64 %e, 0\n  %m = icmp slt i32 %z, 0\n  %r = icmp eq i1 %n, %m\n  ret i1 %r\n}\n";
    assert_eq!(run(frozen, &[Val::i32(i32::MAX)]), Val::i8(1));
}

#[test]
fn calls_and_abi() {
    let m = lower_for(
        LINUX_X86,
        "%B = type { [5 x i64] }\n\
         define void @s(ptr noalias sret(%B) align 8 %r, ptr byval(%B) align 8 %a) {\n  ret void\n}\n\
         define { i64, double } @two(i8 signext %a, i16 zeroext %b, i1 zeroext %c) {\n  ret { i64, double } { i64 1, double 2.0 }\n}\n\
         define double @f(i64 %x) {\n  %p = call { i64, double } @two(i8 signext -1, i16 zeroext 2, i1 zeroext true)\n  \
         %d = extractvalue { i64, double } %p, 1\n  ret double %d\n}\n\
         define i32 @ind(ptr %f, i32 %a) {\n  %r = call i32 %f(i32 %a)\n  ret i32 %r\n}\n\
         declare i32 @printf(ptr, ...)\n\
         define void @v(ptr %s) {\n  %r = call i32 (ptr, ...) @printf(ptr %s, i32 1, double 2.0)\n  ret void\n}\n",
    );
    let sig = |n: &str| &m.decls.funcs[m.decls.func_by_name(n).unwrap().index()].sig;
    assert_eq!(sig("s").params[0].purpose, ArgPurpose::StructReturn);
    assert_eq!(sig("s").params[1].purpose, ArgPurpose::ByVal { size: 40, align: 8 });
    assert_eq!(sig("two").params.iter().map(|p| p.ext).collect::<Vec<_>>(), [ArgExt::Sext, ArgExt::Zext, ArgExt::Zext]);
    assert_eq!(sig("two").returns.iter().map(|p| p.ty).collect::<Vec<_>>(), [Type::I64, Type::F64]);
    assert_eq!(sig("printf").variadic_from, Some(1));
    assert_eq!(Interpreter::new(&m).call("f", &[Val::i64(0)]).unwrap(), [Val::f64(2.0)]);
    assert!(insts(&m).iter().any(|i| matches!(i, InstData::CallIndirect { .. })));

    // AArch64 composites occupy consecutive registers or none.
    let m = lower("define i64 @f([2 x i64] %a, [3 x float] %b) {\n  %x = extractvalue [2 x i64] %a, 1\n  ret i64 %x\n}\n");
    let params = &m.decls.funcs[m.decls.func_by_name("f").unwrap().index()].sig.params;
    assert_eq!(params.len(), 5);
    assert_eq!(params[0].purpose, ArgPurpose::Aggregate { members: 2, stride: 8, align: 8 });
    assert_eq!(params[2].purpose, ArgPurpose::Aggregate { members: 3, stride: 4, align: 4 });
}

/// Clang writes `alignstack(8)` on every C structure of `float`s for Linux,
/// and on a packed one of 128-bit vectors. Rust's declaration of the same
/// function does not have it. Forge starts the structure at one place for both
/// languages, or C would read other values than Rust passes, and with equal
/// signatures a merged program can inline the call.
#[test]
fn c_with_alignstack_has_the_signature_of_rust_on_linux() {
    for (member, ty, stride) in [("half", "f16", 2), ("float", "f32", 4), ("double", "f64", 8), ("i64", "i64", 8), ("<4 x float>", "v128", 16)] {
        for (count, attr) in [2, 3, 4].into_iter().flat_map(|n| ["", " alignstack(1)", " alignstack(4)", " alignstack(8)"].map(|a| (n, a))) {
            let what = format!("[{count} x {member}]{attr}");
            // The ninth `double` is on the stack: 8 and 16 are two places.
            let types = [vec!["f64"; 9], vec![ty; count], vec!["i64"]].concat();
            let list = |each: &dyn Fn(usize) -> String| (0..types.len()).map(each).collect::<Vec<_>>().join(", ");
            let c = lower_for(
                LINUX_ARM,
                &format!(
                    "define void @c({}, {what} %s, ptr %p) {{\n  store [{count} x {member}] %s, ptr %p, align 1\n  ret void\n}}\n",
                    (0..9).map(|k| format!("double %d{k}")).collect::<Vec<_>>().join(", ")
                ),
            );
            let rust = forge_ir::parse::parse_module(&format!(
                "decl @c({}) import\nfunc @r({}) export {{\nblock0({}):\n  call @c({})\n  return\n}}\n",
                list(&|k| if k == 9 { format!("{ty} aggregate {count} {stride}") } else { types[k].into() }),
                types.join(", "),
                list(&|k| format!("v{k}: {}", types[k])),
                list(&|k| format!("v{k}")),
            ))
            .unwrap();
            let sig = |m: &Module| m.decls.funcs[m.decls.func_by_name("c").unwrap().index()].sig.clone();
            assert_eq!(sig(&c), sig(&rust), "{what}");
            for modules in [vec![rust.clone(), c.clone()], vec![c, rust]] {
                let mut m = forge_ir::try_merge_modules(modules).unwrap();
                forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O2);
                forge_ir::verify::verify_module(&m).unwrap();
                let body = m.body(m.decls.func_by_name("r").unwrap()).unwrap();
                let is_call = |i: &InstData| matches!(i, InstData::Call { .. } | InstData::CallIndirect { .. });
                assert!(!body.layout_insts().any(|(_, i)| is_call(body.inst(i))), "{what}");
            }
        }
    }
}

#[test]
fn varargs() {
    let body = "declare void @llvm.va_start(ptr)\ndeclare void @llvm.va_end(ptr)\ndeclare void @llvm.va_copy(ptr, ptr)\n\
                define i32 @f(i32 %n, ...) {\n  %ap = alloca ptr, align 8\n  %aq = alloca ptr, align 8\n  call void @llvm.va_start(ptr %ap)\n  \
                call void @llvm.va_copy(ptr %aq, ptr %ap)\n  %a = va_arg ptr %ap, i32\n  call void @llvm.va_end(ptr %ap)\n  ret i32 %a\n}\n";
    let m = lower(body);
    assert!(insts(&m).iter().any(|i| matches!(i, InstData::VariadicStart)));
    let x86 = "declare void @llvm.va_start(ptr)\n\
               define void @f(i32 %n, ...) {\n  %ap = alloca [24 x i8], align 16\n  call void @llvm.va_start(ptr %ap)\n  ret void\n}\n";
    // The structs of System V x86-64 (24 bytes) and AAPCS64 (32 bytes) are
    // copied from the one the prologue builds.
    for (header, size, body) in [(LINUX_X86, 24, x86.to_string()), (LINUX_ARM, 32, x86.replace("[24 x i8]", "[32 x i8]"))] {
        let m = lower_for(header, &body);
        let insts = insts(&m);
        assert!(insts.iter().any(|i| matches!(i, InstData::VariadicStart)));
        let stored: u32 = insts.iter().map(|i| if matches!(i, InstData::Store { .. }) { 8 } else { 0 }).sum();
        assert_eq!(stored, size);
    }
}

#[test]
fn atomics() {
    let rmw = |op: &str, ty: &str, old: Val, v: Val| {
        let body = format!(
            "@g = global {ty} zeroinitializer, align 8\n\
             define {ty} @f({ty} %i, {ty} %v) {{\n  store atomic {ty} %i, ptr @g seq_cst, align 8\n  \
             %o = atomicrmw {op} ptr @g, {ty} %v acq_rel\n  fence seq_cst\n  %r = load atomic {ty}, ptr @g acquire, align 8\n  ret {ty} %r\n}}\n"
        );
        run(&body, &[old, v])
    };
    let i = Val::i32;
    for (op, old, v, want) in [
        ("xchg", 1, 2, 2), ("add", 1, 2, 3), ("sub", 1, 2, -1), ("and", 6, 3, 2), ("nand", 6, 3, -3), ("or", 6, 1, 7), ("xor", 6, 3, 5),
        ("max", -1, 1, 1), ("min", -1, 1, -1), ("umax", -1, 1, -1), ("umin", -1, 1, 1),
        ("uinc_wrap", 3, 3, 0), ("uinc_wrap", 2, 3, 3), ("udec_wrap", 0, 3, 3), ("udec_wrap", 2, 3, 1), ("usub_cond", 5, 3, 2),
        ("usub_cond", 2, 3, 2), ("usub_sat", 2, 3, 0),
    ] {
        assert_eq!(rmw(op, "i32", i(old), i(v)), i(want), "{op} {old} {v}");
    }
    let f = Val::f64;
    for (op, want) in [("fadd", 3.5), ("fsub", -0.5), ("fmax", 2.0), ("fmin", 1.5)] {
        assert_eq!(rmw(op, "double", f(1.5), f(2.0)), f(want), "{op}");
    }
    let cas = "@g = global i32 5, align 4\n\
               define i32 @f(i32 %e) {\n  %p = cmpxchg weak ptr @g, i32 %e, i32 9 acq_rel monotonic\n  %o = extractvalue { i32, i1 } %p, 0\n  \
               %k = extractvalue { i32, i1 } %p, 1\n  %z = zext i1 %k to i32\n  %v = load i32, ptr @g, align 4\n  %h = mul i32 %v, 100\n  \
               %t = mul i32 %o, 10\n  %a = add i32 %h, %t\n  %r = add i32 %a, %z\n  ret i32 %r\n}\n";
    assert_eq!(run(cas, &[i(5)]), i(951));
    assert_eq!(run(cas, &[i(4)]), i(550));
}

#[test]
fn integer_intrinsics() {
    let call = |name: &str, ty: &str, args: &[Val]| {
        let n = args.len();
        let decl = vec![ty; n].join(", ");
        let params: Vec<String> = (0..n).map(|k| format!("{ty} %a{k}")).collect();
        let params = params.join(", ");
        run(
            &format!("declare {ty} @llvm.{name}.{ty}({decl})\ndefine {ty} @f({params}) {{\n  %r = call {ty} @llvm.{name}.{ty}({params})\n  ret {ty} %r\n}}\n"),
            args,
        )
    };
    let i = Val::i32;
    assert_eq!(call("bswap", "i32", &[i(0x0102_0304)]), i(0x0403_0201));
    assert_eq!(call("bitreverse", "i8", &[Val::i8(1)]), Val::i8(-128));
    assert_eq!(call("ctpop", "i64", &[Val::i64(-1)]), Val::i64(64));
    assert_eq!(call("ctpop", "i24", &[i(0xff_ffff)]), i(24));
    assert_eq!(call("fshl", "i32", &[i(1), i(i32::MIN), i(33)]), i(3));
    assert_eq!(call("fshl", "i32", &[i(1), i(i32::MIN), i(32)]), i(1));
    assert_eq!(call("fshr", "i8", &[Val::i8(1), Val::i8(2), Val::i8(1)]), Val::i8(-127));
    assert_eq!(call("smax", "i32", &[i(-1), i(1)]), i(1));
    assert_eq!(call("umin", "i32", &[i(-1), i(1)]), i(1));
    assert_eq!(call("sadd.sat", "i8", &[Val::i8(100), Val::i8(100)]), Val::i8(127));
    assert_eq!(call("ssub.sat", "i8", &[Val::i8(-100), Val::i8(100)]), Val::i8(-128));
    assert_eq!(call("uadd.sat", "i8", &[Val::i8(-1), Val::i8(1)]), Val::i8(-1));
    assert_eq!(call("usub.sat", "i8", &[Val::i8(1), Val::i8(2)]), Val::i8(0));
    for (name, x, zero_poison, want) in [("ctlz", 0, false, 32), ("ctlz", 1, true, 31), ("cttz", 0, false, 32), ("cttz", 8, true, 3)] {
        let body = format!("declare i32 @llvm.{name}.i32(i32, i1)\ndefine i32 @f(i32 %a) {{\n  %r = call i32 @llvm.{name}.i32(i32 %a, i1 {zero_poison})\n  ret i32 %r\n}}\n");
        assert_eq!(run(&body, &[i(x)]), i(want), "{name} {x}");
    }
    let abs = "declare i32 @llvm.abs.i32(i32, i1)\ndefine i32 @f(i32 %a) {\n  %r = call i32 @llvm.abs.i32(i32 %a, i1 false)\n  ret i32 %r\n}\n";
    assert_eq!((run(abs, &[i(-5)]), run(abs, &[i(i32::MIN)])), (i(5), i(i32::MIN)));
    for (op, ty, a, b, value, over) in [
        ("sadd", "i32", i(i32::MAX), i(1), i64::from(i32::MIN as u32), 1),
        ("uadd", "i8", Val::i8(-1), Val::i8(2), 1, 1),
        ("ssub", "i64", Val::i64(5), Val::i64(7), -2, 0),
        ("usub", "i16", Val::i16(1), Val::i16(2), 0xffff, 1),
        ("smul", "i64", Val::i64(1 << 40), Val::i64(1 << 30), 0, 1),
        ("umul", "i32", i(1 << 20), i(1 << 11), 1 << 31, 0),
    ] {
        let ext = if ty == "i64" { "%w = add i64 %v, 0".to_string() } else { format!("%w = zext {ty} %v to i64") };
        for (want, pick) in [(value, "%w"), (over, "%o")] {
            let body = format!(
                "declare {{ {ty}, i1 }} @llvm.{op}.with.overflow.{ty}({ty}, {ty})\ndefine i64 @f({ty} %a, {ty} %b) {{\n  \
                 %p = call {{ {ty}, i1 }} @llvm.{op}.with.overflow.{ty}({ty} %a, {ty} %b)\n  %v = extractvalue {{ {ty}, i1 }} %p, 0\n  \
                 %k = extractvalue {{ {ty}, i1 }} %p, 1\n  {ext}\n  %o = zext i1 %k to i64\n  ret i64 {pick}\n}}\n"
            );
            assert_eq!(run(&body, &[a, b]), Val::i64(want), "{op} {ty}");
        }
    }
}

#[test]
fn float_intrinsics() {
    let call = |name: &str, args: &[f64]| {
        let n = args.len();
        let params = (0..n).map(|k| format!("double %a{k}")).collect::<Vec<_>>().join(", ");
        let body = format!(
            "declare double @llvm.{name}.f64({})\ndefine double @f({params}) {{\n  %r = call double @llvm.{name}.f64({params})\n  ret double %r\n}}\n",
            vec!["double"; n].join(", ")
        );
        run(&body, &args.iter().map(|&x| Val::f64(x)).collect::<Vec<_>>()).as_f64()
    };
    assert_eq!(call("fabs", &[-1.5]), 1.5);
    assert_eq!(call("copysign", &[1.5, -0.0]), -1.5);
    assert_eq!(call("sqrt", &[9.0]), 3.0);
    for (name, want) in [("floor", -3.0), ("ceil", -2.0), ("trunc", -2.0), ("round", -3.0), ("roundeven", -2.0), ("rint", -2.0), ("nearbyint", -2.0)] {
        assert_eq!(call(name, &[-2.5]), want, "{name}");
    }
    assert_eq!((call("minnum", &[1.0, f64::NAN]), call("maxnum", &[f64::NAN, 1.0])), (1.0, 1.0));
    assert!(call("minimum", &[1.0, f64::NAN]).is_nan() && call("maximum", &[f64::NAN, 1.0]).is_nan());
    assert_eq!(call("minimum", &[0.0, -0.0]).to_bits(), (-0.0f64).to_bits());
    assert_eq!(call("maximum", &[-0.0, 0.0]).to_bits(), 0);
    assert_eq!(call("fmuladd", &[2.0, 3.0, 1.0]), 7.0);
    for (intrinsic, libm) in [("fma", "fma"), ("pow", "pow"), ("exp", "exp"), ("exp2", "exp2"), ("log", "log"), ("log2", "log2"), ("log10", "log10"), ("sin", "sin"), ("cos", "cos")] {
        let args = match intrinsic {
            "fma" => "double %a, double %a, double %a",
            "pow" => "double %a, double %a",
            _ => "double %a",
        };
        let decl = args.replace(" %a", "");
        let m = lower(&format!(
            "declare double @llvm.{intrinsic}.f64({decl})\ndefine double @f(double %a) {{\n  %r = call double @llvm.{intrinsic}.f64({args})\n  ret double %r\n}}\n"
        ));
        assert!(m.decls.func_by_name(libm).is_some(), "{libm}");
    }
    let class = |mask: u32, x: f64| {
        let body = format!("declare i1 @llvm.is.fpclass.f64(double, i32)\ndefine i32 @f(double %a) {{\n  %c = call i1 @llvm.is.fpclass.f64(double %a, i32 {mask})\n  %r = zext i1 %c to i32\n  ret i32 %r\n}}\n");
        run(&body, &[Val::f64(x)]) == Val::i32(1)
    };
    // nan = 3, -inf = 4, -normal = 8, -subnormal = 16, -0 = 32, +0 = 64, +subnormal = 128, +normal = 256, +inf = 512.
    for (x, bit) in [(f64::NAN, 2), (f64::NEG_INFINITY, 4), (-1.0, 8), (-5e-324, 16), (-0.0, 32), (0.0, 64), (5e-324, 128), (f64::MIN_POSITIVE, 256), (f64::INFINITY, 512)] {
        for b in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512] {
            assert_eq!(class(b, x), b == bit, "class {b} of {x:e}");
        }
    }
}

#[test]
fn prefetch_is_a_backend_hint_on_arm_and_x86() {
    let body = "declare void @llvm.prefetch.p0(ptr, i32, i32, i32)\n\
        define void @h(ptr %p) {\n  call void @llvm.prefetch.p0(ptr %p, i32 1, i32 2, i32 1)\n  ret void\n}\n";
    for (header, hint) in [
        (DARWIN, "__forge_a64_prefetch"),
        (LINUX_ARM, "__forge_a64_prefetch"),
        (LINUX_X86, "__forge_x86_prefetch"),
    ] {
        let mut m = lower_for(header, body);
        forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O2);
        let text = forge_ir::print::module_to_string(&m);
        assert!(text.contains(&format!("call @{hint}(")), "{text}");
    }
}

#[test]
fn memory_intrinsics_and_hints() {
    let body = "@a = global [8 x i8] c\"abcdefgh\", align 1\n@b = global [8 x i8] zeroinitializer, align 1\n\
                declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)\ndeclare void @llvm.memmove.p0.p0.i64(ptr, ptr, i64, i1)\n\
                declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)\ndeclare void @llvm.assume(i1)\ndeclare i64 @llvm.expect.i64(i64, i64)\n\
                declare i1 @llvm.is.constant.i64(i64)\ndeclare void @llvm.prefetch.p0(ptr, i32, i32, i32)\n\
                declare void @llvm.lifetime.start.p0(i64, ptr)\ndeclare void @llvm.lifetime.end.p0(i64, ptr)\n\
                define i64 @f(i64 %n) {\n  %s = alloca [64 x i8], align 8\n  call void @llvm.lifetime.start.p0(i64 64, ptr %s)\n  \
                call void @llvm.memset.p0.i64(ptr @b, i8 122, i64 %n, i1 false)\n  \
                call void @llvm.memcpy.p0.p0.i64(ptr @b, ptr @a, i64 3, i1 false)\n  %q = getelementptr i8, ptr @b, i64 1\n  \
                call void @llvm.memmove.p0.p0.i64(ptr %q, ptr @b, i64 3, i1 false)\n  %c = icmp ne i64 %n, 0\n  call void @llvm.assume(i1 %c)\n  \
                call void @llvm.prefetch.p0(ptr @b, i32 0, i32 3, i32 1)\n  %k = call i1 @llvm.is.constant.i64(i64 %n)\n  \
                %v = load i64, ptr @b, align 1\n  %e = call i64 @llvm.expect.i64(i64 %v, i64 0)\n  \
                call void @llvm.lifetime.end.p0(i64 64, ptr %s)\n  ret i64 %e\n}\n";
    assert_eq!(run(body, &[Val::i64(6)]), Val::u64(u64::from_le_bytes(*b"aabczz\0\0")));
    // A small volatile copy becomes volatile accesses of its words.
    let m = lower(
        "declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)\n\
         define void @f(ptr %a, ptr %b) {\n  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %a, ptr align 8 %b, i64 24, i1 true)\n  ret void\n}\n",
    );
    let volatile = insts(&m).iter().filter(|i| matches!(i, InstData::Load { flags, .. } | InstData::Store { flags, .. } if flags.contains(MemFlags::VOLATILE))).count();
    assert_eq!(volatile, 6);
}

/// `llvm.objectsize` is exact on a known object and the legal "unknown"
/// otherwise, so `_FORTIFY_SOURCE` checks never fire wrongly.
#[test]
fn object_size() {
    let size = |ptr: &str, min: bool| {
        run(
            &format!(
                "@g = global [40 x i8] zeroinitializer, align 1\ndeclare i64 @llvm.objectsize.i64.p0(ptr, i1, i1, i1)\n\
                 define i64 @f(ptr %p, i64 %i) {{\n  %a = alloca [24 x i8], align 1\n  store i8 1, ptr %a, align 1\n  \
                 %a5 = getelementptr i8, ptr %a, i64 5\n  %a_i = getelementptr i8, ptr %a, i64 %i\n  \
                 %r = call i64 @llvm.objectsize.i64.p0(ptr {ptr}, i1 {min}, i1 true, i1 false)\n  ret i64 %r\n}}\n"
            ),
            &[Val::i64(0), Val::i64(1)],
        )
        .as_i64()
    };
    assert_eq!((size("%a", false), size("%a5", false)), (24, 19));
    assert_eq!((size("@g", false), size("getelementptr inbounds (i8, ptr @g, i64 8)", true)), (40, 32));
    assert_eq!((size("%p", false), size("%p", true)), (-1, 0));
    let (max, min) = (size("%a_i", false), size("%a_i", true));
    assert!(max == -1 || max >= 23, "{max}");
    assert!((0..=23).contains(&min), "{min}");
}

#[test]
fn vectors() {
    // Lanes of `a op b` read back as one integer per lane.
    let lanes = |expr: &str, ty: &str, lane: u32| {
        let body = format!(
            "define i32 @f(i32 %x) {{\n  %i = insertelement <4 x i32> <i32 1, i32 -2, i32 30, i32 -400>, i32 %x, i32 0\n  \
             %r = {expr}\n  %e = extractelement {ty} %r, i32 {lane}\n  ret i32 %e\n}}\n"
        );
        run(&body, &[Val::i32(9)]).as_i64() as i32
    };
    let all = |expr: &str| [0, 1, 2, 3].map(|l| lanes(expr, "<4 x i32>", l));
    assert_eq!(all("add <4 x i32> %i, <i32 1, i32 2, i32 3, i32 4>"), [10, 0, 33, -396]);
    assert_eq!(all("mul <4 x i32> %i, %i"), [81, 4, 900, 160000]);
    assert_eq!(all("sdiv <4 x i32> %i, <i32 2, i32 2, i32 -7, i32 3>"), [4, -1, -4, -133]);
    assert_eq!(all("shl <4 x i32> %i, <i32 1, i32 2, i32 3, i32 4>"), [18, -8, 240, -6400]);
    assert_eq!(all("ashr <4 x i32> %i, splat (i32 1)"), [4, -1, 15, -200]);
    assert_eq!(all("shufflevector <4 x i32> %i, <4 x i32> <i32 5, i32 6, i32 7, i32 8>, <4 x i32> <i32 3, i32 4, i32 0, i32 7>"), [-400, 5, 9, 8]);
    assert_eq!(all("shufflevector <4 x i32> %i, <4 x i32> poison, <4 x i32> zeroinitializer"), [9; 4]);

    // Compare, sign-extend and select; 64-bit vectors use 8-byte accesses.
    let body = "@g = global [16 x i8] c\"\\01\\00\\00\\00\\02\\00\\00\\00zzzzzzzz\", align 8\n\
                define i32 @f(i32 %x) {\n  %v = load <2 x i32>, ptr @g, align 8\n  %s = insertelement <2 x i32> poison, i32 %x, i64 0\n  \
                %t = shufflevector <2 x i32> %s, <2 x i32> poison, <2 x i32> zeroinitializer\n  %c = icmp slt <2 x i32> %v, %t\n  \
                %m = sext <2 x i1> %c to <2 x i32>\n  %p = select <2 x i1> %c, <2 x i32> %t, <2 x i32> %v\n  %w = add <2 x i32> %m, %p\n  \
                store <2 x i32> %w, ptr @g, align 8\n  %a = extractelement <2 x i32> %w, i64 0\n  %b = extractelement <2 x i32> %w, i64 1\n  \
                %h = mul i32 %a, 100\n  %r = add i32 %h, %b\n  ret i32 %r\n}\n";
    assert_eq!(run(body, &[Val::i32(2)]), Val::i32(102));
    let m = lower(body);
    let sizes: Vec<u32> = m
        .defined_funcs()
        .flat_map(|(_, f)| {
            f.layout_insts()
                .filter_map(|(_, i)| match *f.inst(i) {
                    InstData::Load { .. } => Some(f.value_type(f.first_result(i)).bytes()),
                    InstData::Store { value, .. } => Some(f.value_type(value).bytes()),
                    _ => None,
                })
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(sizes, [8, 8]);
    let mut it = Interpreter::new(&m);
    it.call("f", &[Val::i32(2)]).unwrap();
    assert_eq!(&it.data_bytes(m.decls.data_by_name("g").unwrap())[8..], b"zzzzzzzz");
}

/// `body` with every function given the x86-64 features `on`.
fn with_features(on: &str, body: &str) -> String {
    format!("{}attributes #0 = {{ \"target-features\"=\"{on}\" }}\n", body.replace(" {\n", " #0 {\n"))
}

#[test]
fn wide_vectors() {
    // Every step on one 256-bit register, lanes read back through memory.
    let body = "@g = global <8 x i32> <i32 1, i32 -2, i32 30, i32 -400, i32 5, i32 -6, i32 7, i32 8>, align 32\n\
                define i32 @f(i32 %x) {\n  %v = load <8 x i32>, ptr @g, align 32\n  %s = insertelement <8 x i32> poison, i32 %x, i64 0\n  \
                %t = shufflevector <8 x i32> %s, <8 x i32> poison, <8 x i32> zeroinitializer\n  %c = icmp slt <8 x i32> %v, %t\n  \
                %w = select <8 x i1> %c, <8 x i32> %t, <8 x i32> %v\n  store <8 x i32> %w, ptr @g, align 32\n  \
                %b = bitcast <8 x i1> %c to i8\n  %r = zext i8 %b to i32\n  ret i32 %r\n}\n";
    for features in ["+avx", "+avx,+avx2", "+avx,+avx2,+avx512f,+avx512vl"] {
        let m = lower_for(LINUX_X86, &with_features(features, body));
        let (_, f) = m.defined_funcs().next().unwrap();
        assert!(f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::V256)));
        let mut it = Interpreter::new(&m);
        assert_eq!(it.call("f", &[Val::i32(6)]).unwrap()[0], Val::i32(0b0011_1011));
        let g: Vec<i32> = it.data_bytes(m.decls.data_by_name("g").unwrap()).chunks(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
        assert_eq!(g, [6, 6, 30, 6, 6, 6, 7, 8]);
    }
    // Without the registers, and where there are none: in halves or quarters.
    let wider = body.replace("<8 x", "<16 x").replace("i32 7, i32 8>", "i32 7, i32 8, i32 9, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 10>");
    let wider = wider.replace("i8 %b", "i16 %b").replace("to i8", "to i16");
    let eight: &[i32] = &[6, 6, 30, 6, 6, 6, 7, 8];
    let sixteen: &[i32] = &[6, 6, 30, 6, 6, 6, 7, 8, 9, 6, 6, 6, 6, 6, 6, 10];
    let v256 = |m: &Module| {
        let (_, f) = m.defined_funcs().next().unwrap();
        f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::V256))
    };
    for (header, body, halves, mask, want) in [
        (LINUX_X86, body.to_string(), false, 0b0011_1011, eight),
        (LINUX_ARM, body.to_string(), false, 0b0011_1011, eight),
        (LINUX_ARM, wider.clone(), false, 0b0111_1110_0011_1011, sixteen),
        (LINUX_X86, wider.clone(), false, 0b0111_1110_0011_1011, sixteen),
        (LINUX_X86, with_features("+avx,+avx2", &wider), true, 0b0111_1110_0011_1011, sixteen),
    ] {
        let m = lower_for(header, &body);
        assert_eq!(v256(&m), halves, "{header}");
        let mut it = Interpreter::new(&m);
        assert_eq!(it.call("f", &[Val::i32(6)]).unwrap()[0], Val::i32(mask), "{header}");
        let g: Vec<i32> = it.data_bytes(m.decls.data_by_name("g").unwrap()).chunks(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
        assert_eq!(g, want, "{header}");
    }
    // Not past a call, where the registers are the ABI's.
    refused(LINUX_X86, "define <8 x i32> @f(<8 x i32> %a) {\n  ret <8 x i32> %a\n}\n", ReasonKind::WideVector);
}

/// Vectors past the registers of any target (Zig's `std.hash.Wyhash`,
/// `std.mem` and integer parsing have some): pieces of 512 bits, in quarters
/// on AArch64.
#[test]
fn big_vectors() {
    let data: Vec<u8> = (0..128u32).map(|i| (i * 37 + 11) as u8).collect();
    // (Bytes of two pieces in each piece, in another order.)
    let from = |i: usize| (i * 2 + i / 64 + 5) % 128;
    let text: String = data.iter().map(|b| format!("\\{b:02X}")).collect();
    let body = format!(
        "@g = constant [128 x i8] c\"{text}\", align 1\ndeclare i32 @llvm.vector.reduce.add.v32i32(<32 x i32>)\n\
         define i32 @f() {{\n  %v = load <128 x i8>, ptr @g, align 1\n  %x = xor <128 x i8> %v, splat (i8 85)\n  \
         %h = shufflevector <128 x i8> %x, <128 x i8> poison, <128 x i32> <{}>\n  %w = bitcast <128 x i8> %h to <32 x i32>\n  \
         %m = mul <32 x i32> %w, <{}>\n  %s = call i32 @llvm.vector.reduce.add.v32i32(<32 x i32> %m)\n  \
         %e = extractelement <32 x i32> %m, i64 30\n  %r = add i32 %s, %e\n  ret i32 %r\n}}\n",
        (0..128).map(|i| format!("i32 {}", from(i))).collect::<Vec<_>>().join(", "),
        (0..32).map(|i| format!("i32 {}", i + 3)).collect::<Vec<_>>().join(", "),
    );
    let lane = |i: usize| i32::from_le_bytes(std::array::from_fn(|b| data[from(i * 4 + b)] ^ 85)).wrapping_mul(i as i32 + 3);
    let want = (0..32).map(lane).fold(lane(30), i32::wrapping_add);
    for (header, body) in [
        (DARWIN, body.clone()),
        (LINUX_ARM, body.clone()),
        (LINUX_X86, body.clone()),
        (LINUX_X86, with_features("+avx,+avx2", &body)),
        (LINUX_X86, with_features("+avx,+avx2,+avx512f,+avx512vl,+avx512bw", &body)),
    ] {
        assert_eq!(run_on(header, &body, &[]), Val::i32(want), "{header}");
    }
}

/// The bits set in an array, which Zig's `std.Thread.getCpuCount` counts.
#[test]
fn big_popcount() {
    let words: Vec<i64> = (1..=16i64).map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15u64 as i64)).collect();
    let body = format!(
        "@g = constant [16 x i64] [{}], align 8\ndeclare <16 x i64> @llvm.ctpop.v16i64(<16 x i64>)\n\
         declare i64 @llvm.vector.reduce.add.v16i64(<16 x i64>)\ndefine i64 @f() {{\n  %v = load <16 x i64>, ptr @g, align 8\n  \
         %c = call range(i64 0, 65) <16 x i64> @llvm.ctpop.v16i64(<16 x i64> %v)\n  \
         %r = call i64 @llvm.vector.reduce.add.v16i64(<16 x i64> %c)\n  ret i64 %r\n}}\n",
        words.iter().map(|w| format!("i64 {w}")).collect::<Vec<_>>().join(", "),
    );
    let want: u32 = words.iter().map(|w| w.count_ones()).sum();
    for header in [DARWIN, LINUX_ARM, LINUX_X86] {
        assert_eq!(run_on(header, &body, &[]), Val::i64(i64::from(want)), "{header}");
    }
}

/// The system calls of Zig's `std.os.linux`: one instruction, its operands in
/// the registers of the kernel.
#[test]
fn system_calls() {
    let call = |asm: &str, ty: &str| {
        format!("define {ty} @f({ty} %n, {ty} %a, {ty} %b) {{\n  %r = call {ty} asm sideeffect {asm}({ty} %n, {ty} %a, {ty} %b)\n  ret {ty} %r\n}}\n")
    };
    let x86 = "\"syscall\", \"={rax},{rax},{rdi},{rsi},~{memory},~{rcx},~{r11},~{dirflag},~{fpsr},~{flags}\"";
    let arm = "\"svc #0\", \"={x0},{x8},{x0},{x1},~{memory}\"";
    for (header, asm, name) in [(LINUX_X86, x86, "__forge_x86_asm_0f05_oq0_iq0_iq7_iq6_kg1_kg11"), (LINUX_ARM, arm, "__forge_a64_syscall")] {
        let m = lower_for(header, &call(asm, "i64"));
        let (_, f) = m.defined_funcs().next().unwrap();
        let called = f.layout_insts().find_map(|(_, i)| match f.inst(i) {
            InstData::Call { callee, args } => Some((m.decls.func(*callee).name.clone(), f.list(*args).to_vec())),
            _ => None,
        });
        assert_eq!(called, Some((name.to_string(), f.block_params(f.entry_block().unwrap()).to_vec())));
        refused(header, &call(asm, "i32"), ReasonKind::InlineAsm);
    }
    let mut sve = arm.trim_end_matches('"').to_owned();
    for (bank, count) in [('p', 16), ('z', 32)] {
        for i in 0..count {
            sve.push_str(&format!(",~{{{bank}{i}}}"));
        }
    }
    sve.push('"');
    let body = call(&sve, "i64");
    let m = lower_for(LINUX_ARM, &body);
    assert!(m.decls.func_by_name("__forge_a64_syscall").is_some());
    for bad in ["p16", "z32", "x0"] {
        refused(LINUX_ARM, &body.replace("p0", bad), ReasonKind::InlineAsm);
    }
    // Another kernel, with other registers and another way to fail.
    refused(DARWIN, &call(arm, "i64"), ReasonKind::InlineAsm);
    refused(LINUX_X86, &call(arm, "i64"), ReasonKind::InlineAsm);
}

/// Three lanes of 32 bits: 12 bytes of memory, not 16.
#[test]
fn vectors_of_three_lanes() {
    let body = "@g = global [4 x i32] [i32 1, i32 2, i32 3, i32 99], align 4\n\
                define i32 @f(i32 %x) {\n  %v = load <3 x i32>, ptr @g, align 4\n  %s = insertelement <3 x i32> poison, i32 %x, i64 0\n  \
                %t = shufflevector <3 x i32> %s, <3 x i32> poison, <3 x i32> zeroinitializer\n  %w = mul <3 x i32> %v, %t\n  \
                store <3 x i32> %w, ptr @g, align 4\n  %e = extractelement <3 x i32> %w, i64 2\n  ret i32 %e\n}\n";
    for header in [DARWIN, LINUX_X86] {
        let m = lower_for(header, body);
        let mut it = Interpreter::new(&m);
        assert_eq!(it.call("f", &[Val::i32(5)]).unwrap()[0], Val::i32(15));
        let g: Vec<u8> = it.data_bytes(m.decls.data_by_name("g").unwrap()).to_vec();
        assert_eq!(g, [5u32, 10, 15, 99].map(u32::to_le_bytes).concat());
    }
}

/// Zig's labeled `switch`: a jump table of block addresses. Only who asks
/// for it gets it: C's computed `goto` stays Clang's.
#[test]
fn jump_tables_of_block_addresses() {
    let zig = LowerOptions { indirect_branches: true, ..LowerOptions::default() };
    let table = "@t = private unnamed_addr constant [3 x ptr] [ptr blockaddress(@f, %a), ptr blockaddress(@f, %b), ptr blockaddress(@f, %a)]\n";
    let direct = format!(
        "{table}define i32 @f(i64 %i) {{\n  %p = getelementptr inbounds [3 x ptr], ptr @t, i64 0, i64 %i\n  %q = load ptr, ptr %p, align 8\n  \
         indirectbr ptr %q, [label %a, label %b, label %a]\na:\n  %r = phi i32 [ 10, %0 ], [ 10, %0 ], [ 30, %b ]\n  ret i32 %r\nb:\n  \
         %c = icmp eq i64 %i, 1\n  br i1 %c, label %a, label %d\nd:\n  ret i32 -1\n}}\n"
    );
    // An address kept in memory between the load of the table and the jump.
    let kept = "define i32 @f(i64 %i) {\n  %s = alloca ptr, align 8\n  %c = icmp eq i64 %i, 0\n  \
                %q = select i1 %c, ptr blockaddress(@f, %a), ptr blockaddress(@f, %b)\n  store ptr %q, ptr %s, align 8\n  \
                %j = load ptr, ptr %s, align 8\n  indirectbr ptr %j, [label %a, label %b]\na:\n  ret i32 10\nb:\n  ret i32 30\n}\n";
    let unused = format!("{table}define i32 @f(i64 %i) {{\n  br label %a\na:\n  ret i32 10\nb:\n  ret i32 30\n}}\n");
    for (body, args) in [(direct.as_str(), &[0i64, 1, 2][..]), (kept, &[0, 1]), (unused.as_str(), &[0])] {
        refused(DARWIN, body, ReasonKind::IndirectBranch);
        for header in [DARWIN, LINUX_X86] {
            let text = format!("{header}{body}");
            let m = lower_module(&parse_module(&text).unwrap(), &zig).unwrap_or_else(|e| panic!("{e}\n{body}")).module;
            forge_ir::verify::verify_module(&m).unwrap();
            for &i in args {
                let want = if i == 1 { 30 } else { 10 };
                assert_eq!(Interpreter::new(&m).call("f", &[Val::i64(i)]).unwrap()[0], Val::i32(want), "{i}\n{body}");
            }
        }
    }
}

/// `@returnAddress()`: a function that reads it stays one.
#[test]
fn return_addresses() {
    let body = "declare ptr @llvm.returnaddress(i32 immarg)\ndefine internal ptr @f() alwaysinline {\n  \
                %r = call ptr @llvm.returnaddress(i32 0)\n  ret ptr %r\n}\ndefine ptr @g() {\n  %r = call ptr @f()\n  ret ptr %r\n}\n";
    for header in [DARWIN, LINUX_X86, LINUX_ARM] {
        let m = lower_for(header, body);
        let (id, f) = m.defined_funcs().find(|(_, f)| f.reads_return_address()).unwrap();
        assert!(f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::ReturnAddress)));
        assert_eq!(m.decls.funcs[id.index()].inline, forge_ir::InlineHint::Never);
    }
}

/// What Zig's `std` does that C does not: saturating shifts, and checks of
/// integers between two widths.
#[test]
fn saturating_shifts_and_odd_overflow_checks() {
    let shift = |name: &str, ty: &str, a: i64, b: i64| {
        let body = format!(
            "declare {ty} @llvm.{name}.sat.{ty}({ty}, {ty})\ndefine i64 @f(i64 %a, i64 %b) {{\n  %x = trunc i64 %a to {ty}\n  %y = trunc i64 %b to {ty}\n  \
             %r = call {ty} @llvm.{name}.sat.{ty}({ty} %x, {ty} %y)\n  %s = sext {ty} %r to i64\n  ret i64 %s\n}}\n"
        );
        run(&body, &[Val::i64(a), Val::i64(b)]).as_i64()
    };
    assert_eq!([shift("sshl", "i32", 3, 4), shift("sshl", "i32", 1, 31), shift("sshl", "i32", -5, 30)], [48, i32::MAX as i64, i32::MIN as i64]);
    assert_eq!([shift("ushl", "i32", 3, 4), shift("ushl", "i32", 3, 31), shift("ushl", "i32", 0, 31)], [48, -1, 0]);
    assert_eq!([shift("sshl", "i8", -1, 7), shift("sshl", "i8", -2, 7), shift("ushl", "i16", 255, 8)], [-128, -128, 0xff00u16 as i16 as i64]);

    // 96 bits, as `std.Io.Duration` adds and multiplies nanoseconds.
    let check = |name: &str, a: i128, b: i128| {
        let body = format!(
            "declare {{ i96, i1 }} @llvm.{name}.with.overflow.i96(i96, i96)\ndefine i64 @f() {{\n  \
             %a = freeze i96 {a}\n  %b = freeze i96 {b}\n  %p = call {{ i96, i1 }} @llvm.{name}.with.overflow.i96(i96 %a, i96 %b)\n  \
             %v = extractvalue {{ i96, i1 }} %p, 0\n  %o = extractvalue {{ i96, i1 }} %p, 1\n  %h = lshr i96 %v, 40\n  %t = trunc i96 %h to i56\n  \
             %w = zext i56 %t to i64\n  %x = select i1 %o, i64 -1, i64 %w\n  ret i64 %x\n}}\n"
        );
        run(&body, &[]).as_i64()
    };
    let top = |v: i128| ((v as u128 >> 40) as i64) & ((1 << 56) - 1);
    let (max, min) = ((1i128 << 95) - 1, -(1i128 << 95));
    assert_eq!(check("sadd", max - 5, 5), top(max));
    assert_eq!(check("sadd", max, 1), -1);
    assert_eq!(check("ssub", min + 7, 7), top(min));
    assert_eq!(check("ssub", min, 1), -1);
    assert_eq!(check("smul", 1 << 50, 1 << 44), top(1 << 94));
    assert_eq!(check("smul", 1 << 50, 1 << 45), -1);
    assert_eq!(check("smul", -(1 << 50), 1 << 45), top(min));
    assert_eq!(check("smul", 1 << 80, 1 << 80), -1);
    assert_eq!(check("umul", 1 << 48, 1 << 47), top(1 << 95));
    assert_eq!(check("umul", 1 << 48, 1 << 48), -1);
    assert_eq!(check("uadd", (1 << 96) - 2, 1), top((1 << 96) - 1));
    assert_eq!(check("uadd", (1 << 96) - 1, 1), -1);
    assert_eq!(check("usub", 3, 4), -1);
}

/// The low bit, independent of the sign, must fill each selected byte.
/// x86 has no packed arithmetic right shift for byte lanes.
#[test]
fn truncate_byte_vectors_to_masks_without_scalar_shifts() {
    for n in [8u32, 16, 32] {
        let bytes = (0..n).map(|i| (i * 73 + 130) & 255).collect::<Vec<_>>();
        let data = bytes.iter().map(|b| format!("i8 {b}")).collect::<Vec<_>>().join(", ");
        let last = n - 1;
        let body = format!(r#"define i64 @f(i32 %x) {{
  %b = trunc i32 %x to i8
  %d = insertelement <{n} x i8> <{data}>, i8 %b, i32 {last}
  %m = trunc <{n} x i8> %d to <{n} x i1>
  %packed = bitcast <{n} x i1> %m to i{n}
  %lo = zext i{n} %packed to i64
  %full = sext <{n} x i1> %m to <{n} x i8>
  %last = extractelement <{n} x i8> %full, i32 {last}
  %wide = zext i8 %last to i64
  %hi = shl i64 %wide, 32
  %r = or i64 %hi, %lo
  ret i64 %r
}}
"#);
        let body = if n == 32 { with_features("+avx,+avx2", &body) } else { body };
        for x in [0, 1, 126, 127, 128, 129, 254, 255] {
            let lo = (0..last).fold(0i64, |v, i| v | i64::from(bytes[i as usize] & 1) << i);
            let want = if x & 1 == 0 { lo } else { lo | (1 << last) | (255 << 32) };
            assert_eq!(run_on(LINUX_X86, &body, &[Val::i32(x)]).as_i64(), want, "{n} lanes, {x}");
        }
        let m = lower_for(LINUX_X86, &body);
        assert!(!insts(&m).iter().any(|i| matches!(i, InstData::VBinary { op: forge_ir::BinaryOp::Sshr, .. })));
    }
}

/// A `<N x i1>` as lanes, as bits and as a constant.
#[test]
fn vector_masks() {
    let f = |body: &str| {
        let body = format!("define i32 @f(i32 %x, i32 %y) {{\n  %a = insertelement <4 x i32> <i32 1, i32 2, i32 3, i32 4>, i32 %x, i32 1\n  %c = icmp ugt <4 x i32> %a, splat (i32 2)\n{body}}}\n");
        run(&body, &[Val::i32(9), Val::i32(0b0101)]).as_i64()
    };
    let bits = "  %n = bitcast <4 x i1> %m to i4\n  %r = zext i4 %n to i32\n  ret i32 %r\n";
    assert_eq!(f(&format!("  %m = and <4 x i1> %c, splat (i1 true)\n{bits}")), 0b1110);
    assert_eq!(f(&format!("  %t = trunc i32 %y to i4\n  %b = bitcast i4 %t to <4 x i1>\n  %m = xor <4 x i1> %c, %b\n{bits}")), 0b1011);
    assert_eq!(f(&format!("  %m = shufflevector <4 x i1> %c, <4 x i1> <i1 1, i1 0, i1 0, i1 0>, <4 x i32> <i32 3, i32 0, i32 4, i32 5>\n{bits}")), 0b0101);
    assert_eq!(f("  %e = extractelement <4 x i1> %c, i32 0\n  %r = zext i1 %e to i32\n  ret i32 %r\n"), 0);
    assert_eq!(f("  %z = zext <4 x i1> %c to <4 x i32>\n  %e = extractelement <4 x i32> %z, i32 3\n  ret i32 %e\n"), 1);
}

/// Two masks side by side, each as the lanes of a compare and as the bits of
/// an integer.
#[test]
fn joined_masks() {
    for n in [4u32, 8, 16, 32] {
        let (all, two) = ((1u64 << n) - 1, 2 * n);
        let (a, b) = (0x9c5a_3ee1 & all, 0x6d72_c98b & all);
        let idx = |from: u32| (0..two).map(|i| format!("i32 {}", (i + from) % two)).collect::<Vec<_>>().join(", ");
        // Lane `i` of the compare is set where bit `i` is.
        let lanes = |v: u64| (0..n).map(|i| format!("i8 {}", if v >> i & 1 != 0 { 100 } else { 0 })).collect::<Vec<_>>().join(", ");
        let compare = format!("  %s = insertelement <{n} x i8> poison, i8 50, i32 0\n  %t = shufflevector <{n} x i8> %s, <{n} x i8> poison, <{n} x i32> zeroinitializer\n");
        let x = |form: &str| match form {
            "lanes" => format!("  %x = icmp sgt <{n} x i8> <{}>, %t\n", lanes(a)),
            _ => format!("  %i = trunc i64 %a to i{n}\n  %x = bitcast i{n} %i to <{n} x i1>\n"),
        };
        let y = |form: &str| match form {
            "lanes" => format!("  %y = icmp sgt <{n} x i8> <{}>, %t\n", lanes(b)),
            "bits" => format!("  %j = trunc i64 %b to i{n}\n  %y = bitcast i{n} %j to <{n} x i1>\n"),
            _ => format!("  %y = and <{n} x i1> <{0}>, <{0}>\n", (0..n).map(|i| format!("i1 {}", b >> i & 1 != 0)).collect::<Vec<_>>().join(", ")),
        };
        for (fx, fy) in [("lanes", "lanes"), ("lanes", "bits"), ("bits", "lanes"), ("bits", "bits"), ("bits", "constant"), ("lanes", "constant")] {
            for (from, want) in [(0, b << n | a), (n, a << n | b)] {
                if from != 0 && n > 8 {
                    continue; // Only in order past 16 lanes.
                }
                let body = format!(
                    "define i64 @f(i64 %a, i64 %b) {{\n{compare}{}{}  %z = shufflevector <{n} x i1> %x, <{n} x i1> %y, <{two} x i32> <{}>\n  \
                     %r = bitcast <{two} x i1> %z to i{two}\n{}}}\n",
                    x(fx),
                    y(fy),
                    idx(from),
                    if two == 64 { "  ret i64 %r\n".into() } else { format!("  %e = zext i{two} %r to i64\n  ret i64 %e\n") }
                );
                let wide = n == 32;
                let args = [Val::i64(a as i64), Val::i64(b as i64)];
                let got = if wide { run_on(LINUX_X86, &with_features("+avx,+avx2", &body), &args) } else { run(&body, &args) };
                assert_eq!(got.as_i64() as u64, want, "{n} {fx} {fy} from {from}\n{body}");
            }
        }
    }
}

/// Half lanes are 16-bit integers to the lane operations.
#[test]
fn half_lane_structures() {
    for (lanes, n) in [(8u32, 2usize), (8, 3), (8, 4), (4, 2), (4, 3), (4, 4)] {
        let v = format!("<{lanes} x half>");
        let ret = format!("{{ {} }}", vec![v.clone(); n].join(", "));
        let of = |k: usize, lane: u32| format!("  %v{k} = extractvalue {ret} %s, {k}\n  %b{k} = bitcast {v} %v{k} to <{lanes} x i16>\n  %e{k} = extractelement <{lanes} x i16> %b{k}, i32 {lane}\n  %z{k} = zext i16 %e{k} to i64\n");
        let sum: String = (1..n).map(|k| format!("  %h{k} = shl i64 %z{k}, {}\n  %s{k} = or i64 %s{}, %h{k}\n", 16 * k, k - 1)).collect();
        let data = "@g = global [4 x i16] [i16 15361, i16 -14334, i16 32003, i16 4], align 2\n";
        let want = [15361u64, 0xc802, 32003, 4][..n].iter().rev().fold(0, |acc, x| acc << 16 | x);
        let dup = format!(
            "{data}declare {ret} @llvm.aarch64.neon.ld{n}r.v{lanes}f16.p0(ptr)\n\
             define i64 @f() {{\n  %s = call {ret} @llvm.aarch64.neon.ld{n}r.v{lanes}f16.p0(ptr @g)\n{}  %s0 = or i64 %z0, 0\n{sum}  ret i64 %s{}\n}}\n",
            (0..n).map(|k| of(k, lanes - 1)).collect::<String>(),
            n - 1
        );
        let params = vec![v.clone(); n].join(", ");
        let zeros = vec![format!("{v} zeroinitializer"); n].join(", ");
        let lane = format!(
            "{data}declare {ret} @llvm.aarch64.neon.ld{n}lane.v{lanes}f16.p0({params}, i64, ptr)\n\
             define i64 @f() {{\n  %s = call {ret} @llvm.aarch64.neon.ld{n}lane.v{lanes}f16.p0({zeros}, i64 2, ptr @g)\n{}  %s0 = or i64 %z0, 0\n{sum}  ret i64 %s{}\n}}\n",
            (0..n).map(|k| of(k, 2)).collect::<String>(),
            n - 1
        );
        for body in [dup, lane] {
            assert_eq!(run_on(LINUX_ARM, &body, &[]).as_i64() as u64, want, "{body}");
        }
    }
}

/// The features of a function beyond those of every processor of the target
/// go with it, so that it is not inlined into one without them.
#[test]
fn target_features() {
    let of = |header: &str, features: &str| {
        let m = lower_for(header, &with_features(features, "define void @f() {\n  ret void\n}\n"));
        m.decls.func(m.decls.func_by_name("f").unwrap()).target_features.is_some()
    };
    assert!(!of(LINUX_X86, "+cx8,+fxsr,+mmx,+sse,+sse2,+x87"));
    assert!(of(LINUX_X86, "+sse,+sse2,+avx,+avx2"));
    assert!(!of(LINUX_ARM, "+fp-armv8,+neon,+outline-atomics,+v8a"));
    assert!(of(LINUX_ARM, "+neon,+aes"));
    assert!(!of(DARWIN, "+neon,+aes"));
}

#[test]
fn spin_loop_instructions_survive_optimization() {
    use object::{Object as _, ObjectSection as _};
    let isb = "declare void @llvm.aarch64.isb(i32)\n\
               define void @spin(i32 %n) {\n  call void @llvm.aarch64.isb(i32 15)\n  ret void\n}\n";
    let pause = "declare void @llvm.x86.sse2.pause()\n\
                 define void @spin() {\n  call void @llvm.x86.sse2.pause()\n  ret void\n}\n";
    for (header, triple, ir, instruction) in [
        (DARWIN, "arm64-apple-macosx15.0.0", isb, &[0xdf, 0x3f, 0x03, 0xd5][..]),
        (LINUX_ARM, "aarch64-unknown-linux-gnu", isb, &[0xdf, 0x3f, 0x03, 0xd5]),
        (LINUX_X86, "x86_64-unknown-linux-gnu", pause, &[0xf3, 0x90]),
    ] {
        for opt_level in [forge::OptLevel::O0, forge::OptLevel::O3] {
            let options = forge::CompileOptions { triple: triple.into(), opt_level, ..Default::default() };
            let bytes = forge::compile_module(lower_for(header, ir), &options).unwrap();
            let file = object::File::parse(&*bytes).unwrap();
            let code = file.sections().find(|s| s.kind() == object::SectionKind::Text && s.size() > 0).unwrap().data().unwrap();
            assert!(code.windows(instruction.len()).any(|w| w == instruction), "{triple} {opt_level:?}: {code:x?}");
        }
    }
    refused(LINUX_X86, isb, ReasonKind::Intrinsic);
    refused(LINUX_ARM, pause, ReasonKind::Intrinsic);
    for value in ["0", "16", "%n"] {
        refused(LINUX_ARM, &isb.replace("i32 15", &format!("i32 {value}")), ReasonKind::Intrinsic);
    }
    refused(LINUX_ARM, &isb.replace("i32", "i64"), ReasonKind::Intrinsic);
    refused(LINUX_X86, &pause.replacen("pause()", "pause(i32)", 1).replace("pause()", "pause(i32 0)"), ReasonKind::Intrinsic);
}

/// Instructions of `core::arch` and `arm_neon.h` that have their own names.
#[test]
fn target_intrinsics() {
    let neon = "declare <4 x i32> @llvm.aarch64.neon.vsri.v4i32(<4 x i32>, <4 x i32>, i32)\n\
                define <4 x i32> @f(<4 x i32> %a, <4 x i32> %b) {\n  %r = call <4 x i32> @llvm.aarch64.neon.vsri.v4i32(<4 x i32> %a, <4 x i32> %b, i32 12)\n  ret <4 x i32> %r\n}\n";
    let m = lower_for(LINUX_ARM, neon);
    assert!(m.decls.funcs.iter().any(|d| d.name == "__forge_a64_raw_6f344400_Dnt_v128v128v128"));
    refused(LINUX_X86, neon, ReasonKind::Intrinsic);
    // The shift count must be a constant.
    refused(LINUX_ARM, &neon.replace("(<4 x i32> %a, <4 x i32> %b) {", "(<4 x i32> %a, <4 x i32> %b, i32 %n) {").replace("i32 12)", "i32 %n)"), ReasonKind::Intrinsic);

    let pair = "declare { <4 x i32>, <4 x i32> } @llvm.aarch64.neon.ld2lane.v4i32.p0(<4 x i32>, <4 x i32>, i64, ptr)\n\
                define i32 @f(i32 %x) {\n  %p = alloca [2 x i32], align 4\n  store i32 %x, ptr %p, align 4\n  %q = getelementptr i8, ptr %p, i64 4\n  store i32 5, ptr %q, align 4\n  \
                %s = call { <4 x i32>, <4 x i32> } @llvm.aarch64.neon.ld2lane.v4i32.p0(<4 x i32> splat (i32 1), <4 x i32> splat (i32 2), i64 3, ptr %p)\n  \
                %a = extractvalue { <4 x i32>, <4 x i32> } %s, 0\n  %b = extractvalue { <4 x i32>, <4 x i32> } %s, 1\n  %c = shl <4 x i32> %a, %b\n  \
                %d = extractelement <4 x i32> %c, i32 3\n  %e = extractelement <4 x i32> %c, i32 2\n  %r = add i32 %d, %e\n  ret i32 %r\n}\n";
    let m = lower_for(LINUX_ARM, pair);
    assert_eq!(Interpreter::new(&m).call("f", &[Val::i32(3)]).unwrap()[0], Val::i32((3 << 5) + (1 << 2)));
}

/// Clang's objects pass a named `__m256` or `__m512` of a variadic function on
/// the stack, unlike any other.
#[test]
fn refused_wide_arguments_of_variadic_functions() {
    for (ty, features) in [("<8 x float>", "+avx"), ("<4 x i64>", "+avx,+avx2"), ("<8 x double>", "+avx,+avx2,+avx512f")] {
        let callee = |dots: &str| with_features(features, &format!("define i32 @f({ty} %v, i32 %n{dots}) {{\n  ret i32 %n\n}}\n"));
        let caller = |dots: &str, callee: &str| {
            with_features(features, &format!("declare i32 @g({ty}, i32{dots})\ndefine i32 @f(ptr %p) {{\n  %v = load {ty}, ptr %p, align 64\n  %r = call i32 {callee}@g({ty} %v, i32 1)\n  ret i32 %r\n}}\n"))
        };
        lower_for(LINUX_X86, &callee(""));
        lower_for(LINUX_X86, &caller("", ""));
        refused(LINUX_X86, &callee(", ..."), ReasonKind::WideVector);
        refused(LINUX_X86, &caller(", ...", &format!("({ty}, i32, ...) ")), ReasonKind::WideVector);
        // The call alone, through a pointer.
        let indirect = with_features(features, &format!("define i32 @f(ptr %p, ptr %g) {{\n  %v = load {ty}, ptr %p, align 64\n  %r = call i32 ({ty}, ...) %g({ty} %v)\n  ret i32 %r\n}}\n"));
        refused(LINUX_X86, &indirect, ReasonKind::WideVector);
    }
    // Vectors of 128 bits do go in registers.
    lower_for(LINUX_X86, "define i32 @f(<4 x float> %v, i32 %n, ...) {\n  ret i32 %n\n}\n");
}

/// 256-bit vectors that do not go in registers alone, and those a function has
/// no such registers for, which its processor's name decides too.
#[test]
fn refused_wide_vectors_between_functions() {
    let on = |cpu: &str, body: &str| format!("{}\nattributes #0 = {{ \"target-cpu\"=\"{cpu}\" }}\n", body.replace(") {", ") #0 {"));
    let register = "define fastcc <4 x i64> @f(<4 x i64> %v) {\n  ret <4 x i64> %v\n}\n";
    for cpu in ["x86-64-v3", "haswell", "znver4"] {
        lower_for(LINUX_X86, &on(cpu, register));
    }
    let nine = format!("define fastcc void @f({}) {{\n  ret void\n}}\n", ["<4 x i64>"; 9].join(", "));
    let pair = "define fastcc { <4 x i64>, <4 x i64> } @f(ptr %p) {\n  %v = load { <4 x i64>, <4 x i64> }, ptr %p\n  ret { <4 x i64>, <4 x i64> } %v\n}\n";
    let wider = "define fastcc <8 x i64> @f(<8 x i64> %v) {\n  ret <8 x i64> %v\n}\n";
    for body in [&nine, pair, wider] {
        refused(LINUX_X86, &on("x86-64-v3", body), ReasonKind::WideVector);
    }
    for cpu in ["x86-64", "x86-64-v2", "sandybridge", "unknown"] {
        refused(LINUX_X86, &on(cpu, register), ReasonKind::WideVector);
    }
}

/// The names of the backend's own operations are not for programs.
#[test]
fn reserved_names() {
    for name in ["__forge_x86_paddd", "__forge_a64_aese"] {
        refused(LINUX_X86, &format!("declare void @{name}()\ndefine void @f() {{\n  call void @{name}()\n  ret void\n}}\n"), ReasonKind::Other);
    }
}

/// The three inline assembly shapes without machine code.
#[test]
fn harmless_inline_asm() {
    let m = lower("define void @f() {\n  call void asm sideeffect \"\", \"~{memory}\"()\n  ret void\n}\n");
    assert!(insts(&m).iter().any(|i| matches!(i, InstData::Fence { .. })));
    let barrier = "define i32 @f(i32 %a) {\n  %r = call i32 asm sideeffect \"\", \"=r,0\"(i32 %a)\n  ret i32 %r\n}\n";
    assert_eq!(run(barrier, &[Val::i32(7)]), Val::i32(7));
    assert!(insts(&lower(barrier)).iter().any(|i| matches!(i, InstData::Load { flags, .. } if flags.contains(MemFlags::VOLATILE))));
    let m = lower("define void @f() {\n  call void asm sideeffect \".p2align 4\", \"\"()\n  ret void\n}\n");
    assert_eq!(insts(&m).len(), 1);
}

#[test]
fn line_tables() {
    let m = lower(
        "define i32 @f(i32 %a) !dbg !4 {\n  %r = add i32 %a, 1, !dbg !8\n  ret i32 %r, !dbg !9\n}\n\
         !llvm.dbg.cu = !{!0}\n!llvm.module.flags = !{!2, !3}\n\
         !0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, producer: \"cc\", isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug)\n\
         !1 = !DIFile(filename: \"a.c\", directory: \"/src\")\n!2 = !{i32 7, !\"Dwarf Version\", i32 4}\n!3 = !{i32 2, !\"Debug Info Version\", i32 3}\n\
         !4 = distinct !DISubprogram(name: \"f\", scope: !1, file: !1, line: 3, type: !5, scopeLine: 3, spFlags: DISPFlagDefinition, unit: !0)\n\
         !5 = !DISubroutineType(types: !6)\n!6 = !{null}\n!7 = distinct !DILexicalBlock(scope: !4, file: !1, line: 4, column: 3)\n\
         !8 = !DILocation(line: 5, column: 7, scope: !7)\n!9 = !DILocation(line: 6, column: 3, scope: !4)\n",
    );
    let text = forge_ir::print::module_to_string(&m);
    assert!(text.contains("a.c"), "{text}");
    let (_, f) = m.defined_funcs().next().unwrap();
    let lines: Vec<u32> = f.locs.iter().filter(|&&l| l != 0).map(|&l| forge_ir::unpack_loc(l).1).collect();
    assert!(lines.contains(&5) && lines.contains(&6), "{lines:?}");
}

#[track_caller]
fn refused(header: &str, body: &str, want: ReasonKind) {
    match try_lower(header, body) {
        Err(LowerError::Unsupported(r)) => {
            assert_eq!(r.kind, want, "{r}\n{body}");
            assert!(r.to_string().starts_with(want.name()));
        }
        Err(e) => panic!("{e}\n{body}"),
        Ok(_) => panic!("accepted, expected {want:?}\n{body}"),
    }
}

/// `clang` has two places on the stack of macOS for what comes after an `i1`,
/// `i8` or `i16` member of an aggregate, and for an array of one member that
/// `alignstack` moves. Refused there, in the function and in whatever calls
/// it, and nowhere else.
#[test]
fn refused_members_with_two_places() {
    const D: &str = "double";
    // Parameters after some `i64`s, and whether one has two places.
    let cases: [(usize, &[&str], bool); 41] = [
        (8, &["[4 x i16]", "i16"], true),
        (4, &["[4 x i16]", "i8"], false),
        (5, &["[4 x i16]", "i64"], false),
        (5, &["[4 x i16]", "i32"], false),
        (5, &["[4 x i16]", "i16"], true),
        (6, &["[4 x i16]"], true),
        (8, &["{ i8 }", "i64"], false),
        (8, &["{ i8 }", "i8 signext"], true),
        (8, &["{ i1, i8 }"], true),
        (8, &["{ i8, i7 }"], false),
        (8, &["{ i7, i8, i8 }"], true),
        (8, &["{ i8, i32, i16 }"], false),
        (8, &["{ i8, i32, i16 }", "i8"], true),
        (8, &["[2 x { i8, i8 }]"], true),
        (8, &["{ i32, { { i16 }, i8 } }"], true),
        (8, &["{ {}, i16, [0 x i32] }"], false),
        (8, &["{ {}, i16, [0 x i32], i16 }"], true),
        // The other registers are free, or not.
        (8, &["{ i16, half }"], false),
        (8, &[D, D, D, D, D, D, D, D, "{ i16, half }"], true),
        (8, &[D, D, D, D, D, D, D, D, "{ i16, float }"], false),
        // What does not fit in registers leaves none to the next ones.
        (5, &["[2 x i64]", "[2 x i8]"], false),
        (7, &["[2 x i64]", "[2 x i8]"], true),
        (7, &["i128", "[2 x i8]"], true),
        (6, &["i128", "[2 x i8]"], true),
        // The three `half` stay together, and end in the middle of 4 bytes.
        (8, &[D, D, D, D, D, D, D, "[3 x half]", "{ i16 }"], true),
        (8, &[D, D, D, D, D, D, "[2 x half]", "{ i16 }"], false),
        // The result pointer has a register of its own.
        (0, &["ptr noalias sret(i64)", "i64", "i64", "i64", "i64", "i64", "i64", "i64", "[2 x i8]"], false),
        // C has scalars, of any width.
        (8, &["i8 signext", "i16", "i1 zeroext", "i7 signext", "i12", "i8"], false),
        (8, &["[3 x i12]", "{ i7, i7 }", "[2 x i32]", "i8"], false),
        (8, &["[2 x half]", "[3 x float]", "i8"], false),
        // One selector has the place `alignstack` says, and one its own.
        (8, &[D, D, D, D, D, D, D, D, "float", "[1 x float] alignstack(8)"], true),
        (8, &["i32", "[1 x i64] alignstack(4)"], true),
        (8, &["i64", D, D, D, D, D, D, D, D, "[1 x <4 x i32>] alignstack(8)"], true),
        // Both are the same one, or it is in a register, or no block.
        (8, &["i64", "i64", D, D, D, D, D, D, D, D, "[1 x <4 x i32>] alignstack(8)"], false),
        (8, &[D, D, D, D, D, D, D, D, "[1 x float] alignstack(8)", "i8"], false),
        (8, &["i32", D, D, D, D, D, D, D, "[1 x float] alignstack(8)"], false),
        (8, &["i32", "[1 x i32] alignstack(8)", "i8"], false),
        // More members move together for both, and what follows them too.
        (8, &["i32", "[2 x i64] alignstack(4)", "i32", "[1 x i64] alignstack(8)"], false),
        (8, &["i8", "[2 x i64] alignstack(1)", "i32"], false),
        (8, &["i8", "[2 x i64]", "{ i8 }"], false),
        (8, &["i8", "[2 x i64] alignstack(1)", "{ i8 }"], true),
    ];
    // A function, a call of it from another module and one through a pointer.
    let uses = |types: &[&str], cc: &str, dots: &str, more: &str| {
        let params = types.join(", ") + dots;
        let attrs = [" signext", " zeroext", " noalias sret(i64)", " alignstack(1)", " alignstack(4)", " alignstack(8)"];
        let ty = attrs.iter().fold(params.clone(), |ty, attr| ty.replace(attr, ""));
        let args = types.iter().map(|t| format!("{t} {}", if t.starts_with("ptr") { "%p" } else { "poison" })).collect::<Vec<_>>().join(", ") + more;
        [
            format!("define {cc} void @f({params}) {{\n  ret void\n}}\n"),
            format!("declare {cc} void @g({params})\ndefine void @f(ptr %p) {{\n  call {cc} void ({ty}) @g({args})\n  ret void\n}}\n"),
            format!("define void @f(ptr %p) {{\n  call {cc} void ({ty}) %p({args})\n  ret void\n}}\n"),
        ]
    };
    let optimized = LowerOptions { optimized_clang: true, ..LowerOptions::default() };
    for (longs, rest, two_places) in cases {
        let types = [&vec!["i64"; longs], rest].concat();
        let check = |bodies: &[String]| {
            for body in bodies {
                lower_for(LINUX_ARM, body);
                if two_places {
                    refused(DARWIN, body, ReasonKind::AbiAttribute);
                    let e = try_lower(DARWIN, body).err().unwrap();
                    assert!(e.to_string().contains("two places"), "{e}\n{body}");
                    // `forge cc` stands for a `clang` that has the first place.
                    lower_module(&parse_module(&format!("{DARWIN}{body}")).unwrap(), &optimized).unwrap_or_else(|e| panic!("{e}\n{body}"));
                } else {
                    lower(body);
                }
            }
        };
        for cc in ["", "fastcc", "swiftcc"] {
            check(&uses(&types, cc, "", ""));
        }
        // Named arguments, and an anonymous one: 4 bytes apart for every `clang`.
        check(&uses(&types, "", ", ...", ", [4 x i16] poison"));
        // The address of a local function can be in another module.
        check(&uses(&types, "internal fastcc", "", "")[..1]);
    }
    // Slots of 8 bytes.
    let body = &uses(&[&["i64"; 6][..], &["[4 x i16]", "i16"]].concat(), "", "", "")[0];
    lower_for(DARWIN_X86, body);
    lower_for(LINUX_X86, body);
    refused(DARWIN, "define void @f([0 x i16] %a) {\n  ret void\n}\n", ReasonKind::AbiAttribute);
    // Wherever it is: Forge has no block of one `i128`, and no `clang` looks at
    // the attribute of an anonymous argument.
    refused(DARWIN, "define void @f([1 x i128] alignstack(8) %a) {\n  ret void\n}\n", ReasonKind::AbiAttribute);
    let anonymous = |ty: &str| format!("define void @f(ptr %p) {{\n  call void (i32, ...) %p(i32 1, {ty} alignstack(8) poison)\n  ret void\n}}\n");
    refused(DARWIN, &anonymous("[1 x <4 x i32>]"), ReasonKind::AbiAttribute);
    for ty in ["[2 x <4 x i32>]", "[1 x float]", "[1 x i64]", "<4 x i32>"] {
        lower(&anonymous(ty));
    }
}

/// A function attribute on an otherwise trivial definition.
fn with_attr(attr: &str) -> String {
    format!("define void @f() {attr} {{\n  ret void\n}}\n")
}

fn with_flag(key: &str, v: u32) -> String {
    format!("define void @f() {{\n  ret void\n}}\n!llvm.module.flags = !{{!0}}\n!0 = !{{i32 8, !\"{key}\", i32 {v}}}\n")
}

#[test]
fn refused_invalid_shuffle_widths() {
    for count in [0, 17, 160, u32::MAX] {
        let body = format!(
            "define void @f() {{\n  %x = shufflevector <32 x i32> zeroinitializer, <32 x i32> poison, <{count} x i32> zeroinitializer\n  ret void\n}}\n"
        );
        refused(DARWIN, &body, ReasonKind::WideVector);
    }
    for count in [0, 65, u32::MAX] {
        let body = format!("define void @f() {{\n  %x = shufflevector <4 x i1> zeroinitializer, <4 x i1> poison, <{count} x i32> poison\n  ret void\n}}\n");
        refused(DARWIN, &body, ReasonKind::VectorMask);
    }
}

#[test]
fn refused_types_and_vectors() {
    use ReasonKind::*;
    for ty in ["ppc_fp128", "x86_fp80", "bfloat"] {
        refused(LINUX_X86, &format!("define void @f(ptr %p) {{\n  %x = load {ty}, ptr %p, align 16\n  ret void\n}}\n"), FloatFormat);
    }
    refused(DARWIN, "define void @f(ptr %p) {\n  %x = load <256 x i32>, ptr %p, align 1024\n  ret void\n}\n", WideVector);
    refused(DARWIN, "define i1 @f(ptr %p, i32 %i) {\n  %x = load <4 x i1>, ptr %p, align 1\n  %e = extractelement <4 x i1> %x, i32 %i\n  ret i1 %e\n}\n", VectorMask);
    refused(DARWIN, "define void @f(ptr %p) {\n  %x = load i200, ptr %p, align 8\n  store i200 %x, ptr %p, align 8\n  ret void\n}\n", Type);
    refused(DARWIN, "define void @f(ptr %p) {\n  %x = load ptr addrspace(3), ptr %p, align 8\n  ret void\n}\n", Type);
}

/// Blood gives a function its processor, and no list of features.
#[test]
fn processors_have_their_features() {
    let body = |attrs: &str| {
        format!(
            "declare <32 x i8> @llvm.x86.avx2.pshuf.b(<32 x i8>, <32 x i8>)\ndefine i64 @f(i64 %x) {attrs} {{\n\
             \x20 %a = insertelement <4 x i64> zeroinitializer, i64 %x, i32 0\n  %b = bitcast <4 x i64> %a to <32 x i8>\n\
             \x20 %c = call <32 x i8> @llvm.x86.avx2.pshuf.b(<32 x i8> %b, <32 x i8> zeroinitializer)\n\
             \x20 %d = bitcast <32 x i8> %c to <4 x i64>\n  %r = extractelement <4 x i64> %d, i32 0\n  ret i64 %r\n}}\n"
        )
    };
    let of = |attrs: &str| {
        let l = try_lower(LINUX_X86, &body(attrs)).unwrap_or_else(|e| panic!("{attrs}: {e}"));
        let decls = &l.module.decls;
        decls.func(decls.func_by_name("f").unwrap()).target_features().join(" ")
    };
    let v3 = of("\"target-cpu\"=\"x86-64-v3\"");
    assert_eq!(v3, "avx avx2 bmi1 bmi2 cmpxchg16b f16c fma lahfsahf lzcnt movbe popcnt sse3 sse4.1 sse4.2 ssse3 xsave");
    // AVX2 has the registers of AVX, listed or not.
    assert_eq!(of("\"target-features\"=\"+avx2\""), "avx avx2 sse3 sse4.1 sse4.2 ssse3");
    assert_eq!(of("\"target-cpu\"=\"x86-64-v3\" \"target-features\"=\"+avx2\""), v3);
    for attrs in
        ["", "\"target-cpu\"=\"x86-64\"", "\"target-cpu\"=\"x86-64-v2\"", "\"target-cpu\"=\"x86-64-v3\" \"target-features\"=\"-avx\""]
    {
        refused(LINUX_X86, &body(attrs), ReasonKind::Intrinsic);
    }
}

#[test]
fn refused_control_flow() {
    use ReasonKind::*;
    refused(DARWIN, "define void @f() {\n  callbr void asm sideeffect \"\", \"!i\"() to label %a [label %b]\na:\n  ret void\nb:\n  ret void\n}\n", CallBr);
    refused(DARWIN, "define void @f(ptr %p) {\n  indirectbr ptr %p, [label %a]\na:\n  ret void\n}\n", IndirectBranch);
    refused(DARWIN, "@t = constant ptr blockaddress(@f, %a)\ndefine void @f() {\n  br label %a\na:\n  ret void\n}\n", IndirectBranch);
    refused(DARWIN, "define void @f(i32 %n) {\n  %a = alloca i8, i32 %n, align 1\n  store i8 0, ptr %a, align 1\n  ret void\n}\n", DynamicAlloca);
    refused(DARWIN, "declare ptr @llvm.stacksave.p0()\ndefine void @f() {\n  %s = call ptr @llvm.stacksave.p0()\n  ret void\n}\n", DynamicAlloca);
    refused(DARWIN, "declare void @g()\ndefine void @f() {\n  musttail call void @g()\n  ret void\n}\n", MustTail);
    // The thunk of a variadic method passes on what it does not know.
    let thunk = "declare i32 @_ZN1B1fEz(ptr, ...)\ndefine linkonce_odr i32 @_ZThn16_N1B1fEz(ptr %this, ...) {\n  \
        %t = getelementptr inbounds i8, ptr %this, i64 -16\n  %r = musttail call i32 (ptr, ...) @_ZN1B1fEz(ptr %t, ...)\n  ret i32 %r\n}\n";
    refused(DARWIN, thunk, MustTail);
    for name in ["setjmp", "_setjmp", "sigsetjmp", "vfork"] {
        refused(DARWIN, &format!("declare i32 @{name}(ptr)\ndefine i32 @f(ptr %p) {{\n  %r = call i32 @{name}(ptr %p)\n  ret i32 %r\n}}\n"), ReturnsTwice);
    }
    refused(DARWIN, "declare i32 @g() returns_twice\ndefine i32 @f() {\n  %r = call i32 @g()\n  ret i32 %r\n}\n", ReturnsTwice);
}

#[test]
fn plain_aarch64_linux_platform_requires_an_inactive_abi() {
    let identity = r#"define void @f() { ret void }
!llvm.module.flags = !{!0, !1, !2}
!0 = !{i32 1, !"aarch64-elf-pauthabi-platform", i32 268435458}
!1 = !{i32 1, !"aarch64-elf-pauthabi-version", i32 0}
!2 = !{i32 1, !"ptrauth-elf-got", i32 0}
"#;
    lower_for(LINUX_ARM, identity);
    for other in [
        identity.replace("268435458", "1"),
        identity.replace("version\", i32 0", "version\", i32 1"),
        identity.replace("got\", i32 0", "got\", i32 1"),
        identity.replace("got\", i32 0", "got\", i32 1").replace("ptrauth-elf-got", "ptrauth-init-fini"),
        with_flag("aarch64-elf-pauthabi-platform", 268435458),
    ] {
        refused(LINUX_ARM, &other, ReasonKind::ControlFlowProtection);
    }
    refused(LINUX_X86, identity, ReasonKind::ControlFlowProtection);
}

#[test]
fn refused_attributes_and_flags() {
    use ReasonKind::*;
    for (attr, want) in [
        ("\"no-builtins\"", NoBuiltins), ("\"no-builtin-memcpy\"", NoBuiltins), ("strictfp", StrictFp), ("naked", Naked), ("noinline optnone", OptNone),
        ("\"probe-stack\"=\"inline-asm\" \"stack-probe-size\"=\"4095\"", StackProbe), ("\"sign-return-address\"=\"all\"", ControlFlowProtection),
        ("\"branch-target-enforcement\"=\"true\"", ControlFlowProtection), ("sanitize_address", Sanitizer),
        ("prefix i32 1", PrefixPrologue), ("prologue i32 1", PrefixPrologue), ("!kcfi_type !0", Kcfi), ("!func_sanitize !0", Sanitizer),
        ("\"patchable-function-entry\"=\"2\"", Other),
    ] {
        let tail = if attr.starts_with('!') { "!0 = !{i32 1}\n" } else { "" };
        refused(DARWIN, &format!("{}{tail}", with_attr(attr)), want);
    }
    for (key, header) in [
        ("cf-protection-branch", LINUX_X86), ("cf-protection-return", LINUX_X86), ("branch-target-enforcement", LINUX_ARM),
        ("sign-return-address", LINUX_ARM), ("guarded-control-stack", LINUX_ARM),
    ] {
        refused(header, &with_flag(key, 1), ControlFlowProtection);
        lower_for(header, &with_flag(key, 0));
    }
    refused(LINUX_X86, &with_flag("kcfi", 1), Kcfi);
}

/// `-fstack-clash-protection`: the code generators probe every large frame, so
/// only a function that wants probes closer to each other is refused.
#[test]
fn stack_clash_protection() {
    let inline = "\"probe-stack\"=\"inline-asm\"";
    for header in [LINUX_X86, LINUX_ARM, DARWIN] {
        lower_for(header, &with_attr(inline));
        for size in ["16384", "65536"] {
            lower_for(header, &with_attr(&format!("{inline} \"stack-probe-size\"=\"{size}\"")));
        }
        for size in ["1024", "4095", "-1", "x"] {
            refused(header, &with_attr(&format!("\"stack-probe-size\"=\"{size}\" {inline}")), ReasonKind::StackProbe);
            lower_for(header, &with_attr(&format!("\"stack-probe-size\"=\"{size}\"")));
        }
        // In an attribute group, as Clang writes them.
        lower_for(header, &format!("define void @f() #0 {{\n  ret void\n}}\nattributes #0 = {{ nounwind {inline} }}\n"));
        refused(header, &format!("define void @f() #0 {{\n  ret void\n}}\nattributes #0 = {{ {inline} \"stack-probe-size\"=\"512\" }}\n"), ReasonKind::StackProbe);
        // A frame whose size is not constant has no probes.
        let dynamic = format!("define void @f(i32 %n) {inline} {{\n  %a = alloca i8, i32 %n, align 1\n  store i8 0, ptr %a, align 1\n  ret void\n}}\n");
        refused(header, &dynamic, ReasonKind::DynamicAlloca);
    }
    for header in [LINUX_X86, LINUX_ARM, DARWIN] {
        let m = lower_for(
            header,
            &with_attr(&format!("{inline} \"stack-probe-size\"=\"4096\"")),
        );
        assert_eq!(m.decls.probe_stack_4k, header == DARWIN);
    }
}

#[test]
fn refused_calls() {
    use ReasonKind::*;
    refused(DARWIN, "declare swifttailcc void @g()\ndefine void @f() {\n  call swifttailcc void @g()\n  ret void\n}\n", CallingConvention);
    refused(DARWIN, "declare void @g()\ndefine void @f() {\n  call void @g() [ \"kcfi\"(i32 1) ]\n  ret void\n}\n", Kcfi);
    refused(DARWIN, "declare void @g()\ndefine void @f() {\n  call void @g() [ \"deopt\"(i32 1) ]\n  ret void\n}\n", OperandBundle);
    refused(DARWIN, "declare void @g() \ndefine void @f() {\n  call void @g() nobuiltin\n  ret void\n}\n", NoBuiltins);
    for attr in ["inreg", "inalloca(i32)", "preallocated(i32)"] {
        let ty = if attr == "inreg" { "i32" } else { "ptr" };
        refused(LINUX_X86, &format!("define void @f({ty} {attr} %a) {{\n  ret void\n}}\n"), AbiAttribute);
    }
    refused(LINUX_ARM, "define i32 @f(ptr %ap) {\n  %a = va_arg ptr %ap, i32\n  ret i32 %a\n}\n", VaArg);
    refused(LINUX_X86, "define i32 @f(ptr %ap) {\n  %a = va_arg ptr %ap, i32\n  ret i32 %a\n}\n", VaArg);
    refused(
        DARWIN,
        "declare double @llvm.experimental.constrained.fadd.f64(double, double, metadata, metadata)\n\
         define double @f(double %a) {\n  %r = call double @llvm.experimental.constrained.fadd.f64(double %a, double %a, metadata !\"round.dynamic\", metadata !\"fpexcept.strict\")\n  ret double %r\n}\n",
        StrictFp,
    );
    refused(DARWIN, "declare ptr @llvm.returnaddress(i32)\ndefine ptr @f() {\n  %r = call ptr @llvm.returnaddress(i32 1)\n  ret ptr %r\n}\n", Intrinsic);
    refused(
        DARWIN,
        "declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)\ndefine void @f(ptr %a, ptr %b, i64 %n) {\n  call void @llvm.memcpy.p0.p0.i64(ptr %a, ptr %b, i64 %n, i1 true)\n  ret void\n}\n",
        VolatileMemIntrinsic,
    );
    for (template, constraints) in [("nop", "~{x0}"), ("mov x0, x1", ""), ("dmb ish", "~{memory}"), (".byte 0", "")] {
        let call = format!("define void @f() {{\n  call void asm sideeffect \"{template}\", \"{constraints}\"()\n  ret void\n}}\n");
        refused(DARWIN, &call, InlineAsm);
    }
    // Only a symbol the object wants, and does not define, is not code.
    for asm in ["nop", ".globl foo; foo: ret", ".globl f", ".globl foo\"\nmodule asm \".data", ".weak foo"] {
        refused(LINUX_X86, &format!("module asm \"{asm}\"\ndefine void @f() {{\n  ret void\n}}\n"), InlineAsm);
    }
}

#[test]
fn tentative_data_preserves_size_alignment_and_references() {
    let source = "@c = common global [3 x i32] zeroinitializer, align 16\ndefine ptr @f() {\n  ret ptr @c\n}\n";
    for target in [DARWIN, LINUX_ARM, LINUX_X86] {
        let m = lower_for(target, source);
        let d = m.decls.data(m.decls.data_by_name("c").unwrap());
        assert_eq!(d.kind, forge_ir::DataKind::Common);
        assert_eq!((d.bytes.len(), d.align), (12, 16));
        forge_ir::verify::verify_module(&m).unwrap();
        for bad in [
            "@c = common constant i32 0, align 4\n",
            "@c = common thread_local global i32 0, align 4\n",
            "@c = common global i32 1, align 4\n",
            "@c = common global i32 0, section \"foo\", align 4\n",
            "@c = common global [0 x i32] zeroinitializer\n",
            "@c = common global ptr @c, align 8\n",
        ] {
            refused(target, bad, ReasonKind::CommonLinkage);
        }
    }
    refused(
        DARWIN,
        "@c = common global i32 0, align 65536\n",
        ReasonKind::CommonLinkage,
    );
}

#[test]
fn refused_symbols_and_data() {
    use ReasonKind::*;
    refused(DARWIN, "define void @f() section \"__TEXT,__x\" {\n  ret void\n}\n", FunctionSection);
    refused(LINUX_X86, "define ptr @r() {\n  ret ptr null\n}\n@i = ifunc void (), ptr @r\n", Ifunc);
    refused(
        DARWIN,
        "@c = common hidden global i32 0, align 4\n",
        CommonLinkage,
    );
    lower_for(LINUX_X86, "@w = extern_weak global i32\ndefine ptr @f() {\n  ret ptr @w\n}\n");
    refused(LINUX_X86, "$c = comdat largest\n@x = weak_odr global i32 1, comdat($c)\n", Comdat);
    refused(DARWIN, "@t = thread_local global i32 1, section \"__DATA,__x\", align 4\n", TlsSection);
    refused(
        DARWIN,
        "@a = global i32 0\n@b = global i32 0\n@d = global i64 sub (i64 ptrtoint (ptr @a to i64), i64 ptrtoint (ptr @b to i64))\n",
        RelativePointer,
    );
}

#[test]
fn refused_targets() {
    let body = "define void @f() {\n  ret void\n}\n";
    for triple in ["x86_64-pc-windows-msvc", "i686-unknown-linux-gnu", "riscv64-unknown-linux-gnu", "arm64_32-apple-watchos", "aarch64_be-unknown-linux-gnu"] {
        let header = LINUX_X86.replace("x86_64-unknown-linux-gnu", triple);
        refused(&header, body, ReasonKind::Target);
    }
    // Android reserves x18, whatever the API level in the triple.
    for triple in ["aarch64-unknown-linux-android21", "aarch64-unknown-linux-android", "aarch64-linux-android35", "aarch64-unknown-linux-ohos"] {
        refused(&LINUX_ARM.replace("aarch64-unknown-linux-gnu", triple), body, ReasonKind::Target);
        let src = format!("{LINUX_ARM}{body}");
        let opts = LowerOptions { triple: Some(triple.into()), ..Default::default() };
        let e = lower_module(&parse_module(&src).unwrap(), &opts).unwrap_err();
        assert_eq!(e.reason().unwrap().kind, ReasonKind::Target, "--target {triple}");
    }
    let src = format!("{DARWIN}{body}");
    let m = parse_module(&src).unwrap();
    let other = LowerOptions { triple: Some("x86_64-unknown-linux-gnu".into()), ..Default::default() };
    assert_eq!(lower_module(&m, &other).unwrap_err().reason().unwrap().kind, ReasonKind::Target);
    let same = LowerOptions { triple: Some("arm64-apple-macosx12.0.0".into()), ..Default::default() };
    assert!(lower_module(&m, &same).unwrap().triple.contains("12.0"));
}

/// Forge resolves an alias to the object it names, so neither symbol may be
/// replaced by a definition of another object file that means something else.
#[test]
fn refused_weak_aliases() {
    for header in [DARWIN, LINUX_X86] {
        let user = "define i32 @f() {\n  %r = load i32, ptr @y, align 4\n  ret i32 %r\n}\n";
        for weak in ["weak", "linkonce"] {
            refused(header, &format!("@x = global i32 1\n@y = {weak} alias i32, ptr @x\n{user}"), ReasonKind::Linkage);
            for alias in ["", "hidden ", "internal "] {
                refused(header, &format!("@x = {weak} global i32 1\n@y = {alias}alias i32, ptr @x\n{user}"), ReasonKind::Linkage);
            }
        }
        let m = lower_for(header, &format!("@x = global i32 1\n@y = hidden alias i32, ptr @x\n{user}"));
        assert_eq!(m.decls.data_aliases[0].linkage, Linkage::Hidden);
        let m = lower_for(header, &format!("@x = weak_odr global i32 1\n@y = weak_odr alias i32, ptr @x\n{user}"));
        assert_eq!(m.decls.data_aliases[0].linkage, Linkage::WeakOdr);
    }
}

#[test]
fn hidden_weak_elf_data_uses_the_got() {
    use object::{Object, ObjectSection, ObjectSymbol, RelocationFlags, RelocationTarget, SymbolFlags, elf};
    let body = "@_DYNAMIC = extern_weak hidden constant { i64, i64 }, align 8\n\
                define ptr @f() {\n  ret ptr getelementptr inbounds (i8, ptr @_DYNAMIC, i64 0)\n}\n";
    for (header, expected) in [
        (LINUX_ARM, &[elf::R_AARCH64_ADR_GOT_PAGE, elf::R_AARCH64_LD64_GOT_LO12_NC][..]),
        (LINUX_X86, &[elf::R_X86_64_REX_GOTPCRELX]),
    ] {
        let l = try_lower(header, body).unwrap();
        let data = &l.module.decls.datas[0];
        assert!(data.elf_hidden && data.linkage == Linkage::WeakImport);
        let opts = forge::CompileOptions { triple: l.triple, opt_level: forge::OptLevel::O2, ..Default::default() };
        let bytes = forge::compile_module(l.module, &opts).unwrap();
        let file = object::File::parse(&*bytes).unwrap();
        let sym = file.symbol_by_name("_DYNAMIC").unwrap();
        assert!(sym.is_undefined() && sym.is_weak());
        assert!(matches!(sym.flags(), SymbolFlags::Elf { st_other: elf::STV_HIDDEN, .. }));
        let got: Vec<_> = file.sections().flat_map(|s| s.relocations()).filter_map(|(_, r)| {
            let RelocationFlags::Elf { r_type } = r.flags() else { return None };
            (r.target() == RelocationTarget::Symbol(sym.index())).then_some(r_type)
        }).collect();
        assert_eq!(got, expected);
    }
}

#[test]
fn zig_aarch64_syscall_clobbers_in_debug_data() {
    for value in [1u128, 332306998946227787634331047658782721] {
        let body = format!("@os.linux.aarch64.clobbers = internal unnamed_addr constant i384 {value}, align 16, !dbg !127\n");
        let m = lower_for(LINUX_ARM, &body);
        let data = &m.decls.datas[0];
        let mut bytes = [0; 48];
        bytes[..16].copy_from_slice(&value.to_le_bytes());
        assert_eq!(data.align, 16);
        assert_eq!(data.bytes, bytes);
    }
    refused(LINUX_ARM, "@g = constant i384 340282366920938463463374607431768211456\n", ReasonKind::Type);
}

#[test]
fn weak_linkages() {
    use Linkage::*;
    let of = [
        ("weak", Weak, WeakHidden), ("linkonce", Weak, WeakHidden), ("weak_odr", WeakOdr, WeakOdrHidden),
        ("linkonce_odr", OnceOdr, OnceOdrHidden),
    ];
    for header in [DARWIN, LINUX_X86, LINUX_ARM] {
        for (name, shown, hidden) in of {
            for (visibility, linkage) in [("", shown), ("hidden ", hidden)] {
                let m = lower_for(header, &format!("@g = {name} {visibility}global i32 1\ndefine {name} {visibility}void @f() {{\n  ret void\n}}\n"));
                assert_eq!((m.decls.datas[0].linkage, m.decls.funcs[0].linkage), (linkage, linkage), "{name} {visibility}");
            }
        }
    }
    refused(DARWIN, "@w = extern_weak hidden global i32\ndefine ptr @f() {\n  ret ptr @w\n}\n", ReasonKind::ExternWeak);
    refused(LINUX_X86, "declare extern_weak hidden void @w()\ndefine ptr @f() {\n  ret ptr @w\n}\n", ReasonKind::ExternWeak);
}

/// What Clang writes on Linux for an explicit instantiation and for a class
/// whose constructor is out of line.
#[test]
fn constructor_aliases_and_their_groups() {
    let m = lower_for(
        LINUX_X86,
        "$_ZN1TIiEC5Ev = comdat any\n\
         @_ZN1PC1Ev = alias void (ptr), ptr @_ZN1PC2Ev\n\
         @_ZN1TIiEC1Ev = weak_odr alias void (ptr), ptr @_ZN1TIiEC2Ev\n\
         define void @_ZN1PC2Ev(ptr %this) {\n  ret void\n}\n\
         define weak_odr void @_ZN1TIiEC2Ev(ptr %this) comdat($_ZN1TIiEC5Ev) {\n  ret void\n}\n\
         define void @user(ptr %p) {\n  call void @_ZN1PC1Ev(ptr %p)\n  call void @_ZN1TIiEC1Ev(ptr %p)\n  ret void\n}\n",
    );
    let d = &m.decls;
    let func = |n: &str| d.func_by_name(n).unwrap_or_else(|| panic!("{n}"));
    let alias = |n: &str| d.func_aliases.iter().find(|a| a.name == n).unwrap_or_else(|| panic!("{n}"));
    assert_eq!((alias("_ZN1PC1Ev").target, alias("_ZN1PC1Ev").linkage), (func("_ZN1PC2Ev"), Linkage::Export));
    assert_eq!((alias("_ZN1TIiEC1Ev").target, alias("_ZN1TIiEC1Ev").linkage), (func("_ZN1TIiEC2Ev"), Linkage::WeakOdr));
    assert_eq!(d.funcs[func("_ZN1TIiEC2Ev").index()].group(), Some("_ZN1TIiEC5Ev"));
    assert_eq!(d.funcs[func("_ZN1PC2Ev").index()].group(), None);
    // Calls of the alias go to the function.
    let calls: Vec<_> = insts(&m).into_iter().filter_map(|i| if let InstData::Call { callee, .. } = i { Some(callee) } else { None }).collect();
    assert_eq!(calls, [func("_ZN1PC2Ev"), func("_ZN1TIiEC2Ev")]);
    // ld64 would make each alias an empty atom of its own: only one that
    // stays a single symbol is one there.
    let alias = "@_ZN1PC1Ev = alias void (ptr), ptr @_ZN1PC2Ev\ndefine void @_ZN1PC2Ev(ptr %this) {\n  ret void\n}\n";
    refused(DARWIN, alias, ReasonKind::FunctionAlias);
    lower(&alias.replace("= alias", "= internal alias"));
    let renamed = lower(&alias.replace("define void", "define internal void"));
    assert!(renamed.decls.func_aliases.is_empty() && renamed.decls.func_by_name("_ZN1PC1Ev").is_some());
    // Not when the linker may choose another function.
    let weak = "@a = weak alias void (), ptr @f\ndefine void @f() {\n  ret void\n}\ndefine void @g() {\n  call void @a()\n  ret void\n}\n";
    match try_lower(LINUX_X86, weak) {
        Err(e) => assert_eq!(e.reason().unwrap().kind, ReasonKind::Linkage),
        Ok(l) => {
            let called = insts(&l.module).into_iter().find_map(|i| if let InstData::Call { callee, .. } = i { Some(callee) } else { None });
            assert_eq!(l.module.decls.funcs[called.unwrap().index()].name, "a");
        }
    }
}

/// An inline variable with a constructor: its guard is in its group, and its
/// constructor runs in every object that has it.
#[test]
fn guards_are_in_the_group_of_their_variable() {
    let source = "$v = comdat any\n@v = linkonce_odr global i32 0, comdat, align 4\n@_ZGV1v = linkonce_odr global i64 0, comdat($v), align 8\n\
         @llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 65535, ptr @init, ptr @v }]\n\
         define internal void @init() comdat($v) {\n  %g = load i8, ptr @_ZGV1v, align 8\n  %z = icmp eq i8 %g, 0\n  br i1 %z, label %go, label %end\n\
         go:\n  store i8 1, ptr @_ZGV1v, align 8\n  store i32 3, ptr @v, align 4\n  br label %end\nend:\n  ret void\n}\n\
         define i32 @f() {\n  %r = load i32, ptr @v, align 4\n  ret i32 %r\n}\n";
    let m = lower_for(LINUX_X86, source);
    let group = |n: &str| m.decls.datas[m.decls.data_by_name(n).unwrap().index()].group().map(str::to_string);
    assert_eq!((group("v").as_deref(), group("_ZGV1v").as_deref()), (Some("v"), Some("v")));
    // Without the test of a guard, two objects would run it twice.
    let plain = source.replace("load i8, ptr @_ZGV1v", "load i8, ptr @v");
    assert!(try_lower(LINUX_X86, &plain).is_err());
}

#[test]
fn symbols_the_assembly_asks_for() {
    for (header, name) in [(LINUX_X86, "_ZSt21ios_base_library_initv"), (DARWIN, "_puts")] {
        let m = lower_for(header, &format!("module asm \".globl {name}\"\ndefine void @f() {{\n  ret void\n}}\n"));
        assert_eq!(m.decls.undefined, [name.strip_prefix(if header == DARWIN { "_" } else { "" }).unwrap()]);
    }
}

/// The caller may assume less than `cxx_fast_tlscc` promises. A function
/// other objects call keeps the promise, or is not Forge's.
#[test]
fn thread_local_wrappers() {
    lower("declare cxx_fast_tlscc ptr @_ZTW1x()\ndefine ptr @f() {\n  %r = call cxx_fast_tlscc ptr @_ZTW1x()\n  ret ptr %r\n}\n");
    lower("@x = internal thread_local global i32 1\ndefine internal cxx_fast_tlscc ptr @_ZTW1x() {\n  ret ptr @x\n}\ndefine ptr @f() {\n  %r = call cxx_fast_tlscc ptr @_ZTW1x()\n  ret ptr %r\n}\n");
    for linkage in ["", "weak_odr hidden ", "linkonce_odr "] {
        refused(DARWIN, &format!("define {linkage}cxx_fast_tlscc ptr @_ZTW1x() {{\n  ret ptr null\n}}\n"), ReasonKind::CallingConvention);
    }
}

/// Forge allocates x18 on Linux, and reserves it on Darwin like the system ABI.
#[test]
fn reserved_x18() {
    let body = |features: &str| with_attr(&format!("\"target-features\"=\"{features}\""));
    for features in ["+reserve-x18", "+neon,+reserve-x18,+v8a"] {
        refused(LINUX_ARM, &body(features), ReasonKind::Other);
        lower_for(DARWIN, &body(features));
    }
    refused(DARWIN, &body("+neon,+reserve-x20"), ReasonKind::Other);
    lower_for(LINUX_ARM, &body("+neon,+v8a"));
}

/// Attributes that change which registers survive a call.
#[test]
fn refused_saved_register_attributes() {
    for attr in ["\"no_caller_saved_registers\"", "\"no_callee_saved_registers\""] {
        for header in [DARWIN, LINUX_X86] {
            refused(header, &with_attr(attr), ReasonKind::AbiAttribute);
            let group = format!("define void @f() #0 {{\n  ret void\n}}\nattributes #0 = {{ nounwind {attr} }}\n");
            refused(header, &group, ReasonKind::AbiAttribute);
            // On the call, through a pointer, and on the callee's declaration.
            refused(header, &format!("declare void @g()\ndefine void @f() {{\n  call void @g() {attr}\n  ret void\n}}\n"), ReasonKind::AbiAttribute);
            refused(header, &format!("define void @f(ptr %p) {{\n  call void %p() {attr}\n  ret void\n}}\n"), ReasonKind::AbiAttribute);
            refused(header, &format!("declare void @g() {attr}\ndefine void @f() {{\n  call void @g()\n  ret void\n}}\n"), ReasonKind::AbiAttribute);
        }
    }
}

/// Null pointer, tail call and interposition options.
#[test]
fn refused_code_generation_options() {
    use ReasonKind::{Linkage as L, MustTail, Other};
    refused(DARWIN, &with_attr("null_pointer_is_valid"), Other);
    refused(DARWIN, &with_attr("\"null-pointer-is-valid\"=\"true\""), Other);
    refused(DARWIN, &with_attr("\"disable-tail-calls\"=\"true\""), MustTail);
    lower(&with_attr("\"disable-tail-calls\"=\"false\""));
    refused(DARWIN, "declare void @g()\ndefine void @f() {\n  notail call void @g()\n  ret void\n}\n", MustTail);
    lower("declare void @g()\ndefine void @f() {\n  tail call void @g()\n  ret void\n}\n");
    refused(LINUX_X86, &with_flag("SemanticInterposition", 1), L);
    lower_for(LINUX_X86, &with_flag("SemanticInterposition", 0));
}

/// Contradictory input is an error, never a panic.
#[test]
fn malformed_input() {
    for body in [
        "define i32 @f() {\n  ret i32 %nope\n}\n",
        "define i32 @f() {\n  br label %nope\n}\n",
        "define i32 @f(i64 %a) {\n  %r = add i32 %a, 1\n  ret i32 %r\n}\n",
        "define void @f() {\n  call void @nope()\n  ret void\n}\n",
        "define i32 @f({ i32, i64 } %a) {\n  %r = extractvalue { i64, i32 } %a, 1\n  ret i32 %r\n}\n",
        "define void @f() { ret void %r = add i32 1, 2 }",
        "define void @f() { ret void br label %missing }",
        "define void @f() { ret void a: unreachable a: ret void }",
        "define void @f(i32 %a) {\n  %r = add i32 %a, 1\n}\n",
        "define i32 @f(i64 %a) {\n  ret i64 %a\n}\n",
        "define i64 @f(i1 %c, i32 %a, i64 %b) {\n  %r = select i1 %c, i32 %a, i64 %b\n  ret i64 %b\n}\n",
        "define void @f(double %a, ptr %p) {\n  store <4 x i32> %a, ptr %p, align 16\n  ret void\n}\n",
        "define i32 @f(i1 %c) {\n  br i1 %c, label %a, label %b\na:\n  br label %b\nb:\n  %p = phi i32 [ 1, %a ]\n  ret i32 %p\n}\n",
    ] {
        match try_lower(DARWIN, body) {
            Err(LowerError::Malformed(m)) => assert!(!m.is_empty()),
            Err(e) => panic!("{e}\n{body}"),
            Ok(_) => panic!("accepted\n{body}"),
        }
    }
    assert!(parse_module("@a = global i32 0, align 3\n").is_err());
}

/// Arrays of integers have a short way through the parser, taken only when
/// they are spelled like LLVM spells them: every other spelling, value and
/// place in a constant must give the same bytes.
#[test]
fn integer_arrays_are_the_same_however_they_are_spelled() {
    // Whether `init` is read in bulk: the comparisons below are between that and the general path.
    let in_bulk = |ty: &str, init: &str| {
        let src = format!("{DARWIN}@g = constant {ty} {init}, align 8\n");
        let m = parse_module(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        matches!(m.globals[0].initializer, Some(Constant::IntArray(_)))
    };
    let bytes = |ty: &str, init: &str| {
        let m = lower(&format!("@g = constant {ty} {init}, align 8\n"));
        let d = &m.decls;
        d.datas[d.data_by_name("g").unwrap().index()].bytes.to_vec()
    };
    // One literal of 20 digits sends the whole array to the general path.
    let values = ["0", "-1", "9223372036854775807", "-9223372036854775808", "007", "300", "-129", "18446744073709551615"];
    for values in [&values[..7], &values[..]] {
        for (bits, size) in [(8, 1), (16, 2), (32, 4), (64, 8), (24, 4), (128, 16)] {
            let n = values.len();
            let want: Vec<u8> = values
                .iter()
                .flat_map(|v| {
                    let v = v.parse::<i128>().unwrap() & (((1u128 << (bits - 1)) - 1) << 1 | 1) as i128;
                    v.to_le_bytes()[..size].to_vec()
                })
                .collect();
            let list = |sep: &str| values.iter().map(|v| format!("i{bits} {v}")).collect::<Vec<_>>().join(sep);
            let ty = format!("[{n} x i{bits}]");
            let llvm = format!("[{}]", list(", "));
            assert_eq!(in_bulk(&ty, &llvm), n == 7 && [8, 16, 32, 64].contains(&bits), "{llvm}");
            assert_eq!(bytes(&ty, &llvm), want, "{llvm}");
            for init in [
                format!("[{}]", list(" , ")),
                format!("[{}]", list(",")),
                format!("[ {} ]", list(",  ")),
                format!("[{}]", list(", ; comment ]\n")),
            ] {
                assert!(!in_bulk(&ty, &init), "{init}");
                assert_eq!(bytes(&ty, &init), want, "{init}");
            }
            // In another constant, and next to elements of another form.
            let nested = format!("<{{ i8 7, {ty} {llvm}, [2 x {ty}] [{ty} zeroinitializer, {ty} {llvm}] }}>");
            let nested = bytes(&format!("<{{ i8, {ty}, [2 x {ty}] }}>"), &nested);
            assert_eq!(nested, [&[7][..], &want, &vec![0; want.len()], &want].concat(), "i{bits}");
        }
    }
    assert_eq!(bytes("[3 x i16]", "[i16 1, i16 undef, i16 3]"), [1, 0, 0, 0, 3, 0]);
    assert_eq!(bytes("[2 x i8]", "[i8 -1, i8 u0x41]"), [0xff, 0x41]);
    assert_eq!(bytes("[0 x i16]", "[]"), []);

    // As a value of a function.
    for init in ["[i32 5, i32 -2]", "[ i32 5, i32 -2 ]"] {
        let body = format!(
            "define i32 @f() {{\n  %a = extractvalue [2 x i32] {init}, 0\n  %b = extractvalue [2 x i32] {init}, 1\n  \
             %r = mul i32 %a, %b\n  ret i32 %r\n}}\n"
        );
        assert_eq!(run(&body, &[]), Val::i32(-10), "{init}");
    }

    for bad in ["[i16 1, i16 2]", "[i16 1, i16 2, i16 3, i16 4]"] {
        let e = try_lower(DARWIN, &format!("@g = constant [3 x i16] {bad}, align 2\n")).unwrap_err();
        assert!(matches!(e, LowerError::Malformed(_)), "{bad}: {e}");
    }
    for bad in ["[i16 1, i16 2", "[i16 1, i16 2}", "[i16 1 i16 2]", "[i16 1, i16]", "[i16 1, i16 -]", "[i16 1, i16 2x]", "[i16 1, ]"] {
        let src = format!("{DARWIN}@g = constant [2 x i16] {bad}, align 2\n");
        assert!(parse_module(&src).is_err(), "{bad}");
    }
}

/// A data layout can align an integer to more than its size: the elements of an array then have
/// padding between them, which a table read in bulk must leave alone too.
#[test]
fn integer_arrays_keep_the_padding_of_their_layout() {
    let header = "target datalayout = \"e-m:o-i16:32-i32:64-i64:128-i128:128-n32:64-S128-Fn32\"\n\
                  target triple = \"arm64-apple-macosx15.0.0\"\n";
    for (bits, size, stride) in [(8, 1, 1), (16, 2, 4), (32, 4, 8), (64, 8, 16)] {
        let mut want = Vec::new();
        for v in [1i64, -2, 300] {
            want.extend_from_slice(&v.to_le_bytes()[..size]);
            want.resize(want.len() + stride - size, 0);
        }
        let ty = format!("[3 x i{bits}]");
        for (init, in_bulk) in [
            (format!("[i{bits} 1, i{bits} -2, i{bits} 300]"), true),
            (format!("[ i{bits} 1, i{bits} -2, i{bits} 300 ]"), false),
        ] {
            let body = format!("@g = constant {ty} {init}, align 16\n@h = constant [2 x {ty}] [{ty} {init}, {ty} {init}], align 16\n");
            let src = format!("{header}{body}");
            let m = parse_module(&src).unwrap();
            assert_eq!(matches!(m.globals[0].initializer, Some(Constant::IntArray(_))), in_bulk, "{init}");
            let m = lower_for(header, &body);
            let bytes = |name: &str| m.decls.datas[m.decls.data_by_name(name).unwrap().index()].bytes.to_vec();
            assert_eq!(bytes("g"), want, "{init}");
            assert_eq!(bytes("h"), [&want[..], &want].concat(), "{init}");
        }
    }
}

// ---- exceptions ----

const EH_DECLS: &str = "@_ZTIi = external constant ptr\n@_ZTI1A = external constant ptr\ndeclare i32 @g()\ndeclare signext i8 @narrow()\n\
    declare i32 @quiet() nounwind\ndeclare { i32, i32 } @pair()\ndeclare void @_ZSt9terminatev()\ndeclare i32 @llvm.eh.typeid.for.p0(ptr)\n\
    declare i32 @__gxx_personality_v0(...)\ndeclare i32 @__gcc_personality_v0(...)\ndeclare i32 @__objc_personality_v0(...)\n";

/// `f`, whose only `invoke` is `call` and which unwinds to a `landingpad` with
/// `clauses`.
fn catching(personality: &str, call: &str, clauses: &str) -> String {
    format!(
        "{EH_DECLS}define i32 @f() personality ptr @{personality} {{\n  %r = invoke {call} to label %done unwind label %pad\n\
         done:\n  ret i32 0\npad:\n  %l = landingpad {{ ptr, i32 }} {clauses}\n  resume {{ ptr, i32 }} %l\n}}\n"
    )
}

/// The lines of the text form of `m` that start with `word`.
fn lines_of(m: &Module, word: &str) -> Vec<String> {
    let text = forge_ir::print::module_to_string(m);
    text.lines().map(str::trim).filter(|l| l.split(' ').any(|w| w == word)).map(str::to_string).collect()
}

/// Each `invoke` comes right after its call, whatever the result needs.
#[track_caller]
fn check_invokes(m: &Module) -> usize {
    let mut invokes = 0;
    for (_, f) in m.defined_funcs() {
        for &b in &f.layout {
            let insts = &f.blocks[b.index()].insts;
            for (i, &inst) in insts.iter().enumerate() {
                if let InstData::Invoke { unwind, .. } = f.inst(inst) {
                    invokes += 1;
                    assert!(i > 0 && matches!(f.inst(insts[i - 1]), InstData::Call { .. } | InstData::CallIndirect { .. }));
                    assert!(f.blocks[unwind.block.index()].cold);
                }
            }
        }
    }
    invokes
}

#[test]
fn landing_pads_become_actions() {
    let cxx = "__gxx_personality_v0";
    for (clauses, want) in [
        ("cleanup", None),
        ("catch ptr null", None),
        // Nothing gets past a catch-all.
        ("cleanup catch ptr null", None),
        ("catch ptr @_ZTIi", Some("eh_action catch 0")),
        ("cleanup catch ptr @_ZTIi catch ptr @_ZTI1A", Some("eh_action cleanup catch 0 catch 1")),
        ("catch ptr @_ZTI1A catch ptr null", Some("eh_action catch 0 catch_all")),
        ("filter [2 x ptr] [ptr @_ZTIi, ptr @_ZTI1A]", Some("eh_action filter(0, 1)")),
        ("cleanup filter [0 x ptr] zeroinitializer", Some("eh_action cleanup filter()")),
    ] {
        for header in [DARWIN, LINUX_X86, LINUX_ARM] {
            let m = lower_for(header, &catching(cxx, "i32 @g()", clauses));
            assert!(m.decls.unwind);
            assert_eq!(check_invokes(&m), 1);
            assert_eq!(lines_of(&m, "eh_action").first().map(String::as_str), want, "{clauses}");
            let resume = m.decls.func(m.decls.func_by_name("__forge_eh_resume").unwrap());
            assert!(resume.noreturn && !resume.nounwind, "{clauses}");
        }
    }
    // `__attribute__((cleanup))` of C with `-fexceptions`.
    let m = lower(&catching("__gcc_personality_v0", "i32 @g()", "cleanup"));
    assert_eq!((check_invokes(&m), lines_of(&m, "personality")), (1, vec!["personality c".to_string()]));
}

/// The results that need more than the registers they come in, and the values
/// of phis, are for the block after the call.
#[test]
fn nothing_comes_between_a_call_and_its_invoke() {
    let phi = format!(
        "{EH_DECLS}define i32 @f(i32 %a) personality ptr @__gxx_personality_v0 {{\n  %x = add i32 %a, 1\n  %r = invoke i32 @g() to label %done unwind label %pad\n\
         done:\n  %v = phi i32 [ %r, %0 ]\n  ret i32 %v\npad:\n  %w = phi i32 [ %x, %0 ]\n  %l = landingpad {{ ptr, i32 }} catch ptr @_ZTIi\n  \
         %sel = extractvalue {{ ptr, i32 }} %l, 1\n  %t = call i32 @llvm.eh.typeid.for.p0(ptr @_ZTIi)\n  %is = icmp eq i32 %sel, %t\n  br i1 %is, label %more, label %on\n\
         more:\n  %n = invoke i8 @narrow() to label %wide unwind label %pad2\nwide:\n  %s = sext i8 %n to i32\n  %sum = add i32 %s, %w\n  %again = invoke i32 @g() to label %last unwind label %pad2\n\
         last:\n  ret i32 %sum\npad2:\n  %l2 = landingpad {{ ptr, i32 }} cleanup\n  resume {{ ptr, i32 }} %l2\non:\n  resume {{ ptr, i32 }} %l\n}}\n"
    );
    let pair = format!(
        "{EH_DECLS}define i32 @f() personality ptr @__gxx_personality_v0 {{\n  %r = invoke {{ i32, i32 }} @pair() to label %done unwind label %pad\n\
         done:\n  %v = extractvalue {{ i32, i32 }} %r, 1\n  ret i32 %v\npad:\n  %l = landingpad {{ ptr, i32 }} cleanup\n  resume {{ ptr, i32 }} %l\n}}\n"
    );
    for header in [DARWIN, LINUX_X86, LINUX_ARM] {
        assert_eq!(check_invokes(&lower_for(header, &phi)), 3);
        assert_eq!(check_invokes(&lower_for(header, &pair)), 1);
    }
}

#[test]
fn memory_comparisons_keep_only_genuine_unwind_edges() {
    for name in ["memcmp", "bcmp"] {
        let decl = format!("declare i32 @{name}(ptr, ptr, i64)\n");
        let call = format!("i32 @{name}(ptr null, ptr null, i64 0)");
        let body = catching("__gxx_personality_v0", &call, "cleanup");
        let external = format!("{decl}{body}");
        let defined =
            format!("define i32 @{name}(ptr %x, ptr %y, i64 %n) {{\n  ret i32 1\n}}\n{body}");
        for target in [DARWIN, LINUX_ARM, LINUX_X86] {
            let m = lower_for(target, &external);
            assert_eq!(check_invokes(&m), 0);
            assert_eq!(check_invokes(&lower_for(target, &defined)), 1);
            let short = external.replace(", i64", ", i32");
            assert_eq!(check_invokes(&lower_for(target, &short)), 1);
            let disabled = external.replace(" to label %done", " nobuiltin to label %done");
            refused(target, &disabled, ReasonKind::NoBuiltins);
        }
    }
}

/// A callee that never unwinds needs no edge, and a landing pad without one
/// is not there.
#[test]
fn an_invoke_that_cannot_unwind_is_a_call() {
    for call in ["i32 @quiet()", "i32 @g() nounwind"] {
        let m = lower(&catching("__gxx_personality_v0", call, "catch ptr @_ZTIi"));
        assert_eq!((check_invokes(&m), lines_of(&m, "landingpad").len(), lines_of(&m, "eh_type").len()), (0, 0, 0), "{call}");
    }
    // The program unwinds if a function can, or has a pad itself: one that is
    // `noexcept` calls `std::terminate` in its own.
    let body = |attr: &str, clauses: &str| {
        let text = catching("__gxx_personality_v0", "i32 @g()", clauses).replace("define i32 @f()", &format!("define i32 @f() {attr}"));
        text.replace("  resume { ptr, i32 } %l\n", "  call void @_ZSt9terminatev() noreturn nounwind\n  unreachable\n")
    };
    assert!(lower(&body("nounwind", "catch ptr null")).decls.unwind);
    assert!(!lower(&with_attr("nounwind")).decls.unwind && lower(&with_attr("")).decls.unwind);
}

#[test]
fn refused_exceptions() {
    use ReasonKind::Exceptions;
    let cxx = "__gxx_personality_v0";
    for (header, refuses) in [(DARWIN, false), (LINUX_X86, true), (LINUX_ARM, true)] {
        let objc = catching("__objc_personality_v0", "i32 @g()", "cleanup");
        if refuses { refused(header, &objc, Exceptions) } else { drop(lower_for(header, &objc)) }
    }
    refused(DARWIN, &catching("__gcc_personality_v0", "i32 @g()", "catch ptr @_ZTIi"), Exceptions);
    refused(DARWIN, &catching(cxx, "i32 @g()", "catch ptr getelementptr (i8, ptr @_ZTIi, i64 8)"), Exceptions);
    refused(DARWIN, &catching(cxx, "i32 @g()", "catch ptr @g"), Exceptions);
    // Only an empty list is `throw()`: two null pointers are no types.
    for filter in ["filter [2 x ptr] zeroinitializer", "cleanup filter [1 x ptr] zeroinitializer"] {
        refused(DARWIN, &catching(cxx, "i32 @g()", filter), Exceptions);
        refused(LINUX_X86, &catching(cxx, "i32 @g()", filter), Exceptions);
    }
    for wrong in [catching(cxx, "i32 @g()", "cleanup").replace(" personality ptr @__gxx_personality_v0", ""), catching(cxx, "i32 @g()", "")] {
        assert!(matches!(try_lower(DARWIN, &wrong), Err(LowerError::Malformed(_))), "{wrong}");
    }
    // Assembly that unwinds has no call to put the edge after.
    refused(DARWIN, &catching(cxx, "i32 asm unwind \"bl _g\", \"=r\"()", "cleanup"), ReasonKind::InlineAsm);
}

/// `available_externally` bodies (C++'s `extern template`, C's `extern
/// inline`) are lowered for the optimizer with their attributes and their
/// landing pads. One the lowering cannot make, here for its assembly, only
/// leaves a declaration: the rest of the module is lowered all the same. The
/// ones the inliner never takes (`noinline`, variadic) are declarations.
#[test]
fn available_externally_bodies() {
    let l = try_lower(
        DARWIN,
        &format!(
            "{EH_DECLS}define available_externally i32 @hint(i32 %a) nounwind inlinehint cold {{\n  %r = add i32 %a, 1\n  ret i32 %r\n}}\n\
             define available_externally i32 @eh() personality ptr @__gxx_personality_v0 {{\n  %v = invoke i32 @g() to label %done unwind label %pad\n\
             done:\n  ret i32 0\npad:\n  %l = landingpad {{ ptr, i32 }} cleanup\n  resume {{ ptr, i32 }} %l\n}}\n\
             define available_externally i32 @asm(i32 %a) {{\n  %r = call i32 asm sideeffect \"mov $0, $1\", \"=r,r\"(i32 %a)\n  ret i32 %r\n}}\n\
             define available_externally i32 @never(i32 %a) noinline {{\n  ret i32 %a\n}}\n\
             define available_externally i32 @va(i32 %a, ...) {{\n  ret i32 %a\n}}\n\
             define i32 @f(i32 %a) {{\n  %x = call i32 @hint(i32 %a)\n  %y = call i32 @asm(i32 %x)\n  %z = call i32 @eh()\n  ret i32 %y\n}}\n\
             define ptr @addr() {{\n  ret ptr @hint\n}}\n"
        ),
    )
    .unwrap();
    assert_eq!((l.stats.available_externally, l.stats.available_externally_dropped), (2, 1));
    assert_eq!(l.defined_globals, ["addr", "f"]);
    let m = &l.module;
    let d = |n: &str| (m.decls.func(m.decls.func_by_name(n).unwrap()), m.body(m.decls.func_by_name(n).unwrap()));
    let (hint, body) = d("hint");
    assert_eq!(hint.linkage, Linkage::AvailableExternally);
    assert!(body.is_some() && hint.nounwind && hint.cold && hint.inline == forge_ir::InlineHint::Hint);
    let (eh, body) = d("eh");
    assert_eq!(eh.linkage, Linkage::AvailableExternally);
    assert!(body.is_some_and(|b| b.eh.is_some() && b.has_invoke()));
    for name in ["asm", "never", "va"] {
        let (decl, body) = d(name);
        assert_eq!((decl.linkage, body.is_none()), (Linkage::Import, true), "{name}");
    }
    // The address is the symbol's, which another object defines.
    let hint_id = m.decls.func_by_name("hint").unwrap();
    assert!(insts(m).iter().any(|i| matches!(i, InstData::SymbolAddr { sym, .. } if *sym == forge_ir::Symbol::Func(hint_id))));
    forge_ir::verify::verify_module(m).unwrap();
}

#[test]
fn shift_and_narrow_i128_lanes() {
    let ir = r#"
define i64 @f(i128 %x) {
  %a = insertelement <2 x i128> poison, i128 %x, i64 0
  %b = shufflevector <2 x i128> %a, <2 x i128> poison, <2 x i32> zeroinitializer
  %c = lshr <2 x i128> %b, <i128 64, i128 96>
  %d = trunc <2 x i128> %c to <2 x i32>
  %e = bitcast <2 x i32> %d to i64
  ret i64 %e
}
"#;
    let x = 0xff0123456789abcdef00000012345678u128;
    assert_eq!(run(ir, &[Val::i128(x as i128)]), Val::i64((x >> 64) as i64));
}

#[test]
fn weak_tls_initializer_guard_compares_the_runtime_address() {
    let ir = r#"
declare extern_weak void @_ZTH5plain()
define void @_ZTW5plain() {
  br i1 icmp ne (ptr @_ZTH5plain, ptr null), label %init, label %done
init:
  call void @_ZTH5plain()
  br label %done
done:
  ret void
}
"#;
    let m = lower_for(LINUX_ARM, ir);
    let init = m.decls.func_by_name("_ZTH5plain").unwrap();
    let f = m.body(m.decls.func_by_name("_ZTW5plain").unwrap()).unwrap();
    let branch = f.terminator(f.entry_block().unwrap()).unwrap();
    let InstData::Brif { cond, .. } = *f.inst(branch) else { panic!("missing TLS guard") };
    let Some(InstData::Icmp { cc: forge_ir::IntCC::Ne, args }) = f.value_inst_data(cond) else {
        panic!("expected a runtime null check");
    };
    assert!(matches!(f.value_inst_data(args[0]), Some(InstData::SymbolAddr { sym, .. }) if *sym == forge_ir::Symbol::Func(init)));
    assert_eq!(f.iconst_value(args[1]), Some(0));
}

#[test]
fn narrow_a_relocated_pointer_inside_a_function() {
    let ir = r#"
@p = global i8 1
define i1 @f() {
  %a = ptrtoint ptr @p to i64
  %low = trunc i64 %a to i32
  %ok = icmp eq i32 %low, ptrtoint (ptr @p to i32)
  ret i1 %ok
}
"#;
    assert_eq!(run(ir, &[]), Val::i8(1));
    refused(DARWIN, "@p = global i8 1\n@bad = global i32 ptrtoint (ptr @p to i32)\n", ReasonKind::RelativePointer);
}

#[test]
fn compare_packed_nibbles_after_shuffle() {
    let ir = r#"
define i8 @f(i64 %bytes, i4 %key) {
  %a = bitcast i64 %bytes to <8 x i8>
  %b = trunc <8 x i8> %a to <8 x i4>
  %x = insertelement <8 x i4> poison, i4 %key, i64 0
  %y = shufflevector <8 x i4> %x, <8 x i4> poison, <8 x i32> zeroinitializer
  %mask = icmp eq <8 x i4> %y, %b
  %bits = bitcast <8 x i1> %mask to i8
  ret i8 %bits
}
"#;
    assert_eq!(run(ir, &[Val::i64(0x7f31af2370032f0f), Val::i8(15)]), Val::i8(0xa3u8 as i8));
}

#[test]
fn arm64_local_wide_vectors_across_calls() {
    let ir = r#"
define internal fastcc <16 x i32> @rotate(<16 x i32> %x) {
  %s = zext <16 x i5> splat (i5 -7) to <16 x i32>
  %l = shl <16 x i32> %x, splat (i32 7)
  %r = lshr <16 x i32> %x, %s
  %result = or <16 x i32> %l, %r
  ret <16 x i32> %result
}
define i32 @f(i32 %x) {
  %v = insertelement <16 x i32> zeroinitializer, i32 %x, i32 13
  %w = call fastcc <16 x i32> @rotate(<16 x i32> %v)
  %last = extractelement <16 x i32> %w, i32 13
  ret i32 %last
}
"#;
    let x = 0x18442596i32;
    assert_eq!(run_on(DARWIN, ir, &[Val::i32(x)]), Val::i32(x.rotate_left(7)));
    refused(DARWIN, &ir.replace("internal fastcc", "fastcc"), ReasonKind::WideVector);
}

#[test]
fn packed_masks_roundtrip_and_unread_slots_stay_dead() {
    let ir = r#"
define i16 @f(i16 %input) {
  %p = alloca <16 x i1>, align 2
  %spill = alloca <8 x i3>, align 4
  store <8 x i3> splat (i3 -1), ptr %spill, align 4
  %v = bitcast i16 %input to <16 x i1>
  store <16 x i1> %v, ptr %p, align 1
  %loaded = load <16 x i1>, ptr %p, align 1
  %bits = bitcast <16 x i1> %loaded to i16
  ret i16 %bits
}
"#;
    let x = Val::i16(0xa521u16 as i16);
    assert_eq!(run(ir, &[x]), x);
    let m = lower_for(DARWIN, ir);
    assert_eq!(m.defined_funcs().next().unwrap().1.slots.len(), 1);
    let observable = ir.replace("store <8 x i3>", "store volatile <8 x i3>");
    refused(DARWIN, &observable, ReasonKind::WideVector);
    let escaping = ir.replace("define i16", "declare void @observe(ptr)\ndefine i16").replace("%v = bitcast", "call void @observe(ptr %spill)\n  %v = bitcast");
    refused(DARWIN, &escaping, ReasonKind::WideVector);
}

#[test]
fn fastcc_notail_keeps_the_return_address() {
    let ir = r#"
declare fastcc void @trace(ptr)
define void @f(ptr %t) {
  notail call fastcc void @trace(ptr %t)
  ret void
}
"#;
    let mut m = lower_for(DARWIN, ir);
    for _ in 0..2 {
        let ops = insts(&m);
        assert!(ops.windows(2).any(|p| matches!(p, [InstData::Call { .. }, InstData::Fence { order: forge_ir::AtomicOrdering::Relaxed, singlethread: false }])));
        forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O3);
    }
}

#[test]
fn implicit_blocks_share_the_local_slot_counter() {
    // %0 is a parameter, %1 the entry. The unnamed add produces %2.
    // The branch skips the implicit dead block %3 and enters %4.
    let body = "define i32 @f(i32) {
        add i32 %0, 1
        br label %4
        unreachable
        %5 = add i32 %2, 2
        br label %join
    join:
        %answer = phi i32 [ %5, %4 ]
        ret i32 %answer
    }";
    assert_eq!(run(body, &[Val::i32(39)]), Val::i32(42));

    // Explicit numbers may skip slots. Named locals consume none.
    // Both implicit predecessors count.
    let body = "define i32 @f(i32 %n) {
    7:
        %c = icmp eq i32 %n, 0
        br i1 %c, label %8, label %10
        %9 = add i32 %n, 1
        br label %join
        br label %join
    join:
        %v = phi i32 [ %9, %8 ], [ 7, %10 ]
        ret i32 %v
    }";
    assert_eq!(run(body, &[Val::i32(0)]), Val::i32(1));
    assert_eq!(run(body, &[Val::i32(1)]), Val::i32(7));
    lower("declare void @noop()\ndefine void @f() { call void @noop() br label %1 ret void }");
    lower("define void @f() { ret void ret void }");
    for broken in [
        "define void @f() { ret void unreachable 1: ret void }",
        "define void @f() { ret void %1 = add i32 1, 2 ret void }",
        "define void @f() { ret void %n = ret void }",
        "define void @f() { 4294967295: ret void }",
    ] {
        assert!(parse_module(broken).is_err(), "{broken}");
    }
    lower("define void @f() { entry: unreachable br label %done done: ret void }");
}

#[test]
fn frame_address_requires_a_stable_x86_frame() {
    let code = "declare ptr @llvm.frameaddress.p0(i32 immarg)\ndefine ptr @f() noinline {\n  \
                %p = call ptr @llvm.frameaddress.p0(i32 0)\n  ret ptr %p\n}\n";
    let mut m = lower_for(LINUX_X86, code);
    assert!(m.decls.func_by_name("__forge_x86_frame_address").is_some());
    let f = m.decls.func_by_name("f").unwrap();
    m.decls.funcs[f.index()].inline = forge_ir::InlineHint::None;
    let err = forge_ir::verify::verify_module(&m).unwrap_err();
    assert!(err.msg.contains("frame_address requires a noinline function"), "{err}");
    for bad in [code.replace("i32 0", "i32 1"), code.replace("noinline", "alwaysinline")] {
        refused(LINUX_X86, &bad, ReasonKind::Intrinsic);
    }
    refused(LINUX_ARM, code, ReasonKind::Intrinsic);
}

#[test]
fn volatile_slice_fill_survives_optimization() {
    let body = r#"
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
define i64 @f(i64 %len) {
  %a = alloca i64, align 8
  store i64 -1, ptr %a
  %p = getelementptr i8, ptr %a, i64 1
  call void @llvm.memset.p0.i64(ptr %p, i8 42, i64 %len, i1 true)
  %v = load i64, ptr %a
  ret i64 %v
}
define void @dead(i64 %len) {
  %a = alloca [4096 x i8], align 1
  call void @llvm.memset.p0.i64(ptr %a, i8 0, i64 4096, i1 true)
  call void @llvm.memset.p0.i64(ptr %a, i8 0, i64 %len, i1 true)
  ret void
}
"#;
    for n in 0..=6 {
        let mut bytes = [255; 8];
        bytes[1..1 + n].fill(42);
        assert_eq!(run(body, &[Val::u64(n as u64)]), Val::u64(u64::from_le_bytes(bytes)));
    }
    let mut m = lower(body);
    forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O3);
    let f = m.body(m.decls.func_by_name("dead").unwrap()).unwrap();
    let wipes = f
        .layout_insts()
        .filter(|&(_, i)| matches!(*f.inst(i), InstData::Store { flags, .. } if flags.contains(MemFlags::VOLATILE)))
        .count();
    assert!(wipes >= 4, "{}", forge_ir::print::module_to_string(&m));
}

#[test]
fn blood_volatile_fill_keeps_unaligned_bytes_and_guards() {
    let body = r#"
declare void @llvm.memset.p0.i32(ptr, i8, i32, i1)
define i8 @f(i32 %len, i64 %at) {
  %a = alloca [32 x i8], align 8
  call void @llvm.memset.p0.i32(ptr %a, i8 -1, i32 32, i1 false)
  %p = getelementptr i8, ptr %a, i64 1
  call void @llvm.memset.p0.i32(ptr %p, i8 42, i32 %len, i1 true)
  %q = getelementptr i8, ptr %a, i64 %at
  %v = load i8, ptr %q
  ret i8 %v
}
"#;
    for target in [LINUX_X86, LINUX_ARM] {
        let mut m = lower_for(target, body);
        for optimized in [false, true] {
            if optimized {
                forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O3);
                forge_ir::verify::verify_module(&m).unwrap();
            }
            for len in 0..=30 {
                for at in 0..32 {
                    let args = [Val::i32(len), Val::i64(at)];
                    let result = Interpreter::new(&m).call("f", &args).unwrap();
                    let expected = if (1..=i64::from(len)).contains(&at) { 42 } else { -1 };
                    assert_eq!(result[0], Val::i8(expected), "len={len} at={at} optimized={optimized}");
                }
            }
        }
    }
}

#[test]
fn undefined_fill_has_no_effect_unless_volatile() {
    let ir = r#"
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
define void @f(ptr %p, i64 %n) {
  call void @llvm.memset.p0.i64(ptr %p, i8 undef, i64 %n, i1 false)
  ret void
}
"#;
    let fills = |s| insts(&lower(s)).iter().filter(|i| matches!(i, InstData::MemOp { .. })).count();
    assert_eq!(fills(ir), 0);
    assert_eq!(fills(&ir.replace("i8 undef", "i8 0")), 1);
    let observable = lower(&ir.replace("i64 %n, i1 false", "i64 4, i1 true"));
    assert!(insts(&observable).iter().any(|i| matches!(i, InstData::Store { flags, .. } if flags.contains(MemFlags::VOLATILE))));
}

#[test]
fn size_optimized_volatile_fills_keep_the_byte_loop() {
    for size in ["optsize", "minsize", ""] {
        let code = format!(r#"
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
define void @f(ptr %p, i64 %n) {size} "target-features"="+avx,+avx2" {{
  call void @llvm.memset.p0.i64(ptr %p, i8 0, i64 %n, i1 true)
  ret void
}}
"#);
        let text = format!("{LINUX_X86}{code}");
        let parsed = parse_module(&text).unwrap();
        let opts = LowerOptions { optimize_for_size: size.is_empty(), ..LowerOptions::default() };
        let m = lower_module(&parsed, &opts).unwrap().module;
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let stores: Vec<_> = f.layout_insts().filter_map(|(_, i)| match *f.inst(i) {
            InstData::Store { value, flags, .. } if flags.contains(MemFlags::VOLATILE) => Some(f.value_type(value)),
            _ => None,
        }).collect();
        assert_eq!(stores, [Type::I8, Type::I8], "{size}");
    }
}

#[test]
fn volatile_vector_fill_keeps_full_chunks_and_tails() {
    let code = r#"
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
define i8 @f(i64 %len, i64 %at, i8 %byte) "target-features"="+avx,+avx2" {
  %a = alloca [260 x i8], align 1
  call void @llvm.memset.p0.i64(ptr %a, i8 85, i64 260, i1 false)
  %p = getelementptr i8, ptr %a, i64 1
  call void @llvm.memset.p0.i64(ptr %p, i8 %byte, i64 %len, i1 true)
  %q = getelementptr i8, ptr %a, i64 %at
  %v = load i8, ptr %q
  ret i8 %v
}
"#;
    let mut m = lower_for(LINUX_X86, code);
    for optimized in [false, true] {
        if optimized {
            forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O3);
            forge_ir::verify::verify_module(&m).unwrap();
        }
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        if !optimized {
            // A sub-vector fill can bypass all tests for full vectors.
            let entry = f.entry_block().unwrap();
            let check = f.terminator(entry).unwrap();
            let InstData::Brif { cond, .. } = *f.inst(check) else { panic!("missing length dispatch") };
            let Some(InstData::Icmp { cc: forge_ir::IntCC::Ult, args }) = f.value_inst_data(cond) else {
                panic!("expected an unsigned length comparison");
            };
            assert_eq!(args[0], f.block_params(entry)[0]);
            assert_eq!(f.iconst_value(args[1]), Some(32));
        }
        assert!(f.layout_insts().any(|(_, i)| matches!(*f.inst(i),
            InstData::Store { value, flags, .. } if f.value_type(value) == Type::V256
                && flags.contains(MemFlags::VOLATILE) && !flags.contains(MemFlags::ALIGNED))));
        for ty in [Type::V128, Type::I64, Type::I32, Type::I16] {
            assert!(f.layout_insts().any(|(_, i)| matches!(*f.inst(i),
                InstData::Store { value, flags, .. } if f.value_type(value) == ty
                    && flags.contains(MemFlags::VOLATILE) && !flags.contains(MemFlags::ALIGNED))),
                "missing unaligned volatile {ty:?} store");
        }
        for len in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 23, 31, 32, 33, 63, 64, 65, 95, 96, 97, 126, 127, 128, 129, 130, 255, 256, 257, 258] {
            for at in 0..260 {
                let args = [Val::i64(len), Val::i64(at), Val::i8(-42)];
                let values = Interpreter::new(&m).call("f", &args).unwrap();
                assert_eq!(values[0], Val::i8(if (1..=len).contains(&at) { -42 } else { 85 }));
            }
        }
    }
}

#[test]
fn aggregate_snapshot_copies_and_indirect_calls() {
    for n in [255, 256, 257, 4096] {
        let ir = format!(
            r#"
%item = type {{ i8, [ {n} x i8 ], i64 }}
define internal void @copy(ptr noalias sret(%item) %out, ptr %input) noinline {{
  %old = load %item, ptr %input, align 1
  store %item zeroinitializer, ptr %input, align 1
  %new = insertvalue %item %old, i8 13, 1, 0
  store %item %new, ptr %out, align 1
  ret void
}}
define i64 @f(i64 %tag) {{
  %a = alloca %item
  %b = alloca %item
  %one = insertvalue %item zeroinitializer, i64 %tag, 2
  %two = insertvalue %item %one, i8 7, 1, {last}
  store %item %two, ptr %a
  call void @copy(ptr noalias sret(%item) %b, ptr %a)
  %v = load %item, ptr %b
  %inner = extractvalue %item %v, 1
  %first = extractvalue [{n} x i8] %inner, 0
  %last = extractvalue [{n} x i8] %inner, {last}
  %sum = add i8 %first, %last
  %extra = zext i8 %sum to i64
  %tag2 = extractvalue %item %v, 2
  %r = add i64 %tag2, %extra
  ret i64 %r
}}
"#,
            last = n - 1
        );
        for header in [DARWIN, LINUX_ARM, LINUX_X86] {
            assert_eq!(run_on(header, &ir, &[Val::i64(22)]), Val::i64(42));
        }
        if n > 256 {
            assert!(insts(&lower(&ir)).len() < 100);
        }
    }
}

#[test]
fn aggregate_snapshot_boundaries_and_limits() {
    for n in [255, 256, 257, 4096] {
        let body = format!(
            r#"
define i8 @f(ptr %a, ptr %b) {{
  %v = load [{n} x i8], ptr %a, align 1
  store [{n} x i8] %v, ptr %b, align 1
  %r = extractvalue [{n} x i8] %v, 0
  ret i8 %r
}}
"#
        );
        let m = lower(&body);
        assert_eq!(insts(&m).len() < 100, n > 256);
    }
    for (size, attr) in [(1048577, ""), (257, "volatile ")] {
        let body = format!("define void @f(ptr %p) {{\n  %v = load {attr}[{size} x i8], ptr %p\n  ret void\n}}\n");
        assert!(try_lower(DARWIN, &body).is_err());
    }
}

#[test]
fn hidden_elf_data_imports_keep_their_visibility_through_lto() {
    let source = "@item = external hidden constant i8\n@other = external constant i8\n";
    let import = lower_for(LINUX_X86, source);
    let bytes = forge_ir::sidecar::encode_wire_module(&import).unwrap();
    let decoded = forge_ir::sidecar::decode_wire_module(&bytes).unwrap();
    let definition = lower_for(LINUX_X86, "@item = constant i8 1\n");
    let merged = forge_ir::merge_modules(vec![definition, import]);
    for module in [&decoded, &merged] {
        let data = |name| module.decls.data(module.decls.data_by_name(name).unwrap());
        assert!(data("item").elf_hidden);
        assert!(!data("other").elf_hidden);
    }
}

#[test]
fn named_strings_require_global_address_insignificance() {
    let source = r#"
@a = hidden unnamed_addr constant [2 x i8] c"a\00", section ".labels", align 1
@b = hidden local_unnamed_addr constant [2 x i8] c"b\00", section ".labels", align 1
@c = hidden constant [2 x i8] c"c\00", section ".labels", align 1
@d = hidden unnamed_addr global [2 x i8] c"d\00", section ".labels", align 1
"#;
    let m = lower_for(LINUX_X86, source);
    let bytes = forge_ir::sidecar::encode_wire_module(&m).unwrap();
    let decoded = forge_ir::sidecar::decode_wire_module(&bytes).unwrap();
    for module in [&m, &decoded] {
        for name in ["a", "b", "c", "d"] {
            let id = module.decls.data_by_name(name).unwrap();
            assert_eq!(module.decls.data(id).mergeable_string, name == "a");
        }
    }
}

/// A constant above the leaf limit is a data object with the alignment of its
/// type: ld64 refuses the pointers an odd-sized object before it misaligns.
#[test]
fn aggregate_snapshot_constants_are_aligned() {
    use object::{Object as _, ObjectSection as _};
    let constant =
        |m: &Module| m.decls.datas.iter().find(|d| d.name.starts_with("__forge_aggregate.")).unwrap().clone();
    let table = (0..300).map(|i| if i % 2 == 0 { "ptr @h" } else { "ptr @g" }).collect::<Vec<_>>().join(", ");
    let ir = format!(
        r#"
@g = global i32 1
@h = global i32 2
@odd = constant <{{ ptr, i8 }}> <{{ ptr @g, i8 7 }}>, align 1
define i32 @f(i64 %i) {{
  %a = alloca {{ [300 x ptr], i64 }}
  %v = insertvalue {{ [300 x ptr], i64 }} {{ [300 x ptr] [{table}], i64 5 }}, ptr @g, 0, 4
  store {{ [300 x ptr], i64 }} %v, ptr %a
  %p = getelementptr ptr, ptr %a, i64 %i
  %q = load ptr, ptr %p
  %r = load i32, ptr %q
  ret i32 %r
}}
"#
    );
    for (header, triple) in [
        (DARWIN, "arm64-apple-macosx15.0.0"),
        (LINUX_ARM, "aarch64-unknown-linux-gnu"),
        (LINUX_X86, "x86_64-unknown-linux-gnu"),
    ] {
        for (i, expected) in [(4, 1), (6, 2), (299, 1)] {
            assert_eq!(run_on(header, &ir, &[Val::i64(i)]), Val::i32(expected));
        }
        let m = lower_for(header, &ir);
        let d = constant(&m);
        let options = forge::CompileOptions { triple: triple.into(), ..Default::default() };
        let bytes = forge::compile_module(m, &options).unwrap();
        let file = object::File::parse(&*bytes).unwrap();
        // Mach-O puts the table after `@odd`, ELF in a section of its own.
        let mut tables = 0;
        for section in file.sections() {
            let pointers: Vec<u64> = section.relocations().filter(|(_, r)| r.size() == 64).map(|(at, _)| at).collect();
            if pointers.len() >= 300 {
                tables += 1;
                assert!(
                    section.align() >= 8 && pointers.iter().all(|at| at % 8 == 0),
                    "{triple}: aligned to {}, {pointers:?}",
                    section.align()
                );
            }
        }
        assert_eq!(tables, 1, "{triple}");
        assert_eq!((d.align, d.relocs.len()), (8, 300), "{triple}");
    }
    let text = format!("[300 x i8] c\"{}\"", "a".repeat(300));
    for (value, align) in [
        (text.clone(), 1),
        (format!("{{ [300 x i8], i128 }} {{ {text}, i128 1 }}"), 16),
        (format!("<{{ [300 x i8], i64 }}> <{{ {text}, i64 1 }}>"), 1),
    ] {
        let m = lower(&format!("define void @f(ptr %p) {{\n  store {value}, ptr %p, align 1\n  ret void\n}}\n"));
        assert_eq!(constant(&m).align, align, "{value}");
    }
}

/// A packed type can have its pointers at any offset, and ld64 refuses them
/// unaligned in the data. The constant then has other offsets on Mach-O, and
/// the values of the program those of the type.
#[test]
fn packed_aggregate_snapshot_constants() {
    use object::{Object as _, ObjectSection as _};
    let ptr = |k: u32| format!("ptr getelementptr (i32, ptr @t, i64 {k})");
    let table = |from, to| format!("[{} x ptr] [{}]", to - from, (from..to).map(ptr).collect::<Vec<_>>().join(", "));
    let pairs = (0..300).map(|k| format!("<{{ i8, ptr }}> <{{ i8 9, {} }}>", ptr(k))).collect::<Vec<_>>().join(", ");
    struct Case {
        ty: &'static str,
        value: String,
        /// The indices of its fourth pointer.
        fourth: &'static str,
        /// How many pointers it has, and their offsets.
        pointers: u32,
        offset: fn(u32) -> u32,
        /// The offsets of the bytes that are 9.
        nines: &'static [u32],
        size: u32,
        align: u32,
        /// Its parts on Mach-O, each one with a copy at a use of the value.
        parts: usize,
    }
    let cases = [
        Case {
            ty: "<{ i8, [300 x ptr] }>",
            value: format!("<{{ i8 9, {} }}>", table(0, 300)),
            fourth: "1, 3",
            pointers: 300,
            offset: |k| 1 + 8 * k,
            nines: &[0],
            size: 2401,
            align: 1,
            parts: 1,
        },
        Case {
            ty: "<{ [300 x ptr], i8 }>",
            value: format!("<{{ {}, i8 9 }}>", table(0, 300)),
            fourth: "0, 3",
            pointers: 300,
            offset: |k| 8 * k,
            nines: &[2400],
            size: 2401,
            align: 1,
            parts: 1,
        },
        Case {
            ty: "<{ [2 x ptr], i8, [300 x ptr], i8 }>",
            value: format!("<{{ {}, i8 9, {}, i8 9 }}>", table(0, 2), table(2, 302)),
            fourth: "2, 1",
            pointers: 302,
            offset: |k| 8 * k + u32::from(k > 1),
            nines: &[16, 2417],
            size: 2418,
            align: 1,
            parts: 2,
        },
        Case {
            ty: "{ [300 x ptr], <{ i8, ptr }> }",
            value: format!("{{ {}, <{{ i8, ptr }}> <{{ i8 9, {} }}> }}", table(0, 300), ptr(300)),
            fourth: "0, 3",
            pointers: 301,
            offset: |k| 8 * k + u32::from(k == 300),
            nines: &[2400],
            size: 2416,
            align: 8,
            parts: 2,
        },
        Case {
            ty: "{ i128, <{ i32, [299 x ptr], i32 }> }",
            value: format!("{{ i128 9, <{{ i32, [299 x ptr], i32 }}> <{{ i32 9, {}, i32 9 }}> }}", table(0, 299)),
            fourth: "1, 1, 3",
            pointers: 299,
            offset: |k| 20 + 8 * k,
            nines: &[0, 16, 2412],
            size: 2416,
            align: 16,
            parts: 1,
        },
        Case {
            ty: "[300 x <{ i8, ptr }>]",
            value: format!("[{pairs}]"),
            fourth: "3, 1",
            pointers: 300,
            offset: |k| 1 + 9 * k,
            nines: &[0, 9, 2691],
            size: 2700,
            align: 1,
            parts: 300,
        },
    ];
    let numbers = (0..400).map(|k| format!("i32 {k}")).collect::<Vec<_>>().join(", ");
    for Case { ty, value, fourth, pointers, offset, nines, size, align, parts } in cases {
        let ir = format!(
            r#"
@t = global [400 x i32] [{numbers}]
@odd = constant <{{ ptr, i8 }}> <{{ ptr @t, i8 7 }}>, align 1
define i32 @f(i64 %at, i64 %pointer) {{
  %a = alloca {ty}
  %v = insertvalue {ty} {value}, {new}, {fourth}
  store {ty} %v, ptr %a, align 1
  %p = getelementptr i8, ptr %a, i64 %at
  %c = icmp eq i64 %pointer, 0
  br i1 %c, label %byte, label %load
byte:
  %b = load i8, ptr %p
  %z = zext i8 %b to i32
  ret i32 %z
load:
  %q = load ptr, ptr %p, align 1
  %n = load i32, ptr %q
  %old = extractvalue {ty} {value}, {fourth}
  %three = load i32, ptr %old
  %h = mul i32 %three, 1000
  %r = add i32 %h, %n
  ret i32 %r
}}
"#,
            new = ptr(399)
        );
        for (header, triple) in [
            (DARWIN, "arm64-apple-macosx15.0.0"),
            (DARWIN_X86, "x86_64-apple-macosx12.0.0"),
            (LINUX_ARM, "aarch64-unknown-linux-gnu"),
            (LINUX_X86, "x86_64-unknown-linux-gnu"),
        ] {
            let what = format!("{ty} for {triple}");
            for &at in nines {
                assert_eq!(run_on(header, &ir, &[Val::i64(at.into()), Val::i64(0)]), Val::i32(9), "{what}: byte {at}");
            }
            for k in [0, 1, 2, 3, 4, pointers - 1] {
                let want = 3000 + if k == 3 { 399 } else { k as i32 };
                assert_eq!(
                    run_on(header, &ir, &[Val::i64(offset(k).into()), Val::i64(1)]),
                    Val::i32(want),
                    "{what}: pointer {k}"
                );
            }
            let m = lower_for(header, &ir);
            let d = m.decls.datas.iter().find(|d| d.name.starts_with("__forge_aggregate.")).unwrap().clone();
            let count = insts(&m).iter().filter(|i| matches!(i, InstData::MemOp { .. })).count();
            let macho = header.contains("apple");
            // `insertvalue` puts the parts in its slot, and `store` copies that.
            // `extractvalue` reads the constant.
            assert_eq!(count, 1 + if macho { parts } else { 1 }, "{what}");
            assert_eq!(slots(&m), 2, "{what}");
            let offsets: Vec<u32> = d.relocs.iter().map(|r| r.offset).collect();
            if !macho {
                assert_eq!((d.align, d.bytes.len() as u32), (align, size), "{what}");
                assert_eq!(offsets, (0..pointers).map(offset).collect::<Vec<_>>(), "{what}");
            } else {
                assert_eq!(d.align, align.max(8), "{what}");
                assert!(
                    offsets.len() as u32 == pointers && offsets.iter().all(|at| at % 8 == 0),
                    "{what}: {offsets:?}"
                );
                let options = forge::CompileOptions { triple: triple.into(), ..Default::default() };
                let bytes = forge::compile_module(m, &options).unwrap();
                let file = object::File::parse(&*bytes).unwrap();
                let section =
                    file.sections().find(|s| s.name() == Ok("__const") && s.relocations().next().is_some()).unwrap();
                assert!(section.align() >= 8 && section.relocations().all(|(at, _)| at % 8 == 0), "{what}");
                assert_eq!(section.relocations().count() as u32, 1 + 2 * pointers, "{what}");
            }
        }
    }
}

/// The value of a constant in parts is only put together where the program
/// has memory for it: its fields, large or not, come from the parts.
#[test]
fn fields_of_packed_aggregate_constants() {
    let ptr = |k: u32| format!("ptr getelementptr (i32, ptr @t, i64 {k})");
    let table = |from, to| format!("[{} x ptr] [{}]", to - from, (from..to).map(ptr).collect::<Vec<_>>().join(", "));
    let numbers = (0..700).map(|k| format!("i32 {k}")).collect::<Vec<_>>().join(", ");
    // The offsets of its pointers are 0, 1, 3 and 6 modulo 8, and its parts
    // start at 0, 9, 2411 and 2422.
    let small = "<{ i8, ptr, i8, i16, ptr }>";
    let inner = format!("<{{ ptr, i8, [300 x ptr], i8, {small} }}>");
    let ty = format!("<{{ {inner}, [3 x i8], i32 }}>");
    let value = format!(
        "<{{ {inner} <{{ {}, i8 9, {}, i8 9, {small} <{{ i8 9, {}, i8 9, i16 9, {} }}> }}>, [3 x i8] c\"abc\", i32 9 }}>",
        ptr(1),
        table(100, 400),
        ptr(500),
        ptr(600)
    );
    let body = format!(
        r#"
@t = global [700 x i32] [{numbers}]
define i32 @f(i64 %at, i64 %kind) {{
  %a = alloca {ty}
  %inner = extractvalue {ty} {value}, 0
  %table = extractvalue {inner} %inner, 2
  %small = extractvalue {inner} %inner, 4
  %later = extractvalue {ty} {value}, 0, 4
  switch i64 %kind, label %whole [
    i64 1, label %middle
    i64 2, label %fields
    i64 3, label %changed
  ]
whole:
  store {inner} %inner, ptr %a, align 1
  br label %read
middle:
  store [300 x ptr] %table, ptr %a, align 1
  br label %read
fields:
  store {small} %small, ptr %a, align 1
  br label %read
changed:
  %new = insertvalue {ty} zeroinitializer, {inner} %inner, 0
  %last = extractvalue {small} %later, 4
  %both = insertvalue {ty} %new, ptr %last, 0, 0
  store {ty} %both, ptr %a, align 1
  br label %read
read:
  %p = getelementptr i8, ptr %a, i64 %at
  %byte = icmp slt i64 %kind, 0
  br i1 %byte, label %one, label %four
one:
  %b = load i8, ptr %p
  %z = zext i8 %b to i32
  ret i32 %z
four:
  %q = load ptr, ptr %p, align 1
  %n = load i32, ptr %q
  ret i32 %n
}}
"#
    );
    for header in [DARWIN, DARWIN_X86, LINUX_ARM, LINUX_X86] {
        let whole = [(0, 1), (9, 100), (2401, 399), (2411, 500), (2422, 600)];
        let of_kind = |kind: i64, places: &[(i64, i32)]| {
            for &(at, want) in places {
                assert_eq!(
                    run_on(header, &body, &[Val::i64(at), Val::i64(kind)]),
                    Val::i32(want),
                    "{header}{kind}: {at}"
                );
            }
        };
        of_kind(0, &whole);
        of_kind(1, &[(0, 100), (2392, 399)]);
        of_kind(2, &[(1, 500), (12, 600)]);
        of_kind(3, &[(0, 600), (9, 100), (2401, 399), (2411, 500), (2422, 600)]);
        of_kind(-1, &[(8, 9), (2409, 9), (2410, 9), (2419, 9), (2420, 9), (2421, 0)]);
        // `%a`, the zero value, and one for each `insertvalue`.
        assert_eq!(slots(&lower_for(header, &body)), 4, "{header}");
    }
}

/// Only the values a program loads or changes are on its stack. A constant is
/// not, on any target, however often it is there: with one of 1 MiB, two uses
/// would be too much for the limit, and one for the stack of a thread.
#[test]
fn large_packed_constants_take_no_stack() {
    const MIB: usize = 1 << 20;
    use object::{Object as _, ObjectSection as _};
    // The pointers of a constant have two offsets modulo 8.
    let constant = |size: usize| {
        let rest = size - 17;
        (
            format!("<{{ ptr, i8, ptr, [{rest} x i8] }}>"),
            format!(
                "<{{ ptr @t, i8 9, ptr getelementptr (i32, ptr @t, i64 1), [{rest} x i8] c\"{}\" }}>",
                "z".repeat(rest)
            ),
        )
    };
    for (header, triple) in [
        (DARWIN, "arm64-apple-macosx15.0.0"),
        (&DARWIN.replace("15.0.0", "11.0.0"), "arm64-apple-macosx11.0.0"),
        (DARWIN_X86, "x86_64-apple-macosx12.0.0"),
        (LINUX_ARM, "aarch64-unknown-linux-gnu"),
        (LINUX_X86, "x86_64-unknown-linux-gnu"),
    ] {
        for (size, uses) in [(MIB, 1), (MIB, 2), (MIB - 1, 3), (100_000, 21), (2401, 874)] {
            let (ty, value) = constant(size);
            let what = format!("{uses} x {size} for {triple}");
            let stores: String = (0..uses)
                .map(|i| {
                    format!(
                        "  %p{i} = getelementptr i8, ptr %p, i64 {}\n  store {ty} {value}, ptr %p{i}, align 1\n",
                        i * size
                    )
                })
                .collect();
            let m = lower_for(
                header,
                &format!("@t = external global [2 x i32]\ndefine void @f(ptr %p) {{\n{stores}  ret void\n}}\n"),
            );
            assert_eq!(slots(&m), 0, "{what}");
            let copies = insts(&m).iter().filter(|i| matches!(i, InstData::MemOp { .. })).count();
            assert_eq!(copies, uses * if header.contains("apple") { 2 } else { 1 }, "{what}");
            if uses > 2 || !triple.starts_with("arm64") {
                continue;
            }
            for opt_level in [forge::OptLevel::O0, forge::OptLevel::O2] {
                let options = forge::CompileOptions { triple: triple.into(), opt_level, ..Default::default() };
                let bytes = forge::compile_module(m.clone(), &options).unwrap();
                let file = object::File::parse(&*bytes).unwrap();
                let text = file.section_by_name("__text").unwrap();
                let code = text.data().unwrap().as_chunks().0.iter().map(|&w| u32::from_le_bytes(w));
                // `sub sp, sp, #n`: at most a few saved registers.
                let frame: u32 = code
                    .filter(|w| w & 0xff80_03ff == 0xd100_03ff)
                    .map(|w| (w >> 10 & 0xfff) << if w & 1 << 22 == 0 { 0 } else { 12 })
                    .sum();
                assert!(frame <= 64, "{what} {opt_level:?}: a frame of {frame} bytes");
            }
        }
        // What does take a slot still counts, with its alignment.
        let changed = |size: usize, values: usize| {
            let (ty, value) = constant(size);
            let inserts: String = (0..values)
                .map(|i| {
                    format!("  %v{i} = insertvalue {ty} {value}, ptr %p, 0\n  store {ty} %v{i}, ptr %p, align 1\n")
                })
                .collect();
            let ir = format!(
                "@t = external global [2 x i32]\ndefine void @f(ptr %p) {{\n  store {ty} {value}, ptr %p, align 1\n{inserts}  ret void\n}}\n"
            );
            try_lower(header, &ir).map(|l| slots(&l.module))
        };
        let loaded = |size: usize, values: usize| {
            let loads: String =
                (0..values).map(|i| format!("  %v{i} = load [{size} x i8], ptr %p, align 1\n")).collect();
            try_lower(header, &format!("define void @f(ptr %p) {{\n{loads}  ret void\n}}\n")).map(|l| slots(&l.module))
        };
        for (size, values) in [(MIB, 1), (MIB - 1, 2)] {
            for (what, slots) in [("changed", &changed as &dyn Fn(_, _) -> _), ("loaded", &loaded)] {
                assert_eq!(slots(size, values).unwrap(), values, "{values} x {size} {what} for {triple}");
                let error = slots(size, values + 1).unwrap_err().to_string();
                assert!(error.contains("aggregate snapshot frame budget exceeded"), "{error}");
            }
        }
    }
}

#[test]
fn aarch64_register_bit_reversal() {
    let asm = |ty: &str, template: &str| {
        format!("define {ty} @f({ty} %x) {{\n  %y = call {ty} asm \"{template}\", \"=r,r\"({ty} %x)\n  ret {ty} %y\n}}\n")
    };
    let w = "rbit ${0:w}, ${1:w}";
    let x = "rbit $0, $1";
    for target in [DARWIN, LINUX_ARM] {
        let v = 0x1234_5679i32;
        assert_eq!(run_on(target, &asm("i32", w), &[Val::i32(v)]), Val::i32(v.reverse_bits()));
        assert_eq!(run_on(target, &asm("i64", x), &[Val::i64(3)]), Val::i64(3i64.reverse_bits()));
        refused(target, &asm("i64", w), ReasonKind::InlineAsm);
        refused(target, &asm("i32", x), ReasonKind::InlineAsm);
        refused(target, &asm("i32", w).replace("asm ", "asm sideeffect "), ReasonKind::InlineAsm);
        refused(target, &asm("i32", w).replace("=r,r", "=r,r,~{memory}"), ReasonKind::InlineAsm);
    }
    refused(LINUX_X86, &asm("i32", w), ReasonKind::InlineAsm);
}

#[test]
fn arm_crc_assembly_reorders_only_the_matching_tied_operands() {
    let asm = |op: &str, data: u32, crc: u32, modifier: &str| {
        format!(
            "define i{crc} @f(i{data} %data, i{crc} %crc) {{\n  %y = call i{crc} asm sideeffect \"{op} ${{0:w}}, ${{0:w}}, ${{1:{modifier}}}\", \"=r,r,0\"(i{data} %data, i{crc} %crc)\n  ret i{crc} %y\n}}\n"
        )
    };
    for target in [DARWIN, LINUX_ARM] {
        for (op, data, modifier, hex) in [
            ("crc32b", 32, "w", "1ac04000"),
            ("crc32cx", 64, "x", "9ac05c00"),
        ] {
            for crc in [32, 64] {
                let body = asm(op, data, crc, modifier);
                let m = lower_for(target, &body);
                assert!(
                    forge_ir::print::module_to_string(&m)
                        .contains(&format!("__forge_a64_asm_{hex}_Dnm_"))
                );
                for invalid in [
                    body.replace("=r,r,0", "=r,r,r"),
                    body.replace("=r,r,0", "=r,r,0,~{memory}"),
                    body.replace("${0:w}", "${0:x}"),
                ] {
                    refused(target, &invalid, ReasonKind::InlineAsm);
                }
            }
        }
        refused(target, &asm("crc32x", 32, 64, "x"), ReasonKind::InlineAsm);
        refused(target, &asm("crc32w", 32, 16, "w"), ReasonKind::InlineAsm);
    }
    refused(
        LINUX_X86,
        &asm("crc32b", 32, 64, "w"),
        ReasonKind::InlineAsm,
    );
}

#[test]
fn arm_tied_vector_value_barrier_checks_width_and_architecture() {
    let asm = |ty: &str| {
        format!(
            "define {ty} @f({ty} %x) {{\n  %y = call {ty} asm \"\", \"=w,0\"({ty} %x)\n  ret {ty} %y\n}}\n"
        )
    };
    for target in [DARWIN, LINUX_ARM] {
        for ty in ["<4 x i32>", "<8 x i8>", "double", "float"] {
            let code = asm(ty);
            for input in [&code, &code.replace("=w,0", "=w,0,~{memory}")] {
                let m = lower_for(target, input);
                forge_ir::verify::verify_module(&m).unwrap();
                assert!(forge_ir::print::module_to_string(&m).contains("volatile"));
            }
            refused(target, &code.replace("=w,0", "=w,w"), ReasonKind::InlineAsm);
            refused(target, &code.replace("=w,0", "=r,0"), ReasonKind::InlineAsm);
        }
        refused(target, &asm("ptr"), ReasonKind::InlineAsm);
        let wide = "define void @f() {\n  %y = call <8 x i32> asm \"\", \"=w,0\"(<8 x i32> zeroinitializer)\n  ret void\n}\n";
        refused(target, wide, ReasonKind::InlineAsm);
    }
    refused(LINUX_X86, &asm("<4 x i32>"), ReasonKind::InlineAsm);
}

#[test]
fn entry_bounds_distinguish_readable_and_aligned_defined_pointers() {
    for header in [DARWIN, LINUX_X86, LINUX_ARM] {
        let m = lower_for(
            header,
            r#"
define i64 @fields(
    ptr noundef nonnull align 8 dereferenceable(24) %full,
    ptr noundef nonnull align 8 dereferenceable_or_null(24) %conditional,
    ptr noundef nonnull align 4 dereferenceable(24) %misaligned,
    ptr nonnull align 8 dereferenceable(24) %poison,
    ptr noundef align 8 dereferenceable(24) %nullable,
    ptr noundef nonnull align 8 dereferenceable(4294967296) %wide,
    ptr noundef nonnull align 8 dereferenceable(0) %empty,
    ptr noundef nonnull align 16 dereferenceable(16) %aligned,
    ptr noundef nonnull align 1 dereferenceable(8) %packed,
    ptr noundef nonnull dereferenceable(8) %plain) {
entry:
    call void @release(ptr %full)
    ret i64 0
}
declare void @release(ptr)
"#,
        );
        let id = m.decls.func_by_name("fields").unwrap();
        let f = m.bodies[id.index()].as_ref().unwrap();
        assert_eq!(f.entry_deref_args, [(0, 24), (7, 16)]);
        assert_eq!(f.entry_read_args, [(2, 24), (8, 8), (9, 8)]);
        assert!(f.deref_args.is_empty());
    }
}

#[test]
fn arm_high_polynomial_multiply_takes_the_upper_lanes() {
    let code = r#"
define <16 x i8> @f(<16 x i8> %x, <2 x i64> %y) {
  %z = call <16 x i8> asm "pmull2 $0.1q, $1.2d, $2.2d", "=w,w,w"(<16 x i8> %x, <2 x i64> %y)
  ret <16 x i8> %z
}
"#;
    for target in [DARWIN, LINUX_ARM] {
        let m = lower_for(target, code);
        let text = forge_ir::print::module_to_string(&m);
        assert_eq!(
            text.lines()
                .filter(|l| l.contains("extractlane.i64x2") && l.ends_with(", 1"))
                .count(),
            2,
            "{text}"
        );
        assert!(text.contains("call @__forge_a64_pmull64("), "{text}");
        for invalid in [
            code.replace("=w,w,w", "=w,w,w,~{memory}"),
            code.replace("=w,w,w", "=w,w,r"),
            code.replace("$1.2d", "$1.1d"),
            code.replace("$2.2d", "$1.2d"),
            code.replace("asm ", "asm sideeffect "),
            code.replace("pmull2 ", "pmull "),
            code.replace("<2 x i64>", "<1 x i64>"),
            code.replace("<16 x i8>", "<8 x i8>"),
        ] {
            refused(target, &invalid, ReasonKind::InlineAsm);
        }
    }
    refused(LINUX_X86, code, ReasonKind::InlineAsm);
}

#[test]
fn expectation_hints_choose_only_the_unshared_rare_arm() {
    for header in [DARWIN, LINUX_ARM, LINUX_X86] {
        for (expected, probability, predicate, k, rare) in [
            ("0", "", "ne", "0", Some("yes")),
            ("1", "", "ne", "0", Some("no")),
            ("-3", "", "eq", "-3", Some("no")),
            ("0", "9.0e-1", "eq", "0", Some("no")),
            ("0", "1.0e-1", "ne", "0", Some("no")),
            ("0", "5.0e-1", "ne", "0", None),
            ("1", "1.0e-1", "ne", "0", None),
            ("0", "", "sge", "0", None),
            ("%x", "", "eq", "0", None),
        ] {
            let (suffix, extra_ty, extra) = if probability.is_empty() {
                ("", "", String::new())
            } else {
                (
                    ".with.probability",
                    ", double",
                    format!(", double {probability}"),
                )
            };
            let code = format!(
                r#"
declare i64 @llvm.expect{suffix}.i64(i64, i64{extra_ty})
define i32 @f(i64 %x) {{
entry:
  %v = call i64 @llvm.expect{suffix}.i64(i64 %x, i64 {expected}{extra})
  %p = icmp {predicate} i64 %v, {k}
  br i1 %p, label %yes, label %no
yes:
  ret i32 1
no:
  ret i32 0
}}
"#
            );
            let m = lower_for(header, &code);
            let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
            assert_eq!(
                f.blocks.iter().filter(|b| b.aside).count(),
                usize::from(rare.is_some()),
                "{f}"
            );
            assert_eq!(f.blocks[1].aside, rare == Some("yes"), "{f}");
            assert_eq!(f.blocks[2].aside, rare == Some("no"), "{f}");
            assert!(f.blocks.iter().all(|b| !b.cold));
            let mut interp = Interpreter::new(&m);
            for x in [-3, 0, 1, 7, i64::MIN] {
                let k = k.parse::<i64>().unwrap();
                let answer = match predicate {
                    "eq" => x == k,
                    "ne" => x != k,
                    _ => x >= k,
                };
                assert_eq!(
                    interp.call("f", &[Val::i64(x)]).unwrap(),
                    vec![Val::i32(i32::from(answer))]
                );
            }
        }
        let body = r#"
declare i1 @llvm.expect.i1(i1, i1)
define i32 @f(i1 %flag) {
entry:
  %v = call i1 @llvm.expect.i1(i1 %flag, i1 true)
  br i1 %v, label %yes, label %shared
yes:
  br label %shared
shared:
  ret i32 1
}
"#;
        for (hint, idx) in [("true", None), ("false", Some(1))] {
            let m = lower_for(header, &body.replace("i1 true", &format!("i1 {hint}")));
            let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
            for (i, b) in f.blocks.iter().enumerate() {
                assert_eq!(b.aside, idx == Some(i), "{f}");
            }
        }
    }
}

#[test]
fn float_constants_of_llvm_23() {
    let body = "@g = constant [4 x float] [float 1.000000e-01, float f0x4B800000, float -qnan, float +inf]\n\
                define double @f(double %x) {\nf0x12:\n  %a = fmul double %x, f0x4022000000000000\n  %b = fadd double %a, -1.500000e+00\n  ret double %b\n}\n\
                define <2 x float> @v(<2 x float> %x) {\n  %a = fadd <2 x float> %x, <float 1.000000e-01, float +snan(0x1)>\n  ret <2 x float> %a\n}\n";
    assert_eq!(run(body, &[Val::f64(2.0)]), Val::f64(16.5));
    let expected: Vec<u8> = [0x3dcc_cccd_u32, 0x4b80_0000, 0xffc0_0000, 0x7f80_0000].iter().flat_map(|v| v.to_le_bytes()).collect();
    let m = lower(body);
    assert_eq!(m.decls.datas[m.decls.data_by_name("g").unwrap().index()].bytes, expected);
}

/// The bits of a mask as a vector or a float, and back.
#[test]
fn masks_as_the_bits_of_other_types() {
    let through = |lanes: u32, ty: &str| {
        format!("define i64 @f(i64 %x) {{\n  %n = trunc i64 %x to i{lanes}\n  %m = bitcast i{lanes} %n to <{lanes} x i1>\n  %flip = xor <{lanes} x i1> %m, splat (i1 true)\n  \
                 %v = bitcast <{lanes} x i1> %flip to {ty}\n  %k = bitcast {ty} %v to <{lanes} x i1>\n  %b = bitcast <{lanes} x i1> %k to i{lanes}\n  %r = zext i{lanes} %b to i64\n  ret i64 %r\n}}\n")
    };
    let x = 0x0123_4567_89ab_cdef_u64;
    for (lanes, ty) in [(32, "<4 x i8>"), (32, "float"), (16, "<2 x i8>"), (32, "<2 x i16>")] {
        let want = !x & (u64::MAX >> (64 - lanes));
        assert_eq!(run(&through(lanes, ty), &[Val::i64(x as i64)]), Val::i64(want as i64), "{lanes} {ty}");
    }
}

/// `cpuid`, in the forms of `<cpuid.h>`, simdjson and zstd.
#[test]
fn x86_instructions_with_fixed_registers() {
    let called = |body: &str| {
        let m = lower_for(LINUX_X86, body);
        let (_, f) = m.defined_funcs().next().unwrap();
        let names = f.layout_insts().filter_map(|(_, i)| match f.inst(i) {
            InstData::Call { callee, .. } => Some(m.decls.func(*callee).name.clone()),
            _ => None,
        });
        names.collect::<Vec<_>>()
    };
    let flags = "~{dirflag},~{fpsr},~{flags}";
    let four = |template: &str, constraints: &str| {
        format!("define i32 @f(i32 %a, i32 %c) {{\n  %r = call {{ i32, i32, i32, i32 }} asm sideeffect \"{template}\", \"{constraints},{flags}\"(i32 %a, i32 %c)\n  \
                 %b = extractvalue {{ i32, i32, i32, i32 }} %r, 1\n  ret i32 %b\n}}\n")
    };
    let all = "__forge_x86_asm_0fa2_oq0_oq3_oq1_oq2_iq0_iq1";
    let plain = four("cpuid\\0A\\09", "={ax},={bx},={cx},={dx},0,2");
    assert_eq!(called(&plain), [all]);
    assert_eq!(called(&four("  xchgq  %rbx,${1:q}\\0A  cpuid\\0A  xchgq  %rbx,${1:q}", "={ax},=r,={cx},={dx},0,2")), [all]);
    let one = format!("define i32 @f() {{\n  %r = call i32 asm \"cpuid\", \"={{ax}},{{ax}},~{{ebx}},~{{ecx}},~{{edx}},{flags}\"(i32 0)\n  ret i32 %r\n}}\n");
    assert_eq!(called(&one), ["__forge_x86_asm_0fa2_oq0_iq0_kg1_kg2_kg3"]);
    refused(DARWIN, &plain, ReasonKind::InlineAsm);
    refused(LINUX_X86, &plain.replace("i32 %", "i16 %"), ReasonKind::InlineAsm);
}

/// `ZSTD_selectAddr`.
#[test]
fn x86_conditional_moves() {
    let body = |cc: &str, ty: &str| {
        format!("define i64 @f(i64 %x, i64 %y) {{\n  %a = trunc i64 %x to i32\n  %b = trunc i64 %y to i32\n  %p = inttoptr i64 111 to ptr\n  %q = inttoptr i64 222 to ptr\n  \
                 %r = call {ty} asm \"cmp $1, $2\\0Acmov{cc} $3, $0\\0A\", \"=r,r,r,r,0,~{{dirflag}},~{{fpsr}},~{{flags}}\"(i32 %a, i32 %b, ptr %q, ptr %p)\n  \
                 %i = ptrtoint {ty} %r to i64\n  ret i64 %i\n}}\n")
    };
    for (cc, below, equal, above) in [("a", 111, 111, 222), ("be", 222, 222, 111), ("g", 222, 111, 111), ("l", 111, 111, 222), ("ne", 222, 111, 222)] {
        // (As signed numbers, the first and the last pair are the other way around.)
        for (x, y, want) in [(0xffff_ffff, 5, below), (7, 7, equal), (5, 0xffff_ffff_u64, above)] {
            let got = run_on(LINUX_X86, &body(cc, "ptr"), &[Val::i64(x), Val::i64(y as i64)]);
            assert_eq!(got, Val::i64(want), "{cc} {x} {y}");
        }
    }
    refused(DARWIN, &body("a", "ptr"), ReasonKind::InlineAsm);
}

/// A choice that C wrote as a comparison and a conditional move stays one: here
/// it is what a merge of two sorted arrays stores, and with a `select` in its
/// place the optimizer makes a branch of it (`merge_steps`).
#[test]
fn x86_conditional_moves_never_become_branches() {
    let array = |values: [i64; 4]| values.map(|v| format!("i64 {v}")).join(", ");
    let body = |chosen: &str| {
        format!(
            "@a = global [4 x i64] [{}]\n@b = global [4 x i64] [{}]\n@out = global [7 x i64] zeroinitializer\n\
             define i64 @f(i64 %n) {{\nentry:\n  br label %loop\nloop:\n  %i = phi i64 [ 0, %entry ], [ %i1, %body ]\n  \
             %l = phi ptr [ @a, %entry ], [ %l1, %body ]\n  %r = phi ptr [ @b, %entry ], [ %r1, %body ]\n  \
             %more = icmp ult i64 %i, %n\n  br i1 %more, label %body, label %done\nbody:\n  \
             %x = load i64, ptr %l\n  %y = load i64, ptr %r\n  %lt = icmp ult i64 %x, %y\n  %ge = icmp uge i64 %x, %y\n  \
             %v = {chosen}\n  %o = getelementptr i64, ptr @out, i64 %i\n  store i64 %v, ptr %o\n  \
             %lz = zext i1 %lt to i64\n  %rz = zext i1 %ge to i64\n  %l1 = getelementptr i64, ptr %l, i64 %lz\n  %r1 = getelementptr i64, ptr %r, i64 %rz\n  \
             %i1 = add i64 %i, 1\n  br label %loop\ndone:\n  ret i64 %i\n}}\n",
            array([1, 4, 4, 9]),
            array([2, 4, 7, 9]),
        )
    };
    let merged = |body: &str| {
        let mut m = lower_for(LINUX_X86, body);
        let out = m.decls.data_by_name("out").unwrap();
        let mut results = Vec::new();
        let branches = [0, 1].map(|round| {
            if round == 1 {
                forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O3);
                forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{body}"));
            }
            let mut it = Interpreter::new(&m);
            assert_eq!(it.call("f", &[Val::i64(7)]).unwrap()[0], Val::i64(7));
            assert!(it.log.is_empty(), "call to {}", it.log[0].name);
            results.push(it.data_bytes(out).chunks(8).map(|v| u64::from_le_bytes(v.try_into().unwrap())).collect::<Vec<_>>());
            insts(&m).iter().filter(|i| matches!(i, InstData::Brif { .. })).count()
        });
        assert_eq!(results, [[1, 2, 4, 4, 4, 7, 9]; 2], "{body}");
        (branches, forge_ir::print::module_to_string(&m))
    };
    let asm = |cc: &str, args: &str| format!("call i64 asm \"cmp $1, $2\\0Acmov{cc} $3, $0\\0A\", \"=r,r,r,r,0,~{{dirflag}},~{{fpsr}},~{{flags}}\"({args})");
    for chosen in [asm("b", "i64 %y, i64 %x, i64 %x, i64 %y"), asm("ae", "i64 %y, i64 %x, i64 %y, i64 %x")] {
        let ([before, after], text) = merged(&body(&chosen));
        assert_eq!((before, after), (1, 1), "{text}");
        assert!(text.contains("call @__forge_x86_cmpcmov_64_64_") && !text.contains("select"), "{text}");
    }
    // (Else this test would show nothing.)
    let ([before, after], text) = merged(&body("select i1 %lt, i64 %x, i64 %y"));
    assert!(before == 1 && after > 1, "{text}");
}

/// The lines and the target of `module asm` as LLVM 23 writes them.
#[test]
fn module_assembly_with_properties() {
    let body = |properties: &str, line: &str| format!("module asm({properties})\n    \".globl g\"\n    \"{line}\"\n\ndefine void @f() {{\n  ret void\n}}\n");
    let both = "target_features: \"+cx8,+sse2\", target_cpu: \"x86-64\"";
    for properties in [both, "target_cpu: \"x86-64\""] {
        let m = lower_for(LINUX_X86, &body(properties, ".globl h"));
        assert_eq!(m.decls.undefined, ["g", "h"]);
    }
    refused(LINUX_X86, &body(both, "nop"), ReasonKind::InlineAsm);
    assert!(parse_module(&format!("{LINUX_X86}{}", body("dialect: \"intel\"", ".globl h"))).is_err());
}

/// A load of 192 bits under a mask, of which a shuffle takes some lanes: how
/// LLVM reads two of the three fields of a struct with AVX-512 (Zig's
/// `std.debug` sorts such lines).
#[test]
fn masked_loads_of_three_quarters_of_a_register() {
    const AVX512: &str = "+avx,+avx2,+avx512f,+avx512vl,+avx512bw";
    let data: Vec<u8> = (0..24u32).map(|i| (i * 37 + 11) as u8).collect();
    let text: String = data.iter().map(|b| format!("\\{b:02X}")).collect();
    // `second`: the other operand of the shuffle; `mask`: of all lanes.
    let body = |n: usize, elem: &str, mask: &str, idx: &[Option<usize>], second: &str| {
        let bits = |on: usize| format!("<{on} x i1>");
        let idx: Vec<String> = idx.iter().map(|i| i.map_or("i32 poison".into(), |i| format!("i32 {i}"))).collect();
        let (len, size) = (idx.len(), 24 / n);
        let name = elem.replace("float", "f32").replace("double", "f64");
        format!(
            "@g = global [24 x i8] c\"{text}\", align 1\n@out = global [{} x i8] zeroinitializer, align 1\n\
             declare <{n} x {elem}> @llvm.masked.load.v{n}{name}.p0(ptr, {m}, <{n} x {elem}>)\n\
             define i32 @f(i32 %x) {{\n  %i = trunc i32 %x to i{n}\n  %v = bitcast i{n} %i to {m}\n  \
             %a = call <{n} x {elem}> @llvm.masked.load.v{n}{name}.p0(ptr align 1 @g, {m} {mask}, <{n} x {elem}> poison)\n  \
             %s = shufflevector <{n} x {elem}> %a, <{n} x {elem}> {second}, <{len} x i32> <{}>\n  store <{len} x {elem}> %s, ptr @out, align 1\n  ret i32 0\n}}\n",
            len * size,
            idx.join(", "),
            m = bits(n),
        )
    };
    let run = |body: &str, x: i32| {
        let mut m = lower_for(LINUX_X86, &with_features(AVX512, body));
        let mut results = Vec::new();
        for _ in 0..2 {
            {
                let mut it = Interpreter::new(&m);
                x86_model::register(&mut it, &m);
                it.call("f", &[Val::i32(x)]).unwrap_or_else(|e| panic!("{e:?}\n{body}"));
                assert!(it.log.is_empty(), "call to {}", it.log[0].name);
                results.push(it.data_bytes(m.decls.data_by_name("out").unwrap()).to_vec());
            }
            forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O2);
        }
        assert_eq!(results[0], results[1], "{body}");
        results.remove(0)
    };
    for (n, elem) in [(24, "i8"), (12, "i16"), (6, "i32"), (3, "i64"), (6, "float"), (3, "double")] {
        let size = 24 / n;
        // Without the lanes from 4 bytes on to 12, or the second of three.
        let on = |i: usize| if n == 3 { i != 1 } else { !(4..12).contains(&(i * size)) };
        let fixed = format!("<{}>", (0..n).map(|i| format!("i1 {}", on(i))).collect::<Vec<_>>().join(", "));
        let kept: Vec<usize> = (0..n).filter(|&i| on(i)).collect();
        for len in [16, 32, 64].map(|bytes| bytes / size) {
            let rotated: Vec<Option<usize>> = (0..len).map(|i| Some(kept[(i + 3) % kept.len()])).collect();
            let some: Vec<Option<usize>> = rotated.iter().enumerate().map(|(i, &from)| from.filter(|_| i % 3 != 1)).collect();
            let zeros: Vec<Option<usize>> = rotated.iter().enumerate().map(|(i, &from)| if i % 4 == 2 { Some(n + i % n) } else { from }).collect();
            for (idx, second) in [(&rotated, "poison"), (&some, "poison"), (&zeros, "zeroinitializer"), (&rotated, "%a"), (&zeros, "%a")] {
                let twice = zeros.iter().map(|i| i.map(|i| if i >= n { n + kept[i % kept.len()] } else { i })).collect::<Vec<_>>();
                let idx = if second == "%a" && idx == &zeros { &twice } else { idx };
                for (mask, x) in [(fixed.as_str(), 0), ("%v", kept.iter().map(|i| 1 << i).sum())] {
                    let got = run(&body(n, elem, mask, idx, second), x);
                    for (i, &from) in idx.iter().enumerate() {
                        let Some(from) = from else { continue };
                        let want = if from >= n && second != "%a" { &[0; 8][..size] } else { &data[from % n * size..][..size] };
                        assert_eq!(&got[i * size..][..size], want, "lane {i} of <{len} x {elem}> with {mask}, {second}");
                    }
                }
            }
        }
        // Any other use, or processor, is left to LLVM.
        let load = body(n, elem, &fixed, &[Some(0); 2], "poison");
        let load = load.replace("<2 x i32>", &format!("<{n} x i32>")).replace("<i32 0, i32 0>", "zeroinitializer").replace(&format!("store <2 x {elem}>"), &format!("store <{n} x {elem}>"));
        refused(LINUX_X86, &with_features(AVX512, &load), ReasonKind::WideVector);
        let over = body(n, elem, &fixed, &[Some(0); 2], "poison").replace(&format!("<{n} x {elem}> poison)"), &format!("<{n} x {elem}> splat ({elem} {}))", if elem.starts_with('i') { "1" } else { "1.0" }));
        refused(LINUX_X86, &with_features(AVX512, &over), ReasonKind::WideVector);
    }
    let four: Vec<_> = (0..16).map(|i| Some(i % 4)).collect();
    refused(LINUX_X86, &with_features("+avx,+avx2", &body(24, "i8", "splat (i1 true)", &four, "poison")), ReasonKind::Intrinsic);
}

const STRCMP: &str = r#"
@lit = private unnamed_addr constant [2 x i8] c"X\00", align 1
declare i32 @strcmp(ptr, ptr)
define i32 @f(ptr %p) {
  %n = call i32 @strcmp(ptr %p, ptr @lit)
  %match = icmp eq i32 %n, 0
  %answer = zext i1 %match to i32
  ret i32 %answer
}
"#;

fn lower_strcmp(header: &str, body: &str, optimized_clang: bool) -> Module {
    let opts = LowerOptions { optimized_clang, ..Default::default() };
    let m = forge_llvm_ir::lower_text(&format!("{header}{body}"), &opts).unwrap().module;
    forge_ir::verify::verify_module(&m).unwrap();
    m
}

#[test]
fn short_strcmp_does_not_read_past_a_terminator() {
    for header in [DARWIN, LINUX_X86] {
        for (lit, expected) in [(r#"[1 x i8] c"\00""#, b"".as_slice()), (r#"[2 x i8] c"X\00""#, b"X"), (r#"[2 x i8] c"\FF\00""#, b"\xff")] {
            for reverse in [false, true] {
                let mut src = STRCMP.replace(r#"[2 x i8] c"X\00""#, lit);
                if reverse {
                    src = src.replace("ptr %p, ptr @lit", "ptr @lit, ptr %p").replace("eq i32 %n, 0", "ne i32 0, %n");
                }
                let mut m = lower_strcmp(header, &src, true);
                for _ in 0..2 {
                    assert!(!insts(&m).iter().any(|i| matches!(i, InstData::Call { .. })));
                    for input in [b"\0".as_slice(), b"X\0", b"XY\0", b"\xff\0", b"\xffX\0", b"a\0"] {
                        let mut it = Interpreter::new(&m);
                        let len = input.len() as u64;
                        let p = it.mem.malloc(len).unwrap();
                        it.mem.slice_mut(p, len).unwrap().copy_from_slice(input);
                        // A read past NUL would trap at the end of the interpreter heap.
                        let want = (input[..input.len() - 1] == *expected) ^ reverse;
                        assert_eq!(it.call("f", &[Val::ptr(p)]).unwrap(), [Val::i32(i32::from(want))], "{src} {input:?}");
                    }
                    forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O2);
                    forge_ir::verify::verify_module(&m).unwrap();
                }
            }
        }
    }
}

#[test]
fn short_strcmp_requires_the_library_call_and_only_zero_tests() {
    let kept = |m: &Module| insts(m).iter().any(|i| matches!(i, InstData::Call { .. }));
    assert!(kept(&lower_strcmp(DARWIN, STRCMP, false)));
    for body in [
        STRCMP.replace("private unnamed_addr constant", "internal global"),
        STRCMP.replace("private unnamed_addr constant", "weak constant"),
        STRCMP.replace("private unnamed_addr constant", "private externally_initialized constant"),
        STRCMP.replace(r#"[2 x i8] c"X\00""#, r#"[3 x i8] c"XY\00""#),
        STRCMP.replace(r#"c"X\00""#, r#"c"XY""#),
        STRCMP.replace("eq i32 %n, 0", "slt i32 %n, 0"),
        STRCMP.replace("eq i32 %n, 0", "ne i32 %n, 1"),
        STRCMP.replace("ret i32 %answer", "br label %next\nnext:\n  ret i32 %n"),
        STRCMP.replace("declare i32 @strcmp(ptr, ptr)", "define internal i32 @strcmp(ptr %a, ptr %b) {\n  ret i32 7\n}"),
        STRCMP.replace("declare i32 @strcmp(ptr, ptr)", "declare i32 @strcmp(ptr, ptr) #0") + "attributes #0 = { nobuiltin }\n",
    ] {
        assert!(kept(&lower_strcmp(DARWIN, &body, true)), "{body}");
    }
    for body in [
        STRCMP.replace("ptr @lit)", "ptr @lit) nobuiltin"),
        STRCMP.replace("ptr %p) {", "ptr %p) \"no-builtin-strcmp\" {"),
    ] {
        let opts = LowerOptions { optimized_clang: true, ..Default::default() };
        let src = format!("{DARWIN}{body}");
        assert!(matches!(lower_module(&parse_module(&src).unwrap(), &opts),
            Err(LowerError::Unsupported(r)) if r.kind == ReasonKind::NoBuiltins));
    }
}

#[test]
fn empty_immediate_inline_asm_markers() {
    let m = lower_for(
        DARWIN,
        "define void @f() {\n  tail call void asm sideeffect \"\", \"n\"(i32 0)\n  call void asm \"\", \"n,~{memory}\"(i64 7)\n  ret void\n}\n",
    );
    assert!(insts(&m).iter().any(|i| matches!(i, InstData::Fence { .. })));
    refused(DARWIN, "define void @f(i32 %x) {\n  call void asm sideeffect \"\", \"n\"(i32 %x)\n  ret void\n}\n", ReasonKind::InlineAsm);
    refused(DARWIN, "define void @f() {\n  call void asm sideeffect \"\", \"n\"(ptr null)\n  ret void\n}\n", ReasonKind::InlineAsm);
    refused(DARWIN, "define void @f() {\n  call void asm sideeffect \"nop\", \"n\"(i32 0)\n  ret void\n}\n", ReasonKind::InlineAsm);
}

#[test]
fn wide_zero_extended_stores_for_swift_payloads() {
    let m = lower_for(
        DARWIN,
        "define void @store_256(ptr %p, i32 %x) {\n  %z = zext i32 %x to i256\n  store i256 %z, ptr %p, align 1\n  ret void\n}\n\
         define void @store_640(ptr %p, i32 %x) {\n  %z = zext i32 %x to i640\n  store i640 %z, ptr %p, align 1\n  ret void\n}\n\
         define void @store_zero(ptr %p) {\n  store i256 0, ptr %p, align 1\n  ret void\n}\n",
    );
    let mut it = Interpreter::new(&m);
    let p = it.mem.malloc(81).unwrap();
    it.mem.slice_mut(p, 81).unwrap().fill(0xAA);
    it.call("store_256", &[Val::ptr(p), Val::i32(0x1234_5678)]).unwrap();
    let mut want = [0u8; 33];
    want[..4].copy_from_slice(&0x1234_5678u32.to_le_bytes());
    want[32] = 0xAA;
    assert_eq!(it.mem.slice_mut(p, 33).unwrap(), &want);

    it.mem.slice_mut(p, 81).unwrap().fill(0xBB);
    it.call("store_640", &[Val::ptr(p), Val::i32(0xDEAD_BEEF_u32 as i32)]).unwrap();
    let mut want640 = [0u8; 81];
    want640[..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    want640[80] = 0xBB;
    assert_eq!(it.mem.slice_mut(p, 81).unwrap(), &want640);

    it.mem.slice_mut(p, 33).unwrap().fill(0xCC);
    it.call("store_zero", &[Val::ptr(p)]).unwrap();
    let mut want0 = [0u8; 33];
    want0[32] = 0xCC;
    assert_eq!(it.mem.slice_mut(p, 33).unwrap(), &want0);

    // Unsupported uses of a wide zext or non-byte-multiple widths are still refused.
    refused(
        DARWIN,
        "define void @bad_op(ptr %p, i32 %x) {\n  %z = zext i32 %x to i256\n  %s = shl i256 %z, 8\n  store i256 %s, ptr %p, align 1\n  ret void\n}\n",
        ReasonKind::Type,
    );
    refused(
        DARWIN,
        "define void @bad_width(ptr %p, i32 %x) {\n  %z = zext i32 %x to i130\n  store i130 %z, ptr %p, align 1\n  ret void\n}\n",
        ReasonKind::Type,
    );
    refused(
        DARWIN,
        "define void @bad_neg(ptr %p) {\n  store i256 -1, ptr %p, align 1\n  ret void\n}\n",
        ReasonKind::Type,
    );
}
