use forge_llvm_ir::ast::*;
use forge_llvm_ir::layout::{DataLayout, Endianness, LayoutError, Mangling, TypeLayouts};
use forge_llvm_ir::lex::decode_llvm_bytes;
use forge_llvm_ir::{Census, ParseError, UnsupportedKind, parse};
use rustc_hash::FxHashMap;

/// Recursive parsing must reach the same limit on an unoptimized build
/// with the standard test thread stack.
#[test]
fn nested_constant_expressions_reach_the_depth_limit() {
    for (ty, open, first, close) in [
        ("ptr", "bitcast (ptr ", "null", " to ptr)"),
        ("ptr", "getelementptr (i8, ptr ", "null", ", i64 0)"),
        ("i32", "add (i32 ", "0", ", i32 1)"),
        ("i32", "select (i1 true, i32 ", "0", ", i32 1)"),
        ("i32", "extractvalue ({ i32 } { i32 ", "0", " }, 0)"),
    ] {
        let nested = |n| format!("@x = global {ty} {}{first}{}", open.repeat(n), close.repeat(n));
        assert!(parse(&nested(48)).is_ok(), "{open}");
        assert!(matches!(parse(&nested(150)), Err(ParseError::Unsupported(u)) if u.kind == UnsupportedKind::NestingLimit), "{open}");
    }
}

#[test]
fn completed_blocks_and_operand_lists_release_spare_slots() {
    let m = parse(
        r#"
        define void @f(ptr %base) {
            br label %body
        body:
            %a = getelementptr i8, ptr %base, i64 -1, !dbg !14
            call void @sink(ptr nonnull %a)
            call void @log(i32 1, i32 2, i32 3, i32 4, i32 5)
            call void @tick()
            ret void
        }
        "#,
    )
    .unwrap();
    let blocks = &m.functions[0].blocks;
    assert_eq!(blocks.len(), 2);
    for (block, len) in blocks.iter().zip([1, 5]) {
        assert_eq!(block.insts.len(), len);
        assert_eq!(block.insts.capacity(), len);
    }
    let body = &blocks[1].insts;
    let InstKind::GetElementPtr { indices, .. } = &body[0].kind else {
        panic!()
    };
    assert_eq!(body[0].dbg, Some(14));
    assert_eq!((indices.len(), indices.capacity()), (1, 1));
    for (call, len) in body[1..4].iter().zip([1, 5, 0]) {
        let InstKind::Call { args, .. } = &call.kind else {
            panic!()
        };
        assert_eq!((args.len(), args.capacity()), (len, len));
        if len == 1 {
            let attrs = &args[0].attrs;
            assert_eq!((attrs.len(), attrs.capacity()), (1, 1));
        }
    }
}

#[test]
fn rejects_typed_pointers_cleanly() {
    let cases = [
        "define i8* @f(i8* %p) { ret i8* %p }",
        "define void @f(%struct.Foo* %p) { ret void }",
        "define void @f([4 x i8]* %p) { ret void }",
        "define void @f(void (i32)* %cb) { ret void }",
        "@g = global i32* null",
        "define void @f(i8 addrspace(1)* %p) { ret void }",
        "define void @f(void (i32) addrspace(1)* %cb) { ret void }",
    ];
    for src in cases {
        let err = parse(src).expect_err(&format!("expected TypedPointers error for: {src}"));
        match err {
            ParseError::Unsupported(u) => {
                assert_eq!(u.kind, UnsupportedKind::TypedPointers, "src: {src}");
                assert_eq!(u.line, 1);
                assert!(u.col >= 1);
            }
            other => panic!("expected Unsupported(TypedPointers), got {other:?} for: {src}"),
        }
    }
}

#[test]
fn parses_modern_clang_17_to_21_attributes_and_flags() {
    let ir = r#"
source_filename = "modern.c"
target datalayout = "e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-n32:64-S128-Fn32"
target triple = "arm64-apple-macosx15.0.0"

%struct.Pair = type { i32, i64 }

define dso_local noundef range(i32 0, 100) i32 @modern_fn(
    ptr dead_on_unwind noalias writable sret(%struct.Pair) align 8 %out,
    ptr noundef nonnull align 4 dereferenceable(4) captures(none) initializes((0, 4)) %in,
    float nofpclass(nan inf) %x,
    i32 noundef zeroext %k
) local_unnamed_addr #0 !dbg !10 {
entry:
  #dbg_declare(ptr %in, !12, !DIExpression(), !13)
  %v = load i32, ptr %in, align 4, !tbaa !20, !range !21, !noundef !22
  #dbg_value(i32 %v, !14, !DIExpression(), !13)
  #dbg_assign(i32 %v, !14, !DIExpression(), !15, ptr %in, !DIExpression(), !13)
  #dbg_label(!16, !13)
  %ext = zext nneg i32 %v to i64
  %tr = trunc nuw nsw i64 %ext to i32
  %orv = or disjoint i32 %tr, %k
  %cmp = icmp samesign ult i32 %orv, 10
  %fp = uitofp nneg i32 %v to float
  %sum = fadd fast nnan ninf nsz arcp contract afn reassoc float %fp, %x
  %neg = fneg nnan float %sum
  %fc = fcmp fast ogt float %neg, 0.000000e+00
  %sel = select fast i1 %fc, i32 %orv, i32 42
  %gep = getelementptr inbounds nusw nuw %struct.Pair, ptr %out, i64 0, i32 1
  store i64 %ext, ptr %gep, align 8, !tbaa !20
  %vec = shufflevector <4 x i32> splat (i32 7), <4 x i32> poison, <4 x i32> zeroinitializer
  %lane = extractelement <4 x i32> %vec, i32 0
  %res = add nuw nsw i32 %sel, %lane
  %res2 = select i1 %cmp, i32 %res, i32 0
  ret i32 %res2, !dbg !13
}

attributes #0 = { nounwind ssp uwtable(sync) memory(argmem: readwrite) allocsize(1, 2) vscale_range(1, 16) "frame-pointer"="non-leaf" "target-cpu"="apple-m1" "target-features"="+neon,+crc" }

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, producer: "clang", isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "modern.c", directory: "/tmp/src")
!10 = distinct !DISubprogram(name: "modern_fn", linkageName: "modern_fn", scope: !1, file: !1, line: 5, scopeLine: 6, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!13 = !DILocation(line: 12, column: 3, scope: !10)
!20 = !{!21, !21, i64 0}
!21 = !{i32 0, i32 2}
!22 = !{}
"#;

    let m = parse(ir).expect("modern IR should parse");
    assert_eq!(m.source_filename, Some("modern.c"));
    assert_eq!(m.target_triple, Some("arm64-apple-macosx15.0.0"));
    assert_eq!(m.functions.len(), 1);
    let f = &m.functions[0];
    assert_eq!(f.name, GlobalRef::Named("modern_fn"));
    assert_eq!(f.dbg, Some(10));
    assert_eq!(f.params.len(), 4);
    assert_eq!(f.blocks.len(), 1);
    // 4 #dbg_* records were skipped; 17 real instructions remain.
    assert_eq!(f.blocks[0].insts.len(), 17);
    assert_eq!(f.blocks[0].insts.last().unwrap().dbg, Some(13));

    // Debug metadata extracted cleanly.
    let loc = m.debug.locations.get(&13).expect("DILocation !13");
    assert_eq!(loc.line, 12);
    assert_eq!(loc.column, 3);
    assert_eq!(loc.scope, Some(10));
    let sp = m.debug.subprograms.get(&10).expect("DISubprogram !10");
    assert_eq!(sp.name, Some("modern_fn"));
    assert_eq!(sp.file, Some(1));
    assert_eq!(sp.line, 5);
    let file = m.debug.files.get(&1).expect("DIFile !1");
    assert_eq!(file.filename, Some("modern.c"));
    assert_eq!(file.directory, Some("/tmp/src"));
    let cu = m.debug.compile_units.get(&0).expect("DICompileUnit !0");
    assert_eq!(cu.file, Some(1));
    assert!(cu.is_optimized);
}

#[test]
fn parses_all_instructions_globals_aliases_and_const_exprs() {
    let ir = r#"
module asm ".globl _asm_stub"

%struct.Opaque = type opaque
%struct.Packed = type <{ i8, i32, i16 }>

$comdat_sym = comdat any

@.str = private unnamed_addr constant [6 x i8] c"hi\0A\00\FF\5C", align 1
@tls_var = internal thread_local(initialexec) global i64 42, align 8
@ext_decl = external global i32
@fn_ptr_global = internal constant ptr @ctor, align 8
@ptr_tbl = global [2 x ptr] [ptr getelementptr inbounds ([6 x i8], ptr @.str, i64 0, i64 2), ptr inttoptr (i64 add (i64 ptrtoint (ptr @.str to i64), i64 4) to ptr)], section "__DATA,__const", align 8
@alias_str = hidden alias [6 x i8], ptr @.str
@llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 65535, ptr @ctor, ptr null }]
@llvm.used = appending global [1 x ptr] [ptr @ctor], section "llvm.metadata"

declare i32 @printf(ptr, ...) nounwind
declare i32 @__gxx_personality_v0(...)

define internal void @ctor() {
  ret void
}

define i32 @kitchen_sink(ptr %p, ptr %va, i32 %n, double %d) personality ptr @__gxx_personality_v0 {
entry:
  %slot = alloca i32, align 4
  %dyn = alloca i8, i32 %n, align 1
  store volatile i32 %n, ptr %slot, align 4
  %lv = load atomic i32, ptr %slot syncscope("singlethread") acquire, align 4
  store atomic i32 %lv, ptr %slot release, align 4
  fence seq_cst
  %cas = cmpxchg weak volatile ptr %slot, i32 %lv, i32 1 acq_rel acquire, align 4
  %cas_old = extractvalue { i32, i1 } %cas, 0
  %cas_agg = insertvalue { i32, i1 } %cas, i32 %cas_old, 0
  %rmw = atomicrmw volatile add ptr %slot, i32 1 seq_cst, align 4
  %rmw2 = atomicrmw uinc_wrap ptr %slot, i32 10 monotonic, align 4
  %subv = sub nsw i32 %rmw, %rmw2
  %mulv = mul nuw i32 %subv, 3
  %sdiv = sdiv exact i32 %mulv, 3
  %udiv = udiv i32 %sdiv, 2
  %srem = srem i32 %udiv, 5
  %urem = urem i32 %srem, 5
  %shl = shl nuw i32 %urem, 1
  %lshr = lshr exact i32 %shl, 1
  %ashr = ashr i32 %lshr, 1
  %andv = and i32 %ashr, 255
  %xorv = xor i32 %andv, 1
  %frz = freeze i32 %xorv
  %f1 = sitofp i32 %frz to double
  %f2 = fadd double %f1, 0x3FF0000000000000
  %f3 = fsub double %f2, %d
  %f4 = fmul double %f3, 2.500000e+00
  %f5 = fdiv double %f4, 1.5
  %f6 = frem double %f5, 3.0
  %f32 = fptrunc double %f6 to float
  %f64 = fpext float %f32 to double
  %si = fptosi double %f64 to i32
  %ui = fptoui double %f64 to i32
  %pi = ptrtoint ptr %dyn to i64
  %ip = inttoptr i64 %pi to ptr
  %bc = bitcast i32 %si to float
  %va_val = va_arg ptr %va, i32
  %v0 = insertelement <4 x i32> undef, i32 %va_val, i32 0
  %v1 = extractelement <4 x i32> %v0, i32 0
  %printed = tail call i32 (ptr, ...) @printf(ptr @.str, i32 %v1)
  call void asm sideeffect "", "~{memory}"() nounwind
  %vb = call i32 asm "", "=r,0"(i32 %printed)
  switch i32 %vb, label %sw.default [
    i32 0, label %sw.zero
    i32 1, label %sw.one
  ]

sw.zero:
  br label %merge

sw.one:
  %inv = invoke i32 (ptr, ...) @printf(ptr @.str, i32 %ui)
          to label %merge unwind label %lpad

lpad:
  %lp = landingpad { ptr, i32 }
          cleanup
          catch ptr null
  resume { ptr, i32 } %lp

sw.default:
  %addr = select i1 true, ptr blockaddress(@kitchen_sink, %merge), ptr blockaddress(@kitchen_sink, %dead)
  indirectbr ptr %addr, [label %merge, label %dead]

dead:
  unreachable

merge:
  %phi = phi i32 [ 0, %sw.zero ], [ %inv, %sw.one ], [ 9, %sw.default ]
  %final = add i32 %phi, %cas_old
  ret i32 %final
}
"#;

    let m = parse(ir).expect("kitchen_sink IR should parse");
    assert_eq!(m.module_asm, vec![".globl _asm_stub"]);
    assert_eq!(m.named_types.len(), 2);
    assert_eq!(m.comdats.len(), 1);
    assert_eq!(m.globals.len(), 7);
    assert_eq!(m.globals[2].initializer, None);
    assert_eq!(m.globals[3].initializer, Some(Constant::Global(GlobalRef::Named("ctor"))));
    assert_eq!(m.aliases.len(), 1);
    assert_eq!(m.functions.len(), 4);

    // Check escaped byte string decoding.
    if let Some(Constant::CString(raw)) = &m.globals[0].initializer {
        assert_eq!(decode_llvm_bytes(raw), vec![b'h', b'i', b'\n', 0, 0xFF, b'\\']);
    } else {
        panic!("expected CString initializer");
    }

    // Check census captures opcodes, fallback constructs, linkages.
    let census = Census::analyze(&m);
    assert_eq!(census.functions_defined, 2);
    assert_eq!(census.functions_declared, 2);
    assert_eq!(census.aliases, 1);
    assert!(census.opcodes.get("cmpxchg").copied().unwrap_or(0) == 1);
    assert!(census.opcodes.get("atomicrmw").copied().unwrap_or(0) == 2);
    assert!(census.opcodes.get("va_arg").copied().unwrap_or(0) == 1);
    assert!(census.opcodes.get("invoke").copied().unwrap_or(0) == 1);
    assert!(census.opcodes.get("landingpad").copied().unwrap_or(0) == 1);
    assert!(census.opcodes.get("indirectbr").copied().unwrap_or(0) == 1);
    assert_eq!(census.fallback_constructs.get("inline_asm").copied(), Some(2));
    assert_eq!(census.fallback_constructs.get("dynamic_alloca").copied(), Some(1));
    assert_eq!(census.fallback_constructs.get("global_alias").copied(), Some(1));
    let report = census.format_report();
    assert!(report.contains("opcodes:"));
    assert!(report.contains("fallback_constructs:"));
}

#[test]
fn datalayout_darwin_arm64_and_linux_x86_64() {
    let darwin_arm64 = DataLayout::parse(
        "e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-n32:64-S128-Fn32",
    )
    .expect("parse darwin arm64 datalayout");
    assert_eq!(darwin_arm64.endianness, Endianness::Little);
    assert_eq!(darwin_arm64.mangling, Some(Mangling::MachO));
    assert_eq!(darwin_arm64.stack_align_bits, Some(128));
    assert_eq!(darwin_arm64.native_int_widths, vec![32, 64]);
    assert_eq!(darwin_arm64.pointer_size_bytes(0), 8);
    assert_eq!(darwin_arm64.pointer_size_bytes(270), 4);

    let linux_x64 = DataLayout::parse(
        "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128",
    )
    .expect("parse linux x86_64 datalayout");
    assert_eq!(linux_x64.endianness, Endianness::Little);
    assert_eq!(linux_x64.mangling, Some(Mangling::Elf));

    let mut named: FxHashMap<&str, StructDef> = FxHashMap::default();
    // %struct.Normal = type { i8, i32, i8, ptr }
    // Offsets: 0 (i8), 4 (i32), 8 (i8), 16 (ptr) -> size 24, align 8
    named.insert(
        "struct.Normal",
        StructDef::Body {
            packed: false,
            fields: vec![Type::Int(8), Type::Int(32), Type::Int(8), Type::Ptr(0)],
        },
    );
    // %struct.Packed = type <{ i8, i32, i8, ptr }>
    // Offsets: 0, 1, 5, 6 -> size 14, align 1
    named.insert(
        "struct.Packed",
        StructDef::Body {
            packed: true,
            fields: vec![Type::Int(8), Type::Int(32), Type::Int(8), Type::Ptr(0)],
        },
    );
    // %struct.Outer = type { i16, [3 x %struct.Normal], %struct.Packed }
    // Offsets: 0 (i16), 8 ([3 x Normal], size 72 -> end 80), 80 (Packed, size 14 -> end 94), align 8 -> size 96
    named.insert(
        "struct.Outer",
        StructDef::Body {
            packed: false,
            fields: vec![
                Type::Int(16),
                Type::Array(3, Box::new(Type::NamedStruct("struct.Normal"))),
                Type::NamedStruct("struct.Packed"),
            ],
        },
    );
    named.insert("struct.Opaque", StructDef::Opaque);

    for dl in [&darwin_arm64, &linux_x64] {
        let normal_ty = Type::NamedStruct("struct.Normal");
        assert_eq!(dl.abi_align_of(&normal_ty, &named).unwrap(), 8);
        assert_eq!(dl.size_of(&normal_ty, &named).unwrap(), 24);

        let packed_ty = Type::NamedStruct("struct.Packed");
        assert_eq!(dl.abi_align_of(&packed_ty, &named).unwrap(), 1);
        assert_eq!(dl.size_of(&packed_ty, &named).unwrap(), 14);

        let outer_ty = Type::NamedStruct("struct.Outer");
        assert_eq!(dl.abi_align_of(&outer_ty, &named).unwrap(), 8);
        assert_eq!(dl.size_of(&outer_ty, &named).unwrap(), 96);

        // Odd-width integer (bitfield unit i24): store 3 B, abi align 4 B, alloc size 4 B.
        assert_eq!(dl.store_size_of(&Type::Int(24), &named).unwrap(), 3);
        assert_eq!(dl.abi_align_of(&Type::Int(24), &named).unwrap(), 4);
        assert_eq!(dl.size_of(&Type::Int(24), &named).unwrap(), 4);

        // Constant GEP offset tests:
        // gep %struct.Outer, ptr %p, i64 1, i32 1, i64 2, i32 3
        // = 1 * 96 + 8 (field 1) + 2 * 24 (elem 2) + 16 (field 3) = 168
        let off = dl.gep_const_offset(&outer_ty, &[1, 1, 2, 3], &named).unwrap();
        assert_eq!(off, 168);

        // gep into packed struct field 3 (ptr at offset 6):
        // gep %struct.Outer, ptr %p, i64 0, i32 2, i32 3 = 80 + 6 = 86
        let off_packed = dl.gep_const_offset(&outer_ty, &[0, 2, 3], &named).unwrap();
        assert_eq!(off_packed, 86);

        // Negative outer index: gep %struct.Normal, ptr %p, i64 -2, i32 1 = -48 + 4 = -44
        let neg_off = dl.gep_const_offset(&normal_ty, &[-2, 1], &named).unwrap();
        assert_eq!(neg_off, -44);

        // Opaque struct returns structured LayoutError::OpaqueType.
        assert_eq!(
            dl.size_of(&Type::NamedStruct("struct.Opaque"), &named),
            Err(LayoutError::OpaqueType("struct.Opaque".into()))
        );
    }

    // x86_fp80 on Linux x86-64: 10-byte store size, 16-byte ABI align, 16-byte alloc size.
    assert_eq!(linux_x64.store_size_of(&Type::X86Fp80, &named).unwrap(), 10);
    assert_eq!(linux_x64.abi_align_of(&Type::X86Fp80, &named).unwrap(), 16);
    assert_eq!(linux_x64.size_of(&Type::X86Fp80, &named).unwrap(), 16);
}

#[test]
fn maps_llvm_types_to_forge_ir_types() {
    assert_eq!(Type::Ptr(0).to_forge_type(64), Some(forge_ir::Type::I64));
    assert_eq!(Type::Ptr(0).to_forge_type(32), Some(forge_ir::Type::I32));
    assert_eq!(Type::Int(1).to_forge_type(64), Some(forge_ir::Type::I8));
    assert_eq!(Type::Int(24).to_forge_type(64), None);
    assert_eq!(Type::Half.to_forge_type(64), Some(forge_ir::Type::F16));
    assert_eq!(Type::Float.to_forge_type(64), Some(forge_ir::Type::F32));
    assert_eq!(Type::Double.to_forge_type(64), Some(forge_ir::Type::F64));
    assert_eq!(Type::X86Fp80.to_forge_type(64), None);
    assert_eq!(
        Type::Vector {
            count: 4,
            scalable: false,
            elem: Box::new(Type::Int(32)),
        }
        .to_forge_type(64),
        Some(forge_ir::Type::V128)
    );
    assert_eq!(
        Type::Vector {
            count: 2,
            scalable: false,
            elem: Box::new(Type::Int(32)),
        }
        .to_forge_type(64),
        Some(forge_ir::Type::V128)
    );
    assert_eq!(
        Type::Vector {
            count: 4,
            scalable: false,
            elem: Box::new(Type::Int(64)),
        }
        .to_forge_type(64),
        Some(forge_ir::Type::V256)
    );
}

fn fallback(census: &Census, key: &str) -> usize {
    census.fallback_constructs.get(key).copied().unwrap_or(0)
}

fn first_call<'f, 'a>(f: &'f Function<'a>) -> &'f InstKind<'a> {
    &f.blocks[0].insts[0].kind
}

#[test]
fn calling_convention_keywords_never_read_as_ccc() {
    let ir = r#"
define x86_regcallcc void @f() {
entry:
  call x86_intrcc void @g(ptr byval(i64) null)
  ret void
}
declare x86_intrcc void @g(ptr byval(i64))
"#;
    let m = parse(ir).expect("cconv IR should parse");
    let f = &m.functions[0];
    assert_eq!(f.cconv, CallConv::Other(92));
    assert!(f.ret_attrs.is_empty(), "cconv must not become a return attribute: {:?}", f.ret_attrs);
    match first_call(f) {
        InstKind::Call { cconv, ret_attrs, .. } => {
            assert_eq!(*cconv, CallConv::Other(83));
            assert!(ret_attrs.is_empty());
        }
        other => panic!("expected call, got {other:?}"),
    }
    assert_eq!(m.functions[1].cconv, CallConv::Other(83));
    let census = Census::analyze(&m);
    // `define`, `declare` and the call each count.
    assert_eq!(fallback(&census, "unsupported_cconv"), 3);

    // Every LLVM calling-convention keyword, on both `define` and `call`.
    let keywords = [
        ("ghccc", 10),
        ("webkit_jscc", 12),
        ("anyregcc", 13),
        ("cfguard_checkcc", 19),
        ("preserve_nonecc", 21),
        ("x86_stdcallcc", 64),
        ("x86_fastcallcc", 65),
        ("arm_apcscc", 66),
        ("arm_aapcscc", 67),
        ("arm_aapcs_vfpcc", 68),
        ("msp430_intrcc", 69),
        ("x86_thiscallcc", 70),
        ("ptx_kernel", 71),
        ("ptx_device", 72),
        ("spir_func", 75),
        ("spir_kernel", 76),
        ("intel_ocl_bicc", 77),
        ("x86_vectorcallcc", 80),
        ("hhvmcc", 81),
        ("hhvm_ccc", 82),
        ("x86_intrcc", 83),
        ("avr_intrcc", 84),
        ("avr_signalcc", 85),
        ("avr_builtincc", 86),
        ("amdgpu_vs", 87),
        ("amdgpu_gs", 88),
        ("amdgpu_ps", 89),
        ("amdgpu_cs", 90),
        ("amdgpu_kernel", 91),
        ("x86_regcallcc", 92),
        ("amdgpu_hs", 93),
        ("amdgpu_ls", 95),
        ("amdgpu_es", 96),
        ("aarch64_vector_pcs", 97),
        ("aarch64_sve_vector_pcs", 98),
        ("wasm_emscripten_invokecc", 99),
        ("amdgpu_gfx", 100),
        ("aarch64_sme_preservemost_from_x0", 102),
        ("aarch64_sme_preservemost_from_x2", 103),
        ("amdgpu_cs_chain", 104),
        ("amdgpu_cs_chain_preserve", 105),
        ("m68k_rtdcc", 106),
        ("graalcc", 107),
        ("riscv_vector_cc", 110),
        ("aarch64_sme_preservemost_from_x1", 111),
        ("riscv_vls_cc", 114),
        ("riscv_vls_cc(32)", 112),
        ("riscv_vls_cc(65536)", 123),
        ("amdgpu_gfx_whole_wave", 124),
        ("cheriot_compartmentcallcc", 125),
        ("cheriot_compartmentcalleecc", 126),
        ("cheriot_librarycallcc", 127),
        ("pisa_kernel", 128),
        ("cc 42", 42),
        ("some_future_abicc", u32::MAX),
    ];
    // Swift's asynchronous functions have a convention of their own.
    let m = parse("define internal swifttailcc void @f() {\n  musttail call swifttailcc void @f()\n  ret void\n}\n").unwrap();
    assert_eq!(m.functions[0].cconv, CallConv::SwiftTail);
    assert!(matches!(first_call(&m.functions[0]), InstKind::Call { cconv: CallConv::SwiftTail, .. }));
    for (kw, id) in keywords {
        let src = format!(
            "define internal {kw} noundef i32 @f() {{\nentry:\n  %r = tail call {kw} noundef i32 @f()\n  ret i32 %r\n}}\n"
        );
        let m = parse(&src).unwrap_or_else(|e| panic!("{kw}: {e}"));
        let f = &m.functions[0];
        assert_eq!(f.cconv, CallConv::Other(id), "{kw} on define");
        assert_eq!(f.ret_attrs, vec![Attr::NoUndef], "{kw} on define");
        match first_call(f) {
            InstKind::Call { cconv, ret_attrs, .. } => {
                assert_eq!(*cconv, CallConv::Other(id), "{kw} on call");
                assert_eq!(*ret_attrs, vec![Attr::NoUndef], "{kw} on call");
            }
            other => panic!("{kw}: expected call, got {other:?}"),
        }
        assert_eq!(fallback(&Census::analyze(&m), "unsupported_cconv"), 2, "{kw}");
    }

    // Only a definition other objects can call has to preserve registers.
    for (text, fallbacks) in [("declare", 0), ("define internal", 0), ("define weak_odr hidden", 1)] {
        let body = if text == "declare" { "" } else { " {\n  ret ptr null\n}" };
        let src = format!("{text} cxx_fast_tlscc noundef ptr @_ZTW1x(){body}\ndefine ptr @f() {{\n  %r = call cxx_fast_tlscc noundef ptr @_ZTW1x()\n  ret ptr %r\n}}\n");
        let m = parse(&src).unwrap();
        assert_eq!(m.functions[0].cconv, CallConv::CxxFastTls);
        assert_eq!(fallback(&Census::analyze(&m), "unsupported_cconv"), fallbacks, "{text}");
    }

    // Natively supported conventions are not fallbacks.
    let m = parse("define fastcc void @f() {\n  call x86_64_sysvcc void @f()\n  ret void\n}\n").unwrap();
    assert_eq!(fallback(&Census::analyze(&m), "unsupported_cconv"), 0);
    assert!(parse("define riscv_vls_cc(48) void @f() { ret void }").is_err());
}

#[test]
fn module_flags_are_captured_and_cet_bti_pac_flagged() {
    let ir = r#"
!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7}
!llvm.ident = !{!9}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{i32 8, !"PIC Level", i32 2}
!2 = !{i32 4, !"cf-protection-branch", i32 1}
!3 = !{i32 4, !"cf-protection-return", i32 1}
!4 = !{i32 8, !"branch-target-enforcement", i32 1}
!5 = !{i32 8, !"sign-return-address", i32 0}
!6 = !{i32 1, !"target-abi", !"lp64d"}
!7 = distinct !{i32 2, !"SDK Version", [2 x i32] [i32 15, i32 0]}
!8 = !{i32 0, i32 2}
!9 = !{!"clang version 21.0.0"}
"#;
    let m = parse(ir).expect("module flags should parse");
    let keys: Vec<&str> = m.module_flags.iter().map(|f| f.key).collect();
    assert_eq!(
        keys,
        [
            "wchar_size",
            "PIC Level",
            "cf-protection-branch",
            "cf-protection-return",
            "branch-target-enforcement",
            "sign-return-address",
            "target-abi",
            "SDK Version",
        ]
    );
    let wchar = m.module_flag("wchar_size").unwrap();
    assert_eq!((wchar.behavior, wchar.int_value()), (1, Some(4)));
    assert_eq!(m.module_flag("PIC Level").unwrap().behavior, 8);
    assert_eq!(m.module_flag("target-abi").unwrap().value, ModuleFlagValue::String("lp64d"));
    assert_eq!(m.module_flag("SDK Version").unwrap().value, ModuleFlagValue::Other);

    let census = Census::analyze(&m);
    assert_eq!(fallback(&census, "cf_protection_branch"), 1);
    assert_eq!(fallback(&census, "cf_protection_return"), 1);
    assert_eq!(fallback(&census, "branch_target_enforcement"), 1);
    // Present but zero: not a fallback.
    assert_eq!(fallback(&census, "sign_return_address"), 0);

    // The list may also follow its tuples.
    let after = "!0 = !{i32 8, !\"sign-return-address\", i32 1}\n!llvm.module.flags = !{!0}\n";
    let m = parse(after).unwrap();
    assert_eq!(m.module_flags.len(), 1);
    assert_eq!(fallback(&Census::analyze(&m), "sign_return_address"), 1);

    // A list entry that is not a flag tuple is reported, never dropped.
    let bad = "!llvm.module.flags = !{!0}\n!0 = !{!\"not a flag\"}\n";
    assert!(matches!(parse(bad), Err(ParseError::Syntax { .. })));
    let missing = "!llvm.module.flags = !{!3}\n";
    assert!(matches!(parse(missing), Err(ParseError::Syntax { .. })));
}

#[test]
fn prefix_and_prologue_data_are_kept_and_flagged() {
    let ir = r#"
define void @p() prefix i32 123 prologue [2 x i8] c"\EB\06" {
  ret void
}
define void @plain() {
  ret void
}
"#;
    let m = parse(ir).expect("prefix/prologue should parse");
    let f = &m.functions[0];
    assert_eq!(f.prefix, Some((Type::Int(32), Constant::Int("123"))));
    let (pty, pval) = f.prologue.as_ref().expect("prologue data");
    assert_eq!(*pty, Type::Array(2, Box::new(Type::Int(8))));
    assert_eq!(*pval, Constant::CString("\\EB\\06"));
    assert!(m.functions[1].prefix.is_none() && m.functions[1].prologue.is_none());

    let census = Census::analyze(&m);
    assert_eq!(fallback(&census, "prefix_data"), 1);
    assert_eq!(fallback(&census, "prologue_data"), 1);
}

#[test]
fn function_metadata_attachments_are_kept_and_kcfi_sanitize_flagged() {
    let ir = r#"
declare !kcfi_type !1 void @ext()

define void @k() !kcfi_type !1 !func_sanitize !2 !dbg !3 {
  ret void
}

define void @plain() !prof !4 {
  ret void
}

!1 = !{i32 12345678}
!2 = !{i32 -1056584962, i32 104}
!4 = !{!"function_entry_count", i64 10}
"#;
    let m = parse(ir).expect("attachments should parse");
    assert_eq!(m.functions[0].metadata_attachments, ["kcfi_type"]);
    let k = &m.functions[1];
    assert_eq!(k.metadata_attachments, ["kcfi_type", "func_sanitize"]);
    assert_eq!(k.dbg, Some(3));
    assert_eq!(m.functions[2].metadata_attachments, ["prof"]);

    let census = Census::analyze(&m);
    assert_eq!(fallback(&census, "kcfi_type"), 2);
    assert_eq!(fallback(&census, "func_sanitize"), 1);
}

#[test]
fn operand_bundles_keep_tags_and_only_benign_assume_hints_are_dropped() {
    let ir = r#"
declare void @llvm.assume(i1)
declare void @callee(ptr)
declare ptr @objc()
declare i32 @__gxx_personality_v0(...)

define void @b(ptr %p, ptr %q) personality ptr @__gxx_personality_v0 {
entry:
  call void @llvm.assume(i1 true) [ "align"(ptr %p, i64 16), "nonnull"(ptr %q), "dereferenceable"(ptr %p, i64 8) ]
  call void @llvm.assume(i1 true) [ "separate_storage"(ptr %p, ptr %q), "noundef"(ptr %p), "ignore"(ptr undef) ]
  call void @llvm.assume(i1 true) [ "cold"() ]
  call void @callee(ptr %p) [ "kcfi"(i32 1234) ]
  call void @callee(ptr %p) #0 [ "deopt"(i32 1, i64 2), "ptrauth"(i32 0, i64 99) ]
  %r = call ptr @objc() [ "clang.arc.attachedcall"(ptr @llvm.objc.retainAutoreleasedReturnValue) ]
  call void @callee(ptr %p) [ "align"(ptr %p, i64 8) ]
  invoke void @callee(ptr %p) [ "funclet"(token none) ]
          to label %ok unwind label %lp

ok:
  ret void

lp:
  %l = landingpad { ptr, i32 } cleanup
  resume { ptr, i32 } %l
}

attributes #0 = { nounwind }
"#;
    let m = parse(ir).expect("operand bundles should parse");
    let f = m.functions.iter().find(|f| f.name == GlobalRef::Named("b")).unwrap();
    let tags: Vec<Vec<&str>> = f.blocks[0]
        .insts
        .iter()
        .filter_map(|i| match &i.kind {
            InstKind::Call { operand_bundles, .. } | InstKind::Invoke { operand_bundles, .. } => {
                Some(operand_bundles.clone())
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        tags,
        vec![
            vec!["align", "nonnull", "dereferenceable"],
            vec!["separate_storage", "noundef", "ignore"],
            vec!["cold"],
            vec!["kcfi"],
            vec!["deopt", "ptrauth"],
            vec!["clang.arc.attachedcall"],
            vec!["align"],
            vec!["funclet"],
        ]
    );

    // The one whose operand is a function to call.
    let attached: Vec<_> = f.blocks[0]
        .insts
        .iter()
        .filter_map(|i| match &i.kind {
            InstKind::Call { attached_call, .. } => *attached_call,
            _ => None,
        })
        .collect();
    assert_eq!(attached, [GlobalRef::Named("llvm.objc.retainAutoreleasedReturnValue")]);

    let census = Census::analyze(&m);
    // Benign `llvm.assume` hints are not fallbacks; a non-hint tag on assume, or a hint tag
    // on any other call, is.
    assert_eq!(fallback(&census, "operand_bundle_other"), 2);
    assert_eq!(fallback(&census, "operand_bundle_kcfi"), 1);
    assert_eq!(fallback(&census, "operand_bundle_deopt"), 1);
    assert_eq!(fallback(&census, "operand_bundle_ptrauth"), 1);
    assert_eq!(fallback(&census, "operand_bundle_funclet"), 1);
    let bundle_total: usize = census
        .fallback_constructs
        .iter()
        .filter(|(k, _)| k.starts_with("operand_bundle"))
        .map(|(_, v)| v)
        .sum();
    assert_eq!(bundle_total, 6);

    // A bundle without a tag string is a syntax error, not a silent skip.
    let bad = "define void @f() {\n  call void @f() [ 42 ]\n  ret void\n}\n";
    assert!(matches!(parse(bad), Err(ParseError::Syntax { .. })));
}

#[test]
fn fp_casts_accept_fast_math_flags() {
    let ir = r#"
define double @c(float %x, double %y, i32 %i) {
  %e = fpext fast float %x to double
  %t = fptrunc nnan ninf double %y to float
  %u = uitofp nneg i32 %i to float
  %z = zext nneg i32 %i to i64
  %s = sitofp nsz i32 %i to float
  %w = uitofp fast nneg i32 %i to half
  ret double %e
}
"#;
    let m = parse(ir).expect("fp casts with fast-math flags should parse");
    let insts = &m.functions[0].blocks[0].insts;
    let cast_fmf = |i: usize| match &insts[i].kind {
        InstKind::Cast { fast_math, .. } => *fast_math,
        other => panic!("expected cast, got {other:?}"),
    };
    assert!(cast_fmf(0).fast);
    let t = cast_fmf(1);
    assert!(t.nnan && t.ninf && !t.fast);
    assert_eq!(cast_fmf(2), FastMathFlags::default());
    assert_eq!(cast_fmf(3), FastMathFlags::default());
    assert!(cast_fmf(4).nsz);
    assert!(cast_fmf(5).fast);
    // Integer results take no fast-math flags.
    assert!(parse("define i32 @f(float %x) {\n  %r = fptosi fast float %x to i32\n  ret i32 %r\n}\n").is_err());
}

#[test]
fn alignstack_atomicrmw_fminmax_and_numbered_types() {
    let ir = r#"
%0 = type { i32, double }
%struct.S = type { %0, i8 }
%struct.Only = type { x86_fp80, i24 }

define void @a(ptr %p, float %v) #0 {
  %1 = atomicrmw fmaximum ptr %p, float %v seq_cst, align 4
  %2 = atomicrmw fminimum ptr %p, float %v monotonic, align 4
  %3 = atomicrmw fmaximumnum ptr %p, float %v acquire, align 4
  %4 = atomicrmw fminimumnum ptr %p, float %v release, align 4
  %5 = alloca %struct.S, align 8
  ret void
}

attributes #0 = { alignstack=16 nounwind "frame-pointer"="all" }
"#;
    let m = parse(ir).expect("nits IR should parse");
    assert_eq!(
        m.attr_groups[&0],
        vec![
            Attr::AlignStack(Some(16)),
            Attr::NoUnwind,
            Attr::KeyValue("frame-pointer", "all"),
        ]
    );
    let insts = &m.functions[0].blocks[0].insts;
    assert!(matches!(insts[0].kind, InstKind::AtomicRmw { op: AtomicRmwOp::FMaximum, .. }));
    assert!(matches!(insts[1].kind, InstKind::AtomicRmw { op: AtomicRmwOp::FMinimum, .. }));
    assert!(matches!(insts[2].kind, InstKind::AtomicRmw { op: AtomicRmwOp::FMaximumNum, .. }));
    assert!(matches!(insts[3].kind, InstKind::AtomicRmw { op: AtomicRmwOp::FMinimumNum, .. }));

    // Numbered types are referenced zero-copy by the same key `named_types` uses.
    match &m.named_types["struct.S"] {
        StructDef::Body { fields, .. } => assert_eq!(fields[0], Type::NamedStruct("0")),
        StructDef::Opaque => panic!("struct.S is not opaque"),
    }
    assert!(m.named_types.contains_key("0"));
    let dl = DataLayout::parse("e-m:e-i64:64-f80:128-n8:16:32:64-S128").unwrap();
    assert_eq!(dl.size_of(&Type::NamedStruct("struct.S"), &m.named_types).unwrap(), 24);

    // Named struct bodies are scanned even when no instruction mentions them.
    let census = Census::analyze(&m);
    assert_eq!(fallback(&census, "x86_fp80"), 1);
    assert_eq!(fallback(&census, "odd_width_int"), 1);

    let m = parse("define void @f() alignstack(32) { ret void }").unwrap();
    assert_eq!(m.functions[0].fn_attrs, vec![Attr::AlignStack(Some(32))]);
}

#[test]
fn skipped_metadata_preserves_strings_errors_and_following_nodes() {
    let source = r#"
!0 = !DIEnumerator(name: "Été )(;\22", value: -7)
!1 = distinct !DICompositeType(name: "a", elements: !{!0, !DIExpression(1, 2)})
!2 = !DIDerivedType(name: "b", ; ) ignored in a comment
                    baseType: !1)
!3 = !DILocation(line: 19, column: 3, scope: !0)
!llvm.module.flags = !{!4}
!4 = !{i32 1, !"target-abi", !"lp64d"}
"#;
    let m = parse(source).unwrap();
    assert_eq!(m.debug.locations[&3].line, 19);
    assert_eq!(m.module_flag("target-abi").unwrap().value, ModuleFlagValue::String("lp64d"));
    for tail in ["#", "%", "@", "$", "?", "\u{00ff}", "\"unterminated", "\"newline\n\"", "(2"] {
        let input = format!("!0 = !DIEnumerator(name: {tail})");
        assert!(matches!(parse(&input), Err(ParseError::Syntax { .. })), "{input}");
    }
    let nested = |n| format!("!0 = !DIExpression{}0{}", "(".repeat(n), ")".repeat(n));
    assert!(parse(&nested(128)).is_ok());
    assert!(matches!(parse(&nested(129)), Err(ParseError::Unsupported(u)) if u.kind == UnsupportedKind::NestingLimit));
}

#[test]
fn lexical_blocks_resolve_files_and_subprograms() {
    let ir = r#"
define void @f() !dbg !10 {
  ret void, !dbg !20
}

!1 = !DIFile(filename: "main.c", directory: "/src")
!2 = !DIFile(filename: "inline.h", directory: "/src")
!10 = distinct !DISubprogram(name: "f", scope: !1, file: !1, line: 3, unit: !0)
!11 = distinct !DILexicalBlock(scope: !10, file: !1, line: 4, column: 5)
!12 = !DILexicalBlockFile(scope: !11, file: !2, discriminator: 7)
!13 = distinct !DILexicalBlock(scope: !12, line: 9, column: 1)
!20 = !DILocation(line: 9, column: 2, scope: !13)
"#;
    let m = parse(ir).expect("lexical blocks should parse");
    let lb = &m.debug.lexical_blocks[&11];
    assert_eq!((lb.scope, lb.file, lb.line, lb.column), (Some(10), Some(1), 4, 5));
    let lbf = &m.debug.lexical_block_files[&12];
    assert_eq!((lbf.scope, lbf.file, lbf.discriminator), (Some(11), Some(2), 7));
    assert_eq!(m.debug.lexical_blocks[&13].file, None);

    // `!13` has no file of its own: its file comes from the enclosing `DILexicalBlockFile`.
    let loc_scope = m.debug.locations[&20].scope.unwrap();
    assert_eq!(m.debug.scope_file(loc_scope), Some(2));
    assert_eq!(m.debug.scope_subprogram(loc_scope), Some(10));
    assert_eq!(m.debug.scope_file(11), Some(1));
    assert_eq!(m.debug.scope_file(10), Some(1));
    assert_eq!(m.debug.scope_file(99), None);
}

#[test]
fn layout_cache_handles_deep_struct_dags_and_recursion() {
    // %S0 = { i8 }, %S(k+1) = { %Sk, %Sk }: 2^40 paths through the DAG, 41 distinct structs.
    let mut ir = String::from("%S0 = type { i8 }\n");
    for k in 0..40 {
        ir.push_str(&format!("%S{} = type {{ %S{k}, %S{k} }}\n", k + 1));
    }
    let m = parse(&ir).unwrap();
    let dl = DataLayout::default();
    assert_eq!(dl.endianness, Endianness::Little);
    assert_eq!(DataLayout::parse("").unwrap().endianness, Endianness::Little);

    let top = Type::NamedStruct("S40");
    assert_eq!(dl.size_of(&top, &m.named_types).unwrap(), 1 << 40);
    assert_eq!(dl.abi_align_of(&top, &m.named_types).unwrap(), 1);

    let mut layouts = TypeLayouts::new(&dl, &m.named_types);
    // gep %S40, ptr %p, i64 0, i32 1, i32 1, i32 0 = 2^39 + 2^38
    assert_eq!(layouts.gep_const_offset(&top, &[0, 1, 1, 0]).unwrap(), (1 << 39) + (1 << 38));
    assert_eq!(layouts.named_struct_layout("S3").unwrap().field_offsets, vec![0, 4]);
    assert_eq!(
        layouts.gep_const_offset(&top, &[0, 2]),
        Err(LayoutError::FieldOutOfBounds { index: 2, count: 2 })
    );
    assert_eq!(
        layouts.gep_const_offset(&top, &[0, -1]),
        Err(LayoutError::InvalidGepIndex("negative struct field index -1".into()))
    );

    // A struct that contains itself by value is an error, not a stack overflow.
    let m = parse("%R = type { i32, %R }\n%Q = type { [2 x %P] }\n%P = type { %Q }\n").unwrap();
    assert_eq!(dl.size_of(&Type::NamedStruct("R"), &m.named_types), Err(LayoutError::RecursiveType));
    assert_eq!(dl.size_of(&Type::NamedStruct("P"), &m.named_types), Err(LayoutError::RecursiveType));
    assert_eq!(
        dl.size_of(&Type::NamedStruct("Missing"), &m.named_types),
        Err(LayoutError::UnknownNamedType("Missing".into()))
    );
}
