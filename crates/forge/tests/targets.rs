//! Target selection, object formats, relocations, wasm32 custom sections &
//! SIMD128 lowering, Windows COFF/EH/.pdata/-Oz alignment, and body caches.

mod common;

use object::{Object as _, ObjectSection as _, ObjectSymbol as _, RelocationTarget};
use std::fmt::Write as _;
use std::path::PathBuf;

const IR: &str = r#"
decl @ext(i64) -> i64 import
data @tl local tls align 8 = "\07\00\00\00\00\00\00\00"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = tls_addr @tl
  v2 = load.i64 v1
  v3 = call @ext(v2)
  v4 = iadd v3, v0
  return v4
}
"#;

fn compile_for(ir: &str, triple: &str, opt_level: forge::OptLevel) -> Result<Vec<u8>, forge::Error> {
    let m = forge::ir::parse::parse_module(ir).unwrap();
    let opts = forge::CompileOptions { triple: triple.into(), opt_level, verify: true, threads: 1, ..Default::default() };
    forge::compile_module(m, &opts)
}

fn has_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

fn uleb(b: &[u8], p: &mut usize) -> usize {
    let (mut x, mut shift) = (0usize, 0);
    loop {
        let byte = b[*p];
        *p += 1;
        x |= ((byte & 0x7f) as usize) << shift;
        if byte & 0x80 == 0 { return x; }
        shift += 7;
    }
}

fn wasm_custom_sections(module: &[u8]) -> Vec<(String, Vec<u8>)> {
    let (mut out, mut p) = (Vec::new(), 8);
    while p < module.len() {
        let id = module[p];
        p += 1;
        let len = uleb(module, &mut p);
        let payload = &module[p..p + len];
        p += len;
        if id == 0 {
            let mut q = 0;
            let n = uleb(payload, &mut q);
            out.push((String::from_utf8(payload[q..q + n].to_vec()).unwrap(), payload[q + n..].to_vec()));
        }
    }
    out
}

fn wasm_code_table_index_relocs(module: &[u8]) -> usize {
    let (_, relocs) = wasm_custom_sections(module).into_iter().find(|(n, _)| n == "reloc.CODE").unwrap();
    let mut p = 0;
    let _sec = uleb(&relocs, &mut p);
    let count = uleb(&relocs, &mut p);
    let mut table = 0;
    for _ in 0..count {
        let kind = relocs[p];
        p += 1;
        let (_off, _sym) = (uleb(&relocs, &mut p), uleb(&relocs, &mut p));
        if matches!(kind, 3..=5 | 8 | 9 | 11 | 14..=17 | 21..=23 | 25) {
            while relocs[p] & 0x80 != 0 { p += 1; }
            p += 1;
        }
        table += usize::from(matches!(kind, 1 | 2 | 12 | 18 | 19 | 24));
    }
    assert_eq!(p, relocs.len());
    table
}

#[test]
fn target_object_formats_deferred_opt_and_refusals() {
    for t in ["aarch64-apple-darwin", "arm64-apple-macosx11.0.0"] {
        assert_eq!(&compile_for(IR, t, forge::OptLevel::O0).unwrap()[..4], [0xcf, 0xfa, 0xed, 0xfe], "{t}");
    }
    for (t, em) in [("aarch64-unknown-linux-gnu", 183u8), ("aarch64-unknown-linux-musl", 183), ("x86_64-unknown-linux-gnu", 62), ("x86_64-unknown-linux-musl", 62)] {
        let obj = compile_for(IR, t, forge::OptLevel::O0).unwrap();
        assert_eq!((&obj[..4], obj[4], obj[5], obj[16], obj[18]), (&b"\x7fELF"[..], 2, 1, 1, em), "{t}");
        if em == 62 {
            assert!(has_bytes(&obj, b"__tls_get_addr\0") && has_bytes(&obj, b".eh_frame\0") && !has_bytes(&obj, b"_ext\0"), "{t}");
        }
    }
    let ir32 = "ptr32\ndecl @ext(i32) -> i32 import\ndata @tl local tls align 4 = \"\\07\\00\\00\\00\"\nfunc @f(i32) -> i32 export {\nblock0(v0: i32):\n  v1 = tls_addr @tl\n  v2 = load.i32 v1\n  v3 = call @ext(v2)\n  v4 = iadd v3, v0\n  return v4\n}\n";
    for t in ["wasm32-unknown-unknown", "wasm32-wasip1", "wasm32-wasip2"] {
        let obj = compile_for(ir32, t, forge::OptLevel::O0).unwrap();
        assert_eq!(&obj[..8], b"\0asm\x01\x00\x00\x00", "{t}");
        assert!(has_bytes(&obj, b"linking") && has_bytes(&obj, b"reloc.CODE") && has_bytes(&obj, b"target_features"), "{t}");
    }
    for t in ["aarch64-unknown-none", "aarch64-unknown-freebsd", "aarch64-unknown-uefi", "riscv64gc-unknown-linux-gnu", "powerpc64-unknown-linux-gnu"] {
        let err = forge::lookup_isa(t).err().expect(t).to_string();
        assert!(err.contains("unsupported") || err.contains("not supported"), "{t}: {err}");
        assert!(compile_for(IR, t, forge::OptLevel::O0).is_err(), "{t}");
    }
    let module = forge::ir::parse::parse_module(IR).unwrap();
    let win_on = std::env::var("FORGE_EXPERIMENTAL_WINDOWS").as_deref() == Ok("1");
    let triples = [("x86_64-apple-darwin", true), ("aarch64-apple-darwin", false)]
        .into_iter()
        .chain([("x86_64-pc-windows-msvc", true), ("x86_64-pc-windows-gnu", true)].into_iter().filter(|_| win_on));
    for (triple, x86_64) in triples {
        let opts = forge::CompileOptions { triple: triple.into(), opt_level: forge::OptLevel::O2, verify: true, ..Default::default() };
        forge::compile_module_deferred(module.clone(), &opts, &mut |opt_m| {
            assert_eq!(opt_m.decls.x86_64, x86_64, "{triple}");
            assert_eq!(opt_m.decls.aarch64, triple.starts_with("aarch64-") || triple.starts_with("arm64-"), "{triple}");
            assert_eq!(opt_m.decls.msvc_eh, triple.ends_with("-windows-msvc"), "{triple}");
            assert!(opt_m.body(opt_m.decls.func_by_name("f").unwrap()).unwrap().pre_opt, "{triple}");
        }, "__forge_deferred_test").unwrap();
    }
    if std::env::var("FORGE_EXPERIMENTAL_WINDOWS").is_err() {
        for t in ["aarch64-pc-windows-msvc", "x86_64-pc-windows-gnu", "x86_64-pc-windows-msvc"] {
            let err = compile_for(IR, t, forge::OptLevel::O0).unwrap_err().to_string();
            assert!(err.contains("experimental") && err.contains("FORGE_EXPERIMENTAL_WINDOWS"), "{t}: {err}");
        }
    }
}

#[test]
fn wasm32_bindgen_component_sections_and_simd_ops() {
    // 1. Merged drop glues keep wasm-bindgen imports out of the table (#1183).
    let mut bg = String::from("ptr32\n");
    for k in 0..2 { writeln!(bg, "decl @clear{k}(i32) import nounwind wasmimport \"__wbindgen_placeholder__\" \"__wbg_clear_{k}\"").unwrap(); }
    for k in 0..2 {
        writeln!(bg, "func @drop{k}(i32) local dropglue noinline {{\nblock0(p: i32):\n  v0 = load.i32 p").unwrap();
        for j in 1..10 { writeln!(bg, "  t{j} = imul v{}, v{}\n  v{j} = iadd t{j}, v0", j - 1, j - 1).unwrap(); }
        writeln!(bg, "  call @clear{k}(v9)\n  return\n}}").unwrap();
    }
    bg += "func @driver(i32) export {\nblock0(p: i32):\n  call @drop0(p)\n  call @drop1(p)\n  return\n}\n";
    for t in ["wasm32-unknown-unknown", "wasm32-wasip1", "wasm32-wasip2"] {
        for inline_policy in [forge::InlinePolicy::Default, forge::InlinePolicy::Size, forge::InlinePolicy::MinSize] {
            let m = forge::ir::parse::parse_module(&bg).unwrap();
            let opts = forge::CompileOptions { triple: t.into(), opt_level: forge::OptLevel::O2, inline_policy, verify: true, threads: 1, ..Default::default() };
            let obj = forge::compile_module(m, &opts).unwrap();
            assert!(has_bytes(&obj, b"__wbg_clear_0") && has_bytes(&obj, b"__wbg_clear_1") && !has_bytes(&obj, b"forge.shared."), "{t} {inline_policy:?}");
            assert_eq!(wasm_code_table_index_relocs(&obj), 0, "{t} {inline_policy:?}");
        }
    }

    // 2. component-type:* custom sections preserved verbatim ahead of linking.
    const WORLD: &str = "component-type:wit-bindgen:0.41.0:example:host@0.1.0:greeter:encoded world";
    const OTHER: &str = "component-type:wit-bindgen:0.41.0:example:host@0.1.0:logger:encoded world";
    let (world, first, second): (&[u8], &[u8], &[u8]) = (b"\0asm\x0d\0\x01\0\0\x19\x16wit-component-encoding\x04\0\x07\xff\x80\x7f", b"\0asm\x0d\0\x01\0\x07", b"\x01\0\0\xfe\"");
    let esc = |b: &[u8]| b.iter().map(|x| format!("\\{x:02x}")).collect::<String>();
    let comp_ir = format!(
        "ptr32\ndata @__WIT export rodata align 1 = \"{}\" section \"{WORLD}\"\ndata @la local rodata align 4 = \"{}\" section \"{OTHER}\"\n\
         data @lb local rodata align 4 = \"{}\" used section \"{OTHER}\"\nfunc @run() -> i32 export {{\nblock0:\n  v0 = iconst.i32 0\n  return v0\n}}\n",
        esc(world), esc(first), esc(second)
    );
    for opt in [forge::OptLevel::O0, forge::OptLevel::O3] {
        let obj = compile_for(&comp_ir, "wasm32-wasip2", opt).unwrap();
        assert_eq!(&obj[..8], b"\0asm\x01\x00\x00\x00");
        let customs = wasm_custom_sections(&obj);
        let names: Vec<&str> = customs.iter().map(|(n, _)| n.as_str()).collect();
        let payload = |n: &str| { let mut it = customs.iter().filter(|(k, _)| k == n); let p = it.next().unwrap().1.as_slice(); assert!(it.next().is_none()); p };
        assert_eq!(payload(WORLD), world);
        assert_eq!(payload(OTHER), [first, second].concat());
        let at = |n: &str| names.iter().position(|k| *k == n).unwrap();
        assert!(at(WORLD) < at("linking") && at(OTHER) < at("linking"));
        assert!(names.iter().all(|n| !n.starts_with("reloc.") || matches!(*n, "reloc.CODE" | "reloc.DATA")));
        assert_eq!(obj, compile_for(&comp_ir, "wasm32-wasip1", opt).unwrap());
    }

    // 3. Every SIMD op allowed by `wasm_simd_ok` lowers cleanly.
    use forge::ir::{BinaryOp, FloatCC, InstData, IntCC, UnaryOp, Value, VecShape};
    let z = Value::INVALID;
    let mut cases = Vec::new();
    for &shape in VecShape::ALL {
        for &op in BinaryOp::ALL {
            cases.push((InstData::VBinary { op, shape, args: [z, z] }, format!("v{}.{shape} a, b", op.name()), "v128"));
            cases.push((InstData::VReduce { op, shape, arg: z }, format!("vreduce_{}.{shape} a", op.name()), shape.lane_ty().name()));
        }
        for &op in UnaryOp::ALL { cases.push((InstData::VUnary { op, shape, arg: z }, format!("v{}.{shape} a", op.name()), "v128")); }
        for &cc in IntCC::ALL { cases.push((InstData::VIcmp { cc, shape, args: [z, z] }, format!("vicmp.{shape} {} a, b", cc.name()), "v128")); }
        for &cc in FloatCC::ALL { cases.push((InstData::VFcmp { cc, shape, args: [z, z] }, format!("vfcmp.{shape} {} a, b", cc.name()), "v128")); }
    }
    let mut allowed = 0;
    for (d, inst, ret) in cases {
        if !forge_opt::vectorize::wasm_simd_ok(&d) { continue; }
        let ir = format!("ptr32\nfunc @f(v128, v128) -> {ret} export {{\nblock0(a: v128, b: v128):\n  r = {inst}\n  return r\n}}\n");
        let m = forge::ir::parse::parse_module(&ir).unwrap();
        if forge::ir::verify::verify_module(&m).is_err() { continue; }
        allowed += 1;
        let opts = forge::CompileOptions { triple: "wasm32-wasip1".into(), verify: true, threads: 1, ..Default::default() };
        forge::compile_module(m, &opts).unwrap_or_else(|e| panic!("{inst}: {e}"));
    }
    assert!(allowed > 50, "{allowed}");
    for d in [
        InstData::VBinary { op: BinaryOp::Ushr, shape: VecShape::I32x4, args: [z, z] },
        InstData::VBinary { op: BinaryOp::Imul, shape: VecShape::I8x16, args: [z, z] },
        InstData::VBinary { op: BinaryOp::Smax, shape: VecShape::I64x2, args: [z, z] },
        InstData::VBinary { op: BinaryOp::Fcopysign, shape: VecShape::F64x2, args: [z, z] },
        InstData::VReduce { op: BinaryOp::Smax, shape: VecShape::I32x4, arg: z },
        InstData::VIcmp { cc: IntCC::Ult, shape: VecShape::I64x2, args: [z, z] },
        InstData::VFcmp { cc: FloatCC::Uno, shape: VecShape::F64x2, args: [z, z] },
        InstData::VUnary { op: UnaryOp::Round, shape: VecShape::F32x4, arg: z },
        InstData::VUnary { op: UnaryOp::SToF, shape: VecShape::F64x2, arg: z },
        InstData::VUnary { op: UnaryOp::FToSSat, shape: VecShape::I64x2, arg: z },
    ] {
        assert!(!forge_opt::vectorize::wasm_simd_ok(&d), "{d:?}");
    }
}

fn pdata_sections(bytes: &[u8]) -> Vec<Vec<(object::SectionIndex, u64, u64)>> {
    let obj = object::File::parse(bytes).unwrap();
    let size = if obj.architecture() == object::Architecture::X86_64 { 12 } else { 8 };
    obj.sections().filter(|s| s.name() == Ok(".pdata")).map(|pdata| {
        let data = pdata.data().unwrap();
        let target = |at: u64| {
            let (_, r) = pdata.relocations().find(|&(o, _)| o == at).unwrap();
            let RelocationTarget::Symbol(s) = r.target() else { panic!("{at:#x}") };
            let s = obj.symbol_by_index(s).unwrap();
            (s.section_index().unwrap(), s.address() + u64::from(u32::from_le_bytes(data[at as usize..][..4].try_into().unwrap())))
        };
        (0..data.len() as u64).step_by(size).map(|at| {
            let (sec, begin) = target(at);
            let end = if size == 12 { target(at + 4) } else { (sec, begin + 4) };
            assert_eq!(end.0, sec);
            (sec, begin, end.1)
        }).collect()
    }).collect()
}

#[test]
fn windows_coff_eh_pdata_and_opt_size() {
    common::with_experimental_windows("windows_coff_eh_pdata_and_opt_size", || {
        // 1. x86_64-pc-windows-msvc writes COFF with .pdata/.xdata/.tls$/_tls_index/__chkstk.
        let coff_ir = "decl @touch(ptr) import\ndata @tl local tls align 8 = \"\\07\\00\\00\\00\\00\\00\\00\\00\"\nfunc @big(i64) -> i64 export {\n  ss0 = slot 8192 align 16\nblock0(x: i64):\n  p = stack_addr ss0\n  call @touch(p)\n  tp = tls_addr @tl\n  tv = load.i64 tp\n  r = iadd tv, x\n  return r\n}\n";
        let obj = compile_for(coff_ir, "x86_64-pc-windows-msvc", forge::OptLevel::O0).unwrap();
        assert_eq!(&obj[..2], &0x8664u16.to_le_bytes());
        assert!(has_bytes(&obj, b".pdata") && has_bytes(&obj, b".xdata") && has_bytes(&obj, b".tls$") && has_bytes(&obj, b"_tls_index") && has_bytes(&obj, b"__chkstk") && !has_bytes(&obj, b"___chkstk_ms"));

        // 2. MSVC C++ EH: normal vs cleanup and handler vs cleanup keep their own panic blocks.
        let eh_panics = [
            "unwind\ndecl @fail(ptr) import cold noreturn\ndecl @_Unwind_Resume(ptr) import cold\ndecl @note(i64) import nounwind\ndecl @opaque(i64) -> i64 import\ndata @msg local rodata align 1 = \"where\"\nfunc @f(i64, i64) -> i64 export {\nblock0(v0: i64, v1: i64):\n  v2 = call @opaque(v0)\n  invoke block1(v2), unwind block5\nblock1(v3: i64):\n  brif v1, block2, block3\nblock2: cold\n  m0 = symbol_addr @msg\n  call @fail(m0)\n  invoke block4, unwind block6\nblock3:\n  return v3\nblock4: cold\n  trap 1\nblock5: cold\n  v4 = landingpad\n  jump block7(v4)\nblock6: cold\n  v5 = landingpad\n  jump block9(v5)\nblock7(v6: i64): cold\n  call @note(v0)\n  brif v1, block8, block9(v6)\nblock8: cold\n  m1 = symbol_addr @msg\n  call @fail(m1)\n  invoke block10, unwind block11\nblock9(v7: i64): cold\n  call @note(v1)\n  call @_Unwind_Resume(v7)\n  trap 1\nblock10: cold\n  trap 1\nblock11: cold\n  v8 = landingpad\n  jump block9(v8)\n}\n",
            "unwind\ndecl @fail(ptr) import cold noreturn\ndecl @_Unwind_Resume(ptr) import cold\ndecl @note(i64) import nounwind\ndecl @opaque(i64) -> i64 import\ndata @msg local rodata align 1 = \"where\"\nfunc @f(i64, i64) -> i64 export {\nblock0(v0: i64, v1: i64):\n  v2 = call @opaque(v0)\n  invoke block1(v2), catch block2\nblock1(v3: i64):\n  return v3\nblock2: cold\n  v4 = landingpad\n  call @note(v1)\n  brif v1, block3, block4\nblock3: cold\n  m0 = symbol_addr @msg\n  call @fail(m0)\n  invoke block5, unwind block6\nblock4: cold\n  v5 = call @opaque(v1)\n  invoke block12(v5), unwind block7\nblock5: cold\n  trap 1\nblock6: cold\n  v6 = landingpad\n  jump block10(v6)\nblock7: cold\n  v7 = landingpad\n  call @note(v0)\n  brif v0, block8, block10(v7)\nblock8: cold\n  m1 = symbol_addr @msg\n  call @fail(m1)\n  invoke block9, unwind block11\nblock9: cold\n  trap 1\nblock10(v8: i64): cold\n  call @note(v1)\n  call @_Unwind_Resume(v8)\n  trap 1\nblock11: cold\n  v9 = landingpad\n  jump block10(v9)\nblock12(v10: i64): cold\n  return v10\n}\n",
        ];
        for ir in eh_panics {
            for opt in [forge::OptLevel::O1, forge::OptLevel::O2, forge::OptLevel::O3] {
                assert_eq!(&compile_for(ir, "x86_64-pc-windows-msvc", opt).unwrap()[..2], &0x8664u16.to_le_bytes());
            }
        }

        // 3. Issue #1350: .pdata sorted per code section (.text vs .text$z).
        let calls = |n: &str, a: &str| format!("func @{n}(i64) -> i64 export {a} {{\nblock0(v0: i64):\n  v1 = call @opaque(v0)\n  v2 = iadd v1, v0\n  return v2\n}}\n");
        let funclets = "func @eh(i64, i64) -> i64 export {\nblock0(v0: i64, v1: i64):\n  v2 = call @opaque(v0)\n  invoke block1(v2), unwind block2\nblock1(v3: i64):\n  return v3\nblock2: cold\n  v4 = landingpad\n  call @note(v1)\n  call @_Unwind_Resume(v4)\n  trap 1\n}\n";
        for (triple, eh) in [("x86_64-pc-windows-msvc", funclets), ("aarch64-pc-windows-msvc", "")] {
            let ir = [
                "unwind\ndecl @fail(ptr) import cold noreturn\ndecl @_Unwind_Resume(ptr) import cold\ndecl @note(i64) import nounwind\ndecl @opaque(i64) -> i64 import\ndata @msg local rodata align 1 = \"where\"\n",
                &calls("hot_a", ""), &calls("cold_b", "cold"),
                "func @dies() export noreturn {\nblock0:\n  m0 = symbol_addr @msg\n  call @fail(m0)\n  trap 1\n}\n",
                &calls("hot_c", ""), eh, &calls("cold_d", "cold"), &calls("hot_e", ""),
            ].concat();
            for function_sections in [false, true] {
                for opt_level in [forge::OptLevel::O0, forge::OptLevel::O2] {
                    let m = forge::ir::parse::parse_module(&ir).unwrap();
                    let opts = forge::CompileOptions { triple: triple.into(), opt_level, verify: true, threads: 1, function_sections, ..Default::default() };
                    let secs = pdata_sections(&forge::compile_module(m, &opts).unwrap());
                    for e in &secs {
                        assert!(e.iter().all(|x| x.0 == e[0].0 && x.1 < x.2) && e.windows(2).all(|w| w[0].2 <= w[1].1), "{triple} {opt_level:?}: {e:?}");
                    }
                    if !function_sections { assert_eq!(secs.len(), 2); }
                    assert!(secs.iter().map(Vec::len).sum::<usize>() >= 5);
                }
            }
        }

        // 4. -Oz x86-64 emits align 1 (explicit align 16 kept); AArch64 stays align 4.
        let oz = "func @f_a(i64) -> i64 export {\n  opt_size z\nblock0(x: i64):\n  v = iconst.i64 1\n  r = iadd x, v\n  return r\n}\nfunc @f_b(i64) -> i64 export {\n  opt_size z\nblock0(x: i64):\n  v = iconst.i64 2\n  r = iadd x, v\n  return r\n}\n";
        let oz16 = format!("{oz}func @f_aligned(i64) -> i64 export align 16 {{\n  opt_size z\nblock0(x: i64):\n  return x\n}}\n");
        let elf = compile_for(&oz16, "x86_64-unknown-linux-gnu", forge::OptLevel::O2).unwrap();
        let elf_obj = object::File::parse(&*elf).unwrap();
        assert_eq!((elf_obj.section_by_name(".text.f_a").unwrap().align(), elf_obj.section_by_name(".text.f_b").unwrap().align(), elf_obj.section_by_name(".text.f_aligned").unwrap().align()), (1, 1, 16));
        let macho = compile_for(oz, "x86_64-apple-darwin", forge::OptLevel::O2).unwrap();
        assert_eq!(object::File::parse(&*macho).unwrap().section_by_name("__text").unwrap().align(), 1);
        let coff = compile_for(&oz16, "x86_64-pc-windows-msvc", forge::OptLevel::O2).unwrap();
        let coff_obj = object::File::parse(&*coff).unwrap();
        let coff_al = |n: &str| coff_obj.section_by_index(coff_obj.symbol_by_name(n).unwrap().section_index().unwrap()).unwrap().align();
        assert_eq!((coff_al("f_a"), coff_al("f_b"), coff_al("f_aligned")), (1, 1, 16));
        for (t, sec) in [("aarch64-unknown-linux-gnu", ".text.f_a"), ("aarch64-apple-darwin", "__text")] {
            let b = compile_for(oz, t, forge::OptLevel::O2).unwrap();
            assert_eq!(object::File::parse(&*b).unwrap().section_by_name(sec).unwrap().align(), 4, "{t}");
        }
    });
}

#[test]
fn aarch64_relaxed_atomic_stores_keep_their_access_width() {
    let mut src = String::from("func @clear(i64) export {\nblock0(p: i64):\n  zero = iconst.i64 0\n");
    for i in 0..8 { writeln!(src, "  k{i} = iconst.i64 {}\n  p{i} = iadd p, k{i}\n  atomic_store relaxed zero, p{i}", i * 8).unwrap(); }
    src.push_str("  return\n}\n");
    let m = forge::ir::parse::parse_module(&src).unwrap();
    for t in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu"] {
        let (funcs, _) = forge::compile_functions(&*forge::lookup_isa(t).unwrap(), &m, 1).unwrap();
        let stores = funcs[0].1.code.as_chunks::<4>().0.iter().filter(|w| u32::from_le_bytes(**w) & 0xffc0_001f == 0xf900_001f).count();
        assert_eq!(stores, 8, "{t}");
    }
}

#[test]
fn machine_code_cache_respects_aarch64_lse() {
    let Some(path) = std::env::var_os("TEST_LSE_BODY_CACHE") else {
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("lse-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for lse in ["1", "0"] {
            let st = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "machine_code_cache_respects_aarch64_lse"])
                .env("TEST_LSE_BODY_CACHE", dir.join("cache"))
                .env("FORGE_AARCH64_LSE", lse).status().unwrap();
            assert!(st.success(), "LSE={lse}");
        }
        std::fs::remove_dir_all(dir).unwrap();
        return;
    };
    let mut ir = String::from("func @add(i64, i64) -> i64 export {\nblock0(p: i64, x: i64):\n");
    for i in 0..32 { writeln!(ir, "  v{i} = atomic_rmw.i64 add relaxed p, x").unwrap(); }
    ir.push_str("  return v31\n}\n");
    for i in 1..512 { writeln!(ir, "func @f{i}() export {{\nblock0:\n  return\n}}").unwrap(); }
    let mut m = forge::ir::parse::parse_module(&ir).unwrap();
    m.decls.whole_program = true;
    let isa = forge::lookup_isa("aarch64-unknown-linux-gnu").unwrap();
    let build = || forge::compile_functions(&*isa, &m, 1).unwrap().0.remove(0).1.code;
    assert_eq!(build(), forge::ir::body_cache::with_body_cache(Some(path.into()), build));
}

#[test]
fn body_caches_preserve_wasm32_ptr32_and_survive_shifted_ids() {
    use forge::ir::body_cache::{BodyCacheOptions, with_body_cache, with_body_cache_opts};
    let pid = std::process::id();

    // 1. wasm32 ptr_32 preserved across .early, .bodies, .codegen layers.
    let dir1 = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("wasm32-body-cache-{pid}"));
    let _ = std::fs::remove_dir_all(&dir1);
    std::fs::create_dir_all(&dir1).unwrap();
    let cache1 = dir1.join("wb_main.bodies");
    let build_w = |bias: i64| {
        let mut ir = String::from("ptr32\n");
        for (name, pre) in [("work_early", false), ("work_preopt", true)] {
            writeln!(ir, "func @{name}(i32, i32) -> i32 export {{\n{}block0(p: i32, x: i32):\n  v0 = load.i32 p\n  a0 = iadd v0, x", if pre { "  pre_opt 0\n" } else { "" }).unwrap();
            for i in 1..=20 { writeln!(ir, "  o{i} = iconst.i32 {}\n  q{i} = iadd p, o{i}\n  l{i} = load.i32 q{i}\n  a{i} = bxor a{}, l{i}\n  store a{i}, q{i}", i * 4, i - 1).unwrap(); }
            ir += "  return a20\n}\n";
        }
        writeln!(ir, "func @main(i32, i32) -> i32 export {{\nblock0(p: i32, x: i32):\n  k = iconst.i32 {bias}\n  y = iadd x, k\n  r1 = call @work_early(p, y)\n  r2 = call @work_preopt(p, r1)\n  return r2\n}}").unwrap();
        for i in 0..509 { writeln!(ir, "func @f{i}() export {{\nblock0:\n  return\n}}").unwrap(); }
        let mut m = forge::ir::parse::parse_module(&ir).unwrap();
        m.decls.whole_program = true;
        m
    };
    let wopts = forge::CompileOptions { triple: "wasm32-unknown-unknown".into(), opt_level: forge::OptLevel::O3, verify: true, threads: 1, ..Default::default() };
    let cold = with_body_cache(Some(cache1.clone()), || forge::compile_module(build_w(1), &wopts).unwrap());
    assert!(cold.starts_with(b"\0asm") && ["early", "bodies", "codegen"].iter().all(|e| cache1.with_extension(e).is_file()));
    assert!(with_body_cache(Some(cache1.clone()), || forge::compile_module(build_w(2), &wopts).unwrap()).starts_with(b"\0asm"));
    std::fs::remove_file(cache1.with_extension("codegen")).unwrap();
    assert_eq!(with_body_cache(Some(cache1.clone()), || forge::compile_module(build_w(1), &wopts).unwrap()), cold);
    std::fs::remove_file(cache1.with_extension("codegen")).unwrap();
    std::fs::remove_file(cache1.with_extension("bodies")).unwrap();
    assert_eq!(with_body_cache(Some(cache1.clone()), || forge::compile_module(build_w(1), &wopts).unwrap()), cold);
    std::fs::remove_dir_all(dir1).unwrap();

    // 2. Adding a function ahead of 600 functions preserves >=99% hit rate across all targets.
    const N: usize = 600;
    let shifted = |added: bool, ptr32: bool| {
        let mut ir = String::from(if ptr32 { "ptr32\n" } else { "" });
        let body = |ir: &mut String, name: &str, tbl: &str, seed: usize, callees: &[String]| {
            writeln!(ir, "func @{name}(i64, i64) -> i64 export noinline {{\nblock0(x: i64, y: i64):\n  t = symbol_addr @{tbl}\n  v = load.i64 t+16\n  a0 = iadd x, v").unwrap();
            for i in 1..=36 {
                let op = ["iadd", "imul", "bxor", "isub"][(i + seed) % 4];
                writeln!(ir, "  k{i} = iconst.i64 {}\n  a{i} = {op} a{}, k{i}", (seed * 31 + i * 7) % 1000 + 3, i - 1).unwrap();
            }
            writeln!(ir, "  c = icmp ult a36, y\n  brif c, block1, block2\nblock1:").unwrap();
            let mut last = "a36".to_string();
            for (j, g) in callees.iter().enumerate() { writeln!(ir, "  r{j} = call @{g}({last}, y)").unwrap(); last = format!("r{j}"); }
            writeln!(ir, "  return {last}\nblock2:\n  return a36\n}}").unwrap();
        };
        let table = |ir: &mut String, name: &str, func: &str, next: &str, seed: usize| {
            let v: String = (seed as u64 * 0x9e37_79b9).to_le_bytes().iter().map(|b| format!("\\{b:02x}")).collect();
            writeln!(ir, "data @{name} local rodata align 8 = \"{}{v}\" reloc 0 @{func} reloc 8 @{next}", "\\00".repeat(16)).unwrap();
        };
        if added { table(&mut ir, "added_tab", "w0", "tab0", 999); body(&mut ir, "added", "added_tab", 999, &["w0".into()]); }
        for k in 0..N {
            let next = (k + 1) % N;
            table(&mut ir, &format!("tab{k}"), &format!("w{next}"), &format!("tab{next}"), k);
            let cs: Vec<String> = [2 * k + 1, 2 * k + 2].into_iter().filter(|&g| g < N).map(|g| format!("w{g}")).collect();
            body(&mut ir, &format!("w{k}"), &format!("tab{k}"), k, &cs);
        }
        let mut m = forge::ir::parse::parse_module(&ir).unwrap();
        m.decls.whole_program = true;
        m
    };
    let dir2 = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("shifted-ids-{pid}"));
    let _ = std::fs::remove_dir_all(&dir2);
    std::fs::create_dir_all(&dir2).unwrap();
    for triple in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu", "x86_64-apple-darwin", "wasm32-unknown-unknown"] {
        let opts = forge::CompileOptions { triple: triple.into(), opt_level: forge::OptLevel::O3, verify: true, ..Default::default() };
        let cache = dir2.join(format!("{triple}.bodies"));
        let build = |added: bool, c: Option<PathBuf>| with_body_cache_opts(c, BodyCacheOptions::default(), || forge::compile_module(shifted(added, triple.starts_with("wasm32")), &opts).unwrap());
        let (_, cold) = build(false, Some(cache.clone()));
        for p in [cold.early, cold.bodies, cold.codegen] { assert!(p.hits == 0 && p.misses >= N, "{triple}: {cold:?}"); }
        let (warm, stats) = build(true, Some(cache.clone()));
        let (fresh, none) = build(true, None);
        assert!(!none.any_activity() && warm == fresh, "{triple}");
        for s in [stats.early, stats.bodies, stats.codegen] { assert!(s.total() > N && s.hits * 100 >= s.total() * 99, "{triple}: {s:?}"); }
    }
    std::fs::remove_dir_all(dir2).unwrap();
}
