//! Consolidated AArch64 ABI, frame, stack-protector, debug-slot, variadic,
//! and indirect tail-call tests.

mod common;

use common::*;

mod debug_slots {
    use super::*;
    use forge_codegen::DebugFrameBase;

    fn parse_arm64_prologue(code: &[u8]) -> (bool, i64, i64) {
        let ws = words_of(code);
        let Some(&w0) = ws.first() else { return (false, 0, 0) };
        if !(((w0 & 0x7fc0_0000) == 0x2980_0000 || (w0 & 0x7fc0_0000) == 0x2d80_0000) && ((w0 >> 5) & 31) == 31) {
            return (false, 0, 0);
        }
        let frame_and_cs = -((((w0 >> 15) & 0x7f) as i32) << 25 >> 25) as i64 * 8;
        let mut i = 1;
        while i < ws.len() {
            let w = ws[i];
            i += 1;
            if (w & 0xffc0_03ff) == 0x9100_03fd { break; }
        }
        let mut locals = 0i64;
        while i < ws.len() {
            let w = ws[i];
            if (w & 0xff80_03ff) == 0xd100_03ff {
                let imm12 = ((w >> 10) & 0xfff) as i64;
                locals += if (w >> 22) & 1 == 1 { imm12 << 12 } else { imm12 };
                i += 1;
            } else if w == 0xf900_03ff {
                i += 1;
            } else { break; }
        }
        (true, frame_and_cs, locals)
    }

    #[test]
    fn darwin_and_linux_leaf_nonleaf_and_large_frame_offsets() {
        let ir = "\
decl @ext(i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 import
func @leaf(i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(v0: i64):
  p0 = stack_addr ss0
  store v0, p0
  p1 = stack_addr ss1
  v1 = iconst.i64 7
  store v1, p1
  a = load.i64 p0
  b = load.i64 p1
  r = iadd a, b
  return r
}
func @non_leaf(i64, i64, i64, i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(a0: i64, a1: i64, a2: i64, a3: i64):
  p0 = stack_addr ss0
  store a0, p0
  p1 = stack_addr ss1
  store a1, p1
  c = call @ext(a0, a1, a2, a3, a0, a1, a2, a3, a0)
  v0 = load.i64 p0
  v1 = load.i64 p1
  s = iadd v0, v1
  t = iadd s, a2
  u = iadd t, a3
  r = iadd u, c
  return r
}
func @large_frame(i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 20000 align 8
block0(v0: i64):
  p0 = stack_addr ss0
  store v0, p0
  p1 = stack_addr ss1
  store v0, p1
  a = load.i64 p0
  b = load.i64 p1
  r = iadd a, b
  return r
}";
        for triple in [DARWIN, LINUX] {
            for fast in [false, true] {
                let mut m = forge_ir::parse::parse_module(ir).unwrap();
                for name in ["leaf", "non_leaf", "large_frame"] { attach_debug_vars(&mut m, name, &[0, 1]); }

                let cf = compile_mod(&m, triple, Some("leaf"), fast).unwrap();
                let (has_frame, frame_cs, locals) = parse_arm64_prologue(&cf.code);
                assert!(has_frame && cf.debug_frame_base == DebugFrameBase::Cfa);
                let mut sp_offs: Vec<i64> = cf.debug_slots.iter().map(|&(_, o)| o + frame_cs + locals).collect();
                sp_offs.sort();
                assert_eq!(sp_offs, [0, 8], "{triple} fast={fast}: frame_cs={frame_cs} locals={locals}");

                let nl = compile_mod(&m, triple, Some("non_leaf"), fast).unwrap();
                let (nl_frame, nl_fcs, nl_locals) = parse_arm64_prologue(&nl.code);
                assert!(nl_frame && nl_fcs > 16 && nl.debug_frame_base == DebugFrameBase::Cfa);
                for &(slot, off) in &nl.debug_slots {
                    let sp_off = off + nl_fcs + nl_locals;
                    assert!((16..nl_locals).contains(&sp_off), "{triple} fast={fast}: slot {slot} sp_off={sp_off}");
                }

                let lf = compile_mod(&m, triple, Some("large_frame"), fast).unwrap();
                let (lf_frame, lf_fcs, lf_locals) = parse_arm64_prologue(&lf.code);
                assert!(lf_frame && lf_locals >= 20008 && lf.debug_frame_base == DebugFrameBase::Cfa);
                for &(slot, off) in &lf.debug_slots {
                    let sp_off = off + lf_fcs + lf_locals;
                    assert!((0..lf_locals).contains(&sp_off), "{triple} fast={fast}: slot {slot} sp_off={sp_off}");
                }
            }
        }
    }

    #[test]
    fn realigned_and_windows_arm64_frame_bases() {
        let aligned_ir = "func @aligned(i64) -> i64 export {\n  ss0 = slot 32 align 32\nblock0(v0: i64):\n  p0 = stack_addr ss0\n  store v0, p0\n  r = load.i64 p0\n  return r\n}";
        let mut m = forge_ir::parse::parse_module(aligned_ir).unwrap();
        attach_debug_vars(&mut m, "aligned", &[0]);
        let cf = compile_mod(&m, DARWIN, Some("aligned"), true).unwrap();
        assert_eq!((cf.debug_frame_base, cf.debug_slots), (DebugFrameBase::StackPointer, vec![(0, 0)]));

        let win_ir = "decl @ext(i64) -> i64 import\nfunc @win_arm(i64, i64) -> i64 export {\n  ss0 = slot 8 align 8\n  ss1 = slot 8 align 8\nblock0(a0: i64, a1: i64):\n  p0 = stack_addr ss0\n  store a0, p0\n  p1 = stack_addr ss1\n  store a1, p1\n  c = call @ext(a0)\n  v0 = load.i64 p0\n  v1 = load.i64 p1\n  s = iadd v0, v1\n  r = iadd s, c\n  return r\n}";
        let mut m = forge_ir::parse::parse_module(win_ir).unwrap();
        attach_debug_vars(&mut m, "win_arm", &[0, 1]);
        let cf = compile_mod(&m, WIN_ARM64, Some("win_arm"), true).unwrap();
        let (has_frame, frame_cs, locals) = parse_arm64_prologue(&cf.code);
        assert!(has_frame && cf.debug_frame_base == DebugFrameBase::FramePointer);
        let mut sp_offs: Vec<i64> = cf.debug_slots.iter().map(|&(_, o)| o + (frame_cs - 16) + locals).collect();
        sp_offs.sort();
        assert_eq!(sp_offs, [0, 8], "frame_cs={frame_cs} locals={locals}");
    }

    #[test]
    fn fast_o0_big_frame_still_shares_slots_when_other_fn_has_debug_vars() {
        let mut ir = String::from("func @has_dbg(i64) -> i64 export {\n  ss0 = slot 8 align 8\nblock0(v0: i64):\n  p = stack_addr ss0\n  store v0, p\n  r = load.i64 p\n  return r\n}\nfunc @big_frame(i64) -> i64 export {\n");
        for i in 0..8 { ir += &format!("  ss{i} = slot 1024 align 8\n"); }
        ir += "block0(v0: i64):\n";
        for i in 0..8 {
            ir += &format!("  p{i} = stack_addr ss{i}\n  lifetime_start ss{i}\n  store v0, p{i}\n  l{i} = load.i64 p{i}\n  lifetime_end ss{i}\n");
        }
        ir += "  r = iadd l0, l7\n  return r\n}\n";
        let mut m = forge_ir::parse::parse_module(&ir).unwrap();
        attach_debug_vars(&mut m, "has_dbg", &[0]);
        let big = compile_mod(&m, DARWIN, Some("big_frame"), true).unwrap();
        let (_, _, locals) = parse_arm64_prologue(&big.code);
        assert!(locals <= 1100 && big.debug_slots.is_empty(), "locals={locals}");
    }
}

mod stack_protector {
    use super::*;
    use forge_codegen::{CompiledFunction, LibCall, RelocKind, RelocTarget};

    fn relocs_to(cf: &CompiledFunction, lc: LibCall) -> Vec<RelocKind> {
        cf.relocs.iter().filter(|r| r.target == RelocTarget::LibCall(lc)).map(|r| r.kind).collect()
    }

    fn sp_stores(cf: &CompiledFunction) -> Vec<u32> {
        words(cf).into_iter().filter(|w| w & 0xffc0_03e0 == 0xf900_03e0).map(|w| (w >> 10 & 0xfff) * 8).collect()
    }

    fn buffer_ir(mode: &str) -> String {
        format!("decl @fill(i64, i64) import\ndecl @g(i64) -> i64 import\nfunc @buf(i64) -> i64 export {{\n  stack_protector {mode}\n  ss0 = slot 32 align 1\nblock0(v0: i64):\n  v1 = stack_addr ss0\n  call @fill(v1, v0)\n  v2 = call @g(v0)\n  return v2\n}}")
    }

    #[test]
    fn darwin_linux_and_windows_canaries_and_fail_handler() {
        let cf = compile_cf_verified(DARWIN, &buffer_ir("strong"), Some("buf")).unwrap();
        assert_eq!(relocs_to(&cf, LibCall::StackChkGuard), [RelocKind::Arm64GotPage21, RelocKind::Arm64GotPageOff12, RelocKind::Arm64GotPage21, RelocKind::Arm64GotPageOff12]);
        let fail: Vec<_> = cf.relocs.iter().filter(|r| r.target == RelocTarget::LibCall(LibCall::StackChkFail)).collect();
        assert_eq!(fail.len(), 1);
        assert_eq!(fail[0].kind, RelocKind::Arm64Call26);
        let w = words(&cf);
        assert_eq!(w[fail[0].offset as usize / 4] & 0xfc00_0000, 0x9400_0000);
        assert_eq!(sp_stores(&cf), [32]);
        let bne = w.iter().position(|&x| x & 0xff00_001f == 0x5400_0001).expect("b.ne");
        let imm19 = ((w[bne] >> 5 & 0x7ffff) << 13) as i32 >> 13;
        assert_eq!((bne as i32 + imm19) * 4, fail[0].offset as i32);
        assert!(w.contains(&RET_WORD));

        let linux = compile_cf_verified(LINUX, &buffer_ir("all"), Some("buf")).unwrap();
        assert_eq!(relocs_to(&linux, LibCall::StackChkGuard).len(), 4);
        assert!(relocs_to(&linux, LibCall::StackChkGuard).iter().all(|k| matches!(k, RelocKind::Arm64GotPage21 | RelocKind::Arm64GotPageOff12)));
        assert_eq!(relocs_to(&linux, LibCall::StackChkFail), [RelocKind::Arm64Call26]);

        let win = compile_cf_verified(WIN_ARM64, &buffer_ir("all"), Some("buf")).unwrap();
        assert!(relocs_to(&win, LibCall::StackChkGuard).is_empty() && relocs_to(&win, LibCall::StackChkFail).is_empty());
        let cookie = relocs_to(&win, LibCall::SecurityCookie);
        assert!(!cookie.is_empty() && cookie.iter().all(|k| !matches!(k, RelocKind::Arm64GotPage21 | RelocKind::Arm64GotPageOff12)));
        assert_eq!(relocs_to(&win, LibCall::SecurityCheckCookie), [RelocKind::Arm64Call26]);
    }

    #[test]
    fn protection_disables_direct_and_indirect_tail_calls() {
        let dir = |mode: &str| format!("decl @g(i64) -> i64 import\nfunc @t(i64) -> i64 export {{\n  stack_protector {mode}\nblock0(v0: i64):\n  v1 = call @g(v0)\n  return v1\n}}");
        let call_word = |cf: &CompiledFunction| {
            let r = cf.relocs.iter().find(|r| matches!(r.target, RelocTarget::Func(id) if id.0 == 0)).unwrap();
            words(cf)[r.offset as usize / 4] & 0xfc00_0000
        };
        assert_eq!(call_word(&compile_cf_verified(DARWIN, &dir("none"), Some("t")).unwrap()), 0x1400_0000);
        let cf = compile_cf_verified(DARWIN, &dir("all"), Some("t")).unwrap();
        assert_eq!((call_word(&cf), relocs_to(&cf, LibCall::StackChkFail).len()), (0x9400_0000, 1));

        let ind = |mode: &str| format!("func @t(i64, i64) -> i64 export {{\n  stack_protector {mode}\n  sig0 = (i64) -> i64\nblock0(fp: i64, x: i64):\n  v1 = call_indirect sig0, fp(x)\n  return v1\n}}");
        let u = words(&compile_cf_verified(DARWIN, &ind("none"), Some("t")).unwrap());
        assert!(u.iter().copied().any(is_br) && !u.iter().copied().any(is_blr));
        let p = compile_cf_verified(DARWIN, &ind("all"), Some("t")).unwrap();
        let pw = words(&p);
        assert!(pw.iter().copied().any(is_blr) && !pw.iter().copied().any(is_br) && relocs_to(&p, LibCall::StackChkFail).len() == 1);
    }

    #[test]
    fn modes_select_functions_and_check_every_return() {
        let protected = |ir: &str, name: &str| !relocs_to(&compile_cf_verified(DARWIN, ir, Some(name)).unwrap(), LibCall::StackChkFail).is_empty();
        assert!(!protected(&buffer_ir("none"), "buf") && protected(&buffer_ir("basic"), "buf") && protected(&buffer_ir("strong"), "buf"));
        let word_slot = |mode: &str| format!("decl @fill(i64, i64) import\nfunc @w(i64) -> i64 export {{\n  stack_protector {mode}\n  ss0 = slot 8 align 8\nblock0(v0: i64):\n  v1 = stack_addr ss0\n  call @fill(v1, v0)\n  v2 = load.i64 v1\n  return v2\n}}");
        assert!(!protected(&word_slot("basic"), "w") && protected(&word_slot("strong"), "w"));
        let leaf = |mode: &str| format!("func @leaf(i64) -> i64 export {{\n  stack_protector {mode}\nblock0(v0: i64):\n  v1 = iadd v0, v0\n  return v1\n}}");
        assert!(!protected(&leaf("strong"), "leaf"));
        let cf = compile_cf_verified(DARWIN, &leaf("all"), Some("leaf")).unwrap();
        assert_eq!((relocs_to(&cf, LibCall::StackChkFail).len(), words(&cf)[0]), (1, 0xa9bf_7bfd));
        let plain = compile_cf_verified(DARWIN, &leaf("none"), Some("leaf")).unwrap();
        assert!(plain.relocs.is_empty() && words(&plain).len() == 2);

        let multi = "func @pick(i64) -> i64 export {\n  stack_protector all\nblock0(v0: i64):\n  v1 = iconst.i64 0\n  v2 = icmp slt v0, v1\n  brif v2, block1, block2\nblock1:\n  v3 = iconst.i64 1\n  return v3\nblock2:\n  return v0\n}";
        let cf = compile_cf_verified(DARWIN, multi, Some("pick")).unwrap();
        assert!(relocs_to(&cf, LibCall::StackChkGuard).len() >= 4 && relocs_to(&cf, LibCall::StackChkFail).len() == 1);
    }
}

mod variadic {
    use super::*;
    use forge_aarch64::abi::{ArgLoc, Platform, classify};
    use forge_aarch64::encode::{enc_alu_imm12, enc_alu_rrr, enc_ldst_uimm, ldst_base_store};
    use forge_aarch64::inst::{AluOp, Size, StoreOp};
    use forge_aarch64::regs::{v, x};
    use forge_codegen::CodegenError;
    use forge_ir::{AbiParam, Signature, Type};

    fn has_add_fp(ws: &[u32], imm: u16) -> bool {
        let want = enc_alu_imm12(AluOp::Add, Size::X, 0, 29, imm, false) & !0x1f;
        ws.iter().any(|&w| w & !0x1f == want)
    }

    fn has_store_sp(ws: &[u32], op: StoreOp, off: u32) -> bool {
        let want = enc_ldst_uimm(ldst_base_store(op), 0, 31, off >> op.log2()) & !0x1f;
        ws.iter().any(|&w| w & !0x1f == want)
    }

    #[test]
    fn variadic_calls_prototypes_va_start_and_mismatched_entry() {
        let omit = "decl @snprintf(i64, i64, i64, ... i64, f64, i32, i64) -> i32 import\nfunc @caller(i64) -> i32 export {\nblock0(a: i64):\n  z = iconst.i64 0\n  r = call @snprintf(z, z, z, a)\n  return r\n}";
        let mov_x3_x0 = enc_alu_rrr(AluOp::Orr, Size::X, 3, 31, 0);
        for triple in TARGETS {
            let ws = words(&compile_cf_verified(triple, omit, None).unwrap());
            if triple == DARWIN { assert!(has_store_sp(&ws, StoreOp::X64, 0), "{triple}: {ws:08x?}"); }
            else { assert!(ws.contains(&mov_x3_x0), "{triple}: {ws:08x?}"); }
            for ir in [
                "decl @s(i64, ... i128) -> i32 import\nfunc @caller(i64) -> i32 export {\nblock0(a: i64):\n  r = call @s(a)\n  return r\n}",
                "func @v(i64, ... i64, f64) -> i64 export {\nblock0(a: i64, b: i64, c: f64):\n  r = iadd a, b\n  return r\n}",
            ] {
                compile_cf_verified(triple, ir, None).unwrap_or_else(|e| panic!("{triple}: {e}"));
            }
        }

        let one = "func @v(i64, ...) -> i64 export {\nblock0(a: i64):\n  p = variadic_start\n  x = load.i64 p\n  r = iadd a, x\n  return r\n}";
        let nine = "func @v(i64, i64, i64, i64, i64, i64, i64, i64, i64, ...) -> i64 export {\nblock0(a: i64, b: i64, c: i64, d: i64, e: i64, g: i64, h: i64, i: i64, j: i64):\n  p = variadic_start\n  x = load.i64 p\n  r = iadd a, x\n  return r\n}";
        for (ir, darwin, win) in [(one, 16, 24), (nine, 24, 88)] {
            assert!(has_add_fp(&words(&compile_cf_verified(DARWIN, ir, None).unwrap()), darwin));
            assert!(has_add_fp(&words(&compile_cf_verified(WIN_ARM64, ir, None).unwrap()), win));
            assert!(compile_cf_verified(LINUX, ir, None).unwrap_err().contains("variadic"));
        }

        let bad = forge_ir::parse::parse_module("func @v(i128) -> i64 export {\nblock0(a: i64):\n  return a\n}").unwrap();
        assert!(forge_ir::verify::verify_module(&bad).is_err());
        for triple in TARGETS {
            match compile_mod(&bad, triple, None, false) {
                Err(CodegenError::Invalid(msg)) => assert!(msg.contains("entry block params"), "{triple}: {msg}"),
                other => panic!("{triple}: expected Invalid, got {other:?}"),
            }
        }
    }

    #[test]
    fn variadic_v128_classification_calls_and_va_start() {
        let sig = |params: &[AbiParam], vf| Signature { params: params.to_vec(), returns: vec![], call_conv: Default::default(), variadic_from: Some(vf) };
        let abi = classify(&sig(&[AbiParam::new(Type::I64)], 1), &[Type::I64, Type::V128], Platform::Darwin).unwrap();
        assert_eq!((abi.args.as_slice(), abi.stack_size), (&[ArgLoc::Reg(x(0)), ArgLoc::Stack(0), ArgLoc::Stack(16)][..], 32));
        let abi = classify(&sig(&[AbiParam::new(Type::I64)], 1), &[Type::I64, Type::V128], Platform::Linux).unwrap();
        assert_eq!(abi.args.as_slice(), &[ArgLoc::Reg(x(0)), ArgLoc::Reg(x(1)), ArgLoc::Reg(v(0))]);
        let abi = classify(&sig(&vec![AbiParam::new(Type::F64); 8], 8), &[Type::V128], Platform::Linux).unwrap();
        assert_eq!((abi.args.last(), abi.stack_size), (Some(&ArgLoc::Stack(0)), 16));
        let err = classify(&sig(&[AbiParam::new(Type::I64)], 1), &[Type::V128], Platform::Windows).unwrap_err();
        assert!(matches!(err, CodegenError::Unsupported(_)) && err.to_string().contains("v128"));

        let call_ir = "decl @v(i64, ...) -> i64 import\nfunc @caller(i64, v128) -> i64 export {\nblock0(a: i64, b: v128):\n  r = call @v(a, a, b)\n  return r\n}";
        let ws = words(&compile_cf_verified(DARWIN, call_ir, None).unwrap());
        assert!(has_store_sp(&ws, StoreOp::X64, 0) && has_store_sp(&ws, StoreOp::Q128, 16), "{ws:08x?}");
        let ws = words(&compile_cf_verified(LINUX, call_ir, None).unwrap());
        assert!(!ws.iter().any(|&w| w & 0xffc0_0000 == ldst_base_store(StoreOp::Q128) & 0xffc0_0000), "{ws:08x?}");

        let va_ir = "func @v(f64, f64, f64, f64, f64, f64, f64, f64, v128, ...) -> i64 export {\nblock0(a: f64, b: f64, c: f64, d: f64, e: f64, g: f64, h: f64, i: f64, j: v128):\n  p = variadic_start\n  return p\n}";
        assert!(has_add_fp(&words(&compile_cf_verified(DARWIN, va_ir, None).unwrap()), 32));
    }

    #[test]
    fn variadic_i128_fixed_allowed_and_anonymous_rejected() {
        let fixed = "decl @v(i128, ...) -> i64 import\nfunc @caller(i64, i128) -> i64 export {\nblock0(a: i64, x: i128):\n  r = call @v(x, a)\n  return r\n}";
        for triple in TARGETS { compile_cf_verified(triple, fixed, Some("caller")).unwrap(); }
        for bad in [
            "decl @v(i64, ...) -> i64 import\nfunc @caller(i64, i128) -> i64 export {\nblock0(a: i64, x: i128):\n  r = call @v(a, x)\n  return r\n}",
            "func @caller(i64, i128) -> i64 export {\n  sig0 = (i64, ...) -> i64\nblock0(a: i64, x: i128):\n  p = symbol_addr @caller\n  r = call_indirect sig0, p(a, x)\n  return r\n}",
        ] {
            let m = forge_ir::parse::parse_module(bad).unwrap();
            forge_ir::verify::verify_module(&m).unwrap();
            let err = compile_mod(&m, LINUX, Some("caller"), false).unwrap_err();
            assert!(matches!(err, CodegenError::Unsupported(ref msg) if msg.contains("variadic i128")), "{err:?}");
        }
    }
}

mod indirect_tail_call {
    use super::*;
    use forge_codegen::UnwindInfo;

    #[test]
    fn leaf_callee_saved_and_escaping_slot_indirect_tail_calls() {
        let leaf = "func @dispatch(i64, i64, i64) -> i8 zext export {\n  sig0 = (i64, i64, i64) -> i8 zext\nblock0(ip: i64, sp: i64, acc: i64):\n  k = iconst.i64 8\n  next_ip = iadd ip, k\n  fp = load.i64 next_ip\n  r = call_indirect sig0, fp(next_ip, sp, acc)\n  nn = nonnull.i8 r\n  return nn\n}";
        let saved = "decl @helper(i64) -> i64 import\nfunc @saved_target(i64, i64) -> i64 export {\n  ss0 = slot 4096 align 16\n  sig0 = (i64, i64) -> i64\nblock0(fp: i64, x: i64):\n  z = iconst.i64 0\n  c = icmp eq x, z\n  brif c, block1, block2\nblock1:\n  p = stack_addr ss0\n  store x, p\n  return z\nblock2:\n  y = call @helper(x)\n  r = call_indirect sig0, fp(y, x)\n  return r\n}";
        let escapes = "func @escapes(i64, i64) -> i64 export {\n  ss0 = slot 16 align 8\n  sig0 = (i64, i64) -> i64\nblock0(fp: i64, x: i64):\n  p = stack_addr ss0\n  store x, p\n  r = call_indirect sig0, fp(p, x)\n  return r\n}";
        for triple in TARGETS {
            let w = words(&compile_cf_verified(triple, leaf, Some("dispatch")).unwrap());
            assert!(w.iter().copied().any(is_br) && !w.iter().copied().any(is_blr), "{triple}: {w:#x?}");

            let cf = compile_cf_verified(triple, saved, Some("saved_target")).unwrap();
            let w = words(&cf);
            assert!(w.contains(&0xd61f_0200) && !w.iter().copied().any(is_blr), "{triple}: {w:#x?}");
            if triple == WIN_ARM64 {
                let UnwindInfo::WindowsArm64 { epilogues, .. } = &cf.unwind else { panic!("expected WindowsArm64") };
                assert!(epilogues.len() >= 2, "{epilogues:?}");
            }

            let w = words(&compile_cf_verified(triple, escapes, Some("escapes")).unwrap());
            assert!(w.iter().copied().any(is_blr) && !w.iter().copied().any(is_br), "{triple}: {w:#x?}");
        }
    }
}
