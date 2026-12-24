//! Compares our encoder against LLVM's integrated assembler (`cc`/`clang`) and
//! verifies AArch64 encoding, lowering, switch, copy/fill, and crypto/jsconv codegen.

mod common;

use std::fmt::Write as _;

use common::*;
use common::RET;
use forge_aarch64::encode::*;
use forge_aarch64::inst::*;
use forge_aarch64::regs::{vr, xr, zr};
use forge_codegen::{RelocTarget, UnwindInfo};

const REGS3: u32 = (31 << 16) | (31 << 5) | 31;

fn cases() -> Vec<(String, Vec<u32>)> {
    use AluOp::*;
    let mut v: Vec<(String, Vec<u32>)> = Vec::new();
    let mut c = |asm: &str, w: u32| v.push((asm.to_string(), vec![w]));
    // 3-reg ALU, FP binary/unary, and typed load/store tables
    for (op, n, sz, d, rn, rm) in [
        (Add, "add", Size::X, 1, 2, 3), (Add, "add", Size::W, 1, 2, 3), (Sub, "sub", Size::X, 9, 10, 28),
        (Subs, "subs", Size::X, 31, 0, 1), (Adds, "adds", Size::W, 5, 6, 7), (And, "and", Size::X, 1, 2, 3),
        (Orr, "orr", Size::W, 1, 31, 3), (Eor, "eor", Size::X, 1, 2, 3), (Ands, "ands", Size::X, 1, 2, 3),
        (Bic, "bic", Size::X, 1, 2, 3), (Orn, "orn", Size::W, 1, 31, 3), (Eon, "eon", Size::X, 1, 2, 3),
        (Udiv, "udiv", Size::X, 1, 2, 3), (Sdiv, "sdiv", Size::W, 1, 2, 3), (Lslv, "lsl", Size::X, 1, 2, 3),
        (Lsrv, "lsr", Size::W, 1, 2, 3), (Asrv, "asr", Size::X, 1, 2, 3), (Rorv, "ror", Size::W, 1, 2, 3),
        (Smulh, "smulh", Size::X, 1, 2, 3), (Umulh, "umulh", Size::X, 1, 2, 3), (Adc, "adc", Size::X, 1, 2, 3),
        (Adc, "adc", Size::W, 1, 2, 3), (Sbc, "sbc", Size::X, 9, 10, 31), (Sbc, "sbc", Size::W, 1, 31, 30),
    ] {
        let r = |reg| match (sz, reg) { (Size::X, 31) => "xzr".into(), (Size::W, 31) => "wzr".into(), (Size::X, k) => format!("x{k}"), (Size::W, k) => format!("w{k}") };
        c(&format!("{n} {}, {}, {}", r(d), r(rn), r(rm)), enc_alu_rrr(op, sz, d, rn, rm));
    }
    for (op, n, sz) in [(FpuOp2::Add, "fadd", FSize::D), (FpuOp2::Sub, "fsub", FSize::S), (FpuOp2::Mul, "fmul", FSize::D), (FpuOp2::Div, "fdiv", FSize::S), (FpuOp2::MinNm, "fminnm", FSize::D), (FpuOp2::MaxNm, "fmaxnm", FSize::S)] {
        let p = if sz == FSize::D { "d" } else { "s" };
        c(&format!("{n} {p}1, {p}2, {p}3"), enc_fpu_rrr(op, sz, 1, 2, 3));
    }
    for (op, n, sz) in [(FpuOp1::Abs, "fabs", FSize::D), (FpuOp1::Neg, "fneg", FSize::S), (FpuOp1::Sqrt, "fsqrt", FSize::D), (FpuOp1::RintN, "frintn", FSize::D), (FpuOp1::RintP, "frintp", FSize::S), (FpuOp1::RintM, "frintm", FSize::D), (FpuOp1::RintZ, "frintz", FSize::S), (FpuOp1::RintA, "frinta", FSize::D)] {
        let p = if sz == FSize::D { "d" } else { "s" };
        c(&format!("{n} {p}1, {p}2"), enc_fpu_rr(op, sz, 1, 2));
    }
    for (asm, w) in [
        ("ldr x7, .+8", enc_ldr_int_literal(Size::X, 7, 8)), ("ldr w3, .-4", enc_ldr_int_literal(Size::W, 3, -4)),
        ("add x1, x2, x3, lsl #5", enc_alu_rrr_shift(Add, Size::X, 1, 2, 3, ShiftOp::Lsl, 5)),
        ("sub w1, w2, w3, lsr #31", enc_alu_rrr_shift(Sub, Size::W, 1, 2, 3, ShiftOp::Lsr, 31)),
        ("subs xzr, x2, x3, asr #63", enc_alu_rrr_shift(Subs, Size::X, 31, 2, 3, ShiftOp::Asr, 63)),
        ("orr x1, x2, x3, ror #7", enc_alu_rrr_shift(Orr, Size::X, 1, 2, 3, ShiftOp::Ror, 7)),
        ("bic w1, w2, w3, lsl #2", enc_alu_rrr_shift(Bic, Size::W, 1, 2, 3, ShiftOp::Lsl, 2)),
        ("add x1, x2, w3, sxtw", enc_alu_rrr_ext(Add, Size::X, 1, 2, 3, ExtOp::Sxtw, 0)),
        ("add x1, x2, w3, uxtw #2", enc_alu_rrr_ext(Add, Size::X, 1, 2, 3, ExtOp::Uxtw, 2)),
        ("subs wzr, w2, w3, uxtb", enc_alu_rrr_ext(Subs, Size::W, 31, 2, 3, ExtOp::Uxtb, 0)),
        ("subs xzr, x2, w3, sxtw", enc_alu_rrr_ext(Subs, Size::X, 31, 2, 3, ExtOp::Sxtw, 0)),
        ("subs wzr, w2, w3, sxth", enc_alu_rrr_ext(Subs, Size::W, 31, 2, 3, ExtOp::Sxth, 0)),
        ("add sp, sp, x16, uxtx", enc_alu_rrr_ext(Add, Size::X, 31, 31, 16, ExtOp::Uxtx, 0)),
        ("add x1, x2, #4095", enc_alu_imm12(Add, Size::X, 1, 2, 4095, false)),
        ("sub sp, sp, #1, lsl #12", enc_alu_imm12(Sub, Size::X, 31, 31, 1, true)),
        ("add x29, sp, #32", enc_alu_imm12(Add, Size::X, 29, 31, 32, false)),
        ("subs wzr, w3, #12", enc_alu_imm12(Subs, Size::W, 31, 3, 12, false)),
        ("adds xzr, x3, #1", enc_alu_imm12(Adds, Size::X, 31, 3, 1, false)),
        ("and sp, x16, #0xffffffffffffffc0", enc_logic_imm(And, Size::X, 31, 16, logical_imm(!63, 64).unwrap())),
        ("madd x1, x2, x3, x4", enc_alu3(Alu3Op::Madd, Size::X, 1, 2, 3, 4)), ("mul w1, w2, w3", enc_alu3(Alu3Op::Madd, Size::W, 1, 2, 3, 31)),
        ("msub x1, x2, x3, x4", enc_alu3(Alu3Op::Msub, Size::X, 1, 2, 3, 4)), ("smull x1, w2, w3", enc_alu3(Alu3Op::Smaddl, Size::X, 1, 2, 3, 31)),
        ("umull x1, w2, w3", enc_alu3(Alu3Op::Umaddl, Size::X, 1, 2, 3, 31)),
        ("rbit x1, x2", enc_bit(BitOp::Rbit, Size::X, 1, 2)), ("rbit w1, w2", enc_bit(BitOp::Rbit, Size::W, 1, 2)),
        ("rev16 w1, w2", enc_bit(BitOp::Rev16, Size::W, 1, 2)), ("rev w1, w2", enc_bit(BitOp::Rev, Size::W, 1, 2)),
        ("rev x1, x2", enc_bit(BitOp::Rev, Size::X, 1, 2)), ("clz x1, x2", enc_bit(BitOp::Clz, Size::X, 1, 2)),
        ("clz w1, w2", enc_bit(BitOp::Clz, Size::W, 1, 2)), ("cls x1, x2", enc_bit(BitOp::Cls, Size::X, 1, 2)),
        ("sxtb w1, w2", enc_bfm(true, Size::W, 1, 2, 0, 7)), ("sxth x1, w2", enc_bfm(true, Size::X, 1, 2, 0, 15)),
        ("sxtw x1, w2", enc_bfm(true, Size::X, 1, 2, 0, 31)), ("uxtb w1, w2", enc_bfm(false, Size::W, 1, 2, 0, 7)),
        ("uxth w1, w2", enc_bfm(false, Size::W, 1, 2, 0, 15)), ("lsl x1, x2, #3", enc_bfm(false, Size::X, 1, 2, 61, 60)),
        ("lsl w1, w2, #31", enc_bfm(false, Size::W, 1, 2, 1, 0)), ("lsr x1, x2, #32", enc_bfm(false, Size::X, 1, 2, 32, 63)),
        ("asr w1, w2, #5", enc_bfm(true, Size::W, 1, 2, 5, 31)), ("ubfx w1, w2, #3, #5", enc_bfm(false, Size::W, 1, 2, 3, 7)),
        ("sbfx w1, w2, #3, #5", enc_bfm(true, Size::W, 1, 2, 3, 7)),
        ("ror x1, x2, #13", enc_extr(Size::X, 1, 2, 2, 13)), ("ror w1, w2, #13", enc_extr(Size::W, 1, 2, 2, 13)),
        ("movz x1, #0x1234, lsl #16", enc_movwide(2, Size::X, 1, 0x1234, 1)), ("movn w1, #0x0", enc_movwide(0, Size::W, 1, 0, 0)),
        ("movk x1, #0xbeef, lsl #48", enc_movwide(3, Size::X, 1, 0xbeef, 3)),
        ("csel x1, x2, x3, lt", enc_csel(CselOp::Csel, Size::X, Cond::Lt, 1, 2, 3)), ("cset w1, eq", enc_csel(CselOp::Csinc, Size::W, Cond::Ne, 1, 31, 31)),
        ("csetm x1, hi", enc_csel(CselOp::Csinv, Size::X, Cond::Ls, 1, 31, 31)), ("csneg w1, w2, w3, ge", enc_csel(CselOp::Csneg, Size::W, Cond::Ge, 1, 2, 3)),
        ("ccmp x1, x2, #4, ne", enc_ccmp(Size::X, 1, 2, 4, Cond::Ne)),
        ("ldr x1, [x2, #8]", enc_ldst_uimm(ldst_base_load(LoadOp::X64), 1, 2, 1)), ("ldr w1, [sp, #4092]", enc_ldst_uimm(ldst_base_load(LoadOp::U32), 1, 31, 1023)),
        ("ldrb w1, [x2, #4095]", enc_ldst_uimm(ldst_base_load(LoadOp::U8), 1, 2, 4095)), ("ldrsb x1, [x2]", enc_ldst_uimm(ldst_base_load(LoadOp::S8X), 1, 2, 0)),
        ("ldrsb w1, [x2]", enc_ldst_uimm(ldst_base_load(LoadOp::S8W), 1, 2, 0)), ("ldrh w1, [x2, #2]", enc_ldst_uimm(ldst_base_load(LoadOp::U16), 1, 2, 1)),
        ("ldrsh x1, [x2, #2]", enc_ldst_uimm(ldst_base_load(LoadOp::S16X), 1, 2, 1)), ("ldrsh w1, [x2, #2]", enc_ldst_uimm(ldst_base_load(LoadOp::S16W), 1, 2, 1)),
        ("ldrsw x1, [x2, #4]", enc_ldst_uimm(ldst_base_load(LoadOp::S32), 1, 2, 1)), ("ldr s1, [x2, #4]", enc_ldst_uimm(ldst_base_load(LoadOp::F32), 1, 2, 1)),
        ("ldr d1, [x2, #8]", enc_ldst_uimm(ldst_base_load(LoadOp::F64), 1, 2, 1)), ("str x1, [sp, #16]", enc_ldst_uimm(ldst_base_store(StoreOp::X64), 1, 31, 2)),
        ("strb wzr, [x2]", enc_ldst_uimm(ldst_base_store(StoreOp::B8), 31, 2, 0)), ("strh w1, [x2, #6]", enc_ldst_uimm(ldst_base_store(StoreOp::H16), 1, 2, 3)),
        ("str w1, [x2, #8]", enc_ldst_uimm(ldst_base_store(StoreOp::W32), 1, 2, 2)), ("str s1, [x2, #8]", enc_ldst_uimm(ldst_base_store(StoreOp::F32), 1, 2, 2)),
        ("str d1, [x2, #8]", enc_ldst_uimm(ldst_base_store(StoreOp::F64), 1, 2, 1)), ("ldur x1, [x2, #-8]", enc_ldst_simm9(ldst_base_load(LoadOp::X64), 1, 2, -8)),
        ("ldur w1, [x2, #3]", enc_ldst_simm9(ldst_base_load(LoadOp::U32), 1, 2, 3)), ("stur d1, [x2, #-256]", enc_ldst_simm9(ldst_base_store(StoreOp::F64), 1, 2, -256)),
        ("ldursh w1, [x2, #255]", enc_ldst_simm9(ldst_base_load(LoadOp::S16W), 1, 2, 255)), ("ldr x1, [x2, x3]", enc_ldst_reg(ldst_base_load(LoadOp::X64), 1, 2, 3, 3, false)),
        ("ldr x1, [x2, x3, lsl #3]", enc_ldst_reg(ldst_base_load(LoadOp::X64), 1, 2, 3, 3, true)), ("ldrsw x17, [x16, x9, lsl #2]", enc_ldst_reg(ldst_base_load(LoadOp::S32), 17, 16, 9, 3, true)),
        ("ldrb w1, [x2, w3, sxtw]", enc_ldst_reg(ldst_base_load(LoadOp::U8), 1, 2, 3, 6, false)), ("str w1, [x2, w3, uxtw #2]", enc_ldst_reg(ldst_base_store(StoreOp::W32), 1, 2, 3, 2, true)),
        ("str d1, [sp, x17]", enc_ldst_reg(ldst_base_store(StoreOp::F64), 1, 31, 17, 3, false)),
        ("stp x29, x30, [sp, #-16]!", enc_ldp_stp(false, false, 3, 29, 30, 31, -16)), ("stp x20, x19, [sp, #-48]!", enc_ldp_stp(false, false, 3, 20, 19, 31, -48)),
        ("stp x29, x30, [sp, #32]", enc_ldp_stp(false, false, 2, 29, 30, 31, 32)), ("ldp x29, x30, [sp], #16", enc_ldp_stp(true, false, 1, 29, 30, 31, 16)),
        ("ldp d9, d8, [sp, #16]", enc_ldp_stp(true, true, 2, 9, 8, 31, 16)), ("stp d9, d8, [sp, #-32]!", enc_ldp_stp(false, true, 3, 9, 8, 31, -32)),
        ("ldp x16, x17, [x1, #112]", enc_ldp_stp(true, false, 2, 16, 17, 1, 112)), ("stp q0, q1, [x1, #32]", enc_pair(false, true, 4, 2, 0, 1, 1, 32)),
        ("fcvt d1, s2", enc_fpu_rr(FpuOp1::Cvt, FSize::S, 1, 2)), ("fcvt s1, d2", enc_fpu_rr(FpuOp1::Cvt, FSize::D, 1, 2)),
        ("fcmp d1, d2", enc_fcmp(FSize::D, 1, 2)), ("fcmp s1, s2", enc_fcmp(FSize::S, 1, 2)), ("fcsel d1, d2, d3, mi", enc_fcsel(FSize::D, Cond::Mi, 1, 2, 3)),
        ("fmov d1, #1.0", enc_fmov_imm(FSize::D, 1, fp_imm8(1.0f64.to_bits(), FSize::D).unwrap())),
        ("fmov s1, #-2.5", enc_fmov_imm(FSize::S, 1, fp_imm8((-2.5f32).to_bits() as u64, FSize::S).unwrap())),
        ("fmov d1, #0.125", enc_fmov_imm(FSize::D, 1, fp_imm8(0.125f64.to_bits(), FSize::D).unwrap())),
        ("fmov s1, #31.0", enc_fmov_imm(FSize::S, 1, fp_imm8(31.0f32.to_bits() as u64, FSize::S).unwrap())),
        ("movi v1.2d, #0", enc_movi_zero(1)), ("fmov s1, w2", enc_mov_to_fpu(FSize::S, 1, 2)), ("fmov d1, x2", enc_mov_to_fpu(FSize::D, 1, 2)),
        ("fmov w1, s2", enc_mov_from_fpu(FSize::S, 1, 2)), ("fmov x1, d2", enc_mov_from_fpu(FSize::D, 1, 2)),
        ("mov v1.16b, v2.16b", enc_vmov16b(1, 2)), ("mov v31.16b, v0.16b", enc_vmov16b(31, 0)),
        ("mov x1, v2.d[1]", enc_umov_d1(1, 2)), ("mov v1.d[1], x2", enc_ins_d1(1, 2)), ("mov v3.d[1], xzr", enc_ins_d1(3, 31)),
        ("fmov d3, xzr", enc_mov_to_fpu(FSize::D, 3, 31)), ("ldr q1, [x2, #32]", enc_ldst_uimm(ldst_base_load(LoadOp::Q128), 1, 2, 2)),
        ("ldr q1, [sp, #65520]", enc_ldst_uimm(ldst_base_load(LoadOp::Q128), 1, 31, 4095)), ("str q30, [x2, #16]", enc_ldst_uimm(ldst_base_store(StoreOp::Q128), 30, 2, 1)),
        ("ldur q1, [x2, #-3]", enc_ldst_simm9(ldst_base_load(LoadOp::Q128), 1, 2, -3)), ("stur q1, [x2, #255]", enc_ldst_simm9(ldst_base_store(StoreOp::Q128), 1, 2, 255)),
        ("ldr q1, [x2, x3, lsl #4]", enc_ldst_reg(ldst_base_load(LoadOp::Q128), 1, 2, 3, 3, true)), ("str q1, [x2, x3]", enc_ldst_reg(ldst_base_store(StoreOp::Q128), 1, 2, 3, 3, false)),
        ("ldr q1, [x2, w3, sxtw #4]", enc_ldst_reg(ldst_base_load(LoadOp::Q128), 1, 2, 3, 6, true)),
        ("scvtf d1, x2", enc_int_to_fpu(true, Size::X, FSize::D, 1, 2)), ("scvtf s1, w2", enc_int_to_fpu(true, Size::W, FSize::S, 1, 2)),
        ("ucvtf d1, w2", enc_int_to_fpu(false, Size::W, FSize::D, 1, 2)), ("ucvtf s1, x2", enc_int_to_fpu(false, Size::X, FSize::S, 1, 2)),
        ("fcvtzs x1, d2", enc_fpu_to_int(true, Size::X, FSize::D, 1, 2)), ("fcvtzs w1, s2", enc_fpu_to_int(true, Size::W, FSize::S, 1, 2)),
        ("fcvtzu w1, d2", enc_fpu_to_int(false, Size::W, FSize::D, 1, 2)), ("fcvtzu x1, s2", enc_fpu_to_int(false, Size::X, FSize::S, 1, 2)),
        ("cnt v1.8b, v2.8b", enc_cnt8b(1, 2)), ("addv b1, v2.8b", enc_addv8b(1, 2)), ("bsl v1.8b, v2.8b, v3.8b", enc_bsl8b(1, 2, 3)),
        ("ret", forge_aarch64::encode::RET), ("brk #1", enc_brk(1)), ("br x16", enc_br(16)), ("blr x9", enc_blr(9)), ("nop", NOP),
        ("b #8", enc_b(8)), ("b #-4", enc_b(-4)), ("bl #16", enc_bl(16)), ("b.ne #-8", enc_bcond(Cond::Ne, -8)), ("b.hs #1024", enc_bcond(Cond::Hs, 1024)),
        ("cbz x3, #12", enc_cbz(false, Size::X, 3, 12)), ("cbnz w3, #-12", enc_cbz(true, Size::W, 3, -12)),
        ("tbz x3, #45, #16", enc_tbz(false, 3, 45, 16)), ("tbnz w3, #3, #-16", enc_tbz(true, 3, 3, -16)),
        ("adr x16, #16", enc_adr(16, 16)), ("adrp x5, #0", enc_adrp(5)),
        ("b.lt #64", patch_branch(enc_bcond(Cond::Lt, 0), 64).unwrap()), ("tbz w5, #7, #-32", patch_branch(enc_tbz(false, 5, 7, 0), -32).unwrap()),
        ("cbz x5, #4096", patch_branch(enc_cbz(false, Size::X, 5, 0), 4096).unwrap()), ("b #-1048576", patch_branch(enc_b(0), -1048576).unwrap()),
    ] { c(asm, w); }
    assert!(fp_imm8(0.1f64.to_bits(), FSize::D).is_none() && fp_imm8(0, FSize::D).is_none());
    for (imm, w) in [(0xffu64, 32u32), (0xff00, 32), (0x5555555555555555, 64), (0xfffffffffffffff0, 64), (0x8000000000000000, 64), (1 << 8, 32), (0x0f0f0f0f, 32), (0x7fffffff, 32), (0xffff_0000_0000_ffff, 64)] {
        let bits = logical_imm(imm, w).unwrap_or_else(|| panic!("{imm:#x} not encodable"));
        let r = if w == 64 { "x" } else { "w" };
        for (op, s, d, n) in [(And, "and", 1, 2), (Orr, "orr", 1, 31), (Eor, "eor", 1, 2), (Ands, "tst", 31, 2)] {
            let asm = if d == 31 { format!("{s} {r}2, #{imm:#x}") } else if n == 31 { format!("{s} {r}1, {r}zr, #{imm:#x}") } else { format!("{s} {r}1, {r}2, #{imm:#x}") };
            c(&asm, enc_logic_imm(op, Size::from_bits(w), d, n, bits));
        }
    }
    assert!(logical_imm(0, 64).is_none() && logical_imm(u64::MAX, 64).is_none() && logical_imm(0x1234, 64).is_none());
    // NEON
    {
        use VecOp3 as O3;
        let arr = ["16b", "8h", "4s", "2d"];
        for sz in 0..4u8 {
            let (t, tl, lanes, lb, gr) = (arr[sz as usize], ["b", "h", "s", "d"][sz as usize], 16usize >> sz, 8u8 << sz, if sz == 3 { "x" } else { "w" });
            for (o, n, m) in [
                (O3::Add, "add", 3), (O3::Sub, "sub", 30), (O3::Addp, "addp", 3), (O3::Cmeq, "cmeq", 3), (O3::Cmgt, "cmgt", 3), (O3::Cmge, "cmge", 3),
                (O3::Cmhi, "cmhi", 3), (O3::Cmhs, "cmhs", 3), (O3::Cmtst, "cmtst", 3), (O3::Sshl, "sshl", 3), (O3::Ushl, "ushl", 3),
                (O3::Zip1, "zip1", 3), (O3::Zip2, "zip2", 3), (O3::Uzp1, "uzp1", 3), (O3::Uzp2, "uzp2", 3), (O3::Trn1, "trn1", 3), (O3::Trn2, "trn2", 3),
            ] { c(&format!("{n} v1.{t}, v2.{t}, v{m}.{t}"), enc_vec_rrr(o, sz, 1, 2, m)); }
            c(&format!("neg v1.{t}, v2.{t}"), enc_vec_rr(VecOp2::Neg, sz, 1, 2));
            c(&format!("abs v31.{t}, v30.{t}"), enc_vec_rr(VecOp2::Abs, sz, 31, 30));
            for (o, n) in [(VecOp2::Cmeq0, "cmeq"), (VecOp2::Cmgt0, "cmgt"), (VecOp2::Cmge0, "cmge"), (VecOp2::Cmlt0, "cmlt"), (VecOp2::Cmle0, "cmle")] { c(&format!("{n} v1.{t}, v2.{t}, #0"), enc_vec_rr(o, sz, 1, 2)); }
            for (op, n, amt) in [(VecShiftOp::Shl, "shl", lb - 1), (VecShiftOp::Shl, "shl", 1), (VecShiftOp::Ushr, "ushr", lb), (VecShiftOp::Sshr, "sshr", 1), (VecShiftOp::Sshr, "sshr", lb - 1)] { c(&format!("{n} v1.{t}, v2.{t}, #{amt}"), enc_vec_shift_imm(op, sz, 1, 2, amt)); }
            for (signed, n) in [(false, "usra"), (true, "ssra")] { for amt in [1, lb] { c(&format!("{n} v1.{t}, v2.{t}, #{amt}"), enc_vec_shift_acc(signed, sz, 1, 2, amt)); } }
            for (asm, w) in [
                (format!("dup v1.{t}, v2.{tl}[{}]", lanes - 1), enc_dup_elem(sz, 1, 2, (lanes - 1) as u8, false)),
                (format!("mov {tl}1, v2.{tl}[{}]", lanes - 1), enc_dup_elem(sz, 1, 2, (lanes - 1) as u8, true)),
                (format!("dup v1.{t}, {gr}2"), enc_dup_gpr(sz, 1, 2)),
                (format!("umov {gr}1, v2.{tl}[{}]", lanes - 1), enc_umov(sz, 1, 2, (lanes - 1) as u8)),
                (format!("mov v1.{tl}[{}], {gr}2", lanes - 1), enc_ins_gpr(sz, 1, 2, (lanes - 1) as u8)),
                (format!("mov v1.{tl}[1], v2.{tl}[0]"), enc_ins_elem(sz, 1, 2, 1, 0)),
                (format!("mov v1.{tl}[0], v2.{tl}[{}]", lanes - 1), enc_ins_elem(sz, 1, 2, 0, (lanes - 1) as u8)),
                (format!("ld1r {{v1.{t}}}, [x2]"), enc_ld1r(sz, 1, 2)),
            ] { c(&asm, w); }
            if sz < 3 {
                for (o, n, d, m) in [(O3::Mul, "mul", 1, 3), (O3::Smin, "smin", 1, 3), (O3::Smax, "smax", 1, 3), (O3::Umin, "umin", 1, 3), (O3::Umax, "umax", 1, 3), (O3::Smaxp, "smaxp", 1, 3), (O3::Sminp, "sminp", 1, 3), (O3::Umaxp, "umaxp", 1, 30), (O3::Uminp, "uminp", 31, 3)] { c(&format!("{n} v{d}.{t}, v2.{t}, v{m}.{t}"), enc_vec_rrr(o, sz, d, 2, m)); }
                for (o, n) in [(VecRedOp::Addv, "addv"), (VecRedOp::Sminv, "sminv"), (VecRedOp::Smaxv, "smaxv"), (VecRedOp::Uminv, "uminv"), (VecRedOp::Umaxv, "umaxv")] { c(&format!("{n} {tl}1, v2.{t}"), enc_vec_reduce(o, sz, 1, 2)); }
                let (h, w) = (["8b", "4h", "2s"][sz as usize], arr[sz as usize + 1]);
                for (signed, s) in [(false, "u"), (true, "s")] {
                    for (asm, enc) in [(format!("{s}mull v1.{w}, v2.{h}, v3.{h}"), enc_vec_mull(signed, sz, false, 1, 2, 3)), (format!("{s}mull2 v31.{w}, v2.{t}, v30.{t}"), enc_vec_mull(signed, sz, true, 31, 2, 30)), (format!("{s}mlal v1.{w}, v2.{h}, v3.{h}"), enc_vec_mlal(signed, sz, false, 1, 2, 3)), (format!("{s}mlal2 v31.{w}, v2.{t}, v30.{t}"), enc_vec_mlal(signed, sz, true, 31, 2, 30)), (format!("{s}adalp v1.{w}, v30.{t}"), enc_vec_adalp(signed, sz, 1, 30))] { c(&asm, enc); }
                }
                for (asm, enc) in [(format!("rev64 v1.{t}, v2.{t}"), enc_vec_rr(VecOp2::Rev64, sz, 1, 2)), (format!("urhadd v1.{t}, v2.{t}, v3.{t}"), enc_vec_rrr(O3::Urhadd, sz, 1, 2, 3)), (format!("uaddlp v1.{w}, v2.{t}"), enc_vec_rr(VecOp2::Uaddlp, sz, 1, 2)), (format!("saddlp v31.{w}, v2.{t}"), enc_vec_rr(VecOp2::Saddlp, sz, 31, 2)), (format!("xtn v1.{h}, v30.{w}"), enc_vec_rr(VecOp2::Xtn, sz, 1, 30))] { c(&asm, enc); }
            }
            if sz < 2 { c(&format!("rev32 v1.{t}, v2.{t}"), enc_vec_rr(VecOp2::Rev32, sz, 1, 2)); }
        }
        for (asm, w) in [
            ("rev16 v1.16b, v2.16b", enc_vec_rr(VecOp2::Rev16, 0, 1, 2)), ("rbit v1.16b, v2.16b", enc_vec_rr(VecOp2::Rbit, 0, 1, 2)), ("rbit v31.16b, v30.16b", enc_vec_rr(VecOp2::Rbit, 0, 31, 30)),
            ("orr v31.4s, #0x5a, lsl #16", enc_vec_modimm(31, 0, 5, 0x5a)), ("bic v31.8h, #0x5a, lsl #8", enc_vec_modimm(31, 1, 11, 0x5a)),
            ("udot v1.4s, v2.16b, v3.16b", enc_vec_dot(false, 1, 2, 3)), ("sdot v31.4s, v2.16b, v30.16b", enc_vec_dot(true, 31, 2, 30)),
            ("mla v1.16b, v2.16b, v3.16b", enc_mla(false, 0, 1, 2, 3)), ("mla v1.4s, v2.4s, v3.4s", enc_mla(false, 2, 1, 2, 3)), ("mls v1.8h, v2.8h, v31.8h", enc_mla(true, 1, 1, 2, 31)),
            ("ldp q1, q2, [x3, #-1024]", enc_pair(true, true, 4, 2, 1, 2, 3, -1024)), ("stp q1, q2, [sp, #1008]", enc_pair(false, true, 4, 2, 1, 2, 31, 1008)),
            ("ldp x1, x2, [x1, #504]", enc_ldp_stp(true, false, 2, 1, 2, 1, 504)), ("ldp s8, s7, [x11, #16]", enc_ldp_stp_32(true, true, 8, 7, 11, 16)),
            ("stp s3, s31, [sp, #-256]", enc_ldp_stp_32(false, true, 3, 31, 31, -256)), ("ldp w8, w7, [x11, #16]", enc_ldp_stp_32(true, false, 8, 7, 11, 16)),
            ("ldp w1, w2, [x1, #252]", enc_ldp_stp_32(true, false, 1, 2, 1, 252)), ("stp w3, wzr, [sp, #-256]", enc_ldp_stp_32(false, false, 3, 31, 31, -256)),
            ("stp d1, d2, [x3, #-512]", enc_ldp_stp(false, true, 2, 1, 2, 3, -512)), ("ldp d30, d31, [x29, #16]", enc_ldp_stp(true, true, 2, 30, 31, 29, 16)),
            ("and v1.16b, v2.16b, v3.16b", enc_vec_rrr(O3::And, 0, 1, 2, 3)), ("orr v1.16b, v2.16b, v3.16b", enc_vec_rrr(O3::Orr, 0, 1, 2, 3)),
            ("eor v1.16b, v2.16b, v3.16b", enc_vec_rrr(O3::Eor, 0, 1, 2, 3)), ("bic v1.16b, v2.16b, v3.16b", enc_vec_rrr(O3::Bic, 0, 1, 2, 3)),
            ("orn v1.16b, v2.16b, v3.16b", enc_vec_rrr(O3::Orn, 0, 1, 2, 3)), ("tbl v1.16b, {v2.16b}, v3.16b", enc_vec_rrr(O3::Tbl, 0, 1, 2, 3)),
            ("tbx v1.16b, {v2.16b}, v3.16b", enc_tbx(1, 2, 3)), ("bsl v1.16b, v2.16b, v3.16b", enc_bsl_family(1, 1, 2, 3)),
            ("bit v1.16b, v2.16b, v3.16b", enc_bsl_family(2, 1, 2, 3)), ("bif v1.16b, v2.16b, v3.16b", enc_bsl_family(3, 1, 2, 3)),
            ("mvn v1.16b, v2.16b", enc_vec_rr(VecOp2::Not, 0, 1, 2)), ("cnt v1.16b, v2.16b", enc_vec_rr(VecOp2::Cnt, 0, 1, 2)),
            ("ext v1.16b, v2.16b, v3.16b, #3", enc_vec_ext(1, 2, 3, 3)), ("ext v1.16b, v2.16b, v3.16b, #15", enc_vec_ext(1, 2, 3, 15)),
            ("addp d1, v2.2d", enc_vec_reduce(VecRedOp::Addp, 3, 1, 2)), ("faddp s1, v2.2s", enc_vec_reduce(VecRedOp::Faddp, 2, 1, 2)),
            ("faddp d1, v2.2d", enc_vec_reduce(VecRedOp::Faddp, 3, 1, 2)), ("fminnmp d1, v2.2d", enc_vec_reduce(VecRedOp::Fminnmp, 3, 1, 2)),
            ("fmaxnmp d1, v2.2d", enc_vec_reduce(VecRedOp::Fmaxnmp, 3, 1, 2)), ("fminnmv s1, v2.4s", enc_vec_reduce(VecRedOp::Fminnmv, 2, 1, 2)),
            ("fmaxnmv s1, v2.4s", enc_vec_reduce(VecRedOp::Fmaxnmv, 2, 1, 2)), ("ldr q5, #-8", enc_ldr_fp_literal(4, 5, -8)),
            ("ldr d5, #64", enc_ldr_fp_literal(3, 5, 64)), ("ldr s31, #-1048576", enc_ldr_fp_literal(2, 31, -1048576)), ("ldr q5, #4096", enc_ldr_fp_literal(4, 5, 4096)),
        ] { c(asm, w); }
        for sz in [2u8, 3] {
            let t = if sz == 3 { "2d" } else { "4s" };
            for (o, n) in [(O3::Fadd, "fadd"), (O3::Fsub, "fsub"), (O3::Fmul, "fmul"), (O3::Fdiv, "fdiv"), (O3::Fminnm, "fminnm"), (O3::Fmaxnm, "fmaxnm"), (O3::Fcmeq, "fcmeq"), (O3::Fcmgt, "fcmgt"), (O3::Fcmge, "fcmge"), (O3::Faddp, "faddp")] { c(&format!("{n} v1.{t}, v2.{t}, v3.{t}"), enc_vec_rrr(o, sz, 1, 2, 3)); }
            for (o, n) in [(VecOp2::Fneg, "fneg"), (VecOp2::Fabs, "fabs"), (VecOp2::Fsqrt, "fsqrt"), (VecOp2::Frintn, "frintn"), (VecOp2::Frintm, "frintm"), (VecOp2::Frintp, "frintp"), (VecOp2::Frintz, "frintz"), (VecOp2::Frinta, "frinta"), (VecOp2::Scvtf, "scvtf"), (VecOp2::Ucvtf, "ucvtf"), (VecOp2::Fcvtzs, "fcvtzs"), (VecOp2::Fcvtzu, "fcvtzu")] { c(&format!("{n} v1.{t}, v2.{t}"), enc_vec_rr(o, sz, 1, 2)); }
            for (o, n) in [(VecOp2::Fcmeq0, "fcmeq"), (VecOp2::Fcmgt0, "fcmgt"), (VecOp2::Fcmge0, "fcmge"), (VecOp2::Fcmlt0, "fcmlt"), (VecOp2::Fcmle0, "fcmle")] { c(&format!("{n} v1.{t}, v2.{t}, #0.0"), enc_vec_rr(o, sz, 1, 2)); }
        }
        let sp = |lb: u32, x: u128| (0..128 / lb).fold(0u128, |a, i| a | (x << (i * lb)));
        let mi = |bits: u128| { let (op, cmode, imm) = vec_modimm(bits).unwrap(); enc_vec_modimm(7, op, cmode, imm) };
        for (asm, bits) in [
            ("movi v7.2d, #0", 0), ("movi v7.2d, #0xffffffffffffffff", u128::MAX),
            ("movi v7.2d, #0xff00ff0000ff00ff", sp(64, 0xff00ff0000ff00ff)), ("movi v7.16b, #0xa5", sp(8, 0xa5)),
            ("movi v7.4s, #0x12", sp(32, 0x12)), ("movi v7.4s, #0x12, lsl #8", sp(32, 0x1200)),
            ("movi v7.4s, #0x12, lsl #16", sp(32, 0x12_0000)), ("movi v7.4s, #0x80, lsl #24", sp(32, 0x8000_0000)),
            ("mvni v7.4s, #0x80, lsl #24", sp(32, 0x7fff_ffff)), ("mvni v7.4s, #0x3", sp(32, 0xffff_fffc)),
            ("movi v7.4s, #0x12, msl #8", sp(32, 0x12ff)), ("movi v7.4s, #0x12, msl #16", sp(32, 0x12_ffff)),
            ("mvni v7.4s, #0x12, msl #8", sp(32, !0x12ffu32 as u128)),
            ("movi v7.8h, #0x34", sp(16, 0x34)), ("movi v7.8h, #0x34, lsl #8", sp(16, 0x3400)), ("mvni v7.8h, #0x34", sp(16, 0xffcb)),
            ("fmov v7.4s, #1.0", sp(32, 1.0f32.to_bits() as u128)), ("fmov v7.4s, #-3.0", sp(32, (-3.0f32).to_bits() as u128)),
            ("fmov v7.2d, #2.5", sp(64, 2.5f64.to_bits() as u128)),
        ] { c(asm, mi(bits)); }
        assert!(vec_modimm(sp(32, 0x1234_5678)).is_none() && vec_modimm(1).is_none());
    }
    // Atomics
    let (al, a, l, rx) = (
        Ordering { acquire: true, release: true }, Ordering { acquire: true, release: false },
        Ordering { acquire: false, release: true }, Ordering { acquire: false, release: false },
    );
    for (asm, w) in [
        ("ldaddal x1, x2, [x3]", enc_lse(AtomicOp::Add, 3, al, 1, 2, 3)), ("ldaddab w1, w2, [x3]", enc_lse(AtomicOp::Add, 0, a, 1, 2, 3)),
        ("ldclrlh w1, w2, [x3]", enc_lse(AtomicOp::Clr, 1, l, 1, 2, 3)), ("ldeor w1, w2, [x3]", enc_lse(AtomicOp::Eor, 2, rx, 1, 2, 3)),
        ("ldsetal x1, x2, [x3]", enc_lse(AtomicOp::Set, 3, al, 1, 2, 3)), ("ldsmaxal x1, x2, [x3]", enc_lse(AtomicOp::Smax, 3, al, 1, 2, 3)),
        ("ldsminb w1, w2, [x3]", enc_lse(AtomicOp::Smin, 0, rx, 1, 2, 3)), ("ldumaxa w1, w2, [x3]", enc_lse(AtomicOp::Umax, 2, a, 1, 2, 3)),
        ("lduminalh w1, w2, [x3]", enc_lse(AtomicOp::Umin, 1, al, 1, 2, 3)), ("swpal x1, x2, [x3]", enc_lse(AtomicOp::Swp, 3, al, 1, 2, 3)),
        ("swpb w1, w2, [x3]", enc_lse(AtomicOp::Swp, 0, rx, 1, 2, 3)),
        ("casal x16, x2, [x3]", enc_cas(3, al, 16, 2, 3)), ("casa w16, w2, [x3]", enc_cas(2, a, 16, 2, 3)),
        ("caslb w16, w2, [x3]", enc_cas(0, l, 16, 2, 3)), ("cash w16, w2, [x3]", enc_cas(1, rx, 16, 2, 3)),
        ("ldar x1, [x2]", enc_ldar(3, 1, 2)), ("ldarb w1, [x2]", enc_ldar(0, 1, 2)), ("ldarh w1, [x2]", enc_ldar(1, 1, 2)),
        ("stlr w1, [x2]", enc_stlr(2, 1, 2)), ("stlrb w1, [x2]", enc_stlr(0, 1, 2)),
        ("dmb ish", DMB_ISH), ("dmb ishld", DMB_ISHLD),
    ] { c(asm, w); }
    for (asm, val, sz) in [
        ("mov x7, #0", 0u64, Size::X), ("mov x7, #-1", u64::MAX, Size::X), ("mov w7, #-1", 0xffff_ffff, Size::W),
        ("mov x7, #0x12340000", 0x1234_0000, Size::X), ("mov x7, #-2", (-2i64) as u64, Size::X),
        ("mov x7, #0x5555555555555555", 0x5555_5555_5555_5555, Size::X),
        ("movn w7, #0x1234", 0xffff_edcb, Size::X), ("movn w7, #0x1234, lsl #16", 0xedcb_ffff, Size::X),
        ("orr w7, wzr, #0x55555555", 0x5555_5555, Size::X),
        ("movz x7, #0x5678\nmovk x7, #0x1234, lsl #16", 0x1234_5678, Size::X),
        ("movn x7, #0xa987\nmovk x7, #0xedcc, lsl #16", 0xffff_ffff_edcc_5678, Size::X),
        ("movz x7, #0xdef0\nmovk x7, #0x9abc, lsl #16\nmovk x7, #0x5678, lsl #32\nmovk x7, #0x1234, lsl #48", 0x1234_5678_9abc_def0, Size::X),
        ("mov x7, #0xfefefefefefefefe\nmovk x7, #0xfeff", 0xfefe_fefe_fefe_feff, Size::X),
        ("mov x7, #0xdfdfdfdfdfdfdfdf\nmovk x7, #0xdfe0", 0xdfdf_dfdf_dfdf_dfe0, Size::X),
        ("mov x7, #0x3333333333333333\nmovk x7, #0x1234, lsl #32", 0x3333_1234_3333_3333, Size::X),
        ("mov x7, #0x4444444444444444\norr x7, x7, #0x1818181818181818", 0x5c5c_5c5c_5c5c_5c5c, Size::X),
    ] {
        let mut w = Vec::new();
        materialize_const(7, val, sz, |x| w.push(x));
        v.push((asm.to_string(), w));
    }
    v
}

#[test]
fn encodings_match_assembler() {
    assert_eq!(enc_vec_rr(VecOp2::Rbit, 0, 1, 2), 0x6E60_5841);
    assert_eq!(enc_vec_rr(VecOp2::Rbit, 0, 31, 30), 0x6E60_5BDF);
    let cases = cases();
    let asm = format!(".text\n{}\n", cases.iter().map(|(a, _)| a.as_str()).collect::<Vec<_>>().join("\n"));
    let Some(ws) = assemble(&asm) else { return };
    let (mut k, mut bad) = (0, Vec::new());
    for (a, ours) in &cases {
        if &ws[k..k + ours.len()] != &ours[..] { bad.push(format!("{a}: ours {ours:08x?} assembler {:08x?}", &ws[k..k + ours.len()])); }
        k += ours.len();
    }
    assert_eq!(k, ws.len());
    assert!(bad.is_empty(), "{} mismatches:\n{}", bad.len(), bad.join("\n"));
}

#[test]
fn logical_imm_and_materialize_const_roundtrip() {
    fn decode(n: u32, immr: u32, imms: u32, reg: u32) -> Option<u64> {
        let x = (n << 6) | (!imms & 0x3f);
        if x < 2 { return None; }
        let esize = 1u32 << (31 - x.leading_zeros());
        let (s, r) = (imms & (esize - 1), immr & (esize - 1));
        if s == esize - 1 { return None; }
        let welem: u64 = (1u64 << (s + 1)) - 1;
        let elem = if esize == 64 { welem.rotate_right(r) } else { ((welem >> r) | (welem << (esize - r))) & ((1u64 << esize) - 1) };
        Some((0..reg).step_by(esize as usize).fold(0, |v, i| v | elem << i))
    }
    for reg in [32u32, 64] {
        for n in 0..(if reg == 64 { 2 } else { 1 }) {
            for immr in 0..64 {
                for imms in 0..64 {
                    if let Some(val) = decode(n, immr, imms, reg) {
                        let enc = logical_imm(val, reg).unwrap_or_else(|| panic!("{val:#x}/{reg}"));
                        assert_eq!(decode((enc >> 12) as u32, ((enc >> 6) & 63) as u32, (enc & 63) as u32, reg), Some(val));
                    }
                }
            }
        }
    }
    let run = |ws: &[u32]| {
        let mut x = 0xdead_beef_dead_beefu64;
        for &w in ws {
            assert_eq!(w & 31, 7);
            if (w >> 23) & 0x3f == 0b100101 {
                let (opc, hw, imm) = ((w >> 29) & 3, (w >> 21) & 3, ((w >> 5) & 0xffff) as u64);
                x = match opc { 0 => !(imm << (16 * hw)), 2 => imm << (16 * hw), 3 => (x & !(0xffffu64 << (16 * hw))) | imm << (16 * hw), _ => panic!("{w:#x}") };
            } else {
                assert_eq!(((w >> 23) & 0x3f, (w >> 29) & 3), (0b100100, 1), "{w:#x}");
                let m = decode((w >> 22) & 1, (w >> 16) & 63, (w >> 10) & 63, 64).unwrap();
                x = if (w >> 5) & 31 == 31 { m } else { assert_eq!((w >> 5) & 31, 7); x | m };
            }
            if w >> 31 == 0 { x &= u32::MAX as u64; }
        }
        x
    };
    let mut vals: Vec<u64> = vec![0, 1, u64::MAX, 0x5c5c_5c5c_5c5c_5c5c, 0xfefe_fefe_fefe_feff, 0xdfdf_dfdf_dfdf_dfe0, 0x0101_0101_0101_0101, 0x8080_8080_8080_8080];
    for b in 0..=255u64 {
        vals.extend([b * 0x0101_0101_0101_0101, (b * 0x0101_0101_0101_0101) ^ 0x1f, (b * 0x0001_0001_0001_0001) ^ (b << 40)]);
    }
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    for _ in 0..20000 {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        vals.extend([s, s & 0xffff_ffff, 0xffff_0000 | (s & 0xffff), s & 0xffff_0000_ffff_0000, ((s & 0xffff) * 0x0001_0001_0001_0001) ^ ((s >> 48) << 32)]);
    }
    for v in vals {
        let mut w = Vec::new();
        materialize_const(7, v, Size::X, |x| w.push(x));
        assert!(!w.is_empty() && w.len() <= 4 && run(&w) == v, "{v:#x}: {w:08x?}");
    }
    assert_eq!((const_cost(0x5c5c_5c5c_5c5c_5c5c, Size::X), const_cost(0xfefe_fefe_fefe_feff, Size::X), const_cost(0xdfdf_dfdf_dfdf_dfe0, Size::X)), (2, 2, 2));
}

#[test]
fn bitfields_crc_shifts_and_flags_codegen() {
    // Shifted low field -> UBFIZ
    for (arg_ty, narrow, k, width, single) in [
        ("i8", "v2 = uext.i64 v0", 56, 8, true), ("i16", "v2 = uext.i64 v0", 12, 16, true),
        ("i8", "v2 = sext.i64 v0", 12, 52, false), ("i64", "v1 = iconst.i64 31\n  v2 = band v1, v0", 3, 5, true),
        ("i64", "v1 = iconst.i64 247\n  v2 = band v0, v1", 12, 52, false),
    ] {
        let w = compile(&format!("func @pack({arg_ty}) -> i64 export {{\nblock0(v0: {arg_ty}):\n  {narrow}\n  v3 = iconst.i64 {k}\n  v4 = ishl v2, v3\n  return v4\n}}"));
        let field = enc_bfm(false, Size::X, 0, 0, 64 - k, width - 1);
        assert!(w.iter().any(|&x| x & !0x3ff == field) && (w.len() == 2) == single, "{w:08x?}");
    }
    // Masked shift -> UBFX
    for (mask, extract) in [(0xf0, true), (0xf3, true), (0xd0, false)] {
        let v = lower_dp(&format!("func @length(i64) -> i64 export {{\nblock0(v0: i64):\n  v1 = iconst.i64 {mask}\n  v2 = band v0, v1\n  v3 = iconst.i64 4\n  v4 = ushr v2, v3\n  return v4\n}}"));
        assert_eq!(v.iter().any(|i| matches!(i, MInst::Bfm { signed: false, sz: Size::X, immr: 4, imms: 7, .. })), extract);
    }
    // Sub + cmp share flags
    for (ty, sz) in [("i32", Size::W), ("i64", Size::X)] {
        for (l, r, fuse) in [("v0", "v1", true), ("v1", "v0", false), ("v2", "v1", false)] {
            let w = compile(&format!("func @diff({ty}, {ty}) -> {ty} export {{\nblock0(v0: {ty}, v1: {ty}):\n  v2 = isub v0, v1\n  v3 = icmp ult {l}, {r}\n  v4 = select v3, v2, v1\n  return v4\n}}"));
            let subs = enc_alu_rrr(AluOp::Subs, sz, 0, 0, 0);
            assert_eq!(w.iter().any(|&x| x & !REGS3 == subs && x & 31 != 31), fuse, "{ty} {l} {r}: {w:08x?}");
        }
    }
    // Eight reflected CRC steps -> CRC32B/CRC32CB on Apple Silicon
    for (poly, op) in [(0xedb8_8320u32, AluOp::Crc32b), (0x82f6_3b78, AluOp::Crc32cb)] {
        for (triple, wrong_bit, expect_crc, byte) in [(DARWIN, false, true, false), (DARWIN, false, true, true), (DARWIN, true, false, false), (LINUX, false, false, false)] {
            let (args, params) = if byte { ("i32, i8", "v0: i32, v43: i8") } else { ("i32", "v0: i32") };
            let mut ir = format!("func @update({args}) -> i32 export {{\nblock0({params}):\n  v1 = iconst.i32 1\n  v2 = iconst.i32 {poly}\n");
            let mut state = if byte { ir += "  v44 = uext.i32 v43\n  v45 = bxor v0, v44\n"; 45 } else { 0 };
            let mut bit_src = state;
            for i in 0..8 {
                let s = 3 + i * 5;
                if wrong_bit && i == 4 { bit_src = 0; }
                writeln!(ir, "  v{s} = ushr v{state}, v1\n  v{} = band v{bit_src}, v1\n  v{} = ineg.i32 v{}\n  v{} = band v2, v{}\n  v{} = bxor v{s}, v{}", s + 1, s + 2, s + 1, s + 3, s + 2, s + 4, s + 3).unwrap();
                state = s + 4;
                bit_src = if i % 2 == 0 { state } else { s };
            }
            writeln!(ir, "  return v{state}\n}}").unwrap();
            let w = words(&compile_cf(triple, &ir, "update"));
            let crc = enc_alu_rrr(op, Size::W, 0, 0, if byte { 1 } else { 31 });
            assert_eq!(count(&w, |x| x & !0x3ff == crc), usize::from(expect_crc), "{triple} wrong_bit={wrong_bit}");
            if expect_crc { assert_eq!(w.len(), 2); }
        }
    }
    // Negated scaled index -> shifted sub/add
    for (ty, sz) in [("i32", Size::W), ("i64", Size::X)] {
        for (op, code) in [("iadd", AluOp::Sub), ("isub", AluOp::Add)] {
            for k in [0, 1, 3, if ty == "i32" { 31 } else { 63 }] {
                let w = compile(&format!("func @index({ty}, {ty}) -> {ty} export {{\nblock0(v0: {ty}, v1: {ty}):\n  v2 = ineg.{ty} v1\n  v3 = iconst.{ty} {k}\n  v4 = ishl v2, v3\n  v5 = {op} v0, v4\n  return v5\n}}"));
                assert_eq!((w.len(), w[0] & !REGS3), (2, enc_alu_rrr_shift(code, sz, 0, 0, 0, ShiftOp::Lsl, k as u8)));
            }
        }
    }
    // LSE CAS result register reuse & 256B inline memcpy & shift-discards-ext
    for (exp, new, addr, insns) in [(0, 1, 2, 2), (1, 0, 2, 4), (1, 2, 0, 4)] {
        assert_eq!(compile(&format!("func @swap(i64, i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64, v2: i64):\n  old = atomic_cas.i64 acqrel v{addr}, v{exp}, v{new}\n  return old\n}}")).len(), insns);
    }
    assert!(compile_cf(DARWIN, "func @copy(i64, i64) export {\nblock0(dst: i64, src: i64):\n  bytes = iconst.i64 256\n  memcpy dst, src, bytes\n  return\n}", "copy").relocs.is_empty());
    for ext in ["uext", "sext"] {
        for tail in ["  return shifted", "  result = bor y, shifted\n  return result"] {
            assert_eq!(compile(&format!("func @pack(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  low = trunc.i32 x\n  wide = {ext}.i64 low\n  amount = iconst.i64 32\n  shifted = ishl wide, amount\n{tail}\n}}")).len(), 2);
        }
    }
    // Zero-ext elision on word select/min/max, loop params, index reuse, low-half splat
    for op in ["select flag, a, b", "smin a, b", "umax a, b"] {
        let w = compile(&format!("func @choose(i32, i32, i8) -> i64 export {{\nblock0(a: i32, b: i32, flag: i8):\n  chosen = {op}\n  wide = uext.i64 chosen\n  return wide\n}}"));
        assert_eq!(count(&w, |x| x & 0xffe0_ffe0 == 0x2a00_03e0), 0, "{op}: {w:08x?}");
    }
    let w = compile("func @count(i64, i32) -> i64 export {\nblock0(p: i64, limit: i32):\n  seed = load.i32 p\n  jump block1(seed)\nblock1(n: i32):\n  one = iconst.i32 1\n  next = iadd n, one\n  more = icmp ult next, limit\n  brif more, block1(next), block2(n)\nblock2(result: i32):\n  wide = uext.i64 result\n  return wide\n}");
    assert_eq!(count(&w, |x| x & 0xffe0_ffe0 == 0x2a00_03e0), 0, "{w:08x?}");
    let w = compile("func @equal_words(i64, i64, i64) -> i8 export {\nblock0(a: i64, b: i64, n: i64):\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  shift = iconst.i64 3\n  jump block1(zero)\nblock1(i: i64):\n  more = icmp ult i, n\n  brif more, block2, block3\nblock2:\n  next = iadd i, one\n  offset = ishl i, shift\n  ap = iadd a, offset\n  bp = iadd b, offset\n  av = load.i64 ap\n  bv = load.i64 bp\n  same = icmp eq av, bv\n  brif same, block1(next), block4\nblock3:\n  yes = iconst.i8 1\n  return yes\nblock4:\n  no = iconst.i8 0\n  return no\n}");
    assert_eq!(count(&w, |x| x & 0xffe0_ffe0 == 0xaa00_03e0), 0, "{w:08x?}");
    for (lane, len) in [(0, 2), (1, 4)] {
        assert_eq!(compile(&format!("func @compare(f64, v128) -> f64 export {{\nblock0(word: f64, mask: v128):\n  v = splat.f64x2 word\n  c = vicmp.i8x16 eq v, mask\n  r = extractlane.f64x2 c, {lane}\n  return r\n}}")).len(), len);
    }
}

const MANY_RETURNS: &str = "decl @observe(i64) -> i64 import\nfunc @pick(i64, i64, i64, i64) -> i64 export {\nblock0(x: i64, y: i64, z: i64, w: i64):\n  f1 = call @observe(x)\n  brif f1, block1, block2\nblock1:\n  r1 = iadd y, z\n  return r1\nblock2:\n  f2 = call @observe(y)\n  brif f2, block3, block4\nblock3:\n  r2 = isub z, w\n  return r2\nblock4:\n  f3 = call @observe(z)\n  brif f3, block5, block6\nblock5:\n  r3 = imul w, y\n  return r3\nblock6:\n  r4 = bxor y, w\n  return r4\n}";

fn restores(w: u32) -> bool { w & 0x3840_03e0 == 0x2840_03e0 || w & 0xffc0_03ff == 0xd100_03bf }

#[test]
fn epilogues_fallthrough_and_windows_unwind() {
    // Ordinary 2 returns keep 2 ret; cold return shares hot epilogue
    let choose = "decl @observe(i64) -> i64 import\nfunc @choose(i64, i64, i64, i64) -> i64 export {\nblock0(x: i64, y: i64, z: i64, w: i64):\n  flag = call @observe(x)\n  brif flag, block1, block2\nblock1:\n  a = iadd y, z\n  return a\nblock2:\n  b = iadd z, w\n  return b\n}";
    assert_eq!(count(&words(&compile_cf(DARWIN, choose, "choose")), |w| w == RET_WORD), 2);
    let cold_w = words(&compile_cf(DARWIN, &choose.replace("block2:\n", "block2: cold\n"), "choose"));
    assert_eq!(count(&cold_w, |w| w == RET_WORD), 1);
    assert!(cold_w.iter().rposition(|&w| is_b(w)).unwrap() > cold_w.iter().position(|&w| w == RET_WORD).unwrap());

    // Empty branch target keeps fallthrough exit (ret and trap, fast & opt)
    let empty_ir = "func @f(i32) export {\nblock0(p: i32):\n  brif p, block1, block2\nblock1:\n  return\nblock2:\n  brif p, block3, block4\nblock3:\n  jump block4\nblock4:\n  return\n}";
    for (src, exit) in [(empty_ir.to_string(), RET_WORD), (empty_ir.replace("return", "trap 1"), enc_brk(1))] {
        let m = forge_ir::parse::parse_module(&src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        for fast in [false, true] {
            assert_eq!(words(&compile_mod(&m, DARWIN, None, fast).unwrap()), [enc_cbz(false, Size::W, 0, 8), exit, exit]);
        }
    }

    // Many hot returns share one epilogue on Darwin & Linux
    for triple in [DARWIN, LINUX] {
        let w = words(&compile_cf(triple, MANY_RETURNS, "pick"));
        assert_eq!(count(&w, |x| x == RET_WORD), 1, "{triple}");
        let ret = w.iter().position(|&x| x == RET_WORD).unwrap();
        let mut start = ret;
        while start > 0 && restores(w[start - 1]) { start -= 1; }
        assert!(ret - start >= 2);
        let into = w.iter().enumerate().filter(|&(i, &x)| {
            let target = i as i64 + ((x << 6) as i32 >> 6) as i64;
            is_b(x) && (start as i64 - 4..=start as i64).contains(&target)
        }).count();
        assert_eq!(into, 3, "{triple}: {w:08x?}");
    }

    // Windows ARM64 unwind epilogues stay exact
    let cf = compile_cf(WIN_ARM64, MANY_RETURNS, "pick");
    let w = words(&cf);
    let UnwindInfo::WindowsArm64 { epilogues, .. } = &cf.unwind else { panic!("{:?}", cf.unwind) };
    let mut ends: Vec<usize> = epilogues.iter().map(|&start| {
        assert_eq!(start % 4, 0);
        let s = start as usize / 4;
        let r = s + w[s..].iter().position(|&x| x == RET_WORD).expect("epilogue without ret");
        assert!(r > s && w[s..r].iter().all(|&x| restores(x)));
        r
    }).collect();
    ends.sort_unstable();
    let rets: Vec<usize> = w.iter().enumerate().filter(|&(_, &x)| x == RET_WORD).map(|(i, _)| i).collect();
    assert_eq!((ends, rets.len()), (rets, 1));
}

#[test]
fn indexed_addressing_large_offsets_and_constants() {
    let src = "func @lookup(i64, i64) -> i64 export {\nblock0(i: i64, j: i64):\n  three = iconst.i64 3\n  x = ishl i, three\n  base = iconst.i64 70373039144960\n  p = iadd x, base\n  a = load.i64 p\n  y = ishl j, three\n  field = iconst.i64 70373039144984\n  q = iadd field, y\n  store a, q-8\n  return a\n}";
    for triple in TARGETS {
        let w = |s: &str| words(&compile_cf(triple, s, "lookup"));
        let code = w(src);
        let bases: Vec<_> = code.iter().filter(|&&x| x & !31 == 0xd2c8_0020).collect();
        assert_eq!(bases.len(), 1, "{triple}: {code:08x?}");
        let rn = (bases[0] & 31) << 5;
        assert!(code.iter().any(|&x| x & 0xffe0_ffe0 == 0xf860_7800 | rn));
        let add = code.iter().find(|&&x| x & 0xffe0_ffe0 == 0x8b00_0c00 | rn).unwrap();
        assert!(code.iter().any(|&x| x & !31 == 0xf900_0800 | ((add & 31) << 5)));
        assert!(w(&src.replace("return a", "z = bxor a, x\n  return z")).iter().any(|&x| x & 0xffe0_fc00 == 0xf860_7800));
        let call = format!("decl @observe(i64) import\n{}", src.replace("  y = ", "  call @observe(a)\n  y = "));
        assert_eq!(count(&w(&call), |x| x & !31 == 0xd2c8_0020), 2);
        for other in [src.replace("return a", "return p"), src.replace("iconst.i64 3\n", "iconst.i64 2\n"), src.replace("70373039144960", "4096")] {
            assert!(!w(&other).iter().any(|&x| x & 0xffe0_fc00 == 0xf860_7800));
        }
    }
    // Wide indexed displacement limits
    let load = |base: i64, off: i32| compile(&format!("func @get(i64) -> i64 export {{\nblock0(i: i64):\n  k = iconst.i64 {base}\n  n = iconst.i64 3\n  x = ishl i, n\n  p = iadd k, x\n  a = load.i64 volatile p{off:+}\n  return a\n}}"));
    let base = 0x4001_0000_0000;
    for (off, word, mask) in [(255, 0xf84f_f000u32, 0xffff_fc00u32), (256, 0xf940_8000, 0xffff_fc00), (257, 0xf860_7800, 0xffe0_fc00), (32760, 0xf97f_fc00, 0xffff_fc00), (32768, 0xf860_7800, 0xffe0_fc00)] {
        assert!(load(base, off).iter().any(|&x| x & mask == word), "{off}");
    }
    assert_eq!(load(i64::MAX, 1), load(i64::MIN, 0));
    assert_eq!(load(-base + 24, -8), load(-base, 16));

    // Large field offsets, large addends, nearby/branch-shared adjusted bases, literal pool
    for ty in ["i8", "i16", "i32", "i64", "f64"] {
        for off in [0x123458i64, -0x123458, 0x123003, 0x123ffe] {
            assert_eq!(compile(&format!("func @a(i64) -> {ty} export {{\nblock0(p: i64):\n  v = load.{ty} p{off:+}\n  return v\n}}")).len(), 3);
            assert_eq!(compile(&format!("func @a(i64, {ty}) export {{\nblock0(p: i64, v: {ty}):\n  store v, p{off:+}\n  return\n}}")).len(), 3);
        }
    }
    for ty in ["i32", "i64"] {
        for k in [0x123458i64, -0x123458] {
            for op in ["iadd", "isub"] {
                assert_eq!(compile(&format!("func @o({ty}) -> {ty} export {{\nblock0(p: {ty}):\n  k = iconst.{ty} {k}\n  r = {op} p, k\n  return r\n}}")).len(), 3);
            }
        }
    }
    assert_eq!(compile("func @fields(i64, i64, i64, i64, i64) -> i64, i64, i64, i64 export {\nblock0(x0: i64, x1: i64, x2: i64, x3: i64, p: i64):\n  a = load.i64 p+1191936\n  b = load.i64 p+1191944\n  c = load.i64 p+1191968\n  d = load.i64 p+1191976\n  return a, b, c, d\n}").len(), 4);
    let w = compile("func @fields(i64, i64) -> i64 export {\nblock0(p: i64, tag: i64):\n  a = load.i64 p+1191936\n  brif tag, block1, block2\nblock1:\n  b = load.i64 p+1191968\n  c = iadd a, b\n  return c\nblock2:\n  return a\n}");
    assert_eq!(count(&w, |x| x & 0xffc0_001f == 0x9140_0011), 1);

    let bits = 0x1234_5678_9abc_def0u64;
    let cf = compile_cf(DARWIN, &format!("func @c() -> i64 export {{\nblock0:\n  v = iconst.i64 {bits}\n  return v\n}}"), "c");
    let w0 = u32::from_le_bytes(cf.code[..4].try_into().unwrap());
    assert_eq!(w0 & 0xff00_0000, 0x5800_0000);
    let off = (((w0 >> 5) & 0x7ffff) * 4) as usize;
    assert_eq!(u64::from_le_bytes(cf.code[off..off + 8].try_into().unwrap()), bits);
    // 3-insn cost stays inline when single-use
    let w3 = compile(&format!("func @one() -> i64 export {{\nblock0:\n  v = iconst.i64 {}\n  return v\n}}", 0x0000_1234_5678_9abcu64));
    assert!(!w3.iter().any(|&x| x & 0xff00_0000 == 0x5800_0000) && w3.len() == 4);
}

#[test]
fn lowering_madd_flags_constants_bits_and_rotates() {
    // Successor multiply -> one madd
    let madd_rn_ra = |v: &[MInst]| v.iter().filter(|i| matches!(**i, MInst::AluRRRR { op: Alu3Op::Madd, rn, ra, .. } if rn == ra)).count();
    for body in ["  o = iconst.i32 1\n  t = iadd x, o\n  r = imul x, t\n  return r\n", "  o = iconst.i32 1\n  t = iadd o, y\n  r = imul t, x\n  return r\n"] {
        let v = lower_dp(&format!("func @f(i32, i32) -> i32 export {{\nblock0(x: i32, y: i32):\n{body}}}"));
        assert_eq!((madd_rn_ra(&v), v.iter().filter(|i| matches!(i, MInst::AluRRImm12 { .. })).count()), (1, 0));
    }
    assert_eq!(madd_rn_ra(&lower_dp("func @f(i32, i32) -> i32 export {\nblock0(x: i32, y: i32):\n  o = iconst.i32 1\n  t = iadd y, o\n  r0 = imul x, t\n  r = bxor r0, t\n  return r\n}")), 0);

    // Accumulate multiply + shift -> madd + shifted add
    let lower4 = |ty: &str, body: &str| lower_dp(&format!("func @f({ty}, {ty}, {ty}, {ty}) -> {ty} export {{\nblock0(acc: {ty}, a: {ty}, b: {ty}, x: {ty}):\n{body}}}"));
    for (ty, sz) in [("i64", Size::X), ("i32", Size::W)] {
        for (op, shift) in [("ushr", ShiftOp::Lsr), ("sshr", ShiftOp::Asr), ("ishl", ShiftOp::Lsl)] {
            let v = lower4(ty, &format!("  p = imul a, b\n  k = iconst.{ty} 11\n  s = {op} x, k\n  t = iadd p, s\n  r = iadd acc, t\n  return r\n"));
            let MInst::AluRRRR { rd, .. } = *v.iter().find(|i| matches!(i, MInst::AluRRRR { op: Alu3Op::Madd, sz: s, .. } if *s == sz)).unwrap() else { unreachable!() };
            assert!(v.iter().any(|i| matches!(*i, MInst::AluRRRShift { op: AluOp::Add, sz: s, rn, shift: sh, amt: 11, .. } if s == sz && rn == rd && sh == shift)));
            assert!(!v.iter().any(|i| matches!(*i, MInst::Bfm { rn, immr: 11, .. } if rn == rd)));
        }
    }
    assert!(!lower4("i64", "  p = imul a, b\n  k = iconst.i64 11\n  s = ushr x, k\n  t = iadd p, s\n  r = iadd acc, t\n  y = bxor t, s\n  return y\n").iter().any(|i| matches!(i, MInst::AluRRRShift { op: AluOp::Add, .. })));
    assert!(!lower4("i64", "  c = iconst.i64 24\n  p = imul a, c\n  k = iconst.i64 11\n  s = ushr x, k\n  t = iadd p, s\n  r = iadd acc, t\n  return r\n").iter().any(|i| matches!(i, MInst::AluRRRR { op: Alu3Op::Madd | Alu3Op::Msub, .. })));

    // Flags feeding selects, increments, carries & borrows without cset
    let lp = |params: &str, ret: &str, body: &str| {
        let tys = params.split(", ").map(|p| p.split(": ").nth(1).unwrap()).collect::<Vec<_>>().join(", ");
        lower_dp(&format!("func @f({tys}) -> {ret} export {{\nblock0({params}):\n{body}}}"))
    };
    let cnt = |v: &[MInst], p: &dyn Fn(&MInst) -> bool| v.iter().filter(|&i| p(i)).count();
    let cset = |i: &MInst| matches!(*i, MInst::CSel { op: CselOp::Csinc, rn, rm, .. } if rn == zr() && rm == zr());
    let cinc = |i: &MInst| matches!(*i, MInst::CSel { op: CselOp::Csinc, rn, rm, .. } if rn == rm && rn != zr());
    let csel_i = |i: &MInst| matches!(*i, MInst::CSel { op: CselOp::Csel, .. });
    let tst = |i: &MInst| matches!(*i, MInst::AluRRImmLogic { op: AluOp::Ands, rd, .. } if rd == zr());
    let cmp_i = |i: &MInst| matches!(*i, MInst::AluRRR { op: AluOp::Subs, rd, .. } if rd == zr());
    let arith = |op: AluOp| move |i: &MInst| matches!(*i, MInst::AluRRR { op: o, rd, .. } | MInst::AluRRImm12 { op: o, rd, .. } if o == op && rd != zr());
    let rrr = |op: AluOp| move |i: &MInst| matches!(*i, MInst::AluRRR { op: o, .. } if o == op);

    let v = lp("a: i64, b: i64, x: i64, n: i64", "i64", "  c = icmp slt a, b\n  s = select c, x, b\n  e = uext.i64 c\n  m = iadd n, e\n  r = bxor s, m\n  return r\n");
    assert_eq!((cnt(&v, &cset), cnt(&v, &cinc), cnt(&v, &csel_i), cnt(&v, &cmp_i)), (0, 1, 1, 2));
    let v = lp("a: i64, b: i64, x: i64", "i64", "  c = icmp ult a, b\n  s = select c, x, b\n  brif c, block1, block2\nblock1:\n  return s\nblock2:\n  k = iconst.i64 7\n  t = iadd s, k\n  return t\n");
    assert_eq!((cnt(&v, &cset), cnt(&v, &cmp_i)), (0, 2));
    assert!(v.iter().any(|i| matches!(i, MInst::CondBr { kind: CondBrKind::Cond(_), .. })));
    let v = lp("a: i64, b: i64, x: i64, n: i64", "i64", "  c = icmp slt a, b\n  s = select c, x, b\n  e = uext.i64 c\n  m = iadd n, e\n  r = bxor s, m\n  w = uext.i64 c\n  y = bxor r, w\n  return y\n");
    assert_eq!((cnt(&v, &cset), cnt(&v, &cinc)), (1, 0));
    let v = lp("a: i64, b: i64", "i64", "  v, f = usub_overflow a, b\n  z = iconst.i64 0\n  r = select f, z, v\n  return r\n");
    assert_eq!((cnt(&v, &cset), cnt(&v, &tst), cnt(&v, &arith(AluOp::Subs)), cnt(&v, &csel_i)), (0, 0, 1, 1));

    let carry = "  lo, c = uadd_overflow alo, blo\n  cx = uext.i64 c\n  t = iadd ahi, bhi\n  hi = iadd t, cx\n  r = bxor hi, lo\n  return r\n";
    let v = lp("alo: i64, ahi: i64, blo: i64, bhi: i64", "i64", carry);
    assert_eq!((cnt(&v, &cset), cnt(&v, &cinc), cnt(&v, &arith(AluOp::Add)), cnt(&v, &arith(AluOp::Adds)), cnt(&v, &rrr(AluOp::Adc))), (0, 0, 0, 1, 1));
    assert!(arith(AluOp::Adds)(&v[v.iter().position(|i| rrr(AluOp::Adc)(i)).unwrap() - 1]));
    let v = lp("alo: i64, ahi: i64, blo: i64, bhi: i64", "i64", &carry.replace("hi = iadd t, cx", "hi = iadd cx, t"));
    assert_eq!((cnt(&v, &cinc), cnt(&v, &rrr(AluOp::Adc))), (0, 1));
    let v = lp("alo: i64, ahi: i64, blo: i64, bhi: i64", "i64", &carry.replace("r = bxor hi, lo", "r0 = bxor hi, lo\n  r = bxor r0, t"));
    assert_eq!((cnt(&v, &cinc), cnt(&v, &rrr(AluOp::Adc)), cnt(&v, &arith(AluOp::Add))), (1, 0, 1));
    let v = lp("alo: i64, ahi: i64, blo: i64, bhi: i64, k: i64", "i64", "  lo, c = uadd_overflow alo, blo\n  cx = uext.i64 c\n  t = iadd ahi, bhi\n  hi = iadd t, cx\n  lo2, c2 = uadd_overflow lo, k\n  cx2 = uext.i64 c2\n  hi2 = iadd hi, cx2\n  r = bxor hi2, lo2\n  return r\n");
    assert_eq!((cnt(&v, &cset), cnt(&v, &cinc), cnt(&v, &arith(AluOp::Add)), cnt(&v, &rrr(AluOp::Adc)), cnt(&v, &arith(AluOp::Adds))), (0, 1, 0, 1, 2));
    let v = lp("alo: i64, ahi: i64, blo: i64, bhi: i64", "i64", "  lo, c = uadd_overflow alo, blo\n  cx = uext.i64 c\n  w = trunc.i32 bhi\n  wx = uext.i64 w\n  t = iadd ahi, wx\n  hi = iadd t, cx\n  r = bxor hi, lo\n  return r\n");
    assert_eq!((cnt(&v, &cinc), cnt(&v, &rrr(AluOp::Adc))), (0, 1));
    let v = lp("alo: i64, ahi: i64, blo: i64, bhi: i64", "i64", "  lo, c = usub_overflow alo, blo\n  cx = uext.i64 c\n  t = iadd ahi, bhi\n  hi = iadd t, cx\n  r = bxor hi, lo\n  return r\n");
    assert_eq!((cnt(&v, &cinc), cnt(&v, &rrr(AluOp::Adc)), cnt(&v, &rrr(AluOp::Sbc))), (1, 0, 0));
    let v = lp("alo: i64, ahi: i64, blo: i64, bhi: i64", "i64", "  lo, c = usub_overflow alo, blo\n  cx = uext.i64 c\n  t = isub ahi, bhi\n  hi = isub t, cx\n  r = bxor hi, lo\n  return r\n");
    assert_eq!((cnt(&v, &cset), cnt(&v, &arith(AluOp::Sub)), cnt(&v, &arith(AluOp::Subs)), cnt(&v, &rrr(AluOp::Sbc))), (0, 0, 1, 1));
    assert!(arith(AluOp::Subs)(&v[v.iter().position(|i| rrr(AluOp::Sbc)(i)).unwrap() - 1]));
    let minus = "  lo, c = usub_overflow a, b\n  cx = uext.i64 c\n  hi = isub x, cx\n  r = bxor hi, lo\n  return r\n";
    let v = lp("a: i64, b: i64, x: i64", "i64", minus);
    assert!(v.iter().any(|i| matches!(*i, MInst::AluRRR { op: AluOp::Sbc, rm, rn, .. } if rm == zr() && rn != zr())) && cnt(&v, &cset) == 0);
    let v = lp("a: i64, b: i64, x: i64", "i64", &minus.replace("hi = isub x, cx", "z = iconst.i64 0\n  hi = isub z, cx"));
    assert!(v.iter().any(|i| matches!(*i, MInst::AluRRR { op: AluOp::Sbc, rm, rn, .. } if rm == zr() && rn == zr())));
    assert_eq!(cnt(&lp("a: i64, b: i64, x: i64", "i64", &minus.replace("usub_overflow", "uadd_overflow")), &rrr(AluOp::Sbc)), 0);
    let v = lp("a: i64, b: i64", "i64", "  v, f = usub_overflow a, b\n  z = iconst.i64 0\n  s = select f, z, v\n  w = iadd v, v\n  y = imul w, w\n  jump block1(s, w, y)\nblock1(p: i64, q: i64, u: i64):\n  r1 = bxor p, q\n  r = bxor r1, u\n  return r\n");
    assert_eq!(cnt(&v, &cset), 1);
    assert!(v.iter().position(|i| arith(AluOp::Subs)(i)).unwrap() < v.iter().position(|i| matches!(*i, MInst::AluRRR { op: AluOp::Add, .. })).unwrap());

    // Small negative & sign-bit constants need no register
    let size = |ty: &str| if ty == "i64" { Size::X } else { Size::W };
    let consts = |v: &[MInst]| v.iter().filter(|i| matches!(i, MInst::LoadConst { .. })).count();
    let imm = |v: &[MInst], op, sz, n, sh| v.iter().filter(|i| matches!(**i, MInst::AluRRImm12 { op: o, sz: s, imm, lsl12, .. } if o == op && s == sz && imm == n && lsl12 == sh)).count();
    for (op, ty, k, want, n, sh) in [
        ("sadd_overflow", "i64", "-1", AluOp::Subs, 1, false), ("uadd_overflow", "i32", "-1", AluOp::Subs, 1, false),
        ("uadd_overflow", "i64", "-4095", AluOp::Subs, 4095, false), ("usub_overflow", "i64", "-4096", AluOp::Adds, 1, true),
        ("ssub_overflow", "i32", "-5", AluOp::Adds, 5, false), ("ssub_overflow", "i64", "7", AluOp::Subs, 7, false),
    ] {
        let v = lp(&format!("a: {ty}"), ty, &format!("  k = iconst.{ty} {k}\n  v, o = {op} a, k\n  e = uext.{ty} o\n  r = bxor v, e\n  return r\n"));
        assert_eq!((consts(&v), imm(&v, want, size(ty), n, sh)), (0, 1));
    }
    for (ty, k) in [("i64", "0x8000000000000000"), ("i32", "0x80000000")] {
        assert_eq!(consts(&lp(&format!("a: {ty}"), ty, &format!("  k = iconst.{ty} {k}\n  v, o = sadd_overflow a, k\n  e = uext.{ty} o\n  r = bxor v, e\n  return r\n"))), 1);
    }
    for (op, ty, k) in [("iadd", "i64", "0x8000000000000000"), ("isub", "i64", "-9223372036854775808"), ("iadd", "i32", "0x80000000"), ("isub", "i32", "-2147483648")] {
        let v = lp(&format!("a: {ty}"), ty, &format!("  k = iconst.{ty} {k}\n  r = {op} a, k\n  return r\n"));
        assert_eq!((consts(&v), v.iter().filter(|i| matches!(**i, MInst::AluRRImmLogic { op: AluOp::Eor, sz, .. } if sz == size(ty))).count()), (0, 1));
    }
    for (op, ty, k, c_op, n, cs) in [
        ("smax", "i64", "0", AluOp::Subs, 0, CselOp::Csel), ("umax", "i64", "1", AluOp::Subs, 1, CselOp::Csinc),
        ("umin", "i32", "1", AluOp::Subs, 1, CselOp::Csinc), ("smin", "i64", "-1", AluOp::Adds, 1, CselOp::Csinv),
        ("smax", "i32", "-1", AluOp::Adds, 1, CselOp::Csinv),
    ] {
        for expr in [format!("{op} a, k"), format!("{op} k, a")] {
            let v = lp(&format!("a: {ty}"), ty, &format!("  k = iconst.{ty} {k}\n  r = {expr}\n  return r\n"));
            let sel = v.iter().filter(|i| matches!(**i, MInst::CSel { op: o, rm, .. } if o == cs && rm == zr())).count();
            assert_eq!((consts(&v), imm(&v, c_op, size(ty), n, false), sel), (0, 1, 1));
        }
    }
    assert_eq!(consts(&lp("a: i64", "i64", "  k = iconst.i64 2\n  r = umax a, k\n  return r\n")), 1);
}

#[test]
fn bit_tests_masks_shifts_rotates_and_emission_peepholes() {
    // Single bits read in place (ubfx and tbz)
    for (shift, k, mask) in [("ushr", 62, 1), ("sshr", 60, 4), ("ushr", 59, 8)] {
        let w = compile(&format!("func @f(i64) -> i64 export {{\nblock0(a: i64):\n  k = iconst.i64 {k}\n  s = {shift} a, k\n  m = iconst.i64 {mask}\n  t = band s, m\n  z = iconst.i64 0\n  c = icmp ne t, z\n  r = uext.i64 c\n  return r\n}}"));
        assert_eq!((w.len(), w[0] & !0x3ff, w[1]), (2, 0xd37e_f800, RET_WORD));
    }
    for cc in ["eq", "ne"] {
        let w = compile(&format!("func @f(i64, i64, i64) -> i64 export {{\nblock0(a: i64, b: i64, d: i64):\n  k = iconst.i64 62\n  s = ushr a, k\n  m = iconst.i64 1\n  t = band s, m\n  z = iconst.i64 0\n  c = icmp {cc} t, z\n  brif c, block1, block2\nblock1:\n  return b\nblock2:\n  return d\n}}"));
        assert_eq!(w.iter().filter_map(|&x| tested_bit(x)).collect::<Vec<_>>(), [62]);
        assert!(!w.iter().copied().any(is_bitfield));
    }
    // Masked conditions -> tst #imm
    for (ty, mask) in [("i64", "0xff0"), ("i64", "0x8000000000000000"), ("i32", "0x30")] {
        for pick in [format!("  z = iconst.{ty} 0\n  c = icmp eq t, z\n  r = select c, d, b\n"), "  r = select t, b, d\n".into()] {
            let w = compile(&format!("func @f({ty}, i64, i64) -> i64 export {{\nblock0(a: {ty}, b: i64, d: i64):\n  m = iconst.{ty} {mask}\n  t = band a, m\n{pick}  return r\n}}"));
            assert_eq!((count(&w, is_tst_imm), w.iter().copied().any(is_and_imm)), (1, false));
        }
    }
    // Shared left shifts fold for k <= 4
    for (k, folded) in [(3u32, true), (5, false)] {
        let w = compile(&format!("func @f(i64, i64, i64) -> i64 export {{\nblock0(a: i64, b: i64, d: i64):\n  k = iconst.i64 {k}\n  t = ishl a, k\n  x = iadd b, t\n  y = isub d, t\n  r = bxor x, y\n  return r\n}}"));
        let shifted = count(&w, |x| x & 0x1f20_0000 == 0x0b00_0000 && (x >> 22) & 3 == 0 && (x >> 10) & 63 == k);
        assert_eq!((shifted, w.iter().copied().any(is_bitfield)), if folded { (2, false) } else { (0, true) });
    }
    // Far vs near bit tests (>32 KiB)
    let mut far = String::from("func @f(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n  m4 = iconst.i64 4\n  t4 = band a, m4\n  z4 = iconst.i64 0\n  c4 = icmp ne t4, z4\n  brif c4, block5, block1\nblock1:\n  m8 = iconst.i64 8\n  t8 = band a, m8\n  z8 = iconst.i64 0\n  c8 = icmp ne t8, z8\n  brif c8, block2, block3\nblock2:\n  r2 = isub a, b\n  return r2\nblock3:\n  mt = iconst.i64 0x1000000\n  tt = band a, mt\n  zt = iconst.i64 0\n  ct = icmp ne tt, zt\n  brif ct, block6, block4\nblock4:\n  x0 = iadd a, b\n");
    for k in 1..12_000 { writeln!(far, "  x{k} = iadd x{}, a", k - 1).unwrap(); }
    far += "  return x11999\nblock5:\n  r5 = iadd a, a\n  return r5\nblock6:\n  trap 1\n}";
    let w = compile(&far);
    let tests: Vec<(u32, bool)> = (0..w.len()).filter_map(|i| tested_bit(w[i]).map(|bit| (bit, (w[i] >> 5) & 0x3fff == 2 && is_b(w[i + 1])))).collect();
    assert_eq!(tests, [(2, true), (3, false), (24, true)]);

    // Emission peepholes: copies, constants, result compares, writebacks, joins, ldar/fcvtzs
    let store = |t, n, off| MInst::Store { op: StoreOp::X64, rt: xr(t), mem: AMode::RegOff { rn: xr(n), off } };
    let load = MInst::Load { op: LoadOp::X64, rd: xr(9), mem: AMode::RegOff { rn: xr(1), off: 0 } };
    check_emission(&[&[add_imm(9, 1, 7), mov(10, 9), mov(0, 10), RET]], "add x0, x1, #7\nret");
    check_emission(&[&[mov(9, 2), mov(10, 9), store(9, 1, 0), store(10, 0, 0), RET]], "mov x9, x2\nmov x10, x2\nstr x9, [x1]\nstr x10, [x0]\nret");
    check_emission(&[&[mov(9, 2), add_imm(2, 1, 7), store(9, 1, 0), mov(0, 9), RET]], "mov x9, x2\nadd x2, x1, #7\nstr x9, [x1]\nmov x0, x9\nret");
    check_emission(&[&[mov(9, 2), add_imm(2, 1, 7), mov(0, 9), RET]], "mov x0, x2\nadd x2, x1, #7\nret");
    check_emission(&[&[load, store(3, 1, 0), mov(0, 9), RET]], "ldr x0, [x1]\nstr x3, [x1]\nret");
    check_emission(&[&[load, store(3, 0, 0), mov(0, 9), RET]], "ldr x9, [x1]\nstr x3, [x0]\nmov x0, x9\nret");
    check_emission(&[&[mov(9, 2), mov(0, 9), jump(1)], &[store(9, 1, 0), RET]], "mov x9, x2\nmov x0, x2\nstr x9, [x1]\nret");

    let lc = |d, sz, value| MInst::LoadConst { sz, rd: xr(d), value };
    check_emission(&[&[lc(9, Size::X, 0x12345678), store(9, 1, 0), lc(9, Size::W, 0xffff_ffff_1234_5678), store(9, 1, 8), lc(0, Size::X, 0x12345678), RET]],
        "mov x9, #0x5678\nmovk x9, #0x1234, lsl #16\nstr x9, [x1]\nstr x9, [x1, #8]\nmov x0, x9\nret");
    check_emission(&[&[lc(0, Size::X, u64::MAX), store(0, 1, 0), lc(0, Size::W, u64::MAX), RET]], "mov x0, #-1\nstr x0, [x1]\nmov w0, #-1\nret");
    check_emission(&[
        &[MInst::CondBr { kind: CondBrKind::NotZero(xr(0), Size::X), taken: 2, not_taken: 1 }],
        &[lc(9, Size::X, 11), store(9, 1, 0), jump(3)], &[lc(9, Size::X, 19), store(9, 2, 0), jump(3)], &[lc(9, Size::X, 19), store(9, 3, 0), RET],
    ], "cbnz x0, 1f\nmov x9, #11\nstr x9, [x1]\nb 2f\n1: mov x9, #19\nstr x9, [x2]\n2: mov x9, #19\nstr x9, [x3]\nret");

    let sub_i = |op, d, n, k| MInst::AluRRImm12 { op, sz: Size::X, rd: d, rn: xr(n), imm: k, lsl12: false };
    let sel_x = |cond| MInst::CSel { op: CselOp::Csel, sz: Size::X, cond, rd: xr(0), rn: xr(9), rm: xr(2) };
    check_emission(&[&[sub_i(AluOp::Sub, xr(9), 1, 7), sub_i(AluOp::Subs, zr(), 9, 0), sel_x(Cond::Eq), RET]], "subs x9, x1, #7\ncsel x0, x9, x2, eq\nret");
    check_emission(&[&[sub_i(AluOp::Sub, xr(9), 1, 7), sub_i(AluOp::Subs, zr(), 9, 0), sel_x(Cond::Hs), RET]], "sub x9, x1, #7\ncmp x9, #0\ncsel x0, x9, x2, hs\nret");
    check_emission(&[&[sub_i(AluOp::Sub, xr(9), 1, 7), sub_i(AluOp::Subs, zr(), 1, 7), sel_x(Cond::Hs), RET]], "subs x9, x1, #7\ncsel x0, x9, x2, hs\nret");
    for (op, m) in [(AluOp::Add, "adds"), (AluOp::Ands, "ands")] {
        check_emission(&[&[MInst::AluRRR { op, sz: Size::X, rd: xr(9), rn: xr(1), rm: xr(2) }, sub_i(AluOp::Subs, zr(), 9, 0), sel_x(Cond::Ne), RET]], &format!("{m} x9, x1, x2\ncsel x0, x9, x2, ne\nret"));
    }
    let addw = MInst::AluRRR { op: AluOp::Add, sz: Size::W, rd: xr(9), rn: xr(1), rm: xr(2) };
    let stw = MInst::Store { op: StoreOp::W32, rt: xr(9), mem: AMode::RegOff { rn: xr(3), off: 0 } };
    let cmpw = MInst::AluRRImm12 { op: AluOp::Subs, sz: Size::W, rd: zr(), rn: xr(9), imm: 0, lsl12: false };
    let selw = |rd, cond| MInst::CSel { op: CselOp::Csel, sz: Size::W, cond, rd: xr(rd), rn: xr(1), rm: xr(2) };
    check_emission(&[&[addw, stw, cmpw, selw(1, Cond::Eq), selw(0, Cond::Mi), RET]], "adds w9, w1, w2\nstr w9, [x3]\ncsel w1, w1, w2, eq\ncsel w0, w1, w2, mi\nret");
    check_emission(&[&[addw, stw, cmpw, selw(1, Cond::Eq), selw(0, Cond::Vs), RET]], "add w9, w1, w2\nstr w9, [x3]\ncmp w9, #0\ncsel w1, w1, w2, eq\ncsel w0, w1, w2, vs\nret");
    check_emission(&[&[MInst::LoadAcquire { size: 3, rt: xr(9), rn: xr(1) }, mov(0, 9), RET]], "ldar x0, [x1]\nret");
    check_emission(&[&[MInst::FpuToInt { signed: true, isz: Size::X, fsz: FSize::D, rd: xr(9), rn: vr(1) }, mov(0, 9), RET]], "fcvtzs x0, d1\nret");

    // Paired writebacks
    for (op, fp, sp, k) in [(LoadOp::U32, false, "w", 252i32), (LoadOp::X64, false, "x", -512), (LoadOp::F32, true, "s", -256), (LoadOp::F64, true, "d", 504), (LoadOp::Q128, true, "q", 1008)] {
        let reg = if fp { vr } else { xr };
        let bump = MInst::AluRRImm12 { op: if k > 0 { AluOp::Add } else { AluOp::Sub }, sz: Size::X, rd: xr(0), rn: xr(0), imm: k.unsigned_abs() as u16, lsl12: false };
        let ldp = |off| MInst::LoadPair { op, rd1: reg(2), rd2: reg(3), mem: AMode::RegOff { rn: xr(0), off } };
        let asm = format!("ldp {sp}2, {sp}3, [x0], #{k}\nret");
        check_emission(&[&[ldp(0), bump, RET]], &asm);
        check_emission(&[&[bump, ldp(-i64::from(k)), RET]], &asm);
    }
    let post = add_imm(0, 0, 32);
    check_emission(&[&[MInst::StorePair { op: StoreOp::Q128, rt1: vr(0), rt2: vr(1), mem: AMode::RegOff { rn: xr(0), off: 0 } }, post, RET]], "stp q0, q1, [x0], #32\nret");
    check_emission(&[&[MInst::StorePair { op: StoreOp::X64, rt1: xr(1), rt2: xr(0), mem: AMode::RegOff { rn: xr(0), off: 0 } }, post, RET]], "stp x1, x0, [x0]\nadd x0, x0, #32\nret");

    // Unsigned load masks, scaled word extensions, register shift masks, negated bit rotates, wide shift
    for (ty, mask, asm) in [("i8", 255, "ldrb w0, [x0]\nret"), ("i16", 65535, "ldrh w0, [x0]\nret"), ("i16", 255, "ldrh w9, [x0]\nand x0, x9, #0xff\nret")] {
        check_assembly(&compile(&format!("func @f(i64) -> i64 export {{\nblock0(p: i64):\n  v = load.{ty} p\n  x = uext.i64 v\n  k = iconst.i64 {mask}\n  r = band x, k\n  return r\n}}")), asm);
    }
    check_assembly(&compile("func @f(i32, i32) -> i64 export {\nblock0(a: i32, b: i32):\n  w = band a, b\n  x = uext.i64 w\n  return x\n}"), "and w0, w0, w1\nret");
    for (extend, ext) in [("sext", "sxtw"), ("uext", "uxtw")] {
        for (last, asm) in [("r = iadd base, scaled", format!("add x0, x0, w1, {ext} #3\nret")), ("r = isub base, scaled", format!("sub x0, x0, w1, {ext} #3\nret")), ("p = iadd scaled, base\n  r = load.i64 p", format!("ldr x0, [x0, w1, {ext} #3]\nret"))] {
            check_assembly(&compile(&format!("func @f(i64, i32) -> i64 export {{\nblock0(base: i64, idx: i32):\n  x = {extend}.i64 idx\n  k = iconst.i64 3\n  scaled = ishl x, k\n  {last}\n  return r\n}}")), &asm);
        }
    }
    for (ty, reg, mask) in [("i32", "w", 31), ("i64", "x", 63)] {
        for (op, asm) in [("ishl", "lsl"), ("ushr", "lsr"), ("sshr", "asr"), ("rotr", "ror")] {
            check_assembly(&compile(&format!("func @f({ty}, {ty}) -> {ty} export {{\nblock0(a: {ty}, n: {ty}):\n  k = iconst.{ty} {mask}\n  m = band n, k\n  r = {op} a, m\n  return r\n}}")), &format!("{asm} {reg}0, {reg}0, {reg}1\nret"));
        }
    }
    for (mask, tail) in [(31, "return r"), (63, "store m, p\n  return r")] {
        let w = compile(&format!("func @f(i64, i64, i64) -> i64 export {{\nblock0(a: i64, n: i64, p: i64):\n  k = iconst.i64 {mask}\n  m = band n, k\n  r = ishl a, m\n  {tail}\n}}"));
        assert!(w.iter().copied().any(is_and_imm));
        let shift = w.iter().copied().find(|x| x & 0xffe0_fc00 == 0x9ac0_2000).unwrap();
        assert_eq!((shift >> 16) & 31 == 1, mask == 63);
    }
    for triple in TARGETS {
        let w = words(&compile_cf(triple, "func @f(i64) -> i64 export {\nblock0(x: i64):\n  bits = clz.i64 x\n  n = trunc.i32 bits\n  width = iconst.i32 64\n  left = isub width, n\n  count = uext.i64 left\n  one = iconst.i64 1\n  r = ishl one, count\n  return r\n}", "f"));
        assert_eq!(w.len(), 4);
        let (bit, cnt) = ((w[2] >> 5) & 31, (w[2] >> 16) & 31);
        let (a, b) = (format!("mov x{bit}, #1"), format!("clz x{cnt}, x0"));
        let asm = if w[0] & 0xffff_fc00 == 0xdac0_1000 { format!("{b}\n{a}\nror x0, x{bit}, x{cnt}\nret") } else { format!("{a}\n{b}\nror x0, x{bit}, x{cnt}\nret") };
        if let Some(r) = assemble_for(triple, &asm) { assert_eq!(w, r, "{triple}"); }
        let w = words(&compile_cf(triple, "func @f(i32, i32) -> i32 export {\nblock0(x: i32, n: i32):\n  neg = ineg.i32 n\n  r = rotl x, neg\n  return r\n}", "f"));
        if let Some(r) = assemble_for(triple, "ror w0, w0, w1\nret") { assert_eq!(w, r, "{triple}"); }
    }
    for (bit, k, keep, rotates) in [(2, 32, false, false), (1, 31, false, true), (1, 31, true, false), (1, 32, true, true)] {
        let w = compile(&format!("func @f(i32, i64) -> i32 export {{\nblock0(n: i32, p: i64):\n  k = iconst.i32 {k}\n  count = isub k, n\n  {}\n  bit = iconst.i32 {bit}\n  r = ishl bit, count\n  return r\n}}", if keep { "store count, p" } else { "" }));
        assert_eq!(w.iter().any(|x| x & 0x7fe0_fc00 == 0x4b00_0000), keep || !rotates);
        let op = if rotates { AluOp::Rorv } else { AluOp::Lslv };
        let sh = *w.iter().find(|x| **x & 0xffe0_fc00 == enc_alu_rrr(op, Size::W, 0, 0, 0)).unwrap();
        if rotates && k == 31 { assert!(w.contains(&enc_movwide(2, Size::W, (sh >> 5) & 31, 0x8000, 1))); }
    }
    let w = compile("func @f(i128) -> i128 export {\nblock0(n: i128):\n  one = iconst.i128 1\n  r = ishl one, n\n  return r\n}");
    let tst64 = enc_logic_imm(AluOp::Ands, Size::X, 31, 0, logical_imm(64, 64).unwrap());
    assert_eq!((count(&w, |i| i & !(31 << 5) == tst64), w.iter().any(|&i| is_and_imm(i) || is_bitfield(i)), count(&w, |i| i & 0xffe0_0c00 == 0x9a80_0000)), (1, false, 2));

    // Aligned allocation bounds -> sign-bit tbz
    for (ty, bits) in [("i32", 32), ("i64", 64)] {
        let sign = 1u64 << (bits - 1);
        for (calc, k, below, folded) in [("ishl n, k", 3, 8, true), ("ishl n, k", bits + 2, 8, false), ("imul k, n", 24, 8, true), ("imul n, k", 12, 8, false), ("umul_overflow n, k", 40, 8, true), ("band n, k", -8, 9, false)] {
            for cc in ["ugt", "ule"] {
                let lhs = if calc.starts_with("umul") { "p, overflow" } else { "p" };
                let w = compile(&format!("func @f({ty}, {ty}) -> {ty} export {{\nblock0(n: {ty}, other: {ty}):\n  k = iconst.{ty} {k}\n  {lhs} = {calc}\n  max = iconst.{ty} {}\n  c = icmp {cc} p, max\n  brif c, block1, block2\nblock1:\n  return p\nblock2:\n  return other\n}}", sign - below));
                assert_eq!(w.iter().any(|&x| tested_bit(x) == Some(bits as u32 - 1)), folded);
            }
        }
    }
    // Boolean ccmp, bfi/extr, reg masks, ccmp xzr, distant abs_diff, uqsub, shared mask
    for op in ["band", "bor"] {
        let w = compile(&format!("func @c(i64, i64, i64, i64) -> i8 export {{\nblock0(a: i64, b: i64, c: i64, d: i64):\n  x = icmp slt a, b\n  y = icmp uge c, d\n  z = {op} x, y\n  return z\n}}"));
        assert_eq!(count(&w, |x| x & 0x7fe0_0c10 == 0x7a40_0000), 1);
    }
    assert!(compile("func @both(i64, i64) -> i32 export {\nblock0(a: i64, b: i64):\n  k1 = iconst.i64 3\n  k2 = iconst.i64 7\n  c1 = icmp slt a, k1\n  c2 = icmp eq b, k2\n  ok = band c1, c2\n  t = iconst.i32 1\n  f = iconst.i32 0\n  r = select ok, t, f\n  return r\n}").iter().any(|&x| x & 0x7fe0_0c10 == 0x7a40_0800));
    assert!(compile("func @ins(i32, i32) -> i32 export {\nblock0(a: i32, b: i32):\n  m1 = iconst.i32 4294902015\n  m2 = iconst.i32 255\n  k = iconst.i32 8\n  c = band a, m1\n  s = band b, m2\n  sh = ishl s, k\n  r = bor c, sh\n  return r\n}").iter().any(|&x| x & 0x7f80_0000 == 0x3300_0000));
    assert!(compile("func @ext(i64, i64) -> i64 export {\nblock0(hi: i64, lo: i64):\n  k1 = iconst.i64 56\n  k2 = iconst.i64 8\n  a = ishl hi, k1\n  b = ushr lo, k2\n  r = bor a, b\n  return r\n}").iter().any(|&x| x & 0xffe0_0000 == 0x93c0_0000));
    assert!(compile("func @pack(i32, i8) -> i32 export {\nblock0(x: i32, b: i8):\n  z = iconst.i32 0\n  c = icmp ne x, z\n  c32 = uext.i32 c\n  b32 = uext.i32 b\n  k = iconst.i32 8\n  sh = ishl b32, k\n  r = bor c32, sh\n  return r\n}").iter().any(|&x| x & 0x7f80_0000 == 0x3300_0000));
    for (shape, sz_bits) in [("i8x16", 0u32), ("i16x8", 1 << 22)] {
        assert!(compile(&format!("func @sat(v128, v128) -> v128 export {{\nblock0(a: v128, b: v128):\n  m = vumax.{shape} a, b\n  r = visub.{shape} m, b\n  return r\n}}")).iter().any(|&x| x & 0xffe0_fc00 == (0x6e20_2c00 | sz_bits)));
    }
    for triple in TARGETS {
        assert_eq!(words(&compile_cf(triple, "func @f(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n  m = band a, b\n  z = iconst.i64 0\n  c = icmp ne m, z\n  brif c, block1, block2\nblock1:\n  return a\nblock2:\n  return b\n}", "f"))[0], enc_alu_rrr(AluOp::Ands, Size::X, 31, 0, 1));
        let w = words(&compile_cf(triple, "func @f(i64) -> i64 export {\nblock0(x: i64):\n  a = iconst.i64 6148914691236517205\n  y = band x, a\n  b = iconst.i64 8608480567731124087\n  r = band y, b\n  return r\n}", "f"));
        if let Some(exp) = assemble_for(triple, "and x0, x0, #0x5555555555555555\nret") { assert_eq!(w, exp); }
        let w = words(&compile_cf(triple, "func @f(i64, i64, i64) -> i8 export {\nblock0(a: i64, b: i64, c: i64):\n  first = icmp slt a, b\n  z = iconst.i64 0\n  second = icmp eq c, z\n  both = band first, second\n  return both\n}", "f"));
        assert_eq!(w[1], enc_ccmp(Size::X, 2, 31, 0, Cond::Lt));
        if let Some(exp) = assemble_for(triple, "cmp x0, x1\nccmp x2, xzr, #0, lt\ncset w0, eq\nret") { assert_eq!(w, exp); }
    }
    for (ty, sz) in [("i32", Size::W), ("i64", Size::X)] {
        let w = compile(&format!("func @f({ty}, {ty}) -> {ty} export {{\nblock0(a: {ty}, b: {ty}):\n  d = isub a, b\n  e = isub b, a\n  c = icmp uge a, b\n  s = select c, d, e\n  return s\n}}"));
        let subs = enc_alu_rrr(AluOp::Subs, sz, 0, 0, 0);
        let fused = count(&w, |x| x & !REGS3 == subs && x & 31 != 31 && x >> 5 & 31 == 0 && x >> 16 & 31 == 1);
        assert_eq!((fused, count(&w, |x| x & !REGS3 == subs && x & 31 == 31), w.len()), (1, 0, 4));
    }
    let w = compile("func @f(i64, i64, i64) -> i64 export {\nblock0(a: i64, b: i64, c: i64):\n  mask = iconst.i64 0xff0\n  t = band a, mask\n  x = select t, b, c\n  r = iadd t, x\n  return r\n}");
    assert!(w.iter().any(|&x| is_and_imm(x) || (x & 0x7f80_0000 == 0x7200_0000 && x & 31 != 31)));
}

// Switch & lookup table fixtures (shared by codegen & ARM64 execution tests)
const SIDE_EXIT_SWITCH: &str = "func @mixed(i64) -> i64 export {\nblock0(tag: i64):\n  switch tag, block5 [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block3]\nblock1:\n  a = iconst.i64 8\n  return a\nblock2:\n  b = iconst.i64 16\n  return b\nblock3:\n  c = iconst.i64 32\n  return c\nblock4:\n  d = iconst.i64 64\n  return d\nblock5:\n  k = iconst.i64 100\n  r = iadd tag, k\n  return r\n}";
const MEMBERSHIP_SWITCH: &str = "func @member(i64, i64, i64) -> i64 export {\nblock0(tag: i64, hit: i64, miss: i64):\n  switch tag, block2(miss) [1001: block1(hit), 1005: block1(hit), 1064: block1(hit)]\nblock1(r: i64):\n  return r\nblock2(d: i64):\n  return d\n}";
const RANGE_SWITCH: &str = "func @range(i64, i64, i64) -> i64 export {\nblock0(tag: i64, hit: i64, miss: i64):\n  switch tag, block2(miss) [100: block1(hit), 101: block1(hit), 102: block1(hit), 103: block1(hit)]\nblock1(r: i64):\n  return r\nblock2(d: i64):\n  return d\n}";
const TWO_TARGET_SWITCH: &str = "func @two_targets(i64, i64, i64, i64) -> i64 export {\nblock0(tag: i64, first: i64, second: i64, miss: i64):\n  switch tag, block3(miss) [0: block1(first), 1: block2(second), 2: block1(first), 3: block2(second), 4: block1(first)]\nblock1(a: i64):\n  return a\nblock2(b: i64):\n  return b\nblock3(d: i64):\n  return d\n}";
const NONZERO_TARGETS_SWITCH: &str = "func @nonzero_targets(i64) -> i64 export {\nblock0(tag: i64):\n  switch tag, block3 [1: block1, 2: block2, 3: block1]\nblock1:\n  a = iconst.i64 41\n  return a\nblock2:\n  b = iconst.i64 55\n  return b\nblock3:\n  d = iconst.i64 69\n  return d\n}";
const SWITCH_ARGUMENTS: &str = "func @switch_args(i8, i64, i64) -> i64 export {\nblock0(tag: i8, a: i64, b: i64):\n  switch tag, block2(b) [1: block1(a), 1: block1(b), 2: block1(b), 3: block1(a), 4: block1(b), 5: block1(a), 300: block1(a)]\nblock1(r: i64):\n  return r\nblock2(miss: i64):\n  return miss\n}";
const SPARSE_SWITCH: &str = "func @sparse(i32, i64) -> i64 export {\nblock0(tag: i32, p: i64):\n  switch tag, block6 [0: block1, 2: block2, 5: block3, 8: block4, 11: block5]\nblock1:\n  a = load.i64 p\n  return a\nblock2:\n  b = load.i64 p+8\n  return b\nblock3:\n  c = load.i64 p+16\n  return c\nblock4:\n  d = load.i64 p+24\n  return d\nblock5:\n  e = load.i64 p+32\n  return e\nblock6:\n  z = iconst.i64 99\n  return z\n}";
const LOOKUP_VALUES: [(&str, &str, [u64; 4]); 9] = [
    ("ldrb", "w", [0, 255, 17, 201]), ("ldrsb", "w", [0xffff_ff80, 127, 0xffff_ffff, 0]),
    ("ldrsb", "x", [-128i64 as u64, 127, u64::MAX, 0]), ("ldrh", "w", [0, 256, 65535, 777]),
    ("ldrsh", "w", [0xffff_8000, 32767, 0xffff_9000, 200]), ("ldrsh", "x", [-32768i64 as u64, 32767, -17i64 as u64, 256]),
    ("ldr", "w", [0x01ff_cc04, 0x1214_7856, 0xffff_ffff, 0x1020_0408]),
    ("ldrsw", "x", [-1_048_000i64 as u64, 1_000_000, i32::MIN as i64 as u64, -17i64 as u64]),
    ("ldr", "x", [0x1234_5678_9abc_def0, 0xfffe_10f0_1234_6789, 0x8000_0000_4000_0000, 0x00df_0000_2000_3333]),
];
const PAIR_VALUES: [u64; 4] = [0x0102_0304, 1 << 50, 0x0102_0304, 1 << 50];
const HOLED_TAGS: [u32; 6] = [10, 11, 12, 14, 15, 16];
const HOLED_VALUES: [u64; 6] = [1, 2, 3, 4, 5, 6];

fn dense_switch() -> String {
    SPARSE_SWITCH.replace("@sparse", "@dense").replace("2: block2, 5: block3, 8: block4, 11: block5", "1: block2, 2: block3, 3: block4, 4: block5").replace("p+32", "p+40")
}

fn constant_cases(name: &str, tags: &[u32], values: &[u64]) -> String {
    let miss = tags.len() + 1;
    let cases = tags.iter().enumerate().map(|(i, t)| format!("{t}: block{}", i + 1)).collect::<Vec<_>>().join(", ");
    let mut ir = format!("func @{name}(i32) -> i64 export {{\nblock0(tag: i32):\n  switch tag, block{miss} [{cases}]\n");
    for (i, v) in (1..).zip(values) { writeln!(ir, "block{i}:\n  v{i} = iconst.i64 {v}\n  return v{i}").unwrap(); }
    write!(ir, "block{miss}:\n  miss = iconst.i64 37\n  return miss\n}}").unwrap();
    ir
}

fn constant_switch(name: &str, values: [u64; 4]) -> String { constant_cases(name, &[0, 1, 2, 3], &values) }

#[allow(clippy::too_many_arguments)]
fn load_switch(name: &str, sel: &str, base: u64, cases: i64, load: &str, first: i64, step: i64, float: bool) -> String {
    let (ret, miss) = (if float { "f64" } else { "i64" }, cases + 1);
    let list = (0..cases).map(|i| format!("{}: block{}", base + i as u64, i + 1)).collect::<Vec<_>>().join(", ");
    let mut ir = format!("func @{name}({sel}, i64) -> {ret} export {{\nblock0(tag: {sel}, p: i64):\n  switch tag, block{miss} [{list}]\n");
    for i in 0..cases {
        let off = first + step * i;
        writeln!(ir, "block{}:\n  v{i} = {load} p{}{off}\n  return v{i}", i + 1, if off < 0 { "" } else { "+" }).unwrap();
    }
    write!(ir, "block{miss}:\n  miss = {}\n  return miss\n}}", if float { "fconst.f64 0x4058c00000000000" } else { "iconst.i64 99" }).unwrap();
    ir
}

fn storing_switch(cases: u32) -> String {
    let list = (0..cases).map(|k| format!("{k}: block{}", k + 1)).collect::<Vec<_>>().join(", ");
    let mut ir = format!("func @tail(i64, i64, i8) export {{\nblock0(n: i64, p: i64, b: i8):\n  switch n, block{} [{list}]\n", cases + 1);
    for k in 0..cases {
        writeln!(ir, "block{}:", k + 1).unwrap();
        for at in 0..k { writeln!(ir, "  store b, p+{at}").unwrap(); }
        ir += "  return\n";
    }
    write!(ir, "block{}:\n  return\n}}", cases + 1).unwrap();
    ir
}

#[test]
fn jump_table_and_switch_lowering_across_targets() {
    // Exhaustive jump tables & tail-merged identical targets
    for unreachable in [false, true] {
        let mut m = forge_ir::parse::parse_module("func @dispatch(i64, i64) -> i64 export {\nblock0(tag: i64, p: i64):\n  switch tag, block5 [0: block1, 1: block2, 2: block3, 3: block4]\nblock1:\n  a = load.i64 p\n  return a\nblock2:\n  b = load.i64 p+8\n  return b\nblock3:\n  c = load.i64 p+16\n  return c\nblock4:\n  d = load.i64 p+32\n  return d\nblock5:\n  trap 1\n}").unwrap();
        m.decls.unreachable_traps = unreachable;
        assert_eq!(count(&words(&compile_mod(&m, DARWIN, Some("dispatch"), false).unwrap()), is_bcond), usize::from(!unreachable));
    }
    assert_eq!(count(&compile("func @dispatch(i64) -> i64 export {\nblock0(tag: i64):\n  switch tag, block5 [0: block1, 1: block2, 2: block3, 3: block4]\nblock1:\n  a = iconst.i64 42\n  jump block6(a)\nblock2:\n  b = iconst.i64 42\n  jump block6(b)\nblock3:\n  c = iconst.i64 42\n  jump block6(c)\nblock4:\n  d = iconst.i64 42\n  jump block6(d)\nblock5:\n  miss = iconst.i64 7\n  return miss\nblock6(result: i64):\n  return result\n}"), is_br), 0);

    // Dense byte-indexed switch
    let dense_byte = "func @f(i64, i64) -> i32 export {\nblock0(tag: i64, p: i64):\n  switch tag, block7 [2: block1, 3: block2, 4: block3, 5: block4, 6: block5, 7: block3, 8: block4, 9: block5, 10: block2]\nblock1:\n  a = iconst.i32 8\n  jump block6(a)\nblock2:\n  b = iconst.i32 16\n  jump block6(b)\nblock3:\n  c = iconst.i32 32\n  jump block6(c)\nblock4:\n  d = iconst.i32 64\n  jump block6(d)\nblock5:\n  e = iconst.i32 128\n  jump block6(e)\nblock6(r: i32):\n  store r, p\n  return r\nblock7:\n  z = iconst.i32 3\n  return z\n}";
    // Two dispatches sharing one value array
    let mut shared = String::from("func @pick(i32, i32) -> i64 export {\nblock0(a: i32, b: i32):\n");
    let tbl4 = [17u8, 99, 23, 201];
    for (idx, first, join) in [("a", 1, 6), ("b", 7, 12)] {
        let cases = (0..4).map(|i| format!("{i}: block{}", first + i)).collect::<Vec<_>>().join(", ");
        writeln!(shared, "  switch {idx}, block{} [{cases}]", first + 4).unwrap();
        for (i, &v) in tbl4.iter().chain([&77]).enumerate() { writeln!(shared, "block{}:\n  v{} = iconst.i64 {v}\n  jump block{join}(v{})", first + i, first + i, first + i).unwrap(); }
        writeln!(shared, "block{join}(r{join}: i64):").unwrap();
    }
    shared += "  sum = iadd r6, r12\n  return sum\n}";

    for triple in TARGETS {
        // Storing switches: 4 -> compares, 10 -> jump table
        assert_eq!(count(&words(&compile_cf(triple, &storing_switch(4), "tail")), is_br), 0);
        assert_eq!(count(&words(&compile_cf(triple, &storing_switch(10), "tail")), is_br), 1);

        // Dense byte lookup
        let cf = compile_cf(triple, dense_byte, "f");
        let w = words(&cf);
        let pc = w.iter().position(|&x| x & 0x9f00_001f == 0x1000_0010).unwrap();
        assert_ne!(w[pc + 2], enc_alu_rrr_shift(AluOp::Add, Size::X, 16, 16, 17, ShiftOp::Lsl, 2));
        let table = cf.code.windows(9).position(|v| v == [8, 16, 32, 64, 128, 32, 64, 128, 16]).unwrap();
        check_assembly(&w[pc..pc + 2], &format!("adr x16, .+{}\nldrb w{}, [x16, x{}]", table as i64 - 4 * pc as i64, w[pc + 1] & 31, (w[pc + 1] >> 16) & 31));
        assert!(w[..pc].iter().copied().any(is_bcond) && cf.relocs.is_empty());

        // Nonconstant side-exit switch
        for (first, marker, branch) in [(8, 0, "cbz x17"), (0, 1, "tbnz w17, #0")] {
            let cf = compile_cf(triple, &SIDE_EXIT_SWITCH.replace("iconst.i64 8", &format!("iconst.i64 {first}")), "mixed");
            let w = words(&cf);
            let adr = w.iter().position(|x| x & 0x9f00_001f == 0x1000_0010).unwrap();
            let table = cf.code.windows(6).position(|v| v == [first, 16, 32, 64, marker, 32]).unwrap();
            let side = w.iter().position(|x| *x == enc_alu_imm12(AluOp::Add, Size::X, 0, 0, 100, false)).unwrap();
            let asm = format!("adr x16, .+{}\nldrb w17, [x16, x0]\n{branch}, .{:+}\nmov x0, x17", table as i64 - 4 * adr as i64, 4 * (side as i64 - adr as i64 - 2));
            if let Some(exp) = assemble_for(triple, &asm) { assert_eq!(&w[adr..adr + 4], exp, "{triple}"); }
        }

        // Narrowest lossless lookup across all 9 widths/signedness
        for (case, (mnemonic, reg, values)) in LOOKUP_VALUES.into_iter().enumerate() {
            let cf = compile_cf(triple, &constant_switch("pick", values), "pick");
            let w = words(&cf);
            assert!(!w.contains(&enc_br(16)) && cf.relocs.is_empty());
            let adr = w.iter().position(|&x| x & 0x9f00_001f == 0x1000_0010).unwrap();
            let off = ((w[adr] >> 5 & 0x7ffff) as usize) * 4;
            let (k, log2) = (adr * 4 + off, match case { 0..=2 => 0, 3..=5 => 1, 6..=7 => 2, _ => 3 });
            let width = 1 << log2;
            let suf = if log2 == 0 { String::new() } else { format!(" #{log2}") };
            let asm = format!("adr x16, .+{off}\n{mnemonic} {reg}{}, [x16, w{}, uxtw{suf}]", w[adr + 1] & 31, (w[adr + 1] >> 16) & 31);
            if let Some(exp) = assemble_for(triple, &asm) { assert_eq!(&w[adr..adr + 2], exp, "{triple}: {asm}"); }
            assert_eq!((w[adr + 2], k % width, cf.code.len()), (RET_WORD, 0, (k + 4 * width).next_multiple_of(4)));
            for (i, n) in values.into_iter().enumerate() { assert_eq!(&cf.code[k + width * i..k + width * (i + 1)], &n.to_le_bytes()[..width]); }
        }

        // Two dispatches sharing one array, constant pairs, holed lookup
        let cf = compile_cf(triple, &shared, "pick");
        let w = words(&cf);
        let arrays: Vec<_> = cf.code.windows(4).enumerate().filter(|(_, v)| *v == tbl4).collect();
        let adrs: Vec<_> = w.iter().enumerate().filter(|(_, x)| *x & 0x9f00_001f == 0x1000_0010).collect();
        assert_eq!((arrays.len(), adrs.len()), (1, 2));
        for (pc, adr) in adrs {
            if let Some(r) = assemble_for(triple, &format!("adr x16, .+{}", arrays[0].0 - 4 * pc)) { assert_eq!(*adr, r[0]); }
        }
        for (values, boolean) in [([0, 1, 0, 1], true), (PAIR_VALUES, false)] {
            let cf = compile_cf(triple, &constant_switch("pick", values), "pick");
            let w = words(&cf);
            assert_eq!(w.len(), cf.num_insts as usize);
            assert!(!w.contains(&enc_br(16)));
            let lsr = w.iter().position(|&x| x == enc_alu_rrr(AluOp::Lsrv, Size::W, 16, 16, 0)).unwrap();
            if boolean && let Some(exp) = assemble_for(triple, "mov w16, #10\nlsr w16, w16, w0\nubfx w0, w16, #0, #1") {
                assert_eq!(&w[lsr - 1..lsr + 2], exp);
            }
        }
        let cf = compile_cf(triple, &constant_cases("holed", &HOLED_TAGS, &HOLED_VALUES), "holed");
        assert!(!words(&cf).contains(&enc_br(16)) && cf.code.ends_with(&[1, 2, 3, 37, 4, 5, 6, 0]));

        // Evenly spaced loads & arithmetic constants
        for (src, asm, max_w) in [
            (load_switch("f", "i64", 0, 4, "load.i64", 0, 8, false), "ldr x0, [x1, x0, lsl #3]", 5),
            (load_switch("f", "i32", 0, 4, "load.i64", 0, 8, false), "ldr x0, [x1, w0, uxtw #3]", 5),
            (load_switch("f", "i64", 0, 9, "load.f64", 0, 8, true), "ldr d0, [x1, x0, lsl #3]", 0),
            (load_switch("f", "i64", 0, 4, "load.i64", 8, 16, false), "add x16, x1, x0, uxtx #4\nldr x0, [x16, #8]", 0),
        ] {
            let w = words(&compile_cf(triple, &src, "f"));
            assert!(!w.contains(&enc_br(16)) && (max_w == 0 || w.len() <= max_w + 2));
            let guard = w.iter().position(|&x| is_bcond(x)).unwrap();
            if let Some(exp) = assemble_for(triple, asm) { assert!(w.windows(exp.len()).position(|x| x == exp).is_some_and(|at| at > guard)); }
        }
        for (first, step, asm) in [
            (0i64, 1, "mov w0, w0"), (0, 8, "ubfiz x0, x0, #3, #32"), (3, 4, "mov w16, #3\nadd x0, x16, w0, uxtw #2"),
            (90, -8, "mov w16, #90\nsub x0, x16, w0, uxtw #3"), (-24, 8, "mov x16, #-24\nadd x0, x16, w0, uxtw #3"),
            (5, -24, "mov w16, #-24\nmov w17, #5\nsmaddl x0, w0, w16, x17"),
        ] {
            let vals: Vec<u64> = (0..6).map(|i| (first + step * i) as u64).collect();
            let cf = compile_cf(triple, &constant_cases("f", &[0, 1, 2, 3, 4, 5], &vals), "f");
            let w = words(&cf);
            assert!(!w.contains(&enc_br(16)) && w.len() == cf.num_insts as usize);
            if let Some(exp) = assemble_for(triple, asm) { assert!(w.windows(exp.len()).any(|x| x == exp)); }
        }

        // Grouped switches & 5-case selector-bit dispatch
        for (name, src, mask) in [("member", MEMBERSHIP_SWITCH, true), ("range", RANGE_SWITCH, false), ("two_targets", TWO_TARGET_SWITCH, true), ("nonzero_targets", NONZERO_TARGETS_SWITCH, true), ("switch_args", SWITCH_ARGUMENTS, true)] {
            let cf = compile_cf(triple, src, name);
            let w = words(&cf);
            assert_eq!((w.len(), w.contains(&enc_br(16)), w.iter().any(|&x| tested_bit(x) == Some(0))), (cf.num_insts as usize, false, mask));
            if mask {
                let lsr = *w.iter().find(|&&x| x & 0x7fe0_fc00 == 0x1ac0_2400).unwrap();
                let r = if lsr >> 31 == 0 { "w" } else { "x" };
                if let Some(exp) = assemble_for(triple, &format!("lsr {r}{}, {r}{}, {r}{}", lsr & 31, lsr >> 5 & 31, lsr >> 16 & 31)) { assert_eq!([lsr], exp.as_slice()); }
            }
            if name == "range" { assert_eq!(count(&w, is_bcond), 1); }
        }
        let cf = compile_cf(triple, &dense_switch(), "dense");
        let w = words(&cf);
        assert_eq!((w.len(), w.contains(&enc_br(16)), w.iter().any(|&x| tested_bit(x) == Some(2))), (cf.num_insts as usize, false, true));
        let dec = *w.iter().find(|&&x| tested_bit(x) == Some(1)).unwrap();
        let mn = if dec & (1 << 24) == 0 { "tbz" } else { "tbnz" };
        if let Some(exp) = assemble_for(triple, &format!("{mn} w{}, #1, .+12", dec & 31)) { assert_eq!([dec], exp.as_slice()); }
    }
}

// Inline copy / zero-fill fixtures (shared by codegen & ARM64 execution tests)
fn slot_copies(name: &str, n: u32, align: u32, pad: u32) -> String {
    let k = u32::from(pad != 0);
    let p_slot = if pad != 0 { format!("  ss0 = slot {pad} align 8\n") } else { String::new() };
    let touch = if pad != 0 { "  z = stack_addr ss0\n  store.i64 p, z\n  zz = load.i64 z\n  call @use(zz)\n" } else { "" };
    format!("decl @use(i64) import\nfunc @{name}(i64, i64) export {{\n{p_slot}  ss{k} = slot {n} align {align}\n  ss{} = slot {n} align {align}\nblock0(p: i64, q: i64):\n{touch}  a = stack_addr ss{k}\n  b = stack_addr ss{}\n  n = iconst.i64 {n}\n  memcpy a, p, n\n  memcpy b, a, n\n  memcpy q, b, n\n  return\n}}", k + 1, k + 1)
}

fn split_slot_copies(name: &str, n: u32, gap: u32) -> String {
    format!("decl @use(i64) import\nfunc @{name}(i64, i64) export {{\n  ss0 = slot {n} align 16\n  ss1 = slot {gap} align 8\n  ss2 = slot {n} align 16\nblock0(p: i64, q: i64):\n  z = stack_addr ss1\n  store.i64 p, z\n  zz = load.i64 z\n  call @use(zz)\n  a = stack_addr ss0\n  b = stack_addr ss2\n  n = iconst.i64 {n}\n  memcpy a, p, n\n  memcpy b, a, n\n  memcpy q, b, n\n  return\n}}")
}

fn padded_zero_fill(name: &str, n: u32, pad: u32) -> String {
    format!("decl @use(i64) import\nfunc @{name}(i64) export {{\n  ss0 = slot {pad} align 8\n  ss1 = slot {n} align 16\nblock0(q: i64):\n  g = stack_addr ss0\n  store.i64 q, g\n  gv = load.i64 g\n  call @use(gv)\n  a = stack_addr ss1\n  z = iconst.i8 0\n  n = iconst.i64 {n}\n  memset a, z, n\n  memcpy q, a, n\n  return\n}}")
}

fn two_zero_fills(name: &str, n: u32, m: u32, call: bool) -> String {
    format!("decl @use(i64) import\nfunc @{name}(i64, i64) export {{\nblock0(p: i64, q: i64):\n  z = iconst.i8 0\n  n = iconst.i64 {n}\n  m = iconst.i64 {m}\n  memset p, z, n\n{}  memset q, z, m\n  return\n}}", if call { "  call @use(p)\n" } else { "" })
}

fn zero_fields(name: &str, first: &[i64], mid: &str, rest: &[i64], slot: bool) -> String {
    let mut body = String::from(if slot { "  p = stack_addr ss0\n  z = iconst.i64 0\n" } else { "  z = iconst.i64 0\n" });
    for o in first { writeln!(body, "  store.i64 z, p+{o}").unwrap(); }
    body += mid;
    for o in rest { writeln!(body, "  store.i64 z, p+{o}").unwrap(); }
    let ret = if mid.contains("t = ") { "t" } else { "q" };
    if slot {
        format!("decl @use(i64) import\nfunc @{name}(i64, i64) -> i64 export {{\n  ss0 = slot 128 align 16\nblock0(r: i64, q: i64):\n{body}  n = iconst.i64 128\n  memcpy q, p, n\n  return {ret}\n}}")
    } else {
        format!("decl @use(i64) import\nfunc @{name}(i64, i64) -> i64 export {{\nblock0(p: i64, q: i64):\n{body}  return {ret}\n}}")
    }
}

fn zero_field_cases() -> Vec<(&'static str, Vec<i64>, &'static str, Vec<i64>, bool)> {
    let span = |lo: i64, hi: i64| (lo..hi).step_by(8).collect::<Vec<i64>>();
    vec![
        ("shuffled", vec![32, 0, 48, 8], "  t = iadd q, q\n", vec![56, 16, 40, 24], false),
        ("alone32", span(0, 32), "", vec![], false),
        ("two32", span(0, 32), "", span(64, 96), false),
        ("slot96", span(0, 48), "  t = iadd q, q\n", span(48, 96), true),
        ("load", span(0, 32), "  t = load.i64 q+200\n", span(32, 64), false),
        ("volatile", span(0, 32), "  t = load.i64 volatile q+200\n", span(32, 64), false),
        ("overlap", vec![0, 8, 16, 24, 40], "  s = iconst.i64 7\n  store.i64 s, p+40\n", vec![32, 48, 56], false),
        ("call", span(0, 64), "  call @use(q)\n", span(64, 128), false),
        ("apart", vec![0, 8, 32, 40, 64, 72, 96, 104], "", vec![], false),
        ("odd", span(8, 72), "", vec![], false),
    ]
}

#[test]
fn inline_copies_and_zero_fills_across_targets() {
    let alloc_frame_addrs = |w: &[u32]| count(w, |x| x & 0xff00_0000 == 0x9100_0000 && matches!(x >> 5 & 31, 29 | 31) && !matches!(x & 31, 16 | 17 | 29 | 31));
    let is_ldr_q = |x: u32| x & 0xffc0_0000 == 0x3dc0_0000 || x & 0xffe0_0c00 == 0x3cc0_0000;
    let is_ldr_x = |x: u32| x & 0xffc0_0000 == 0xf940_0000 || x & 0xffe0_0c00 == 0xf840_0000;
    let str_xzr = |x: u32| x & 0xffc0_001f == 0xf900_001f || x & 0xffe0_0c1f == 0xf800_001f;

    for triple in TARGETS {
        for n in [32, 48, 64, 72, 128, 200, 384] {
            for gap in [600, 1500, 5000] {
                assert_eq!(alloc_frame_addrs(&words(&compile_cf(triple, &split_slot_copies("f", n, gap), "f"))), 0, "{triple} {n} {gap}");
            }
        }
        for n in [64, 72, 80, 128, 192] {
            for pad in [600, 1500, 5000] {
                assert_eq!(alloc_frame_addrs(&words(&compile_cf(triple, &padded_zero_fill("f", n, pad), "f"))), 0, "{triple} {n} {pad}");
            }
        }
        for (n, align, asm) in [
            (64, 8, "ldp q0, q1, [sp]\nstp q0, q1, [sp, #64]"), (16, 8, "ldp x16, x17, [sp]\nstp x16, x17, [sp, #16]"),
            (24, 8, "ldp x16, x17, [sp]\nstp x16, x17, [sp, #24]"), (8, 8, "ldr x16, [sp]\nstr x16, [sp, #8]"), (5, 4, "ldr w16, [sp]\nstr w16, [sp, #8]"),
        ] {
            let w = words(&compile_cf(triple, &slot_copies("f", n, align, 0), "f"));
            assert_eq!(count(&w, |x| x & 0xff80_03e0 == 0x9100_03e0 && !matches!(x & 31, 29 | 31)), 0);
            if let Some(exp) = assemble_for(triple, asm) {
                let mask = if n == 64 { !0x7c1f } else { !0 };
                assert!(w.windows(exp.len()).any(|s| s.iter().zip(&exp).all(|(a, b)| a & mask == b & mask)));
            }
        }
        assert!(words(&compile_cf(triple, &slot_copies("f", 16, 1, 0), "f")).iter().any(|x| x & 0xff80_03e0 == 0x9100_03e0));

        for (n, m, call, movi, stp_xzr, insts) in [
            (32, 0, false, 0, 2, 2), (40, 0, false, 0, 3, 3), (44, 0, false, 1, 0, 3), (48, 0, false, 0, 3, 3),
            (56, 0, false, 0, 4, 4), (60, 0, false, 1, 0, 4), (32, 32, false, 1, 0, 3), (48, 32, false, 1, 0, 4),
            (64, 64, false, 1, 0, 5), (64, 40, false, 1, 0, 5), (32, 32, true, 0, 4, 5), (64, 64, true, 2, 0, 7),
        ] {
            let body: Vec<u32> = words(&compile_cf(triple, &two_zero_fills("f", n, m, call), "f")).into_iter().filter(|&x| x != RET_WORD).collect();
            assert_eq!((count(&body, is_zero_vector), count(&body, is_stp_xzr)), (movi, stp_xzr), "{triple} {n} {m} {call}");
            if !call { assert_eq!(body.len(), insts); }
        }

        for (name, first, mid, rest, slot) in zero_field_cases() {
            let w = words(&compile_cf(triple, &zero_fields(name, &first, mid, &rest, slot), name));
            let want = match name { "shuffled" | "two32" | "load" | "volatile" => (1, 2, 0), "alone32" => (0, 0, 2), "apart" | "odd" => (0, 0, 4), _ => continue };
            assert_eq!((count(&w, is_zero_vector), count(&w, is_stp_q), count(&w, is_stp_xzr)), want, "{triple} {name}");
            if matches!(name, "load" | "volatile") {
                let qs: Vec<usize> = (0..w.len()).filter(|&i| is_stp_q(w[i])).collect();
                let ld = (0..w.len()).find(|&i| w[i] & 0xffc0_0000 == 0xf940_0000).unwrap();
                assert!(qs[0] < ld && ld < qs[1]);
            }
        }
        for n in [40, 72, 100] {
            let w = words(&compile_cf(triple, &format!("func @f(i64, i64) export {{\nblock0(p: i64, q: i64):\n  n = iconst.i64 {n}\n  memcpy q, p, n\n  return\n}}"), "f"));
            assert_eq!((count(&w, is_ldr_q), count(&w, is_ldr_x)), (0, 1));
        }
        let w = words(&compile_cf(triple, "func @f(i64) export {\nblock0(p: i64):\n  z = iconst.i8 0\n  n = iconst.i64 72\n  memset p, z, n\n  return\n}", "f"));
        assert_eq!((count(&w, is_stp_q), count(&w, str_xzr), w.len()), (2, 1, 5));
    }
}

#[test]
fn crypto_dot_mmla_loop_selects_and_fjcvtzs() {
    // PMULL + PMULL2 + EOR
    let mut regs: Vec<(u32, u32, u32)> = vec![(0, 0, 0), (31, 31, 31), (17, 0, 2), (18, 16, 1), (5, 5, 9), (9, 5, 9), (7, 3, 3)];
    for r in 0..32 {
        regs.extend([(r, (r * 7 + 3) % 32, (r * 13 + 5) % 32), ((r * 11 + 1) % 32, r, (r * 5 + 2) % 32), ((r * 3 + 4) % 32, (r * 9 + 6) % 32, r)]);
    }
    let (mut asm, mut want) = (String::from(".arch_extension aes\n"), Vec::new());
    for &(d, n, m) in &regs {
        writeln!(asm, "pmull v{d}.1q, v{n}.1d, v{m}.1d\npmull2 v{d}.1q, v{n}.2d, v{m}.2d\neor v{d}.16b, v{n}.16b, v{m}.16b").unwrap();
        want.extend([enc_crypto(CryptoOp::Pmull64, d, n, m, 0), enc_crypto(CryptoOp::Pmull2, d, n, m, 0), enc_vec_rrr(VecOp3::Eor, 0, d, n, m)]);
    }
    if let Some(got) = assemble(&asm) { assert_eq!(got, want); }

    // SHA-3 (xar, eor3, bcax, rax1) + CryptoOp::from_name + lowering
    for imm in 0..64u8 { assert_eq!((CryptoOp::from_name(&format!("xar_{imm}")), CryptoOp::Xar(imm).destructive()), (Some(CryptoOp::Xar(imm)), false)); }
    for bad in ["xar", "xar_", "xar_00", "xar_01", "xar_64", "xar_128", "xar_255", "xar_-1", "xar_+1", "xar_abc"] {
        assert_eq!(CryptoOp::from_name(bad), None, "{bad}");
    }
    let (mut asm, mut want) = (String::from(".arch_extension sha3\n"), Vec::new());
    for imm in 0..64u8 {
        let (d, n, m) = ((u32::from(imm) * 5 + 1) % 32, (u32::from(imm) * 7 + 3) % 32, (u32::from(imm) * 11 + 13) % 32);
        writeln!(asm, "xar v{d}.2d, v{n}.2d, v{m}.2d, #{imm}").unwrap();
        want.push(enc_crypto(CryptoOp::Xar(imm), d, n, m, 0));
    }
    for r in 0..32u32 {
        let (d, n, m, a) = (r, (r * 7 + 3) % 32, (r * 13 + 5) % 32, (r * 17 + 11) % 32);
        for imm in [0u8, 1, 7, 32, 63] {
            writeln!(asm, "xar v{d}.2d, v{n}.2d, v{m}.2d, #{imm}").unwrap();
            want.push(enc_crypto(CryptoOp::Xar(imm), d, n, m, 0));
        }
        writeln!(asm, "eor3 v{d}.16b, v{n}.16b, v{m}.16b, v{a}.16b\nbcax v{d}.16b, v{n}.16b, v{m}.16b, v{a}.16b\nrax1 v{d}.2d, v{n}.2d, v{m}.2d").unwrap();
        want.extend([enc_crypto(CryptoOp::Eor3, d, n, m, a), enc_crypto(CryptoOp::Bcax, d, n, m, a), enc_crypto(CryptoOp::Rax1, d, n, m, 0)]);
    }
    if let Some(got) = assemble(&asm) { assert_eq!(got, want); }
    assert_eq!(words(&compile_cf_verified(DARWIN, "decl @__forge_a64_xar_63(v128, v128) -> v128 import\nfunc @f(v128, v128) -> v128 export {\nblock0(a: v128, b: v128):\n  r = call @__forge_a64_xar_63(a, b)\n  return r\n}", Some("f")).unwrap()), [enc_crypto(CryptoOp::Xar(63), 0, 0, 1, 0), RET_WORD]);

    // Dot/MMLA encodings + low64 lowering
    let (mut asm, mut want) = (String::from(".arch_extension dotprod\n.arch_extension i8mm\n.text\n"), Vec::new());
    for (op, mn, d_t, s_t) in [
        (DotMmlaOp::Sdot2s, "sdot", "2s", "8b"), (DotMmlaOp::Sdot4s, "sdot", "4s", "16b"),
        (DotMmlaOp::Udot2s, "udot", "2s", "8b"), (DotMmlaOp::Udot4s, "udot", "4s", "16b"),
        (DotMmlaOp::Usdot2s, "usdot", "2s", "8b"), (DotMmlaOp::Usdot4s, "usdot", "4s", "16b"),
        (DotMmlaOp::Smmla, "smmla", "4s", "16b"), (DotMmlaOp::Ummla, "ummla", "4s", "16b"), (DotMmlaOp::Usmmla, "usmmla", "4s", "16b"),
    ] {
        for (d, n, m) in [(0, 0, 0), (1, 2, 3), (31, 30, 29)] {
            writeln!(asm, "{mn} v{d}.{d_t}, v{n}.{s_t}, v{m}.{s_t}").unwrap();
            want.push(enc_vec_dot_mmla(op, d, n, m));
        }
    }
    if let Some(got) = assemble(&asm) { assert_eq!(got, want); }
    let dm_ir = "decl @__forge_a64_sdot_2s(v128, v128, v128) -> v128 import\ndecl @__forge_a64_smmla(v128, v128, v128) -> v128 import\nfunc @dot2s(f64, f64, f64) -> f64 export {\nblock0(acc: f64, a: f64, b: f64):\n  va = splat.f64x2 acc\n  vb = splat.f64x2 a\n  vc = splat.f64x2 b\n  r = call @__forge_a64_sdot_2s(va, vb, vc)\n  out = extractlane.f64x2 r, 0\n  return out\n}\nfunc @smmla_reuse(v128, v128, v128) -> v128 export {\nblock0(acc: v128, a: v128, b: v128):\n  r = call @__forge_a64_smmla(acc, a, b)\n  return r\n}";
    let cf_dot = compile_cf_verified(DARWIN, dm_ir, Some("dot2s")).unwrap();
    let w_dot = words(&cf_dot);
    assert!(cf_dot.relocs.is_empty() && count(&w_dot, |w| w & 0xFFE0_FC00 == 0x0E80_9400) == 1 && !w_dot.iter().any(|&w| w & 0xBFE0_FC00 == 0x0E00_0400));
    let cf_mm = compile_cf_verified(DARWIN, dm_ir, Some("smmla_reuse")).unwrap();
    assert!(cf_mm.relocs.is_empty() && words(&cf_mm) == [enc_vec_dot_mmla(DotMmlaOp::Smmla, 0, 1, 2), RET_WORD]);

    // Loop selects share mask test & hoist local addresses
    let disp = "data @a local rodata align 8 zero 16 reloc 8 @left\ndata @b local rodata align 8 zero 16 reloc 8 @right\nfunc @left(i64) -> i64 local {\nblock0(x: i64):\n  return x\n}\nfunc @right(i64) -> i64 local {\nblock0(x: i64):\n  r = iadd x, x\n  return r\n}\nfunc @dispatch(i64, i64, i64) -> i64 export {\n  sig0 = (i64) -> i64\nblock0(n: i64, x: i64, y: i64):\n  jump block1(n)\nblock1(i: i64):\n  a = symbol_addr @a\n  b = symbol_addr @b\n  mask = iconst.i64 3\n  t = band i, mask\n  arg = select t, x, y\n  table = select t, a, b\n  fp = load.i64 table+8\n  val = call_indirect sig0, fp(arg)\n  one = iconst.i64 1\n  next = isub i, one\n  brif next, block1(next), block2\nblock2:\n  return val\n}";
    let cf = compile_cf(DARWIN, disp, "dispatch");
    let w = words(&cf);
    let (at, &br_w) = w.iter().enumerate().find(|&(_, &x)| x & 0xff80_0010 == 0x5480_0000 || x & 0x7e80_0000 == 0x3480_0000).unwrap();
    let start = (at as i32 + ((br_w << 8) as i32 >> 13)) as usize;
    assert_eq!(cf.relocs.len(), 4);
    assert!(cf.relocs.iter().all(|r| (r.offset as usize) < start * 4 && matches!(r.target, RelocTarget::Func(_))));
    assert!(!w[start..at].iter().any(|&x| x & 0xffc0_0000 == 0xf940_0000));
    assert_eq!(count(&w[start..at], is_tst_imm), 1);
    assert!(!w[start..at].iter().any(|&x| x & 0x7fff_001f == 0x7100_001f));
    for other in [disp.replacen("local rodata", "local data", 1), disp.replacen("local rodata", "weak rodata", 1), disp.replace("table+8", "table+4"), disp.replace("load.i64 table", "load.i64 volatile table"), disp.replace("reloc 8 @left", "reloc 8 @left+1")] {
        assert!(compile_cf(DARWIN, &other, "dispatch").relocs.iter().any(|r| matches!(r.target, RelocTarget::Data(_))));
    }

    // FJCVTZS encoding, execution, and NZCV clobber safety
    const FJ: u32 = 0x1e7e_0000;
    if let Some(got) = assemble(".arch armv8.3-a\nfjcvtzs w0, d0\nfjcvtzs w0, d2\nfjcvtzs w7, d15\nfjcvtzs w29, d31\n") {
        assert_eq!(got, [FJ, FJ | (2 << 5), FJ | (15 << 5) | 7, FJ | (31 << 5) | 29]);
    }
    let fj_ir = "decl @__forge_a64_fjcvtzs(f64) -> i32 import\nfunc @jcvt0(f64) -> i32 export {\nblock0(x: f64):\n  r = call @__forge_a64_fjcvtzs(x)\n  return r\n}\nfunc @jcvt2(f64, f64, f64) -> i32 export {\nblock0(_a: f64, _b: f64, x: f64):\n  r = call @__forge_a64_fjcvtzs(x)\n  return r\n}";
    let w0 = words(&compile_cf_verified(DARWIN, fj_ir, Some("jcvt0")).unwrap());
    let w2 = words(&compile_cf_verified(DARWIN, fj_ir, Some("jcvt2")).unwrap());
    assert_eq!((w0.as_slice(), w2.as_slice()), (&[FJ, RET_WORD][..], &[FJ | (2 << 5), RET_WORD][..]));
    #[cfg(all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux")))]
    if std::arch::is_aarch64_feature_detected!("jsconv") {
        let (b0, b2) = (Jit::new(&w0), Jit::new(&w2));
        let (f0, f2): (extern "C" fn(f64) -> i32, extern "C" fn(f64, f64, f64) -> i32) = unsafe { (std::mem::transmute(b0.ptr), std::mem::transmute(b2.ptr)) };
        for (x, exp) in [(-0.0, 0), (0.0, 0), (42.0, 42), (42.75, 42), (-42.75, -42), (2_147_483_648.0, i32::MIN), (-2_147_483_649.0, i32::MAX), (4_294_967_297.5, 1), (-4_294_967_297.5, -1), (f64::MAX, 0), (f64::INFINITY, 0), (f64::NEG_INFINITY, 0), (f64::NAN, 0)] {
            assert_eq!((f0(x), f2(1.25, -3.5, x)), (exp, exp), "x={x}");
        }
    }
    for (name, cmp_op, expect_cmp) in [("eq_clobber", "icmp eq", (|a: i64, b: i64| a == b) as fn(i64, i64) -> bool), ("slt_clobber", "icmp slt", (|a: i64, b: i64| a < b) as fn(i64, i64) -> bool)] {
        let ir = format!("decl @__forge_a64_fjcvtzs(f64) -> i32 import\nfunc @{name}(i64, i64, f64) -> i64 export {{\nblock0(a: i64, b: i64, x: f64):\n  c = {cmp_op} a, b\n  k1 = iconst.i64 100\n  k2 = iconst.i64 200\n  pre = select c, k1, k2\n  j = call @__forge_a64_fjcvtzs(x)\n  je = sext.i64 j\n  k3 = iconst.i64 1000\n  k4 = iconst.i64 2000\n  post = select c, k3, k4\n  brif c, block1, block2\nblock1:\n  s1 = iadd pre, post\n  r1 = iadd s1, je\n  t1 = iconst.i64 10000\n  out1 = iadd r1, t1\n  return out1\nblock2:\n  s2 = iadd pre, post\n  r2 = iadd s2, je\n  t2 = iconst.i64 20000\n  out2 = iadd r2, t2\n  return out2\n}}");
        let m = forge_ir::parse::parse_module(&ir).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        for fast in [true, false] {
            let cf = compile_mod(&m, DARWIN, Some(name), fast).unwrap();
            assert!(cf.relocs.is_empty());
            let w = words(&cf);
            let fj_idx = w.iter().position(|&ins| ins & 0xffff_fc00 == FJ).unwrap();
            let mut recomputed = false;
            for &ins in &w[fj_idx + 1..] {
                if matches!((ins >> 24) & 0x7f, 0x2b | 0x6b | 0x31 | 0x71 | 0x6a | 0x72) { recomputed = true; }
                else if (ins & 0x7fe0_0c00) == 0x1a80_0000 || is_bcond(ins) { assert!(recomputed, "{name} fast={fast}: {w:08x?}"); }
            }
            #[cfg(all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux")))]
            if std::arch::is_aarch64_feature_detected!("jsconv") {
                let buf = Jit::new(&w);
                let func: extern "C" fn(i64, i64, f64) -> i64 = unsafe { std::mem::transmute(buf.ptr) };
                for (a, b) in [(5, 5), (5, 6), (6, 5), (-3, 2), (2, -3)] {
                    let bsum = if expect_cmp(a, b) { 11100 } else { 22200 };
                    for (x, jw) in [(42.0, 42i64), (42.5, 42), (-0.0, 0), (2_147_483_648.0, i32::MIN as i64), (f64::NAN, 0)] {
                        assert_eq!(func(a, b, x), bsum + jw);
                    }
                }
            }
            let _ = expect_cmp;
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
#[test]
fn optimized_switches_execute_on_arm64() {
    let (mut funcs, mut decls, mut checks) = (Vec::new(), String::new(), String::new());
    let mut add = |name: &str, src: &str| funcs.push((name.to_string(), compile_cf(DARWIN, src, name)));
    for (i, (first, step)) in [(0i64, 1), (0, 8), (7, 1), (-5, 1), (3, 4), (90, -8), (-24, 8), (5, -24), (0, 10)].into_iter().enumerate() {
        let name = format!("even_{i}");
        let values: Vec<u64> = (0..6).map(|k| (first + step * k) as u64).collect();
        add(&name, &constant_cases(&name, &[2, 3, 4, 5, 6, 7], &values));
        writeln!(decls, "int64_t {name}(uint32_t);").unwrap();
        for k in -1..7 { writeln!(checks, "assert({name}({}) == {});", k + 2, if (0..6).contains(&k) { first + step * k } else { 37 }).unwrap(); }
        writeln!(checks, "assert({name}(0) == 37 && {name}(UINT32_MAX) == 37);").unwrap();
    }
    for (i, (sel, base, first, step)) in [("i64", 0, 0, 8i64), ("i32", 0, 0, 8), ("i32", 5, 8, 16), ("i64", 5, 24, -8), ("i8", 3, -16, 8)].into_iter().enumerate() {
        let name = format!("loads_{i}");
        add(&name, &load_switch(&name, sel, base, 4, "load.i64", first, step, false));
        let ty = match sel { "i64" => "uint64_t", "i32" => "uint32_t", _ => "uint8_t" };
        writeln!(decls, "uint64_t {name}({ty}, const uint64_t *);").unwrap();
        for k in 0..4 { writeln!(checks, "assert({name}({}, words + 2) == words[{}]);", base as i64 + k, 2 + (first + step * k) / 8).unwrap(); }
        writeln!(checks, "assert({name}({}, 0) == 99 && {name}(({ty})-1, 0) == 99 && {name}(({ty})({base} - 1), 0) == 99);", base + 4).unwrap();
    }
    for (i, values) in LOOKUP_VALUES.map(|(_, _, v)| v).into_iter().chain([[0, 1, 0, 1], PAIR_VALUES]).enumerate() {
        let name = format!("lookup_{i}");
        add(&name, &constant_switch(&name, values));
        writeln!(decls, "uint64_t {name}(uint32_t);").unwrap();
        for (tag, val) in values.into_iter().enumerate() { writeln!(checks, "assert({name}({tag}) == UINT64_C({val}));").unwrap(); }
        writeln!(checks, "assert({name}(4) == 37 && {name}(UINT32_MAX) == 37);").unwrap();
    }
    for (n, s) in [
        ("member", MEMBERSHIP_SWITCH), ("mixed", SIDE_EXIT_SWITCH), ("range", RANGE_SWITCH),
        ("two_targets", TWO_TARGET_SWITCH), ("nonzero_targets", NONZERO_TARGETS_SWITCH), ("switch_args", SWITCH_ARGUMENTS), ("sparse", SPARSE_SWITCH),
    ] { add(n, s); }
    add("mixed_zero", &SIDE_EXIT_SWITCH.replace("@mixed(", "@mixed_zero(").replace("iconst.i64 8", "iconst.i64 0"));
    add("dense", &dense_switch());
    add("holed", &constant_cases("holed", &HOLED_TAGS, &HOLED_VALUES));
    let c = format!("#include <assert.h>\n#include <stdint.h>\n{decls}\nuint64_t member(uint64_t,uint64_t,uint64_t); uint64_t mixed(uint64_t); uint64_t mixed_zero(uint64_t);\nuint64_t range(uint64_t,uint64_t,uint64_t); uint64_t two_targets(uint64_t,uint64_t,uint64_t,uint64_t); uint64_t nonzero_targets(uint64_t);\nuint64_t switch_args(uint8_t,uint64_t,uint64_t); uint64_t sparse(uint32_t,const uint64_t*); uint64_t dense(uint32_t,const uint64_t*); uint64_t holed(uint32_t);\nint main(void) {{\n  const uint64_t words[] = {{1000,1001,1002,1003,1004,1005,1006,1007,1008,1009,1010,1011}};\n  {checks}\n  const uint64_t mv[] = {{8,16,32,64,104,32,106}};\n  for (unsigned i=0;i<7;++i) {{ assert(mixed(i)==mv[i]); assert(mixed_zero(i)==(i?mv[i]:0)); }}\n  assert(mixed(UINT64_MAX)==99 && mixed_zero(UINT64_MAX)==99);\n  for (uint64_t i=998;i<1135;++i) assert(member(i,8,19)==((i==1001||i==1005||i==1064)?8:19));\n  assert(member(UINT64_MAX,8,19)==19);\n  for (uint64_t i=98;i<106;++i) assert(range(i,42,81)==(i>=100&&i<=103?42:81));\n  for (uint64_t i=0;i<80;++i) assert(two_targets(i,41,55,69)==(i>4?69:(i&1?55:41)));\n  const uint64_t nv[] = {{69,41,55,41,69}};\n  for (unsigned i=0;i<5;++i) assert(nonzero_targets(i)==nv[i]);\n  assert(nonzero_targets(64)==69 && nonzero_targets(65)==69 && nonzero_targets(UINT64_MAX)==69);\n  for (unsigned i=0;i<=UINT8_MAX;++i) assert(switch_args(i,17,26)==(i==1||i==3||i==5?17:26));\n  const uint64_t d[] = {{10,11,12,13,14,15}};\n  for (uint32_t i=0;i<15;++i) assert(sparse(i,d)==(i==0?10:i==2?11:i==5?12:i==8?13:i==11?14:99));\n  assert(sparse(UINT32_MAX,d)==99);\n  for (uint32_t i=0;i<25;++i) assert(dense(i,d)==(i<4?d[i]:i==4?15:99));\n  for (uint32_t i=9;i<=17;++i) assert(holed(i)==(i>=10&&i<=12?i-9:i>=14&&i<=16?i-10:37));\n  return 0;\n}}");
    run_c_asm("switch", &funcs, &c, None);
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
#[test]
fn slot_copies_zero_fills_and_fused_compares_execute_on_arm64() {
    let (mut funcs, mut decls, mut checks) = (Vec::new(), String::new(), String::new());
    let mut add = |name: &str, src: &str| funcs.push((name.to_string(), compile_cf(DARWIN, src, name)));
    for n in (1..=40).chain([47, 48, 63, 64, 65, 80, 96, 111, 128, 200, 255, 256, 383, 384]) {
        for align in [1, 4, 8, 16] {
            for pad in [0, 200, 1000, 40000] {
                let name = format!("copy_{n}_{align}_{pad}");
                add(&name, &slot_copies(&name, n, align, pad));
                writeln!(decls, "void {name}(const void*, void*);").unwrap();
                writeln!(checks, "check_slot({name}, {n});").unwrap();
            }
        }
        if n >= 32 {
            for gap in [600, 1500, 5000, 70000] {
                let name = format!("split_{n}_{gap}");
                add(&name, &split_slot_copies(&name, n, gap));
                writeln!(decls, "void {name}(const void*, void*);").unwrap();
                writeln!(checks, "check_slot({name}, {n});").unwrap();
            }
        }
        if (64..=192).contains(&n) {
            for pad in [600, 1500, 5000, 70000] {
                let name = format!("zero_{n}_{pad}");
                add(&name, &padded_zero_fill(&name, n, pad));
                writeln!(decls, "void {name}(void*);").unwrap();
                writeln!(checks, "memset(out,1,512); {name}(out); for(int i=0;i<512;++i) assert(out[i]==(i<{n}?0:1));").unwrap();
            }
        }
        if n <= 16 {
            for (d, s) in [(0, 3), (3, 0), (4, 5), (5, 4), (0, 16), (16, 0)] {
                let name = format!("move_{n}_{d}_{s}");
                add(&name, &format!("func @{name}(i64, i64) export {{\n  ss0 = slot 4000 align 8\n  ss1 = slot 64 align 16\nblock0(p: i64, q: i64):\n  g = stack_addr ss0\n  store.i64 p, g\n  a = stack_addr ss1\n  c = iconst.i64 64\n  memcpy a, p, c\n  ad = stack_addr ss1+{d}\n  as = stack_addr ss1+{s}\n  n = iconst.i64 {n}\n  memmove ad, as, n\n  memcpy q, a, c\n  return\n}}"));
                writeln!(decls, "void {name}(const void*, void*);").unwrap();
                writeln!(checks, "{{ unsigned char w[64]; memcpy(w,in,64); memmove(w+{d},w+{s},{n}); memset(out,0xee,512); {name}(in,out); assert(memcmp(out,w,64)==0); }}").unwrap();
            }
        }
        if n <= 192 {
            let name = format!("zero_{n}");
            add(&name, &format!("func @{name}(i64) export {{\n  ss0 = slot 8 align 8\n  ss1 = slot {n} align 8\nblock0(q: i64):\n  g = stack_addr ss0\n  gv = iconst.i64 -1\n  store.i64 gv, g\n  a = stack_addr ss1\n  z = iconst.i8 0\n  n = iconst.i64 {n}\n  memset a, z, n\n  memcpy q, a, n\n  gw = load.i64 g\n  store.i64 gw, q+200\n  return\n}}"));
            writeln!(decls, "void {name}(void*);").unwrap();
            writeln!(checks, "memset(out,1,512); {name}(out); for(int i=0;i<512;++i) assert(out[i]==(i<{n}?0:i>=200&&i<208?255:1));").unwrap();
        }
    }
    let c = format!("#include <assert.h>\n#include <string.h>\n#include <stdint.h>\n{decls}\nstatic unsigned char in[512], out[512];\nvoid use(uint64_t x) {{ assert(x==(uint64_t)in||x==(uint64_t)out); volatile unsigned char j[64]; for(int i=0;i<64;++i) j[i]=0xa5; }}\nstatic void check_slot(void (*f)(const void*,void*), int n) {{ memset(out,0xee,512); f(in,out+8); for(int i=0;i<512;++i) assert(out[i]==(i>=8&&i<n+8?in[i-8]:0xee)); }}\nint main(void) {{ for(int i=0;i<512;++i) in[i]=(unsigned char)(i*7+(i>>8)+3); {checks} return 0; }}");
    run_c_asm("slots", &funcs, &c, Some("use"));

    // Zero fills, zero field runs, copy tails, and fused compares (all share CLOBBER_VREGS_C `use`)
    let (mut funcs, mut decls, mut checks) = (Vec::new(), String::new(), String::new());
    let mut add = |name: &str, src: &str| funcs.push((name.to_string(), compile_cf(DARWIN, src, name)));
    for n in (32..=63).chain([64, 80, 96, 192]) {
        for m in [0, 32, 40, 48, 63, 64, 100] {
            for call in [false, true] {
                let name = format!("z2_{n}_{m}_{}", call as u8);
                add(&name, &two_zero_fills(&name, n, m, call));
                writeln!(decls, "void {name}(void*, void*);").unwrap();
                for (dp, dq) in [(0, 0), (1, 3), (8, 15)] { writeln!(checks, "fill2({name},{n},{m},{dp},{dq});").unwrap(); }
            }
        }
    }
    for (ty, cty) in [("i32", "int32_t"), ("i64", "int64_t")] {
        for (cc, op) in [("uge", ">="), ("ult", "<"), ("ugt", ">"), ("sge", ">="), ("slt", "<")] {
            let name = format!("diff_{ty}_{cc}");
            add(&name, &format!("func @{name}({ty}, {ty}) -> {ty} export {{\nblock0(a: {ty}, b: {ty}):\n  d = isub a, b\n  e = isub b, a\n  c = icmp {cc} a, b\n  s = select c, d, e\n  return s\n}}"));
            let u = if cc.starts_with('u') { format!("u{cty}") } else { cty.to_string() };
            writeln!(decls, "{cty} {name}({cty}, {cty});").unwrap();
            writeln!(checks, "for(int i=0;i<NV;++i) for(int j=0;j<NV;++j) {{ {cty} a=({cty})vals[i],b=({cty})vals[j]; assert({name}(a,b)==(({u})a {op} ({u})b?({cty})((u{cty})a-(u{cty})b):({cty})((u{cty})b-(u{cty})a))); }}").unwrap();
        }
    }
    add("bytes", "func @bytes(i8, i8, i64, i64) -> i64 export {\nblock0(a: i8, b: i8, x: i64, y: i64):\n  c = icmp ult a, b\n  s = select c, x, y\n  t = select c, y, x\n  u = isub s, t\n  return u\n}");
    writeln!(decls, "int64_t bytes(uint32_t, uint32_t, int64_t, int64_t);").unwrap();
    writeln!(checks, "for(int i=0;i<NV;++i) for(int j=0;j<NV;++j) assert(bytes((uint32_t)vals[i],(uint32_t)vals[j],5,9)==((uint8_t)vals[i]<(uint8_t)vals[j]?-4:4));").unwrap();
    for (name, first, mid, rest, slot) in zero_field_cases() {
        let name = format!("qz_{name}");
        add(&name, &zero_fields(&name, &first, mid, &rest, slot));
        writeln!(decls, "uint64_t {name}(void*, void*);").unwrap();
        let list = first.iter().chain(&rest).copied().filter(|&o| !(name == "qz_overlap" && o == 40)).map(|o| o.to_string()).collect::<Vec<_>>().join(",");
        let (sevens, ret) = (if name == "qz_overlap" { 40 } else { -1 }, if mid.contains("load") { 2 } else if mid.contains("iadd") { 1 } else { 0 });
        writeln!(checks, "{{ static const int z[]={{{list}}}; check_qf({name},z,sizeof z/sizeof z[0],{sevens},{},{ret}); }}", slot as u8).unwrap();
    }
    for n in [32, 40, 48, 56, 63, 64, 72, 100, 104] {
        let (cn, fnm) = (format!("ct_{n}"), format!("ft_{n}"));
        add(&cn, &format!("decl @use(i64) import\nfunc @{cn}(i64, i64) export {{\n  ss0 = slot {n} align 16\nblock0(p: i64, q: i64):\n  a = stack_addr ss0\n  n = iconst.i64 {n}\n  memcpy a, p, n\n  call @use(p)\n  memcpy q, a, n\n  return\n}}"));
        add(&fnm, &format!("func @{fnm}(i64) export {{\nblock0(p: i64):\n  z = iconst.i8 0\n  n = iconst.i64 {n}\n  memset p, z, n\n  return\n}}"));
        writeln!(decls, "void {cn}(const void*, void*); void {fnm}(void*);").unwrap();
        writeln!(checks, "copy_t({cn},{n}); fill_t({fnm},{n});").unwrap();
    }
    let c = format!("#include <assert.h>\n#include <string.h>\n#include <stdint.h>\n{decls}\nstatic unsigned char in[256], out[1024];\nstatic const uint64_t vals[]={{0,1,2,0x7f,0x80,0xff,0x100,0x1ff,0x7fffffff,0x80000000,0xffffffff,0x100000000,0x7fffffffffffffff,0x8000000000000000,0xffffffffffffffff,0x123456789abcdef0}};\nenum {{ NV = sizeof vals/sizeof vals[0] }};\n{CLOBBER_VREGS_C}\nstatic void fill2(void (*f)(void*,void*),int n,int m,int dp,int dq){{ memset(out,0xee,sizeof out); unsigned char *p=out+16+dp,*q=out+512+dq; f(p,q); for(int i=0;i<(int)sizeof out;++i){{ unsigned char *b=out+i; assert(out[i]==(((b>=p&&b<p+n)||(b>=q&&b<q+m))?0:0xee)); }} }}\nstatic void check_qf(uint64_t (*f)(void*,void*),const int *z,int nz,int s7,int slot,int ret){{ memset(out,0xee,512); unsigned char *p=out+16,*q=out+256; uint64_t mk=0x1122334455667788ull; memcpy(q+200,&mk,8); assert(f(p,q)==(ret==2?mk:ret==1?2*(uint64_t)q:(uint64_t)q)); unsigned char *b=slot?q:p; for(int i=0;i<128;++i){{ int zr=0; for(int k=0;k<nz;++k) zr|=i>=z[k]&&i<z[k]+8; int sv=s7>=0&&i>=s7&&i<s7+8; if(slot&&!zr&&!sv) continue; assert(b[i]==(sv?(i==s7?7:0):zr?0:0xee)); }} if(!slot) for(int i=128;i<240;++i) assert(out[16+i]==0xee); }}\nstatic void copy_t(void (*f)(const void*,void*),int n){{ memset(out,0xee,512); f(in+3,out+8); for(int i=0;i<512;++i) assert(out[i]==(i>=8&&i<n+8?in[i-5]:0xee)); }}\nstatic void fill_t(void (*f)(void*),int n){{ memset(out,0xee,512); f(out+24); for(int i=0;i<512;++i) assert(out[i]==(i>=24&&i<n+24?0:0xee)); }}\nint main(void){{ for(int i=0;i<256;++i) in[i]=(unsigned char)(i*7+3); {checks} return 0; }}");
    run_c_asm("zero-cmp", &funcs, &c, Some("use"));
}
