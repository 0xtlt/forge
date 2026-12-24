//! AVX-512 lowering: native EVEX pseudo-ops, 512-bit shuffles, opmask generics, and exact lane models.

use forge_ir::x86_intrinsic::{X86Req, lookup_x86_intrinsic};

use super::*;

#[derive(Copy, Clone)]
struct Evex {
    f: bool, bw: bool, dq: bool, vl: bool, ifma: bool,
    vpclmulqdq: bool, vbmi: bool, vpopcntdq: bool, bf16: bool, cd: bool,
}

fn evex(fx: &FunctionCx<'_, '_, '_>) -> Evex {
    let f = v512_enabled(fx);
    Evex {
        f,
        bw: f && has_x86_feature(fx, "avx512bw"),
        dq: f && has_x86_feature(fx, "avx512dq"),
        vl: f && has_x86_feature(fx, "avx512vl"),
        ifma: f && has_x86_feature(fx, "avx512ifma"),
        vpclmulqdq: f && fn_has_vpclmulqdq(fx),
        vbmi: f && has_x86_feature(fx, "avx512vbmi"),
        vpopcntdq: f && has_x86_feature(fx, "avx512vpopcntdq"),
        bf16: f && has_x86_feature(fx, "avx512bf16"),
        cd: f && (has_x86_feature(fx, "avx512cd") || x86_cd_cli(fx.tcx.sess)),
    }
}

impl Evex {
    fn has(self, req: X86Req) -> bool {
        (!req.avx512f() || self.f) && (!req.avx512bw() || self.bw) && (!req.avx512dq() || self.dq)
            && (!req.avx512vl() || self.vl) && (!req.avx512ifma() || self.ifma)
            && (!req.vpclmulqdq() || self.vpclmulqdq) && (!req.avx512vbmi() || self.vbmi)
            && (!req.avx512vpopcntdq() || self.vpopcntdq) && (!req.avx512bf16() || self.bf16)
            && (!req.avx512cd() || self.cd)
    }

    fn pseudo(self, base: &str, bits: u32, imm: Option<u8>) -> Option<String> {
        let name = match imm {
            Some(i) => format!("__forge_x86_{base}_{bits}_{i}"),
            None => format!("__forge_x86_{base}_{bits}"),
        };
        let (spec, _) = lookup_x86_intrinsic(&name)?;
        (spec.req != X86Req::NONE && self.has(spec.req)).then_some(name)
    }
}

fn vty(bits: u32) -> Type {
    match bits { 128 => Type::V128, 256 => Type::V256, _ => Type::V512 }
}

fn load_vec<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, v: CValue<'tcx>, bits: u32) -> Value { load_vreg(fx, v, vty(bits)) }
fn write_vec<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, ret: CPlace<'tcx>, v: Value) { store_vreg(fx, ret, v); }

fn vec_bits<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, ty: Ty<'tcx>) -> Option<u32> {
    if !ty.is_simd() { return None; }
    let (_, lane) = ty.simd_size_and_type(fx.tcx);
    if !matches!(lane.kind(), ty::Int(_) | ty::Uint(_) | ty::Float(ty::FloatTy::F32 | ty::FloatTy::F64)) { return None; }
    match fx.layout_of(ty).size.bytes() { 16 => Some(128), 32 => Some(256), 64 => Some(512), _ => None }
}

fn lane_bits<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, ty: Ty<'tcx>) -> u32 {
    fx.layout_of(ty.simd_size_and_type(fx.tcx).1).size.bits() as u32
}

fn int_ty(bits: u32) -> Type {
    match bits { 8 => Type::I8, 16 => Type::I16, 32 => Type::I32, _ => Type::I64 }
}

fn const_arg<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, args: &[Spanned<Operand<'tcx>>], i: usize) -> Option<i64> {
    let v = codegen_operand(fx, &args[i].node).load_scalar(fx);
    const_int_operand(fx.bcx.func, v)
}

pub(super) fn codegen_madd52_native<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>, high: bool, bits: u32, args: &[Spanned<Operand<'tcx>>], ret: CPlace<'tcx>,
) -> bool {
    let Some(name) = evex(fx).pseudo(if high { "vpmadd52huq" } else { "vpmadd52luq" }, bits, None) else { return false };
    let ops: Vec<_> = args.iter().take(3).map(|a| codegen_operand(fx, &a.node)).collect();
    let v: Vec<_> = ops.into_iter().map(|o| load_vec(fx, o, bits)).collect();
    let r = fx.lib_call(&name, &[vty(bits); 3], &[vty(bits)], &v)[0];
    write_vec(fx, ret, r);
    true
}

pub(super) fn codegen_vpclmulqdq_512<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, imm: u8, x: CValue<'tcx>, y: CValue<'tcx>, ret: CPlace<'tcx>) -> bool {
    let Some(name) = evex(fx).pseudo("vpclmulqdq", 512, Some(imm & 0x11)) else { return false };
    let (a, b) = (load_vec(fx, x, 512), load_vec(fx, y, 512));
    let r = fx.lib_call(&name, &[Type::V512; 2], &[Type::V512], &[a, b])[0];
    write_vec(fx, ret, r);
    true
}

pub(super) fn codegen_dpbf16_native<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, args: &[Spanned<Operand<'tcx>>], ret: CPlace<'tcx>) -> bool {
    let Some(name) = evex(fx).pseudo("vdpbf16ps", 512, None) else { return false };
    let [acc, a, b] = [0, 1, 2].map(|i| { let v = codegen_operand(fx, &args[i].node); load_v512(fx, v) });
    let r = fx.lib_call(&name, &[Type::V512; 3], &[Type::V512], &[acc, a, b])[0];
    write_vec(fx, ret, r);
    true
}

pub(super) fn is_f16c(rest: &str) -> bool {
    matches!(rest, "avx512.mask.vcvtph2ps.512" | "avx512.mask.vcvtps2ph.128" | "avx512.mask.vcvtps2ph.256" | "avx512.mask.vcvtps2ph.512")
}

pub(super) fn codegen_x86_avx512_f16c<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>, rest: &str, args: &[Spanned<Operand<'tcx>>], ret: CPlace<'tcx>, span: Span,
) -> bool {
    if !is_f16c(rest) { return false; }
    let mut out = Vec::new();
    if rest == "avx512.mask.vcvtph2ps.512" {
        let ops: Vec<_> = args.iter().take(3).map(|a| codegen_operand(fx, &a.node)).collect();
        let (pa, ps) = (mem(fx, ops[0]), mem(fx, ops[1]));
        let k = ops[2].load_scalar(fx);
        let k = ext(fx, k, Type::I64, false);
        for i in 0..16 {
            let h = rd(fx, pa, Type::I16, i);
            let h = ext(fx, h, Type::I32, false);
            let (f, s, b) = (f16_bits_to_f32_bits(fx, h), rd(fx, ps, Type::I32, i), mask_bit(fx, k, i));
            out.push(fx.bcx.select(b, f, s));
        }
    } else {
        let x = codegen_operand(fx, &args[0].node);
        let count = x.layout().ty.simd_size_and_type(fx.tcx).0;
        let Some(round) = const_arg(fx, args, 1).and_then(|r| u8::try_from(r).ok()) else {
            fx.tcx.dcx().span_fatal(span, "F16C rounding mode must be an immediate byte");
        };
        let (src, k) = (codegen_operand(fx, &args[2].node), codegen_operand(fx, &args[3].node));
        let input = CPlace::new_stack_slot(fx, x.layout());
        input.write_cvalue(fx, x);
        let from = input.to_ptr().get_addr(fx);
        let conv = fx.create_stack_slot((2 * count) as u32, 16);
        let to = conv.get_addr(fx);
        crate::asm::x86_f16_convert(fx, false, count, round, from, to);
        let ps = mem(fx, src);
        let k = k.load_scalar(fx);
        let k = ext(fx, k, Type::I64, false);
        for i in 0..ret.layout().size.bytes() / 2 {
            if i < count {
                let (c, s, b) = (rd(fx, conv, Type::I16, i), rd(fx, ps, Type::I16, i), mask_bit(fx, k, i));
                out.push(fx.bcx.select(b, c, s));
            } else {
                out.push(fx.bcx.iconst(Type::I16, 0));
            }
        }
    }
    finish(fx, ret, out);
    true
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Form { Bin, ShiftCount, Permi2, TernLog, Compress, Expand, Narrow, CmpMask, UnaryMask, RoundScale }

fn tier1(rest: &str) -> Option<(String, Form, u32)> {
    let (name, width) = rest.rsplit_once('.')?;
    let bits: u32 = match width { "128" => 128, "256" => 256, "512" => 512, _ => return None };
    let (base, form) = match name {
        "pshuf.b" => ("vpshufb".into(), Form::Bin),
        "psad.bw" => ("vpsadbw".into(), Form::Bin),
        "pmaddubs.w" => ("vpmaddubsw".into(), Form::Bin),
        "pmaddw.d" => ("vpmaddwd".into(), Form::Bin),
        "packsswb" | "packssdw" | "packuswb" | "packusdw" => (format!("v{name}"), Form::Bin),
        "pavg.b" | "pavg.w" | "pmulh.w" | "pmulhu.w" | "pmul.hr.sw" | "pmultishift.qb"
        | "max.ps" | "max.pd" | "min.ps" | "min.pd" => (format!("v{}", name.replace('.', "")), Form::Bin),
        "vpermilvar.ps" | "vpermilvar.pd" => (name.replace('.', ""), Form::Bin),
        "permvar.si" => ("vpermvard".into(), Form::Bin),
        "permvar.di" => ("vpermvarq".into(), Form::Bin),
        "permvar.sf" => ("vpermvarps".into(), Form::Bin),
        "permvar.df" => ("vpermvarpd".into(), Form::Bin),
        "permvar.hi" => ("vpermvarw".into(), Form::Bin),
        "permvar.qi" => ("vpermvarb".into(), Form::Bin),
        "vpermi2var.d" => ("vpermi2d".into(), Form::Permi2),
        "vpermi2var.q" => ("vpermi2q".into(), Form::Permi2),
        "vpermi2var.ps" => ("vpermi2ps".into(), Form::Permi2),
        "vpermi2var.pd" => ("vpermi2pd".into(), Form::Permi2),
        "vpermi2var.hi" => ("vpermi2w".into(), Form::Permi2),
        "vpermi2var.qi" => ("vpermi2b".into(), Form::Permi2),
        "pternlog.d" | "pternlog.q" => (format!("v{}", name.replace('.', "")), Form::TernLog),
        "mask.cmp.ps" => ("vcmpps_mask".into(), Form::CmpMask),
        "mask.cmp.pd" => ("vcmppd_mask".into(), Form::CmpMask),
        "rcp14.ps" | "rcp14.pd" | "rsqrt14.ps" | "rsqrt14.pd" => (format!("v{}", name.replace('.', "")), Form::UnaryMask),
        "mask.rndscale.ps" => ("vrndscaleps".into(), Form::RoundScale),
        "mask.rndscale.pd" => ("vrndscalepd".into(), Form::RoundScale),
        _ => {
            if let Some(rest) = name.strip_prefix("mask.compress.").or_else(|| name.strip_prefix("mask.expand.")) {
                let (verb, form) = if name.starts_with("mask.compress.") { ("compress", Form::Compress) } else { ("expand", Form::Expand) };
                let base = match rest { "d" | "q" => format!("vp{verb}{rest}"), "ps" | "pd" => format!("v{verb}{rest}"), _ => return None };
                (base, form)
            } else if let Some((kind, pair)) = name.strip_prefix("mask.").and_then(|n| n.split_once('.')) {
                let sat = match kind { "pmov" => "", "pmovs" => "s", "pmovus" => "us", _ => return None };
                if !matches!(pair, "qb" | "qw" | "qd" | "db" | "dw" | "wb") { return None; }
                (format!("vpmov{sat}{pair}"), Form::Narrow)
            } else if let Some((op, elem @ ("w" | "d" | "q"))) = name.split_once('.') {
                match op {
                    "psll" | "psrl" | "psra" => (format!("v{op}{elem}"), Form::ShiftCount),
                    "psllv" | "psrlv" | "psrav" => (format!("v{op}{elem}"), Form::Bin),
                    _ => return None,
                }
            } else {
                return None;
            }
        }
    };
    let (spec, _) = lookup_x86_intrinsic(&format!("__forge_x86_{base}_{bits}"))
        .or_else(|| lookup_x86_intrinsic(&format!("__forge_x86_{base}_{bits}_0")))?;
    (spec.req != X86Req::NONE).then_some((base, form, bits))
}

#[cfg(test)]
pub(super) fn is_tier1(rest: &str) -> bool { tier1(rest).is_some() }

/// Lowers tier-1 `llvm.x86.avx512.*` natively when enabled, else via exact lane model.
pub(super) fn codegen_x86_avx512<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>, rest: &str, args: &[Spanned<Operand<'tcx>>], ret: CPlace<'tcx>,
) -> bool {
    let Some(rest) = rest.strip_prefix("avx512.") else { return false };
    let Some((base, form, bits)) = tier1(rest) else { return false };
    let e = evex(fx);
    let op = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: usize| codegen_operand(fx, &args[i].node);
    match form {
        Form::UnaryMask => {
            // 14-bit estimates are hardware-defined; emit the instruction even under `FORGE_NO_V512=1`.
            let f = fn_has_avx512f(fx);
            let any = Evex { f, vl: f && has_x86_feature(fx, "avx512vl"), ..e };
            let Some(name) = any.pseudo(&base, bits, None) else { return false };
            native(fx, form, &name, bits, args, ret);
            true
        }
        Form::TernLog => {
            let Some(imm) = const_arg(fx, args, 3) else { return false };
            let Some(name) = e.pseudo(&base, bits, Some(imm as u8)) else { return false };
            let ops: Vec<_> = (0..3).map(|i| op(fx, i)).collect();
            let v: Vec<_> = ops.into_iter().map(|c| load_vec(fx, c, bits)).collect();
            let r = fx.lib_call(&name, &[vty(bits); 3], &[vty(bits)], &v)[0];
            write_vec(fx, ret, r);
            true
        }
        Form::RoundScale => {
            let Some(imm) = const_arg(fx, args, 1).and_then(|i| u8::try_from(i).ok()) else { return false };
            if let Some(name) = e.pseudo(&base, bits, Some(imm)) {
                let (v, (x, src, m)) = (vty(bits), (op(fx, 0), op(fx, 2), op(fx, 3)));
                let (a, s) = (load_vec(fx, x, bits), load_vec(fx, src, bits));
                let k = m.load_scalar(fx);
                let kt = fx.bcx.ty(k);
                let r = fx.lib_call(&name, &[v, v, kt], &[v], &[a, s, k])[0];
                write_vec(fx, ret, r);
            } else {
                round_scale_packed(fx, imm, args, ret);
            }
            true
        }
        Form::CmpMask => {
            let Some(pred) = const_arg(fx, args, 2).filter(|p| (0..32).contains(p)) else { return false };
            let BackendRepr::Scalar(s) = ret.layout().backend_repr else { return false };
            let rty = fx.scalar_ty(s);
            let (x, y, m) = (op(fx, 0), op(fx, 1), op(fx, 3));
            let mask = m.load_scalar(fx);
            let r = if let Some(name) = e.pseudo(&base, bits, Some(pred as u8)) {
                let (a, b) = (load_vec(fx, x, bits), load_vec(fx, y, bits));
                fx.lib_call(&name, &[vty(bits); 2], &[rty], &[a, b])[0]
            } else if v256_enabled(fx) {
                cmp_mask_avx(fx, base.starts_with("vcmpps"), bits, pred as u8, x, y, rty)
            } else {
                return false;
            };
            let r = fx.bcx.band(r, mask);
            ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
            true
        }
        _ => {
            if let Some(name) = e.pseudo(&base, bits, None) {
                native(fx, form, &name, bits, args, ret);
            } else {
                emulate(fx, form, &base, bits, args, ret);
            }
            true
        }
    }
}

fn native<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, form: Form, name: &str, bits: u32, args: &[Spanned<Operand<'tcx>>], ret: CPlace<'tcx>) {
    let v = vty(bits);
    let ops: Vec<_> = args.iter().map(|a| codegen_operand(fx, &a.node)).collect();
    let r = match form {
        Form::Bin => {
            let (a, b) = (load_vec(fx, ops[0], bits), load_vec(fx, ops[1], bits));
            fx.lib_call(name, &[v, v], &[v], &[a, b])[0]
        }
        Form::ShiftCount => {
            let (a, c) = (load_vec(fx, ops[0], bits), load_vec(fx, ops[1], 128));
            fx.lib_call(name, &[v, Type::V128], &[v], &[a, c])[0]
        }
        Form::Permi2 => {
            let (a, idx, b) = (load_vec(fx, ops[0], bits), load_vec(fx, ops[1], bits), load_vec(fx, ops[2], bits));
            fx.lib_call(name, &[v; 3], &[v], &[a, idx, b])[0]
        }
        Form::Compress | Form::Expand | Form::Narrow | Form::UnaryMask => {
            let out_bits = (ret.layout().size.bytes() * 8) as u32;
            let out = vty(out_bits);
            let (a, src, k) = (load_vec(fx, ops[0], bits), load_vec(fx, ops[1], out_bits), ops[2].load_scalar(fx));
            let kt = fx.bcx.ty(k);
            fx.lib_call(name, &[v, out, kt], &[out], &[a, src, k])[0]
        }
        Form::TernLog | Form::CmpMask | Form::RoundScale => unreachable!(),
    };
    write_vec(fx, ret, r);
}

fn cmp_mask_avx<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>, ps: bool, bits: u32, pred: u8, x: CValue<'tcx>, y: CValue<'tcx>, rty: Type,
) -> Value {
    let shape = |b: u32| VecShape::with_lane(if ps { Type::F32 } else { Type::F64 }, b).expect("float shape");
    let cmp = |fx: &mut FunctionCx<'_, '_, 'tcx>, b: u32, a: Value, c: Value| -> Value {
        let stem = match (ps, b) { (true, 256) => "cmpps_256", (false, 256) => "cmppd_256", (true, _) => "vcmpps_128", (false, _) => "vcmppd_128" };
        let m = fx.lib_call(&format!("__forge_x86_{stem}_{pred}"), &[vty(b); 2], &[vty(b)], &[a, c])[0];
        let m = fx.bcx.vbitmask(shape(b), m);
        fx.bcx.int_cast(m, Type::I64, false)
    };
    let r = if bits == 512 {
        let halves = |fx: &mut FunctionCx<'_, '_, 'tcx>, v: CValue<'tcx>| match v.try_scalar() {
            Some(val) if fx.bcx.ty(val) == Type::V512 => (fx.bcx.vhalf(false, val), fx.bcx.vhalf(true, val)),
            _ => {
                let p = mem(fx, v);
                let hi = p.offset_i64(fx, 32);
                (p.load(fx, Type::V256, MemFlags::default()), hi.load(fx, Type::V256, MemFlags::default()))
            }
        };
        let ((alo, ahi), (blo, bhi)) = (halves(fx, x), halves(fx, y));
        let (lo, hi) = (cmp(fx, 256, alo, blo), cmp(fx, 256, ahi, bhi));
        let sh = fx.bcx.iconst(Type::I64, if ps { 8 } else { 4 });
        let hi = fx.bcx.ishl(hi, sh);
        fx.bcx.bor(lo, hi)
    } else {
        let (a, b) = (load_vec(fx, x, bits), load_vec(fx, y, bits));
        cmp(fx, bits, a, b)
    };
    fx.bcx.int_cast(r, rty, false)
}

// --------------------------------------------------- lane-by-lane models

fn rd(fx: &mut FunctionCx<'_, '_, '_>, p: Pointer, ty: Type, i: u64) -> Value {
    p.offset_i64(fx, (i * u64::from(ty.bytes())) as i64).load(fx, ty, MemFlags::default())
}

/// Lane `idx` (an `i64`) of `p`, read as `ty`.
fn rd_dyn(fx: &mut FunctionCx<'_, '_, '_>, p: Pointer, ty: Type, idx: Value) -> Value {
    let off = fx.bcx.imul_imm(idx, i64::from(ty.bytes()));
    p.offset_value(fx, off).load(fx, ty, MemFlags::default())
}

fn wr_dyn(fx: &mut FunctionCx<'_, '_, '_>, p: Pointer, idx: Value, v: Value) {
    let ty = fx.bcx.ty(v);
    let off = fx.bcx.imul_imm(idx, i64::from(ty.bytes()));
    p.offset_value(fx, off).store(fx, v, MemFlags::default());
}

/// Writes `lanes` (each its own type) to `ret`, after every input is read.
fn finish<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, ret: CPlace<'tcx>, lanes: Vec<Value>) {
    let d = dest(fx, ret);
    let mut off = 0i64;
    for v in lanes {
        let ty = fx.bcx.ty(v);
        d.ptr.offset_i64(fx, off).store(fx, v, MemFlags::default());
        off += i64::from(ty.bytes());
    }
    finish_dest(fx, d);
}

fn ext(fx: &mut FunctionCx<'_, '_, '_>, v: Value, to: Type, signed: bool) -> Value {
    if fx.bcx.ty(v) == to { v } else { fx.bcx.int_cast(v, to, signed) }
}

/// `v` clamped to `[lo, hi]`, signed.
fn clamp_s(fx: &mut FunctionCx<'_, '_, '_>, v: Value, lo: i64, hi: i64) -> Value {
    let ty = fx.bcx.ty(v);
    let (l, h) = (fx.bcx.iconst(ty, lo), fx.bcx.iconst(ty, hi));
    let below = fx.bcx.icmp(IntCC::Slt, v, l);
    let v = fx.bcx.select(below, l, v);
    let above = fx.bcx.icmp(IntCC::Sgt, v, h);
    fx.bcx.select(above, h, v)
}

/// Bit `i` of the integer mask `k` (an `i64`) as a boolean.
fn mask_bit(fx: &mut FunctionCx<'_, '_, '_>, k: Value, i: u64) -> Value {
    let sh = fx.bcx.iconst(Type::I64, i as i64);
    let b = fx.bcx.ushr(k, sh);
    let b = fx.bcx.band_imm(b, 1);
    fx.bcx.icmp_imm(IntCC::Ne, b, 0)
}

/// A lane shift by `count` (any integer type, read unsigned), with the
/// instructions' out-of-range rule: a logical shift by the lane width or
/// more gives zero, an arithmetic one the sign.
fn shift_lane(fx: &mut FunctionCx<'_, '_, '_>, op: &str, a: Value, count: Value, w: u32) -> Value {
    let wide = if w < 32 { Type::I32 } else { int_ty(w) };
    let c = ext(fx, count, Type::I64, false);
    let max = fx.bcx.iconst(Type::I64, i64::from(w) - 1);
    let big = fx.bcx.icmp(IntCC::Ugt, c, max);
    let c = fx.bcx.select(big, max, c);
    let c = ext(fx, c, wide, false);
    let r = match op {
        "psll" | "psllv" => {
            let a = ext(fx, a, wide, false);
            let r = fx.bcx.ishl(a, c);
            let z = fx.bcx.iconst(wide, 0);
            fx.bcx.select(big, z, r)
        }
        "psrl" | "psrlv" => {
            let a = ext(fx, a, wide, false);
            let r = fx.bcx.ushr(a, c);
            let z = fx.bcx.iconst(wide, 0);
            fx.bcx.select(big, z, r)
        }
        _ => {
            let a = ext(fx, a, wide, true);
            fx.bcx.sshr(a, c)
        }
    };
    ext(fx, r, int_ty(w), false)
}

/// The exact model of a tier-1 instruction, lane by lane through memory.
fn emulate<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    form: Form,
    base: &str,
    bits: u32,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
) {
    let ops: Vec<CValue<'tcx>> = args.iter().map(|a| codegen_operand(fx, &a.node)).collect();
    let ptrs: Vec<Pointer> = ops.iter().map(|&o| mem(fx, o)).collect();
    let in_w = lane_bits(fx, ops[0].layout().ty);
    let n = u64::from(bits / in_w);
    let it = int_ty(in_w);
    let pa = ptrs[0];
    let mut out = Vec::new();
    match form {
        Form::Bin => {
            let pb = ptrs[1];
            match base {
                "vpshufb" => {
                    for i in 0..n {
                        let c = rd(fx, pb, Type::I8, i);
                        let low = fx.bcx.band_imm(c, 15);
                        let low = ext(fx, low, Type::I64, false);
                        let j = fx.bcx.iadd_imm(low, (i & !15) as i64);
                        let v = rd_dyn(fx, pa, Type::I8, j);
                        let z = fx.bcx.iconst(Type::I8, 0);
                        let neg = fx.bcx.icmp(IntCC::Slt, c, z);
                        out.push(fx.bcx.select(neg, z, v));
                    }
                }
                "vpsadbw" => {
                    for j in 0..u64::from(bits / 64) {
                        let mut s = fx.bcx.iconst(Type::I64, 0);
                        for t in 0..8 {
                            let x = rd(fx, pa, Type::I8, 8 * j + t);
                            let y = rd(fx, pb, Type::I8, 8 * j + t);
                            let (x, y) = (ext(fx, x, Type::I64, false), ext(fx, y, Type::I64, false));
                            let lt = fx.bcx.icmp(IntCC::Ult, x, y);
                            let (d0, d1) = (fx.bcx.isub(x, y), fx.bcx.isub(y, x));
                            let d = fx.bcx.select(lt, d1, d0);
                            s = fx.bcx.iadd(s, d);
                        }
                        out.push(s);
                    }
                }
                "vpmaddubsw" | "vpmaddwd" => {
                    let (iw, signed_a) = if base == "vpmaddubsw" { (8, false) } else { (16, true) };
                    for i in 0..u64::from(bits / (2 * iw)) {
                        let mut s = fx.bcx.iconst(Type::I32, 0);
                        for t in 0..2 {
                            let x = rd(fx, pa, int_ty(iw), 2 * i + t);
                            let y = rd(fx, pb, int_ty(iw), 2 * i + t);
                            let x = ext(fx, x, Type::I32, signed_a);
                            let y = ext(fx, y, Type::I32, true);
                            let p = fx.bcx.imul(x, y);
                            s = fx.bcx.iadd(s, p);
                        }
                        if iw == 8 {
                            s = clamp_s(fx, s, i64::from(i16::MIN), i64::from(i16::MAX));
                            s = ext(fx, s, Type::I16, false);
                        }
                        out.push(s);
                    }
                }
                "vpacksswb" | "vpackssdw" | "vpackuswb" | "vpackusdw" => {
                    let iw = if base.ends_with("wb") { 16 } else { 32 };
                    let ow = iw / 2;
                    let (lo, hi) = if base.starts_with("vpackss") {
                        (-(1i64 << (ow - 1)), (1i64 << (ow - 1)) - 1)
                    } else {
                        (0, (1i64 << ow) - 1)
                    };
                    let per = u64::from(128 / iw);
                    for blk in 0..u64::from(bits / 128) {
                        for p in [pa, pb] {
                            for t in 0..per {
                                let x = rd(fx, p, int_ty(iw), blk * per + t);
                                let x = clamp_s(fx, x, lo, hi);
                                out.push(ext(fx, x, int_ty(ow), false));
                            }
                        }
                    }
                }
                "vpavgb" | "vpavgw" => {
                    for i in 0..n {
                        let x = rd(fx, pa, it, i);
                        let y = rd(fx, pb, it, i);
                        let (x, y) = (ext(fx, x, Type::I32, false), ext(fx, y, Type::I32, false));
                        let s = fx.bcx.iadd(x, y);
                        let s = fx.bcx.iadd_imm(s, 1);
                        let one = fx.bcx.iconst(Type::I32, 1);
                        let s = fx.bcx.ushr(s, one);
                        out.push(ext(fx, s, it, false));
                    }
                }
                "vpmulhw" | "vpmulhuw" | "vpmulhrsw" => {
                    let signed = base != "vpmulhuw";
                    for i in 0..n {
                        let x = rd(fx, pa, Type::I16, i);
                        let y = rd(fx, pb, Type::I16, i);
                        let (x, y) = (ext(fx, x, Type::I32, signed), ext(fx, y, Type::I32, signed));
                        let p = fx.bcx.imul(x, y);
                        let r = if base == "vpmulhrsw" {
                            let s14 = fx.bcx.iconst(Type::I32, 14);
                            let t = fx.bcx.sshr(p, s14);
                            let t = fx.bcx.iadd_imm(t, 1);
                            let one = fx.bcx.iconst(Type::I32, 1);
                            fx.bcx.sshr(t, one)
                        } else {
                            let s16 = fx.bcx.iconst(Type::I32, 16);
                            if signed { fx.bcx.sshr(p, s16) } else { fx.bcx.ushr(p, s16) }
                        };
                        out.push(ext(fx, r, Type::I16, false));
                    }
                }
                "vmaxps" | "vmaxpd" | "vminps" | "vminpd" => {
                    // `a > b ? a : b` (`<` for min): `b` where either is a
                    // NaN or both are zeros, whatever their signs.
                    let ft = if base.ends_with("ps") { Type::F32 } else { Type::F64 };
                    let cc = if base.starts_with("vmax") { FloatCC::Gt } else { FloatCC::Lt };
                    for i in 0..n {
                        let x = rd(fx, pa, ft, i);
                        let y = rd(fx, pb, ft, i);
                        let take = fx.bcx.fcmp(cc, x, y);
                        out.push(fx.bcx.select(take, x, y));
                    }
                }
                "vpermilvarps" | "vpermilvarpd" => {
                    // Lane `i` is the lane of its own 128-bit block that
                    // bits 1:0 (ps) or bit 1 (pd) of `b[i]` pick.
                    let per = u64::from(128 / in_w);
                    for i in 0..n {
                        let c = rd(fx, pb, it, i);
                        let c = ext(fx, c, Type::I64, false);
                        let c = if per == 2 {
                            let one = fx.bcx.iconst(Type::I64, 1);
                            fx.bcx.ushr(c, one)
                        } else {
                            c
                        };
                        let j = fx.bcx.band_imm(c, (per - 1) as i64);
                        let j = fx.bcx.iadd_imm(j, (i & !(per - 1)) as i64);
                        out.push(rd_dyn(fx, pa, it, j));
                    }
                }
                "vpmultishiftqb" => {
                    // `(control, data)`: byte `i` of each quadword is the
                    // eight bits of the data quadword from bit
                    // `control[i] mod 64` up, wrapping around (a rotate).
                    for q in 0..u64::from(bits / 64) {
                        let data = rd(fx, pb, Type::I64, q);
                        for i in 0..8 {
                            let c = rd(fx, pa, Type::I8, 8 * q + i);
                            let c = ext(fx, c, Type::I64, false);
                            let c = fx.bcx.band_imm(c, 63);
                            let r = fx.bcx.binary(BinaryOp::Rotr, data, c);
                            out.push(ext(fx, r, Type::I8, false));
                        }
                    }
                }
                _ if base.starts_with("vpermvar") => {
                    // `(a, idx)`: lane `i` is `a[idx[i] mod n]`.
                    for i in 0..n {
                        let j = rd(fx, pb, it, i);
                        let j = ext(fx, j, Type::I64, false);
                        let j = fx.bcx.band_imm(j, (n - 1) as i64);
                        out.push(rd_dyn(fx, pa, it, j));
                    }
                }
                _ => {
                    // Variable shifts `vps{ll,rl,ra}v{w,d,q}`.
                    let op = &base[1..base.len() - 1];
                    for i in 0..n {
                        let x = rd(fx, pa, it, i);
                        let c = rd(fx, pb, it, i);
                        out.push(shift_lane(fx, op, x, c, in_w));
                    }
                }
            }
        }
        Form::ShiftCount => {
            let op = &base[1..base.len() - 1];
            let c = rd(fx, ptrs[1], Type::I64, 0);
            for i in 0..n {
                let x = rd(fx, pa, it, i);
                out.push(shift_lane(fx, op, x, c, in_w));
            }
        }
        Form::Permi2 => {
            // `(a, idx, b)`: lane `i` is `(idx[i] & n ? b : a)[idx[i] mod n]`.
            let (pi, pb) = (ptrs[1], ptrs[2]);
            for i in 0..n {
                let j = rd(fx, pi, it, i);
                let j = ext(fx, j, Type::I64, false);
                let sel = fx.bcx.band_imm(j, n as i64);
                let sel = fx.bcx.icmp_imm(IntCC::Ne, sel, 0);
                let j = fx.bcx.band_imm(j, (n - 1) as i64);
                let va = rd_dyn(fx, pa, it, j);
                let vb = rd_dyn(fx, pb, it, j);
                out.push(fx.bcx.select(sel, vb, va));
            }
        }
        Form::Compress | Form::Expand => {
            let ps = ptrs[1];
            let k = ops[2].load_scalar(fx);
            let k = ext(fx, k, Type::I64, false);
            let mut pos = fx.bcx.iconst(Type::I64, 0);
            if form == Form::Compress {
                // The selected lanes in order at `pos`, the rest of `src` after them.
                let tmp = fx.create_stack_slot(((n + 1) * u64::from(it.bytes())) as u32, it.bytes());
                for i in 0..n {
                    let x = rd(fx, pa, it, i);
                    wr_dyn(fx, tmp, pos, x);
                    let b = mask_bit(fx, k, i);
                    let b = ext(fx, b, Type::I64, false);
                    pos = fx.bcx.iadd(pos, b);
                }
                for j in 0..n {
                    let t = rd(fx, tmp, it, j);
                    let s = rd(fx, ps, it, j);
                    let jc = fx.bcx.iconst(Type::I64, j as i64);
                    let packed = fx.bcx.icmp(IntCC::Ult, jc, pos);
                    out.push(fx.bcx.select(packed, t, s));
                }
            } else {
                // The low lanes of `a` in order to the selected lanes.
                for i in 0..n {
                    let b = mask_bit(fx, k, i);
                    let x = rd_dyn(fx, pa, it, pos);
                    let s = rd(fx, ps, it, i);
                    out.push(fx.bcx.select(b, x, s));
                    let b = ext(fx, b, Type::I64, false);
                    pos = fx.bcx.iadd(pos, b);
                }
            }
        }
        Form::Narrow => {
            let ps = ptrs[1];
            let k = ops[2].load_scalar(fx);
            let k = ext(fx, k, Type::I64, false);
            let ow = lane_bits(fx, ret.layout().ty);
            let ot = int_ty(ow);
            let total = ret.layout().size.bytes() / u64::from(ow / 8);
            let sat = base.strip_prefix("vpmov").map_or("", |s| &s[..s.len() - 2]);
            for i in 0..n {
                let raw = rd(fx, pa, it, i);
                let x = narrow_lane(fx, raw, sat, it, ot, ow);
                let s = rd(fx, ps, ot, i);
                let b = mask_bit(fx, k, i);
                out.push(fx.bcx.select(b, x, s));
            }
            for _ in n..total {
                out.push(fx.bcx.iconst(ot, 0));
            }
        }
        Form::TernLog | Form::CmpMask | Form::UnaryMask | Form::RoundScale => unreachable!(),
    }
    finish(fx, ret, out);
}

/// Exact `vrndscale{p,s}{s,d}` on one `f32`/`f64` lane.
fn round_scale(fx: &mut FunctionCx<'_, '_, '_>, x: Value, imm: u8) -> Value {
    let ft = fx.bcx.ty(x);
    let (it, mant, bias, abs_mask) = if ft == Type::F32 { (Type::I32, 23, 127, i64::from(i32::MAX)) } else { (Type::I64, 52, 1023, i64::MAX) };
    let op = if imm & 4 != 0 { UnaryOp::Nearest } else { [UnaryOp::Nearest, UnaryOp::Floor, UnaryOp::Ceil, UnaryOp::FTrunc][usize::from(imm & 3)] };
    let m = i64::from(imm >> 4);
    let pow2 = |fx: &mut FunctionCx<'_, '_, '_>, e: i64| fx.bcx.fconst_bits(ft, ((bias + e) << mant) as u64);
    let bits = fx.bitcast_to(x, it);
    let abs = fx.bcx.band_imm(bits, abs_mask);
    let whole = fx.bcx.icmp_imm(IntCC::Uge, abs, (bias + mant - m) << mant);
    let r = if m == 0 {
        fx.bcx.unary(op, ft, x)
    } else {
        let up = pow2(fx, m);
        let y = fx.bcx.binary(BinaryOp::Fmul, x, up);
        let y = fx.bcx.unary(op, ft, y);
        let down = pow2(fx, -m);
        fx.bcx.binary(BinaryOp::Fmul, y, down)
    };
    let r = fx.bcx.select(whole, x, r);
    let nan = fx.bcx.icmp_imm(IntCC::Ugt, abs, (2 * bias + 1) << mant);
    let quiet = fx.bcx.iconst(it, 1 << (mant - 1));
    let q = fx.bcx.bor(bits, quiet);
    let q = fx.bitcast_to(q, ft);
    fx.bcx.select(nan, q, r)
}

fn round_scale_packed<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, imm: u8, args: &[Spanned<Operand<'tcx>>], ret: CPlace<'tcx>) {
    let (x, src, m) = (codegen_operand(fx, &args[0].node), codegen_operand(fx, &args[2].node), codegen_operand(fx, &args[3].node));
    let (l, pa, ps) = (lanes(fx, x.layout().ty), mem(fx, x), mem(fx, src));
    let k = m.load_scalar(fx);
    let k = ext(fx, k, Type::I64, false);
    let out = (0..l.count).map(|i| {
        let (a, s, b) = (rd(fx, pa, l.ty, i), rd(fx, ps, l.ty, i), mask_bit(fx, k, i));
        let r = round_scale(fx, a, imm);
        fx.bcx.select(b, r, s)
    }).collect();
    finish(fx, ret, out);
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Num { F32, F64, I32, U32, I64, U64 }

impl Num {
    fn of(s: &str) -> Option<Self> {
        Some(match s { "ps" => Self::F32, "pd" => Self::F64, "dq" => Self::I32, "udq" => Self::U32, "qq" => Self::I64, "uqq" => Self::U64, _ => return None })
    }
    fn ty(self) -> Type {
        match self { Self::F32 => Type::F32, Self::F64 => Type::F64, Self::I32 | Self::U32 => Type::I32, Self::I64 | Self::U64 => Type::I64 }
    }
    fn bits(self) -> u32 { match self { Self::F32 | Self::I32 | Self::U32 => 32, _ => 64 } }
    fn is_float(self) -> bool { matches!(self, Self::F32 | Self::F64) }
    fn signed(self) -> bool { matches!(self, Self::I32 | Self::I64) }
}

#[derive(Copy, Clone, Debug)]
struct Cvt { from: Num, to: Num, trunc: bool, masked: bool }

fn cvt_form(rest: &str) -> Option<Cvt> {
    let rest = rest.strip_prefix("avx512.")?;
    if let Some(name) = rest.strip_prefix("mask.cvt") {
        let name = [".128", ".256", ".512"].iter().find_map(|w| name.strip_suffix(w)).unwrap_or(name);
        let (trunc, name) = name.strip_prefix('t').map_or((false, name), |n| (true, n));
        let (from, to) = name.split_once('2')?;
        let (from, to) = (Num::of(from)?, Num::of(to)?);
        if from == to || (!from.is_float() && (trunc || !to.is_float())) { return None; }
        return Some(Cvt { from, to, trunc, masked: true });
    }
    let (signed, tys) = rest.strip_prefix("sitofp.round.").map(|t| (true, t)).or_else(|| rest.strip_prefix("uitofp.round.").map(|t| (false, t)))?;
    let (to, from) = tys.split_once('.')?;
    fn lane(t: &str) -> &str { t.trim_start_matches(|c: char| c == 'v' || c.is_ascii_digit()) }
    let to = match lane(to) { "f32" => Num::F32, "f64" => Num::F64, _ => return None };
    let from = match (lane(from), signed) { ("i32", true) => Num::I32, ("i32", false) => Num::U32, ("i64", true) => Num::I64, ("i64", false) => Num::U64, _ => return None };
    Some(Cvt { from, to, trunc: false, masked: false })
}

fn gather_form(rest: &str) -> Option<bool> {
    let r = rest.strip_prefix("avx512.")?;
    if r.starts_with("gather.") || r.starts_with("gather3") { Some(false) }
    else if r.starts_with("scatter.") || r.starts_with("scatterdiv") || r.starts_with("scattersiv") { Some(true) }
    else { None }
}

fn is_round_scale_scalar(rest: &str) -> bool { matches!(rest, "avx512.mask.rndscale.ss" | "avx512.mask.rndscale.sd") }

fn narrow_lane(fx: &mut FunctionCx<'_, '_, '_>, x: Value, sat: &str, it: Type, ot: Type, ow: u32) -> Value {
    let x = match sat {
        "s" => clamp_s(fx, x, -(1i64 << (ow - 1)), (1i64 << (ow - 1)) - 1),
        "us" => {
            let max = fx.bcx.iconst(it, (1i64 << ow) - 1);
            let big = fx.bcx.icmp(IntCC::Ugt, x, max);
            fx.bcx.select(big, max, x)
        }
        _ => x,
    };
    ext(fx, x, ot, false)
}

fn is_mem_compress_expand(rest: &str, prefix: &str) -> bool {
    rest.strip_prefix(prefix).and_then(|r| r.rsplit_once('.')).is_some_and(|(e, w)| matches!(e, "d" | "q" | "ps" | "pd") && matches!(w, "128" | "256" | "512"))
}
fn is_compress_store(rest: &str) -> bool { is_mem_compress_expand(rest, "avx512.mask.compress.store.") }
fn is_expand_load(rest: &str) -> bool { is_mem_compress_expand(rest, "avx512.mask.expand.load.") }

fn pmov_mem_form(rest: &str) -> Option<(&'static str, u32)> {
    let (head, width) = rest.strip_prefix("avx512.mask.")?.rsplit_once('.')?;
    if !matches!(width, "128" | "256" | "512") { return None; }
    let (kind, pair) = head.strip_suffix(".mem")?.split_once('.')?;
    let sat = match kind { "pmov" => "", "pmovs" => "s", "pmovus" => "us", _ => return None };
    let ow = match pair { "qb" | "db" | "wb" => 8, "qw" | "dw" => 16, "qd" => 32, _ => return None };
    Some((sat, ow))
}

fn fpclass_form(rest: &str) -> Option<(bool, bool)> {
    match rest {
        "avx512.fpclass.ps.128" | "avx512.fpclass.ps.256" | "avx512.fpclass.ps.512" => Some((false, false)),
        "avx512.fpclass.pd.128" | "avx512.fpclass.pd.256" | "avx512.fpclass.pd.512" => Some((false, true)),
        "avx512.mask.fpclass.ss" => Some((true, false)),
        "avx512.mask.fpclass.sd" => Some((true, true)),
        _ => None,
    }
}

fn scalar_cmp_form(rest: &str) -> Option<bool> {
    match rest { "avx512.mask.cmp.ss" | "avx512.mask.cmp.sd" => Some(false), "avx512.vcomi.ss" | "avx512.vcomi.sd" => Some(true), _ => None }
}

fn scalar_cvt_f2f_form(rest: &str) -> Option<bool> {
    match rest { "avx512.mask.cvtss2sd.round" => Some(true), "avx512.mask.cvtsd2ss.round" => Some(false), _ => None }
}

#[derive(Copy, Clone, Debug)]
struct ScalarIntCvt { from: Num, to: Num, trunc: bool }

fn scalar_cvt_int_form(rest: &str) -> Option<ScalarIntCvt> {
    let (from, to, trunc) = match rest {
        "avx512.vcvtss2si32" => (Num::F32, Num::I32, false),   "avx512.vcvtss2si64" => (Num::F32, Num::I64, false),
        "avx512.vcvtss2usi32" => (Num::F32, Num::U32, false),  "avx512.vcvtss2usi64" => (Num::F32, Num::U64, false),
        "avx512.vcvtsd2si32" => (Num::F64, Num::I32, false),   "avx512.vcvtsd2si64" => (Num::F64, Num::I64, false),
        "avx512.vcvtsd2usi32" => (Num::F64, Num::U32, false),  "avx512.vcvtsd2usi64" => (Num::F64, Num::U64, false),
        "avx512.cvttss2si" => (Num::F32, Num::I32, true),      "avx512.cvttss2si64" => (Num::F32, Num::I64, true),
        "avx512.cvttss2usi" => (Num::F32, Num::U32, true),     "avx512.cvttss2usi64" => (Num::F32, Num::U64, true),
        "avx512.cvttsd2si" => (Num::F64, Num::I32, true),      "avx512.cvttsd2si64" => (Num::F64, Num::I64, true),
        "avx512.cvttsd2usi" => (Num::F64, Num::U32, true),     "avx512.cvttsd2usi64" => (Num::F64, Num::U64, true),
        "avx512.cvtsi2ss32" => (Num::I32, Num::F32, false),    "avx512.cvtsi2ss64" => (Num::I64, Num::F32, false),
        "avx512.cvtsi2sd64" => (Num::I64, Num::F64, false),    "avx512.cvtusi2ss" => (Num::U32, Num::F32, false),
        "avx512.cvtusi642ss" => (Num::U64, Num::F32, false),   "avx512.cvtusi642sd" => (Num::U64, Num::F64, false),
        _ => return None,
    };
    Some(ScalarIntCvt { from, to, trunc })
}

fn scalar_minmax_form(rest: &str) -> Option<bool> {
    match rest {
        "avx512.mask.max.ss.round" | "avx512.mask.max.sd.round" => Some(true),
        "avx512.mask.min.ss.round" | "avx512.mask.min.sd.round" => Some(false),
        _ => None,
    }
}

fn dbpsadbw_form(rest: &str) -> Option<u32> {
    match rest { "avx512.dbpsadbw.128" => Some(128), "avx512.dbpsadbw.256" => Some(256), "avx512.dbpsadbw.512" => Some(512), _ => None }
}

#[cfg(test)]
pub(super) fn is_exact(rest: &str) -> bool {
    cvt_form(rest).is_some() || gather_form(rest).is_some() || is_round_scale_scalar(rest)
        || is_compress_store(rest) || is_expand_load(rest) || pmov_mem_form(rest).is_some()
        || fpclass_form(rest).is_some() || scalar_cmp_form(rest).is_some()
        || scalar_cvt_f2f_form(rest).is_some() || scalar_cvt_int_form(rest).is_some()
        || scalar_minmax_form(rest).is_some() || dbpsadbw_form(rest).is_some()
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Rnd { Nearest, Down, Up, Zero }

fn rounding(v: i64) -> Option<Rnd> {
    Some(match v { 4 | 8 => Rnd::Nearest, 9 => Rnd::Down, 10 => Rnd::Up, 11 => Rnd::Zero, _ => return None })
}

fn f2i(fx: &mut FunctionCx<'_, '_, '_>, x: Value, to: Num, rnd: Rnd) -> Value {
    let ft = fx.bcx.ty(x);
    let op = match rnd { Rnd::Nearest => UnaryOp::Nearest, Rnd::Down => UnaryOp::Floor, Rnd::Up => UnaryOp::Ceil, Rnd::Zero => UnaryOp::FTrunc };
    let r = fx.bcx.unary(op, ft, x);
    let bits = to.bits() as i32;
    let (lo, hi) = if to.signed() { (-(2f64.powi(bits - 1)), 2f64.powi(bits - 1)) } else { (0.0, 2f64.powi(bits)) };
    let fc = |fx: &mut FunctionCx<'_, '_, '_>, v: f64| if ft == Type::F32 { fx.bcx.f32const(v as f32) } else { fx.bcx.f64const(v) };
    let (lo, hi, it) = (fc(fx, lo), fc(fx, hi), to.ty());
    let v = fx.bcx.unary(if to.signed() { UnaryOp::FToSSat } else { UnaryOp::FToUSat }, it, r);
    let bad = fx.bcx.iconst(it, if to.signed() { i64::MIN >> (64 - bits) } else { -1 });
    let above_lo = fx.bcx.fcmp(FloatCC::Ge, r, lo);
    let v = fx.bcx.select(above_lo, v, bad);
    let below_hi = fx.bcx.fcmp(FloatCC::Lt, r, hi);
    fx.bcx.select(below_hi, v, bad)
}

fn round_toward(fx: &mut FunctionCx<'_, '_, '_>, r: Value, greater: Value, less: Value, rnd: Rnd) -> Value {
    let ft = fx.bcx.ty(r);
    let it = if ft == Type::F32 { Type::I32 } else { Type::I64 };
    let bits = fx.bitcast_to(r, it);
    let zero = fx.bcx.iconst(it, 0);
    let neg = fx.bcx.icmp(IntCC::Slt, bits, zero);
    let (one, minus) = (fx.bcx.iconst(it, 1), fx.bcx.iconst(it, -1));
    let delta = match rnd {
        Rnd::Nearest => return r,
        Rnd::Down => { let d = fx.bcx.select(neg, one, minus); fx.bcx.select(greater, d, zero) }
        Rnd::Up => { let d = fx.bcx.select(neg, minus, one); fx.bcx.select(less, d, zero) }
        Rnd::Zero => { let off = fx.bcx.select(neg, less, greater); fx.bcx.select(off, minus, zero) }
    };
    let bits = fx.bcx.iadd(bits, delta);
    fx.bitcast_to(bits, ft)
}

fn i2f(fx: &mut FunctionCx<'_, '_, '_>, x: Value, from: Num, to: Num, rnd: Rnd) -> Value {
    let ft = to.ty();
    let r = fx.bcx.unary(if from.signed() { UnaryOp::SToF } else { UnaryOp::UToF }, ft, x);
    if rnd == Rnd::Nearest { return r; }
    let xw = ext(fx, x, Type::I64, from.signed());
    let unsigned64 = from == Num::U64;
    let ri = fx.bcx.unary(if unsigned64 { UnaryOp::FToUSat } else { UnaryOp::FToSSat }, Type::I64, r);
    let (gt, lt) = if unsigned64 { (IntCC::Ugt, IntCC::Ult) } else { (IntCC::Sgt, IntCC::Slt) };
    let (mut greater, mut less) = (fx.bcx.icmp(gt, ri, xw), fx.bcx.icmp(lt, ri, xw));
    if from.bits() == 64 {
        let limit = if from.signed() { 2f64.powi(63) } else { 2f64.powi(64) };
        let limit = if ft == Type::F32 { fx.bcx.f32const(limit as f32) } else { fx.bcx.f64const(limit) };
        let big = fx.bcx.fcmp(FloatCC::Ge, r, limit);
        let (t, f) = (fx.bcx.iconst(Type::I8, 1), fx.bcx.iconst(Type::I8, 0));
        greater = fx.bcx.select(big, t, greater);
        less = fx.bcx.select(big, f, less);
    }
    round_toward(fx, r, greater, less, rnd)
}

fn demote(fx: &mut FunctionCx<'_, '_, '_>, x: Value, rnd: Rnd) -> Value {
    let r = fx.bcx.unary(UnaryOp::FDemote, Type::F32, x);
    if rnd == Rnd::Nearest { return r; }
    let rp = fx.bcx.unary(UnaryOp::FPromote, Type::F64, r);
    let (greater, less) = (fx.bcx.fcmp(FloatCC::Gt, rp, x), fx.bcx.fcmp(FloatCC::Lt, rp, x));
    round_toward(fx, r, greater, less, rnd)
}

fn require_rounding<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, rest: &str, args: &[Spanned<Operand<'tcx>>], idx: usize, span: Span) -> Rnd {
    const_arg(fx, args, idx)
        .and_then(rounding)
        .unwrap_or_else(|| fx.tcx.dcx().span_fatal(span, format!("`llvm.x86.{rest}`: the rounding must be a constant 4, 8, 9, 10 or 11")))
}

fn finish_scalar_masked<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, pa: Pointer, ps: Pointer, l: &Lanes<'tcx>, k: Value, val: Value, ret: CPlace<'tcx>) {
    let k = ext(fx, k, Type::I64, false);
    let (s, b) = (rd(fx, ps, l.ty, 0), mask_bit(fx, k, 0));
    let mut out = vec![fx.bcx.select(b, val, s)];
    for i in 1..l.count { out.push(rd(fx, pa, l.ty, i)); }
    finish(fx, ret, out);
}

/// Tier-2 AVX-512 conversions, gathers/scatters, masked memory ops, fpclass, dbpsadbw, and scalar ops.
pub(super) fn codegen_x86_avx512_exact<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    rest: &str,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
    span: Span,
) -> bool {
    if let Some(scatter) = gather_form(rest) {
        codegen_gather_scatter(fx, scatter, args, ret);
        return true;
    }
    if is_compress_store(rest) {
        if rest == "avx512.mask.compress.store.d.512"
            && let Some(name) = evex(fx).pseudo("compressstore_epi32", 512, None)
        {
            let dst = codegen_operand(fx, &args[0].node).load_scalar(fx);
            let v = codegen_operand(fx, &args[1].node);
            let v = load_v512(fx, v);
            let k = codegen_operand(fx, &args[2].node).load_scalar(fx);
            let kt = fx.bcx.ty(k);
            fx.lib_call(&name, &[Type::PTR, kt, Type::V512], &[], &[dst, k, v]);
            return true;
        }
        codegen_compress_store(fx, args);
        return true;
    }
    if is_expand_load(rest) {
        codegen_expand_load(fx, args, ret);
        return true;
    }
    if let Some((sat, ow)) = pmov_mem_form(rest) {
        codegen_pmov_mem(fx, sat, ow, args);
        return true;
    }
    if let Some((scalar, is_f64)) = fpclass_form(rest) {
        codegen_fpclass(fx, scalar, is_f64, args, ret);
        return true;
    }
    if let Some(is_comi) = scalar_cmp_form(rest) {
        codegen_scalar_cmp(fx, rest, is_comi, args, ret, span);
        return true;
    }
    if let Some(promote) = scalar_cvt_f2f_form(rest) {
        codegen_scalar_cvt_f2f(fx, rest, promote, args, ret, span);
        return true;
    }
    if let Some(c) = scalar_cvt_int_form(rest) {
        codegen_scalar_cvt_int(fx, rest, c, args, ret, span);
        return true;
    }
    if let Some(is_max) = scalar_minmax_form(rest) {
        codegen_scalar_minmax(fx, rest, is_max, args, ret, span);
        return true;
    }
    if let Some(bits) = dbpsadbw_form(rest) {
        codegen_dbpsadbw(fx, rest, bits, args, ret, span);
        return true;
    }
    if is_round_scale_scalar(rest) {
        let Some(imm) = const_arg(fx, args, 4).and_then(|i| u8::try_from(i).ok()) else {
            fx.tcx.dcx().span_fatal(span, format!("`llvm.x86.{rest}`: the immediate must be a constant byte"));
        };
        let ops: Vec<CValue<'tcx>> = args.iter().take(4).map(|a| codegen_operand(fx, &a.node)).collect();
        let l = lanes(fx, ops[0].layout().ty);
        let (pa, pb, ps) = (mem(fx, ops[0]), mem(fx, ops[1]), mem(fx, ops[2]));
        let x = rd(fx, pb, l.ty, 0);
        let r = round_scale(fx, x, imm);
        let k = ops[3].load_scalar(fx);
        finish_scalar_masked(fx, pa, ps, &l, k, r, ret);
        return true;
    }
    let Some(c) = cvt_form(rest) else { return false };
    let rnd_arg = if c.masked { (args.len() == 4).then_some(3) } else { Some(1) };
    let rnd = match rnd_arg {
        None => Rnd::Nearest,
        Some(i) => require_rounding(fx, rest, args, i, span),
    };
    let rnd = if c.trunc { Rnd::Zero } else { rnd };
    if c.masked && cvt_vex(fx, rest, rnd, args, ret) {
        return true;
    }
    let ops: Vec<CValue<'tcx>> = args.iter().map(|a| codegen_operand(fx, &a.node)).collect();
    let pa = mem(fx, ops[0]);
    let n_in = lanes(fx, ops[0].layout().ty).count;
    let n_out = lanes(fx, ret.layout().ty).count;
    let n = n_in.min(n_out);
    let masked = if c.masked {
        let ps = mem(fx, ops[1]);
        let k = ops[2].load_scalar(fx);
        Some((ps, ext(fx, k, Type::I64, false)))
    } else {
        None
    };
    let mut out = Vec::new();
    for i in 0..n {
        let x = rd(fx, pa, c.from.ty(), i);
        let v = match (c.from.is_float(), c.to.is_float()) {
            (true, false) => f2i(fx, x, c.to, rnd),
            (false, _) => i2f(fx, x, c.from, c.to, rnd),
            // `vcvtps2pd` is exact (a NaN quieted, its payload kept).
            _ if c.to == Num::F64 => fx.bcx.unary(UnaryOp::FPromote, Type::F64, x),
            _ => demote(fx, x, rnd),
        };
        out.push(match masked {
            Some((ps, k)) => {
                let s = rd(fx, ps, c.to.ty(), i);
                let b = mask_bit(fx, k, i);
                fx.bcx.select(b, v, s)
            }
            None => v,
        });
    }
    for _ in n..n_out {
        out.push(fx.bcx.iconst(int_ty(c.to.bits()), 0));
    }
    finish(fx, ret, out);
    true
}

/// A masked 512-bit conversion whose mask is constant and selects every
/// lane, and whose rounding is the `VEX` instruction's (`MXCSR`, or toward
/// zero for `cvtt*`): that instruction on each 256-bit half, in a function
/// with AVX. Returns false, having emitted nothing, otherwise.
fn cvt_vex<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, rest: &str, rnd: Rnd, args: &[Spanned<Operand<'tcx>>], ret: CPlace<'tcx>) -> bool {
    let (helper, lanes_n) = match (rest, rnd) {
        ("avx512.mask.cvtps2dq.512", Rnd::Nearest) => ("cvtps2dq_256", 16),
        ("avx512.mask.cvttps2dq.512", _) => ("cvttps2dq_256", 16),
        ("avx512.mask.cvtpd2dq.512", Rnd::Nearest) => ("cvtpd2dq_256", 8),
        ("avx512.mask.cvttpd2dq.512", _) => ("cvttpd2dq_256", 8),
        ("avx512.mask.cvtps2pd.512", _) => ("cvtps2pd_256", 8),
        ("avx512.mask.cvtpd2ps.512", Rnd::Nearest) => ("cvtpd2ps_256", 8),
        _ => return false,
    };
    if !v256_allowed() || !has_x86_feature(fx, "avx") {
        return false;
    }
    let all: i64 = (1 << lanes_n) - 1;
    if const_arg(fx, args, 2).is_none_or(|k| k & all != all) {
        return false;
    }
    let a = codegen_operand(fx, &args[0].node);
    let pa = mem(fx, a);
    let (in_half, out_half) = (a.layout().size.bytes() / 2, ret.layout().size.bytes() / 2);
    let vt = |bytes: u64| if bytes == 32 { Type::V256 } else { Type::V128 };
    let name = format!("__forge_x86_{helper}");
    let halves: Vec<Value> = (0..2)
        .map(|h| {
            let x = pa.offset_i64(fx, (h * in_half) as i64).load(fx, vt(in_half), MemFlags::default());
            fx.lib_call(&name, &[vt(in_half)], &[vt(out_half)], &[x])[0]
        })
        .collect();
    let d = dest(fx, ret);
    for (h, v) in halves.into_iter().enumerate() {
        d.ptr.offset_i64(fx, (h as u64 * out_half) as i64).store(fx, v, MemFlags::default());
    }
    finish_dest(fx, d);
    true
}

/// Emits a fault-suppressing branch `if take { body(fx) -> taken_vals } else { fallthrough_vals }`.
fn emit_masked_branch<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    take: Value,
    join_tys: &[Type],
    fallthrough: &[Value],
    body: impl FnOnce(&mut FunctionCx<'_, '_, 'tcx>) -> Vec<Value>,
) -> Vec<Value> {
    let (then_bb, next_bb) = (fx.bcx.create_block(), fx.bcx.create_block());
    let params: Vec<Value> = join_tys.iter().map(|&ty| fx.bcx.append_block_param(next_bb, ty)).collect();
    fx.bcx.brif(take, then_bb, &[], next_bb, fallthrough);
    fx.bcx.seal_block(then_bb);
    fx.bcx.switch_to_block(then_bb);
    let taken = body(fx);
    fx.bcx.jump(next_bb, &taken);
    fx.bcx.seal_block(next_bb);
    fx.bcx.switch_to_block(next_bb);
    params
}

fn codegen_gather_scatter<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, scatter: bool, args: &[Spanned<Operand<'tcx>>], ret: CPlace<'tcx>) {
    let op = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: usize| codegen_operand(fx, &args[i].node);
    let (base_i, mask_i, data_i) = if scatter { (0, 1, 3) } else { (1, 3, 0) };
    let (base, k_raw, offsets, data, scale_raw) = (op(fx, base_i).load_scalar(fx), op(fx, mask_i).load_scalar(fx), op(fx, 2), op(fx, data_i), op(fx, 4).load_scalar(fx));
    let (k, ptr_ty) = (ext(fx, k_raw, Type::I64, false), fx.ptr_ty());
    let scale = ext(fx, scale_raw, ptr_ty, false);
    let (dl, il) = (lanes(fx, data.layout().ty), lanes(fx, offsets.layout().ty));
    let (n, et) = (dl.count.min(il.count), int_ty((dl.layout.size.bytes() * 8) as u32));
    let (pd, po) = (mem(fx, data), mem(fx, offsets));
    let todo: Vec<_> = (0..n).map(|i| {
        let off = rd(fx, po, il.ty, i);
        let off = ext(fx, off, ptr_ty, true);
        let off = fx.bcx.imul(off, scale);
        (fx.bcx.iadd(base, off), mask_bit(fx, k, i), rd(fx, pd, et, i))
    }).collect();
    let d = (!scatter).then(|| dest(fx, ret));
    if let Some(d) = &d {
        let zero = fx.bcx.iconst(et, 0);
        for i in n..dl.count { d.ptr.offset_i64(fx, (i * u64::from(et.bytes())) as i64).store(fx, zero, MemFlags::default()); }
    }
    for (i, (addr, take, v)) in todo.into_iter().enumerate() {
        let at = (i as u64 * u64::from(et.bytes())) as i64;
        if let Some(d) = &d { d.ptr.offset_i64(fx, at).store(fx, v, MemFlags::default()); }
        emit_masked_branch(fx, take, &[], &[], |fx| {
            match &d {
                Some(d) => { let x = fx.bcx.load(et, MemFlags::default(), addr, 0); d.ptr.offset_i64(fx, at).store(fx, x, MemFlags::default()); }
                None => fx.bcx.store(MemFlags::default(), v, addr, 0),
            }
            vec![]
        });
    }
    if let Some(d) = d { finish_dest(fx, d); }
}

fn codegen_compress_store<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, args: &[Spanned<Operand<'tcx>>]) {
    let base = codegen_operand(fx, &args[0].node).load_scalar(fx);
    let data = codegen_operand(fx, &args[1].node);
    let k = codegen_operand(fx, &args[2].node).load_scalar(fx);
    let k = ext(fx, k, Type::I64, false);
    let dl = lanes(fx, data.layout().ty);
    let (et, pd, ptr_ty) = (int_ty((dl.layout.size.bytes() * 8) as u32), mem(fx, data), fx.ptr_ty());
    let vals: Vec<_> = (0..dl.count).map(|i| rd(fx, pd, et, i)).collect();
    let (step, mut cur) = (i64::from(et.bytes()), base);
    for (i, v) in vals.into_iter().enumerate() {
        let take = mask_bit(fx, k, i as u64);
        cur = emit_masked_branch(fx, take, &[ptr_ty], &[cur], |fx| {
            fx.bcx.store(MemFlags::default(), v, cur, 0);
            vec![fx.bcx.iadd_imm(cur, step)]
        })[0];
    }
}

fn codegen_expand_load<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, args: &[Spanned<Operand<'tcx>>], ret: CPlace<'tcx>) {
    let base = codegen_operand(fx, &args[0].node).load_scalar(fx);
    let src = codegen_operand(fx, &args[1].node);
    let k = codegen_operand(fx, &args[2].node).load_scalar(fx);
    let k = ext(fx, k, Type::I64, false);
    let dl = lanes(fx, src.layout().ty);
    let (et, ps, ptr_ty) = (int_ty((dl.layout.size.bytes() * 8) as u32), mem(fx, src), fx.ptr_ty());
    let srcs: Vec<_> = (0..dl.count).map(|i| rd(fx, ps, et, i)).collect();
    let (step, mut cur, mut out) = (i64::from(et.bytes()), base, Vec::with_capacity(dl.count as usize));
    for (i, s) in srcs.into_iter().enumerate() {
        let take = mask_bit(fx, k, i as u64);
        let res = emit_masked_branch(fx, take, &[ptr_ty, et], &[cur, s], |fx| {
            let loaded = fx.bcx.load(et, MemFlags::default(), cur, 0);
            vec![fx.bcx.iadd_imm(cur, step), loaded]
        });
        cur = res[0];
        out.push(res[1]);
    }
    finish(fx, ret, out);
}

fn codegen_pmov_mem<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, sat: &str, ow: u32, args: &[Spanned<Operand<'tcx>>]) {
    let base = codegen_operand(fx, &args[0].node).load_scalar(fx);
    let a = codegen_operand(fx, &args[1].node);
    let k = codegen_operand(fx, &args[2].node).load_scalar(fx);
    let k = ext(fx, k, Type::I64, false);
    let in_w = lane_bits(fx, a.layout().ty);
    let (it, ot, n, pa) = (int_ty(in_w), int_ty(ow), a.layout().size.bytes() / u64::from(in_w / 8), mem(fx, a));
    let vals: Vec<_> = (0..n).map(|i| { let raw = rd(fx, pa, it, i); narrow_lane(fx, raw, sat, it, ot, ow) }).collect();
    for (i, v) in vals.into_iter().enumerate() {
        let take = mask_bit(fx, k, i as u64);
        emit_masked_branch(fx, take, &[], &[], |fx| {
            fx.bcx.store(MemFlags::default(), v, base, (i as u32 * ot.bytes()) as i32);
            vec![]
        });
    }
}

/// 8-bit `VFPCLASS` mask: 0:QNaN, 1:+0, 2:-0, 3:+Inf, 4:-Inf, 5:Denormal, 6:Finite neg, 7:SNaN.
fn fpclass_bits(fx: &mut FunctionCx<'_, '_, '_>, bits: Value, is_f64: bool) -> Value {
    let (it, mant, exp_mask) = if is_f64 { (Type::I64, 52, 0x7FF) } else { (Type::I32, 23, 0xFF) };
    let (zero, sh_mant, one8) = (fx.bcx.iconst(it, 0), fx.bcx.iconst(it, mant), fx.bcx.iconst(Type::I8, 1));
    let sign = fx.bcx.icmp(IntCC::Slt, bits, zero);
    let shifted = fx.bcx.ushr(bits, sh_mant);
    let (exp, frac) = (fx.bcx.band_imm(shifted, exp_mask), fx.bcx.band_imm(bits, (1i64 << mant) - 1));
    let (exp_all1, exp_zero, frac_zero) = (fx.bcx.icmp_imm(IntCC::Eq, exp, exp_mask), fx.bcx.icmp_imm(IntCC::Eq, exp, 0), fx.bcx.icmp_imm(IntCC::Eq, frac, 0));
    let (not_sign, not_exp_all1, not_frac_zero) = (fx.bcx.bxor(sign, one8), fx.bcx.bxor(exp_all1, one8), fx.bcx.bxor(frac_zero, one8));
    let (is_nan, is_zero, is_inf) = (fx.bcx.band(exp_all1, not_frac_zero), fx.bcx.band(exp_zero, frac_zero), fx.bcx.band(exp_all1, frac_zero));
    let (not_zero, qbits) = (fx.bcx.bxor(is_zero, one8), fx.bcx.band_imm(frac, 1i64 << (mant - 1)));
    let quiet = fx.bcx.icmp_imm(IntCC::Ne, qbits, 0);
    let (not_quiet, finite_nz) = (fx.bcx.bxor(quiet, one8), fx.bcx.band(not_exp_all1, not_zero));
    let flags = [
        fx.bcx.band(is_nan, quiet), fx.bcx.band(not_sign, is_zero), fx.bcx.band(sign, is_zero), fx.bcx.band(not_sign, is_inf),
        fx.bcx.band(sign, is_inf), fx.bcx.band(exp_zero, not_frac_zero), fx.bcx.band(sign, finite_nz), fx.bcx.band(is_nan, not_quiet),
    ];
    flags.into_iter().enumerate().skip(1).fold(flags[0], |cls, (sh, bit)| {
        let s = fx.bcx.iconst(Type::I8, sh as i64);
        let placed = fx.bcx.ishl(bit, s);
        fx.bcx.bor(cls, placed)
    })
}

/// Exact `vfpclass{p,s}{s,d}` lowering.
fn codegen_fpclass<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    scalar: bool,
    is_f64: bool,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
) {
    let a = codegen_operand(fx, &args[0].node);
    let imm_raw = codegen_operand(fx, &args[1].node).load_scalar(fx);
    let imm = ext(fx, imm_raw, Type::I8, false);
    let k = if scalar {
        let k_raw = codegen_operand(fx, &args[2].node).load_scalar(fx);
        Some(ext(fx, k_raw, Type::I64, false))
    } else {
        None
    };
    let pa = mem(fx, a);
    let it = if is_f64 { Type::I64 } else { Type::I32 };
    let count = if scalar { 1 } else { lanes(fx, a.layout().ty).count };
    let mut acc = fx.bcx.iconst(Type::I64, 0);
    for i in 0..count {
        let bits = rd(fx, pa, it, i);
        let cls = fpclass_bits(fx, bits, is_f64);
        let matched = fx.bcx.band(cls, imm);
        let hit = fx.bcx.icmp_imm(IntCC::Ne, matched, 0);
        let bit = ext(fx, hit, Type::I64, false);
        let bit = if i == 0 {
            bit
        } else {
            let s = fx.bcx.iconst(Type::I64, i as i64);
            fx.bcx.ishl(bit, s)
        };
        acc = fx.bcx.bor(acc, bit);
    }
    if let Some(k) = k {
        let km = fx.bcx.band_imm(k, 1);
        acc = fx.bcx.band(acc, km);
    }
    let BackendRepr::Scalar(s) = ret.layout().backend_repr else {
        unreachable!("fpclass returns a scalar bitmask");
    };
    let rty = fx.scalar_ty(s);
    let out = ext(fx, acc, rty, false);
    ret.write_cvalue(fx, CValue::by_val(out, ret.layout()));
}

/// Exact `vcmps{s,d}` mask and `vcomis{s,d}` using the 5-bit AVX predicate.
fn codegen_scalar_cmp<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    rest: &str,
    is_comi: bool,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
    span: Span,
) {
    let Some(pred) = const_arg(fx, args, 2).filter(|p| (0..32).contains(p)) else {
        fx.tcx.dcx().span_fatal(span, "AVX comparison predicate must be an immediate in 0..32");
    };
    require_rounding(fx, rest, args, if is_comi { 3 } else { 4 }, span);
    let (x, y) = (codegen_operand(fx, &args[0].node), codegen_operand(fx, &args[1].node));
    let l = lanes(fx, x.layout().ty);
    let (px, py) = (mem(fx, x), mem(fx, y));
    let (a, b) = (rd(fx, px, l.ty, 0), rd(fx, py, l.ty, 0));
    let mut hit = avx_compare_predicate(fx, a, b, pred as u8);
    if !is_comi {
        let m_raw = codegen_operand(fx, &args[3].node).load_scalar(fx);
        let m = ext(fx, m_raw, Type::I8, false);
        let m0 = fx.bcx.band_imm(m, 1);
        hit = fx.bcx.band(hit, m0);
    }
    let BackendRepr::Scalar(s) = ret.layout().backend_repr else {
        unreachable!("scalar compare returns a scalar integer");
    };
    let out = ext(fx, hit, fx.scalar_ty(s), false);
    ret.write_cvalue(fx, CValue::by_val(out, ret.layout()));
}

/// Exact `vcvtss2sd` / `vcvtsd2ss` masked scalar conversions with rounding/SAE.
fn codegen_scalar_cvt_f2f<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    rest: &str,
    promote: bool,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
    span: Span,
) {
    let rnd = require_rounding(fx, rest, args, 4, span);
    let ops: Vec<CValue<'tcx>> = args.iter().take(4).map(|a| codegen_operand(fx, &a.node)).collect();
    let (la, lb) = (lanes(fx, ops[0].layout().ty), lanes(fx, ops[1].layout().ty));
    let (pa, pb, ps) = (mem(fx, ops[0]), mem(fx, ops[1]), mem(fx, ops[2]));
    let x = rd(fx, pb, lb.ty, 0);
    let conv = if promote { fx.bcx.unary(UnaryOp::FPromote, Type::F64, x) } else { demote(fx, x, rnd) };
    let k = ops[3].load_scalar(fx);
    finish_scalar_masked(fx, pa, ps, &la, k, conv, ret);
}

/// Exact scalar float<->integer conversions with embedded rounding or SAE.
fn codegen_scalar_cvt_int<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    rest: &str,
    c: ScalarIntCvt,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
    span: Span,
) {
    let rnd = require_rounding(fx, rest, args, if c.from.is_float() { 1 } else { 2 }, span);
    let rnd = if c.trunc { Rnd::Zero } else { rnd };
    let a = codegen_operand(fx, &args[0].node);
    let pa = mem(fx, a);
    if c.from.is_float() {
        let x = rd(fx, pa, c.from.ty(), 0);
        let v = f2i(fx, x, c.to, rnd);
        ret.write_cvalue(fx, CValue::by_val(v, ret.layout()));
    } else {
        let b = codegen_operand(fx, &args[1].node).load_scalar(fx);
        let la = lanes(fx, a.layout().ty);
        let mut out = vec![i2f(fx, b, c.from, c.to, rnd)];
        for i in 1..la.count {
            out.push(rd(fx, pa, la.ty, i));
        }
        finish(fx, ret, out);
    }
}

/// Exact scalar masked `vmaxs{s,d}` / `vmins{s,d}` with SAE.
fn codegen_scalar_minmax<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    rest: &str,
    is_max: bool,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
    span: Span,
) {
    require_rounding(fx, rest, args, 4, span);
    let ops: Vec<CValue<'tcx>> = args.iter().take(4).map(|a| codegen_operand(fx, &a.node)).collect();
    let l = lanes(fx, ops[0].layout().ty);
    let (pa, pb, ps) = (mem(fx, ops[0]), mem(fx, ops[1]), mem(fx, ops[2]));
    let (x, y) = (rd(fx, pa, l.ty, 0), rd(fx, pb, l.ty, 0));
    let take = fx.bcx.fcmp(if is_max { FloatCC::Gt } else { FloatCC::Lt }, x, y);
    let v = fx.bcx.select(take, x, y);
    let k = ops[3].load_scalar(fx);
    finish_scalar_masked(fx, pa, ps, &l, k, v, ret);
}

/// Exact `vdbpsadbw` lowering at 128, 256, and 512 bits.
fn codegen_dbpsadbw<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    rest: &str,
    bits: u32,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
    span: Span,
) {
    let Some(imm) = const_arg(fx, args, 2).and_then(|i| u8::try_from(i).ok()) else {
        fx.tcx.dcx().span_fatal(span, format!("`llvm.x86.{rest}`: the immediate must be a constant byte"));
    };
    let a = codegen_operand(fx, &args[0].node);
    let b = codegen_operand(fx, &args[1].node);
    let (pa, pb) = (mem(fx, a), mem(fx, b));
    const A_BASE: [u64; 8] = [0, 0, 4, 4, 8, 8, 12, 12];
    const B_BASE: [usize; 8] = [0, 1, 2, 3, 8, 9, 10, 11];
    let mut out = Vec::with_capacity((bits / 16) as usize);
    for blk in 0..u64::from(bits / 128) {
        let base = blk * 16;
        let mut tmp1 = Vec::with_capacity(16);
        for d in 0..4u8 {
            let src_dw = u64::from((imm >> (2 * d)) & 3);
            for t in 0..4u64 {
                tmp1.push(rd(fx, pb, Type::I8, base + src_dw * 4 + t));
            }
        }
        for j in 0..8usize {
            let mut sum = fx.bcx.iconst(Type::I16, 0);
            for t in 0..4usize {
                let raw = rd(fx, pa, Type::I8, base + A_BASE[j] + t as u64);
                let x = ext(fx, raw, Type::I16, false);
                let y = ext(fx, tmp1[B_BASE[j] + t], Type::I16, false);
                let lt = fx.bcx.icmp(IntCC::Ult, x, y);
                let (d0, d1) = (fx.bcx.isub(x, y), fx.bcx.isub(y, x));
                let diff = fx.bcx.select(lt, d1, d0);
                sum = fx.bcx.iadd(sum, diff);
            }
            out.push(sum);
        }
    }
    finish(fx, ret, out);
}

// ----------------------------------------------- generic intrinsics, masked

/// Whether the two operands are the same MIR place (a rotate is a funnel
/// shift of a value with itself).
fn same_operand<'tcx>(a: &Operand<'tcx>, b: &Operand<'tcx>) -> bool {
    match (a, b) {
        (Operand::Copy(p) | Operand::Move(p), Operand::Copy(q) | Operand::Move(q)) => p == q,
        _ => false,
    }
}

/// The opmask forms of the generic intrinsics, at 128, 256 and 512 bits:
/// `simd_select_bitmask` (`vpblendm*`), `simd_masked_load` and
/// `simd_masked_store` (fault-suppressing masked `vmovdqu*`: a lane the
/// mask clears is neither read nor written, so it cannot fault), and
/// rotates (`simd_funnel_*` of a value with itself, `vprolv*`/`vprorv*`),
/// packed dword/qword `simd_ctpop` (`vpopcntd`/`vpopcntq`), and packed
/// dword/qword `simd_ctlz` (`vplzcntd`/`vplzcntq`).
/// Returns false, having emitted nothing, when the function lacks a
/// feature or the operands do not fit.
pub(super) fn try_evex_generic<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    n: &str,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
) -> bool {
    if !matches!(
        n,
        "simd_select_bitmask" | "simd_masked_load" | "simd_masked_store" | "simd_funnel_shl" | "simd_funnel_shr" | "simd_ctpop" | "simd_ctlz"
    ) {
        return false;
    }
    let e = evex(fx);
    if !e.f {
        return false;
    }
    let arg_ty = |fx: &FunctionCx<'_, '_, 'tcx>, i: usize| fx.monomorphize(args[i].node.ty(fx.mir, fx.tcx));
    let op = |fx: &mut FunctionCx<'_, '_, 'tcx>, i: usize| codegen_operand(fx, &args[i].node);
    let elem = |w: u32| match w {
        8 => "b",
        16 => "w",
        32 => "d",
        _ => "q",
    };
    match n {
        "simd_ctpop" | "simd_ctlz" => {
            let vt = arg_ty(fx, 0);
            let Some(bits) = vec_bits(fx, vt) else { return false };
            let (count, lane) = vt.simd_size_and_type(fx.tcx);
            let w = lane_bits(fx, vt);
            if ret.layout().ty != vt || !lane.is_integral() || !matches!(w, 32 | 64) || count * u64::from(w) != u64::from(bits) {
                return false;
            }
            let r = if n == "simd_ctpop" {
                let Some(name) = e.pseudo(if w == 32 { "vpopcntd" } else { "vpopcntq" }, bits, None) else { return false };
                let x = op(fx, 0);
                let v = load_vec(fx, x, bits);
                // Every lane is active: no merge operand is read and no k register is needed.
                let k = fx.bcx.iconst(Type::I16, (1i64 << count) - 1);
                fx.lib_call(&name, &[vty(bits), vty(bits), Type::I16], &[vty(bits)], &[v, v, k])[0]
            } else {
                let Some(name) = e.pseudo(if w == 32 { "vplzcntd" } else { "vplzcntq" }, bits, None) else { return false };
                let x = op(fx, 0);
                let v = load_vec(fx, x, bits);
                fx.lib_call(&name, &[vty(bits)], &[vty(bits)], &[v])[0]
            };
            write_vec(fx, ret, r);
            true
        }
        "simd_select_bitmask" => {
            let vt = arg_ty(fx, 1);
            let Some(bits) = vec_bits(fx, vt) else { return false };
            let w = lane_bits(fx, vt);
            let mty = arg_ty(fx, 0);
            if !mty.is_integral() || fx.layout_of(mty).size.bits() < u64::from(bits / w) {
                return false;
            }
            let Some(name) = e.pseudo(&format!("vpblendm{}", elem(w)), bits, None) else { return false };
            let (m, yes, no) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let k = m.load_scalar(fx);
            let kt = fx.bcx.ty(k);
            let (yes, no) = (load_vec(fx, yes, bits), load_vec(fx, no, bits));
            // Lane `i` of the blend is its second vector's where bit `i` is set.
            let r = fx.lib_call(&name, &[kt, vty(bits), vty(bits)], &[vty(bits)], &[k, no, yes])[0];
            write_vec(fx, ret, r);
            true
        }
        "simd_masked_load" | "simd_masked_store" => {
            let load = n == "simd_masked_load";
            let (mt, vt) = (arg_ty(fx, 0), arg_ty(fx, 2));
            let (Some(bits), Some(mbits)) = (vec_bits(fx, vt), vec_bits(fx, mt)) else { return false };
            let w = lane_bits(fx, vt);
            if bits != mbits || lane_bits(fx, mt) != w {
                return false;
            }
            let base = format!("mask{}_epi{w}", if load { "load" } else { "store" });
            let Some(name) = e.pseudo(&base, bits, None) else { return false };
            let (m, p, v) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let ptr = p.load_scalar(fx);
            // Every mask lane is all ones or zero: its sign bit is the lane's bit.
            let mv = load_vec(fx, m, bits);
            let shape = VecShape::with_lane(int_ty(w), bits).expect("integer shape");
            let k = fx.bcx.vbitmask(shape, mv);
            let kt = fx.bcx.ty(k);
            let x = load_vec(fx, v, bits);
            if load {
                let r = fx.lib_call(&name, &[fx.ptr_ty(), kt, vty(bits)], &[vty(bits)], &[ptr, k, x])[0];
                write_vec(fx, ret, r);
            } else {
                fx.lib_call(&name, &[fx.ptr_ty(), kt, vty(bits)], &[], &[ptr, k, x]);
            }
            true
        }
        _ => {
            let vt = arg_ty(fx, 0);
            let Some(bits) = vec_bits(fx, vt) else { return false };
            let w = lane_bits(fx, vt);
            if !matches!(w, 32 | 64) {
                return false;
            }
            let shl = n == "simd_funnel_shl";
            if same_operand(&args[0].node, &args[1].node) {
                // A rotate: `simd_funnel_shl(a, a, n)` is `a` rotated left by
                // `n` (mod the lane width), as `vprolv*` computes it.
                let dir = if shl { "l" } else { "r" };
                let Some(name) = e.pseudo(&format!("vpro{dir}v{}", elem(w)), bits, None) else { return false };
                let (x, c) = (op(fx, 0), op(fx, 2));
                let (a, c) = (load_vec(fx, x, bits), load_vec(fx, c, bits));
                let r = fx.lib_call(&name, &[vty(bits); 2], &[vty(bits)], &[a, c])[0];
                write_vec(fx, ret, r);
                return true;
            }
            // Two vectors (or one the MIR computes twice, as stdarch's
            // rotates do): with `k = n mod w`, `a << k | b >> (w - k)` (left)
            // and `a << (w - k) | b >> k` (right). A variable shift by `w`
            // gives zero, so `k = 0` leaves `a` (left) or `b` (right).
            let (Some(sll), Some(srl)) = (
                e.pseudo(&format!("vpsllv{}", elem(w)), bits, None),
                e.pseudo(&format!("vpsrlv{}", elem(w)), bits, None),
            ) else {
                return false;
            };
            let (x, y, c) = (op(fx, 0), op(fx, 1), op(fx, 2));
            let (a, b, c) = (load_vec(fx, x, bits), load_vec(fx, y, bits), load_vec(fx, c, bits));
            let shape = VecShape::with_lane(int_ty(w), bits).expect("integer shape");
            let lane = |fx: &mut FunctionCx<'_, '_, 'tcx>, v: i64| {
                let v = fx.bcx.iconst(int_ty(w), v);
                fx.bcx.splat(shape, v)
            };
            let (mask, width) = (lane(fx, i64::from(w) - 1), lane(fx, i64::from(w)));
            let k = fx.bcx.vbinary(BinaryOp::Band, shape, c, mask);
            let inv = fx.bcx.vbinary(BinaryOp::Isub, shape, width, k);
            let (left, right) = if shl { (k, inv) } else { (inv, k) };
            let hi = fx.lib_call(&sll, &[vty(bits); 2], &[vty(bits)], &[a, left])[0];
            let lo = fx.lib_call(&srl, &[vty(bits); 2], &[vty(bits)], &[b, right])[0];
            let r = fx.bcx.vbinary(BinaryOp::Bor, shape, hi, lo);
            write_vec(fx, ret, r);
            true
        }
    }
}

// ------------------------------------------------------------- shuffles

/// Lowers 64-byte `simd_shuffle` under AVX512F via `VHalf`/`VConcat`, `vshufi64x2`, `vpshufd`, `vpermi2*`, `vpermb`, or `vpshufb`.
pub(super) fn try_v512_shuffle<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, args: &[Spanned<Operand<'tcx>>], ret: CPlace<'tcx>) -> bool {
    let e = evex(fx);
    if !e.f { return false; }
    let (in_ty, ret_ty) = (fx.monomorphize(args[0].node.ty(fx.mir, fx.tcx)), ret.layout().ty);
    let (Some(in_bits), Some(out_bits)) = (vec_bits(fx, in_ty), vec_bits(fx, ret_ty)) else { return false };
    if in_bits != 512 && out_bits != 512 { return false; }
    let lb = u64::from(lane_bits(fx, in_ty) / 8);
    if u64::from(lane_bits(fx, ret_ty) / 8) != lb { return false; }
    let (in_bytes, out_count) = (u64::from(in_bits / 8), u64::from(out_bits / 8) / lb);
    let in_count = in_bytes / lb;
    let Some(raw) = const_operand_bytes(fx, &args[2].node, out_count * 4) else { return false };
    let mut idx = Vec::with_capacity(out_count as usize);
    for i in 0..out_count as usize {
        let Ok(k) = read_target_uint(fx.tcx.data_layout.endian, &raw[i * 4..i * 4 + 4]) else { return false };
        let k = k as u64;
        if k >= 2 * in_count { return false; }
        idx.push(k);
    }
    let bidx: Vec<u64> = idx.iter().flat_map(|&k| (0..lb).map(move |t| k * lb + t)).collect();
    let b_zero = is_const_zero(fx, &args[1].node, in_bytes);
    let blocks: Option<Vec<Option<u64>>> = bidx.chunks(16).map(|c| {
        if c[0] % 16 == 0 && c.iter().enumerate().all(|(t, &b)| b == c[0] + t as u64) { Some(Some(c[0] / 16)) }
        else if b_zero && c.iter().all(|&b| b >= in_bytes) { Some(None) }
        else { None }
    }).collect();
    let in_blocks = in_bytes / 16;

    if in_bits == 512 && out_bits == 512 {
        let identity = |from: u64| idx.iter().enumerate().all(|(i, &k)| k == from + i as u64);
        if identity(0) || identity(in_count) {
            let x = codegen_operand(fx, &args[usize::from(!identity(0))].node);
            let v = load_v512(fx, x);
            write_vec(fx, ret, v);
            return true;
        }
        let one_source = idx.iter().all(|&k| k < in_count) || idx.iter().all(|&k| k >= in_count);
        if let Some(bl) = blocks.as_ref().and_then(|bl| bl.iter().copied().collect::<Option<Vec<u64>>>()) {
            let (all_a, all_b) = (bl.iter().all(|&b| b < 4), bl.iter().all(|&b| b >= 4));
            if (bl[..2].iter().all(|&b| b < 4) && bl[2..].iter().all(|&b| b >= 4)) || all_a || all_b {
                let imm = bl.iter().enumerate().fold(0u8, |acc, (i, &b)| acc | (((b % 4) as u8) << (2 * i)));
                let (x, y) = (codegen_operand(fx, &args[0].node), codegen_operand(fx, &args[1].node));
                let (a, b) = (load_v512(fx, x), load_v512(fx, y));
                let (s0, s1) = if all_b { (b, b) } else if all_a { (a, a) } else { (a, b) };
                let r = fx.lib_call(&format!("__forge_x86_vshufi64x2_512_{imm}"), &[Type::V512; 2], &[Type::V512], &[s0, s1])[0];
                write_vec(fx, ret, r);
                return true;
            }
        }
        if lb == 4 && one_source {
            let pat: Vec<u64> = idx[..4].iter().map(|&k| k % 4).collect();
            if idx.iter().enumerate().all(|(i, &k)| (k % in_count) / 4 == (i / 4) as u64 && k % 4 == pat[i % 4]) {
                let imm = pat.iter().enumerate().fold(0u8, |acc, (i, &p)| acc | ((p as u8) << (2 * i)));
                let x = codegen_operand(fx, &args[usize::from(idx[0] >= in_count)].node);
                let a = load_v512(fx, x);
                let r = fx.lib_call(&format!("__forge_x86_vpshufd_512_{imm}"), &[Type::V512], &[Type::V512], &[a])[0];
                write_vec(fx, ret, r);
                return true;
            }
        }
        for (w, base, ok) in [(8u64, "vpermi2q", true), (4, "vpermi2d", true), (2, "vpermi2w", e.bw)] {
            if !ok { continue; }
            let Some(lanes) = bidx.chunks(w as usize)
                .map(|c| (c[0] % w == 0 && c.iter().enumerate().all(|(t, &b)| b == c[0] + t as u64)).then_some(c[0] / w))
                .collect::<Option<Vec<u64>>>() else { continue };
            let mut ib = [0u8; 64];
            for (i, &l) in lanes.iter().enumerate() {
                ib[i * w as usize..(i + 1) * w as usize].copy_from_slice(&l.to_le_bytes()[..w as usize]);
            }
            let (x, y) = (codegen_operand(fx, &args[0].node), codegen_operand(fx, &args[1].node));
            let (a, b, iv) = (load_v512(fx, x), load_v512(fx, y), vconst512_bytes(fx, ib));
            let r = fx.lib_call(&format!("__forge_x86_{base}_512"), &[Type::V512; 3], &[Type::V512], &[a, iv, b])[0];
            write_vec(fx, ret, r);
            return true;
        }
        let bytes_cross_lanes = bidx.iter().enumerate().any(|(i, &b)| b < 64 && b / 16 != i as u64 / 16);
        if lb == 1 && b_zero && bytes_cross_lanes
            && in_ty.simd_size_and_type(fx.tcx).0 == 64 && ret_ty.simd_size_and_type(fx.tcx).0 == 64
            && let Some(name) = e.pseudo("vpermb_zero", 512, None)
        {
            let (mut control, mut mask) = ([0u8; 64], 0u64);
            for (i, &b) in bidx.iter().enumerate() {
                if b < 64 { control[i] = b as u8; mask |= 1 << i; }
            }
            if mask != u64::MAX {
                let x = codegen_operand(fx, &args[0].node);
                let (data, indices, k) = (load_v512(fx, x), vconst512_bytes(fx, control), fx.bcx.iconst(Type::I64, mask as i64));
                let r = fx.lib_call(&name, &[Type::V512, Type::V512, Type::I64], &[Type::V512], &[data, indices, k])[0];
                write_vec(fx, ret, r);
                return true;
            }
        }
        if e.bw && bidx.iter().enumerate().all(|(i, &b)| (b % 64) / 16 == i as u64 / 16) {
            let ctrl = |from_b: bool| {
                let mut c = [0x80u8; 64];
                for (i, &b) in bidx.iter().enumerate() { if (b >= 64) == from_b { c[i] = (b % 16) as u8; } }
                c
            };
            let mut acc: Option<Value> = None;
            for (i, (used, c)) in [(bidx.iter().any(|&b| b < 64), ctrl(false)), (bidx.iter().any(|&b| b >= 64), ctrl(true))].into_iter().enumerate() {
                if !used { continue; }
                let x = codegen_operand(fx, &args[i].node);
                let (v, cv) = (load_v512(fx, x), vconst512_bytes(fx, c));
                let r = fx.lib_call("__forge_x86_vpshufb_512", &[Type::V512; 2], &[Type::V512], &[v, cv])[0];
                acc = Some(match acc { None => r, Some(p) => fx.bcx.vbinary(BinaryOp::Bor, VecShape::I64x8, p, r) });
            }
            write_vec(fx, ret, acc.expect("a source"));
            return true;
        }
        if e.vbmi && lb == 1 && !b_zero && !one_source
            && in_ty.simd_size_and_type(fx.tcx).0 == 64 && ret_ty.simd_size_and_type(fx.tcx).0 == 64
        {
            let (x, y) = (codegen_operand(fx, &args[0].node), codegen_operand(fx, &args[1].node));
            let (a, b) = (load_v512(fx, x), load_v512(fx, y));
            let mut ib = [0u8; 64];
            for (byte, i) in ib.iter_mut().zip(bidx) { *byte = i as u8; }
            let index = vconst512_bytes(fx, ib);
            let r = fx.lib_call("__forge_x86_vpermi2b_512", &[Type::V512; 3], &[Type::V512], &[a, index, b])[0];
            write_vec(fx, ret, r);
            return true;
        }
        return false;
    }

    let Some(bl) = blocks else { return false };
    let (x, y) = (codegen_operand(fx, &args[0].node), codegen_operand(fx, &args[1].node));
    let (mut srcs, mut half_cache): ([Option<Value>; 2], [[Option<Value>; 2]; 2]) = ([None; 2], [[None; 2]; 2]);
    let mut block = |fx: &mut FunctionCx<'_, '_, 'tcx>, b: Option<u64>| -> Value {
        let Some(b) = b else { return fx.bcx.vconst(0) };
        let (s, j) = ((b / in_blocks) as usize, b % in_blocks);
        let v = *srcs[s].get_or_insert_with(|| load_vec(fx, if s == 0 { x } else { y }, in_bits));
        match in_bits {
            128 => v,
            256 => fx.bcx.vhalf(j == 1, v),
            _ => {
                let h = (j / 2) as usize;
                let half = *half_cache[s][h].get_or_insert_with(|| fx.bcx.vhalf(h == 1, v));
                fx.bcx.vhalf(j % 2 == 1, half)
            }
        }
    };
    let r = match out_bits {
        128 => block(fx, bl[0]),
        256 if in_bits == 512 && let (Some(b0), Some(b1)) = (bl[0], bl[1]) && b0 % 2 == 0 && b1 == b0 + 1 => {
            let v = load_vec(fx, if (b0 / in_blocks) == 0 { x } else { y }, 512);
            fx.bcx.vhalf((b0 % in_blocks) == 2, v)
        }
        256 => { let (lo, hi) = (block(fx, bl[0]), block(fx, bl[1])); fx.bcx.vconcat(lo, hi) }
        _ => {
            let halves: [Value; 2] = std::array::from_fn(|h| {
                let (b0, b1) = (bl[2 * h], bl[2 * h + 1]);
                if in_bits == 256 && let (Some(b0), Some(b1)) = (b0, b1) && b0 % 2 == 0 && b1 == b0 + 1 {
                    load_vec(fx, if (b0 / in_blocks) == 0 { x } else { y }, 256)
                } else {
                    let (lo, hi) = (block(fx, b0), block(fx, b1));
                    fx.bcx.vconcat(lo, hi)
                }
            });
            fx.bcx.vconcat(halves[0], halves[1])
        }
    };
    write_vec(fx, ret, r);
    true
}

#[cfg(test)]
mod tests {
    use super::{Form, tier1};

    #[test]
    fn tier1_names_map_onto_registry_entries() {
        for (rest, base, form, bits) in [
            ("pshuf.b.512", "vpshufb", Form::Bin, 512), ("psad.bw.512", "vpsadbw", Form::Bin, 512),
            ("pmaddubs.w.512", "vpmaddubsw", Form::Bin, 512), ("pmaddw.d.512", "vpmaddwd", Form::Bin, 512),
            ("packuswb.512", "vpackuswb", Form::Bin, 512), ("pavg.w.512", "vpavgw", Form::Bin, 512),
            ("pmul.hr.sw.512", "vpmulhrsw", Form::Bin, 512), ("permvar.si.512", "vpermvard", Form::Bin, 512),
            ("permvar.di.256", "vpermvarq", Form::Bin, 256), ("permvar.hi.128", "vpermvarw", Form::Bin, 128),
            ("vpermi2var.q.256", "vpermi2q", Form::Permi2, 256), ("vpermi2var.hi.512", "vpermi2w", Form::Permi2, 512),
            ("permvar.qi.512", "vpermvarb", Form::Bin, 512), ("permvar.qi.128", "vpermvarb", Form::Bin, 128),
            ("vpermi2var.qi.256", "vpermi2b", Form::Permi2, 256), ("pmultishift.qb.512", "vpmultishiftqb", Form::Bin, 512),
            ("pmultishift.qb.256", "vpmultishiftqb", Form::Bin, 256), ("pternlog.q.128", "vpternlogq", Form::TernLog, 128),
            ("psll.w.512", "vpsllw", Form::ShiftCount, 512), ("psra.q.128", "vpsraq", Form::ShiftCount, 128),
            ("psrav.q.256", "vpsravq", Form::Bin, 256), ("psllv.w.128", "vpsllvw", Form::Bin, 128),
            ("mask.compress.ps.512", "vcompressps", Form::Compress, 512), ("mask.expand.q.128", "vpexpandq", Form::Expand, 128),
            ("mask.pmov.qb.512", "vpmovqb", Form::Narrow, 512), ("mask.pmovs.dw.256", "vpmovsdw", Form::Narrow, 256),
            ("mask.pmovus.wb.128", "vpmovuswb", Form::Narrow, 128), ("mask.cmp.ps.512", "vcmpps_mask", Form::CmpMask, 512),
            ("mask.cmp.pd.128", "vcmppd_mask", Form::CmpMask, 128), ("mask.rndscale.ps.512", "vrndscaleps", Form::RoundScale, 512),
            ("mask.rndscale.ps.128", "vrndscaleps", Form::RoundScale, 128), ("mask.rndscale.pd.256", "vrndscalepd", Form::RoundScale, 256),
        ] {
            assert_eq!(tier1(rest), Some((base.to_string(), form, bits)), "`{rest}`");
        }
        for other in [
            "vpshufbitqmb.512", "psllv.d.256", "mask.pmov.qd.mem.512", "conflict.d.512", "vpdpbusd.512",
            "pshuf.b.256", "pternlog.d", "mask.compress.b.512", "mask.rndscale.ss", "mask.rndscale.sd",
        ] {
            assert_eq!(tier1(other), None, "`{other}` is not tier 1");
        }
    }
}
