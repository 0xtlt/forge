//! `llvm.aarch64.*` and `llvm.x86.*`, through the table all front ends share
//! ([`forge_ir::llvm_intrinsic`]), and the vector intrinsics that need an
//! instruction of their own.

use forge_ir::llvm_intrinsic::{Lowering, OperandTy, aarch64, x86};
use forge_ir::{Type as FType, UnaryOp, Value, VecShape};

use super::consts::{self, SV, sext};
use super::error::{LResult, ReasonKind, malformed, unsupported};
use super::func::{Fx, LV};
use super::mask::Mask;
use super::target::Arch;
use super::ty::{Elem, Sc, leaves, scalar_of};
use crate::ast::{CallArg, Constant, Operand, Type};

/// The type of an operand as the table describes it: a `<N x i1>` is the
/// integer of its bits.
fn operand_ty(sc: Sc) -> Option<OperandTy> {
    match sc {
        Sc::Vec { elem, lanes } => Some(OperandTy::Vector { lane: elem.scalar_ty(), lanes }),
        _ if sc.is_odd_int() => None,
        _ => Some(OperandTy::Scalar(sc.ty())),
    }
}

impl<'a> Fx<'_, '_, 'a> {
    /// A constant integer operand, sign-extended.
    fn immediate(&mut self, arg: &CallArg<'a>) -> Option<i64> {
        let (Type::Int(bits), Operand::Const(c)) = (&arg.ty, &arg.val) else { return None };
        match consts::fold(&mut self.cx.layouts, &arg.ty, c) {
            Ok(SV::Bits(b)) => i64::try_from(sext(b, *bits)).ok(),
            _ => None,
        }
    }

    /// The integer every lane of a constant vector operand holds.
    pub(super) fn splat_immediate(&mut self, arg: &CallArg<'a>) -> Option<u64> {
        let Operand::Const(c) = &arg.val else { return None };
        let (ty, lane) = match c {
            Constant::Splat { elem_ty, elem } => (elem_ty, &**elem),
            Constant::Vector(es) if es.iter().all(|e| e == &es[0]) => (&es[0].0, &es[0].1),
            _ => return None,
        };
        match consts::fold(&mut self.cx.layouts, ty, lane) {
            Ok(SV::Bits(b)) => u64::try_from(b).ok(),
            _ => None,
        }
    }

    /// `v` as a value of type `to`: a 64-bit vector and a scalar of as many
    /// bits can stand for each other.
    fn pass_as(&mut self, v: Value, to: FType) -> Option<Value> {
        let from = self.b.ty(v);
        Some(match (from, to) {
            _ if from == to => v,
            (FType::V128, FType::F64) => self.b.extract_lane(VecShape::F64x2, v, 0),
            (FType::V128, FType::I64) => self.b.extract_lane(VecShape::I64x2, v, 0),
            (FType::F64, FType::V128) => {
                let zero = self.b.vconst(0);
                self.b.insert_lane(VecShape::F64x2, zero, 0, v)
            }
            (FType::I64, FType::V128) => self.vec_of_low(v),
            (FType::I64, FType::F64) | (FType::F64, FType::I64) => self.b.unary(UnaryOp::Bitcast, to, v),
            _ => return None,
        })
    }

    /// Lowers the target intrinsic `name` (with its `llvm.` prefix); `None`
    /// if it returns nothing.
    pub(super) fn target_intrinsic(&mut self, name: &str, ret_ty: &Type<'a>, args: &[CallArg<'a>]) -> LResult<Option<LV>> {
        let unknown = || unsupported(ReasonKind::Intrinsic, name);
        // Blood 0.0.26 uses ISB SY in its spin loops. Keep this instruction
        // impure, including when inlining a function with no other effects.
        if name == "llvm.aarch64.isb" {
            if self.cx.target.arch == Arch::AArch64
                && ret_ty.is_void()
                && let [arg] = args
                && arg.ty == Type::Int(32)
                && self.immediate(arg) == Some(15)
            {
                let symbol = format!("{}d5033fdf__", forge_ir::a64_intrinsic::A64_ASM_PREFIX);
                self.pseudo_call(&symbol, &[], &[]);
                return Ok(None);
            }
            return unknown();
        }
        let mut params = Vec::with_capacity(args.len());
        for a in args {
            match operand_ty(scalar_of(&a.ty)?) {
                Some(ty) => params.push(ty),
                None => return unknown(),
            }
        }
        if let Some(rest) = name.strip_prefix("llvm.aarch64.neon.")
            && let Some(lv) = self.one_lane_structure(rest, ret_ty, args)?
        {
            return Ok(lv);
        }
        let rets: Vec<Sc> =
            if ret_ty.is_void() { Vec::new() } else { leaves(&mut self.cx.layouts, ret_ty)?.into_iter().map(|(sc, _)| sc).collect() };
        let Some(returns) = rets.iter().map(|&sc| operand_ty(sc)).collect::<Option<Vec<_>>>() else { return unknown() };
        let arch = self.cx.target.arch;
        let mut imm = |i: usize| args.get(i).and_then(|a| self.immediate(a));
        let lowering = match arch {
            Arch::AArch64 => {
                name.strip_prefix("llvm.aarch64.").and_then(|rest| aarch64::lookup(aarch64::base_name(rest), &params, &returns, &mut imm))
            }
            Arch::X86_64 => name.strip_prefix("llvm.x86.").and_then(|rest| x86::lookup(rest, &params, &returns, &mut imm)),
        };
        let Some(lowering) = lowering else { return unknown() };
        let mut vs = Vec::with_capacity(args.len());
        for (i, ty) in lowering.operands() {
            let a = &args[i];
            let v = match self.operand(&a.ty, &a.val)? {
                LV::Mask { m, lanes } => self.mask_bits(m, lanes),
                lv => self.single(lv)?,
            };
            match self.pass_as(v, ty) {
                Some(v) => vs.push(v),
                None => return unknown(),
            }
        }
        let results = match lowering {
            Lowering::Nothing => Vec::new(),
            Lowering::Ops(ops) => vec![ops.emit(&mut self.b, &vs, false)],
            Lowering::Call(call) => {
                if let Some(f) = call.feature
                    && !self.has(f)
                {
                    return unsupported(ReasonKind::Intrinsic, format!("{name} without the feature {f}"));
                }
                let inst = self.pseudo_call(&call.symbol, &vs, &call.returns);
                (0..call.returns.len()).map(|i| self.b.func.result(inst, i)).collect()
            }
        };
        if results.len() != rets.len() {
            return unknown();
        }
        let mut out = Vec::with_capacity(rets.len());
        for (v, sc) in results.into_iter().zip(&rets) {
            match self.pass_as(v, sc.ty()) {
                Some(v) => out.push(v),
                None => return unknown(),
            }
        }
        if out.is_empty() {
            return Ok(None);
        }
        Ok(Some(match rets[0] {
            _ if matches!(ret_ty, Type::Struct { .. } | Type::NamedStruct(_) | Type::Array(..)) => LV::Agg(out.into()),
            Sc::Mask { lanes } => LV::Mask { m: Mask::Bits(out[0]), lanes },
            _ => LV::S(out[0]),
        }))
    }

    /// NEON accesses of one structure: `ldNr` gives it to every lane of `N`
    /// vectors, `ldNlane` and `stNlane` read or write one lane of each. They
    /// become one access per vector. `None` if `rest` is none of these.
    fn one_lane_structure(&mut self, rest: &str, ret_ty: &Type<'a>, args: &[CallArg<'a>]) -> LResult<Option<Option<LV>>> {
        let base = aarch64::base_name(rest);
        let load = base.starts_with("ld");
        let Some(kind) = base.strip_prefix(if load { "ld" } else { "st" }) else { return Ok(None) };
        let Some((n @ b'2'..=b'4', kind)) = kind.as_bytes().split_first() else { return Ok(None) };
        let n = usize::from(n - b'0');
        let repeat = match kind {
            b"r" if load => true,
            b"lane" => false,
            _ => return Ok(None),
        };
        let vectors = if repeat { 0 } else { n };
        if args.len() != vectors + 1 + usize::from(!repeat) {
            return malformed(format!("operands of {base}"));
        }
        let ty = match ret_ty {
            Type::Struct { .. } | Type::NamedStruct(_) if load => leaves(&mut self.cx.layouts, ret_ty)?.first().map(|l| l.0),
            _ => Some(scalar_of(&args[0].ty)?),
        };
        let Some(Sc::Vec { elem, lanes }) = ty else { return malformed(format!("type of {base}")) };
        // Half lanes are 16-bit integers to the lane operations.
        let elem = if elem == Elem::F16 { Elem::I16 } else { elem };
        let lane = if repeat { 0 } else { self.immediate(&args[n]).filter(|l| (0..i64::from(lanes)).contains(l)).unwrap_or(-1) };
        let Ok(lane) = u8::try_from(lane) else { return malformed(format!("lane of {base}")) };
        let addr = &args[args.len() - 1];
        let (ptr, off) = self.addr(&addr.ty, &addr.val)?;
        let mut vs = Vec::with_capacity(n);
        for a in &args[..vectors] {
            vs.push(self.val(&a.ty, &a.val)?);
        }
        let shape = elem.shape(FType::V128);
        for k in 0..n {
            let off = off + (k as i64) * i64::from(elem.bytes());
            if !load {
                let x = self.b.extract_lane(shape, vs[k], lane);
                self.store_sc(elem.sc(), x, ptr, off, 1, false)?;
                continue;
            }
            let x = self.load_sc(elem.sc(), ptr, off, 1, false)?;
            if repeat {
                vs.push(self.b.splat(shape, x));
            } else {
                vs[k] = self.b.insert_lane(shape, vs[k], lane, x);
            }
        }
        Ok(Some(load.then(|| LV::Agg(vs.into()))))
    }

    /// `x * y + z` on vectors, rounded once, where the target has it.
    pub(super) fn fused(&mut self, elem: Elem, xyz: [Value; 3]) -> Option<Value> {
        if !matches!(elem, Elem::F32 | Elem::F64) {
            return None;
        }
        let shape = self.shape(elem, xyz[0]);
        let call = match self.cx.target.arch {
            Arch::AArch64 if shape.bits() == 128 => aarch64::fused_multiply_add(shape),
            Arch::X86_64 if self.has(if shape.bits() == 512 { "avx512f" } else { "fma" }) => x86::fused_multiply_add(shape)?,
            _ => return None,
        };
        let vs: Vec<Value> = call.operands.iter().map(|&i| xyz[usize::from(i)]).collect();
        Some(self.pseudo(&call.symbol, &vs, call.returns[0]))
    }

    /// `x` with 32- or 64-bit lanes rotated by `by`, in one AVX-512
    /// instruction.
    pub(super) fn rotated(&mut self, left: bool, elem: Elem, x: Value, by: Value, count: Option<u64>) -> Option<Value> {
        let reg = self.b.ty(x);
        if elem.bits() < 32 || !self.has("avx512f") || (reg != FType::V512 && !self.has("avx512vl")) {
            return None;
        }
        let name = format!("__forge_x86_vpro{}", if left { 'l' } else { 'r' });
        let lane = if elem.bits() == 32 { 'd' } else { 'q' };
        Some(match count {
            Some(n) => self.pseudo(&format!("{name}{lane}_{}_{}", reg.bits(), n % u64::from(elem.bits())), &[x], reg),
            None => self.pseudo(&format!("{name}v{lane}_{}", reg.bits()), &[x, by], reg),
        })
    }

    /// `llvm.masked.load` or `llvm.masked.store` at `ptr`: the lanes the mask
    /// clears are not accessed, and a load takes them from `other`. `val`
    /// is the stored value, or `None` for a load.
    pub(super) fn masked_access(&mut self, sc: Sc, ptr: Value, m: Mask, val: Option<Value>, other: Option<Value>) -> LResult<Option<Value>> {
        let Sc::Vec { elem, lanes } = sc else { return malformed("masked access of a non-vector") };
        let (reg, bits) = (sc.ty(), elem.bits());
        let verb = if val.is_some() { "store" } else { "load" };
        let evex = self.has("avx512f") && (reg == FType::V512 || self.has("avx512vl")) && (bits >= 32 || self.has("avx512bw"));
        let full = lanes * bits == reg.bits();
        let (symbol, mask) = if full && evex {
            (format!("__forge_x86_mask{verb}_epi{bits}_{}", reg.bits()), self.mask_bits(m, lanes))
        } else if full && bits >= 32 && reg != FType::V512 && self.has("avx") {
            let kind = if bits == 32 { "ps" } else { "pd" };
            (format!("__forge_x86_mask{verb}_{kind}_{}", reg.bits()), self.mask_lanes(m, lanes, elem))
        } else {
            return unsupported(ReasonKind::Intrinsic, format!("llvm.masked.{verb} of {sc:?}"));
        };
        if let Some(val) = val {
            self.pseudo_call(&symbol, &[ptr, mask, val], &[]);
            return Ok(None);
        }
        if evex {
            let other = other.unwrap_or_else(|| self.zero(reg));
            return Ok(Some(self.pseudo(&symbol, &[ptr, mask, other], reg)));
        }
        // AVX clears the lanes it does not load.
        let v = self.pseudo(&symbol, &[ptr, mask], reg);
        Ok(Some(match other {
            Some(other) => self.mask_select(m, lanes, elem, v, other),
            None => v,
        }))
    }
}
