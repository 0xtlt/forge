//! Atomic loads, stores, read-modify-writes and fences.

use forge_ir::{AtomicOrdering as FOrd, AtomicRmwOp as FRmw, BinaryOp as FBin, IntCC, Type as FType, UnaryOp, Value};

use super::error::{LResult, ReasonKind, unsupported};
use super::func::{Fx, LV};
use super::ty::{Sc, lerr, scalar_of};
use crate::ast::{AtomicInfo, AtomicOrdering, AtomicRmwOp, InstKind, Operand, Type};

fn order(o: AtomicOrdering) -> FOrd {
    match o {
        AtomicOrdering::Unordered | AtomicOrdering::Monotonic => FOrd::Relaxed,
        AtomicOrdering::Acquire => FOrd::Acquire,
        AtomicOrdering::Release => FOrd::Release,
        AtomicOrdering::AcqRel => FOrd::AcqRel,
        AtomicOrdering::SeqCst => FOrd::SeqCst,
    }
}

/// The weakest ordering at least as strong as both.
fn join(a: FOrd, b: FOrd) -> FOrd {
    use FOrd::*;
    match (a, b) {
        (SeqCst, _) | (_, SeqCst) => SeqCst,
        (AcqRel, _) | (_, AcqRel) | (Acquire, Release) | (Release, Acquire) => AcqRel,
        (Acquire, _) | (_, Acquire) => Acquire,
        (Release, _) | (_, Release) => Release,
        (Relaxed, Relaxed) => Relaxed,
    }
}

/// `singlethread` is treated as the (stronger) system scope.
fn check_scope(scope: Option<&str>) -> LResult<()> {
    match scope {
        None | Some("singlethread" | "") => Ok(()),
        Some(s) => unsupported(ReasonKind::Atomic, format!("syncscope(\"{s}\")")),
    }
}

impl<'a> Fx<'_, '_, 'a> {
    /// The integer type that carries an atomic access of `ty`.
    fn atomic_ty(&mut self, ty: &Type<'a>, align: Option<u64>) -> LResult<(Sc, FType)> {
        let sc = scalar_of(ty)?;
        let int = match sc {
            Sc::Int(1 | 8) => FType::I8,
            Sc::Int(16) | Sc::Half => FType::I16,
            Sc::Int(32) | Sc::Float => FType::I32,
            Sc::Int(64) | Sc::Ptr | Sc::Double => FType::I64,
            other => return unsupported(ReasonKind::Atomic, format!("atomic access of {other:?}")),
        };
        let align = match align {
            Some(a) => a,
            None => self.cx.layouts.size_of(ty).map_err(lerr)?,
        };
        if align < u64::from(int.bytes()) {
            return unsupported(ReasonKind::Atomic, format!("atomic access of {} bytes aligned to {align}", int.bytes()));
        }
        Ok((sc, int))
    }

    fn atomic_bits(&mut self, sc: Sc, int: FType, v: Value) -> Value {
        if sc.is_float() { self.b.unary(UnaryOp::Bitcast, int, v) } else { v }
    }

    fn atomic_value(&mut self, sc: Sc, v: Value) -> Value {
        match sc {
            Sc::Int(bits) => self.norm(v, bits),
            s if s.is_float() => self.b.unary(UnaryOp::Bitcast, s.ty(), v),
            _ => v,
        }
    }

    pub(super) fn atomic_load(
        &mut self,
        ty: &Type<'a>,
        ptr_ty: &Type<'a>,
        ptr: &Operand<'a>,
        align: Option<u64>,
        info: &AtomicInfo<'a>,
    ) -> LResult<LV> {
        check_scope(info.syncscope)?;
        let (sc, int) = self.atomic_ty(ty, align)?;
        let addr = self.val(ptr_ty, ptr)?;
        let v = self.b.atomic_load(int, order(info.ordering), addr);
        Ok(LV::S(self.atomic_value(sc, v)))
    }

    pub(super) fn atomic_store(
        &mut self,
        ty: &Type<'a>,
        val: &Operand<'a>,
        ptr_ty: &Type<'a>,
        ptr: &Operand<'a>,
        align: Option<u64>,
        info: &AtomicInfo<'a>,
    ) -> LResult<()> {
        check_scope(info.syncscope)?;
        let (sc, int) = self.atomic_ty(ty, align)?;
        let v = self.val(ty, val)?;
        let v = self.atomic_bits(sc, int, v);
        let addr = self.val(ptr_ty, ptr)?;
        self.b.atomic_store(order(info.ordering), v, addr);
        Ok(())
    }

    pub(super) fn fence(&mut self, scope: Option<&str>, o: AtomicOrdering) -> LResult<()> {
        check_scope(scope)?;
        self.b.fence(order(o));
        Ok(())
    }

    pub(super) fn cmpxchg(&mut self, kind: &InstKind<'a>) -> LResult<LV> {
        let InstKind::CmpXchg { ptr_ty, ptr, cmp_ty, cmp, new_ty, new, syncscope, success_ordering, failure_ordering, align, .. } = kind
        else {
            unreachable!("caller matched a cmpxchg")
        };
        check_scope(*syncscope)?;
        let (sc, int) = self.atomic_ty(cmp_ty, *align)?;
        let addr = self.val(ptr_ty, ptr)?;
        let expected = self.val(cmp_ty, cmp)?;
        let new = self.val(new_ty, new)?;
        let (expected, new) = (self.atomic_bits(sc, int, expected), self.atomic_bits(sc, int, new));
        let old = self.b.atomic_cas(join(order(*success_ordering), order(*failure_ordering)), addr, expected, new);
        let ok = self.b.icmp(IntCC::Eq, old, expected);
        let old = self.atomic_value(sc, old);
        Ok(LV::Agg([old, ok].into()))
    }

    pub(super) fn atomic_rmw(&mut self, kind: &InstKind<'a>) -> LResult<LV> {
        let InstKind::AtomicRmw { op, ptr_ty, ptr, val_ty, val, syncscope, ordering, align, .. } = kind else {
            unreachable!("caller matched an atomicrmw")
        };
        check_scope(*syncscope)?;
        let (sc, int) = self.atomic_ty(val_ty, *align)?;
        if matches!(sc, Sc::Int(1)) {
            return unsupported(ReasonKind::Atomic, "atomicrmw on i1");
        }
        let addr = self.val(ptr_ty, ptr)?;
        let v = self.val(val_ty, val)?;
        let o = order(*ordering);
        let direct = match op {
            AtomicRmwOp::Xchg => Some(FRmw::Xchg),
            AtomicRmwOp::Add => Some(FRmw::Add),
            AtomicRmwOp::Sub => Some(FRmw::Sub),
            AtomicRmwOp::And => Some(FRmw::And),
            AtomicRmwOp::Nand => Some(FRmw::Nand),
            AtomicRmwOp::Or => Some(FRmw::Or),
            AtomicRmwOp::Xor => Some(FRmw::Xor),
            AtomicRmwOp::Max => Some(FRmw::Smax),
            AtomicRmwOp::Min => Some(FRmw::Smin),
            AtomicRmwOp::UMax => Some(FRmw::Umax),
            AtomicRmwOp::UMin => Some(FRmw::Umin),
            _ => None,
        };
        if let Some(f) = direct {
            let x = self.atomic_bits(sc, int, v);
            let old = self.b.atomic_rmw(f, o, addr, x);
            return Ok(LV::S(self.atomic_value(sc, old)));
        }
        let float = matches!(
            op,
            AtomicRmwOp::FAdd | AtomicRmwOp::FSub | AtomicRmwOp::FMax | AtomicRmwOp::FMin | AtomicRmwOp::FMaximum | AtomicRmwOp::FMinimum
        );
        if matches!(op, AtomicRmwOp::FMaximumNum | AtomicRmwOp::FMinimumNum) || float != sc.is_float() {
            return unsupported(ReasonKind::Atomic, format!("atomicrmw {op:?} on {sc:?}"));
        }
        // A compare-and-swap loop: `head(old)` computes the new value and
        // retries with what it found until the swap succeeds.
        let first = self.b.atomic_load(int, FOrd::Relaxed, addr);
        let head = self.b.create_block();
        let done = self.b.create_block();
        self.b.jump(head, &[first]);
        let old = self.b.append_block_param(head, int);
        self.b.switch_to_block(head);
        let cur = self.atomic_value(sc, old);
        let new = match op {
            AtomicRmwOp::FAdd => self.b.binary(FBin::Fadd, cur, v),
            AtomicRmwOp::FSub => self.b.binary(FBin::Fsub, cur, v),
            AtomicRmwOp::FMax => self.b.binary(FBin::Fmax, cur, v),
            AtomicRmwOp::FMin => self.b.binary(FBin::Fmin, cur, v),
            AtomicRmwOp::FMaximum => self.ieee_minmax(true, cur, v),
            AtomicRmwOp::FMinimum => self.ieee_minmax(false, cur, v),
            AtomicRmwOp::UIncWrap => {
                let wrap = self.b.icmp(IntCC::Uge, cur, v);
                let next = self.b.iadd_imm(cur, 1);
                let zero = self.b.iconst(int, 0);
                self.b.select(wrap, zero, next)
            }
            AtomicRmwOp::UDecWrap => {
                let zero = self.b.icmp_imm(IntCC::Eq, cur, 0);
                let above = self.b.icmp(IntCC::Ugt, cur, v);
                let wrap = self.b.bor(zero, above);
                let next = self.b.iadd_imm(cur, -1);
                self.b.select(wrap, v, next)
            }
            AtomicRmwOp::USubCond | AtomicRmwOp::USubSat => {
                let enough = self.b.icmp(IntCC::Uge, cur, v);
                let diff = self.b.isub(cur, v);
                let other = if *op == AtomicRmwOp::USubCond { cur } else { self.b.iconst(int, 0) };
                self.b.select(enough, diff, other)
            }
            _ => unreachable!("handled above"),
        };
        let new = self.atomic_bits(sc, int, new);
        let found = self.b.atomic_cas(o, addr, old, new);
        let ok = self.b.icmp(IntCC::Eq, found, old);
        self.b.brif(ok, done, &[], head, &[found]);
        self.b.seal_block(head);
        self.b.seal_block(done);
        self.b.switch_to_block(done);
        Ok(LV::S(cur))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joined_orderings() {
        assert_eq!(join(FOrd::Release, FOrd::Acquire), FOrd::AcqRel);
        assert_eq!(join(FOrd::Relaxed, FOrd::Acquire), FOrd::Acquire);
        assert_eq!(join(FOrd::AcqRel, FOrd::SeqCst), FOrd::SeqCst);
        assert_eq!(join(FOrd::Relaxed, FOrd::Relaxed), FOrd::Relaxed);
        assert!(check_scope(Some("singlethread")).is_ok());
        assert!(check_scope(Some("agent")).is_err());
    }
}
