//! GNU vector builtins with compile-time lane selection and scalar conversion.
use super::*;

impl Parser<'_> {
    pub(super) fn vector_shuffle(&mut self) -> Res<E> {
        self.pos += 1;
        self.expect("(")?;
        let a = self.expr(2)?;
        self.expect(",")?;
        let b = self.expr(2)?;
        let t = self.body.ty(a).plain();
        let Some((lane, n)) = t.lanes() else {
            fail!("expected a vector in __builtin_shufflevector");
        };
        if t != self.body.ty(b).plain() {
            fail!("input vectors of __builtin_shufflevector must have the same type");
        }
        let mut order = [0; 32];
        let mut count = 0;
        while self.eat(",") {
            let item = self.expr(2)?;
            let index = self.required_integer(item)?;
            if !(-1..2 * i64::from(n)).contains(&index) || count == order.len() {
                fail!("invalid lane in __builtin_shufflevector");
            }
            // -1 permits an arbitrary lane. Choose the first one.
            order[count] = index.max(0) as u8;
            count += 1;
        }
        self.expect(")")?;
        let bytes = count as u32 * lane.ir().bytes();
        let result = Ty::vector(lane, bytes)
            .filter(|_| {
                if self.ts.x86 {
                    bytes >= 16
                } else {
                    bytes <= 16
                }
            })
            .ok_or("unsupported result width of __builtin_shufflevector")?;
        let i = self.body.shuffles.len();
        self.body.shuffles.push(order);
        Ok(self.body.expr(result, Op::Shuffle(a, b, i as u32)))
    }

    pub(super) fn vector_convert(&mut self) -> Res<E> {
        self.pos += 1;
        self.expect("(")?;
        let arg = self.expr(2)?;
        self.expect(",")?;
        let result = self.type_name()?.plain();
        self.expect(")")?;
        let (Some((_, n)), Some((_, m))) = (self.body.ty(arg).lanes(), result.lanes()) else {
            fail!("expected vector types in __builtin_convertvector");
        };
        if n != m {
            fail!("vectors of __builtin_convertvector need the same lane count");
        }
        Ok(self.body.expr(result, Op::ConvertVector(arg)))
    }
}

impl Parser<'_> {
    /// Resolve the overload while both the signedness and the number of
    /// live lanes are still known. The backend works on whole registers.
    pub(super) fn neon(&mut self, name: &str) -> Res<E> {
        use forge_ir::{
            BinaryOp as B, Signature, Type,
            llvm_intrinsic::{Ops, aarch64},
        };
        self.pos += 1;
        self.expect("(")?;
        if name == "__builtin_forge_neon_check" {
            let value = self.const_expr()?;
            self.expect(",")?;
            let low = self.const_expr()?;
            self.expect(",")?;
            let high = self.const_expr()?;
            self.expect(")")?;
            if !(low..=high).contains(&value) {
                fail!("invalid immediate in Arm vector operation");
            }
            return Ok(self.body.expr(INT, Op::Num(value)));
        }
        let a = self.expr(2)?;
        let ty = self.body.ty(a).plain();
        let Some((lane, n)) = ty.lanes() else {
            fail!("expected a vector in '{name}'");
        };
        let shape = ty.shape().unwrap();
        let full = ty.ir() == Type::V128;
        let signed = lane.signed();
        let bits = lane.ir().bits();
        let mut args = SmallVec::new();
        args.push(a);
        let (ret, count, op) = match name {
            "__builtin_forge_neon_lane" => {
                self.expect(",")?;
                let index = self.const_expr()?;
                if !(0..i64::from(n)).contains(&index) {
                    fail!("invalid lane in Arm vector operation");
                }
                (lane, 1, Neon::Lane(index as u8))
            }
            _ if !lane.integer() => fail!("expected integer lanes in '{name}'"),
            "__builtin_forge_neon_tbl1" | "__builtin_forge_neon_tbl2" if full && bits == 8 => {
                let tables = if name.ends_with('1') { 1 } else { 2 };
                (
                    ty,
                    tables + 1,
                    Neon::Ops(Ops::Table {
                        tables,
                        extend: false,
                    }),
                )
            }
            "__builtin_forge_neon_pairwise_long" if full && bits < 64 => {
                self.expect(",")?;
                let wide = self.type_name()?.plain();
                if wide.ir() != Type::V128
                    || !wide
                        .lanes()
                        .is_some_and(|(to, m)| to.integer() && to.signed() == signed && 2 * m == n)
                {
                    fail!("wrong result type for widening pairwise sum");
                }
                (
                    wide,
                    1,
                    Neon::Ops(Ops::PairwiseLong {
                        shape: wide.shape().unwrap(),
                        signed,
                        accumulate: false,
                    }),
                )
            }
            "__builtin_reduce_add" => (
                lane,
                1,
                Neon::Ops(Ops::Across {
                    op: B::Iadd,
                    shape,
                    full,
                    signed,
                    to: lane.ir(),
                }),
            ),
            "__builtin_elementwise_min" | "__builtin_elementwise_max" if bits < 64 => {
                let op = match (signed, name.ends_with("max")) {
                    (true, true) => B::Smax,
                    (true, false) => B::Smin,
                    (false, true) => B::Umax,
                    (false, false) => B::Umin,
                };
                (ty, 2, Neon::Ops(Ops::Lanes { op, shape }))
            }
            "__builtin_elementwise_add_sat" | "__builtin_elementwise_sub_sat" => {
                let call =
                    aarch64::saturating(name == "__builtin_elementwise_add_sat", signed, bits);
                let sig = Signature::new(&call.params, &call.returns);
                let id = self
                    .m
                    .declare_func(&call.symbol, sig.clone(), Linkage::Import);
                if self.m.decls.func(id).sig != sig {
                    fail!("conflicting declaration for '{name}'");
                }
                self.m.decls.funcs[id.index()].nounwind = true;
                (ty, 2, Neon::Call(id))
            }
            _ => fail!("unsupported lanes in '{name}'"),
        };
        for _ in 1..count {
            self.expect(",")?;
            let b = self.expr(2)?;
            if self.body.ty(b).plain() != ty {
                fail!("mismatched vector types in '{name}'");
            }
            args.push(b);
        }
        self.expect(")")?;
        let i = self.body.args.len() as u32;
        self.body.args.push(args);
        Ok(self.body.expr(ret, Op::Neon(op, i)))
    }
}
