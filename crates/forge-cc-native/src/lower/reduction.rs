//! Widen adjacent independent unsigned reductions while the frontend can
//! still distinguish array objects from possibly aliasing pointer arguments.
//! The reduction order within a column stays unchanged.
use super::*;
use forge_ir::VecShape::I32x4;

struct Counted {
    index: u32,
    limit: u32,
    body: S,
}
struct Product {
    coeff: E,
    rows: E,
    dest: E,
    stride: i64,
    columns: u32,
    terms: u32,
    update: B,
}

impl Lower<'_, '_> {
    fn zero_init(&self, s: S) -> Option<u32> {
        if s == NONE {
            return None;
        }
        let Stmt::Init(id, init) = self.ast.stmts[s as usize] else {
            return None;
        };
        let l = &self.ast.locals[id as usize];
        let [item] = self.ast.inits[init as usize].as_slice() else {
            return None;
        };
        (!l.memory
            && matches!(l.ty, INT | UINT)
            && matches!(self.ast.get(item.expr).op, Op::Num(0)))
        .then_some(id)
    }
    fn scalar_id(&self, e: E) -> Option<u32> {
        let Op::Local(id) = self.ast.get(e).op else {
            return None;
        };
        (!self.ast.locals[id as usize].memory).then_some(id)
    }
    // The statements of a block that do something.
    fn effective(&self, list: &[S]) -> SmallVec<[S; 4]> {
        list.iter()
            .copied()
            .filter(|&s| !matches!(self.ast.stmts[s as usize], Stmt::Indeterminate(..)))
            .collect()
    }
    fn counted(&self, s: S) -> Option<Counted> {
        let Stmt::Loop {
            pre,
            cond,
            step,
            body,
            post: false,
        } = self.ast.stmts[s as usize]
        else {
            return None;
        };
        if cond == NONE || step == NONE || body == NONE {
            return None;
        }
        let index = self.zero_init(pre)?;
        let Op::Step(x, true, _) = self.ast.get(step).op else {
            return None;
        };
        let Op::Binary(op, l, r) = self.ast.get(cond).op else {
            return None;
        };
        let Op::Num(limit @ 1..=2147483647) = self.ast.get(r).op else {
            return None;
        };
        (self.p.get(op) == "<" && self.scalar_id(l)? == index && self.scalar_id(x)? == index)
            .then_some(Counted {
                index,
                limit: limit as u32,
                body,
            })
    }
    // Require actual arrays at every dimension, with no pointer loads.
    fn subscript(&self, e: E, idx: u32, n: u32) -> Option<E> {
        let Op::Deref(addr) = self.ast.get(e).op else {
            return None;
        };
        let Op::Index(a, i) = self.ast.get(addr).op else {
            return None;
        };
        let Kind::Array(t, Some(len)) = self.ts.kind(self.ast.ty(a)) else {
            return None;
        };
        (len >= n && t.0 & VOL == 0 && self.scalar_id(i)? == idx).then_some(a)
    }
    fn array_root(&self, mut e: E, vars: [u32; 3]) -> Option<Symbol> {
        loop {
            if self.ast.ty(e).0 & VOL != 0
                || !matches!(self.ts.kind(self.ast.ty(e)), Kind::Array(..))
            {
                return None;
            }
            match self.ast.get(e).op {
                Op::Global(s) if self.ts.private_arrays.contains(&s) => return Some(s),
                Op::Deref(addr) => {
                    let Op::Index(a, i) = self.ast.get(addr).op else {
                        return None;
                    };
                    if vars.contains(&self.scalar_id(i)?) {
                        return None;
                    }
                    e = a;
                }
                _ => return None,
            }
        }
    }
    fn product(&self, s: S) -> Option<Product> {
        let outer = self.counted(s)?;
        if outer.limit % 4 != 0 {
            return None;
        }
        let Stmt::Block(list) = &self.ast.stmts[outer.body as usize] else {
            return None;
        };
        let &[init, loop_id, store] = self.effective(list).as_slice() else {
            return None;
        };
        let acc = self.zero_init(init)?;
        if self.ast.locals[acc as usize].ty != UINT {
            return None;
        }
        let inner = self.counted(loop_id)?;
        let vars = [acc, outer.index, inner.index];
        let Stmt::Eval(store) = self.ast.stmts[store as usize] else {
            return None;
        };
        let Op::Assign(eq, dst, val) = self.ast.get(store).op else {
            return None;
        };
        if self.p.get(eq) != "=" || self.scalar_id(val)? != acc || self.ast.ty(dst) != UINT {
            return None;
        }
        let dest = self.subscript(dst, outer.index, outer.limit)?;
        let output = self.array_root(dest, vars)?;
        let mut body = &self.ast.stmts[inner.body as usize];
        if let Stmt::Block(list) = body {
            let &[only] = self.effective(list).as_slice() else {
                return None;
            };
            body = &self.ast.stmts[only as usize];
        }
        let Stmt::Eval(update) = *body else {
            return None;
        };
        let Op::Assign(op, l, r) = self.ast.get(update).op else {
            return None;
        };
        let update = match self.p.get(op) {
            "+=" => B::Iadd,
            "-=" => B::Isub,
            _ => return None,
        };
        let Op::Binary(mul, a, b) = self.ast.get(r).op else {
            return None;
        };
        if self.p.get(mul) != "*"
            || self.scalar_id(l)? != acc
            || ![a, b].iter().all(|&x| self.ast.ty(x).plain() == UINT)
        {
            return None;
        }
        let (a, b) = if self.subscript(a, inner.index, inner.limit).is_some() {
            (a, b)
        } else {
            (b, a)
        };
        let coeff = self.subscript(a, inner.index, inner.limit)?;
        let row = self.subscript(b, outer.index, outer.limit)?;
        let rows = self.subscript(row, inner.index, inner.limit)?;
        if output == self.array_root(coeff, vars)? || output == self.array_root(rows, vars)? {
            return None;
        }
        Some(Product {
            coeff,
            rows,
            dest,
            columns: outer.limit,
            terms: inner.limit,
            stride: i64::from(self.ts.size(self.ast.ty(row))),
            update,
        })
    }

    pub(super) fn widen_reduction(&mut self, s: S) -> Res<bool> {
        let Some(p) = self.product(s) else {
            return Ok(false);
        };
        // Group up to eight vectors to amortize the broadcast and give the
        // target multiple independent chains. Never read a partial vector.
        let groups = if p.columns % 32 == 0 {
            8
        } else if p.columns % 16 == 0 {
            4
        } else if p.columns % 8 == 0 {
            2
        } else {
            1
        };
        let coeff = self.eval(p.coeff)?;
        let rows = self.eval(p.rows)?;
        let dest = self.eval(p.dest)?;
        let zero = self.b.iconst(Type::I64, 0);
        let empty = self.b.vconst(0);
        let outer = self.b.create_block();
        let col = self.b.append_block_param(outer, Type::I64);
        self.b.jump(outer, &[zero]);
        self.b.switch_to_block(outer);
        let base = self.b.iadd(rows, col);
        let out = self.b.iadd(dest, col);
        let inner = self.b.create_block();
        let k = self.b.append_block_param(inner, Type::I64);
        let mut sums = Values::new();
        for _ in 0..groups {
            sums.push(self.b.append_block_param(inner, Type::V128));
        }
        let mut args = Values::from_elem(empty, groups + 1);
        args[0] = zero;
        self.b.jump(inner, &args);
        self.b.switch_to_block(inner);
        let a = self.b.imul_imm(k, 4);
        let a = self.b.iadd(coeff, a);
        let a = self.b.load(Type::I32, MemFlags(0), a, 0);
        let scalar = self.b.splat(I32x4, a);
        let offset = self.b.imul_imm(k, p.stride);
        let ptr = self.b.iadd(base, offset);
        for (i, sum) in sums.iter_mut().enumerate() {
            let v = self.b.load(Type::V128, MemFlags(0), ptr, 16 * i as i32);
            let mul = self.b.vbinary(B::Imul, I32x4, scalar, v);
            *sum = self.b.vbinary(p.update, I32x4, *sum, mul);
            args[i + 1] = *sum;
        }
        args[0] = self.b.iadd_imm(k, 1);
        let more = self.b.icmp_imm(IntCC::Ult, args[0], i64::from(p.terms));
        let store = self.b.create_block();
        self.b.brif(more, inner, &args, store, &[]);
        self.b.seal_block(inner);
        self.enter(store);
        for (i, &sum) in sums.iter().enumerate() {
            self.b.store(MemFlags(0), sum, out, 16 * i as i32);
        }
        let next = self.b.iadd_imm(col, 16 * groups as i64);
        let more = self.b.icmp_imm(IntCC::Ult, next, 4 * i64::from(p.columns));
        let done = self.b.create_block();
        self.b.brif(more, outer, &[next], done, &[]);
        self.b.seal_block(outer);
        self.enter(done);
        Ok(true)
    }
}
