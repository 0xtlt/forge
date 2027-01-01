//! Vectors wider than the registers of the function's target, taken apart.
//!
//! Clang and Zig also write vectors wider than any register (a `@Vector(16,
//! u32)` of `std.crypto.chacha20` on AArch64), for LLVM to split. The lowering
//! makes `v256` and `v512` values of them as if the target had AVX-512;
//! [`narrow`] then replaces each by its parts of the widest register there is,
//! lowest first. A wide value only moves through the operations below: the
//! pseudo-calls of the x86 back end are made for a function that enables
//! their feature, which has the registers too.

use forge_ir::{BinaryOp, BlockCall, Function, Inst, InstData, Type, UnaryOp, Value, ValueDef, VecShape};

use super::error::{LResult, ReasonKind, malformed, unsupported};

/// The parts of one wide value.
type Parts = Vec<Value>;

struct Narrow<'f> {
    f: &'f mut Function,
    /// The widest register.
    reg: Type,
    /// The parts of each wide value seen so far, by value.
    parts: Vec<Parts>,
    /// What the current block becomes.
    out: Vec<Inst>,
    /// The instruction being replaced.
    cur: Inst,
}

/// Replaces every vector of `f` wider than `reg` (`v128` or `v256`).
pub(super) fn narrow(f: &mut Function, reg: Type) -> LResult<()> {
    f.resolve_all_aliases();
    let mut n = Narrow { reg, parts: Vec::new(), out: Vec::new(), cur: Inst::new(0), f };
    let order = reverse_post_order(n.f);
    // What nothing reaches may use values that no block defines before it.
    let mut reached = vec![false; n.f.blocks.len()];
    order.iter().for_each(|b| reached[b.index()] = true);
    n.f.layout.retain(|b| reached[b.index()]);
    for &b in &order {
        n.params(b)?;
    }
    for &b in &order {
        for inst in std::mem::take(&mut n.f.blocks[b.index()].insts) {
            n.cur = inst;
            n.inst(inst)?;
        }
        n.f.blocks[b.index()].insts = std::mem::take(&mut n.out);
    }
    // (An edge may go back to a value of a block that comes later.)
    for &b in &order {
        if let Some(t) = n.f.terminator(b) {
            n.edges(t)?;
        }
    }
    f.resolve_all_aliases();
    // Nothing uses the wide values any more; the back ends look at the types
    // of all of them.
    for v in &mut f.values {
        if v.ty.is_vector() && v.ty.bits() > reg.bits() {
            v.ty = reg;
        }
    }
    Ok(())
}

fn reverse_post_order(f: &Function) -> Vec<forge_ir::Block> {
    let Some(entry) = f.entry_block() else { return Vec::new() };
    let mut seen = vec![false; f.blocks.len()];
    let mut post = Vec::with_capacity(f.layout.len());
    let mut stack = vec![(entry, f.successors(entry))];
    seen[entry.index()] = true;
    while let Some((b, rest)) = stack.last_mut() {
        if let Some(s) = rest.pop() {
            if !std::mem::replace(&mut seen[s.index()], true) {
                stack.push((s, f.successors(s)));
            }
        } else {
            post.push(*b);
            stack.pop();
        }
    }
    post.reverse();
    post
}

impl Narrow<'_> {
    fn wide(&self, v: Value) -> bool {
        let ty = self.f.value_type(v);
        ty.is_vector() && ty.bits() > self.reg.bits()
    }

    /// `shape` with as many lanes as a register holds.
    fn shape(&self, shape: VecShape) -> VecShape {
        VecShape::with_lane(shape.lane_ty(), self.reg.bits()).expect("a register has a shape for every lane")
    }

    fn set(&mut self, v: Value, parts: Parts) {
        if self.parts.len() <= v.index() {
            self.parts.resize(v.index() + 1, Parts::new());
        }
        self.parts[v.index()] = parts;
    }

    fn get(&self, v: Value) -> LResult<Parts> {
        match self.parts.get(self.f.resolve(v).index()) {
            Some(p) if !p.is_empty() => Ok(p.clone()),
            _ => malformed("wide vector used before its definition"),
        }
    }

    /// The parts of any vector: the value itself if it fits a register.
    fn any(&self, v: Value) -> LResult<Parts> {
        if self.wide(v) { self.get(v) } else { Ok(vec![v]) }
    }

    fn emit(&mut self, data: InstData, tys: &[Type]) -> Inst {
        let inst = self.f.make_inst(data, tys);
        self.f.copy_loc(self.cur, inst);
        self.out.push(inst);
        inst
    }

    fn value(&mut self, data: InstData, ty: Type) -> Value {
        let inst = self.emit(data, &[ty]);
        self.f.first_result(inst)
    }

    fn params(&mut self, b: forge_ir::Block) -> LResult<()> {
        let old = std::mem::take(&mut self.f.blocks[b.index()].params);
        if !old.iter().any(|&v| self.wide(v)) {
            self.f.blocks[b.index()].params = old;
            return Ok(());
        }
        if self.f.entry_block() == Some(b) {
            return unsupported(ReasonKind::WideVector, "argument wider than 128 bits");
        }
        for v in old {
            if self.wide(v) {
                let n = self.f.value_type(v).bits() / self.reg.bits();
                let parts = (0..n).map(|_| self.f.append_block_param(b, self.reg)).collect();
                self.set(v, parts);
            } else {
                let at = self.f.blocks[b.index()].params.len() as u16;
                self.f.values[v.index()].def = ValueDef::Param(b, at);
                self.f.blocks[b.index()].params.push(v);
            }
        }
        Ok(())
    }

    fn edges(&mut self, t: Inst) -> LResult<()> {
        let mut calls: Vec<BlockCall> = Vec::new();
        self.f.for_each_dest(t, |d| calls.push(*d));
        for c in &mut calls {
            let args = self.f.list(c.args).to_vec();
            if args.iter().any(|&v| self.wide(v)) {
                let mut out = Vec::with_capacity(args.len() + 3);
                for v in args {
                    out.extend(self.any(v)?);
                }
                c.args = self.f.make_list(&out);
            }
        }
        let mut it = calls.into_iter();
        self.f.for_each_dest_mut(t, |d| *d = it.next().expect("the same edges"));
        Ok(())
    }

    /// Applies `data` to the parts of `args`, which are as wide as the result.
    fn map<const N: usize>(&mut self, inst: Inst, args: [Value; N], data: impl Fn([Value; N]) -> InstData) -> LResult<()> {
        let mut of = Vec::with_capacity(N);
        for a in args {
            of.push(self.any(a)?);
        }
        let r = self.f.first_result(inst);
        let parts = (0..of[0].len()).map(|i| self.value(data(std::array::from_fn(|k| of[k][i])), self.reg)).collect();
        self.set(r, parts);
        Ok(())
    }

    /// The part that holds lane `lane` of a vector of `shape`, and where.
    fn lane(&self, shape: VecShape, lane: u8) -> (usize, u8) {
        let n = self.shape(shape).lanes() as u8;
        (usize::from(lane / n), lane % n)
    }

    fn inst(&mut self, inst: Inst) -> LResult<()> {
        let data = *self.f.inst(inst);
        let wide_arg = self.f.inst_args(inst).into_iter().any(|v| self.wide(v));
        if !wide_arg && !self.f.inst_results(inst).any(|v| self.wide(v)) {
            self.out.push(inst);
            return Ok(());
        }
        match data {
            InstData::Load { flags, addr, offset, .. } => {
                let r = self.f.first_result(inst);
                let (n, step) = (self.f.value_type(r).bits() / self.reg.bits(), self.reg.bytes() as i32);
                let mut parts = Parts::new();
                for i in 0..n as i32 {
                    // (`Fx::access` keeps the whole span encodable.)
                    parts.push(self.value(InstData::Load { ty: self.reg, flags, addr, offset: offset + i * step }, self.reg));
                }
                self.set(r, parts);
            }
            InstData::Store { flags, value, addr, offset } => {
                let step = self.reg.bytes() as i32;
                for (i, value) in (0i32..).zip(self.get(value)?) {
                    self.emit(InstData::Store { flags, value, addr, offset: offset + i * step }, &[]);
                }
            }
            InstData::Splat { shape, arg } => {
                let r = self.f.first_result(inst);
                let one = self.value(InstData::Splat { shape: self.shape(shape), arg }, self.reg);
                self.set(r, vec![one; (shape.bits() / self.reg.bits()) as usize]);
            }
            InstData::VConcat { args } => {
                let mut parts = self.any(args[0])?;
                parts.extend(self.any(args[1])?);
                self.set(self.f.first_result(inst), parts);
            }
            InstData::VHalf { hi, arg } => {
                let parts = self.get(arg)?;
                let half = parts.len() / 2;
                let of = if hi { &parts[half..] } else { &parts[..half] };
                let r = self.f.first_result(inst);
                match of {
                    [one] => self.f.replace_uses(r, *one),
                    of => self.set(r, of.to_vec()),
                }
            }
            InstData::ExtractLane { shape, lane, arg } => {
                let (part, lane) = self.lane(shape, lane);
                let arg = self.get(arg)?[part];
                *self.f.inst_mut(inst) = InstData::ExtractLane { shape: self.shape(shape), lane, arg };
                self.out.push(inst);
            }
            InstData::InsertLane { shape, lane, args } => {
                let (part, lane) = self.lane(shape, lane);
                let mut parts = self.get(args[0])?;
                let args = [parts[part], args[1]];
                parts[part] = self.value(InstData::InsertLane { shape: self.shape(shape), lane, args }, self.reg);
                self.set(self.f.first_result(inst), parts);
            }
            InstData::VUnary { op, shape, arg } => {
                let shape = self.shape(shape);
                self.map(inst, [arg], |[arg]| InstData::VUnary { op, shape, arg })?;
            }
            InstData::VBinary { op, shape, args } => {
                let shape = self.shape(shape);
                self.map(inst, args, |args| InstData::VBinary { op, shape, args })?;
            }
            InstData::VIcmp { cc, shape, args } => {
                let shape = self.shape(shape);
                self.map(inst, args, |args| InstData::VIcmp { cc, shape, args })?;
            }
            InstData::VFcmp { cc, shape, args } => {
                let shape = self.shape(shape);
                self.map(inst, args, |args| InstData::VFcmp { cc, shape, args })?;
            }
            InstData::VSelect { args } => self.map(inst, args, |args| InstData::VSelect { args })?,
            InstData::Select { cond, args } => self.map(inst, args, |args| InstData::Select { cond, args })?,
            InstData::VReduce { op, shape, arg } => self.reduce(inst, op, shape, arg)?,
            InstData::VBitmask { shape, arg } => self.bitmask(inst, shape, arg)?,
            // Only the edges carry them: see `edges`.
            InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Invoke { .. } => self.out.push(inst),
            InstData::Call { .. } | InstData::CallIndirect { .. } => {
                return unsupported(ReasonKind::WideVector, "call that passes a vector wider than a register");
            }
            other => return unsupported(ReasonKind::WideVector, format!("{} of a vector wider than a register", other.opcode_name())),
        }
        Ok(())
    }

    fn reduce(&mut self, inst: Inst, op: BinaryOp, shape: VecShape, arg: Value) -> LResult<()> {
        let parts = self.get(arg)?;
        let shape = self.shape(shape);
        if !shape.is_float() {
            // Integer operations may be done in any order.
            let mut acc = parts[0];
            for &p in &parts[1..] {
                acc = self.value(InstData::VBinary { op, shape, args: [acc, p] }, self.reg);
            }
            *self.f.inst_mut(inst) = InstData::VReduce { op, shape, arg: acc };
            self.out.push(inst);
            return Ok(());
        }
        // A left fold over the lanes.
        let ty = shape.lane_ty();
        let mut acc = self.value(InstData::VReduce { op, shape, arg: parts[0] }, ty);
        for &arg in &parts[1..] {
            for lane in 0..shape.lanes() as u8 {
                let x = self.value(InstData::ExtractLane { shape, lane, arg }, ty);
                acc = self.value(InstData::Binary { op, args: [acc, x] }, ty);
            }
        }
        self.f.replace_uses(self.f.first_result(inst), acc);
        Ok(())
    }

    fn bitmask(&mut self, inst: Inst, shape: VecShape, arg: Value) -> LResult<()> {
        let parts = self.get(arg)?;
        let ty = shape.bitmask_ty();
        let shape = self.shape(shape);
        let mut acc = None;
        for (i, &arg) in parts.iter().enumerate() {
            let mut m = self.value(InstData::VBitmask { shape, arg }, shape.bitmask_ty());
            if ty != shape.bitmask_ty() {
                m = self.value(InstData::Unary { op: UnaryOp::Uext, ty, arg: m }, ty);
            }
            acc = Some(match acc {
                None => m,
                Some(a) => {
                    let by = self.value(InstData::Iconst { ty, imm: (i as u32 * shape.lanes()).into() }, ty);
                    let m = self.value(InstData::Binary { op: BinaryOp::Ishl, args: [m, by] }, ty);
                    self.value(InstData::Binary { op: BinaryOp::Bor, args: [a, m] }, ty)
                }
            });
        }
        self.f.replace_uses(self.f.first_result(inst), acc.expect("a part"));
        Ok(())
    }
}
