//! Direct Forge SSA construction. Address-taken, volatile and composite
//! objects live in memory. All other locals use the builder's SSA variables.
mod reduction;
mod vector;
use crate::{
    Res,
    abi::{self, Parts, Plan},
    lex::{Id, Pool},
    sema::*,
    x86::{self, Features},
};
use forge_ir::{
    BinaryOp as B, Block, FloatCC, Function, InstData, IntCC, LifetimeKind, MemFlags, MemOpKind,
    SCOPED_SLOT_MIN_BYTES, Symbol, Type, UnaryOp as U, Value, ValueDef,
    analysis::{Cfg, reverse_postorder},
    builder::{FunctionBuilder, SsaState, Variable},
};
use rustc_hash::{FxHashMap as Map, FxHashSet as Set};
use smallvec::SmallVec;

// Above this many blocks the driver does not optimize a function.
pub const BLOCK_BUDGET: usize = 8192;

#[derive(Clone, Copy)]
enum Place {
    Var(Variable),
    Addr(Value),
    BitUnit(Value, Bits),
}
struct Cases {
    mask: u64,
    labels: Vec<(u64, Block)>,
    seen: Set<u64>,
    default: Option<Block>,
}
struct Lower<'a, 'b> {
    p: &'a Pool,
    ts: &'a Types,
    ast: &'a Body,
    b: FunctionBuilder<'b>,
    locals: Vec<Place>,
    ret: Ty,
    plan: Plan,
    sret: Value,
    frame: Option<forge_ir::StackSlot>,
    allocations: Option<Variable>,
    scratch: Option<(Variable, Value)>,
    indirect: Map<Option<Symbol>, (Block, Value)>,
    labels: Map<Id, (Block, bool)>,
    stop: Option<Block>,
    again: Option<Block>,
    switch: Option<Cases>,
    // Blocks that end in a branch on a constant condition, with its value.
    settled: Vec<(Block, i64)>,
    // In the arm of a conditional expression that a constant never chooses.
    dead: bool,
}
type Values = SmallVec<[Value; 8]>;

// Limit the additional frame size per function, independent of how many
// allocation sites it contains.
const INLINE_ALLOCATION: u32 = 256;

#[allow(clippy::too_many_arguments)]
pub fn function(
    p: &Pool,
    ts: &Types,
    ast: &Body,
    ssa: &mut SsaState,
    name: &str,
    mut plan: Plan,
    proto: u32,
    stmt: S,
) -> Res<Function> {
    let mut f = Function::new(name, std::mem::take(&mut plan.sig));
    let mut b = FunctionBuilder::new(&mut f, ssa);
    let entry = b.create_block();
    b.switch_to_block(entry);
    let mut args = Values::new();
    for i in 0..b.func.sig.params.len() {
        args.push(b.append_block_param(entry, b.func.sig.params[i].ty));
    }
    b.seal_block(entry);
    let mut c = Lower {
        p,
        ts,
        ast,
        b,
        locals: Vec::with_capacity(ast.locals.len()),
        ret: ts.protos[proto as usize].ret,
        frame: None,
        allocations: None,
        scratch: None,
        sret: if plan.sret { args[0] } else { Value::INVALID },
        plan,
        indirect: Map::default(),
        labels: Map::default(),
        stop: None,
        again: None,
        switch: None,
        settled: Vec::new(),
        dead: false,
    };
    if ast.allocators.is_some() {
        let head = c.b.declare_var(Type::I64);
        let null = c.b.iconst(Type::I64, 0);
        c.b.def_var(head, null);
        c.allocations = Some(head);
        if ts.aggressive {
            let used = c.b.declare_var(Type::I8);
            let fresh = c.b.iconst(Type::I8, 0);
            c.b.def_var(used, fresh);
            let slot = c.b.func.create_stack_slot(INLINE_ALLOCATION, 16);
            c.scratch = Some((used, c.b.stack_addr(slot, 0)));
        }
    }
    let mut k = usize::from(c.plan.sret);
    for &arg in &args {
        c.check_register(c.b.func.value_type(arg))?;
    }
    for (i, l) in ast.locals.iter().enumerate() {
        let place = if l.memory {
            Place::Addr(c.aligned_slot(l.ty, l.align))
        } else {
            Place::Var(c.b.declare_var(l.ty.ir()))
        };
        c.locals.push(place);
        if let Some(arg) = c.plan.args.get(i) {
            k += usize::from(arg.padding.is_some());
            let parts = &arg.parts;
            if ts.aggregate(l.ty) && !parts.is_empty() {
                let Place::Addr(dst) = place else {
                    unreachable!()
                };
                for &(_, off) in parts {
                    c.b.store(MemFlags(0), args[k], dst, off as i32);
                    k += 1;
                }
            } else {
                c.write(place, l.ty, args[k]);
                k += 1;
            }
        }
    }
    c.stmt(stmt)?;
    if !c.b.is_filled() {
        // C11 6.9.1p12 permits fallthrough when the caller ignores the
        // result. Supply zero for each return register (also correct for
        // main). An indirect result needs no stores.
        let mut values = Values::new();
        for i in 0..c.plan.ret.len() {
            values.push(c.zero_bits(c.plan.ret[i].0));
        }
        c.finish(&values);
    }
    // Share one switch per immutable table, and one more for arbitrary
    // label values. The total edge count is linear in the input tables.
    for &id in &ast.targets {
        c.label(id, false)?;
    }
    for (table, (dispatch, v)) in std::mem::take(&mut c.indirect) {
        let targets = table.map_or(&ast.targets, |sym| &ast.label_tables[&sym]);
        let mut keys = Vec::with_capacity(targets.len());
        for (i, &id) in targets.iter().enumerate() {
            let key = if table.is_some() {
                i as u64
            } else {
                u64::from(id)
            };
            keys.push((key, c.label(id, false)?));
        }
        if keys.is_empty() {
            fail!("computed goto has no address-taken label");
        }
        c.enter(dispatch);
        let invalid = c.b.create_block();
        c.b.switch(v, &keys, invalid);
        c.enter(invalid);
        // An indexed immutable label table covers every defined index.
        // An arbitrary label token still needs the invalid-target trap.
        c.b.trap(u16::from(ts.optimize && table.is_some()));
    }
    for (id, (_, defined)) in c.labels {
        if !defined {
            fail!("undefined label '{}'", p.get(id));
        }
    }
    let settled = c.settled;
    c.b.finalize();
    let twice = |i: &InstData| matches!(i, InstData::Call { callee, .. } if ts.returns_twice.contains_key(callee));
    if !ts.optimize
        || f.layout.len() > BLOCK_BUDGET
        || !ts.returns_twice.is_empty() && f.insts.iter().any(twice)
    {
        drop_dead_arms(&mut f, &settled);
    }
    Ok(f)
}
// Leaves out the code that constant conditions never reach, as GCC does at
// every level (and Clang, but for loops at -O0). It may call a function that
// is defined nowhere, as in __builtin_constant_p(x) ? x : not_constant(). The
// optimizer does it for the functions it works on.
fn drop_dead_arms(f: &mut Function, settled: &[(Block, i64)]) {
    for &(b, n) in settled {
        let i = f.terminator(b).unwrap();
        let dest = match *f.inst(i) {
            InstData::Brif {
                then_dest,
                else_dest,
                ..
            } => {
                if n != 0 {
                    then_dest
                } else {
                    else_dest
                }
            }
            InstData::Switch { arg, table } => {
                let key = n as u64 & f.value_type(arg).mask();
                let table = &f.switches[table.index()];
                let case = table.cases.iter().find(|c| c.0 == key);
                case.map_or(table.default, |c| c.1)
            }
            _ => unreachable!(),
        };
        *f.inst_mut(i) = InstData::Jump { dest };
    }
    let mut live = vec![false; f.blocks.len()];
    for b in reverse_postorder(f, &Cfg::compute(f)) {
        live[b.index()] = true;
    }
    f.layout.retain(|b| live[b.index()]);
}
fn float_condition(op: &str) -> FloatCC {
    match op {
        "==" => FloatCC::Eq,
        "!=" => FloatCC::Ne,
        "<" => FloatCC::Lt,
        "<=" => FloatCC::Le,
        ">" => FloatCC::Gt,
        _ => FloatCC::Ge,
    }
}
fn int_condition(op: &str, signed: bool) -> IntCC {
    match op {
        "==" => IntCC::Eq,
        "!=" => IntCC::Ne,
        "<" if signed => IntCC::Slt,
        "<=" if signed => IntCC::Sle,
        ">" if signed => IntCC::Sgt,
        ">=" if signed => IntCC::Sge,
        "<" => IntCC::Ult,
        "<=" => IntCC::Ule,
        ">" => IntCC::Ugt,
        _ => IntCC::Uge,
    }
}
fn operation(op: &str, float: bool, signed: bool) -> Res<B> {
    Ok(match op {
        "+" if float => B::Fadd,
        "-" if float => B::Fsub,
        "*" if float => B::Fmul,
        "/" if float => B::Fdiv,
        "+" => B::Iadd,
        "-" => B::Isub,
        "*" => B::Imul,
        "/" if signed => B::Sdiv,
        "/" => B::Udiv,
        "%" if signed => B::Srem,
        "%" => B::Urem,
        "<<" => B::Ishl,
        ">>" if signed => B::Sshr,
        ">>" => B::Ushr,
        "&" => B::Band,
        "|" => B::Bor,
        "^" => B::Bxor,
        _ => fail!("unsupported binary operator '{op}'"),
    })
}
fn flags(t: Ty) -> MemFlags {
    if t.0 & VOL != 0 {
        MemFlags::VOLATILE
    } else {
        MemFlags(0)
    }
}
impl<'a> Lower<'a, '_> {
    fn ty(&self, e: E) -> Ty {
        self.ts.decay(self.ast.ty(e))
    }
    // Dynamic allocations live until the function returns, including
    // repeated executions of one site. Keep a per-activation list because
    // the backend uses fixed frames. The prefix preserves 16-byte alignment.
    fn alloca(&mut self, size: Value) -> Value {
        let head = self.allocations.unwrap();
        let (malloc, _) = self.ast.allocators.unwrap();
        // Only the first small request can use this activation's slot.
        // A loop may keep the results of all previous iterations alive.
        let small = self.scratch.map(|(used, addr)| {
            let taken = self.b.use_var(used);
            let large = self
                .b
                .icmp_imm(IntCC::Ugt, size, i64::from(INLINE_ALLOCATION));
            let slow = self.b.bor(taken, large);
            let heap = self.b.create_block();
            let join = self.b.create_block();
            let result = self.b.append_block_param(join, Type::I64);
            self.b.brif(slow, heap, &[], join, &[addr]);
            self.enter(heap);
            (used, join, result)
        });
        let bad = self.b.create_block();
        let alloc = self.b.create_block();
        let ready = self.b.create_block();
        let bytes = self.b.iadd_imm(size, 16);
        let overflow = self.b.icmp(IntCC::Ult, bytes, size);
        self.b.brif(overflow, bad, &[], alloc, &[]);
        self.enter(alloc);
        let call = self.b.call(malloc, &[bytes], &[Type::I64]);
        let ptr = self.b.func.first_result(call);
        self.b.brif(ptr, ready, &[], bad, &[]);
        self.enter(bad);
        self.b.trap(0);
        self.enter(ready);
        let prev = self.b.use_var(head);
        self.b.store(MemFlags(0), prev, ptr, 0);
        self.b.def_var(head, ptr);
        let result = self.b.iadd_imm(ptr, 16);
        if let Some((used, join, value)) = small {
            self.b.jump(join, &[result]);
            self.enter(join);
            let yes = self.b.iconst(Type::I8, 1);
            self.b.def_var(used, yes);
            value
        } else {
            result
        }
    }
    fn finish(&mut self, values: &[Value]) {
        if let Some(head) = self.allocations {
            let (_, free) = self.ast.allocators.unwrap();
            let test = self.b.create_block();
            let drop = self.b.create_block();
            let done = self.b.create_block();
            let node = self.b.append_block_param(test, Type::I64);
            let first = self.b.use_var(head);
            self.b.jump(test, &[first]);
            self.b.switch_to_block(test);
            self.b.brif(node, drop, &[], done, &[]);
            self.enter(drop);
            let next = self.b.load(Type::I64, MemFlags(0), node, 0);
            self.b.call(free, &[node], &[]);
            self.b.jump(test, &[next]);
            self.b.seal_block(test);
            self.enter(done);
        }
        self.b.ret(values);
    }
    fn slot(&mut self, ty: Ty) -> Value {
        self.aligned_slot(ty, 0)
    }
    fn aligned_slot(&mut self, ty: Ty, align: u32) -> Value {
        // Round private storage up for the final partial ABI register.
        let size = self.ts.size(ty).max(1);
        let size = if self.ts.aggregate(ty) {
            size.next_multiple_of(8)
        } else {
            size
        };
        let align = self.ts.align(ty).max(1).max(align);
        // The ABI guarantees only 16-byte stack alignment. For a stronger
        // requirement, reserve enough slack to round up within the slot.
        let extra = align.saturating_sub(16);
        let slot = self.b.func.create_stack_slot(size + extra, align.min(16));
        let base = self.b.stack_addr(slot, 0);
        if extra == 0 {
            return base;
        }
        let end = self.b.iadd_imm(base, i64::from(align - 1));
        self.b.band_imm(end, -i64::from(align))
    }
    fn copy(&mut self, dst: Value, src: Value, ty: Ty) {
        let n = self.b.iconst(Type::I64, self.ts.size(ty) as i64);
        self.b.memop(MemOpKind::Move, dst, src, n);
    }
    fn read(&mut self, place: Place, ty: Ty) -> Value {
        match place {
            Place::Var(v) => self.b.use_var(v),
            Place::BitUnit(addr, bits) => {
                let mut value = self.b.iconst(Type::I64, 0);
                for chunk in bits.chunks() {
                    let word = self.b.load(chunk.ty, flags(ty), addr, chunk.offset);
                    let word = self.b.int_cast(word, Type::I64, false);
                    let part = self.b.band_imm(word, chunk.mask as i64);
                    let part = self.shift_bits(part, chunk.shift, chunk.consumed);
                    value = self.b.bor(value, part);
                }
                let value = self.b.int_cast(value, ty.ir(), false);
                self.narrow(value, bits, ty)
            }
            Place::Addr(p)
                if self.ts.aggregate(ty) || matches!(self.ts.kind(ty), Kind::Func(_)) =>
            {
                p
            }
            Place::Addr(p) if ty.0 & ATOMIC != 0 => {
                self.b
                    .atomic_load(ty.ir(), forge_ir::AtomicOrdering::SeqCst, p)
            }
            Place::Addr(p) => self.b.load(ty.ir(), flags(ty), p, 0),
        }
    }
    fn shift_bits(&mut self, value: Value, from: u8, to: u8) -> Value {
        if from == to {
            return value;
        }
        let count = self.b.iconst(Type::I64, i64::from(from.abs_diff(to)));
        if from < to {
            self.b.ishl(value, count)
        } else {
            self.b.ushr(value, count)
        }
    }
    fn narrow(&mut self, v: Value, bits: Bits, ty: Ty) -> Value {
        let amount = self.b.iconst(
            ty.ir(),
            i64::from(ty.ir().bytes() * 8 - u32::from(bits.width)),
        );
        let high = self.b.ishl(v, amount);
        if bits.signed {
            self.b.sshr(high, amount)
        } else {
            self.b.ushr(high, amount)
        }
    }
    fn write(&mut self, place: Place, t: Ty, v: Value) -> Value {
        match place {
            Place::Var(x) => self.b.def_var(x, v),
            Place::BitUnit(addr, bits) => {
                let wide = self.b.int_cast(v, Type::I64, false);
                for chunk in bits.chunks() {
                    let part = self.shift_bits(wide, chunk.consumed, chunk.shift);
                    let merged = if chunk.mask == chunk.ty.mask() {
                        part
                    } else {
                        let old = self.b.load(chunk.ty, flags(t), addr, chunk.offset);
                        let old = self.b.int_cast(old, Type::I64, false);
                        let keep = self.b.band_imm(old, !chunk.mask as i64);
                        let part = self.b.band_imm(part, chunk.mask as i64);
                        self.b.bor(keep, part)
                    };
                    let word = self.b.int_cast(merged, chunk.ty, false);
                    self.b.store(flags(t), word, addr, chunk.offset);
                }
                return self.narrow(v, bits, t);
            }
            Place::Addr(dst) if self.ts.aggregate(t) => self.copy(dst, v, t),
            Place::Addr(dst) if t.0 & ATOMIC != 0 => {
                self.b
                    .atomic_store(forge_ir::AtomicOrdering::SeqCst, v, dst)
            }
            Place::Addr(dst) => self.b.store(flags(t), v, dst, 0),
        }
        v
    }
    fn clear(&mut self, dst: Value, t: Ty) {
        let byte = self.b.iconst(Type::I8, 0);
        let n = self.b.iconst(Type::I64, self.ts.size(t) as i64);
        self.b.memop(MemOpKind::Set, dst, byte, n);
    }
    fn init(&mut self, place: Place, t: Ty, i: u32) -> Res<()> {
        let items = &self.ast.inits[i as usize];
        if !self.ts.aggregate(t) {
            let v = if let Some(&Init { expr: e, .. }) = items.first() {
                self.as_type(e, t)?
            } else {
                self.zero(t)
            };
            self.write(place, t, v);
            return Ok(());
        }
        let Place::Addr(dst) = place else {
            unreachable!()
        };
        if items.len() == 1 && self.ts.compatible(t, items[0].ty) {
            let v = self.eval(items[0].expr)?;
            self.copy(dst, v, t);
            return Ok(());
        }
        self.clear(dst, t);
        let mut previous = None;
        for &Init {
            off,
            ty,
            expr: e,
            bits,
        } in items
        {
            if e == NONE {
                let addr = self.b.iadd_imm(dst, off as i64);
                self.clear(addr, ty);
                continue;
            }
            // The entries of a GNU range share a single expression.
            let v = if let Some((id, v)) = previous
                && id == e
            {
                v
            } else {
                let v = self.as_type(e, ty)?;
                previous = Some((e, v));
                v
            };
            if let Some(bits) = bits {
                let addr = self.b.iadd_imm(dst, off as i64);
                self.write(Place::BitUnit(addr, bits), ty, v);
            } else if self.ts.aggregate(ty) {
                let addr = self.b.iadd_imm(dst, off as i64);
                self.copy(addr, v, ty);
            } else {
                self.b.store(flags(ty), v, dst, off as i32);
            }
        }
        Ok(())
    }
    fn place(&mut self, e: E) -> Res<Place> {
        let Expr { ty, op, .. } = self.ast.get(e);
        Ok(match op {
            Op::Local(i) => self.locals[i as usize],
            Op::Vla(ptr, _) => Place::Addr(self.read(self.locals[ptr as usize], ULONG)),
            Op::Global(Symbol::Data(id)) if self.ts.thread_local.contains(&id) => {
                Place::Addr(self.b.tls_addr(id))
            }
            Op::Global(s) => {
                self.ts.check_symbol(s)?;
                Place::Addr(self.b.symbol_addr(s, 0))
            }
            Op::Deref(a) => Place::Addr(self.eval(a)?),
            Op::Member(
                a,
                Field {
                    offset: off, bits, ..
                },
            ) => {
                let p = self.eval(a)?;
                let addr = if off == 0 {
                    p
                } else {
                    self.b.iadd_imm(p, off as i64)
                };
                if let Some(bits) = bits {
                    Place::BitUnit(addr, bits)
                } else {
                    Place::Addr(addr)
                }
            }
            Op::Compound(i) => {
                let place = Place::Addr(self.slot(ty));
                self.init(place, ty, i)?;
                place
            }
            _ => fail!("expected an lvalue"),
        })
    }
    fn zero(&mut self, t: Ty) -> Value {
        self.zero_bits(t.ir())
    }
    fn zero_bits(&mut self, ty: Type) -> Value {
        match ty {
            Type::V128 => self.b.vconst(0),
            Type::V256 => {
                let half = self.b.vconst(0);
                self.b.vconcat(half, half)
            }
            _ if ty.is_float() => self.b.fconst_bits(ty, 0),
            _ => self.b.iconst(ty, 0),
        }
    }
    // Without AVX, GCC splits such a value and warns that its calling
    // convention differs.
    fn check_register(&self, ty: Type) -> Res<()> {
        let avx = || Features::named("avx").unwrap();
        if ty == Type::V256 && !self.ts.features.contains(avx()) {
            fail!("a 32-byte vector requires target(\"avx\")");
        }
        Ok(())
    }
    // A vector access that is known to be aligned, as an operand of an SSE
    // instruction has to be. A packed record can place a member anywhere.
    fn aligned_vector(&self, e: E) -> bool {
        let Expr { ty, op, .. } = self.ast.get(e);
        match op {
            Op::Member(a, f) => f.align >= 16 && self.aligned_vector(a),
            Op::Deref(p) => self.ts.align(ty) >= 16 && self.aligned_elements(p),
            _ => self.ts.align(ty) >= 16,
        }
    }
    // The same for what a pointer designates. The type of the elements of an
    // array says nothing about the member that the array is.
    fn aligned_elements(&self, pointer: E) -> bool {
        let Expr { ty, op, .. } = self.ast.get(pointer);
        if let Kind::Array(..) = self.ts.kind(ty) {
            return self.aligned_vector(pointer);
        }
        let points = |e: E| self.ts.base(self.ast.ty(e)).is_some();
        match op {
            Op::Addr(e) => self.aligned_vector(e),
            Op::Index(a, b) | Op::Binary(_, a, b) => [a, b]
                .into_iter()
                .filter(|&e| points(e))
                .all(|e| self.aligned_elements(e)),
            // Another type of pointer is a promise of the program.
            Op::Cast(e) if points(e) => {
                let [to, from] = [ty, self.ast.ty(e)].map(|t| self.ts.base(t).unwrap());
                !self.ts.compatible(to, from) || self.aligned_elements(e)
            }
            _ => true,
        }
    }
    fn vector_flags(&self, e: E) -> MemFlags {
        let ty = self.ast.ty(e);
        if ty.ir() == Type::V128 && self.aligned_vector(e) {
            MemFlags(flags(ty).0 | MemFlags::ALIGN16.0)
        } else {
            flags(ty)
        }
    }
    fn classify(&mut self, class: Class, v: Value) -> Res<Value> {
        let ty = self.b.func.value_type(v);
        let single = ty == Type::F32;
        let constant = |s: &mut Self, f: f32, d: f64| match single {
            true => s.b.f32const(f),
            false => s.b.f64const(d),
        };
        let infinity = constant(self, f32::INFINITY, f64::INFINITY);
        let size = self.b.unary(U::Fabs, ty, v);
        let normal = |s: &mut Self| {
            let least = constant(s, f32::MIN_POSITIVE, f64::MIN_POSITIVE);
            s.b.fcmp(FloatCC::Ge, size, least)
        };
        let set = match class {
            Class::Nan => self.b.fcmp(FloatCC::Uno, v, v),
            Class::Infinite => self.b.fcmp(FloatCC::Eq, size, infinity),
            Class::Finite => self.b.fcmp(FloatCC::Lt, size, infinity),
            Class::Normal => {
                let finite = self.b.fcmp(FloatCC::Lt, size, infinity);
                let normal = normal(self);
                self.b.band(finite, normal)
            }
            Class::InfiniteSign => {
                let less = self.b.unary(U::Fneg, ty, infinity);
                let more = self.b.fcmp(FloatCC::Eq, v, infinity);
                let less = self.b.fcmp(FloatCC::Eq, v, less);
                let (more, less) = (self.int_bool(more), self.int_bool(less));
                return Ok(self.b.isub(more, less));
            }
            Class::Of(args) => {
                let mut results = [Value::INVALID; 5];
                for (r, &e) in results.iter_mut().zip(&self.ast.args[args as usize]) {
                    *r = self.eval(e)?;
                }
                let [nan, infinite, usual, subnormal, zero] = results;
                let normal = normal(self);
                let mut r = self.b.select(normal, usual, subnormal);
                let null = constant(self, 0.0, 0.0);
                for (cc, x, y, then) in [
                    (FloatCC::Eq, v, null, zero),
                    (FloatCC::Eq, size, infinity, infinite),
                    (FloatCC::Uno, v, v, nan),
                ] {
                    let set = self.b.fcmp(cc, x, y);
                    r = self.b.select(set, then, r);
                }
                return Ok(r);
            }
        };
        Ok(self.int_bool(set))
    }
    // A short vector occupies a D register in memory and at call
    // boundaries. Duplicate its bits for lanewise IR operations, then
    // keep the low half. In particular no extra bytes are loaded.
    fn vector_operand(&mut self, v: Value) -> Value {
        if self.b.ty(v) == Type::F64 {
            self.b.splat(forge_ir::VecShape::F64x2, v)
        } else {
            v
        }
    }
    fn vector_result(&mut self, t: Ty, v: Value) -> Value {
        if t.ir() == Type::F64 {
            self.b.extract_lane(forge_ir::VecShape::F64x2, v, 0)
        } else {
            v
        }
    }
    fn lanewise(&mut self, op: &str, t: Ty, a: Value, b: Value) -> Res<Value> {
        let (lane, n) = t.lanes().unwrap();
        let shape = t.shape().unwrap();
        let a = self.vector_operand(a);
        let b = self.vector_operand(b);
        let (float, signed) = (lane.float(), lane.signed());
        let v = match op {
            "==" | "!=" | "<" | "<=" | ">" | ">=" => {
                if float {
                    self.b.vfcmp(float_condition(op), shape, a, b)
                } else {
                    self.b.vicmp(int_condition(op, signed), shape, a, b)
                }
            }
            // No instruction divides integer lanes.
            "/" | "%" if !float => {
                let mut lanes = Values::new();
                for i in 0..n as u8 {
                    let x = self.b.extract_lane(shape, a, i);
                    let y = self.b.extract_lane(shape, b, i);
                    lanes.push(self.b.binary(operation(op, false, signed)?, x, y));
                }
                x86::from_lanes(&mut self.b, shape, &lanes)
            }
            _ => self.b.vbinary(operation(op, float, signed)?, shape, a, b),
        };
        Ok(self.vector_result(t, v))
    }
    fn truth(&mut self, v: Value, t: Ty) -> Value {
        if t.float() {
            let z = self.zero(t);
            self.b.fcmp(FloatCC::Ne, v, z)
        } else {
            self.b.icmp_imm(IntCC::Ne, v, 0)
        }
    }
    // Bias layout and the inlining budget without marking blocks cold,
    // which also constrains if-conversion and allocation. An if without an
    // else has no private false arm, so leave its shared join alone.
    fn predict(&mut self, e: E, yes: Block, no: Option<Block>) {
        if self.ts.aggressive
            && let Op::Expect(_, taken) = self.ast.get(e).op
            && let Some(rare) = if taken { no } else { Some(yes) }
        {
            self.b.func.blocks[rare.index()].aside = true;
        }
    }
    // Notes the value of the condition of the last branch, if it is constant.
    fn settle(&mut self, e: E) {
        if let Ok(n) = self.ast.constant(self.p, self.ts, e) {
            self.settled.push((self.b.current_block().unwrap(), n));
        }
    }
    // Emitting a condition directly avoids widening a comparison to C int
    // and immediately comparing it to zero again in unoptimized code.
    fn compare(&mut self, op: &str, a: Value, b: Value, t: Ty) -> Value {
        if t.float() {
            self.b.fcmp(float_condition(op), a, b)
        } else {
            self.b.icmp(int_condition(op, t.signed()), a, b)
        }
    }

    fn test(&mut self, e: E) -> Res<Value> {
        if !self.ts.optimize
            && let Op::Binary(op, a, b) = self.ast.get(e).op
            && self.ast.get(e).chain <= 1
            && self.ty(a).lanes().is_none()
            && matches!(self.p.get(op), "==" | "!=" | "<" | "<=" | ">" | ">=")
        {
            let t = self.ts.common(self.ty(a), self.ty(b))?;
            let a = self.as_type(a, t)?;
            let b = self.as_type(b, t)?;
            return Ok(self.compare(self.p.get(op), a, b, t));
        }
        let v = self.eval(e)?;
        Ok(self.truth(v, self.ty(e)))
    }
    // Only speculate integer operations on SSA values. In particular,
    // a volatile, atomic or address-taken local needs a real branch.
    // Negation in the IR wraps, including in an unchosen arm.
    fn register_arm(&self, e: E) -> bool {
        let leaf = |x| {
            let t = self.ty(x);
            t.integer()
                && !t.wide()
                && match self.ast.get(x).op {
                    Op::Local(i) => matches!(self.locals[i as usize], Place::Var(_)),
                    Op::Num(_) => true,
                    _ => false,
                }
        };
        match self.ast.get(e).op {
            Op::Unary(op, x) => matches!(self.p.get(op), "+" | "-" | "~") && leaf(x),
            _ => leaf(e),
        }
    }

    fn cast(&mut self, v: Value, from: Ty, to: Ty) -> Value {
        let (from, to) = (from.plain(), to.plain());
        if from == to || to == VOID {
            return v;
        }
        if from.lanes().is_some() || to.lanes().is_some() {
            return if from.ir() == to.ir() {
                v
            } else {
                self.b.unary(U::Bitcast, to.ir(), v)
            };
        }
        if to == BOOL {
            return self.truth(v, from);
        }
        let op = match (from.float(), to.float()) {
            (false, false) => return self.b.int_cast(v, to.ir(), from.signed()),
            (true, true) => {
                if from.ir() == to.ir() {
                    return v;
                }
                if to.ir() == Type::F64 {
                    U::FPromote
                } else {
                    U::FDemote
                }
            }
            (false, true) => {
                if from.signed() {
                    U::SToF
                } else {
                    U::UToF
                }
            }
            (true, false) => {
                if to.signed() {
                    U::FToSSat
                } else {
                    U::FToUSat
                }
            }
        };
        self.b.unary(op, to.ir(), v)
    }
    fn as_type(&mut self, e: E, t: Ty) -> Res<Value> {
        let v = self.eval(e)?;
        Ok(self.cast(v, self.ty(e), t))
    }
    fn int_bool(&mut self, v: Value) -> Value {
        self.b.int_cast(v, Type::I32, false)
    }
    fn binary(&mut self, op: &str, mut a: Value, ta: Ty, mut b: Value, tb: Ty) -> Res<Value> {
        if ta.lanes().is_some() {
            return self.lanewise(op, ta, a, b);
        }
        if matches!(op, "+" | "-") && (self.ts.base(ta).is_some() || self.ts.base(tb).is_some()) {
            if self.ts.base(ta).is_none() {
                return self.binary(op, b, tb, a, ta);
            }
            let scale = self.ts.size(self.ts.base(ta).unwrap()) as i64;
            if self.ts.base(tb).is_some() {
                let diff = self.b.isub(a, b);
                if scale == 1 {
                    return Ok(diff);
                }
                // Pointers into the same array differ by a whole number of
                // elements. A negative distance needs no rounding correction.
                if (scale as u64).is_power_of_two() {
                    let shift = self.b.iconst(Type::I64, i64::from(scale.trailing_zeros()));
                    return Ok(self.b.sshr(diff, shift));
                }
                let n = self.b.iconst(Type::I64, scale);
                return Ok(self.b.binary(B::Sdiv, diff, n));
            }
            b = self.cast(b, tb, LONG);
            if scale != 1 {
                b = self.b.imul_imm(b, scale);
            }
            return Ok(if op == "+" {
                self.b.iadd(a, b)
            } else {
                self.b.isub(a, b)
            });
        }
        let t = if matches!(op, "<<" | ">>") {
            ta.promote()
        } else {
            self.ts.common(ta, tb)?
        };
        a = self.cast(a, ta, t);
        b = self.cast(b, tb, t);
        let signed = t.signed();
        if matches!(op, "==" | "!=" | "<" | "<=" | ">" | ">=") {
            let v = self.compare(op, a, b, t);
            return Ok(self.int_bool(v));
        }
        let kind = operation(op, t.float(), signed)?;
        Ok(self.b.binary(kind, a, b))
    }
    // Forge initializes the register save area and incoming stack pointer.
    // The local cursor belongs to the C va_list, so va_copy is independent.
    fn va_arg(&mut self, cursor: Value, t: Ty) -> Value {
        let flags = MemFlags(0);
        let stack_off = if self.ts.x86 { 8 } else { 0 };
        let stack = self.b.load(Type::I64, flags, cursor, stack_off);
        let indirect = abi::variadic_indirect(self.ts, t);
        if indirect && self.ts.x86 {
            let next = self
                .b
                .iadd_imm(stack, i64::from(self.ts.size(t).next_multiple_of(8)));
            self.b.store(flags, next, cursor, stack_off);
            let tmp = self.slot(t);
            self.copy(tmp, stack, t);
            return tmp;
        }
        // A wide integer starts on a 16-byte boundary even after a
        // scalar variadic argument. Only advance the stack on a spill.
        let unaligned = stack;
        let stack = if t.wide() {
            let up = self.b.iadd_imm(stack, 15);
            self.b.band_imm(up, -16)
        } else {
            stack
        };
        let stride = if indirect {
            8
        } else {
            i64::from(self.ts.size(t).max(8))
        };
        let next = self.b.iadd_imm(stack, stride);
        let addr = if self.ts.apple {
            self.b.store(flags, next, cursor, stack_off);
            stack
        } else {
            // SysV offsets grow from 0/48 to 48/176. AAPCS64 offsets
            // start below the register bank's end and grow toward zero.
            let (field, bank, limit) = match (self.ts.x86, t.float()) {
                (true, false) => (0, 16, 48),
                (true, true) => (4, 16, 176),
                (false, false) => (24, 8, 0),
                (false, true) => (28, 16, 0),
            };
            let off = self.b.load(Type::I32, flags, cursor, field);
            let off = if t.wide() && !self.ts.x86 {
                let up = self.b.iadd_imm(off, 15);
                self.b.band_imm(up, -16)
            } else {
                off
            };
            let reg = self.b.icmp_imm(IntCC::Slt, off, limit - (stride - 8));
            let base = self.b.load(Type::I64, flags, cursor, bank);
            let delta = self.b.int_cast(off, Type::I64, true);
            let saved = self.b.iadd(base, delta);
            let advanced = self.b.iadd_imm(off, if t.float() { 16 } else { stride });
            // AAPCS64 exhausts the GP bank when a pair would straddle
            // the register/stack boundary.
            let spill_off = if stride > 8 && !self.ts.x86 {
                self.b.iconst(Type::I32, 0)
            } else {
                off
            };
            let offset = self.b.select(reg, advanced, spill_off);
            let spill = self.b.select(reg, unaligned, next);
            self.b.store(flags, offset, cursor, field);
            self.b.store(flags, spill, cursor, stack_off);
            self.b.select(reg, saved, stack)
        };
        if self.ts.aggregate(t) {
            let addr = if indirect {
                self.b.load(Type::I64, flags, addr, 0)
            } else {
                addr
            };
            let tmp = self.slot(t);
            self.copy(tmp, addr, t);
            tmp
        } else {
            self.b.load(t.ir(), flags, addr, 0)
        }
    }
    fn atomic_compound(&mut self, ptr: Value, ty: Ty, op: &str, rhs: E) -> Res<Value> {
        use forge_ir::{AtomicOrdering::SeqCst, AtomicRmwOp as R};
        let rt = self.ty(rhs);
        let y = self.eval(rhs)?;
        let rmw = match op {
            "+" => Some(R::Add),
            "-" => Some(R::Sub),
            "&" => Some(R::And),
            "|" => Some(R::Or),
            "^" => Some(R::Xor),
            _ => None,
        };
        // For integer operands these operations commute with truncation.
        if let Some(rmw) = rmw
            && rt.integer()
            && ty != BOOL
        {
            let value = self.cast(y, rt, ty);
            let old = self.b.atomic_rmw(rmw, SeqCst, ptr, value);
            return self.updated(rmw, ty, old, value);
        }
        // Keep both operand evaluations outside the retry loop. Promotion
        // and conversion back to the destination type apply on each attempt.
        let result_ty = self.ts.binary(op, ty, rt)?;
        let attempt = self.b.create_block();
        let done = self.b.create_block();
        let old = self.b.append_block_param(attempt, ty.ir());
        let first = self.b.atomic_load(ty.ir(), SeqCst, ptr);
        self.b.jump(attempt, &[first]);
        self.b.switch_to_block(attempt);
        let v = self.binary(op, old, ty, y, rt)?;
        let next = self.cast(v, result_ty, ty);
        let seen = self.b.atomic_cas(SeqCst, ptr, old, next);
        let ok = self.b.icmp(IntCC::Eq, seen, old);
        self.b.brif(ok, done, &[], attempt, &[seen]);
        self.b.seal_block(attempt);
        self.enter(done);
        Ok(next)
    }

    fn updated(&mut self, op: forge_ir::AtomicRmwOp, ty: Ty, old: Value, v: Value) -> Res<Value> {
        use forge_ir::AtomicRmwOp as R;
        Ok(match op {
            R::Add => self.b.iadd(old, v),
            R::Sub => self.b.isub(old, v),
            R::And => self.b.band(old, v),
            R::Or => self.b.bor(old, v),
            R::Xor => self.b.bxor(old, v),
            R::Nand => {
                let both = self.b.band(old, v);
                self.b.unary(U::Bnot, ty.ir(), both)
            }
            _ => fail!("unsupported atomic result"),
        })
    }

    fn eval(&mut self, e: E) -> Res<Value> {
        let Expr { ty, op, .. } = self.ast.get(e);
        if ty.layout_only() {
            fail!("unsupported use of a layout-only scalar");
        }
        self.check_register(ty.ir())?;
        Ok(match op {
            Op::Overflow(op, a, b, p) => {
                let t = self.ts.base(self.ty(p)).unwrap();
                let x = self.as_type(a, t)?;
                let y = self.as_type(b, t)?;
                let dst = self.eval(p)?;
                let (v, flag) = self.b.overflow(op, x, y);
                self.write(Place::Addr(dst), t, v);
                flag
            }
            Op::Intrinsic(op, e) => {
                let v = self.eval(e)?;
                self.b.unary(op, ty.ir(), v)
            }
            Op::Block(s, e) => {
                self.contents(s)?;
                // A return, break or goto can terminate the statement
                // expression before its final expression and its consumer.
                self.resume_after_terminator();
                let mut v = if e == NONE {
                    Value::INVALID
                } else {
                    self.eval(e)?
                };
                if self.ast.exits.contains_key(&s) && self.ts.aggregate(ty) {
                    let tmp = self.slot(ty);
                    self.copy(tmp, v, ty);
                    v = tmp;
                }
                self.cleanup(s)?;
                v
            }
            Op::Unreachable(promise) => {
                self.unreachable(promise);
                Value::INVALID
            }
            // Like a call to a long double function in <math.h>, the
            // signbitl arm of the type dispatch may be unreachable.
            Op::SignBit(e) if self.dead && self.ty(e).layout_only() => {
                self.unreachable(false);
                self.b.iconst(Type::I32, 0)
            }
            Op::SignBit(e) => {
                let v = self.eval(e)?;
                let t = if self.ty(e) == FLOAT {
                    Type::I32
                } else {
                    Type::I64
                };
                let bits = self.b.unary(U::Bitcast, t, v);
                let set = self.b.icmp_imm(IntCC::Slt, bits, 0);
                self.int_bool(set)
            }
            Op::Classify(class, e) => {
                let v = self.eval(e)?;
                self.classify(class, v)?
            }
            Op::Compare(cc, a, b) => {
                let (a, b) = (self.eval(a)?, self.eval(b)?);
                let mut set = self.b.fcmp(cc, a, b);
                if cc == FloatCC::Ne {
                    let ordered = self.b.fcmp(FloatCC::Ord, a, b);
                    set = self.b.band(set, ordered);
                }
                self.int_bool(set)
            }
            Op::Prefetch(hint, addr, write, locality) => {
                let ptr = self.eval(addr)?;
                let mut args = [ptr; 4];
                for (arg, v) in args[1..]
                    .iter_mut()
                    .zip([i64::from(write), locality.into(), 1])
                {
                    *arg = self.b.iconst(Type::I32, v);
                }
                self.b.call(hint, &args, &[]);
                Value::INVALID
            }
            Op::Shuffle(a, b, index) => self.shuffle_vector(ty, a, b, index)?,
            Op::ConvertVector(a) => self.convert_vector(ty, a)?,
            Op::Neon(action, args) => self.emit_neon(ty, action, args)?,
            Op::Processor(action, args) => {
                let mut values = Values::new();
                for &e in &self.ast.args[args as usize] {
                    values.push(self.eval(e)?);
                }
                let (action, callee) = &self.ast.processor[action as usize];
                action.emit(&mut self.b, &values, *callee)
            }
            Op::Alloca(e) => {
                let n = self.as_type(e, ULONG)?;
                self.alloca(n)
            }
            Op::Frame => {
                // A stable address in this activation, also on targets where
                // leaf functions omit the conventional frame record.
                let anchor = *self
                    .frame
                    .get_or_insert_with(|| self.b.func.create_stack_slot(8, 16));
                self.b.stack_addr(anchor, 0)
            }
            Op::ScaledOffset(e, width) => {
                let count = self.as_type(e, LONG)?;
                self.b.imul_imm(count, i64::from(width))
            }
            Op::AtomicOutput(dest, e) => {
                let t = self.ts.base(self.ty(dest)).unwrap();
                let address = self.eval(dest)?;
                let v = self.eval(e)?;
                self.write(Place::Addr(address), t, v);
                Value::INVALID
            }
            Op::AtomicLoad(p, order) => {
                let ptr = self.eval(p)?;
                self.b.atomic_load(ty.ir(), order, ptr)
            }
            Op::AtomicUpdate(op, p, e, order, new) => {
                let ptr = self.eval(p)?;
                let v = self.as_type(e, self.ts.base(self.ty(p)).unwrap())?;
                if let Some(op) = op {
                    let old = self.b.atomic_rmw(op, order, ptr, v);
                    if !new {
                        old
                    } else {
                        self.updated(op, ty, old, v)?
                    }
                } else {
                    self.b.atomic_store(order, v, ptr);
                    Value::INVALID
                }
            }
            Op::SyncCas(p, a, b) => {
                let ptr = self.eval(p)?;
                let t = self.ts.base(self.ty(p)).unwrap();
                let expected = self.as_type(a, t)?;
                let replacement = self.as_type(b, t)?;
                let seen =
                    self.b
                        .atomic_cas(forge_ir::AtomicOrdering::SeqCst, ptr, expected, replacement);
                if ty == BOOL {
                    self.b.icmp(IntCC::Eq, seen, expected)
                } else {
                    seen
                }
            }
            Op::AtomicCas(p, a, b, order) => {
                let ptr = self.eval(p)?;
                let expected = Place::Addr(self.eval(a)?);
                let t = self.ts.base(self.ty(a)).unwrap();
                let replacement = self.as_type(b, t)?;
                let old = self.read(expected, t);
                let seen = self.b.atomic_cas(order, ptr, old, replacement);
                let ok = self.b.icmp(IntCC::Eq, seen, old);
                let failed = self.b.create_block();
                let done = self.b.create_block();
                self.b.brif(ok, done, &[], failed, &[]);
                self.enter(failed);
                self.write(expected, t, seen);
                self.jump(done);
                self.enter(done);
                ok
            }
            Op::SignalFence => {
                self.b.compiler_barrier();
                Value::INVALID
            }
            Op::Sequence(a, b) => {
                self.eval(a)?;
                self.eval(b)?
            }
            Op::Fence(order) => {
                if order != forge_ir::AtomicOrdering::Relaxed {
                    self.b.fence(order);
                }
                Value::INVALID
            }
            Op::VaStart => self.b.variadic_start(),
            Op::VaArg(ap) => {
                let cursor = self.eval(ap)?;
                self.va_arg(cursor, ty)
            }
            Op::Num(n) => self.b.iconst(ty.ir(), n),
            Op::LabelAddr(id) => self.b.iconst(Type::I64, i64::from(id)),
            Op::Real(n) => {
                if ty == FLOAT {
                    self.b.f32const(n as f32)
                } else {
                    self.b.f64const(n)
                }
            }
            Op::Local(_)
            | Op::Global(_)
            | Op::Deref(_)
            | Op::Member(..)
            | Op::Compound(_)
            | Op::Vla(..) => {
                let place = self.place(e)?;
                match place {
                    Place::Addr(p) if ty.lanes().is_some() => {
                        self.b.load(ty.ir(), self.vector_flags(e), p, 0)
                    }
                    _ => self.read(place, ty),
                }
            }
            Op::Addr(a) => match self.place(a)? {
                Place::Addr(p) => p,
                _ => fail!("address of non-addressable value"),
            },
            Op::Cast(a) | Op::Expect(a, _) => self.as_type(a, ty)?,
            Op::DynamicExpect(a, expected) => {
                let value = self.as_type(a, ty)?;
                self.as_type(expected, LONG)?;
                value
            }
            Op::Unary(op, a) => {
                let op = self.p.get(op);
                if op == "!" {
                    let v = self.test(a)?;
                    let zero = self.b.icmp_imm(IntCC::Eq, v, 0);
                    self.int_bool(zero)
                } else {
                    let v = self.as_type(a, ty)?;
                    match op {
                        "+" => v,
                        _ => {
                            let lane = ty.lanes().map_or(ty, |l| l.0);
                            let op = match op {
                                "~" => U::Bnot,
                                _ if lane.float() => U::Fneg,
                                _ => U::Ineg,
                            };
                            match ty.shape() {
                                Some(shape) => {
                                    let v = self.vector_operand(v);
                                    let result = self.b.vunary(op, shape, v);
                                    self.vector_result(ty, result)
                                }
                                None => self.b.unary(op, ty.ir(), v),
                            }
                        }
                    }
                }
            }
            Op::Binary(op, a, b) if matches!(self.p.get(op), "&&" | "||") => {
                let or = self.p.get(op) == "||";
                let v = self.test(a)?;
                let rhs = self.b.create_block();
                let done = self.b.create_block();
                let result = self.b.append_block_param(done, Type::I8);
                if or {
                    self.b.brif(v, done, &[v], rhs, &[]);
                } else {
                    self.b.brif(v, rhs, &[], done, &[v]);
                }
                self.settle(a);
                self.enter(rhs);
                let r = self.test(b)?;
                self.b.jump(done, &[r]);
                self.enter(done);
                self.int_bool(result)
            }
            Op::Binary(op, a, b) if self.p.get(op) == "," => {
                self.eval(a)?;
                self.eval(b)?
            }
            Op::Binary(..) if self.ast.get(e).chain > 1 => self.ast.fold_tree(e, |i, args| {
                let Some((id, x, y)) = args else {
                    return self.eval(i);
                };
                let Op::Binary(_, _, b) = self.ast.get(i).op else {
                    unreachable!()
                };
                self.binary(self.p.get(id), x, ty, y, self.ty(b))
            })?,
            Op::Binary(_, a, b) | Op::Index(a, b) => {
                let op = if let Op::Binary(id, ..) = op {
                    self.p.get(id)
                } else {
                    "+"
                };
                let x = self.eval(a)?;
                let y = self.eval(b)?;
                self.binary(op, x, self.ty(a), y, self.ty(b))?
            }
            Op::Assign(id, a, b) => {
                let dst = self.place(a)?;
                let op = self.p.get(id);
                let v = if op == "=" {
                    self.as_type(b, ty)?
                } else {
                    let op = &op[..op.len() - 1];
                    if self.ast.ty(a).0 & ATOMIC != 0 {
                        let Place::Addr(ptr) = dst else {
                            fail!("expected addressable atomic")
                        };
                        return self.atomic_compound(ptr, ty, op, b);
                    }
                    let t = self.ts.binary(op, ty, self.ty(b))?;
                    let x = self.read(dst, self.ast.ty(a));
                    let y = self.eval(b)?;
                    let v = self.binary(op, x, ty, y, self.ty(b))?;
                    self.cast(v, t, ty)
                };
                if let Place::Addr(p) = dst
                    && ty.lanes().is_some()
                {
                    self.b.store(self.vector_flags(a), v, p, 0);
                    return Ok(v);
                }
                self.write(dst, self.ast.ty(a), v)
            }
            Op::Step(a, inc, post) => {
                let dst = self.place(a)?;
                if self.ast.ty(a).0 & ATOMIC != 0 {
                    use forge_ir::{AtomicOrdering, AtomicRmwOp};
                    let Place::Addr(p) = dst else {
                        fail!("expected addressable atomic")
                    };
                    let op = match (ty == BOOL, inc) {
                        (true, true) => AtomicRmwOp::Xchg,
                        (true, false) => AtomicRmwOp::Xor,
                        (false, true) => AtomicRmwOp::Add,
                        (false, false) => AtomicRmwOp::Sub,
                    };
                    let step = self.ts.base(ty).map_or(1, |t| self.ts.size(t));
                    let one = self.b.iconst(ty.ir(), i64::from(step));
                    let old = self.b.atomic_rmw(op, AtomicOrdering::SeqCst, p, one);
                    return if post {
                        Ok(old)
                    } else if op == AtomicRmwOp::Xchg {
                        Ok(one)
                    } else {
                        self.updated(op, ty, old, one)
                    };
                }
                let old = self.read(dst, self.ast.ty(a));
                let one = self.b.iconst(Type::I32, 1);
                let new = self.binary(if inc { "+" } else { "-" }, old, ty, one, INT)?;
                let new = self.cast(new, ty.promote(), ty);
                let new = self.write(dst, self.ast.ty(a), new);
                if post { old } else { new }
            }
            Op::Cond(a, b, c) => {
                let cond = self.test(a)?;
                if !self.ts.optimize
                    && ty.integer()
                    && !ty.wide()
                    && self.register_arm(b)
                    && self.register_arm(c)
                {
                    let yes = self.as_type(b, ty)?;
                    let no = self.as_type(c, ty)?;
                    return Ok(self.b.select(cond, yes, no));
                }
                let yes = self.b.create_block();
                let no = self.b.create_block();
                let join = self.b.create_block();
                self.predict(a, yes, Some(no));
                self.b.brif(cond, yes, &[], no, &[]);
                self.settle(a);
                let result = if ty != VOID {
                    self.b.append_block_param(join, ty.ir())
                } else {
                    Value::INVALID
                };
                let known = self.ast.constant(self.p, self.ts, a).ok();
                for (block, arm) in [(yes, b), (no, c)] {
                    self.enter(block);
                    // No label leads into an expression.
                    let dead = self.dead;
                    self.dead |= known.is_some_and(|n| (n != 0) != (block == yes));
                    let v = self.as_type(arm, ty)?;
                    self.dead = dead;
                    if ty == VOID {
                        self.b.jump(join, &[]);
                    } else {
                        self.b.jump(join, &[v]);
                    }
                }
                self.enter(join);
                result
            }
            Op::Memory(kind, dst, src, len) => {
                let dst = self.as_type(dst, ty)?;
                let src = if kind == MemOpKind::Set {
                    let int = self.as_type(src, INT)?;
                    self.b.int_cast(int, Type::I8, false)
                } else {
                    self.as_type(src, ty)?
                };
                let len = self.as_type(len, ULONG)?;
                self.b.memop(kind, dst, src, len);
                dst
            }
            Op::Call(callee, proto, args) => self.call(callee, proto, args)?,
            Op::Splat(a) => {
                let v = self.eval(a)?;
                let result = self.b.splat(ty.shape().unwrap(), v);
                self.vector_result(ty, result)
            }
            Op::Lanes(args) => {
                let mut lanes = Values::new();
                for &e in &self.ast.args[args as usize] {
                    lanes.push(self.eval(e)?);
                }
                // Compare SSA values after evaluation. Repeated syntax can
                // still denote separate calls or volatile reads.
                let first = self.b.func.resolve(lanes[0]);
                let shape = ty.shape().unwrap();
                let result = if lanes.iter().all(|&x| self.b.func.resolve(x) == first) {
                    self.b.splat(shape, first)
                } else {
                    x86::from_lanes(&mut self.b, shape, &lanes)
                };
                self.vector_result(ty, result)
            }
        })
    }

    fn pack(&mut self, mut src: Value, t: Ty, parts: &Parts, out: &mut Values) {
        if let Some(&(k, off)) = parts.last()
            && off + k.bytes() > self.ts.size(t)
        {
            // A member at the end of another object cannot be over-read.
            let tmp = self.slot(t);
            let z = self.b.iconst(Type::I64, 0);
            self.b.store(MemFlags(0), z, tmp, off as i32);
            self.copy(tmp, src, t);
            src = tmp;
        }
        for &(k, off) in parts {
            out.push(self.b.load(k, MemFlags(0), src, off as i32));
        }
    }
    fn call(&mut self, callee: E, proto: u32, index: u32) -> Res<Value> {
        if let Err(error) = self.ts.check_layout(proto) {
            // The macros of <math.h> have a call for each type of argument.
            let ret = self.ts.protos[proto as usize].ret;
            if !self.dead || self.ts.aggregate(ret) {
                return Err(error);
            }
            // Should something reach it all the same, the program stops
            // instead of going on with a value that nobody computed.
            self.unreachable(false);
            return Ok(match ret.plain() {
                VOID => Value::INVALID,
                _ => self.zero_bits(ret.ir()),
            });
        }
        let f = &self.ts.protos[proto as usize];
        let plan = abi::call_plan(self.ts, proto)?;
        let mut args = Values::new();
        let dst = if self.ts.aggregate(f.ret) {
            self.slot(f.ret)
        } else {
            Value::INVALID
        };
        if plan.sret {
            args.push(dst);
        }
        let mut gp = plan.named_gp;
        let mut plan = plan;
        let mut specialized = false;
        for (i, &e) in self.ast.args[index as usize].iter().enumerate() {
            let ty = if let Some(&(_, ty)) = f.params.get(i) {
                ty
            } else {
                self.ty(e).default_argument()
            };
            // The caller of a transparent union supplies a member.
            let member = self.ty(e);
            let first = self.ts.passed(ty);
            let supplied = first != ty && !self.ts.compatible(member, ty);
            // An integer or a pointer goes in the same slot as the first
            // member, even if it is smaller.
            if supplied
                && !self.ts.aggregate(member)
                && !self.ts.aggregate(first)
                && !member.float()
                && (first.plain() != BOOL || member.plain() == BOOL)
            {
                let mut v = self.as_type(e, first)?;
                if plan.args[i].parts.is_empty() {
                    // Without a register left, SysV passes a copy of the
                    // union on the stack, and the IR the address to copy.
                    let tmp = self.slot(ty);
                    self.b.store(MemFlags(0), v, tmp, 0);
                    v = tmp;
                }
                args.push(v);
                continue;
            }
            let v = if supplied {
                let v = self.eval(e)?;
                let tmp = self.slot(ty);
                if self.ts.size(member) < self.ts.size(ty) {
                    self.clear(tmp, ty);
                }
                self.write(Place::Addr(tmp), member.plain(), v);
                tmp
            } else {
                self.as_type(e, ty)?
            };
            if self.ts.aggregate(ty) {
                let Some(arg) = plan.args.get(i) else {
                    // SysV reverts the entire pair to memory if only one
                    // integer register remains, preserving it for later args.
                    if abi::variadic_indirect(self.ts, ty)
                        || (self.ts.x86 && gp >= 5 && self.ts.size(ty) == 16)
                    {
                        let tmp = self.slot(ty);
                        self.copy(tmp, v, ty);
                        if self.ts.x86 {
                            // Include the unnamed argument's byval classification
                            // in a call-site signature without changing the import.
                            use forge_ir::{AbiParam, ArgPurpose};
                            specialized = true;
                            for &arg in &args[plan.sig.params.len()..] {
                                plan.sig
                                    .params
                                    .push(AbiParam::new(self.b.func.value_type(arg)));
                            }
                            plan.sig.params.push(AbiParam::with_purpose(
                                Type::I64,
                                ArgPurpose::ByVal {
                                    size: self.ts.size(ty),
                                    align: 8,
                                },
                            ));
                        } else {
                            gp += 1;
                        }
                        args.push(tmp);
                        continue;
                    }
                    // On Linux AArch64 the whole record goes to the stack
                    // if just x7 remains. Darwin already stacks all varargs.
                    if !self.ts.apple && !self.ts.x86 && gp == 7 && self.ts.size(ty) == 16 {
                        args.push(self.zero(LONG));
                        gp += 1;
                    }
                    for off in (0..self.ts.size(ty)).step_by(8) {
                        args.push(self.b.load(Type::I64, MemFlags(0), v, off as i32));
                        gp += 1;
                    }
                    continue;
                };
                if let Some(pad) = arg.padding {
                    args.push(self.zero(pad));
                }
                if arg.parts.is_empty() {
                    let tmp = self.slot(ty);
                    self.copy(tmp, v, ty);
                    args.push(tmp);
                } else {
                    self.pack(v, ty, &arg.parts, &mut args);
                }
            } else {
                if i >= f.params.len() && ty.wide() {
                    // Preserve the argument class through legalization. The
                    // two words have one ABI location, aligned as a pair.
                    specialized = true;
                    if !self.ts.x86 && !self.ts.apple {
                        gp = gp.next_multiple_of(2);
                    }
                    if !self.ts.x86 || gp + 2 <= 6 {
                        gp += 2;
                    }
                } else if i >= f.params.len() && !ty.ir().uses_fp_regs() {
                    gp += 1;
                }
                args.push(v);
            }
        }
        if specialized {
            for &arg in &args[plan.sig.params.len()..] {
                plan.sig
                    .params
                    .push(forge_ir::AbiParam::new(self.b.func.value_type(arg)));
            }
        }
        // An unprototyped call has a call-site signature distinct from
        // the declaration. Only a matching signature permits a direct call.
        let call = if let Op::Global(Symbol::Func(id)) = self.ast.get(callee).op
            && !specialized
            && self.ts.function(self.ast.ty(callee)) == Some(proto)
        {
            let ret: SmallVec<[Type; 4]> = plan.sig.returns.iter().map(|x| x.ty).collect();
            let call = self.b.call(id, &args, &ret);
            if self.ast.noreturn.contains(&callee) {
                // The path ends here: nothing after the call is compiled for
                // it, and no value stays alive across it.
                self.unreachable(true);
                return Ok(if self.ts.aggregate(f.ret) {
                    dst
                } else if f.ret == VOID {
                    Value::INVALID
                } else {
                    self.zero(f.ret)
                });
            }
            call
        } else {
            let ptr = self.eval(callee)?;
            let sig = self.b.func.import_signature(plan.sig);
            self.b.call_indirect(sig, ptr, &args)
        };
        Ok(if self.ts.aggregate(f.ret) {
            for (i, &(_, off)) in plan.ret.iter().enumerate() {
                self.b
                    .store(MemFlags(0), self.b.func.result(call, i), dst, off as i32);
            }
            dst
        } else if f.ret == VOID {
            Value::INVALID
        } else {
            self.b.func.first_result(call)
        })
    }
    // Ends the path. What follows is in a block that nothing jumps to.
    fn unreachable(&mut self, promise: bool) {
        self.b.trap(u16::from(promise && self.ts.optimize));
        let dead = self.b.create_block();
        self.enter(dead);
    }
    fn enter(&mut self, b: Block) {
        self.b.seal_block(b);
        self.b.switch_to_block(b);
    }
    // Code that nothing reaches goes nowhere. Its jump would give `b` a
    // predecessor that never runs, and every variable alive there a block
    // parameter, which -O0 keeps as copies.
    fn jump(&mut self, b: Block) {
        if self.b.is_filled() {
            return;
        }
        if self.b.is_unreachable() {
            self.b.trap(0);
        } else {
            self.b.jump(b, &[]);
        }
    }
    fn label(&mut self, id: Id, define: bool) -> Res<Block> {
        let (b, defined) = self
            .labels
            .entry(id)
            .or_insert_with(|| (self.b.create_block(), false));
        if define && *defined {
            fail!("duplicate label '{}'", self.p.get(id));
        }
        *defined |= define;
        Ok(*b)
    }
    fn resume_after_terminator(&mut self) {
        if self.b.is_filled() {
            let dead = self.b.create_block();
            self.enter(dead);
        }
    }
    fn cleanup(&mut self, s: S) -> Res<()> {
        if !self.b.is_filled()
            && let Some(&(mut at, end)) = self.ast.exits.get(&s)
        {
            while at != end {
                let (parent, call) = self.ast.callbacks[at - 1];
                self.eval(call)?;
                at = parent;
            }
        }
        Ok(())
    }
    fn stmt(&mut self, s: S) -> Res<()> {
        self.contents(s)?;
        if s != NONE
            && matches!(
                self.ast.stmts[s as usize],
                Stmt::Block(_) | Stmt::Loop { .. }
            )
        {
            self.cleanup(s)?;
        }
        Ok(())
    }
    fn contents(&mut self, s: S) -> Res<()> {
        if s == NONE {
            return Ok(());
        }
        let stmt = &self.ast.stmts[s as usize];
        if !matches!(stmt, Stmt::Label(_) | Stmt::Case(_) | Stmt::Block(_)) {
            self.resume_after_terminator();
        }
        match *stmt {
            Stmt::Block(ref list) => {
                for &s in list {
                    self.stmt(s)?;
                }
            }
            Stmt::Vla(ptr, size, bound, stride) => {
                let count = self.as_type(bound, ULONG)?;
                let too_large =
                    self.b
                        .icmp_imm(IntCC::Ugt, count, (u64::MAX / u64::from(stride)) as i64);
                let bad = self.b.create_block();
                let ok = self.b.create_block();
                self.b.brif(too_large, bad, &[], ok, &[]);
                self.enter(bad);
                self.b.trap(0);
                self.enter(ok);
                let bytes = self.b.imul_imm(count, i64::from(stride));
                let addr = self.alloca(bytes);
                self.write(self.locals[ptr as usize], ULONG, addr);
                self.write(self.locals[size as usize], ULONG, bytes);
            }
            Stmt::Asm(ref asm) => {
                let mut args = Values::new();
                let mut places = Vec::new();
                let mut results = Vec::new();
                for &e in &asm.outputs {
                    let ty = self.ast.ty(e);
                    let place = self.place(e)?;
                    if places.len() < asm.tied {
                        args.push(self.read(place, ty));
                    }
                    places.push((place, ty));
                    results.push(ty.ir());
                }
                for &e in &asm.inputs {
                    args.push(self.eval(e)?);
                }
                if let Some(op) = asm.unary {
                    args[0] = self.b.unary(op, results[0], args[0]);
                }
                let call = asm.callee.map(|id| self.b.call(id, &args, &results));
                if asm.memory && call.is_none() {
                    self.b.compiler_barrier();
                }
                for (i, (place, ty)) in places.into_iter().enumerate() {
                    let value = match call {
                        Some(inst) => self.b.func.result(inst, i),
                        None => args[i],
                    };
                    let value = if asm.clear_low == 0 {
                        value
                    } else {
                        let mask = self.b.iconst(Type::I64, !asm.clear_low as i64);
                        self.b.band(value, mask)
                    };
                    self.write(place, ty, value);
                }
            }
            Stmt::Eval(e) => {
                self.eval(e)?;
            }
            Stmt::Init(id, i) => {
                self.init(self.locals[id as usize], self.ast.locals[id as usize].ty, i)?
            }
            // C11 6.2.4p6: the value becomes indeterminate each time the
            // declaration is reached. Without this definition, a read that is
            // not dominated by an assignment keeps the value of the previous
            // iteration (or handler) alive through every block of the loop.
            // Objects in memory get a marker for the same reason: they may
            // become registers once the calls taking their address are gone.
            Stmt::Indeterminate(id, dominates) => match self.locals[id as usize] {
                Place::Var(var) => {
                    let any = self.zero_bits(self.b.var_type(var));
                    self.b.def_var(var, any);
                }
                Place::Addr(addr) => {
                    if dominates
                        && self.ast.locals[id as usize].ty.0 & VOL == 0
                        && let ValueDef::Result(inst, _) = self.b.func.value_def(addr)
                        && let InstData::StackAddr { slot, offset: 0 } = *self.b.func.inst(inst)
                        && self.b.func.slots[slot.index()].size < SCOPED_SLOT_MIN_BYTES
                    {
                        self.b.lifetime(LifetimeKind::Start, slot);
                    }
                }
                Place::BitUnit(..) => unreachable!(),
            },
            Stmt::Ret(e) => {
                // Capture a scalar before running callbacks. For an eligible
                // named record the local itself is the return object, so the
                // final register or memory copy observes its callbacks.
                let v = if e == NONE {
                    Value::INVALID
                } else {
                    self.as_type(e, self.ret)?
                };
                let record = self.ts.aggregate(self.ret);
                // Darwin follows Clang's named return object convention.
                // GCC copies the record before the callback on Linux.
                let named = self.ts.apple
                    && record
                    && self.ast.exits.contains_key(&s)
                    && named_result(self.ast, e, self.plan.args.len());
                if named {
                    self.cleanup(s)?;
                }
                let mut values = Values::new();
                if self.plan.sret {
                    self.copy(self.sret, v, self.ret);
                } else if record {
                    self.pack(v, self.ret, &self.plan.ret.clone(), &mut values);
                } else if self.ret != VOID {
                    values.push(v);
                }
                if !named {
                    self.cleanup(s)?;
                }
                self.finish(&values);
            }
            Stmt::If(ref arms, no) => {
                let end = self.b.create_block();
                for (i, &(e, yes)) in arms.iter().enumerate() {
                    let cond = self.test(e)?;
                    let t = self.b.create_block();
                    let f = if no == NONE && i + 1 == arms.len() {
                        end
                    } else {
                        self.b.create_block()
                    };
                    self.predict(e, t, (f != end).then_some(f));
                    self.b.brif(cond, t, &[], f, &[]);
                    self.settle(e);
                    self.enter(t);
                    self.stmt(yes)?;
                    self.jump(end);
                    if f != end {
                        self.enter(f);
                    }
                }
                if no != NONE {
                    self.stmt(no)?;
                    self.jump(end);
                }
                self.enter(end);
            }
            Stmt::Loop {
                pre,
                cond,
                step,
                body,
                post,
            } => {
                if self.ts.widen && self.widen_reduction(s)? {
                    return Ok(());
                }
                self.stmt(pre)?;
                let head = self.b.create_block();
                let run = self.b.create_block();
                let end = self.b.create_block();
                let next = if step == NONE {
                    head
                } else {
                    self.b.create_block()
                };
                let outer = (self.stop.replace(end), self.again.replace(next));
                self.jump(if post { run } else { head });
                self.b.switch_to_block(head);
                if cond != NONE {
                    let v = self.test(cond)?;
                    self.b.brif(v, run, &[], end, &[]);
                    self.settle(cond);
                } else {
                    self.b.jump(run, &[]);
                }
                self.enter(run);
                self.stmt(body)?;
                self.jump(next);
                if step != NONE {
                    self.enter(next);
                    self.eval(step)?;
                    self.jump(head);
                }
                self.b.seal_block(head);
                self.enter(end);
                (self.stop, self.again) = outer;
            }
            Stmt::Switch(e, body) => {
                let t = self.ty(e).promote();
                let arg = self.as_type(e, t)?;
                let dispatch = self.b.current_block().unwrap();
                let end = self.b.create_block();
                let other = self.stop.replace(end);
                let outer = self.switch.replace(Cases {
                    mask: t.ir().mask(),
                    labels: vec![],
                    seen: Set::default(),
                    default: None,
                });
                let start = self.b.create_block();
                self.enter(start);
                self.stmt(body)?;
                self.jump(end);
                let cases = self.switch.take().unwrap();
                self.b.switch_to_block(dispatch);
                self.b
                    .switch(arg, &cases.labels, cases.default.unwrap_or(end));
                self.settle(e);
                self.switch = outer;
                self.stop = other;
                self.enter(end);
            }
            Stmt::Case(n) => {
                let block = self.b.create_block();
                let cases = self.switch.as_mut().ok_or("case outside switch")?;
                if let Some(n) = n {
                    let key = n as u64 & cases.mask;
                    if !cases.seen.insert(key) {
                        fail!("duplicate case");
                    }
                    cases.labels.push((key, block));
                } else if cases.default.replace(block).is_some() {
                    fail!("duplicate default");
                }
                self.jump(block);
                self.b.switch_to_block(block);
            }
            Stmt::Break => {
                self.cleanup(s)?;
                self.jump(self.stop.ok_or("break outside loop or switch")?);
            }
            Stmt::Continue => {
                self.cleanup(s)?;
                self.jump(self.again.ok_or("continue outside loop")?);
            }
            Stmt::Label(id) => {
                let b = self.label(id, true)?;
                self.jump(b);
                self.b.switch_to_block(b);
            }
            Stmt::Indirect(e) => {
                // goto *table[i] already supplies an index. Avoid loading
                // an opaque token only to look it up in a second table.
                let (key, v) = match self.ast.indexed_jump(e) {
                    Some((_, sym, index)) => (Some(sym), self.as_type(index, ULONG)?),
                    None => (None, self.eval(e)?),
                };
                let (block, _) = *self.indirect.entry(key).or_insert_with(|| {
                    let block = self.b.create_block();
                    (block, self.b.append_block_param(block, Type::I64))
                });
                self.b.jump(block, &[v]);
            }
            Stmt::Goto(id) => {
                self.cleanup(s)?;
                let b = self.label(id, false)?;
                self.jump(b);
            }
        }
        Ok(())
    }
}

fn named_result(ast: &Body, e: E, params: usize) -> bool {
    let Op::Local(id) = ast.get(e).op else {
        return false;
    };
    id as usize >= params
        && ast.ty(e).0 & VOL == 0
        && ast.stmts.iter().all(|s| match *s {
            Stmt::Ret(other) => {
                other != NONE && matches!(ast.get(other).op, Op::Local(n) if n == id)
            }
            _ => true,
        })
}
