//! Target-independent IR legalization: splitting `i128` into 64-bit halves.

use smallvec::SmallVec;

use forge_ir::analysis::{Cfg, reverse_postorder};
use forge_ir::*;

use crate::isa::{CodegenError, LibCall};

/// Reusable scratch for the legalizer.
#[derive(Default)]
pub struct LegalizeScratch {
    map: Vec<(Value, Value)>,
}

const LIBCALLS: &[LibCall] = &[
    LibCall::Memcpy,
    LibCall::Memmove,
    LibCall::Memset,
    LibCall::Udivti3,
    LibCall::Divti3,
    LibCall::Umodti3,
    LibCall::Modti3,
    LibCall::FixDfTi,
    LibCall::FixUnsDfTi,
    LibCall::FixSfTi,
    LibCall::FixUnsSfTi,
    LibCall::FloatTiDf,
    LibCall::FloatUnTiDf,
    LibCall::FloatTiSf,
    LibCall::FloatUnTiSf,
    // Stack protector (see `stack_protect`): the guard-load pseudo-call
    // and the failure handlers.
    LibCall::StackChkGuard,
    LibCall::StackChkFail,
    LibCall::SecurityCheckCookie,
];

/// The reserved function id standing for a runtime-library call.
pub fn libcall_func_id(lc: LibCall) -> FuncId {
    let k = LIBCALLS.iter().position(|&l| l == lc).unwrap();
    FuncId(u32::MAX - 1 - k as u32)
}

/// Inverse of [`libcall_func_id`].
pub fn func_id_libcall(id: FuncId) -> Option<LibCall> {
    let k = (u32::MAX - 1).checked_sub(id.0)? as usize;
    LIBCALLS.get(k).copied()
}

/// C signature of a runtime-library function.
pub fn libcall_signature(lc: LibCall) -> Signature {
    use Type::*;
    match lc {
        LibCall::Memcpy | LibCall::Memmove => Signature::new(&[I64, I64, I64], &[I64]),
        LibCall::Memset => Signature::new(&[I64, I32, I64], &[I64]),
        LibCall::Udivti3 | LibCall::Divti3 | LibCall::Umodti3 | LibCall::Modti3 => Signature::new(&[I128, I128], &[I128]),
        LibCall::FixDfTi | LibCall::FixUnsDfTi => Signature::new(&[F64], &[I128]),
        LibCall::FixSfTi | LibCall::FixUnsSfTi => Signature::new(&[F32], &[I128]),
        LibCall::FloatTiDf | LibCall::FloatUnTiDf => Signature::new(&[I128], &[F64]),
        LibCall::FloatTiSf | LibCall::FloatUnTiSf => Signature::new(&[I128], &[F32]),
        // A variable or probe helper, never called through the legalizer.
        LibCall::WinTlsIndex | LibCall::WinChkstk | LibCall::WinChkstkMsvc => Signature::default(),
        // Called by the TLS code sequence only.
        LibCall::TlsGetAddr => Signature::new(&[I64], &[I64]),
        // The guard-load pseudo-call (`stack_protect::GUARD_CALL`).
        LibCall::StackChkGuard => Signature::new(&[], &[I64]),
        LibCall::StackChkFail => Signature::new(&[], &[]),
        LibCall::SecurityCheckCookie => Signature::new(&[I64], &[]),
        LibCall::SecurityCookie => Signature::default(),
    }
}

/// Is `inst` (of a legalized function) the split of a `v128` into its
/// `(lo, hi)` `i64` halves?
pub fn is_v128_split(f: &Function, inst: Inst) -> bool {
    matches!(*f.inst(inst), InstData::Unary { op: UnaryOp::Bitcast, arg, .. } if f.value_type(f.resolve(arg)) == Type::V128)
        && f.num_results(inst) == 2
}

/// Is `inst` (of a legalized function) the concatenation of two `i64`
/// halves `(lo, hi)` into a `v128`?
pub fn is_v128_concat(f: &Function, inst: Inst) -> bool {
    matches!(*f.inst(inst), InstData::Binary { op: BinaryOp::Bor, .. })
        && f.num_results(inst) == 1
        && f.value_type(f.first_result(inst)) == Type::V128
}

/// Returns `Some(new function)` if `f` uses `i128` and had to be rewritten,
/// `None` if it is already legal.
pub fn legalize_i128(f: &Function, decls: &ModuleDecls, s: &mut LegalizeScratch) -> Result<Option<Function>, CodegenError> {
    let uses_i128 = f.values.iter().any(|v| v.ty == Type::I128);
    if !uses_i128 {
        return Ok(None);
    }
    let mut l = Legalizer { old: f, decls, new: Function::new_with_ptr(f.name.clone(), f.sig.clone(), f.ptr_32), map: std::mem::take(&mut s.map) };
    l.new.aarch64_fp16 = f.aarch64_fp16;
    l.new.stack_protector = f.stack_protector;
    l.new.opt_size = f.opt_size;
    let r = l.run();
    s.map = std::mem::take(&mut l.map);
    r.map(|()| Some(l.new)).map_err(|e| CodegenError::Unsupported(format!("{}: {e}", f.name)))
}

struct Legalizer<'a> {
    old: &'a Function,
    decls: &'a ModuleDecls,
    new: Function,
    /// old value -> (new value, INVALID) or (lo, hi) for i128.
    map: Vec<(Value, Value)>,
}

type R<T> = Result<T, String>;

/// The split of a constant i128 expression can expose constants to ordinary
/// scalar operations which were not constant in the original function.
/// Fold these while rebuilding the function, using the IR's bit patterns
/// and modulo-width shift amounts. No trapping or floating-point operation
/// is evaluated here.
fn scalar_const_bin(op: BinaryOp, ty: Type, a: i64, b: i64) -> Option<i64> {
    use BinaryOp::*;
    if !ty.is_int() || ty == Type::I128 {
        return None;
    }
    let w = ty.bits();
    let mask = ty.mask();
    let (a, b) = (a as u64 & mask, b as u64 & mask);
    let n = b % u64::from(w);
    let r = match op {
        Iadd => a.wrapping_add(b),
        Isub => a.wrapping_sub(b),
        Imul => a.wrapping_mul(b),
        Band => a & b,
        Bor => a | b,
        Bxor => a ^ b,
        Ishl => a << n,
        Ushr => a >> n,
        Sshr => ((((a << (64 - w)) as i64) >> (64 - w)) >> n) as u64,
        _ => return None,
    };
    Some((r & mask) as i64)
}

fn scalar_const_un(op: UnaryOp, from: Type, to: Type, x: i64) -> Option<i64> {
    use UnaryOp::*;
    if !from.is_int() || !to.is_int() || from == Type::I128 || to == Type::I128 {
        return None;
    }
    let x = x as u64 & from.mask();
    let r = match op {
        Uext | Trunc => x,
        Sext => (((x << (64 - from.bits())) as i64) >> (64 - from.bits())) as u64,
        Ineg => x.wrapping_neg(),
        Bnot => !x,
        _ => return None,
    };
    Some((r & to.mask()) as i64)
}

impl Legalizer<'_> {
    fn run(&mut self) -> R<()> {
        let old = self.old;
        self.map.clear();
        self.map.resize(old.values.len(), (Value::INVALID, Value::INVALID));
        self.new.slots = old.slots.clone();
        self.new.sigs = old.sigs.clone();
        // Same block numbering and layout.
        for _ in 0..old.blocks.len() {
            self.new.create_block();
        }
        self.new.layout = old.layout.clone();
        self.new.pgo_entry_count = old.pgo_entry_count;
        self.new.pgo_block_counts = old.pgo_block_counts.clone();
        // The preferred emission order too: without it the backend emits
        // the blocks in `layout` order with every edge block inline (blocks
        // added below are not in it; they are emitted last, where `layout`
        // has them).
        self.new.emit_order = old.emit_order.clone();
        for (bi, bd) in old.blocks.iter().enumerate() {
            let b = Block::new(bi);
            self.new.blocks[bi].cold = bd.cold;
            for &p in &bd.params {
                let ty = old.value_type(p);
                if ty == Type::I128 {
                    let lo = self.new.append_block_param(b, Type::I64);
                    let hi = self.new.append_block_param(b, Type::I64);
                    self.map[p.index()] = (lo, hi);
                } else {
                    let n = self.new.append_block_param(b, ty);
                    self.map[p.index()] = (n, Value::INVALID);
                }
            }
        }
        let cfg = Cfg::compute(old);
        let rpo = reverse_postorder(old, &cfg);
        for &b in &rpo {
            for &inst in old.block_insts(b) {
                self.inst(b, inst)?;
            }
        }
        Ok(())
    }

    // -------------------------------------------------------- helpers

    fn v(&self, v: Value) -> Value {
        let m = self.map[self.old.resolve(v).index()];
        debug_assert!(m.0.is_valid(), "unmapped value {v}");
        m.0
    }
    fn pair(&self, v: Value) -> (Value, Value) {
        self.map[self.old.resolve(v).index()]
    }
    fn is128(&self, v: Value) -> bool {
        self.old.value_type(self.old.resolve(v)) == Type::I128
    }
    /// Values passed for `v` in a flattened argument list.
    fn flat(&self, v: Value, out: &mut SmallVec<[Value; 8]>) {
        let (a, b) = self.pair(v);
        out.push(a);
        if b.is_valid() {
            out.push(b);
        }
    }

    fn add(&mut self, b: Block, data: InstData, tys: &[Type]) -> Inst {
        let i = self.new.make_inst(data, tys);
        self.new.append_inst(b, i);
        i
    }
    fn add1(&mut self, b: Block, data: InstData, ty: Type) -> Value {
        let i = self.add(b, data, &[ty]);
        self.new.first_result(i)
    }
    fn iconst(&mut self, b: Block, ty: Type, imm: i64) -> Value {
        self.add1(b, InstData::Iconst { ty, imm }, ty)
    }
    /// The constant an `i64` value was built from, if any. The helpers
    /// below fold on it: the halves of a zero-extended or constant `i128`
    /// are constants, so a widening multiply or a shift by a constant
    /// would otherwise expand to the general sequence.
    fn k(&self, v: Value) -> Option<i64> {
        if self.new.value_type(v) != Type::I64 {
            return None;
        }
        self.new.iconst_value(v)
    }
    /// `hi` is the sign word of `lo`: `lo >> 63` (arithmetic), what `sext`
    /// to `i128` makes, or the matching constant.
    fn is_sign_of(&self, hi: Value, lo: Value) -> bool {
        if let (Some(h), Some(l)) = (self.k(hi), self.k(lo)) {
            return h == l >> 63;
        }
        matches!(
            self.new.value_inst_data(hi),
            Some(&InstData::Binary { op: BinaryOp::Sshr, args: [x, n] }) if self.new.resolve(x) == lo && self.k(n) == Some(63)
        )
    }
    fn bin(&mut self, b: Block, op: BinaryOp, x: Value, y: Value) -> Value {
        use BinaryOp::*;
        let ty = self.new.value_type(x);
        if ty == Type::I8 && matches!(op, Bor | Band) {
            // Overflow flags are i8. A word known not to carry contributes
            // a constant zero to the combined overflow predicate.
            let (p, q) = (self.new.iconst_value(x), self.new.iconst_value(y));
            if x == y { return x; }
            if p == Some(0) { return if op == Bor { y } else { x }; }
            if q == Some(0) { return if op == Bor { x } else { y }; }
        }
        if ty == Type::I64 {
            if x == y {
                match op {
                    Band | Bor => return x,
                    Isub | Bxor => return self.iconst(b, ty, 0),
                    _ => {}
                }
            }
            let (cx, cy) = (self.k(x), self.k(y));
            if let (Some(p), Some(q)) = (cx, cy) {
                let (pu, qu) = (p as u64, q as u64);
                let r = match op {
                    Iadd => Some(pu.wrapping_add(qu)),
                    Isub => Some(pu.wrapping_sub(qu)),
                    Imul => Some(pu.wrapping_mul(qu)),
                    Umulhi => Some(((pu as u128 * qu as u128) >> 64) as u64),
                    Band => Some(pu & qu),
                    Bor => Some(pu | qu),
                    Bxor => Some(pu ^ qu),
                    Ishl if qu < 64 => Some(pu << qu),
                    Ushr if qu < 64 => Some(pu >> qu),
                    Sshr if qu < 64 => Some((p >> qu) as u64),
                    _ => None,
                };
                if let Some(r) = r {
                    return self.iconst(b, Type::I64, r as i64);
                }
            }
            match (op, cx, cy) {
                (Iadd | Bor | Bxor, Some(0), _) => return y,
                (Iadd | Isub | Bor | Bxor | Ishl | Ushr | Sshr, _, Some(0)) => return x,
                (Imul | Umulhi | Band, Some(0), _) | (Ishl | Ushr, Some(0), _) => return x,
                (Imul | Umulhi | Band, _, Some(0)) => return y,
                (Band, Some(-1), _) | (Imul, Some(1), _) => return y,
                (Band, _, Some(-1)) | (Imul, _, Some(1)) => return x,
                (Bor, Some(-1), _) => return x,
                (Bor, _, Some(-1)) => return y,
                (Umulhi, Some(1), _) | (Umulhi, _, Some(1)) => return self.iconst(b, ty, 0),
                _ => {}
            }
            // (v << c1) << c2 and (v >> c1) >> c2 (logical).
            if let (Ishl | Ushr, Some(c2)) = (op, cy)
                && (0..64).contains(&c2)
                && let Some(&InstData::Binary { op: op1, args: [v, c1v] }) = self.new.value_inst_data(x)
                && op1 == op
                && let Some(c1) = self.k(c1v)
                && (0..64).contains(&c1)
            {
                if c1 + c2 >= 64 {
                    return self.iconst(b, Type::I64, 0);
                }
                let c = self.iconst(b, Type::I64, c1 + c2);
                return self.add1(b, InstData::Binary { op, args: [v, c] }, ty);
            }
        }
        self.add1(b, InstData::Binary { op, args: [x, y] }, ty)
    }
    fn un(&mut self, b: Block, op: UnaryOp, ty: Type, x: Value) -> Value {
        use UnaryOp::*;
        let from = self.new.value_type(x);
        if let Some(c) = self.new.iconst_value(x)
            && let Some(k) = scalar_const_un(op, from, ty, c)
        {
            return self.iconst(b, ty, k);
        }
        if ty == Type::I64 && let Some(c) = self.new.iconst_value(x) {
            let k = match op {
                Uext => (c as u64 & from.mask()) as i64,
                Sext => (c << (64 - from.bits())) >> (64 - from.bits()),
                Bnot => !c,
                Clz => c.leading_zeros() as i64,
                Ctz => c.trailing_zeros() as i64,
                Popcnt => c.count_ones() as i64,
                Bswap => c.swap_bytes(),
                Bitrev => c.reverse_bits(),
                _ => return self.add1(b, InstData::Unary { op, ty, arg: x }, ty),
            };
            return self.iconst(b, ty, k);
        }
        if op == Trunc
            && let Some(&InstData::Unary { op: Sext | Uext, arg, .. }) = self.new.value_inst_data(x)
            && self.new.value_type(arg) == ty
        {
            return arg;
        }
        self.add1(b, InstData::Unary { op, ty, arg: x }, ty)
    }
    fn icmp(&mut self, b: Block, cc: IntCC, x: Value, y: Value) -> Value {
        if x == y {
            let equal = matches!(cc, IntCC::Eq | IntCC::Sge | IntCC::Sle | IntCC::Uge | IntCC::Ule);
            return self.iconst(b, Type::I8, equal as i64);
        }
        let (cx, cy) = (self.k(x), self.k(y));
        if let (Some(p), Some(q)) = (cx, cy) {
            let (pu, qu) = (p as u64, q as u64);
            let r = match cc {
                IntCC::Eq => p == q,
                IntCC::Ne => p != q,
                IntCC::Slt => p < q,
                IntCC::Sle => p <= q,
                IntCC::Sgt => p > q,
                IntCC::Sge => p >= q,
                IntCC::Ult => pu < qu,
                IntCC::Ule => pu <= qu,
                IntCC::Ugt => pu > qu,
                IntCC::Uge => pu >= qu,
            };
            return self.iconst(b, Type::I8, r as i64);
        }
        // Unsigned word endpoints decide some comparisons even when the
        // other word is unknown.
        let never_greater = cx == Some(0) || cy == Some(-1);
        let never_less = cx == Some(-1) || cy == Some(0);
        match cc {
            IntCC::Ult if never_less => return self.iconst(b, Type::I8, 0),
            IntCC::Uge if never_less => return self.iconst(b, Type::I8, 1),
            IntCC::Ugt if never_greater => return self.iconst(b, Type::I8, 0),
            IntCC::Ule if never_greater => return self.iconst(b, Type::I8, 1),
            _ => {}
        }
        self.add1(b, InstData::Icmp { cc, args: [x, y] }, Type::I8)
    }
    fn select(&mut self, b: Block, c: Value, x: Value, y: Value) -> Value {
        if x == y || self.k(x).is_some_and(|k| Some(k) == self.k(y)) {
            return x;
        }
        if self.new.value_type(c) == Type::I8
            && let Some(k) = self.new.iconst_value(c)
        {
            return if k as u8 != 0 { x } else { y };
        }
        let ty = self.new.value_type(x);
        self.add1(b, InstData::Select { cond: c, args: [x, y] }, ty)
    }
    fn ovf(&mut self, b: Block, op: OverflowOp, x: Value, y: Value) -> (Value, Value) {
        if matches!(op, OverflowOp::Uadd | OverflowOp::Usub) && self.new.value_type(x) == Type::I64 {
            let (cx, cy) = (self.k(x), self.k(y));
            let add = op == OverflowOp::Uadd;
            let folded = match (cx, cy) {
                (Some(p), Some(q)) => {
                    let (r, o) = if add { (p as u64).overflowing_add(q as u64) } else { (p as u64).overflowing_sub(q as u64) };
                    Some((self.iconst(b, Type::I64, r as i64), o))
                }
                (_, Some(0)) => Some((x, false)),
                (Some(0), _) if add => Some((y, false)),
                _ => None,
            };
            if let Some((r, o)) = folded {
                return (r, self.iconst(b, Type::I8, o as i64));
            }
        }
        let i = self.add(b, InstData::Overflow { op, args: [x, y] }, &[Type::I64, Type::I8]);
        (self.new.result(i, 0), self.new.result(i, 1))
    }
    fn set(&mut self, old: Value, v: Value) {
        self.map[old.index()] = (v, Value::INVALID);
    }
    fn set2(&mut self, old: Value, lo: Value, hi: Value) {
        self.map[old.index()] = (lo, hi);
    }

    fn block_call(&mut self, bc: &BlockCall) -> BlockCall {
        let mut args: SmallVec<[Value; 8]> = SmallVec::new();
        for &a in self.old.list(bc.args) {
            self.flat(a, &mut args);
        }
        self.new.block_call(bc.block, &args)
    }

    /// Calls a runtime-library function.
    fn libcall(&mut self, b: Block, lc: LibCall, args: &[Value]) -> SmallVec<[Value; 2]> {
        let sig = libcall_signature(lc);
        let mut rtys: SmallVec<[Type; 2]> = SmallVec::new();
        for r in &sig.returns {
            if r.ty == Type::I128 {
                rtys.push(Type::I64);
                rtys.push(Type::I64);
            } else {
                rtys.push(r.ty);
            }
        }
        let list = self.new.make_list(args);
        let i = self.add(b, InstData::Call { callee: libcall_func_id(lc), args: list }, &rtys);
        self.new.inst_results(i).collect()
    }

    // ---------------------------------------------------- shifts (pairs)

    /// Shift or rotate two words. `out` supplies the carry bits to `into`.
    /// Each word shift already takes its count modulo 64. Bit 6 decides
    /// whether the result crosses the word boundary.
    fn shift128(&mut self, b: Block, op: BinaryOp, lo: Value, hi: Value, n: Value) -> (Value, Value) {
        use BinaryOp::*;
        let left = matches!(op, Ishl | Rotl);
        let rotate = matches!(op, Rotl | Rotr);
        let (shift, cross) = if left { (Ishl, Ushr) } else { (Ushr, Ishl) };
        let outer_shift = if op == Sshr { Sshr } else { shift };
        let (mut out, mut into) = if left { (lo, hi) } else { (hi, lo) };
        let pair = |out, into| if left { (out, into) } else { (into, out) };
        let fill = |me: &mut Self| {
            if op == Sshr {
                let c = me.iconst(b, Type::I64, 63);
                me.bin(b, Sshr, hi, c)
            } else {
                me.iconst(b, Type::I64, 0)
            }
        };

        let k = self.k(n).map(|k| k & 127);
        let (amount, complement) = if let Some(k) = k {
            if k >= 64 {
                if !rotate {
                    let count = self.iconst(b, Type::I64, k - 64);
                    let word = self.bin(b, outer_shift, out, count);
                    return pair(fill(self), word);
                }
                std::mem::swap(&mut out, &mut into);
            }
            let m = k & 63;
            if m == 0 {
                return pair(out, into);
            }
            (self.iconst(b, Type::I64, m), self.iconst(b, Type::I64, 64 - m))
        } else {
            (n, self.un(b, UnaryOp::Bnot, Type::I64, n))
        };
        let carry = |me: &mut Self, mut word| {
            if k.is_none() {
                // Split 64 - m into 1 + (63 - m) so m == 0 contributes zero.
                let one = me.iconst(b, Type::I64, 1);
                word = me.bin(b, cross, word, one);
            }
            me.bin(b, cross, word, complement)
        };
        let shifted_out = self.bin(b, outer_shift, out, amount);
        let carry_into = carry(self, out);
        let shifted_into = self.bin(b, shift, into, amount);
        let small_into = self.bin(b, Bor, shifted_into, carry_into);
        let small_out = if rotate {
            let carry_out = carry(self, into);
            self.bin(b, Bor, shifted_out, carry_out)
        } else {
            shifted_out
        };
        if k.is_some() {
            return pair(small_out, small_into);
        }
        let bit = self.iconst(b, Type::I64, 64);
        let mask = self.bin(b, Band, n, bit);
        let zero = self.iconst(b, Type::I64, 0);
        let big = self.icmp(b, IntCC::Ne, mask, zero);
        let big_out = if rotate { small_into } else { fill(self) };
        pair(self.select(b, big, big_out, small_out), self.select(b, big, small_out, small_into))
    }

    fn sub128(&mut self, b: Block, alo: Value, ahi: Value, blo: Value, bhi: Value) -> (Value, Value) {
        let (lo, c) = self.ovf(b, OverflowOp::Usub, alo, blo);
        let cx = self.un(b, UnaryOp::Uext, Type::I64, c);
        let t = self.bin(b, BinaryOp::Isub, ahi, bhi);
        let hi = self.bin(b, BinaryOp::Isub, t, cx);
        (lo, hi)
    }

    /// Words 1, 2 and 3 of the 256-bit product, least significant first.
    /// Checked multiplication also needs word 1 of the very same carry chain.
    fn wide_product(&mut self, b: Block, (a0, a1): (Value, Value), (b0, b1): (Value, Value), signed: bool) -> (Value, Value, Value) {
        use BinaryOp::*;
        let hi00 = self.bin(b, Umulhi, a0, b0);
        let lo01 = self.bin(b, Imul, a0, b1);
        let hi01 = self.bin(b, Umulhi, a0, b1);
        let lo10 = self.bin(b, Imul, a1, b0);
        let hi10 = self.bin(b, Umulhi, a1, b0);
        let lo11 = self.bin(b, Imul, a1, b1);
        let hi11 = self.bin(b, Umulhi, a1, b1);
        // carry out of the middle column: hi00 + lo01 + lo10
        let (t, ca) = self.ovf(b, OverflowOp::Uadd, hi00, lo01);
        let (middle, cb) = self.ovf(b, OverflowOp::Uadd, t, lo10);
        let cax = self.un(b, UnaryOp::Uext, Type::I64, ca);
        let cbx = self.un(b, UnaryOp::Uext, Type::I64, cb);
        let cmid = self.bin(b, Iadd, cax, cbx);
        // low word of the result: lo11 + hi01 + hi10 + cmid
        let (r0, cc) = self.ovf(b, OverflowOp::Uadd, lo11, hi01);
        let (r1, cd) = self.ovf(b, OverflowOp::Uadd, r0, hi10);
        let (r2, ce) = self.ovf(b, OverflowOp::Uadd, r1, cmid);
        let ccx = self.un(b, UnaryOp::Uext, Type::I64, cc);
        let cdx = self.un(b, UnaryOp::Uext, Type::I64, cd);
        let cex = self.un(b, UnaryOp::Uext, Type::I64, ce);
        let h = self.bin(b, Iadd, hi11, ccx);
        let h = self.bin(b, Iadd, h, cdx);
        let h = self.bin(b, Iadd, h, cex);
        if !signed {
            return (middle, r2, h);
        }
        // mulhs(a,b) = mulhu(a,b) - (a < 0 ? b : 0) - (b < 0 ? a : 0).
        let c63 = self.iconst(b, Type::I64, 63);
        let sa = self.bin(b, Sshr, a1, c63);
        let sb = self.bin(b, Sshr, b1, c63);
        let (xlo, xhi) = (self.bin(b, Band, sa, b0), self.bin(b, Band, sa, b1));
        let (ylo, yhi) = (self.bin(b, Band, sb, a0), self.bin(b, Band, sb, a1));
        let (l, h) = self.sub128(b, r2, h, xlo, xhi);
        let (l, h) = self.sub128(b, l, h, ylo, yhi);
        (middle, l, h)
    }

    /// i128 comparison `a cc b`, returns i8.
    fn cmp128(&mut self, b: Block, cc: IntCC, (alo, ahi): (Value, Value), (blo, bhi): (Value, Value)) -> Value {
        let lcc = match cc {
            IntCC::Slt => IntCC::Ult,
            IntCC::Sle => IntCC::Ule,
            IntCC::Sgt => IntCC::Ugt,
            IntCC::Sge => IntCC::Uge,
            cc => cc,
        };
        let same = |x, y| x == y || self.k(x).is_some_and(|k| self.k(y) == Some(k));
        if same(ahi, bhi) {
            return self.icmp(b, lcc, alo, blo);
        }
        if same(alo, blo) || (self.k(ahi).is_some() && self.k(bhi).is_some()) {
            return self.icmp(b, cc, ahi, bhi);
        }
        match cc {
            IntCC::Eq | IntCC::Ne => {
                let x = self.bin(b, BinaryOp::Bxor, alo, blo);
                let y = self.bin(b, BinaryOp::Bxor, ahi, bhi);
                let o = self.bin(b, BinaryOp::Bor, x, y);
                let z = self.iconst(b, Type::I64, 0);
                self.icmp(b, cc, o, z)
            }
            _ => {
                if !cc.is_signed() {
                    for (lo, hi, kl, kh, pred) in [(alo, ahi, blo, bhi, cc), (blo, bhi, alo, ahi, cc.swap())] {
                        if self.k(kh) != Some(0) { continue; }
                        let Some(k) = self.k(kl) else { continue };
                        let limit = match pred {
                            IntCC::Ult | IntCC::Uge => Some(k as u64),
                            _ => (k as u64).checked_add(1),
                        };
                        if let Some(limit) = limit && limit.is_power_of_two() {
                            // x < 2^k iff (hi | (lo >> k)) == 0; x <= 0
                            // and x > 0 are the k == 0 case.
                            let n = self.iconst(b, Type::I64, i64::from(limit.trailing_zeros()));
                            let bits = self.bin(b, BinaryOp::Ushr, lo, n);
                            let bits = self.bin(b, BinaryOp::Bor, hi, bits);
                            let z = self.iconst(b, Type::I64, 0);
                            let test = if matches!(pred, IntCC::Ult | IntCC::Ule) { IntCC::Eq } else { IntCC::Ne };
                            return self.icmp(b, test, bits, z);
                        }
                    }
                }
                let hcc = match cc {
                    IntCC::Slt | IntCC::Sle => IntCC::Slt,
                    IntCC::Sgt | IntCC::Sge => IntCC::Sgt,
                    IntCC::Ult | IntCC::Ule => IntCC::Ult,
                    _ => IntCC::Ugt,
                };
                let lc = self.icmp(b, lcc, alo, blo);
                if let Some(k) = self.new.iconst_value(lc) {
                    let cc = if k == 0 { hcc } else { hcc.swap().inverse() };
                    return self.icmp(b, cc, ahi, bhi);
                }
                if !cc.is_signed() && (self.k(ahi) == Some(0) || self.k(bhi) == Some(0)) {
                    let high_wins = (hcc == IntCC::Ult) == (self.k(ahi) == Some(0));
                    let hc = self.icmp(b, if high_wins { IntCC::Ne } else { IntCC::Eq }, ahi, bhi);
                    return self.bin(b, if high_wins { BinaryOp::Bor } else { BinaryOp::Band }, hc, lc);
                }
                let heq = self.icmp(b, IntCC::Eq, ahi, bhi);
                let hc = self.icmp(b, hcc, ahi, bhi);
                self.select(b, heq, lc, hc)
            }
        }
    }

    // ---------------------------------------------------- instructions

    fn inst(&mut self, b: Block, inst: Inst) -> R<()> {
        let old = self.old;
        let d = *old.inst(inst);
        let res: SmallVec<[Value; 2]> = old.inst_results(inst).collect();
        let any128 = res.iter().any(|&r| old.value_type(r) == Type::I128) || {
            let mut a = false;
            old.for_each_arg(inst, |v| a |= self.is128(v));
            a
        };
        let calls = matches!(d, InstData::Call { .. } | InstData::CallIndirect { .. });
        let term = d.is_terminator();
        if !any128 && !calls && !term {
            // Plain copy with remapped operands.
            let mut nd = d;
            self.remap_simple(&mut nd)?;
            // Scalar users of legalized i128 expressions may now have two
            // constant halves as operands (e.g. the XOR of a constant
            // widening product's low and high words). Previously the copy
            // path emitted their arithmetic even when every input was known.
            if let [r] = res.as_slice() {
                let ty = old.value_type(*r);
                let folded = match nd {
                    InstData::Binary { op, args: [x, y] } => self.new.iconst_value(x)
                        .zip(self.new.iconst_value(y))
                        .and_then(|(a, b)| scalar_const_bin(op, ty, a, b)),
                    InstData::Unary { op, arg, .. } => self.new.iconst_value(arg)
                        .and_then(|x| scalar_const_un(op, self.new.value_type(arg), ty, x)),
                    _ => None,
                };
                if let Some(imm) = folded {
                    let v = self.iconst(b, ty, imm);
                    self.set(*r, v);
                    return Ok(());
                }
            }
            let tys: SmallVec<[Type; 2]> = res.iter().map(|&r| old.value_type(r)).collect();
            let i = self.add(b, nd, &tys);
            for (k, &r) in res.iter().enumerate() {
                let nv = self.new.result(i, k);
                self.set(r, nv);
            }
            return Ok(());
        }
        match d {
            InstData::Iconst { imm, .. } => {
                let lo = self.iconst(b, Type::I64, imm);
                let hi = self.iconst(b, Type::I64, imm >> 63);
                self.set2(res[0], lo, hi);
            }
            InstData::Unary { op, ty, arg } => self.unary(b, op, ty, arg, res[0])?,
            InstData::Binary { op, args } => self.binary(b, op, args, res[0])?,
            InstData::Overflow { op, args } => {
                let ((alo, ahi), (blo, bhi)) = (self.pair(args[0]), self.pair(args[1]));
                let (lo, hi, flag) = match op {
                    OverflowOp::Uadd => {
                        let (lo, c1) = self.ovf(b, OverflowOp::Uadd, alo, blo);
                        let (t, c2) = self.ovf(b, OverflowOp::Uadd, ahi, bhi);
                        let c1x = self.un(b, UnaryOp::Uext, Type::I64, c1);
                        let (hi, c3) = self.ovf(b, OverflowOp::Uadd, t, c1x);
                        let f = self.bin(b, BinaryOp::Bor, c2, c3);
                        (lo, hi, f)
                    }
                    OverflowOp::Usub => {
                        let (lo, c1) = self.ovf(b, OverflowOp::Usub, alo, blo);
                        let (t, c2) = self.ovf(b, OverflowOp::Usub, ahi, bhi);
                        let c1x = self.un(b, UnaryOp::Uext, Type::I64, c1);
                        let (hi, c3) = self.ovf(b, OverflowOp::Usub, t, c1x);
                        let f = self.bin(b, BinaryOp::Bor, c2, c3);
                        (lo, hi, f)
                    }
                    OverflowOp::Sadd | OverflowOp::Ssub => {
                        let add = op == OverflowOp::Sadd;
                        let (lo, c1) = self.ovf(b, if add { OverflowOp::Uadd } else { OverflowOp::Usub }, alo, blo);
                        let c1x = self.un(b, UnaryOp::Uext, Type::I64, c1);
                        let hop = if add { BinaryOp::Iadd } else { BinaryOp::Isub };
                        let t = self.bin(b, hop, ahi, bhi);
                        let hi = self.bin(b, hop, t, c1x);
                        // add: overflow iff sign(a)==sign(b) && sign(r)!=sign(a)
                        // sub: overflow iff sign(a)!=sign(b) && sign(r)!=sign(a)
                        let x1 = self.bin(b, BinaryOp::Bxor, ahi, hi);
                        let x2 = if add { self.bin(b, BinaryOp::Bxor, bhi, hi) } else { self.bin(b, BinaryOp::Bxor, ahi, bhi) };
                        let a = self.bin(b, BinaryOp::Band, x1, x2);
                        let z = self.iconst(b, Type::I64, 0);
                        let f = self.icmp(b, IntCC::Slt, a, z);
                        (lo, hi, f)
                    }
                    OverflowOp::Umul | OverflowOp::Smul => {
                        // low 128 bits of the product
                        let lo = self.bin(b, BinaryOp::Imul, alo, blo);
                        let (hi, plo, phi) = self.wide_product(b, (alo, ahi), (blo, bhi), op == OverflowOp::Smul);
                        // overflow iff the high half is not the extension of the low half
                        let ext = if op == OverflowOp::Umul {
                            self.iconst(b, Type::I64, 0)
                        } else {
                            let c63 = self.iconst(b, Type::I64, 63);
                            self.bin(b, BinaryOp::Sshr, hi, c63)
                        };
                        let x0 = self.bin(b, BinaryOp::Bxor, plo, ext);
                        let x1 = self.bin(b, BinaryOp::Bxor, phi, ext);
                        let o = self.bin(b, BinaryOp::Bor, x0, x1);
                        let z = self.iconst(b, Type::I64, 0);
                        let f = self.icmp(b, IntCC::Ne, o, z);
                        (lo, hi, f)
                    }
                };
                self.set2(res[0], lo, hi);
                self.set(res[1], flag);
            }
            InstData::Icmp { cc, args } => {
                let (a, c) = (self.pair(args[0]), self.pair(args[1]));
                let r = self.cmp128(b, cc, a, c);
                self.set(res[0], r);
            }
            InstData::Select { cond, args } => {
                let c = if self.is128(cond) {
                    let (lo, hi) = self.pair(cond);
                    let o = self.bin(b, BinaryOp::Bor, lo, hi);
                    let z = self.iconst(b, Type::I64, 0);
                    self.icmp(b, IntCC::Ne, o, z)
                } else {
                    self.v(cond)
                };
                if self.is128(args[0]) {
                    let ((alo, ahi), (blo, bhi)) = (self.pair(args[0]), self.pair(args[1]));
                    let lo = self.select(b, c, alo, blo);
                    let hi = self.select(b, c, ahi, bhi);
                    self.set2(res[0], lo, hi);
                } else {
                    let (x, y) = (self.v(args[0]), self.v(args[1]));
                    let r = self.select(b, c, x, y);
                    self.set(res[0], r);
                }
            }
            InstData::Load { ty: Type::I128, flags, addr, offset } => {
                let a = self.v(addr);
                let lo = self.add1(b, InstData::Load { ty: Type::I64, flags, addr: a, offset }, Type::I64);
                let hi = self.add1(b, InstData::Load { ty: Type::I64, flags, addr: a, offset: offset + 8 }, Type::I64);
                self.set2(res[0], lo, hi);
            }
            InstData::Store { flags, value, addr, offset } if self.is128(value) => {
                let a = self.v(addr);
                let (lo, hi) = self.pair(value);
                self.add(b, InstData::Store { flags, value: lo, addr: a, offset }, &[]);
                self.add(b, InstData::Store { flags, value: hi, addr: a, offset: offset + 8 }, &[]);
            }
            InstData::Call { callee, args } => {
                let sig = &self.decls.func(callee).sig;
                // An anonymous variadic i128 has no ABI location once it is
                // flattened into two i64 values: AAPCS64 starts the pair at
                // an even register and aligns it to 16 bytes on the stack,
                // Darwin aligns the stack slot to 16 bytes. A fixed (or
                // declared) parameter keeps its i128 type in the signature
                // and is classified normally.
                if sig.variadic_from.is_some()
                    && old.list(args).iter().skip(sig.params.len()).any(|&a| self.is128(a))
                {
                    return Err("variadic i128 arguments are not supported".into());
                }
                let mut fa: SmallVec<[Value; 8]> = SmallVec::new();
                for &a in old.list(args) {
                    self.flat(a, &mut fa);
                }
                let list = self.new.make_list(&fa);
                let rtys = self.flat_tys(&res);
                let i = self.add(b, InstData::Call { callee, args: list }, &rtys);
                self.map_results(i, &res);
            }
            InstData::CallIndirect { sig, callee, args } => {
                // Same as `Call`: through a function pointer the extra
                // arguments are only known by their flattened types.
                if self.new.sigs[sig.index()].variadic_from.is_some()
                    && old.list(args).iter().skip(self.new.sigs[sig.index()].params.len()).any(|&a| self.is128(a))
                {
                    return Err("variadic i128 arguments are not supported".into());
                }
                let mut fa: SmallVec<[Value; 8]> = SmallVec::new();
                for &a in old.list(args) {
                    self.flat(a, &mut fa);
                }
                let list = self.new.make_list(&fa);
                let c = self.v(callee);
                let rtys = self.flat_tys(&res);
                let i = self.add(b, InstData::CallIndirect { sig, callee: c, args: list }, &rtys);
                self.map_results(i, &res);
            }
            InstData::Jump { dest } => {
                let dest = self.block_call(&dest);
                self.add(b, InstData::Jump { dest }, &[]);
            }
            InstData::Brif { cond, then_dest, else_dest } => {
                let c = if self.is128(cond) {
                    let (lo, hi) = self.pair(cond);
                    self.bin(b, BinaryOp::Bor, lo, hi)
                } else {
                    self.v(cond)
                };
                let t = self.block_call(&then_dest);
                let e = self.block_call(&else_dest);
                self.add(b, InstData::Brif { cond: c, then_dest: t, else_dest: e }, &[]);
            }
            InstData::Switch { arg, table } => {
                let data = &old.switches[table.index()];
                let mut cases = Vec::with_capacity(data.cases.len());
                for (v, bc) in &data.cases {
                    cases.push((*v, self.block_call(bc)));
                }
                let default = self.block_call(&data.default);
                if self.is128(arg) {
                    // hi != 0 -> default; else switch on lo.
                    let (lo, hi) = self.pair(arg);
                    if let Some(k) = self.k(hi) {
                        if k == 0 {
                            let table = self.new.create_switch(SwitchData { cases, default });
                            self.add(b, InstData::Switch { arg: lo, table }, &[]);
                        } else {
                            self.add(b, InstData::Jump { dest: default }, &[]);
                        }
                        return Ok(());
                    }
                    let sw = self.new.create_block();
                    self.new.layout.push(sw);
                    let def2 = default;
                    let tbl = self.new.create_switch(SwitchData { cases, default: def2 });
                    let i = self.new.make_inst(InstData::Switch { arg: lo, table: tbl }, &[]);
                    self.new.append_inst(sw, i);
                    let z = self.iconst(b, Type::I64, 0);
                    let c = self.icmp(b, IntCC::Ne, hi, z);
                    let to_sw = self.new.block_call(sw, &[]);
                    let d2 = self.block_call(&data.default);
                    self.add(b, InstData::Brif { cond: c, then_dest: d2, else_dest: to_sw }, &[]);
                } else {
                    let a = self.v(arg);
                    let tbl = self.new.create_switch(SwitchData { cases, default });
                    self.add(b, InstData::Switch { arg: a, table: tbl }, &[]);
                }
            }
            InstData::Return { args } => {
                let mut fa: SmallVec<[Value; 8]> = SmallVec::new();
                for &a in old.list(args) {
                    self.flat(a, &mut fa);
                }
                let list = self.new.make_list(&fa);
                self.add(b, InstData::Return { args: list }, &[]);
            }
            InstData::Trap { code } => {
                self.add(b, InstData::Trap { code }, &[]);
            }
            InstData::Invoke { normal, unwind, catch } => {
                let normal = self.block_call(&normal);
                let unwind = self.block_call(&unwind);
                self.add(b, InstData::Invoke { normal, unwind, catch }, &[]);
            }
            _ => return Err(format!("i128 operand of `{}` is not supported", d.opcode_name())),
        }
        Ok(())
    }

    fn flat_tys(&self, res: &[Value]) -> SmallVec<[Type; 4]> {
        let mut t = SmallVec::new();
        for &r in res {
            let ty = self.old.value_type(r);
            if ty == Type::I128 {
                t.push(Type::I64);
                t.push(Type::I64);
            } else {
                t.push(ty);
            }
        }
        t
    }

    fn map_results(&mut self, i: Inst, res: &[Value]) {
        let mut k = 0;
        for &r in res {
            if self.old.value_type(r) == Type::I128 {
                let (lo, hi) = (self.new.result(i, k), self.new.result(i, k + 1));
                self.set2(r, lo, hi);
                k += 2;
            } else {
                let v = self.new.result(i, k);
                self.set(r, v);
                k += 1;
            }
        }
    }

    /// Remaps the operands of a non-i128, non-list instruction.
    fn remap_simple(&self, d: &mut InstData) -> R<()> {
        let m = |v: &mut Value| *v = self.v(*v);
        match d {
            InstData::Iconst { .. }
            | InstData::Fconst { .. }
            | InstData::VariadicStart
            | InstData::StackAddr { .. }
            | InstData::SymbolAddr { .. }
            | InstData::TlsAddr { .. }
            | InstData::Fence { .. }
            | InstData::Lifetime { .. } => {}
            InstData::Unary { arg, .. } => m(arg),
            InstData::Binary { args, .. }
            | InstData::Overflow { args, .. }
            | InstData::Icmp { args, .. }
            | InstData::Fcmp { args, .. } => {
                m(&mut args[0]);
                m(&mut args[1])
            }
            InstData::Select { cond, args } => {
                m(cond);
                m(&mut args[0]);
                m(&mut args[1])
            }
            InstData::Load { addr, .. } | InstData::AtomicLoad { addr, .. } => m(addr),
            InstData::Store { value, addr, .. } | InstData::AtomicStore { value, addr, .. } => {
                m(value);
                m(addr)
            }
            InstData::AtomicRmw { addr, value, .. } => {
                m(addr);
                m(value)
            }
            InstData::AtomicCas { addr, expected, replacement, .. } => {
                m(addr);
                m(expected);
                m(replacement)
            }
            InstData::MemOp { args, .. } => args.iter_mut().for_each(m),
            // Vector instructions never take i128 operands (`bitcast`
            // v128 <-> i128 is a `Unary` handled above).
            InstData::Vconst { .. } | InstData::LandingPad => {}
            InstData::Splat { arg, .. }
            | InstData::ExtractLane { arg, .. }
            | InstData::VUnary { arg, .. }
            | InstData::VReduce { arg, .. }
            | InstData::VBitmask { arg, .. }
            | InstData::VHalf { arg, .. } => m(arg),
            InstData::InsertLane { args, .. }
            | InstData::VBinary { args, .. }
            | InstData::VIcmp { args, .. }
            | InstData::VFcmp { args, .. }
            | InstData::Shuffle { args, .. }
            | InstData::VConcat { args } => args.iter_mut().for_each(m),
            InstData::VSelect { args } => args.iter_mut().for_each(m),
            _ => return Err(format!("internal: unexpected {}", d.opcode_name())),
        }
        Ok(())
    }

    fn unary(&mut self, b: Block, op: UnaryOp, ty: Type, arg: Value, res: Value) -> R<()> {
        let aty = self.old.value_type(self.old.resolve(arg));
        use UnaryOp::*;
        if aty != Type::I128 {
            // Result is i128.
            match op {
                Sext | Uext => {
                    let a = self.v(arg);
                    let lo = if aty == Type::I64 { a } else { self.un(b, op, Type::I64, a) };
                    let hi = if op == Sext {
                        let c = self.iconst(b, Type::I64, 63);
                        self.bin(b, BinaryOp::Sshr, lo, c)
                    } else {
                        self.iconst(b, Type::I64, 0)
                    };
                    self.set2(res, lo, hi);
                }
                FToSSat | FToUSat if aty == Type::F16 => {
                    // Every finite half fits in i64. Only the infinities
                    // need different saturation endpoints at 128 bits.
                    let a = self.v(arg);
                    let word = self.un(b, op, Type::I64, a);
                    let bits = self.un(b, Bitcast, Type::I16, a);
                    let inf = self.iconst(b, Type::I16, 0x7c00);
                    let pos_inf = self.icmp(b, IntCC::Eq, bits, inf);
                    let z = self.iconst(b, Type::I64, 0);
                    let ones = self.iconst(b, Type::I64, -1);
                    let (lo, hi) = if op == FToUSat {
                        (word, self.select(b, pos_inf, ones, z))
                    } else {
                        let ninf = self.iconst(b, Type::I16, 0xfc00);
                        let neg_inf = self.icmp(b, IntCC::Eq, bits, ninf);
                        let c63 = self.iconst(b, Type::I64, 63);
                        let sign = self.bin(b, BinaryOp::Sshr, word, c63);
                        let hi_max = self.iconst(b, Type::I64, i64::MAX);
                        let hi_min = self.iconst(b, Type::I64, i64::MIN);
                        let lo = self.select(b, pos_inf, ones, word);
                        let hi = self.select(b, pos_inf, hi_max, sign);
                        (self.select(b, neg_inf, z, lo), self.select(b, neg_inf, hi_min, hi))
                    };
                    self.set2(res, lo, hi);
                }
                FToSSat | FToUSat => {
                    let a = self.v(arg);
                    let lc = match (op, aty) {
                        (FToSSat, Type::F64) => LibCall::FixDfTi,
                        (FToUSat, Type::F64) => LibCall::FixUnsDfTi,
                        (FToSSat, _) => LibCall::FixSfTi,
                        _ => LibCall::FixUnsSfTi,
                    };
                    let r = self.libcall(b, lc, &[a]);
                    // The C runtime's conversions are not saturating (NaN,
                    // out of range): clamp explicitly (Rust `as`).
                    let fc = |me: &mut Self, f64bits: u64, f32bits: u32| {
                        let bits = if aty == Type::F64 { f64bits } else { f32bits as u64 };
                        me.add1(b, InstData::Fconst { ty: aty, bits }, aty)
                    };
                    let fcmp = |me: &mut Self, cc: FloatCC, x: Value, y: Value| {
                        me.add1(b, InstData::Fcmp { cc, args: [x, y] }, Type::I8)
                    };
                    let z = self.iconst(b, Type::I64, 0);
                    let ones = self.iconst(b, Type::I64, -1);
                    let (lo, hi) = if op == FToSSat {
                        let hi_lim = fc(self, 0x47E0_0000_0000_0000, 0x7F00_0000);
                        let lo_lim = fc(self, 0xC7E0_0000_0000_0000, 0xFF00_0000);
                        let big = fcmp(self, FloatCC::Ge, a, hi_lim);
                        let small = fcmp(self, FloatCC::Lt, a, lo_lim);
                        let nan = fcmp(self, FloatCC::Uno, a, a);
                        let imax = self.iconst(b, Type::I64, i64::MAX);
                        let imin = self.iconst(b, Type::I64, i64::MIN);
                        let lo1 = self.select(b, big, ones, r[0]);
                        let hi1 = self.select(b, big, imax, r[1]);
                        let lo2 = self.select(b, small, z, lo1);
                        let hi2 = self.select(b, small, imin, hi1);
                        (self.select(b, nan, z, lo2), self.select(b, nan, z, hi2))
                    } else {
                        let zero_f = fc(self, 0, 0);
                        let lim = fc(self, 0x47F0_0000_0000_0000, 0x7F80_0000);
                        let pos = fcmp(self, FloatCC::Gt, a, zero_f);
                        let big = fcmp(self, FloatCC::Ge, a, lim);
                        let lo1 = self.select(b, pos, r[0], z);
                        let hi1 = self.select(b, pos, r[1], z);
                        (self.select(b, big, ones, lo1), self.select(b, big, ones, hi1))
                    };
                    self.set2(res, lo, hi);
                }
                Bitcast if aty == Type::V128 => {
                    let a = self.v(arg);
                    if let Some(&InstData::Vconst { bits: [lo, hi] }) = self.new.value_inst_data(a) {
                        let lo = self.iconst(b, Type::I64, lo as i64);
                        let hi = self.iconst(b, Type::I64, hi as i64);
                        self.set2(res, lo, hi);
                        return Ok(());
                    }
                    if let Some(i) = self.new.value_inst(a) && is_v128_concat(&self.new, i)
                        && let InstData::Binary { args: [lo, hi], .. } = *self.new.inst(i)
                    {
                        self.set2(res, lo, hi);
                        return Ok(());
                    }
                    let i = self.add(b, InstData::Unary { op: Bitcast, ty: Type::I64, arg: a }, &[Type::I64, Type::I64]);
                    let (lo, hi) = (self.new.result(i, 0), self.new.result(i, 1));
                    self.set2(res, lo, hi);
                }
                _ => return Err(format!("{} to i128", op.name())),
            }
            return Ok(());
        }
        let (lo, hi) = self.pair(arg);
        match op {
            Bitcast if ty == Type::V128 => {
                let v = if let (Some(l), Some(h)) = (self.k(lo), self.k(hi)) {
                    self.add1(b, InstData::Vconst { bits: [l as u64, h as u64] }, ty)
                } else if let ValueDef::Result(i, 0) = self.new.value_def(lo)
                    && self.new.value_def(hi) == ValueDef::Result(i, 1)
                    && is_v128_split(&self.new, i)
                    && let InstData::Unary { arg, .. } = *self.new.inst(i)
                {
                    arg
                } else {
                    self.add1(b, InstData::Binary { op: BinaryOp::Bor, args: [lo, hi] }, ty)
                };
                self.set(res, v);
            }
            Trunc => {
                let v = if ty == Type::I64 { lo } else { self.un(b, Trunc, ty, lo) };
                self.set(res, v);
            }
            Bnot => {
                let l = self.un(b, Bnot, Type::I64, lo);
                let h = self.un(b, Bnot, Type::I64, hi);
                self.set2(res, l, h);
            }
            Ineg => {
                let z = self.iconst(b, Type::I64, 0);
                let (l, h) = self.sub128(b, z, z, lo, hi);
                self.set2(res, l, h);
            }
            Clz | Ctz => {
                let z = self.iconst(b, Type::I64, 0);
                let c64 = self.iconst(b, Type::I64, 64);
                let (first, second) = if op == Clz { (hi, lo) } else { (lo, hi) };
                let nz = self.icmp(b, IntCC::Ne, first, z);
                let a = self.un(b, op, Type::I64, first);
                let s = self.un(b, op, Type::I64, second);
                let s64 = self.bin(b, BinaryOp::Iadd, s, c64);
                let r = self.select(b, nz, a, s64);
                self.set2(res, r, z);
            }
            Popcnt => {
                let a = self.un(b, Popcnt, Type::I64, lo);
                let c = self.un(b, Popcnt, Type::I64, hi);
                let r = self.bin(b, BinaryOp::Iadd, a, c);
                let z = self.iconst(b, Type::I64, 0);
                self.set2(res, r, z);
            }
            Bswap | Bitrev => {
                let l = self.un(b, op, Type::I64, hi);
                let h = self.un(b, op, Type::I64, lo);
                self.set2(res, l, h);
            }
            SToF | UToF => {
                let lc = match (op, ty) {
                    (SToF, Type::F64) => LibCall::FloatTiDf,
                    (UToF, Type::F64) => LibCall::FloatUnTiDf,
                    (SToF, _) => LibCall::FloatTiSf,
                    _ => LibCall::FloatUnTiSf,
                };
                let r = self.libcall(b, lc, &[lo, hi]);
                // All integers in the finite binary16 range are exact in f32.
                let v = if ty == Type::F16 { self.un(b, FDemote, ty, r[0]) } else { r[0] };
                self.set(res, v);
            }
            _ => return Err(format!("{} on i128", op.name())),
        }
        Ok(())
    }

    fn binary(&mut self, b: Block, op: BinaryOp, args: [Value; 2], res: Value) -> R<()> {
        let ((alo, ahi), (blo, bhi)) = (self.pair(args[0]), self.pair(args[1]));
        use BinaryOp::*;
        let (lo, hi) = match op {
            Iadd => {
                let (lo, c) = self.ovf(b, OverflowOp::Uadd, alo, blo);
                let cx = self.un(b, UnaryOp::Uext, Type::I64, c);
                let t = self.bin(b, Iadd, ahi, bhi);
                let hi = self.bin(b, Iadd, t, cx);
                (lo, hi)
            }
            Isub => self.sub128(b, alo, ahi, blo, bhi),
            Imul => {
                for (x, y, low, high) in [(alo, ahi, blo, bhi), (blo, bhi, alo, ahi)] {
                    if let (Some(l), Some(h)) = (self.k(low), self.k(high)) {
                        let factor = (u128::from(h as u64) << 64) | u128::from(l as u64);
                        if factor.is_power_of_two() {
                            let n = self.iconst(b, Type::I64, i64::from(factor.trailing_zeros()));
                            let (lo, hi) = self.shift128(b, Ishl, x, y, n);
                            self.set2(res, lo, hi);
                            return Ok(());
                        }
                    }
                }
                let lo = self.bin(b, Imul, alo, blo);
                if self.is_sign_of(ahi, alo) && self.is_sign_of(bhi, blo) && (self.k(alo).is_none() || self.k(blo).is_none()) {
                    // Both factors are sign-extended words: the product is
                    // the signed widening one, whose high word is one
                    // `smulhi` and needs no cross terms.
                    let hi = self.add1(b, InstData::Binary { op: Smulhi, args: [alo, blo] }, Type::I64);
                    self.set2(res, lo, hi);
                    return Ok(());
                }
                let h0 = self.bin(b, Umulhi, alo, blo);
                let h1 = self.bin(b, Imul, alo, bhi);
                let h2 = self.bin(b, Imul, ahi, blo);
                let t = self.bin(b, Iadd, h0, h1);
                let hi = self.bin(b, Iadd, t, h2);
                (lo, hi)
            }
            Band | Bor | Bxor => (self.bin(b, op, alo, blo), self.bin(b, op, ahi, bhi)),
            Ishl | Ushr | Sshr | Rotl | Rotr => self.shift128(b, op, alo, ahi, blo),
            Smin | Smax | Umin | Umax => {
                let cc = match op {
                    Smin => IntCC::Slt,
                    Smax => IntCC::Sgt,
                    Umin => IntCC::Ult,
                    _ => IntCC::Ugt,
                };
                let c = self.cmp128(b, cc, (alo, ahi), (blo, bhi));
                (self.select(b, c, alo, blo), self.select(b, c, ahi, bhi))
            }
            Umulhi | Smulhi => {
                let (_, l, h) = self.wide_product(b, (alo, ahi), (blo, bhi), op == Smulhi);
                (l, h)
            }
            Udiv | Sdiv | Urem | Srem => {
                let lc = match op {
                    Udiv => LibCall::Udivti3,
                    Sdiv => LibCall::Divti3,
                    Urem => LibCall::Umodti3,
                    _ => LibCall::Modti3,
                };
                let r = self.libcall(b, lc, &[alo, ahi, blo, bhi]);
                (r[0], r[1])
            }
            _ => return Err(format!("{} on i128", op.name())),
        };
        self.set2(res, lo, hi);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn leg(sig: &str, body: &str) -> Function {
        let ir = format!("func @f{sig} export {{\n{}\n}}", body.replace(" | ", "\n").replace(';', "\n  "));
        let m = forge_ir::parse::parse_module(&ir).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        legalize_i128(f, &m.decls, &mut LegalizeScratch::default()).unwrap().unwrap()
    }

    fn returned(f: &Function) -> &[Value] {
        let InstData::Return { args } = *f.inst(f.terminator(f.layout[0]).unwrap()) else { panic!() };
        f.list(args)
    }

    fn count_if(f: &Function, p: impl Fn(&InstData) -> bool) -> usize { f.insts.iter().filter(|i| p(i)).count() }

    fn with_legalizer(run: impl FnOnce(&mut Legalizer, Block)) {
        let (old, decls) = (Function::default(), ModuleDecls::default());
        let mut l = Legalizer { old: &old, new: Function::default(), decls: &decls, map: Vec::new() };
        let b = l.new.append_block();
        run(&mut l, b);
    }

    #[test]
    fn lifetime_markers_stay_with_their_slot() {
        let f = leg("(i128) -> i128", "  ss0 = slot 16 align 16 | block0(x: i128):; lifetime_start ss0; a = stack_addr ss0; store x, a; y = load.i128 a; lifetime_end ss0; return y");
        let marks: Vec<_> = f.layout_insts().filter_map(|(_, i)| f.inst(i).lifetime_slot()).collect();
        assert_eq!(marks, [StackSlot::new(0); 2]);
    }

    #[test]
    fn shift_and_rotate_constants_match_wrapping_i128() {
        with_legalizer(|l, b| {
            for x in [0, 1, u128::MAX, 0xdeadbeef_01234567_fedcba98_76543210, 1 << 127] {
                let (lo, hi) = (l.iconst(b, Type::I64, x as i64), l.iconst(b, Type::I64, (x >> 64) as i64));
                for n in (-1..=128).chain([255, 256, i64::MIN]) {
                    let count = l.iconst(b, Type::I64, n);
                    for (op, want) in [
                        (BinaryOp::Ishl, x.wrapping_shl(n as u32)),
                        (BinaryOp::Ushr, x.wrapping_shr(n as u32)),
                        (BinaryOp::Sshr, (x as i128).wrapping_shr(n as u32) as u128),
                        (BinaryOp::Rotl, x.rotate_left(n as u32)),
                        (BinaryOp::Rotr, x.rotate_right(n as u32)),
                    ] {
                        let (a, c) = l.shift128(b, op, lo, hi, count);
                        assert_eq!(u128::from(l.k(a).unwrap() as u64) | (u128::from(l.k(c).unwrap() as u64) << 64), want, "{op:?}({x:x}, {n})");
                    }
                }
            }
        });
    }

    #[test]
    fn shift_by_a_word_reuses_halves_and_variable_rotate_swaps_once() {
        let body = |c: &str| leg("(i128, i128) -> i128", &format!("block0(a: i128, b: i128):; k = iconst.i128 64; r = rotl a, {c}; return r"));
        let (f, g) = (body("k"), body("b"));
        let p = f.block_params(f.layout[0]);
        assert_eq!(returned(&f), [p[1], p[0]]);
        assert_eq!(count_if(&f, |i| matches!(i, InstData::Binary { .. } | InstData::Select { .. } | InstData::Icmp { .. })), 0);
        assert_eq!((count_if(&g, |i| matches!(i, InstData::Select { .. })), count_if(&g, |i| matches!(i, InstData::Binary { op: BinaryOp::Band, .. }))), (2, 1));
    }

    #[test]
    fn compares_at_word_boundaries_use_only_the_high_word() {
        for (c, cc) in [(0, IntCC::Slt), (0, IntCC::Sge), (-1, IntCC::Sgt), (-1, IntCC::Sle)] {
            for swap in [false, true] {
                let pred = if swap { cc.swap() } else { cc };
                let f = leg("(i128) -> i8", &format!("block0(a: i128):; k = iconst.i128 {c}; r = icmp {} {}; return r", pred.name(), if swap { "k, a" } else { "a, k" }));
                let Some(&InstData::Icmp { cc: got, args }) = f.value_inst_data(returned(&f)[0]) else { panic!() };
                assert_eq!((args[usize::from(swap)], got, count_if(&f, |i| matches!(i, InstData::Icmp { .. }))), (f.block_params(f.layout[0])[1], pred, 1));
            }
        }
        assert_eq!(leg("(i128) -> i8", "block0(a: i128):; z = iconst.i128 0; r = icmp ult a, z; return r").iconst_value(returned(&leg("(i128) -> i8", "block0(a: i128):; z = iconst.i128 0; r = icmp ult a, z; return r"))[0]), Some(0));
    }

    #[test]
    fn checked_multiplication_reuses_the_middle_column() {
        for op in ["umul_overflow", "smul_overflow"] {
            let f = leg("(i128, i128) -> i128, i8", &format!("block0(a: i128, b: i128):; p, o = {op} a, b; return p, o"));
            assert_eq!(count_if(&f, |i| matches!(i, InstData::Binary { op: BinaryOp::Imul | BinaryOp::Umulhi, .. })), 8);
        }
        with_legalizer(|l, b| {
            let vals = [0, 1, 3, u64::MAX.into(), 1 << 64, (1 << 127) - 1, 1 << 127, u128::MAX - 2, u128::MAX];
            let pair = |l: &mut Legalizer, x: u128| (l.iconst(b, Type::I64, x as i64), l.iconst(b, Type::I64, (x >> 64) as i64));
            for x in vals {
                for y in vals {
                    let (a, c) = (pair(l, x), pair(l, y));
                    for signed in [false, true] {
                        let (mid, hi0, hi1) = l.wide_product(b, a, c, signed);
                        let prod = x.wrapping_mul(y);
                        let ext = if signed && (prod as i128) < 0 { -1 } else { 0 };
                        let want = if signed { (x as i128).overflowing_mul(y as i128).1 } else { x.overflowing_mul(y).1 };
                        assert_eq!((l.k(mid), l.k(hi0).unwrap() != ext || l.k(hi1).unwrap() != ext), (Some((prod >> 64) as i64), want));
                    }
                }
            }
        });
    }

    #[test]
    fn multiplication_by_a_power_of_two_reuses_the_shift_expansion() {
        for n in [0, 1, 31, 63, 64, 65, 127] {
            for ops in ["a, factor", "factor, a"] {
                let f = leg("(i128) -> i128", &format!("block0(a: i128):; one = iconst.i128 1; n = iconst.i128 {n}; factor = ishl one, n; r = imul {ops}; return r"));
                assert_eq!(count_if(&f, |i| matches!(i, InstData::Binary { op: BinaryOp::Imul | BinaryOp::Umulhi, .. })), 0);
                let p = f.block_params(f.layout[0]);
                if n == 0 { assert_eq!(returned(&f), p); }
                else if n >= 64 {
                    assert_eq!(f.iconst_value(returned(&f)[0]), Some(0));
                    if n == 64 { assert_eq!(returned(&f)[1], p[0]); }
                }
            }
        }
    }

    #[test]
    fn unsigned_power_of_two_bounds_test_the_discarded_bits() {
        for (pred, limit, expected) in [(IntCC::Ult, 256, IntCC::Eq), (IntCC::Uge, 256, IntCC::Ne),
            (IntCC::Ule, 255, IntCC::Eq), (IntCC::Ugt, 255, IntCC::Ne), (IntCC::Ugt, 0, IntCC::Ne)] {
            for swap in [false, true] {
                let pred = if swap { pred.swap() } else { pred };
                let f = leg("(i128) -> i8", &format!("block0(a: i128):; k = iconst.i128 {limit}; r = icmp {} {}; return r", pred.name(), if swap { "k, a" } else { "a, k" }));
                let Some(&InstData::Icmp { cc, args: [bits, z] }) = f.value_inst_data(returned(&f)[0]) else { panic!() };
                let Some(&InstData::Binary { op: BinaryOp::Bor, args: [hi, low_bits] }) = f.value_inst_data(bits) else { panic!() };
                let p = f.block_params(f.layout[0]);
                assert_eq!((cc, f.iconst_value(z), hi), (expected, Some(0), p[1]));
                if limit == 0 { assert_eq!(low_bits, p[0]); }
                else { assert!(matches!(f.value_inst_data(low_bits), Some(&InstData::Binary { op: BinaryOp::Ushr, args: [lo, n] }) if lo == p[0] && f.iconst_value(n) == Some(8))); }
            }
        }
    }

    #[test]
    fn switch_on_a_known_high_half_needs_no_dispatch_block() {
        for (wide, is_sw) in [("k = uext.i128 n", true), ("k = iconst.i128 -1", false)] {
            let f = leg("(i64) -> i64", &format!("block0(n: i64):; {wide}; switch k, block1 [3: block2] | block1:; return n | block2:; three = iconst.i64 3; return three"));
            let term = *f.inst(f.terminator(f.layout[0]).unwrap());
            assert_eq!(f.layout.len(), 3);
            assert!(if is_sw { matches!(term, InstData::Switch { arg, .. } if arg == f.block_params(f.layout[0])[0]) }
                else { matches!(term, InstData::Jump { dest } if dest.block == f.layout[1]) });
        }
    }

    #[test]
    fn vector_and_narrow_integer_round_trips_keep_the_input() {
        for (ty, w, n) in [("v128", "bitcast", "bitcast"), ("i16", "sext", "trunc"), ("i8", "uext", "trunc")] {
            let f = leg(&format!("({ty}) -> {ty}"), &format!("block0(a: {ty}):; w = {w}.i128 a; r = {n}.{ty} w; return r"));
            assert_eq!(returned(&f), f.block_params(f.layout[0]));
        }
    }

    #[test]
    fn half_conversions_use_the_declared_result_type() {
        for op in ["ftos_sat", "ftou_sat"] {
            let f = leg("(f16) -> i128", &format!("block0(a: f16):; r = {op}.i128 a; return r"));
            assert!(count_if(&f, |i| matches!(i, InstData::Call { .. })) == 0 && returned(&f).iter().all(|&v| f.value_type(v) == Type::I64));
        }
        for op in ["stof", "utof"] {
            let f = leg("(i128) -> f16", &format!("block0(a: i128):; r = {op}.f16 a; return r"));
            assert!(matches!(f.value_inst_data(returned(&f)[0]), Some(&InstData::Unary { op: UnaryOp::FDemote, arg, .. }) if f.value_type(arg) == Type::F32));
        }
        assert_eq!(leg("(i128) -> i128", "  aarch64_fp16 0 | block0(v0: i128):; return v0").aarch64_fp16, Some(false));
    }

    #[test]
    fn legalize_keeps_the_emission_order() {
        let m = forge_ir::parse::parse_module("func @f(i64, i64) -> i64 export {\nblock0(v0: i64, v1: i64):\n v2 = uext.i128 v0\n v3 = uext.i128 v1\n v4 = imul v2, v3\n v5 = trunc.i64 v4\n brif v0, block1, block2\nblock1:\n return v5\nblock2:\n return v1\n}").unwrap();
        let mut f = m.defined_funcs().next().unwrap().1.clone();
        f.emit_order = vec![Block::new(0), Block::new(2), Block::new(1)];
        let g = legalize_i128(&f, &m.decls, &mut LegalizeScratch::default()).unwrap().unwrap();
        assert!(g.values.iter().all(|v| v.ty != Type::I128) && g.layout == f.layout && g.emit_order == f.emit_order);
    }

    #[test]
    fn sign_extended_factors_take_the_high_word_from_one_smulhi() {
        let wide = "h = iconst.i128 3; n = iconst.i128 64; s = ishl h, n; l = iconst.i128 5; y = bor s, l";
        for (ty, x, y, want) in [
            ("i64", "x = sext.i128 a", "y = sext.i128 b", (1, 1, 0)),
            ("i32", "x = sext.i128 a", "y = sext.i128 b", (1, 1, 0)),
            ("i64", "x = sext.i128 a", "y = iconst.i128 -3", (1, 1, 0)),
            ("i64", "x = iconst.i128 12345", "y = sext.i128 b", (1, 1, 0)),
            ("i64", "x = uext.i128 a", "y = uext.i128 b", (1, 0, 1)),
            ("i64", "x = sext.i128 a", "y = uext.i128 b", (2, 0, 1)),
            ("i64", "x = sext.i128 a", wide, (3, 0, 1)),
        ] {
            let f = leg(&format!("({ty}, {ty}) -> i128"), &format!("block0(a: {ty}, b: {ty}):; {x}; {y}; r = imul x, y; return r"));
            let cnt = |op| count_if(&f, |i| matches!(i, InstData::Binary { op: o, .. } if *o == op));
            assert_eq!((cnt(BinaryOp::Imul), cnt(BinaryOp::Smulhi), cnt(BinaryOp::Umulhi)), want);
        }
    }

    #[test]
    fn a_constant_and_its_sign_word_are_recognized() {
        with_legalizer(|l, b| {
            for x in [0i64, 1, -1, 7, -7, i64::MAX, i64::MIN] {
                let (lo, hi, other) = (l.iconst(b, Type::I64, x), l.iconst(b, Type::I64, x >> 63), l.iconst(b, Type::I64, !(x >> 63)));
                assert!(l.is_sign_of(hi, lo) && !l.is_sign_of(other, lo), "{x}");
            }
        });
    }

    #[test]
    fn widened_constant_product_folds_scalar_hash_and_filter_users() {
        let f = leg("() -> i32, i64", "block0:; a = iconst.i64 6148914690680631345; b = iconst.i64 3689348815080343125; ax = uext.i128 a; bx = uext.i128 b; p = imul ax, bx; n64 = iconst.i128 64; hi128 = ushr p, n64; lo = trunc.i64 p; hi = trunc.i64 hi128; mix = bxor lo, hi; n32 = iconst.i64 32; hhi = ushr mix, n32; hh = bxor mix, hhi; hash = trunc.i32 hh; c6 = iconst.i32 6; c63 = iconst.i32 63; hp = ushr hash, c6; b0 = band hash, c63; b1 = band hp, c63; bi0 = uext.i64 b0; bi1 = uext.i64 b1; one = iconst.i64 1; m0 = ishl one, bi0; m1 = ishl one, bi1; mask = bor m0, m1; return hash, mask");
        let p = 6148914690680631345u128 * 3689348815080343125u128;
        let mix = p as u64 ^ (p >> 64) as u64;
        let hash = (mix ^ (mix >> 32)) as u32;
        let mask = (1u64 << (hash & 63)) | (1u64 << ((hash >> 6) & 63));
        assert_eq!((f.iconst_value(returned(&f)[0]), f.iconst_value(returned(&f)[1]), count_if(&f, |i| matches!(i, InstData::Binary { .. } | InstData::Unary { .. }))), (Some(i64::from(hash)), Some(mask as i64), 0));
    }

    #[test]
    fn scalar_const_bits_sign_extension_and_modulo_shifts() {
        use forge_ir::{BinaryOp::*, UnaryOp::*};
        for ty in [Type::I8, Type::I16, Type::I32, Type::I64] {
            let (w, mask, sign) = (ty.bits(), ty.mask(), (1u64 << (ty.bits() - 1)) as i64);
            for n in [0, 1, w - 1, w, w + 1, 2 * w, 255] {
                let k = n % w;
                assert_eq!(scalar_const_bin(Ishl, ty, 1, i64::from(n)), Some((1u64 << k) as i64));
                assert_eq!(scalar_const_bin(Ushr, ty, -1, i64::from(n)), Some((mask >> k) as i64));
                assert_eq!(scalar_const_bin(Sshr, ty, sign, i64::from(n)), Some((((sign << (64 - w)) >> (64 - w) >> k) as u64 & mask) as i64));
            }
            assert_eq!((scalar_const_bin(Iadd, ty, -1, 1), scalar_const_bin(Isub, ty, 0, 1), scalar_const_bin(Imul, ty, -1, -1)), (Some(0), Some(mask as i64), Some(1)));
            assert_eq!((scalar_const_un(Uext, ty, Type::I64, -1), scalar_const_un(Sext, ty, Type::I64, sign), scalar_const_un(Trunc, Type::I64, ty, -1)), (Some(mask as i64), Some((sign << (64 - w)) >> (64 - w)), Some(mask as i64)));
            assert_eq!((scalar_const_bin(Udiv, ty, 1, 0), scalar_const_bin(Sdiv, ty, sign, -1), scalar_const_bin(Urem, ty, 1, 0)), (None, None, None));
        }
        assert_eq!((scalar_const_bin(Fadd, Type::F64, 0, 0), scalar_const_un(Bitcast, Type::I64, Type::F64, 0)), (None, None));
    }

    #[test]
    fn nonconstant_scalar_users_stay_instructions() {
        let f = leg("(i64) -> i32", "block0(arg: i64):; a = uext.i128 arg; k = iconst.i128 5; p = imul a, k; lo = trunc.i64 p; c = iconst.i64 3; h = bxor lo, c; narrow = trunc.i32 h; return narrow");
        assert!(matches!(f.value_inst_data(returned(&f)[0]), Some(InstData::Unary { op: UnaryOp::Trunc, .. })));
        assert!(count_if(&f, |i| matches!(i, InstData::Binary { op: BinaryOp::Bxor, .. })) > 0);
    }
}
