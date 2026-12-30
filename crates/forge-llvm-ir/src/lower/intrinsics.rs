//! Calls to `llvm.*` intrinsics.

use forge_ir::{
    BinaryOp as FBin, FloatCC, InstData, IntCC, MemFlags, MemOpKind, OverflowOp, Symbol, Type as FType, UnaryOp, Value, ValueDef,
};

use super::consts::{self, SV, mask};
use super::error::{LResult, ReasonKind, malformed, unsupported};
use super::func::{Fx, LV, access_flags, is_unreachable, piece_align, piece_ty, pieces};
use super::odd;
use super::target::{Arch, VaListKind};
use super::ty::{Elem, Sc, big_vec, scalar_of};
use crate::ast::{Attr, BinaryOp, CallArg, CastOp, Constant, Inst, Operand, Type};

/// True for a type suffix of an overloaded intrinsic (`i32`, `p0`, `v4f32`).
fn is_type_suffix(s: &str) -> bool {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    if let Some(r) = s.strip_prefix('v') {
        let n = r.bytes().take_while(u8::is_ascii_digit).count();
        return n > 0 && is_type_suffix(&r[n..]) && !r[n..].starts_with('v');
    }
    match s.as_bytes().first() {
        Some(b'i' | b'p' | b'f') => digits(&s[1..]),
        _ => s == "bf16",
    }
}

/// The intrinsic's name without `llvm.` and without its type suffixes.
fn operation(name: &str) -> &str {
    let mut n = name.strip_prefix("llvm.").unwrap_or(name);
    while let Some((head, tail)) = n.rsplit_once('.') {
        if !is_type_suffix(tail) {
            break;
        }
        n = head;
    }
    n
}

/// C library functions for the math intrinsics: `(double, float)` names.
fn math_libcall(op: &str) -> Option<(&'static str, &'static str, usize)> {
    Some(match op {
        "pow" => ("pow", "powf", 2),
        "atan2" => ("atan2", "atan2f", 2),
        "exp" => ("exp", "expf", 1),
        "exp2" => ("exp2", "exp2f", 1),
        "log" => ("log", "logf", 1),
        "log2" => ("log2", "log2f", 1),
        "log10" => ("log10", "log10f", 1),
        "sin" => ("sin", "sinf", 1),
        "cos" => ("cos", "cosf", 1),
        "tan" => ("tan", "tanf", 1),
        "asin" => ("asin", "asinf", 1),
        "acos" => ("acos", "acosf", 1),
        "atan" => ("atan", "atanf", 1),
        "sinh" => ("sinh", "sinhf", 1),
        "cosh" => ("cosh", "coshf", 1),
        "tanh" => ("tanh", "tanhf", 1),
        "fma" => ("fma", "fmaf", 3),
        _ => return None,
    })
}

/// The function of the Objective-C runtime an `llvm.objc.*` intrinsic stands
/// for. LLVM only has them for its own ARC passes, and calls the runtime in the
/// end. (Not here: what tells those passes something, and calls nothing.)
fn objc_runtime(op: &str) -> Option<&'static str> {
    Some(match op {
        "objc.autorelease" => "objc_autorelease",
        "objc.autoreleasePoolPop" => "objc_autoreleasePoolPop",
        "objc.autoreleasePoolPush" => "objc_autoreleasePoolPush",
        "objc.autoreleaseReturnValue" => "objc_autoreleaseReturnValue",
        "objc.claimAutoreleasedReturnValue" => "objc_claimAutoreleasedReturnValue",
        "objc.copyWeak" => "objc_copyWeak",
        "objc.destroyWeak" => "objc_destroyWeak",
        "objc.initWeak" => "objc_initWeak",
        "objc.loadWeak" => "objc_loadWeak",
        "objc.loadWeakRetained" => "objc_loadWeakRetained",
        "objc.moveWeak" => "objc_moveWeak",
        "objc.release" => "objc_release",
        "objc.retain" => "objc_retain",
        "objc.retainAutorelease" => "objc_retainAutorelease",
        "objc.retainAutoreleaseReturnValue" => "objc_retainAutoreleaseReturnValue",
        "objc.retainAutoreleasedReturnValue" => "objc_retainAutoreleasedReturnValue",
        "objc.retainBlock" => "objc_retainBlock",
        "objc.storeStrong" => "objc_storeStrong",
        "objc.storeWeak" => "objc_storeWeak",
        "objc.unsafeClaimAutoreleasedReturnValue" => "objc_unsafeClaimAutoreleasedReturnValue",
        "objc.sync.enter" => "objc_sync_enter",
        "objc.sync.exit" => "objc_sync_exit",
        _ => return None,
    })
}

/// Largest volatile `llvm.mem*` expanded to loads and stores.
const MAX_VOLATILE_BYTES: u128 = 256;

struct Args<'x, 'a>(&'x [CallArg<'a>]);

impl<'a> Fx<'_, '_, 'a> {
    fn arg(&mut self, args: &Args<'_, 'a>, i: usize) -> LResult<Value> {
        match args.0.get(i) {
            Some(a) => self.val(&a.ty, &a.val),
            None => malformed("intrinsic with too few arguments"),
        }
    }

    /// The value of an argument that must be a constant.
    fn const_arg(&mut self, args: &Args<'_, 'a>, i: usize) -> LResult<u128> {
        match args.0.get(i) {
            Some(CallArg { ty, val: Operand::Const(c), .. }) => match consts::fold(&mut self.cx.layouts, ty, c)? {
                SV::Bits(b) => Ok(b),
                _ => malformed("address as an immediate argument"),
            },
            _ => malformed("immediate argument is not a constant"),
        }
    }

    fn arg_sc(&self, args: &Args<'_, 'a>, i: usize) -> LResult<Sc> {
        match args.0.get(i) {
            Some(a) => scalar_of(&a.ty),
            None => malformed("intrinsic with too few arguments"),
        }
    }

    fn mem_intrinsic(&mut self, kind: MemOpKind, args: &Args<'_, 'a>) -> LResult<()> {
        if args.0.len() > 3 && self.const_arg(args, 3)? != 0 {
            return self.volatile_mem(kind, args);
        }
        let Sc::Int(bits) = self.arg_sc(args, 2)? else { return malformed("length of llvm.mem*") };
        // A nonvolatile fill with an undefined byte may leave every byte
        // as it was. Zig uses these to mark uninitialized allocations.
        if kind == MemOpKind::Set && matches!(args.0[1].val, Operand::Const(Constant::Undef)) {
            return Ok(());
        }
        let dst = self.arg(args, 0)?;
        let src = self.arg(args, 1)?;
        let len = self.arg(args, 2)?;
        let len = self.int_resize(len, bits, 64, false);
        self.b.memop(kind, dst, src, len);
        Ok(())
    }

    /// Keep a volatile fill ordered and disjoint, including unaligned slices.
    /// Peel up to 31 bytes on long fills to avoid split cache-line stores.
    fn volatile_vector_fill(&mut self, dst: Value, byte: Value, len: Value) {
        let zero = self.b.iconst(FType::I64, 0);
        let done = self.b.create_block();
        let vectors = self.b.create_block();
        let peel = self.b.create_block();
        let ready = self.b.create_block();
        let bulk = self.b.create_block();
        let tail = self.b.create_block();
        let small = self.b.create_block();
        let tiny = self.b.create_block();
        let tiny_addr = self.b.append_block_param(tiny, FType::I64);
        let tiny_len = self.b.append_block_param(tiny, FType::I64);
        let p = self.b.append_block_param(peel, FType::I64);
        let i = self.b.append_block_param(bulk, FType::I64);
        let mut at = self.b.append_block_param(tail, FType::I64);
        let mut left = self.b.append_block_param(tail, FType::I64);
        let small_addr = self.b.append_block_param(small, FType::I64);
        let small_len = self.b.append_block_param(small, FType::I64);
        let dispatch = self.b.create_block();
        let half = self.b.create_block();
        let half_addr = self.b.append_block_param(half, FType::I64);
        let half_len = self.b.append_block_param(half, FType::I64);
        // Keep sub-vector fills out of the bulk setup and the tests for
        // full vectors. Larger fills can skip both scalar size checks.
        let subvector = self.b.create_block();
        let short = self.b.icmp_imm(IntCC::Ult, len, 32);
        self.b.brif(short, subvector, &[], vectors, &[]);
        self.b.seal_block(subvector);
        self.b.switch_to_block(subvector);
        let few = self.b.icmp_imm(IntCC::Ult, len, 8);
        self.b.brif(few, tiny, &[dst, len], dispatch, &[]);
        self.b.seal_block(dispatch);
        self.b.switch_to_block(dispatch);
        let short = self.b.icmp_imm(IntCC::Ult, len, 16);
        self.b.brif(short, small, &[dst, len], half, &[dst, len]);
        self.b.seal_block(vectors);
        self.b.switch_to_block(vectors);
        let setup = self.b.create_block();
        let short = self.b.icmp_imm(IntCC::Ult, len, 128);
        self.b.brif(short, tail, &[dst, len], setup, &[]);
        self.b.seal_block(setup);
        self.b.switch_to_block(setup);
        let long = self.b.icmp_imm(IntCC::Uge, len, 4096);
        let distance = self.b.isub(zero, dst);
        let distance = self.b.band_imm(distance, 31);
        let prefix = self.b.select(long, distance, zero);
        let misaligned = self.b.icmp(IntCC::Ne, prefix, zero);
        self.b.brif(misaligned, peel, &[zero], ready, &[]);
        self.b.switch_to_block(peel);
        let addr = self.b.iadd(dst, p);
        self.b.store(access_flags(1, 1, true), byte, addr, 0);
        let next = self.b.iadd_imm(p, 1);
        let more = self.b.icmp(IntCC::Ne, next, prefix);
        self.b.brif(more, peel, &[next], ready, &[]);
        self.b.seal_block(peel);
        self.b.seal_block(ready);
        self.b.switch_to_block(ready);
        let remaining = self.b.isub(len, prefix);
        let count = self.b.band_imm(remaining, -128);
        let limit = self.b.iadd(prefix, count);
        self.b.jump(bulk, &[prefix]);
        self.b.switch_to_block(bulk);
        let addr = self.b.iadd(dst, i);
        let fill = self.b.splat(Elem::I8.shape(FType::V256), byte);
        for off in [0, 32, 64, 96] {
            self.b.store(access_flags(32, 1, true), fill, addr, off);
        }
        let next = self.b.iadd_imm(i, 128);
        let more = self.b.icmp(IntCC::Ne, next, limit);
        let rest = self.b.create_block();
        self.b.brif(more, bulk, &[next], rest, &[]);
        self.b.seal_block(bulk);
        self.b.seal_block(rest);
        self.b.switch_to_block(rest);
        let end = self.b.iadd(dst, limit);
        let count = self.b.band_imm(remaining, 127);
        let nonempty = self.b.create_block();
        self.b.brif(count, nonempty, &[], done, &[]);
        self.b.seal_block(nonempty);
        self.b.switch_to_block(nonempty);
        let few = self.b.icmp_imm(IntCC::Ult, count, 8);
        self.b.brif(few, tiny, &[end, count], tail, &[end, count]);
        self.b.seal_block(tail);
        self.b.switch_to_block(tail);
        // Each set bit identifies one disjoint chunk. Advance a single
        // cursor so a repeated fill does not keep every address live.
        for width in [64, 32, 16, 8, 4, 2, 1] {
            let entry = match width {
                16 => Some((half, half_addr, half_len)),
                8 => Some((small, small_addr, small_len)),
                4 => Some((tiny, tiny_addr, tiny_len)),
                _ => None,
            };
            if let Some((block, addr, len)) = entry {
                self.b.jump(block, &[at, left]);
                self.b.seal_block(block);
                self.b.switch_to_block(block);
                at = addr;
                left = len;
            }
            let store = self.b.create_block();
            let next = self.b.create_block();
            let cursor = self.b.append_block_param(next, FType::I64);
            let present = self.b.band_imm(left, width);
            self.b.brif(present, store, &[], next, &[at]);
            self.b.seal_block(store);
            self.b.switch_to_block(store);
            let value = match width {
                64 | 32 => self.b.splat(Elem::I8.shape(FType::V256), byte),
                16 => self.b.splat(Elem::I8.shape(FType::V128), byte),
                1 => byte,
                _ => {
                    let wide = self.int_resize(byte, 8, 64, false);
                    let word = self.b.imul_imm(wide, 0x0101_0101_0101_0101);
                    self.b.int_cast(word, piece_ty(width as u32), false)
                }
            };
            let flags = access_flags(width.min(32) as u32, 1, true);
            self.b.store(flags, value, at, 0);
            if width == 64 {
                self.b.store(flags, value, at, 32);
            }
            let advanced = self.b.iadd_imm(at, width);
            // Exact vector lengths can skip the smaller tests.
            if matches!(width, 16 | 32) {
                let more = self.b.band_imm(left, width - 1);
                self.b.brif(more, next, &[advanced], done, &[]);
            } else {
                self.b.jump(next, &[advanced]);
            }
            self.b.seal_block(next);
            self.b.switch_to_block(next);
            at = cursor;
        }
        self.b.jump(done, &[]);
        self.b.seal_block(done);
        self.b.switch_to_block(done);
    }

    /// A volatile `llvm.mem*` of a small constant size (the copy of a struct
    /// with a volatile member): one volatile access per word. LLVM leaves
    /// the width of the accesses open; each byte is accessed once.
    fn volatile_mem(&mut self, kind: MemOpKind, args: &Args<'_, 'a>) -> LResult<()> {
        let len = match args.0.get(2).map(|a| &a.val) {
            Some(Operand::Const(_)) => self.const_arg(args, 2)?,
            _ => u128::MAX,
        };
        if len > MAX_VOLATILE_BYTES && kind == MemOpKind::Set {
            // A slice wipe must survive DSE even when the caller never reads it.
            // Test before entering: a zero-length slice need not have an address.
            let Sc::Int(bits @ 1..=64) = self.arg_sc(args, 2)? else {
                return unsupported(ReasonKind::VolatileMemIntrinsic, "unsupported volatile memset length");
            };
            let dst = self.arg(args, 0)?;
            let byte = self.arg(args, 1)?;
            let len = self.arg(args, 2)?;
            let len = self.int_resize(len, bits, 64, false);
            let compact = self.cx.optimize_for_size || self.b.func.opt_size != forge_ir::OptSize::None;
            if !compact && self.has("avx2") && self.has("avx") {
                self.volatile_vector_fill(dst, byte, len);
                return Ok(());
            }
            // Keep the byte stores ordered and individually guarded. A pair
            // shares the address and induction step, with no separate tail loop.
            let body = self.b.create_block();
            let second = self.b.create_block();
            let done = self.b.create_block();
            let index = self.b.append_block_param(body, FType::I64);
            let start = self.b.iconst(FType::I64, 0);
            let nonempty = self.b.icmp(IntCC::Ne, len, start);
            self.b.brif(nonempty, body, &[start], done, &[]);
            self.b.switch_to_block(body);
            let addr = self.b.iadd(dst, index);
            self.b.store(access_flags(1, 1, true), byte, addr, 0);
            let last = self.b.iadd_imm(len, -1);
            let more = self.b.icmp(IntCC::Ne, index, last);
            self.b.brif(more, second, &[], done, &[]);
            self.b.seal_block(second);
            self.b.switch_to_block(second);
            self.b.store(access_flags(1, 1, true), byte, addr, 1);
            let next = self.b.iadd_imm(index, 2);
            let more = self.b.icmp(IntCC::Ne, next, len);
            self.b.brif(more, body, &[next], done, &[]);
            self.b.seal_block(body);
            self.b.seal_block(done);
            self.b.switch_to_block(done);
            return Ok(());
        }
        if len > MAX_VOLATILE_BYTES {
            return unsupported(ReasonKind::VolatileMemIntrinsic, "volatile llvm.mem* of a large or variable size");
        }
        let align = |i: usize| -> u64 {
            let a = args.0[i].attrs.iter().find_map(|a| if let Attr::Align(n) = a { Some(*n) } else { None });
            a.unwrap_or(1)
        };
        let words: Vec<(u32, u32)> = pieces(len as u32).collect();
        let (dst, da) = (self.arg(args, 0)?, align(0));
        let mut vals = Vec::with_capacity(words.len());
        if kind == MemOpKind::Set {
            let byte = self.arg(args, 1)?;
            let wide = self.b.int_cast(byte, FType::I64, false);
            let wide = self.b.imul_imm(wide, 0x0101_0101_0101_0101);
            for &(_, n) in &words {
                vals.push(self.b.int_cast(wide, piece_ty(n), false));
            }
        } else {
            // Every load first: the same order serves `memmove`.
            let (src, sa) = (self.arg(args, 1)?, align(1));
            for &(off, n) in &words {
                vals.push(self.b.load(piece_ty(n), access_flags(n, piece_align(sa, off), true), src, off as i32));
            }
        }
        for (&(off, n), v) in words.iter().zip(vals) {
            self.b.store(access_flags(n, piece_align(da, off), true), v, dst, off as i32);
        }
        Ok(())
    }

    /// Whether `llvm.ctlz` or `llvm.cttz` is of a value an x86-64 register
    /// holds whole, and never of zero.
    fn counts_nonzero(&mut self, args: &Args<'_, 'a>) -> bool {
        self.cx.target.arch == Arch::X86_64
            && matches!(self.arg_sc(args, 0), Ok(Sc::Int(32 | 64)))
            && matches!(self.const_arg(args, 1), Ok(k) if k != 0)
    }

    /// Applies an integer operation lane by lane.
    fn int_unary(&mut self, args: &Args<'_, 'a>, f: fn(&mut Self, u32, Value) -> Value) -> LResult<LV> {
        if let Some(a) = args.0.first().filter(|a| big_vec(&a.ty).is_some_and(|(elem, _)| !elem.is_float())) {
            return self.big_int_unary(&a.ty, &a.val, f);
        }
        let sc = self.arg_sc(args, 0)?;
        let v = self.arg(args, 0)?;
        match sc {
            Sc::Int(bits) => Ok(LV::S(f(self, bits, v))),
            Sc::Vec { elem, lanes } if !elem.is_float() => {
                Ok(LV::S(self.map1(elem, elem, lanes, v, |fx, x| Ok(f(fx, elem.bits(), x)))?))
            }
            _ => malformed("integer intrinsic on another type"),
        }
    }

    fn float_unary(&mut self, args: &Args<'_, 'a>, op: UnaryOp) -> LResult<LV> {
        let sc = self.arg_sc(args, 0)?;
        let v = self.arg(args, 0)?;
        // These are functions of a library on an `fp128`. The code generator
        // writes the others with arithmetic and bit operations.
        let function = match op {
            UnaryOp::Sqrt => "sqrt",
            UnaryOp::Floor => "floor",
            UnaryOp::Ceil => "ceil",
            UnaryOp::FTrunc => "trunc",
            UnaryOp::Round => "round",
            _ => "",
        };
        if sc == Sc::Quad && !function.is_empty() {
            let name = self.quad_math(function)?;
            return Ok(LV::S(self.libcall(&name, &[v], FType::F128)));
        }
        match sc {
            Sc::Vec { elem, lanes } if elem.is_float() => Ok(LV::S(self.vec_unary(op, elem, lanes, v)?)),
            s if s.is_float() => Ok(LV::S(self.b.unary(op, s.ty(), v))),
            _ => malformed("float intrinsic on another type"),
        }
    }

    /// `fmin`, `fmax` or `fcopysign`.
    fn float_binary_op(&mut self, args: &Args<'_, 'a>, op: FBin) -> LResult<LV> {
        let sc = self.arg_sc(args, 0)?;
        let (x, y) = (self.arg(args, 0)?, self.arg(args, 1)?);
        match sc {
            Sc::Vec { elem, .. } if matches!(elem, Elem::F32 | Elem::F64) => {
                Ok(LV::S(self.b.vbinary(op, self.shape(elem, x), x, y)))
            }
            s if s.is_float() => Ok(LV::S(self.b.binary(op, x, y))),
            _ => unsupported(ReasonKind::Intrinsic, format!("{} on {sc:?}", op.name())),
        }
    }

    fn int_minmax(&mut self, args: &Args<'_, 'a>, op: FBin) -> LResult<LV> {
        let sc = self.arg_sc(args, 0)?;
        let (mut x, mut y) = (self.arg(args, 0)?, self.arg(args, 1)?);
        match sc {
            Sc::Int(bits) => {
                let signed = matches!(op, FBin::Smin | FBin::Smax);
                if signed {
                    x = self.sx(x, bits);
                    y = self.sx(y, bits);
                }
                let v = self.b.binary(op, x, y);
                Ok(LV::S(if signed { self.norm(v, bits) } else { v }))
            }
            Sc::Vec { elem, .. } if !elem.is_float() => Ok(LV::S(self.b.vbinary(op, self.shape(elem, x), x, y))),
            _ => malformed("integer minimum or maximum on another type"),
        }
    }

    /// `(value, overflow)` of an integer operation.
    fn overflow(&mut self, op: OverflowOp, bits: u32, x: Value, y: Value) -> LResult<(Value, Value)> {
        if !Sc::Int(bits).is_odd_int() {
            return Ok(self.b.overflow(op, x, y));
        }
        // Compute in a type that holds every exact result and see whether
        // the truncated one still stands for the same number. (Of the types
        // of more than 64 bits, an `i128` holds every sum, but not every
        // product: that may overflow it too.)
        let signed = matches!(op, OverflowOp::Sadd | OverflowOp::Ssub | OverflowOp::Smul);
        let wide = Sc::Int((2 * bits).max(8).next_power_of_two().min(128));
        let Sc::Int(wbits) = wide else { unreachable!() };
        let (x, y) = (self.int_resize(x, bits, wbits, signed), self.int_resize(y, bits, wbits, signed));
        let f = match op {
            OverflowOp::Uadd | OverflowOp::Sadd => FBin::Iadd,
            OverflowOp::Usub | OverflowOp::Ssub => FBin::Isub,
            OverflowOp::Umul | OverflowOp::Smul => FBin::Imul,
        };
        let (r, over) = if bits > 64 && f == FBin::Imul {
            let (r, over) = self.b.overflow(op, x, y);
            (r, Some(over))
        } else {
            (self.b.binary(f, x, y), None)
        };
        let v = self.int_resize(r, wbits, bits, false);
        let back = self.int_resize(v, bits, wbits, signed);
        let mut ov = self.b.icmp(IntCC::Ne, back, r);
        if let Some(over) = over {
            ov = self.b.bor(ov, over);
        }
        Ok((v, ov))
    }

    fn with_overflow(&mut self, args: &Args<'_, 'a>, op: OverflowOp) -> LResult<LV> {
        let Sc::Int(bits) = self.arg_sc(args, 0)? else {
            return unsupported(ReasonKind::Intrinsic, "vector overflow arithmetic");
        };
        let (x, y) = (self.arg(args, 0)?, self.arg(args, 1)?);
        let (v, ov) = self.overflow(op, bits, x, y)?;
        Ok(LV::Agg([v, ov].into()))
    }

    /// `llvm.{s,u}shl.sat`: a shift back that does not give the operand
    /// again means bits were lost.
    fn saturating_shl(&mut self, args: &Args<'_, 'a>, signed: bool) -> LResult<LV> {
        let Sc::Int(bits) = self.arg_sc(args, 0)? else {
            return unsupported(ReasonKind::Intrinsic, "saturating shift of a vector");
        };
        let (x, n) = (self.arg(args, 0)?, self.arg(args, 1)?);
        let ty = self.b.ty(x);
        let r = self.b.ishl(x, n);
        let r = self.norm(r, bits);
        let (back, x, sat) = if signed {
            let (wide, x) = (self.sx(r, bits), self.sx(x, bits));
            let zero = self.int_const(ty, 0);
            let neg = self.b.icmp(IntCC::Slt, x, zero);
            let (min, max) = (self.int_const(ty, 1 << (bits - 1)), self.int_const(ty, mask(bits - 1)));
            (self.b.sshr(wide, n), x, self.b.select(neg, min, max))
        } else {
            (self.b.ushr(r, n), x, self.int_const(ty, mask(bits)))
        };
        let same = self.b.icmp(IntCC::Eq, back, x);
        Ok(LV::S(self.b.select(same, r, sat)))
    }

    /// `llvm.{s,u}{add,sub}.sat`.
    fn saturating(&mut self, args: &Args<'_, 'a>, op: OverflowOp) -> LResult<LV> {
        let sc = self.arg_sc(args, 0)?;
        let (x, y) = (self.arg(args, 0)?, self.arg(args, 1)?);
        match sc {
            Sc::Int(bits) => {
                let (v, ov) = self.overflow(op, bits, x, y)?;
                let ty = sc.ty();
                let sat = match op {
                    OverflowOp::Uadd => self.int_const(ty, mask(bits)),
                    OverflowOp::Usub => self.int_const(ty, 0),
                    _ => {
                        // The sign of the first operand picks the bound.
                        let sh = self.b.iconst(ty, i64::from(bits - 1));
                        let neg = self.b.ushr(x, sh);
                        let max = self.int_const(ty, mask(bits - 1));
                        self.b.iadd(max, neg)
                    }
                };
                Ok(LV::S(self.b.select(ov, sat, v)))
            }
            Sc::Vec { elem, .. } if !elem.is_float() => {
                let s = self.shape(elem, x);
                Ok(LV::S(match op {
                    OverflowOp::Uadd => {
                        let r = self.b.vbinary(FBin::Iadd, s, x, y);
                        let ov = self.b.vicmp(IntCC::Ult, s, r, x);
                        self.b.vbinary(FBin::Bor, s, r, ov)
                    }
                    OverflowOp::Usub => {
                        let m = self.b.vbinary(FBin::Umax, s, x, y);
                        self.b.vbinary(FBin::Isub, s, m, y)
                    }
                    _ => {
                        let add = op == OverflowOp::Sadd;
                        let r = self.b.vbinary(if add { FBin::Iadd } else { FBin::Isub }, s, x, y);
                        let xr = self.b.vbinary(FBin::Bxor, s, x, r);
                        let other = if add { self.b.vbinary(FBin::Bxor, s, y, r) } else { self.b.vbinary(FBin::Bxor, s, x, y) };
                        let ov = self.b.vbinary(FBin::Band, s, xr, other);
                        let sh = self.lane_const(elem, s.vec_type(), u64::from(elem.bits() - 1));
                        let neg = self.b.vbinary(FBin::Sshr, s, x, sh);
                        let max = self.lane_const(elem, s.vec_type(), mask(elem.bits() - 1) as u64);
                        let sat = self.b.vbinary(FBin::Bxor, s, neg, max);
                        self.select_negative(s, ov, sat, r)
                    }
                }))
            }
            _ => malformed("saturating arithmetic on another type"),
        }
    }

    /// `llvm.fshl` / `llvm.fshr`.
    fn funnel_shift(&mut self, args: &Args<'_, 'a>, left: bool) -> LResult<LV> {
        let sc = self.arg_sc(args, 0)?;
        let same = args.0.len() == 3 && args.0[0].val == args.0[1].val;
        let (x, y, s) = (self.arg(args, 0)?, self.arg(args, 1)?, self.arg(args, 2)?);
        let (bits, shape) = match sc {
            Sc::Int(b @ (8 | 16 | 32 | 64 | 128)) => (b, None),
            Sc::Vec { elem, .. } if !elem.is_float() => (elem.bits(), Some(self.shape(elem, x))),
            _ => return unsupported(ReasonKind::Intrinsic, format!("funnel shift on {sc:?}")),
        };
        if same && shape.is_none() {
            return Ok(LV::S(self.b.binary(if left { FBin::Rotl } else { FBin::Rotr }, x, s)));
        }
        if same && shape.is_some() {
            let count = self.splat_immediate(&args.0[2]);
            if let Some(v) = self.rotated(left, Elem::int(bits), x, s, count) {
                return Ok(LV::S(v));
            }
        }
        let op = |fx: &mut Self, f: FBin, a: Value, b: Value| match shape {
            Some(shape) => fx.b.vbinary(f, shape, a, b),
            None => fx.b.binary(f, a, b),
        };
        let k = |fx: &mut Self, v: u64| match shape {
            Some(shape) => fx.lane_const(Elem::int(bits), shape.vec_type(), v),
            None => fx.b.iconst(sc.ty(), v as i64),
        };
        // The other half moves by `bits - s`, in two steps so that `s == 0`
        // never shifts by the full width. Shift amounts wrap at the width.
        let one = k(self, 1);
        let low = k(self, u64::from(bits - 1));
        let inv = op(self, FBin::Bxor, s, low);
        let (a, b) = if left {
            let a = op(self, FBin::Ishl, x, s);
            let b = op(self, FBin::Ushr, y, one);
            (a, op(self, FBin::Ushr, b, inv))
        } else {
            let a = op(self, FBin::Ishl, x, one);
            let a = op(self, FBin::Ishl, a, inv);
            (a, op(self, FBin::Ushr, y, s))
        };
        Ok(LV::S(op(self, FBin::Bor, a, b)))
    }

    /// The function LLVM calls for `op` on an `fp128`, when the caller asked
    /// for them ([`super::LowerOptions::quad_math`]): that of `long double`
    /// where it is this type, on AArch64 Linux.
    pub(super) fn quad_math(&self, op: &str) -> LResult<String> {
        if !self.cx.quad_math {
            return unsupported(ReasonKind::FloatFormat, format!("{op} on fp128"));
        }
        let long_double = self.cx.target.arch == Arch::AArch64 && !self.cx.target.macho();
        Ok(format!("{op}{}", if long_double { "l" } else { "f128" }))
    }

    fn math(&mut self, args: &Args<'_, 'a>, (d, f, n): (&'static str, &'static str, usize)) -> LResult<LV> {
        let sc = self.arg_sc(args, 0)?;
        let mut vs = Vec::with_capacity(n);
        for i in 0..n {
            vs.push(self.arg(args, i)?);
        }
        let (name, ty) = match sc {
            Sc::Quad if !d.starts_with("__") => {
                let name = self.quad_math(d)?;
                return Ok(LV::S(self.libcall(&name, &vs, FType::F128)));
            }
            Sc::Double | Sc::Vec { elem: Elem::F64, .. } => (d, FType::F64),
            Sc::Float | Sc::Vec { elem: Elem::F32, .. } => (f, FType::F32),
            _ => return unsupported(ReasonKind::Intrinsic, format!("{d} on {sc:?}")),
        };
        let Sc::Vec { elem, lanes } = sc else { return Ok(LV::S(self.libcall(name, &vs, ty))) };
        if let ("fma", &[x, y, z]) = (d, &vs[..])
            && let Some(v) = self.fused(elem, [x, y, z])
        {
            return Ok(LV::S(v));
        }
        let mut out = self.zero(sc.ty());
        for i in 0..lanes {
            let xs: Vec<Value> = vs.iter().map(|&v| self.get_lane(elem, v, i)).collect();
            let r = self.libcall(name, &xs, ty);
            out = self.set_lane(elem, out, i, r);
        }
        Ok(LV::S(out))
    }

    /// Bytes from `ptr` to the end of the object it points into, when that
    /// object is a local or a global defined here.
    fn object_size(&mut self, ptr: &CallArg<'a>) -> LResult<Option<u64>> {
        let (base, off) = self.addr(&ptr.ty, &ptr.val)?;
        let ValueDef::Result(inst, 0) = self.b.func.values[base.index()].def else { return Ok(None) };
        let (size, start) = match *self.b.func.inst(inst) {
            InstData::StackAddr { slot, offset } => (self.slot_sizes.get(&slot).copied(), offset),
            InstData::SymbolAddr { sym: Symbol::Data(id), offset } => (self.cx.data_sizes.get(&id).copied(), offset),
            _ => (None, 0),
        };
        let Some(size) = size else { return Ok(None) };
        let at = i64::from(start).wrapping_add(off);
        Ok(Some(match u64::try_from(at) {
            Ok(at) => size.saturating_sub(at),
            Err(_) => 0,
        }))
    }

    /// `llvm.experimental.memset.pattern(dest, value, count, volatile)`:
    /// `count` copies of `value`, one after the other. LLVM writes the loop
    /// later too, where the system has no function for it.
    fn memset_pattern(&mut self, args: &Args<'_, 'a>) -> LResult<()> {
        let [dest, value, count, _] = args.0 else { return malformed("llvm.experimental.memset.pattern") };
        let sc = scalar_of(&value.ty)?;
        if self.const_arg(args, 3)? != 0 {
            return unsupported(ReasonKind::VolatileMemIntrinsic, "volatile llvm.experimental.memset.pattern");
        }
        let stride = self.cx.layouts.size_of(&value.ty).map_err(super::ty::lerr)?;
        if matches!(sc, Sc::Mask { .. }) || sc.is_odd_int() || stride != u64::from(sc.store_bytes()) || count.ty != Type::Int(64) {
            return unsupported(ReasonKind::Intrinsic, "llvm.experimental.memset.pattern of this type");
        }
        let align = dest.attrs.iter().find_map(|a| if let Attr::Align(n) = a { Some(*n) } else { None }).unwrap_or(1);
        let align = align.min(stride.next_power_of_two()).max(1);
        let (base, v, n) = (self.arg(args, 0)?, self.arg(args, 1)?, self.arg(args, 2)?);
        let (head, body, next) = (self.b.create_block(), self.b.create_block(), self.b.create_block());
        let i = self.b.append_block_param(head, FType::I64);
        let zero = self.b.iconst(FType::I64, 0);
        self.b.jump(head, &[zero]);
        self.b.switch_to_block(head);
        let more = self.b.icmp(IntCC::Ult, i, n);
        self.b.brif(more, body, &[], next, &[]);
        self.b.seal_block(body);
        self.b.switch_to_block(body);
        let off = self.b.imul_imm(i, stride as i64);
        let at = self.b.iadd(base, off);
        self.store_sc(sc, v, at, 0, align, false)?;
        let i = self.b.iadd_imm(i, 1);
        self.b.jump(head, &[i]);
        self.b.seal_block(head);
        self.b.seal_block(next);
        self.b.switch_to_block(next);
        Ok(())
    }

    /// `llvm.is.fpclass(x, mask)` on the bits of `x`.
    fn fp_class(&mut self, args: &Args<'_, 'a>) -> LResult<LV> {
        let sc = self.arg_sc(args, 0)?;
        let (int, mant) = match sc {
            Sc::Half => (FType::I16, 10),
            Sc::Float => (FType::I32, 23),
            Sc::Double => (FType::I64, 52),
            Sc::Quad => (FType::I128, 112),
            _ => return unsupported(ReasonKind::Intrinsic, "vector llvm.is.fpclass"),
        };
        let x = self.arg(args, 0)?;
        let classes = self.const_arg(args, 1)? as u32;
        let width = int.bits();
        let bits = self.b.unary(UnaryOp::Bitcast, int, x);
        let mag = self.int_const(int, mask(width - 1));
        let abs = self.b.band(bits, mag);
        let neg = self.b.icmp_imm(IntCC::Slt, bits, 0);
        let pos = self.b.icmp_imm(IntCC::Sge, bits, 0);
        let min_normal = 1u128 << mant;
        let inf = mask(width - 1 - mant) << mant;
        let quiet = inf | (1u128 << (mant - 1));
        // Each class is a range of magnitudes, for one sign unless it is a NaN.
        let ranges: [(u32, Option<bool>, u128, u128); 10] = [
            (1, None, inf + 1, quiet),
            (2, None, quiet, 1u128 << (width - 1)),
            (4, Some(true), inf, inf + 1),
            (8, Some(true), min_normal, inf),
            (16, Some(true), 1, min_normal),
            (32, Some(true), 0, 1),
            (64, Some(false), 0, 1),
            (128, Some(false), 1, min_normal),
            (256, Some(false), min_normal, inf),
            (512, Some(false), inf, inf + 1),
        ];
        let mut acc = self.b.iconst(FType::I8, 0);
        for (bit, sign, lo, hi) in ranges {
            if classes & bit == 0 {
                continue;
            }
            let lo = self.int_const(int, lo);
            let hi = self.int_const(int, hi);
            let a = self.b.icmp(IntCC::Uge, abs, lo);
            let b = self.b.icmp(IntCC::Ult, abs, hi);
            let mut c = self.b.band(a, b);
            if let Some(n) = sign {
                c = self.b.band(c, if n { neg } else { pos });
            }
            acc = self.b.bor(acc, c);
        }
        Ok(LV::S(acc))
    }

    fn reduce(&mut self, op: &str, args: &Args<'_, 'a>) -> LResult<LV> {
        let start = matches!(op, "fadd" | "fmul");
        let at = usize::from(start);
        if let Some(a) = args.0.get(at).filter(|a| odd::odd_lanes(&a.ty).is_some()) {
            return self.odd_reduce(op, &a.ty, &a.val);
        }
        if let Some(a) = args.0.get(at).filter(|a| big_vec(&a.ty).is_some()) {
            let f = match op {
                "add" => FBin::Iadd,
                "and" => FBin::Band,
                "or" => FBin::Bor,
                "xor" => FBin::Bxor,
                "smin" => FBin::Smin,
                "smax" => FBin::Smax,
                "umin" => FBin::Umin,
                "umax" => FBin::Umax,
                _ => return unsupported(ReasonKind::WideVector, format!("llvm.vector.reduce.{op} of more than 512 bits")),
            };
            return self.big_reduce(f, &a.ty, &a.val);
        }
        let (elem, lanes) = match self.arg_sc(args, at)? {
            Sc::Vec { elem, lanes } => (elem, lanes),
            Sc::Mask { lanes } => {
                let a = &args.0[at];
                let LV::Mask { m, .. } = self.operand(&a.ty, &a.val)? else { return malformed("mask operand") };
                return self.mask_reduce(op, m, lanes);
            }
            _ => return malformed(format!("llvm.vector.reduce.{op} of a scalar")),
        };
        let init = if start { Some(self.arg(args, 0)?) } else { None };
        let v = self.arg(args, at)?;
        let f = match op {
            "add" => FBin::Iadd,
            "mul" => FBin::Imul,
            "and" => FBin::Band,
            "or" => FBin::Bor,
            "xor" => FBin::Bxor,
            "smin" => FBin::Smin,
            "smax" => FBin::Smax,
            "umin" => FBin::Umin,
            "umax" => FBin::Umax,
            "fadd" => FBin::Fadd,
            "fmul" => FBin::Fmul,
            "fmin" => FBin::Fmin,
            "fmax" => FBin::Fmax,
            _ => return unsupported(ReasonKind::Intrinsic, format!("llvm.vector.reduce.{op}")),
        };
        if f.is_float() != elem.is_float() {
            return malformed("vector reduction on the wrong lanes");
        }
        Ok(LV::S(self.reduce_lanes(f, elem, lanes, v, init)?))
    }

    /// The reduction by `f` of the `lanes` lanes of `v`, after `init` if any.
    pub(super) fn reduce_lanes(&mut self, f: FBin, elem: Elem, lanes: u32, mut v: Value, init: Option<Value>) -> LResult<Value> {
        let mut lanes = lanes;
        // In any order but for `fadd` and `fmul`: halves first.
        while init.is_none() && elem != Elem::F16 && elem.bits() * lanes > 128 {
            let (lo, hi) = self.split(v, elem.bytes() * lanes);
            v = self.b.vbinary(f, self.shape(elem, lo), lo, hi);
            lanes /= 2;
        }
        let horizontal = matches!(f, FBin::Iadd | FBin::Smin | FBin::Smax | FBin::Umin | FBin::Umax);
        if horizontal && elem.bits() * lanes == 128 {
            return Ok(self.b.vreduce(f, self.shape(elem, v), v));
        }
        self.fold_lanes(elem, lanes, v, init, |fx, a, x| Ok(fx.b.binary(f, a, x)))
    }

    fn va_copy(&mut self, dst: Value, src: Value) {
        for k in 0..self.cx.target.va_list_size() as i32 / 8 {
            let w = self.b.load(FType::I64, MemFlags::ALIGNED, src, 8 * k);
            self.b.store(MemFlags::ALIGNED, w, dst, 8 * k);
        }
    }
}

/// Lowers a call to the intrinsic `name`; `None` if it returns nothing.
pub(crate) fn lower<'a>(
    fx: &mut Fx<'_, '_, 'a>,
    name: &str,
    ret_ty: &Type<'a>,
    args: &[CallArg<'a>],
    next: Option<&Inst<'a>>,
) -> LResult<Option<LV>> {
    // LLVM 23 uses generic names for bit extraction and deposition.
    // Reuse the x86 lowering with its signature and BMI2 checks.
    let name = match name {
        "llvm.pext.i32" => "llvm.x86.bmi.pext.32",
        "llvm.pext.i64" => "llvm.x86.bmi.pext.64",
        "llvm.pdep.i32" => "llvm.x86.bmi.pdep.32",
        "llvm.pdep.i64" => "llvm.x86.bmi.pdep.64",
        _ => name,
    };
    let op = operation(name);
    let args = &Args(args);
    // The value of a C expression the optimizer knows nothing about.
    let first = |fx: &mut Fx<'_, '_, 'a>| -> LResult<Option<LV>> {
        match args.0.first() {
            Some(a) => Ok(Some(fx.operand(&a.ty, &a.val)?)),
            None => malformed("intrinsic without arguments"),
        }
    };
    let lv = match op {
        // Hints and markers without an effect on the result.
        "assume" | "donothing" | "sideeffect" | "experimental.noalias.scope.decl" | "invariant.end" | "var.annotation"
        | "fake.use" | "pseudoprobe" | "va_end" => {
            return Ok(None);
        }
        "prefetch" => {
            if args.0.len() != 4 || *ret_ty != Type::Void || args.0[1..].iter().any(|a| a.ty != Type::Int(32)) {
                return malformed("prefetch signature");
            }
            let values = [fx.arg(args, 0)?, fx.arg(args, 1)?, fx.arg(args, 2)?, fx.arg(args, 3)?];
            if fx.b.ty(values[0]) != FType::PTR {
                return malformed("prefetch address");
            }
            let name = match fx.cx.target.arch {
                Arch::AArch64 => "__forge_a64_prefetch",
                Arch::X86_64 => "__forge_x86_prefetch",
            };
            fx.pseudo_call(name, &values, &[]);
            return Ok(None);
        }
        _ if op.starts_with("dbg.") => return Ok(None),
        "lifetime.start" | "lifetime.end" => {
            if let Some(a) = args.0.last() {
                fx.lifetime(op == "lifetime.start", &a.val);
            }
            return Ok(None);
        }
        "invariant.start" => LV::S(fx.b.iconst(FType::I64, 0)),
        "expect" | "expect.with.probability" | "launder.invariant.group" | "strip.invariant.group" | "annotation" | "ptr.annotation"
        | "arithmetic.fence" | "threadlocal.address" => return first(fx),
        "eh.typeid.for" => match args.0.first() {
            Some(a) => fx.eh_typeid(&a.ty, &a.val)?,
            None => return malformed("intrinsic without arguments"),
        },
        "is.constant" => LV::S(fx.b.iconst(FType::I8, 0)),
        "objectsize" => {
            let Some(p) = args.0.first() else { return malformed("llvm.objectsize") };
            let Sc::Int(bits) = scalar_of(ret_ty)? else { return malformed("llvm.objectsize result") };
            let min = fx.const_arg(args, 1)? != 0;
            let size = match fx.object_size(p)? {
                Some(s) => u128::from(s),
                None if min => 0,
                None => u128::MAX,
            };
            let sc = Sc::Int(bits);
            LV::S(fx.bits_const(sc, size & mask(bits)))
        }

        "memcpy" | "memcpy.inline" => {
            fx.mem_intrinsic(MemOpKind::Copy, args)?;
            return Ok(None);
        }
        "memmove" => {
            fx.mem_intrinsic(MemOpKind::Move, args)?;
            return Ok(None);
        }
        "memset" | "memset.inline" => {
            fx.mem_intrinsic(MemOpKind::Set, args)?;
            return Ok(None);
        }

        "experimental.memset.pattern" => {
            fx.memset_pattern(args)?;
            return Ok(None);
        }

        // The caller of a caller is LLVM's guess from the frame records, and
        // only the function's own return address is Forge's.
        "frameaddress" if fx.cx.target.arch == super::target::Arch::X86_64
            && fx.const_arg(args, 0)? == 0
            && fx.cx.attrs(&fx.f.fn_attrs, &fx.f.attr_groups).any(|a| matches!(a, Attr::NoInline)) =>
        {
            LV::S(fx.pseudo(forge_ir::x86_intrinsic::FRAME_ADDRESS, &[], FType::I64))
        }
        "returnaddress" => match fx.const_arg(args, 0)? {
            0 => LV::S(fx.b.return_address()),
            level => return unsupported(ReasonKind::Intrinsic, format!("llvm.returnaddress of level {level}")),
        },
        "trap" | "ubsantrap" => {
            fx.trap_here(0);
            return Ok(None);
        }
        // Forge's breakpoint ends the block, so it only stands for one
        // that nothing follows.
        "debugtrap" if is_unreachable(next) => {
            fx.trap_here(3);
            return Ok(None);
        }
        "debugtrap" => return unsupported(ReasonKind::Intrinsic, "llvm.debugtrap that execution may continue after"),

        // `bsr` and `bsf` say nothing of a zero, which then takes a test: not
        // where the count of zero is poison.
        "ctlz" | "cttz" if fx.counts_nonzero(args) => {
            let v = fx.arg(args, 0)?;
            let ty = fx.b.ty(v);
            let v = fx.b.unary(UnaryOp::NonNull, ty, v);
            LV::S(fx.b.unary(if op == "ctlz" { UnaryOp::Clz } else { UnaryOp::Ctz }, ty, v))
        }
        "ctlz" => fx.int_unary(args, |fx, bits, v| {
            let ty = fx.b.ty(v);
            let n = fx.b.unary(UnaryOp::Clz, ty, v);
            fx.b.iadd_imm(n, i64::from(bits) - i64::from(ty.bits()))
        })?,
        "cttz" => fx.int_unary(args, |fx, bits, v| {
            let ty = fx.b.ty(v);
            let mut v = v;
            if ty.bits() != bits {
                // Stop at the width of the value, also when it is zero.
                let stop = fx.int_const(ty, 1 << bits);
                v = fx.b.bor(v, stop);
            }
            fx.b.unary(UnaryOp::Ctz, ty, v)
        })?,
        "ctpop" => fx.int_unary(args, |fx, _, v| {
            let ty = fx.b.ty(v);
            fx.b.unary(UnaryOp::Popcnt, ty, v)
        })?,
        "bswap" | "bitreverse" => {
            let f: fn(&mut Fx<'_, '_, 'a>, u32, Value) -> Value = if op == "bswap" {
                |fx, bits, v| reversed(fx, UnaryOp::Bswap, bits, v)
            } else {
                |fx, bits, v| reversed(fx, UnaryOp::Bitrev, bits, v)
            };
            fx.int_unary(args, f)?
        }
        "fshl" => fx.funnel_shift(args, true)?,
        "fshr" => fx.funnel_shift(args, false)?,
        "abs" => {
            let sc = fx.arg_sc(args, 0)?;
            let v = fx.arg(args, 0)?;
            match sc {
                Sc::Int(bits) => {
                    let x = fx.sx(v, bits);
                    let ty = sc.ty();
                    let n = fx.b.unary(UnaryOp::Ineg, ty, x);
                    let neg = fx.b.icmp_imm(IntCC::Slt, x, 0);
                    let r = fx.b.select(neg, n, x);
                    LV::S(fx.norm(r, bits))
                }
                Sc::Vec { elem, .. } if !elem.is_float() => {
                    let shape = fx.shape(elem, v);
                    let n = fx.b.vunary(UnaryOp::Ineg, shape, v);
                    LV::S(fx.b.vbinary(FBin::Smax, shape, v, n))
                }
                _ => return malformed("llvm.abs on a non-integer"),
            }
        }
        "smin" => fx.int_minmax(args, FBin::Smin)?,
        "smax" => fx.int_minmax(args, FBin::Smax)?,
        "umin" => fx.int_minmax(args, FBin::Umin)?,
        "umax" => fx.int_minmax(args, FBin::Umax)?,
        "sadd.with.overflow" => fx.with_overflow(args, OverflowOp::Sadd)?,
        "uadd.with.overflow" => fx.with_overflow(args, OverflowOp::Uadd)?,
        "ssub.with.overflow" => fx.with_overflow(args, OverflowOp::Ssub)?,
        "usub.with.overflow" => fx.with_overflow(args, OverflowOp::Usub)?,
        "smul.with.overflow" => fx.with_overflow(args, OverflowOp::Smul)?,
        "umul.with.overflow" => fx.with_overflow(args, OverflowOp::Umul)?,
        "sshl.sat" => fx.saturating_shl(args, true)?,
        "ushl.sat" => fx.saturating_shl(args, false)?,
        "sadd.sat" => fx.saturating(args, OverflowOp::Sadd)?,
        "uadd.sat" => fx.saturating(args, OverflowOp::Uadd)?,
        "ssub.sat" => fx.saturating(args, OverflowOp::Ssub)?,
        "usub.sat" => fx.saturating(args, OverflowOp::Usub)?,

        "fabs" => fx.float_unary(args, UnaryOp::Fabs)?,
        "sqrt" => fx.float_unary(args, UnaryOp::Sqrt)?,
        "floor" => fx.float_unary(args, UnaryOp::Floor)?,
        "ceil" => fx.float_unary(args, UnaryOp::Ceil)?,
        "trunc" => fx.float_unary(args, UnaryOp::FTrunc)?,
        "round" => fx.float_unary(args, UnaryOp::Round)?,
        // `rint` and `nearbyint` assume the default rounding mode, as LLVM
        // does outside `strictfp` functions.
        "roundeven" | "rint" | "nearbyint" => fx.float_unary(args, UnaryOp::Nearest)?,
        "copysign" => fx.float_binary_op(args, FBin::Fcopysign)?,
        "minnum" => fx.float_binary_op(args, FBin::Fmin)?,
        "maxnum" => fx.float_binary_op(args, FBin::Fmax)?,
        "minimum" | "maximum" => {
            let sc = fx.arg_sc(args, 0)?;
            let (x, y) = (fx.arg(args, 0)?, fx.arg(args, 1)?);
            let max = op == "maximum";
            match sc {
                Sc::Vec { elem, .. } if matches!(elem, Elem::F32 | Elem::F64) => {
                    let s = fx.shape(elem, x);
                    let uno = fx.b.vfcmp(FloatCC::Uno, s, x, y);
                    let nan = fx.b.vbinary(FBin::Fadd, s, x, y);
                    let m = fx.b.vbinary(if max { FBin::Fmax } else { FBin::Fmin }, s, x, y);
                    LV::S(fx.b.vselect(uno, nan, m))
                }
                s if s.is_float() => LV::S(fx.ieee_minmax(max, x, y)),
                _ => return unsupported(ReasonKind::Intrinsic, format!("llvm.{op} on {sc:?}")),
            }
        }
        "fmuladd" => {
            let sc = fx.arg_sc(args, 0)?;
            let (x, y, z) = (fx.arg(args, 0)?, fx.arg(args, 1)?, fx.arg(args, 2)?);
            LV::S(match sc {
                Sc::Vec { elem, lanes } => {
                    let p = fx.vec_binary(BinaryOp::FMul, elem, lanes, x, y)?;
                    fx.vec_binary(BinaryOp::FAdd, elem, lanes, p, z)?
                }
                _ => {
                    let p = fx.float_binary(BinaryOp::FMul, sc, x, y)?;
                    fx.float_binary(BinaryOp::FAdd, sc, p, z)?
                }
            })
        }
        "exp10" if fx.cx.target.macho() => fx.math(args, ("__exp10", "__exp10f", 1))?,
        "exp10" => fx.math(args, ("exp10", "exp10f", 1))?,
        "powi" | "ldexp" => {
            let sc = fx.arg_sc(args, 0)?;
            let Sc::Int(32) = fx.arg_sc(args, 1)? else {
                return unsupported(ReasonKind::Intrinsic, format!("llvm.{op} with an exponent other than i32"));
            };
            let (x, n) = (fx.arg(args, 0)?, fx.arg(args, 1)?);
            let quad;
            let name = match (op, sc) {
                // In the compiler's runtime, like the arithmetic.
                ("powi", Sc::Quad) => "__powitf2",
                ("ldexp", Sc::Quad) => {
                    quad = fx.quad_math(op)?;
                    &quad
                }
                ("powi", Sc::Double) => "__powidf2",
                ("powi", Sc::Float) => "__powisf2",
                ("ldexp", Sc::Double) => "ldexp",
                ("ldexp", Sc::Float) => "ldexpf",
                _ => return unsupported(ReasonKind::Intrinsic, format!("llvm.{op} on {sc:?}")),
            };
            LV::S(fx.libcall(name, &[x, n], sc.ty()))
        }
        "lround" | "llround" | "lrint" | "llrint" => {
            let sc = fx.arg_sc(args, 0)?;
            let quad;
            let name = match (op, sc) {
                (_, Sc::Quad) => {
                    quad = fx.quad_math(op)?;
                    &quad
                }
                ("lround", Sc::Double) => "lround",
                ("lround", Sc::Float) => "lroundf",
                ("llround", Sc::Double) => "llround",
                ("llround", Sc::Float) => "llroundf",
                ("lrint", Sc::Double) => "lrint",
                ("lrint", Sc::Float) => "lrintf",
                ("llrint", Sc::Double) => "llrint",
                ("llrint", Sc::Float) => "llrintf",
                _ => return unsupported(ReasonKind::Intrinsic, format!("llvm.{op} on {sc:?}")),
            };
            if scalar_of(ret_ty)? != Sc::Int(64) {
                return unsupported(ReasonKind::Intrinsic, format!("llvm.{op} to {ret_ty:?}"));
            }
            let x = fx.arg(args, 0)?;
            LV::S(fx.libcall(name, &[x], FType::I64))
        }
        "is.fpclass" => fx.fp_class(args)?,
        "fptosi.sat" | "fptoui.sat" => {
            let (from, to) = (fx.arg_sc(args, 0)?, scalar_of(ret_ty)?);
            let v = fx.arg(args, 0)?;
            let cast = if op == "fptosi.sat" { CastOp::FPToSI } else { CastOp::FPToUI };
            match (from, to) {
                (_, Sc::Int(bits)) if !to.is_odd_int() && bits >= 8 => LV::S(fx.scalar_cast(cast, from, to, v)?),
                (Sc::Vec { elem: f, lanes }, Sc::Vec { elem: t, .. }) => LV::S(fx.vec_cast(cast, f, t, lanes, v)?),
                _ => return unsupported(ReasonKind::Intrinsic, format!("llvm.{op} to {to:?}")),
            }
        }
        "convert.to.fp16" => {
            let sc = fx.arg_sc(args, 0)?;
            let v = fx.arg(args, 0)?;
            let h = fx.scalar_cast(CastOp::FPTrunc, sc, Sc::Half, v)?;
            LV::S(fx.b.unary(UnaryOp::Bitcast, FType::I16, h))
        }
        "convert.from.fp16" => {
            let v = fx.arg(args, 0)?;
            let h = fx.b.unary(UnaryOp::Bitcast, FType::F16, v);
            LV::S(fx.scalar_cast(CastOp::FPExt, Sc::Half, scalar_of(ret_ty)?, h)?)
        }
        "ptrmask" => {
            let (p, m) = (fx.arg(args, 0)?, fx.arg(args, 1)?);
            if fx.arg_sc(args, 1)? != Sc::Int(64) || fx.arg_sc(args, 0)? != Sc::Ptr {
                return unsupported(ReasonKind::Intrinsic, "llvm.ptrmask on this type");
            }
            LV::S(fx.b.band(p, m))
        }

        "va_start" => {
            let list = fx.arg(args, 0)?;
            let start = fx.b.variadic_start();
            match fx.cx.target.va_list() {
                VaListKind::Pointer => fx.b.store(MemFlags::ALIGNED, start, list, 0),
                // The backend built the register save area and a
                // `va_list` pointing to it.
                VaListKind::SysV64 | VaListKind::Aapcs64 => fx.va_copy(list, start),
            }
            return Ok(None);
        }
        "va_copy" => {
            let (dst, src) = (fx.arg(args, 0)?, fx.arg(args, 1)?);
            fx.va_copy(dst, src);
            return Ok(None);
        }

        "masked.load" | "masked.store" => {
            let load = op == "masked.load";
            let partial = odd::partial_lanes(ret_ty);
            let sc = match (load, partial) {
                (false, _) => fx.arg_sc(args, 0)?,
                (true, None) => scalar_of(ret_ty)?,
                (true, Some((elem, lanes))) => Sc::Vec { elem, lanes },
            };
            // An alignment operand follows the pointer before LLVM 22.
            let Some(at) = args.0.iter().position(|a| matches!(scalar_of(&a.ty), Ok(Sc::Mask { .. }))) else {
                return malformed(format!("@{name} without a mask"));
            };
            let LV::Mask { m, .. } = fx.operand(&args.0[at].ty, &args.0[at].val)? else { return malformed("mask operand") };
            if let Some(partial) = partial {
                let ptr = fx.arg(args, 0)?;
                fx.partial_masked_load(partial, ptr, m, args.0.get(at + 1).map(|a| &a.val))?
            } else if load {
                let ptr = fx.arg(args, 0)?;
                let other = match args.0.get(at + 1).map(|a| &a.val) {
                    Some(Operand::Const(Constant::ZeroInitializer | Constant::Undef | Constant::Poison)) => None,
                    _ => Some(fx.arg(args, at + 1)?),
                };
                match fx.masked_access(sc, ptr, m, None, other)? {
                    Some(v) => LV::S(v),
                    None => return malformed(format!("@{name} without a result")),
                }
            } else {
                let (val, ptr) = (fx.arg(args, 0)?, fx.arg(args, 1)?);
                fx.masked_access(sc, ptr, m, Some(val), None)?;
                return Ok(None);
            }
        }
        _ if op.starts_with("aarch64.") || op.starts_with("x86.") => return fx.target_intrinsic(name, ret_ty, args.0),

        _ if op.starts_with("vector.reduce.") => fx.reduce(&op["vector.reduce.".len()..], args)?,
        _ if math_libcall(op).is_some() => {
            let Some(f) = math_libcall(op) else { unreachable!("checked by the guard") };
            fx.math(args, f)?
        }

        // What tells LLVM's ARC passes that an object is used here. No pass
        // of Forge moves a release.
        "objc.clang.arc.use" | "objc.clang.arc.noop.use" => return Ok(None),
        _ if objc_runtime(op).is_some() && fx.cx.target.macho() => {
            let name = objc_runtime(op).expect("checked by the guard");
            let mut vs = Vec::with_capacity(args.0.len());
            for i in 0..args.0.len() {
                vs.push(fx.arg(args, i)?);
            }
            if ret_ty.is_void() {
                fx.libcall_of(name, &vs, &[]);
                return Ok(None);
            }
            LV::S(fx.libcall(name, &vs, scalar_of(ret_ty)?.ty()))
        }

        "stacksave" | "stackrestore" | "get.dynamic.area.offset" => return unsupported(ReasonKind::DynamicAlloca, name),
        "load.relative" => return unsupported(ReasonKind::RelativePointer, name),
        _ if op.starts_with("experimental.constrained.") => return unsupported(ReasonKind::StrictFp, name),
        _ if op.starts_with("eh.") => {
            let kind = if op.contains("sjlj.setjmp") { ReasonKind::ReturnsTwice } else { ReasonKind::Exceptions };
            return unsupported(kind, name);
        }
        _ if op.starts_with("asan.") || op.starts_with("hwasan.") || op.starts_with("instrprof") => {
            return unsupported(ReasonKind::Sanitizer, name);
        }
        _ => return unsupported(ReasonKind::Intrinsic, name),
    };
    if ret_ty.is_void() {
        return malformed(format!("@{name} called as a function without a result"));
    }
    Ok(Some(lv))
}

/// Byte or bit reversal of an `iN`: reverse the container, then drop its
/// unused part, which ended up at the bottom.
fn reversed(fx: &mut Fx<'_, '_, '_>, op: UnaryOp, bits: u32, v: Value) -> Value {
    let ty = fx.b.ty(v);
    if op == UnaryOp::Bswap && ty == FType::I8 {
        return v;
    }
    let r = fx.b.unary(op, ty, v);
    if ty.bits() == bits {
        return r;
    }
    let sh = fx.b.iconst(ty, i64::from(ty.bits() - bits));
    fx.b.ushr(r, sh)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn type_suffixes_are_dropped() {
        assert_eq!(operation("llvm.memcpy.p0.p0.i64"), "memcpy");
        assert_eq!(operation("llvm.memcpy.inline.p0.p0.i64"), "memcpy.inline");
        assert_eq!(operation("llvm.sadd.with.overflow.i32"), "sadd.with.overflow");
        assert_eq!(operation("llvm.vector.reduce.fadd.v4f32"), "vector.reduce.fadd");
        assert_eq!(operation("llvm.exp2.f64"), "exp2");
        assert_eq!(operation("llvm.va_start.p0"), "va_start");
        assert_eq!(operation("llvm.trap"), "trap");
        assert_eq!(operation("llvm.lifetime.start.p0"), "lifetime.start");
        assert_eq!(operation("llvm.aarch64.neon.vsri.v4i32"), "aarch64.neon.vsri");
        assert!(!is_type_suffix("inline") && !is_type_suffix("fp16") && !is_type_suffix("v"));
    }
}
