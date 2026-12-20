//! Address sinking: LLVM's CodeGenPrepare `optimizeMemoryInst`, for the
//! address shapes x86 folds into `[base + index*scale + disp]`.
//!
//! The x86 backend folds an address computation into a load or store only
//! when the computation is in the memory instruction's own block. CSE/GVN
//! share one computation between blocks, so every other use pays for the
//! shared instructions and keeps their result live in a register:
//!
//! * `K + (x << s)` with a 64-bit constant `K` that no displacement holds
//!   (the base of a fixed arena: tsrs's `P::unpack` is
//!   `0x4001_0000_0000 + (idx << 3)`, and every field of an object is that
//!   plus an offset that instcombine folds into `K`);
//! * `y + c` with a 32-bit `c` (a field of an object whose address is live).
//!
//! A load or store in another block gets its own copy of the add (and of
//! the shift), which the backend folds into its address mode; the original
//! dies when nothing else uses it.
//!
//! When the add is already in the block but its scaled index `x << s` was
//! computed in another block, that shared `idx * 8` is live across blocks
//! next to `idx` itself (one more register for every object whose fields a
//! function reads, spilled around calls); the add gets a local shift, so
//! `[K + idx*8]` is one address mode and the shared value can die.
//!
//! On tsrs (stock oxc-project/tsrs main, one type-check of
//! typescript-benchmarking `Compiler-Unions`), with the backend's 64-bit
//! constant base address modes: 4.085G -> 3.965G executed instructions,
//! 448M -> 442M stores, 831M -> 820M loads; diagnostics byte-identical.
//!
//! `FORGE_NO_ADDR_SINK=1` turns the pass off, `FORGE_NO_ADDR_RESCALE=1`
//! only the local shifts.

use forge_ir::{BinaryOp, Block, Function, Inst, InstData, Type, UnaryOp, Value};
use smallvec::SmallVec;

use crate::PassCtx;

/// A constant that no 32-bit displacement holds.
fn big_const(f: &Function, v: Value) -> bool {
    let v = f.resolve(v);
    matches!(f.value_inst_data(v), Some(&InstData::Iconst { imm, .. }) if imm != imm as i32 as i64)
}

/// A constant that a 32-bit displacement holds.
fn small_const(f: &Function, v: Value) -> bool {
    f.iconst_value(f.resolve(v)).is_some_and(|c| c == c as i32 as i64)
}

/// `y << 1..=3` (an index scaled by 2, 4 or 8): `(y, shift)`.
fn scaled(f: &Function, v: Value) -> Option<(Value, Value)> {
    let d = f.value_inst(f.resolve(v))?;
    let InstData::Binary { op: BinaryOp::Ishl, args: [y, s] } = *f.inst(d) else { return None };
    f.iconst_value(f.resolve(s)).is_some_and(|c| (1..=3).contains(&c)).then_some((y, s))
}

fn block_of(def_block: &[Option<Block>], i: Inst) -> Option<Block> {
    def_block.get(i.index()).copied().flatten()
}

/// `FORGE_ADDR_ANCHOR=1`: the fields of an arena object share one address
/// per block (see [`anchor`]).
fn anchor_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FORGE_ADDR_ANCHOR").is_some_and(|v| v != "0"))
}

/// The 64-bit constant that `K` is a field offset from: `K` with its low
/// 12 bits clear. instcombine folds each field offset into the arena base
/// (`P::unpack(idx)` + 8 is `(K + 8) + idx * 8`), so every field of an
/// object has its own 10-byte constant and its own address register.
/// Rebased, a block reads all of them through one `K + idx * 8` and one
/// constant register, with the offsets as displacements (LLVM's code).
fn anchor(k: i64) -> i64 {
    k & !0xfff
}

pub(crate) fn run(f: &mut Function, _cx: &PassCtx) -> bool {
    if std::env::var_os("FORGE_NO_ADDR_SINK").is_some() {
        return false;
    }
    let rescale = std::env::var_os("FORGE_NO_ADDR_RESCALE").is_none();
    let anchored = anchor_enabled();
    // The anchor constants (block, value, result), and the anchored
    // addresses (block, anchor, index, result) a later access of the
    // block can take: an add of the anchor already there counts.
    let mut consts: Vec<(Block, i64, Value)> = Vec::new();
    let mut addrs: Vec<(Block, i64, Value, Value)> = Vec::new();
    let dom = if anchored {
        let cfg = forge_ir::analysis::Cfg::compute(f);
        Some(forge_ir::analysis::DomTree::compute(f, &cfg))
    } else {
        None
    };
    if anchored {
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                if let InstData::Iconst { ty: Type::I64, imm } = *f.inst(i)
                    && imm != imm as i32 as i64
                    && anchor(imm) == imm
                {
                    consts.push((b, imm, f.first_result(i)));
                }
            }
        }
    }
    let mut def_block: Vec<Option<Block>> = vec![None; f.insts.len()];
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            def_block[i.index()] = Some(b);
        }
    }
    let mut changed = false;
    let layout = f.layout.clone();
    for b in layout {
        let mut k = 0;
        while k < f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[k];
            k += 1;
            let addr = match *f.inst(i) {
                InstData::Load { addr, .. } | InstData::Store { addr, .. } => addr,
                _ => continue,
            };
            let mut a = f.resolve(addr);
            while let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(a) {
                a = f.resolve(arg);
            }
            if f.value_type(a) != Type::I64 {
                continue;
            }
            let Some(d) = f.value_inst(a) else { continue };
            let InstData::Binary { op: BinaryOp::Iadd, args } = *f.inst(d) else { continue };
            if anchored {
                let slot = if big_const(f, args[0]) && !big_const(f, args[1]) {
                    Some(0)
                } else if big_const(f, args[1]) && !big_const(f, args[0]) {
                    Some(1)
                } else {
                    None
                };
                if let Some(slot) = slot {
                    let kc = f.iconst_value(f.resolve(args[slot])).unwrap();
                    let base = anchor(kc);
                    let off = match *f.inst(i) {
                        InstData::Load { offset, .. } | InstData::Store { offset, .. } => offset,
                        _ => unreachable!(),
                    };
                    let x = f.resolve(args[1 - slot]);
                    // Already `K + x` here: later accesses take it.
                    if kc == base && block_of(&def_block, d) == Some(b) {
                        if !addrs.iter().any(|e| e.0 == b && e.1 == base && e.2 == x) {
                            addrs.push((b, base, x, a));
                        }
                    } else if let Some(new_off) = i32::try_from(kc - base).ok().and_then(|delta| off.checked_add(delta)) {
                        let na = if let Some(&(_, _, _, v)) = addrs.iter().find(|e| e.0 == b && e.1 == base && e.2 == x) {
                            v
                        } else {
                            let mut new_insts: SmallVec<[Inst; 3]> = SmallVec::new();
                            let at = f.blocks[b.index()].insts.iter().position(|&j| j == i).unwrap();
                            // A constant above (that dominates) or the
                            // block's own: the backend keeps it in a
                            // register or makes it again where it runs out.
                            let dt = dom.as_ref().unwrap();
                            let above = |cb: Block, v: Value| {
                                if cb == b {
                                    f.value_inst(v).and_then(|ci| f.blocks[b.index()].insts.iter().position(|&j| j == ci)).is_some_and(|p| p < at)
                                } else {
                                    dt.dominates(cb, b)
                                }
                            };
                            let kv = if kc == base {
                                f.resolve(args[slot])
                            } else if let Some(&(_, _, v)) = consts.iter().find(|e| e.1 == base && above(e.0, e.2)) {
                                v
                            } else {
                                let ki = f.make_inst(InstData::Iconst { ty: Type::I64, imm: base }, &[Type::I64]);
                                f.copy_loc(i, ki);
                                new_insts.push(ki);
                                let v = f.first_result(ki);
                                consts.push((b, base, v));
                                v
                            };
                            let mut nx = x;
                            if rescale
                                && let Some(dx) = f.value_inst(x)
                                && block_of(&def_block, dx) != Some(b)
                                && let Some((y, sh)) = scaled(f, x)
                            {
                                let shl = f.make_inst(InstData::Binary { op: BinaryOp::Ishl, args: [y, sh] }, &[Type::I64]);
                                f.copy_loc(i, shl);
                                new_insts.push(shl);
                                nx = f.first_result(shl);
                            }
                            let add = f.make_inst(InstData::Binary { op: BinaryOp::Iadd, args: [kv, nx] }, &[Type::I64]);
                            f.copy_loc(i, add);
                            new_insts.push(add);
                            let v = f.first_result(add);
                            addrs.push((b, base, x, v));
                            let n = new_insts.len();
                            f.blocks[b.index()].insts.splice(at..at, new_insts);
                            def_block.resize(f.insts.len(), None);
                            k += n;
                            v
                        };
                        match f.inst_mut(i) {
                            InstData::Load { addr, offset, .. } | InstData::Store { addr, offset, .. } => {
                                *addr = na;
                                *offset = new_off;
                            }
                            _ => unreachable!(),
                        }
                        changed = true;
                        continue;
                    }
                }
            }
            if block_of(&def_block, d) == Some(b) {
                // The add is here: give it a local shift if its scaled index
                // comes from another block.
                if !rescale {
                    continue;
                }
                for slot in 0..2 {
                    let x = f.resolve(args[slot]);
                    if !big_const(f, args[1 - slot]) {
                        continue;
                    }
                    let Some(dx) = f.value_inst(x) else { continue };
                    if block_of(&def_block, dx) == Some(b) {
                        continue;
                    }
                    let Some((y, s)) = scaled(f, x) else { continue };
                    let pos = f.blocks[b.index()].insts.iter().position(|&j| j == d).unwrap();
                    let shl = f.make_inst(InstData::Binary { op: BinaryOp::Ishl, args: [y, s] }, &[Type::I64]);
                    f.copy_loc(d, shl);
                    f.blocks[b.index()].insts.insert(pos, shl);
                    def_block.resize(f.insts.len(), None);
                    def_block[shl.index()] = Some(b);
                    k += 1;
                    let ns = f.first_result(shl);
                    if let InstData::Binary { args, .. } = f.inst_mut(d) {
                        args[slot] = ns;
                    }
                    changed = true;
                    break;
                }
                continue;
            }
            // `K + x` (big `K`) or `y + c` (32-bit `c`): `(kept operand, other)`.
            let (base, x) = if big_const(f, args[0]) && !big_const(f, args[1]) {
                (args[0], args[1])
            } else if big_const(f, args[1]) && !big_const(f, args[0]) {
                (args[1], args[0])
            } else if small_const(f, args[1]) && !small_const(f, args[0]) {
                (args[0], args[1])
            } else if small_const(f, args[0]) && !small_const(f, args[1]) {
                (args[1], args[0])
            } else {
                continue;
            };
            let x = f.resolve(x);
            // `x << 1..=3` goes along, so that the copy is one address mode.
            let pos = k - 1;
            let mut nx = x;
            let mut inserted = 0;
            if let Some((y, s)) = scaled(f, x) {
                let shl = f.make_inst(InstData::Binary { op: BinaryOp::Ishl, args: [y, s] }, &[Type::I64]);
                f.copy_loc(i, shl);
                f.blocks[b.index()].insts.insert(pos, shl);
                inserted += 1;
                nx = f.first_result(shl);
            }
            let add = f.make_inst(InstData::Binary { op: BinaryOp::Iadd, args: [base, nx] }, &[Type::I64]);
            f.copy_loc(i, add);
            f.blocks[b.index()].insts.insert(pos + inserted, add);
            inserted += 1;
            k += inserted;
            def_block.resize(f.insts.len(), None);
            let na = f.first_result(add);
            match f.inst_mut(i) {
                InstData::Load { addr, .. } | InstData::Store { addr, .. } => *addr = na,
                _ => unreachable!(),
            }
            changed = true;
        }
    }
    // The adds and shifts left behind would keep their operands looking
    // shared (a shift used twice stays out of the address mode).
    if changed && anchored {
        crate::dce::dce(f);
    }
    changed
}
