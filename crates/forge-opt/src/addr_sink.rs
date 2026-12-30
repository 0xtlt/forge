//! Address sinking (x86-64): LLVM's CodeGenPrepare `optimizeMemoryInst`,
//! for the address shapes x86 folds into `[base + index*scale + disp]`.
//!
//! The x86-64 backend folds an address computation into a load or store
//! only when the computation is in the memory instruction's own block and
//! has no other use. CSE/GVN share one computation between blocks, so every
//! other use pays for the shared instructions and keeps their result live
//! in a register:
//!
//! * `K + (x << s)` with a 64-bit constant `K` that no displacement holds
//!   (the base of a fixed arena, plus a field offset instcombine folded
//!   into `K`);
//! * `base + (i << s)` with a variable base and a loop or join index;
//! * `base + (word & mask)` with a byte offset in the low bits of a loaded word;
//! * `y + c` with a 32-bit `c` (a field of an object whose address is live).
//!
//! A load or store in another block gets its own copy of the add (and of
//! the shift), which the backend folds into its address mode; the original
//! dies when nothing else uses it. A block with a call keeps the shared
//! `K + (x << s)`: one register held across the call is cheaper than `K`
//! made again after it for every access.
//!
//! The step of a loop, `n = p + c` passed back to the header as the next
//! `p`, stays shared: `n` is live until the back edge anyway, and a copy
//! made from `p` keeps `p` alive next to it, which costs a register and a
//! `mov` on every turn ([`bump`](crate::bump) moved the accesses to `n` to
//! avoid just that).
//!
//! ```text
//! block0: a = iadd k, s              block0: a = iadd k, s
//!         brif c, block1, block2  =>         brif c, block1, block2
//! block1: v = load.i64 a             block1: s' = ishl j, 3
//!                                            a' = iadd k, s'
//!                                            v = load.i64 a'
//! ```
//!
//! AArch64 has no 64-bit displacement or scaled index plus offset to fold
//! these into. For arrays at large fixed offsets, [indexed] does the
//! opposite and hoists the displacement out of the loop.
//!
//! `FORGE_NO_ADDR_SINK=1` turns the pass off.

use forge_ir::{BinaryOp, Block, Function, Inst, InstData, IntCC, Type, UnaryOp, Value, ValueDef};

use crate::PassCtx;

mod indexed;

fn disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var_os("FORGE_NO_ADDR_SINK").is_some_and(|v| v != "0"))
}

/// A constant that no 32-bit displacement holds.
fn big_const(f: &Function, v: Value) -> bool {
    matches!(f.value_inst_data(f.resolve(v)), Some(&InstData::Iconst { imm, .. }) if imm != imm as i32 as i64)
}

/// A constant that a 32-bit displacement holds.
fn small_const(f: &Function, v: Value) -> bool {
    f.iconst_value(f.resolve(v)).is_some_and(|c| c == c as i32 as i64)
}

/// `y << 1..=3` (an index scaled by 2, 4 or 8): `(y, shift)`.
fn scaled(f: &Function, v: Value) -> Option<(Value, Value)> {
    let InstData::Binary { op: BinaryOp::Ishl, args: [y, s] } = *f.value_inst_data(f.resolve(v))? else { return None };
    f.iconst_value(f.resolve(s)).is_some_and(|c| (1..=3).contains(&c)).then_some((y, s))
}

/// The adds `n = p + c` that an edge passes to the block of `p` as its next
/// `p` (through `nonnull`): the steps of loops.
fn loop_steps(f: &Function) -> Vec<Inst> {
    let mut steps = Vec::new();
    for &b in &f.layout {
        let Some(t) = f.terminator(b) else { continue };
        f.for_each_dest(t, |bc| {
            for (&arg, &param) in f.list(bc.args).iter().zip(f.block_params(bc.block)) {
                let mut n = f.resolve(arg);
                while let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(n) {
                    n = f.resolve(arg);
                }
                let Some(d) = f.value_inst(n) else { continue };
                if let InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } = *f.inst(d)
                    && ((f.resolve(x) == param && small_const(f, y)) || (f.resolve(y) == param && small_const(f, x)))
                {
                    steps.push(d);
                }
            }
        });
    }
    steps
}

/// A loaded word whose low bits are a byte offset. Keep the masked
/// value itself, including its original load, at its definition. A mask
/// wider than a signed displacement typically strips a tag from an offset.
fn masked_offset(f: &Function, v: Value) -> bool {
    let Some(&InstData::Binary { op: BinaryOp::Band, args: [a, b] }) = f.value_inst_data(f.resolve(v)) else { return false };
    [(a, b), (b, a)].into_iter().any(|(word, k)| {
        f.iconst_value(f.resolve(k)).is_some_and(|m| m > i32::MAX as i64 && (m as u64 + 1).is_power_of_two())
            && matches!(f.value_inst_data(f.resolve(word)), Some(InstData::Load { .. }))
    })
}
/// The add an address mode can hold that computes the address of the load
/// or store `i`: `(add, kept operand, other operand, avoid call blocks)`.
fn address_add(f: &Function, i: Inst) -> Option<(Inst, Value, Value, bool)> {
    let (InstData::Load { addr, .. } | InstData::Store { addr, .. }) = *f.inst(i) else { return None };
    let mut a = f.resolve(addr);
    // Many accesses can share one chain of annotations.
    for _ in 0..8 {
        let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(a) else { break };
        a = f.resolve(arg);
    }
    if f.value_type(a) != Type::I64 {
        return None;
    }
    let d = f.value_inst(a)?;
    let InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } = *f.inst(d) else { return None };
    match (big_const(f, x), big_const(f, y)) {
        (true, false) => return Some((d, x, y, true)),
        (false, true) => return Some((d, y, x, true)),
        _ => {}
    }
    match (small_const(f, x), small_const(f, y)) {
        (true, false) => Some((d, y, x, false)),
        (false, true) => Some((d, x, y, false)),
        (false, false) => {
            // A loop-carried index often stays live for the next iteration.
            // Fold the complete scale into the access without extending two
            // input live ranges across a call. Keep invariant sums shared.
            for (base, offset) in [(x, y), (y, x)] {
                if masked_offset(f, offset) {
                    return Some((d, base, offset, true));
                }
                if let Some((index, _)) = scaled(f, offset)
                    && matches!(f.value_def(f.resolve(index)), ValueDef::Param(b, _) if Some(b) != f.entry_block())
                {
                    return Some((d, base, offset, true));
                }
            }
            None
        }
        (true, true) => None,
    }
}

/// The address of a load or store in block `b` to copy: `(kept operand,
/// other operand)` of an add defined in another block. `steps`: the adds to leave alone.
fn sinkable(f: &Function, def_block: &[Option<Block>], steps: &[Inst], b: Block, call_free: bool, i: Inst) -> Option<(Value, Value)> {
    let (d, base, other, avoid_call) = address_add(f, i)?;
    if !avoid_call && steps.contains(&d) {
        return None;
    }
    ((call_free || !avoid_call) && def_block.get(d.index()).copied().flatten() != Some(b)).then_some((base, other))
}

/// Signed range established by the sole incoming branch. Either operand
/// order and either edge can establish the bound. Exclude impossible edges.
fn signed_index(f: &Function, pred: Block, b: Block) -> Option<(Value, i32, i32)> {
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(f.terminator(pred)?) else { return None };
    if pred == b || then_dest.block == else_dest.block || f.entry_block() == Some(b) {
        return None;
    }
    let &InstData::Icmp { mut cc, args: [x, y] } = f.value_inst_data(f.resolve(cond))? else { return None };
    if then_dest.block != b {
        cc = cc.inverse();
    }
    let (mut x, mut y) = (f.resolve(x), f.resolve(y));
    if f.value_type(x) != Type::I32 {
        return None;
    }
    if f.iconst_value(x).is_some() {
        std::mem::swap(&mut x, &mut y);
        cc = cc.swap();
    }
    let k = f.iconst_value(y)? as i32;
    let (lo, hi) = match cc {
        IntCC::Slt => (i32::MIN, k.checked_sub(1)?),
        IntCC::Sle => (i32::MIN, k),
        IntCC::Sgt => (k.checked_add(1)?, i32::MAX),
        IntCC::Sge => (k, i32::MAX),
        _ => return None,
    };
    Some((x, lo, hi))
}

/// Group addresses of the form base + sext.i64(index + k) in a guarded
/// block. Move k into the memory displacement only when the i32 sum cannot
/// wrap on this edge. The accesses keep their order and flags.
fn guarded_offsets(f: &mut Function) -> bool {
    let mut info = None;
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let exts = f.block_insts(b).iter().filter(|&&i| {
            matches!(f.inst(i), InstData::Unary { op: UnaryOp::Sext, ty: Type::I64, .. })
        });
        if exts.take(3).count() < 3 {
            continue;
        }
        let (a, defs, uses) = info.get_or_insert_with(|| {
            (crate::util::analyses(f), crate::util::inst_blocks(f), crate::util::use_counts(f))
        });
        let &[pred] = a.cfg.preds(b) else { continue };
        let Some((index, lo, hi)) = signed_index(f, pred, b) else { continue };
        let mut accesses = smallvec::SmallVec::<[(Inst, Inst, usize, i32); 8]>::new();
        for &i in f.block_insts(b) {
            let (InstData::Load { addr, offset, .. } | InstData::Store { addr, offset, .. }) = *f.inst(i) else {
                continue;
            };
            let addr = f.resolve(addr);
            let Some(add) = f.value_inst(addr) else { continue };
            if uses[addr.index()] != 1 || defs[add.index()] != b {
                continue;
            }
            let InstData::Binary { op: BinaryOp::Iadd, args } = *f.inst(add) else { continue };
            for (j, v) in args.into_iter().enumerate() {
                let Some(&InstData::Unary { op: UnaryOp::Sext, ty: Type::I64, arg }) = f.value_inst_data(f.resolve(v)) else {
                    continue;
                };
                let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) = f.value_inst_data(f.resolve(arg)) else {
                    continue;
                };
                let c = if f.resolve(x) == index { y } else if f.resolve(y) == index { x } else { continue };
                let Some(k) = f.iconst_value(f.resolve(c)) else { continue };
                let k = k as i32;
                if lo.checked_add(k).is_none() || hi.checked_add(k).is_none() {
                    continue;
                }
                let Some(disp) = offset.checked_add(k) else { continue };
                accesses.push((i, add, j, disp));
                break;
            }
        }
        if accesses.len() < 3 {
            continue;
        }
        let (ext, wide) = crate::util::make1(f, InstData::Unary { op: UnaryOp::Sext, ty: Type::I64, arg: index }, Type::I64);
        f.copy_loc(accesses[0].1, ext);
        f.blocks[b.index()].insts.insert(0, ext);
        for (i, add, j, disp) in accesses {
            let InstData::Binary { args, .. } = f.inst_mut(add) else { unreachable!() };
            args[j] = wide;
            let (InstData::Load { offset, .. } | InstData::Store { offset, .. }) = f.inst_mut(i) else { unreachable!() };
            *offset = disp;
        }
        changed = true;
    }
    changed
}

pub(crate) fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if cx.decls.aarch64 && cx.level >= crate::OptLevel::O2 && !disabled() {
        return indexed::run(f);
    }
    if !cx.decls.x86_64 || disabled() {
        return false;
    }
    // Filled for the first such address: most functions have none left.
    let mut def_block: Vec<Option<Block>> = Vec::new();
    let mut steps: Vec<Inst> = Vec::new();
    let mut changed = cx.level >= crate::OptLevel::O2 && guarded_offsets(f);
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        if !f.block_insts(b).iter().any(|&i| address_add(f, i).is_some()) {
            continue;
        }
        if def_block.is_empty() {
            def_block.resize(f.insts.len(), None);
            for (b, i) in f.layout_insts() {
                def_block[i.index()] = Some(b);
            }
            steps = loop_steps(f);
        }
        let call_free = !f.block_insts(b).iter().any(|&i| f.inst(i).is_call() || matches!(f.inst(i), InstData::Invoke { .. }));
        if !f.block_insts(b).iter().any(|&i| sinkable(f, &def_block, &steps, b, call_free, i).is_some()) {
            continue;
        }
        let old = std::mem::take(&mut f.blocks[b.index()].insts);
        let mut insts = Vec::with_capacity(old.len() + 4);
        for i in old {
            if let Some((base, x)) = sinkable(f, &def_block, &steps, b, call_free, i) {
                let x = f.resolve(x);
                // `x << 1..=3` goes along, so that the copy is one address mode.
                let nx = match scaled(f, x) {
                    Some((y, s)) => {
                        let shl = f.make_inst(InstData::Binary { op: BinaryOp::Ishl, args: [y, s] }, &[Type::I64]);
                        f.copy_loc(i, shl);
                        insts.push(shl);
                        f.first_result(shl)
                    }
                    None => x,
                };
                let add = f.make_inst(InstData::Binary { op: BinaryOp::Iadd, args: [base, nx] }, &[Type::I64]);
                f.copy_loc(i, add);
                insts.push(add);
                let na = f.first_result(add);
                let (InstData::Load { addr, .. } | InstData::Store { addr, .. }) = f.inst_mut(i) else { unreachable!() };
                *addr = na;
                changed = true;
            }
            insts.push(i);
        }
        f.blocks[b.index()].insts = insts;
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OptLevel;
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::{Module, parse::parse_module, verify::verify_module};

    fn sink(src: &str, x86_64: bool) -> (Module, Module, bool) {
        let before = parse_module(src).unwrap();
        verify_module(&before).unwrap();
        let mut m = before.clone();
        m.decls.x86_64 = x86_64;
        let f = m.bodies.iter_mut().flatten().next().unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
        let changed = run(f, &cx);
        verify_module(&m).unwrap();
        (before, m, changed)
    }

    /// Whether every load and store address is defined in the access's block.
    fn local_addresses(m: &Module) -> bool {
        let f = m.bodies.iter().flatten().next().unwrap();
        f.layout.iter().all(|&b| {
            f.block_insts(b).iter().all(|&i| match *f.inst(i) {
                InstData::Load { addr, .. } | InstData::Store { addr, .. } => {
                    f.value_inst(f.resolve(addr)).is_some_and(|d| f.block_insts(b).contains(&d))
                }
                _ => true,
            })
        })
    }

    const ARENA: &str = r#"
func @f(i64, i8) -> i64 export {
block0(j: i64, c: i8):
  k = iconst.i64 70373039144968
  sh = iconst.i64 3
  s = ishl j, sh
  a = iadd k, s
  brif c, block1, block2
block1:
  v = load.i64 a
  return v
block2:
  w = load.i64 a+8
  return w
}
"#;

    #[test]
    fn arena_address_and_its_shift_are_copied_next_to_each_access() {
        let (_, m, changed) = sink(ARENA, true);
        assert!(changed);
        assert!(local_addresses(&m), "{m}");
        let f = m.bodies.iter().flatten().next().unwrap();
        for &b in &f.layout[1..] {
            let ops: Vec<_> = f.block_insts(b).iter().map(|&i| *f.inst(i)).collect();
            assert!(matches!(ops[0], InstData::Binary { op: BinaryOp::Ishl, .. }), "{m}");
            assert!(matches!(ops[1], InstData::Binary { op: BinaryOp::Iadd, .. }), "{m}");
        }
    }

    #[test]
    fn not_on_aarch64() {
        let (before, m, changed) = sink(ARENA, false);
        assert!(!changed);
        assert_eq!(before.to_string(), m.to_string());
    }

    #[test]
    fn arena_address_stays_shared_into_a_block_with_a_call() {
        let src = format!("decl @g() import\n{}", ARENA.replace("block1:\n  v = load.i64 a\n", "block1:\n  call @g()\n  v = load.i64 a\n"));
        let (_, m, changed) = sink(&src, true);
        assert!(changed);
        let f = m.bodies.iter().flatten().next().unwrap();
        let [b1, b2] = [f.layout[1], f.layout[2]];
        assert_eq!(f.block_insts(b1).len(), 3, "{m}");
        assert_eq!(f.block_insts(b2).len(), 4, "{m}");
    }

    #[test]
    fn local_and_unfoldable_addresses_stay() {
        // Already in the block, or an add of two variables.
        for src in [
            ARENA.replace("  brif c, block1, block2\nblock1:\n  v = load.i64 a\n", "  v = load.i64 a\n  brif c, block1, block2\nblock1:\n"),
            ARENA.replace("a = iadd k, s", "a = iadd j, s"),
        ] {
            let src = src.replace("block2:\n  w = load.i64 a+8\n  return w", "block2:\n  return j");
            let (before, m, changed) = sink(&src, true);
            assert!(!changed, "{m}");
            assert_eq!(before.to_string(), m.to_string());
        }
    }

    #[test]
    fn loop_step_stays_shared_with_the_access_after_it() {
        // `for x in v { if *x < 0 { *x = 0 } }`: the store goes through the
        // advanced pointer, so that `p` ends where `n` begins.
        let src = r#"
func @f(i64, i64) export {
block0(s: i64, e: i64):
  jump block1(s)
block1(p: i64):
  done = icmp eq e, p
  brif done, block4, block2
block2:
  four = iconst.i64 4
  n = iadd p, four
  x = load.i32 n-4
  zero = iconst.i32 0
  neg = icmp slt x, zero
  brif neg, block3, block1(n)
block3:
  store zero, n-4
  jump block1(n)
block4:
  return
}
"#;
        let (before, m, changed) = sink(src, true);
        assert!(!changed, "{m}");
        assert_eq!(before.to_string(), m.to_string());
    }

    #[test]
    fn masked_offsets_keep_the_original_word_across_aliased_stores() {
        let src = r#"
func @f(i64, i8) -> i64 export {
  ss0 = slot 48 align 8
block0(x: i64, c: i8):
  p = stack_addr ss0
  store x, p
  raw = load.i64 p
  k = iconst.i64 4294967295
  offset = band raw, k
  a = iadd p, offset
  store x, a+8
  step = iconst.i64 8
  store step, p
  brif c, block1, block2
block1:
  store step, a+8
  jump block2
block2:
  r = load.i64 a+8
  return r
}
"#;
        for bits in [32, 56, 63] {
            let mask = (1u64 << bits) - 1;
            for and in ["band raw, k", "band k, raw"] {
                for add in ["iadd p, offset", "iadd offset, p"] {
                    let src = src.replace("4294967295", &mask.to_string()).replace("band raw, k", and).replace("iadd p, offset", add);
                    let (before, m, changed) = sink(&src, true);
                    assert!(changed && local_addresses(&m), "{m}");
                    let id = before.decls.func_by_name("f").unwrap();
                    for x in [0, 8, 24, !mask, !mask | 16] {
                        for c in [0, -1] {
                            let args = [Val::u64(x), Val::i8(c)];
                            check_refines(&run_outcome(&before, id, &args, 1000), &run_outcome(&m, id, &args, 1000)).unwrap();
                        }
                    }
                }
            }
        }
        for rejected in [
            src.replace("4294967295", "2147483647"),
            src.replace("4294967295", "4294967293"),
            src.replace("4294967295", "-1"),
            src.replace("band raw, k", "band x, k"),
            format!("decl @g() import\n{}", src.replace("block1:\n", "block1:\n  call @g()\n").replace("block2:\n", "block2:\n  call @g()\n")),
        ] {
            assert!(!sink(&rejected, true).2, "{rejected}");
        }
        assert!(!sink(src, false).2);
    }

    #[test]
    fn scaled_join_indices_keep_displacements_and_original_memory_order() {
        let src = r#"
func @f(i64, i8) -> i64 export {
  ss0 = slot 64 align 8
block0(x: i64, c: i8):
  p = stack_addr ss0
  jump block1(x)
block1(i: i64):
  k = iconst.i64 3
  s = ishl i, k
  a = iadd s, p
  store x, a
  store k, a+8
  brif c, block2, block3
block2:
  store k, a
  jump block3
block3:
  v = load.i64 a
  w = load.i64 a+8
  r = iadd v, w
  return r
}
"#;
        for scale in 1..=3 {
            for add in ["iadd s, p", "iadd p, s"] {
                let src = src.replace("iconst.i64 3", &format!("iconst.i64 {scale}")).replace("iadd s, p", add);
                let (before, m, changed) = sink(&src, true);
                assert!(changed && local_addresses(&m), "{m}");
                let id = before.decls.func_by_name("f").unwrap();
                for x in [0u64, 4, 1 << 63, (1 << 63) + 4] {
                    for c in [0i8, -1] {
                        let args = [Val::u64(x), Val::i8(c)];
                        check_refines(&run_outcome(&before, id, &args, 1000), &run_outcome(&m, id, &args, 1000)).unwrap();
                    }
                }
            }
        }
        for src in [
            src.replace("ishl i, k", "ishl x, k"),
            src.replace("iconst.i64 3", "iconst.i64 4"),
            format!("decl @g() import\n{}", src.replace("block2:\n", "block2:\n  call @g()\n").replace("block3:\n", "block3:\n  call @g()\n")),
        ] {
            let (_, m, changed) = sink(&src, true);
            assert!(!changed, "{m}");
        }
    }

    #[test]
    fn signed_offsets_require_a_guard_no_wrap_and_private_addresses() {
        let src = r#"
func @f(i32, i64) -> i8 export {
  ss0 = slot 32 align 8
block0(i: i32, word: i64):
  base = stack_addr ss0
  store word, base
  store word, base+8
  store word, base+16
  store word, base+24
  p = stack_addr ss0+16
  byte = iconst.i8 42
  zero = iconst.i32 0
  ok = icmp sgt i, zero
  brif ok, block1, block2
block1:
  a = iconst.i32 -1
  b = iconst.i32 -2
  c = iconst.i32 -3
  ia = iadd i, a
  ib = iadd b, i
  ic = iadd i, c
  x = sext.i64 ia
  y = sext.i64 ib
  z = sext.i64 ic
  px = iadd x, p
  py = iadd p, y
  pz = iadd p, z
  v = load.i8 volatile px
  store volatile byte, py+1
  w = load.i8 volatile pz+2
  r = bxor v, w
  return r
block2:
  return byte
}"#;
        let plus = src.replace("sgt i", "sle i").replace("iconst.i32 -", "iconst.i32 ")
            .replace("py+1", "py-1").replace("pz+2", "pz-2");
        for (input, disp) in [
            (src.to_owned(), -1),
            (src.replace("sgt i, zero", "slt zero, i"), -1),
            (src.replace("sgt i", "sle i").replace("block1, block2", "block2, block1"), -1),
            (plus.clone(), 1),
        ] {
            let (before, m, changed) = sink(&input, true);
            assert!(changed, "{m}");
            let id = before.decls.func_by_name("f").unwrap();
            let f = m.body(id).unwrap();
            let offsets: Vec<_> = f.layout_insts().filter_map(|(_, inst)| match *f.inst(inst) {
                InstData::Load { flags, offset, .. } | InstData::Store { flags, offset, .. }
                    if flags.contains(forge_ir::MemFlags::VOLATILE) => Some(offset),
                _ => None,
            }).collect();
            assert_eq!(offsets, [disp; 3], "{m}");
            for i in -12..=12 {
                let args = [Val::i32(i), Val::u64(0xfedcba9876543210)];
                check_refines(&run_outcome(&before, id, &args, 1000), &run_outcome(&m, id, &args, 1000)).unwrap();
            }
        }
        for input in [
            src.replace("sgt i", "ugt i"),
            src.replace("iconst.i32 0", "iconst.i32 -2147483648"),
            plus.replace("iconst.i32 0", "iconst.i32 2147483647"),
            src.replace("block1, block2", "block1, block1"),
            src.replace("volatile px", "volatile px-2147483648"),
            src.replace("v = load", "extra = iadd p, px\n  v = load"),
            src.replace("sext.i64 ia", "uext.i64 ia"),
        ] {
            let (_, m, changed) = sink(&input, true);
            assert!(!changed, "{m}");
        }
    }

    #[test]
    fn field_address_is_copied_into_each_block() {
        let src = r#"
func @f(i64, i8) -> i64 export {
  ss0 = slot 32 align 8
block0(x: i64, c: i8):
  p = stack_addr ss0
  sixteen = iconst.i64 16
  q = iadd p, sixteen
  store x, q
  store x, q+8
  brif c, block1, block2
block1:
  y = load.i64 q
  one = iconst.i64 1
  z = iadd y, one
  store z, q+8
  jump block2
block2:
  r = load.i64 q
  s = load.i64 q+8
  t = iadd r, s
  return t
}
"#;
        let (before, m, changed) = sink(src, true);
        assert!(changed);
        assert!(local_addresses(&m), "{m}");
        let id = before.decls.func_by_name("f").unwrap();
        for x in [0u64, 5, u64::MAX] {
            for c in [0u8, 1] {
                let args = [Val::u64(x), Val::i8(c as i8)];
                check_refines(&run_outcome(&before, id, &args, 1000), &run_outcome(&m, id, &args, 1000)).unwrap_or_else(|e| panic!("{x} {c}: {e}\n{m}"));
            }
        }
    }
}
