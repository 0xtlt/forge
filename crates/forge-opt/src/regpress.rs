//! Intra-block GPR register-pressure sinker for pure instructions (`regpress`).
//!
//! Run from [`crate::fsched::run`] at O2+ to sink pure single-result GPR
//! computations down to their first in-block consumer when simultaneous live
//! GPRs exceed the target budget (`13` on x86-64, `26` on AArch64).
//!
//! # Soundness invariants
//!
//! 1. Only `is_pure()` single-result ops move; loads, stores, calls, atomics,
//!    fences, traps, and landing pads stay anchored (memory/effect order unchanged).
//! 2. Moves only downward within a block, before every user (SSA dominance holds),
//!    never past `end_insert_pos(b)` or across a write/call/sync/trap barrier.
//! 3. Pure permutation of existing instructions (`f.locs` untouched); committed
//!    only when the re-evaluated peak strictly decreases (`new_peak < old_peak`).

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;

const MAX_INSTS: usize = 2000;
const NONE: u32 = u32::MAX;

#[derive(Default)]
struct RegpressScratch {
    total_uses: Vec<u32>,
    val_idx: Vec<u32>,
    touched_vals: Vec<u32>,
    val_def_pos: Vec<u32>,
    val_local_uses: Vec<u32>,
    val_tail_uses: Vec<u32>,
    val_last_use: Vec<u32>,
    val_max_key: Vec<(u32, u32)>,
    val_user_head: Vec<u32>,
    user_slot: Vec<u32>,
    user_next: Vec<u32>,
    defs_at: Vec<u32>,
    kills_at: Vec<u32>,
    dead_defs_at: Vec<u32>,
    barrier_prefix: Vec<u32>,
    anchor: Vec<u32>,
    group_count: Vec<u32>,
    group_off: Vec<u32>,
    candidate: Vec<Inst>,
}

impl RegpressScratch {
    #[inline]
    fn intern(&mut self, v: Value) -> u32 {
        let vi = v.index();
        let existing = self.val_idx[vi];
        if existing != NONE {
            return existing;
        }
        let lv = self.touched_vals.len() as u32;
        self.val_idx[vi] = lv;
        self.touched_vals.push(v.0);
        self.val_def_pos.push(NONE);
        self.val_local_uses.push(0);
        self.val_tail_uses.push(0);
        self.val_last_use.push(NONE);
        self.val_max_key.push((0, 0));
        self.val_user_head.push(NONE);
        lv
    }

    fn clear_block(&mut self) {
        for &vi in &self.touched_vals {
            self.val_idx[vi as usize] = NONE;
        }
        self.touched_vals.clear();
        self.val_def_pos.clear();
        self.val_local_uses.clear();
        self.val_tail_uses.clear();
        self.val_last_use.clear();
        self.val_max_key.clear();
        self.val_user_head.clear();
        self.user_slot.clear();
        self.user_next.clear();
    }

    #[inline]
    fn add_user(&mut self, lv: u32, slot: u32) {
        let head = self.val_user_head[lv as usize];
        if head == NONE || self.user_slot[head as usize] != slot {
            let edge = self.user_slot.len() as u32;
            self.user_slot.push(slot);
            self.user_next.push(head);
            self.val_user_head[lv as usize] = edge;
        }
    }
}

thread_local! {
    static REGPRESS_SCRATCH: crate::util::ScratchPool<RegpressScratch> = crate::util::ScratchPool::default();
}

/// Allocatable GPR budget for the current target (`None` disables the pass).
#[inline]
fn gpr_budget(decls: &ModuleDecls) -> Option<usize> {
    if decls.x86_64 {
        Some(13)
    } else if decls.aarch64 {
        Some(26)
    } else {
        None
    }
}

#[inline]
fn resolve(f: &Function, resolved: bool, v: Value) -> Value {
    if resolved { v } else { f.resolve(v) }
}

/// True for values that backends rematerialize instead of occupying a live GPR
/// across a region.
#[inline]
fn is_remat_val(f: &Function, v: Value) -> bool {
    matches!(
        f.value_inst_data(v),
        Some(
            InstData::Iconst { .. }
                | InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::SymbolAddr { .. }
                | InstData::StackAddr { .. }
                | InstData::TlsAddr { .. }
        )
    )
}

#[inline]
fn is_gpr_ty(ty: Type) -> bool {
    ty.is_int() && ty.bits() <= 64
}

#[inline]
fn is_counted_gpr(f: &Function, v: Value) -> bool {
    is_gpr_ty(f.value_type(v)) && !is_remat_val(f, v)
}

/// Pure single-result instruction kinds eligible for pressure-driven sinking.
#[inline]
fn is_movable_op(d: &InstData) -> bool {
    d.is_pure()
        && !matches!(
            d,
            InstData::Iconst { .. }
                | InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::SymbolAddr { .. }
                | InstData::StackAddr { .. }
                | InstData::TlsAddr { .. }
                | InstData::VariadicStart
                | InstData::Unary { op: UnaryOp::NonNull, .. }
        )
}

/// Barrier matching x86-64 load-fusion epochs (`lower.rs`): writes (except `Lifetime`), calls, syncs, traps.
#[inline]
fn is_barrier(d: &InstData) -> bool {
    (d.writes_memory() && !matches!(d, InstData::Lifetime { .. }))
        || d.is_call()
        || d.is_sync_barrier()
        || matches!(d, InstData::Trap { .. })
}

fn compute_use_counts(f: &Function, resolved: bool, out: &mut Vec<u32>) {
    out.clear();
    out.resize(f.values.len(), 0);
    for (_, inst) in f.layout_insts() {
        f.for_each_arg(inst, |v| {
            out[resolve(f, resolved, v).index()] += 1;
        });
    }
}

/// Step 2: O(n) peak simultaneous live GPR estimate across `order` (with
/// fixed `tail` instructions following `order`).
fn estimate_peak(
    f: &Function,
    order: &[Inst],
    tail: &[Inst],
    resolved: bool,
    sc: &mut RegpressScratch,
) -> usize {
    let n = order.len();
    sc.defs_at.clear();
    sc.defs_at.resize(n, 0);
    sc.kills_at.clear();
    sc.kills_at.resize(n, 0);
    sc.dead_defs_at.clear();
    sc.dead_defs_at.resize(n, 0);

    for (pos, &inst) in order.iter().enumerate() {
        for r in f.inst_results(inst) {
            if is_counted_gpr(f, r) {
                let lv = sc.intern(r) as usize;
                sc.val_def_pos[lv] = pos as u32;
                sc.defs_at[pos] += 1;
            }
        }
        f.for_each_arg(inst, |v| {
            let v = resolve(f, resolved, v);
            if is_counted_gpr(f, v) {
                let lv = sc.intern(v) as usize;
                sc.val_local_uses[lv] += 1;
                sc.val_last_use[lv] = pos as u32;
            }
        });
    }

    for &inst in tail {
        f.for_each_arg(inst, |v| {
            let v = resolve(f, resolved, v);
            if is_counted_gpr(f, v) {
                if f.value_inst(v).is_some_and(|di| tail.contains(&di)) {
                    return;
                }
                let lv = sc.intern(v) as usize;
                sc.val_tail_uses[lv] += 1;
            }
        });
    }

    let mut init_live = 0usize;
    for lv in 0..sc.touched_vals.len() {
        let vi = sc.touched_vals[lv] as usize;
        let def_pos = sc.val_def_pos[lv];
        let local_u = sc.val_local_uses[lv];
        let live_past_n = sc.total_uses[vi] > local_u;
        if def_pos == NONE {
            init_live += 1;
            if !live_past_n {
                let lu = sc.val_last_use[lv];
                debug_assert_ne!(lu, NONE);
                sc.kills_at[lu as usize] += 1;
            }
        } else if !live_past_n {
            if local_u == 0 {
                sc.dead_defs_at[def_pos as usize] += 1;
            } else {
                let lu = sc.val_last_use[lv];
                debug_assert_ne!(lu, NONE);
                sc.kills_at[lu as usize] += 1;
            }
        }
    }

    let mut live = init_live;
    let mut peak = live;
    for pos in 0..n {
        live -= sc.kills_at[pos] as usize;
        live += sc.defs_at[pos] as usize;
        if live > peak {
            peak = live;
        }
        live -= sc.dead_defs_at[pos] as usize;
    }

    sc.clear_block();
    peak
}

/// Runs the GPR register-pressure sinker on every qualifying block of `f`.
pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let Some(budget) = gpr_budget(cx.decls) else {
        return false;
    };
    let resolved = !f.has_aliases();
    let mut sc = crate::util::ScratchPool::take(&REGPRESS_SCRATCH, |sc| {
        sc.total_uses.capacity() <= 1 << 16
            && sc.val_idx.capacity() <= 1 << 16
            && sc.touched_vals.capacity() <= 1 << 14
            && sc.user_slot.capacity() <= 1 << 15
            && sc.candidate.capacity() <= 1 << 12
    });
    let mut have_uses = false;
    let mut changed = false;

    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let n = f.end_insert_pos(b);

        // Step 1: O(1) size prefilter, then skip landing-pad and FP-expensive blocks.
        if n < budget + 2 || n > MAX_INSTS {
            continue;
        }
        {
            let orig = f.block_insts(b);
            if orig.iter().any(|&i| matches!(f.inst(i), InstData::LandingPad)) {
                continue;
            }
            if orig.iter().filter(|&&i| crate::fsched::expensive(f.inst(i))).count() >= 2 {
                continue;
            }
        }

        if !have_uses {
            compute_use_counts(f, resolved, &mut sc.total_uses);
            if sc.val_idx.len() < f.values.len() {
                sc.val_idx.resize(f.values.len(), NONE);
            }
            have_uses = true;
        }

        // Step 2: O(n) GPR peak pressure estimate; stop immediately if within budget.
        let old_peak = {
            let orig = f.block_insts(b);
            estimate_peak(f, &orig[..n], &orig[n..], resolved, &mut sc)
        };
        if old_peak <= budget {
            continue;
        }

        // Step 3: Populate block use lists, barriers, and max-user keys, then run
        // the reverse anchor pass over `0..n`.
        let any_moved = {
            let orig = f.block_insts(b);
            let slice = &orig[..n];
            let tail = &orig[n..];

            sc.barrier_prefix.clear();
            sc.barrier_prefix.reserve(n + 1);
            sc.barrier_prefix.push(0);
            let mut bcount = 0u32;

            for (pos, &inst) in slice.iter().enumerate() {
                if is_barrier(f.inst(inst)) {
                    bcount += 1;
                }
                sc.barrier_prefix.push(bcount);

                for r in f.inst_results(inst) {
                    if !is_remat_val(f, r) {
                        let lv = sc.intern(r) as usize;
                        sc.val_def_pos[lv] = pos as u32;
                    }
                }
                f.for_each_arg(inst, |v| {
                    let v = resolve(f, resolved, v);
                    if !is_remat_val(f, v) {
                        let lv = sc.intern(v);
                        sc.val_local_uses[lv as usize] += 1;
                        sc.val_last_use[lv as usize] = pos as u32;
                        sc.add_user(lv, pos as u32);
                    }
                });
            }

            for &inst in tail {
                f.for_each_arg(inst, |v| {
                    let v = resolve(f, resolved, v);
                    if !is_remat_val(f, v) {
                        if f.value_inst(v).is_some_and(|di| tail.contains(&di)) {
                            return;
                        }
                        let lv = sc.intern(v);
                        sc.val_tail_uses[lv as usize] += 1;
                        sc.add_user(lv, n as u32);
                    }
                });
            }

            // Initialize each value's maximum user key `(anchor, orig_idx)`.
            // Local defs used outside block `b` must be live-out by SSA dominance,
            // so they never die inside `0..n`. External values only count in-block
            // users (including `tail` at `(n, n)`), conservatively treating them as
            // dying at their last in-block use when not used in `tail`.
            for lv in 0..sc.touched_vals.len() {
                let vi = sc.touched_vals[lv] as usize;
                let def_pos = sc.val_def_pos[lv];
                let local_u = sc.val_local_uses[lv];
                let tail_u = sc.val_tail_uses[lv];
                sc.val_max_key[lv] = if def_pos != NONE && sc.total_uses[vi] > local_u + tail_u {
                    (n as u32 + 1, 0)
                } else if tail_u > 0 {
                    (n as u32, n as u32)
                } else if sc.val_last_use[lv] != NONE {
                    let lu = sc.val_last_use[lv];
                    (lu, lu)
                } else {
                    (0, 0)
                };
            }

            sc.anchor.clear();
            sc.anchor.extend(0..n as u32);

            let mut moved = false;
            let mut ops: SmallVec<[u32; 4]> = SmallVec::new();

            for k in (0..n).rev() {
                let inst = slice[k];
                if f.num_results(inst) != 1 {
                    continue;
                }
                let r = f.first_result(inst);
                if !is_gpr_ty(f.value_type(r)) || !is_movable_op(f.inst(inst)) {
                    continue;
                }
                let lv_r = sc.val_idx[r.index()];
                if lv_r == NONE {
                    continue;
                }
                let tot = sc.total_uses[r.index()];
                if tot == 0 || tot != sc.val_local_uses[lv_r as usize] + sc.val_tail_uses[lv_r as usize] {
                    continue;
                }

                // Target: first user by key `(anchor[u], u)`. Every user `u > k`
                // is already decided.
                let mut edge = sc.val_user_head[lv_r as usize];
                if edge == NONE {
                    continue;
                }
                let mut best_key = (u32::MAX, u32::MAX);
                while edge != NONE {
                    let u = sc.user_slot[edge as usize];
                    let a_u = if (u as usize) < n { sc.anchor[u as usize] } else { n as u32 };
                    let key = (a_u, u);
                    if key < best_key {
                        best_key = key;
                    }
                    edge = sc.user_next[edge as usize];
                }
                let target_anchor = best_key.0 as usize;
                debug_assert!(target_anchor > k && target_anchor <= n);

                // No barrier between `k + 1` and `target_anchor` (exclusive of `target_anchor`).
                if sc.barrier_prefix[target_anchor] != sc.barrier_prefix[k + 1] {
                    continue;
                }

                // Pressure delta `delta = dies - 1 <= 0` <=> `dies <= 1`.
                let new_key = (target_anchor as u32, k as u32);
                ops.clear();
                f.for_each_arg(inst, |v| {
                    let v = resolve(f, resolved, v);
                    if !is_remat_val(f, v) {
                        let lv = sc.val_idx[v.index()];
                        if lv != NONE && !ops.contains(&lv) {
                            ops.push(lv);
                        }
                    }
                });

                let mut dies = 0usize;
                for &lv in &ops {
                    if sc.val_max_key[lv as usize] <= new_key {
                        dies += 1;
                    }
                }
                if dies > 1 {
                    continue;
                }

                sc.anchor[k] = target_anchor as u32;
                moved = true;
                for &lv in &ops {
                    let slot = &mut sc.val_max_key[lv as usize];
                    if new_key > *slot {
                        *slot = new_key;
                    }
                }
            }

            sc.clear_block();
            moved
        };

        if !any_moved {
            continue;
        }

        // Step 4: O(n) counting sort rebuild into `sc.candidate`.
        let sc_ref = &mut *sc;
        sc_ref.group_count.clear();
        sc_ref.group_count.resize(n + 1, 0);
        for &a in &sc_ref.anchor[..n] {
            sc_ref.group_count[a as usize] += 1;
        }
        sc.group_off.clear();
        sc.group_off.resize(n + 1, 0);
        let mut off = 0u32;
        for g in 0..=n {
            sc.group_off[g] = off;
            off += sc.group_count[g];
        }
        debug_assert_eq!(off as usize, n);

        let mut cand = std::mem::take(&mut sc.candidate);
        cand.clear();
        cand.resize(n, Inst::new(0));
        {
            let orig = f.block_insts(b);
            for (k, &inst) in orig[..n].iter().enumerate() {
                let g = sc.anchor[k] as usize;
                let dst = sc.group_off[g] as usize;
                cand[dst] = inst;
                sc.group_off[g] = (dst + 1) as u32;
            }
        }

        // Step 5: Re-evaluate peak on `cand` and commit only on strict improvement.
        let new_peak = {
            let tail = &f.block_insts(b)[n..];
            estimate_peak(f, &cand, tail, resolved, &mut sc)
        };
        if new_peak < old_peak {
            f.blocks[b.index()].insts[..n].copy_from_slice(&cand);
            changed = true;
        }
        sc.candidate = cand;
    }

    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{body, check_buf_kernel, fill_bytes, parse, text};
    use forge_interp::Val;

    fn run_fsched_x64(src: &str) -> Module {
        let mut m = parse(src);
        m.decls.x86_64 = true;
        let id = m.decls.func_by_name("f").unwrap();
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_pass("fsched", m.bodies[id.index()].as_mut().unwrap(), &cx);
        forge_ir::verify::verify_module(&m).unwrap();
        m
    }

    fn peak_of_block(f: &Function, b: Block) -> usize {
        let n = f.end_insert_pos(b);
        let orig = f.block_insts(b);
        let resolved = !f.has_aliases();
        let mut sc = RegpressScratch::default();
        compute_use_counts(f, resolved, &mut sc.total_uses);
        sc.val_idx.resize(f.values.len(), NONE);
        estimate_peak(f, &orig[..n], &orig[n..], resolved, &mut sc)
    }

    /// Slicing-by-16 CRC32C-like block with 16 early byte extractions before 16 table loads.
    fn crc_slicing16_ir() -> String {
        let mut tbl_bytes = String::new();
        let mut state = 0x1234_5678u32;
        for _ in 0..(16 * 256) {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            for b in state.to_le_bytes() {
                tbl_bytes.push_str(&format!("\\{b:02x}"));
            }
        }
        let mut s = format!(
            "data @table local rodata align 4 = \"{tbl_bytes}\"\n\
             func @f(i64, i32) -> i32 export {{\n\
             block0(ptr: i64, crc: i32):\n\
               tbl = symbol_addr @table\n  c2 = iconst.i64 2\n\
               s8 = iconst.i32 8\n  s16 = iconst.i32 16\n  s24 = iconst.i32 24\n\
               w0 = load.i32 notrap ptr\n  w1 = load.i32 notrap ptr+4\n\
               w2 = load.i32 notrap ptr+8\n  w3 = load.i32 notrap ptr+12\n\
               a = bxor w0, crc\n  b0 = bswap.i32 a\n  b1 = bswap.i32 w1\n\
               b2 = bswap.i32 w2\n  b3 = bswap.i32 w3\n"
        );
        for w in 0..4 {
            s.push_str(&format!("  sh{w}_1 = ushr b{w}, s8\n  sh{w}_2 = ushr b{w}, s16\n  sh{w}_3 = ushr b{w}, s24\n"));
        }
        for w in 0..4 {
            s.push_str(&format!("  t{w}_0 = trunc.i8 b{w}\n  t{w}_1 = trunc.i8 sh{w}_1\n  t{w}_2 = trunc.i8 sh{w}_2\n  t{w}_3 = trunc.i8 sh{w}_3\n"));
        }
        let mut prev_acc: Option<String> = None;
        for (row, (w, k)) in (0..4).rev().flat_map(|w| (0..4).map(move |k| (w, k))).enumerate() {
            let off = if row == 0 { String::new() } else { format!("+{}", row * 1024) };
            s.push_str(&format!(
                "  u{row} = uext.i64 t{w}_{k}\n  idx{row} = ishl u{row}, c2\n  addr{row} = iadd tbl, idx{row}\n  v{row} = load.i32 notrap addr{row}{off}\n"
            ));
            prev_acc = Some(match prev_acc {
                Some(acc) => {
                    s.push_str(&format!("  acc{row} = bxor {acc}, v{row}\n"));
                    format!("acc{row}")
                }
                None => format!("v{row}"),
            });
        }
        s.push_str(&format!("  return {}\n}}\n", prev_acc.unwrap()));
        s
    }

    #[test]
    fn crc_slicing16_drops_peak_below_budget_and_refines() {
        let src = crc_slicing16_ir();
        let orig = parse(&src);
        let after = run_fsched_x64(&src);
        let (f_orig, f_after) = (body(&orig, "f"), body(&after, "f"));
        let peak_before = peak_of_block(f_orig, f_orig.layout[0]);
        let peak_after = peak_of_block(f_after, f_after.layout[0]);
        assert!(peak_before > 13 && peak_after < 13, "peak {peak_before} -> {peak_after}");

        let insts = f_after.block_insts(f_after.layout[0]);
        let mut ushr_count = 0usize;
        for (pos, &inst) in insts.iter().enumerate() {
            if matches!(f_after.inst(inst), InstData::Binary { op: BinaryOp::Ushr, .. }) {
                ushr_count += 1;
                let r_ushr = f_after.first_result(inst);
                let next = insts[pos + 1];
                assert!(matches!(f_after.inst(next), InstData::Unary { op: UnaryOp::Trunc, arg, .. } if f_after.resolve(*arg) == r_ushr));
                let r_trunc = f_after.first_result(next);
                assert!(matches!(f_after.inst(insts[pos + 2]), InstData::Unary { op: UnaryOp::Uext, arg, .. } if f_after.resolve(*arg) == r_trunc));
            }
        }
        assert_eq!(ushr_count, 12);

        for seed in 0..8u64 {
            let buf = fill_bytes(seed, 16);
            let crc = seed.wrapping_mul(0x9e37_79b9) as i32;
            check_buf_kernel(&orig, &after, "f", &[&buf], |ptrs| vec![Val::ptr(ptrs[0]), Val::i32(crc)]);
        }
    }

    #[test]
    fn low_pressure_block_is_byte_identical() {
        let src = "func @f(i64, i64, i64, i64) -> i64 export {\nblock0(a: i64, b: i64, c: i64, d: i64):\n\
            k1 = iconst.i64 1\n  k2 = iconst.i64 2\n  k3 = iconst.i64 3\n\
            t0 = iadd a, k1\n  t1 = bxor b, k2\n  t2 = ushr c, k3\n  t3 = iadd d, k1\n\
            s0 = iadd t0, t1\n  s1 = bxor s0, t2\n  s2 = iadd s1, t3\n\
            u0 = iadd s2, a\n  u1 = bxor u0, b\n  u2 = iadd u1, c\n  u3 = bxor u2, d\n  u4 = iadd u3, k1\n  u5 = bxor u4, k2\n  return u5\n}\n";
        let orig = parse(src);
        let after = run_fsched_x64(src);
        let f = body(&orig, "f");
        assert!(peak_of_block(f, f.layout[0]) <= 13);
        assert_eq!(text(&orig, "f"), text(&after, "f"));
    }

    #[test]
    fn never_crosses_store_call_sync_or_end_insert_pos() {
        let mut prefix = String::new();
        let mut suffix = String::new();
        let mut acc = String::from("x");
        for i in 0..16 {
            prefix.push_str(&format!("  c{i} = iconst.i64 {}\n  v{i} = ushr x, c{i}\n", i + 1));
            suffix.push_str(&format!("  a{i} = bxor {acc}, v{i}\n"));
            acc = format!("a{i}");
        }
        let barriers: [(&str, fn(&InstData) -> bool); 3] = [
            ("store x, p", |d| matches!(d, InstData::Store { .. })),
            ("call @side(p)", |d| matches!(d, InstData::Call { .. })),
            ("fence seqcst", |d| matches!(d, InstData::Fence { .. })),
        ];
        for (barrier, is_b) in barriers {
            let ir = format!(
                "decl @side(i64) import\nfunc @f(i64, i64) -> i64 export {{\nblock0(p: i64, x: i64):\n{prefix}  {barrier}\n{suffix}  return {acc}\n}}\n"
            );
            let after = run_fsched_x64(&ir);
            let f = body(&after, "f");
            let insts = f.block_insts(f.layout[0]);
            let bpos = insts.iter().position(|&i| is_b(f.inst(i))).unwrap();
            for (pos, &inst) in insts.iter().enumerate() {
                if matches!(f.inst(inst), InstData::Binary { op: BinaryOp::Ushr, .. }) {
                    assert!(pos < bpos, "ushr crossed `{barrier}`:\n{f}");
                }
            }
        }

        let inv_ir = format!(
            "unwind\ndecl @may_throw(i64) import\nfunc @f(i64, i64) -> i64 export {{\nblock0(p: i64, x: i64):\n{prefix}{suffix}  call @may_throw({acc})\n  invoke block1({acc}), unwind block2\nblock1(res: i64):\n  return res\nblock2:\n  lp = landingpad\n  return x\n}}\n"
        );
        let after = run_fsched_x64(&inv_ir);
        let f = body(&after, "f");
        let b0 = f.layout[0];
        let insts = f.block_insts(b0);
        let inv_n = f.end_insert_pos(b0);
        assert!(matches!(f.inst(insts[inv_n]), InstData::Call { .. }));
        assert!(matches!(f.inst(insts[inv_n + 1]), InstData::Invoke { .. }));
        assert_eq!(insts.len(), inv_n + 2);
    }

    #[test]
    fn target_budget_gates_pass() {
        let src = crc_slicing16_ir();
        // Neither arch (disabled) and AArch64 (budget 26 > ~20 peak) both leave IR unchanged.
        for aarch64 in [false, true] {
            let mut m = parse(&src);
            m.decls.aarch64 = aarch64;
            let before = text(&m, "f");
            let id = m.decls.func_by_name("f").unwrap();
            let decls = m.decls.clone();
            let cx = PassCtx { decls: &decls, level: crate::OptLevel::O2, attrs: None };
            assert!(!run(m.bodies[id.index()].as_mut().unwrap(), &cx));
            assert_eq!(before, text(&m, "f"));
        }
    }

    #[test]
    fn loads_never_move() {
        let mut ir = String::from("func @f(i64) -> i64 export {\nblock0(p: i64):\n");
        for i in 0..16 {
            let off = if i == 0 { String::new() } else { format!("+{}", i * 8) };
            ir.push_str(&format!("  v{i} = load.i64 notrap p{off}\n"));
        }
        let mut acc = String::from("v15");
        for i in (0..15).rev() {
            ir.push_str(&format!("  a{i} = bxor {acc}, v{i}\n"));
            acc = format!("a{i}");
        }
        ir.push_str(&format!("  return {acc}\n}}\n"));

        let after = run_fsched_x64(&ir);
        let f = body(&after, "f");
        for (idx, &inst) in f.block_insts(f.layout[0]).iter().take(16).enumerate() {
            assert!(matches!(f.inst(inst), InstData::Load { offset, .. } if *offset == (idx as i32) * 8), "load {idx} moved:\n{f}");
        }
    }
}
