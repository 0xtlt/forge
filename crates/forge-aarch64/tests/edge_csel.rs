//! Edge blocks whose registers are live on the branch's other side become
//! `csel`s before a branch on the flags: what that emits, the cases that
//! keep their edge block, and what the code computes (run on Apple Arm64
//! against a model).

mod common;

use common::guards::*;
use forge_aarch64::inst::*;
use forge_aarch64::regs::xr;

fn mov(d: u8, s: u8) -> MInst {
    MInst::Mov { rd: xr(d), rm: xr(s) }
}

fn add(d: u8, n: u8, m: u8) -> MInst {
    MInst::AluRRR { op: AluOp::Add, sz: Size::X, rd: xr(d), rn: xr(n), rm: xr(m) }
}

fn jump(target: u32) -> MInst {
    MInst::Jump { target }
}

fn is_b(w: u32) -> bool {
    w & 0xfc00_0000 == 0x1400_0000
}

/// `csel` / `csinc` / `csinv` / `csneg`.
fn is_csel(w: u32) -> bool {
    w & 0x1fe0_0000 == 0x1a80_0000
}

/// `csel x<d>, x<n>, x<m>, c`.
fn csel(d: u32, n: u32, m: u32, c: Cond) -> u32 {
    0x9a80_0000 | m << 16 | (c as u32) << 12 | n << 5 | d
}

const MOV_X2_X3: u32 = 0xaa03_03e2;

fn count(w: &[u32], f: impl Fn(u32) -> bool) -> usize {
    w.iter().filter(|&&w| f(w)).count()
}

/// Runs `w` on every input against `model` (Apple Arm64 only).
fn check(w: &[u32], model: impl Fn([u64; 4]) -> u64) {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let jit = Jit::new(w);
        for args in inputs() {
            assert_eq!(jit.call(args), model(args), "{args:x?}: {w:08x?}");
        }
    }
    let _ = (w, model);
}

/// 0: cmp x0, x1; b.c E, S    1: S: b J    2: J: `j`    3: E: `e`; b J
/// (S splits the critical edge to J: it forwards to J.)
fn triangle(c: Cond, e_on_taken: bool, j: &[MInst], e: &[MInst]) -> Vec<u32> {
    let mut e = e.to_vec();
    e.push(jump(2));
    let b = if e_on_taken { br(c, 3, 1) } else { br(c, 1, 3) };
    emit(&[&[cmp(0, 1), b], &[jump(2)], j, &e])
}

#[test]
fn a_move_into_the_join_s_register_is_a_select_and_the_branch_goes() {
    // J: x0 += x2; ret. E: x2 = x3. x2 is live into J: the other side
    // passes it as it is.
    for c in CONDS {
        let w = triangle(c, true, &[add(0, 0, 2), RET], &[mov(2, 3)]);
        assert_eq!(w[..2], [0xeb01_001f, csel(2, 3, 2, c)], "{c:?}: {w:08x?}");
        assert_eq!(count(&w, |w| is_b(w) || is_bcond(w)), 0, "{c:?}: {w:08x?}");
        check(&w, |[a, b, x, d]| a.wrapping_add(if holds(c, a, b) { d } else { x }));
        // The edge on the not-taken side: the inverted condition.
        let w = triangle(c, false, &[add(0, 0, 2), RET], &[mov(2, 3)]);
        assert_eq!(w[..2], [0xeb01_001f, csel(2, 3, 2, c.invert())], "{c:?}: {w:08x?}");
        assert_eq!(count(&w, |w| is_b(w) || is_bcond(w)), 0, "{c:?}: {w:08x?}");
        check(&w, |[a, b, x, d]| a.wrapping_add(if holds(c, a, b) { x } else { d }));
    }
}

#[test]
fn a_register_the_other_side_reads_is_selected_before_the_branch() {
    // 0: cmp; b.c E, S    1: S: x0 += x2; ret    2: J: x0 = x2 + x2; ret
    // 3: E: x2 = x3; b J. The branch stays, the edge block and its `b` go.
    for c in CONDS {
        let w = emit(&[&[cmp(0, 1), br(c, 3, 1)], &[add(0, 0, 2), RET], &[add(0, 2, 2), RET], &[mov(2, 3), jump(2)]]);
        assert_eq!(w[..2], [0xeb01_001f, csel(2, 3, 2, c)], "{c:?}: {w:08x?}");
        assert!(is_bcond(w[2]) && count(&w, is_b) == 0 && !w.contains(&MOV_X2_X3), "{c:?}: {w:08x?}");
        check(&w, |[a, b, x, d]| if holds(c, a, b) { d.wrapping_add(d) } else { a.wrapping_add(x) });
    }
}

#[test]
fn two_moves_into_the_join_are_two_selects() {
    // E: x2 = x3; x1 = x0; J: x0 = x2 + x1.
    for c in [Cond::Eq, Cond::Hi, Cond::Lt] {
        let w = triangle(c, true, &[add(0, 2, 1), RET], &[mov(2, 3), mov(1, 0)]);
        assert_eq!(count(&w, is_csel), 2, "{c:?}: {w:08x?}");
        assert_eq!(count(&w, |w| is_b(w) || is_bcond(w)), 0, "{c:?}: {w:08x?}");
        check(&w, |[a, b, x, d]| if holds(c, a, b) { d.wrapping_add(a) } else { x.wrapping_add(b) });
    }
}

#[test]
fn the_flags_reach_the_join_unchanged() {
    // J branches on the flags of block 0's compare (it has no compare of
    // its own): the select between them leaves the flags alone.
    // 0: cmp x0, x1; b.c E, S    1: S: b J    2: J: b.c2 4, 5
    // 3: E: x2 = x3; b J    4: x0 += x2; ret    5: x0 = x2 + x1; ret
    for c in CONDS {
        for c2 in [Cond::Eq, Cond::Lo, Cond::Ge, Cond::Vs] {
            let w = emit(&[
                &[cmp(0, 1), br(c, 3, 1)],
                &[jump(2)],
                &[br(c2, 4, 5)],
                &[mov(2, 3), jump(2)],
                &[add(0, 0, 2), RET],
                &[add(0, 2, 1), RET],
            ]);
            assert_eq!(w[1], csel(2, 3, 2, c), "{c:?} {c2:?}: {w:08x?}");
            check(&w, |[a, b, x, d]| {
                let x2 = if holds(c, a, b) { d } else { x };
                if holds(c2, a, b) { a.wrapping_add(x2) } else { x2.wrapping_add(b) }
            });
        }
    }
}

#[test]
fn both_sides_of_a_diamond_are_selects() {
    // 0: x4 = x1; cmp; b.c E1, E2    1: E1: x2 = x3; b J    2: E2: x4 = x2; b J
    // 3: J: x0 = x2 + x4. Each side's register is live on the other; the
    // second select reads what the first writes (only when it did not).
    for c in CONDS {
        let w = emit(&[&[mov(4, 1), cmp(0, 1), br(c, 1, 2)], &[mov(2, 3), jump(3)], &[mov(4, 2), jump(3)], &[add(0, 2, 4), RET]]);
        assert_eq!(count(&w, is_csel), 2, "{c:?}: {w:08x?}");
        assert_eq!(count(&w, |w| is_b(w) || is_bcond(w)), 0, "{c:?}: {w:08x?}");
        check(&w, |[a, b, x, d]| if holds(c, a, b) { d.wrapping_add(b) } else { x.wrapping_add(x) });
    }
}

#[test]
fn cbz_and_tbz_keep_the_edge_block() {
    // No flags to select on: the move stays behind the branch.
    let tri = |b: MInst| emit(&[&[b], &[jump(2)], &[add(0, 0, 2), RET], &[mov(2, 3), jump(2)]]);
    let cbz = MInst::CondBr { kind: CondBrKind::Zero(xr(1), Size::X), taken: 3, not_taken: 1 };
    let w = tri(cbz);
    assert!(w.contains(&MOV_X2_X3) && count(&w, is_csel) == 0, "{w:08x?}");
    check(&w, |[a, b, x, d]| a.wrapping_add(if b == 0 { d } else { x }));
    let tbz = MInst::CondBr { kind: CondBrKind::TestBit(xr(1), 1, false), taken: 3, not_taken: 1 };
    let w = tri(tbz);
    assert!(w.contains(&MOV_X2_X3) && count(&w, is_csel) == 0, "{w:08x?}");
    check(&w, |[a, b, x, d]| a.wrapping_add(if b & 2 == 0 { d } else { x }));
}

#[test]
fn a_compare_with_zero_stays_a_compare_before_a_select() {
    // x1 = 0 (a known constant): `cmp x0, x1; b.eq` would be one `cbz x0`,
    // which sets no flags; with a select between, the compare stays.
    let zero = MInst::LoadConst { sz: Size::X, rd: xr(1), value: 0 };
    for c in [Cond::Eq, Cond::Ne, Cond::Lt, Cond::Ge] {
        let w = emit(&[&[zero, cmp(0, 1), br(c, 3, 1)], &[jump(2)], &[add(0, 0, 2), RET], &[mov(2, 3), jump(2)]]);
        assert!(w.contains(&csel(2, 3, 2, c)), "{c:?}: {w:08x?}");
        assert_eq!(count(&w, |w| w & 0x7e00_0000 == 0x3400_0000 || w & 0x7e00_0000 == 0x3600_0000), 0, "{c:?}: {w:08x?}");
        check(&w, |[a, _, x, d]| a.wrapping_add(if holds(c, a, 0) { d } else { x }));
    }
}

#[test]
fn a_raw_instruction_on_the_other_side_still_reads_its_register() {
    // The other side runs a raw `add x0, x2, #1` (no operands named): the
    // select keeps x2 there. x0 != x1 returns x2 + 1, else x0 + x3.
    let raw = MInst::Raw { enc: 0x9100_0440, regs: [xr(0); 4], shifts: [0; 4], n: 0, ndef: 0, tied: 0 };
    let w = emit(&[&[cmp(0, 1), br(Cond::Eq, 3, 1)], &[raw, RET], &[add(0, 0, 2), RET], &[mov(2, 3), jump(2)]]);
    assert!(w.contains(&csel(2, 3, 2, Cond::Eq)), "{w:08x?}");
    check(&w, |[a, b, x, d]| if a == b { a.wrapping_add(d) } else { x.wrapping_add(1) });
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let jit = Jit::new(&w);
        assert_eq!(jit.call([0, 1, 7, 99]), 8);
        assert_eq!(jit.call([5, 5, 7, 99]), 104);
    }
}

// Constants, stack addresses and the knob, compiled from IR.

use common::narrow::compile;

/// Runs `w` on each `[a, b, c, d]` of `inputs()` against `model`.
fn run_ir(w: &[u32], model: impl Fn(u64, u64, u64) -> u64) {
    check(w, |[a, b, c, _]| model(a, b, c));
}

/// `x = c; if a < b { x = k }; return x + a` (`k` as an `iconst.i64`).
fn select_constant(k: i64) -> Vec<u32> {
    compile(&format!(
        "func @f(i64, i64, i64) -> i64 export {{
block0(v0: i64, v1: i64, v2: i64):
  v3 = icmp slt v0, v1
  brif v3, block1, block2(v2)
block1:
  v4 = iconst.i64 {k}
  jump block2(v4)
block2(v5: i64):
  v6 = iadd v5, v0
  return v6
}}"
    ))
}

#[test]
fn constants_select_from_zr_or_through_a_dead_register() {
    // 0, 1 and -1 from xzr (csel, csinc, csinv); others are set first.
    for (k, words) in [(0i64, 4), (1, 4), (-1, 4), (1234, 5), (-7777, 5), (0x1234_5678, 6)] {
        let w = select_constant(k);
        assert_eq!(count(&w, is_csel), 1, "{k}: {w:08x?}");
        assert_eq!(count(&w, |w| is_b(w) || is_bcond(w)), 0, "{k}: {w:08x?}");
        assert_eq!(w.len(), words, "{k}: {w:08x?}");
        run_ir(&w, |a, b, c| if (a as i64) < (b as i64) { k as u64 } else { c }.wrapping_add(a));
    }
}

#[test]
fn a_32_bit_constant_keeps_its_upper_half_zero() {
    // `iconst.i32 -1` is 0xffff_ffff in its register (not all ones).
    let w = compile(
        "func @f(i64, i64, i32) -> i64 export {
block0(v0: i64, v1: i64, v2: i32):
  v3 = icmp ult v0, v1
  brif v3, block1, block2(v2)
block1:
  v4 = iconst.i32 -1
  jump block2(v4)
block2(v5: i32):
  v6 = uext.i64 v5
  return v6
}",
    );
    run_ir(&w, |a, b, c| if a < b { 0xffff_ffff } else { c & 0xffff_ffff });
}

/// The 8-byte places at `at` and `at + 8` of a slot hold `a` and `b`; the
/// address of one is chosen (`a < b` signed) and read back.
fn select_slot(at: u64) -> String {
    let (size, at2) = (at + 16, at + 8);
    format!(
        "func @f(i64, i64, i64) -> i64 export {{
  ss0 = slot {size} align 8
block0(v0: i64, v1: i64, v2: i64):
  v8 = stack_addr ss0+{at}
  store v0, v8
  v9 = stack_addr ss0+{at2}
  store v1, v9
  v3 = icmp slt v0, v1
  brif v3, block2(v8), block2(v9)
block2(v5: i64):
  v6 = load.i64 v5
  return v6
}}"
    )
}

#[test]
fn a_stack_address_is_selected_through_a_dead_register() {
    let w = compile(&select_slot(0));
    assert_eq!(count(&w, is_csel), 1, "{w:08x?}");
    assert_eq!(count(&w, |w| is_b(w) || is_bcond(w)), 0, "{w:08x?}");
    run_ir(&w, |a, b, _| if (a as i64) < (b as i64) { a } else { b });
}

#[test]
fn a_stack_address_beyond_16_mb_keeps_its_edge_block() {
    // From 16 MB on, `add` of sp needs x16: the edge block stays. (Not
    // run: the frame is larger than a test thread's stack.)
    let w = compile(&select_slot(1 << 24));
    assert_eq!(count(&w, is_csel), 0, "{w:08x?}");
    assert_eq!(count(&w, is_b), 1, "{w:08x?}");
}

#[test]
fn a_temporary_clobbers_nothing_the_other_edge_of_the_branch_selects() {
    // Both edges of `b.eq` convert: E1 selects x9 = x3 and x2 = x0 for J1,
    // E2 selects x1 = 1234 for J2 through a temporary set before the
    // branch. The temporary is not x9 (J1 reads it) nor any register E1
    // reads or selects.
    let w = compile(
        "func @f(i64, i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64, v3: i64):
  v20 = icmp ult v3, v2
  brif v20, block5, block1
block5:
  v21 = icmp ult v0, v3
  v30 = iadd v0, v3
  brif v21, block3(v30, v2), block4(v1)
block1:
  v4 = icmp eq v0, v1
  brif v4, block2, block6
block2:
  jump block3(v3, v0)
block6:
  v7 = iconst.i64 1234
  jump block4(v7)
block3(v8: i64, v9: i64):
  v10 = iadd v8, v9
  v11 = iadd v10, v1
  return v11
block4(v12: i64):
  v13 = iadd v2, v12
  return v13
}",
    );
    assert_eq!(count(&w, is_csel), 3, "{w:08x?}");
    let model = |[a, b, c, d]: [u64; 4]| match (d < c, a == b, a < d) {
        (true, _, true) => a.wrapping_add(d).wrapping_add(c).wrapping_add(b),
        (true, _, false) => c.wrapping_add(b),
        (false, true, _) => d.wrapping_add(a).wrapping_add(b),
        (false, false, _) => c.wrapping_add(1234),
    };
    // x0 = x1 = 5, x3 = 99: J1 returns 99 + 5 + 5, not 1234 + 5 + 5.
    assert_eq!(model([5, 5, 0, 99]), 109);
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    assert_eq!(Jit::new(&w).call([5, 5, 0, 99]), 109, "{w:08x?}");
    check(&w, model);
}
