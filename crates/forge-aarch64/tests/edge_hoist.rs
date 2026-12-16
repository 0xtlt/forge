//! The moves of an edge block go before the conditional branch to it when
//! what they write is dead on the branch's other side: what that emits, and
//! what the code computes (run on Apple Arm64 against a model).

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

fn count(w: &[u32], f: fn(u32) -> bool) -> usize {
    w.iter().filter(|&&w| f(w)).count()
}

/// `mov x2, x3` comes before the conditional branch. (A move whose
/// register is live on the other side may become a `csel` instead: see
/// `edge_csel.rs`.)
fn hoisted(w: &[u32]) -> bool {
    let at = |p: fn(u32) -> bool| w.iter().position(|&w| p(w));
    let branch = at(|w| is_bcond(w) || w & 0x7e00_0000 == 0x3400_0000 || w & 0x7e00_0000 == 0x3600_0000);
    at(|w| w == 0xaa03_03e2).is_some_and(|m| branch.is_none_or(|b| m < b))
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

/// `x0 == x1 ? x0 + x3 : x0 + x1 + (x2 if the other side reads it)`:
/// 0: cmp x0, x1; b.c 3, 1   1: S   2: x0 += x2; ret   3: E: x2 = x3; b 2
fn diamond(c: Cond, s: &[MInst]) -> Vec<u32> {
    emit(&[&[cmp(0, 1), br(c, 3, 1)], s, &[add(0, 0, 2), RET], &[mov(2, 3), jump(2)]])
}

#[test]
fn moves_dead_on_the_other_side_leave_the_edge_block_and_its_jump() {
    for c in CONDS {
        let w = diamond(c, &[add(0, 0, 1), RET]);
        assert_eq!(count(&w, is_b), 0, "{c:?}: {w:08x?}");
        // mov x2, x3 before the compare; cmp and b.cond stay together.
        assert_eq!(&w[..2], &[0xaa03_03e2, 0xeb01_001f], "{c:?}: {w:08x?}");
        assert!(is_bcond(w[2]), "{c:?}: {w:08x?}");
        check(&w, |[a, b, _, d]| if holds(c, a, b) { a.wrapping_add(d) } else { a.wrapping_add(b) });
    }
}

#[test]
fn a_register_live_on_the_other_side_keeps_the_edge_block() {
    for c in [Cond::Eq, Cond::Lo, Cond::Gt] {
        let w = diamond(c, &[add(0, 0, 2), RET]);
        assert!(!hoisted(&w), "{c:?}: {w:08x?}");
        check(&w, |[a, b, x, d]| if holds(c, a, b) { a.wrapping_add(d) } else { a.wrapping_add(x) });
        // Live further on, through a jump.
        let w = emit(&[&[cmp(0, 1), br(c, 3, 1)], &[jump(4)], &[add(0, 0, 2), RET], &[mov(2, 3), jump(2)], &[add(0, 2, 2), RET]]);
        assert!(!hoisted(&w), "{c:?}: {w:08x?}");
        check(&w, |[a, b, x, d]| if holds(c, a, b) { a.wrapping_add(d) } else { x.wrapping_add(x) });
    }
}

#[test]
fn a_tested_register_keeps_the_edge_block() {
    // cbz x2: the edge block writes x2.
    let cbz = MInst::CondBr { kind: CondBrKind::Zero(xr(2), Size::X), taken: 3, not_taken: 1 };
    let w = emit(&[&[cbz], &[add(0, 0, 1), RET], &[add(0, 0, 2), RET], &[mov(2, 3), jump(2)]]);
    assert!(!hoisted(&w), "{w:08x?}");
    check(&w, |[a, b, x, d]| if x == 0 { a.wrapping_add(d) } else { a.wrapping_add(b) });
    let tbz = MInst::CondBr { kind: CondBrKind::TestBit(xr(2), 1, false), taken: 3, not_taken: 1 };
    let w = emit(&[&[tbz], &[add(0, 0, 1), RET], &[add(0, 0, 2), RET], &[mov(2, 3), jump(2)]]);
    assert!(!hoisted(&w), "{w:08x?}");
    check(&w, |[a, b, x, d]| if x & 2 == 0 { a.wrapping_add(d) } else { a.wrapping_add(b) });
    // cbz x1: the move goes before it.
    let cbz = MInst::CondBr { kind: CondBrKind::Zero(xr(1), Size::X), taken: 3, not_taken: 1 };
    let w = emit(&[&[cbz], &[add(0, 0, 1), RET], &[add(0, 0, 2), RET], &[mov(2, 3), jump(2)]]);
    assert!(hoisted(&w) && count(&w, is_b) == 0, "{w:08x?}");
    check(&w, |[a, b, _, d]| if b == 0 { a.wrapping_add(d) } else { a.wrapping_add(b) });
}

#[test]
fn a_raw_instruction_keeps_the_registers_it_reads() {
    // The other side runs a raw `add x0, x2, #1` (no operands named): x2
    // stays live there. x1 = 0, x2 = 7, x3 = 99 returns 8 (not 100).
    let cbnz = MInst::CondBr { kind: CondBrKind::NotZero(xr(1), Size::X), taken: 3, not_taken: 1 };
    let raw = MInst::Raw { enc: 0x9100_0440, regs: [xr(0); 4], shifts: [0; 4], n: 0, ndef: 0, tied: 0 };
    let w = emit(&[&[cbnz], &[raw, RET], &[add(0, 0, 2), RET], &[mov(2, 3), jump(2)]]);
    assert!(!hoisted(&w), "{w:08x?}");
    check(&w, |[a, b, x, d]| if b != 0 { a.wrapping_add(d) } else { x.wrapping_add(1) });
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    assert_eq!(Jit::new(&w).call([0, 0, 7, 99]), 8);
}

#[test]
fn moves_between_the_flags_and_their_branch_keep_the_flags() {
    // subs x9, x0, x1 sets the flags (not a compare: it has a result) and
    // the move goes right before the branch; x0 = x9 + x3 or x0 + x1.
    for c in CONDS {
        let subs = MInst::AluRRR { op: AluOp::Subs, sz: Size::X, rd: xr(9), rn: xr(0), rm: xr(1) };
        let w = emit(&[&[subs, br(c, 3, 1)], &[add(0, 0, 1), RET], &[add(0, 9, 2), RET], &[mov(2, 3), jump(2)]]);
        assert_eq!(count(&w, is_b), 0, "{c:?}: {w:08x?}");
        let at = w.iter().position(|&w| is_bcond(w)).unwrap();
        assert_eq!(w[at - 1], 0xaa03_03e2, "{c:?}: {w:08x?}");
        check(&w, |[a, b, _, d]| if holds(c, a, b) { a.wrapping_sub(b).wrapping_add(d) } else { a.wrapping_add(b) });
    }
    // A compare reading the moved register: the move goes after it.
    for c in CONDS {
        let w = emit(&[&[cmp(2, 1), br(c, 3, 1)], &[add(0, 0, 1), RET], &[add(0, 0, 2), RET], &[mov(2, 3), jump(2)]]);
        assert_eq!(count(&w, is_b), 0, "{c:?}: {w:08x?}");
        assert_eq!(&w[..2], &[0xeb01_005f, 0xaa03_03e2], "{c:?}: {w:08x?}");
        check(&w, |[a, b, x, d]| if holds(c, x, b) { a.wrapping_add(d) } else { a.wrapping_add(b) });
    }
}

#[test]
fn a_swap_stays_correct() {
    // E swaps x2 and x3 through x4 (dead on the other side): x0 + x3 - x2.
    let sub = MInst::AluRRR { op: AluOp::Sub, sz: Size::X, rd: xr(0), rn: xr(0), rm: xr(3) };
    let e = [mov(4, 2), mov(2, 3), mov(3, 4), jump(2)];
    let w = emit(&[&[cmp(0, 1), br(Cond::Lo, 3, 1)], &[add(0, 0, 1), RET], &[add(0, 0, 2), sub, RET], &e]);
    assert!(count(&w, is_b) == 0 && w[0] == 0xaa02_03e4, "{w:08x?}");
    check(&w, |[a, b, x, d]| if a < b { a.wrapping_add(d).wrapping_sub(x) } else { a.wrapping_add(b) });
    // x4 live on the other side: it stays.
    let w = emit(&[&[cmp(0, 1), br(Cond::Lo, 3, 1)], &[add(0, 0, 4), RET], &[add(0, 0, 2), sub, RET], &e]);
    assert_eq!(w[0], 0xeb01_001f, "{w:08x?}");
    // (x4 starts undefined: x0 = x4 on that side.)
    let w = emit(&[&[mov(4, 0), cmp(0, 1), br(Cond::Lo, 3, 1)], &[add(0, 0, 4), RET], &[add(0, 0, 2), sub, RET], &e]);
    assert!(!hoisted(&w), "{w:08x?}");
    check(&w, |[a, b, x, d]| if a < b { a.wrapping_add(d).wrapping_sub(x) } else { a.wrapping_add(a) });
}

// (An edge block shared by two branches only arises when `compute_forwarding`
// merges identical blocks of allocator moves: see the unit tests of
// `emit/edge_hoist.rs`.)
