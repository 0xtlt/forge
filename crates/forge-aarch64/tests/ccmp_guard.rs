//! Loop guards split over two blocks become one conditional compare and
//! one branch: what they emit, and what that code computes (run on Apple
//! Arm64 for every pair of conditions, against a model).

mod common;

use common::guards::*;
use forge_aarch64::inst::*;
use forge_aarch64::regs::xr;

type Model = fn(Cond, Cond, Option<u64>, [u64; 4], &mut [bool; 4]) -> Option<u64>;

/// Every pair of conditions, a register or a constant on the guard's
/// right: one `ccmp`, one conditional branch, and the model's results.
fn check_fused(build: fn(bool, Cond, Cond, MInst, &[MInst]) -> Vec<u32>, _model: Model) {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let mut seen = [false; 4];
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let mut runs = 0;
    for (far, rhs) in [(false, None), (false, Some(7)), (true, None), (true, Some(7))] {
        let guard = match rhs {
            None => cmp(0, 1),
            Some(k) => cmp_imm(0, k as u16),
        };
        for c1 in CONDS {
            for c2 in CONDS {
                let w = build(far, c1, c2, guard, &[add_imm(0, 0, 100)]);
                assert_eq!(w.iter().filter(|&&w| is_ccmp(w)).count(), 1, "{c1:?} {c2:?}: {w:08x?}");
                assert_eq!(w.iter().filter(|&&w| is_bcond(w)).count(), 1, "{c1:?} {c2:?}: {w:08x?}");
                // Far: the new conditional branch, then the `b` out.
                let bc = w.iter().position(|&w| is_bcond(w)).unwrap();
                assert_eq!(far, w[bc + 1] & 0xfc00_0000 == 0x1400_0000, "{c1:?} {c2:?}: {w:08x?}");
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                {
                    let jit = Jit::new(&w);
                    for args in inputs() {
                        let Some(want) = _model(c1, c2, rhs, args, &mut seen) else { continue };
                        assert_eq!(jit.call(args), want, "{c1:?} {c2:?} {rhs:?} {args:x?}: {w:08x?}");
                        runs += 1;
                    }
                }
            }
        }
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        assert!(runs > 100_000, "{runs}");
        assert_eq!(seen, [true; 4], "every pair of guard outcomes ran");
    }
}

#[test]
fn guard_after_the_loop_body_becomes_a_conditional_compare_at_the_latch() {
    check_fused(rotated, rotated_model);
    // The shape: the `b` over the guard and the guard are gone, the latch
    // compares, compares again if its condition holds, and branches back.
    let w = rotated(false, Cond::Eq, Cond::Eq, cmp(1, 0), &[add_imm(0, 0, 100)]);
    let cbz_x3 = 0xb400_0003;
    assert_eq!(w[0] & 0xff00_001f, cbz_x3, "{w:08x?}");
    // add x0, x0, #1; cmp x0, x2; ccmp x1, x0, #4, eq; b.ne -12
    assert_eq!(&w[1..5], &[0x9100_0400, 0xeb02_001f, 0xfa40_0024, 0x54ff_ffa1], "{w:08x?}");
}

#[test]
fn guard_falling_after_the_latch_with_a_jump_out_becomes_a_conditional_compare() {
    check_fused(adjacent, adjacent_model);
}

fn none_fused(w: &[u32]) {
    assert_eq!(w.iter().filter(|&&w| is_ccmp(w)).count(), 0, "{w:08x?}");
}

#[test]
fn guards_that_are_not_alone_stay() {
    let exit = [add_imm(0, 0, 100)];
    // Two ways into the guard: another block branches there too.
    none_fused(&rotated_blocks(2, false, Cond::Lo, Cond::Eq, &[cmp(0, 1)], &exit));
    // Two ways into the loop body: a loop left on its first test from the
    // entry's branch would run the `ccmp` too, one instruction more.
    none_fused(&rotated_blocks(3, false, Cond::Lo, Cond::Eq, &[cmp(0, 1)], &exit));
    // A load in the guard: it would run when the latch's condition fails.
    let load = MInst::Load { op: LoadOp::X64, rd: xr(9), mem: AMode::RegOff { rn: xr(4), off: 0 } };
    none_fused(&rotated_blocks(4, true, Cond::Lo, Cond::Eq, &[load, cmp(0, 9)], &exit));
    none_fused(&adjacent_blocks(true, Cond::Hs, Cond::Eq, &[load, cmp(0, 9)], &exit));
    // A register written before the compare.
    none_fused(&rotated_blocks(4, true, Cond::Lo, Cond::Eq, &[add_imm(1, 1, 1), cmp(0, 1)], &exit));
    none_fused(&adjacent_blocks(true, Cond::Hs, Cond::Eq, &[add_imm(1, 1, 1), cmp(0, 1)], &exit));
}

#[test]
fn guards_stay_when_the_exit_reads_the_flags() {
    // `cinc x0, x0, eq` at the exit reads the flags the latch's compare
    // set: a `ccmp` would change them on that way out.
    let cinc = MInst::CSel { op: CselOp::Csinc, sz: Size::X, cond: Cond::Ne, rd: xr(0), rn: xr(0), rm: xr(0) };
    // (Near, block placement puts the exit right after the guard: two
    // branches around one compare, fused as before. Their exit has two ways
    // in, and the emitter never leaves the flags live into such a block.)
    none_fused(&adjacent(true, Cond::Hs, Cond::Eq, cmp(0, 1), &[cinc]));
    for far in [false, true] {
        none_fused(&rotated(far, Cond::Lo, Cond::Eq, cmp(0, 1), &[cinc]));
        // Setting them first is fine.
        let w = rotated(far, Cond::Lo, Cond::Eq, cmp(0, 1), &[cmp(0, 2), cinc]);
        assert_eq!(w.iter().filter(|&&w| is_ccmp(w)).count(), 1, "{w:08x?}");
        let w = adjacent(far, Cond::Hs, Cond::Eq, cmp(0, 1), &[cmp(0, 2), cinc]);
        assert_eq!(w.iter().filter(|&&w| is_ccmp(w)).count(), 1, "{w:08x?}");
    }
}

/// `cmp x0, x2; b.hs X; cmp x0, x1; b.<c2> L` with `X` the exit, placed
/// right after the second branch (`tj`: false) or where both branches go
/// (`tj`: true); `L` returns `x0 + 100`.
fn two_branches(tj: bool, c2: Cond, exit: &[MInst]) -> Vec<u32> {
    let mut out = exit.to_vec();
    out.push(RET);
    let other = [add_imm(0, 0, 100), RET];
    let (x, l) = if tj { (3, 3) } else { (2, 3) };
    // (4 to 6: the critical edges, split.)
    let blocks: [&[MInst]; 7] = [
        &[cmp(0, 2), br(Cond::Hs, 4, 1)],
        &[cmp(0, 1), br(c2, 5, 6)],
        if tj { &other } else { &out },
        if tj { &out } else { &other },
        &[MInst::Jump { target: x }],
        &[MInst::Jump { target: l }],
        &[MInst::Jump { target: 2 }],
    ];
    emit(&blocks)
}

fn raw(enc: u32) -> MInst {
    MInst::Raw { enc, regs: [xr(0); 4], shifts: [0; 4], n: 0, ndef: 0, tied: 0 }
}

#[test]
fn two_branches_stay_when_the_block_they_share_reads_the_flags() {
    // `cmp x0, x2; b.hs X; cmp x0, x1; b.eq L; X: cinc x0, x0, eq; ret`:
    // with x0 = x2 = 1, `b.hs` is taken with Z set and the result is 2; a
    // `ccmp` would enter X with its made-up NZCV (Z clear) and return 1.
    let cinc = |c: Cond| MInst::CSel { op: CselOp::Csinc, sz: Size::X, cond: c, rd: xr(0), rn: xr(0), rm: xr(0) };
    let near = two_branches(false, Cond::Eq, &[cinc(Cond::Ne)]);
    none_fused(&near);
    // Both branches to X, `cinc x0, x0, lo`: x0 = x2 = 1 sets C (1), the
    // NZCV that makes `eq` true clears it (2).
    let both = two_branches(true, Cond::Eq, &[cinc(Cond::Hs)]);
    none_fused(&both);
    // Setting the flags first is fine.
    let w = two_branches(false, Cond::Eq, &[cmp(0, 3), cinc(Cond::Ne)]);
    assert_eq!(w.iter().filter(|&&w| is_ccmp(w)).count(), 1, "{w:08x?}");
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        assert_eq!(Jit::new(&near).call([1, 5, 1, 0]), 2, "{near:08x?}");
        assert_eq!(Jit::new(&both).call([1, 5, 1, 0]), 1, "{both:08x?}");
    }
}

#[test]
fn guards_stay_when_the_exit_calls_local_code_that_reads_the_flags() {
    // mov x9, x30; bl .+12; mov x30, x9; ret; cset x0, eq; ret: no call
    // relocation on the `bl`, so the code it reaches reads the incoming Z.
    let exit: Vec<MInst> = [0xaa1e_03e9, 0x9400_0003, 0xaa09_03fe, 0xd65f_03c0, 0x9a9f_17e0].into_iter().map(raw).collect();
    for far in [false, true] {
        none_fused(&rotated(far, Cond::Lo, Cond::Eq, cmp(0, 1), &exit));
        none_fused(&adjacent(far, Cond::Hs, Cond::Eq, cmp(0, 1), &exit));
    }
    let near = two_branches(false, Cond::Eq, &exit);
    none_fused(&near);
    // x0 = x2 = 1: `b.hs` taken with Z set, the local code returns 1.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    assert_eq!(Jit::new(&near).call([1, 5, 1, 0]), 1, "{near:08x?}");
}

#[test]
fn two_branches_stay_when_their_ret_goes_back_to_local_code_that_reads_the_flags() {
    // mov x9, x30; bl 1f; cset x0, eq; mov x30, x9; ret
    // 1: cmp x0, x2; b.hs X; cmp x0, x1; b.eq L; X: ret; L: add x0, x0, #100; ret
    // No call relocation on the `bl`: the helper's `ret` at X goes back to
    // the `cset`, which reads the Z that `b.hs` was taken with.
    let caller: Vec<MInst> = [0xaa1e_03e9, 0x9400_0004, 0x9a9f_17e0, 0xaa09_03fe].into_iter().map(raw).chain([RET]).collect();
    let blocks: [&[MInst]; 8] = [
        &caller,
        &[cmp(0, 2), br(Cond::Hs, 5, 2)],
        &[cmp(0, 1), br(Cond::Eq, 6, 7)],
        &[RET],
        &[add_imm(0, 0, 100), RET],
        &[MInst::Jump { target: 3 }],
        &[MInst::Jump { target: 4 }],
        &[MInst::Jump { target: 3 }],
    ];
    let w = emit(&blocks);
    // The `bl` reaches the helper's first compare.
    assert_eq!(w[5], 0xeb02_001f, "{w:08x?}");
    none_fused(&w);
    // x0 = x2 = 1: `b.hs` taken with Z set, the caller returns 1 (a `ccmp`
    // would clear Z: 0).
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    assert_eq!(Jit::new(&w).call([1, 5, 1, 0]), 1, "{w:08x?}");
}

#[test]
fn guards_stay_when_the_exit_calls_through_a_register() {
    // blr x9: not known to be a call.
    let blr = [raw(0xd63f_0120)];
    for far in [false, true] {
        none_fused(&rotated(far, Cond::Lo, Cond::Eq, cmp(0, 1), &blr));
        none_fused(&adjacent(far, Cond::Hs, Cond::Eq, cmp(0, 1), &blr));
        // Setting the flags first is fine.
        let w = rotated(far, Cond::Lo, Cond::Eq, cmp(0, 1), &[cmp(0, 2), blr[0]]);
        assert_eq!(w.iter().filter(|&&w| is_ccmp(w)).count(), 1, "{w:08x?}");
    }
}

#[test]
fn two_branches_stay_when_their_ret_goes_back_after_a_raw_blr() {
    // mov x9, x30; adr x10, 1f; blr x10; cset x0, eq; mov x30, x9; ret
    // 1: cmp x0, x2; b.hs X; cmp x0, x1; b.eq L; X: ret; L: add x0, x0, #100; ret
    // A raw `blr` is not known to be a call: the helper's `ret` at X goes
    // back to the `cset`, which reads the Z that `b.hs` was taken with.
    let caller: Vec<MInst> = [0xaa1e_03e9, 0x1000_00aa, 0xd63f_0140, 0x9a9f_17e0, 0xaa09_03fe].into_iter().map(raw).chain([RET]).collect();
    let blocks: [&[MInst]; 8] = [
        &caller,
        &[cmp(0, 2), br(Cond::Hs, 5, 2)],
        &[cmp(0, 1), br(Cond::Eq, 6, 7)],
        &[RET],
        &[add_imm(0, 0, 100), RET],
        &[MInst::Jump { target: 3 }],
        &[MInst::Jump { target: 4 }],
        &[MInst::Jump { target: 3 }],
    ];
    let w = emit(&blocks);
    // The `adr` (x10 = .+20) points at the helper's first compare.
    assert_eq!(w[6], 0xeb02_001f, "{w:08x?}");
    none_fused(&w);
    // x0 = x2 = 1: `b.hs` taken with Z set, the caller returns 1 (a `ccmp`
    // would clear Z: 0).
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    assert_eq!(Jit::new(&w).call([1, 5, 1, 0]), 1, "{w:08x?}");
}

#[test]
fn two_branches_stay_when_their_ret_goes_back_after_an_authenticated_call() {
    // mov x9, x30; adr x10, 1f; blraaz x10 / blraa x10, x11; cset x0, eq;
    // mov x30, x9; ret, with the helper of the test above: `blraa*` calls
    // through a register too, and the helper's `ret` goes back to the
    // `cset`.
    for call in [0xd63f_095f, 0xd63f_0d5f, 0xd73f_094b, 0xd73f_0d4b] {
        let caller: Vec<MInst> = [0xaa1e_03e9, 0x1000_00aa, call, 0x9a9f_17e0, 0xaa09_03fe].into_iter().map(raw).chain([RET]).collect();
        let blocks: [&[MInst]; 8] = [
            &caller,
            &[cmp(0, 2), br(Cond::Hs, 5, 2)],
            &[cmp(0, 1), br(Cond::Eq, 6, 7)],
            &[RET],
            &[add_imm(0, 0, 100), RET],
            &[MInst::Jump { target: 3 }],
            &[MInst::Jump { target: 4 }],
            &[MInst::Jump { target: 3 }],
        ];
        let w = emit(&blocks);
        assert_eq!(w[2], call, "{w:08x?}");
        assert_eq!(w[6], 0xeb02_001f, "{w:08x?}");
        none_fused(&w);
    }
}

#[test]
fn guarded_float_compare_preserves_unordered_and_short_circuit_paths() {
    use forge_aarch64::encode::enc_mov_to_fpu;
    use forge_aarch64::regs::vr;

    // Return x0 + 1 when x2 < x3 && float(x0) <= float(x1), else x0.
    for sz in [FSize::S, FSize::D] {
        let w = emit(&[
            &[raw(enc_mov_to_fpu(sz, 1, 0)), raw(enc_mov_to_fpu(sz, 2, 1)), cmp(2, 3), br(Cond::Hs, 4, 1)],
            &[MInst::FpuCmp { sz, rn: vr(1), rm: vr(2) }, br(Cond::Ls, 5, 6)],
            &[RET],
            &[add_imm(0, 0, 1), RET],
            &[MInst::Jump { target: 2 }],
            &[MInst::Jump { target: 3 }],
            &[MInst::Jump { target: 2 }],
        ]);
        assert_eq!(w.iter().filter(|&&w| is_bcond(w)).count(), 1, "{w:08x?}");
        assert!(w.iter().any(|&w| w & 0xffbf_fff0 == 0x1e22_3420), "{w:08x?}"); // fccmp ..., lo
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let jit = Jit::new(&w);
            let bits = |x: f64| if sz == FSize::D { x.to_bits() } else { (x as f32).to_bits() as u64 };
            for a in [f64::NEG_INFINITY, -0.0, 1.0, f64::INFINITY, f64::NAN] {
                for b in [0.0, 1.0, f64::NAN] {
                    for k in [0, 1] {
                        assert_eq!(jit.call([bits(a), bits(b), k, 1]), bits(a) + u64::from(k == 0 && a <= b));
                    }
                }
            }
        }
    }
}
