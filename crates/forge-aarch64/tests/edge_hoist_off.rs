//! `FORGE_NO_EDGE_COPY_HOIST=1` keeps the moves of edge blocks where they
//! are. (A test binary of its own: the knob is read once.)

mod common;

use common::guards::*;
use forge_aarch64::inst::*;
use forge_aarch64::regs::xr;

#[test]
fn the_knob_keeps_edge_blocks() {
    // SAFETY: the only test of this binary, before any code is emitted.
    unsafe { std::env::set_var("FORGE_NO_EDGE_COPY_HOIST", "1") };
    let add = |d, n, m| MInst::AluRRR { op: AluOp::Add, sz: Size::X, rd: xr(d), rn: xr(n), rm: xr(m) };
    let w = emit(&[
        &[cmp(0, 1), br(Cond::Eq, 3, 1)],
        &[add(0, 0, 1), RET],
        &[add(0, 0, 2), RET],
        &[MInst::Mov { rd: xr(2), rm: xr(3) }, MInst::Jump { target: 2 }],
    ]);
    // The compare comes first; the move after the branch.
    assert_eq!(w[0], 0xeb01_001f, "{w:08x?}");
    assert!(is_bcond(w[1]) && w[2..].contains(&0xaa03_03e2), "{w:08x?}");
}
