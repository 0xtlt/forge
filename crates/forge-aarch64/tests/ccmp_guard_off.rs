//! `FORGE_NO_CCMP_GUARD=1` keeps the loop guards of `ccmp_guard.rs` as
//! they were. (A test binary of its own: the knob is read once.)

mod common;

use common::guards::*;
use forge_aarch64::inst::*;

#[test]
fn the_knob_turns_guard_fusion_off() {
    // SAFETY: the only test of this binary, before any code is emitted.
    unsafe { std::env::set_var("FORGE_NO_CCMP_GUARD", "1") };
    let ccmps = |w: &[u32]| w.iter().filter(|&&w| is_ccmp(w)).count();
    let exit = [add_imm(0, 0, 100)];
    for far in [false, true] {
        let w = rotated(far, Cond::Lo, Cond::Eq, cmp(0, 1), &exit);
        assert_eq!(ccmps(&w), 0, "{w:08x?}");
    }
    // The guard with a `b` out after it stays...
    let w = adjacent(true, Cond::Hs, Cond::Eq, cmp(0, 1), &exit);
    assert_eq!(ccmps(&w), 0, "{w:08x?}");
    // ...but not two branches around a compare (block placement moved the
    // exit after the guard).
    let w = adjacent(false, Cond::Hs, Cond::Eq, cmp(0, 1), &exit);
    assert_eq!(ccmps(&w), 1, "{w:08x?}");
}
