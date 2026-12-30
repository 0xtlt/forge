//! AArch64 register numbering and the allocator's register description.
//!
//! Physical register numbers: `0..=30` are x0-x30, `31` is the zero register
//! (XZR/WZR), `32..=63` are v0-v31, `64` is SP.

use forge_codegen::{PReg, PRegSet, Reg, RegEnv};

pub const XZR: PReg = PReg(31);
pub const SP: PReg = PReg(64);
pub const FP: PReg = PReg(29);
pub const LR: PReg = PReg(30);
/// Scratch registers reserved for the emitter (never allocated): x16 is the
/// parallel-move cycle breaker and general emission temp, x17 the address /
/// stack-to-stack temp. Both are also clobbered by linker veneers.
pub const X16: PReg = PReg(16);
pub const X17: PReg = PReg(17);
/// Indirect result (sret) register.
pub const X8: PReg = PReg(8);
/// The context (`swiftself`) and error (`swifterror`) registers of the Swift
/// calling convention. Every other convention has the callee save both.
pub const SWIFT_SELF: PReg = PReg(20);
pub const SWIFT_ERROR: PReg = PReg(21);
/// The asynchronous context (`swiftasync`) register of `swifttailcc`
/// ([`swift_tail_env`]).
pub const SWIFT_ASYNC: PReg = PReg(22);

#[inline]
pub const fn x(n: u8) -> PReg {
    PReg(n)
}
#[inline]
pub const fn v(n: u8) -> PReg {
    PReg(32 + n)
}
#[inline]
pub fn xr(n: u8) -> Reg {
    Reg::preg(x(n))
}
#[inline]
pub fn vr(n: u8) -> Reg {
    Reg::preg(v(n))
}
pub fn zr() -> Reg {
    Reg::preg(XZR)
}
pub fn sp() -> Reg {
    Reg::preg(SP)
}

#[inline]
pub fn is_fpr(p: PReg) -> bool {
    (32..64).contains(&p.0)
}

/// Hardware register number (0-31) of a physical register.
#[inline]
pub fn hw(p: PReg) -> u32 {
    (p.0 & 31) as u32
}

/// Registers clobbered by a call (AAPCS64): x0-x17, lr, v0-v7, v16-v31
/// (v8-v15 are callee-saved in their low 64 bits only: see
/// [`partially_saved`] for 128-bit vector values), and x18 where it is an
/// ordinary temporary (`x18`) rather than the platform register.
pub fn caller_saved(x18: bool) -> PRegSet {
    let mut s = PRegSet::EMPTY;
    for i in 0..=17 {
        s.insert(x(i));
    }
    if x18 {
        s.insert(x(18));
    }
    s.insert(LR);
    for i in (0..8).chain(16..32) {
        s.insert(v(i));
    }
    s
}

pub fn callee_saved() -> PRegSet {
    let mut s = PRegSet::EMPTY;
    for i in 19..=28 {
        s.insert(x(i));
    }
    for i in 8..16 {
        s.insert(v(i));
    }
    s
}

/// v8-v15: calls preserve only their low 64 bits, so 128-bit vector values
/// never stay in them across a call.
pub fn partially_saved() -> PRegSet {
    let mut s = PRegSet::EMPTY;
    for i in 8..16 {
        s.insert(v(i));
    }
    s
}

/// The allocator's registers. `x18`: the platform leaves x18 to the
/// program (Linux; Darwin, Windows and Android reserve it). LR comes last:
/// calls clobber it like any caller-saved register, and a function that
/// gives it a value saves it on entry in its frame record (see
/// `layout_frame`), so it costs no more than a callee-saved register.
pub fn reg_env(x18: bool) -> RegEnv {
    let mut ints: Vec<PReg> = (9..=15).map(x).collect();
    if x18 {
        ints.push(x(18));
    }
    ints.push(x(8));
    ints.extend((0..8).rev().map(x));
    ints.extend((19..=28).map(x));
    ints.push(LR);
    let mut floats: Vec<PReg> = (16..32).map(v).collect();
    floats.extend((0..8).rev().map(v));
    floats.extend((8..16).map(v));
    RegEnv {
        allocatable: [ints, floats],
        callee_saved: callee_saved(),
        partially_saved: partially_saved(),
        vector_units: 2,
    }
}

/// [`reg_env`] for a function that returns an error in [`SWIFT_ERROR`]: it
/// must not restore that register, and the frame saves registers two by two,
/// so it goes without the other one of the pair. `SWIFT_ERROR` itself is one
/// more register it can use between two errors.
pub fn swift_error_env(x18: bool) -> RegEnv {
    let mut env = reg_env(x18);
    env.allocatable[0].retain(|&r| r != x(22));
    env
}

/// The registers of a function that runs inside a Go function
/// ([`forge_ir::CallConv::Go`]): it saves none, and leaves alone those Go
/// reserves: x18 (platform), x26 (closure context), x27 (assembler
/// temporary), x28 (`g`), x29 and x30.
pub fn go_reg_env() -> RegEnv {
    let mut ints: Vec<PReg> = (9..=15).map(x).collect();
    ints.extend((0..=8).rev().map(x));
    ints.extend((19..=25).map(x));
    let mut floats: Vec<PReg> = (16..32).map(v).collect();
    floats.extend((0..16).rev().map(v));
    RegEnv { allocatable: [ints, floats], callee_saved: PRegSet::EMPTY, partially_saved: PRegSet::EMPTY, vector_units: 2 }
}

/// What a call between two functions of [`forge_ir::CallConv::Go`] changes:
/// all of them, with what the linker may use on the way.
pub fn go_clobbers() -> PRegSet {
    let mut s = go_reg_env().allocatable.iter().flatten().fold(PRegSet::EMPTY, |s, &p| s.with(p));
    for p in [X16, X17, LR] {
        s.insert(p);
    }
    s
}

/// What a call of a [`forge_ir::GO_LIGHT_PREFIX`] function changes, besides its
/// result: Go's write barrier keeps every integer register but for x25, and
/// no vector register.
pub fn go_light_clobbers() -> PRegSet {
    let mut s = go_reg_env().allocatable[1].iter().fold(PRegSet::EMPTY, |s, &p| s.with(p));
    for p in [X16, X17, x(25), LR] {
        s.insert(p);
    }
    s
}

/// The registers Go-convention functions take integer arguments in and
/// return integers in: those of Go's ABIInternal, then the other
/// allocatable ones (the caller is Go's compiler, which can fill any).
pub const GO_INTS: [u8; 23] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 19, 20, 21, 22, 23, 24, 25];
/// How many vector registers they use: v0 on.
pub const GO_FLOATS: u8 = 16;

/// [`reg_env`] for a function of `swifttailcc` (the pieces Swift cuts an
/// `async` function into). What it leaves in [`SWIFT_SELF`] and
/// [`SWIFT_ASYNC`] is for the function it jumps to, so it saves neither. The
/// functions it calls do: both registers hold values across calls for free.
/// The registers left of their pairs save each other ([`SWIFT_TAIL_PAIRS`]).
pub fn swift_tail_env(x18: bool) -> RegEnv {
    let mut env = reg_env(x18);
    let free = [SWIFT_SELF, SWIFT_ASYNC];
    let ints = &mut env.allocatable[0];
    ints.retain(|r| !free.contains(r));
    let at = ints.iter().position(|&r| r == x(19)).expect("x19 is allocatable");
    ints.splice(at..at, free);
    for r in free {
        env.callee_saved.remove(r);
    }
    env
}

/// Callee-saved register pairs saved and restored together in the frame
/// prologue/epilogue (`stp`/`ldp`), so using one makes its mate free.
pub const CALLEE_PAIRS: &[(PReg, PReg)] = &[
    (x(19), x(20)),
    (x(21), x(22)),
    (x(23), x(24)),
    (x(25), x(26)),
    (x(27), x(28)),
    (v(8), v(9)),
    (v(10), v(11)),
    (v(12), v(13)),
    (v(14), v(15)),
];

/// [`CALLEE_PAIRS`] with [`swift_tail_env`].
pub const SWIFT_TAIL_PAIRS: &[(PReg, PReg)] = &[
    (x(19), x(21)),
    (x(23), x(24)),
    (x(25), x(26)),
    (x(27), x(28)),
    (v(8), v(9)),
    (v(10), v(11)),
    (v(12), v(13)),
    (v(14), v(15)),
];

/// Allocatable-or-ABI register (appears as an allocator operand). x18
/// counts: where it is reserved, no instruction names it. So does LR, the
/// last allocatable register.
#[inline]
pub fn is_ra_preg(p: PReg) -> bool {
    p.0 < 64 && p != XZR && p != X16 && p != X17 && p != FP
}

pub fn reg_name(p: PReg, is64: bool) -> String {
    if p == SP {
        return "sp".into();
    }
    if p == XZR {
        return if is64 { "xzr".into() } else { "wzr".into() };
    }
    if is_fpr(p) {
        format!("{}{}", if is64 { "d" } else { "s" }, p.0 - 32)
    } else {
        format!("{}{}", if is64 { "x" } else { "w" }, p.0)
    }
}
