//! Loop guards over two blocks, emitted from fixed machine code (shared by
//! `ccmp_guard.rs` and `ccmp_guard_off.rs`), and a way to run the result.

use forge_aarch64::inst::*;
use forge_aarch64::regs::{x, xr, zr};


pub fn emit(blocks: &[&[MInst]]) -> Vec<u32> {
    use forge_aarch64::emit::{EmitCtx, finish};
    use forge_aarch64::lower::{LowerCtx, MBlock};
    use forge_aarch64::regs::reg_env;

    let module = forge_ir::parse::parse_module("func @f(i64) -> i64 export {\nblock0(a: i64):\n  return a\n}\n").unwrap();
    let (_, f) = module.defined_funcs().next().unwrap();
    let mut lc = LowerCtx::default();
    lc.call_infos.push(CallInfo { uses: forge_codegen::PRegSet::EMPTY.with(x(0)), ..Default::default() });
    for (id, block) in blocks.iter().enumerate() {
        let start = lc.insts.len() as u32;
        lc.insts.extend_from_slice(block);
        lc.mblocks.push(MBlock { id: id as u32, start, end: lc.insts.len() as u32, ..Default::default() });
        lc.emit_seq.push(id as u32);
    }
    lc.num_mblock_ids = blocks.len() as u32;
    let cf = finish(&mut lc, &mut EmitCtx::default(), &reg_env(false), f, &module.decls).unwrap();
    cf.code.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()
}

pub fn is_ccmp(w: u32) -> bool {
    w & 0x3fe0_0410 == 0x3a40_0000
}

pub fn is_bcond(w: u32) -> bool {
    w & 0xff00_0010 == 0x5400_0000
}

pub fn cmp(n: u8, m: u8) -> MInst {
    MInst::AluRRR { op: AluOp::Subs, sz: Size::X, rd: zr(), rn: xr(n), rm: xr(m) }
}

pub fn cmp_imm(n: u8, imm: u16) -> MInst {
    MInst::AluRRImm12 { op: AluOp::Subs, sz: Size::X, rd: zr(), rn: xr(n), imm, lsl12: false }
}

pub fn add_imm(d: u8, n: u8, imm: u16) -> MInst {
    MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: xr(d), rn: xr(n), imm, lsl12: false }
}

pub fn br(c: Cond, taken: u32, not_taken: u32) -> MInst {
    MInst::CondBr { kind: CondBrKind::Cond(c), taken, not_taken }
}

pub const RET: MInst = MInst::Ret { info: 0 };

/// The guard of a loop placed after the loop, as rustc's block order
/// leaves it (syn's `Cursor` skipping the empty groups), with the guard
/// `guard; b.c2 exit` and the exit `exit; ret`:
///
/// ```text
///     0: cbz x3, 4               entry: x3 = 0 takes the other way out
///     1: b 3                     to the loop body
///     2: <guard>; b.c2 5         only the latch leads here
///     3: add x0, x0, #1; cmp x0, x2; b.c1 2; b 5   body and latch
///     4: add x0, x0, #50; ret    another way out (see `other`)
///     5: <exit>; ret             the loop's exit
/// ```
/// (6 to 9: the critical edges, split.) `entry`: 4, or where block 4
/// goes instead of returning: the guard (2) or the loop body (3).
pub fn rotated_blocks(entry: u32, far: bool, c1: Cond, c2: Cond, guard: &[MInst], exit: &[MInst]) -> Vec<u32> {
    let mut g = guard.to_vec();
    g.push(br(c2, 6, 7));
    let mut out = exit.to_vec();
    out.push(RET);
    let entry_to_guard = entry == 2;
    let mut away = other(far);
    if entry != 4 {
        *away.last_mut().unwrap() = MInst::Jump { target: entry };
    }
    let entry = MInst::CondBr { kind: CondBrKind::Zero(xr(3), Size::X), taken: 4, not_taken: 1 };
    // (Unused: a block of its own that nothing reaches.)
    let split_to_guard: &[MInst] = if entry_to_guard { &[MInst::Jump { target: 2 }] } else { &[RET] };
    emit(&[
        &[entry],
        &[MInst::Jump { target: 3 }],
        &g,
        &[add_imm(0, 0, 1), cmp(0, 2), br(c1, if entry_to_guard { 9 } else { 2 }, 8)],
        &away,
        &out,
        &[MInst::Jump { target: 5 }],
        &[MInst::Jump { target: 3 }],
        &[MInst::Jump { target: 5 }],
        split_to_guard,
    ])
}

pub fn rotated(far: bool, c1: Cond, c2: Cond, guard: MInst, exit: &[MInst]) -> Vec<u32> {
    rotated_blocks(4, far, c1, c2, &[guard], exit)
}

/// The other way out: `add x0, x0, #50; ret`, after 64 instructions that
/// change nothing it returns when `far` (the exit is then too far for
/// block placement to move it after the loop: the latch keeps its `b`).
fn other(far: bool) -> Vec<MInst> {
    let mut v = vec![add_imm(5, 5, 1); if far { 64 } else { 0 }];
    v.extend([add_imm(0, 0, 50), RET]);
    v
}

/// What `rotated` computes, with the guard `cmp x0, <rhs>` and the exit
/// `add x0, x0, #100`. Also the pair (c1, c2) of each turn that ends at the
/// latch or the guard: `seen[c1 + 2 * c2]`, both evaluated. None: more than 64 turns.
pub fn rotated_model(c1: Cond, c2: Cond, rhs: Option<u64>, [mut i, n, k, t]: [u64; 4], seen: &mut [bool; 4]) -> Option<u64> {
    if t == 0 {
        return Some(i.wrapping_add(50));
    }
    for _ in 0..64 {
        i = i.wrapping_add(1);
        let (a, b) = (holds(c1, i, k), holds(c2, i, rhs.unwrap_or(n)));
        seen[usize::from(a) + 2 * usize::from(b)] = true;
        if !a {
            return Some(i.wrapping_add(100));
        }
        if b {
            return Some(i.wrapping_add(100));
        }
    }
    None
}

/// The adjacent guard with a `b` after it: the guard's block falls after
/// the latch's, its branch goes back.
///
/// ```text
///     0: cbz x3, 4               entry
///     1: (falls into 2)
///     2: add x0, x0, #1; cmp x0, x2; b.c1 5      latch: out
///     3: <guard>; b.c2 2; b 5                    guard: back
///     4: add x0, x0, #50; ret    (see `other`)
///     5: <exit>; ret
/// ```
/// (6 to 8: the critical edges, split.)
pub fn adjacent_blocks(far: bool, c1: Cond, c2: Cond, guard: &[MInst], exit: &[MInst]) -> Vec<u32> {
    let mut g = guard.to_vec();
    g.push(br(c2, 7, 8));
    let mut out = exit.to_vec();
    out.push(RET);
    emit(&[
        &[MInst::CondBr { kind: CondBrKind::Zero(xr(3), Size::X), taken: 4, not_taken: 1 }],
        &[MInst::Jump { target: 2 }],
        &[add_imm(0, 0, 1), cmp(0, 2), br(c1, 6, 3)],
        &g,
        &other(far),
        &out,
        &[MInst::Jump { target: 5 }],
        &[MInst::Jump { target: 2 }],
        &[MInst::Jump { target: 5 }],
    ])
}

pub fn adjacent(far: bool, c1: Cond, c2: Cond, guard: MInst, exit: &[MInst]) -> Vec<u32> {
    adjacent_blocks(far, c1, c2, &[guard], exit)
}

/// What `adjacent` computes (as `rotated_model`).
pub fn adjacent_model(c1: Cond, c2: Cond, rhs: Option<u64>, [mut i, n, k, t]: [u64; 4], seen: &mut [bool; 4]) -> Option<u64> {
    if t == 0 {
        return Some(i.wrapping_add(50));
    }
    for _ in 0..64 {
        i = i.wrapping_add(1);
        let (a, b) = (holds(c1, i, k), holds(c2, i, rhs.unwrap_or(n)));
        seen[usize::from(a) + 2 * usize::from(b)] = true;
        if a {
            return Some(i.wrapping_add(100));
        }
        if !b {
            return Some(i.wrapping_add(100));
        }
    }
    None
}

/// `cmp a, b; b.<c>` taken?
pub fn holds(c: Cond, a: u64, b: u64) -> bool {
    let r = a.wrapping_sub(b);
    let (n, z, cf) = ((r as i64) < 0, r == 0, a >= b);
    let v = (a as i64).checked_sub(b as i64).is_none();
    match c {
        Cond::Eq => z,
        Cond::Ne => !z,
        Cond::Hs => cf,
        Cond::Lo => !cf,
        Cond::Mi => n,
        Cond::Pl => !n,
        Cond::Vs => v,
        Cond::Vc => !v,
        Cond::Hi => cf && !z,
        Cond::Ls => !(cf && !z),
        Cond::Ge => n == v,
        Cond::Lt => n != v,
        Cond::Gt => !z && n == v,
        Cond::Le => !(!z && n == v),
        Cond::Al => true,
    }
}

pub const CONDS: [Cond; 14] = [
    Cond::Eq, Cond::Ne, Cond::Hs, Cond::Lo, Cond::Mi, Cond::Pl, Cond::Vs,
    Cond::Vc, Cond::Hi, Cond::Ls, Cond::Ge, Cond::Lt, Cond::Gt, Cond::Le,
];

/// Machine code that can be called, on Apple Arm64.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub struct Jit {
    ptr: *mut u8,
    len: usize,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
impl Jit {
    pub fn new(words: &[u32]) -> Jit {
        use std::ffi::c_void;
        unsafe extern "C" {
            fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
            fn pthread_jit_write_protect_np(enabled: i32);
            fn sys_icache_invalidate(start: *mut c_void, len: usize);
        }
        const PROT_RWX: i32 = 1 | 2 | 4;
        const MAP_PRIVATE_ANON_JIT: i32 = 0x0002 | 0x1000 | 0x0800;
        let len = (words.len() * 4).next_multiple_of(16384);
        unsafe {
            let ptr = mmap(std::ptr::null_mut(), len, PROT_RWX, MAP_PRIVATE_ANON_JIT, -1, 0);
            assert!(!ptr.is_null() && ptr as isize != -1, "mmap failed");
            pthread_jit_write_protect_np(0);
            std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, ptr as *mut u8, words.len() * 4);
            pthread_jit_write_protect_np(1);
            sys_icache_invalidate(ptr, words.len() * 4);
            Jit { ptr: ptr as *mut u8, len }
        }
    }

    pub fn call(&self, args: [u64; 4]) -> u64 {
        let f: extern "C" fn(u64, u64, u64, u64) -> u64 = unsafe { std::mem::transmute(self.ptr) };
        f(args[0], args[1], args[2], args[3])
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
impl Drop for Jit {
    fn drop(&mut self) {
        unsafe extern "C" {
            fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
        }
        unsafe { munmap(self.ptr as *mut _, self.len) };
    }
}

/// Inputs `[i, n, k, t]` around the edges of every condition (signed and
/// unsigned), each loop ending within a few turns.
pub fn inputs() -> Vec<[u64; 4]> {
    let edge = [0u64, 1, 2, 3, 5, 7, 0x7fff_fffe, 0x7fff_ffff_ffff_fffe, 0x7fff_ffff_ffff_ffff, u64::MAX - 1, u64::MAX];
    let mut v = Vec::new();
    for &i in &edge {
        for d in [0u64, 1, 2, 3] {
            for &n in &edge {
                v.push([i, n, i.wrapping_add(d), 1]);
                v.push([i, i.wrapping_add(d), n, 1]);
            }
        }
    }
    v.push([3, 4, 5, 0]);
    v
}
