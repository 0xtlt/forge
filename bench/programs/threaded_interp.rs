// Direct-threaded bytecode interpreter modeled on `wasmi` handler dispatch:
// each opcode handler decodes operands from `ip`, updates register state,
// loads the next handler function pointer, and chains via an indirect sibling
// tail call returning a niche `NonZeroU8` status.
//
// Runs in bounded 2,000-hop chunks per call so a baseline without indirect TCO
// still completes cleanly for apples-to-apples timing and Ir comparison while
// exposing the full frame-push/pop overhead.

use std::hint::black_box;
use std::num::NonZeroU8;

type Status = NonZeroU8;

#[cfg(target_arch = "x86_64")]
type Handler = extern "sysv64" fn(
    ip: *const Inst,
    regs: *mut u64,
    acc: u64,
    cnt: u64,
    aux0: u64,
    aux1: u64,
) -> Status;

#[cfg(not(target_arch = "x86_64"))]
type Handler = fn(
    ip: *const Inst,
    regs: *mut u64,
    acc: u64,
    cnt: u64,
    aux0: u64,
    aux1: u64,
) -> Status;

#[repr(C)]
#[derive(Copy, Clone)]
struct Inst {
    handler: Handler,
    imm: i64,
}

macro_rules! def_handler {
    (fn $name:ident($ip:ident, $regs:ident, $acc:ident, $cnt:ident, $aux0:ident, $aux1:ident) $body:block) => {
        #[cfg(target_arch = "x86_64")]
        #[inline(never)]
        extern "sysv64" fn $name(
            $ip: *const Inst,
            $regs: *mut u64,
            $acc: u64,
            $cnt: u64,
            $aux0: u64,
            $aux1: u64,
        ) -> Status $body

        #[cfg(not(target_arch = "x86_64"))]
        #[inline(never)]
        fn $name(
            $ip: *const Inst,
            $regs: *mut u64,
            $acc: u64,
            $cnt: u64,
            $aux0: u64,
            $aux1: u64,
        ) -> Status $body
    };
}

def_handler!(fn op_add(ip, regs, acc, cnt, aux0, aux1) {
    unsafe {
        let imm = (*ip).imm as u64;
        let next_ip = ip.add(1);
        ((*next_ip).handler)(next_ip, regs, acc.wrapping_add(imm), cnt, aux0, aux1)
    }
});

def_handler!(fn op_xor_rot(ip, regs, acc, cnt, aux0, aux1) {
    unsafe {
        let imm = (*ip).imm as u64;
        let next_ip = ip.add(1);
        let acc = acc.rotate_left(7) ^ imm ^ aux0;
        ((*next_ip).handler)(next_ip, regs, acc, cnt, aux0, aux1)
    }
});

def_handler!(fn op_store_add(ip, regs, acc, cnt, aux0, aux1) {
    unsafe {
        let slot = ((*ip).imm as usize) & 7;
        let prev = *regs.add(slot);
        let next_val = prev.wrapping_add(acc ^ aux1);
        *regs.add(slot) = next_val;
        let next_ip = ip.add(1);
        ((*next_ip).handler)(next_ip, regs, next_val, cnt, aux0.wrapping_add(1), aux1)
    }
});

def_handler!(fn op_branch_nz(ip, regs, acc, cnt, aux0, aux1) {
    unsafe {
        let next_ip = if cnt > 1 {
            ip.offset((*ip).imm as isize)
        } else {
            ip.add(1)
        };
        ((*next_ip).handler)(next_ip, regs, acc, cnt - 1, aux0, aux1)
    }
});

def_handler!(fn op_halt(_ip, regs, acc, _cnt, aux0, _aux1) {
    unsafe {
        *regs = acc ^ aux0;
    }
    NonZeroU8::new(1).unwrap()
});

fn main() {
    let rounds: u64 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(50_000);
    let program = [
        Inst { handler: op_add, imm: 17 },
        Inst { handler: op_xor_rot, imm: 0x9e37_79b9 },
        Inst { handler: op_store_add, imm: 3 },
        Inst { handler: op_branch_nz, imm: -3 },
        Inst { handler: op_halt, imm: 0 },
    ];
    let code = black_box(&program);
    let mut regs = [1u64, 2, 3, 4, 5, 6, 7, 8];
    let mut total = 0u64;
    // 500 loop iterations * 4 ops/iter = 2,000 indirect tail-call hops per round
    // (100,000,000 total dispatches at the default 50,000 rounds).
    let iters = black_box(500u64);
    for r in 0..rounds {
        let status = (code[0].handler)(code.as_ptr(), regs.as_mut_ptr(), total, iters, r, 0x517c_c1b7);
        total = regs[0].wrapping_add(u64::from(status.get()));
    }
    println!("{total:016x}");
}
