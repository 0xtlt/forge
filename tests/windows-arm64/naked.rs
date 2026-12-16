use std::arch::naked_asm;
use std::hint::black_box;

#[inline(never)]
extern "C" fn leaf(x: u64) -> u64 {
    black_box(x).wrapping_mul(7)
}

#[unsafe(naked)]
#[unsafe(link_section = ".q1code")]
#[unsafe(no_mangle)]
extern "C" fn add_then_tail(x: u64) -> u64 {
    naked_asm!("add x0, x0, #{add}", "b {leaf}", add = const 13, leaf = sym leaf)
}

#[unsafe(naked)]
extern "C" fn add_const<const N: u64>(x: u64) -> u64 {
    naked_asm!("add x0, x0, #{n}", "ret", n = const N)
}

fn main() {
    assert_eq!(black_box(add_then_tail)(black_box(5)), 126);
    assert_eq!(black_box(add_const::<3>)(black_box(5)), 8);
    assert_eq!(black_box(add_const::<9>)(black_box(5)), 14);
    println!("naked calls with symbol, constant and section operands agree");
}
