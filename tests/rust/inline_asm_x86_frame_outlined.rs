// Must not compile with Forge: `.p2align 4` keeps this `asm!` out of line, where rsp would be a wrapper's.
fn main() {
    let sp: usize;
    unsafe { std::arch::asm!(".p2align 4", "mov {}, rsp", out(reg) sp, options(nomem, nostack, preserves_flags)) };
    println!("{sp:#x}");
}
