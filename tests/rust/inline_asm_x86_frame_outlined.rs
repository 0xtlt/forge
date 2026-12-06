// Must not compile with Forge: r11 keeps this `asm!` out of line, where rsp would be a wrapper's.
fn main() {
    let sp: usize;
    unsafe { std::arch::asm!("mov r11, rsp", out("r11") sp, options(nomem, nostack, preserves_flags)) };
    println!("{sp:#x}");
}
