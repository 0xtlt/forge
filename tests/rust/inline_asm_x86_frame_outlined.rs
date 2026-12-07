// Must not compile with Forge: data in another section keeps this `asm!` out of line, where rsp would be a wrapper's.
fn main() {
    let sp: usize;
    #[cfg(target_vendor = "apple")]
    unsafe { std::arch::asm!(".pushsection __TEXT,__const", ".byte 1", ".popsection", "mov {}, rsp", out(reg) sp, options(nomem, nostack, preserves_flags)) };
    #[cfg(not(target_vendor = "apple"))]
    unsafe { std::arch::asm!(".pushsection .rodata", ".byte 1", ".popsection", "mov {}, rsp", out(reg) sp, options(nomem, nostack, preserves_flags)) };
    println!("{sp:#x}");
}
