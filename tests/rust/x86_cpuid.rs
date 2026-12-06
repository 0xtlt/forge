// `cpuid` (direct, and through std's feature detection) on x86-64.

#[cfg(target_arch = "x86_64")]
fn main() {
    use std::arch::x86_64::*;
    let l0 = __cpuid(0);
    let mut vendor = Vec::new();
    for r in [l0.ebx, l0.edx, l0.ecx] {
        vendor.extend_from_slice(&r.to_le_bytes());
    }
    println!("max leaf {} vendor {:?}", l0.eax, String::from_utf8_lossy(&vendor));
    let l1 = __cpuid(1);
    // Only the features Forge keeps (popcnt, aes, sha): unsupported bits are hidden.
    let l7 = __cpuid_count(7, 0);
    println!(
        "leaf1 eax {:08x} ebx {:08x} edx {:08x} popcnt {} aes {} sha {}",
        l1.eax,
        l1.ebx & 0x00ff_ffff,
        l1.edx,
        l1.ecx >> 23 & 1,
        l1.ecx >> 25 & 1,
        l7.ebx >> 29 & 1,
    );
    #[cfg(all(windows, target_env = "gnu"))]
    {
        let seven = __cpuid_count(7, 0);
        println!("Win64 feature bits {:08x} {:08x} {:08x} {:08x}", l1.ecx, seven.ebx, seven.ecx, seven.edx);
    }
    let x = __cpuid(0x8000_0000);
    println!("max ext {:08x}", x.eax);
    let x1 = __cpuid(0x8000_0001);
    println!("ext1 edx {:08x} lzcnt {}", x1.edx, x1.ecx >> 5 & 1);
    let mut brand = Vec::new();
    for leaf in 0x8000_0002u32..=0x8000_0004 {
        let r = __cpuid(leaf);
        for v in [r.eax, r.ebx, r.ecx, r.edx] {
            brand.extend_from_slice(&v.to_le_bytes());
        }
    }
    println!("brand {:?}", String::from_utf8_lossy(&brand).trim_end_matches('\0'));
    println!(
        "sse2 {} popcnt {} aes {} sha {} lzcnt {}",
        is_x86_feature_detected!("sse2"),
        is_x86_feature_detected!("popcnt"),
        is_x86_feature_detected!("aes"),
        is_x86_feature_detected!("sha"),
        is_x86_feature_detected!("lzcnt"),
    );
    #[cfg(all(windows, target_env = "gnu"))]
    println!(
        "sse3 {} ssse3 {} sse4.1 {} sse4.2 {} avx {} avx2 {} bmi1 {} bmi2 {} fma {} aes {}",
        is_x86_feature_detected!("sse3"),
        is_x86_feature_detected!("ssse3"),
        is_x86_feature_detected!("sse4.1"),
        is_x86_feature_detected!("sse4.2"),
        is_x86_feature_detected!("avx"),
        is_x86_feature_detected!("avx2"),
        is_x86_feature_detected!("bmi1"),
        is_x86_feature_detected!("bmi2"),
        is_x86_feature_detected!("fma"),
        is_x86_feature_detected!("aes"),
    );
    // Code behind detection that Forge compiles: generic operations only.
    #[target_feature(enable = "popcnt")]
    unsafe fn pop(x: u64) -> i32 {
        _popcnt64(x as i64)
    }
    #[target_feature(enable = "lzcnt")]
    unsafe fn lz(x: u64) -> u64 {
        _lzcnt_u64(x)
    }
    #[target_feature(enable = "avx2")]
    unsafe fn avx2_guard() {
        _mm256_zeroupper();
    }
    let x = std::hint::black_box(0x00f0_1234_5678_9abcu64);
    if is_x86_feature_detected!("popcnt") {
        println!("popcnt {}", unsafe { pop(x) });
    }
    if is_x86_feature_detected!("lzcnt") {
        println!("lzcnt {}", unsafe { lz(x) });
    }
    if is_x86_feature_detected!("avx2") {
        unsafe { avx2_guard() };
    }
    println!("avx2_guard ok");
    // Callee-saved registers survive the instruction.
    let mut keep = [0u64; 6];
    for (i, k) in keep.iter_mut().enumerate() {
        *k = std::hint::black_box(i as u64 * 0x1111_1111_1111 + 7);
    }
    let mut acc = 0u32;
    for leaf in 0..4u32 {
        let r = __cpuid_count(std::hint::black_box(leaf), 0);
        acc = acc.wrapping_add(r.eax ^ r.ebx.rotate_left(3));
        keep[leaf as usize] = keep[leaf as usize].wrapping_add(keep[5]);
    }
    println!("keep {:x?} {}", keep, acc != 0);
}

#[cfg(not(target_arch = "x86_64"))]
fn main() {
    println!("not x86_64");
}
