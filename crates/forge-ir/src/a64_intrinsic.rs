//! Shared registry of `__forge_a64_*` backend pseudo-op intrinsics.
//!
//! Calls to imported functions whose names start with [`A64_INTRINSIC_PREFIX`]
//! are lowered in place by `forge-aarch64` instead of emitting a normal call.
//! Keeping the canonical names in `forge-ir` lets `forge-opt` (purity, inline
//! cost) and `forge-aarch64` (instruction selection) share one source of truth
//! with zero drift.

/// Register-only CRC updates. The first operand is the old accumulator.
/// A write to Wd clears the high half even when its C lvalue is 64 bits.
/// Keep inline assembly impure even for an unused result.
pub fn crc_asm(mnemonic: &str, accumulator: crate::Type, data: crate::Type) -> Option<String> {
    use crate::Type::{I32, I64};
    let word: u32 = match mnemonic {
        "crc32b" => 0x1ac0_4000,
        "crc32h" => 0x1ac0_4400,
        "crc32w" => 0x1ac0_4800,
        "crc32x" => 0x9ac0_4c00,
        "crc32cb" => 0x1ac0_5000,
        "crc32ch" => 0x1ac0_5400,
        "crc32cw" => 0x1ac0_5800,
        "crc32cx" => 0x9ac0_5c00,
        _ => return None,
    };
    let width = |ty| match ty {
        I32 => Some('i'),
        I64 => Some('l'),
        _ => None,
    };
    let r = width(accumulator)?;
    let m = width(data)?;
    if word >> 31 != u32::from(data == I64) {
        return None;
    }
    Some(format!("{A64_ASM_PREFIX}{word:08x}_Dnm_{r}{r}{m}"))
}

#[test]
fn crc_assembly_checks_register_widths_and_names() {
    use crate::Type::{I16, I32, I64};
    assert_eq!(
        crc_asm("crc32b", I64, I32).as_deref(),
        Some("__forge_a64_asm_1ac04000_Dnm_lli")
    );
    assert_eq!(
        crc_asm("crc32cx", I32, I64).as_deref(),
        Some("__forge_a64_asm_9ac05c00_Dnm_iil")
    );
    assert!(crc_asm("crc32x", I32, I32).is_none());
    assert!(crc_asm("crc32b", I16, I32).is_none());
    assert!(crc_asm("crc32", I64, I32).is_none());
}

/// Prefix for backend-lowered AArch64 instruction pseudo-ops.
pub const A64_INTRINSIC_PREFIX: &str = "__forge_a64_";

/// Prefix for in-place AArch64 inline `asm!` blocks (not part of the
/// pseudo-op registry; always treated as impure).
pub const A64_ASM_PREFIX: &str = "__forge_a64_asm_";

/// The pseudo-op that stores `x0` to `x30`, `sp` and the address of the code
/// itself, in that order, from its argument on, for a stack walk that starts
/// in the function. Like an inline `asm!` block, it must stay where it is: in
/// another function, it would describe a frame that is gone when the walk
/// reads it.
pub const A64_SAVE_REGISTERS: &str = "__forge_a64_save_registers";

/// The pseudo-op for a Linux system call: its number, then up to six
/// arguments, all `i64`, and the `i64` the kernel returns. The kernel may access any
/// memory. Conservatively clobber all SIMD registers for SVE callers.
pub const A64_SYSCALL: &str = "__forge_a64_syscall";

/// The encoding of `svc #0`.
pub const SVC: u32 = 0xd400_0001;

/// The encoding of `xpaclri`, which removes the pointer authentication code
/// from the address in `x30` (a `nop` on a processor without them). As the
/// instruction of a block with a result and an argument
/// (`__forge_a64_asm_d50320ff_Dn_ll`), it does so to any register.
pub const XPACLRI: u32 = 0xd503_20ff;

/// Declarative entry in [`A64_INTRINSICS`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct A64IntrinsicSpec {
    /// Suffix after [`A64_INTRINSIC_PREFIX`].
    pub name: &'static str,
    /// Whether the lowered instruction only computes its results from its
    /// operands: it reads and writes no memory or other state, never traps
    /// and never transfers control.
    pub pure: bool,
}

const fn spec(name: &'static str) -> A64IntrinsicSpec {
    A64IntrinsicSpec { name, pure: true }
}

/// Static `__forge_a64_<mnemonic>` pseudo-ops cover prefetch hints,
/// fused half-precision multiply-add, JavaScript conversion, CRC32, crypto
/// extension, NEON dot product, and 8-bit integer matrix multiply-accumulate
/// instructions.
///
/// The remaining backend pseudo-ops are the encoded forms handled by
/// [`is_intrinsic`]: `xar_<imm>`, `ldst_<hex8>`, and `raw_<hex8>_<fields...>`.
pub const A64_INTRINSICS: &[A64IntrinsicSpec] = &[
    A64IntrinsicSpec { name: "prefetch", pure: false },
    spec("fma16"),
    spec("fjcvtzs"),
    spec("crc32b"),
    spec("crc32h"),
    spec("crc32w"),
    spec("crc32x"),
    spec("crc32cb"),
    spec("crc32ch"),
    spec("crc32cw"),
    spec("crc32cx"),
    spec("sha1c"),
    spec("sha1p"),
    spec("sha1m"),
    spec("sha1su0"),
    spec("sha256h"),
    spec("sha256h2"),
    spec("sha256su1"),
    spec("sha1h"),
    spec("sha1su1"),
    spec("sha256su0"),
    spec("aese"),
    spec("aesd"),
    spec("aesmc"),
    spec("aesimc"),
    spec("pmull64"),
    spec("sha512h"),
    spec("sha512h2"),
    spec("sha512su1"),
    spec("sha512su0"),
    spec("rax1"),
    spec("eor3"),
    spec("bcax"),
    spec("sdot_2s"),
    spec("sdot_4s"),
    spec("udot_2s"),
    spec("udot_4s"),
    spec("usdot_2s"),
    spec("usdot_4s"),
    spec("smmla"),
    spec("ummla"),
    spec("usmmla"),
];

/// Whether `symbol` names an AArch64 backend pseudo-op intrinsic.
#[inline]
pub fn is_intrinsic(symbol: &str) -> bool {
    classify(symbol).is_some()
}

/// Whether `symbol` names a pure AArch64 backend pseudo-op intrinsic.
#[inline]
pub fn is_pure(symbol: &str) -> bool {
    classify(symbol) == Some(true)
}

/// `Some(pure)` for a backend pseudo-op symbol, `None` for anything else
/// (including inline `asm!` blocks).
fn classify(symbol: &str) -> Option<bool> {
    let rest = symbol.strip_prefix(A64_INTRINSIC_PREFIX)?;
    // Inline `asm!` blocks share the encoding shape but are never pseudo-ops.
    if rest.starts_with("asm_") {
        return None;
    }
    if let Some(entry) = A64_INTRINSICS.iter().find(|s| s.name == rest) {
        return Some(entry.pure);
    }
    if let Some(imm) = rest.strip_prefix("xar_") {
        // Mirrors `CryptoOp::from_name`: canonical decimal in `0..64`.
        return (!imm.is_empty()
            && imm.bytes().all(|b| b.is_ascii_digit())
            && imm.parse::<u8>().is_ok_and(|n| n < 64 && imm.len() == if n < 10 { 1 } else { 2 }))
        .then_some(true);
    }
    if let Some(hex) = rest.strip_prefix("ldst_") {
        return parse_hex8(hex).map(|_| false);
    }
    if let Some(spec) = rest.strip_prefix("raw_") {
        let (hex, fields) = spec.split_once('_')?;
        let word = parse_hex8(hex)?;
        return (!fields.is_empty()).then(|| is_pure_raw_word(word));
    }
    None
}

fn parse_hex8(s: &str) -> Option<u32> {
    (s.len() == 8 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| u32::from_str_radix(s, 16).ok())
        .flatten()
}

/// Whether `word` - an AArch64 instruction encoding with its register fields
/// zero - is a pure register-only instruction the frontend emits through
/// `__forge_a64_raw_*`: AdvSIMD data processing or scalar floating-point
/// three-source fused multiply-add. Loads/stores, inline assembly, system
/// instructions and flag-setting integer operations are rejected.
fn is_pure_raw_word(word: u32) -> bool {
    // Floating-point data-processing (3 source): fmadd/fmsub/fnmadd/fnmsub,
    // FP32/FP64/FP16 (type 10 is unallocated).
    if word & 0xFF00_0000 == 0x1F00_0000 && (word >> 22) & 3 != 2 {
        return true;
    }
    word & 0x9F20_0400 == 0x0E20_0400 // AdvSIMD three same
        || word & 0x9F3E_0C00 == 0x0E20_0800 // AdvSIMD two-register miscellaneous
        || word & 0x9F20_0C00 == 0x0E20_0000 // AdvSIMD three different (widening)
        || word & 0x9F3E_0C00 == 0x0E30_0800 // AdvSIMD across lanes
        || word & 0xDF3E_0C00 == 0x5E30_0800 // AdvSIMD scalar pairwise
        || word & 0x9F80_0400 == 0x0F00_0400 // AdvSIMD vector shift/insert immediate
        || word & 0xDF80_0400 == 0x5F00_0400 // AdvSIMD scalar shift/insert immediate
        || word & 0xBF20_F400 == 0x2E00_8400 // AdvSIMD three same RDM (sqrdmlah/sqrdmlsh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn registry_has_unique_names_and_roundtrips() {
        let mut seen = HashSet::new();
        for entry in A64_INTRINSICS {
            assert!(seen.insert(entry.name), "duplicate aarch64 intrinsic name `{}`", entry.name);
            let symbol = format!("{A64_INTRINSIC_PREFIX}{}", entry.name);
            assert!(is_intrinsic(&symbol), "failed to resolve `{symbol}`");
            assert_eq!(is_pure(&symbol), entry.pure, "`{symbol}`");
            assert!(!is_intrinsic(entry.name), "`{}` is not an intrinsic", entry.name);
        }
        assert_eq!(A64_INTRINSICS.len(), 42);
    }

    #[test]
    fn xar_immediates_use_the_canonical_decimal_form() {
        for sym in [
            "__forge_a64_xar_0",
            "__forge_a64_xar_9",
            "__forge_a64_xar_10",
            "__forge_a64_xar_63",
        ] {
            assert!(is_intrinsic(sym) && is_pure(sym), "`{sym}`");
        }
        for sym in [
            "__forge_a64_xar_",
            "__forge_a64_xar_00",
            "__forge_a64_xar_07",
            "__forge_a64_xar_064",
            "__forge_a64_xar_64",
            "__forge_a64_xar_99",
            "__forge_a64_xar_256",
            "__forge_a64_xar_-1",
            "__forge_a64_xar_0x1",
        ] {
            assert!(!is_intrinsic(sym) && !is_pure(sym), "`{sym}`");
        }
    }

    #[test]
    fn raw_words_classify_emitted_pure_families() {
        // One sample from every family the frontend emits as `raw_*`.
        for word in [
            0x1F00_0000u32, // fmadd s
            0x1F40_0000, // fmadd d
            0x4E20_0C00, // sqadd.16b
            0x6E20_0C00, // uqadd.16b
            0x4E20_CC00, // fmla.4s
            0x4E60_CC00, // fmla.2d
            0x6E40_8400, // sqrdmlah.8h
            0x2E60_2800, // uaddlp.4h
            0x4EA1_D800, // frecpe.4s
            0x4E21_A800, // fcvtns.4s
            0x0E60_C000, // smull.4s
            0x0EE0_E000, // pmull
            0x4EA0_BC00, // addp.4s
            0x6E20_C400, // fmaxnmp.4s
            0x6E30_F800, // fmaxv.4s
            0x7E30_F800, // fmaxp.2s (to a scalar)
            0x4F3C_E400, // scvtf.4s #4
            0x2F08_5400, // sli.8b #0
            0x6F09_5400, // sli.16b #1
            0x0F0F_9400, // sqshrn.8b #1
            0x4F00_0400, // movi.16b #0
            0x7F41_5400, // sli d0, d0, #1
            0x5F41_5400, // shl d0, d0, #1
        ] {
            let sym = format!("{A64_INTRINSIC_PREFIX}raw_{word:08x}_Dnm_v128v128v128");
            assert!(is_intrinsic(&sym), "`{sym}`");
            assert!(is_pure(&sym), "`{sym}` is pure");
        }
    }

    #[test]
    fn raw_and_ldst_impure_words_are_not_pure() {
        for word in [
            0xF940_0000u32, // ldr x0, [x0]
            0xF900_0000, // str x0, [x0]
            0xA940_07E0, // ldp x0, x1, [sp]
            0xA900_07E0, // stp x0, x1, [sp]
            0xC8DF_FC00, // ldar x0, [x0]
            0xC89F_FC00, // stlr x0, [x0]
            0x4C40_7000, // ld1 v0.16b, [x0]
            0x4C40_0000, // ld2 {v0.16b, v1.16b}, [x0]
            0xD503_201F, // nop
            0xD503_3BBF, // dmb ish
            0xD503_3FDF, // isb
            0xD503_3F9F, // dsb sy
            0xD53B_4200, // mrs x0, nzcv
            0xD51B_4200, // msr nzcv, x0
            0xAB00_0000, // adds x0, x0, x0
            0xEB00_0000, // subs x0, x0, x0
            0xEB00_001F, // cmp x0, x0
            0x9A80_0000, // csel x0, x0, x0, eq
            0x1E60_2000, // fcmp d0, d0
            0x8B00_0000, // add x0, x0, x0
            0x1F80_0000, // unallocated scalar FP 3-source type
        ] {
            let sym = format!("{A64_INTRINSIC_PREFIX}raw_{word:08x}_Dn");
            assert!(is_intrinsic(&sym), "`{sym}` is still an intrinsic");
            assert!(!is_pure(&sym), "`{sym}` must not be pure");
        }
        for sym in ["__forge_a64_ldst_4c407000", "__forge_a64_ldst_4c400000"] {
            assert!(is_intrinsic(sym));
            assert!(!is_pure(sym));
        }
    }

    #[test]
    fn asm_and_malformed_symbols_are_not_intrinsics() {
        for sym in [
            "__forge_a64_asm_1f000000_dnma_f32f32f32f32",
            "__forge_a64_asm_fma",
            "__forge_a64_",
            "__forge_a64_unknown",
            "__forge_a64_ldst_",
            "__forge_a64_ldst_4c40000",
            "__forge_a64_ldst_zzzzzzzz",
            "__forge_a64_raw_1f000000",
            "__forge_a64_raw_1f000000_",
            "__forge_a64_raw_1f00000_dnma",
            "__forge_a64_raw_zzzzzzzz_dn",
            "fma16",
            "memcpy",
        ] {
            assert!(!is_intrinsic(sym), "`{sym}`");
            assert!(!is_pure(sym), "`{sym}`");
        }
    }
}
