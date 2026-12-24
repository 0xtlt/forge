//! Shared registry of `__forge_a64_*` backend pseudo-op intrinsics.
//!
//! Calls to imported functions whose names start with [`A64_INTRINSIC_PREFIX`]
//! are lowered in place by `forge-aarch64` instead of emitting a normal call.
//! Keeping the canonical names in `forge-ir` lets `forge-opt` (purity, inline
//! cost) and `forge-aarch64` (instruction selection) share one source of truth
//! with zero drift.

/// Prefix for backend-lowered AArch64 instruction pseudo-ops.
pub const A64_INTRINSIC_PREFIX: &str = "__forge_a64_";

/// Prefix for in-place AArch64 inline `asm!` blocks (not part of the
/// pseudo-op registry; always treated as impure).
pub const A64_ASM_PREFIX: &str = "__forge_a64_asm_";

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

/// Canonical table of the pure static `__forge_a64_<mnemonic>` pseudo-ops:
/// fused half-precision multiply-add, JavaScript conversion, CRC32, crypto
/// extension, NEON dot product, and 8-bit integer matrix multiply-accumulate
/// instructions.
///
/// The remaining backend pseudo-ops are the encoded forms handled by
/// [`is_intrinsic`]: `xar_<imm>`, `ldst_<hex8>`, and `raw_<hex8>_<fields...>`.
pub const A64_INTRINSICS: &[A64IntrinsicSpec] = &[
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

/// Whether `word` — an AArch64 instruction encoding with its register fields
/// zero — is a pure register-only instruction the frontend emits through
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
        || word & 0x9F80_0400 == 0x0F00_0400 // AdvSIMD vector shift/insert immediate
        || word & 0xDF80_0400 == 0x5F00_0400 // AdvSIMD scalar shift/insert immediate
        || word & 0xBF20_F400 == 0x2E00_8400 // AdvSIMD three same RDM (sqrdmlah/sqrdmlsh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn registry_xar_raw_and_rejections() {
        let mut seen = HashSet::new();
        for entry in A64_INTRINSICS {
            assert!(seen.insert(entry.name));
            let sym = format!("{A64_INTRINSIC_PREFIX}{}", entry.name);
            assert!(is_intrinsic(&sym) && is_pure(&sym) == entry.pure && !is_intrinsic(entry.name));
        }
        for sym in ["__forge_a64_xar_0", "__forge_a64_xar_63"] { assert!(is_intrinsic(sym) && is_pure(sym)); }
        for sym in ["__forge_a64_xar_", "__forge_a64_xar_00", "__forge_a64_xar_64", "__forge_a64_asm_fma", "__forge_a64_raw_1f000000", "memcpy"] {
            assert!(!is_intrinsic(sym) && !is_pure(sym), "{sym}");
        }
        for w in [0x1F00_0000u32, 0x4E20_0C00, 0x6E40_8400, 0x2E60_2800, 0x0E60_C000, 0x2F08_5400, 0x7F41_5400] {
            let sym = format!("{A64_INTRINSIC_PREFIX}raw_{w:08x}_Dnm_v128v128v128");
            assert!(is_intrinsic(&sym) && is_pure(&sym), "{sym}");
        }
        for w in [0xF940_0000u32, 0x4C40_7000, 0xD503_201F, 0xD53B_4200, 0xAB00_0000, 0x1F80_0000] {
            let sym = format!("{A64_INTRINSIC_PREFIX}raw_{w:08x}_Dn");
            assert!(is_intrinsic(&sym) && !is_pure(&sym), "{sym}");
        }
        assert!(is_intrinsic("__forge_a64_ldst_4c407000") && !is_pure("__forge_a64_ldst_4c407000"));
    }
}
