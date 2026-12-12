//! The optional WebAssembly features of a wasm32 module.
//!
//! One bitset serves both ends of the wasm32 pipeline. As
//! [`ModuleDecls::wasm_features`](crate::ModuleDecls::wasm_features) it is
//! what the module may use (the target features enabled for it). As
//! `forge_codegen::UnwindInfo::Wasm::features_used` it is what one compiled
//! function does use, which the object writer declares in the
//! `target_features` section. Keeping the bits here lets the frontend, the
//! optimizer and `forge-wasm` share them with no drift.

use std::fmt;
use std::ops::{BitOr, BitOrAssign};

/// A set of optional WebAssembly features, one bit each.
///
/// The features Forge's wasm32 code uses unconditionally (bulk memory,
/// sign extension, saturating conversions, ...) are not here: a module
/// cannot be without them.
#[derive(Copy, Clone, Default, PartialEq, Eq, Hash)]
pub struct WasmFeatures(u8);

impl WasmFeatures {
    /// `simd128`: the `0xFD` vector instructions and the `v128` type.
    pub const SIMD128: Self = Self(1 << 0);
    /// `relaxed-simd`: the `0xFD 0x100..=0x113` instructions.
    pub const RELAXED_SIMD: Self = Self(1 << 1);
    /// `tail-call`: `return_call` and `return_call_indirect`.
    pub const TAIL_CALL: Self = Self(1 << 2);
    /// `atomics`: the `0xFE` instructions, shared memory and real
    /// thread-local storage.
    pub const ATOMICS: Self = Self(1 << 3);
    /// `exception-handling`: `try_table`, `throw`, `throw_ref` and `exnref`.
    pub const EXCEPTION_HANDLING: Self = Self(1 << 4);

    /// Every feature, in bit order, with its LLVM target-feature name (the
    /// one of `-C target-feature` and of the `target_features` section) and
    /// its keyword in the text form of a module.
    pub const ALL: [(Self, &'static str, &'static str); 5] = [
        (Self::SIMD128, "simd128", "wasm_simd"),
        (Self::RELAXED_SIMD, "relaxed-simd", "wasm_relaxed_simd"),
        (Self::TAIL_CALL, "tail-call", "wasm_tail_call"),
        (Self::ATOMICS, "atomics", "wasm_atomics"),
        (Self::EXCEPTION_HANDLING, "exception-handling", "wasm_exception_handling"),
    ];

    const KNOWN: u8 = (1 << Self::ALL.len()) - 1;

    /// No feature.
    #[inline]
    pub const fn empty() -> Self {
        Self(0)
    }

    /// The set as a byte: bit `i` is `ALL[i]`.
    #[inline]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// The set of a byte [`bits`](Self::bits) returned; `None` when it has
    /// a bit no feature owns.
    #[inline]
    pub const fn from_bits(bits: u8) -> Option<Self> {
        if bits & !Self::KNOWN == 0 { Some(Self(bits)) } else { None }
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Whether every feature of `other` is in the set.
    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    #[inline]
    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    #[inline]
    pub fn remove(&mut self, other: Self) {
        self.0 &= !other.0;
    }

    /// Adds (`on`) or removes the features of `other`.
    #[inline]
    pub fn set(&mut self, other: Self, on: bool) {
        if on {
            self.insert(other);
        } else {
            self.remove(other);
        }
    }

    /// The feature of an LLVM target-feature name (`"tail-call"`).
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.iter().find(|(_, n, _)| *n == name).map(|&(feature, _, _)| feature)
    }

    /// The feature of a text-form keyword (`"wasm_tail_call"`).
    pub fn from_keyword(keyword: &str) -> Option<Self> {
        Self::ALL.iter().find(|(_, _, k)| *k == keyword).map(|&(feature, _, _)| feature)
    }

    /// The LLVM target-feature names of the set, in bit order.
    pub fn names(self) -> impl Iterator<Item = &'static str> {
        Self::ALL.iter().filter(move |(feature, _, _)| self.contains(*feature)).map(|&(_, name, _)| name)
    }

    /// The text-form keywords of the set, in bit order.
    pub fn keywords(self) -> impl Iterator<Item = &'static str> {
        Self::ALL.iter().filter(move |(feature, _, _)| self.contains(*feature)).map(|&(_, _, keyword)| keyword)
    }
}

impl BitOr for WasmFeatures {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for WasmFeatures {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl fmt::Debug for WasmFeatures {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("WasmFeatures(")?;
        for (i, name) in self.names().enumerate() {
            if i > 0 {
                f.write_str(" | ")?;
            }
            f.write_str(name)?;
        }
        f.write_str(")")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_names_and_keywords_are_one_table() {
        let mut all = WasmFeatures::empty();
        for (i, &(feature, name, keyword)) in WasmFeatures::ALL.iter().enumerate() {
            assert_eq!(feature.bits(), 1 << i, "{name}");
            assert_eq!(WasmFeatures::from_name(name), Some(feature));
            assert_eq!(WasmFeatures::from_keyword(keyword), Some(feature));
            assert_eq!(WasmFeatures::from_bits(feature.bits()), Some(feature));
            assert!(keyword.starts_with("wasm_"), "{keyword}");
            assert!(!all.contains(feature), "{name} is given twice");
            all |= feature;
        }
        // The bit and the keyword every earlier module already carries.
        assert_eq!(WasmFeatures::SIMD128.bits(), 1);
        assert_eq!(WasmFeatures::SIMD128.keywords().collect::<Vec<_>>(), ["wasm_simd"]);
        assert_eq!(all.bits(), 0x1F);
        assert_eq!(WasmFeatures::from_bits(0x1F), Some(all));
        assert_eq!(WasmFeatures::from_bits(0x20), None);
        assert_eq!(WasmFeatures::from_bits(0xFF), None);
        assert_eq!(WasmFeatures::from_name("bulk-memory"), None);
        assert_eq!(WasmFeatures::from_keyword("simd128"), None);
        assert_eq!(
            all.names().collect::<Vec<_>>(),
            ["simd128", "relaxed-simd", "tail-call", "atomics", "exception-handling"]
        );
    }

    #[test]
    fn set_operations() {
        let mut set = WasmFeatures::default();
        assert!(set.is_empty() && set == WasmFeatures::empty());
        assert!(set.contains(WasmFeatures::empty()));
        set.insert(WasmFeatures::TAIL_CALL);
        set |= WasmFeatures::ATOMICS;
        assert!(set.contains(WasmFeatures::TAIL_CALL) && set.contains(WasmFeatures::ATOMICS));
        assert!(set.contains(WasmFeatures::TAIL_CALL | WasmFeatures::ATOMICS));
        assert!(!set.contains(WasmFeatures::TAIL_CALL | WasmFeatures::SIMD128));
        set.set(WasmFeatures::SIMD128, true);
        set.set(WasmFeatures::ATOMICS, false);
        set.remove(WasmFeatures::EXCEPTION_HANDLING);
        assert_eq!(set, WasmFeatures::SIMD128 | WasmFeatures::TAIL_CALL);
        assert_eq!(format!("{set:?}"), "WasmFeatures(simd128 | tail-call)");
        assert_eq!(format!("{:?}", WasmFeatures::empty()), "WasmFeatures()");
    }
}
