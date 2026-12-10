//! Shared registry of `__forge_x86_*` backend pseudo-op intrinsics.
//!
//! Calls to imported functions whose names start with [`X86_INTRINSIC_PREFIX`]
//! are lowered in place by `forge-x86_64` instead of emitting a normal call.
//! Keeping the canonical table in `forge-ir` lets `forge-opt` (purity,
//! `no_write`, inline cost) and `forge-x86_64` (instruction selection) share
//! one source of truth with zero drift.

/// Prefix for backend-lowered x86-64 instruction pseudo-ops.
pub const X86_INTRINSIC_PREFIX: &str = "__forge_x86_";

/// Prefix for in-place x86-64 inline `asm!` blocks (not part of the pseudo-op
/// table; always treated as impure and position-sensitive).
pub const X86_ASM_PREFIX: &str = "__forge_x86_asm_";

/// Immediate suffix rule for a pseudo-op entry.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum X86ImmKind {
    /// Exact symbol `__forge_x86_<name>` with no `_<imm>` suffix.
    None,
    /// `__forge_x86_<name>_<imm>` with any `u8` immediate (`0..=255`).
    U8,
    /// `__forge_x86_<name>_<imm>` with a `u8` immediate strictly below `max`.
    U8Below(u8),
}

/// High-level lowering family of an x86-64 backend pseudo-op.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum X86IntrinsicKind {
    /// Raw fixed-ABI call (`cpuid`, `xgetbv`) with call clobbers.
    RawCall,
    /// Advisory cache prefetch hint (`prefetch`).
    Prefetch,
    /// Two-operand 128-bit SSE/SSSE3/SSE4.1/AES/SHA vector ALU instruction.
    SseBinary,
    /// Two-operand 128-bit SSE/PCLMUL/SHA/SSE4.1 instruction with an immediate byte.
    SseBinaryImm,
    /// One-operand 128-bit SSE/AES/SSE4.1 vector instruction.
    SseUnary,
    /// One-operand 128-bit AES/SSE4.1 vector instruction with an immediate byte.
    SseUnaryImm,
    /// Native SSE reciprocal or reciprocal-square-root estimate.
    SseEstimate,
    /// Native SSE packed float-to-i32 conversion.
    SseConvert,
    /// Native SSE scalar float-to-i32/i64 conversion.
    SseScalarCvtToSi,
    /// SHA-NI `sha256rnds2` (three `v128` inputs, implicit `xmm0`).
    Sha256Rnds2,
    /// BMI1/BMI2 32- or 64-bit three-operand scalar bit manipulation.
    Bmi,
    /// SSE4.2 CRC-32C accumulation (8/16/32/64-bit source).
    Crc32,
    /// Two-operand 256-bit AVX2 integer vector op: `(v256, v256) -> v256`.
    Avx2Binary256,
    /// Two-operand 256-bit AVX2 integer vector op with an immediate byte: `(v256, v256) -> v256`.
    Avx2BinaryImm256,
    /// 256-bit AVX2 packed shift by 128-bit count operand: `(v256, v128) -> v256`.
    Avx2ShiftCount256,
    /// 256-bit AVX2 immediate byte shift (`vpslldq`/`vpsrldq`): `(v256) -> v256`.
    Avx2ShiftImm256,
    /// One-operand 256-bit AVX2 integer vector op (`vpabsb/w/d`): `(v256) -> v256`.
    Avx2Unary256,
    /// One-operand 256-bit AVX2 immediate shuffle/permute (`vpshufd/hw/lw`, `vpermq`): `(v256) -> v256`.
    Avx2UnaryImm256,
    /// 128-bit to 256-bit AVX2 broadcast or sign/zero-extension (`vpbroadcast*`, `vpmovsx/zx*`): `(v128) -> v256`.
    Avx2Widen128To256,
    /// 256-bit AVX2 128-bit lane insert (`vinserti128`): `(v256, v128) -> v256`.
    Avx2Insert128,
    /// 256-bit AVX2 variable byte blend (`vpblendvb`): `(v256, v256, v256) -> v256`.
    Avx2Blendv256,
    /// 256-bit VPCLMULQDQ carry-less multiply of one qword per 128-bit lane
    /// (`+vpclmulqdq`, which implies `+avx`): `(v256, v256) -> v256`.
    Vpclmulqdq256,
    /// 256-bit AVX packed bit test (`vptest` + `setz`/`setc`/`seta`): `(v256, v256) -> i32`.
    AvxPtest256,
    /// Two-operand 128-bit AVX2 variable per-lane shift (`vpsllvd/q`, `vpsrlvd/q`, `vpsravd`): `(v128, v128) -> v128`.
    Avx2Binary128,
    /// FMA3 ternary op (`+fma`): scalar `f32`/`f64`, 128-bit `v128`, or 256-bit `v256`.
    Fma,
    /// 256-bit AVX float two-operand op: `(v256, v256) -> v256`.
    AvxFloatBinary256,
    /// 128-bit AVX float two-operand op: `(v128, v128) -> v128`.
    AvxFloatBinary128,
    /// 256-bit AVX float two-operand immediate op: `(v256, v256) -> v256`.
    AvxFloatBinaryImm256,
    /// 128-bit AVX float two-operand immediate op (e.g. `vcmp*` 0..32): `(v128, v128) -> v128`.
    AvxFloatBinaryImm128,
    /// 256-bit AVX float unary op: `(v256) -> v256`.
    AvxFloatUnary256,
    /// 256-bit AVX float unary immediate op: `(v256) -> v256`.
    AvxFloatUnaryImm256,
    /// 128-bit AVX float unary immediate op (`vpermilps`/`pd`): `(v128) -> v128`.
    AvxFloatUnaryImm128,
    /// Width-changing AVX float conversion (`v128 -> v256` or `v256 -> v128`).
    AvxFloatConvert,
    /// 128-bit or 256-bit AVX variable float blend (`vblendvps`/`vblendvpd`).
    AvxBlendv,
    /// 128-bit or 256-bit AVX sign-bit test (`vtestps`/`vtestpd`): `(v, v) -> i32`.
    AvxVtest,
    /// 256-bit AVX float sign-bit mask extraction (`vmovmskps`/`vmovmskpd`): `(v256) -> i32`.
    AvxMovmsk256,
    /// AVX memory broadcast (`vbroadcastss`/`sd`/`f128`): `(ptr) -> v128|v256`.
    AvxBroadcastMem,
    /// AVX masked float load (`vmaskmovps`/`pd`): `(ptr, mask) -> v128|v256`.
    AvxMaskLoad,
    /// AVX masked float store (`vmaskmovps`/`pd`): `(ptr, mask, val) -> ()`.
    AvxMaskStore,
}

/// Declarative entry in [`X86_INTRINSICS`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct X86IntrinsicSpec {
    /// Suffix after [`X86_INTRINSIC_PREFIX`] (omitting `_<imm>` when `imm != X86ImmKind::None`).
    pub name: &'static str,
    /// Lowering family.
    pub kind: X86IntrinsicKind,
    /// Immediate suffix rule.
    pub imm: X86ImmKind,
    /// Whether the lowered instruction is pure register-to-register with no
    /// memory effects, control flow, or call-clobber overhead.
    pub pure: bool,
}

const fn spec(name: &'static str, kind: X86IntrinsicKind, imm: X86ImmKind, pure: bool) -> X86IntrinsicSpec {
    X86IntrinsicSpec { name, kind, imm, pure }
}

/// Canonical table of all `__forge_x86_*` backend pseudo-ops.
///
/// Extending Forge with new pseudo-ops (such as Phase 2 256-bit `_256` VEX
/// instructions) starts by adding entries here; `forge-opt` picks up their
/// purity automatically and `forge-x86_64`'s lowering tests verify coverage.
pub const X86_INTRINSICS: &[X86IntrinsicSpec] = &[
    // Side-effecting / fixed-ABI instructions (not pure).
    spec("cpuid", X86IntrinsicKind::RawCall, X86ImmKind::None, false),
    spec("xgetbv", X86IntrinsicKind::RawCall, X86ImmKind::None, false),
    spec("prefetch", X86IntrinsicKind::Prefetch, X86ImmKind::None, false),

    // SSE / SSSE3 / SSE4.1 / AES-NI / SHA-NI binary vector ops: (v128, v128) -> v128.
    spec("pmulhw", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("pmulhuw", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("pmaddubsw", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("psignb", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("psignw", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("psignd", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("pmulhrsw", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("packusdw", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("pshufb", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("minps", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("maxps", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("minss", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("maxss", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("minpd", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("maxpd", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("minsd", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("maxsd", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("psllw", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("pslld", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("psllq", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("psrlw", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("psrld", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("psrlq", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("psraw", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("psrad", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("aesenc", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("aesenclast", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("aesdec", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("aesdeclast", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("sha1nexte", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("sha1msg1", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("sha1msg2", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("sha256msg1", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("sha256msg2", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),

    // SSE / PCLMUL / SHA-NI / SSE4.1 binary immediate ops: (v128, v128) -> v128.
    spec("pclmulqdq", X86IntrinsicKind::SseBinaryImm, X86ImmKind::U8, true),
    spec("sha1rnds4", X86IntrinsicKind::SseBinaryImm, X86ImmKind::U8Below(4), true),
    spec("roundss", X86IntrinsicKind::SseBinaryImm, X86ImmKind::U8, true),
    spec("roundsd", X86IntrinsicKind::SseBinaryImm, X86ImmKind::U8, true),
    spec("insertps", X86IntrinsicKind::SseBinaryImm, X86ImmKind::U8, true),
    spec("dpps", X86IntrinsicKind::SseBinaryImm, X86ImmKind::U8, true),
    spec("dppd", X86IntrinsicKind::SseBinaryImm, X86ImmKind::U8, true),
    spec("mpsadbw", X86IntrinsicKind::SseBinaryImm, X86ImmKind::U8, true),
    spec("cmpps", X86IntrinsicKind::SseBinaryImm, X86ImmKind::U8Below(8), true),
    spec("cmpss", X86IntrinsicKind::SseBinaryImm, X86ImmKind::U8Below(8), true),
    spec("cmppd", X86IntrinsicKind::SseBinaryImm, X86ImmKind::U8Below(8), true),
    spec("cmpsd", X86IntrinsicKind::SseBinaryImm, X86ImmKind::U8Below(8), true),

    // AES-NI / SSE4.1 unary vector ops: (v128) -> v128.
    spec("aesimc", X86IntrinsicKind::SseUnary, X86ImmKind::None, true),
    spec("phminposuw", X86IntrinsicKind::SseUnary, X86ImmKind::None, true),

    // AES-NI / SSE4.1 unary immediate ops: (v128) -> v128.
    spec("aeskeygenassist", X86IntrinsicKind::SseUnaryImm, X86ImmKind::U8, true),
    spec("roundps", X86IntrinsicKind::SseUnaryImm, X86ImmKind::U8, true),
    spec("roundpd", X86IntrinsicKind::SseUnaryImm, X86ImmKind::U8, true),

    // Native SSE estimates: (v128) -> v128.
    spec("rcpps", X86IntrinsicKind::SseEstimate, X86ImmKind::None, true),
    spec("rcpss", X86IntrinsicKind::SseEstimate, X86ImmKind::None, true),
    spec("rsqrtps", X86IntrinsicKind::SseEstimate, X86ImmKind::None, true),
    spec("rsqrtss", X86IntrinsicKind::SseEstimate, X86ImmKind::None, true),

    // Native SSE packed float-to-i32 conversions: (v128) -> v128.
    spec("cvtps2dq", X86IntrinsicKind::SseConvert, X86ImmKind::None, true),
    spec("cvttps2dq", X86IntrinsicKind::SseConvert, X86ImmKind::None, true),
    spec("cvtpd2dq", X86IntrinsicKind::SseConvert, X86ImmKind::None, true),
    spec("cvttpd2dq", X86IntrinsicKind::SseConvert, X86ImmKind::None, true),

    // Native SSE scalar float-to-int conversions: (v128) -> i32|i64.
    spec("cvtss2si", X86IntrinsicKind::SseScalarCvtToSi, X86ImmKind::None, true),
    spec("cvttss2si", X86IntrinsicKind::SseScalarCvtToSi, X86ImmKind::None, true),
    spec("cvtss2si64", X86IntrinsicKind::SseScalarCvtToSi, X86ImmKind::None, true),
    spec("cvttss2si64", X86IntrinsicKind::SseScalarCvtToSi, X86ImmKind::None, true),
    spec("cvtsd2si", X86IntrinsicKind::SseScalarCvtToSi, X86ImmKind::None, true),
    spec("cvttsd2si", X86IntrinsicKind::SseScalarCvtToSi, X86ImmKind::None, true),
    spec("cvtsd2si64", X86IntrinsicKind::SseScalarCvtToSi, X86ImmKind::None, true),
    spec("cvttsd2si64", X86IntrinsicKind::SseScalarCvtToSi, X86ImmKind::None, true),

    // SHA-NI ternary: (v128, v128, v128) -> v128.
    spec("sha256rnds2", X86IntrinsicKind::Sha256Rnds2, X86ImmKind::None, true),

    // BMI1 / BMI2 scalar bit manipulation: (i32|i64, i32|i64) -> i32|i64.
    spec("bextr_32", X86IntrinsicKind::Bmi, X86ImmKind::None, true),
    spec("bextr_64", X86IntrinsicKind::Bmi, X86ImmKind::None, true),
    spec("bzhi_32", X86IntrinsicKind::Bmi, X86ImmKind::None, true),
    spec("bzhi_64", X86IntrinsicKind::Bmi, X86ImmKind::None, true),
    spec("pdep_32", X86IntrinsicKind::Bmi, X86ImmKind::None, true),
    spec("pdep_64", X86IntrinsicKind::Bmi, X86ImmKind::None, true),
    spec("pext_32", X86IntrinsicKind::Bmi, X86ImmKind::None, true),
    spec("pext_64", X86IntrinsicKind::Bmi, X86ImmKind::None, true),

    // SSE4.2 CRC-32C accumulation: (i32, i8|i16|i32) -> i32 / (i64, i64) -> i64.
    spec("crc32_8", X86IntrinsicKind::Crc32, X86ImmKind::None, true),
    spec("crc32_16", X86IntrinsicKind::Crc32, X86ImmKind::None, true),
    spec("crc32_32", X86IntrinsicKind::Crc32, X86ImmKind::None, true),
    spec("crc32_64", X86IntrinsicKind::Crc32, X86ImmKind::None, true),

    // AVX2 256-bit integer binary ops: (v256, v256) -> v256.
    spec("vpaddsb_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpaddsw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpaddusb_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpaddusw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpsubsb_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpsubsw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpsubusb_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpsubusw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpavgb_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpavgw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpsignb_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpsignw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpsignd_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpmulhw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpmulhuw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpmulhrsw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpmuludq_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpmuldq_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpmaddwd_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpmaddubsw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpsadbw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vphaddw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vphaddd_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vphaddsw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vphsubw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vphsubd_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vphsubsw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpsllvd_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpsllvq_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpsrlvd_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpsrlvq_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpsravd_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpshufb_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpacksswb_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpackssdw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpackuswb_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpackusdw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpunpcklbw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpunpcklwd_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpunpckldq_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpunpcklqdq_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpunpckhbw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpunpckhwd_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpunpckhdq_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpunpckhqdq_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpermd_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),

    // AVX2 256-bit integer binary immediate ops: (v256, v256) -> v256.
    spec("vpalignr_256", X86IntrinsicKind::Avx2BinaryImm256, X86ImmKind::U8, true),
    spec("vpblendw_256", X86IntrinsicKind::Avx2BinaryImm256, X86ImmKind::U8, true),
    spec("vpblendd_256", X86IntrinsicKind::Avx2BinaryImm256, X86ImmKind::U8, true),
    spec("vperm2i128_256", X86IntrinsicKind::Avx2BinaryImm256, X86ImmKind::U8, true),
    spec("vmpsadbw_256", X86IntrinsicKind::Avx2BinaryImm256, X86ImmKind::U8, true),

    // VPCLMULQDQ 256-bit carry-less multiply (`+vpclmulqdq`): (v256, v256) -> v256.
    spec("vpclmulqdq_256", X86IntrinsicKind::Vpclmulqdq256, X86ImmKind::U8, true),

    // AVX2 256-bit packed shift by 128-bit count operand: (v256, v128) -> v256.
    spec("vpsllw_256", X86IntrinsicKind::Avx2ShiftCount256, X86ImmKind::None, true),
    spec("vpslld_256", X86IntrinsicKind::Avx2ShiftCount256, X86ImmKind::None, true),
    spec("vpsllq_256", X86IntrinsicKind::Avx2ShiftCount256, X86ImmKind::None, true),
    spec("vpsrlw_256", X86IntrinsicKind::Avx2ShiftCount256, X86ImmKind::None, true),
    spec("vpsrld_256", X86IntrinsicKind::Avx2ShiftCount256, X86ImmKind::None, true),
    spec("vpsrlq_256", X86IntrinsicKind::Avx2ShiftCount256, X86ImmKind::None, true),
    spec("vpsraw_256", X86IntrinsicKind::Avx2ShiftCount256, X86ImmKind::None, true),
    spec("vpsrad_256", X86IntrinsicKind::Avx2ShiftCount256, X86ImmKind::None, true),

    // AVX2 256-bit in-lane byte shifts by immediate: (v256) -> v256.
    spec("vpslldq_256", X86IntrinsicKind::Avx2ShiftImm256, X86ImmKind::U8, true),
    spec("vpsrldq_256", X86IntrinsicKind::Avx2ShiftImm256, X86ImmKind::U8, true),

    // AVX2 256-bit unary integer ops: (v256) -> v256.
    spec("vpabsb_256", X86IntrinsicKind::Avx2Unary256, X86ImmKind::None, true),
    spec("vpabsw_256", X86IntrinsicKind::Avx2Unary256, X86ImmKind::None, true),
    spec("vpabsd_256", X86IntrinsicKind::Avx2Unary256, X86ImmKind::None, true),

    // AVX2 256-bit unary immediate ops: (v256) -> v256.
    spec("vpshufd_256", X86IntrinsicKind::Avx2UnaryImm256, X86ImmKind::U8, true),
    spec("vpshufhw_256", X86IntrinsicKind::Avx2UnaryImm256, X86ImmKind::U8, true),
    spec("vpshuflw_256", X86IntrinsicKind::Avx2UnaryImm256, X86ImmKind::U8, true),
    spec("vpermq_256", X86IntrinsicKind::Avx2UnaryImm256, X86ImmKind::U8, true),

    // AVX2 128-bit -> 256-bit broadcasts & sign/zero-extensions: (v128) -> v256.
    spec("vpbroadcastb_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpbroadcastw_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpbroadcastd_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpbroadcastq_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpmovsxbw_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpmovsxbd_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpmovsxbq_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpmovsxwd_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpmovsxwq_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpmovsxdq_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpmovzxbw_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpmovzxbd_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpmovzxbq_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpmovzxwd_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpmovzxwq_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpmovzxdq_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),

    // AVX2 128-bit lane insert into 256-bit vector: (v256, v128) -> v256.
    spec("vinserti128_256", X86IntrinsicKind::Avx2Insert128, X86ImmKind::U8Below(2), true),

    // AVX2 256-bit variable byte blend: (v256, v256, v256) -> v256.
    spec("vpblendvb_256", X86IntrinsicKind::Avx2Blendv256, X86ImmKind::None, true),

    // AVX 256-bit packed bit test: (v256, v256) -> i32.
    spec("vptestz_256", X86IntrinsicKind::AvxPtest256, X86ImmKind::None, true),
    spec("vptestc_256", X86IntrinsicKind::AvxPtest256, X86ImmKind::None, true),
    spec("vptestnzc_256", X86IntrinsicKind::AvxPtest256, X86ImmKind::None, true),

    // AVX2 128-bit variable per-lane shifts: (v128, v128) -> v128.
    spec("vpsllvd_128", X86IntrinsicKind::Avx2Binary128, X86ImmKind::None, true),
    spec("vpsllvq_128", X86IntrinsicKind::Avx2Binary128, X86ImmKind::None, true),
    spec("vpsrlvd_128", X86IntrinsicKind::Avx2Binary128, X86ImmKind::None, true),
    spec("vpsrlvq_128", X86IntrinsicKind::Avx2Binary128, X86ImmKind::None, true),
    spec("vpsravd_128", X86IntrinsicKind::Avx2Binary128, X86ImmKind::None, true),

    // FMA3 (`+fma`): scalar (f32/f64 x 3) -> f32/f64, 128-bit (v128 x 3) -> v128, 256-bit (v256 x 3) -> v256.
    spec("vfmadd_ss", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmadd_sd", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmsub_ss", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmsub_sd", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfnmadd_ss", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfnmadd_sd", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfnmsub_ss", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfnmsub_sd", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmadd_ps_128", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmadd_pd_128", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmsub_ps_128", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmsub_pd_128", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfnmadd_ps_128", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfnmadd_pd_128", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfnmsub_ps_128", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfnmsub_pd_128", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmaddsub_ps_128", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmaddsub_pd_128", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmsubadd_ps_128", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmsubadd_pd_128", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmadd_ps_256", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmadd_pd_256", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmsub_ps_256", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmsub_pd_256", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfnmadd_ps_256", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfnmadd_pd_256", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfnmsub_ps_256", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfnmsub_pd_256", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmaddsub_ps_256", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmaddsub_pd_256", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmsubadd_ps_256", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmsubadd_pd_256", X86IntrinsicKind::Fma, X86ImmKind::None, true),

    // AVX 256-bit float binary ops (`+avx`): (v256, v256) -> v256.
    spec("minps_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("maxps_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("minpd_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("maxpd_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("haddps_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("haddpd_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("hsubps_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("hsubpd_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("addsubps_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("addsubpd_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("unpcklps_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("unpckhps_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("unpcklpd_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("unpckhpd_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("permilvar_ps_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("permilvar_pd_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),

    // AVX 128-bit float binary ops (`+avx`): (v128, v128) -> v128.
    spec("permilvar_ps_128", X86IntrinsicKind::AvxFloatBinary128, X86ImmKind::None, true),
    spec("permilvar_pd_128", X86IntrinsicKind::AvxFloatBinary128, X86ImmKind::None, true),

    // AVX 256-bit float binary immediate ops (`+avx`): (v256, v256) -> v256.
    spec("cmpps_256", X86IntrinsicKind::AvxFloatBinaryImm256, X86ImmKind::U8Below(32), true),
    spec("cmppd_256", X86IntrinsicKind::AvxFloatBinaryImm256, X86ImmKind::U8Below(32), true),
    spec("dpps_256", X86IntrinsicKind::AvxFloatBinaryImm256, X86ImmKind::U8, true),
    spec("blendps_256", X86IntrinsicKind::AvxFloatBinaryImm256, X86ImmKind::U8, true),
    spec("blendpd_256", X86IntrinsicKind::AvxFloatBinaryImm256, X86ImmKind::U8, true),
    spec("shufps_256", X86IntrinsicKind::AvxFloatBinaryImm256, X86ImmKind::U8, true),
    spec("shufpd_256", X86IntrinsicKind::AvxFloatBinaryImm256, X86ImmKind::U8, true),
    spec("perm2f128_256", X86IntrinsicKind::AvxFloatBinaryImm256, X86ImmKind::U8, true),

    // AVX 128-bit float binary immediate ops (`+avx`, 0..32 predicates): (v128, v128) -> v128.
    spec("vcmpps_128", X86IntrinsicKind::AvxFloatBinaryImm128, X86ImmKind::U8Below(32), true),
    spec("vcmppd_128", X86IntrinsicKind::AvxFloatBinaryImm128, X86ImmKind::U8Below(32), true),
    spec("vcmpss", X86IntrinsicKind::AvxFloatBinaryImm128, X86ImmKind::U8Below(32), true),
    spec("vcmpsd", X86IntrinsicKind::AvxFloatBinaryImm128, X86ImmKind::U8Below(32), true),

    // AVX 256-bit float unary ops (`+avx`): (v256) -> v256.
    spec("rcpps_256", X86IntrinsicKind::AvxFloatUnary256, X86ImmKind::None, true),
    spec("rsqrtps_256", X86IntrinsicKind::AvxFloatUnary256, X86ImmKind::None, true),
    spec("movsldup_256", X86IntrinsicKind::AvxFloatUnary256, X86ImmKind::None, true),
    spec("movshdup_256", X86IntrinsicKind::AvxFloatUnary256, X86ImmKind::None, true),
    spec("movddup_256", X86IntrinsicKind::AvxFloatUnary256, X86ImmKind::None, true),
    spec("cvtdq2ps_256", X86IntrinsicKind::AvxFloatUnary256, X86ImmKind::None, true),
    spec("cvtps2dq_256", X86IntrinsicKind::AvxFloatUnary256, X86ImmKind::None, true),
    spec("cvttps2dq_256", X86IntrinsicKind::AvxFloatUnary256, X86ImmKind::None, true),

    // AVX 256-bit float unary immediate ops (`+avx`): (v256) -> v256.
    spec("roundps_256", X86IntrinsicKind::AvxFloatUnaryImm256, X86ImmKind::U8, true),
    spec("roundpd_256", X86IntrinsicKind::AvxFloatUnaryImm256, X86ImmKind::U8, true),
    spec("permilps_256", X86IntrinsicKind::AvxFloatUnaryImm256, X86ImmKind::U8, true),
    spec("permilpd_256", X86IntrinsicKind::AvxFloatUnaryImm256, X86ImmKind::U8, true),

    // AVX 128-bit float unary immediate ops (`+avx`): (v128) -> v128.
    spec("permilps_128", X86IntrinsicKind::AvxFloatUnaryImm128, X86ImmKind::U8, true),
    spec("permilpd_128", X86IntrinsicKind::AvxFloatUnaryImm128, X86ImmKind::U8, true),

    // AVX width-changing float conversions (`+avx`).
    spec("cvtdq2pd_256", X86IntrinsicKind::AvxFloatConvert, X86ImmKind::None, true),
    spec("cvtps2pd_256", X86IntrinsicKind::AvxFloatConvert, X86ImmKind::None, true),
    spec("cvtpd2dq_256", X86IntrinsicKind::AvxFloatConvert, X86ImmKind::None, true),
    spec("cvttpd2dq_256", X86IntrinsicKind::AvxFloatConvert, X86ImmKind::None, true),
    spec("cvtpd2ps_256", X86IntrinsicKind::AvxFloatConvert, X86ImmKind::None, true),

    // AVX variable float blends (`+avx`, `is4`): (v, v, mask) -> v.
    spec("blendvps_128", X86IntrinsicKind::AvxBlendv, X86ImmKind::None, true),
    spec("blendvpd_128", X86IntrinsicKind::AvxBlendv, X86ImmKind::None, true),
    spec("blendvps_256", X86IntrinsicKind::AvxBlendv, X86ImmKind::None, true),
    spec("blendvpd_256", X86IntrinsicKind::AvxBlendv, X86ImmKind::None, true),

    // AVX sign-bit tests (`+avx`): (v, v) -> i32.
    spec("vtestz_ps_128", X86IntrinsicKind::AvxVtest, X86ImmKind::None, true),
    spec("vtestc_ps_128", X86IntrinsicKind::AvxVtest, X86ImmKind::None, true),
    spec("vtestnzc_ps_128", X86IntrinsicKind::AvxVtest, X86ImmKind::None, true),
    spec("vtestz_pd_128", X86IntrinsicKind::AvxVtest, X86ImmKind::None, true),
    spec("vtestc_pd_128", X86IntrinsicKind::AvxVtest, X86ImmKind::None, true),
    spec("vtestnzc_pd_128", X86IntrinsicKind::AvxVtest, X86ImmKind::None, true),
    spec("vtestz_ps_256", X86IntrinsicKind::AvxVtest, X86ImmKind::None, true),
    spec("vtestc_ps_256", X86IntrinsicKind::AvxVtest, X86ImmKind::None, true),
    spec("vtestnzc_ps_256", X86IntrinsicKind::AvxVtest, X86ImmKind::None, true),
    spec("vtestz_pd_256", X86IntrinsicKind::AvxVtest, X86ImmKind::None, true),
    spec("vtestc_pd_256", X86IntrinsicKind::AvxVtest, X86ImmKind::None, true),
    spec("vtestnzc_pd_256", X86IntrinsicKind::AvxVtest, X86ImmKind::None, true),

    // AVX 256-bit float sign-bit mask extraction (`+avx`): (v256) -> i32.
    spec("movmskps_256", X86IntrinsicKind::AvxMovmsk256, X86ImmKind::None, true),
    spec("movmskpd_256", X86IntrinsicKind::AvxMovmsk256, X86ImmKind::None, true),

    // AVX memory broadcasts (`+avx`, read memory -> not pure): (ptr) -> v128|v256.
    spec("broadcastss_128", X86IntrinsicKind::AvxBroadcastMem, X86ImmKind::None, false),
    spec("broadcastss_256", X86IntrinsicKind::AvxBroadcastMem, X86ImmKind::None, false),
    spec("broadcastsd_256", X86IntrinsicKind::AvxBroadcastMem, X86ImmKind::None, false),
    spec("broadcastf128_256", X86IntrinsicKind::AvxBroadcastMem, X86ImmKind::None, false),

    // AVX masked float loads (`+avx`, read memory -> not pure): (ptr, mask) -> v128|v256.
    spec("maskload_ps_128", X86IntrinsicKind::AvxMaskLoad, X86ImmKind::None, false),
    spec("maskload_pd_128", X86IntrinsicKind::AvxMaskLoad, X86ImmKind::None, false),
    spec("maskload_ps_256", X86IntrinsicKind::AvxMaskLoad, X86ImmKind::None, false),
    spec("maskload_pd_256", X86IntrinsicKind::AvxMaskLoad, X86ImmKind::None, false),

    // AVX masked float stores (`+avx`, write memory -> not pure): (ptr, mask, val) -> ().
    spec("maskstore_ps_128", X86IntrinsicKind::AvxMaskStore, X86ImmKind::None, false),
    spec("maskstore_pd_128", X86IntrinsicKind::AvxMaskStore, X86ImmKind::None, false),
    spec("maskstore_ps_256", X86IntrinsicKind::AvxMaskStore, X86ImmKind::None, false),
    spec("maskstore_pd_256", X86IntrinsicKind::AvxMaskStore, X86ImmKind::None, false),
];

/// Resolves a `__forge_x86_*` symbol name against [`X86_INTRINSICS`].
///
/// Returns the matching [`X86IntrinsicSpec`] and, for immediate-suffixed ops,
/// the parsed `u8` immediate (already validated against [`X86ImmKind`]).
pub fn lookup_x86_intrinsic(symbol: &str) -> Option<(&'static X86IntrinsicSpec, Option<u8>)> {
    let rest = symbol.strip_prefix(X86_INTRINSIC_PREFIX)?;
    if rest.starts_with("asm_") {
        return None;
    }
    if let Some(s) = X86_INTRINSICS.iter().find(|s| s.imm == X86ImmKind::None && s.name == rest) {
        return Some((s, None));
    }
    let (base, raw_imm) = rest.rsplit_once('_')?;
    let imm = raw_imm.parse::<u8>().ok()?;
    let s = X86_INTRINSICS.iter().find(|s| s.imm != X86ImmKind::None && s.name == base)?;
    match s.imm {
        X86ImmKind::U8 => Some((s, Some(imm))),
        X86ImmKind::U8Below(max) if imm < max => Some((s, Some(imm))),
        X86ImmKind::None | X86ImmKind::U8Below(_) => None,
    }
}

/// Whether `symbol` names a pure register-to-register `__forge_x86_*` pseudo-op.
#[inline]
pub fn is_pure_x86_intrinsic(symbol: &str) -> bool {
    lookup_x86_intrinsic(symbol).is_some_and(|(s, _)| s.pure)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn registry_has_unique_names_and_roundtrips() {
        let mut seen = HashSet::new();
        for entry in X86_INTRINSICS {
            assert!(seen.insert(entry.name), "duplicate x86 intrinsic name `{}`", entry.name);
            let sample = match entry.imm {
                X86ImmKind::None => format!("{X86_INTRINSIC_PREFIX}{}", entry.name),
                X86ImmKind::U8 | X86ImmKind::U8Below(_) => format!("{X86_INTRINSIC_PREFIX}{}_0", entry.name),
            };
            let (found, imm) = lookup_x86_intrinsic(&sample)
                .unwrap_or_else(|| panic!("failed to resolve `{sample}`"));
            assert_eq!(found, entry);
            assert_eq!(imm.is_some(), entry.imm != X86ImmKind::None);
            assert_eq!(is_pure_x86_intrinsic(&sample), entry.pure);

            if let X86ImmKind::U8Below(max) = entry.imm {
                let valid = format!("{X86_INTRINSIC_PREFIX}{}_{}", entry.name, max - 1);
                assert!(lookup_x86_intrinsic(&valid).is_some(), "`{valid}` should be valid");
                let invalid = format!("{X86_INTRINSIC_PREFIX}{}_{max}", entry.name);
                assert!(lookup_x86_intrinsic(&invalid).is_none(), "`{invalid}` should be rejected");
            }
        }
    }

    #[test]
    fn impure_and_non_intrinsic_symbols_are_not_pure() {
        for sym in [
            "__forge_x86_cpuid",
            "__forge_x86_xgetbv",
            "__forge_x86_prefetch",
            "__forge_x86_asm_90",
            "__forge_x86_aes_sbox",
            "__forge_x86_cmpps_8",
            "__forge_x86_sha1rnds4_4",
            "__forge_x86_avx2_nonexistent",
            "__forge_x86_unknown",
            "memcpy",
        ] {
            assert!(!is_pure_x86_intrinsic(sym), "`{sym}` must not be classified as pure");
        }
    }
}
