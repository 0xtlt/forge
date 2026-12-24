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

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum X86IntrinsicKind {
    RawCall, Prefetch, Fence,
    SseBinary, SseBinaryImm, SseUnary, SseUnaryImm, SseEstimate, SseConvert, SseScalarCvtToSi, Sha256Rnds2,
    Bmi, Crc32,
    Avx2Binary256, Avx2BinaryImm256, Avx2ShiftCount256, Avx2ShiftImm256, Avx2Unary256, Avx2UnaryImm256,
    Avx2Widen128To256, Avx2Insert128, Avx2Blendv256, AvxVnni, Avx2GatherD256, Vpclmulqdq256, AvxPtest256, Avx2Binary128,
    Fma, AvxFloatBinary256, AvxFloatBinary128, AvxFloatBinaryImm256, AvxFloatBinaryImm128,
    AvxFloatUnary256, AvxFloatUnaryImm256, AvxFloatUnaryImm128, AvxFloatConvert,
    F16cExtend, F16cTruncate, AvxBlendv, AvxVtest, AvxMovmsk256, AvxBroadcastMem, AvxMaskLoad, AvxMaskStore,
    EvexBinary, EvexBinaryImm, EvexUnaryImm, EvexUnary, EvexInsert, EvexTernary, EvexTernaryImm,
    EvexFma, EvexMadd52, EvexDot, EvexShiftCount, EvexCmpMask, EvexBlendMask,
    EvexCompress, EvexExpand, EvexNarrow, EvexUnaryMask, EvexPermuteZero, EvexMaskLoad, EvexMaskStore,
}

/// CPU features an x86-64 pseudo-op requires beyond its kind's baseline gate.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct X86Req(u16);

impl X86Req {
    pub const NONE: Self = Self(0);
    pub const F: Self = Self(1);
    pub const BW: Self = Self(1 | 2);
    pub const DQ: Self = Self(1 | 4);
    pub const VL: Self = Self(8);
    pub const IFMA: Self = Self(1 | 16);
    pub const VPCLMULQDQ: Self = Self(1 | 32);
    pub const VBMI: Self = Self(1 | 64);
    pub const VPOPCNTDQ: Self = Self(1 | 128);
    pub const BF16: Self = Self(1 | 256);
    pub const CD: Self = Self(1 | 512);

    #[must_use]
    pub const fn with(self, other: Self) -> Self { Self(self.0 | other.0) }
    pub const fn contains(self, other: Self) -> bool { self.0 & other.0 == other.0 }
    pub const fn avx512f(self) -> bool { self.0 & 1 != 0 }
    pub const fn avx512bw(self) -> bool { self.0 & 2 != 0 }
    pub const fn avx512dq(self) -> bool { self.0 & 4 != 0 }
    pub const fn avx512vl(self) -> bool { self.0 & 8 != 0 }
    pub const fn avx512ifma(self) -> bool { self.0 & 16 != 0 }
    pub const fn vpclmulqdq(self) -> bool { self.0 & 32 != 0 }
    pub const fn avx512vbmi(self) -> bool { self.0 & 64 != 0 }
    pub const fn avx512vpopcntdq(self) -> bool { self.0 & 128 != 0 }
    pub const fn avx512bf16(self) -> bool { self.0 & 256 != 0 }
    pub const fn avx512cd(self) -> bool { self.0 & 512 != 0 }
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
    /// Features the function must enable, beyond the kind's own gate.
    pub req: X86Req,
}

const fn spec(name: &'static str, kind: X86IntrinsicKind, imm: X86ImmKind, pure: bool) -> X86IntrinsicSpec {
    X86IntrinsicSpec { name, kind, imm, pure, req: X86Req::NONE }
}

/// A pure AVX-512 entry: one `EVEX` instruction (after a `kmov` into the
/// opmask scratch when it takes a mask) on registers.
const fn evex(name: &'static str, kind: X86IntrinsicKind, imm: X86ImmKind, req: X86Req) -> X86IntrinsicSpec {
    X86IntrinsicSpec { name, kind, imm, pure: true, req }
}

/// An AVX-512 entry that reads or writes memory.
const fn evex_mem(name: &'static str, kind: X86IntrinsicKind, imm: X86ImmKind, req: X86Req) -> X86IntrinsicSpec {
    X86IntrinsicSpec { name, kind, imm, pure: false, req }
}

impl X86IntrinsicSpec {
    /// The vector width in bits of an AVX-512 entry, from its `_128`,
    /// `_256` or `_512` suffix (`None` for the other kinds).
    pub fn evex_bits(&self) -> Option<u32> {
        if self.req == X86Req::NONE {
            return None;
        }
        match self.name.rsplit_once('_')?.1 {
            "128" => Some(128),
            "256" => Some(256),
            "512" => Some(512),
            _ => None,
        }
    }
}

macro_rules! x86_specs {
    (@acc [$($out:expr,)*]) => { &[$($out,)*] };
    (@acc [$($out:expr,)*] spec($k:ident, $imm:expr, $p:expr): [$($n:literal),* $(,)?]; $($r:tt)*) => {
        x86_specs!(@acc [$($out,)* $(spec($n, X86IntrinsicKind::$k, $imm, $p),)*] $($r)*)
    };
    (@acc [$($out:expr,)*] evex($k:ident, $imm:expr, $req:expr): [$($n:literal),* $(,)?]; $($r:tt)*) => {
        x86_specs!(@acc [$($out,)* $(evex($n, X86IntrinsicKind::$k, $imm, $req),)*] $($r)*)
    };
    (@acc [$($out:expr,)*] evex_mem($k:ident, $imm:expr, $req:expr): [$($n:literal),* $(,)?]; $($r:tt)*) => {
        x86_specs!(@acc [$($out,)* $(evex_mem($n, X86IntrinsicKind::$k, $imm, $req),)*] $($r)*)
    };
    (@acc [$($out:expr,)*] evex_all($k:ident, $imm:expr, $req:expr): [$($s:literal),* $(,)?]; $($r:tt)*) => {
        x86_specs!(@acc [$($out,)* $(
            evex(concat!($s, "_128"), X86IntrinsicKind::$k, $imm, $req.with(X86Req::VL)),
            evex(concat!($s, "_256"), X86IntrinsicKind::$k, $imm, $req.with(X86Req::VL)),
            evex(concat!($s, "_512"), X86IntrinsicKind::$k, $imm, $req),
        )*] $($r)*)
    };
    (@acc [$($out:expr,)*] evex_mem_all($k:ident, $imm:expr, $req:expr): [$($s:literal),* $(,)?]; $($r:tt)*) => {
        x86_specs!(@acc [$($out,)* $(
            evex_mem(concat!($s, "_128"), X86IntrinsicKind::$k, $imm, $req.with(X86Req::VL)),
            evex_mem(concat!($s, "_256"), X86IntrinsicKind::$k, $imm, $req.with(X86Req::VL)),
            evex_mem(concat!($s, "_512"), X86IntrinsicKind::$k, $imm, $req),
        )*] $($r)*)
    };
    ($($body:tt)*) => { x86_specs!(@acc [] $($body)*) };
}

/// Canonical table of all `__forge_x86_*` backend pseudo-ops.
pub const X86_INTRINSICS: &[X86IntrinsicSpec] = x86_specs! {
    spec(RawCall, X86ImmKind::None, false): ["cpuid", "xgetbv"];
    spec(Avx2GatherD256, X86ImmKind::U8Below(4), false): ["vpgatherdd_256"];
    spec(Prefetch, X86ImmKind::None, false): ["prefetch"];
    spec(Fence, X86ImmKind::None, false): ["mfence", "lfence", "sfence"];
    spec(SseBinary, X86ImmKind::None, true): [
        "pmulhw", "pmulhuw", "pmaddubsw", "psignb", "psignw", "psignd", "pmulhrsw", "packusdw", "pshufb", "pavgb",
        "pavgw", "pmaddwd", "psadbw", "packsswb", "packssdw", "packuswb", "minps", "maxps", "minss", "maxss",
        "minpd", "maxpd", "minsd", "maxsd", "psllw", "pslld", "psllq", "psrlw", "psrld", "psrlq", "psraw", "psrad",
        "aesenc", "aesenclast", "aesdec", "aesdeclast", "sha1nexte", "sha1msg1", "sha1msg2", "sha256msg1",
        "sha256msg2",
    ];
    spec(SseBinaryImm, X86ImmKind::U8, true): [
        "pclmulqdq", "roundss", "roundsd", "insertps", "dpps", "dppd", "mpsadbw",
    ];
    spec(SseBinaryImm, X86ImmKind::U8Below(4), true): ["sha1rnds4"];
    spec(SseBinaryImm, X86ImmKind::U8Below(8), true): ["cmpps", "cmpss", "cmppd", "cmpsd"];
    spec(SseUnary, X86ImmKind::None, true): ["aesimc", "phminposuw"];
    spec(SseUnaryImm, X86ImmKind::U8, true): ["aeskeygenassist", "roundps", "roundpd"];
    spec(SseEstimate, X86ImmKind::None, true): ["rcpps", "rcpss", "rsqrtps", "rsqrtss"];
    spec(SseConvert, X86ImmKind::None, true): ["cvtps2dq", "cvttps2dq", "cvtpd2dq", "cvttpd2dq"];
    spec(SseScalarCvtToSi, X86ImmKind::None, true): [
        "cvtss2si", "cvttss2si", "cvtss2si64", "cvttss2si64", "cvtsd2si", "cvttsd2si", "cvtsd2si64", "cvttsd2si64",
    ];
    spec(Sha256Rnds2, X86ImmKind::None, true): ["sha256rnds2"];
    spec(Bmi, X86ImmKind::None, true): [
        "bextr_32", "bextr_64", "bzhi_32", "bzhi_64", "pdep_32", "pdep_64", "pext_32", "pext_64",
    ];
    spec(Crc32, X86ImmKind::None, true): ["crc32_8", "crc32_16", "crc32_32", "crc32_64"];
    spec(Avx2Binary256, X86ImmKind::None, true): [
        "vpaddsb_256", "vpaddsw_256", "vpaddusb_256", "vpaddusw_256", "vpsubsb_256", "vpsubsw_256", "vpsubusb_256",
        "vpsubusw_256", "vpavgb_256", "vpavgw_256", "vpsignb_256", "vpsignw_256", "vpsignd_256", "vpmulhw_256",
        "vpmulhuw_256", "vpmulhrsw_256", "vpmuludq_256", "vpmuldq_256", "vpmaddwd_256", "vpmaddubsw_256",
        "vpsadbw_256", "vphaddw_256", "vphaddd_256", "vphaddsw_256", "vphsubw_256", "vphsubd_256", "vphsubsw_256",
        "vpsllvd_256", "vpsllvq_256", "vpsrlvd_256", "vpsrlvq_256", "vpsravd_256", "vpshufb_256", "vpacksswb_256",
        "vpackssdw_256", "vpackuswb_256", "vpackusdw_256", "vpunpcklbw_256", "vpunpcklwd_256", "vpunpckldq_256",
        "vpunpcklqdq_256", "vpunpckhbw_256", "vpunpckhwd_256", "vpunpckhdq_256", "vpunpckhqdq_256", "vpermd_256",
        "vpermps_256",
    ];
    spec(Avx2BinaryImm256, X86ImmKind::U8, true): [
        "vpalignr_256", "vpblendw_256", "vpblendd_256", "vperm2i128_256", "vmpsadbw_256",
    ];
    spec(AvxVnni, X86ImmKind::None, true): ["vpdpbusd_128", "vpdpbusd_256"];
    spec(Vpclmulqdq256, X86ImmKind::U8, true): ["vpclmulqdq_256"];
    spec(Avx2ShiftCount256, X86ImmKind::None, true): [
        "vpsllw_256", "vpslld_256", "vpsllq_256", "vpsrlw_256", "vpsrld_256", "vpsrlq_256", "vpsraw_256",
        "vpsrad_256",
    ];
    spec(Avx2ShiftImm256, X86ImmKind::U8, true): ["vpslldq_256", "vpsrldq_256"];
    spec(Avx2Unary256, X86ImmKind::None, true): ["vpabsb_256", "vpabsw_256", "vpabsd_256"];
    spec(Avx2UnaryImm256, X86ImmKind::U8, true): ["vpshufd_256", "vpshufhw_256", "vpshuflw_256", "vpermq_256"];
    spec(Avx2Widen128To256, X86ImmKind::None, true): [
        "vpbroadcastb_256", "vpbroadcastw_256", "vpbroadcastd_256", "vpbroadcastq_256", "vpmovsxbw_256",
        "vpmovsxbd_256", "vpmovsxbq_256", "vpmovsxwd_256", "vpmovsxwq_256", "vpmovsxdq_256", "vpmovzxbw_256",
        "vpmovzxbd_256", "vpmovzxbq_256", "vpmovzxwd_256", "vpmovzxwq_256", "vpmovzxdq_256",
    ];
    spec(Avx2Insert128, X86ImmKind::U8Below(2), true): ["vinserti128_256"];
    spec(Avx2Blendv256, X86ImmKind::None, true): ["vpblendvb_256"];
    spec(AvxPtest256, X86ImmKind::None, true): ["vptestz_256", "vptestc_256", "vptestnzc_256"];
    spec(Avx2Binary128, X86ImmKind::None, true): [
        "vpsllvd_128", "vpsllvq_128", "vpsrlvd_128", "vpsrlvq_128", "vpsravd_128",
    ];
    spec(Fma, X86ImmKind::None, true): [
        "vfmadd_ss", "vfmadd_sd", "vfmsub_ss", "vfmsub_sd", "vfnmadd_ss", "vfnmadd_sd", "vfnmsub_ss", "vfnmsub_sd",
        "vfmadd_ps_128", "vfmadd_pd_128", "vfmsub_ps_128", "vfmsub_pd_128", "vfnmadd_ps_128", "vfnmadd_pd_128",
        "vfnmsub_ps_128", "vfnmsub_pd_128", "vfmaddsub_ps_128", "vfmaddsub_pd_128", "vfmsubadd_ps_128",
        "vfmsubadd_pd_128", "vfmadd_ps_256", "vfmadd_pd_256", "vfmsub_ps_256", "vfmsub_pd_256", "vfnmadd_ps_256",
        "vfnmadd_pd_256", "vfnmsub_ps_256", "vfnmsub_pd_256", "vfmaddsub_ps_256", "vfmaddsub_pd_256",
        "vfmsubadd_ps_256", "vfmsubadd_pd_256",
    ];
    spec(AvxFloatBinary256, X86ImmKind::None, true): [
        "minps_256", "maxps_256", "minpd_256", "maxpd_256", "haddps_256", "haddpd_256", "hsubps_256", "hsubpd_256",
        "addsubps_256", "addsubpd_256", "unpcklps_256", "unpckhps_256", "unpcklpd_256", "unpckhpd_256",
        "permilvar_ps_256", "permilvar_pd_256",
    ];
    spec(AvxFloatBinary128, X86ImmKind::None, true): ["permilvar_ps_128", "permilvar_pd_128"];
    spec(AvxFloatBinaryImm256, X86ImmKind::U8Below(32), true): ["cmpps_256", "cmppd_256"];
    spec(AvxFloatBinaryImm256, X86ImmKind::U8, true): [
        "dpps_256", "blendps_256", "blendpd_256", "shufps_256", "shufpd_256", "perm2f128_256",
    ];
    spec(AvxFloatBinaryImm128, X86ImmKind::U8Below(32), true): ["vcmpps_128", "vcmppd_128", "vcmpss", "vcmpsd"];
    spec(AvxFloatUnary256, X86ImmKind::None, true): [
        "rcpps_256", "rsqrtps_256", "movsldup_256", "movshdup_256", "movddup_256", "cvtdq2ps_256", "cvtps2dq_256",
        "cvttps2dq_256",
    ];
    spec(AvxFloatUnaryImm256, X86ImmKind::U8, true): ["roundps_256", "roundpd_256", "permilps_256", "permilpd_256"];
    spec(AvxFloatUnaryImm128, X86ImmKind::U8, true): ["permilps_128", "permilpd_128"];
    spec(AvxFloatConvert, X86ImmKind::None, true): [
        "cvtdq2pd_256", "cvtps2pd_256", "cvtpd2dq_256", "cvttpd2dq_256", "cvtpd2ps_256",
    ];
    spec(F16cExtend, X86ImmKind::None, true): ["vcvtph2ps_128", "vcvtph2ps_256"];
    spec(F16cTruncate, X86ImmKind::U8, true): ["vcvtps2ph_128", "vcvtps2ph_256"];
    spec(AvxBlendv, X86ImmKind::None, true): ["blendvps_128", "blendvpd_128", "blendvps_256", "blendvpd_256"];
    spec(AvxVtest, X86ImmKind::None, true): [
        "vtestz_ps_128", "vtestc_ps_128", "vtestnzc_ps_128", "vtestz_pd_128", "vtestc_pd_128", "vtestnzc_pd_128",
        "vtestz_ps_256", "vtestc_ps_256", "vtestnzc_ps_256", "vtestz_pd_256", "vtestc_pd_256", "vtestnzc_pd_256",
    ];
    spec(AvxMovmsk256, X86ImmKind::None, true): ["movmskps_256", "movmskpd_256"];
    spec(AvxBroadcastMem, X86ImmKind::None, false): ["broadcastss_128", "broadcastss_256", "broadcastsd_256", "broadcastf128_256"];
    spec(AvxMaskLoad, X86ImmKind::None, false): ["maskload_ps_128", "maskload_pd_128", "maskload_ps_256", "maskload_pd_256"];
    spec(AvxMaskStore, X86ImmKind::None, false): ["maskstore_ps_128", "maskstore_pd_128", "maskstore_ps_256", "maskstore_pd_256"];
    evex(EvexBinary, X86ImmKind::None, X86Req::BW): [
        "vpshufb_512", "vpsadbw_512", "vpmaddubsw_512", "vpmaddwd_512", "vpacksswb_512", "vpackssdw_512",
        "vpackuswb_512", "vpackusdw_512", "vpavgb_512", "vpavgw_512", "vpmulhw_512", "vpmulhuw_512",
        "vpmulhrsw_512", "vpunpcklbw_512", "vpunpcklwd_512", "vpunpckhbw_512", "vpunpckhwd_512",
    ];
    evex(EvexBinary, X86ImmKind::None, X86Req::F): [
        "vpunpckldq_512", "vpunpcklqdq_512", "vpunpckhdq_512", "vpunpckhqdq_512", "vpsllvd_512", "vpsllvq_512",
        "vpsrlvd_512", "vpsrlvq_512", "vpsravd_512", "vpermvard_512", "vpermvarps_512", "vpermvarq_512",
        "vpermvarpd_512", "vmaxps_512", "vmaxpd_512", "vminps_512", "vminpd_512", "vpermilvarps_512",
        "vpermilvarpd_512",
    ];
    evex(EvexBinary, X86ImmKind::None, X86Req::F.with(X86Req::VL)): ["vpermvarq_256", "vpermvarpd_256"];
    evex(EvexPermuteZero, X86ImmKind::None, X86Req::VBMI): ["vpermb_zero_512"];
    evex(EvexBinaryImm, X86ImmKind::U8, X86Req::F): ["vshufi32x4_512", "vshufi64x2_512", "vshufps_512", "vshufpd_512"];
    evex(EvexBinaryImm, X86ImmKind::U8, X86Req::BW): ["vpalignr_512"];
    evex(EvexUnaryImm, X86ImmKind::U8, X86Req::F): ["vpshufd_512", "vpermqi_512", "vpermpdi_512"];
    evex(EvexUnaryImm, X86ImmKind::U8, X86Req::BW): ["vpshufhw_512", "vpshuflw_512"];
    evex(EvexInsert, X86ImmKind::U8Below(4), X86Req::F): ["vinserti32x4_512"];
    evex(EvexFma, X86ImmKind::None, X86Req::F): ["vfmaddps_512", "vfmaddpd_512"];
    evex(EvexDot, X86ImmKind::None, X86Req::BF16): ["vdpbf16ps_512"];
    evex(EvexBinaryImm, X86ImmKind::U8, X86Req::VPCLMULQDQ): ["vpclmulqdq_512"];
    evex(EvexShiftCount, X86ImmKind::None, X86Req::BW): ["vpsllw_512", "vpsrlw_512", "vpsraw_512"];
    evex(EvexShiftCount, X86ImmKind::None, X86Req::F): [
        "vpslld_512", "vpsllq_512", "vpsrld_512", "vpsrlq_512", "vpsrad_512",
    ];
    evex_mem(EvexMaskStore, X86ImmKind::None, X86Req::F): ["compressstore_epi32_512"];
    evex_all(EvexBinary, X86ImmKind::None, X86Req::BW): ["vpermvarw", "vpsllvw", "vpsrlvw", "vpsravw"];
    evex_all(EvexBinary, X86ImmKind::None, X86Req::VBMI): ["vpermvarb", "vpmultishiftqb"];
    evex_all(EvexBinary, X86ImmKind::None, X86Req::F): [
        "vpsravq", "vprolvd", "vprolvq", "vprorvd", "vprorvq",
    ];
    evex_all(EvexUnary, X86ImmKind::None, X86Req::CD): ["vplzcntd", "vplzcntq"];
    evex_all(EvexUnaryImm, X86ImmKind::U8, X86Req::F): ["vprold", "vprolq", "vprord", "vprorq"];
    evex_all(EvexTernary, X86ImmKind::None, X86Req::F): ["vpermi2d", "vpermi2q", "vpermi2ps", "vpermi2pd"];
    evex_all(EvexTernary, X86ImmKind::None, X86Req::BW): ["vpermi2w"];
    evex_all(EvexTernary, X86ImmKind::None, X86Req::VBMI): ["vpermi2b"];
    evex_all(EvexTernaryImm, X86ImmKind::U8, X86Req::F): ["vpternlogd", "vpternlogq"];
    evex_all(EvexMadd52, X86ImmKind::None, X86Req::IFMA): ["vpmadd52luq", "vpmadd52huq"];
    evex_all(EvexShiftCount, X86ImmKind::None, X86Req::F): ["vpsraq"];
    evex_all(EvexCmpMask, X86ImmKind::U8Below(8), X86Req::BW): ["vpcmpb_mask", "vpcmpub_mask", "vpcmpw_mask", "vpcmpuw_mask"];
    evex_all(EvexCmpMask, X86ImmKind::U8Below(8), X86Req::F): ["vpcmpd_mask", "vpcmpud_mask", "vpcmpq_mask", "vpcmpuq_mask"];
    evex_all(EvexCmpMask, X86ImmKind::U8Below(32), X86Req::F): ["vcmpps_mask", "vcmppd_mask"];
    evex_all(EvexBlendMask, X86ImmKind::None, X86Req::BW): ["vpblendmb", "vpblendmw"];
    evex_all(EvexBlendMask, X86ImmKind::None, X86Req::F): ["vpblendmd", "vpblendmq"];
    evex_all(EvexCompress, X86ImmKind::None, X86Req::F): ["vpcompressd", "vpcompressq", "vcompressps", "vcompresspd"];
    evex_all(EvexExpand, X86ImmKind::None, X86Req::F): ["vpexpandd", "vpexpandq", "vexpandps", "vexpandpd"];
    evex_all(EvexUnaryMask, X86ImmKind::None, X86Req::VPOPCNTDQ): ["vpopcntd", "vpopcntq"];
    evex_all(EvexUnaryMask, X86ImmKind::None, X86Req::F): ["vrcp14ps", "vrcp14pd", "vrsqrt14ps", "vrsqrt14pd"];
    evex_all(EvexUnaryMask, X86ImmKind::U8, X86Req::F): ["vrndscaleps", "vrndscalepd"];
    evex_all(EvexNarrow, X86ImmKind::None, X86Req::F): [
        "vpmovqb", "vpmovqw", "vpmovqd", "vpmovdb", "vpmovdw", "vpmovsqb", "vpmovsqw", "vpmovsqd", "vpmovsdb",
        "vpmovsdw", "vpmovusqb", "vpmovusqw", "vpmovusqd", "vpmovusdb", "vpmovusdw",
    ];
    evex_all(EvexNarrow, X86ImmKind::None, X86Req::BW): ["vpmovwb", "vpmovswb", "vpmovuswb"];
    evex_mem_all(EvexMaskLoad, X86ImmKind::None, X86Req::BW): ["maskload_epi8", "maskload_epi16"];
    evex_mem_all(EvexMaskLoad, X86ImmKind::None, X86Req::F): ["maskload_epi32", "maskload_epi64"];
    evex_mem_all(EvexMaskStore, X86ImmKind::None, X86Req::BW): ["maskstore_epi8", "maskstore_epi16"];
    evex_mem_all(EvexMaskStore, X86ImmKind::None, X86Req::F): ["maskstore_epi32", "maskstore_epi64"];
};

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
    fn registry_invariants_evex_and_purity() {
        let mut seen = HashSet::new();
        let mut evex_count = 0;
        for entry in X86_INTRINSICS {
            assert!(seen.insert(entry.name), "duplicate `{}`", entry.name);
            let sample = match entry.imm {
                X86ImmKind::None => format!("{X86_INTRINSIC_PREFIX}{}", entry.name),
                X86ImmKind::U8 | X86ImmKind::U8Below(_) => format!("{X86_INTRINSIC_PREFIX}{}_0", entry.name),
            };
            let (found, imm) = lookup_x86_intrinsic(&sample).unwrap_or_else(|| panic!("{sample}"));
            assert_eq!((found, imm.is_some(), is_pure_x86_intrinsic(&sample)), (entry, entry.imm != X86ImmKind::None, entry.pure));
            if let X86ImmKind::U8Below(max) = entry.imm {
                assert!(lookup_x86_intrinsic(&format!("{X86_INTRINSIC_PREFIX}{}_{}", entry.name, max - 1)).is_some());
                assert!(lookup_x86_intrinsic(&format!("{X86_INTRINSIC_PREFIX}{}_{max}", entry.name)).is_none());
            }
            if entry.req != X86Req::NONE {
                evex_count += 1;
                let bits = entry.evex_bits().unwrap_or_else(|| panic!("no width suffix: `{}`", entry.name));
                assert!(entry.req.avx512f() && entry.req.avx512vl() == (bits < 512), "`{}`", entry.name);
                let mem = matches!(entry.kind, X86IntrinsicKind::EvexMaskLoad | X86IntrinsicKind::EvexMaskStore);
                assert_eq!(entry.pure, !mem, "`{}`", entry.name);
            } else {
                assert_eq!(entry.evex_bits(), None);
            }
        }
        assert!(evex_count > 200);
        for (sym, req) in [
            ("__forge_x86_vpmadd52luq_256", X86Req::IFMA.with(X86Req::VL)),
            ("__forge_x86_vpclmulqdq_512_17", X86Req::VPCLMULQDQ),
            ("__forge_x86_vpermi2b_256", X86Req::VBMI.with(X86Req::VL)),
            ("__forge_x86_vrndscaleps_512_255", X86Req::F),
        ] {
            let (spec, _) = lookup_x86_intrinsic(sym).unwrap();
            assert_eq!((spec.req, spec.pure), (req, true), "{sym}");
        }
        for bad in ["__forge_x86_cpuid", "__forge_x86_prefetch", "__forge_x86_maskload_epi32_512", "__forge_x86_cmpps_8", "__forge_x86_unknown", "memcpy"] {
            assert!(!is_pure_x86_intrinsic(bad), "{bad}");
        }
    }
}
