//! `llvm.x86.*`: SSE to AVX-512, AES, SHA, carry-less multiply, CRC-32C and
//! BMI.

use super::{Call, Lowering, OperandTy, Ops, TestFlag};
use crate::x86_intrinsic::{X86_ASM_PREFIX, X86_INTRINSIC_PREFIX, X86IntrinsicKind, X86Req, lookup_x86_intrinsic};
use crate::{BinaryOp, FloatCC, Type, VecShape};

const X: Type = Type::V128;
const Y: Type = Type::V256;
const Z: Type = Type::V512;

/// What the intrinsic `name` (the part after `llvm.x86.`) stands for with
/// these operand and result types. `imm` reads an operand that must be a
/// constant.
pub fn lookup(name: &str, args: &[OperandTy], ret: &[OperandTy], imm: &mut dyn FnMut(usize) -> Option<i64>) -> Option<Lowering> {
    if matches!(name, "avx.vzeroupper" | "avx.vzeroall") {
        return Some(Lowering::Nothing);
    }
    if let Some(call) = lookup_call(name, args, ret, imm) {
        return Some(Lowering::Call(call));
    }
    lookup_ops(name, args, ret).map(Lowering::Ops)
}

/// The immediate operand of a pseudo-op, the one after its parameters.
#[derive(Copy, Clone)]
enum Imm {
    No,
    /// Any value; only these bits count.
    Bits(u8),
    /// A value below this one.
    Below(u8),
}

type Row = (&'static str, &'static [Type], &'static [Type], Imm);

/// [`lookup`] for the intrinsics that are one pseudo-op.
pub fn lookup_call(name: &str, args: &[OperandTy], ret: &[OperandTy], imm: &mut dyn FnMut(usize) -> Option<i64>) -> Option<Call> {
    if name == "sse2.pause" {
        return (args.is_empty() && ret.is_empty()).then(|| Call::new(format!("{X86_ASM_PREFIX}f390"), &[], &[]));
    }
    if let Some(call) = name.strip_prefix("avx512.").and_then(|rest| avx512_call(rest, args, ret, imm)) {
        return Some(call);
    }
    let (op, params, returns, suffix) = compare(name, args.len(), imm).or_else(|| row(name)).or_else(|| packed(name)).or_else(|| fma(name))?;
    let fits = |o: &OperandTy, &ty: &Type| o.register() == Some(ty) && o.vector_bits() != Some(64);
    let n = params.len();
    let with_imm = !matches!(suffix, Imm::No);
    let agree = args.len() == n + usize::from(with_imm)
        && ret.len() == returns.len()
        && args.iter().zip(params).all(|(a, p)| fits(a, p))
        && ret.iter().zip(returns).all(|(r, t)| fits(r, t));
    if !agree {
        return None;
    }
    let symbol = match suffix {
        Imm::No => format!("{X86_INTRINSIC_PREFIX}{op}"),
        Imm::Bits(mask) => format!("{X86_INTRINSIC_PREFIX}{op}_{}", imm(n)? & i64::from(mask)),
        Imm::Below(max) => format!("{X86_INTRINSIC_PREFIX}{op}_{}", imm(n).filter(|i| (0..i64::from(max)).contains(i))?),
    };
    Some(call(symbol, params, returns))
}

/// The call to a registered pseudo-op, with the feature its family needs.
fn call(symbol: String, params: &[Type], returns: &[Type]) -> Call {
    use X86IntrinsicKind as K;
    let spec = lookup_x86_intrinsic(&symbol).map(|(s, _)| s);
    debug_assert!(spec.is_some(), "`{symbol}` is not a pseudo-op");
    let mut call = Call::new(symbol, params, returns);
    call.feature = spec.and_then(|s| match s.kind {
        K::Avx2Binary256
        | K::Avx2BinaryImm256
        | K::Avx2ShiftCount256
        | K::Avx2ShiftImm256
        | K::Avx2Unary256
        | K::Avx2UnaryImm256
        | K::Avx2Widen128To256
        | K::Avx2Insert128
        | K::Avx2Blendv256
        | K::Avx2Binary128 => Some("avx2"),
        K::AvxPtest256
        | K::AvxFloatBinary256
        | K::AvxFloatBinary128
        | K::AvxFloatBinaryImm256
        | K::AvxFloatBinaryImm128
        | K::AvxFloatUnary256
        | K::AvxFloatUnaryImm256
        | K::AvxFloatUnaryImm128
        | K::AvxFloatConvert
        | K::AvxBlendv
        | K::AvxVtest
        | K::AvxMovmsk256
        | K::AvxBroadcastMem
        | K::AvxMaskLoad
        | K::AvxMaskStore => Some("avx"),
        K::Fma => Some("fma"),
        K::Vpclmulqdq256 => Some("vpclmulqdq"),
        K::Bmi if s.name.starts_with("bextr") => Some("bmi1"),
        K::Bmi => Some("bmi2"),
        _ if s.req.avx512f() => Some("avx512f"),
        _ => None,
    });
    call
}

/// The intrinsics named after their instruction.
fn row(name: &str) -> Option<Row> {
    const I32: Type = Type::I32;
    const I64: Type = Type::I64;
    const PTR: Type = Type::PTR;
    let xx = |op| Some((op, &[X, X][..], &[X][..], Imm::No));
    let yy = |op| Some((op, &[Y, Y][..], &[Y][..], Imm::No));
    // Shifts of a whole vector by the low 64 bits of the second operand.
    let count = |op| Some((op, &[Y, X][..], &[Y][..], Imm::No));
    let x = |op| Some((op, &[X][..], &[X][..], Imm::No));
    let y = |op| Some((op, &[Y][..], &[Y][..], Imm::No));
    let yx = |op| Some((op, &[Y][..], &[X][..], Imm::No));
    let to32 = |op| Some((op, &[X][..], &[I32][..], Imm::No));
    let to64 = |op| Some((op, &[X][..], &[I64][..], Imm::No));
    let x2i = |op| Some((op, &[X, X][..], &[I32][..], Imm::No));
    let y2i = |op| Some((op, &[Y, Y][..], &[I32][..], Imm::No));
    let xxi = |op, imm| Some((op, &[X, X][..], &[X][..], imm));
    let yyi = |op, imm| Some((op, &[Y, Y][..], &[Y][..], imm));
    let xi = |op, imm| Some((op, &[X][..], &[X][..], imm));
    let yi = |op, imm| Some((op, &[Y][..], &[Y][..], imm));
    let w = |op| Some((op, &[I32, I32][..], &[I32][..], Imm::No));
    let q = |op| Some((op, &[I64, I64][..], &[I64][..], Imm::No));
    let any = Imm::Bits(0xFF);
    match name {
        "sse2.psll.w" => xx("psllw"),
        "sse2.psll.d" => xx("pslld"),
        "sse2.psll.q" => xx("psllq"),
        "sse2.psrl.w" => xx("psrlw"),
        "sse2.psrl.d" => xx("psrld"),
        "sse2.psrl.q" => xx("psrlq"),
        "sse2.psra.w" => xx("psraw"),
        "sse2.psra.d" => xx("psrad"),
        "avx2.psll.w" => count("vpsllw_256"),
        "avx2.psll.d" => count("vpslld_256"),
        "avx2.psll.q" => count("vpsllq_256"),
        "avx2.psrl.w" => count("vpsrlw_256"),
        "avx2.psrl.d" => count("vpsrld_256"),
        "avx2.psrl.q" => count("vpsrlq_256"),
        "avx2.psra.w" => count("vpsraw_256"),
        "avx2.psra.d" => count("vpsrad_256"),
        // Shifts by lane: a count of the lane width or more gives 0 (or the
        // sign for `psrav`).
        "avx2.psllv.d" => xx("vpsllvd_128"),
        "avx2.psllv.q" => xx("vpsllvq_128"),
        "avx2.psrlv.d" => xx("vpsrlvd_128"),
        "avx2.psrlv.q" => xx("vpsrlvq_128"),
        "avx2.psrav.d" => xx("vpsravd_128"),
        "avx2.psllv.d.256" => yy("vpsllvd_256"),
        "avx2.psllv.q.256" => yy("vpsllvq_256"),
        "avx2.psrlv.d.256" => yy("vpsrlvd_256"),
        "avx2.psrlv.q.256" => yy("vpsrlvq_256"),
        "avx2.psrav.d.256" => yy("vpsravd_256"),

        "sse.min.ps" => xx("minps"),
        "sse.max.ps" => xx("maxps"),
        "sse.min.ss" => xx("minss"),
        "sse.max.ss" => xx("maxss"),
        "sse2.min.pd" => xx("minpd"),
        "sse2.max.pd" => xx("maxpd"),
        "sse2.min.sd" => xx("minsd"),
        "sse2.max.sd" => xx("maxsd"),
        "avx.min.ps.256" => yy("minps_256"),
        "avx.max.ps.256" => yy("maxps_256"),
        "avx.min.pd.256" => yy("minpd_256"),
        "avx.max.pd.256" => yy("maxpd_256"),
        "sse.rcp.ps" => x("rcpps"),
        "sse.rcp.ss" => x("rcpss"),
        "sse.rsqrt.ps" => x("rsqrtps"),
        "sse.rsqrt.ss" => x("rsqrtss"),
        "avx.rcp.ps.256" => y("rcpps_256"),
        "avx.rsqrt.ps.256" => y("rsqrtps_256"),
        "sse41.round.ps" => xi("roundps", any),
        "sse41.round.pd" => xi("roundpd", any),
        "sse41.round.ss" => xxi("roundss", any),
        "sse41.round.sd" => xxi("roundsd", any),
        "avx.round.ps.256" => yi("roundps_256", any),
        "avx.round.pd.256" => yi("roundpd_256", any),

        "sse2.cvtps2dq" => x("cvtps2dq"),
        "sse2.cvttps2dq" => x("cvttps2dq"),
        "sse2.cvtpd2dq" => x("cvtpd2dq"),
        "sse2.cvttpd2dq" => x("cvttpd2dq"),
        "avx.cvt.ps2dq.256" => y("cvtps2dq_256"),
        "avx.cvtt.ps2dq.256" => y("cvttps2dq_256"),
        "avx.cvt.pd2.ps.256" => yx("cvtpd2ps_256"),
        "avx.cvt.pd2dq.256" => yx("cvtpd2dq_256"),
        "avx.cvtt.pd2dq.256" => yx("cvttpd2dq_256"),
        "sse.cvtss2si" => to32("cvtss2si"),
        "sse.cvttss2si" => to32("cvttss2si"),
        "sse.cvtss2si64" => to64("cvtss2si64"),
        "sse.cvttss2si64" => to64("cvttss2si64"),
        "sse2.cvtsd2si" => to32("cvtsd2si"),
        "sse2.cvttsd2si" => to32("cvttsd2si"),
        "sse2.cvtsd2si64" => to64("cvtsd2si64"),
        "sse2.cvttsd2si64" => to64("cvttsd2si64"),

        "avx.hadd.ps.256" => yy("haddps_256"),
        "avx.hadd.pd.256" => yy("haddpd_256"),
        "avx.hsub.ps.256" => yy("hsubps_256"),
        "avx.hsub.pd.256" => yy("hsubpd_256"),
        "avx.addsub.ps.256" => yy("addsubps_256"),
        "avx.addsub.pd.256" => yy("addsubpd_256"),
        "avx2.phadd.w" => yy("vphaddw_256"),
        "avx2.phadd.d" => yy("vphaddd_256"),
        "avx2.phadd.sw" => yy("vphaddsw_256"),
        "avx2.phsub.w" => yy("vphsubw_256"),
        "avx2.phsub.d" => yy("vphsubd_256"),
        "avx2.phsub.sw" => yy("vphsubsw_256"),

        "avx.blendv.ps.256" => Some(("blendvps_256", &[Y, Y, Y], &[Y], Imm::No)),
        "avx.blendv.pd.256" => Some(("blendvpd_256", &[Y, Y, Y], &[Y], Imm::No)),
        "avx2.pblendvb" => Some(("vpblendvb_256", &[Y, Y, Y], &[Y], Imm::No)),
        "avx.movmsk.ps.256" => Some(("movmskps_256", &[Y], &[I32], Imm::No)),
        "avx.movmsk.pd.256" => Some(("movmskpd_256", &[Y], &[I32], Imm::No)),
        "avx.maskload.ps" | "avx2.maskload.d" => Some(("maskload_ps_128", &[PTR, X], &[X], Imm::No)),
        "avx.maskload.pd" | "avx2.maskload.q" => Some(("maskload_pd_128", &[PTR, X], &[X], Imm::No)),
        "avx.maskload.ps.256" | "avx2.maskload.d.256" => Some(("maskload_ps_256", &[PTR, Y], &[Y], Imm::No)),
        "avx.maskload.pd.256" | "avx2.maskload.q.256" => Some(("maskload_pd_256", &[PTR, Y], &[Y], Imm::No)),
        "avx.maskstore.ps" | "avx2.maskstore.d" => Some(("maskstore_ps_128", &[PTR, X, X], &[], Imm::No)),
        "avx.maskstore.pd" | "avx2.maskstore.q" => Some(("maskstore_pd_128", &[PTR, X, X], &[], Imm::No)),
        "avx.maskstore.ps.256" | "avx2.maskstore.d.256" => Some(("maskstore_ps_256", &[PTR, Y, Y], &[], Imm::No)),
        "avx.maskstore.pd.256" | "avx2.maskstore.q.256" => Some(("maskstore_pd_256", &[PTR, Y, Y], &[], Imm::No)),
        // The index vector is the second operand.
        "avx2.permd" => yy("vpermd_256"),
        "avx2.permps" => yy("vpermps_256"),
        "avx.vpermilvar.ps" => xx("permilvar_ps_128"),
        "avx.vpermilvar.pd" => xx("permilvar_pd_128"),
        "avx.vpermilvar.ps.256" => yy("permilvar_ps_256"),
        "avx.vpermilvar.pd.256" => yy("permilvar_pd_256"),
        "avx.ptestz.256" => y2i("vptestz_256"),
        "avx.ptestc.256" => y2i("vptestc_256"),
        "avx.ptestnzc.256" => y2i("vptestnzc_256"),
        "avx.vtestz.ps" => x2i("vtestz_ps_128"),
        "avx.vtestc.ps" => x2i("vtestc_ps_128"),
        "avx.vtestnzc.ps" => x2i("vtestnzc_ps_128"),
        "avx.vtestz.pd" => x2i("vtestz_pd_128"),
        "avx.vtestc.pd" => x2i("vtestc_pd_128"),
        "avx.vtestnzc.pd" => x2i("vtestnzc_pd_128"),
        "avx.vtestz.ps.256" => y2i("vtestz_ps_256"),
        "avx.vtestc.ps.256" => y2i("vtestc_ps_256"),
        "avx.vtestnzc.ps.256" => y2i("vtestnzc_ps_256"),
        "avx.vtestz.pd.256" => y2i("vtestz_pd_256"),
        "avx.vtestc.pd.256" => y2i("vtestc_pd_256"),
        "avx.vtestnzc.pd.256" => y2i("vtestnzc_pd_256"),

        "sse41.phminposuw" => x("phminposuw"),
        "sse41.insertps" => xxi("insertps", any),
        "sse41.dpps" => xxi("dpps", any),
        "sse41.dppd" => xxi("dppd", any),
        "avx.dp.ps.256" => yyi("dpps_256", any),
        "sse41.mpsadbw" => xxi("mpsadbw", Imm::Bits(7)),
        "avx2.mpsadbw" => yyi("vmpsadbw_256", Imm::Bits(0x3F)),

        "aesni.aesenc" => xx("aesenc"),
        "aesni.aesenclast" => xx("aesenclast"),
        "aesni.aesdec" => xx("aesdec"),
        "aesni.aesdeclast" => xx("aesdeclast"),
        "aesni.aesimc" => x("aesimc"),
        "aesni.aeskeygenassist" => xi("aeskeygenassist", any),
        "pclmulqdq" => xxi("pclmulqdq", Imm::Bits(0x11)),
        "pclmulqdq.256" => yyi("vpclmulqdq_256", Imm::Bits(0x11)),
        "pclmulqdq.512" => Some(("vpclmulqdq_512", &[Z, Z], &[Z], Imm::Bits(0x11))),
        "sha1msg1" => xx("sha1msg1"),
        "sha1msg2" => xx("sha1msg2"),
        "sha1nexte" => xx("sha1nexte"),
        "sha1rnds4" => xxi("sha1rnds4", Imm::Bits(3)),
        "sha256msg1" => xx("sha256msg1"),
        "sha256msg2" => xx("sha256msg2"),
        "sha256rnds2" => Some(("sha256rnds2", &[X, X, X], &[X], Imm::No)),

        "sse42.crc32.32.8" => Some(("crc32_8", &[I32, Type::I8], &[I32], Imm::No)),
        "sse42.crc32.32.16" => Some(("crc32_16", &[I32, Type::I16], &[I32], Imm::No)),
        "sse42.crc32.32.32" => w("crc32_32"),
        "sse42.crc32.64.64" => q("crc32_64"),
        "bmi.bextr.32" => w("bextr_32"),
        "bmi.bextr.64" => q("bextr_64"),
        "bmi.bzhi.32" => w("bzhi_32"),
        "bmi.bzhi.64" => q("bzhi_64"),
        "bmi.pdep.32" => w("pdep_32"),
        "bmi.pdep.64" => q("pdep_64"),
        "bmi.pext.32" => w("pext_32"),
        "bmi.pext.64" => q("pext_64"),

        "sse.sfence" => Some(("sfence", &[], &[], Imm::No)),
        "sse2.lfence" => Some(("lfence", &[], &[], Imm::No)),
        "sse2.mfence" => Some(("mfence", &[], &[], Imm::No)),
        _ => None,
    }
}

/// Float comparisons under a predicate, the last operand. The first eight
/// have an SSE encoding; the rest need AVX.
fn compare(name: &str, args: usize, imm: &mut dyn FnMut(usize) -> Option<i64>) -> Option<Row> {
    let (sse, avx) = match name {
        "sse.cmp.ps" => ("cmpps", "vcmpps_128"),
        "sse.cmp.ss" => ("cmpss", "vcmpss"),
        "sse2.cmp.pd" => ("cmppd", "vcmppd_128"),
        "sse2.cmp.sd" => ("cmpsd", "vcmpsd"),
        "avx.cmp.ps.256" => return Some(("cmpps_256", &[Y, Y], &[Y], Imm::Below(32))),
        "avx.cmp.pd.256" => return Some(("cmppd_256", &[Y, Y], &[Y], Imm::Below(32))),
        _ => return None,
    };
    if args != 3 {
        return None;
    }
    let op = if imm(2)? < 8 { (sse, Imm::Below(8)) } else { (avx, Imm::Below(32)) };
    Some((op.0, &[X, X], &[X], op.1))
}

/// The integer operations every vector width has, on each 128 bits.
fn packed(name: &str) -> Option<Row> {
    let (feature, base) = name.split_once('.')?;
    let base = base.strip_suffix(".128").unwrap_or(base);
    let (x, y) = match base {
        "pshuf.b" => ("pshufb", "vpshufb_256"),
        "pmulhu.w" => ("pmulhuw", "vpmulhuw_256"),
        "pmulh.w" => ("pmulhw", "vpmulhw_256"),
        "psign.b" => ("psignb", "vpsignb_256"),
        "psign.w" => ("psignw", "vpsignw_256"),
        "psign.d" => ("psignd", "vpsignd_256"),
        "pmadd.ub.sw" => ("pmaddubsw", "vpmaddubsw_256"),
        "pmul.hr.sw" => ("pmulhrsw", "vpmulhrsw_256"),
        "pavg.b" => ("pavgb", "vpavgb_256"),
        "pavg.w" => ("pavgw", "vpavgw_256"),
        "pmadd.wd" => ("pmaddwd", "vpmaddwd_256"),
        "psad.bw" => ("psadbw", "vpsadbw_256"),
        "packsswb" => ("packsswb", "vpacksswb_256"),
        "packssdw" => ("packssdw", "vpackssdw_256"),
        "packuswb" => ("packuswb", "vpackuswb_256"),
        "packusdw" => ("packusdw", "vpackusdw_256"),
        _ => return None,
    };
    match feature {
        "sse2" | "ssse3" | "sse41" => Some((x, &[X, X], &[X], Imm::No)),
        "avx2" => Some((y, &[Y, Y], &[Y], Imm::No)),
        _ => None,
    }
}

/// Fused multiply-adds.
fn fma(name: &str) -> Option<Row> {
    let op = match name.strip_prefix("fma.")? {
        "vfmadd.ps" => "vfmadd_ps_128",
        "vfmadd.pd" => "vfmadd_pd_128",
        "vfmsub.ps" => "vfmsub_ps_128",
        "vfmsub.pd" => "vfmsub_pd_128",
        "vfnmadd.ps" => "vfnmadd_ps_128",
        "vfnmadd.pd" => "vfnmadd_pd_128",
        "vfnmsub.ps" => "vfnmsub_ps_128",
        "vfnmsub.pd" => "vfnmsub_pd_128",
        "vfmaddsub.ps" => "vfmaddsub_ps_128",
        "vfmaddsub.pd" => "vfmaddsub_pd_128",
        "vfmsubadd.ps" => "vfmsubadd_ps_128",
        "vfmsubadd.pd" => "vfmsubadd_pd_128",
        "vfmadd.ps.256" => "vfmadd_ps_256",
        "vfmadd.pd.256" => "vfmadd_pd_256",
        "vfmsub.ps.256" => "vfmsub_ps_256",
        "vfmsub.pd.256" => "vfmsub_pd_256",
        "vfnmadd.ps.256" => "vfnmadd_ps_256",
        "vfnmadd.pd.256" => "vfnmadd_pd_256",
        "vfnmsub.ps.256" => "vfnmsub_ps_256",
        "vfnmsub.pd.256" => "vfnmsub_pd_256",
        "vfmaddsub.ps.256" => "vfmaddsub_ps_256",
        "vfmaddsub.pd.256" => "vfmaddsub_pd_256",
        "vfmsubadd.ps.256" => "vfmsubadd_ps_256",
        "vfmsubadd.pd.256" => "vfmsubadd_pd_256",
        _ => return None,
    };
    if op.ends_with("_128") { Some((op, &[X, X, X], &[X], Imm::No)) } else { Some((op, &[Y, Y, Y], &[Y], Imm::No)) }
}

/// `x * y + z` per `f32` or `f64` lane, rounded once, on a function that has
/// FMA (AVX512F for the 512-bit shapes).
pub fn fused_multiply_add(shape: VecShape) -> Option<Call> {
    let op = match shape {
        VecShape::F32x4 => "vfmadd_ps_128",
        VecShape::F64x2 => "vfmadd_pd_128",
        VecShape::F32x8 => "vfmadd_ps_256",
        VecShape::F64x4 => "vfmadd_pd_256",
        VecShape::F32x16 => "vfmaddps_512",
        VecShape::F64x8 => "vfmaddpd_512",
        _ => return None,
    };
    let v = shape.vec_type();
    Some(call(format!("{X86_INTRINSIC_PREFIX}{op}"), &[v; 3], &[v]))
}

/// Operand layout of an AVX-512 intrinsic.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Avx512Form {
    /// `(a, b) -> v`.
    Bin,
    /// `(a, count: v128) -> v`.
    ShiftCount,
    /// `vpermi2*`: `(a, idx, b) -> v`.
    Permi2,
    /// `vpternlog*`: `(a, b, c, imm) -> v`.
    TernLog,
    /// `(a, src, mask) -> v`.
    Compress,
    /// `(a, src, mask) -> v`.
    Expand,
    /// `(a, src, mask) -> v128|v256`.
    Narrow,
    /// `(a, b, pred, mask[, sae]) -> iN`.
    CmpMask,
    /// `(a, src, mask) -> v`: a one-source op on each lane the mask selects.
    UnaryMask,
    /// `vrndscalep{s,d}`: `(a, imm, src, mask[, sae]) -> v`, `a` rounded
    /// as the constant `imm` says on each lane the mask selects.
    RoundScale,
}

/// The form of `mask.compress.<lanes>` and `mask.expand.<lanes>`, with the
/// lane suffix of the instruction and the width in bits. LLVM names the
/// lanes by their type (`v64i8`), its older releases and `core::arch` by the
/// instruction (`b.512`).
fn compress_or_expand(rest: &str) -> Option<(Avx512Form, Option<(&str, u32)>)> {
    let (form, lanes) = match rest.strip_prefix("mask.compress.") {
        Some(lanes) => (Avx512Form::Compress, lanes),
        None => (Avx512Form::Expand, rest.strip_prefix("mask.expand.")?),
    };
    let shape = match lanes {
        "v16i8" => ("b", 128),
        "v32i8" => ("b", 256),
        "v64i8" => ("b", 512),
        "v8i16" => ("w", 128),
        "v16i16" => ("w", 256),
        "v32i16" => ("w", 512),
        "v4i32" => ("d", 128),
        "v8i32" => ("d", 256),
        "v16i32" => ("d", 512),
        "v2i64" => ("q", 128),
        "v4i64" => ("q", 256),
        "v8i64" => ("q", 512),
        "v4f32" => ("ps", 128),
        "v8f32" => ("ps", 256),
        "v16f32" => ("ps", 512),
        "v2f64" => ("pd", 128),
        "v4f64" => ("pd", 256),
        "v8f64" => ("pd", 512),
        _ => {
            let by_width = lanes.split_once('.').filter(|(elem, _)| matches!(*elem, "b" | "w" | "d" | "q" | "ps" | "pd"));
            let shape = by_width.and_then(|(elem, width)| Some((elem, width.parse().ok().filter(|w| matches!(w, 128 | 256 | 512))?)));
            return Some((form, shape));
        }
    };
    Some((form, Some(shape)))
}

/// The registry base name and operand layout of an `llvm.x86.avx512.`
/// intrinsic that is one instruction (`rest` follows that prefix), and its
/// width in bits.
pub fn avx512(rest: &str) -> Option<(String, Avx512Form, u32)> {
    if let Some((form, shape)) = compress_or_expand(rest) {
        let (elem, bits) = shape?;
        // `vpcompressd`, but `vcompressps`.
        let prefix = if elem.starts_with('p') { "v" } else { "vp" };
        let op = if form == Avx512Form::Compress { "compress" } else { "expand" };
        return Some((format!("{prefix}{op}{elem}"), form, bits));
    }
    let (name, width) = rest.rsplit_once('.')?;
    let bits: u32 = match width {
        "128" => 128,
        "256" => 256,
        "512" => 512,
        _ => return None,
    };
    let (base, form) = match name {
        "pshuf.b" => ("vpshufb".to_string(), Avx512Form::Bin),
        "psad.bw" => ("vpsadbw".to_string(), Avx512Form::Bin),
        "pmaddubs.w" => ("vpmaddubsw".to_string(), Avx512Form::Bin),
        "pmaddw.d" => ("vpmaddwd".to_string(), Avx512Form::Bin),
        "packsswb" | "packssdw" | "packuswb" | "packusdw" => (format!("v{name}"), Avx512Form::Bin),
        "pavg.b" => ("vpavgb".to_string(), Avx512Form::Bin),
        "pavg.w" => ("vpavgw".to_string(), Avx512Form::Bin),
        "pmulh.w" => ("vpmulhw".to_string(), Avx512Form::Bin),
        "pmulhu.w" => ("vpmulhuw".to_string(), Avx512Form::Bin),
        "pmul.hr.sw" => ("vpmulhrsw".to_string(), Avx512Form::Bin),
        "permvar.si" => ("vpermvard".to_string(), Avx512Form::Bin),
        "permvar.di" => ("vpermvarq".to_string(), Avx512Form::Bin),
        "permvar.sf" => ("vpermvarps".to_string(), Avx512Form::Bin),
        "permvar.df" => ("vpermvarpd".to_string(), Avx512Form::Bin),
        "permvar.hi" => ("vpermvarw".to_string(), Avx512Form::Bin),
        // AVX512-VBMI: `(a, idx)` like the wider lanes, and `(control, data)`.
        "permvar.qi" => ("vpermvarb".to_string(), Avx512Form::Bin),
        "pmultishift.qb" => ("vpmultishiftqb".to_string(), Avx512Form::Bin),
        "vpermi2var.d" => ("vpermi2d".to_string(), Avx512Form::Permi2),
        "vpermi2var.q" => ("vpermi2q".to_string(), Avx512Form::Permi2),
        "vpermi2var.ps" => ("vpermi2ps".to_string(), Avx512Form::Permi2),
        "vpermi2var.pd" => ("vpermi2pd".to_string(), Avx512Form::Permi2),
        "vpermi2var.hi" => ("vpermi2w".to_string(), Avx512Form::Permi2),
        "vpermi2var.qi" => ("vpermi2b".to_string(), Avx512Form::Permi2),
        "pternlog.d" => ("vpternlogd".to_string(), Avx512Form::TernLog),
        "pternlog.q" => ("vpternlogq".to_string(), Avx512Form::TernLog),
        "mask.cmp.ps" => ("vcmpps_mask".to_string(), Avx512Form::CmpMask),
        "mask.cmp.pd" => ("vcmppd_mask".to_string(), Avx512Form::CmpMask),
        // `(a, b, sae)`: `sae` only suppresses exceptions.
        "max.ps" => ("vmaxps".to_string(), Avx512Form::Bin),
        "max.pd" => ("vmaxpd".to_string(), Avx512Form::Bin),
        "min.ps" => ("vminps".to_string(), Avx512Form::Bin),
        "min.pd" => ("vminpd".to_string(), Avx512Form::Bin),
        "vpermilvar.ps" => ("vpermilvarps".to_string(), Avx512Form::Bin),
        "vpermilvar.pd" => ("vpermilvarpd".to_string(), Avx512Form::Bin),
        "rcp14.ps" | "rcp14.pd" | "rsqrt14.ps" | "rsqrt14.pd" => (format!("v{}", name.replace('.', "")), Avx512Form::UnaryMask),
        // `sae` (`(a, imm, src, mask, sae)` at 512 bits) only suppresses
        // exceptions.
        "mask.rndscale.ps" => ("vrndscaleps".to_string(), Avx512Form::RoundScale),
        "mask.rndscale.pd" => ("vrndscalepd".to_string(), Avx512Form::RoundScale),
        _ => {
            if let Some((kind, pair)) = name.strip_prefix("mask.").and_then(|n| n.split_once('.')) {
                let sat = match kind {
                    "pmov" => "",
                    "pmovs" => "s",
                    "pmovus" => "us",
                    _ => return None,
                };
                if !matches!(pair, "qb" | "qw" | "qd" | "db" | "dw" | "wb") {
                    return None;
                }
                (format!("vpmov{sat}{pair}"), Avx512Form::Narrow)
            } else if let Some((op, elem)) = name.split_once('.') {
                // Shifts: `psll.d`, `psllv.d`, `psrav.q`, ...
                let elem = match elem {
                    "w" | "d" | "q" => elem,
                    _ => return None,
                };
                match op {
                    "psll" | "psrl" | "psra" => (format!("v{op}{elem}"), Avx512Form::ShiftCount),
                    "psllv" | "psrlv" | "psrav" => (format!("v{op}{elem}"), Avx512Form::Bin),
                    _ => return None,
                }
            } else {
                return None;
            }
        }
    };
    // Only the AVX-512 entries of the registry (their widths and features);
    // the ones with an immediate are looked up with one.
    let (spec, _) = lookup_x86_intrinsic(&format!("{X86_INTRINSIC_PREFIX}{base}_{bits}"))
        .or_else(|| lookup_x86_intrinsic(&format!("{X86_INTRINSIC_PREFIX}{base}_{bits}_0")))?;
    (spec.req != X86Req::NONE).then_some((base, form, bits))
}

/// [`avx512`] as a call, for the forms without an opmask and for compress
/// and expand, whose mask is a `<N x i1>` (the integer of its bits).
fn avx512_call(rest: &str, args: &[OperandTy], ret: &[OperandTy], imm: &mut dyn FnMut(usize) -> Option<i64>) -> Option<Call> {
    let (base, form, bits) = avx512(rest)?;
    let v = match bits {
        128 => X,
        256 => Y,
        _ => Z,
    };
    let lane = match base.as_bytes() {
        [.., b'b'] => 8,
        [.., b'w'] => 16,
        [.., b'q'] | [.., b'p', b'd'] => 64,
        _ => 32,
    };
    let mask = match bits / lane {
        64 => Type::I64,
        32 => Type::I32,
        16 => Type::I16,
        _ => Type::I8,
    };
    let packed = [v, v, mask];
    let (params, extra): (&[Type], usize) = match form {
        // `sae`, where there is one, only suppresses exceptions.
        Avx512Form::Bin => (&[v, v], args.len().checked_sub(2).filter(|n| *n <= 1)?),
        Avx512Form::ShiftCount => (&[v, X], 0),
        Avx512Form::Permi2 => (&[v, v, v], 0),
        Avx512Form::TernLog => (&[v, v, v], 1),
        Avx512Form::Compress | Avx512Form::Expand => (&packed, 0),
        _ => return None,
    };
    let fits = |o: &OperandTy, ty: Type| o.register() == Some(ty) && o.vector_bits() == ty.is_vector().then(|| ty.bits());
    let agree = args.len() == params.len() + extra && args.iter().zip(params).all(|(a, &p)| fits(a, p)) && ret.len() == 1 && fits(&ret[0], v);
    if !agree {
        return None;
    }
    let symbol = if form == Avx512Form::TernLog {
        format!("{X86_INTRINSIC_PREFIX}{base}_{bits}_{}", imm(3)? & 0xFF)
    } else {
        format!("{X86_INTRINSIC_PREFIX}{base}_{bits}")
    };
    Some(call(symbol, params, &[v]))
}

/// The intrinsics that plain vector operations express, which the optimizer
/// sees through.
fn lookup_ops(name: &str, args: &[OperandTy], ret: &[OperandTy]) -> Option<Ops> {
    use VecShape::{F32x4, F64x2, I8x16, I8x32, I16x8, I32x4, I64x2};
    let &[ret] = ret else { return None };
    let first = *args.first()?;
    // Every operand and the result have this type.
    let same = |n: usize| args.len() == n && args.iter().all(|&a| a == first) && ret == first;
    let is = |o: OperandTy, s: VecShape| o.register() == Some(s.vec_type()) && o.vector_bits() == Some(s.bits());
    const INT: OperandTy = OperandTy::Scalar(Type::I32);

    if let Some((op, shape)) = shift_by(name) {
        return (args.len() == 2 && is(first, shape) && args[1] == INT && is(ret, shape)).then_some(Ops::ShiftBy { op, shape });
    }
    if let Some((cc, shape)) = compare_lowest(name) {
        return (args.len() == 2 && is(first, shape) && is(args[1], shape) && ret == INT).then_some(Ops::CompareLowest { cc, shape });
    }
    let (op, shape) = match name {
        "sse2.cvtpd2ps" => return (args.len() == 1 && is(first, F64x2) && is(ret, F32x4)).then_some(Ops::Demote),
        "sse3.hadd.ps" => (BinaryOp::Fadd, F32x4),
        "sse3.hadd.pd" => (BinaryOp::Fadd, F64x2),
        "sse3.hsub.ps" => (BinaryOp::Fsub, F32x4),
        "sse3.hsub.pd" => (BinaryOp::Fsub, F64x2),
        "ssse3.phadd.w.128" => (BinaryOp::Iadd, I16x8),
        "ssse3.phadd.d.128" => (BinaryOp::Iadd, I32x4),
        "ssse3.phsub.w.128" => (BinaryOp::Isub, I16x8),
        "ssse3.phsub.d.128" => (BinaryOp::Isub, I32x4),
        "sse3.addsub.ps" => return (same(2) && is(first, F32x4)).then_some(Ops::AddSub { shape: F32x4 }),
        "sse3.addsub.pd" => return (same(2) && is(first, F64x2)).then_some(Ops::AddSub { shape: F64x2 }),
        "sse.movmsk.ps" | "sse2.movmsk.pd" | "sse2.pmovmskb.128" | "avx2.pmovmskb" => {
            let shape = match name {
                "sse.movmsk.ps" => I32x4,
                "sse2.movmsk.pd" => I64x2,
                "avx2.pmovmskb" => I8x32,
                _ => I8x16,
            };
            return (args.len() == 1 && is(first, shape) && ret == INT).then_some(Ops::SignBits { shape, to: Type::I32 });
        }
        "sse41.pblendvb" | "sse41.blendvps" | "sse41.blendvpd" => {
            let shape = match name {
                "sse41.pblendvb" => I8x16,
                "sse41.blendvps" => I32x4,
                _ => I64x2,
            };
            return (args.len() == 3 && args.iter().all(|&a| is(a, shape)) && is(ret, shape)).then_some(Ops::BlendNegative { shape });
        }
        "sse41.ptestz" | "sse41.ptestc" | "sse41.ptestnzc" => {
            let flag = match name {
                "sse41.ptestz" => TestFlag::Zero,
                "sse41.ptestc" => TestFlag::Carry,
                _ => TestFlag::Neither,
            };
            return (args.len() == 2 && args.iter().all(|&a| is(a, I64x2)) && ret == INT).then_some(Ops::Test(flag));
        }
        _ => return None,
    };
    (same(2) && is(first, shape)).then_some(Ops::Pairwise { op, shape })
}

/// Shifts by an `int`, usually a constant: `sse2.pslli.d`,
/// `avx512.psrai.q.256`.
fn shift_by(name: &str) -> Option<(BinaryOp, VecShape)> {
    let (feature, rest) = name.split_once('.')?;
    let (op, rest) = rest.split_once('.')?;
    let (lane, width) = rest.split_once('.').unwrap_or((rest, ""));
    let bits = match (feature, width) {
        ("sse2", "") => 128,
        ("avx2", "") => 256,
        ("avx512", "128") => 128,
        ("avx512", "256") => 256,
        ("avx512", "512") => 512,
        _ => return None,
    };
    let op = match op {
        "pslli" => BinaryOp::Ishl,
        "psrli" => BinaryOp::Ushr,
        "psrai" => BinaryOp::Sshr,
        _ => return None,
    };
    let lane = match lane {
        "w" => Type::I16,
        "d" => Type::I32,
        "q" => Type::I64,
        _ => return None,
    };
    Some((op, VecShape::with_lane(lane, bits)?))
}

/// `(u)comiss` and `(u)comisd`. Unordered operands give 0, or 1 for `neq`.
fn compare_lowest(name: &str) -> Option<(FloatCC, VecShape)> {
    let (rest, shape) = match name.strip_suffix(".ss") {
        Some(r) => (r.strip_prefix("sse.")?, VecShape::F32x4),
        None => (name.strip_suffix(".sd")?.strip_prefix("sse2.")?, VecShape::F64x2),
    };
    let cc = match rest.strip_prefix("comi").or_else(|| rest.strip_prefix("ucomi"))? {
        "eq" => FloatCC::Eq,
        "lt" => FloatCC::Lt,
        "le" => FloatCC::Le,
        "gt" => FloatCC::Gt,
        "ge" => FloatCC::Ge,
        "neq" => FloatCC::Ne,
        _ => return None,
    };
    Some((cc, shape))
}

#[cfg(test)]
mod tests {
    use super::*;

    const V16: OperandTy = OperandTy::Vector { lane: Type::I8, lanes: 16 };
    const V32: OperandTy = OperandTy::Vector { lane: Type::I8, lanes: 32 };
    const D4: OperandTy = OperandTy::Vector { lane: Type::I32, lanes: 4 };
    const D8: OperandTy = OperandTy::Vector { lane: Type::I32, lanes: 8 };
    const D16: OperandTy = OperandTy::Vector { lane: Type::I32, lanes: 16 };
    const I32: OperandTy = OperandTy::Scalar(Type::I32);

    fn call(name: &str, args: &[OperandTy], ret: &[OperandTy], imm: i64) -> Option<Call> {
        lookup_call(name, args, ret, &mut |_| Some(imm))
    }

    /// Every name of the source table is a registered pseudo-op.
    #[test]
    fn rows_are_registered() {
        let source = include_str!("x86.rs").replace("\r\n", "\n");
        let body = |from: &str| {
            let at = source.find(from).expect("the function is here");
            &source[at..at + source[at..].find("\n}\n").expect("its end is here")]
        };
        let mut seen = 0;
        for line in [body("fn row("), body("fn packed("), body("fn fma(")].into_iter().flat_map(str::lines) {
            // The quoted names before `=>`, with a feature for `packed`.
            let Some((names, _)) = line.split_once("=>") else { continue };
            for name in names.split('"').skip(1).step_by(2) {
                for name in [name.to_string(), format!("fma.{name}"), format!("sse2.{name}.128"), format!("avx2.{name}")] {
                    let Some((op, _, _, imm)) = row(&name).or_else(|| packed(&name)).or_else(|| fma(&name)) else { continue };
                    let suffix = if matches!(imm, Imm::No) { "" } else { "_1" };
                    let symbol = format!("{X86_INTRINSIC_PREFIX}{op}{suffix}");
                    assert!(lookup_x86_intrinsic(&symbol).is_some(), "`{name}`: `{symbol}` is not a pseudo-op");
                    seen += 1;
                }
            }
        }
        assert!(seen > 180, "only {seen} names checked");
    }

    #[test]
    fn pseudo_ops() {
        let c = call("ssse3.pshuf.b.128", &[V16, V16], &[V16], 0).unwrap();
        assert_eq!((c.symbol.as_str(), c.feature), ("__forge_x86_pshufb", None));
        let c = call("avx2.pshuf.b", &[V32, V32], &[V32], 0).unwrap();
        assert_eq!((c.symbol.as_str(), c.feature), ("__forge_x86_vpshufb_256", Some("avx2")));
        let c = call("avx2.psrl.d", &[D8, D4], &[D8], 0).unwrap();
        assert_eq!((c.symbol.as_str(), &c.params[..]), ("__forge_x86_vpsrld_256", &[Y, X][..]));
        let c = call("avx512.psrl.d.512", &[D16, D4], &[D16], 0).unwrap();
        assert_eq!((c.symbol.as_str(), c.feature), ("__forge_x86_vpsrld_512", Some("avx512f")));
        let c = call("avx512.pternlog.d.512", &[D16, D16, D16, I32], &[D16], 0x96).unwrap();
        assert_eq!((c.symbol.as_str(), c.operands.len()), ("__forge_x86_vpternlogd_512_150", 3));
        // The operands of another width, or an immediate that is not one.
        assert_eq!(call("avx2.pshuf.b", &[V16, V16], &[V16], 0), None);
        assert_eq!(lookup_call("pclmulqdq", &[V16, V16, I32], &[V16], &mut |_| None), None);
        assert_eq!(call("pclmulqdq", &[V16, V16, I32], &[V16], 0x10).unwrap().symbol, "__forge_x86_pclmulqdq_16");
        let f4 = OperandTy::Vector { lane: Type::F32, lanes: 4 };
        assert_eq!(call("sse.cmp.ps", &[f4, f4, I32], &[f4], 2).unwrap().symbol, "__forge_x86_cmpps_2");
        let c = call("sse.cmp.ps", &[f4, f4, I32], &[f4], 17).unwrap();
        assert_eq!((c.symbol.as_str(), c.feature), ("__forge_x86_vcmpps_128_17", Some("avx")));
        assert_eq!(call("sse.cmp.ps", &[f4, f4, I32], &[f4], 32), None);
        assert!(lookup("avx.vzeroupper", &[], &[], &mut |_| None) == Some(Lowering::Nothing));
        // The mask of compress and expand is the integer of its bits.
        let b64 = OperandTy::Vector { lane: Type::I8, lanes: 64 };
        let mask = |ty| OperandTy::Scalar(ty);
        let c = call("avx512.mask.compress.v64i8", &[b64, b64, mask(Type::I64)], &[b64], 0).unwrap();
        assert_eq!((c.symbol.as_str(), c.params.as_slice()), ("__forge_x86_vpcompressb_512", &[Type::V512, Type::V512, Type::I64][..]));
        assert_eq!(call("avx512.mask.compress.v64i8", &[b64, b64, mask(Type::I32)], &[b64], 0), None);
        let d2 = OperandTy::Vector { lane: Type::F64, lanes: 2 };
        let c = call("avx512.mask.expand.v2f64", &[d2, d2, mask(Type::I8)], &[d2], 0).unwrap();
        assert_eq!(c.symbol, "__forge_x86_vexpandpd_128");
        assert_eq!(call("avx512.mask.expand.v4i32", &[D4, D4, mask(Type::I8)], &[D4], 0).unwrap().symbol, "__forge_x86_vpexpandd_128");
    }

    #[test]
    fn vector_operations() {
        let ops = |name: &str, args: &[OperandTy], ret: OperandTy| match lookup(name, args, &[ret], &mut |_| None)? {
            Lowering::Ops(o) => Some(o),
            l => panic!("{name}: {l:?}"),
        };
        let shift = |op, shape| Some(Ops::ShiftBy { op, shape });
        assert_eq!(ops("sse2.psrli.d", &[D4, I32], D4), shift(BinaryOp::Ushr, VecShape::I32x4));
        assert_eq!(ops("avx2.pslli.d", &[D8, I32], D8), shift(BinaryOp::Ishl, VecShape::I32x8));
        assert_eq!(ops("avx512.psrai.d.512", &[D16, I32], D16), shift(BinaryOp::Sshr, VecShape::I32x16));
        assert_eq!(ops("avx2.pslli.d", &[D4, I32], D4), None);
        assert_eq!(ops("avx2.pmovmskb", &[V32], I32), Some(Ops::SignBits { shape: VecShape::I8x32, to: Type::I32 }));
        let d2 = OperandTy::Vector { lane: Type::F64, lanes: 2 };
        assert_eq!(ops("sse2.ucomineq.sd", &[d2, d2], I32), Some(Ops::CompareLowest { cc: FloatCC::Ne, shape: VecShape::F64x2 }));
        assert_eq!(ops("sse41.ptestc", &[OperandTy::Vector { lane: Type::I64, lanes: 2 }; 2], I32), Some(Ops::Test(TestFlag::Carry)));
        assert_eq!(ops("sse2.no.such", &[D4], D4), None);
    }

    #[test]
    fn avx512_names_map_onto_registry_entries() {
        for (rest, base, form, bits) in [
            ("pshuf.b.512", "vpshufb", Avx512Form::Bin, 512),
            ("psad.bw.512", "vpsadbw", Avx512Form::Bin, 512),
            ("pmaddubs.w.512", "vpmaddubsw", Avx512Form::Bin, 512),
            ("pmaddw.d.512", "vpmaddwd", Avx512Form::Bin, 512),
            ("packuswb.512", "vpackuswb", Avx512Form::Bin, 512),
            ("pavg.w.512", "vpavgw", Avx512Form::Bin, 512),
            ("pmul.hr.sw.512", "vpmulhrsw", Avx512Form::Bin, 512),
            ("permvar.si.512", "vpermvard", Avx512Form::Bin, 512),
            ("permvar.di.256", "vpermvarq", Avx512Form::Bin, 256),
            ("permvar.hi.128", "vpermvarw", Avx512Form::Bin, 128),
            ("vpermi2var.q.256", "vpermi2q", Avx512Form::Permi2, 256),
            ("vpermi2var.hi.512", "vpermi2w", Avx512Form::Permi2, 512),
            ("permvar.qi.512", "vpermvarb", Avx512Form::Bin, 512),
            ("permvar.qi.128", "vpermvarb", Avx512Form::Bin, 128),
            ("vpermi2var.qi.256", "vpermi2b", Avx512Form::Permi2, 256),
            ("pmultishift.qb.512", "vpmultishiftqb", Avx512Form::Bin, 512),
            ("pmultishift.qb.256", "vpmultishiftqb", Avx512Form::Bin, 256),
            ("pternlog.q.128", "vpternlogq", Avx512Form::TernLog, 128),
            ("psll.w.512", "vpsllw", Avx512Form::ShiftCount, 512),
            ("psra.q.128", "vpsraq", Avx512Form::ShiftCount, 128),
            ("psrav.q.256", "vpsravq", Avx512Form::Bin, 256),
            ("psllv.w.128", "vpsllvw", Avx512Form::Bin, 128),
            ("mask.compress.ps.512", "vcompressps", Avx512Form::Compress, 512),
            ("mask.expand.q.128", "vpexpandq", Avx512Form::Expand, 128),
            ("mask.compress.b.512", "vpcompressb", Avx512Form::Compress, 512),
            ("mask.compress.v64i8", "vpcompressb", Avx512Form::Compress, 512),
            ("mask.compress.v8i16", "vpcompressw", Avx512Form::Compress, 128),
            ("mask.compress.v8f64", "vcompresspd", Avx512Form::Compress, 512),
            ("mask.expand.v32i8", "vpexpandb", Avx512Form::Expand, 256),
            ("mask.expand.w.256", "vpexpandw", Avx512Form::Expand, 256),
            ("mask.expand.v4f32", "vexpandps", Avx512Form::Expand, 128),
            ("mask.pmov.qb.512", "vpmovqb", Avx512Form::Narrow, 512),
            ("mask.pmovs.dw.256", "vpmovsdw", Avx512Form::Narrow, 256),
            ("mask.pmovus.wb.128", "vpmovuswb", Avx512Form::Narrow, 128),
            ("mask.cmp.ps.512", "vcmpps_mask", Avx512Form::CmpMask, 512),
            ("mask.cmp.pd.128", "vcmppd_mask", Avx512Form::CmpMask, 128),
            ("mask.rndscale.ps.512", "vrndscaleps", Avx512Form::RoundScale, 512),
            ("mask.rndscale.ps.128", "vrndscaleps", Avx512Form::RoundScale, 128),
            ("mask.rndscale.pd.256", "vrndscalepd", Avx512Form::RoundScale, 256),
        ] {
            assert_eq!(avx512(rest), Some((base.to_string(), form, bits)), "`{rest}`");
        }
        for other in [
            "vpshufbitqmb.512",
            "psllv.d.256",
            "mask.pmov.qd.mem.512",
            "conflict.d.512",
            "vpdpbusd.512",
            "pshuf.b.256",
            "pternlog.d",
            "mask.compress.v64i7",
            "mask.compress.b.64",
            "mask.expand.load.v64i8",
            "mask.rndscale.ss",
            "mask.rndscale.sd",
        ] {
            assert_eq!(avx512(other), None, "`{other}` is not one instruction");
        }
    }
}
