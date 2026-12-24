//! The EVEX instruction table.

use crate::X86Features;
use crate::encode::{self, EvexRm, Mask, Mem, NONE, VecLen, VexMap, VexPp};

/// The CPU feature an EVEX instruction needs. Below 512 bits every one of
/// them also needs AVX512VL.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Feature {
    /// AVX512F.
    F,
    /// AVX512BW: byte and word lanes.
    Bw,
    /// AVX512DQ.
    Dq,
    /// AVX512IFMA.
    Ifma,
    /// VPCLMULQDQ, with AVX512F for the EVEX form.
    Vpclmulqdq,
    /// AVX512VBMI: byte permutes and `vpmultishiftqb`.
    Vbmi,
    /// AVX512VPOPCNTDQ.
    Vpopcntdq,
    /// AVX512BF16.
    Bf16,
    /// AVX512CD.
    Cd,
}

/// Register class of one operand.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Opd {
    /// `xmm`, `ymm` or `zmm`, by the instruction's vector length.
    Vl,
    /// Half the vector length, at least `xmm`: `ymm` at 512 bits, `xmm` below.
    Half,
    /// Always `xmm`.
    Xmm,
    /// Always `ymm`.
    Ymm,
    /// An opmask register `k0..k7`.
    K,
    /// A 32-bit general register.
    Gpr32,
    /// A 64-bit general register.
    Gpr64,
}

impl Opd {
    /// Number of registers of this class the encoding can name.
    #[inline]
    pub const fn count(self) -> u8 {
        match self {
            Opd::Vl | Opd::Half | Opd::Xmm | Opd::Ymm => 32,
            Opd::K => 8,
            Opd::Gpr32 | Opd::Gpr64 => 16,
        }
    }
}

/// Tuple type of a memory operand: how many bytes one unit of the
/// compressed displacement (`disp8*N`) stands for.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Tuple {
    /// Full vector; one element when the operand is broadcast.
    Full,
    /// Full vector, no broadcast form.
    FullMem,
    /// Half a vector; one element when the operand is broadcast.
    Half,
    /// Half a vector, no broadcast form.
    HalfMem,
    /// A quarter of a vector.
    QuarterMem,
    /// An eighth of a vector.
    EighthMem,
    /// One scalar element of this many bytes.
    Scalar(u8),
    /// Two elements: 8 bytes for `W0`, 16 for `W1`.
    Tuple2,
    /// Four elements: 16 bytes for `W0`, 32 for `W1`.
    Tuple4,
    /// Eight 32-bit elements: 32 bytes.
    Tuple8,
    /// A 128-bit memory operand whatever the vector length.
    Mem128,
}

impl Tuple {
    /// The `disp8*N` scale in bytes at vector length `ll`. `w` is the
    /// instruction's `W` bit and `bcst` whether the operand is broadcast.
    pub const fn disp8_scale(self, ll: VecLen, w: bool, bcst: bool) -> u32 {
        let vl = ll.bytes();
        let elem = if w { 8 } else { 4 };
        match self {
            Tuple::Full | Tuple::Half if bcst => elem,
            Tuple::Full | Tuple::FullMem => vl,
            Tuple::Half | Tuple::HalfMem => vl / 2,
            Tuple::QuarterMem => vl / 4,
            Tuple::EighthMem => vl / 8,
            Tuple::Scalar(n) => n as u32,
            Tuple::Tuple2 => 2 * elem,
            Tuple::Tuple4 => 4 * elem,
            Tuple::Tuple8 => 32,
            Tuple::Mem128 => 16,
        }
    }
}

/// What the ModRM.reg field holds.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum RegSlot {
    /// A register operand of this class.
    Opd(Opd),
    /// An opcode extension (`/digit`).
    Digit(u8),
}

/// What ModRM.rm may address.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum RmKind {
    /// A register only.
    Reg,
    /// Memory only.
    Mem,
    /// A register or memory.
    Any,
}

/// The encoding slot of the operand an instruction writes: the first
/// operand in Intel syntax.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Dst {
    /// ModRM.reg; the other operands follow as `vvvv`, ModRM.rm.
    Reg,
    /// ModRM.rm; ModRM.reg is the source.
    Rm,
    /// `EVEX.vvvv`; ModRM.rm is the source and ModRM.reg an opcode extension.
    Vvvv,
}

/// Where the operands of an instruction go.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub struct Form {
    pub reg: RegSlot,
    /// Class of the `EVEX.vvvv` operand, if the instruction has one.
    pub vvvv: Option<Opd>,
    /// Class of a register in ModRM.rm.
    pub rm: Opd,
    pub rm_kind: RmKind,
    pub dst: Dst,
    /// The instruction ends with an immediate byte.
    pub imm8: bool,
}

/// What write masking an instruction allows.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Masking {
    /// No write mask.
    None,
    /// `{k}` only: a compare into an opmask register, or a store.
    Merge,
    /// `{k}` and `{k}{z}`. A memory destination still takes `{k}` only.
    Zero,
}

/// A register or memory operand in ModRM.rm.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum RegMem {
    Reg(u8),
    Mem(Mem),
}

/// The operands of one EVEX instruction, by encoding slot.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct EvexArgs {
    pub ll: VecLen,
    /// ModRM.reg register (ignored when the form has an opcode extension).
    pub reg: u8,
    /// `EVEX.vvvv` register (0 when the form has none).
    pub vvvv: u8,
    pub rm: RegMem,
    pub mask: Mask,
    /// Broadcast one element of the memory operand (`{1toN}`).
    pub bcst: bool,
    /// Immediate byte (ignored when the form has none).
    pub imm: u8,
}

/// One EVEX instruction form.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct EvexOp {
    /// Mnemonic, as LLVM spells it.
    pub name: &'static str,
    pub map: VexMap,
    pub pp: VexPp,
    pub w: bool,
    pub opcode: u8,
    pub form: Form,
    pub tuple: Tuple,
    pub feature: Feature,
    /// Vector lengths the form exists at: bit `VecLen as u8`.
    pub lens: u8,
    pub masking: Masking,
    /// The memory operand has a `{1toN}` broadcast form.
    pub bcst: bool,
}

impl EvexOp {
    /// Whether the form exists at vector length `ll`.
    #[inline]
    pub const fn has_len(&self, ll: VecLen) -> bool {
        self.lens & (1 << ll as u8) != 0
    }

    /// Whether a function with `features` may execute this form at `ll`:
    /// AVX512F, the form's own feature, and AVX512VL below 512 bits.
    pub const fn enabled(&self, ll: VecLen, features: &X86Features) -> bool {
        let own = match self.feature {
            Feature::F => true,
            Feature::Bw => features.avx512bw,
            Feature::Dq => features.avx512dq,
            Feature::Ifma => features.avx512ifma,
            Feature::Vpclmulqdq => features.vpclmulqdq,
            Feature::Vbmi => features.avx512vbmi,
            Feature::Vpopcntdq => features.avx512vpopcntdq,
            Feature::Bf16 => features.avx512bf16,
            Feature::Cd => features.avx512cd,
        };
        features.avx512f && own && (matches!(ll, VecLen::L512) || features.avx512vl) && self.has_len(ll)
    }

    /// The `disp8*N` scale of the memory operand at `ll`.
    #[inline]
    pub const fn disp8_scale(&self, ll: VecLen, bcst: bool) -> u32 {
        self.tuple.disp8_scale(ll, self.w, bcst)
    }

    /// Whether `a` is a combination of operands this form can encode.
    pub fn accepts(&self, a: &EvexArgs) -> bool {
        let f = &self.form;
        let reg_ok = match f.reg {
            RegSlot::Opd(c) => a.reg < c.count(),
            RegSlot::Digit(_) => true,
        };
        let vvvv_ok = match f.vvvv {
            Some(c) => a.vvvv < c.count(),
            None => a.vvvv == 0,
        };
        let (rm_ok, mem) = match a.rm {
            RegMem::Reg(r) => (f.rm_kind != RmKind::Mem && r < f.rm.count(), false),
            RegMem::Mem(m) => {
                let base_ok = m.base == NONE || m.base < 16;
                // rsp cannot be an index, and RIP-relative operands have none.
                let index_ok = m.index == NONE || (m.index < 16 && m.index != 4 && m.base != NONE);
                (f.rm_kind != RmKind::Reg && base_ok && index_ok && m.shift < 4, true)
            }
        };
        let mem_dst = mem && f.dst == Dst::Rm;
        let mask_ok = match self.masking {
            _ if a.mask.k == 0 => !a.mask.zeroing,
            Masking::None => false,
            Masking::Merge => a.mask.k < 8 && !a.mask.zeroing,
            Masking::Zero => a.mask.k < 8 && !(a.mask.zeroing && mem_dst),
        };
        self.has_len(a.ll) && reg_ok && vvvv_ok && rm_ok && mask_ok && (!a.bcst || (self.bcst && mem))
    }

    /// Appends the instruction to `code`.
    pub fn encode(&self, code: &mut Vec<u8>, a: EvexArgs) -> usize {
        // A real check, not a debug one: operands out of range would set
        // the wrong prefix bits, and `{k0}{z}` or a stray mask would change
        // what the instruction does, without any other sign.
        assert!(self.accepts(&a), "{}: invalid operands {a:?}", self.name);
        let reg = match self.form.reg {
            RegSlot::Opd(_) => a.reg,
            RegSlot::Digit(d) => d,
        };
        let at = match a.rm {
            RegMem::Reg(rm) => {
                encode::evex_prefix(code, self.map, self.pp, self.w, a.ll, reg, a.vvvv, EvexRm::Reg(rm), a.mask, false, self.opcode);
                code.push(0xC0 | ((reg & 7) << 3) | (rm & 7));
                0
            }
            RegMem::Mem(mem) => {
                let n = self.disp8_scale(a.ll, a.bcst);
                encode::evex_rm(code, self.map, self.pp, self.w, a.ll, self.opcode, reg, a.vvvv, mem, n, a.mask, a.bcst)
            }
        };
        if self.form.imm8 {
            code.push(a.imm);
        }
        at
    }
}

// ------------------------------------------------------------ the table

const fn form(reg: RegSlot, vvvv: Option<Opd>, rm: Opd, rm_kind: RmKind, dst: Dst, imm8: bool) -> Form {
    Form { reg, vvvv, rm, rm_kind, dst, imm8 }
}

const V: RegSlot = RegSlot::Opd(Opd::Vl);
const K: RegSlot = RegSlot::Opd(Opd::K);

/// `op dst, src1, src2/m`.
const RVM: Form = form(V, Some(Opd::Vl), Opd::Vl, RmKind::Any, Dst::Reg, false);
/// `op dst, src1, src2/m, imm8`.
const RVMI: Form = form(V, Some(Opd::Vl), Opd::Vl, RmKind::Any, Dst::Reg, true);
/// `op dst, src, xmm/m128`: a shift by the count in an `xmm` register.
const RVX: Form = form(V, Some(Opd::Vl), Opd::Xmm, RmKind::Any, Dst::Reg, false);
/// `op dst, src/m`.
const RM: Form = form(V, None, Opd::Vl, RmKind::Any, Dst::Reg, false);
/// `op dst, src/m, imm8`.
const RMI: Form = form(V, None, Opd::Vl, RmKind::Any, Dst::Reg, true);
/// `op [mem], src`: the store direction of a move.
const STORE: Form = form(V, None, Opd::Vl, RmKind::Mem, Dst::Rm, false);
/// `op dst/m, src`.
const MR: Form = form(V, None, Opd::Vl, RmKind::Any, Dst::Rm, false);
/// `op k, src1, src2/m, imm8`: a compare into an opmask register.
const KVMI: Form = form(K, Some(Opd::Vl), Opd::Vl, RmKind::Any, Dst::Reg, true);
/// `op k, src`: the sign bits of the lanes into an opmask register.
const K_FROM_V: Form = form(K, None, Opd::Vl, RmKind::Reg, Dst::Reg, false);
/// `op dst, k`: each lane all ones or zero from an opmask register.
const V_FROM_K: Form = form(V, None, Opd::K, RmKind::Reg, Dst::Reg, false);
/// `op dst, [mem]`.
const R_MEM: Form = form(V, None, Opd::Xmm, RmKind::Mem, Dst::Reg, false);

/// `op dst, src/m` with a source register of class `rm`.
const fn rm_from(rm: Opd, rm_kind: RmKind) -> Form {
    form(V, None, rm, rm_kind, Dst::Reg, false)
}
/// `op dst/m, src` with a destination register of class `rm`.
const fn mr_to(rm: Opd) -> Form {
    form(V, None, rm, RmKind::Any, Dst::Rm, false)
}
/// `op dst/m, src, imm8` with a destination register of class `rm`.
const fn mri_to(rm: Opd) -> Form {
    form(V, None, rm, RmKind::Any, Dst::Rm, true)
}
/// `op dst, src1, src2/m, imm8` with a second source of class `rm`.
const fn rvmi_from(rm: Opd) -> Form {
    form(V, Some(Opd::Vl), rm, RmKind::Any, Dst::Reg, true)
}
/// `op dst, src/m, imm8` with opcode extension `/digit`: a shift or
/// rotate by an immediate.
const fn vmi(digit: u8) -> Form {
    form(RegSlot::Digit(digit), Some(Opd::Vl), Opd::Vl, RmKind::Any, Dst::Vvvv, true)
}

const W0: bool = false;
const W1: bool = true;

const L128: u8 = 1 << VecLen::L128 as u8;
const L256: u8 = 1 << VecLen::L256 as u8;
const L512: u8 = 1 << VecLen::L512 as u8;
/// Every vector length.
const ANY: u8 = L128 | L256 | L512;
/// 256 and 512 bits: the forms that move whole 128-bit lanes.
const WIDE: u8 = L256 | L512;

use Feature::{Bf16, Bw, Cd, Dq, F, Ifma, Vbmi, Vpclmulqdq, Vpopcntdq};
use Masking::{Merge as MK, None as M0, Zero as MZ};
use Tuple::{EighthMem, Full, FullMem, HalfMem, Mem128, QuarterMem, Scalar, Tuple4};
use VexMap::{Of, Of3a, Of38};
use VexPp::{None as NP, P66, PF2, PF3};

/// No broadcast form.
const NB: bool = false;
/// `{1toN}` broadcast of the memory operand.
const BC: bool = true;

macro_rules! evex_ops {
    ($($id:ident = $name:literal, $map:ident, $pp:ident, $w:ident, $opc:literal, $form:expr, $tuple:expr, $feat:ident, $lens:ident, $mask:ident, $bcst:ident;)*) => {
        $(
            pub const $id: EvexOp = EvexOp {
                name: $name,
                map: $map,
                pp: $pp,
                w: $w,
                opcode: $opc,
                form: $form,
                tuple: $tuple,
                feature: $feat,
                lens: $lens,
                masking: $mask,
                bcst: $bcst,
            };
        )*
        /// Every row of the table.
        pub const ALL: &[EvexOp] = &[$($id),*];
    };
}

evex_ops! {
    // ---- moves: load and store directions
    VMOVDQU8 = "vmovdqu8", Of, PF2, W0, 0x6F, RM, FullMem, Bw, ANY, MZ, NB;
    VMOVDQU8_ST = "vmovdqu8", Of, PF2, W0, 0x7F, STORE, FullMem, Bw, ANY, MK, NB;
    VMOVDQU16 = "vmovdqu16", Of, PF2, W1, 0x6F, RM, FullMem, Bw, ANY, MZ, NB;
    VMOVDQU16_ST = "vmovdqu16", Of, PF2, W1, 0x7F, STORE, FullMem, Bw, ANY, MK, NB;
    VMOVDQU32 = "vmovdqu32", Of, PF3, W0, 0x6F, RM, FullMem, F, ANY, MZ, NB;
    VMOVDQU32_ST = "vmovdqu32", Of, PF3, W0, 0x7F, STORE, FullMem, F, ANY, MK, NB;
    VMOVDQU64 = "vmovdqu64", Of, PF3, W1, 0x6F, RM, FullMem, F, ANY, MZ, NB;
    VMOVDQU64_ST = "vmovdqu64", Of, PF3, W1, 0x7F, STORE, FullMem, F, ANY, MK, NB;
    VMOVDQA64 = "vmovdqa64", Of, P66, W1, 0x6F, RM, FullMem, F, ANY, MZ, NB;
    VMOVUPS = "vmovups", Of, NP, W0, 0x10, RM, FullMem, F, ANY, MZ, NB;
    VMOVUPS_ST = "vmovups", Of, NP, W0, 0x11, STORE, FullMem, F, ANY, MK, NB;
    VMOVAPS = "vmovaps", Of, NP, W0, 0x28, RM, FullMem, F, ANY, MZ, NB;

    // ---- integer add, subtract, multiply
    VPADDB = "vpaddb", Of, P66, W0, 0xFC, RVM, FullMem, Bw, ANY, MZ, NB;
    VPADDW = "vpaddw", Of, P66, W0, 0xFD, RVM, FullMem, Bw, ANY, MZ, NB;
    VPADDD = "vpaddd", Of, P66, W0, 0xFE, RVM, Full, F, ANY, MZ, BC;
    VPADDQ = "vpaddq", Of, P66, W1, 0xD4, RVM, Full, F, ANY, MZ, BC;
    VPSUBB = "vpsubb", Of, P66, W0, 0xF8, RVM, FullMem, Bw, ANY, MZ, NB;
    VPSUBW = "vpsubw", Of, P66, W0, 0xF9, RVM, FullMem, Bw, ANY, MZ, NB;
    VPSUBD = "vpsubd", Of, P66, W0, 0xFA, RVM, Full, F, ANY, MZ, BC;
    VPSUBQ = "vpsubq", Of, P66, W1, 0xFB, RVM, Full, F, ANY, MZ, BC;
    VPMULLW = "vpmullw", Of, P66, W0, 0xD5, RVM, FullMem, Bw, ANY, MZ, NB;
    VPMULLD = "vpmulld", Of38, P66, W0, 0x40, RVM, Full, F, ANY, MZ, BC;
    VPMULLQ = "vpmullq", Of38, P66, W1, 0x40, RVM, Full, Dq, ANY, MZ, BC;
    VPMULDQ = "vpmuldq", Of38, P66, W1, 0x28, RVM, Full, F, ANY, MZ, BC;
    VPMULUDQ = "vpmuludq", Of, P66, W1, 0xF4, RVM, Full, F, ANY, MZ, BC;
    VPMULHW = "vpmulhw", Of, P66, W0, 0xE5, RVM, FullMem, Bw, ANY, MZ, NB;
    VPMULHUW = "vpmulhuw", Of, P66, W0, 0xE4, RVM, FullMem, Bw, ANY, MZ, NB;
    VPMULHRSW = "vpmulhrsw", Of38, P66, W0, 0x0B, RVM, FullMem, Bw, ANY, MZ, NB;
    VPMADDUBSW = "vpmaddubsw", Of38, P66, W0, 0x04, RVM, FullMem, Bw, ANY, MZ, NB;
    VPMADDWD = "vpmaddwd", Of, P66, W0, 0xF5, RVM, FullMem, Bw, ANY, MZ, NB;
    VPSADBW = "vpsadbw", Of, P66, W0, 0xF6, RVM, FullMem, Bw, ANY, M0, NB;
    VPAVGB = "vpavgb", Of, P66, W0, 0xE0, RVM, FullMem, Bw, ANY, MZ, NB;
    VPAVGW = "vpavgw", Of, P66, W0, 0xE3, RVM, FullMem, Bw, ANY, MZ, NB;

    // ---- bitwise
    VPANDQ = "vpandq", Of, P66, W1, 0xDB, RVM, Full, F, ANY, MZ, BC;
    VPANDNQ = "vpandnq", Of, P66, W1, 0xDF, RVM, Full, F, ANY, MZ, BC;
    VPORQ = "vporq", Of, P66, W1, 0xEB, RVM, Full, F, ANY, MZ, BC;
    VPXORD = "vpxord", Of, P66, W0, 0xEF, RVM, Full, F, ANY, MZ, BC;
    VPXORQ = "vpxorq", Of, P66, W1, 0xEF, RVM, Full, F, ANY, MZ, BC;
    VPTERNLOGD = "vpternlogd", Of3a, P66, W0, 0x25, RVMI, Full, F, ANY, MZ, BC;
    VPTERNLOGQ = "vpternlogq", Of3a, P66, W1, 0x25, RVMI, Full, F, ANY, MZ, BC;

    // ---- packed population count
    VPOPCNTD = "vpopcntd", Of38, P66, W0, 0x55, RM, Full, Vpopcntdq, ANY, MZ, BC;
    VPOPCNTQ = "vpopcntq", Of38, P66, W1, 0x55, RM, Full, Vpopcntdq, ANY, MZ, BC;

    // ---- packed leading-zero count
    VPLZCNTD = "vplzcntd", Of38, P66, W0, 0x44, RM, Full, Cd, ANY, MZ, BC;
    VPLZCNTQ = "vplzcntq", Of38, P66, W1, 0x44, RM, Full, Cd, ANY, MZ, BC;

    // ---- minimum, maximum, absolute value
    VPMINSB = "vpminsb", Of38, P66, W0, 0x38, RVM, FullMem, Bw, ANY, MZ, NB;
    VPMINSW = "vpminsw", Of, P66, W0, 0xEA, RVM, FullMem, Bw, ANY, MZ, NB;
    VPMINSD = "vpminsd", Of38, P66, W0, 0x39, RVM, Full, F, ANY, MZ, BC;
    VPMINSQ = "vpminsq", Of38, P66, W1, 0x39, RVM, Full, F, ANY, MZ, BC;
    VPMINUB = "vpminub", Of, P66, W0, 0xDA, RVM, FullMem, Bw, ANY, MZ, NB;
    VPMINUW = "vpminuw", Of38, P66, W0, 0x3A, RVM, FullMem, Bw, ANY, MZ, NB;
    VPMINUD = "vpminud", Of38, P66, W0, 0x3B, RVM, Full, F, ANY, MZ, BC;
    VPMINUQ = "vpminuq", Of38, P66, W1, 0x3B, RVM, Full, F, ANY, MZ, BC;
    VPMAXSB = "vpmaxsb", Of38, P66, W0, 0x3C, RVM, FullMem, Bw, ANY, MZ, NB;
    VPMAXSW = "vpmaxsw", Of, P66, W0, 0xEE, RVM, FullMem, Bw, ANY, MZ, NB;
    VPMAXSD = "vpmaxsd", Of38, P66, W0, 0x3D, RVM, Full, F, ANY, MZ, BC;
    VPMAXSQ = "vpmaxsq", Of38, P66, W1, 0x3D, RVM, Full, F, ANY, MZ, BC;
    VPMAXUB = "vpmaxub", Of, P66, W0, 0xDE, RVM, FullMem, Bw, ANY, MZ, NB;
    VPMAXUW = "vpmaxuw", Of38, P66, W0, 0x3E, RVM, FullMem, Bw, ANY, MZ, NB;
    VPMAXUD = "vpmaxud", Of38, P66, W0, 0x3F, RVM, Full, F, ANY, MZ, BC;
    VPMAXUQ = "vpmaxuq", Of38, P66, W1, 0x3F, RVM, Full, F, ANY, MZ, BC;

    // ---- shifts by the count in an xmm register
    VPSLLW = "vpsllw", Of, P66, W0, 0xF1, RVX, Mem128, Bw, ANY, MZ, NB;
    VPSLLD = "vpslld", Of, P66, W0, 0xF2, RVX, Mem128, F, ANY, MZ, NB;
    VPSLLQ = "vpsllq", Of, P66, W1, 0xF3, RVX, Mem128, F, ANY, MZ, NB;
    VPSRLW = "vpsrlw", Of, P66, W0, 0xD1, RVX, Mem128, Bw, ANY, MZ, NB;
    VPSRLD = "vpsrld", Of, P66, W0, 0xD2, RVX, Mem128, F, ANY, MZ, NB;
    VPSRLQ = "vpsrlq", Of, P66, W1, 0xD3, RVX, Mem128, F, ANY, MZ, NB;
    VPSRAW = "vpsraw", Of, P66, W0, 0xE1, RVX, Mem128, Bw, ANY, MZ, NB;
    VPSRAD = "vpsrad", Of, P66, W0, 0xE2, RVX, Mem128, F, ANY, MZ, NB;
    VPSRAQ = "vpsraq", Of, P66, W1, 0xE2, RVX, Mem128, F, ANY, MZ, NB;

    // ---- shifts and rotates by an immediate
    VPSLLW_I = "vpsllw", Of, P66, W0, 0x71, vmi(6), FullMem, Bw, ANY, MZ, NB;
    VPSLLD_I = "vpslld", Of, P66, W0, 0x72, vmi(6), Full, F, ANY, MZ, BC;
    VPSLLQ_I = "vpsllq", Of, P66, W1, 0x73, vmi(6), Full, F, ANY, MZ, BC;
    VPSRLW_I = "vpsrlw", Of, P66, W0, 0x71, vmi(2), FullMem, Bw, ANY, MZ, NB;
    VPSRLD_I = "vpsrld", Of, P66, W0, 0x72, vmi(2), Full, F, ANY, MZ, BC;
    VPSRLQ_I = "vpsrlq", Of, P66, W1, 0x73, vmi(2), Full, F, ANY, MZ, BC;
    VPSRAW_I = "vpsraw", Of, P66, W0, 0x71, vmi(4), FullMem, Bw, ANY, MZ, NB;
    VPSRAD_I = "vpsrad", Of, P66, W0, 0x72, vmi(4), Full, F, ANY, MZ, BC;
    VPSRAQ_I = "vpsraq", Of, P66, W1, 0x72, vmi(4), Full, F, ANY, MZ, BC;
    VPROLD_I = "vprold", Of, P66, W0, 0x72, vmi(1), Full, F, ANY, MZ, BC;
    VPROLQ_I = "vprolq", Of, P66, W1, 0x72, vmi(1), Full, F, ANY, MZ, BC;
    VPRORD_I = "vprord", Of, P66, W0, 0x72, vmi(0), Full, F, ANY, MZ, BC;
    VPRORQ_I = "vprorq", Of, P66, W1, 0x72, vmi(0), Full, F, ANY, MZ, BC;

    // ---- shifts and rotates by a count per lane
    VPSLLVW = "vpsllvw", Of38, P66, W1, 0x12, RVM, FullMem, Bw, ANY, MZ, NB;
    VPSLLVD = "vpsllvd", Of38, P66, W0, 0x47, RVM, Full, F, ANY, MZ, BC;
    VPSLLVQ = "vpsllvq", Of38, P66, W1, 0x47, RVM, Full, F, ANY, MZ, BC;
    VPSRLVW = "vpsrlvw", Of38, P66, W1, 0x10, RVM, FullMem, Bw, ANY, MZ, NB;
    VPSRLVD = "vpsrlvd", Of38, P66, W0, 0x45, RVM, Full, F, ANY, MZ, BC;
    VPSRLVQ = "vpsrlvq", Of38, P66, W1, 0x45, RVM, Full, F, ANY, MZ, BC;
    VPSRAVW = "vpsravw", Of38, P66, W1, 0x11, RVM, FullMem, Bw, ANY, MZ, NB;
    VPSRAVD = "vpsravd", Of38, P66, W0, 0x46, RVM, Full, F, ANY, MZ, BC;
    VPSRAVQ = "vpsravq", Of38, P66, W1, 0x46, RVM, Full, F, ANY, MZ, BC;
    VPROLVD = "vprolvd", Of38, P66, W0, 0x15, RVM, Full, F, ANY, MZ, BC;
    VPROLVQ = "vprolvq", Of38, P66, W1, 0x15, RVM, Full, F, ANY, MZ, BC;
    VPRORVD = "vprorvd", Of38, P66, W0, 0x14, RVM, Full, F, ANY, MZ, BC;
    VPRORVQ = "vprorvq", Of38, P66, W1, 0x14, RVM, Full, F, ANY, MZ, BC;

    // ---- float arithmetic
    VADDPS = "vaddps", Of, NP, W0, 0x58, RVM, Full, F, ANY, MZ, BC;
    VADDPD = "vaddpd", Of, P66, W1, 0x58, RVM, Full, F, ANY, MZ, BC;
    VMULPS = "vmulps", Of, NP, W0, 0x59, RVM, Full, F, ANY, MZ, BC;
    VMULPD = "vmulpd", Of, P66, W1, 0x59, RVM, Full, F, ANY, MZ, BC;
    VSUBPS = "vsubps", Of, NP, W0, 0x5C, RVM, Full, F, ANY, MZ, BC;
    VSUBPD = "vsubpd", Of, P66, W1, 0x5C, RVM, Full, F, ANY, MZ, BC;
    VMINPS = "vminps", Of, NP, W0, 0x5D, RVM, Full, F, ANY, MZ, BC;
    VMINPD = "vminpd", Of, P66, W1, 0x5D, RVM, Full, F, ANY, MZ, BC;
    VDIVPS = "vdivps", Of, NP, W0, 0x5E, RVM, Full, F, ANY, MZ, BC;
    VDIVPD = "vdivpd", Of, P66, W1, 0x5E, RVM, Full, F, ANY, MZ, BC;
    VMAXPS = "vmaxps", Of, NP, W0, 0x5F, RVM, Full, F, ANY, MZ, BC;
    VMAXPD = "vmaxpd", Of, P66, W1, 0x5F, RVM, Full, F, ANY, MZ, BC;
    VSQRTPS = "vsqrtps", Of, NP, W0, 0x51, RM, Full, F, ANY, MZ, BC;
    VSQRTPD = "vsqrtpd", Of, P66, W1, 0x51, RM, Full, F, ANY, MZ, BC;
    VRCP14PS = "vrcp14ps", Of38, P66, W0, 0x4C, RM, Full, F, ANY, MZ, BC;
    VRCP14PD = "vrcp14pd", Of38, P66, W1, 0x4C, RM, Full, F, ANY, MZ, BC;
    VRSQRT14PS = "vrsqrt14ps", Of38, P66, W0, 0x4E, RM, Full, F, ANY, MZ, BC;
    VRSQRT14PD = "vrsqrt14pd", Of38, P66, W1, 0x4E, RM, Full, F, ANY, MZ, BC;
    VRNDSCALEPS = "vrndscaleps", Of3a, P66, W0, 0x08, RMI, Full, F, ANY, MZ, BC;
    VRNDSCALEPD = "vrndscalepd", Of3a, P66, W1, 0x09, RMI, Full, F, ANY, MZ, BC;

    // ---- conversions between integer and float lanes
    VCVTDQ2PS = "vcvtdq2ps", Of, NP, W0, 0x5B, RM, Full, F, ANY, MZ, BC;
    VCVTUDQ2PS = "vcvtudq2ps", Of, PF2, W0, 0x7A, RM, Full, F, ANY, MZ, BC;
    VCVTTPS2UDQ = "vcvttps2udq", Of, NP, W0, 0x78, RM, Full, F, ANY, MZ, BC;
    VCVTQQ2PD = "vcvtqq2pd", Of, PF3, W1, 0xE6, RM, Full, Dq, ANY, MZ, BC;
    VCVTUQQ2PD = "vcvtuqq2pd", Of, PF3, W1, 0x7A, RM, Full, Dq, ANY, MZ, BC;

    // ---- compares into an opmask register; the immediate is the predicate
    VPCMPB = "vpcmpb", Of3a, P66, W0, 0x3F, KVMI, FullMem, Bw, ANY, MK, NB;
    VPCMPUB = "vpcmpub", Of3a, P66, W0, 0x3E, KVMI, FullMem, Bw, ANY, MK, NB;
    VPCMPW = "vpcmpw", Of3a, P66, W1, 0x3F, KVMI, FullMem, Bw, ANY, MK, NB;
    VPCMPUW = "vpcmpuw", Of3a, P66, W1, 0x3E, KVMI, FullMem, Bw, ANY, MK, NB;
    VPCMPD = "vpcmpd", Of3a, P66, W0, 0x1F, KVMI, Full, F, ANY, MK, BC;
    VPCMPUD = "vpcmpud", Of3a, P66, W0, 0x1E, KVMI, Full, F, ANY, MK, BC;
    VPCMPQ = "vpcmpq", Of3a, P66, W1, 0x1F, KVMI, Full, F, ANY, MK, BC;
    VPCMPUQ = "vpcmpuq", Of3a, P66, W1, 0x1E, KVMI, Full, F, ANY, MK, BC;
    VCMPPS = "vcmpps", Of, NP, W0, 0xC2, KVMI, Full, F, ANY, MK, BC;
    VCMPPD = "vcmppd", Of, P66, W1, 0xC2, KVMI, Full, F, ANY, MK, BC;

    // ---- opmask register to and from a vector of lane masks
    VPMOVB2M = "vpmovb2m", Of38, PF3, W0, 0x29, K_FROM_V, FullMem, Bw, ANY, M0, NB;
    VPMOVW2M = "vpmovw2m", Of38, PF3, W1, 0x29, K_FROM_V, FullMem, Bw, ANY, M0, NB;
    VPMOVD2M = "vpmovd2m", Of38, PF3, W0, 0x39, K_FROM_V, FullMem, Dq, ANY, M0, NB;
    VPMOVQ2M = "vpmovq2m", Of38, PF3, W1, 0x39, K_FROM_V, FullMem, Dq, ANY, M0, NB;
    VPMOVM2B = "vpmovm2b", Of38, PF3, W0, 0x28, V_FROM_K, FullMem, Bw, ANY, M0, NB;
    VPMOVM2W = "vpmovm2w", Of38, PF3, W1, 0x28, V_FROM_K, FullMem, Bw, ANY, M0, NB;
    VPMOVM2D = "vpmovm2d", Of38, PF3, W0, 0x38, V_FROM_K, FullMem, Dq, ANY, M0, NB;
    VPMOVM2Q = "vpmovm2q", Of38, PF3, W1, 0x38, V_FROM_K, FullMem, Dq, ANY, M0, NB;

    // ---- blend by opmask: the mask picks the second source
    VPBLENDMB = "vpblendmb", Of38, P66, W0, 0x66, RVM, FullMem, Bw, ANY, MZ, NB;
    VPBLENDMW = "vpblendmw", Of38, P66, W1, 0x66, RVM, FullMem, Bw, ANY, MZ, NB;
    VPBLENDMD = "vpblendmd", Of38, P66, W0, 0x64, RVM, Full, F, ANY, MZ, BC;
    VPBLENDMQ = "vpblendmq", Of38, P66, W1, 0x64, RVM, Full, F, ANY, MZ, BC;

    // ---- broadcasts: from an xmm register or memory, a general register, a 128/256-bit block
    VPBROADCASTB = "vpbroadcastb", Of38, P66, W0, 0x78, rm_from(Opd::Xmm, RmKind::Any), Scalar(1), Bw, ANY, MZ, NB;
    VPBROADCASTW = "vpbroadcastw", Of38, P66, W0, 0x79, rm_from(Opd::Xmm, RmKind::Any), Scalar(2), Bw, ANY, MZ, NB;
    VPBROADCASTD = "vpbroadcastd", Of38, P66, W0, 0x58, rm_from(Opd::Xmm, RmKind::Any), Scalar(4), F, ANY, MZ, NB;
    VPBROADCASTQ = "vpbroadcastq", Of38, P66, W1, 0x59, rm_from(Opd::Xmm, RmKind::Any), Scalar(8), F, ANY, MZ, NB;
    VPBROADCASTB_R = "vpbroadcastb", Of38, P66, W0, 0x7A, rm_from(Opd::Gpr32, RmKind::Reg), Scalar(1), Bw, ANY, MZ, NB;
    VPBROADCASTW_R = "vpbroadcastw", Of38, P66, W0, 0x7B, rm_from(Opd::Gpr32, RmKind::Reg), Scalar(2), Bw, ANY, MZ, NB;
    VPBROADCASTD_R = "vpbroadcastd", Of38, P66, W0, 0x7C, rm_from(Opd::Gpr32, RmKind::Reg), Scalar(4), F, ANY, MZ, NB;
    VPBROADCASTQ_R = "vpbroadcastq", Of38, P66, W1, 0x7C, rm_from(Opd::Gpr64, RmKind::Reg), Scalar(8), F, ANY, MZ, NB;
    VBROADCASTI32X4 = "vbroadcasti32x4", Of38, P66, W0, 0x5A, R_MEM, Tuple4, F, WIDE, MZ, NB;

    // ---- insert and extract 128/256-bit blocks
    VINSERTI32X4 = "vinserti32x4", Of3a, P66, W0, 0x38, rvmi_from(Opd::Xmm), Tuple4, F, WIDE, MZ, NB;
    VINSERTI64X4 = "vinserti64x4", Of3a, P66, W1, 0x3A, rvmi_from(Opd::Ymm), Tuple4, F, L512, MZ, NB;
    VEXTRACTI32X4 = "vextracti32x4", Of3a, P66, W0, 0x39, mri_to(Opd::Xmm), Tuple4, F, WIDE, MZ, NB;
    VEXTRACTI64X4 = "vextracti64x4", Of3a, P66, W1, 0x3B, mri_to(Opd::Ymm), Tuple4, F, L512, MZ, NB;

    // ---- shuffles inside each 128-bit lane
    VPSHUFB = "vpshufb", Of38, P66, W0, 0x00, RVM, FullMem, Bw, ANY, MZ, NB;
    VPSHUFD = "vpshufd", Of, P66, W0, 0x70, RMI, Full, F, ANY, MZ, BC;
    VPSHUFHW = "vpshufhw", Of, PF3, W0, 0x70, RMI, FullMem, Bw, ANY, MZ, NB;
    VPSHUFLW = "vpshuflw", Of, PF2, W0, 0x70, RMI, FullMem, Bw, ANY, MZ, NB;
    VPERMILPS_V = "vpermilps", Of38, P66, W0, 0x0C, RVM, Full, F, ANY, MZ, BC;
    VPERMILPD_V = "vpermilpd", Of38, P66, W1, 0x0D, RVM, Full, F, ANY, MZ, BC;
    VSHUFPS = "vshufps", Of, NP, W0, 0xC6, RVMI, Full, F, ANY, MZ, BC;
    VSHUFPD = "vshufpd", Of, P66, W1, 0xC6, RVMI, Full, F, ANY, MZ, BC;
    VPALIGNR = "vpalignr", Of3a, P66, W0, 0x0F, RVMI, FullMem, Bw, ANY, MZ, NB;
    VPUNPCKLBW = "vpunpcklbw", Of, P66, W0, 0x60, RVM, FullMem, Bw, ANY, MZ, NB;
    VPUNPCKLWD = "vpunpcklwd", Of, P66, W0, 0x61, RVM, FullMem, Bw, ANY, MZ, NB;
    VPUNPCKLDQ = "vpunpckldq", Of, P66, W0, 0x62, RVM, Full, F, ANY, MZ, BC;
    VPUNPCKLQDQ = "vpunpcklqdq", Of, P66, W1, 0x6C, RVM, Full, F, ANY, MZ, BC;
    VPUNPCKHBW = "vpunpckhbw", Of, P66, W0, 0x68, RVM, FullMem, Bw, ANY, MZ, NB;
    VPUNPCKHWD = "vpunpckhwd", Of, P66, W0, 0x69, RVM, FullMem, Bw, ANY, MZ, NB;
    VPUNPCKHDQ = "vpunpckhdq", Of, P66, W0, 0x6A, RVM, Full, F, ANY, MZ, BC;
    VPUNPCKHQDQ = "vpunpckhqdq", Of, P66, W1, 0x6D, RVM, Full, F, ANY, MZ, BC;
    VPACKSSWB = "vpacksswb", Of, P66, W0, 0x63, RVM, FullMem, Bw, ANY, MZ, NB;
    VPACKSSDW = "vpackssdw", Of, P66, W0, 0x6B, RVM, Full, Bw, ANY, MZ, BC;
    VPACKUSWB = "vpackuswb", Of, P66, W0, 0x67, RVM, FullMem, Bw, ANY, MZ, NB;
    VPACKUSDW = "vpackusdw", Of38, P66, W0, 0x2B, RVM, Full, Bw, ANY, MZ, BC;

    // ---- shuffles and permutes across 128-bit lanes
    VSHUFI32X4 = "vshufi32x4", Of3a, P66, W0, 0x43, RVMI, Full, F, WIDE, MZ, BC;
    VSHUFI64X2 = "vshufi64x2", Of3a, P66, W1, 0x43, RVMI, Full, F, WIDE, MZ, BC;
    VPERMW = "vpermw", Of38, P66, W1, 0x8D, RVM, FullMem, Bw, ANY, MZ, NB;
    VPERMD = "vpermd", Of38, P66, W0, 0x36, RVM, Full, F, WIDE, MZ, BC;
    VPERMQ = "vpermq", Of38, P66, W1, 0x36, RVM, Full, F, WIDE, MZ, BC;
    VPERMQ_I = "vpermq", Of3a, P66, W1, 0x00, RMI, Full, F, WIDE, MZ, BC;
    VPERMPS = "vpermps", Of38, P66, W0, 0x16, RVM, Full, F, WIDE, MZ, BC;
    VPERMPD = "vpermpd", Of38, P66, W1, 0x16, RVM, Full, F, WIDE, MZ, BC;
    VPERMPD_I = "vpermpd", Of3a, P66, W1, 0x01, RMI, Full, F, WIDE, MZ, BC;
    VPERMI2W = "vpermi2w", Of38, P66, W1, 0x75, RVM, FullMem, Bw, ANY, MZ, NB;
    VPERMI2D = "vpermi2d", Of38, P66, W0, 0x76, RVM, Full, F, ANY, MZ, BC;
    VPERMI2Q = "vpermi2q", Of38, P66, W1, 0x76, RVM, Full, F, ANY, MZ, BC;
    VPERMI2PS = "vpermi2ps", Of38, P66, W0, 0x77, RVM, Full, F, ANY, MZ, BC;
    VPERMI2PD = "vpermi2pd", Of38, P66, W1, 0x77, RVM, Full, F, ANY, MZ, BC;
    VPERMT2W = "vpermt2w", Of38, P66, W1, 0x7D, RVM, FullMem, Bw, ANY, MZ, NB;
    VPERMT2D = "vpermt2d", Of38, P66, W0, 0x7E, RVM, Full, F, ANY, MZ, BC;
    VPERMT2Q = "vpermt2q", Of38, P66, W1, 0x7E, RVM, Full, F, ANY, MZ, BC;
    VPERMT2PS = "vpermt2ps", Of38, P66, W0, 0x7F, RVM, Full, F, ANY, MZ, BC;
    VPERMT2PD = "vpermt2pd", Of38, P66, W1, 0x7F, RVM, Full, F, ANY, MZ, BC;
    VPERMB = "vpermb", Of38, P66, W0, 0x8D, RVM, FullMem, Vbmi, ANY, MZ, NB;
    VPERMI2B = "vpermi2b", Of38, P66, W0, 0x75, RVM, FullMem, Vbmi, ANY, MZ, NB;
    VPERMT2B = "vpermt2b", Of38, P66, W0, 0x7D, RVM, FullMem, Vbmi, ANY, MZ, NB;

    // ---- compress and expand under an opmask
    VPCOMPRESSD = "vpcompressd", Of38, P66, W0, 0x8B, MR, Scalar(4), F, ANY, MZ, NB;
    VPCOMPRESSQ = "vpcompressq", Of38, P66, W1, 0x8B, MR, Scalar(8), F, ANY, MZ, NB;
    VCOMPRESSPS = "vcompressps", Of38, P66, W0, 0x8A, MR, Scalar(4), F, ANY, MZ, NB;
    VCOMPRESSPD = "vcompresspd", Of38, P66, W1, 0x8A, MR, Scalar(8), F, ANY, MZ, NB;
    VPEXPANDD = "vpexpandd", Of38, P66, W0, 0x89, RM, Scalar(4), F, ANY, MZ, NB;
    VPEXPANDQ = "vpexpandq", Of38, P66, W1, 0x89, RM, Scalar(8), F, ANY, MZ, NB;
    VEXPANDPS = "vexpandps", Of38, P66, W0, 0x88, RM, Scalar(4), F, ANY, MZ, NB;
    VEXPANDPD = "vexpandpd", Of38, P66, W1, 0x88, RM, Scalar(8), F, ANY, MZ, NB;

    // ---- narrowing moves: truncating, signed saturating, unsigned saturating
    VPMOVQB = "vpmovqb", Of38, PF3, W0, 0x32, mr_to(Opd::Xmm), EighthMem, F, ANY, MZ, NB;
    VPMOVQW = "vpmovqw", Of38, PF3, W0, 0x34, mr_to(Opd::Xmm), QuarterMem, F, ANY, MZ, NB;
    VPMOVQD = "vpmovqd", Of38, PF3, W0, 0x35, mr_to(Opd::Half), HalfMem, F, ANY, MZ, NB;
    VPMOVDB = "vpmovdb", Of38, PF3, W0, 0x31, mr_to(Opd::Xmm), QuarterMem, F, ANY, MZ, NB;
    VPMOVDW = "vpmovdw", Of38, PF3, W0, 0x33, mr_to(Opd::Half), HalfMem, F, ANY, MZ, NB;
    VPMOVWB = "vpmovwb", Of38, PF3, W0, 0x30, mr_to(Opd::Half), HalfMem, Bw, ANY, MZ, NB;
    VPMOVSQB = "vpmovsqb", Of38, PF3, W0, 0x22, mr_to(Opd::Xmm), EighthMem, F, ANY, MZ, NB;
    VPMOVSQW = "vpmovsqw", Of38, PF3, W0, 0x24, mr_to(Opd::Xmm), QuarterMem, F, ANY, MZ, NB;
    VPMOVSQD = "vpmovsqd", Of38, PF3, W0, 0x25, mr_to(Opd::Half), HalfMem, F, ANY, MZ, NB;
    VPMOVSDB = "vpmovsdb", Of38, PF3, W0, 0x21, mr_to(Opd::Xmm), QuarterMem, F, ANY, MZ, NB;
    VPMOVSDW = "vpmovsdw", Of38, PF3, W0, 0x23, mr_to(Opd::Half), HalfMem, F, ANY, MZ, NB;
    VPMOVSWB = "vpmovswb", Of38, PF3, W0, 0x20, mr_to(Opd::Half), HalfMem, Bw, ANY, MZ, NB;
    VPMOVUSQB = "vpmovusqb", Of38, PF3, W0, 0x12, mr_to(Opd::Xmm), EighthMem, F, ANY, MZ, NB;
    VPMOVUSQW = "vpmovusqw", Of38, PF3, W0, 0x14, mr_to(Opd::Xmm), QuarterMem, F, ANY, MZ, NB;
    VPMOVUSQD = "vpmovusqd", Of38, PF3, W0, 0x15, mr_to(Opd::Half), HalfMem, F, ANY, MZ, NB;
    VPMOVUSDB = "vpmovusdb", Of38, PF3, W0, 0x11, mr_to(Opd::Xmm), QuarterMem, F, ANY, MZ, NB;
    VPMOVUSDW = "vpmovusdw", Of38, PF3, W0, 0x13, mr_to(Opd::Half), HalfMem, F, ANY, MZ, NB;
    VPMOVUSWB = "vpmovuswb", Of38, PF3, W0, 0x10, mr_to(Opd::Half), HalfMem, Bw, ANY, MZ, NB;

    // ---- float fused multiply-add: `213` multiplies the destination by
    // `vvvv` and adds `r/m`, `231` adds the product of `vvvv` and `r/m` to
    // the destination
    VFMADD213PS = "vfmadd213ps", Of38, P66, W0, 0xA8, RVM, Full, F, ANY, MZ, BC;
    VFMADD213PD = "vfmadd213pd", Of38, P66, W1, 0xA8, RVM, Full, F, ANY, MZ, BC;
    VDPBF16PS = "vdpbf16ps", Of38, PF3, W0, 0x52, RVM, Full, Bf16, ANY, MZ, BC;
    VFMADD231PS = "vfmadd231ps", Of38, P66, W0, 0xB8, RVM, Full, F, ANY, MZ, BC;
    VFMADD231PD = "vfmadd231pd", Of38, P66, W1, 0xB8, RVM, Full, F, ANY, MZ, BC;
    VFMSUB213PS = "vfmsub213ps", Of38, P66, W0, 0xAA, RVM, Full, F, ANY, MZ, BC;
    VFMSUB213PD = "vfmsub213pd", Of38, P66, W1, 0xAA, RVM, Full, F, ANY, MZ, BC;
    VFMSUB231PS = "vfmsub231ps", Of38, P66, W0, 0xBA, RVM, Full, F, ANY, MZ, BC;
    VFMSUB231PD = "vfmsub231pd", Of38, P66, W1, 0xBA, RVM, Full, F, ANY, MZ, BC;
    VFNMADD213PS = "vfnmadd213ps", Of38, P66, W0, 0xAC, RVM, Full, F, ANY, MZ, BC;
    VFNMADD213PD = "vfnmadd213pd", Of38, P66, W1, 0xAC, RVM, Full, F, ANY, MZ, BC;
    VFNMADD231PS = "vfnmadd231ps", Of38, P66, W0, 0xBC, RVM, Full, F, ANY, MZ, BC;
    VFNMADD231PD = "vfnmadd231pd", Of38, P66, W1, 0xBC, RVM, Full, F, ANY, MZ, BC;
    VFNMSUB213PS = "vfnmsub213ps", Of38, P66, W0, 0xAE, RVM, Full, F, ANY, MZ, BC;
    VFNMSUB213PD = "vfnmsub213pd", Of38, P66, W1, 0xAE, RVM, Full, F, ANY, MZ, BC;
    VFNMSUB231PS = "vfnmsub231ps", Of38, P66, W0, 0xBE, RVM, Full, F, ANY, MZ, BC;
    VFNMSUB231PD = "vfnmsub231pd", Of38, P66, W1, 0xBE, RVM, Full, F, ANY, MZ, BC;

    // ---- 52-bit integer fused multiply-add, wide carry-less multiply
    VPMADD52LUQ = "vpmadd52luq", Of38, P66, W1, 0xB4, RVM, Full, Ifma, ANY, MZ, BC;
    VPMADD52HUQ = "vpmadd52huq", Of38, P66, W1, 0xB5, RVM, Full, Ifma, ANY, MZ, BC;
    VPCLMULQDQ = "vpclmulqdq", Of3a, P66, W0, 0x44, RVMI, FullMem, Vpclmulqdq, ANY, M0, NB;

    // ---- unaligned byte select from each quadword
    VPMULTISHIFTQB = "vpmultishiftqb", Of38, P66, W1, 0x83, RVM, Full, Vbmi, ANY, MZ, BC;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rr(ll: VecLen, reg: u8, vvvv: u8, rm: u8) -> EvexArgs {
        EvexArgs { ll, reg, vvvv, rm: RegMem::Reg(rm), mask: Mask::NONE, bcst: false, imm: 0 }
    }

    fn enc_len(op: &EvexOp, ll: VecLen, bcst: bool, disp: i32) -> usize {
        let mut code = Vec::new();
        let vvvv = u8::from(op.form.vvvv.is_some());
        op.encode(&mut code, EvexArgs { rm: RegMem::Mem(Mem::base(0, disp)), bcst, ..rr(ll, 0, vvvv, 0) });
        code.len()
    }

    #[test]
    fn disp8_scale_and_validation() {
        for (ll, n) in [(VecLen::L128, 16), (VecLen::L256, 32), (VecLen::L512, 64)] {
            assert_eq!((VMOVDQU64.disp8_scale(ll, false), enc_len(&VMOVDQU64, ll, false, 0)), (n as u32, 6));
            for d in [n, -n, 127 * n, -128 * n] { assert_eq!(enc_len(&VMOVDQU64, ll, false, d), 7, "{ll:?} {d}"); }
            for d in [1, n - 1, n + 1, 128 * n, -129 * n, n / 2] { assert_eq!(enc_len(&VMOVDQU64, ll, false, d), 10, "{ll:?} {d}"); }
            assert_eq!((VPADDD.disp8_scale(ll, true), VPADDQ.disp8_scale(ll, true)), (4, 8));
            assert_eq!((enc_len(&VPADDD, ll, true, 4 * 127), enc_len(&VPADDD, ll, true, 4 * 128), enc_len(&VPADDD, ll, true, 6), enc_len(&VPADDQ, ll, true, 4)), (7, 10, 10, 10));
        }
        for (op, ll, want) in [(&VPSLLD, VecLen::L512, 16), (&VPBROADCASTB, VecLen::L512, 1), (&VPBROADCASTQ, VecLen::L128, 8),
            (&VBROADCASTI32X4, VecLen::L512, 16), (&VINSERTI32X4, VecLen::L256, 16), (&VEXTRACTI64X4, VecLen::L512, 32),
            (&VPMOVQB, VecLen::L512, 8), (&VPMOVDB, VecLen::L256, 8)] {
            assert_eq!(op.disp8_scale(ll, false), want, "{}", op.name);
        }
        let ok = rr(VecLen::L512, 31, 31, 31);
        let mem = EvexArgs { rm: RegMem::Mem(Mem::base(0, 0)), ..ok };
        let st = EvexArgs { vvvv: 0, ..mem };
        for (op, args, want) in [
            (&VPADDD, ok, true), (&VPADDD, EvexArgs { reg: 32, ..ok }, false), (&VPADDD, EvexArgs { vvvv: 32, ..ok }, false),
            (&VPADDD, EvexArgs { rm: RegMem::Reg(32), ..ok }, false), (&VPADDD, EvexArgs { bcst: true, ..ok }, false),
            (&VPADDD, EvexArgs { bcst: true, ..mem }, true), (&VPADDB, EvexArgs { bcst: true, ..mem }, false),
            (&VPADDD, EvexArgs { rm: RegMem::Mem(Mem { base: 0, index: 4, shift: 0, disp: 0 }), ..ok }, false),
            (&VPSADBW, EvexArgs { mask: Mask::merge(1), ..ok }, false), (&VPCLMULQDQ, EvexArgs { mask: Mask::merge(1), ..ok }, false),
            (&VPCMPD, EvexArgs { reg: 7, mask: Mask::merge(7), ..ok }, true), (&VPCMPD, EvexArgs { reg: 7, mask: Mask::zero(7), ..ok }, false),
            (&VPCMPD, EvexArgs { reg: 8, ..ok }, false), (&VMOVDQU64_ST, EvexArgs { mask: Mask::merge(1), ..st }, true),
            (&VMOVDQU64_ST, EvexArgs { mask: Mask::zero(1), ..st }, false), (&VPCOMPRESSD, EvexArgs { vvvv: 0, mask: Mask::zero(1), ..ok }, true),
            (&VPCOMPRESSD, EvexArgs { mask: Mask::zero(1), ..st }, false), (&VMOVDQU64_ST, EvexArgs { vvvv: 0, ..ok }, false),
            (&VPBROADCASTD_R, st, false), (&VPBROADCASTD_R, EvexArgs { vvvv: 0, rm: RegMem::Reg(16), ..ok }, false),
            (&VMOVDQU64, ok, false), (&VEXTRACTI64X4, EvexArgs { ll: VecLen::L256, ..st }, false), (&VPERMD, rr(VecLen::L128, 0, 1, 2), false),
        ] {
            assert_eq!(op.accepts(&args), want, "{}", op.name);
        }
        let panics = |want: &str, f: fn()| {
            let err = std::panic::catch_unwind(f).unwrap_err();
            let msg = err.downcast_ref::<String>().map(|s| s.as_str()).or_else(|| err.downcast_ref::<&str>().copied()).unwrap_or("");
            assert!(msg.contains(want), "expected `{want}`, got `{msg}`");
        };
        panics("invalid operands", || { VPADDD.encode(&mut Vec::new(), EvexArgs { mask: Mask { k: 0, zeroing: true }, ..rr(VecLen::L512, 0, 1, 2) }); });
        panics("invalid operands", || { VPADDD.encode(&mut Vec::new(), rr(VecLen::L512, 32, 1, 2)); });
        panics("invalid operands", || { VMOVDQU64.encode(&mut Vec::new(), EvexArgs { rm: RegMem::Mem(Mem::base(16, 0)), ..rr(VecLen::L512, 0, 0, 0) }); });
        panics("zeroing needs a write mask", || encode::evex_rr(&mut Vec::new(), VexMap::Of, VexPp::P66, false, VecLen::L512, 0xFE, 0, 1, 2, Mask { k: 0, zeroing: true }));
        panics("opmask operand out of range", || encode::kmov_kg(&mut Vec::new(), encode::KWidth::W, 8, 0));
    }

    #[test]
    fn features_and_table_consistency() {
        let f512 = X86Features::from_names(["avx512f"]);
        let vbmi = X86Features::from_names(["avx512vbmi"]);
        let pop = X86Features::from_names(["avx512vpopcntdq"]);
        let bf16 = X86Features::from_names(["avx512bf16"]);
        let cd = X86Features::from_names(["avx512cd"]);
        for (op, ll, f, want) in [
            (&VPADDD, VecLen::L512, &f512, true), (&VPADDD, VecLen::L256, &f512, false),
            (&VPADDB, VecLen::L512, &f512, false), (&VPMULLQ, VecLen::L512, &f512, false),
            (&VPMADD52LUQ, VecLen::L512, &f512, false), (&VPCLMULQDQ, VecLen::L512, &f512, false),
            (&VPERMB, VecLen::L512, &X86Features::from_names(["avx512bw"]), false), (&VPERMB, VecLen::L512, &vbmi, true),
            (&VPMULTISHIFTQB, VecLen::L128, &vbmi, false), (&VPOPCNTD, VecLen::L512, &f512, false),
            (&VPOPCNTQ, VecLen::L512, &pop, true), (&VPOPCNTQ, VecLen::L256, &pop, false),
            (&VDPBF16PS, VecLen::L512, &f512, false), (&VDPBF16PS, VecLen::L512, &bf16, true), (&VDPBF16PS, VecLen::L256, &bf16, false),
            (&VPLZCNTD, VecLen::L512, &f512, false), (&VPLZCNTD, VecLen::L512, &cd, true), (&VPLZCNTD, VecLen::L256, &cd, false),
            (&VPCLMULQDQ, VecLen::L256, &X86Features::from_names(["vpclmulqdq", "avx2"]), false),
        ] {
            assert_eq!(op.enabled(ll, f), want, "{} {ll:?}", op.name);
        }
        let all = X86Features::from_names(["avx512vl", "avx512bw", "avx512dq", "avx512ifma", "vpclmulqdq", "avx512vbmi", "avx512vpopcntdq", "avx512bf16", "avx512cd"]);
        for (i, op) in ALL.iter().enumerate() {
            for ll in VecLen::ALL {
                assert_eq!(op.enabled(ll, &all), op.has_len(ll), "{} {ll:?}", op.name);
                assert!(!op.enabled(ll, &X86Features::default()), "{}", op.name);
            }
            assert!(op.lens != 0 && op.lens & !ANY == 0 && op.bcst == matches!(op.tuple, Tuple::Full | Tuple::Half), "{}", op.name);
            match op.form.dst {
                Dst::Reg => assert!(matches!(op.form.reg, RegSlot::Opd(_)), "{}", op.name),
                Dst::Rm => assert!(matches!(op.form.reg, RegSlot::Opd(_)) && op.form.vvvv.is_none(), "{}", op.name),
                Dst::Vvvv => assert!(matches!(op.form.reg, RegSlot::Digit(0..=7)) && op.form.vvvv.is_some(), "{}", op.name),
            }
            for b in &ALL[i + 1..] {
                let same = (op.map, op.pp, op.w, op.opcode) == (b.map, b.pp, b.w, b.opcode);
                let digits = matches!((op.form.reg, b.form.reg), (RegSlot::Digit(x), RegSlot::Digit(y)) if x != y);
                assert!(!same || digits, "{} and {} share an encoding", op.name, b.name);
            }
        }
    }
}
