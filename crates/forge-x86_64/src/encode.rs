//! x86-64 instruction encoding primitives: legacy prefix, REX, opcode,
//! ModRM, SIB, displacement, immediate.
//!
//! Registers are hardware numbers (0-15). An opcode is a `u32` holding its
//! bytes big-endian with the escapes included: `0x89`, `0x0FAF`, `0x0F3840`.

/// "No register" marker for [`Mem::base`] (RIP-relative) and [`Mem::index`].
pub const NONE: u8 = 0xff;

/// A memory operand `[base + index << shift + disp]`; `base == NONE` is
/// `[rip + disp32]`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Mem {
    pub base: u8,
    pub index: u8,
    pub shift: u8,
    pub disp: i32,
}

impl Mem {
    #[inline]
    pub fn base(base: u8, disp: i32) -> Mem {
        Mem { base, index: NONE, shift: 0, disp }
    }
    #[inline]
    pub fn rip() -> Mem {
        Mem { base: NONE, index: NONE, shift: 0, disp: 0 }
    }
    pub fn uses(&self, r: u8) -> bool {
        self.base == r || self.index == r
    }
}

#[inline]
fn put_opc(code: &mut Vec<u8>, opc: u32) {
    if opc > 0xffff {
        code.push((opc >> 16) as u8);
    }
    if opc > 0xff {
        code.push((opc >> 8) as u8);
    }
    code.push(opc as u8);
}

/// Register-register form: ModRM.reg = `reg`, ModRM.rm = `rm`. `pfx` is a
/// mandatory/operand-size prefix (0 for none), `w` is REX.W. `byte` forces
/// a REX prefix when an operand is one of spl/bpl/sil/dil: bit 0 says
/// `reg` is a byte register, bit 1 says `rm` is.
pub fn rr(code: &mut Vec<u8>, pfx: u8, w: bool, opc: u32, reg: u8, rm: u8, byte: u8) {
    if pfx != 0 {
        code.push(pfx);
    }
    let rex = 0x40 | (w as u8) << 3 | (reg >> 3) << 2 | (rm >> 3);
    let force = (byte & 1 != 0 && (4..8).contains(&reg)) || (byte & 2 != 0 && (4..8).contains(&rm));
    if rex != 0x40 || force {
        code.push(rex);
    }
    put_opc(code, opc);
    code.push(0xC0 | (reg & 7) << 3 | (rm & 7));
}

/// Register-memory form: ModRM.reg = `reg`, r/m = `m`. Returns the offset
/// of the 32-bit displacement for RIP-relative operands (to be patched or
/// relocated), 0 otherwise. `byte`: `reg` is a byte register.
pub fn rm(code: &mut Vec<u8>, pfx: u8, w: bool, opc: u32, reg: u8, m: Mem, byte: bool) -> usize {
    if pfx != 0 {
        code.push(pfx);
    }
    let (b, x) = (if m.base == NONE { 0 } else { m.base >> 3 }, if m.index == NONE { 0 } else { m.index >> 3 });
    let rex = 0x40 | (w as u8) << 3 | (reg >> 3) << 2 | x << 1 | b;
    if rex != 0x40 || (byte && (4..8).contains(&reg)) {
        code.push(rex);
    }
    put_opc(code, opc);
    modrm_mem(code, reg, m)
}

fn modrm_mem(code: &mut Vec<u8>, reg: u8, m: Mem) -> usize {
    let r = (reg & 7) << 3;
    if m.base == NONE {
        code.push(r | 5);
        let at = code.len();
        code.extend_from_slice(&m.disp.to_le_bytes());
        return at;
    }
    let base = m.base & 7;
    let md = if m.disp == 0 && base != 5 {
        0
    } else if (-128..=127).contains(&m.disp) {
        1
    } else {
        2
    };
    if m.index != NONE || base == 4 {
        debug_assert!(m.index != 4, "rsp cannot be an index register");
        code.push(md << 6 | r | 4);
        let idx = if m.index == NONE { 4 } else { m.index & 7 };
        code.push(m.shift << 6 | idx << 3 | base);
    } else {
        code.push(md << 6 | r | base);
    }
    match md {
        1 => code.push(m.disp as u8),
        2 => code.extend_from_slice(&m.disp.to_le_bytes()),
        _ => {}
    }
    0
}

/// VEX opcode map (`mmmmm` field of 3-byte VEX).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum VexMap {
    /// `0F`
    Of = 1,
    /// `0F 38`
    Of38 = 2,
    /// `0F 3A`
    Of3a = 3,
}

impl VexMap {
    #[inline]
    pub const fn from_u8(m: u8) -> Self {
        match m {
            1 => VexMap::Of,
            2 => VexMap::Of38,
            3 => VexMap::Of3a,
            _ => panic!("invalid VEX map"),
        }
    }
}

/// VEX implied mandatory SIMD prefix (`pp` field).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum VexPp {
    None = 0,
    P66 = 1,
    PF3 = 2,
    PF2 = 3,
}

impl VexPp {
    #[inline]
    pub const fn from_pfx(pfx: u8) -> Self {
        match pfx {
            0x66 => VexPp::P66,
            0xF3 => VexPp::PF3,
            0xF2 => VexPp::PF2,
            _ => VexPp::None,
        }
    }

    #[inline]
    pub const fn from_u8(pp: u8) -> Self {
        match pp {
            0 => VexPp::None,
            1 => VexPp::P66,
            2 => VexPp::PF3,
            3 => VexPp::PF2,
            _ => panic!("invalid VEX pp"),
        }
    }
}

/// Emits a 2-byte (`0xC5`) or 3-byte (`0xC4`) VEX prefix followed by the
/// 1-byte opcode `op`.
///
/// Chooses the 2-byte form whenever `map == 0F`, `w == false`, and neither
/// `rm` nor `index` requires bit 3 (`< 8`). Pass `vvvv = 0` when `VEX.vvvv`
/// is unused (encodes as `1111b`). For RIP-relative operands (`Mem::base ==
/// NONE`), pass `rm = 0` and `index = 0`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn vex_prefix(
    code: &mut Vec<u8>,
    map: VexMap,
    pp: VexPp,
    w: bool,
    l: bool,
    reg: u8,
    vvvv: u8,
    rm: u8,
    index: u8,
    op: u8,
) {
    debug_assert!(reg < 16 && vvvv < 16 && rm < 16 && index < 16);
    let r = (!reg & 8) << 4;
    let b2 = ((w as u8) << 7) | ((!vvvv & 15) << 3) | ((l as u8) << 2) | (pp as u8);
    if map == VexMap::Of && !w && rm < 8 && index < 8 {
        code.extend_from_slice(&[0xC5, r | b2, op]);
    } else {
        let b1 = r | ((!index & 8) << 3) | ((!rm & 8) << 2) | (map as u8);
        code.extend_from_slice(&[0xC4, b1, b2, op]);
    }
}

/// Unified VEX register-register form: `ModRM.reg = reg`, `VEX.vvvv = vvvv`, `ModRM.rm = rm`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn vex_rr(code: &mut Vec<u8>, map: VexMap, pp: VexPp, w: bool, l: bool, op: u8, reg: u8, vvvv: u8, rm: u8) {
    vex_prefix(code, map, pp, w, l, reg, vvvv, rm, 0, op);
    code.push(0xC0 | ((reg & 7) << 3) | (rm & 7));
}

/// Unified VEX register-memory form: `ModRM.reg = reg`, `VEX.vvvv = vvvv`, `ModRM.rm = mem`.
/// Returns the byte offset of the 32-bit displacement for RIP-relative operands
/// (`mem.base == NONE`), or `0` otherwise.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn vex_rm(code: &mut Vec<u8>, map: VexMap, pp: VexPp, w: bool, l: bool, op: u8, reg: u8, vvvv: u8, mem: Mem) -> usize {
    let base = if mem.base == NONE { 0 } else { mem.base };
    let index = if mem.index == NONE { 0 } else { mem.index };
    vex_prefix(code, map, pp, w, l, reg, vvvv, base, index, op);
    modrm_mem(code, reg, mem)
}

/// VEX register-register form with an `is4` 4th register operand in bits `[7:4]`
/// of the trailing immediate byte (e.g. `vblendvps`/`vblendvpd`/`vpblendvb`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn vex_rr_is4(code: &mut Vec<u8>, map: VexMap, pp: VexPp, w: bool, l: bool, op: u8, reg: u8, vvvv: u8, rm: u8, is4: u8) {
    debug_assert!(is4 < 16);
    vex_rr(code, map, pp, w, l, op, reg, vvvv, rm);
    code.push(is4 << 4);
}

/// VEX register-memory form with an `is4` 4th register operand in bits `[7:4]`
/// of the trailing immediate byte.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn vex_rm_is4(code: &mut Vec<u8>, map: VexMap, pp: VexPp, w: bool, l: bool, op: u8, reg: u8, vvvv: u8, mem: Mem, is4: u8) -> usize {
    debug_assert!(is4 < 16);
    let at = vex_rm(code, map, pp, w, l, op, reg, vvvv, mem);
    code.push(is4 << 4);
    at
}

/// Emits `vzeroupper` (`C5 F8 77`).
#[inline]
pub fn vzeroupper(code: &mut Vec<u8>) {
    code.extend_from_slice(&[0xC5, 0xF8, 0x77]);
}

/// Packed 256-bit VEX register form. The high byte of `op` selects
/// the opcode map. A reserved vvvv field is encoded by passing zero.
pub fn vex256_rr(code: &mut Vec<u8>, op: u16, prefix: u8, reg: u8, first: u8, rm: u8) {
    vex_rr(code, VexMap::from_u8((op >> 8) as u8), VexPp::from_u8(prefix), false, true, op as u8, reg, first, rm);
}

/// Packed 256-bit VEX memory form with `pp = 66` (`0x66`). Returns the
/// displacement offset for RIP-relative operands, or `0` otherwise.
pub fn vex256_rm(code: &mut Vec<u8>, op: u16, reg: u8, first: u8, mem: Mem) -> usize {
    vex_rm(code, VexMap::from_u8((op >> 8) as u8), VexPp::P66, false, true, op as u8, reg, first, mem)
}

/// 3-byte VEX (L=0) register-register form for GPR instructions (BMI1/BMI2).
/// The high byte of `op` selects the map (`1` = 0F, `2` = 0F38, `3` = 0F3A)
/// and the low byte is the opcode; `pp` is `0` = none, `1` = 66, `2` = F3,
/// `3` = F2; `w` is VEX.W (`false` = 32-bit, `true` = 64-bit).
pub fn vex_gpr_rr(code: &mut Vec<u8>, op: u16, pp: u8, w: bool, reg: u8, vvvv: u8, rm: u8) {
    vex_rr(code, VexMap::from_u8((op >> 8) as u8), VexPp::from_u8(pp), w, false, op as u8, reg, vvvv, rm);
}

/// `[index << shift + disp32]` without a base register (for `lea`).
pub fn rm_index_only(code: &mut Vec<u8>, w: bool, opc: u32, reg: u8, index: u8, shift: u8, disp: i32) {
    let rex = 0x40 | (w as u8) << 3 | (reg >> 3) << 2 | (index >> 3) << 1;
    if rex != 0x40 {
        code.push(rex);
    }
    put_opc(code, opc);
    code.push((reg & 7) << 3 | 4);
    code.push(shift << 6 | (index & 7) << 3 | 5);
    code.extend_from_slice(&disp.to_le_bytes());
}

#[inline]
pub fn imm8(code: &mut Vec<u8>, v: i32) {
    code.push(v as u8);
}
#[inline]
pub fn imm16(code: &mut Vec<u8>, v: i32) {
    code.extend_from_slice(&(v as u16).to_le_bytes());
}
#[inline]
pub fn imm32(code: &mut Vec<u8>, v: i32) {
    code.extend_from_slice(&v.to_le_bytes());
}
#[inline]
pub fn imm64(code: &mut Vec<u8>, v: u64) {
    code.extend_from_slice(&v.to_le_bytes());
}

/// Opcode with the register in its low 3 bits (`push`, `pop`, `mov r, imm`,
/// `bswap`).
pub fn op_plus_reg(code: &mut Vec<u8>, w: bool, opc: u32, reg: u8) {
    let rex = 0x40 | (w as u8) << 3 | (reg >> 3);
    if rex != 0x40 {
        code.push(rex);
    }
    put_opc(code, opc + (reg & 7) as u32);
}
