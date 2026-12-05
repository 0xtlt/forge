//! Low-level WebAssembly binary encoding helpers (LEB128, opcodes, sections).

/// WebAssembly value types.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum ValType {
    I32 = 0x7F,
    I64 = 0x7E,
    F32 = 0x7D,
    F64 = 0x7C,
    V128 = 0x7B,
}

/// WebAssembly section IDs (standard binary format).
pub mod sec {
    pub const CUSTOM: u8 = 0;
    pub const TYPE: u8 = 1;
    pub const IMPORT: u8 = 2;
    pub const FUNCTION: u8 = 3;
    pub const ELEMENT: u8 = 9;
    pub const CODE: u8 = 10;
    pub const DATA: u8 = 11;
    pub const DATA_COUNT: u8 = 12;
}

/// WebAssembly instruction opcodes.
#[allow(dead_code)]
pub mod op {
    // Control
    pub const UNREACHABLE: u8 = 0x00;
    pub const NOP: u8 = 0x01;
    pub const BLOCK: u8 = 0x02;
    pub const LOOP: u8 = 0x03;
    pub const IF: u8 = 0x04;
    pub const ELSE: u8 = 0x05;
    pub const END: u8 = 0x0B;
    pub const BR: u8 = 0x0C;
    pub const BR_IF: u8 = 0x0D;
    pub const BR_TABLE: u8 = 0x0E;
    pub const RETURN: u8 = 0x0F;
    pub const CALL: u8 = 0x10;
    pub const CALL_INDIRECT: u8 = 0x11;

    // Parametric
    pub const DROP: u8 = 0x1A;
    pub const SELECT: u8 = 0x1B;

    // Variable
    pub const LOCAL_GET: u8 = 0x20;
    pub const LOCAL_SET: u8 = 0x21;
    pub const LOCAL_TEE: u8 = 0x22;
    pub const GLOBAL_GET: u8 = 0x23;
    pub const GLOBAL_SET: u8 = 0x24;

    // Memory
    pub const I32_LOAD: u8 = 0x28;
    pub const I64_LOAD: u8 = 0x29;
    pub const F32_LOAD: u8 = 0x2A;
    pub const F64_LOAD: u8 = 0x2B;
    pub const I32_LOAD8_S: u8 = 0x2C;
    pub const I32_LOAD8_U: u8 = 0x2D;
    pub const I32_LOAD16_S: u8 = 0x2E;
    pub const I32_LOAD16_U: u8 = 0x2F;
    pub const I64_LOAD8_S: u8 = 0x30;
    pub const I64_LOAD8_U: u8 = 0x31;
    pub const I64_LOAD16_S: u8 = 0x32;
    pub const I64_LOAD16_U: u8 = 0x33;
    pub const I64_LOAD32_S: u8 = 0x34;
    pub const I64_LOAD32_U: u8 = 0x35;
    pub const I32_STORE: u8 = 0x36;
    pub const I64_STORE: u8 = 0x37;
    pub const F32_STORE: u8 = 0x38;
    pub const F64_STORE: u8 = 0x39;
    pub const I32_STORE8: u8 = 0x3A;
    pub const I32_STORE16: u8 = 0x3B;
    pub const I64_STORE8: u8 = 0x3C;
    pub const I64_STORE16: u8 = 0x3D;
    pub const I64_STORE32: u8 = 0x3E;

    // Constants
    pub const MEMORY_SIZE: u8 = 0x3F;
    pub const MEMORY_GROW: u8 = 0x40;
    pub const I32_CONST: u8 = 0x41;
    pub const I64_CONST: u8 = 0x42;
    pub const F32_CONST: u8 = 0x43;
    pub const F64_CONST: u8 = 0x44;

    // i32 comparisons
    pub const I32_EQZ: u8 = 0x45;
    pub const I32_EQ: u8 = 0x46;
    pub const I32_NE: u8 = 0x47;
    pub const I32_LT_S: u8 = 0x48;
    pub const I32_LT_U: u8 = 0x49;
    pub const I32_GT_S: u8 = 0x4A;
    pub const I32_GT_U: u8 = 0x4B;
    pub const I32_LE_S: u8 = 0x4C;
    pub const I32_LE_U: u8 = 0x4D;
    pub const I32_GE_S: u8 = 0x4E;
    pub const I32_GE_U: u8 = 0x4F;

    // i64 comparisons
    pub const I64_EQZ: u8 = 0x50;
    pub const I64_EQ: u8 = 0x51;
    pub const I64_NE: u8 = 0x52;
    pub const I64_LT_S: u8 = 0x53;
    pub const I64_LT_U: u8 = 0x54;
    pub const I64_GT_S: u8 = 0x55;
    pub const I64_GT_U: u8 = 0x56;
    pub const I64_LE_S: u8 = 0x57;
    pub const I64_LE_U: u8 = 0x58;
    pub const I64_GE_S: u8 = 0x59;
    pub const I64_GE_U: u8 = 0x5A;

    // f32 comparisons
    pub const F32_EQ: u8 = 0x5B;
    pub const F32_NE: u8 = 0x5C;
    pub const F32_LT: u8 = 0x5D;
    pub const F32_GT: u8 = 0x5E;
    pub const F32_LE: u8 = 0x5F;
    pub const F32_GE: u8 = 0x60;

    // f64 comparisons
    pub const F64_EQ: u8 = 0x61;
    pub const F64_NE: u8 = 0x62;
    pub const F64_LT: u8 = 0x63;
    pub const F64_GT: u8 = 0x64;
    pub const F64_LE: u8 = 0x65;
    pub const F64_GE: u8 = 0x66;

    // i32 numeric
    pub const I32_CLZ: u8 = 0x67;
    pub const I32_CTZ: u8 = 0x68;
    pub const I32_POPCNT: u8 = 0x69;
    pub const I32_ADD: u8 = 0x6A;
    pub const I32_SUB: u8 = 0x6B;
    pub const I32_MUL: u8 = 0x6C;
    pub const I32_DIV_S: u8 = 0x6D;
    pub const I32_DIV_U: u8 = 0x6E;
    pub const I32_REM_S: u8 = 0x6F;
    pub const I32_REM_U: u8 = 0x70;
    pub const I32_AND: u8 = 0x71;
    pub const I32_OR: u8 = 0x72;
    pub const I32_XOR: u8 = 0x73;
    pub const I32_SHL: u8 = 0x74;
    pub const I32_SHR_S: u8 = 0x75;
    pub const I32_SHR_U: u8 = 0x76;
    pub const I32_ROTL: u8 = 0x77;
    pub const I32_ROTR: u8 = 0x78;

    // i64 numeric
    pub const I64_CLZ: u8 = 0x79;
    pub const I64_CTZ: u8 = 0x7A;
    pub const I64_POPCNT: u8 = 0x7B;
    pub const I64_ADD: u8 = 0x7C;
    pub const I64_SUB: u8 = 0x7D;
    pub const I64_MUL: u8 = 0x7E;
    pub const I64_DIV_S: u8 = 0x7F;
    pub const I64_DIV_U: u8 = 0x80;
    pub const I64_REM_S: u8 = 0x81;
    pub const I64_REM_U: u8 = 0x82;
    pub const I64_AND: u8 = 0x83;
    pub const I64_OR: u8 = 0x84;
    pub const I64_XOR: u8 = 0x85;
    pub const I64_SHL: u8 = 0x86;
    pub const I64_SHR_S: u8 = 0x87;
    pub const I64_SHR_U: u8 = 0x88;
    pub const I64_ROTL: u8 = 0x89;
    pub const I64_ROTR: u8 = 0x8A;

    // f32 numeric
    pub const F32_ABS: u8 = 0x8B;
    pub const F32_NEG: u8 = 0x8C;
    pub const F32_CEIL: u8 = 0x8D;
    pub const F32_FLOOR: u8 = 0x8E;
    pub const F32_TRUNC: u8 = 0x8F;
    pub const F32_NEAREST: u8 = 0x90;
    pub const F32_SQRT: u8 = 0x91;
    pub const F32_ADD: u8 = 0x92;
    pub const F32_SUB: u8 = 0x93;
    pub const F32_MUL: u8 = 0x94;
    pub const F32_DIV: u8 = 0x95;
    pub const F32_MIN: u8 = 0x96;
    pub const F32_MAX: u8 = 0x97;
    pub const F32_COPYSIGN: u8 = 0x98;

    // f64 numeric
    pub const F64_ABS: u8 = 0x99;
    pub const F64_NEG: u8 = 0x9A;
    pub const F64_CEIL: u8 = 0x9B;
    pub const F64_FLOOR: u8 = 0x9C;
    pub const F64_TRUNC: u8 = 0x9D;
    pub const F64_NEAREST: u8 = 0x9E;
    pub const F64_SQRT: u8 = 0x9F;
    pub const F64_ADD: u8 = 0xA0;
    pub const F64_SUB: u8 = 0xA1;
    pub const F64_MUL: u8 = 0xA2;
    pub const F64_DIV: u8 = 0xA3;
    pub const F64_MIN: u8 = 0xA4;
    pub const F64_MAX: u8 = 0xA5;
    pub const F64_COPYSIGN: u8 = 0xA6;

    // Conversions
    pub const I32_WRAP_I64: u8 = 0xA7;
    pub const I64_EXTEND_I32_S: u8 = 0xAC;
    pub const I64_EXTEND_I32_U: u8 = 0xAD;
    pub const F32_CONVERT_I32_S: u8 = 0xB2;
    pub const F32_CONVERT_I32_U: u8 = 0xB3;
    pub const F32_CONVERT_I64_S: u8 = 0xB4;
    pub const F32_CONVERT_I64_U: u8 = 0xB5;
    pub const F32_DEMOTE_F64: u8 = 0xB6;
    pub const F64_CONVERT_I32_S: u8 = 0xB7;
    pub const F64_CONVERT_I32_U: u8 = 0xB8;
    pub const F64_CONVERT_I64_S: u8 = 0xB9;
    pub const F64_CONVERT_I64_U: u8 = 0xBA;
    pub const F64_PROMOTE_F32: u8 = 0xBB;
    pub const I32_REINTERPRET_F32: u8 = 0xBC;
    pub const I64_REINTERPRET_F64: u8 = 0xBD;
    pub const F32_REINTERPRET_I32: u8 = 0xBE;
    pub const F64_REINTERPRET_I64: u8 = 0xBF;

    // Sign-extension ops (+sign-ext)
    pub const I32_EXTEND8_S: u8 = 0xC0;
    pub const I32_EXTEND16_S: u8 = 0xC1;
    pub const I64_EXTEND8_S: u8 = 0xC2;
    pub const I64_EXTEND16_S: u8 = 0xC3;
    pub const I64_EXTEND32_S: u8 = 0xC4;

    // 0xFC prefix: saturating float-to-int & bulk-memory
    pub const PREFIX_FC: u8 = 0xFC;
    pub const FC_I32_TRUNC_SAT_F32_S: u32 = 0;
    pub const FC_I32_TRUNC_SAT_F32_U: u32 = 1;
    pub const FC_I32_TRUNC_SAT_F64_S: u32 = 2;
    pub const FC_I32_TRUNC_SAT_F64_U: u32 = 3;
    pub const FC_I64_TRUNC_SAT_F32_S: u32 = 4;
    pub const FC_I64_TRUNC_SAT_F32_U: u32 = 5;
    pub const FC_I64_TRUNC_SAT_F64_S: u32 = 6;
    pub const FC_I64_TRUNC_SAT_F64_U: u32 = 7;
    pub const FC_MEMORY_COPY: u32 = 10;
    pub const FC_MEMORY_FILL: u32 = 11;

    // 0xFD prefix: SIMD128
    pub const PREFIX_FD: u8 = 0xFD;
    pub const FD_V128_LOAD: u32 = 0;
    pub const FD_V128_LOAD64_SPLAT: u32 = 10;
    pub const FD_V128_STORE: u32 = 11;
    pub const FD_V128_CONST: u32 = 12;
    pub const FD_I8X16_SHUFFLE: u32 = 13;
    pub const FD_I8X16_SWIZZLE: u32 = 14;
    pub const FD_I8X16_SPLAT: u32 = 15;
    pub const FD_I16X8_SPLAT: u32 = 16;
    pub const FD_I32X4_SPLAT: u32 = 17;
    pub const FD_I64X2_SPLAT: u32 = 18;
    pub const FD_F32X4_SPLAT: u32 = 19;
    pub const FD_F64X2_SPLAT: u32 = 20;
    pub const FD_I8X16_EXTRACT_LANE_U: u32 = 22;
    pub const FD_I8X16_REPLACE_LANE: u32 = 23;
    pub const FD_I16X8_EXTRACT_LANE_U: u32 = 25;
    pub const FD_I16X8_REPLACE_LANE: u32 = 26;
    pub const FD_I32X4_EXTRACT_LANE: u32 = 27;
    pub const FD_I32X4_REPLACE_LANE: u32 = 28;
    pub const FD_I64X2_EXTRACT_LANE: u32 = 29;
    pub const FD_I64X2_REPLACE_LANE: u32 = 30;
    pub const FD_F32X4_EXTRACT_LANE: u32 = 31;
    pub const FD_F32X4_REPLACE_LANE: u32 = 32;
    pub const FD_F64X2_EXTRACT_LANE: u32 = 33;
    pub const FD_F64X2_REPLACE_LANE: u32 = 34;
    pub const FD_V128_NOT: u32 = 77;
    pub const FD_V128_AND: u32 = 78;
    pub const FD_V128_OR: u32 = 80;
    pub const FD_V128_XOR: u32 = 81;
    pub const FD_V128_BITSELECT: u32 = 82;
    pub const FD_I64X2_EXTEND_LOW_I32X4_U: u32 = 201;
    pub const FD_I64X2_EXTEND_HIGH_I32X4_U: u32 = 202;
    pub const FD_I64X2_EXTMUL_LOW_I32X4_U: u32 = 222;
    pub const FD_I64X2_EXTMUL_HIGH_I32X4_U: u32 = 223;

    /// Empty block type (`[] -> []`).
    pub const BLOCK_VOID: u8 = 0x40;
}

/// Write an unsigned LEB128 integer.
#[inline]
pub fn uleb32(out: &mut Vec<u8>, mut v: u32) {
    loop {
        let byte = (v & 0x7F) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

/// Write a signed LEB128 32-bit integer.
#[inline]
pub fn sleb32(out: &mut Vec<u8>, mut v: i32) {
    loop {
        let byte = (v & 0x7F) as u8;
        v >>= 7;
        let done = (v == 0 && (byte & 0x40) == 0) || (v == -1 && (byte & 0x40) != 0);
        if done {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

/// Write a signed LEB128 64-bit integer.
#[inline]
pub fn sleb64(out: &mut Vec<u8>, mut v: i64) {
    loop {
        let byte = (v & 0x7F) as u8;
        v >>= 7;
        let done = (v == 0 && (byte & 0x40) == 0) || (v == -1 && (byte & 0x40) != 0);
        if done {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

/// Write a fixed 5-byte padded unsigned LEB128 (for relocatable immediates).
#[inline]
pub fn uleb32_padded5(out: &mut Vec<u8>, v: u32) {
    out.push(((v & 0x7F) as u8) | 0x80);
    out.push((((v >> 7) & 0x7F) as u8) | 0x80);
    out.push((((v >> 14) & 0x7F) as u8) | 0x80);
    out.push((((v >> 21) & 0x7F) as u8) | 0x80);
    out.push(((v >> 28) & 0x0F) as u8);
}

/// Patch a 5-byte padded unsigned LEB128 in place.
#[inline]
pub fn patch_uleb32_padded5(buf: &mut [u8], offset: usize, v: u32) {
    buf[offset] = ((v & 0x7F) as u8) | 0x80;
    buf[offset + 1] = (((v >> 7) & 0x7F) as u8) | 0x80;
    buf[offset + 2] = (((v >> 14) & 0x7F) as u8) | 0x80;
    buf[offset + 3] = (((v >> 21) & 0x7F) as u8) | 0x80;
    buf[offset + 4] = ((v >> 28) & 0x0F) as u8;
}

/// Write a fixed 5-byte padded signed LEB128 (for relocatable `i32.const`).
#[inline]
pub fn sleb32_padded5(out: &mut Vec<u8>, v: i32) {
    let u = v as u32;
    let sign = if v < 0 { 0x70 } else { 0x00 };
    out.push(((u & 0x7F) as u8) | 0x80);
    out.push((((u >> 7) & 0x7F) as u8) | 0x80);
    out.push((((u >> 14) & 0x7F) as u8) | 0x80);
    out.push((((u >> 21) & 0x7F) as u8) | 0x80);
    out.push((((u >> 28) & 0x0F) as u8) | sign);
}

/// Patch a 5-byte padded signed LEB128 in place.
#[inline]
pub fn patch_sleb32_padded5(buf: &mut [u8], offset: usize, v: i32) {
    let u = v as u32;
    let sign = if v < 0 { 0x70 } else { 0x00 };
    buf[offset] = ((u & 0x7F) as u8) | 0x80;
    buf[offset + 1] = (((u >> 7) & 0x7F) as u8) | 0x80;
    buf[offset + 2] = (((u >> 14) & 0x7F) as u8) | 0x80;
    buf[offset + 3] = (((u >> 21) & 0x7F) as u8) | 0x80;
    buf[offset + 4] = (((u >> 28) & 0x0F) as u8) | sign;
}

/// Write a length-prefixed UTF-8 string.
#[inline]
pub fn write_str(out: &mut Vec<u8>, s: &str) {
    uleb32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

/// Write a standard or custom section header + payload.
pub fn write_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    uleb32(out, payload.len() as u32);
    out.extend_from_slice(payload);
}

/// Write a custom section (`id = 0`) with its name prefix.
pub fn write_custom_section(out: &mut Vec<u8>, name: &str, body: &[u8]) {
    let mut name_buf = Vec::with_capacity(name.len() + 5);
    write_str(&mut name_buf, name);
    out.push(sec::CUSTOM);
    uleb32(out, (name_buf.len() + body.len()) as u32);
    out.extend_from_slice(&name_buf);
    out.extend_from_slice(body);
}
