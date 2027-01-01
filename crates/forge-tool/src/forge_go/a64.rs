//! The check of the AArch64 code Forge compiles for a Go function, before
//! any of it reaches Go's assembler.
//!
//! The code runs inside a Go function, between Go's prologue and Go's
//! epilogue, on the goroutine's stack, without Go's metadata knowing it is
//! there. So it may only compute: read memory, write the registers Go
//! treats as scratch, and branch within itself. Each instruction must belong
//! to an explicit list of ALU, load, Advanced SIMD and branch encodings; any
//! other word is refused, and so is code that:
//!
//! * calls, branches outside itself or returns other than through `x30`,
//! * writes memory, unless the function it is for does (then with plain
//!   `str` and `stp` only), or reads it relative to the PC (literal pools) or
//!   `sp`,
//! * reads or writes the stack other than at a constant distance from `sp`
//!   inside the frame Go makes for the code of a whole function (a kernel has
//!   none): never through a copy of `sp`,
//! * writes `sp` or a register Go reserves: `x18` (platform), `x26`
//!   (closure context), `x27` (assembler temporary), `x28` (`g`), `x29`
//!   (frame pointer) or `x30` (link register).
//!
//! What passes becomes [`Item`]s: instruction words, which Go emits as they
//! are, and branches and returns, which Go emits as its own instructions so
//! that its assembler resolves their targets and its epilogue runs.

use super::codegen::{Link, Outside, Rules};
use super::flow::{Effect, Made, Place, Step};

/// One instruction of a checked fast path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Item {
    /// Emitted as is.
    Word(u32),
    /// A load or a store of `size` bytes of register `reg` at `offset` in the
    /// frame. Go's assembler adds where the frame is.
    Frame { load: bool, float: bool, size: u8, reg: u8, offset: u32 },
    /// `ret`: Go's return, with its epilogue.
    Ret,
    /// `b.cond` (`cond` 0 to 13) or `b` (14) to the item `target`.
    B { cond: u8, target: usize },
    /// `cbz`/`cbnz` of `reg` (64 bits when `wide`).
    Cbz { nonzero: bool, wide: bool, reg: u8, target: usize },
    /// `tbz`/`tbnz` of bit `bit` of `reg`.
    Tbz { nonzero: bool, bit: u8, reg: u8, target: usize },
    /// A call, by the number of the function the code imports for it.
    Call(usize),
    /// The address of what Go's value `value` names, to `reg`.
    Symbol { reg: u8, value: u32 },
    /// A load or a store of `reg` from or to pointer slot `slot`.
    Slot { load: bool, reg: u8, slot: u8 },
}

/// Whether `items` have an Advanced SIMD or floating-point instruction
/// (data processing, or a load of a vector register): Forge vectorized the
/// code.
pub(crate) fn has_vectors(items: &[Item]) -> bool {
    items.iter().any(|item| match *item {
        Item::Word(w) => w >> 25 & 0b0111 == 0b0111 || (w >> 25 & 0b0101 == 0b0100 && w >> 26 & 1 == 1),
        _ => false,
    })
}

/// How many fused multiplications the code has: FMLA and FMLS, of vectors
/// or by element, and FMADD, FMSUB, FNMADD and FNMSUB.
pub(crate) fn fused(items: &[Item]) -> usize {
    let is = |w: u32| w & 0xbf20_fc00 == 0x0e20_cc00 || w & 0xaf80_b400 == 0x0f80_1000 || w >> 24 == 0x1f;
    items.iter().filter(|item| matches!(**item, Item::Word(w) if is(w))).count()
}

/// The registers Go reserves: platform, closure context, assembler
/// temporary, `g`, frame pointer and link register.
const RESERVED: [u8; 6] = [18, 26, 27, 28, 29, 30];
/// The most instructions of a fast path.
pub(crate) const MAX_INSTRUCTIONS: usize = 1024;
/// The most instructions of a whole function.
pub(crate) const MAX_WHOLE: usize = 4096;
/// The largest frame of a whole function, in bytes.
pub(crate) const MAX_FRAME: u32 = 1024;

const NOP: u32 = 0xd503_201f;
const RET: u32 = 0xd65f_03c0;

/// What one instruction is, for the checks that follow decoding.
enum Kind {
    Plain,
    /// One access to the frame, or two.
    Frame(Item, Option<Item>),
    Ret,
    /// Offsets are in bytes from the instruction.
    B { cond: u8, offset: i64 },
    Cbz { nonzero: bool, wide: bool, reg: u8, offset: i64 },
    Tbz { nonzero: bool, bit: u8, reg: u8, offset: i64 },
}

/// Checks `code` and turns it into items, with the bytes of frame they use, or
/// says why it cannot run in a Go function. `outside` has the instructions that
/// name something outside the code.
pub(crate) fn check(code: &[u8], rules: Rules, outside: &Outside) -> Result<(Vec<Item>, u32), String> {
    if code.is_empty() || !code.len().is_multiple_of(4) {
        return Err(format!("{} bytes of code", code.len()));
    }
    let mut words: Vec<u32> = code.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect();
    // Padding after the last instruction is not code.
    while words.len() > 1 && words.last() == Some(&NOP) {
        words.pop();
    }
    if words.len() > if rules.whole { MAX_WHOLE } else { MAX_INSTRUCTIONS } {
        return Err(format!("{} instructions", words.len()));
    }
    let n = words.len() as i64;
    let target = |i: usize, offset: i64| -> Result<usize, String> {
        let t = i as i64 + offset / 4;
        if offset % 4 != 0 || t < 0 || t >= n {
            return Err(format!("a branch out of the code at {:#x}", i * 4));
        }
        Ok(t as usize)
    };
    let mut items = Vec::with_capacity(words.len());
    // The item each word starts with: some words are two.
    let mut starts = Vec::with_capacity(words.len());
    for (i, &w) in words.iter().enumerate() {
        starts.push(items.len());
        if let Some(link) = outside.links.get(&(i as u32 * 4)) {
            // The address of a symbol takes two instructions, the second of
            // which has it whole.
            match linked(w, *link).map_err(|why| format!("{why} at {:#x} ({w:08x})", i * 4))? {
                Some(item) => items.push(item),
                None if i + 1 == words.len() => return Err("the code runs past its end".into()),
                None => {}
            }
            continue;
        }
        let item = match decode(w, rules).map_err(|why| format!("{why} at {:#x} ({w:08x})", i * 4))? {
            Kind::Plain => Item::Word(w),
            Kind::Frame(first, second) => {
                items.push(first);
                let Some(second) = second else { continue };
                second
            }
            Kind::Ret => Item::Ret,
            Kind::B { cond, offset } => Item::B { cond, target: target(i, offset)? },
            Kind::Cbz { nonzero, wide, reg, offset } => Item::Cbz { nonzero, wide, reg, target: target(i, offset)? },
            Kind::Tbz { nonzero, bit, reg, offset } => Item::Tbz { nonzero, bit, reg, target: target(i, offset)? },
        };
        items.push(item);
    }
    let mut frame = 0;
    for item in &mut items {
        match item {
            Item::B { target, .. } | Item::Cbz { target, .. } | Item::Tbz { target, .. } => *target = starts[*target],
            Item::Frame { load, float, size, reg, offset } => {
                let whole = *size == 8 && !*float;
                match outside.place(*offset, u32::from(*size), whole)? {
                    Ok(slot) => *item = Item::Slot { load: *load, reg: *reg, slot },
                    Err(at) => {
                        *offset = at;
                        frame = frame.max(at + u32::from(*size));
                    }
                }
            }
            Item::Word(_) | Item::Ret | Item::Call(_) | Item::Symbol { .. } | Item::Slot { .. } => {}
        }
    }
    match items.last() {
        Some(Item::Ret | Item::B { cond: 14, .. }) => {}
        _ => return Err("the code runs past its end".into()),
    }
    if !items.contains(&Item::Ret) {
        return Err("the code never returns".into());
    }
    Ok((items, frame.next_multiple_of(16)))
}

/// What an instruction that names something outside the code is: a call, or the
/// load of an address from the linker's table. The first half of that address,
/// in an instruction of its own, is nothing.
fn linked(w: u32, link: Link) -> Result<Option<Item>, String> {
    match link {
        Link::Call(site) if w & 0xfc00_0000 == 0x9400_0000 => Ok(Some(Item::Call(site))),
        Link::Page if w & 0x9f00_0000 == 0x9000_0000 => write_zr(bits(w, 4, 0)).map(|()| None),
        Link::Symbol(value) if w & 0xffc0_0000 == 0xf940_0000 && bits(w, 4, 0) != 31 => {
            write_zr(bits(w, 4, 0))?;
            Ok(Some(Item::Symbol { reg: bits(w, 4, 0) as u8, value }))
        }
        _ => refuse("another instruction that names a symbol"),
    }
}

/// What the items do, for [`super::flow`].
pub(crate) fn steps(items: &[Item]) -> Vec<Step> {
    let step = |item: &Item| match *item {
        Item::Word(w) => Step::Does(effect(w)),
        Item::Frame { load, float, size, reg, offset } => {
            let (g, v) = if float { (0, 1 << reg) } else { (1u32 << reg & !ZERO, 0) };
            let e = Effect { loads: load, stores: !load, frame: Some(Place { offset, size: u32::from(size) }), ..Effect::default() };
            let made = if float { Made::Bits } else { Made::Of(if load { 0 } else { g }) };
            Step::Does(if load { Effect { writes: g, vwrites: v, made, ..e } } else { Effect { reads: g, vreads: v, made, ..e } })
        }
        Item::Ret => Step::Ret,
        Item::B { cond, target } => Step::Jump { to: target, or: cond != 14, reads: 0 },
        Item::Cbz { reg, target, .. } | Item::Tbz { reg, target, .. } => Step::Jump { to: target, or: true, reads: 1 << reg },
        Item::Call(site) => Step::Call(site),
        Item::Symbol { reg, .. } => Step::Symbol { reg },
        Item::Slot { load, reg, slot } => Step::Slot { load, reg, slot },
    };
    items.iter().map(step).collect()
}

/// The zero register, which nothing writes.
const ZERO: u32 = 1 << 31;

/// What `w` does, an instruction that [`check`] let through and that is no
/// branch and no access to the frame.
fn effect(w: u32) -> Effect {
    let (d, n, m, a) = (1u32 << bits(w, 4, 0), 1u32 << bits(w, 9, 5), 1u32 << bits(w, 20, 16), 1u32 << bits(w, 14, 10));
    let to = |reads: u32, made: Made| Effect { reads, writes: d & !ZERO, made, ..Effect::default() };
    match bits(w, 28, 25) {
        0b1000 | 0b1001 => match bits(w, 25, 23) {
            // ADD, SUB; AND, ORR, EOR; MOVN, MOVZ, MOVK; SBFM, BFM, UBFM; EXTR.
            0b010 | 0b100 => Effect { copies: w & 0xfffffc00 == 0x9100_0000, ..to(n, Made::Of(n)) },
            0b101 if bits(w, 30, 29) == 0b11 => to(d, Made::Number),
            0b101 => to(0, Made::Number),
            0b110 if bits(w, 30, 29) == 0b01 => to(n | d, Made::Number),
            0b110 => to(n, Made::Number),
            _ => to(n | m, Made::Number),
        },
        0b0100 | 0b0110 | 0b1100 | 0b1110 => access(w, d, n, m, a),
        0b0101 | 0b1101 => match w {
            _ if w & 0x1f00_0000 == 0x0a00_0000 => Effect { copies: w & 0xffe0_ffe0 == 0xaa00_03e0, ..to((n | m) & !ZERO, Made::Of((n | m) & !ZERO)) },
            _ if w & 0x1f00_0000 == 0x0b00_0000 => to(n | m, Made::Of(n | m)),
            // CCMP: the flags only.
            _ if w & 0x3fe0_0c00 == 0x3a40_0800 => Effect { reads: n, ..Effect::default() },
            _ if w & 0x3fe0_0c00 == 0x3a40_0000 => Effect { reads: n | m, ..Effect::default() },
            // CSEL, and those that change the second.
            _ if w & 0x1fe0_0000 == 0x1a80_0000 => Effect { chooses: true, ..to(n | m, Made::Of(n | m)) },
            // RBIT, REV, CLZ; DIV, shifts, CRC32; ADC; MADD.
            _ if w & 0x7fe0_0000 == 0x5ac0_0000 => to(n, Made::Number),
            _ if w & 0x1f00_0000 == 0x1b00_0000 => to(n | m | a, Made::Of(a)),
            _ => to(n | m, Made::Number),
        },
        0b0111 | 0b1111 => vector(w, d, n, m, a),
        _ => Effect::default(), // NOP.
    }
}

/// [`effect`] of the loads and the stores.
fn access(w: u32, d: u32, n: u32, m: u32, a: u32) -> Effect {
    let float = bit(w, 26);
    let e = Effect { address: Some(n), ..Effect::default() };
    let on = |load: bool, regs: u32, wide: bool, e: Effect| {
        let made = if wide { Made::Of(0) } else { Made::Number };
        match (load, float) {
            (true, true) => Effect { loads: true, vwrites: regs, ..e },
            (true, false) => Effect { loads: true, writes: regs & !ZERO, made, ..e },
            (false, true) => Effect { stores: true, vreads: regs, ..e },
            (false, false) => Effect { stores: true, reads: e.reads | regs, ..e },
        }
    };
    let base = bits(w, 9, 5) as u8;
    // LDP, STP.
    if w & 0x3a00_0000 == 0x2800_0000 {
        let (opc, mode) = (bits(w, 31, 30), bits(w, 24, 23));
        let size = if float { 4 << opc } else { 4 << (opc >> 1) };
        // After the access, with a post-index: where it is, is the base.
        let at = if mode == 0b01 { 0 } else { sign_extend(bits(w, 21, 15), 7) * i64::from(size) };
        let back = if mode & 1 == 1 { n } else { 0 };
        let load = bit(w, 22);
        return on(load, d | a, opc == 0b10, Effect { reads: n, back, to: (!load).then_some((base, at, 2 * size)), ..e });
    }
    // LD1 to LD4 of whole registers, of a lane, and LD1R.
    if matches!(w & 0xbe00_0000, 0x0c00_0000) {
        let count = match (bit(w, 24), bits(w, 15, 12)) {
            (true, _) => 1,
            (_, 0b0000 | 0b0010) => 4,
            (_, 0b0100 | 0b0110) => 3,
            (_, 0b1000 | 0b1010) => 2,
            _ => 1,
        };
        let regs = (0..count).fold(0, |regs, i| regs | 1u32 << ((bits(w, 4, 0) + i) % 32));
        let post = bit(w, 23);
        let by = if post && m != ZERO { m } else { 0 };
        return Effect { loads: true, vwrites: regs, reads: n | by, back: if post { n } else { 0 }, ..e };
    }
    let (size, opc) = (bits(w, 31, 30), bits(w, 23, 22));
    let load = if float { opc & 1 == 1 } else { opc != 0 };
    let bytes = if float && opc >= 2 { 16 } else { 1u32 << size };
    let wide = size == 0b11;
    // At an offset in a register.
    if w & 0x3b20_0c00 == 0x3820_0800 {
        return on(load, d, wide, Effect { reads: n | m, address: Some(n | m), ..e });
    }
    let (at, back) = if w & 0x3b00_0000 == 0x3900_0000 {
        (i64::from(bits(w, 21, 10)) * i64::from(bytes), 0)
    } else {
        let at = sign_extend(bits(w, 20, 12), 9);
        match bits(w, 11, 10) {
            0b01 => (0, n),
            0b11 => (at, n),
            _ => (at, 0),
        }
    };
    on(load, d, wide, Effect { reads: n, back, to: (!load).then_some((base, at, bytes)), ..e })
}

/// [`effect`] of what computes with vector registers.
fn vector(w: u32, d: u32, n: u32, m: u32, a: u32) -> Effect {
    let v = |vreads: u32| Effect { vreads, vwrites: d, ..Effect::default() };
    let out = |vreads: u32| Effect { vreads, writes: d & !ZERO, made: Made::Bits, ..Effect::default() };
    let into = Effect { reads: n & !ZERO, vwrites: d, ..Effect::default() };
    // FMADD and the like.
    if w >> 24 == 0x1f {
        return v(n | m | a);
    }
    // Between general and vector registers.
    if w & 0x7f20_fc00 == 0x1e20_0000 {
        return if matches!(bits(w, 18, 16), 0b010 | 0b011 | 0b111) { into } else { out(n) };
    }
    if w & 0xff20_0000 == 0x1e20_0000 {
        return match bits(w, 11, 10) {
            0b00 if bits(w, 12, 10) == 0b100 => v(0), // FMOV of a constant.
            0b00 if bits(w, 15, 10) == 0b001000 => Effect { vreads: n | if bit(w, 3) { 0 } else { m }, ..Effect::default() },
            0b00 => v(n),
            0b01 => Effect { vreads: n | m, ..Effect::default() },
            _ => v(n | m),
        };
    }
    // DUP, INS, SMOV, UMOV.
    if w & 0x9fe0_8400 == 0x0e00_0400 {
        return match (bit(w, 29), bits(w, 14, 11)) {
            (false, 0b0001 | 0b0011) => into,
            (false, 0b0101 | 0b0111) => out(n),
            _ => v(n),
        };
    }
    if w & 0xdfe0_8400 == 0x5e00_0400 {
        return v(n);
    }
    // A constant, or a shift by one.
    if w & 0x9f80_0400 == 0x0f00_0400 || w & 0xdf80_0400 == 0x5f00_0400 {
        return v(if bits(w, 22, 19) == 0 { 0 } else { n });
    }
    // By element, where the second may have a number of four bits.
    if w & 0x9f00_0400 == 0x0f00_0000 || w & 0xdf00_0400 == 0x5f00_0000 {
        let m = if bits(w, 23, 22) == 0b01 { 1u32 << bits(w, 19, 16) } else { m };
        return v(n | m);
    }
    // Of one register: miscellaneous, across lanes, pairwise.
    if w & 0x9f3e_0c00 == 0x0e20_0800 || w & 0x9f3e_0c00 == 0x0e30_0800 || w & 0xdf3e_0c00 == 0x5e20_0800 || w & 0xdf3e_0c00 == 0x5e30_0800 {
        return v(n);
    }
    v(n | m)
}

fn bits(w: u32, hi: u32, lo: u32) -> u32 {
    (w >> lo) & ((1 << (hi - lo + 1)) - 1)
}

fn bit(w: u32, at: u32) -> bool {
    w >> at & 1 == 1
}

fn sign_extend(value: u32, width: u32) -> i64 {
    let shift = 64 - width;
    ((value as i64) << shift) >> shift
}

/// A write of general register `r`, where 31 is the zero register.
fn write_zr(r: u32) -> Result<(), String> {
    if r != 31 && RESERVED.contains(&(r as u8)) { Err(format!("writes x{r}")) } else { Ok(()) }
}

/// A write of general register `r`, where 31 is `sp`.
fn write_sp(r: u32) -> Result<(), String> {
    if r == 31 { Err("writes sp".into()) } else { write_zr(r) }
}

/// A read of general register `r`, where 31 is `sp`.
fn read_sp(r: u32) -> Result<(), String> {
    if r == 31 { Err("addresses sp".into()) } else { Ok(()) }
}

fn refuse<T>(what: &str) -> Result<T, String> {
    Err(what.to_string())
}

/// Where the instructions [`classify`] passes have the general registers they
/// read: the lowest bit of each field, for the first class that matches.
const READS: &[(u32, u32, &[u32])] = &[
    (0x1f80_0000, 0x1280_0000, &[]),          // MOVN, MOVZ, MOVK
    (0x1f80_0000, 0x1380_0000, &[5, 16]),     // EXTR
    (0x1c00_0000, 0x1000_0000, &[5]),         // data processing (immediate)
    (0x3e00_0000, 0x2800_0000, &[0, 5, 10]),  // LDP and STP, general
    (0xbe80_0000, 0x0c80_0000, &[5, 16]),     // LD1 and the like, post-index
    (0x3f20_0c00, 0x3820_0800, &[0, 5, 16]),  // LDR and STR (register offset), general
    (0x3f20_0c00, 0x3c20_0800, &[5, 16]),     // the same, vector
    (0x3e00_0000, 0x3800_0000, &[0, 5]),      // LDR and STR, general
    (0x0a00_0000, 0x0800_0000, &[5]),         // other loads and stores
    (0x3fe0_0c00, 0x3a40_0800, &[5]),         // CCMN and CCMP (immediate)
    (0x1f00_0000, 0x1b00_0000, &[5, 10, 16]), // MADD and the like
    (0x7fe0_0000, 0x5ac0_0000, &[5]),         // RBIT, REV, CLZ
    (0x0e00_0000, 0x0a00_0000, &[5, 16]),     // data processing (register)
    (0x7f26_fc00, 0x1e22_0000, &[5]),         // SCVTF, UCVTF
    (0x7f27_fc00, 0x1e27_0000, &[5]),         // FMOV (general)
    (0xbfe0_fc00, 0x0e00_0c00, &[5]),         // DUP (general)
    (0xffe0_fc00, 0x4e00_1c00, &[5]),         // INS (general)
];

/// Checks that `w`, an instruction of a class the code may have, reads no
/// register Go reserves: they lead to the goroutine and to other frames.
fn decode(w: u32, rules: Rules) -> Result<Kind, String> {
    let kind = classify(w, rules)?;
    if let (Kind::Plain, Some((_, _, fields))) = (&kind, READS.iter().find(|(mask, value, _)| w & mask == *value)) {
        for &at in *fields {
            let r = bits(w, at + 4, at);
            if RESERVED.contains(&(r as u8)) {
                return Err(format!("reads x{r}"));
            }
        }
    }
    Ok(kind)
}

fn classify(w: u32, rules: Rules) -> Result<Kind, String> {
    let stores = rules.stores;
    // CRC32 and CRC32C of a register.
    if rules.crc && w & 0x7fe0_e000 == 0x1ac0_4000 && bit(w, 31) == (bits(w, 11, 10) == 3) {
        return write_zr(bits(w, 4, 0)).map(|()| Kind::Plain);
    }
    if rules.whole {
        if let Some((first, second)) = frame(w)? {
            return Ok(Kind::Frame(first, second));
        }
        if scalar_float(w)? {
            return Ok(Kind::Plain);
        }
    }
    match bits(w, 28, 25) {
        0b1000 | 0b1001 => data_immediate(w).map(|()| Kind::Plain),
        0b1010 | 0b1011 => branch(w),
        0b0100 | 0b0110 | 0b1100 | 0b1110 => load(w, stores).map(|()| Kind::Plain),
        0b0101 | 0b1101 => data_register(w).map(|()| Kind::Plain),
        0b0111 | 0b1111 => simd(w).map(|()| Kind::Plain),
        _ => refuse("an unknown instruction"),
    }
}

/// The accesses of `w` to the frame, when it loads or stores one register or
/// two at a constant distance from `sp`: it must not change `sp`, and the
/// bytes must be inside the frame.
fn frame(w: u32) -> Result<Option<(Item, Option<Item>)>, String> {
    let (rt, rn, rt2) = (bits(w, 4, 0), bits(w, 9, 5), bits(w, 14, 10));
    if bits(w, 27, 27) != 1 || bit(w, 25) || rn != 31 {
        return Ok(None);
    }
    let float = bit(w, 26);
    let access = |load: bool, size: u32, reg: u32, offset: i64| -> Result<Item, String> {
        if !float {
            write_zr(reg)?;
        }
        let end = offset + i64::from(size);
        match u32::try_from(offset) {
            Ok(offset) if end <= i64::from(MAX_FRAME) && offset.is_multiple_of(size) => Ok(Item::Frame { load, float, size: size as u8, reg: reg as u8, offset }),
            _ => refuse("an access out of the frame"),
        }
    };
    // LDR and STR (unsigned offset), LDUR and STUR: registers whole, or the
    // low 8, 16 or 32 bits of one, zero extended.
    let (unsigned, unscaled) = (w & 0x3b00_0000 == 0x3900_0000, w & 0x3b20_0c00 == 0x3800_0000);
    if unsigned || unscaled {
        let (size, opc) = (bits(w, 31, 30), bits(w, 23, 22));
        let (load, bytes) = match (float, size, opc) {
            (_, 0b10 | 0b11, 0b00 | 0b01) | (false, _, 0b00 | 0b01) => (opc == 0b01, 1 << size),
            (true, 0b00, 0b10 | 0b11) => (opc == 0b11, 16),
            _ => return refuse("a partial access to the frame"),
        };
        let offset = if unsigned { i64::from(bits(w, 21, 10)) * i64::from(bytes) } else { sign_extend(bits(w, 20, 12), 9) };
        return Ok(Some((access(load, bytes, rt, offset)?, None)));
    }
    // LDP and STP (offset).
    if w & 0x3b80_0000 == 0x2900_0000 {
        let (opc, load) = (bits(w, 31, 30), bit(w, 22));
        let bytes = match (float, opc) {
            (false, 0b00) | (true, 0b00) => 4,
            (false, 0b10) | (true, 0b01) => 8,
            (true, 0b10) => 16,
            _ => return refuse("a partial access to the frame"),
        };
        if load && rt == rt2 {
            return refuse("an unknown instruction");
        }
        let offset = sign_extend(bits(w, 21, 15), 7) * i64::from(bytes);
        return Ok(Some((access(load, bytes, rt, offset)?, Some(access(load, bytes, rt2, offset + i64::from(bytes))?))));
    }
    refuse("addresses sp")
}

/// Whether `w` computes with scalar floats of 32 or 64 bits: on their
/// registers, or converting from or to a general one.
fn scalar_float(w: u32) -> Result<bool, String> {
    let double = match bits(w, 23, 22) {
        0b00 => false,
        0b01 => true,
        _ => return Ok(false),
    };
    // FMADD, FMSUB, FNMADD, FNMSUB.
    if w >> 24 == 0x1f {
        return Ok(true);
    }
    // FCVTNS to FCVTZU, SCVTF, UCVTF, FMOV.
    if w & 0x7f20_fc00 == 0x1e20_0000 {
        let (sf, rmode, opcode) = (bit(w, 31), bits(w, 20, 19), bits(w, 18, 16));
        return match (rmode, opcode) {
            (_, 0b000 | 0b001) | (0b00, 0b100 | 0b101) => write_zr(bits(w, 4, 0)).map(|()| true),
            (0b00, 0b010 | 0b011) => Ok(true),
            (0b00, 0b110) if sf == double => write_zr(bits(w, 4, 0)).map(|()| true),
            (0b00, 0b111) if sf == double => Ok(true),
            _ => Ok(false),
        };
    }
    if w & 0xff20_0000 != 0x1e20_0000 {
        return Ok(false);
    }
    Ok(match bits(w, 11, 10) {
        // FMOV (immediate); FCMP, FCMPE; FMOV, FABS, FNEG, FSQRT, FCVT, FRINT*.
        0b00 => {
            bits(w, 12, 5) == 0b1000_0000
                || bits(w, 15, 10) == 0b001000 && bits(w, 2, 0) == 0 && (!bit(w, 3) || bits(w, 20, 16) == 0)
                || bits(w, 14, 10) == 0b10000 && matches!(bits(w, 20, 15), 0b000000..=0b000011 | 0b001000..=0b001100 | 0b001110 | 0b001111)
                || bits(w, 14, 10) == 0b10000 && bits(w, 20, 15) == if double { 0b000100 } else { 0b000101 }
        }
        // FCCMP, FCCMPE.
        0b01 => true,
        // FMUL, FDIV, FADD, FSUB, FMAX, FMIN, FMAXNM, FMINNM, FNMUL.
        0b10 => bits(w, 15, 12) <= 0b1000,
        // FCSEL.
        _ => true,
    })
}

/// Data processing with an immediate.
fn data_immediate(w: u32) -> Result<(), String> {
    let (sf, rd, rn) = (bit(w, 31), bits(w, 4, 0), bits(w, 9, 5));
    match bits(w, 25, 23) {
        0b000 | 0b001 => refuse("a PC-relative address"),
        // ADD, ADDS, SUB, SUBS (immediate): `sp` unless the flags are set.
        0b010 => {
            read_sp(rn)?;
            if bit(w, 29) { write_zr(rd) } else { write_sp(rd) }
        }
        // AND, ORR, EOR, ANDS (immediate).
        0b100 => {
            if !sf && bit(w, 22) {
                return refuse("an unknown instruction");
            }
            if bits(w, 30, 29) == 0b11 { write_zr(rd) } else { write_sp(rd) }
        }
        // MOVN, MOVZ, MOVK.
        0b101 => {
            if bits(w, 30, 29) == 0b01 || !sf && bit(w, 22) {
                return refuse("an unknown instruction");
            }
            write_zr(rd)
        }
        // SBFM, BFM, UBFM.
        0b110 => {
            if bits(w, 30, 29) == 0b11 || bit(w, 22) != sf {
                return refuse("an unknown instruction");
            }
            write_zr(rd)
        }
        // EXTR.
        0b111 => {
            if bits(w, 30, 29) != 0 || bit(w, 21) || bit(w, 22) != sf || !sf && bit(w, 15) {
                return refuse("an unknown instruction");
            }
            write_zr(rd)
        }
        _ => refuse("an unknown instruction"),
    }
}

/// The register a branch tests.
fn tested(w: u32) -> Result<u8, String> {
    let r = bits(w, 4, 0) as u8;
    if RESERVED.contains(&r) { Err(format!("reads x{r}")) } else { Ok(r) }
}

/// Branches, exceptions and system instructions: only branches within the
/// code, `ret` and `nop`.
fn branch(w: u32) -> Result<Kind, String> {
    if w == RET {
        return Ok(Kind::Ret);
    }
    if w == NOP {
        return Ok(Kind::Plain);
    }
    if w & 0xfc00_0000 == 0x1400_0000 {
        return Ok(Kind::B { cond: 14, offset: sign_extend(bits(w, 25, 0), 26) * 4 });
    }
    if w & 0xfc00_0000 == 0x9400_0000 {
        return refuse("a call");
    }
    if w & 0xff00_0010 == 0x5400_0000 {
        let cond = bits(w, 3, 0) as u8;
        if cond == 15 {
            return refuse("an unknown instruction");
        }
        return Ok(Kind::B { cond, offset: sign_extend(bits(w, 23, 5), 19) * 4 });
    }
    if w & 0x7e00_0000 == 0x3400_0000 {
        let (nonzero, wide, reg) = (bit(w, 24), bit(w, 31), tested(w)?);
        return Ok(Kind::Cbz { nonzero, wide, reg, offset: sign_extend(bits(w, 23, 5), 19) * 4 });
    }
    if w & 0x7e00_0000 == 0x3600_0000 {
        let bit_no = (bits(w, 31, 31) << 5 | bits(w, 23, 19)) as u8;
        let (nonzero, reg) = (bit(w, 24), tested(w)?);
        return Ok(Kind::Tbz { nonzero, bit: bit_no, reg, offset: sign_extend(bits(w, 18, 5), 14) * 4 });
    }
    if w & 0xfe1f_fc1f == 0xd61f_0000 {
        return refuse("an indirect branch, call or return");
    }
    refuse("an exception or system instruction")
}

/// Whether a single-register load or store (`size`, `v`, `opc`) loads: if
/// not, it stores, which only `stores` allows.
fn loads(size: u32, v: bool, opc: u32, stores: bool) -> Result<bool, String> {
    match (v, opc, size) {
        (_, 0b00, _) | (true, 0b10, 0b00) if !stores => refuse("a store"),
        (_, 0b00, _) | (true, 0b10, 0b00) => Ok(false),
        (false, 0b01, _) | (false, 0b10, 0b00..=0b10) | (false, 0b11, 0b00 | 0b01) => Ok(true),
        (false, 0b10, 0b11) => refuse("a prefetch"),
        (true, 0b01, _) | (true, 0b11, 0b00) => Ok(true),
        _ => refuse("an unknown instruction"),
    }
}

/// Loads, and `str` and `stp` when `stores` allows them, from and to a
/// general register base.
fn load(w: u32, stores: bool) -> Result<(), String> {
    let (size, v, opc) = (bits(w, 31, 30), bit(w, 26), bits(w, 23, 22));
    let (rt, rn) = (bits(w, 4, 0), bits(w, 9, 5));
    let target = |rt: u32, loads: bool| if v || !loads { Ok(()) } else { write_zr(rt) };
    // LDR and STR (unsigned offset and register offset), LDUR and STUR.
    if w & 0x3b00_0000 == 0x3900_0000 || w & 0x3b20_0c00 == 0x3820_0800 || w & 0x3b20_0c00 == 0x3800_0000 {
        let loads = loads(size, v, opc, stores)?;
        if w & 0x3b20_0c00 == 0x3820_0800 && !matches!(bits(w, 15, 13), 0b010 | 0b011 | 0b110 | 0b111) {
            return refuse("an unknown instruction");
        }
        read_sp(rn)?;
        return target(rt, loads);
    }
    // LDR and STR (post-index and pre-index): the base is written too.
    if w & 0x3b20_0400 == 0x3800_0400 {
        let loads = loads(size, v, opc, stores)?;
        read_sp(rn)?;
        write_sp(rn)?;
        if !v && rt == rn {
            return refuse("an unpredictable load or store");
        }
        return target(rt, loads);
    }
    // LDP, LDNP, LDPSW, STP, STNP (offset, post-index, pre-index).
    if w & 0x3a00_0000 == 0x2800_0000 {
        let (opc, mode, rt2) = (bits(w, 31, 30), bits(w, 24, 23), bits(w, 14, 10));
        let loads = bit(w, 22);
        if !loads && !stores {
            return refuse("a store");
        }
        // Mode 0 is the non-temporal pair.
        let valid = if v { opc != 0b11 } else { opc == 0b00 || opc == 0b10 || opc == 0b01 && mode != 0b00 && loads };
        if !valid || loads && rt == rt2 || !loads && mode == 0b00 {
            return refuse("an unknown instruction");
        }
        read_sp(rn)?;
        if mode == 0b01 || mode == 0b11 {
            write_sp(rn)?;
            if !v && (rt == rn || rt2 == rn) {
                return refuse("an unpredictable load or store");
            }
        }
        target(rt, loads)?;
        return target(rt2, loads);
    }
    // LD1 to LD4 (multiple structures), without and with post-index.
    let multiple = w & 0xbfff_0000 == 0x0c40_0000;
    let multiple_post = w & 0xbfe0_0000 == 0x0cc0_0000;
    if multiple || multiple_post {
        if !matches!(bits(w, 15, 12), 0b0000 | 0b0010 | 0b0100 | 0b0110 | 0b0111 | 0b1000 | 0b1010) || bits(w, 11, 10) == 0b11 && !bit(w, 30) && bits(w, 15, 12) != 0b0111 {
            return refuse("an unknown instruction");
        }
        read_sp(rn)?;
        if multiple_post {
            write_sp(rn)?;
        }
        return Ok(());
    }
    // LD1 (single structure) and LD1R, without and with post-index.
    let single = w & 0xbfff_0000 == 0x0d40_0000;
    let single_post = w & 0xbfe0_0000 == 0x0dc0_0000;
    if single || single_post {
        let (opcode, s, size) = (bits(w, 15, 13), bit(w, 12), bits(w, 11, 10));
        let valid = match opcode {
            0b000 => true,
            0b010 => size & 1 == 0,
            0b100 => size == 0b00 || size == 0b01 && !s,
            0b110 => !s,
            _ => false,
        };
        if !valid {
            return refuse("an unknown instruction");
        }
        read_sp(rn)?;
        if single_post {
            write_sp(rn)?;
        }
        return Ok(());
    }
    if w & 0x3b00_0000 == 0x1800_0000 {
        return refuse("a PC-relative load");
    }
    refuse("a store, atomic or exclusive access")
}

/// Data processing on registers.
fn data_register(w: u32) -> Result<(), String> {
    let (sf, rd, rn) = (bit(w, 31), bits(w, 4, 0), bits(w, 9, 5));
    // AND, BIC, ORR, ORN, EOR, EON, ANDS, BICS (shifted register).
    if w & 0x1f00_0000 == 0x0a00_0000 {
        if !sf && bit(w, 15) {
            return refuse("an unknown instruction");
        }
        return write_zr(rd);
    }
    // ADD, ADDS, SUB, SUBS (shifted register).
    if w & 0x1f20_0000 == 0x0b00_0000 {
        if bits(w, 23, 22) == 0b11 || !sf && bit(w, 15) {
            return refuse("an unknown instruction");
        }
        return write_zr(rd);
    }
    // ADD, ADDS, SUB, SUBS (extended register): `sp` unless the flags are set.
    if w & 0x1f20_0000 == 0x0b20_0000 {
        if bits(w, 23, 22) != 0 || bits(w, 12, 10) > 4 {
            return refuse("an unknown instruction");
        }
        read_sp(rn)?;
        return if bit(w, 29) { write_zr(rd) } else { write_sp(rd) };
    }
    // ADC, ADCS, SBC, SBCS.
    if w & 0x1fe0_fc00 == 0x1a00_0000 {
        return write_zr(rd);
    }
    // CCMN, CCMP (register and immediate): flags only.
    if w & 0x3fe0_0410 == 0x3a40_0000 {
        return Ok(());
    }
    // CSEL, CSINC, CSINV, CSNEG.
    if w & 0x3fe0_0800 == 0x1a80_0000 {
        return write_zr(rd);
    }
    // UDIV, SDIV, LSLV, LSRV, ASRV, RORV.
    if w & 0x7fe0_0000 == 0x1ac0_0000 {
        if !matches!(bits(w, 15, 10), 0b000010 | 0b000011 | 0b001000 | 0b001001 | 0b001010 | 0b001011) {
            return refuse("an unknown instruction");
        }
        return write_zr(rd);
    }
    // RBIT, REV16, REV32, REV, CLZ, CLS.
    if w & 0x7fe0_0000 == 0x5ac0_0000 {
        let opcode = bits(w, 15, 10);
        if bits(w, 20, 16) != 0 || opcode > 0b000101 || !sf && opcode == 0b000011 {
            return refuse("an unknown instruction");
        }
        return write_zr(rd);
    }
    // MADD, MSUB, SMADDL, SMSUBL, SMULH, UMADDL, UMSUBL, UMULH.
    if w & 0x1f00_0000 == 0x1b00_0000 {
        let (op31, o0) = (bits(w, 23, 21), bit(w, 15));
        let valid = bits(w, 30, 29) == 0
            && match op31 {
                0b000 => true,
                0b001 | 0b101 => sf,
                0b010 | 0b110 => sf && !o0,
                _ => false,
            };
        if !valid {
            return refuse("an unknown instruction");
        }
        return write_zr(rd);
    }
    refuse("an unknown instruction")
}

/// Advanced SIMD instructions, which write vector registers, and the moves
/// between vector and general registers.
fn simd(w: u32) -> Result<(), String> {
    const VECTOR: &[(u32, u32)] = &[
        (0x9f20_0400, 0x0e20_0400), // three same
        (0x9f20_0c00, 0x0e20_0000), // three different
        (0x9f3e_0c00, 0x0e20_0800), // two-register miscellaneous
        (0x9f3e_0c00, 0x0e30_0800), // across lanes
        (0x9ff8_0400, 0x0f00_0400), // modified immediate
        (0x9f00_0400, 0x0f00_0000), // by element
        (0xbf20_8c00, 0x0e00_0800), // permute
        (0xbf20_8400, 0x2e00_0000), // extract
        (0xbf20_8c00, 0x0e00_0000), // table lookup
        (0xdf3e_0c00, 0x5e30_0800), // scalar pairwise
        (0xdf20_0400, 0x5e20_0400), // scalar three same
        (0xdf20_0c00, 0x5e20_0000), // scalar three different
        (0xdf3e_0c00, 0x5e20_0800), // scalar two-register miscellaneous
        (0xdfe0_8400, 0x5e00_0400), // scalar copy
        (0xdf00_0400, 0x5f00_0000), // scalar by element
    ];
    if VECTOR.iter().any(|&(mask, value)| w & mask == value) {
        return Ok(());
    }
    // Shift by immediate, vector and scalar (`immh` 0 is the modified immediate class).
    if (w & 0x9f80_0400 == 0x0f00_0400 || w & 0xdf80_0400 == 0x5f00_0400) && bits(w, 22, 19) != 0 {
        return Ok(());
    }
    // DUP, INS, SMOV, UMOV.
    if w & 0x9fe0_8400 == 0x0e00_0400 {
        let (op, imm5, imm4) = (bit(w, 29), bits(w, 20, 16), bits(w, 14, 11));
        if imm5 & 0xf == 0 {
            return refuse("an unknown instruction");
        }
        return match (op, imm4) {
            (true, _) => Ok(()),
            (false, 0b0000 | 0b0001 | 0b0011) => Ok(()),
            (false, 0b0101 | 0b0111) => write_zr(bits(w, 4, 0)),
            _ => refuse("an unknown instruction"),
        };
    }
    // FMOV between general and vector registers.
    if w & 0x7f20_fc00 == 0x1e20_0000 {
        let (sf, ftype, rmode, opcode) = (bit(w, 31), bits(w, 23, 22), bits(w, 20, 19), bits(w, 18, 16));
        if !matches!((sf, ftype, rmode), (false, 0b00, 0b00) | (true, 0b01, 0b00) | (true, 0b10, 0b01)) {
            return refuse("a floating-point instruction");
        }
        return match opcode {
            0b110 => write_zr(bits(w, 4, 0)),
            0b111 => Ok(()),
            _ => refuse("a floating-point instruction"),
        };
    }
    refuse("an unknown or floating-point instruction")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(code: &[u8], stores: bool) -> Result<Vec<Item>, String> {
        super::check(code, Rules { stores, ..Rules::default() }, &Outside::default()).map(|(items, _)| items)
    }

    fn code(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn refused(words: &[u32]) -> String {
        check(&code(words), false).expect_err("refused")
    }

    /// The sum of `[]uint32` Forge compiled (`llvm-objdump` of the object).
    const SUM_U32: &[u32] = &[
        0xf100003f, 0x9a9fc029, 0x927be929, 0xb5000069, 0xaa0903ea, 0x1400001c, 0x6f00e410, 0xd280000a, 0x4eb01e13,
        0x4eb01e11, 0x4eb01e12, 0xd503201f, 0x8b0a080b, 0xad405175, 0xad415977, 0xad426179, 0xad43697b, 0x4eb986b5,
        0x4eb58673, 0x4eb88694, 0x4eb48652, 0x4ebb86f4, 0x4eb48631, 0x4eba86d4, 0x4eb48610, 0x9100814a, 0xeb0a013f,
        0x54fffe21, 0x4eb28672, 0x4eb08630, 0x4eb08650, 0x4eb1ba10, 0x1e260209, 0xeb0a003f, 0x9a8ac02b, 0xcb0a016b,
        0x927ef56b, 0xb400024b, 0x8b0b014b, 0x6f00e410, 0xd37ef54c, 0x3cec6811, 0x4eb18610, 0x9100114a, 0xeb0a017f,
        0x54ffff61, 0x4eb1ba10, 0x1e26020b, 0x0b0b0129, 0xeb0a003f, 0x540000ed, 0xd503201f, 0xb86a780b, 0x9100054a,
        0x0b0b0129, 0xeb0a003f, 0x54ffff8c, 0xaa0903e0, 0xd65f03c0,
    ];

    #[test]
    fn forges_vectorized_sum_passes_with_its_branches_as_items() {
        let items = check(&code(SUM_U32), false).unwrap();
        assert_eq!(items.len(), SUM_U32.len());
        assert_eq!(items.last(), Some(&Item::Ret));
        // `cbnz x9, +8` at 0xc, `b +0x70` at 0x14, `b.ne -0x3c` at 0x6c.
        assert_eq!(items[3], Item::Cbz { nonzero: true, wide: true, reg: 9, target: 6 });
        assert_eq!(items[5], Item::B { cond: 14, target: 33 });
        assert_eq!(items[27], Item::B { cond: 1, target: 12 });
        assert_eq!(items.iter().filter(|i| matches!(i, Item::Word(_))).count(), SUM_U32.len() - 8);
    }

    #[test]
    fn vector_code_is_told_from_scalar_code() {
        assert!(has_vectors(&check(&code(SUM_U32), false).unwrap()));
        // add.4s, ldr q17, ldp q21 q20: each makes the code vector code.
        for w in [0x4ea28420, 0x3cec6811, 0xad405175] {
            assert!(has_vectors(&[Item::Word(w), Item::Ret]), "{w:#x}");
        }
        // add, ldr w11, ldp x0 x1, eor, ret.
        let scalar = [Item::Word(0x8b020020), Item::Word(0xb86a780b), Item::Word(0xa9400400), Item::Word(0x4a0b014a), Item::Ret];
        assert!(!has_vectors(&scalar));
    }

    #[test]
    fn alu_neon_and_load_encodings_pass() {
        for w in [
            0x8b020020, // add x0, x1, x2
            0x4ea28420, // add.4s v0, v1, v2
            0x4eb1ba10, // addv.4s s16, v16
            0x1e260209, // fmov w9, s16
            0x9e670020, // fmov d0, x1
            0xad405175, // ldp q21, q20, [x11]
            0x3cec6811, // ldr q17, [x0, x12]
            0xb86a780b, // ldr w11, [x0, x10, lsl #2]
            0x6f00e410, // movi.2d v16, #0
            0x2ea2c020, // umull.2d v0, v1, v2
            0x4ea29c20, // mul.4s v0, v1, v2
            0x0e0c3c20, // umov w0, v1.s[1]
            0x4e0c2c20, // smov x0, v1.s[1]
            0x4cdfa800, // ld1.4s { v0, v1 }, [x0], #32
            0x4d40c820, // ld1r.4s { v0 }, [x1]
            0x9b020c20, // madd x0, x1, x2, x3
            0x9a9fc029, // csel x9, x1, xzr, gt
            0x927be929, // and x9, x9, #~31
            0xf100003f, // cmp x1, #0
            0xeb0a013f, // cmp x9, x10
            0xd280000a, // mov x10, #0
            0xd37ef54c, // lsl x12, x10, #2
            0xca000100, // eor x0, x8, x0
            0xf8408420, // ldr x0, [x1], #8
            0xaa0003f1, // mov x17, x0
        ] {
            assert_eq!(check(&code(&[w, RET]), false).map(|items| items[0]), Ok(Item::Word(w)), "{w:08x}");
        }
        // Trailing padding is dropped.
        assert_eq!(check(&code(&[RET, NOP, NOP]), false).unwrap(), vec![Item::Ret]);
    }

    #[test]
    fn fused_multiplications_are_counted() {
        let fused = |words: &[u32]| fused(&check(&code(words), false).unwrap());
        // fmla.2d v0, v1, v2; fmls.2d v0, v1, v2; fmla.2d v0, v1, v2[0]; fmla d0, d1, v2[0]
        assert_eq!(fused(&[0x4e62cc20, 0x4ee2cc20, 0x4fc21020, 0x5fc21020, RET]), 4);
        // fadd.2d, fmul.2d, mla.4s, fmul.2d by element
        assert_eq!(fused(&[0x4e62d420, 0x6e62dc20, 0x4ea29420, 0x4fc29020, RET]), 0);
    }

    #[test]
    fn calls_escapes_and_reserved_registers_are_refused() {
        for (w, why) in [
            (0x94000000, "a call"),              // bl
            (0xd63f0000, "indirect"),            // blr x0
            (0xd61f0000, "indirect"),            // br x0
            (0xd65f0020, "indirect"),            // ret x1
            (0xd10043ff, "sp"),                  // sub sp, sp, #16
            (0x9100001f, "writes sp"),           // mov sp, x0
            (0x910003fd, "addresses sp"),        // mov x29, sp
            (0x910043e0, "addresses sp"),        // add x0, sp, #16
            (0xf94007e0, "addresses sp"),        // ldr x0, [sp, #8]
            (0xaa0003fc, "writes x28"),          // mov x28, x0
            (0x8b01001d, "writes x29"),          // add x29, x0, x1
            (0xaa0003fe, "writes x30"),          // mov x30, x0
            (0xaa0003f2, "writes x18"),          // mov x18, x0
            (0xf940001a, "writes x26"),          // ldr x26, [x0]
            (0xa940781d, "writes x29"),          // ldp x29, x30, [x0]
            (0x4e083c3c, "writes x28"),          // umov x28, v1.d[0]
            (0x9e66001e, "writes x30"),          // fmov x30, d0
            (0x90000000, "PC-relative"),         // adrp x0, sym (a relocation)
            (0x58000040, "PC-relative"),         // ldr x0, literal pool
            (0xb9000020, "store"),               // str w0, [x1]
            (0x3c9f0000, "store"),               // stur q0, [x0, #-16]
            (0xad000400, "store"),               // stp q0, q1, [x0]
            (0x4c007800, "store"),               // st1.4s { v0 }, [x0]
            (0xc85ffc20, "store, atomic"),       // ldaxr x0, [x1]
            (0xf8200041, "store, atomic"),       // ldadd x0, x1, [x2]
            (0xd4000001, "system"),              // svc #0
            (0x1e622820, "floating-point"),      // fadd d0, d1, d2
            (0x00000000, "unknown"),             // udf #0
        ] {
            let error = refused(&[w, RET]);
            assert!(error.contains(why) && error.contains(&format!("{w:08x}")), "{w:08x}: {error}");
        }
    }

    /// What a whole function may do, and with `extra` more.
    fn whole(words: &[u32], extra: Rules) -> Result<(Vec<Item>, u32), String> {
        super::check(&code(words), Rules { whole: true, ..extra }, &Outside::default())
    }

    #[test]
    fn a_whole_function_uses_its_frame_and_nothing_else_of_the_stack() {
        let at = |load, float, size, reg, offset| Item::Frame { load, float, size, reg, offset };
        for (w, items, frame) in [
            (0xf90007e0, vec![at(false, false, 8, 0, 8)], 16),                                  // str x0, [sp, #8]
            (0xb94007e1, vec![at(true, false, 4, 1, 4)], 16),                                   // ldr w1, [sp, #4]
            (0x390007e1, vec![at(false, false, 1, 1, 1)], 16),                                  // strb w1, [sp, #1]
            (0x794007e1, vec![at(true, false, 2, 1, 2)], 16),                                   // ldrh w1, [sp, #2]
            (0xf90003ff, vec![at(false, false, 8, 31, 0)], 16),                                 // str xzr, [sp]
            (0xfd000fe0, vec![at(false, true, 8, 0, 24)], 32),                                  // str d0, [sp, #24]
            (0x3d800be1, vec![at(false, true, 16, 1, 32)], 48),                                 // str q1, [sp, #32]
            (0xf84083e2, vec![at(true, false, 8, 2, 8)], 16),                                   // ldur x2, [sp, #8]
            (0xa90107e0, vec![at(false, false, 8, 0, 16), at(false, false, 8, 1, 24)], 32),     // stp x0, x1, [sp, #16]
            (0x6d430fe2, vec![at(true, true, 8, 2, 48), at(true, true, 8, 3, 56)], 64),         // ldp d2, d3, [sp, #48]
            (0xf901ffe0, vec![at(false, false, 8, 0, 1016)], 1024),                             // str x0, [sp, #1016]
        ] {
            let (got, size) = whole(&[w, RET], Rules::default()).unwrap_or_else(|e| panic!("{w:08x}: {e}"));
            assert_eq!((&got[..got.len() - 1], size), (&items[..], frame), "{w:08x}");
            // A kernel has no frame.
            assert!(check(&code(&[w, RET]), true).unwrap_err().contains("addresses sp"), "{w:08x}");
        }
        for (w, why) in [
            (0xf90203e0, "out of the frame"),    // str x0, [sp, #1024]
            (0xf85f83e0, "out of the frame"),    // ldur x0, [sp, #-8]
            (0xf81f83e0, "out of the frame"),    // stur x0, [sp, #-8]
            (0xf84043e0, "out of the frame"),    // ldur x0, [sp, #4], which Go's assembler writes otherwise
            (0x398003e0, "a partial access"),    // ldrsb x0, [sp]
            (0x3d0003e0, "a partial access"),    // str b0, [sp]
            (0xb98003e0, "a partial access"),    // ldrsw x0, [sp]
            (0xf81f0fe0, "addresses sp"),        // str x0, [sp, #-16]!
            (0xf84107e0, "addresses sp"),        // ldr x0, [sp], #16
            (0xa9bf07e0, "addresses sp"),        // stp x0, x1, [sp, #-16]!
            (0xf8616be0, "addresses sp"),        // ldr x0, [sp, x1]
            (0xd10043ff, "sp"),                  // sub sp, sp, #16
            (0x9100001f, "writes sp"),           // mov sp, x0
            (0x910003e0, "addresses sp"),        // mov x0, sp
            (0xf94003fc, "writes x28"),          // ldr x28, [sp]
            (0xa9407bfd, "writes x29"),          // ldp x29, x30, [sp]
            (0xf94003fa, "writes x26"),          // ldr x26, [sp]
            (0xf94003fb, "writes x27"),          // ldr x27, [sp]
            (0xf94003f2, "writes x18"),          // ldr x18, [sp]
            (0xf90003fc, "writes x28"),          // str x28, [sp]: not to be in it either
            (0xf9000020, "a store"),             // str x0, [x1]: the frame only
            (0x94000000, "a call"),              // bl
        ] {
            let error = whole(&[w, RET], Rules::default()).expect_err("refused");
            assert!(error.contains(why) && error.contains(&format!("{w:08x}")), "{w:08x}: {error}");
        }
    }

    #[test]
    fn no_instruction_reads_what_go_reserves() {
        let rules = Rules { stores: true, crc: true, ..Rules::default() };
        // Each with x28 where it has a source, and the same with x9.
        for (w, at) in [
            (0x91000400, 5),  // add x0, x0, #1
            (0x93c00c20, 5),  // extr x0, x1, x0, #3
            (0x93c00c20, 16),
            (0xa9000440, 0),  // stp x0, x1, [x2]
            (0xa9000440, 5),
            (0xa9000440, 10),
            (0xf9000020, 0),  // str x0, [x1]
            (0xf9400020, 5),  // ldr x0, [x1]
            (0xf8616840, 5),  // ldr x0, [x2, x1]
            (0xf8616840, 16),
            (0x3ca16840, 16), // str q0, [x2, x1]
            (0x3dc00020, 5),  // ldr q0, [x1]
            (0x4cdf7820, 5),  // ld1.4s { v0 }, [x1], #16
            (0x4cc27820, 16), // ld1.4s { v0 }, [x1], x2
            (0xfa410840, 5),  // ccmp x2, #1, #0, eq
            (0xfa410040, 16), // ccmp x2, x1, #0, eq
            (0x9b020c20, 10), // madd x0, x1, x2, x3
            (0xdac01020, 5),  // clz x0, x1
            (0x8b020020, 5),  // add x0, x1, x2
            (0x8b020020, 16),
            (0x9a9fc029, 16), // csel x9, x1, xzr, gt
            (0x1ac24020, 5),  // crc32b w0, w1, w2
            (0x9e670020, 5),  // fmov d0, x1
            (0x9e620020, 5),  // scvtf d0, x1
            (0x4e080c20, 5),  // dup.2d v0, x1
            (0x4e081c20, 5),  // mov.d v0[0], x1
        ] {
            let with = |r: u32| whole(&[w & !(31 << at) | r << at, RET], rules);
            assert!(with(9).is_ok(), "{w:08x} {at}: {:?}", with(9));
            for r in RESERVED {
                let error = with(u32::from(r)).expect_err("refused");
                assert!(error.contains(&format!("s x{r} ")), "{w:08x} {at}: {error}");
            }
        }
        for w in [0xb400001c, 0x3700001d] {
            // cbz x28, .; tbnz w29, #0, .
            assert!(whole(&[w, RET], rules).unwrap_err().contains("reads x"), "{w:08x}");
        }
        // Not a register: ccmp x2, #28, #0, eq; movz x0, #0x3800
        for w in [0xfa5c0840, 0xd2870000] {
            assert!(whole(&[w, RET], rules).is_ok(), "{w:08x}");
        }
    }

    #[test]
    fn branches_count_a_pair_of_the_frame_as_two_items() {
        // cbz x0, 2f; stp x0, x1, [sp]; b 1b's stp; 2: ret
        let (items, _) = whole(&[0xb4000060, 0xa90007e0, 0x17ffffff, RET], Rules::default()).unwrap();
        assert_eq!((items.len(), items[0], items[3]), (5, Item::Cbz { nonzero: false, wide: true, reg: 0, target: 4 }, Item::B { cond: 14, target: 1 }));
    }

    #[test]
    fn scalar_floats_and_checksums_need_their_rules() {
        for w in [
            0x1e622820, // fadd d0, d1, d2
            0x1e221820, // fdiv s0, s1, s2
            0x1e61c020, // fsqrt d0, d1
            0x1e624020, // fcvt s0, d1
            0x9e780020, // fcvtzs x0, d1
            0x9e620020, // scvtf d0, x1
            0x1e602020, // fcmp d1, d0
            0x1e602028, // fcmp d1, #0.0
            0x1e621c20, // fcsel d0, d1, d2, ne
            0x1e6e1000, // fmov d0, #1.0
            0x1f420c20, // fmadd d0, d1, d2, d3
        ] {
            assert_eq!(whole(&[w, RET], Rules::default()).map(|(items, _)| items[0]), Ok(Item::Word(w)), "{w:08x}");
        }
        assert_eq!(fused(&whole(&[0x1f420c20, 0x1f428c20, 0x1e622820, RET], Rules::default()).unwrap().0), 2);
        for w in [0x9e78003c, 0x9e66003e] {
            // fcvtzs x28, d1; fmov x30, d1
            assert!(whole(&[w, RET], Rules::default()).unwrap_err().contains("writes x"), "{w:08x}");
        }
        // crc32b w0, w1, w2; crc32cx w0, w1, x2
        let crc = Rules { crc: true, ..Rules::default() };
        for w in [0x1ac24020, 0x9ac25c20] {
            assert_eq!(whole(&[w, RET], crc).map(|(items, _)| items[0]), Ok(Item::Word(w)), "{w:08x}");
            assert!(whole(&[w, RET], Rules::default()).is_err(), "{w:08x}");
        }
        // Into x28, and with a size that does not exist.
        for w in [0x1ac2403c, 0x1ac24c20] {
            assert!(whole(&[w, RET], crc).is_err(), "{w:08x}");
        }
    }

    #[test]
    fn plain_stores_pass_only_for_a_function_that_writes() {
        let writes = |w: u32| check(&code(&[w, RET]), true).map(|items| items[0]);
        for w in [
            0x3d800020, // str q0, [x1]
            0x3ca86820, // str q0, [x1, x8]
            0x3c9f0000, // stur q0, [x0, #-16]
            0xad000400, // stp q0, q1, [x0]
            0xac810400, // stp q0, q1, [x0], #32
            0x6d000400, // stp d0, d1, [x0]
            0xb9000020, // str w0, [x1]
            0xb900003f, // str wzr, [x1]
            0xa9000440, // stp x0, x1, [x2]
            0x39000020, // strb w0, [x1]
        ] {
            assert_eq!(writes(w), Ok(Item::Word(w)), "{w:08x}");
            assert!(refused(&[w, RET]).contains("a store"), "{w:08x}");
        }
        for (w, why) in [
            (0x4c007800, "store, atomic"), // st1.4s { v0 }, [x0]
            (0xac000400, "unknown"),       // stnp q0, q1, [x0]
            (0xf90007e0, "addresses sp"),  // str x0, [sp, #8]
            (0xa9bf7bfd, "addresses sp"),  // stp x29, x30, [sp, #-16]!
            (0xf8008780, "writes x28"),    // str x0, [x28], #8
            (0x889ffc20, "store, atomic"), // stlr w0, [x1]
            (0xc8007c20, "store, atomic"), // stxr w0, x0, [x1]
            (0xf8008400, "unpredictable"), // str x0, [x0], #8
        ] {
            let error = check(&code(&[w, RET]), true).expect_err("refused");
            assert!(error.contains(why), "{w:08x}: {error}");
        }
    }

    #[test]
    fn control_flow_stays_inside_and_ends() {
        // b +8 from the last instruction leaves the code; so does a branch back before it.
        assert!(refused(&[RET, 0x14000002]).contains("out of the code"));
        assert!(refused(&[0x17ffffff, RET]).contains("out of the code"));
        assert!(refused(&[0x54000041, RET]).contains("out of the code")); // b.ne +8 lands past the end
        assert!(refused(&[0x8b020020]).contains("past its end"));
        assert!(refused(&[0x14000000]).contains("never returns")); // b . : a loop with no way out
        assert!(refused(&[]).contains("0 bytes"));
        assert!(check(&[0xc0, 0x03, 0x5f], false).is_err());
        // tbz w0, #3, +8 then ret, ret.
        let items = check(&code(&[0x36180040, RET, RET]), false).unwrap();
        assert_eq!(items[0], Item::Tbz { nonzero: false, bit: 3, reg: 0, target: 2 });
        assert!(refused(&vec![0x8b020020; MAX_INSTRUCTIONS + 1]).contains("instructions"));
    }
}
