//! The check of the x86-64 code Forge compiles for a Go function, before any
//! of it reaches Go's assembler: [`super::a64`] for the other target.
//!
//! Every byte is decoded, from the first one on. An instruction must belong
//! to an explicit list of integer, SSE, AVX and FMA encodings; anything else
//! is refused, and so is code that:
//!
//! * calls, jumps outside itself, between two instructions or through a
//!   register, pushes, pops, enters the system or raises an interrupt,
//! * addresses memory relative to `rip` (which would take a relocation or a
//!   literal pool), through a segment, at an absolute address or through
//!   `rsp`, `rbp`, `r14` or `r15`,
//! * writes memory, unless the caller's function does,
//! * uses the stack, but for the code of a whole function, which may read and
//!   write at a constant distance from `rsp` inside the frame Go makes for it,
//!   and never takes its address,
//! * writes a register Go reserves: `rsp`, `rbp` (frame pointer), `r14`
//!   (`g`), `r15` (global offset table) or `xmm15` (zero),
//! * needs an aligned address (Go aligns slices to their elements only),
//! * divides, which may raise an exception, unless the caller's function does,
//! * returns with the upper halves of the `ymm` registers in use, which would
//!   slow down the SSE code of Go that runs next.
//!
//! The check also says which instruction sets the code needs ([`Level`]):
//! the caller compares it with what Go compiles for (`GOAMD64`).

use super::a64::{MAX_FRAME, MAX_INSTRUCTIONS, MAX_WHOLE};
use super::codegen::{Link, Outside, Rules};
use super::flow::{Effect, Made, Place as Bytes, Step};

/// One instruction of a checked fast path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Item {
    /// Emitted as is.
    Bytes(Vec<u8>),
    /// An instruction with an operand at `offset` in the frame: its bytes
    /// before and after the 4 of its displacement from `rsp`, which are known
    /// once Go has placed the frame.
    Frame { before: Vec<u8>, offset: u32, after: Vec<u8> },
    /// `ret`: Go's return, with its epilogue.
    Ret,
    /// `jcc` (`cond` 0 to 15, as the instruction set numbers them) or `jmp`
    /// (16) to the item `target`.
    Jump { cond: u8, target: usize },
    /// A call, by the number of the function the code imports for it.
    Call(usize),
    /// The address of what Go's value `value` names, to `reg`.
    Symbol { reg: u8, value: u32 },
    /// A load or a store of `reg` from or to pointer slot `slot`.
    Slot { load: bool, reg: u8, slot: u8 },
}

/// The condition of a jump that always jumps.
pub(crate) const ALWAYS: u8 = 16;

/// The instruction sets code needs, each with those before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Level {
    /// What every x86-64 processor has: `GOAMD64=v1`.
    Sse2,
    /// Up to SSE4.1, SSE3 and SSSE3 included. Go's runtime is asked for
    /// SSE4.1 alone (`X86HasSSE41`): every x86-64 processor that has it has
    /// SSE3 and SSSE3 too.
    Sse41,
    /// SSE4.2 and POPCNT: `GOAMD64=v2`.
    V2,
    /// AVX2, FMA, BMI1, BMI2 and LZCNT: `GOAMD64=v3`.
    V3,
}

/// Code that passed the check.
#[derive(Debug)]
pub(crate) struct Checked {
    pub items: Vec<Item>,
    pub level: Level,
    /// Whether an instruction uses a vector register.
    pub vectors: bool,
    /// How many FMA instructions it has.
    pub fused: usize,
    /// The bytes of frame it uses.
    pub frame: u32,
}

/// An operand: a general or a vector register, read (`r`) or written too
/// (`w`). `B` registers are bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Opnd {
    No,
    Gr,
    Gw,
    Br,
    Bw,
    Vr,
    Vw,
}

/// What an instruction does with a memory operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mem {
    /// There is no such form.
    No,
    /// Nothing: its address is computed, or ignored.
    Address,
    Load,
    /// Loads or stores 16 bytes or more and faults unless they are aligned.
    Aligned,
    Store,
    /// Loads and stores.
    Modify,
}

/// The operands of an instruction with a ModRM byte.
#[derive(Clone, Copy, Debug)]
struct Form {
    reg: Opnd,
    /// The register operand ModRM.rm names; `No` when it must be memory.
    rm: Opnd,
    mem: Mem,
    /// The register of VEX.vvvv.
    vvvv: Opnd,
    /// Bytes of immediate.
    imm: usize,
    level: Level,
    /// The vector length it is for: `Some(true)` for 256 bits.
    long: Option<bool>,
}

const fn form(reg: Opnd, rm: Opnd, mem: Mem) -> Form {
    Form { reg, rm, mem, vvvv: Opnd::No, imm: 0, level: Level::Sse2, long: None }
}

impl Form {
    const fn imm(mut self, n: usize) -> Form {
        self.imm = n;
        self
    }

    const fn level(mut self, level: Level) -> Form {
        self.level = level;
        self
    }

    const fn vvvv(mut self, v: Opnd) -> Form {
        self.vvvv = v;
        self
    }

    const fn long(mut self, long: bool) -> Form {
        self.long = Some(long);
        self
    }
}

/// What an instruction does to the upper halves of the `ymm` registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Upper {
    Keeps,
    Writes,
    Clears,
}

enum Flow {
    Next,
    Ret,
    /// To this many bytes after the end of the instruction.
    Jump { cond: u8, offset: i64 },
}

struct Inst {
    len: usize,
    /// Whether it is of 256 bits.
    long: bool,
    flow: Flow,
    level: Level,
    vectors: bool,
    upper: Upper,
    nop: bool,
    /// An FMA instruction: a fused multiplication.
    fma: bool,
    /// Its operand in the frame.
    frame: Option<Place>,
    /// What it is instead, when it names something outside the code.
    outside: Option<Item>,
}

/// Where an instruction has the displacement of an operand in the frame.
#[derive(Clone, Copy)]
struct Place {
    /// Of its ModRM byte, which the index byte and the displacement follow.
    modrm: usize,
    /// The bytes of the displacement: 0, 1 or 4.
    len: usize,
    offset: u32,
}

/// Checks `code` and turns it into items, or says why it cannot run in a Go
/// function. `outside` has the places that name something outside the code.
pub(crate) fn check(code: &[u8], rules: Rules, outside: &Outside) -> Result<Checked, String> {
    let mut insts: Vec<(usize, Inst)> = Vec::new();
    let mut at = 0;
    // Padding after the last instruction is not code (the last byte of that
    // one may look like it).
    while code[at..].iter().any(|&b| b != 0xcc) {
        let link = outside.links.range(at as u32..).next().map(|(&to, &link)| (to as usize - at, link));
        let inst = linked(&code[at..], link).map_or_else(|| decode(&code[at..], rules), Ok);
        let inst = inst.and_then(|i| if i.outside.is_none() && link.is_some_and(|(to, _)| to < i.len) { refuse("another instruction that names a symbol") } else { Ok(i) });
        let inst = inst.map_err(|why| {
            let shown: Vec<String> = code[at..].iter().take(15).map(|b| format!("{b:02x}")).collect();
            format!("{why} at {at:#x} ({})", shown.join(""))
        })?;
        let len = inst.len;
        insts.push((at, inst));
        at += len;
        let most = if rules.whole { MAX_WHOLE } else { MAX_INSTRUCTIONS };
        if insts.len() > most {
            return Err(format!("more than {most} instructions"));
        }
    }
    if insts.is_empty() {
        return Err("0 bytes of code".into());
    }
    while insts.len() > 1 && insts.last().is_some_and(|(_, i)| i.nop) {
        insts.pop();
    }
    let mut items = Vec::with_capacity(insts.len());
    let mut frame = 0;
    for (at, inst) in &insts {
        if let Some(item) = &inst.outside {
            items.push(item.clone());
            continue;
        }
        if let Some(mut p) = inst.frame {
            let rex = code[*at];
            let moves = p.modrm == 2 && matches!(rex, 0x48 | 0x4c) && matches!(code[at + 1], 0x89 | 0x8b);
            match outside.place(p.offset, if moves { 8 } else { 1 }, moves).map_err(|why| format!("{why} at {at:#x}"))? {
                Ok(slot) => {
                    let reg = code[at + 2] >> 3 & 7 | (rex & 4) << 1;
                    items.push(Item::Slot { load: code[at + 1] == 0x8b, reg, slot });
                    continue;
                }
                Err(offset) => p.offset = offset,
            }
            // Only 256-bit instructions access more than 16 bytes.
            let end = p.offset + if inst.long { 32 } else { 16 };
            if end > MAX_FRAME {
                return Err(format!("an access out of the frame at {at:#x}"));
            }
            frame = frame.max(end);
            let mut before = code[*at..at + p.modrm + 2].to_vec();
            before[p.modrm] = before[p.modrm] & 0x3f | 0x80;
            items.push(Item::Frame { before, offset: p.offset, after: code[at + p.modrm + 2 + p.len..at + inst.len].to_vec() });
            continue;
        }
        items.push(match inst.flow {
            Flow::Next => Item::Bytes(code[*at..at + inst.len].to_vec()),
            Flow::Ret => Item::Ret,
            Flow::Jump { cond, offset } => {
                let to = (at + inst.len) as i64 + offset;
                let target = usize::try_from(to).ok().and_then(|to| insts.binary_search_by_key(&to, |(at, _)| *at).ok());
                let Some(target) = target else { return Err(format!("a jump out of the code or between instructions at {at:#x}")) };
                Item::Jump { cond, target }
            }
        });
    }
    match items.last() {
        Some(Item::Ret | Item::Jump { cond: ALWAYS, .. }) => {}
        _ => return Err("the code runs past its end".into()),
    }
    if !items.contains(&Item::Ret) {
        return Err("the code never returns".into());
    }
    let uppers: Vec<Upper> = insts.iter().map(|(_, i)| i.upper).collect();
    if returns_with_uppers(&items, &uppers) {
        return Err("a return or a call without vzeroupper".into());
    }
    Ok(Checked {
        items,
        level: insts.iter().map(|(_, i)| i.level).max().unwrap_or(Level::Sse2),
        vectors: insts.iter().any(|(_, i)| i.vectors),
        fused: insts.iter().filter(|(_, i)| i.fma).count(),
        frame: frame.next_multiple_of(16),
    })
}

/// Whether a path from the start to a return leaves the upper halves of the
/// `ymm` registers in use.
fn returns_with_uppers(items: &[Item], uppers: &[Upper]) -> bool {
    // Visited with clean and with used upper halves.
    let mut seen = vec![[false; 2]; items.len()];
    let mut work = vec![(0usize, false)];
    while let Some((i, used)) = work.pop() {
        if i >= items.len() || std::mem::replace(&mut seen[i][usize::from(used)], true) {
            continue;
        }
        let used = match uppers[i] {
            Upper::Keeps => used,
            Upper::Writes => true,
            Upper::Clears => false,
        };
        match items[i] {
            Item::Ret | Item::Call(_) if used => return true,
            Item::Ret => {}
            Item::Bytes(_) | Item::Frame { .. } | Item::Call(_) | Item::Symbol { .. } | Item::Slot { .. } => work.push((i + 1, used)),
            Item::Jump { cond, target } => {
                work.push((target, used));
                if cond != ALWAYS {
                    work.push((i + 1, used));
                }
            }
        }
    }
    false
}

/// The instruction at the start of `code` when it is a call or loads an address
/// from the linker's table, where `link` names something so many bytes on.
fn linked(code: &[u8], link: Option<(usize, Link)>) -> Option<Inst> {
    let (len, outside) = match (code, link?) {
        ([0xe8, ..], (1, Link::Call(site))) => (5, Item::Call(site)),
        ([0xff, 0x15, ..], (2, Link::Call(site))) => (6, Item::Call(site)),
        (&[rex @ (0x48 | 0x4c), 0x8b, modrm, ..], (3, Link::Symbol(value))) if modrm & 0xc7 == 5 => {
            let reg = modrm >> 3 & 7 | (rex & 4) << 1;
            write_general(reg).ok()?;
            (7, Item::Symbol { reg, value })
        }
        _ => return None,
    };
    if code.len() < len {
        return None;
    }
    let outside = Some(outside);
    Some(Inst { len, long: false, flow: Flow::Next, level: Level::Sse2, vectors: false, upper: Upper::Keeps, nop: false, fma: false, frame: None, outside })
}

/// What the items do, for [`super::flow`].
pub(crate) fn steps(items: &[Item]) -> Vec<Step> {
    let step = |item: &Item| match item {
        Item::Bytes(b) => Step::Does(effect(b, None)),
        Item::Frame { before, offset, after } => Step::Does(effect(&[&before[..], &[0; 4], after].concat(), Some(*offset))),
        Item::Ret => Step::Ret,
        Item::Jump { cond, target } => Step::Jump { to: *target, or: *cond != ALWAYS, reads: 0 },
        Item::Call(site) => Step::Call(*site),
        Item::Symbol { reg, .. } => Step::Symbol { reg: *reg },
        Item::Slot { load, reg, slot } => Step::Slot { load: *load, reg: *reg, slot: *slot },
    };
    items.iter().map(step).collect()
}

/// What an instruction that [`check`] let through does; `frame` is where its
/// operand in the frame is.
fn effect(inst: &[u8], frame: Option<u32>) -> Effect {
    const AX: u32 = 1;
    const CX: u32 = 2;
    const DX: u32 = 4;
    let at = |i: usize| inst.get(i).copied().unwrap_or(0);
    let (mut i, mut pp, mut rex) = (0, 0, 0);
    while matches!(at(i), 0x66 | 0xf2 | 0xf3) {
        pp = at(i);
        i += 1;
    }
    if at(i) & 0xf0 == 0x40 {
        rex = at(i);
        i += 1;
    }
    let (mut map, mut vex, mut vvvv, mut long) = (0, false, 0, false);
    match at(i) {
        // With the bits of the prefix the other way around, as in REX.
        op @ (0xc4 | 0xc5) => {
            (vex, map) = (true, 1);
            let mut last = at(i + 1);
            rex = !last >> 5 & 4;
            if op == 0xc4 {
                map = last & 31;
                rex = !last >> 5 & 7;
                last = at(i + 2);
                rex |= last >> 4 & 8;
                i += 1;
            }
            (vvvv, long) = (!last >> 3 & 15, last & 4 != 0);
            pp = [0, 0x66, 0xf3, 0xf2][usize::from(last & 3)];
            i += 2;
        }
        0x0f => {
            map = match at(i + 1) {
                0x38 => 2,
                0x3a => 3,
                _ => 1,
            };
            i += if map == 1 { 1 } else { 2 };
        }
        _ => {}
    }
    let (op, modrm) = (at(i), at(i + 1));
    let wide = rex & 8 != 0;
    let group = modrm >> 3 & 7;
    let (reg, rm) = (1u32 << (group | (rex & 4) << 1), 1u32 << (modrm & 7 | (rex & 1) << 3));
    let v = 1u32 << vvvv;
    let register = modrm >> 6 == 3;
    let none = Effect::default();
    // Those without a ModRM byte.
    match (map, op) {
        (0, 0x00..=0x3f) if op & 7 >= 4 => {
            let writes = if op >= 0x38 { 0 } else { AX };
            return Effect { reads: AX, writes, made: Made::Of(AX), ..none };
        }
        (0, 0x90) => return none,
        (0, 0x98) => return Effect { reads: AX, writes: AX, ..none },
        (0, 0x99) => return Effect { reads: AX, writes: DX, ..none },
        (0, 0xa8 | 0xa9) => return Effect { reads: AX, ..none },
        (0, 0xb0..=0xbf) => return Effect { writes: 1 << (op & 7 | (rex & 1) << 3), ..none },
        (1, 0x77) if vex => return none,
        (1, 0xc8..=0xcf) => {
            let r = 1 << (op & 7 | (rex & 1) << 3);
            return Effect { reads: r, writes: r, ..none };
        }
        _ => {}
    }
    if frame.is_some() {
        return memory(inst, (map, op, pp, vex), (wide, long, group), (reg, v), None, None, frame);
    }
    if !register {
        // The registers of the address.
        let mut from = rm;
        let mut disp = i + 2;
        let mut base = Some(modrm & 7 | (rex & 1) << 3);
        if modrm & 7 == 4 {
            let sib = at(i + 2);
            disp += 1;
            let index = sib >> 3 & 7 | (rex & 2) << 2;
            base = (index == 4).then_some(sib & 7 | (rex & 1) << 3);
            from = if sib & 7 == 5 && modrm >> 6 == 0 { 0 } else { 1 << (sib & 7 | (rex & 1) << 3) };
            from |= if index == 4 { 0 } else { 1 << index };
        }
        let offset = match modrm >> 6 {
            0 => 0,
            1 => i64::from(at(disp) as i8),
            _ => i64::from(i32::from_le_bytes([at(disp), at(disp + 1), at(disp + 2), at(disp + 3)])),
        };
        let base = base.filter(|_| from != 0).map(|b| (b, offset));
        return memory(inst, (map, op, pp, vex), (wide, long, group), (reg, v), Some(from), base, None);
    }
    // Between registers.
    let same = reg == rm;
    let made = |reads: u32, writes: u32, made: Made| Effect { reads, writes, made, ..none };
    match (map, op) {
        // XOR and SUB of a register with itself, and SBB, which makes the carry.
        (0, 0x18..=0x1b | 0x28..=0x2b | 0x30..=0x33) if same => made(0, reg, Made::Number),
        (0, 0x38..=0x3b | 0x84 | 0x85) => made(reg | rm, 0, Made::Number),
        (0, 0x00..=0x3f) => made(reg | rm, if op & 2 == 0 { rm } else { reg }, Made::Of(reg | rm)),
        (0, 0x89) => Effect { copies: wide, ..made(reg, rm, if wide { Made::Of(reg) } else { Made::Number }) },
        (0, 0x8b) => Effect { copies: wide, ..made(rm, reg, if wide { Made::Of(rm) } else { Made::Number }) },
        (0, 0x88) => made(reg, rm, Made::Number),
        (0, 0x8a | 0x63 | 0x69 | 0x6b) => made(rm, reg, Made::Number),
        (0, 0x80 | 0x81 | 0x83) => made(rm, if group == 7 { 0 } else { rm }, Made::Of(rm)),
        (0, 0xd2 | 0xd3) => made(rm | CX, rm, Made::Number),
        (0, 0xc0 | 0xc1 | 0xd0 | 0xd1) => made(rm, rm, Made::Number),
        (0, 0xc6 | 0xc7) => made(0, rm, Made::Number),
        (0, 0xf6 | 0xf7) => match group {
            0 | 1 => made(rm, 0, Made::Number),
            2 | 3 => made(rm, rm, Made::Number),
            4 | 5 => made(rm | AX, AX | DX, Made::Number),
            _ => made(rm | AX | DX, AX | DX, Made::Number),
        },
        (0, 0xfe | 0xff) => made(rm, rm, Made::Of(rm)),
        _ => {
            let (source, target) = kinds(map, op, pp);
            combine(inst, (map, op, vex), source, target, (reg, rm, v))
        }
    }
}

/// Which file of registers a field of an instruction names.
#[derive(Clone, Copy, PartialEq, Eq)]
enum File {
    None,
    General,
    Vector,
}

/// Whether ModRM.reg and ModRM.rm name general or vector registers, of the
/// instructions that have two bytes of opcode or more.
fn kinds(map: u8, op: u8, pp: u8) -> (File, File) {
    use File::{General, None, Vector};
    match (map, op) {
        (1, 0x2a | 0x6e | 0xc4) => (Vector, General),
        (1, 0x7e) if pp != 0xf3 => (Vector, General),
        (1, 0x2c | 0x2d | 0x50 | 0xc5 | 0xd7) => (General, Vector),
        (1, 0x40..=0x4f | 0xa3..=0xb9 | 0xbb..=0xbf) => (General, General),
        (1, 0x1f | 0x90..=0x9f | 0xba) => (None, General),
        (1, 0x71..=0x73) => (None, Vector),
        (2, 0xf3) => (None, General),
        (2, 0xf0..=0xff) | (3, 0xf0) => (General, General),
        (3, 0x14..=0x17 | 0x20 | 0x22) => (Vector, General),
        _ => (Vector, Vector),
    }
}

/// [`effect`] of the instructions between registers that [`kinds`] knows.
fn combine(inst: &[u8], (map, op, vex): (u8, u8, bool), first: File, second: File, (reg, rm, v): (u32, u32, u32)) -> Effect {
    const CX: u32 = 2;
    const DX: u32 = 4;
    let none = Effect::default();
    let last = inst.last().copied().unwrap_or(0);
    match (first, second) {
        (File::General, File::General) => match (map, op) {
            (1, 0x40..=0x4f) => Effect { reads: reg | rm, writes: reg, made: Made::Of(reg | rm), chooses: true, ..none },
            (1, 0xa3) => Effect { reads: reg | rm, ..none },
            (1, 0xa4 | 0xac) => Effect { reads: reg | rm, writes: rm, ..none },
            (1, 0xa5 | 0xad) => Effect { reads: reg | rm | CX, writes: rm, ..none },
            (1, 0xaf) => Effect { reads: reg | rm, writes: reg, ..none },
            // MULX; ANDN, BZHI, PEXT, PDEP, the shifts.
            (2, 0xf6) => Effect { reads: rm | DX, writes: reg | v, ..none },
            (2, 0xf2) => Effect { reads: rm | v, writes: reg, made: Made::Of(rm | v), ..none },
            (2, _) => Effect { reads: rm | v, writes: reg, ..none },
            _ => Effect { reads: rm, writes: reg, ..none },
        },
        (File::None, File::General) => match (map, op) {
            (1, 0x90..=0x9f) => Effect { writes: rm, ..none },
            (1, 0x1f) => none,
            (1, _) => Effect { reads: rm, writes: rm, ..none },
            _ => Effect { reads: rm, writes: v, ..none }, // BLSR and the like.
        },
        (File::General, File::Vector) => Effect { vreads: rm, writes: reg, made: Made::Bits, ..none },
        (File::Vector, File::General) if map == 1 && op == 0x7e || map == 3 && op < 0x18 => Effect { vreads: reg, writes: rm, made: Made::Bits, ..none },
        (File::Vector, File::General) => Effect { reads: rm, vreads: if vex && v != 1 { v } else { 0 }, vwrites: reg, ..none },
        _ => {
            let (two, target) = (if vex && v != 1 { v } else { 0 }, if first == File::None { if vex { v } else { rm } } else { reg });
            let reads = match (map, op) {
                (1, 0x71..=0x73) => return Effect { vreads: rm, vwrites: target, ..none },
                // UCOMISS, COMISS; PTEST: the flags.
                (1, 0x2e | 0x2f) | (2, 0x0e | 0x0f | 0x17) => return Effect { vreads: reg | rm, ..none },
                // A move to ModRM.rm.
                (1, 0x11 | 0x13 | 0x17 | 0x29 | 0x7f | 0xd6) | (3, 0x19 | 0x39) => return Effect { vreads: reg | two, vwrites: rm, ..none },
                // The one that blends by XMM0, and by one its last byte names.
                (2, 0x10 | 0x14 | 0x15) if !vex => rm | 1,
                (3, 0x4a..=0x4c) if vex => rm | v | 1 << (last >> 4),
                // Nothing of a register compared with or taken from itself.
                _ if (if vex { v } else { reg }) == rm && matches!((map, op), (1, 0x55 | 0x57 | 0x5c | 0x74..=0x76 | 0xdf | 0xef | 0xf8..=0xfb) | (2, 0x29)) => 0,
                _ => rm | two,
            };
            Effect { vreads: reads, vwrites: target, ..none }
        }
    }
}

/// [`effect`] of an instruction with an operand in memory or in the frame.
#[allow(clippy::too_many_arguments)]
fn memory(
    inst: &[u8],
    (map, op, pp, vex): (u8, u8, u8, bool),
    (wide, long, group): (bool, bool, u8),
    (reg, v): (u32, u32),
    address: Option<u32>,
    base: Option<(u8, i64)>,
    frame: Option<u32>,
) -> Effect {
    const AX: u32 = 1;
    const CX: u32 = 2;
    const DX: u32 = 4;
    let from = address.unwrap_or(0);
    // LEA computes its address, and NOP ignores it.
    if map == 0 && op == 0x8d {
        return Effect { reads: from, writes: reg, made: Made::Of(from), ..Effect::default() };
    }
    if map == 1 && op == 0x1f {
        return Effect::default();
    }
    let word = if wide { 8 } else if pp == 0x66 { 2 } else { 4 };
    let place = |size: u32| frame.map(|offset| Bytes { offset, size });
    let at = |size: u32| base.map(|(b, offset)| (b, offset, size));
    let load = |size: u32, e: Effect| Effect { loads: true, reads: e.reads | from, address, frame: place(size), ..e };
    let store = |size: u32, e: Effect| Effect { stores: true, reads: e.reads | from, address, frame: place(size), to: at(size), ..e };
    let none = Effect::default();
    let small = map == 0 && op & 1 == 0;
    let size = if small { 1 } else { word };
    // What is loaded whole may be a pointer.
    let of = |regs: u32| if size == 8 { Made::Of(regs) } else { Made::Number };
    if map == 0 {
        return match op {
            0x38..=0x3b | 0x84 | 0x85 => load(size, Effect { reads: reg, ..none }),
            0x00..=0x3f if op & 2 == 0 => store(size, Effect { loads: true, reads: reg, made: of(reg), ..none }),
            0x00..=0x3f => load(size, Effect { reads: reg, writes: reg, made: of(reg), ..none }),
            0x63 => load(4, Effect { writes: reg, ..none }),
            0x69 | 0x6b => load(word, Effect { writes: reg, ..none }),
            0x80 | 0x81 | 0x83 if group == 7 => load(size, none),
            0x80 | 0x81 | 0x83 => store(size, Effect { loads: true, made: of(0), ..none }),
            0x88 | 0x89 => store(size, Effect { reads: reg, made: of(reg), ..none }),
            0x8a | 0x8b => load(size, Effect { writes: reg, made: of(0), ..none }),
            0xc6 | 0xc7 => store(size, none),
            0xd2 | 0xd3 => store(size, Effect { loads: true, reads: CX, ..none }),
            0xf6 | 0xf7 => match group {
                0 | 1 => load(size, none),
                2 | 3 => store(size, Effect { loads: true, ..none }),
                4 | 5 => load(size, Effect { reads: AX, writes: AX | DX, ..none }),
                _ => load(size, Effect { reads: AX | DX, writes: AX | DX, ..none }),
            },
            _ => store(size, Effect { loads: true, made: of(0), ..none }),
        };
    }
    // Those with a prefix for one float that have more than that: MOVDQU,
    // PSHUFHW, MOVSHDUP, CVTPD2DQ and the like.
    let packed = map == 1 && (matches!(op, 0x6f | 0x7f | 0x70 | 0xe6 | 0x16) || op == 0x12 && pp == 0xf3);
    let scalar = match pp {
        0xf3 if map == 1 && op == 0x7e => 8,
        0xf3 if !packed => 4,
        0xf2 if !packed => 8,
        _ => if long { 32 } else { 16 },
    };
    let two = if vex && v != 1 { v } else { 0 };
    match kinds(map, op, pp) {
        (File::General, File::General) => match (map, op) {
            (1, 0x40..=0x4f) => load(word, Effect { reads: reg, writes: reg, made: of(reg), ..none }),
            (1, 0xa4 | 0xac) => store(word, Effect { loads: true, reads: reg, ..none }),
            (1, 0xa5 | 0xad) => store(word, Effect { loads: true, reads: reg | CX, ..none }),
            (1, 0xaf) => load(word, Effect { reads: reg, writes: reg, ..none }),
            (1, 0xb6 | 0xbe) => load(1, Effect { writes: reg, ..none }),
            (1, 0xb7 | 0xbf) => load(2, Effect { writes: reg, ..none }),
            (2, 0xf6) => load(word, Effect { reads: DX, writes: reg | v, ..none }),
            (2, _) => load(word, Effect { reads: v, writes: reg, ..none }),
            _ => load(word, Effect { writes: reg, ..none }),
        },
        (File::None, File::General) => match (map, op) {
            (1, 0x90..=0x9f) => store(1, none),
            (1, _) => load(word, none), // BT.
            _ => load(word, Effect { writes: v, ..none }),
        },
        (File::General, _) => load(scalar, Effect { writes: reg, ..none }),
        (_, File::General) if map == 1 && op == 0x7e || map == 3 && op < 0x18 => store(if map == 3 { 4.max(word) } else { word }, Effect { vreads: reg, made: Made::Bits, ..none }),
        (_, File::General) => load(word, Effect { vreads: two, vwrites: reg, ..none }),
        _ => match (map, op) {
            (1, 0x11) => store(scalar, Effect { vreads: reg, made: Made::Bits, ..none }),
            (1, 0x13 | 0x17 | 0xd6) => store(8, Effect { vreads: reg, made: Made::Bits, ..none }),
            (1, 0x29 | 0x7f) | (3, 0x19 | 0x39) => store(if long && map == 1 { 32 } else { 16 }, Effect { vreads: reg, made: Made::Bits, ..none }),
            (1, 0x2e | 0x2f) | (2, 0x0e | 0x0f | 0x17) => load(if map != 1 { scalar } else if pp == 0 { 4 } else { 8 }, Effect { vreads: reg, ..none }),
            (2, 0x10 | 0x14 | 0x15) if !vex => load(16, Effect { vreads: 1, vwrites: reg, ..none }),
            (3, 0x4a..=0x4c) if vex => load(scalar, Effect { vreads: v | 1 << (inst.last().copied().unwrap_or(0) >> 4), vwrites: reg, ..none }),
            _ => load(scalar, Effect { vreads: two, vwrites: reg, ..none }),
        },
    }
}

fn refuse<T>(what: &str) -> Result<T, String> {
    Err(what.to_string())
}

const UNKNOWN: &str = "an unknown instruction";

/// The bytes of one instruction, read in order.
struct Cursor<'a> {
    code: &'a [u8],
    at: usize,
}

impl Cursor<'_> {
    fn next(&mut self) -> Result<u8, String> {
        // No instruction is longer than 15 bytes.
        let b = self.code.get(self.at).filter(|_| self.at < 15).ok_or("a truncated instruction")?;
        self.at += 1;
        Ok(*b)
    }

    fn skip(&mut self, n: usize) -> Result<(), String> {
        for _ in 0..n {
            self.next()?;
        }
        Ok(())
    }

    fn signed(&mut self, n: usize) -> Result<i64, String> {
        if n == 0 {
            return Ok(0);
        }
        let mut v = 0i64;
        for i in 0..n {
            v |= i64::from(self.next()?) << (8 * i);
        }
        let shift = 64 - 8 * n;
        Ok((v << shift) >> shift)
    }
}

/// The prefixes of an instruction: REX or its VEX equivalent, and the one
/// that selects an encoding (0x66, 0xf2, 0xf3 or 0 for none).
#[derive(Clone, Copy, Default)]
struct Prefix {
    /// Whether there is a REX prefix.
    rex: bool,
    w: bool,
    r: bool,
    x: bool,
    b: bool,
    pp: u8,
}

/// A write of general register `r`.
fn write_general(r: u8) -> Result<(), String> {
    match r {
        4 => refuse("writes rsp"),
        5 => refuse("writes rbp"),
        14 | 15 => Err(format!("writes r{r}")),
        _ => Ok(()),
    }
}

/// Checks register `r` as an operand.
fn operand(opnd: Opnd, r: u8, rex: bool) -> Result<(), String> {
    match opnd {
        Opnd::No => refuse(UNKNOWN),
        // Without REX these are ah, ch, dh and bh.
        Opnd::Br | Opnd::Bw if !rex && (4..8).contains(&r) => refuse("a high byte register"),
        Opnd::Gw | Opnd::Bw => write_general(r),
        Opnd::Vw if r == 15 => refuse("writes xmm15"),
        Opnd::Vr if r == 15 => refuse("reads xmm15"),
        // They lead to the goroutine and to other frames.
        Opnd::Gr | Opnd::Br if matches!(r, 4 | 5 | 14 | 15) => refuse("reads a register Go reserves"),
        Opnd::Gr | Opnd::Br | Opnd::Vr | Opnd::Vw => Ok(()),
    }
}

/// Reads the ModRM byte and what follows it, and checks the operands against
/// `form`. Says where an operand in the frame is.
fn operands(c: &mut Cursor, p: Prefix, form: Form, rules: Rules) -> Result<Option<Place>, String> {
    let at = c.at;
    let modrm = c.next()?;
    let (mode, reg, rm) = (modrm >> 6, (modrm >> 3 & 7) | u8::from(p.r) << 3, modrm & 7);
    if form.reg != Opnd::No {
        operand(form.reg, reg, p.rex)?;
    }
    if mode == 3 {
        operand(form.rm, rm | u8::from(p.b) << 3, p.rex)?;
        c.skip(form.imm)?;
        return Ok(None);
    }
    match form.mem {
        Mem::No => return refuse(UNKNOWN),
        Mem::Aligned => return refuse("an aligned memory operand"),
        Mem::Store | Mem::Modify if !rules.stores && !(rules.whole && in_frame(c, p, mode, rm)) => return refuse("a store"),
        Mem::Address | Mem::Load | Mem::Store | Mem::Modify => {}
    }
    let mut disp = [0, 1, 4][usize::from(mode)];
    let mut base = Some(rm | u8::from(p.b) << 3);
    if rm == 4 {
        let sib = c.next()?;
        let index = (sib >> 3 & 7) | u8::from(p.x) << 3;
        // 4 is no index.
        if matches!(index, 5 | 14 | 15) {
            return refuse("addresses through a register Go reserves");
        }
        base = Some((sib & 7) | u8::from(p.b) << 3);
        if rules.whole && base == Some(4) && index == 4 && form.mem != Mem::Address {
            let offset = c.signed(disp)?;
            let Ok(offset) = u32::try_from(offset) else { return refuse("an access out of the frame") };
            if offset > MAX_FRAME {
                return refuse("an access out of the frame");
            }
            c.skip(form.imm)?;
            return Ok(Some(Place { modrm: at, len: disp, offset }));
        }
        if sib & 7 == 5 && mode == 0 {
            base = None;
            disp = 4;
        }
    } else if rm == 5 && mode == 0 {
        return refuse("a rip-relative address");
    }
    match base {
        None if form.mem != Mem::Address => return refuse("an absolute address"),
        Some(4) => return refuse("addresses the stack"),
        Some(5 | 14 | 15) => return refuse("addresses through a register Go reserves"),
        _ => {}
    }
    c.skip(disp)?;
    c.skip(form.imm)?;
    Ok(None)
}

/// Whether the memory operand that starts here, after its ModRM byte, is at a
/// constant distance from `rsp`.
fn in_frame(c: &Cursor, p: Prefix, mode: u8, rm: u8) -> bool {
    mode < 3 && rm == 4 && !p.b && !p.x && c.code.get(c.at).is_some_and(|sib| sib & 0x3f == 0x24)
}

fn decode(code: &[u8], rules: Rules) -> Result<Inst, String> {
    let mut c = Cursor { code, at: 0 };
    let mut p = Prefix::default();
    let mut op = c.next()?;
    loop {
        match op {
            0x66 | 0xf2 | 0xf3 if p.pp == 0 => p.pp = op,
            0x66 | 0xf2 | 0xf3 => return refuse(UNKNOWN),
            0xf0 => return refuse("a lock prefix"),
            0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 => return refuse("a segment prefix"),
            0x67 => return refuse("an address size prefix"),
            _ => break,
        }
        op = c.next()?;
    }
    if op & 0xf0 == 0x40 {
        (p.rex, p.w, p.r, p.x, p.b) = (true, op & 8 != 0, op & 4 != 0, op & 2 != 0, op & 1 != 0);
        op = c.next()?;
    }
    if matches!(op, 0xc4 | 0xc5) {
        if p.rex || p.pp != 0 {
            return refuse(UNKNOWN);
        }
        return vex(c, op == 0xc4, rules);
    }
    if op == 0x62 {
        return refuse("an EVEX instruction");
    }
    let plain = |c: Cursor, form: Form| Inst {
        len: c.at,
        flow: Flow::Next,
        level: form.level,
        vectors: [form.reg, form.rm].iter().any(|o| matches!(o, Opnd::Vr | Opnd::Vw)),
        upper: Upper::Keeps,
        nop: false,
        fma: false,
        long: false,
        frame: None,
        outside: None,
    };
    let flow = |c: Cursor, flow: Flow| Inst { flow, vectors: false, level: Level::Sse2, ..plain(c, form(Opnd::No, Opnd::No, Mem::No)) };
    if op != 0x0f {
        return match op {
            0xc3 if p.pp == 0 && !p.rex => Ok(flow(c, Flow::Ret)),
            0x70..=0x7f if p.pp == 0 => {
                let offset = c.signed(1)?;
                Ok(flow(c, Flow::Jump { cond: op & 15, offset }))
            }
            0xeb | 0xe9 if p.pp == 0 => {
                let offset = c.signed(if op == 0xeb { 1 } else { 4 })?;
                Ok(flow(c, Flow::Jump { cond: ALWAYS, offset }))
            }
            0x90 if p.pp != 0xf3 && !p.b => Ok(Inst { nop: true, ..flow(c, Flow::Next) }),
            _ => {
                let (form, frame) = one_byte(op, &mut c, p, rules)?;
                Ok(Inst { frame, ..plain(c, form) })
            }
        };
    }
    let op = c.next()?;
    if let 0x80..=0x8f = op
        && p.pp == 0
    {
        let offset = c.signed(4)?;
        return Ok(flow(c, Flow::Jump { cond: op & 15, offset }));
    }
    let form = match op {
        0x38 => {
            let op = c.next()?;
            map_0f38(op, p.pp)
        }
        0x3a => {
            let op = c.next()?;
            map_0f3a(op, p.pp)
        }
        0xc8..=0xcf if p.pp == 0 => {
            write_general((op & 7) | u8::from(p.b) << 3)?;
            return Ok(flow(c, Flow::Next));
        }
        _ => two_byte(op, &c, p)?,
    };
    let Some(form) = form else { return refuse(UNKNOWN) };
    let frame = operands(&mut c, p, form, rules)?;
    let nop = op == 0x1f;
    Ok(Inst { nop, frame, ..plain(c, form) })
}

/// The instructions of one opcode byte, but the jumps and `ret`. Reads the
/// operands.
fn one_byte(op: u8, c: &mut Cursor, p: Prefix, rules: Rules) -> Result<(Form, Option<Place>), String> {
    use Mem::{Address, Load, Modify, Store};
    use Opnd::{Br, Bw, Gr, Gw, No};
    if matches!(p.pp, 0xf2 | 0xf3) {
        return refuse("a repeat prefix");
    }
    // An immediate of the operand size, at most 4 bytes. REX.W makes the
    // operand 64 bits whatever 0x66 says, and its immediate 4 bytes.
    let z = if p.pp == 0x66 && !p.w { 2 } else { 4 };
    let group = c.code.get(c.at).map_or(0, |modrm| modrm >> 3 & 7);
    let form = match op {
        // ADD, OR, ADC, SBB, AND, SUB, XOR, CMP.
        0x00..=0x3f => {
            let cmp = op >= 0x38;
            match op & 7 {
                0 => form(Br, if cmp { Br } else { Bw }, if cmp { Load } else { Modify }),
                1 => form(Gr, if cmp { Gr } else { Gw }, if cmp { Load } else { Modify }),
                2 => form(if cmp { Br } else { Bw }, Br, Load),
                3 => form(if cmp { Gr } else { Gw }, Gr, Load),
                4 => {
                    c.skip(1)?;
                    return Ok((form(No, No, Mem::No), None));
                }
                5 => {
                    c.skip(z)?;
                    return Ok((form(No, No, Mem::No), None));
                }
                _ => return refuse(UNKNOWN),
            }
        }
        0x50..=0x5f | 0x68 | 0x6a => return refuse("a push or a pop"),
        0x63 => form(Gw, Gr, Load),
        0x69 => form(Gw, Gr, Load).imm(z),
        0x6b => form(Gw, Gr, Load).imm(1),
        0x80 | 0x81 | 0x83 => {
            let (read, written) = if op == 0x80 { (Br, Bw) } else { (Gr, Gw) };
            let form = if group == 7 { form(No, read, Load) } else { form(No, written, Modify) };
            form.imm(if op == 0x81 { z } else { 1 })
        }
        0x84 => form(Br, Br, Load),
        0x85 => form(Gr, Gr, Load),
        0x88 => form(Br, Bw, Store),
        0x89 => form(Gr, Gw, Store),
        0x8a => form(Bw, Br, Load),
        0x8b => form(Gw, Gr, Load),
        0x8d => form(Gw, No, Address),
        // CDQE and the like write rax, CQO and the like rdx.
        0x98 | 0x99 => return Ok((form(No, No, Mem::No), None)),
        0xa8 | 0xa9 => {
            c.skip(if op == 0xa8 { 1 } else { z })?;
            return Ok((form(No, No, Mem::No), None));
        }
        0xb0..=0xbf => {
            let r = (op & 7) | u8::from(p.b) << 3;
            operand(if op < 0xb8 { Bw } else { Gw }, r, p.rex)?;
            c.skip(match op {
                ..0xb8 => 1,
                _ if p.w => 8,
                _ => z,
            })?;
            return Ok((form(No, No, Mem::No), None));
        }
        // ROL, ROR, SHL, SHR, SAR.
        0xc0 | 0xc1 | 0xd0..=0xd3 => {
            if matches!(group, 2 | 3 | 6) {
                return refuse(UNKNOWN);
            }
            let rm = if op & 1 == 0 { Bw } else { Gw };
            form(No, rm, Modify).imm(usize::from(op < 0xd0))
        }
        0xc6 | 0xc7 if group == 0 => form(No, if op == 0xc6 { Bw } else { Gw }, Store).imm(if op == 0xc6 { 1 } else { z }),
        // TEST, NOT, NEG, MUL, IMUL: the last two write rax and rdx.
        0xf6 | 0xf7 => {
            let (read, written) = if op == 0xf6 { (Br, Bw) } else { (Gr, Gw) };
            match group {
                0 => form(No, read, Load).imm(if op == 0xf6 { 1 } else { z }),
                2 | 3 => form(No, written, Modify),
                4 | 5 => form(No, read, Load),
                // DIV and IDIV, which read and write rax and rdx.
                6 | 7 if rules.divides => form(No, read, Load),
                6 | 7 => return refuse("a division"),
                _ => return refuse(UNKNOWN),
            }
        }
        0xfe | 0xff if group < 2 => form(No, if op == 0xfe { Bw } else { Gw }, Modify),
        0xff => {
            return refuse(match group {
                2 | 3 => "an indirect call",
                4 | 5 => "an indirect jump",
                _ => "a push or a pop",
            });
        }
        0xe8 => return refuse("a call"),
        0xc2 | 0xca | 0xcb | 0xcf => return refuse("a return that is not `ret`"),
        0xcc | 0xcd | 0xce | 0xf1 => return refuse("an interrupt"),
        0xf4 | 0xfa | 0xfb | 0x6c..=0x6f | 0xe4..=0xe7 | 0xec..=0xef => return refuse("a system instruction"),
        _ => return refuse(UNKNOWN),
    };
    let frame = operands(c, p, form, rules)?;
    Ok((form, frame))
}

/// The instructions of `0f` and one opcode byte.
fn two_byte(op: u8, c: &Cursor, p: Prefix) -> Result<Option<Form>, String> {
    use Mem::{Address, Aligned, Load, Modify, Store};
    use Opnd::{Br, Bw, Gr, Gw, No, Vr, Vw};
    let pp = p.pp;
    let group = c.code.get(c.at).map_or(0, |modrm| modrm >> 3 & 7);
    let scalar = matches!(pp, 0xf2 | 0xf3);
    Ok(Some(match op {
        0x05 | 0x07 | 0x34 | 0x35 => return refuse("a system call"),
        0x00..=0x02 | 0x06 | 0x08 | 0x09 | 0x20..=0x23 | 0x30..=0x33 | 0xa2 => return refuse("a system instruction"),
        0x0b | 0xb9 | 0xff => return refuse("an undefined instruction"),
        // MOVUPS, MOVUPD, MOVSS, MOVSD.
        0x10 => form(Vw, Vr, Load),
        0x11 => form(Vr, Vw, Store),
        // MOVLPS, MOVHLPS, MOVLPD, MOVHPS, MOVLHPS, MOVHPD; MOVDDUP, MOVSLDUP, MOVSHDUP.
        0x12 | 0x16 if pp == 0 => form(Vw, Vr, Load),
        0x12 | 0x16 if pp == 0x66 => form(Vw, No, Load),
        0x12 if pp == 0xf2 => form(Vw, Vr, Load).level(Level::Sse41),
        0x12 | 0x16 if pp == 0xf3 => form(Vw, Vr, Aligned).level(Level::Sse41),
        0x13 | 0x17 if !scalar => form(Vr, No, Store),
        0x14 | 0x15 if !scalar => form(Vw, Vr, Aligned),
        0x1f if !scalar && group == 0 => form(No, Gr, Address),
        // MOVAPS, MOVAPD.
        0x28 if !scalar => form(Vw, Vr, Aligned),
        0x29 if !scalar => form(Vr, Vw, Aligned),
        // CVTSI2SS, CVTSI2SD, and back.
        0x2a if scalar => form(Vw, Gr, Load),
        0x2c | 0x2d if scalar => form(Gw, Vr, Load),
        0x2e | 0x2f if !scalar => form(Vr, Vr, Load),
        0x40..=0x4f if pp != 0xf2 && pp != 0xf3 => form(Gw, Gr, Load),
        0x50 if !scalar => form(Gw, Vr, Mem::No),
        // SQRT, ADD, MUL, SUB, MIN, DIV, MAX; the conversions between floats.
        0x51 | 0x58..=0x5a | 0x5c..=0x5f => form(Vw, Vr, if scalar || op == 0x5a && pp == 0 { Load } else { Aligned }),
        0x54..=0x57 if !scalar => form(Vw, Vr, Aligned),
        0x5b if pp != 0xf2 => form(Vw, Vr, Aligned),
        0x60..=0x6d if pp == 0x66 => form(Vw, Vr, Aligned),
        0x6e if pp == 0x66 => form(Vw, Gr, Load),
        0x6f if pp == 0x66 => form(Vw, Vr, Aligned),
        0x6f if pp == 0xf3 => form(Vw, Vr, Load),
        0x70 if pp != 0 => form(Vw, Vr, Aligned).imm(1),
        0x71 | 0x72 if pp == 0x66 && matches!(group, 2 | 4 | 6) => form(No, Vw, Mem::No).imm(1),
        0x73 if pp == 0x66 && matches!(group, 2 | 3 | 6 | 7) => form(No, Vw, Mem::No).imm(1),
        0x74..=0x76 if pp == 0x66 => form(Vw, Vr, Aligned),
        0x7e if pp == 0x66 => form(Vr, Gw, Store),
        0x7e if pp == 0xf3 => form(Vw, Vr, Load),
        0x7f if pp == 0x66 => form(Vr, Vw, Aligned),
        0x7f if pp == 0xf3 => form(Vr, Vw, Store),
        0x90..=0x9f if pp == 0 => form(No, Bw, Store),
        // BT: the memory form reads beyond its operand.
        0xa3 if !scalar => form(Gr, Gr, Mem::No),
        0xa4 | 0xac if !scalar => form(Gr, Gw, Modify).imm(1),
        0xa5 | 0xad if !scalar => form(Gr, Gw, Modify),
        0xaf if !scalar => form(Gw, Gr, Load),
        0xb6 | 0xbe if !scalar => form(Gw, Br, Load),
        0xb7 | 0xbf if !scalar => form(Gw, Gr, Load),
        0xb8 if pp == 0xf3 => form(Gw, Gr, Load).level(Level::V2),
        0xba if !scalar && group == 4 => form(No, Gr, Load).imm(1),
        0xba if !scalar && group > 4 => form(No, Gw, Mem::No).imm(1),
        // BSF, BSR; TZCNT, LZCNT. Processors without BMI1 run TZCNT as BSF,
        // which counts the same but for 0. Forge, which is not told of BMI1
        // here, writes it only where it knows that the value is not 0.
        0xbc | 0xbd if !scalar => form(Gw, Gr, Load),
        0xbc if pp == 0xf3 => form(Gw, Gr, Load),
        0xbd if pp == 0xf3 => form(Gw, Gr, Load).level(Level::V3),
        0xc2 => form(Vw, Vr, if scalar { Load } else { Aligned }).imm(1),
        0xc4 if pp == 0x66 => form(Vw, Gr, Load).imm(1),
        0xc5 if pp == 0x66 => form(Gw, Vr, Mem::No).imm(1),
        0xc6 if !scalar => form(Vw, Vr, Aligned).imm(1),
        // MOVQ; PMOVMSKB.
        0xd6 if pp == 0x66 => form(Vr, Vw, Store),
        0xd7 if pp == 0x66 => form(Gw, Vr, Mem::No),
        0xe6 if pp != 0 => form(Vw, Vr, if pp == 0xf3 { Load } else { Aligned }),
        0xe7 => return refuse("a non-temporal store"),
        0xf7 => return refuse("a masked store"),
        0xd1..=0xd5 | 0xd8..=0xe5 | 0xe8..=0xef | 0xf1..=0xf6 | 0xf8..=0xfe if pp == 0x66 => form(Vw, Vr, Aligned),
        _ => return Ok(None),
    }))
}

/// The instructions of `0f 38`.
fn map_0f38(op: u8, pp: u8) -> Option<Form> {
    use Mem::{Aligned, Load};
    use Opnd::{Vr, Vw};
    if pp != 0x66 {
        return None;
    }
    Some(match op {
        // SSSE3; the blends by xmm0; PTEST; PABS; PMULDQ, PCMPEQQ, PACKUSDW.
        0x00..=0x0b | 0x10 | 0x14 | 0x15 | 0x1c..=0x1e | 0x28 | 0x29 | 0x2b => form(Vw, Vr, Aligned).level(Level::Sse41),
        0x17 => form(Vr, Vr, Aligned).level(Level::Sse41),
        // PMOVSX, PMOVZX: their memory operands are shorter.
        0x20..=0x25 | 0x30..=0x35 => form(Vw, Vr, Load).level(Level::Sse41),
        0x37 => form(Vw, Vr, Aligned).level(Level::V2),
        0x38..=0x41 => form(Vw, Vr, Aligned).level(Level::Sse41),
        _ => return None,
    })
}

/// The instructions of `0f 3a`.
fn map_0f3a(op: u8, pp: u8) -> Option<Form> {
    use Mem::{Aligned, Load, Store};
    use Opnd::{Gr, Gw, Vr, Vw};
    if pp != 0x66 {
        return None;
    }
    let form = match op {
        0x08 | 0x09 | 0x0c..=0x0f => form(Vw, Vr, Aligned),
        0x0a | 0x0b | 0x21 => form(Vw, Vr, Load),
        0x14..=0x17 => form(Vr, Gw, Store),
        0x20 | 0x22 => form(Vw, Gr, Load),
        _ => return None,
    };
    Some(form.imm(1).level(Level::Sse41))
}

/// An instruction with a VEX prefix: AVX, AVX2, FMA, BMI1 and BMI2.
fn vex(mut c: Cursor, three: bool, rules: Rules) -> Result<Inst, String> {
    let mut p = Prefix { rex: true, ..Prefix::default() };
    let first = c.next()?;
    p.r = first & 0x80 == 0;
    let mut map = 1;
    let mut last = first;
    if three {
        p.x = first & 0x40 == 0;
        p.b = first & 0x20 == 0;
        map = first & 0x1f;
        last = c.next()?;
        p.w = last & 0x80 != 0;
    }
    let (vvvv, long) = (!last >> 3 & 15, last & 4 != 0);
    p.pp = [0, 0x66, 0xf3, 0xf2][usize::from(last & 3)];
    let op = c.next()?;
    if map == 1 && op == 0x77 {
        if long || p.pp != 0 || vvvv != 0 {
            return refuse(UNKNOWN);
        }
        return Ok(Inst { len: c.at, flow: Flow::Next, level: Level::V3, vectors: true, upper: Upper::Clears, nop: false, fma: false, long, frame: None, outside: None });
    }
    let group = c.code.get(c.at).map_or(0, |modrm| modrm >> 3 & 7);
    let register = c.code.get(c.at).is_some_and(|modrm| modrm >> 6 == 3);
    let form = match map {
        1 => vex_0f(op, p.pp, group, register)?,
        2 => vex_0f38(op, p.pp, p.w, group)?,
        3 => vex_0f3a(op, p.pp, p.w),
        _ => None,
    };
    let Some(form) = form else { return refuse(UNKNOWN) };
    if form.long.is_some_and(|l| l != long) {
        return refuse(UNKNOWN);
    }
    if form.vvvv == Opnd::No {
        if vvvv != 0 {
            return refuse(UNKNOWN);
        }
    } else {
        operand(form.vvvv, vvvv, true)?;
    }
    let frame = operands(&mut c, p, form, rules)?;
    let opnds = [form.reg, form.rm, form.vvvv];
    let upper = if long && opnds.contains(&Opnd::Vw) { Upper::Writes } else { Upper::Keeps };
    let vectors = opnds.iter().any(|o| matches!(o, Opnd::Vr | Opnd::Vw));
    let fma = map == 2 && p.pp == 0x66 && matches!(op, 0x96..=0x9f | 0xa6..=0xaf | 0xb6..=0xbf);
    Ok(Inst { len: c.at, flow: Flow::Next, level: Level::V3, vectors, upper, nop: false, fma, long, frame, outside: None })
}

fn vex_0f(op: u8, pp: u8, group: u8, register: bool) -> Result<Option<Form>, String> {
    use Mem::{Aligned, Load, Store};
    use Opnd::{Gr, Gw, No, Vr, Vw};
    let scalar = matches!(pp, 0xf2 | 0xf3);
    let three = form(Vw, Vr, Load).vvvv(Vr);
    let two = form(Vw, Vr, Load);
    Ok(Some(match op {
        // VMOVSS and VMOVSD between registers merge with a third.
        0x10 if scalar && register => three,
        0x10 => two,
        0x11 if scalar && register => form(Vr, Vw, Store).vvvv(Vr),
        0x11 => form(Vr, Vw, Store),
        0x12 if scalar => two,
        0x16 if pp == 0xf3 => two,
        0x12 | 0x16 if pp == 0 => three.long(false),
        0x12 | 0x16 if pp == 0x66 => form(Vw, No, Load).vvvv(Vr).long(false),
        0x13 | 0x17 if !scalar => form(Vr, No, Store).long(false),
        0x14 | 0x15 if !scalar => three,
        0x28 if !scalar => form(Vw, Vr, Aligned),
        0x29 if !scalar => form(Vr, Vw, Aligned),
        0x2a if scalar => form(Vw, Gr, Load).vvvv(Vr),
        0x2c | 0x2d if scalar => form(Gw, Vr, Load),
        0x2e | 0x2f if !scalar => form(Vr, Vr, Load),
        0x50 if !scalar => form(Gw, Vr, Mem::No),
        0x51 | 0x5a if !scalar => two,
        0x51 | 0x5a => three,
        0x54..=0x57 if !scalar => three,
        0x58 | 0x59 | 0x5c..=0x5f => three,
        0x5b if pp != 0xf2 => two,
        0x60..=0x6d if pp == 0x66 => three,
        0x6e if pp == 0x66 => form(Vw, Gr, Load).long(false),
        0x6f if pp == 0x66 => form(Vw, Vr, Aligned),
        0x6f if pp == 0xf3 => two,
        0x70 if pp != 0 => two.imm(1),
        0x71 | 0x72 if pp == 0x66 && matches!(group, 2 | 4 | 6) => form(No, Vr, Mem::No).vvvv(Vw).imm(1),
        0x73 if pp == 0x66 && matches!(group, 2 | 3 | 6 | 7) => form(No, Vr, Mem::No).vvvv(Vw).imm(1),
        0x74..=0x76 if pp == 0x66 => three,
        0x7e if pp == 0x66 => form(Vr, Gw, Store).long(false),
        0x7e if pp == 0xf3 => two.long(false),
        0x7f if pp == 0x66 => form(Vr, Vw, Aligned),
        0x7f if pp == 0xf3 => form(Vr, Vw, Store),
        0xc2 => three.imm(1),
        0xc4 if pp == 0x66 => form(Vw, Gr, Load).vvvv(Vr).imm(1).long(false),
        0xc5 if pp == 0x66 => form(Gw, Vr, Mem::No).imm(1).long(false),
        0xc6 if !scalar => three.imm(1),
        0xd6 if pp == 0x66 => form(Vr, Vw, Store).long(false),
        0xd7 if pp == 0x66 => form(Gw, Vr, Mem::No),
        0xe6 if pp != 0 => two,
        0xe7 => return refuse("a non-temporal store"),
        0xf7 => return refuse("a masked store"),
        0xd1..=0xd5 | 0xd8..=0xe5 | 0xe8..=0xef | 0xf1..=0xf6 | 0xf8..=0xfe if pp == 0x66 => three,
        _ => return Ok(None),
    }))
}

fn vex_0f38(op: u8, pp: u8, w: bool, group: u8) -> Result<Option<Form>, String> {
    use Mem::Load;
    use Opnd::{Gr, Gw, No, Vr, Vw};
    let three = form(Vw, Vr, Load).vvvv(Vr);
    let two = form(Vw, Vr, Load);
    let bmi = form(Gw, Gr, Load);
    Ok(Some(match (op, pp) {
        (0x00..=0x0d | 0x28 | 0x29 | 0x2b | 0x37..=0x40 | 0x45..=0x47, 0x66) => three,
        (0x16 | 0x36, 0x66) if !w => three.long(true),
        (0x0e | 0x0f | 0x17, 0x66) => form(Vr, Vr, Load),
        (0x18 | 0x1c..=0x1e | 0x20..=0x25 | 0x30..=0x35 | 0x58 | 0x59 | 0x78 | 0x79, 0x66) => two,
        (0x19, 0x66) => two.long(true),
        (0x1a | 0x5a, 0x66) => form(Vw, No, Load).long(true),
        (0x41, 0x66) => two.long(false),
        (0x2c..=0x2f | 0x8c | 0x8e, 0x66) => return refuse("a masked load or store"),
        (0x90..=0x93, 0x66) => return refuse("a gather"),
        (0x96..=0x9f | 0xa6..=0xaf | 0xb6..=0xbf, 0x66) => three,
        // ANDN; BLSR, BLSMSK, BLSI; BZHI, PEXT, PDEP; MULX; BEXTR, SHLX, SARX, SHRX.
        (0xf2, 0) | (0xf5, 0 | 0xf2 | 0xf3) | (0xf7, _) => bmi.vvvv(Gr).long(false),
        (0xf3, 0) if matches!(group, 1..=3) => form(No, Gr, Load).vvvv(Gw).long(false),
        (0xf6, 0xf2) => bmi.vvvv(Gw).long(false),
        _ => return Ok(None),
    }))
}

fn vex_0f3a(op: u8, pp: u8, w: bool) -> Option<Form> {
    use Mem::{Load, Store};
    use Opnd::{Gr, Gw, Vr, Vw};
    let three = form(Vw, Vr, Load).vvvv(Vr);
    let two = form(Vw, Vr, Load);
    let form = match (op, pp) {
        (0x00 | 0x01, 0x66) if w => two.long(true),
        (0x04 | 0x05 | 0x08 | 0x09, 0x66) => two,
        (0x02 | 0x0a..=0x0f, 0x66) => three,
        (0x06 | 0x18 | 0x38 | 0x46, 0x66) => three.long(true),
        (0x14..=0x17, 0x66) => form(Vr, Gw, Store).long(false),
        (0x19 | 0x39, 0x66) => form(Vr, Vw, Store).long(true),
        (0x20 | 0x22, 0x66) => form(Vw, Gr, Load).vvvv(Vr).long(false),
        (0x21, 0x66) => three.long(false),
        // VBLENDVPS, VBLENDVPD, VPBLENDVB: the immediate names a fourth register.
        (0x4a..=0x4c, 0x66) if !w => three,
        (0xf0, 0xf2) => form(Gw, Gr, Load).long(false),
        _ => return None,
    };
    Some(form.imm(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(code: &[u8], stores: bool) -> Result<Checked, String> {
        super::check(code, Rules { stores, ..Rules::default() }, &Outside::default())
    }

    /// Instructions that pass, and the instruction sets they need.
    const ACCEPTED: &[(&str, Level)] = &[
        ("4801f0", Level::Sse2), // add rax, rsi
        ("488d54b708", Level::Sse2), // lea rdx, [rdi + 4*rsi + 0x8]
        ("8b048f", Level::Sse2), // mov eax, dword ptr [rdi + 4*rcx]
        ("4881fe00100000", Level::Sse2), // cmp rsi, 0x1000
        ("48b8c0ba8a3cd5620400", Level::Sse2), // movabs rax, 0x462d53c8abac0
        ("4531c0", Level::Sse2), // xor r8d, r8d
        ("0f9fc0", Level::Sse2), // setg al
        ("480f4cc1", Level::Sse2), // cmovl rax, rcx
        ("48c1e103", Level::Sse2), // shl rcx, 0x3
        ("480fafc2", Level::Sse2), // imul rax, rdx
        ("0f1007", Level::Sse2), // movups xmm0, xmmword ptr [rdi]
        ("f3420f6f4c0710", Level::Sse2), // movdqu xmm1, xmmword ptr [rdi + r8 + 0x10]
        ("660ffec1", Level::Sse2), // paddd xmm0, xmm1
        ("66450feff6", Level::Sse2), // pxor xmm14, xmm14
        ("660ff4d3", Level::Sse2), // pmuludq xmm2, xmm3
        ("660f70d0ee", Level::Sse2), // pshufd xmm2, xmm0, 0xee
        ("660f7ec0", Level::Sse2), // movd eax, xmm0
        ("66480f7ec0", Level::Sse2), // movq rax, xmm0
        ("660f71d308", Level::Sse2), // psrlw xmm3, 0x8
        ("660f59ca", Level::Sse2), // mulpd xmm1, xmm2
        ("660fc2ca01", Level::Sse2), // cmpltpd xmm1, xmm2
        ("66480f6ed1", Level::Sse2), // movq xmm2, rcx
        ("660f6cd2", Level::Sse2), // punpcklqdq xmm2, xmm2
        ("90", Level::Sse2), // nop
        ("660f1f0400", Level::Sse2), // nop word ptr [rax + rax]
        ("660f3839c1", Level::Sse41), // pminsd xmm0, xmm1
        ("660f3835c8", Level::Sse41), // pmovzxdq xmm1, xmm0
        ("660f3a16c001", Level::Sse41), // pextrd eax, xmm0, 0x1
        ("660f3837c1", Level::V2), // pcmpgtq xmm0, xmm1
        ("f3480fb8c1", Level::V2), // popcnt rax, rcx
        ("c4a17e6f0c07", Level::V3), // vmovdqu ymm1, ymmword ptr [rdi + r8]
        ("c5fdfec1", Level::V3), // vpaddd ymm0, ymm0, ymm1
        ("c4e2edb8cb", Level::V3), // vfmadd231pd ymm1, ymm2, ymm3
        ("c4e37d39c101", Level::V3), // vextracti128 xmm1, ymm0, 0x1
        ("c4e27d58c1", Level::V3), // vpbroadcastd ymm0, xmm1
        ("c5f877", Level::V3), // vzeroupper
        ("c5e571d408", Level::V3), // vpsrlw ymm3, ymm4, 0x8
        ("c4e3754bc230", Level::V3), // vblendvpd ymm0, ymm1, ymm2, ymm3
        ("c4e3fd00c1ee", Level::V3), // vpermq ymm0, ymm1, 0xee
        ("c4e2e9f7c1", Level::V3), // shlx rax, rcx, rdx
        ("f30fbdc1", Level::V3), // lzcnt eax, ecx
        ("c4e270f2c2", Level::V3), // andn eax, ecx, edx
    ];

    /// What a whole function may do, and with `extra` more.
    fn whole(code: &str, extra: Rules) -> Result<Checked, String> {
        super::check(&unhex(&format!("{code}c3")), Rules { whole: true, ..extra }, &Outside::default())
    }

    #[test]
    fn a_whole_function_uses_its_frame_and_nothing_else_of_the_stack() {
        for (code, before, offset, after, frame) in [
            ("4889442408", "48898424", 8, "", 32),               // mov [rsp + 0x8], rax
            ("488b442410", "488b8424", 16, "", 32),              // mov rax, [rsp + 0x10]
            ("48890424", "48898424", 0, "", 16),                 // mov [rsp], rax
            ("0f114c2420", "0f118c24", 32, "", 48),              // movups [rsp + 0x20], xmm1
            ("48c7042405000000", "48c78424", 0, "05000000", 16), // mov qword ptr [rsp], 0x5
            ("4803442408", "48038424", 8, "", 32),               // add rax, [rsp + 0x8]
            ("488b8424e0030000", "488b8424", 992, "", 1008),     // mov rax, [rsp + 0x3e0]
        ] {
            let got = whole(code, Rules::default()).unwrap_or_else(|e| panic!("{code}: {e}"));
            assert_eq!(got.items, [Item::Frame { before: unhex(before), offset, after: unhex(after) }, Item::Ret], "{code}");
            assert_eq!(got.frame, frame, "{code}");
            // A kernel has no frame.
            assert!(check(&unhex(&format!("{code}c3")), true).is_err(), "{code}");
        }
        // vmovdqu [rsp + 0x40], ymm1 takes 32 bytes; vzeroupper
        assert_eq!(whole("c5fe7f4c2440c5f877", Rules::default()).map(|got| got.frame), Ok(96));
        for (code, why) in [
            ("48894424f8", "out of the frame"),       // mov [rsp - 0x8], rax
            ("4889842400040000", "out of the frame"), // mov [rsp + 0x400], rax
            ("488b8424ffffff7f", "out of the frame"), // mov rax, [rsp + 0x7fffffff]
            ("4889040c", ""),                         // mov [rsp + rcx], rax
            ("488d442408", ""),                       // lea rax, [rsp + 0x8]
            ("50", ""),                               // push rax
            ("58", ""),                               // pop rax
            ("4889c4", ""),                           // mov rsp, rax
            ("4889e0", "reads"),                      // mov rax, rsp
            ("4c89f0", "reads"),                      // mov rax, r14
            ("4801e8", "reads"),                      // add rax, rbp
            ("66410fefc7", "reads xmm15"),            // pxor xmm0, xmm15
            ("4883c408", ""),                         // add rsp, 0x8
            ("4883ec08", ""),                         // sub rsp, 0x8
            ("48894508", ""),                         // mov [rbp + 0x8], rax
            ("488b6c2408", ""),                       // mov rbp, [rsp + 0x8]
            ("4c8b742408", ""),                       // mov r14, [rsp + 0x8]
            ("4c8b7c2408", ""),                       // mov r15, [rsp + 0x8]
            ("440f103c24", ""),                       // movups xmm15, [rsp]
            ("488907", "a store"),                    // mov [rdi], rax: the frame only
            ("e800000000", ""),                       // call
        ] {
            let error = whole(code, Rules::default()).expect_err(code);
            assert!(error.contains(why), "{code}: {error}");
        }
    }

    #[test]
    fn only_a_function_that_divides_may() {
        for code in ["48f7f9", "f7f1", "48f77c2408"] {
            // idiv rcx; div ecx; idiv qword ptr [rsp + 0x8]
            assert!(whole(code, Rules { divides: true, ..Rules::default() }).is_ok(), "{code}");
            assert!(whole(code, Rules::default()).is_err(), "{code}");
        }
    }

    #[test]
    fn a_jump_that_ends_the_code_keeps_its_last_byte() {
        // 48 nops, ret, a jump 52 bytes back (eb cc), and padding after it.
        let code = format!("{}66900f1f00c3ebcccccccc", "90".repeat(45));
        let items = check(&unhex(&code), false).unwrap_or_else(|e| panic!("{e}")).items;
        assert_eq!(items.last(), Some(&Item::Jump { cond: 16, target: 1 }));
    }

    /// Instructions that write memory: only for a function that does.
    const STORES: &[&str] = &[
        "8907", // mov dword ptr [rdi], eax
        "c60701", // mov byte ptr [rdi], 0x1
        "0107", // add dword ptr [rdi], eax
        "48ff07", // inc qword ptr [rdi]
        "0f1107", // movups xmmword ptr [rdi], xmm0
        "f30f7f4710", // movdqu xmmword ptr [rdi + 0x10], xmm0
        "f20f1107", // movsd qword ptr [rdi], xmm0
        "660fd607", // movq qword ptr [rdi], xmm0
        "0f1707", // movhps qword ptr [rdi], xmm0
        "660f7e07", // movd dword ptr [rdi], xmm0
        "660f3a140701", // pextrb byte ptr [rdi], xmm0, 0x1
        "c5fc1107", // vmovups ymmword ptr [rdi], ymm0
        "c5fe7f07", // vmovdqu ymmword ptr [rdi], ymm0
        "c4e37d390701", // vextracti128 xmmword ptr [rdi], ymm0, 0x1
        "c4e379160701", // vpextrd dword ptr [rdi], xmm0, 0x1
        "0f9407", // sete byte ptr [rdi]
        "d127", // shl dword ptr [rdi]
        "f717", // not dword ptr [rdi]
        "0fa40703", // shld dword ptr [rdi], eax, 0x3
    ];

    /// Instructions no fast path may have, and why.
    const REFUSED: &[(&str, &str)] = &[
        ("e8fbffffff", "a call"), // call 0xc6
        ("ffd0", "an indirect call"), // call rax
        ("ff17", "an indirect call"), // call qword ptr [rdi]
        ("ffe0", "an indirect jump"), // jmp rax
        ("ff24c7", "an indirect jump"), // jmp qword ptr [rdi + 8*rax]
        ("cc", "an interrupt"), // int3
        ("cd80", "an interrupt"), // int 0x80
        ("0f05", "a system call"), // syscall
        ("0f34", "a system call"), // sysenter
        ("f4", "a system instruction"), // hlt
        ("0fa2", "a system instruction"), // cpuid
        ("0f31", "a system instruction"), // rdtsc
        ("0f0b", "an undefined instruction"), // ud2
        ("57", "a push or a pop"), // push rdi
        ("5f", "a push or a pop"), // pop rdi
        ("6a01", "a push or a pop"), // push 0x1
        ("4883ec08", "writes rsp"), // sub rsp, 0x8
        ("4889c4", "writes rsp"), // mov rsp, rax
        ("4883e4e0", "writes rsp"), // and rsp, -0x20
        ("488d27", "writes rsp"), // lea rsp, [rdi]
        ("4889fd", "writes rbp"), // mov rbp, rdi
        ("31ed", "reads a register Go reserves"), // xor ebp, ebp
        ("4989fe", "writes r14"), // mov r14, rdi
        ("4531f6", "reads a register Go reserves"), // xor r14d, r14d
        ("4989ff", "writes r15"), // mov r15, rdi
        ("4c8d3f", "writes r15"), // lea r15, [rdi]
        ("415e", "a push or a pop"), // pop r14
        ("66490f7ec6", "writes r14"), // movq r14, xmm0
        ("66490f3a16c701", "writes r15"), // pextrq r15, xmm0, 0x1
        ("4c0f4cf0", "writes r14"), // cmovl r14, rax
        ("400f94c5", "writes rbp"), // sete bpl
        ("4c0fbcf0", "writes r14"), // bsf r14, rax
        ("41b601", "writes r14"), // mov r14b, 0x1
        ("490fcf", "writes r15"), // bswap r15
        ("bd07000000", "writes rbp"), // mov ebp, 0x7
        ("f3480fb8e8", "writes rbp"), // popcnt rbp, rax
        ("c462fbf6f1", "writes r14"), // mulx r14, rax, rcx
        ("c4e280f3c8", "writes r15"), // blsr r15, rax
        ("66450fefff", "writes xmm15"), // pxor xmm15, xmm15
        ("440f103f", "writes xmm15"), // movups xmm15, xmmword ptr [rdi]
        ("66410f73d701", "writes xmm15"), // psrlq xmm15, 0x1
        ("c4410057ff", "reads xmm15"), // vxorps xmm15, xmm15, xmm15
        ("c58172f102", "writes xmm15"), // vpslld xmm15, xmm1, 0x2
        ("c57dfef9", "writes xmm15"), // vpaddd ymm15, ymm0, ymm1
        ("f24c0f2af8", "writes xmm15"), // cvtsi2sd xmm15, rax
        ("f3440f103f", "writes xmm15"), // movss xmm15, dword ptr [rdi]
        ("488b442408", "addresses the stack"), // mov rax, qword ptr [rsp + 0x8]
        ("0f100424", "addresses the stack"), // movups xmm0, xmmword ptr [rsp]
        ("488b45f8", "addresses through a register Go reserves"), // mov rax, qword ptr [rbp - 0x8]
        ("498b06", "addresses through a register Go reserves"), // mov rax, qword ptr [r14]
        ("498b4708", "addresses through a register Go reserves"), // mov rax, qword ptr [r15 + 0x8]
        ("4a8b0437", "addresses through a register Go reserves"), // mov rax, qword ptr [rdi + r14]
        ("488d442408", "addresses the stack"), // lea rax, [rsp + 0x8]
        ("c5fc10442420", "addresses the stack"), // vmovups ymm0, ymmword ptr [rsp + 0x20]
        ("0f100510000000", "a rip-relative address"), // movups xmm0, xmmword ptr [rip + 0x10]
        ("488b0510000000", "a rip-relative address"), // mov rax, qword ptr [rip + 0x10]
        ("488d0510000000", "a rip-relative address"), // lea rax, [rip + 0x10]
        ("c5fc100500000000", "a rip-relative address"), // vmovups ymm0, ymmword ptr [rip]
        ("c4e27d190508000000", "a rip-relative address"), // vbroadcastsd ymm0, qword ptr [rip + 0x8]
        ("8b04cd00100000", "an absolute address"), // mov eax, dword ptr [8*rcx + 0x1000]
        ("64488b042500000000", "a segment prefix"), // mov rax, qword ptr fs:[0x0]
        ("65488b07", "a segment prefix"), // mov rax, qword ptr gs:[rdi]
        ("678b07", "an address size prefix"), // mov eax, dword ptr [edi]
        ("0f2807", "an aligned memory operand"), // movaps xmm0, xmmword ptr [rdi]
        ("660ffe07", "an aligned memory operand"), // paddd xmm0, xmmword ptr [rdi]
        ("c5fc2807", "an aligned memory operand"), // vmovaps ymm0, ymmword ptr [rdi]
        ("48f7f1", "a division"), // div rcx
        ("f7f9", "a division"), // idiv ecx
        ("f6e4", "a high byte register"), // mul ah
        ("b501", "a high byte register"), // mov ch, 0x1
        ("f0830701", "a lock prefix"), // lock add dword ptr [rdi], 0x1
        ("4891", "an unknown instruction"), // xchg rax, rcx
        ("488707", "an unknown instruction"), // xchg qword ptr [rdi], rax
        ("480fb10f", "an unknown instruction"), // cmpxchg qword ptr [rdi], rcx
        ("f3a4", "a repeat prefix"), // rep movsb byte ptr es:[rdi], byte ptr [rsi]
        ("f348ab", "a repeat prefix"), // rep stosq qword ptr es:[rdi], rax
        ("a4", "an unknown instruction"), // movsb byte ptr es:[rdi], byte ptr [rsi]
        ("ad", "an unknown instruction"), // lodsd eax, dword ptr [rsi]
        ("fc", "an unknown instruction"), // cld
        ("fd", "an unknown instruction"), // std
        ("9c", "an unknown instruction"), // pushfq
        ("9d", "an unknown instruction"), // popfq
        ("c9", "an unknown instruction"), // leave
        ("c8080000", "an unknown instruction"), // enter 0x8, 0x0
        ("cb", "a return that is not `ret`"), // retf
        ("c20800", "a return that is not `ret`"), // ret 0x8
        ("48cf", "a return that is not `ret`"), // iretq
        ("ec", "a system instruction"), // in al, dx
        ("ee", "a system instruction"), // out dx, al
        ("d9e8", "an unknown instruction"), // fld1
        ("0f77", "an unknown instruction"), // emms
        ("0fae17", "an unknown instruction"), // ldmxcsr dword ptr [rdi]
        ("0fae1f", "an unknown instruction"), // stmxcsr dword ptr [rdi]
        ("0faef0", "an unknown instruction"), // mfence
        ("0fae3f", "an unknown instruction"), // clflush byte ptr [rdi]
        ("0f180f", "an unknown instruction"), // prefetcht0 byte ptr [rdi]
        ("660ff7c1", "a masked store"), // maskmovdqu xmm0, xmm1
        ("c4e2758e17", "a masked load or store"), // vpmaskmovd ymmword ptr [rdi], ymm1, ymm2
        ("c4e2752c07", "a masked load or store"), // vmaskmovps ymm0, ymm1, ymmword ptr [rdi]
        ("c4e26d90040f", "a gather"), // vpgatherdd ymm0, dword ptr [rdi + ymm1], ymm2
        ("c5fc77", "an unknown instruction"), // vzeroall
        ("62f17c481007", "an EVEX instruction"), // vmovups zmm0, zmmword ptr [rdi]
        ("62f1744858c2", "an EVEX instruction"), // vaddps zmm0, zmm1, zmm2
        ("c7f891feffff", "an unknown instruction"), // xbegin 0xc6
        ("0f01d0", "a system instruction"), // xgetbv
        ("f3480faec0", "an unknown instruction"), // rdfsbase rax
        ("f3480faed8", "an unknown instruction"), // wrgsbase rax
        ("0fa307", "an unknown instruction"), // bt dword ptr [rdi], eax
        ("660f3a63c104", "an unknown instruction"), // pcmpistri xmm0, xmm1, 0x4
        ("0f2907", "an aligned memory operand"), // movaps xmmword ptr [rdi], xmm0
        ("c5fc2907", "an aligned memory operand"), // vmovaps ymmword ptr [rdi], ymm0
        ("660fe707", "a non-temporal store"), // movntdq xmmword ptr [rdi], xmm0
        ("0fc307", "an unknown instruction"), // movnti dword ptr [rdi], eax
        ("c5fc2b07", "an unknown instruction"), // vmovntps ymmword ptr [rdi], ymm0
        ("0f114424f0", "addresses the stack"), // movups xmmword ptr [rsp - 0x10], xmm0
        ("0f110500000000", "a rip-relative address"), // movups xmmword ptr [rip], xmm0
    ];

    fn unhex(hex: &str) -> Vec<u8> {
        (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap()).collect()
    }

    /// `hex`, and a return that a path with used `ymm` registers may take.
    fn returning(hex: &str) -> Vec<u8> {
        unhex(&format!("{hex}c5f877c3"))
    }

    fn refused(hex: &str, stores: bool) -> String {
        check(&unhex(hex), stores).expect_err(hex)
    }

    #[test]
    fn accepted_instructions_are_one_item_each() {
        for &(hex, level) in ACCEPTED {
            let checked = check(&returning(hex), false).unwrap_or_else(|e| panic!("{hex}: {e}"));
            assert_eq!(checked.items, [Item::Bytes(unhex(hex)), Item::Bytes(unhex("c5f877")), Item::Ret], "{hex}");
            assert_eq!(checked.level, Level::V3);
            if level < Level::V3 {
                let checked = check(&unhex(&format!("{hex}c3")), false).unwrap();
                assert_eq!(checked.level, level, "{hex}");
            }
        }
    }

    #[test]
    fn refused_instructions_are_refused_whatever_the_function_does() {
        for &(hex, why) in REFUSED {
            let e = check(&returning(hex), true).expect_err(hex);
            assert!(e.starts_with(&format!("{why} at 0x0 (")), "{hex}: {e}");
            assert!(check(&returning(hex), false).is_err(), "{hex}");
        }
    }

    #[test]
    fn only_a_function_that_writes_gets_stores() {
        for hex in STORES {
            assert!(check(&returning(hex), true).is_ok(), "{hex}");
            let e = check(&returning(hex), false).expect_err(hex);
            assert!(e.starts_with("a store at 0x0"), "{hex}: {e}");
        }
    }

    #[test]
    fn no_write_of_a_reserved_register_passes() {
        // `mov`, `xor`, `pxor` and `vpaddd` to each register.
        for r in 0..16u8 {
            let (low, high) = (r & 7, r >> 3);
            let reserved = matches!(r, 4 | 5 | 14 | 15);
            let mov = [0x48 | high, 0x89, 0xc0 | low, 0xc3];
            let load = [0x48 | high << 2, 0x8b, 0x07 | low << 3, 0xc3];
            let xor = [0x40 | high | high << 2, 0x31, 0xc0 | low | low << 3, 0xc3];
            for code in [mov, load, xor] {
                assert_eq!(check(&code, true).is_err(), reserved, "{code:x?}");
            }
            let pxor = [0x66, 0x40 | high | high << 2, 0x0f, 0xef, 0xc0 | low | low << 3, 0xc3];
            let vpaddd = [0xc5, 0xf9 & !(high << 7), 0xfe, 0xc1 | low << 3, 0xc3];
            for code in [&pxor[..], &vpaddd] {
                assert_eq!(check(code, true).is_err(), r == 15, "{code:x?}");
            }
        }
    }

    #[test]
    fn jumps_stay_between_the_instructions_of_the_code() {
        // `test rsi, rsi; je +1; nop; ret`, then a jump of each kind back.
        let checked = check(&unhex("4885f6740190c3"), false).unwrap();
        assert_eq!(checked.items[1], Item::Jump { cond: 4, target: 3 });
        let checked = check(&unhex("90c3ebfc"), false).unwrap();
        assert_eq!(checked.items[2], Item::Jump { cond: ALWAYS, target: 0 });
        let checked = check(&unhex("90c30f85f8ffffffe9f3ffffff"), false).unwrap();
        assert_eq!(checked.items[2..], [Item::Jump { cond: 5, target: 0 }, Item::Jump { cond: ALWAYS, target: 0 }]);
        // Before the code, after it, to its very end, and into `add rax, rsi`.
        for hex in ["ebfdc3", "eb01c3", "eb02c390", "7f0090ebfbc3", "0f8400000080c3", "eb014801f0c3", "4801f0ebfcc3"] {
            let e = check(&unhex(hex), false);
            let outside = e.as_ref().is_err_and(|e| e.starts_with("a jump out of the code or between instructions"));
            assert_eq!(outside, !matches!(hex, "7f0090ebfbc3"), "{hex}: {e:?}");
        }
    }

    #[test]
    fn code_ends_in_a_return_and_not_past_its_end() {
        assert_eq!(refused("", false), "0 bytes of code");
        assert_eq!(refused("cccc", false), "0 bytes of code");
        assert_eq!(refused("4801f0", false), "the code runs past its end");
        assert_eq!(refused("c37400", false), "a jump out of the code or between instructions at 0x1");
        assert_eq!(refused("ebfe", false), "the code never returns");
        assert!(refused("c348", false).starts_with("a truncated instruction at 0x1"));
        // Every prefix of an instruction is refused.
        for &(hex, _) in ACCEPTED {
            let code = unhex(hex);
            for n in 1..code.len() {
                assert!(check(&code[..n], false).is_err(), "{hex} cut to {n}");
            }
        }
        // Padding is no instruction: `int3` after the end, `nop` too.
        assert_eq!(check(&unhex("c3cccccc"), false).unwrap().items, [Item::Ret]);
        assert_eq!(check(&unhex("c30f1f4000"), false).unwrap().items, [Item::Ret]);
        // More than one prefix, and more than 15 bytes.
        assert!(refused("66f30f6fc0c3", false).starts_with("an unknown instruction"));
        let long = [0x90; MAX_INSTRUCTIONS + 1];
        assert!(check(&long, false).unwrap_err().starts_with("more than"));
    }

    /// REX.W makes the operand 64 bits whatever 0x66 says, and so an
    /// immediate of the operand size 4 bytes: the lengths `llvm-objdump`
    /// gives.
    #[test]
    fn rex_w_wins_over_the_operand_size_prefix() {
        for (hex, len) in [
            ("66480500000000", 7), // add rax, 0x0
            ("66480d01000000", 7), // or rax, 0x1
            ("664869c001000000", 8), // imul rax, rax, 0x1
            ("664881c001000000", 8), // add rax, 0x1
            ("6648a901000000", 7), // test rax, 0x1
            ("6648c7c001000000", 8), // mov rax, 0x1
            ("6648f7c001000000", 8), // test rax, 0x1
            ("6648b80100000000000000", 11), // movabs rax, 0x1
            ("66050100", 4), // add ax, 0x1
            ("6669c00100", 5), // imul ax, ax, 0x1
            ("6681c00100", 5), // add ax, 0x1
            ("66a90100", 4), // test ax, 0x1
            ("66c7c00100", 5), // mov ax, 0x1
            ("66f7c00100", 5), // test ax, 0x1
            ("66b80100", 4), // mov ax, 0x1
        ] {
            assert_eq!(unhex(hex).len(), len, "{hex}");
            let checked = check(&unhex(&format!("{hex}c3")), false).unwrap_or_else(|e| panic!("{hex}: {e}"));
            assert_eq!(checked.items, [Item::Bytes(unhex(hex)), Item::Ret], "{hex}");
        }
        // With 2 bytes of immediate, `add rax` would end in the middle of the
        // `movabs` the processor reads into it, and hide its `syscall`:
        // `add rax, -0x47b80000; syscall; nop; ...; ret`.
        let hidden = refused("664805000048b80f05909090909090c3", true);
        assert!(hidden.starts_with("a system call at 0x7 (0f05"), "{hidden}");
    }

    #[test]
    fn returns_leave_the_upper_halves_clean() {
        // vpaddd ymm0, ymm0, ymm1; ret
        assert_eq!(refused("c5fdfec1c3", false), "a return or a call without vzeroupper");
        assert!(check(&unhex("c5fdfec1c5f877c3"), false).is_ok());
        // Only one of two ways goes by vzeroupper: `je` over it.
        assert_eq!(refused("c5fdfec17403c5f877c3", false), "a return or a call without vzeroupper");
        // The 128-bit form clears the upper half of what it writes.
        assert!(check(&unhex("c5f9fec1c3"), false).is_ok());
        // In a loop: used at its end, clean at the return.
        assert!(check(&unhex("c5fdfec148ffce75f7c5f877c3"), false).is_ok());
    }

    #[test]
    fn vector_code_is_told_from_scalar_code() {
        assert!(!check(&unhex("4801f04889f8c3"), false).unwrap().vectors);
        assert!(check(&unhex("660ffec1c3"), false).unwrap().vectors);
        assert!(check(&unhex("c5f9fec1c3"), false).unwrap().vectors);
    }

    #[test]
    fn fused_multiplications_are_counted() {
        // vfmadd213pd xmm1, xmm2, xmm3; vfmadd231sd xmm0, xmm0, xmm1;
        // vfnmadd213pd xmm1, xmm2, xmm2; vfmaddsub132ps xmm0, xmm2, xmm1
        assert_eq!(check(&unhex("c4e2e9a8cbc4e2f9b9c1c4e2e9accac4e26996c1c3"), false).unwrap().fused, 4);
        // vfmadd231pd ymm1, ymm2, ymm3
        assert_eq!(check(&returning("c4e2edb8cb"), false).unwrap().fused, 1);
        // mulpd xmm1, xmm2; vmulpd xmm0, xmm1, xmm2; vpaddd xmm0, xmm0, xmm1
        assert_eq!(check(&unhex("660f59cac5f159c2c5f9fec1c3"), false).unwrap().fused, 0);
    }
}
