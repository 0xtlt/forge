//! The ISA interface and its output: compiled functions with symbolic
//! relocations.

use std::any::Any;
use std::fmt;

use forge_ir::{DataId, EhAction, EhClause, EhLayout, EhTable, FuncId, Function, ModuleDecls, Personality, Symbol};

use crate::triple::Triple;

/// Which functions keep a frame record (the saved frame pointer and the
/// frame-pointer register pointing at it): rustc's `-Cforce-frame-pointers`
/// over the target's default, as LLVM's `frame-pointer` attribute.
/// Backends keep the record wherever their unwind information needs it.
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug, Default)]
pub enum FramePointers {
    /// Every function that sets up a frame keeps the record.
    Always,
    /// Functions that call keep it; a leaf may go without.
    #[default]
    NonLeaf,
    /// Any function may go without it.
    MayOmit,
}

impl FramePointers {
    /// A compact key for code caches; 0 for the default.
    pub fn cache_bits(self) -> u64 {
        match self {
            FramePointers::NonLeaf => 0,
            FramePointers::Always => 1,
            FramePointers::MayOmit => 2,
        }
    }

    /// Whether a function may go without its record, as far as this
    /// policy goes: `calls` is whether it calls another function.
    pub fn may_omit(self, calls: bool) -> bool {
        match self {
            FramePointers::Always => false,
            FramePointers::NonLeaf => !calls,
            FramePointers::MayOmit => true,
        }
    }
}

/// Runtime-library functions the backend may call on its own (memcpy for
/// large copies, i128 division, ...). Names are C-level symbol names; the
/// object writer adds the platform prefix (`_` on Mach-O).
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum LibCall {
    Memcpy,
    Memmove,
    Memset,
    /// `u128 / u128` (compiler-builtins).
    Udivti3,
    /// `i128 / i128`
    Divti3,
    /// `u128 % u128`
    Umodti3,
    /// `i128 % i128`
    Modti3,
    /// f64 -> i128 (saturating in compiler-builtins' Rust implementation)
    FixDfTi,
    FixUnsDfTi,
    FixSfTi,
    FixUnsSfTi,
    FloatTiDf,
    FloatUnTiDf,
    FloatTiSf,
    FloatUnTiSf,
    /// Not a function: the `_tls_index` variable of a Windows image (the
    /// module's slot in the thread's TLS array).
    WinTlsIndex,
    /// MinGW stack probe, taking the frame size in rax.
    WinChkstk,
    /// MSVC x64 stack probe (`__chkstk`), taking the frame size in rax.
    WinChkstkMsvc,
    /// `__tls_get_addr`: the address of a thread-local variable (ELF
    /// general-dynamic TLS on x86-64); called by its own code sequence.
    TlsGetAddr,
    /// Not a function: the stack-protector guard `__stack_chk_guard`. A
    /// `call` of its reserved id is the guard load of
    /// [`crate::stack_protect`], which the ISA expands in place.
    StackChkGuard,
    /// `__stack_chk_fail()`: a stack-protector canary was overwritten.
    StackChkFail,
    /// Not a function: the Windows stack-protector guard
    /// `__security_cookie`.
    SecurityCookie,
    /// `__security_check_cookie(cookie)` (Windows MSVC).
    SecurityCheckCookie,
    /// IEEE binary128 arithmetic, comparisons and conversions.
    Quad(crate::legalize::QuadCall),
}

impl LibCall {
    pub fn symbol_name(self) -> &'static str {
        match self {
            LibCall::Quad(op) => op.name(),
            LibCall::Memcpy => "memcpy",
            LibCall::Memmove => "memmove",
            LibCall::Memset => "memset",
            LibCall::Udivti3 => "__udivti3",
            LibCall::Divti3 => "__divti3",
            LibCall::Umodti3 => "__umodti3",
            LibCall::Modti3 => "__modti3",
            LibCall::FixDfTi => "__fixdfti",
            LibCall::FixUnsDfTi => "__fixunsdfti",
            LibCall::FixSfTi => "__fixsfti",
            LibCall::FixUnsSfTi => "__fixunssfti",
            LibCall::FloatTiDf => "__floattidf",
            LibCall::FloatUnTiDf => "__floatuntidf",
            LibCall::FloatTiSf => "__floattisf",
            LibCall::FloatUnTiSf => "__floatuntisf",
            LibCall::WinChkstk => "___chkstk_ms",
            LibCall::WinChkstkMsvc => "__chkstk",
            LibCall::WinTlsIndex => "_tls_index",
            LibCall::TlsGetAddr => "__tls_get_addr",
            LibCall::StackChkGuard => "__stack_chk_guard",
            LibCall::StackChkFail => "__stack_chk_fail",
            LibCall::SecurityCookie => "__security_cookie",
            LibCall::SecurityCheckCookie => "__security_check_cookie",
        }
    }

    /// The symbol names a data object, not a function.
    pub fn is_data(self) -> bool {
        matches!(self, LibCall::WinTlsIndex | LibCall::StackChkGuard | LibCall::SecurityCookie)
    }

    /// Calls never return.
    pub fn noreturn(self) -> bool {
        matches!(self, LibCall::StackChkFail)
    }
}

/// What a relocation points at.
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum RelocTarget {
    Func(FuncId),
    Data(DataId),
    LibCall(LibCall),
    /// WebAssembly `__stack_pointer` global.
    WasmStackPointer,
    /// WebAssembly `__indirect_function_table` table.
    WasmIndirectTable,
    /// WebAssembly indirect-call signature index (into the function's `Wasm` metadata).
    WasmType(u32),
    /// WebAssembly object-local unsigned 64x64->high64 multiply helper.
    WasmUmulhi64,
    /// WebAssembly `__tls_base` global: the address of the running
    /// thread's block of thread-local data.
    WasmTlsBase,
    /// WebAssembly `__cpp_exception` tag: the exceptions of the Itanium
    /// C++ ABI, which Rust panics are (one `i32`, the address of the
    /// `_Unwind_Exception`).
    WasmCppException,
}

/// Relocation kinds. Names follow the instruction field being patched, not a
/// particular object format; the object writer maps them to e.g.
/// `ARM64_RELOC_*` (Mach-O) or `R_AARCH64_*` (ELF).
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum RelocKind {
    /// AArch64 `bl`/`b` imm26.
    Arm64Call26,
    /// AArch64 `adrp` page of the symbol.
    Arm64Page21,
    /// AArch64 low 12 bits of the symbol address (`add`/`ldr`/`str` imm12).
    Arm64PageOff12,
    /// AArch64 `adrp` page of the symbol's GOT entry.
    Arm64GotPage21,
    /// AArch64 `ldr` offset of the symbol's GOT entry.
    Arm64GotPageOff12,
    /// AArch64 `adrp` page of a thread-local variable descriptor (Mach-O TLVP).
    Arm64TlvPage21,
    /// AArch64 `ldr` offset of a thread-local variable descriptor.
    Arm64TlvPageOff12,
    /// ELF TLS descriptor sequence (`adrp x0` / `ldr x1, [x0]` / `add x0` /
    /// `blr x1`): page of the descriptor, on the `adrp`.
    Arm64TlsDescPage21,
    /// ... offset of the descriptor, on the `ldr`.
    Arm64TlsDescLd64Lo12,
    /// ... offset of the descriptor, on the `add`.
    Arm64TlsDescAddLo12,
    /// ... marker on the `blr` (lets the linker relax the sequence).
    Arm64TlsDescCall,
    /// COFF: high 12 bits of the symbol's offset in its section (`add ..,
    /// lsl #12`); thread-local variables are addressed from the TLS block.
    Arm64SecRelHigh12A,
    /// COFF: low 12 bits of the symbol's offset in its section (`add`).
    Arm64SecRelLow12A,
    /// Absolute 64-bit address.
    Abs64,
    /// x86-64 `call`/`jmp` rel32 (through the PLT / a stub when needed).
    /// For the x86-64 kinds, `offset` is the position of the 32-bit field,
    /// which ends the instruction; `addend` is the symbol addend only (the
    /// object writer accounts for the 4-byte PC bias).
    X86CallPc32,
    /// x86-64 RIP-relative reference to the symbol (`lea`/`mov`).
    X86PcRel32,
    /// x86-64 RIP-relative load of the symbol's GOT entry (`mov r, [rip+got]`).
    X86GotPcRel32,
    /// x86-64 RIP-relative load of a thread-local variable descriptor
    /// (Mach-O TLV).
    X86TlvPcRel32,
    /// x86-64 ELF general-dynamic TLS: RIP-relative address of the
    /// variable's `tls_index` GOT entry, on the `lea rdi` of the
    /// `lea` / `call __tls_get_addr` sequence (which linkers relax).
    X86TlsGd,
    /// Win64 offset within the image TLS block.
    X86SecRel32,
    /// WebAssembly `R_WASM_FUNCTION_INDEX_LEB` (5-byte padded ULEB128).
    WasmFunctionIndexLeb,
    /// WebAssembly `R_WASM_TABLE_INDEX_SLEB` (5-byte padded SLEB128).
    WasmTableIndexSleb,
    /// WebAssembly `R_WASM_MEMORY_ADDR_LEB` (5-byte padded ULEB128, with addend).
    WasmMemoryAddrLeb,
    /// WebAssembly `R_WASM_MEMORY_ADDR_SLEB` (5-byte padded SLEB128, with addend).
    WasmMemoryAddrSleb,
    /// WebAssembly `R_WASM_TYPE_INDEX_LEB` (5-byte padded ULEB128).
    WasmTypeIndexLeb,
    /// WebAssembly `R_WASM_GLOBAL_INDEX_LEB` (5-byte padded ULEB128).
    WasmGlobalIndexLeb,
    /// WebAssembly `R_WASM_TABLE_NUMBER_LEB` (5-byte padded ULEB128).
    WasmTableNumberLeb,
    /// x86-64 ELF local-exec TLS: absolute thread-pointer offset (`lea r, [r + sym@TPOFF]`).
    X86TpOff32,
    /// x86-64 ELF initial-exec TLS: RIP-relative GOT entry of the offset (`add r, [rip + sym@GOTTPOFF]`).
    X86GotTpOff32,
    /// WebAssembly `R_WASM_MEMORY_ADDR_TLS_SLEB` (5-byte padded SLEB128,
    /// with addend): the offset of a thread-local from `__tls_base`.
    WasmMemoryAddrTlsSleb,
    /// WebAssembly `R_WASM_TAG_INDEX_LEB` (5-byte padded ULEB128).
    WasmTagIndexLeb,
}

#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub struct Reloc {
    /// Byte offset in the function's code.
    pub offset: u32,
    pub kind: RelocKind,
    pub target: RelocTarget,
    pub addend: i64,
}

/// Per-function unwind information and object-writer metadata.
#[derive(serde::Serialize, serde::Deserialize, Clone, PartialEq, Eq, Hash, Debug, Default)]
pub enum UnwindInfo {
    #[default]
    None,
    /// Mach-O compact unwind encoding (`__LD,__compact_unwind`).
    CompactUnwind(u32),
    /// Compact unwind encoding for a shrink-wrapped function whose prologue
    /// starts at `prologue_offset` bytes from function entry (all instructions
    /// in `[0, prologue_offset)` execute with no frame).
    CompactUnwindAt { encoding: u32, prologue_offset: u32 },
    /// Raw DWARF CFI instructions for a function whose frame cannot be
    /// represented in Mach-O compact unwind (for example, an off-Windows
    /// Win64 function saving `rsi`, `rdi`, `xmm6..15`, or more than 5 GPRs).
    DwarfCfi(Vec<u8>),
    /// Win64 UNWIND_INFO followed in the object by optional handler data,
    /// for the code before `code_len`. `ranges` is the code after it that
    /// unwinds with a record of its own (MSVC EH funclets: each starts with
    /// its own prologue), in increasing order. `cxx` makes
    /// `__CxxFrameHandler3` the handler of the function and of its ranges
    /// with `handler` set.
    WindowsX64 { record: Vec<u8>, code_len: u32, ranges: Vec<Win64Range>, cxx: Option<Box<CxxFuncInfo>> },
    /// Windows ARM64 frame encoding and byte offsets of return/tail-call
    /// epilogues in the final code. Each restores the same set of registers.
    WindowsArm64 { frame: u32, varargs_home: bool, reset_sp: bool, epilogues: Box<[u32]> },
    /// WebAssembly per-function metadata needed by the Wasm object writer.
    Wasm {
        indirect_sigs: Vec<forge_ir::Signature>,
        uses_stack_pointer: bool,
        uses_indirect_table: bool,
        /// The optional WebAssembly features the function's code uses, as
        /// [`forge_ir::WasmFeatures::bits`]: the object writer declares
        /// the union over its functions in the `target_features` section.
        features_used: u8,
    },
}

impl UnwindInfo {
    /// Returns `(encoding, prologue_offset)` for compact-unwind records.
    #[inline]
    pub fn compact_unwind(&self) -> Option<(u32, u32)> {
        match *self {
            UnwindInfo::CompactUnwind(enc) => Some((enc, 0)),
            UnwindInfo::CompactUnwindAt { encoding, prologue_offset } => Some((encoding, prologue_offset)),
            _ => None,
        }
    }
}

/// Code of a Win64 function that has an unwind record of its own: one
/// `.pdata` entry from `start` to `end` (byte offsets in the function's code).
#[derive(serde::Serialize, serde::Deserialize, Clone, PartialEq, Eq, Hash, Debug)]
pub struct Win64Range {
    pub start: u32,
    pub end: u32,
    /// UNWIND_INFO of the range.
    pub record: Vec<u8>,
    /// The range is a catch funclet: it gets the function's C++ EH handler
    /// (cleanup funclets get none, as with MSVC and LLVM).
    pub handler: bool,
}

/// The `__CxxFrameHandler3` tables of an x64 function (the `FuncInfo` of
/// MSVC C++ EH). Code positions are byte offsets in the function's code;
/// state -1 is outside every state.
#[derive(serde::Serialize, serde::Deserialize, Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct CxxFuncInfo {
    /// One entry per state.
    pub unwind_map: Vec<CxxUnwindEntry>,
    /// Try blocks in LLVM's x64 order: a try block nested in another one's
    /// try range comes before it, one nested in its handlers after it.
    pub try_blocks: Vec<CxxTryBlock>,
    /// `(code offset, state)` by increasing offset: the state of the code up
    /// to the next entry. As in LLVM on x64, a state change after a call
    /// takes effect at the call's end + 1.
    pub ip_to_state: Vec<(u32, i32)>,
    /// Offset of the frame's UnwindHelp slot from the establisher frame.
    pub unwind_help: i32,
}

/// Leaving a state: the state to continue in (lower than the state left)
/// and the cleanup funclet to run, if any.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct CxxUnwindEntry {
    pub to_state: i32,
    pub action: Option<u32>,
}

/// Code in states `try_low..=try_high` is caught by `handlers`, in order;
/// the handlers run in states `try_high + 1..=catch_high`.
#[derive(serde::Serialize, serde::Deserialize, Clone, PartialEq, Eq, Hash, Debug)]
pub struct CxxTryBlock {
    pub try_low: i32,
    pub try_high: i32,
    pub catch_high: i32,
    pub handlers: Vec<CxxHandler>,
}

/// One catch clause (`HandlerType`).
#[derive(serde::Serialize, serde::Deserialize, Clone, PartialEq, Eq, Hash, Debug)]
pub struct CxxHandler {
    /// `HT_*` flags: 0x8 catches by reference, 0x40 is `catch (...)`.
    pub adjectives: u32,
    /// The `TypeDescriptor` caught; `None` for `catch (...)`.
    pub type_descriptor: Option<DataId>,
    /// Where the runtime stores the caught object, from the establisher
    /// frame; 0 for none.
    pub catch_obj: i32,
    /// Offset of the catch funclet: the start of a range with `handler`.
    pub handler: u32,
    /// Offset of the parent's establisher frame from the funclet's.
    pub frame: u32,
}

/// A literal shared by all loads of its low bits, at their widest width.
/// `bits` holds bytes `0..16`, `hi` bytes `16..32` and `upper` bytes `32..64`
/// (zero for a literal of 32 bytes or fewer).
pub struct Literal {
    pub bits: u128,
    pub hi: u128,
    pub upper: [u128; 2],
    pub size: u32,
    pub offset: u32,
}

impl Literal {
    /// Bytes `0..64`; the literal is the first `size` of them.
    pub fn to_bytes(&self) -> [u8; 64] {
        let mut out = [0; 64];
        for (chunk, word) in out.as_chunks_mut().0.iter_mut().zip([self.bits, self.hi, self.upper[0], self.upper[1]]) {
            *chunk = word.to_le_bytes();
        }
        out
    }
}

/// Append each literal at its natural alignment and record its code offset.
pub fn append_literals(code: &mut Vec<u8>, pool: &mut [Literal], padding: u8) -> u32 {
    let align = pool.iter().map(|c| c.size).max().unwrap_or(4);
    code.resize(code.len().next_multiple_of(align as usize), padding);
    // Widest first keeps every narrower entry naturally aligned.
    for size in [64, 32, 16, 8, 4] {
        for c in pool.iter_mut().filter(|c| c.size == size) {
            c.offset = code.len() as u32;
            code.extend_from_slice(&c.to_bytes()[..size as usize]);
        }
    }
    align
}

/// Reuse a literal loaded at multiple widths, retaining its widest load.
pub fn intern_literal(pool: &mut Vec<Literal>, bits: u128, size: u32) -> u32 {
    intern_literal256(pool, bits, 0, size)
}

/// Intern a literal up to 32 bytes wide (`lo` in bytes `0..16`, `hi` in bytes `16..32`).
pub fn intern_literal256(pool: &mut Vec<Literal>, lo: u128, hi: u128, size: u32) -> u32 {
    intern_literal512(pool, [lo, hi, 0, 0], size)
}

/// Intern a literal up to 64 bytes wide: `words[i]` holds bytes
/// `16 * i..16 * i + 16`. A full-width entry is 64-byte aligned.
pub fn intern_literal512(pool: &mut Vec<Literal>, words: [u128; 4], size: u32) -> u32 {
    let [lo, hi, upper @ ..] = words;
    let index = match pool.iter().position(|c| c.bits == lo && c.hi == hi && c.upper == upper) {
        Some(i) => {
            pool[i].size = pool[i].size.max(size);
            i
        }
        None => {
            pool.push(Literal { bits: lo, hi, upper, size, offset: 0 });
            pool.len() - 1
        }
    };
    index as u32
}

/// Base location that [`CompiledFunction::debug_slots`] offsets are relative to.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DebugFrameBase {
    /// DWARF Canonical Frame Address (`DW_OP_call_frame_cfa`).
    #[default]
    Cfa,
    /// Frame pointer register (`rbp` on x86-64, `x29` on AArch64).
    FramePointer,
    /// Stack pointer register (`rsp` on x86-64, `sp` on AArch64).
    StackPointer,
}

/// A table of signed offsets from the table base, laid out by the ELF writer.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq, Hash)]
pub struct JumpTable {
    /// Function-relative offset of the RIP-relative LEA displacement.
    pub lea: u32,
    /// Function-relative byte offsets of the destinations after relaxation.
    pub targets: Vec<u32>,
}

/// A constant that x86-64 code reads: a literal or a table of values. The
/// object writer places it in read-only data, outside the function, so that
/// the function's bytes are instructions only.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Constant {
    #[serde(with = "serde_bytes")]
    pub bytes: Vec<u8>,
    /// Required alignment in bytes (legacy SSE memory operands fault on a
    /// misaligned address).
    pub align: u32,
    /// Function-relative offsets of the RIP-relative displacements that name
    /// the constant's first byte. Each one ends its instruction.
    pub refs: Vec<u32>,
    /// Like `refs`, of the instructions with an 8-bit immediate after the
    /// displacement (`vpternlogd zmm, zmm, [rip + c]{1to16}, imm8`).
    pub imm8_refs: Vec<u32>,
}

/// The output of compiling one function.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Default)]
pub struct CompiledFunction {
    #[serde(with = "serde_bytes")]
    pub code: Vec<u8>,
    pub relocs: Vec<Reloc>,
    /// Required alignment of the code in bytes.
    pub align: u32,
    pub unwind: UnwindInfo,
    /// Number of machine instructions emitted (statistics).
    pub num_insts: u32,
    /// Language-specific data area for the personality routine (the
    /// call-site table of the function's unwind edges, see [`build_lsda`]);
    /// empty when the function has no landing pads.
    #[serde(with = "serde_bytes")]
    pub lsda: Vec<u8>,
    /// Line-table rows: `(code offset, packed source location)` by
    /// increasing offset; empty without debug info.
    pub lines: Vec<(u32, u64)>,
    /// Place this function in the cold text section (`__TEXT,__text_cold` on Mach-O,
    /// `.text.unlikely` on ELF, `.text$z` on COFF).
    #[serde(default)]
    pub cold: bool,
    /// Base register or CFA that [`Self::debug_slots`] offsets are relative to.
    #[serde(default)]
    pub debug_frame_base: DebugFrameBase,
    /// Frame offset of each IR stack slot, relative to [`Self::debug_frame_base`]:
    /// `(slot, offset)` sorted by `slot`. Empty when the function has no debug variables.
    #[serde(default)]
    pub debug_slots: Vec<(u32, i64)>,
    /// For optimized stack variables, the proven PC interval per slot.
    /// Empty intervals mean unavailable. None retains unoptimized locations.
    #[serde(default)]
    pub debug_slot_ranges: Option<Box<[std::ops::Range<u32>]>>,
    #[serde(default)]
    pub jump_tables: Vec<JumpTable>,
    /// The type information objects the LSDA's type table points to:
    /// `(offset in lsda, object)`, a 4-byte PC-relative reference to a
    /// slot that holds the object's address (`DW_EH_PE_indirect |
    /// DW_EH_PE_pcrel | DW_EH_PE_sdata4`; see [`build_lsda_eh`]).
    #[serde(default)]
    pub lsda_relocs: Vec<(u32, DataId)>,
    /// The personality routine that reads the LSDA.
    #[serde(default)]
    pub personality: Personality,
    /// Read-only data the code refers to, placed by the object writer.
    #[serde(default)]
    pub constants: Vec<Constant>,
}

/// The symbols compiled code names: the targets of its relocations, the
/// types its LSDA names and those its MSVC C++ EH handlers catch. The
/// function cache saves them by position in the function's key and maps
/// them back on restore, and the same for the source locations of its line
/// table. (Every field is named: a new one that holds an id or a location
/// must be mapped here.)
impl forge_ir::body_cache::SymbolRefs for CompiledFunction {
    fn map_symbols(&mut self, map: &mut dyn FnMut(Symbol) -> Option<Symbol>) -> bool {
        let CompiledFunction {
            code: _,
            relocs,
            align: _,
            unwind,
            num_insts: _,
            lsda: _,
            lines: _, // `map_locs`
            cold: _,
            debug_frame_base: _,
            debug_slots: _,
            debug_slot_ranges: _,
            jump_tables: _,
            lsda_relocs,
            personality: _,
            constants: _,
        } = self;
        for r in relocs {
            r.target = match r.target {
                RelocTarget::Func(id) => match map(Symbol::Func(id)) {
                    Some(Symbol::Func(g)) => RelocTarget::Func(g),
                    _ => return false,
                },
                RelocTarget::Data(id) => match map(Symbol::Data(id)) {
                    Some(Symbol::Data(d)) => RelocTarget::Data(d),
                    _ => return false,
                },
                RelocTarget::LibCall(_)
                | RelocTarget::WasmStackPointer
                | RelocTarget::WasmIndirectTable
                | RelocTarget::WasmType(_)
                | RelocTarget::WasmUmulhi64
                | RelocTarget::WasmTlsBase
                | RelocTarget::WasmCppException => continue,
            };
        }
        for (_, ty) in lsda_relocs {
            match map(Symbol::Data(*ty)) {
                Some(Symbol::Data(d)) => *ty = d,
                _ => return false,
            }
        }
        match unwind {
            UnwindInfo::WindowsX64 { record: _, code_len: _, ranges: _, cxx } => {
                for handler in cxx.iter_mut().flat_map(|cxx| &mut cxx.try_blocks).flat_map(|t| &mut t.handlers) {
                    if let Some(td) = &mut handler.type_descriptor {
                        match map(Symbol::Data(*td)) {
                            Some(Symbol::Data(d)) => *td = d,
                            _ => return false,
                        }
                    }
                }
            }
            UnwindInfo::None
            | UnwindInfo::CompactUnwind(_)
            | UnwindInfo::CompactUnwindAt { .. }
            | UnwindInfo::DwarfCfi(_)
            | UnwindInfo::WindowsArm64 { .. }
            | UnwindInfo::Wasm { .. } => {}
        }
        true
    }

    fn map_locs(&mut self, map: &mut dyn FnMut(u64) -> Option<u64>) -> bool {
        self.lines.iter_mut().all(|(_, loc)| map(*loc).map(|l| *loc = l).is_some())
    }
}

/// A call instruction with an unwind edge: byte offsets in the function's code.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct CallSite {
    /// Offset of the call instruction.
    pub start: u32,
    /// Length of the call instruction.
    pub len: u32,
    /// Offset of the landing pad.
    pub pad: u32,
    /// What the landing pad does: the [`forge_ir::InstData::Invoke`]
    /// action (0: a cleanup; 1: it catches everything; more: an entry of
    /// the function's [`EhTable`]).
    pub action: u32,
}

/// Include a gap that cannot unwind in a neighbouring call site's range.
pub fn coalesce_call_sites(sites: &mut Vec<CallSite>, code_len: u32, mut non_call_gap: impl FnMut(u32, u32) -> bool) {
    sites.sort_unstable_by_key(|s| s.start);
    let mut kept = 0;
    let mut end = 0;
    for i in 0..sites.len() {
        let mut site = sites[i];
        let next_end = site.start + site.len;
        if non_call_gap(end, site.start) {
            if kept > 0 && (sites[kept - 1].pad, sites[kept - 1].action) == (site.pad, site.action) {
                sites[kept - 1].len = next_end - sites[kept - 1].start;
                end = next_end;
                continue;
            }
            site.start = end;
            site.len = next_end - end;
        }
        sites[kept] = site;
        kept += 1;
        end = next_end;
    }
    sites.truncate(kept);
    if let Some(last) = sites.last_mut()
        && non_call_gap(end, code_len)
    {
        last.len = code_len - last.start;
    }
}

fn uleb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            break;
        }
        out.push(b | 0x80);
    }
}

/// Builds the LSDA (`__gcc_except_tab` / `.gcc_except_table` contents) of a
/// function of `code_len` bytes whose pads use actions 0 and 1 only (see
/// [`build_lsda_eh`]).
pub fn build_lsda(sites: &mut [CallSite], code_len: u32) -> Vec<u8> {
    build_lsda_eh(sites, code_len, None).0
}

fn sleb(out: &mut Vec<u8>, mut v: i64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if (v == 0 && b & 0x40 == 0) || (v == -1 && b & 0x40 != 0) {
            out.push(b);
            break;
        }
        out.push(b | 0x80);
    }
}

fn uleb_len(v: u64) -> usize {
    let mut out = Vec::new();
    uleb(&mut out, v);
    out.len()
}

/// Builds the LSDA (`__gcc_except_tab` / `.gcc_except_table` contents) of a
/// function of `code_len` bytes in the format the Itanium personality
/// routines read (`rust_eh_personality` and `__gxx_personality_v0`):
///
/// * landing pads relative to the function start, a call-site table in
///   ULEB128 covering the whole function (ranges without a landing pad say
///   "keep unwinding"; an address missing from the table would mean
///   "terminate");
/// * an action record chain per action of the call sites: one record per
///   clause, in order, with the selector [`EhLayout`] gives it as filter,
///   then one with filter 0 if the pad is also a cleanup;
/// * the type table of `eh`'s types, the last one first (indexed back
///   from its end: `catch T` of type `ty` selects `ty + 1`), and a null
///   entry before them for the catch-alls;
/// * the exception specifications of the filters after it.
///
/// Without types the table holds the null entry only, `DW_EH_PE_udata4`
/// (what Rust functions have always had). With types, it is aligned to 4
/// bytes and encoded `DW_EH_PE_indirect | DW_EH_PE_pcrel |
/// DW_EH_PE_sdata4`: each entry is left 0 and is the target of one of the
/// returned relocations, `(offset, type)`, which the object writer turns
/// into a PC-relative reference to a slot holding the type's address
/// (`DW.ref.<type>` on ELF, the GOT on Mach-O).
pub fn build_lsda_eh(sites: &mut [CallSite], code_len: u32, eh: Option<&EhTable>) -> (Vec<u8>, Vec<(u32, DataId)>) {
    const DW_EH_PE_OMIT: u8 = 0xff;
    const DW_EH_PE_ULEB128: u8 = 0x01;
    const DW_EH_PE_UDATA4: u8 = 0x03;
    const DW_EH_PE_INDIRECT_PCREL_SDATA4: u8 = 0x9b;
    sites.sort_by_key(|s| s.start);
    let layout = EhLayout::of_table(eh);
    let content = |action: u32| -> Option<EhAction> {
        EhAction::fixed(action).or_else(|| eh.and_then(|t| t.actions.get(action.checked_sub(forge_ir::FIRST_TABLE_ACTION)? as usize).cloned()))
    };
    // Action records, one chain per action, in the order of first use.
    let mut actions: Vec<u8> = Vec::new();
    let mut chains: Vec<(u32, u64)> = Vec::new();
    let (mut catch_all, mut filter) = (false, false);
    let mut chain = |action: u32, actions: &mut Vec<u8>| -> u64 {
        if action == forge_ir::ACTION_CLEANUP {
            return 0;
        }
        if let Some(&(_, at)) = chains.iter().find(|c| c.0 == action) {
            return at;
        }
        let Some(a) = content(action).filter(|a| !a.clauses.is_empty()) else { return 0 };
        let at = 1 + actions.len() as u64;
        let n = a.clauses.len() + usize::from(a.cleanup);
        for (k, c) in a.clauses.iter().enumerate() {
            catch_all |= *c == EhClause::CatchAll;
            filter |= matches!(c, EhClause::Filter(_));
            sleb(actions, i64::from(layout.selector(c)));
            // The next record follows this byte.
            sleb(actions, if k + 1 < n { 1 } else { 0 });
        }
        if a.cleanup {
            actions.extend_from_slice(&[0, 0]);
        }
        chains.push((action, at));
        at
    };
    let mut cs = Vec::new();
    let mut at = 0u32;
    let entry = |cs: &mut Vec<u8>, start: u32, len: u32, pad: u32, action: u64| {
        uleb(cs, start as u64);
        uleb(cs, len as u64);
        uleb(cs, pad as u64);
        uleb(cs, action);
    };
    for s in sites.iter() {
        if s.start > at {
            entry(&mut cs, at, s.start - at, 0, 0);
        }
        let a = chain(s.action, &mut actions);
        entry(&mut cs, s.start, s.len, s.pad, a);
        at = s.start + s.len;
    }
    if code_len > at {
        entry(&mut cs, at, code_len - at, 0, 0);
    }
    let types: &[DataId] = eh.map_or(&[], |t| &t.types);
    // A filter's list sits after the type table, found from its base: a
    // table without one would look corrupt to the personality routine.
    let has_ttype = catch_all || filter || !types.is_empty();
    let entries = types.len() + usize::from(catch_all);
    let mut cs_len = Vec::new();
    uleb(&mut cs_len, cs.len() as u64);
    let mut out = Vec::new();
    out.push(DW_EH_PE_OMIT); // landing pads are relative to the function start
    if !has_ttype {
        out.push(DW_EH_PE_OMIT);
        out.push(DW_EH_PE_ULEB128);
        out.extend_from_slice(&cs_len);
        out.extend_from_slice(&cs);
        out.extend_from_slice(&actions);
        return (out, Vec::new());
    }
    // From the call-site encoding to the end of the action table.
    let body = 1 + cs_len.len() + cs.len() + actions.len();
    // Padding that puts the type table at a multiple of 4 (only with
    // types: Rust's tables have never had any); the ULEB128 of the
    // offset to the table's end depends on it, and it on that.
    let pad = if types.is_empty() {
        0
    } else {
        (0..).find(|&pad| (2 + uleb_len((body + pad + 4 * entries) as u64) + body + pad) % 4 == 0).unwrap()
    };
    out.push(if types.is_empty() { DW_EH_PE_UDATA4 } else { DW_EH_PE_INDIRECT_PCREL_SDATA4 });
    uleb(&mut out, (body + pad + 4 * entries) as u64);
    out.push(DW_EH_PE_ULEB128);
    out.extend_from_slice(&cs_len);
    out.extend_from_slice(&cs);
    out.extend_from_slice(&actions);
    out.resize(out.len() + pad, 0);
    let ttype_at = out.len();
    // Entry `p` from the start has type number `entries - 1 - p`; the
    // null entry of the catch-alls comes first.
    let mut relocs = Vec::with_capacity(types.len());
    for p in 0..entries {
        let filter = entries - p;
        if filter <= types.len() {
            relocs.push(((ttype_at + 4 * p) as u32, types[filter - 1]));
        }
    }
    out.resize(ttype_at + 4 * entries, 0);
    out.extend_from_slice(&layout.filters);
    (out, relocs)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CodegenError {
    /// The IR uses a feature this backend does not support (yet).
    Unsupported(String),
    /// The ABI cannot express the signature (e.g. too many return values).
    Abi(String),
    /// Malformed input or internal consistency failure.
    Invalid(String),
    /// The register allocator failed (too many simultaneously live fixed operands).
    RegAlloc(String),
}

impl fmt::Display for CodegenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CodegenError::Unsupported(s) => write!(f, "unsupported: {s}"),
            CodegenError::Abi(s) => write!(f, "ABI error: {s}"),
            CodegenError::Invalid(s) => write!(f, "invalid input: {s}"),
            CodegenError::RegAlloc(s) => write!(f, "register allocation failed: {s}"),
        }
    }
}
impl std::error::Error for CodegenError {}

/// Per-thread scratch state reused across function compilations so the
/// steady state allocates (almost) nothing.
#[derive(Default)]
pub struct CodegenContext {
    isa_scratch: Option<Box<dyn Any + Send>>,
    /// Scratch for the i128 legalizer.
    pub legalize: crate::legalize::LegalizeScratch,
    /// Fast `-O0` codegen mode: skip non-essential machine optimization passes
    /// while preserving ABI, unwind info, debug line tables, and frame safety.
    pub fast: bool,
    /// Building a PGO-instrumented training binary (`PgoMode::Gen`): skip
    /// speed-only post-RA machine optimization passes that cost compile time
    /// without materially affecting training speed or profile counters.
    pub pgo_gen: bool,
    /// Preserve x86-64 ELF jump-table references for post-link tools.
    pub relocatable_jump_tables: bool,
    /// Whether the function is cold enough to skip optional fetch padding:
    /// placed in a cold section by the caller's layout, or (without one) a
    /// `cold` declaration that a measured hot PGO entry count overrides.
    /// `noreturn` alone never skips: diverging (`-> !`) functions commonly
    /// host hot loops. `None` lets the target infer the same predicate.
    /// Targets apply it only where cold text is link-isolated from hot text.
    pub function_cold: Option<bool>,
}

impl CodegenContext {
    pub fn new() -> Self {
        Self::default()
    }
    /// The ISA-specific scratch of type `T`, created on first use.
    pub fn isa_scratch<T: Any + Send + Default>(&mut self) -> &mut T {
        let fresh = match &self.isa_scratch {
            Some(b) => !b.is::<T>(),
            None => true,
        };
        if fresh {
            self.isa_scratch = Some(Box::new(T::default()));
        }
        self.isa_scratch.as_mut().unwrap().downcast_mut::<T>().unwrap()
    }
    /// Takes the ISA scratch out (so it can be borrowed alongside other
    /// fields); put it back with [`CodegenContext::put_isa_scratch`].
    pub fn take_isa_scratch<T: Any + Send + Default>(&mut self) -> Box<T> {
        match self.isa_scratch.take() {
            Some(b) => b.downcast::<T>().unwrap_or_default(),
            None => Box::default(),
        }
    }
    pub fn put_isa_scratch<T: Any + Send>(&mut self, b: Box<T>) {
        self.isa_scratch = Some(b);
    }
}

/// An instruction-set backend. Object safe; shared by all compilation
/// threads.
pub trait TargetIsa: Send + Sync {
    fn name(&self) -> &'static str;
    fn triple(&self) -> &Triple;
    /// Configuration beyond the triple that selects machine instructions.
    /// Backends opt into persistent code caching by providing this key.
    fn cache_features(&self) -> Option<u64> {
        None
    }
    /// Whether bytes summed into 32-bit lanes take one instruction (AArch64
    /// `udot`). The optimizer reads it as `ModuleDecls::dot_product`.
    fn dot_product(&self) -> bool {
        false
    }
    fn pointer_bytes(&self) -> u32 {
        8
    }
    /// Compiles one function. `decls` describes every symbol the function
    /// may reference; it is shared read-only between threads.
    fn compile_function(
        &self,
        decls: &ModuleDecls,
        func: &Function,
        ctx: &mut CodegenContext,
    ) -> Result<CompiledFunction, CodegenError>;
}

#[cfg(test)]
mod literal256_tests {
    use super::*;

    #[test]
    fn literal256_intern_and_append_aligns_to_32_bytes() {
        let mut pool = Vec::new();
        let i0 = intern_literal(&mut pool, 0x1122_3344, 4);
        let i1 = intern_literal256(&mut pool, 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10, 0x1112_1314_1516_1718_191a_1b1c_1d1e_1f20, 32);
        let i2 = intern_literal(&mut pool, 0xaabb_ccdd_eeff_0011, 16);
        // Re-interning the same 32-byte literal reuses the entry.
        assert_eq!(
            intern_literal256(&mut pool, 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10, 0x1112_1314_1516_1718_191a_1b1c_1d1e_1f20, 32),
            i1
        );
        // Same low 128 bits with different high 128 bits does not collide.
        let i3 = intern_literal(&mut pool, 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10, 16);
        assert_ne!(i3, i1);

        let mut code = vec![0x90; 13];
        let align = append_literals(&mut code, &mut pool, 0xCC);
        assert_eq!(align, 32);
        assert_eq!(pool[i1 as usize].offset, 32);
        assert_eq!(pool[i2 as usize].offset, 64);
        assert_eq!(pool[i3 as usize].offset, 80);
        assert_eq!(pool[i0 as usize].offset, 96);
        assert_eq!(&code[32..48], &0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10u128.to_le_bytes());
        assert_eq!(&code[48..64], &0x1112_1314_1516_1718_191a_1b1c_1d1e_1f20u128.to_le_bytes());
    }

    #[test]
    fn literal512_intern_and_append_aligns_to_64_bytes() {
        let words = [
            0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10,
            0x1112_1314_1516_1718_191a_1b1c_1d1e_1f20,
            0x2122_2324_2526_2728_292a_2b2c_2d2e_2f30,
            0x3132_3334_3536_3738_393a_3b3c_3d3e_3f40,
        ];
        let mut pool = Vec::new();
        let i0 = intern_literal(&mut pool, 0x1122_3344, 4);
        let i1 = intern_literal512(&mut pool, words, 64);
        let i2 = intern_literal256(&mut pool, words[0], words[1], 32);
        let i3 = intern_literal(&mut pool, words[0], 16);
        // The same 64 bytes reuse their entry.
        assert_eq!(intern_literal512(&mut pool, words, 64), i1);
        // The same low words with other upper words are other literals.
        assert!(i1 != i2 && i2 != i3 && i1 != i3);
        let mut other = words;
        other[3] ^= 1;
        let i4 = intern_literal512(&mut pool, other, 64);
        assert_ne!(i4, i1);
        // A narrower literal has no upper words, whichever way it is interned.
        assert_eq!(intern_literal512(&mut pool, [words[0], words[1], 0, 0], 32), i2);
        assert_eq!(intern_literal512(&mut pool, [words[0], 0, 0, 0], 16), i3);
        assert_eq!(pool.len(), 5);

        let mut code = vec![0x90; 13];
        let align = append_literals(&mut code, &mut pool, 0xCC);
        assert_eq!(align, 64);
        assert!(code[13..64].iter().all(|&b| b == 0xCC));
        // Widest first: each entry is aligned to its own size.
        assert_eq!(pool[i1 as usize].offset, 64);
        assert_eq!(pool[i4 as usize].offset, 128);
        assert_eq!(pool[i2 as usize].offset, 192);
        assert_eq!(pool[i3 as usize].offset, 224);
        assert_eq!(pool[i0 as usize].offset, 240);
        assert_eq!(code.len(), 244);
        for (i, word) in words.iter().enumerate() {
            assert_eq!(&code[64 + 16 * i..80 + 16 * i], &word.to_le_bytes());
        }
        assert_eq!(&code[176..192], &other[3].to_le_bytes());
        assert_eq!(&code[192..208], &words[0].to_le_bytes());
        assert_eq!(&code[208..224], &words[1].to_le_bytes());
        assert_eq!(&code[224..240], &words[0].to_le_bytes());
        assert_eq!(&code[240..244], &0x1122_3344u32.to_le_bytes());
    }

    /// A pool without a 64-byte entry is laid out as it was before the
    /// pool could hold one.
    #[test]
    fn literal_pools_without_wide_entries_are_unchanged() {
        let mut pool = Vec::new();
        let a = intern_literal(&mut pool, 0xdead_beef, 4);
        let b = intern_literal(&mut pool, 0x0123_4567_89ab_cdef, 8);
        let c = intern_literal(&mut pool, 0xdead_beef, 8);
        assert_eq!(a, c, "one entry, at its widest load");
        let mut code = vec![0x90; 5];
        assert_eq!(append_literals(&mut code, &mut pool, 0xCC), 8);
        assert_eq!((pool[a as usize].offset, pool[b as usize].offset), (8, 16));
        assert_eq!(code.len(), 24);
        assert!(pool.iter().all(|l| l.hi == 0 && l.upper == [0; 2]));

        let mut empty: Vec<Literal> = Vec::new();
        let mut code = vec![0x90; 5];
        assert_eq!(append_literals(&mut code, &mut empty, 0xCC), 4);
        assert_eq!(code.len(), 8);
    }
}
#[cfg(test)]
mod symbol_refs_tests {
    use super::*;
    use forge_ir::body_cache::SymbolRefs;

    #[test]
    fn compiled_function_renames_relocations_and_catch_types() {
        let reloc = |target| Reloc { offset: 0, kind: RelocKind::X86CallPc32, target, addend: 0 };
        let handler = |d: Option<u32>| CxxHandler { adjectives: 0, type_descriptor: d.map(DataId), catch_obj: 0, handler: 0, frame: 0 };
        let mut cf = CompiledFunction {
            relocs: vec![
                reloc(RelocTarget::Func(FuncId(5))),
                reloc(RelocTarget::Data(DataId(7))),
                reloc(RelocTarget::LibCall(LibCall::Memcpy)),
            ],
            unwind: UnwindInfo::WindowsX64 {
                record: Vec::new(),
                code_len: 0,
                ranges: Vec::new(),
                cxx: Some(Box::new(CxxFuncInfo {
                    try_blocks: vec![CxxTryBlock { try_low: 0, try_high: 0, catch_high: 1, handlers: vec![handler(Some(7)), handler(None)] }],
                    ..Default::default()
                })),
            },
            ..Default::default()
        };
        // Module ids to local indices and back.
        let local = |r| match r {
            Symbol::Func(FuncId(5)) => Some(Symbol::Func(FuncId(0))),
            Symbol::Data(DataId(7)) => Some(Symbol::Data(DataId(0))),
            _ => None,
        };
        let shifted = |r| match r {
            Symbol::Func(FuncId(0)) => Some(Symbol::Func(FuncId(9))),
            Symbol::Data(DataId(0)) => Some(Symbol::Data(DataId(2))),
            _ => None,
        };
        assert!(cf.map_symbols(&mut |r| local(r)));
        assert_eq!(cf.relocs[0].target, RelocTarget::Func(FuncId(0)));
        assert_eq!(cf.relocs[1].target, RelocTarget::Data(DataId(0)));
        assert!(cf.map_symbols(&mut |r| shifted(r)));
        assert_eq!(cf.relocs[0].target, RelocTarget::Func(FuncId(9)));
        assert_eq!(cf.relocs[1].target, RelocTarget::Data(DataId(2)));
        assert_eq!(cf.relocs[2].target, RelocTarget::LibCall(LibCall::Memcpy));
        let UnwindInfo::WindowsX64 { cxx: Some(info), .. } = &cf.unwind else { unreachable!() };
        assert_eq!(info.try_blocks[0].handlers[0].type_descriptor, Some(DataId(2)));
        assert_eq!(info.try_blocks[0].handlers[1].type_descriptor, None);
        // A name outside the table: refused.
        assert!(!cf.clone().map_symbols(&mut |r| local(r)));
    }
}

#[cfg(test)]
mod cache_tests {
    use super::*;

    /// Machine code from the function cache names the symbols of the module
    /// it is used in, in its relocations and in its handler tables, and its
    /// line table has that module's source locations.
    #[test]
    fn cached_code_gets_the_ids_of_the_current_module() {
        use forge_ir::body_cache::{BodyCacheOptions, FunctionCache, with_body_cache_opts};
        let dir = std::env::temp_dir().join(format!("forge-cached-code-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let options = BodyCacheOptions { allow_non_whole_program: true, allow_debug: true, min_funcs: 1, min_insts: 1, verify: false };
        let text = "decl @callee() import\ndecl @other() import\ndata @typeinfo import data align 8 zero 8\n\
            data @table import data align 8 zero 8\ndata @unused import data align 8 zero 8\n\
            func @f() -> ptr export {\nblock0:\n  call @callee()\n  t = symbol_addr @typeinfo\n  p = symbol_addr @table\n  store t, p\n  return p\n}\n";
        let added = "decl @added() import\ndecl @added_too() import\ndata @added_data import data align 8 zero 8\n";
        // The line of each instruction of `f`, `line` being the first's.
        let loc = |line: usize, i: usize| forge_ir::pack_loc(line as u32 % 3, (line + i / 2) as u32, 1);
        // The code of `f`, which names `callee` and two objects.
        let code = |m: &forge_ir::Module, callee: &str, typeinfo: &str, line: usize| {
            let reloc = |target| Reloc { offset: 1, kind: RelocKind::Abs64, target, addend: 3 };
            let handler = |type_descriptor| CxxHandler { adjectives: 8, type_descriptor, catch_obj: 0, handler: 4, frame: 5 };
            let typeinfo = m.decls.data_by_name(typeinfo).unwrap();
            let handlers = vec![handler(Some(typeinfo)), handler(None)];
            let cxx = CxxFuncInfo {
                try_blocks: vec![CxxTryBlock { try_low: 0, try_high: 0, catch_high: 1, handlers }],
                ..Default::default()
            };
            CompiledFunction {
                code: vec![0x90; 16],
                relocs: vec![
                    reloc(RelocTarget::Func(m.decls.func_by_name(callee).unwrap())),
                    reloc(RelocTarget::Data(m.decls.data_by_name("table").unwrap())),
                    reloc(RelocTarget::WasmType(1)),
                ],
                unwind: UnwindInfo::WindowsX64 { record: vec![1], code_len: 16, ranges: vec![], cxx: Some(Box::new(cxx)) },
                lsda_relocs: vec![(4, typeinfo)],
                lines: vec![(0, loc(line, 0)), (5, loc(line, 2)), (9, loc(line, 0))],
                ..Default::default()
            }
        };
        let run = |name: &str, text: &str, callee: &str, typeinfo: &str| {
            let mut m = forge_ir::parse::parse_module(text).unwrap();
            let f = m.decls.func_by_name("f").unwrap();
            // Every module has its `f` on other lines of another file.
            let line = text.lines().count();
            let body = m.bodies[f.index()].as_mut().unwrap();
            body.locs = (0..body.insts.len()).map(|i| loc(line, i)).collect();
            let code = code(&m, callee, typeinfo, line);
            with_body_cache_opts(Some(dir.join(name)), options, || {
                let cache = FunctionCache::open(&m, "codegen", || 0u8).unwrap();
                let key = cache.key(f, m.body(f).unwrap(), &m.decls).unwrap();
                let saved = cache.restore::<CompiledFunction>(&key);
                if let Some(saved) = &saved {
                    assert_eq!(format!("{saved:?}"), format!("{code:?}"));
                }
                cache.record(&key, &code);
                cache.publish();
                saved.is_some()
            })
            .0
        };
        let moved = format!("{added}{text}");
        assert!(!run("a", text, "callee", "typeinfo"));
        assert!(run("a", &moved, "callee", "typeinfo"));
        assert!(run("a", text, "callee", "typeinfo"));
        // A symbol `f` does not name is one its key says nothing about.
        for (name, callee, typeinfo) in [("b", "other", "typeinfo"), ("c", "callee", "unused")] {
            assert!(!run(name, text, callee, typeinfo));
            assert!(!run(name, text, callee, typeinfo));
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[cfg(test)]
mod lsda_tests {
    use forge_ir::{DataId, EhAction, EhClause, EhTable, Personality};

    use super::*;

    fn read_uleb(b: &[u8], at: &mut usize) -> u64 {
        let (mut v, mut shift) = (0u64, 0);
        loop {
            let x = b[*at];
            *at += 1;
            v |= u64::from(x & 0x7f) << shift;
            shift += 7;
            if x & 0x80 == 0 {
                return v;
            }
        }
    }

    fn read_sleb(b: &[u8], at: &mut usize) -> i64 {
        let (mut v, mut shift) = (0i64, 0);
        loop {
            let x = b[*at];
            *at += 1;
            v |= i64::from(x & 0x7f) << shift;
            shift += 7;
            if x & 0x80 == 0 {
                if shift < 64 && x & 0x40 != 0 {
                    v |= -1 << shift;
                }
                return v;
            }
        }
    }

    /// What `__gxx_personality_v0` reads: the TType base, and per call
    /// site `(start, len, pad, filters of its action chain)`.
    struct Parsed {
        ttbase: Option<usize>,
        encoding: u8,
        sites: Vec<(u64, u64, u64, Vec<i64>)>,
    }

    fn parse(b: &[u8]) -> Parsed {
        assert_eq!(b[0], 0xff, "landing pads relative to the function");
        let encoding = b[1];
        let mut at = 2;
        let ttbase = (encoding != 0xff).then(|| {
            let off = read_uleb(b, &mut at) as usize;
            at + off
        });
        assert_eq!(b[at], 0x01, "ULEB128 call sites");
        at += 1;
        let len = read_uleb(b, &mut at) as usize;
        let actions = at + len;
        let mut sites = Vec::new();
        while at < actions {
            let start = read_uleb(b, &mut at);
            let len = read_uleb(b, &mut at);
            let pad = read_uleb(b, &mut at);
            let action = read_uleb(b, &mut at) as usize;
            let mut filters = Vec::new();
            if action != 0 {
                let mut p = actions + action - 1;
                loop {
                    filters.push(read_sleb(b, &mut p));
                    let disp_at = p;
                    let disp = read_sleb(b, &mut p);
                    if disp == 0 {
                        break;
                    }
                    p = (disp_at as i64 + disp) as usize;
                }
            }
            sites.push((start, len, pad, filters));
        }
        Parsed { ttbase, encoding, sites }
    }

    #[test]
    fn rust_tables_keep_their_bytes() {
        let site = |start, len, pad, action| CallSite { start, len, pad, action };
        let cleanup = [0xff, 0xff, 0x01, 0x08, 0, 4, 8, 0, 4, 8, 0, 0];
        let catch_all = [0xff, 0x03, 0x10, 0x01, 0x08, 0, 4, 8, 1, 4, 8, 0, 0, 1, 0, 0, 0, 0, 0];
        for eh in [None, Some(EhTable::new(Personality::Rust))] {
            let (b, r) = build_lsda_eh(&mut [site(0, 4, 8, 0)], 12, eh.as_ref());
            assert_eq!(b, cleanup);
            assert!(r.is_empty());
            let (b, r) = build_lsda_eh(&mut [site(0, 4, 8, 1)], 12, eh.as_ref());
            assert_eq!(b, catch_all);
            assert!(r.is_empty());
        }
        assert_eq!(build_lsda(&mut [site(0, 4, 8, 1)], 12), catch_all);
    }

    /// `catch (int)`, `catch (Derived)` then `catch (Base&)`, `catch
    /// (...)`, a cleanup that catches int, and `throw()`.
    #[test]
    fn typed_clauses_filters_and_type_table() {
        let (int, derived, base) = (DataId(7), DataId(3), DataId(9));
        let a = |cleanup, clauses| EhAction { cleanup, clauses };
        let eh = EhTable {
            personality: Personality::Cxx,
            types: vec![int, derived, base],
            actions: vec![
                a(false, vec![EhClause::Catch(0)]),
                a(false, vec![EhClause::Catch(1), EhClause::Catch(2)]),
                a(true, vec![EhClause::Catch(0)]),
                a(false, vec![EhClause::Filter(Vec::new())]),
            ],
        };
        let site = |start, action| CallSite { start, len: 4, pad: 100 + start, action };
        let mut sites = [site(0, 2), site(8, 3), site(16, 1), site(24, 4), site(32, 5), site(40, 0)];
        let (b, relocs) = build_lsda_eh(&mut sites, 48, Some(&eh));
        let p = parse(&b);
        assert_eq!(p.encoding, 0x9b, "DW_EH_PE_indirect | pcrel | sdata4");
        let ttbase = p.ttbase.unwrap();
        // Typed entries, then the catch-all's null one: 4 entries, aligned.
        let table = ttbase - 16;
        assert_eq!(table % 4, 0);
        assert!(b[table..ttbase].iter().all(|&x| x == 0));
        // Entry `k` (from 1, back from TTBase) is type `k - 1`: what
        // `eh_typeid` gives.
        for (ty, &d) in eh.types.iter().enumerate() {
            let k = EhLayout::type_selector(ty as u32) as usize;
            assert!(relocs.contains(&((ttbase - 4 * k) as u32, d)), "{ty}: {relocs:?}");
        }
        assert_eq!(relocs.len(), 3);
        // The filters of each call site's chain: the selectors.
        let filters: Vec<(u64, Vec<i64>)> = p.sites.iter().filter(|s| s.2 != 0).map(|s| (s.0, s.3.clone())).collect();
        assert_eq!(
            filters,
            [(0, vec![1]), (8, vec![2, 3]), (16, vec![4]), (24, vec![1, 0]), (32, vec![-1]), (40, vec![])]
        );
        // The call sites cover the function, pads relative to its start.
        let mut end = 0;
        for &(start, len, pad, _) in &p.sites {
            assert_eq!(start, end);
            assert!(pad == 0 || pad == 100 + start);
            end = start + len;
        }
        assert_eq!(end, 48);
        // `throw()`'s list follows the type table: just its terminator.
        assert_eq!(&b[ttbase..], [0]);
    }

    /// `throw()` alone: no types, but its list needs the type table's base.
    #[test]
    fn filter_only_tables_keep_a_type_base() {
        let eh = EhTable {
            personality: Personality::Cxx,
            types: Vec::new(),
            actions: vec![EhAction { cleanup: false, clauses: vec![EhClause::Filter(Vec::new())] }],
        };
        let mut sites = [CallSite { start: 0, len: 4, pad: 8, action: 2 }];
        let (b, relocs) = build_lsda_eh(&mut sites, 12, Some(&eh));
        let p = parse(&b);
        assert_eq!(p.encoding, 0x03, "no type entries to relocate");
        assert!(relocs.is_empty());
        let ttbase = p.ttbase.expect("a type table base");
        assert_eq!(&b[ttbase..], [0]);
        assert_eq!(p.sites[0].3, [-1]);
    }

    /// The type table stays aligned however long the ULEB128 of its offset.
    #[test]
    fn type_table_alignment_across_uleb_sizes() {
        let eh = EhTable {
            personality: Personality::Cxx,
            types: vec![DataId(1)],
            actions: vec![EhAction { cleanup: true, clauses: vec![EhClause::Catch(0)] }],
        };
        let mut seen = std::collections::BTreeSet::new();
        for n in 1..80u32 {
            let mut sites: Vec<CallSite> = (0..n).map(|k| CallSite { start: 8 * k, len: 4, pad: 4 * n * 8 + k, action: 2 }).collect();
            let (b, relocs) = build_lsda_eh(&mut sites, 8 * n, Some(&eh));
            let p = parse(&b);
            let ttbase = p.ttbase.unwrap();
            assert_eq!(ttbase % 4, 0, "{n}");
            assert_eq!(relocs, [((ttbase - 4) as u32, DataId(1))], "{n}");
            assert!(p.sites.iter().filter(|s| s.2 != 0).all(|s| s.3 == [1, 0]));
            let mut at = 2;
            read_uleb(&b, &mut at);
            seen.insert(at - 2);
        }
        assert_eq!(seen.into_iter().collect::<Vec<_>>(), [1, 2], "both ULEB128 sizes");
    }
}
