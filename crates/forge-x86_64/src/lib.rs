//! # forge-x86_64
//!
//! The x86-64 backend of Forge (System V on macOS/Linux, Win64 on Windows GNU/MSVC).
//!
//! The usual pipeline per function, shared with the AArch64 backend, is (i128
//! legalization) -> instruction selection ([`lower`]) -> register
//! allocation (`forge_codegen::regalloc`) -> frame layout and encoding
//! ([`emit`]). On MSVC, a function with unwind edges is first outlined into
//! a parent and funclets. Each piece is legalized and compiled separately,
//! then assembled into one function for C++ EH (`funclets`).
//!
//! * [`inst`]: machine instructions in three-address form; the emitter turns
//!   them into two-address x86 code (the allocator is asked to put the
//!   result in the first input's register; r11 and the per-function SSE scratch
//!   register are reserved for the cases where it could not). Fixed registers
//!   (rax/rdx for `div`/`mul`,
//!   `cl` for shifts, rax for `cmpxchg`) are physical operands surrounded by
//!   moves.
//! * [`abi`]: System V and Win64 argument classification.
//! * `funclets`: MSVC C++ EH assembly, including call-site states, catch
//!   handlers, and cleanup actions for `__CxxFrameHandler3`.
//! * [`lower`]: instruction selection (`lea` address arithmetic, immediate
//!   and memory operands, compare/test + `jcc`/`setcc`/`cmov` fusion, SSE
//!   scalar floats, SSE vectors with a lane-wise fallback).
//! * [`emit`]: frame layout (rbp frames, described by a compact unwind
//!   encoding that the ELF writer turns into `.eh_frame`), allocator edits,
//!   encoding ([`encode`]), RIP-relative literal pool, call sites of
//!   invoking calls for the LSDA (`panic=unwind` on Mach-O, ELF and Windows GNU COFF).
//!
//! Darwin and Linux differ in two places: on ELF the address of an exported
//! symbol is loaded from the GOT (it can be preempted in a shared object),
//! and a thread-local is reached with the ELF model [`TlsOptions`] picks
//! (local exec, initial exec, or the general-dynamic `lea rdi, sym@TLSGD` /
//! `call __tls_get_addr`) instead of a Mach-O TLV descriptor.
//!
//! Baseline: x86-64-v2 (SSSE3, SSE4.1/4.2, POPCNT) for the code the backend
//! itself selects. Tests: `tests/encoding.rs` (bytes against the system
//! assembler) and `crates/forge/tests` run with
//! `FORGE_TEST_TRIPLE=x86_64-apple-darwin` (Rosetta 2) or, for Linux,
//! `FORGE_LINUX_ARCH=amd64 scripts/linux/test-e2e.sh` (a container).

/// Calls to functions with this prefix are single instructions the backend
/// emits in place of the call. CPUID/XGETBV take their arguments in the
/// call ABI registers, use eax/ecx for the instruction, and return in the
/// Forge result registers (System V-style: rax/rdx); SSE min/max use
/// ordinary vector operands:
///
/// * `__forge_x86_cpuid(leaf: i32, subleaf: i32) -> (i64, i64)`: `cpuid`;
///   the results are `eax | ebx << 32` and `ecx | edx << 32`.
/// * `__forge_x86_xgetbv(xcr: i32) -> i64`: `xgetbv`, `eax | edx << 32`.
/// * `__forge_x86_{min,max}{ps,ss,pd,sd}(v128, v128) -> v128`: native SSE
///   semantics, including second-operand NaNs/zeros and scalar upper lanes.
/// * `__forge_x86_cvt{,t}{ps,pd}2dq(v128) -> v128`: packed float-to-i32
///   conversions with native rounding, invalid-input and upper-lane behavior.
/// * `__forge_x86_cvt{,t}{ss,sd}2si{,64}(v128) -> i32|i64`: scalar float-to-int conversions.
/// * `__forge_x86_{rcp,rsqrt}{ps,ss}(v128) -> v128`: native estimates;
///   scalar forms preserve the source vector's upper lanes.
/// * `__forge_x86_cmp{ps,ss,pd,sd}_<predicate>(v128, v128) -> v128`:
///   native legacy SSE comparisons (predicates 0 through 7).
/// * `__forge_x86_ps{ll,rl,ra}{w,d,q}(v128, v128) -> v128`: SSE2 packed
///   shifts using the low 64 bits of the count (no arithmetic qword form).
/// * `__forge_x86_prefetch(i64, i32, i32, i32) -> ()`: non-faulting cache
///   hint with LLVM's address, read/write intent, locality and cache type.
/// * `__forge_x86_pclmulqdq_<imm>(v128, v128) -> v128`: carry-less multiply.
/// * `__forge_x86_aes{enc,enclast,dec,declast}(v128, v128) -> v128`,
///   `__forge_x86_aesimc(v128) -> v128`,
///   `__forge_x86_aeskeygenassist_<imm>(v128) -> v128`: AES-NI instructions.
/// * `__forge_x86_sha{1nexte,1msg1,1msg2,256msg1,256msg2}(v128, v128) -> v128`,
///   `__forge_x86_sha1rnds4_<imm>(v128, v128) -> v128`,
///   `__forge_x86_sha256rnds2(v128, v128, v128) -> v128`: SHA-NI instructions.
/// * `__forge_x86_crc32_{8,16,32}(i32, i{8,16,32}) -> i32`,
///   `__forge_x86_crc32_64(i64, i64) -> i64`: SSE4.2 CRC-32C accumulation.
/// * `__forge_x86_{bextr,bzhi,pdep,pext}_{32,64}(i{32,64}, i{32,64}) -> i{32,64}`:
///   BMI1/BMI2 three-operand bit manipulation instructions.
/// * `__forge_x86_{psignb,psignw,psignd,pmaddubsw,pmulhrsw,packusdw}(v128, v128) -> v128`:
///   SSSE3/SSE4.1 two-operand packed integer instructions.
/// * `__forge_x86_round{ps,pd}_<imm>(v128) -> v128`,
///   `__forge_x86_round{ss,sd}_<imm>(v128, v128) -> v128`,
///   `__forge_x86_{insertps,dpps,dppd,mpsadbw}_<imm>(v128, v128) -> v128`,
///   `__forge_x86_phminposuw(v128) -> v128`: SSE4.1 immediate and unary instructions.
pub const X86_INTRINSIC_PREFIX: &str = "__forge_x86_";

/// Calls to imports with this prefix are inline `asm!` blocks emitted in place ([`asm`]).
pub const X86_ASM_PREFIX: &str = "__forge_x86_asm_";

/// The offset of the `SymbolAddr` of the function itself that a catch
/// funclet returns: the address of its landing, which the funclet
/// assembly ([`funclets`]) fills in.
pub(crate) const LANDING_MARK: i32 = i32::MIN;

pub mod abi;
pub mod asm;
pub mod emit;
pub mod encode;
mod funclets;
pub mod inst;
pub mod lower;
pub mod regs;

use forge_codegen::{CodegenContext, CodegenError, CompiledFunction, RegEnv, TargetIsa, TlsOptions, Triple};
use forge_ir::{Function, ModuleDecls};

/// The x86-64 ISA.
pub struct X64Isa {
    triple: Triple,
    sysv_env: RegEnv,
    win64_env: RegEnv,
    darwin: bool,
    tls: TlsOptions,
}

#[derive(Default)]
struct Scratch {
    lower: lower::LowerCtx,
    emit: emit::EmitCtx,
}

impl X64Isa {
    pub fn new(triple: Triple) -> Self {
        let darwin = triple.is_darwin();
        let sysv_env = regs::reg_env();
        let win64_env = regs::win64_reg_env();
        X64Isa { triple, sysv_env, win64_env, darwin, tls: TlsOptions::default() }
    }

    /// What thread-local accesses may assume about the output (ELF only).
    pub fn with_tls(mut self, tls: TlsOptions) -> Self {
        self.tls = tls;
        self
    }

    fn elf(&self) -> bool {
        self.triple.format == forge_codegen::BinaryFormat::Elf
    }
}

impl TargetIsa for X64Isa {
    fn name(&self) -> &'static str {
        "x86_64"
    }
    fn triple(&self) -> &Triple {
        &self.triple
    }
    fn cache_features(&self) -> Option<u64> {
        // SIMD features are encoded in the input IR. The triple selects the ABI.
        Some(if self.elf() { self.tls.cache_bits() } else { 0 })
    }
    fn compile_function(
        &self,
        decls: &ModuleDecls,
        func: &Function,
        ctx: &mut CodegenContext,
    ) -> Result<CompiledFunction, CodegenError> {
        // Unwind edges in the form the lowering expects (already the case
        // for modules compiled through `forge::compile_module`).
        let split = forge_ir::unwind::needs_unwind_split(func).then(|| {
            let mut f = func.clone();
            forge_ir::unwind::split_unwind_edges(&mut f);
            f
        });
        let func = split.as_ref().unwrap_or(func);
        // MSVC C++ EH: the parent and its funclets. They are outlined before
        // `i128` is legalized (its calls no longer match `decls`), and each
        // piece is legalized on its own: the pieces keep the slots of `func`.
        if self.triple.is_msvc() && func.has_invoke() {
            let o = forge_codegen::wineh::outline(func, decls)
                .map_err(|e| CodegenError::Unsupported(format!("{}: MSVC C++ EH: {e}", func.name)))?;
            if let Some(o) = o {
                return self.compile_funclets(decls, func, &o, ctx);
            }
        }
        let legal = forge_codegen::legalize::legalize_i128(func, decls, &mut ctx.legalize)?;
        let func = legal.as_ref().unwrap_or(func);
        // Stack protector: the canary checks are ordinary IR from here on;
        // the guard load and the canary's place in the frame are ours.
        let fail = if self.triple.is_msvc() {
            forge_codegen::stack_protect::FailHandler::SecurityCheckCookie
        } else {
            forge_codegen::stack_protect::FailHandler::StackChkFail
        };
        let protected = forge_codegen::stack_protect::protect(func, fail);
        let canary_slot = protected.as_ref().map(|(_, slot)| slot.0);
        let func = protected.as_ref().map_or(func, |(f, _)| f);
        let mut s = ctx.take_isa_scratch::<Scratch>();
        let r = (|| {
            s.lower.win64 = self.triple.format == forge_codegen::BinaryFormat::Coff;
            s.lower.msvc = self.triple.is_msvc();
            s.lower.canary_slot = canary_slot;
            s.lower.tls = if self.elf() { Some(self.tls) } else { None };
            let mut l = lower::Lower { f: func, decls, c: &mut s.lower, darwin: self.darwin, cur_block: 0, cur_pos: 0 };
            l.run()?;
            let env = if abi::uses_win64(&func.sig, s.lower.win64) { &self.win64_env } else { &self.sysv_env };
            emit::finish(&mut s.lower, &mut s.emit, env, func, decls, self.darwin)
        })();
        ctx.put_isa_scratch(s);
        r.map_err(|e| match e {
            CodegenError::Invalid(m) => CodegenError::Invalid(format!("{}: {m}", func.name)),
            CodegenError::Unsupported(m) => CodegenError::Unsupported(format!("{}: {m}", func.name)),
            CodegenError::RegAlloc(m) => CodegenError::RegAlloc(format!("{}: {m}", func.name)),
            CodegenError::Abi(m) => CodegenError::Abi(format!("{}: {m}", func.name)),
        })
    }
}

impl X64Isa {
    /// Compiles the outlined form of `func` ([`funclets`]).
    fn compile_funclets(
        &self,
        decls: &ModuleDecls,
        func: &Function,
        o: &forge_codegen::wineh::Outlined,
        ctx: &mut CodegenContext,
    ) -> Result<CompiledFunction, CodegenError> {
        let named = |m: String| CodegenError::Unsupported(format!("{}: MSVC C++ EH: {m}", func.name));
        let id = decls.func_by_name(&func.name).ok_or_else(|| named("the function is not declared".into()))?;
        let typeinfo = match o.tries.iter().any(|t| t.rust) {
            true => Some(decls.data_by_name(forge_codegen::wineh::CATCH_TYPEINFO).ok_or_else(|| {
                named(format!("catching a Rust panic needs the `{}` data object", forge_codegen::wineh::CATCH_TYPEINFO))
            })?),
            false => None,
        };
        let parent = &o.funclets[0].func;
        let legal = forge_codegen::legalize::legalize_i128(parent, decls, &mut ctx.legalize)?;
        let parent = legal.as_ref().unwrap_or(parent);
        let protected = forge_codegen::stack_protect::protect(parent, forge_codegen::stack_protect::FailHandler::SecurityCheckCookie);
        let canary = protected.as_ref().map(|(_, slot)| slot.0);
        let parent = protected.as_ref().map_or(parent, |(f, _)| f);
        let mut pieces = Vec::with_capacity(o.funclets.len());
        pieces.push(self.compile_piece(decls, parent, canary, emit::EhFrame::Parent, None, ctx)?);
        let parent_slot_off = pieces[0].1.slot_off.clone();
        for fl in &o.funclets[1..] {
            let landing = matches!(fl.kind, forge_codegen::wineh::FuncletKind::Catch { .. }).then_some(id);
            let eh = emit::EhFrame::Funclet { parent_slot_off: parent_slot_off[..o.funclets[0].func.slots.len()].to_vec() };
            let legal = forge_codegen::legalize::legalize_i128(&fl.func, decls, &mut ctx.legalize)?;
            pieces.push(self.compile_piece(decls, legal.as_ref().unwrap_or(&fl.func), None, eh, landing, ctx)?);
        }
        funclets::assemble(o, pieces, id, typeinfo).map_err(|e| match e {
            CodegenError::Invalid(m) => CodegenError::Invalid(format!("{}: {m}", func.name)),
            e => e,
        })
    }

    /// Lowers and emits one piece of a function with funclets.
    fn compile_piece(
        &self,
        decls: &ModuleDecls,
        f: &Function,
        canary_slot: Option<u32>,
        eh: emit::EhFrame,
        landing_of: Option<forge_ir::FuncId>,
        ctx: &mut CodegenContext,
    ) -> Result<(CompiledFunction, emit::EhOut), CodegenError> {
        let mut s = ctx.take_isa_scratch::<Scratch>();
        let funclet = matches!(eh, emit::EhFrame::Funclet { .. });
        let r = (|| {
            s.lower.win64 = true;
            s.lower.msvc = true;
            s.lower.canary_slot = canary_slot;
            s.lower.tls = None;
            s.lower.funclet = funclet;
            s.lower.landing_of = landing_of;
            s.emit.eh = Some(eh);
            let mut l = lower::Lower { f, decls, c: &mut s.lower, darwin: self.darwin, cur_block: 0, cur_pos: 0 };
            l.run()?;
            let env = if abi::uses_win64(&f.sig, true) { &self.win64_env } else { &self.sysv_env };
            let cf = emit::finish(&mut s.lower, &mut s.emit, env, f, decls, self.darwin)?;
            Ok((cf, std::mem::take(&mut s.emit.eh_out)))
        })();
        s.lower.funclet = false;
        s.lower.landing_of = None;
        s.emit.eh = None;
        ctx.put_isa_scratch(s);
        r.map_err(|e| match e {
            CodegenError::Invalid(m) => CodegenError::Invalid(format!("{}: {m}", f.name)),
            CodegenError::Unsupported(m) => CodegenError::Unsupported(format!("{}: {m}", f.name)),
            CodegenError::RegAlloc(m) => CodegenError::RegAlloc(format!("{}: {m}", f.name)),
            CodegenError::Abi(m) => CodegenError::Abi(format!("{}: {m}", f.name)),
        })
    }
}

/// Creates the x86-64 ISA for `triple`.
pub fn isa(triple: Triple) -> Box<dyn TargetIsa> {
    Box::new(X64Isa::new(triple))
}

/// [`isa`] with the thread-local options of the output.
pub fn isa_with_tls(triple: Triple, tls: TlsOptions) -> Box<dyn TargetIsa> {
    Box::new(X64Isa::new(triple).with_tls(tls))
}

/// `FORGE_NO_TAIL_CALLS=1` keeps calls in tail position as `call` + `ret`.
pub(crate) fn no_tail_calls() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FORGE_NO_TAIL_CALLS").is_ok_and(|v| v != "0"))
}
