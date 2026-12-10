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

/// Shared registry of `__forge_x86_*` backend pseudo-op intrinsics and the
/// `__forge_x86_asm_` inline-assembly prefix.
///
/// Calls to imported functions matching [`X86_INTRINSICS`] are lowered in place
/// by [`lower`] to single x86-64 instructions instead of emitting a normal call.
/// Defining the canonical table in `forge_ir::x86_intrinsic` keeps `forge-opt`
/// (purity, `no_write`, inline cost) and `forge-x86_64` (instruction selection)
/// in lockstep.
pub use forge_ir::x86_intrinsic::{
    X86_ASM_PREFIX, X86_INTRINSICS, X86_INTRINSIC_PREFIX, X86ImmKind, X86IntrinsicKind,
    X86IntrinsicSpec, is_pure_x86_intrinsic, lookup_x86_intrinsic,
};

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
    sysv_avx_env: RegEnv,
    win64_avx_env: RegEnv,
    darwin: bool,
    tls: TlsOptions,
}

#[derive(Default)]
struct Scratch {
    lower: lower::LowerCtx,
    emit: emit::EmitCtx,
}

/// True when `func`'s declaration enables AVX (or a feature that implies AVX).
pub(crate) fn func_has_avx(decls: &ModuleDecls, func: &Function) -> bool {
    decls.func_by_name(&func.name).is_some_and(|id| {
        decls.func(id).target_features().iter().any(|feat| {
            matches!(
                feat.as_str(),
                "avx" | "avx2" | "fma" | "f16c" | "vaes" | "vpclmulqdq" | "avx512f" | "avx512bw" | "avx512vl" | "avx512dq"
            )
        })
    })
}

/// True when `func`'s declaration enables AVX2 (or a feature that implies AVX2).
pub(crate) fn func_has_avx2(decls: &ModuleDecls, func: &Function) -> bool {
    decls.func_by_name(&func.name).is_some_and(|id| {
        decls.func(id).target_features().iter().any(|feat| {
            matches!(feat.as_str(), "avx2" | "vaes" | "avx512f" | "avx512bw" | "avx512vl" | "avx512dq")
        })
    })
}

/// True when `func`'s declaration enables FMA3 (`+fma`).
pub(crate) fn func_has_fma(decls: &ModuleDecls, func: &Function) -> bool {
    decls.func_by_name(&func.name).is_some_and(|id| {
        decls.func(id).target_features().iter().any(|feat| feat.as_str() == "fma")
    })
}

/// True when `func`'s declaration enables VPCLMULQDQ (`+vpclmulqdq`, which
/// implies `+avx`), the 256-bit `VEX`-encoded carry-less multiply.
pub(crate) fn func_has_vpclmulqdq(decls: &ModuleDecls, func: &Function) -> bool {
    decls.func_by_name(&func.name).is_some_and(|id| {
        decls.func(id).target_features().iter().any(|feat| feat.as_str() == "vpclmulqdq")
    })
}

impl X64Isa {
    pub fn new(triple: Triple) -> Self {
        let darwin = triple.is_darwin();
        let sysv_env = regs::reg_env();
        let win64_env = regs::win64_reg_env();
        let sysv_avx_env = regs::avx_reg_env();
        let win64_avx_env = regs::win64_avx_reg_env();
        X64Isa { triple, sysv_env, win64_env, sysv_avx_env, win64_avx_env, darwin, tls: TlsOptions::default() }
    }

    fn select_env(&self, win64: bool, ymm: bool) -> &RegEnv {
        match (win64, ymm) {
            (false, false) => &self.sysv_env,
            (true, false) => &self.win64_env,
            (false, true) => &self.sysv_avx_env,
            (true, true) => &self.win64_avx_env,
        }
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
        let avx = func_has_avx(decls, func);
        let avx2 = func_has_avx2(decls, func);
        let fma = func_has_fma(decls, func);
        let vpclmulqdq = func_has_vpclmulqdq(decls, func);
        let ymm = avx && func.uses_v256();
        if func.uses_v256() && !avx {
            return Err(CodegenError::Unsupported(format!(
                "{}: 256-bit vectors (v256) require the `avx` target feature on x86-64",
                func.name
            )));
        }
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
            s.lower.avx = avx;
            s.lower.avx2 = avx2;
            s.lower.fma = fma;
            s.lower.vpclmulqdq = vpclmulqdq;
            s.lower.ymm = ymm;
            s.lower.canary_slot = canary_slot;
            s.lower.tls = if self.elf() { Some(self.tls) } else { None };
            let mut l = lower::Lower { f: func, decls, c: &mut s.lower, darwin: self.darwin, cur_block: 0, cur_pos: 0 };
            l.run()?;
            let env = self.select_env(abi::uses_win64(&func.sig, s.lower.win64), ymm);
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
        let avx = func_has_avx(decls, func);
        let avx2 = func_has_avx2(decls, func);
        let fma = func_has_fma(decls, func);
        let vpclmulqdq = func_has_vpclmulqdq(decls, func);
        let ymm = avx && func.uses_v256();
        let mut pieces = Vec::with_capacity(o.funclets.len());
        pieces.push(self.compile_piece(decls, parent, canary, emit::EhFrame::Parent, None, (avx, avx2, fma, vpclmulqdq, ymm), ctx)?);
        let parent_slot_off = pieces[0].1.slot_off.clone();
        for fl in &o.funclets[1..] {
            let landing = matches!(fl.kind, forge_codegen::wineh::FuncletKind::Catch { .. }).then_some(id);
            let eh = emit::EhFrame::Funclet { parent_slot_off: parent_slot_off[..o.funclets[0].func.slots.len()].to_vec() };
            let legal = forge_codegen::legalize::legalize_i128(&fl.func, decls, &mut ctx.legalize)?;
            let fl_func = legal.as_ref().unwrap_or(&fl.func);
            let fl_ymm = avx && fl_func.uses_v256();
            pieces.push(self.compile_piece(decls, fl_func, None, eh, landing, (avx, avx2, fma, vpclmulqdq, fl_ymm), ctx)?);
        }
        funclets::assemble(o, pieces, id, typeinfo).map_err(|e| match e {
            CodegenError::Invalid(m) => CodegenError::Invalid(format!("{}: {m}", func.name)),
            e => e,
        })
    }

    /// Lowers and emits one piece of a function with funclets.
    #[allow(clippy::too_many_arguments)]
    fn compile_piece(
        &self,
        decls: &ModuleDecls,
        f: &Function,
        canary_slot: Option<u32>,
        eh: emit::EhFrame,
        landing_of: Option<forge_ir::FuncId>,
        features: (bool, bool, bool, bool, bool),
        ctx: &mut CodegenContext,
    ) -> Result<(CompiledFunction, emit::EhOut), CodegenError> {
        let (avx, avx2, fma, vpclmulqdq, ymm) = features;
        let mut s = ctx.take_isa_scratch::<Scratch>();
        let funclet = matches!(eh, emit::EhFrame::Funclet { .. });
        let r = (|| {
            s.lower.win64 = true;
            s.lower.msvc = true;
            s.lower.avx = avx;
            s.lower.avx2 = avx2;
            s.lower.fma = fma;
            s.lower.vpclmulqdq = vpclmulqdq;
            s.lower.ymm = ymm;
            s.lower.canary_slot = canary_slot;
            s.lower.tls = None;
            s.lower.funclet = funclet;
            s.lower.landing_of = landing_of;
            s.emit.eh = Some(eh);
            let mut l = lower::Lower { f, decls, c: &mut s.lower, darwin: self.darwin, cur_block: 0, cur_pos: 0 };
            l.run()?;
            let env = self.select_env(abi::uses_win64(&f.sig, true), ymm);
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

#[cfg(test)]
mod v256_tests {
    use super::*;

    #[test]
    fn v256_functions_return_unsupported() {
        let srcs = [
            "func @v256_param(v256) -> v256 export {\nblock0(v0: v256):\n  return v0\n}\n",
            "func @v256_concat(v128) -> v128 export {\nblock0(v0: v128):\n  v1 = vconcat v0, v0\n  v2 = vhalf.hi v1\n  return v2\n}\n",
            "func @v256_wide_op(i32) -> i32 export {\nblock0(v0: i32):\n  v1 = splat.i32x8 v0\n  v2 = viadd.i32x8 v1, v1\n  v3 = extractlane.i32x8 v2, 7\n  return v3\n}\n",
            "func @v256_mem(i64) export {\nblock0(p: i64):\n  v0 = load.v256 p\n  store v0, p\n  return\n}\n",
        ];
        for triple_str in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"] {
            let isa = X64Isa::new(Triple::parse(triple_str).unwrap());
            let mut ctx = CodegenContext::default();
            for src in srcs {
                let m = forge_ir::parse::parse_module(src).unwrap();
                let (_, f) = m.defined_funcs().next().unwrap();
                let err = isa.compile_function(&m.decls, f, &mut ctx).unwrap_err();
                assert!(matches!(err, CodegenError::Unsupported(_)), "{triple_str}: expected Unsupported, got {err:?}");
            }
        }
    }
}
