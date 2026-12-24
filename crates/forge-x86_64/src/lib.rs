//! # forge-x86_64

/// Shared registry of `__forge_x86_*` backend pseudo-op intrinsics and the
/// `__forge_x86_asm_` inline-assembly prefix.
pub use forge_ir::x86_intrinsic::{
    X86_ASM_PREFIX, X86_INTRINSICS, X86_INTRINSIC_PREFIX, X86ImmKind, X86IntrinsicKind,
    X86IntrinsicSpec, X86Req, is_pure_x86_intrinsic, lookup_x86_intrinsic,
};

/// The offset of the `SymbolAddr` of the function itself that a catch
/// funclet returns: the address of its landing, which the funclet
/// assembly ([`funclets`]) fills in.
pub(crate) const LANDING_MARK: i32 = i32::MIN;

pub mod abi;
pub mod asm;
pub mod emit;
pub mod encode;
pub mod evex;
mod funclets;
pub mod inst;
pub mod lower;
mod rebase;
pub mod regs;
mod upper;

use forge_codegen::{CodegenContext, CodegenError, CompiledFunction, FramePointers, RegEnv, TargetIsa, TlsOptions, Triple};
use forge_ir::{Function, ModuleDecls};

/// The x86-64 ISA.
pub struct X64Isa {
    triple: Triple,
    sysv_env: RegEnv,
    win64_env: RegEnv,
    sysv_avx_env: RegEnv,
    win64_avx_env: RegEnv,
    sysv_avx512_env: RegEnv,
    win64_avx512_env: RegEnv,
    /// The six environments above, in that order, with `xmm16..xmm31`
    /// ([`regs::with_upper`]).
    upper_envs: [RegEnv; 6],
    darwin: bool,
    tls: TlsOptions,
    frame_pointers: FramePointers,
}

#[derive(Default)]
struct Scratch {
    lower: lower::LowerCtx,
    emit: emit::EmitCtx,
}

/// The target features of one function, as the backend reads them from its
/// declaration.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct X86Features {
    /// BMI1 scalar bit manipulation (ANDN, BLSI, BLSR, TZCNT).
    pub bmi1: bool,
    /// BMI2 scalar shifts and zero-high-bits.
    pub bmi2: bool,
    /// Leading-zero count.
    pub lzcnt: bool,
    /// Population count (also part of Forge's x86-64-v2 baseline).
    pub popcnt: bool,
    /// AVX, or a feature that implies it.
    pub avx: bool,
    /// AVX2, or a feature that implies it.
    pub avx2: bool,
    /// VEX-encoded AVX-VNNI dot products (distinct from AVX512-VNNI).
    pub avxvnni: bool,
    /// FMA3.
    pub fma: bool,
    /// F16C.
    pub f16c: bool,
    /// VPCLMULQDQ: the `VEX`/`EVEX`-encoded wide carry-less multiply.
    pub vpclmulqdq: bool,
    /// AVX-512 Foundation: `zmm` registers, `EVEX` encodings, opmasks.
    pub avx512f: bool,
    /// AVX-512 at 128 and 256 bits.
    pub avx512vl: bool,
    /// AVX-512 byte and word lanes.
    pub avx512bw: bool,
    /// AVX-512 doubleword and quadword extras.
    pub avx512dq: bool,
    /// AVX-512 52-bit integer fused multiply-add.
    pub avx512ifma: bool,
    /// AVX-512 byte permutes (`vpermb`, `vpermi2b`) and `vpmultishiftqb`.
    pub avx512vbmi: bool,
    /// AVX-512 packed dword and qword population count.
    pub avx512vpopcntdq: bool,
    /// AVX-512 BF16 dot products and conversions.
    pub avx512bf16: bool,
    /// AVX-512 conflict detection and packed leading-zero count.
    pub avx512cd: bool,
}

impl X86Features {
    /// The features a list of target feature names enables.
    pub fn from_names<'a>(names: impl IntoIterator<Item = &'a str>) -> Self {
        let mut f = X86Features::default();
        for name in names {
            match name {
                "bmi1" => f.bmi1 = true,
                "bmi2" => f.bmi2 = true,
                "lzcnt" => f.lzcnt = true,
                "popcnt" => f.popcnt = true,
                "avx" => f.avx = true,
                "avx2" => f.avx2 = true,
                "avxvnni" => f.avxvnni = true,
                "fma" => f.fma = true,
                "f16c" => f.f16c = true,
                "vpclmulqdq" => f.vpclmulqdq = true,
                // VAES implies AVX2.
                "vaes" => f.avx2 = true,
                "avx512f" => f.avx512f = true,
                "avx512vl" => f.avx512vl = true,
                "avx512bw" => f.avx512bw = true,
                "avx512dq" => f.avx512dq = true,
                "avx512ifma" => f.avx512ifma = true,
                "avx512vpopcntdq" => f.avx512vpopcntdq = true,
                "avx512bf16" => f.avx512bf16 = true,
                "avx512cd" => f.avx512cd = true,
                // AVX512VBMI implies AVX512BW.
                "avx512vbmi" => {
                    f.avx512vbmi = true;
                    f.avx512bw = true;
                }
                _ => {}
            }
        }
        f.avx512f |= f.avx512vl | f.avx512bw | f.avx512dq | f.avx512ifma | f.avx512vbmi | f.avx512vpopcntdq | f.avx512bf16 | f.avx512cd;
        f.avx2 |= f.avx512f | f.avxvnni;
        f.fma |= f.avx512f;
        f.f16c |= f.avx512f;
        f.avx |= f.avx2 | f.fma | f.f16c | f.vpclmulqdq;
        f
    }

    /// The features `func`'s declaration enables (none if it is not declared).
    pub fn of(decls: &ModuleDecls, func: &Function) -> Self {
        decls
            .func_by_name(&func.name)
            .map(|id| Self::from_names(decls.func(id).target_features().iter().map(String::as_str)))
            .unwrap_or_default()
    }
}

/// The widest vector registers a function keeps values in.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct VecRegs {
    /// 256-bit values in `ymm` registers.
    pub ymm: bool,
    /// 512-bit values in `zmm` registers.
    pub zmm: bool,
}

impl VecRegs {
    /// What `func` needs, or why the features do not allow it: a `v256`
    /// needs AVX, a `v512` AVX512F. A function without either is never given
    /// a `zmm` register or an `EVEX` instruction.
    fn of(func: &Function, features: X86Features) -> Result<Self, CodegenError> {
        let (v256, v512) = func.vector_widths();
        if v256 && !features.avx {
            return Err(CodegenError::Unsupported(format!(
                "{}: 256-bit vectors (v256) require the `avx` target feature on x86-64",
                func.name
            )));
        }
        if v512 && !features.avx512f {
            return Err(CodegenError::Unsupported(format!(
                "{}: 512-bit vectors (v512) require the `avx512f` target feature on x86-64",
                func.name
            )));
        }
        Ok(VecRegs { ymm: v256, zmm: v512 })
    }
}

impl X64Isa {
    pub fn new(triple: Triple) -> Self {
        let darwin = triple.is_darwin();
        let sysv_env = regs::reg_env();
        let win64_env = regs::win64_reg_env();
        let sysv_avx_env = regs::avx_reg_env();
        let win64_avx_env = regs::win64_avx_reg_env();
        let sysv_avx512_env = regs::avx512_reg_env();
        let win64_avx512_env = regs::win64_avx512_reg_env();
        let upper_envs = [&sysv_env, &win64_env, &sysv_avx_env, &win64_avx_env, &sysv_avx512_env, &win64_avx512_env]
            .map(regs::with_upper);
        X64Isa {
            triple,
            sysv_env,
            win64_env,
            sysv_avx_env,
            win64_avx_env,
            sysv_avx512_env,
            win64_avx512_env,
            upper_envs,
            darwin,
            tls: TlsOptions::default(),
            frame_pointers: FramePointers::default(),
        }
    }

    /// The register environment of a function: its convention, the
    /// width of its vector spill slots (16, 32 or 64 bytes), and whether
    /// it allocates `xmm16..xmm31` ([`upper::enabled`]).
    fn select_env(&self, win64: bool, regs: VecRegs, upper: bool) -> &RegEnv {
        let (i, env) = match (win64, regs.ymm, regs.zmm) {
            (false, false, false) => (0, &self.sysv_env),
            (true, false, false) => (1, &self.win64_env),
            (false, true, false) => (2, &self.sysv_avx_env),
            (true, true, false) => (3, &self.win64_avx_env),
            (false, _, true) => (4, &self.sysv_avx512_env),
            (true, _, true) => (5, &self.win64_avx512_env),
        };
        if upper { &self.upper_envs[i] } else { env }
    }

    /// What thread-local accesses may assume about the output (ELF only).
    pub fn with_tls(mut self, tls: TlsOptions) -> Self {
        self.tls = tls;
        self
    }

    /// Which functions keep their `rbp` frame record. Only ELF frames go
    /// without it: Mach-O (compact unwind) and Win64 (SEH) keep theirs.
    pub fn with_frame_pointers(mut self, frame_pointers: FramePointers) -> Self {
        self.frame_pointers = frame_pointers;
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
        Some(if self.elf() { self.tls.cache_bits() | self.frame_pointers.cache_bits() << 16 } else { 0 })
    }
    fn compile_function(
        &self,
        decls: &ModuleDecls,
        func: &Function,
        ctx: &mut CodegenContext,
    ) -> Result<CompiledFunction, CodegenError> {
        let features = X86Features::of(decls, func);
        let vregs = VecRegs::of(func, features)?;
        // Cold functions skip optional fetch padding only where their cold
        // text is link-isolated from hot text, so shrinking it cannot shift
        // hot functions across fetch-block boundaries: Mach-O `__text_cold`
        // and COFF `.text$z` are separate from the hot sections, while ELF
        // linkers (rust-lld) interleave `.text.unlikely.*` with hot `.text`
        // in input order. COFF weak definitions use per-symbol `.text$<name>`
        // COMDAT subsections that merge with hot `.text` in name order rather
        // than `.text$z`, so they keep padding too.
        let isolated = match self.triple.format {
            forge_codegen::BinaryFormat::MachO => true,
            forge_codegen::BinaryFormat::Coff => decls
                .func_by_name(&func.name)
                .is_none_or(|id| decls.func(id).linkage != forge_ir::Linkage::Weak),
            _ => false,
        };
        let cold_padding = (ctx.function_cold.unwrap_or_else(|| lower::inferred_padding_cold(decls, func))) && isolated;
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
                return self.compile_funclets(decls, func, &o, ctx, cold_padding);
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
        let rebased = (!ctx.fast).then(|| rebase::rebase(func)).flatten();
        let func = rebased.as_ref().unwrap_or(func);
        let mut s = ctx.take_isa_scratch::<Scratch>();
        let r = (|| {
            s.lower.win64 = self.triple.format == forge_codegen::BinaryFormat::Coff;
            s.lower.msvc = self.triple.is_msvc();
            s.lower.set_features(features, vregs.ymm, vregs.zmm);
            s.lower.canary_slot = canary_slot;
            s.lower.tls = if self.elf() { Some(self.tls) } else { None };
            s.lower.frame_pointers = self.frame_pointers;
            s.lower.fast = ctx.fast;
            s.lower.cold_padding = Some(cold_padding);
            s.emit.relocatable_jump_tables = self.elf() && ctx.relocatable_jump_tables;
            let mut l = lower::Lower { f: func, decls, c: &mut s.lower, darwin: self.darwin, cur_block: 0, cur_pos: 0 };
            l.run()?;
            let win64 = abi::uses_win64(&func.sig, s.lower.win64);
            let max_stack_align = func
                .slots
                .iter()
                .map(|sl| sl.align)
                .chain(s.lower.extra_slots.iter().map(|&(_, align)| align))
                .fold(s.lower.outgoing_align, u32::max);
            // Sound upper bound on `Frame::locals` for the frameless-`rbp`
            // path (SysV ELF, no canary, no EH, `max_stack_align <= 16`):
            // - outgoing args rounded up to 16 bytes;
            // - each IR/extra slot adds at most `size + (align - 1)` even
            //   after lifetime coloring merges groups or reorders items;
            // - each scalar vreg takes at most one 8 B unit (+ 7 B align <=
            //   16 B), each vector vreg takes `vec_bytes` (+ align <= 2 *
            //   vec_bytes, which also covers untied 8 B units), plus at most
            //   one scalar alignment-hole unit and one vector scratch slot;
            // - final 16-byte frame alignment adds at most 15 B (<= 16 B).
            let vec_spill_bound: u64 = if vregs.zmm {
                128
            } else if vregs.ymm {
                64
            } else {
                32
            };
            let spill_bound = s.lower.vreg_class.iter().fold(16u64 + vec_spill_bound, |acc, &c| {
                let per_vreg = match c {
                    forge_codegen::RegClass::Vector => vec_spill_bound,
                    forge_codegen::RegClass::Int | forge_codegen::RegClass::Float => 16,
                };
                acc.saturating_add(per_vreg)
            });
            let slot_bound = func
                .slots
                .iter()
                .map(|sl| u64::from(sl.size).saturating_add(u64::from(sl.align.max(1) - 1)))
                .chain(
                    s.lower
                        .extra_slots
                        .iter()
                        .map(|&(size, align)| u64::from(size).saturating_add(u64::from(align.max(1) - 1))),
                )
                .fold(0u64, u64::saturating_add);
            let outgoing_bound = u64::from(s.lower.outgoing_size).next_multiple_of(16);
            let stack_bound = outgoing_bound
                .saturating_add(slot_bound)
                .saturating_add(spill_bound)
                .saturating_add(16);
            // A frameless SysV function with a call inside a non-cold loop can
            // allocate rbp as a sixth callee-saved GPR. One whose loops make no
            // call only does if they spill without it (`rbp_on_loop_spill`):
            // the caller-saved GPRs usually cover them. Only where any function
            // may go without a record: under `NonLeaf` a leaf has none either,
            // but rbp must still hold its caller's frame, as in LLVM, for stack
            // walkers that follow frame pointers. Skip size-optimized
            // builds (which rely on the `[rbp - disp8]` window and `fp_bias`)
            // and stack-heavy functions where losing `[rbp - disp8]` turns many
            // stack accesses into `[rsp + disp32]` / SIB encodings. Over-aligned
            // frames, stack protectors, inline asm that uses the stack and
            // frames that could reach 64 KiB (where Linux < 4.20 refuses to
            // expand the stack on a negative-offset probe below rsp) also keep
            // the frame record.
            let rbp_ok = self.elf()
                && !self.darwin
                && !win64
                && !s.lower.opt_size
                && self.frame_pointers == FramePointers::MayOmit
                && !s.lower.loop_parent.is_empty()
                && s.lower.canary_slot.is_none()
                && !s.lower.asm_stack
                && s.emit.eh.is_none()
                && max_stack_align <= 16
                && stack_bound <= emit::FRAMELESS_RBP_STACK_MAX
                && {
                    let slot_accesses = s.lower.insts.iter().filter(|mi| emit::slot_of(mi).is_some()).count();
                    let max_accesses = if outgoing_bound.saturating_add(slot_bound) <= 128 { 16 } else { 8 };
                    slot_accesses <= max_accesses
                };
            let allow_rbp = rbp_ok
                && s.lower.has_calls
                && s.lower.mblocks.iter().any(|mb| {
                    !mb.cold
                        && mb.ir_block != u32::MAX
                        && s.lower.loop_of.get(mb.ir_block as usize).copied().unwrap_or(u32::MAX) != u32::MAX
                        && (mb.start..mb.end).any(|i| {
                            matches!(
                                s.lower.insts[i as usize],
                                inst::MInst::Call { .. }
                                    | inst::MInst::RawCall { .. }
                                    | inst::MInst::CallInd { .. }
                                    | inst::MInst::Invoke { .. }
                            )
                        })
                });
            s.lower.rbp_on_loop_spill = rbp_ok && !allow_rbp;
            s.lower.allow_rbp = allow_rbp;
            let base_env = self.select_env(win64, vregs, upper::enabled(&features));
            let env_owned = allow_rbp.then(|| regs::with_rbp(base_env));
            let env = env_owned.as_ref().unwrap_or(base_env);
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
        cold_padding: bool,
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
        let features = X86Features::of(decls, func);
        let vregs = VecRegs::of(func, features)?;
        let mut orig_size = Vec::with_capacity(func.slots.len());
        let mut orig_align = Vec::with_capacity(func.slots.len());
        for s in &func.slots {
            let mut size = s.size;
            let mut align = s.align.max(1);
            if align > 16 {
                size = size.checked_add(align - 16).ok_or_else(|| CodegenError::Abi("stack slot too large".into()))?;
                align = 16;
            }
            orig_size.push(size);
            orig_align.push(align);
        }
        let slot_coloring = forge_codegen::stack_slots::color_stack_slots(func, decls, None, &orig_size, &orig_align);
        let mut landings = vec![smallvec::SmallVec::<[forge_ir::Block; 1]>::new(); o.funclets.len()];
        for (to, block) in o.funclets.iter().filter_map(|fl| fl.returns_to) {
            landings[to].push(block);
        }
        let mut pieces = Vec::with_capacity(o.funclets.len());
        let eh = emit::EhFrame::Parent { slot_coloring };
        pieces.push(self.compile_piece(decls, parent, canary, eh, None, &landings[0], (features, vregs), ctx, cold_padding)?);
        let parent_slot_off = pieces[0].1.slot_off.clone();
        for (k, fl) in o.funclets.iter().enumerate().skip(1) {
            let landing = matches!(fl.kind, forge_codegen::wineh::FuncletKind::Catch { .. }).then_some(id);
            let eh = emit::EhFrame::Funclet { parent_slot_off: parent_slot_off[..o.funclets[0].func.slots.len()].to_vec() };
            let legal = forge_codegen::legalize::legalize_i128(&fl.func, decls, &mut ctx.legalize)?;
            let fl_func = legal.as_ref().unwrap_or(&fl.func);
            let fl_vregs = VecRegs::of(fl_func, features)?;
            pieces.push(self.compile_piece(decls, fl_func, None, eh, landing, &landings[k], (features, fl_vregs), ctx, cold_padding)?);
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
        landings: &[forge_ir::Block],
        (features, vregs): (X86Features, VecRegs),
        ctx: &mut CodegenContext,
        cold_padding: bool,
    ) -> Result<(CompiledFunction, emit::EhOut), CodegenError> {
        let mut s = ctx.take_isa_scratch::<Scratch>();
        let funclet = matches!(eh, emit::EhFrame::Funclet { .. });
        let r = (|| {
            s.lower.win64 = true;
            s.lower.msvc = true;
            s.lower.set_features(features, vregs.ymm, vregs.zmm);
            s.lower.canary_slot = canary_slot;
            s.lower.tls = None;
            s.lower.frame_pointers = FramePointers::Always;
            s.lower.allow_rbp = false;
            s.lower.rbp_on_loop_spill = false;
            s.lower.fast = ctx.fast;
            s.lower.cold_padding = Some(cold_padding);
            s.lower.funclet = funclet;
            s.lower.landing_of = landing_of;
            s.emit.eh = Some(eh);
            let mut l = lower::Lower { f, decls, c: &mut s.lower, darwin: self.darwin, cur_block: 0, cur_pos: 0 };
            l.run_with_landings(landings)?;
            // A funclet shares its parent's frame: both keep to `xmm0..xmm15`.
            let env = self.select_env(abi::uses_win64(&f.sig, true), vregs, false);
            let cf = emit::finish(&mut s.lower, &mut s.emit, env, f, decls, self.darwin)?;
            Ok((cf, std::mem::take(&mut s.emit.eh_out)))
        })();
        s.lower.fast = false;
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

/// [`isa_with_tls`] with the frame-pointer policy of the output.
pub fn isa_with_options(triple: Triple, tls: TlsOptions, frame_pointers: FramePointers) -> Box<dyn TargetIsa> {
    Box::new(X64Isa::new(triple).with_tls(tls).with_frame_pointers(frame_pointers))
}

/// `FORGE_NO_V512=1` (as the frontend reads it: set, non-empty, not `0`):
/// no `EVEX` instruction the IR did not ask for, such as the three-way XOR
/// of [`lower`]'s `fuse_xor3`, so that such a build has none at all.
pub(crate) fn no_v512() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FORGE_NO_V512").is_ok_and(|v| !v.is_empty() && v != "0"))
}

#[cfg(test)]
mod wide_vector_tests {
    use super::*;

    fn features(names: &[&str]) -> X86Features {
        X86Features::from_names(names.iter().copied())
    }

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
                assert!(matches!(isa.compile_function(&m.decls, f, &mut ctx), Err(CodegenError::Unsupported(_))), "{triple_str}");
            }
        }
    }

    #[test]
    fn x86_feature_implications_and_independence() {
        let f = features(&["avx512f"]);
        assert!(f.avx && f.avx2 && f.fma && f.f16c && f.avx512f && !f.avx512vl && !f.avx512bw && !f.avx512dq && !f.avx512ifma && !f.vpclmulqdq);
        for name in ["avx512vl", "avx512bw", "avx512dq", "avx512ifma"] {
            let f = features(&[name]);
            assert!(f.avx512f && f.avx && f.avx2 && f.fma && f.f16c && !f.vpclmulqdq, "{name}");
            assert_eq!([f.avx512vl, f.avx512bw, f.avx512dq, f.avx512ifma].into_iter().filter(|&b| b).count(), 1, "{name}");
        }
        let f = features(&["avx512ifma", "avx512vl", "vpclmulqdq"]);
        assert!(f.avx512f && f.avx512ifma && f.avx512vl && f.vpclmulqdq && !f.avx512bw && !f.avx512dq);
        let f = features(&["avx512vbmi"]);
        assert!(f.avx512vbmi && f.avx512bw && f.avx512f && f.avx2 && !f.avx512vl && !f.avx512dq && !f.avx512ifma);
        assert!(!features(&["avx512bw", "avx512vl"]).avx512vbmi);

        for (name, want) in [
            ("bmi1", X86Features { bmi1: true, ..Default::default() }),
            ("bmi2", X86Features { bmi2: true, ..Default::default() }),
            ("lzcnt", X86Features { lzcnt: true, ..Default::default() }),
            ("popcnt", X86Features { popcnt: true, ..Default::default() }),
        ] {
            assert_eq!(features(&[name]), want, "{name}");
        }
        let avx2 = features(&["avx2"]);
        assert!(!avx2.bmi1 && !avx2.bmi2 && !avx2.lzcnt && !avx2.popcnt);

        for (name, avx, avx2, fma, f16c, vpclmulqdq) in [
            ("avx", true, false, false, false, false),
            ("avx2", true, true, false, false, false),
            ("fma", true, false, true, false, false),
            ("f16c", true, false, false, true, false),
            ("vaes", true, true, false, false, false),
            ("vpclmulqdq", true, false, false, false, true),
            ("sse4.2", false, false, false, false, false),
            ("pclmulqdq", false, false, false, false, false),
        ] {
            assert_eq!(features(&[name]), X86Features { avx, avx2, fma, f16c, vpclmulqdq, ..Default::default() }, "{name}");
        }
        assert_eq!(features(&[]), X86Features::default());
        assert_eq!(features(&["sse2", "avx", "fma", "vpclmulqdq"]), X86Features { avx: true, fma: true, vpclmulqdq: true, ..Default::default() });
        let m = forge_ir::parse::parse_module(
            "func @a() export target_features \"avx2,fma\" {\nblock0:\n  return\n}\nfunc @b() export {\nblock0:\n  return\n}\n",
        ).unwrap();
        let of = |name: &str| X86Features::of(&m.decls, m.defined_funcs().find(|(_, f)| f.name == name).unwrap().1);
        assert_eq!(of("a"), X86Features { avx: true, avx2: true, fma: true, ..Default::default() });
        assert_eq!(of("b"), X86Features::default());
        assert_eq!(X86Features::of(&m.decls, &Function::new("stray", forge_ir::Signature::new(&[], &[]))), X86Features::default());
    }
}
