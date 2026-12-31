//! # forge-aarch64
//!
//! The AArch64 backend of Forge (Apple arm64 / DarwinPCS first; AAPCS64
//! ELF targets share almost everything).
//!
//! Pipeline per function: (i128 legalization) -> instruction selection
//! ([`lower`]) -> register allocation (`forge_codegen::regalloc`) -> frame
//! layout and encoding ([`emit`]). See `README.md` for the invariants.

/// Shared registry of `__forge_a64_*` backend pseudo-op intrinsics and the
/// `__forge_a64_asm_` inline-assembly prefix.
///
/// Calls to imported functions with this prefix are single aarch64
/// instructions the backend emits in place of the call: CRC32 and crypto
/// extensions, raw encodings, vector load/stores, and inline assembly.
pub use forge_ir::a64_intrinsic::{A64_ASM_PREFIX, A64_INTRINSIC_PREFIX, A64_SAVE_REGISTERS, A64_SYSCALL, SVC, XPACLRI};

/// `FORGE_NO_NARROW_PEEPHOLE=1` turns off the narrow-operation cleanups:
/// the bit-width tracking that drops redundant `uxtb` / `uxth`
/// (`lower::Lower::known_width`), the merging of adjacent zero stores and
/// the `and` + `cbz` / `cbnz` to `tbz` / `tbnz` fold.
pub(crate) fn narrow_peephole() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("FORGE_NO_NARROW_PEEPHOLE").is_ok_and(|v| v != "0"))
}

pub mod abi;
pub mod emit;
pub mod encode;
pub mod inst;
pub mod lower;
pub mod regs;

use forge_codegen::{CodegenContext, CodegenError, CompiledFunction, RegEnv, TargetIsa, Triple};
use forge_codegen::regalloc::RaOptions;
use forge_ir::{Function, ModuleDecls};

pub use forge_ir::Aarch64Features;

/// The AArch64 ISA.
pub struct Aarch64Isa {
    triple: Triple,
    env: RegEnv,
    /// For the functions that return a Swift error.
    swift_error_env: RegEnv,
    /// For functions of [`forge_ir::CallConv::Go`].
    go_env: RegEnv,
    /// `swifttailcc` functions ([`regs::swift_tail_env`]).
    swift_tail_env: RegEnv,
    platform: abi::Platform,
    /// Targets guaranteed to run on 16 KiB-page Apple Silicon hardware
    /// (macOS, Catalyst, simulators, visionOS), excluding Armv8.0 iOS/tvOS
    /// device targets that may have 4 KiB pages.
    apple_silicon: bool,
    /// Target baseline LSE atomics (with any `FORGE_AARCH64_LSE` override).
    lse: bool,
    /// Explicit `FORGE_AARCH64_LSE=0/1` override (`Some(v)` overrides both
    /// target baseline and per-function `target_features`).
    lse_override: Option<bool>,
    /// Target baseline hardware CRC32 (with any `FORGE_AARCH64_CRC` override).
    crc: bool,
    /// Explicit `FORGE_AARCH64_CRC=0/1` override.
    crc_override: Option<bool>,
    /// Target baseline DotProd (Armv8.2 DotProd, in every Apple Silicon core;
    /// with any `FORGE_AARCH64_DOTPROD` override).
    dotprod: bool,
    /// Explicit `FORGE_AARCH64_DOTPROD=0/1` override.
    dotprod_override: Option<bool>,
    /// Target baseline FP16 (with any `FORGE_AARCH64_FP16` override).
    fp16: bool,
    /// Explicit `FORGE_AARCH64_FP16=0/1` override.
    fp16_override: Option<bool>,
    /// x18 is free for the program: Linux, but not Android (shadow call
    /// stack); Darwin and Windows reserve it.
    x18: bool,
    ra_options: RaOptions,
}

#[derive(Default)]
struct Scratch {
    lower: lower::LowerCtx,
    emit: emit::EmitCtx,
}

impl Aarch64Isa {
    pub fn new(triple: Triple) -> Self {
        let env_bool = |name: &str| std::env::var(name).ok().map(|v| v != "0");
        Self::new_with_overrides(
            triple,
            env_bool("FORGE_AARCH64_LSE"),
            env_bool("FORGE_AARCH64_CRC"),
            env_bool("FORGE_AARCH64_DOTPROD"),
            env_bool("FORGE_AARCH64_FP16"),
        )
    }

    /// Creates the AArch64 ISA with explicit feature overrides (instead of
    /// reading `FORGE_AARCH64_*` environment variables).
    pub fn new_with_overrides(
        triple: Triple,
        lse_override: Option<bool>,
        crc_override: Option<bool>,
        dotprod_override: Option<bool>,
        fp16_override: Option<bool>,
    ) -> Self {
        use forge_codegen::ApplePlatform::*;
        let platform = match triple.os {
            forge_codegen::OperatingSystem::Darwin => abi::Platform::Darwin,
            forge_codegen::OperatingSystem::Windows => abi::Platform::Windows,
            _ => abi::Platform::Linux,
        };
        // iOS, tvOS and watchOS device targets have an Armv8.0 baseline.
        // Apple Silicon Macs (including simulators) and Vision Pro have LSE,
        // CRC, DotProd, and FP16.
        let apple_silicon = matches!(triple.apple_platform, Some(MacOS | MacCatalyst | IOSSimulator | TvOSSimulator | WatchOSSimulator | VisionOS | VisionOSSimulator));
        let lse = lse_override.unwrap_or(apple_silicon);
        let crc = crc_override.unwrap_or(apple_silicon);
        let dotprod = dotprod_override.unwrap_or(apple_silicon);
        let fp16 = fp16_override.unwrap_or(apple_silicon);
        let x18 = triple.os == forge_codegen::OperatingSystem::Linux && !is_android(&triple);
        Aarch64Isa {
            triple,
            env: regs::reg_env(x18),
            swift_error_env: regs::swift_error_env(x18),
            swift_tail_env: regs::swift_tail_env(x18),
            go_env: regs::go_reg_env(),
            platform,
            apple_silicon,
            lse,
            lse_override,
            crc,
            crc_override,
            dotprod,
            dotprod_override,
            fp16,
            fp16_override,
            x18,
            ra_options: RaOptions::default(),
        }
    }

    /// Overrides LSE atomics for all functions compiled by this ISA, taking
    /// precedence over both target defaults and per-function `target_features`.
    pub fn with_lse(mut self, enabled: bool) -> Self {
        self.lse = enabled;
        self.lse_override = Some(enabled);
        self
    }

    /// Overrides hardware CRC32 selection for all functions compiled by this ISA.
    pub fn with_crc(mut self, enabled: bool) -> Self {
        self.crc = enabled;
        self.crc_override = Some(enabled);
        self
    }

    /// Overrides DotProd (`udot`/`sdot`) selection for all functions compiled by this ISA.
    pub fn with_dotprod(mut self, enabled: bool) -> Self {
        self.dotprod = enabled;
        self.dotprod_override = Some(enabled);
        self
    }

    /// Overrides FP16 selection for all functions compiled by this ISA.
    pub fn with_fp16(mut self, enabled: bool) -> Self {
        self.fp16 = enabled;
        self.fp16_override = Some(enabled);
        self
    }

    /// Resolves effective AArch64 ISA features for `func` in `decls`.
    ///
    /// Precedence: explicit env/builder override (`Some(b)`) > explicit negative
    /// per-function feature (`-feat`) > per-function positive feature (`+feat`
    /// or `feat`, or `func.aarch64_fp16` for FP16) > target baseline.
    pub fn features_of(&self, decls: &ModuleDecls, func: &Function) -> Aarch64Features {
        let base = Aarch64Features::baseline(self.apple_silicon);
        let names = decls
            .func_by_name(&func.name)
            .map(|id| decls.func(id).target_features())
            .unwrap_or(&[]);
        let resolved = Aarch64Features::resolve(base, names.iter().map(String::as_str));
        let fp16_decl = match func.aarch64_fp16 {
            Some(b) => b && !names.iter().any(|n| n == "-fp16"),
            None => resolved.fp16,
        };
        Aarch64Features {
            lse: self.lse_override.unwrap_or(resolved.lse),
            crc: self.crc_override.unwrap_or(resolved.crc),
            dotprod: self.dotprod_override.unwrap_or(resolved.dotprod),
            fp16: self.fp16_override.unwrap_or(fp16_decl),
        }
    }

    /// The register allocator's opt-in choices.
    pub fn with_ra_options(mut self, options: RaOptions) -> Self {
        self.ra_options = options;
        self
    }

    /// Whether the platform leaves x18 to the program: Linux, but not
    /// Android, where Bionic reserves it as the shadow-call-stack pointer
    /// (Darwin and Windows reserve it too). Cached in [`Self::cache_features`]
    /// so a store entry compiled for Android never collides with one for
    /// plain Linux.
    pub fn x18_allocatable(&self) -> bool {
        self.x18
    }
}

impl Aarch64Isa {
    /// The deployment target is older than the systems whose unwinders know
    /// extended frames ([`forge_codegen::ApplePlatform`]'s of 2021).
    fn old_unwinders(&self) -> bool {
        use forge_codegen::ApplePlatform::*;
        let Some((major, ..)) = self.triple.os_version else { return false };
        match self.triple.apple_platform {
            Some(MacOS) => major < 12,
            Some(IOS | IOSSimulator | MacCatalyst | TvOS | TvOSSimulator) => major < 15,
            Some(WatchOS | WatchOSSimulator) => major < 8,
            _ => false,
        }
    }
}

impl TargetIsa for Aarch64Isa {
    fn name(&self) -> &'static str {
        "aarch64"
    }
    fn triple(&self) -> &Triple {
        &self.triple
    }
    fn cache_features(&self) -> Option<u64> {
        // Per-function `decl.target_features` and `func.aarch64_fp16` are hashed
        // directly by `forge_ir::body_cache::FunctionCache`. Encode both the
        // baseline flags and whether each env/builder override is active so
        // `(override = None, base = false)` never collides with
        // `(override = Some(false))` on functions carrying `+lse`/`+crc`/`+dotprod`.
        Some(
            u64::from(self.lse)
                | (u64::from(self.crc) << 1)
                | (u64::from(self.x18) << 2)
                | (u64::from(self.fp16) << 3)
                | (u64::from(self.dotprod) << 4)
                | (u64::from(self.lse_override.is_some()) << 5)
                | (u64::from(self.crc_override.is_some()) << 6)
                | (u64::from(self.fp16_override.is_some()) << 7)
                | (u64::from(self.dotprod_override.is_some()) << 8)
                | (u64::from(self.apple_silicon) << 9)
                | (1u64 << 10)
                | (self.ra_options.cache_bits() << 11),
        )
    }
    fn dot_product(&self) -> bool {
        self.dotprod
    }
    fn compile_function(
        &self,
        decls: &ModuleDecls,
        func: &Function,
        ctx: &mut CodegenContext,
    ) -> Result<CompiledFunction, CodegenError> {
        if func.uses_v256() {
            return Err(CodegenError::Unsupported(format!(
                "{}: 256-bit vectors (v256) are not supported on aarch64",
                func.name
            )));
        }
        if func.uses_v512() {
            return Err(CodegenError::Unsupported(format!(
                "{}: 512-bit vectors (v512) are not supported on aarch64",
                func.name
            )));
        }
        // The guaranteed tail calls of `swifttailcc`, each before a `return`.
        let settled = forge_codegen::tail_call::settle(func, decls)?;
        let func = settled.as_ref().unwrap_or(func);
        let swift_tail = func.sig.is_swift_tail();
        if swift_tail && self.platform != abi::Platform::Darwin {
            return Err(CodegenError::Unsupported(format!("{}: swifttailcc on this platform", func.name)));
        }
        let features = self.features_of(decls, func);
        // Unwind edges in the form the lowering expects (already the case
        // for modules compiled through `forge::compile_module`).
        let split = forge_ir::unwind::needs_unwind_split(func).then(|| {
            let mut f = func.clone();
            forge_ir::unwind::split_unwind_edges(&mut f);
            f
        });
        let func = split.as_ref().unwrap_or(func);
        // Selectors' type numbers, `__forge_eh_resume`.
        let prepared = forge_codegen::eh::prepare(func, decls)?;
        let func = prepared.as_ref().unwrap_or(func);
        let legal = forge_codegen::legalize::legalize_i128(func, decls, &mut ctx.legalize)?;
        let func = legal.as_ref().unwrap_or(func);
        let objc = (self.platform == abi::Platform::Darwin).then(|| forge_codegen::objc::takers_first(func, decls)).flatten();
        let func = objc.as_ref().unwrap_or(func);
        // Stack protector: the canary checks are ordinary IR from here on;
        // the guard load and the canary's place in the frame are ours.
        let fail = if self.platform == abi::Platform::Windows {
            forge_codegen::stack_protect::FailHandler::SecurityCheckCookie
        } else {
            forge_codegen::stack_protect::FailHandler::StackChkFail
        };
        let protected = forge_codegen::stack_protect::protect(func, decls, fail);
        let canary_slot = protected.as_ref().map(|(_, slot)| slot.0);
        let func = protected.as_ref().map_or(func, |(f, _)| f);
        // The register save area and `va_list` of an AAPCS64 variadic
        // definition are one more slot, which no IR instruction names: the
        // frame layout never shares the bytes of such a slot.
        let variadic = abi::needs_va_area(func, self.platform).then(|| {
            let mut f = func.clone();
            let slot = f.create_stack_slot(abi::VA_AREA_SIZE, 16);
            (f, slot.0)
        });
        let va_area = variadic.as_ref().map(|&(_, slot)| slot);
        let func = variadic.as_ref().map_or(func, |(f, _)| f);
        let mut s = ctx.take_isa_scratch::<Scratch>();
        s.emit.regalloc.set_options(self.ra_options);
        let r = (|| {
            s.lower.ms_frame = self.platform == abi::Platform::Windows;
            s.lower.darwin = self.apple_silicon;
            s.lower.old_unwinders = self.old_unwinders();
            s.lower.canary_slot = canary_slot;
            s.lower.va_area = va_area;
            s.lower.fast = ctx.fast;
            let mut l = lower::Lower {
                f: func,
                decls,
                c: &mut s.lower,
                platform: self.platform,
                lse: features.lse,
                crc: features.crc,
                dotprod: features.dotprod,
                fp16: features.fp16,
                x18: self.x18,
                cur_block: 0,
            };
            l.run()?;
            let env = if func.sig.call_conv == forge_ir::CallConv::Go {
                &self.go_env
            } else if swift_tail {
                &self.swift_tail_env
            } else if func.sig.has_swift_error() {
                &self.swift_error_env
            } else {
                &self.env
            };
            emit::finish(&mut s.lower, &mut s.emit, env, func, decls)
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

/// Creates the AArch64 ISA for `triple`.
pub fn isa(triple: Triple) -> Box<dyn TargetIsa> {
    Box::new(Aarch64Isa::new(triple))
}

/// Whether `triple` targets Android (`aarch64-linux-android`). Bionic
/// reserves x18 as the shadow-call-stack pointer, so the backend must never
/// allocate it there, and Bionic's dynamic linker resolves the TLSDESC
/// thread-locals this backend emits only on API 29+ ([`ANDROID_MIN_API`]).
pub fn is_android(triple: &Triple) -> bool {
    triple.os == forge_codegen::OperatingSystem::Linux && triple.text.contains("android")
}

/// Oldest Android API level Forge's AArch64 output runs on: the backend
/// emits ELF TLSDESC (`R_AARCH64_TLSDESC`) thread-locals, which Bionic's
/// dynamic linker resolves only on API 29 (Android 10) and later. Link with
/// the NDK's `aarch64-linux-android29-clang` wrapper (or a newer API level).
pub const ANDROID_MIN_API: u32 = 29;

/// ELF `LOAD` segment alignment that Android 15+ devices with 16 KiB pages
/// require for direct APK mmap of a native library. It is a linker flag, not
/// a codegen setting: pass `-C link-arg=-Wl,-z,max-page-size=16384` when
/// linking a `cdylib` for `aarch64-linux-android` (the NDK clang wrapper
/// forwards `-Wl,` arguments to LLD).
pub const ANDROID_MAX_PAGE_SIZE: u32 = 16384;

/// `FORGE_NO_TAIL_CALLS=1` keeps calls in tail position as `bl` + `ret`.
pub(crate) fn no_tail_calls() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FORGE_NO_TAIL_CALLS").is_ok_and(|v| v != "0"))
}

#[cfg(test)]
mod bitwise_select_tests {
    use super::*;

    /// The vector `and`/`bic`/`orr` and `bsl`/`bit`/`bif` (16B) of the code
    /// of `src`'s function, without optimization.
    fn ops(src: &str) -> (usize, usize) {
        let m = forge_ir::parse::parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{src}"));
        let (_, f) = m.defined_funcs().next().unwrap();
        let isa = Aarch64Isa::new(Triple::parse("aarch64-apple-darwin").unwrap());
        let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
        let words: Vec<u32> = code.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        // `mov` (`orr` of one register) is a copy, not logic.
        let mov = |w: u32| w & 0xffe0_fc00 == 0x4ea0_1c00 && (w >> 16) & 31 == (w >> 5) & 31;
        let logic = words.iter().filter(|&&w| matches!(w & 0xffe0_fc00, 0x4e20_1c00 | 0x4e60_1c00 | 0x4ea0_1c00) && !mov(w)).count();
        let select = words.iter().filter(|&&w| matches!(w & 0xffe0_fc00, 0x6e60_1c00 | 0x6ea0_1c00 | 0x6ee0_1c00)).count();
        (logic, select)
    }

    #[test]
    fn and_or_select_is_one_bsl() {
        // `vbslq_u8` as stdarch writes it (no instcombine at -O0), and the
        // other operand orders.
        for (t1, t2, or) in [
            ("vband.i8x16 m, a", "vband.i8x16 b, n", "vbor.i8x16 t1, t2"),
            ("vband.i32x4 a, m", "vband.i32x4 n, b", "vbor.i32x4 t2, t1"),
            ("vband.i64x2 m, a", "vband.i16x8 n, b", "vbor.i8x16 t2, t1"),
        ] {
            let src = format!(
                "func @f(v128, v128, v128) -> v128 export {{\nblock0(m: v128, a: v128, b: v128):\n  n = vbnot.i8x16 m\n  t1 = {t1}\n  t2 = {t2}\n  r = {or}\n  return r\n}}\n"
            );
            assert_eq!(ops(&src), (0, 1), "{src}");
        }
        // An AND that lives on keeps the three instructions.
        let src = "func @f(v128, v128, v128) -> v128 export {\nblock0(m: v128, a: v128, b: v128):\n  n = vbnot.i8x16 m\n  t1 = vband.i8x16 m, a\n  t2 = vband.i8x16 n, b\n  o = vbor.i8x16 t1, t2\n  r = vbxor.i8x16 o, t1\n  return r\n}\n";
        assert_eq!(ops(src).1, 0, "{src}");
    }

    /// The code words of `src`'s function.
    fn words(src: &str) -> Vec<u32> {
        let m = forge_ir::parse::parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{src}"));
        let (_, f) = m.defined_funcs().next().unwrap();
        let isa = Aarch64Isa::new(Triple::parse("aarch64-apple-darwin").unwrap());
        let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
        code.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect()
    }

    /// `eor` (16B) words of `words`.
    fn eors(words: &[u32]) -> usize {
        words.iter().filter(|&&w| w & 0xffe0_fc00 == 0x6e20_1c00).count()
    }

    /// Runs `words` (16B `and`/`bic`/`orr`/`orn`/`eor`/`bsl`/`bit`/`bif`,
    /// then `ret`) on `v`: v0 at `ret`.
    fn run(words: &[u32], mut v: [u128; 32]) -> u128 {
        for &w in words {
            if w == 0xd65f_03c0 {
                return v[0];
            }
            let (d, n, m) = ((w & 31) as usize, ((w >> 5) & 31) as usize, ((w >> 16) & 31) as usize);
            let (vd, vn, vm) = (v[d], v[n], v[m]);
            v[d] = match w & 0xffe0_fc00 {
                0x4e20_1c00 => vn & vm,
                0x4e60_1c00 => vn & !vm,
                0x4ea0_1c00 => vn | vm,
                0x4ee0_1c00 => vn | !vm,
                0x6e20_1c00 => vn ^ vm,
                0x6e60_1c00 => (vd & vn) | (!vd & vm),
                0x6ea0_1c00 => (vn & vm) | (vd & !vm),
                0x6ee0_1c00 => (vd & vm) | (vn & !vm),
                _ => panic!("unexpected word {w:08x} in {words:08x?}"),
            };
        }
        panic!("no ret in {words:08x?}")
    }

    #[test]
    fn xor_masked_merge_is_one_bsl() {
        const RET: u32 = 0xd65f_03c0;
        // `y ^ (m & (x ^ y))` (`subtle`'s `conditional_select`) is `x` where
        // `m` is set and `y` elsewhere: one select, and the result is that
        // merge for whichever parameter the mask, `x` and `y` come in.
        let (mv, xv, yv) = (0x00ff_f0f0_1234_5678_9abc_def0_0f0f_ff00u128, 0x1111_2222_3333_4444_5555_6666_7777_8888u128, 0xaaaa_bbbb_cccc_dddd_eeee_ffff_0000_9999u128);
        for (params, d, a, r) in [
            ("m: v128, x: v128, y: v128", "vbxor.i8x16 x, y", "vband.i8x16 m, d", "vbxor.i8x16 y, a"),
            ("m: v128, x: v128, y: v128", "vbxor.i32x4 y, x", "vband.i64x2 d, m", "vbxor.i8x16 a, y"),
            ("x: v128, y: v128, m: v128", "vbxor.i8x16 y, x", "vband.i8x16 d, m", "vbxor.i8x16 a, y"),
            ("y: v128, x: v128, m: v128", "vbxor.i8x16 x, y", "vband.i8x16 m, d", "vbxor.i16x8 y, a"),
            ("y: v128, m: v128, x: v128", "vbxor.i8x16 y, x", "vband.i8x16 m, d", "vbxor.i8x16 a, y"),
        ] {
            let src = format!(
                "func @f(v128, v128, v128) -> v128 export {{\nblock0({params}):\n  d = {d}\n  a = {a}\n  r = {r}\n  return r\n}}\n"
            );
            let w = words(&src);
            assert_eq!(ops(&src), (0, 1), "{src}");
            assert_eq!(eors(&w), 0, "{src}");
            let mut regs = [0u128; 32];
            for (k, name) in params.split(", ").map(|p| &p[..1]).enumerate() {
                regs[k] = match name {
                    "m" => mv,
                    "x" => xv,
                    _ => yv,
                };
            }
            assert_eq!(run(&w, regs), (xv & mv) | (yv & !mv), "{src}\n{w:08x?}");
        }
        // With the mask in v0 the result is clang's (-O2) for the same NEON
        // source, `bsl.16b v0, v1, v2`.
        let src = "func @f(v128, v128, v128) -> v128 export {\nblock0(m: v128, x: v128, y: v128):\n  d = vbxor.i8x16 x, y\n  a = vband.i8x16 m, d\n  r = vbxor.i8x16 y, a\n  return r\n}\n";
        assert_eq!(words(src), [0x6e62_1c20, RET]);
    }

    #[test]
    fn xor_masked_merge_with_a_shared_part_stays() {
        // The inner XOR, or the AND, also read elsewhere: no select, and
        // the shared value is still computed.
        for extra in ["vbxor.i8x16 r, d", "vbxor.i8x16 r, a"] {
            let src = format!(
                "func @f(v128, v128, v128) -> v128 export {{\nblock0(m: v128, x: v128, y: v128):\n  d = vbxor.i8x16 x, y\n  a = vband.i8x16 m, d\n  r = vbxor.i8x16 y, a\n  s = {extra}\n  return s\n}}\n"
            );
            let w = words(&src);
            assert_eq!(ops(&src).1, 0, "{src}");
            assert!(eors(&w) >= 3, "{src}");
        }
        // The outer XOR reads neither side of the inner one: not a merge.
        let src = "func @f(v128, v128, v128, v128) -> v128 export {\nblock0(m: v128, x: v128, y: v128, z: v128):\n  d = vbxor.i8x16 x, y\n  a = vband.i8x16 m, d\n  r = vbxor.i8x16 z, a\n  return r\n}\n";
        assert_eq!(ops(src).1, 0, "{src}");
        assert_eq!(eors(&words(src)), 2, "{src}");
    }
}

#[cfg(test)]
mod link_register_tests {
    use super::*;

    /// `stp x29, x30, [sp...]` (`load` false) or `ldp x29, x30, [sp...]`,
    /// any offset and indexing: the frame record.
    fn fp_lr_pair(w: u32, load: bool) -> bool {
        w & 0x7fff == 0x7bfd && (w >> 24) & 0xfe == 0xa8 && (w >> 22) & 1 == u32::from(load)
    }

    fn words(src: &str) -> Vec<u32> {
        let m = forge_ir::parse::parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{src}"));
        let (_, f) = m.defined_funcs().next().unwrap();
        let isa = Aarch64Isa::new(Triple::parse("aarch64-apple-darwin").unwrap());
        let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
        code.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect()
    }

    /// Words that write x30 as a data register: 64-bit loads (`ldr`, `ldp`
    /// first or second register) and data processing with Rd = 30.
    fn lr_defs(w: &[u32]) -> usize {
        w.iter()
            .filter(|&&w| {
                let ldr = w & 0xffc0_0000 == 0xf940_0000 && w & 31 == 30;
                let ldp = w & 0xfe40_0000 == 0xa840_0000 && (w & 31 == 30 || (w >> 10) & 31 == 30) && w & 31 != 29;
                let dp = matches!((w >> 25) & 15, 5 | 13) && w & 31 == 30 || (w >> 26) & 7 == 4 && w & 31 == 30;
                ldr || ldp || dp
            })
            .count()
    }

    /// Loads `n` words from `p`, then stores them to `q` in the opposite
    /// order: all `n` are live at once.
    fn reversed_copy(n: usize) -> String {
        let mut s = String::from("func @f(i64, i64) export {\nblock0(p: i64, q: i64):\n");
        for i in 0..n {
            s += &format!("  v{i} = load.i64 p+{}\n", 8 * i);
        }
        for i in (0..n).rev() {
            s += &format!("  v{i}x = imul v{i}, v{i}\n  store v{i}x, q+{}\n", 8 * (n - 1 - i));
        }
        s + "  return\n}\n"
    }

    #[test]
    fn lr_holds_a_value_under_pressure_and_the_frame_record_keeps_it() {
        let w = words(&reversed_copy(29));
        assert!(lr_defs(&w) > 0, "x30 unused under pressure: {w:08x?}");
        assert!(w.iter().any(|&w| fp_lr_pair(w, false)), "no frame record: {w:08x?}");
        assert!(w.iter().any(|&w| fp_lr_pair(w, true)), "x30 not restored: {w:08x?}");
    }

    #[test]
    fn a_leaf_with_free_registers_leaves_lr_and_the_frame_alone() {
        let w = words(&reversed_copy(8));
        assert_eq!(lr_defs(&w), 0, "{w:08x?}");
        assert!(!w.iter().any(|&w| fp_lr_pair(w, false) || fp_lr_pair(w, true)), "frame in a small leaf: {w:08x?}");
        assert_eq!(*w.last().unwrap(), 0xd65f_03c0);
    }

    #[test]
    fn lr_is_the_last_allocatable_register() {
        for x18 in [false, true] {
            let env = regs::reg_env(x18);
            assert_eq!(env.allocatable[0].last(), Some(&regs::LR));
            assert!(!env.callee_saved.contains(regs::LR));
            assert!(regs::caller_saved(x18).contains(regs::LR));
        }
        assert!(regs::is_ra_preg(regs::LR));
        assert!(!regs::is_ra_preg(regs::FP));
    }
}

#[cfg(test)]
mod wide_vector_tests {
    use super::*;

    #[test]
    fn v256_functions_return_unsupported() {
        let srcs = [
            "func @v256_param(v256) -> v256 export {\nblock0(v0: v256):\n  return v0\n}\n",
            "func @v256_concat(v128) -> v128 export {\nblock0(v0: v128):\n  v1 = vconcat v0, v0\n  v2 = vhalf.hi v1\n  return v2\n}\n",
            "func @v256_wide_op(i32) -> i32 export {\nblock0(v0: i32):\n  v1 = splat.i32x8 v0\n  v2 = viadd.i32x8 v1, v1\n  v3 = extractlane.i32x8 v2, 7\n  return v3\n}\n",
            "func @v256_mem(i64) export {\nblock0(p: i64):\n  v0 = load.v256 p\n  store v0, p\n  return\n}\n",
        ];
        let isa = Aarch64Isa::new(Triple::parse("aarch64-apple-darwin").unwrap());
        let mut ctx = CodegenContext::default();
        for src in srcs {
            let m = forge_ir::parse::parse_module(src).unwrap();
            let (_, f) = m.defined_funcs().next().unwrap();
            let err = isa.compile_function(&m.decls, f, &mut ctx).unwrap_err();
            assert!(matches!(err, CodegenError::Unsupported(_)), "expected Unsupported, got {err:?}");
        }
    }

    #[test]
    fn v512_functions_return_unsupported() {
        let srcs = [
            "func @v512_param(v512) -> v512 export {\nblock0(v0: v512):\n  return v0\n}\n",
            "func @v512_concat(v256) -> v256 export {\nblock0(v0: v256):\n  v1 = vconcat v0, v0\n  v2 = vhalf.hi v1\n  return v2\n}\n",
            "func @v512_wide_op(i32) -> i32 export {\nblock0(v0: i32):\n  v1 = splat.i32x16 v0\n  v2 = viadd.i32x16 v1, v1\n  v3 = extractlane.i32x16 v2, 15\n  return v3\n}\n",
            "func @v512_mask(i8) -> i64 export {\nblock0(v0: i8):\n  v1 = splat.i8x64 v0\n  v2 = vbitmask.i8x64 v1\n  return v2\n}\n",
            "func @v512_mem(i64) export {\nblock0(p: i64):\n  v0 = load.v512 p\n  store v0, p\n  return\n}\n",
        ];
        let isa = Aarch64Isa::new(Triple::parse("aarch64-apple-darwin").unwrap());
        let mut ctx = CodegenContext::default();
        for src in srcs {
            let m = forge_ir::parse::parse_module(src).unwrap();
            forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{src}"));
            let (_, f) = m.defined_funcs().next().unwrap();
            match isa.compile_function(&m.decls, f, &mut ctx) {
                Err(CodegenError::Unsupported(why)) => assert!(why.contains("v512"), "{why}"),
                other => panic!("expected Unsupported, got {other:?}\n{src}"),
            }
        }
    }

    #[test]
    fn zero_operand_widen_shuffles_emit_zip_without_tbl() {
        let compile_words = |src: &str| -> Vec<u32> {
            let m = forge_ir::parse::parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
            forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{src}"));
            let (_, f) = m.defined_funcs().next().unwrap();
            let isa = Aarch64Isa::new(Triple::parse("aarch64-apple-darwin").unwrap());
            let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
            code.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect()
        };
        let is_tbl = |w: u32| w & 0xFFE0_FC00 == 0x4E00_0000;
        let is_zip1 = |w: u32, sz: u32| w & 0xFFE0_FC00 == (0x4E00_3800 | (sz << 22));
        let is_zip2 = |w: u32, sz: u32| w & 0xFFE0_FC00 == (0x4E00_7800 | (sz << 22));

        // 1. WIDEN_LOW_U32 (x, 0) -> zip1.4s (sz = 2), zero tbl
        let w = compile_words(
            "func @widen_lo_u32(v128) -> v128 export {\n\
             block0(x: v128):\n\
               z = vconst 0, 0\n\
               r = shuffle x, z, [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 16, 17, 18, 19]\n\
               return r\n\
             }\n",
        );
        assert_eq!(w.iter().filter(|&&x| is_tbl(x)).count(), 0, "unexpected tbl: {w:#x?}");
        assert_eq!(w.iter().filter(|&&x| is_zip1(x, 2)).count(), 1, "expected zip1.4s: {w:#x?}");

        // 2. WIDEN_HIGH_U32 (x, 0) -> zip2.4s (sz = 2), zero tbl
        let w = compile_words(
            "func @widen_hi_u32(v128) -> v128 export {\n\
             block0(x: v128):\n\
               z = vconst 0, 0\n\
               r = shuffle x, z, [8, 9, 10, 11, 16, 17, 18, 19, 12, 13, 14, 15, 16, 17, 18, 19]\n\
               return r\n\
             }\n",
        );
        assert_eq!(w.iter().filter(|&&x| is_tbl(x)).count(), 0, "unexpected tbl: {w:#x?}");
        assert_eq!(w.iter().filter(|&&x| is_zip2(x, 2)).count(), 1, "expected zip2.4s: {w:#x?}");

        // 3. u8 -> u16 low/high and u16 -> u32 low with repeated zero byte 16
        let w = compile_words(
            "func @widen_u8_lo(v128) -> v128 export {\n\
             block0(x: v128):\n\
               z = vconst 0, 0\n\
               r = shuffle x, z, [0, 16, 1, 16, 2, 16, 3, 16, 4, 16, 5, 16, 6, 16, 7, 16]\n\
               return r\n\
             }\n",
        );
        assert_eq!(w.iter().filter(|&&x| is_tbl(x)).count(), 0);
        assert_eq!(w.iter().filter(|&&x| is_zip1(x, 0)).count(), 1);

        let w = compile_words(
            "func @widen_u16_hi(v128) -> v128 export {\n\
             block0(x: v128):\n\
               z = vconst 0, 0\n\
               r = shuffle x, z, [8, 9, 16, 16, 10, 11, 16, 16, 12, 13, 16, 16, 14, 15, 16, 16]\n\
               return r\n\
             }\n",
        );
        assert_eq!(w.iter().filter(|&&x| is_tbl(x)).count(), 0);
        assert_eq!(w.iter().filter(|&&x| is_zip2(x, 1)).count(), 1);

        // 4. Swapped operand order: (zero, x) -> zip1.4s without tbl
        let w = compile_words(
            "func @widen_lo_swapped(v128) -> v128 export {\n\
             block0(x: v128):\n\
               z = vconst 0, 0\n\
               r = shuffle z, x, [16, 17, 18, 19, 0, 1, 2, 3, 20, 21, 22, 23, 0, 1, 2, 3]\n\
               return r\n\
             }\n",
        );
        assert_eq!(w.iter().filter(|&&x| is_tbl(x)).count(), 0);
        assert_eq!(w.iter().filter(|&&x| is_zip1(x, 2)).count(), 1);

        // 5. Negative test: nonzero second operand MUST NOT falsely match zip1
        let w = compile_words(
            "func @nonzero_y_stays_tbl(v128, v128) -> v128 export {\n\
             block0(x: v128, y: v128):\n\
               r = shuffle x, y, [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 16, 17, 18, 19]\n\
               return r\n\
             }\n",
        );
        assert_eq!(w.iter().filter(|&&x| is_zip1(x, 2)).count(), 0, "must not fold nonzero y into zip1");

        // 6. P2 coverage: zero-operand `uzp1.4s` and `trn1.4s` (no tbl!) + single-source zero.
        let is_uzp1 = |w: u32, sz: u32| w & 0xFFE0_FC00 == (0x4E00_1800 | (sz << 22));
        let is_trn1 = |w: u32, sz: u32| w & 0xFFE0_FC00 == (0x4E00_2800 | (sz << 22));
        let w = compile_words(
            "func @uzp1_zero(v128) -> v128 export {\n\
             block0(x: v128):\n\
               z = vconst 0, 0\n\
               r = shuffle x, z, [0, 1, 2, 3, 8, 9, 10, 11, 16, 16, 16, 16, 16, 16, 16, 16]\n\
               return r\n\
             }\n",
        );
        assert_eq!(w.iter().filter(|&&x| is_tbl(x)).count(), 0, "unexpected tbl for uzp1_zero: {w:#x?}");
        assert_eq!(w.iter().filter(|&&x| is_uzp1(x, 2)).count(), 1, "expected uzp1.4s: {w:#x?}");

        let w = compile_words(
            "func @trn1_zero(v128) -> v128 export {\n\
             block0(x: v128):\n\
               z = vconst 0, 0\n\
               r = shuffle x, z, [0, 1, 2, 3, 16, 16, 16, 16, 8, 9, 10, 11, 16, 16, 16, 16]\n\
               return r\n\
             }\n",
        );
        assert_eq!(w.iter().filter(|&&x| is_tbl(x)).count(), 0, "unexpected tbl for trn1_zero: {w:#x?}");
        assert_eq!(w.iter().filter(|&&x| is_trn1(x, 2)).count(), 1, "expected trn1.4s: {w:#x?}");
    }
}

#[cfg(test)]
mod target_feature_tests {
    use super::*;

    fn compile_words(isa: &Aarch64Isa, src: &str) -> Vec<u32> {
        let m = forge_ir::parse::parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{src}"));
        let (_, f) = m.defined_funcs().next().unwrap();
        let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
        code.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect()
    }

    fn linux_isa() -> Aarch64Isa {
        Aarch64Isa::new_with_overrides(Triple::parse("aarch64-unknown-linux-gnu").unwrap(), None, None, None, None)
    }

    fn windows_isa() -> Aarch64Isa {
        Aarch64Isa::new_with_overrides(Triple::parse("aarch64-pc-windows-msvc").unwrap(), None, None, None, None)
    }

    fn darwin_isa() -> Aarch64Isa {
        Aarch64Isa::new_with_overrides(Triple::parse("aarch64-apple-darwin").unwrap(), None, None, None, None)
    }

    /// 64-bit `ldaddal` (`enc_lse(Add, 3, acq_rel, ...)`).
    fn is_ldaddal_x(w: u32) -> bool {
        w & 0xffe0_fc00 == 0xf8e0_0000
    }

    /// 64-bit `casal` (`enc_cas(3, acq_rel, ...)`).
    fn is_casal_x(w: u32) -> bool {
        w & 0xffe0_fc00 == 0xc8e0_fc00
    }

    /// 64-bit `ldaxr` (`enc_ldxr(3, true, ...)`).
    fn is_ldaxr_x(w: u32) -> bool {
        w & 0xffff_fc00 == 0xc85f_fc00
    }

    /// 64-bit `stlxr` (`enc_stxr(3, true, ...)`).
    fn is_stlxr_x(w: u32) -> bool {
        w & 0xffe0_fc00 == 0xc800_fc00
    }

    /// `crc32b` (`0x1ac0_4000`) or `crc32cb` (`0x1ac0_5000`).
    fn is_crc32b(w: u32) -> bool {
        w & 0xffe0_fc00 == 0x1ac0_4000
    }

    fn is_crc32cb(w: u32) -> bool {
        w & 0xffe0_fc00 == 0x1ac0_5000
    }

    /// `udot.4s` (`0x6e80_9400`) and `sdot.4s` (`0x4e80_9400`).
    fn is_udot(w: u32) -> bool {
        w & 0xffe0_fc00 == 0x6e80_9400
    }

    fn is_sdot(w: u32) -> bool {
        w & 0xffe0_fc00 == 0x4e80_9400
    }

    /// Native scalar `fadd h<d>, h<n>, h<m>` (`enc_fpu_rrr(Add, H, ...)`).
    fn is_fadd_h(w: u32) -> bool {
        w & 0xffe0_fc00 == 0x1ee0_2800
    }

    /// Scalar `fadd s<d>, s<n>, s<m>` (`enc_fpu_rrr(Add, S, ...)`).
    fn is_fadd_s(w: u32) -> bool {
        w & 0xffe0_fc00 == 0x1e20_2800
    }

    fn crc_ir(poly: u32, attrs: &str) -> String {
        use std::fmt::Write;
        let mut s = format!(
            "func @crc(i32, i8) -> i32 export{attrs} {{\nblock0(v0: i32, v1: i8):\n  v2 = uext.i32 v1\n  v3 = bxor v0, v2\n  v4 = iconst.i32 1\n  v5 = iconst.i32 {poly}\n"
        );
        let mut state = 3;
        for i in 0..8 {
            let shift = 6 + i * 5;
            writeln!(s, "  v{shift} = ushr v{state}, v4").unwrap();
            writeln!(s, "  v{} = band v{state}, v4", shift + 1).unwrap();
            writeln!(s, "  v{} = ineg.i32 v{}", shift + 2, shift + 1).unwrap();
            writeln!(s, "  v{} = band v5, v{}", shift + 3, shift + 2).unwrap();
            state = shift + 4;
            writeln!(s, "  v{state} = bxor v{shift}, v{}", shift + 3).unwrap();
        }
        writeln!(s, "  return v{state}\n}}").unwrap();
        s
    }

    fn dotprod_ir(signed: bool, attrs: &str) -> String {
        let mut body = String::new();
        let (mut w, mut t) = (8usize, "t".to_string());
        for l in 0..2 {
            let shape = format!("i{}x{}", 2 * w, 128 / (2 * w));
            let splat = |x: u64| (0..64 / (2 * w)).fold(0u64, |a, k| a | x << (k * 2 * w));
            body += &format!("  by{l} = vconst {0:#x}, {0:#x}\n", splat(w as u64));
            if signed {
                body += &format!(
                    "  up{l} = vishl.{shape} {t}, by{l}\n  even{l} = vsshr.{shape} up{l}, by{l}\n  odd{l} = vsshr.{shape} {t}, by{l}\n"
                );
            } else {
                body += &format!(
                    "  low{l} = vconst {0:#x}, {0:#x}\n  even{l} = vband.{shape} {t}, low{l}\n  odd{l} = vushr.{shape} {t}, by{l}\n",
                    splat((1 << w) - 1)
                );
            }
            body += &format!("  sum{l} = viadd.{shape} even{l}, odd{l}\n");
            (w, t) = (2 * w, format!("sum{l}"));
        }
        format!(
            "func @dot(v128, v128) -> v128 export{attrs} {{\nblock0(acc: v128, t: v128):\n{body}  r = viadd.i32x4 acc, {t}\n  return r\n}}\n"
        )
    }

    #[test]
    fn from_names_resolves_direct_and_implied_features() {
        assert_eq!(Aarch64Features::from_names([]), Aarch64Features::default());
        assert_eq!(Aarch64Features::from_names(["neon", "aes", "sha3", "bti"]), Aarch64Features::default());
        assert_eq!(Aarch64Features::from_names(["lse"]), Aarch64Features { lse: true, ..Default::default() });
        assert_eq!(Aarch64Features::from_names(["lse128"]), Aarch64Features { lse: true, ..Default::default() });
        assert_eq!(Aarch64Features::from_names(["crc"]), Aarch64Features { crc: true, ..Default::default() });
        assert_eq!(Aarch64Features::from_names(["dotprod"]), Aarch64Features { dotprod: true, ..Default::default() });
        for f in ["fp16", "fhm", "sve", "sve2", "sve2-aes"] {
            assert_eq!(Aarch64Features::from_names([f]), Aarch64Features { fp16: true, ..Default::default() }, "{f}");
        }
        for f in ["v8.1a", "v8.2a", "v8.3a"] {
            assert_eq!(Aarch64Features::from_names([f]), Aarch64Features { lse: true, crc: true, ..Default::default() }, "{f}");
        }
        for f in ["v8.4a", "v8.5a", "v9a"] {
            assert_eq!(
                Aarch64Features::from_names([f]),
                Aarch64Features { lse: true, crc: true, dotprod: true, fp16: false },
                "{f}"
            );
        }
    }

    #[test]
    fn linux_and_windows_atomics_honor_lse_feature_and_override() {
        let rmw = |attrs: &str| {
            format!("func @f(i64, i64) -> i64 export{attrs} {{\nblock0(p: i64, v: i64):\n  r = atomic_rmw.i64 add acqrel p, v\n  return r\n}}\n")
        };
        let cas = |attrs: &str| {
            format!("func @f(i64, i64, i64) -> i64 export{attrs} {{\nblock0(p: i64, e: i64, n: i64):\n  r = atomic_cas.i64 acqrel p, e, n\n  return r\n}}\n")
        };

        for isa in [linux_isa(), windows_isa()] {
            let w_rmw_plain = compile_words(&isa, &rmw(""));
            assert!(w_rmw_plain.iter().any(|&w| is_ldaxr_x(w)), "expected ldaxr: {w_rmw_plain:08x?}");
            assert!(w_rmw_plain.iter().any(|&w| is_stlxr_x(w)), "expected stlxr: {w_rmw_plain:08x?}");
            assert!(!w_rmw_plain.iter().any(|&w| is_ldaddal_x(w)), "unexpected ldaddal: {w_rmw_plain:08x?}");

            let w_cas_plain = compile_words(&isa, &cas(""));
            assert!(w_cas_plain.iter().any(|&w| is_ldaxr_x(w)), "expected ldaxr: {w_cas_plain:08x?}");
            assert!(w_cas_plain.iter().any(|&w| is_stlxr_x(w)), "expected stlxr: {w_cas_plain:08x?}");
            assert!(!w_cas_plain.iter().any(|&w| is_casal_x(w)), "unexpected casal: {w_cas_plain:08x?}");

            for attr in [" target_features \"lse\"", " target_features \"v8.1a\""] {
                let w_rmw = compile_words(&isa, &rmw(attr));
                assert!(w_rmw.iter().any(|&w| is_ldaddal_x(w)), "{attr}: expected ldaddal: {w_rmw:08x?}");
                assert!(!w_rmw.iter().any(|&w| is_ldaxr_x(w) || is_stlxr_x(w)), "{attr}: unexpected LL/SC: {w_rmw:08x?}");

                let w_cas = compile_words(&isa, &cas(attr));
                assert!(w_cas.iter().any(|&w| is_casal_x(w)), "{attr}: expected casal: {w_cas:08x?}");
                assert!(!w_cas.iter().any(|&w| is_ldaxr_x(w) || is_stlxr_x(w)), "{attr}: unexpected LL/SC: {w_cas:08x?}");
            }
        }

        // FORGE_AARCH64_LSE=0 disables LSE even when the function declares `lse`.
        let lse_off = Aarch64Isa::new_with_overrides(
            Triple::parse("aarch64-unknown-linux-gnu").unwrap(),
            Some(false),
            None,
            None,
            None,
        );
        let w = compile_words(&lse_off, &rmw(" target_features \"lse\""));
        assert!(w.iter().any(|&w| is_ldaxr_x(w)) && !w.iter().any(|&w| is_ldaddal_x(w)), "{w:08x?}");
        let w = compile_words(&lse_off, &cas(" target_features \"lse\""));
        assert!(w.iter().any(|&w| is_ldaxr_x(w)) && !w.iter().any(|&w| is_casal_x(w)), "{w:08x?}");

        // FORGE_AARCH64_LSE=1 enables LSE even without `target_features`.
        let lse_on = Aarch64Isa::new_with_overrides(
            Triple::parse("aarch64-unknown-linux-gnu").unwrap(),
            Some(true),
            None,
            None,
            None,
        );
        let w = compile_words(&lse_on, &rmw(""));
        assert!(w.iter().any(|&w| is_ldaddal_x(w)), "{w:08x?}");
    }

    #[test]
    fn linux_and_windows_crc_honors_crc_feature_and_override() {
        for isa in [linux_isa(), windows_isa()] {
            let ieee_plain = compile_words(&isa, &crc_ir(0xedb8_8320, ""));
            assert!(!ieee_plain.iter().any(|&w| is_crc32b(w)), "unexpected crc32b without feature: {ieee_plain:08x?}");
            let cast_plain = compile_words(&isa, &crc_ir(0x82f6_3b78, ""));
            assert!(!cast_plain.iter().any(|&w| is_crc32cb(w)), "unexpected crc32cb without feature: {cast_plain:08x?}");

            let ieee_hw = compile_words(&isa, &crc_ir(0xedb8_8320, " target_features \"crc\""));
            assert!(ieee_hw.iter().any(|&w| is_crc32b(w)), "expected crc32b: {ieee_hw:08x?}");
            let cast_hw = compile_words(&isa, &crc_ir(0x82f6_3b78, " target_features \"crc\""));
            assert!(cast_hw.iter().any(|&w| is_crc32cb(w)), "expected crc32cb: {cast_hw:08x?}");
        }

        let crc_off = Aarch64Isa::new_with_overrides(
            Triple::parse("aarch64-unknown-linux-gnu").unwrap(),
            None,
            Some(false),
            None,
            None,
        );
        let w = compile_words(&crc_off, &crc_ir(0xedb8_8320, " target_features \"crc\""));
        assert!(!w.iter().any(|&w| is_crc32b(w)), "FORGE_AARCH64_CRC=0 must suppress crc32b: {w:08x?}");
    }

    #[test]
    fn linux_and_windows_dotprod_honors_dotprod_feature_and_override() {
        for isa in [linux_isa(), windows_isa()] {
            let u_plain = compile_words(&isa, &dotprod_ir(false, ""));
            assert!(!u_plain.iter().any(|&w| is_udot(w)), "unexpected udot without feature: {u_plain:08x?}");
            let s_plain = compile_words(&isa, &dotprod_ir(true, ""));
            assert!(!s_plain.iter().any(|&w| is_sdot(w)), "unexpected sdot without feature: {s_plain:08x?}");

            for attr in [" target_features \"dotprod\"", " target_features \"v8.4a\""] {
                let u_hw = compile_words(&isa, &dotprod_ir(false, attr));
                assert!(u_hw.iter().any(|&w| is_udot(w)), "{attr}: expected udot: {u_hw:08x?}");
                let s_hw = compile_words(&isa, &dotprod_ir(true, attr));
                assert!(s_hw.iter().any(|&w| is_sdot(w)), "{attr}: expected sdot: {s_hw:08x?}");
            }
        }

        let dot_off = Aarch64Isa::new_with_overrides(
            Triple::parse("aarch64-unknown-linux-gnu").unwrap(),
            None,
            None,
            Some(false),
            None,
        );
        let u = compile_words(&dot_off, &dotprod_ir(false, " target_features \"dotprod\""));
        assert!(!u.iter().any(|&w| is_udot(w)), "FORGE_AARCH64_DOTPROD=0 must suppress udot: {u:08x?}");
        let s = compile_words(&dot_off, &dotprod_ir(true, " target_features \"dotprod\""));
        assert!(!s.iter().any(|&w| is_sdot(w)), "FORGE_AARCH64_DOTPROD=0 must suppress sdot: {s:08x?}");
    }

    #[test]
    fn linux_and_windows_fp16_honors_target_features_aarch64_fp16_and_override() {
        let fadd = |attrs: &str, directive: &str| {
            format!("func @f(f16, f16) -> f16 export{attrs} {{\n{directive}block0(a: f16, b: f16):\n  r = fadd a, b\n  return r\n}}\n")
        };

        for isa in [linux_isa(), windows_isa()] {
            // Without fp16: promotes to f32 (`fadd s`).
            let plain = compile_words(&isa, &fadd("", ""));
            assert!(!plain.iter().any(|&w| is_fadd_h(w)), "unexpected fadd h without fp16: {plain:08x?}");
            assert!(plain.iter().any(|&w| is_fadd_s(w)), "expected f32 promotion: {plain:08x?}");

            // With `target_features "fp16"` (no `aarch64_fp16` directive): native `fadd h0, h0, h1`.
            let hw = compile_words(&isa, &fadd(" target_features \"fp16\"", ""));
            assert!(hw.iter().any(|&w| is_fadd_h(w)), "expected native fadd h: {hw:08x?}");
            assert!(!hw.iter().any(|&w| is_fadd_s(w)), "unexpected f32 promotion: {hw:08x?}");
            assert_eq!(hw, [0x1ee1_2800, 0xd65f_03c0]);

            // Explicit `aarch64_fp16 0` (e.g. `-C target-feature=-fp16`) wins over `target_features`.
            let disabled = compile_words(&isa, &fadd(" target_features \"fp16\"", "  aarch64_fp16 0\n"));
            assert!(!disabled.iter().any(|&w| is_fadd_h(w)), "aarch64_fp16 0 must disable native f16: {disabled:08x?}");
            assert!(disabled.iter().any(|&w| is_fadd_s(w)), "expected f32 promotion: {disabled:08x?}");
        }

        // Apple Silicon still respects explicit `aarch64_fp16 0`.
        let darwin_off = compile_words(&darwin_isa(), &fadd("", "  aarch64_fp16 0\n"));
        assert!(!darwin_off.iter().any(|&w| is_fadd_h(w)), "{darwin_off:08x?}");
        assert!(darwin_off.iter().any(|&w| is_fadd_s(w)), "{darwin_off:08x?}");

        // FORGE_AARCH64_FP16=0 disables native fp16 even with `target_features "fp16"` and `aarch64_fp16 1`.
        let fp16_off = Aarch64Isa::new_with_overrides(
            Triple::parse("aarch64-unknown-linux-gnu").unwrap(),
            None,
            None,
            None,
            Some(false),
        );
        let w = compile_words(&fp16_off, &fadd(" target_features \"fp16\"", "  aarch64_fp16 1\n"));
        assert!(!w.iter().any(|&w| is_fadd_h(w)), "FORGE_AARCH64_FP16=0 must disable native f16: {w:08x?}");
        assert!(w.iter().any(|&w| is_fadd_s(w)), "{w:08x?}");
    }

    #[test]
    fn cache_features_distinguishes_unset_false_and_true_overrides() {
        let linux = || Triple::parse("aarch64-unknown-linux-gnu").unwrap();
        let base = Aarch64Isa::new_with_overrides(linux(), None, None, None, None).cache_features();
        for (lse, crc, dotprod, fp16) in [
            (Some(false), None, None, None),
            (Some(true), None, None, None),
            (None, Some(false), None, None),
            (None, Some(true), None, None),
            (None, None, Some(false), None),
            (None, None, Some(true), None),
            (None, None, None, Some(false)),
            (None, None, None, Some(true)),
        ] {
            let other = Aarch64Isa::new_with_overrides(linux(), lse, crc, dotprod, fp16).cache_features();
            assert_ne!(base, other, "override ({lse:?}, {crc:?}, {dotprod:?}, {fp16:?}) must not collide with unset");
        }
    }
}

#[cfg(test)]
mod android_target_tests {
    use super::*;
    use forge_codegen::RelocKind;

    fn isa_for(triple: &str) -> Aarch64Isa {
        Aarch64Isa::new(Triple::parse(triple).unwrap())
    }

    #[test]
    fn android_reserves_x18_like_darwin_and_windows() {
        // Bionic uses x18 as the shadow-call-stack pointer: the allocator
        // must never hand it out on Android.
        assert!(!isa_for("aarch64-linux-android").x18_allocatable());
        assert!(!is_android(&Triple::parse("aarch64-unknown-linux-gnu").unwrap()));
        assert!(is_android(&Triple::parse("aarch64-linux-android").unwrap()));
        // Plain Linux leaves x18 to the program.
        assert!(isa_for("aarch64-unknown-linux-gnu").x18_allocatable());
        assert!(isa_for("aarch64-unknown-linux-musl").x18_allocatable());
        // Darwin and Windows reserve it too.
        assert!(!isa_for("aarch64-apple-darwin").x18_allocatable());
        assert!(!isa_for("aarch64-pc-windows-msvc").x18_allocatable());
        // The cache key encodes the same decision (bit 2), so a store entry
        // compiled for Android never collides with one for plain Linux.
        for t in ["aarch64-linux-android", "aarch64-unknown-linux-gnu", "aarch64-apple-darwin"] {
            let isa = isa_for(t);
            assert_eq!((isa.cache_features().unwrap() >> 2) & 1 == 1, isa.x18_allocatable(), "{t}");
        }
        assert_ne!(
            isa_for("aarch64-linux-android").cache_features(),
            isa_for("aarch64-unknown-linux-gnu").cache_features()
        );
    }

    /// The IR of one function reading a thread-local, as `crates/forge/tests/targets.rs` uses.
    const TLS_IR: &str = "data @tl local tls align 8 = \"\\07\\00\\00\\00\\00\\00\\00\\00\"\n\
         func @f() -> i64 export {\nblock0:\n  p = tls_addr @tl\n  v = load.i64 p\n  return v\n}\n";

    fn tls_reloc_kinds(triple: &str) -> Vec<RelocKind> {
        let m = forge_ir::parse::parse_module(TLS_IR).unwrap();
        let isa = isa(Triple::parse(triple).unwrap());
        let (_, f) = m.defined_funcs().next().unwrap();
        let cf = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap();
        cf.relocs.iter().map(|r| r.kind).collect()
    }

    #[test]
    fn android_emits_tlsdesc_thread_locals() {
        // Bionic resolves TLSDESC on API 29+ (ANDROID_MIN_API): Android must
        // get the same four-relocation descriptor call as Linux ELF, never
        // Darwin's TLV sequence.
        let desc = [
            RelocKind::Arm64TlsDescPage21,
            RelocKind::Arm64TlsDescLd64Lo12,
            RelocKind::Arm64TlsDescAddLo12,
            RelocKind::Arm64TlsDescCall,
        ];
        for t in ["aarch64-linux-android", "aarch64-unknown-linux-gnu", "aarch64-unknown-linux-musl"] {
            let kinds = tls_reloc_kinds(t);
            for want in desc {
                assert!(kinds.contains(&want), "{t} misses {want:?} in {kinds:?}");
            }
            assert!(!kinds.contains(&RelocKind::Arm64TlvPage21), "{t} must not use Darwin TLV: {kinds:?}");
        }
        let darwin = tls_reloc_kinds("aarch64-apple-darwin");
        assert!(darwin.contains(&RelocKind::Arm64TlvPage21), "{darwin:?}");
        assert!(!darwin.contains(&RelocKind::Arm64TlsDescCall), "{darwin:?}");
    }

    #[test]
    fn android_constants_match_the_ndk_contract() {
        // These are also used by forge-tool when selecting an NDK wrapper.
        assert_eq!(ANDROID_MIN_API, 29);
        assert_eq!(ANDROID_MAX_PAGE_SIZE, 16384);
        assert!(ANDROID_MAX_PAGE_SIZE.is_power_of_two());
    }
}
