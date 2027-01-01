//! Lowering errors: every construct Forge does not lower is reported, never guessed.

use std::fmt;

/// Why a translation unit falls back to the real compiler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReasonKind {
    /// Target triple Forge does not compile C for.
    Target,
    /// `x86_fp80`, `ppc_fp128`, `bfloat`.
    FloatFormat,
    /// Exceptions of another kind than those of C++ (a personality function whose
    /// tables Forge does not write), or used as C++ never does.
    Exceptions,
    /// `callbr` (asm goto).
    CallBr,
    /// `indirectbr` and `blockaddress` (computed goto).
    IndirectBranch,
    /// Variable-size `alloca`, `alloca` outside the entry block, `llvm.stacksave`.
    DynamicAlloca,
    /// `musttail` and `notail` calls, `"disable-tail-calls"` functions.
    MustTail,
    /// An LLVM `va_arg` instruction on a target where Clang never emits one.
    VaArg,
    /// Calls to `returns_twice` functions (`setjmp`, `sigsetjmp`, `vfork`, ...).
    ReturnsTwice,
    /// `"no-builtins"` / `nobuiltin`.
    NoBuiltins,
    /// `strictfp` and `llvm.experimental.constrained.*`.
    StrictFp,
    /// `naked` functions.
    Naked,
    /// Stack probes closer to each other than Forge's (`"stack-probe-size"`).
    StackProbe,
    /// CET, BTI, PAC or GCS enforcement.
    ControlFlowProtection,
    /// `!kcfi_type` or KCFI operand bundles.
    Kcfi,
    /// `!func_sanitize` and sanitizer intrinsics.
    Sanitizer,
    /// `prefix` or `prologue` data.
    PrefixPrologue,
    /// Operand bundles other than the benign `llvm.assume` ones.
    OperandBundle,
    /// Calling conventions other than C, `fastcc`, `x86_64_sysvcc`, `win64cc`.
    CallingConvention,
    /// Functions placed in a custom section.
    FunctionSection,
    /// Aliases of functions (or of non-zero offsets into data).
    FunctionAlias,
    /// `ifunc` symbols.
    Ifunc,
    /// `common` linkage.
    CommonLinkage,
    /// A hidden `extern_weak` symbol.
    ExternWeak,
    /// COMDAT groups Forge cannot express.
    Comdat,
    /// Thread-locals in a custom section, or TLS addresses in static data.
    TlsSection,
    /// Relative-pointer constant expressions (`sub (ptrtoint @a, ptrtoint @b)`).
    RelativePointer,
    /// Vectors wider than 128 bits, or of an unsupported width or element.
    WideVector,
    /// `<N x i1>` masks outside a compare feeding `sext`/`zext`/`select`.
    VectorMask,
    /// Inline assembly other than the three semantics-free shapes.
    InlineAsm,
    /// `inreg`, `inalloca`, `preallocated`, `byref`, swift and other ABI
    /// attributes, `"no_caller_saved_registers"`, `"no_callee_saved_registers"`.
    AbiAttribute,
    /// Volatile `llvm.memcpy`/`memmove`/`memset`.
    VolatileMemIntrinsic,
    /// An `llvm.*` intrinsic Forge does not lower.
    Intrinsic,
    /// A type Forge cannot represent (scalable vectors, address spaces, `i129+`).
    Type,
    /// A constant expression Forge cannot evaluate.
    ConstantExpr,
    /// `optnone` functions (`-O0` input).
    OptNone,
    /// An atomic access Forge cannot express (misaligned, odd width, `i128`).
    Atomic,
    /// A linkage Forge cannot express (`appending` outside `llvm.*`, weak
    /// hidden symbols, weak data aliases and aliases of weak data, ...).
    Linkage,
    /// Anything else.
    Other,
}

impl ReasonKind {
    /// Short stable name, for logs and statistics.
    pub fn name(self) -> &'static str {
        match self {
            Self::Target => "target",
            Self::FloatFormat => "float-format",
            Self::Exceptions => "exceptions",
            Self::CallBr => "callbr",
            Self::IndirectBranch => "indirect-branch",
            Self::DynamicAlloca => "dynamic-alloca",
            Self::MustTail => "musttail",
            Self::VaArg => "va-arg",
            Self::ReturnsTwice => "returns-twice",
            Self::NoBuiltins => "no-builtins",
            Self::StrictFp => "strictfp",
            Self::Naked => "naked",
            Self::StackProbe => "stack-probe",
            Self::ControlFlowProtection => "control-flow-protection",
            Self::Kcfi => "kcfi",
            Self::Sanitizer => "sanitizer",
            Self::PrefixPrologue => "prefix-prologue",
            Self::OperandBundle => "operand-bundle",
            Self::CallingConvention => "calling-convention",
            Self::FunctionSection => "function-section",
            Self::FunctionAlias => "function-alias",
            Self::Ifunc => "ifunc",
            Self::CommonLinkage => "common-linkage",
            Self::ExternWeak => "extern-weak",
            Self::Comdat => "comdat",
            Self::TlsSection => "tls",
            Self::RelativePointer => "relative-pointer",
            Self::WideVector => "wide-vector",
            Self::VectorMask => "vector-mask",
            Self::InlineAsm => "inline-asm",
            Self::AbiAttribute => "abi-attribute",
            Self::VolatileMemIntrinsic => "volatile-mem-intrinsic",
            Self::Intrinsic => "intrinsic",
            Self::Type => "type",
            Self::ConstantExpr => "constant-expr",
            Self::OptNone => "optnone",
            Self::Atomic => "atomic",
            Self::Linkage => "linkage",
            Self::Other => "other",
        }
    }
}

/// A construct the lowerer refuses, with where it was found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reason {
    pub kind: ReasonKind,
    pub detail: String,
    /// The LLVM function being lowered, if any.
    pub function: Option<String>,
}

impl fmt::Display for Reason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.kind.name())?;
        if !self.detail.is_empty() {
            write!(f, ": {}", self.detail)?;
        }
        if let Some(func) = &self.function {
            write!(f, " (in @{func})")?;
        }
        Ok(())
    }
}

/// Error of [`lower_module`](crate::lower_module).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LowerError {
    /// A construct outside the supported subset: the caller falls back.
    Unsupported(Reason),
    /// The input contradicts itself (undefined value, wrong operand types, ...).
    Malformed(String),
}

impl LowerError {
    pub fn unsupported(kind: ReasonKind, detail: impl Into<String>) -> Self {
        Self::Unsupported(Reason { kind, detail: detail.into(), function: None })
    }

    pub fn malformed(msg: impl Into<String>) -> Self {
        Self::Malformed(msg.into())
    }

    /// The reason, for an unsupported construct.
    pub fn reason(&self) -> Option<&Reason> {
        match self {
            Self::Unsupported(r) => Some(r),
            Self::Malformed(_) => None,
        }
    }

    /// Attaches the function being lowered (kept if already set).
    pub(crate) fn in_function(self, name: &str) -> Self {
        match self {
            Self::Unsupported(mut r) => {
                if r.function.is_none() {
                    r.function = Some(name.to_string());
                }
                Self::Unsupported(r)
            }
            Self::Malformed(m) => Self::Malformed(format!("{m} (in @{name})")),
        }
    }
}

impl fmt::Display for LowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(r) => write!(f, "unsupported: {r}"),
            Self::Malformed(m) => write!(f, "malformed input: {m}"),
        }
    }
}

impl std::error::Error for LowerError {}

pub(crate) type LResult<T> = Result<T, LowerError>;

/// Shorthand for an unsupported-construct error.
pub(crate) fn unsupported<T>(kind: ReasonKind, detail: impl Into<String>) -> LResult<T> {
    Err(LowerError::unsupported(kind, detail))
}

/// Shorthand for a malformed-input error.
pub(crate) fn malformed<T>(msg: impl Into<String>) -> LResult<T> {
    Err(LowerError::malformed(msg))
}
