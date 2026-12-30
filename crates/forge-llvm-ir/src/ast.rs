//! Typed AST for LLVM text IR modules.

use rustc_hash::FxHashMap;

/// A parsed LLVM IR module.
#[derive(Debug, Clone, Default)]
pub struct Module<'a> {
    pub source_filename: Option<&'a str>,
    pub target_datalayout: Option<&'a str>,
    pub target_triple: Option<&'a str>,
    pub module_asm: Vec<&'a str>,
    pub named_types: FxHashMap<&'a str, StructDef<'a>>,
    pub comdats: Vec<Comdat<'a>>,
    pub globals: Vec<GlobalVar<'a>>,
    pub aliases: Vec<GlobalAlias<'a>>,
    pub ifuncs: Vec<GlobalIfunc<'a>>,
    pub functions: Vec<Function<'a>>,
    pub attr_groups: FxHashMap<u32, Vec<Attr<'a>>>,
    /// Entries of `!llvm.module.flags`, in list order.
    pub module_flags: Vec<ModuleFlag<'a>>,
    /// Entries of `!llvm.linker.options`, in list order: the arguments each
    /// one gives the linker (raw slices inside the quotes).
    pub linker_options: Vec<Vec<&'a str>>,
    /// Sorted instruction offsets with an i64 range contained in
    /// [0, i64::MAX). Only a single, non-wrapping interval is recorded.
    pub nonnegative_i64: Vec<usize>,
    pub debug: DebugMetadata<'a>,
}

impl<'a> Module<'a> {
    /// First `!llvm.module.flags` entry with the given key, if any.
    pub fn module_flag(&self, key: &str) -> Option<&ModuleFlag<'a>> {
        self.module_flags.iter().find(|f| f.key == key)
    }
}

/// One `!llvm.module.flags` entry: `!{i32 <behavior>, !"<key>", <value>}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModuleFlag<'a> {
    /// Merge behavior (1 = Error, 2 = Warning, 3 = Require, 4 = Override, 5 = Append,
    /// 6 = AppendUnique, 7 = Max, 8 = Min).
    pub behavior: u32,
    pub key: &'a str,
    pub value: ModuleFlagValue<'a>,
}

impl ModuleFlag<'_> {
    /// Integer value of the flag, if it is an integer constant.
    pub fn int_value(&self) -> Option<i64> {
        match self.value {
            ModuleFlagValue::Int(v) => Some(v),
            _ => None,
        }
    }
}

/// Value operand of a module flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModuleFlagValue<'a> {
    /// Integer constant (`i32 1`), sign-extended to `i64`.
    Int(i64),
    /// Metadata string (`!"lp64d"`), raw slice inside the quotes.
    String(&'a str),
    /// Any other operand (metadata node, tuple, or non-integer constant).
    Other,
}

/// Definition of a named struct type (`%struct.Foo = type { ... }` or `opaque`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StructDef<'a> {
    Opaque,
    Body { packed: bool, fields: Vec<Type<'a>> },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LocalRef<'a> {
    Numbered(u32),
    Named(&'a str),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GlobalRef<'a> {
    Numbered(u32),
    Named(&'a str),
}

impl<'a> GlobalRef<'a> {
    pub fn as_name(&self) -> Option<&'a str> {
        match self {
            Self::Named(s) => Some(s),
            Self::Numbered(_) => None,
        }
    }
}

/// LLVM IR type (opaque pointers only; typed pointers are rejected during parsing).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Type<'a> {
    Void,
    Int(u32),
    Half,
    BFloat,
    Float,
    Double,
    X86Fp80,
    Fp128,
    PpcFp128,
    Ptr(u32),
    Array(u64, Box<Type<'a>>),
    Vector {
        count: u32,
        scalable: bool,
        elem: Box<Type<'a>>,
    },
    Struct {
        packed: bool,
        fields: Vec<Type<'a>>,
    },
    /// Reference to a named struct (`%struct.Foo`, or `%0` for numbered types), spelled
    /// exactly as its key in `Module::named_types`.
    NamedStruct(&'a str),
    Func {
        ret: Box<Type<'a>>,
        params: Vec<Type<'a>>,
        varargs: bool,
    },
    Label,
    Token,
    Metadata,
}

impl Type<'_> {
    pub fn is_void(&self) -> bool {
        matches!(self, Self::Void)
    }

    pub fn is_ptr(&self) -> bool {
        matches!(self, Self::Ptr(_))
    }

    pub fn is_int(&self) -> bool {
        matches!(self, Self::Int(_))
    }

    /// Map a scalar or fixed-width SIMD LLVM type to its `forge_ir::Type`, if directly representable.
    ///
    /// `i1` maps to `I8`, pointers map to the integer type of `ptr_bits`, and fixed vectors map
    /// by total width: 128, 256 and 512 bits to `V128`, `V256` and `V512`. A 64-bit vector
    /// (`<2 x i32>`, `<8 x i8>`, `<2 x float>`) also maps to `V128`: its lanes live in the low
    /// 64 bits of the register and the high 64 bits are undefined, so lowering must never read
    /// them back as data (loads and stores of such a vector move 8 bytes, not 16). Scalable
    /// vectors, `i1` vectors, and vectors of other widths return `None`.
    pub fn to_forge_type(&self, ptr_bits: u32) -> Option<forge_ir::Type> {
        match self {
            Self::Ptr(_) => match ptr_bits {
                32 => Some(forge_ir::Type::I32),
                64 => Some(forge_ir::Type::I64),
                _ => None,
            },
            Self::Int(1 | 8) => Some(forge_ir::Type::I8),
            Self::Int(16) => Some(forge_ir::Type::I16),
            Self::Int(32) => Some(forge_ir::Type::I32),
            Self::Int(64) => Some(forge_ir::Type::I64),
            Self::Int(128) => Some(forge_ir::Type::I128),
            Self::Half => Some(forge_ir::Type::F16),
            Self::Float => Some(forge_ir::Type::F32),
            Self::Double => Some(forge_ir::Type::F64),
            Self::Vector {
                count,
                scalable: false,
                elem,
            } => {
                let elem_bits = match elem.as_ref() {
                    Self::Int(b) if *b >= 8 => *b,
                    Self::Half => 16,
                    Self::Float => 32,
                    Self::Double => 64,
                    Self::Ptr(_) => ptr_bits,
                    _ => return None,
                };
                match u64::from(*count).checked_mul(u64::from(elem_bits))? {
                    64 | 128 => Some(forge_ir::Type::V128),
                    256 => Some(forge_ir::Type::V256),
                    512 => Some(forge_ir::Type::V512),
                    _ => None,
                }
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Linkage {
    #[default]
    External,
    Private,
    Internal,
    AvailableExternally,
    LinkOnce,
    LinkOnceOdr,
    Weak,
    WeakOdr,
    Common,
    Appending,
    ExternWeak,
}

impl Linkage {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::External => "external",
            Self::Private => "private",
            Self::Internal => "internal",
            Self::AvailableExternally => "available_externally",
            Self::LinkOnce => "linkonce",
            Self::LinkOnceOdr => "linkonce_odr",
            Self::Weak => "weak",
            Self::WeakOdr => "weak_odr",
            Self::Common => "common",
            Self::Appending => "appending",
            Self::ExternWeak => "extern_weak",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Visibility {
    #[default]
    Default,
    Hidden,
    Protected,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum UnnamedAddr {
    #[default]
    None,
    UnnamedAddr,
    LocalUnnamedAddr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ThreadLocalModel {
    GeneralDynamic,
    LocalDynamic,
    InitialExec,
    LocalExec,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CallConv {
    #[default]
    C,
    Fast,
    Cold,
    SysV64,
    Win64,
    PreserveMost,
    PreserveAll,
    Swift,
    /// The pieces of Swift's `async` functions, which end in `musttail` calls
    /// of one another.
    SwiftTail,
    Tail,
    /// The callee preserves almost every register: the wrappers of C++
    /// `thread_local` variables on Darwin.
    CxxFastTls,
    /// Any other calling convention, by LLVM `CallingConv::ID` (`cc 92`, `x86_regcallcc`,
    /// `amdgpu_kernel`, ...). `u32::MAX` marks a keyword whose numeric ID is unknown.
    Other(u32),
}

impl CallConv {
    /// True for conventions Forge lowers natively (`ccc`, `fastcc`, `x86_64_sysvcc`, `win64cc`,
    /// `swiftcc`, `swifttailcc`).
    pub fn is_supported(self) -> bool {
        matches!(self, Self::C | Self::Fast | Self::SysV64 | Self::Win64 | Self::Swift | Self::SwiftTail)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Comdat<'a> {
    pub name: &'a str,
    pub kind: &'a str,
}

#[derive(Debug, Clone)]
pub struct GlobalVar<'a> {
    pub name: GlobalRef<'a>,
    pub linkage: Linkage,
    pub visibility: Visibility,
    pub dso_local: bool,
    pub thread_local: Option<ThreadLocalModel>,
    pub unnamed_addr: UnnamedAddr,
    pub addrspace: u32,
    pub externally_initialized: bool,
    pub is_constant: bool,
    pub ty: Type<'a>,
    pub initializer: Option<Constant<'a>>,
    pub section: Option<&'a str>,
    pub comdat: Option<&'a str>,
    pub align: Option<u64>,
    pub attrs: Vec<Attr<'a>>,
    pub attr_groups: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct GlobalAlias<'a> {
    pub name: GlobalRef<'a>,
    pub linkage: Linkage,
    pub visibility: Visibility,
    pub dso_local: bool,
    pub thread_local: Option<ThreadLocalModel>,
    pub unnamed_addr: UnnamedAddr,
    pub ty: Type<'a>,
    pub aliasee_ty: Type<'a>,
    pub aliasee: Constant<'a>,
}

#[derive(Debug, Clone)]
pub struct GlobalIfunc<'a> {
    pub name: GlobalRef<'a>,
    pub linkage: Linkage,
    pub visibility: Visibility,
    pub dso_local: bool,
    pub ty: Type<'a>,
    pub resolver_ty: Type<'a>,
    pub resolver: Constant<'a>,
}

/// Known + tolerant attribute representation for return, param, function, and call attributes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Attr<'a> {
    ZeroExt,
    SignExt,
    InReg,
    ByVal(Option<Type<'a>>),
    ByRef(Option<Type<'a>>),
    Preallocated(Option<Type<'a>>),
    InAlloca(Option<Type<'a>>),
    StructRet(Option<Type<'a>>),
    ElementType(Type<'a>),
    Align(u64),
    Dereferenceable(u64),
    NoAlias,
    NoUndef,
    NoInline,
    AlwaysInline,
    InlineHint,
    OptNone,
    OptSize,
    MinSize,
    Cold,
    NoReturn,
    NoUnwind,
    ReturnsTwice,
    Naked,
    StrictFp,
    Ssp,
    SspStrong,
    SspReq,
    UwTable(Option<&'a str>),
    /// `alignstack(N)` or `alignstack=N` (attribute-group spelling), in bytes.
    AlignStack(Option<u64>),
    KeyValue(&'a str, &'a str),
    StringFlag(&'a str),
    /// Any other recognized or future LLVM attribute (e.g. `memory(...)`, `captures(...)`,
    /// `range(...)`, `initializes(...)`, `nofpclass(...)`, `dead_on_unwind`, `writable`).
    Other(&'a str),
}

#[derive(Debug, Clone)]
pub struct Param<'a> {
    pub ty: Type<'a>,
    pub attrs: Vec<Attr<'a>>,
    pub name: Option<LocalRef<'a>>,
}

#[derive(Debug, Clone)]
pub struct Function<'a> {
    pub name: GlobalRef<'a>,
    pub is_declaration: bool,
    pub linkage: Linkage,
    pub visibility: Visibility,
    pub dso_local: bool,
    pub unnamed_addr: UnnamedAddr,
    pub cconv: CallConv,
    pub ret_attrs: Vec<Attr<'a>>,
    pub ret_ty: Type<'a>,
    pub params: Vec<Param<'a>>,
    pub varargs: bool,
    pub fn_attrs: Vec<Attr<'a>>,
    pub attr_groups: Vec<u32>,
    pub section: Option<&'a str>,
    pub comdat: Option<&'a str>,
    pub align: Option<u64>,
    pub gc: Option<&'a str>,
    pub personality: Option<(Type<'a>, Constant<'a>)>,
    /// `prefix <ty> <val>` data placed before the function entry point.
    pub prefix: Option<(Type<'a>, Constant<'a>)>,
    /// `prologue <ty> <val>` data emitted at the start of the function body.
    pub prologue: Option<(Type<'a>, Constant<'a>)>,
    pub dbg: Option<u32>,
    /// Names of function metadata attachments other than `!dbg` (`kcfi_type`, `func_sanitize`,
    /// `prof`, `type`, ...), in source order.
    pub metadata_attachments: Vec<&'a str>,
    pub blocks: Vec<BasicBlock<'a>>,
}

#[derive(Debug, Clone)]
pub struct BasicBlock<'a> {
    pub label: Option<LocalRef<'a>>,
    pub insts: Vec<Inst<'a>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InlineAsm<'a> {
    pub has_side_effects: bool,
    pub align_stack: bool,
    pub inteldialect: bool,
    pub unwind: bool,
    pub template: &'a str,
    pub constraints: &'a str,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Constant<'a> {
    Int(&'a str),
    Bool(bool),
    Float(&'a str),
    Null,
    ZeroInitializer,
    Undef,
    Poison,
    None,
    CString(&'a str),
    Array(Vec<(Type<'a>, Constant<'a>)>),
    /// An array of integer literals of one width, `[i16 5, i16 -1]`. The parser gives this
    /// form to every such array that is written the way LLVM writes it.
    IntArray(IntArray),
    Struct {
        packed: bool,
        fields: Vec<(Type<'a>, Constant<'a>)>,
    },
    Vector(Vec<(Type<'a>, Constant<'a>)>),
    Splat {
        elem_ty: Type<'a>,
        elem: Box<Constant<'a>>,
    },
    Global(GlobalRef<'a>),
    BlockAddress {
        func: GlobalRef<'a>,
        block: LocalRef<'a>,
    },
    DsoLocalEquivalent(GlobalRef<'a>),
    NoCfi(GlobalRef<'a>),
    InlineAsm(InlineAsm<'a>),
    Expr(Box<ConstExpr<'a>>),
}

/// The elements of a [`Constant::IntArray`], as they are in memory: a table of a generated
/// parser has hundreds of thousands of them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntArray {
    /// Width of an element: 8, 16, 32 or 64.
    pub bits: u32,
    /// The elements, little-endian, `bits / 8` bytes each.
    pub bytes: Vec<u8>,
}

impl IntArray {
    pub fn len(&self) -> usize {
        self.bytes.len() / (self.bits / 8) as usize
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// The elements, zero-extended.
    pub fn values(&self) -> impl Iterator<Item = u64> + '_ {
        self.bytes.chunks_exact((self.bits / 8) as usize).map(|e| {
            let mut v = [0; 8];
            v[..e.len()].copy_from_slice(e);
            u64::from_le_bytes(v)
        })
    }
}

impl<'a> Constant<'a> {
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(s) => s.parse().ok(),
            Self::Bool(b) => Some(i64::from(*b)),
            _ => None,
        }
    }

    pub fn as_i128(&self) -> Option<i128> {
        match self {
            Self::Int(s) => s.parse().ok(),
            Self::Bool(b) => Some(i128::from(*b)),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConstExpr<'a> {
    Cast {
        op: CastOp,
        from_ty: Type<'a>,
        val: Constant<'a>,
        to_ty: Type<'a>,
    },
    GetElementPtr {
        inbounds: bool,
        base_ty: Type<'a>,
        ptr_ty: Type<'a>,
        ptr: Constant<'a>,
        indices: Vec<(Type<'a>, Constant<'a>)>,
    },
    Binary {
        op: BinaryOp,
        ty: Type<'a>,
        lhs: Constant<'a>,
        rhs: Constant<'a>,
    },
    ICmp {
        pred: ICmpPred,
        ty: Type<'a>,
        lhs: Constant<'a>,
        rhs: Constant<'a>,
    },
    FCmp {
        pred: FCmpPred,
        ty: Type<'a>,
        lhs: Constant<'a>,
        rhs: Constant<'a>,
    },
    Select {
        cond_ty: Type<'a>,
        cond: Constant<'a>,
        true_ty: Type<'a>,
        true_val: Constant<'a>,
        false_ty: Type<'a>,
        false_val: Constant<'a>,
    },
    ExtractElement {
        vec_ty: Type<'a>,
        vec: Constant<'a>,
        idx_ty: Type<'a>,
        idx: Constant<'a>,
    },
    InsertElement {
        vec_ty: Type<'a>,
        vec: Constant<'a>,
        elem_ty: Type<'a>,
        elem: Constant<'a>,
        idx_ty: Type<'a>,
        idx: Constant<'a>,
    },
    ShuffleVector {
        v1_ty: Type<'a>,
        v1: Constant<'a>,
        v2_ty: Type<'a>,
        v2: Constant<'a>,
        mask_ty: Type<'a>,
        mask: Constant<'a>,
    },
    ExtractValue {
        agg_ty: Type<'a>,
        agg: Constant<'a>,
        indices: Vec<u32>,
    },
    InsertValue {
        agg_ty: Type<'a>,
        agg: Constant<'a>,
        elem_ty: Type<'a>,
        elem: Constant<'a>,
        indices: Vec<u32>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Operand<'a> {
    Local(LocalRef<'a>),
    Const(Constant<'a>),
    Metadata,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FastMathFlags {
    pub fast: bool,
    pub nnan: bool,
    pub ninf: bool,
    pub nsz: bool,
    pub arcp: bool,
    pub contract: bool,
    pub afn: bool,
    pub reassoc: bool,
}

impl FastMathFlags {
    /// Set every flag that is set in `other`.
    pub fn merge(&mut self, other: Self) {
        self.fast |= other.fast;
        self.nnan |= other.nnan;
        self.ninf |= other.ninf;
        self.nsz |= other.nsz;
        self.arcp |= other.arcp;
        self.contract |= other.contract;
        self.afn |= other.afn;
        self.reassoc |= other.reassoc;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ArithFlags {
    pub nuw: bool,
    pub nsw: bool,
    pub exact: bool,
    pub disjoint: bool,
    pub fast_math: FastMathFlags,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    FAdd,
    Sub,
    FSub,
    Mul,
    FMul,
    UDiv,
    SDiv,
    FDiv,
    URem,
    SRem,
    FRem,
    Shl,
    LShr,
    AShr,
    And,
    Or,
    Xor,
}

impl BinaryOp {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::FAdd => "fadd",
            Self::Sub => "sub",
            Self::FSub => "fsub",
            Self::Mul => "mul",
            Self::FMul => "fmul",
            Self::UDiv => "udiv",
            Self::SDiv => "sdiv",
            Self::FDiv => "fdiv",
            Self::URem => "urem",
            Self::SRem => "srem",
            Self::FRem => "frem",
            Self::Shl => "shl",
            Self::LShr => "lshr",
            Self::AShr => "ashr",
            Self::And => "and",
            Self::Or => "or",
            Self::Xor => "xor",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CastOp {
    Trunc,
    ZExt,
    SExt,
    FPTrunc,
    FPExt,
    FPToUI,
    FPToSI,
    UIToFP,
    SIToFP,
    PtrToInt,
    IntToPtr,
    BitCast,
    AddrSpaceCast,
}

impl CastOp {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Trunc => "trunc",
            Self::ZExt => "zext",
            Self::SExt => "sext",
            Self::FPTrunc => "fptrunc",
            Self::FPExt => "fpext",
            Self::FPToUI => "fptoui",
            Self::FPToSI => "fptosi",
            Self::UIToFP => "uitofp",
            Self::SIToFP => "sitofp",
            Self::PtrToInt => "ptrtoint",
            Self::IntToPtr => "inttoptr",
            Self::BitCast => "bitcast",
            Self::AddrSpaceCast => "addrspacecast",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ICmpPred {
    Eq,
    Ne,
    Ugt,
    Uge,
    Ult,
    Ule,
    Sgt,
    Sge,
    Slt,
    Sle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FCmpPred {
    False,
    Oeq,
    Ogt,
    Oge,
    Olt,
    Ole,
    One,
    Ord,
    Ueq,
    Ugt,
    Uge,
    Ult,
    Ule,
    Une,
    Uno,
    True,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AtomicOrdering {
    Unordered,
    Monotonic,
    Acquire,
    Release,
    AcqRel,
    SeqCst,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AtomicInfo<'a> {
    pub syncscope: Option<&'a str>,
    pub ordering: AtomicOrdering,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AtomicRmwOp {
    Xchg,
    Add,
    Sub,
    And,
    Nand,
    Or,
    Xor,
    Max,
    Min,
    UMax,
    UMin,
    FAdd,
    FSub,
    FMax,
    FMin,
    FMaximum,
    FMinimum,
    FMaximumNum,
    FMinimumNum,
    UIncWrap,
    UDecWrap,
    USubCond,
    USubSat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TailCallKind {
    #[default]
    None,
    Tail,
    MustTail,
    NoTail,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Callee<'a> {
    Global(GlobalRef<'a>),
    Local(LocalRef<'a>),
    Const(Constant<'a>),
    InlineAsm(InlineAsm<'a>),
}

#[derive(Debug, Clone)]
pub struct CallArg<'a> {
    pub ty: Type<'a>,
    pub attrs: Vec<Attr<'a>>,
    pub val: Operand<'a>,
}

#[derive(Debug, Clone)]
pub enum LandingPadClause<'a> {
    Catch(Type<'a>, Constant<'a>),
    Filter(Type<'a>, Constant<'a>),
}

#[derive(Debug, Clone)]
pub struct Inst<'a> {
    pub dest: Option<LocalRef<'a>>,
    pub kind: InstKind<'a>,
    pub dbg: Option<u32>,
    pub offset: usize,
}

/// The operand bundle of a call whose result goes straight to a function of the
/// Objective-C runtime, the bundle's operand: the instruction's value is then
/// what that function returns.
pub const ATTACHED_CALL: &str = "clang.arc.attachedcall";

#[derive(Debug, Clone)]
pub enum InstKind<'a> {
    Alloca {
        ty: Type<'a>,
        num_elements: Option<(Type<'a>, Operand<'a>)>,
        align: Option<u64>,
        addrspace: Option<u32>,
        inalloca: bool,
        /// The variable is a Swift error register, not memory.
        swifterror: bool,
    },
    Load {
        ty: Type<'a>,
        ptr_ty: Type<'a>,
        ptr: Operand<'a>,
        align: Option<u64>,
        volatile: bool,
        atomic: Option<AtomicInfo<'a>>,
    },
    Store {
        val_ty: Type<'a>,
        val: Operand<'a>,
        ptr_ty: Type<'a>,
        ptr: Operand<'a>,
        align: Option<u64>,
        volatile: bool,
        atomic: Option<AtomicInfo<'a>>,
    },
    GetElementPtr {
        inbounds: bool,
        base_ty: Type<'a>,
        ptr_ty: Type<'a>,
        ptr: Operand<'a>,
        indices: Vec<(Type<'a>, Operand<'a>)>,
    },
    Fence {
        syncscope: Option<&'a str>,
        ordering: AtomicOrdering,
    },
    CmpXchg {
        weak: bool,
        volatile: bool,
        ptr_ty: Type<'a>,
        ptr: Operand<'a>,
        cmp_ty: Type<'a>,
        cmp: Operand<'a>,
        new_ty: Type<'a>,
        new: Operand<'a>,
        syncscope: Option<&'a str>,
        success_ordering: AtomicOrdering,
        failure_ordering: AtomicOrdering,
        align: Option<u64>,
    },
    AtomicRmw {
        volatile: bool,
        op: AtomicRmwOp,
        ptr_ty: Type<'a>,
        ptr: Operand<'a>,
        val_ty: Type<'a>,
        val: Operand<'a>,
        syncscope: Option<&'a str>,
        ordering: AtomicOrdering,
        align: Option<u64>,
    },
    Binary {
        op: BinaryOp,
        flags: ArithFlags,
        ty: Type<'a>,
        lhs: Operand<'a>,
        rhs: Operand<'a>,
    },
    FNeg {
        flags: FastMathFlags,
        ty: Type<'a>,
        val: Operand<'a>,
    },
    Cast {
        op: CastOp,
        /// Fast-math flags (only `fptrunc`, `fpext`, `sitofp`, and `uitofp` carry them).
        fast_math: FastMathFlags,
        from_ty: Type<'a>,
        val: Operand<'a>,
        to_ty: Type<'a>,
    },
    ICmp {
        pred: ICmpPred,
        samesign: bool,
        ty: Type<'a>,
        lhs: Operand<'a>,
        rhs: Operand<'a>,
    },
    FCmp {
        pred: FCmpPred,
        flags: FastMathFlags,
        ty: Type<'a>,
        lhs: Operand<'a>,
        rhs: Operand<'a>,
    },
    Select {
        flags: FastMathFlags,
        cond_ty: Type<'a>,
        cond: Operand<'a>,
        true_ty: Type<'a>,
        true_val: Operand<'a>,
        false_ty: Type<'a>,
        false_val: Operand<'a>,
    },
    Phi {
        ty: Type<'a>,
        incoming: Vec<(Operand<'a>, LocalRef<'a>)>,
    },
    Br {
        target: LocalRef<'a>,
    },
    CondBr {
        cond_ty: Type<'a>,
        cond: Operand<'a>,
        true_target: LocalRef<'a>,
        false_target: LocalRef<'a>,
    },
    Switch {
        ty: Type<'a>,
        val: Operand<'a>,
        default_target: LocalRef<'a>,
        cases: Vec<(Constant<'a>, LocalRef<'a>)>,
    },
    Ret {
        value: Option<(Type<'a>, Operand<'a>)>,
    },
    Unreachable,
    IndirectBr {
        addr_ty: Type<'a>,
        addr: Operand<'a>,
        targets: Vec<LocalRef<'a>>,
    },
    Call {
        tail: TailCallKind,
        /// Call-site facts. Neither an unmarked release nor an invoke has
        /// the lifetime guarantees of a normal imprecise cleanup.
        imprecise_release: bool,
        no_arc_exceptions: bool,
        fast_math: FastMathFlags,
        cconv: CallConv,
        ret_attrs: Vec<Attr<'a>>,
        ret_ty: Type<'a>,
        fn_ty: Option<Type<'a>>,
        callee: Callee<'a>,
        args: Vec<CallArg<'a>>,
        /// The arguments of a `musttail` call end with `...`: it passes the
        /// caller's variadic arguments on (a C++ thunk of a variadic method).
        forwards_varargs: bool,
        fn_attrs: Vec<Attr<'a>>,
        attr_groups: Vec<u32>,
        /// Operand bundle tags (`"deopt"`, `"kcfi"`, `"align"`, ...), in source order.
        operand_bundles: Vec<&'a str>,
        /// The function that a [`ATTACHED_CALL`] bundle names.
        attached_call: Option<GlobalRef<'a>>,
    },
    Invoke {
        cconv: CallConv,
        ret_attrs: Vec<Attr<'a>>,
        ret_ty: Type<'a>,
        fn_ty: Option<Type<'a>>,
        callee: Callee<'a>,
        args: Vec<CallArg<'a>>,
        fn_attrs: Vec<Attr<'a>>,
        attr_groups: Vec<u32>,
        normal_dest: LocalRef<'a>,
        unwind_dest: LocalRef<'a>,
        /// Operand bundle tags, in source order.
        operand_bundles: Vec<&'a str>,
        /// The function that a [`ATTACHED_CALL`] bundle names.
        attached_call: Option<GlobalRef<'a>>,
    },
    CallBr {
        ret_ty: Type<'a>,
        callee: Callee<'a>,
        default_dest: LocalRef<'a>,
        indirect_dests: Vec<LocalRef<'a>>,
    },
    Resume {
        ty: Type<'a>,
        val: Operand<'a>,
    },
    LandingPad {
        ty: Type<'a>,
        cleanup: bool,
        clauses: Vec<LandingPadClause<'a>>,
    },
    ExtractValue {
        agg_ty: Type<'a>,
        agg: Operand<'a>,
        indices: Vec<u32>,
    },
    InsertValue {
        agg_ty: Type<'a>,
        agg: Operand<'a>,
        elem_ty: Type<'a>,
        elem: Operand<'a>,
        indices: Vec<u32>,
    },
    ExtractElement {
        vec_ty: Type<'a>,
        vec: Operand<'a>,
        idx_ty: Type<'a>,
        idx: Operand<'a>,
    },
    InsertElement {
        vec_ty: Type<'a>,
        vec: Operand<'a>,
        elem_ty: Type<'a>,
        elem: Operand<'a>,
        idx_ty: Type<'a>,
        idx: Operand<'a>,
    },
    ShuffleVector {
        v1_ty: Type<'a>,
        v1: Operand<'a>,
        v2_ty: Type<'a>,
        v2: Operand<'a>,
        mask_ty: Type<'a>,
        mask: Operand<'a>,
    },
    VaArg {
        list_ty: Type<'a>,
        list: Operand<'a>,
        result_ty: Type<'a>,
    },
    Freeze {
        ty: Type<'a>,
        val: Operand<'a>,
    },
}

impl InstKind<'_> {
    /// True for the instructions that end a block.
    pub fn is_terminator(&self) -> bool {
        matches!(
            self,
            Self::Br { .. }
                | Self::CondBr { .. }
                | Self::Switch { .. }
                | Self::Ret { .. }
                | Self::Unreachable
                | Self::IndirectBr { .. }
                | Self::Invoke { .. }
                | Self::CallBr { .. }
                | Self::Resume { .. }
        )
    }

    pub fn opcode_name(&self) -> &'static str {
        match self {
            Self::Alloca { .. } => "alloca",
            Self::Load { .. } => "load",
            Self::Store { .. } => "store",
            Self::GetElementPtr { .. } => "getelementptr",
            Self::Fence { .. } => "fence",
            Self::CmpXchg { .. } => "cmpxchg",
            Self::AtomicRmw { .. } => "atomicrmw",
            Self::Binary { op, .. } => op.as_str(),
            Self::FNeg { .. } => "fneg",
            Self::Cast { op, .. } => op.as_str(),
            Self::ICmp { .. } => "icmp",
            Self::FCmp { .. } => "fcmp",
            Self::Select { .. } => "select",
            Self::Phi { .. } => "phi",
            Self::Br { .. } | Self::CondBr { .. } => "br",
            Self::Switch { .. } => "switch",
            Self::Ret { .. } => "ret",
            Self::Unreachable => "unreachable",
            Self::IndirectBr { .. } => "indirectbr",
            Self::Call { .. } => "call",
            Self::Invoke { .. } => "invoke",
            Self::CallBr { .. } => "callbr",
            Self::Resume { .. } => "resume",
            Self::LandingPad { .. } => "landingpad",
            Self::ExtractValue { .. } => "extractvalue",
            Self::InsertValue { .. } => "insertvalue",
            Self::ExtractElement { .. } => "extractelement",
            Self::InsertElement { .. } => "insertelement",
            Self::ShuffleVector { .. } => "shufflevector",
            Self::VaArg { .. } => "va_arg",
            Self::Freeze { .. } => "freeze",
        }
    }
}

/// Extracted debug metadata used for line tables.
#[derive(Debug, Clone, Default)]
pub struct DebugMetadata<'a> {
    pub locations: FxHashMap<u32, DILocation>,
    pub subprograms: FxHashMap<u32, DISubprogram<'a>>,
    pub files: FxHashMap<u32, DIFile<'a>>,
    pub compile_units: FxHashMap<u32, DICompileUnit>,
    pub lexical_blocks: FxHashMap<u32, DILexicalBlock>,
    pub lexical_block_files: FxHashMap<u32, DILexicalBlockFile>,
}

/// Upper bound on scope-chain walks, so a malformed cyclic chain cannot loop forever.
const MAX_SCOPE_CHAIN: usize = 4096;

impl DebugMetadata<'_> {
    /// `(file, parent scope)` of a lexical block or lexical block file.
    fn lexical_scope(&self, id: u32) -> Option<(Option<u32>, Option<u32>)> {
        if let Some(lb) = self.lexical_blocks.get(&id) {
            return Some((lb.file, lb.scope));
        }
        let lbf = self.lexical_block_files.get(&id)?;
        Some((lbf.file, lbf.scope))
    }

    /// `DIFile` id of a `DILocation` scope (subprogram, lexical block, or lexical block file):
    /// the nearest `file:` field walking up the scope chain.
    pub fn scope_file(&self, scope: u32) -> Option<u32> {
        let mut cur = scope;
        for _ in 0..MAX_SCOPE_CHAIN {
            if let Some(sp) = self.subprograms.get(&cur) {
                return sp.file;
            }
            let (file, parent) = self.lexical_scope(cur)?;
            if file.is_some() {
                return file;
            }
            cur = parent?;
        }
        None
    }

    /// `DISubprogram` id enclosing a `DILocation` scope, walking up through lexical blocks.
    pub fn scope_subprogram(&self, scope: u32) -> Option<u32> {
        let mut cur = scope;
        for _ in 0..MAX_SCOPE_CHAIN {
            if self.subprograms.contains_key(&cur) {
                return Some(cur);
            }
            cur = self.lexical_scope(cur)?.1?;
        }
        None
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DILocation {
    pub line: u32,
    pub column: u32,
    pub scope: Option<u32>,
    pub inlined_at: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DISubprogram<'a> {
    pub name: Option<&'a str>,
    pub linkage_name: Option<&'a str>,
    pub file: Option<u32>,
    pub line: u32,
    pub scope_line: u32,
    pub unit: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DIFile<'a> {
    pub filename: Option<&'a str>,
    pub directory: Option<&'a str>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DICompileUnit {
    pub file: Option<u32>,
    pub is_optimized: bool,
}

/// `!DILexicalBlock(scope: !N, file: !M, line: L, column: C)`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DILexicalBlock {
    pub scope: Option<u32>,
    pub file: Option<u32>,
    pub line: u32,
    pub column: u32,
}

/// `!DILexicalBlockFile(scope: !N, file: !M, discriminator: D)`: switches the source file inside
/// a scope, as for code inlined from a header.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DILexicalBlockFile {
    pub scope: Option<u32>,
    pub file: Option<u32>,
    pub discriminator: u32,
}
