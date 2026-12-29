//! What GNU C lets a program say about the x86-64 processor: the extensions
//! that a function may use.
mod table;

use crate::Res;
use forge_ir::{
    FuncId, Signature, TargetFeatures, Type, Value,
    builder::FunctionBuilder,
    llvm_intrinsic::{self, Lowering, OperandTy, Ops},
    x86_intrinsic::{X86_ASM_PREFIX, X86_INTRINSIC_PREFIX, lookup_x86_intrinsic},
};
use rustc_hash::FxHashMap as Map;
use std::sync::OnceLock;
use table::Code;
pub use table::{Pointer, from_lanes};

// Name for GCC, name for Forge, macro and what it brings along. SSE2 is in
// the base architecture. An extension is here only if the code generator
// has its instructions.
type Row = (&'static str, &'static str, &'static str, u32);
const TABLE: [Row; 16] = [
    ("sse3", "sse3", "__SSE3__", 0),
    ("ssse3", "ssse3", "__SSSE3__", 1),
    ("sse4.1", "sse4.1", "__SSE4_1__", 1 << 1),
    ("sse4.2", "sse4.2", "__SSE4_2__", 1 << 2 | 1 << 4),
    ("popcnt", "popcnt", "__POPCNT__", 0),
    ("avx", "avx", "__AVX__", 1 << 3),
    ("avx2", "avx2", "__AVX2__", 1 << 5),
    ("fma", "fma", "__FMA__", 1 << 5),
    ("f16c", "f16c", "__F16C__", 1 << 5),
    ("bmi", "bmi1", "__BMI__", 0),
    ("bmi2", "bmi2", "__BMI2__", 0),
    ("lzcnt", "lzcnt", "__LZCNT__", 0),
    ("aes", "aes", "__AES__", 0),
    ("pclmul", "pclmulqdq", "__PCLMUL__", 0),
    (
        "vpclmulqdq",
        "vpclmulqdq",
        "__VPCLMULQDQ__",
        1 << 5 | 1 << 13,
    ),
    ("sha", "sha", "__SHA__", 0),
];

/// A set of extensions, with everything that they bring along.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Features(u32);

impl Features {
    pub fn from_bits(bits: u32) -> Self {
        Self(bits)
    }
    pub fn bits(self) -> u32 {
        self.0
    }
    pub fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
    pub fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
    /// The extension that GCC calls `name`, for `-mname`.
    pub fn named(name: &str) -> Option<Self> {
        let i = match name {
            "sse" | "sse2" => return Some(Self(0)),
            "sse4" => 3,
            "abm" => return Some(Self(1 << 4 | 1 << 11)),
            _ => TABLE.iter().position(|row| row.0 == name)?,
        };
        let (mut set, mut before) = (1 << i, 0);
        while set != before {
            before = set;
            for (i, row) in TABLE.iter().enumerate() {
                set |= if set >> i & 1 != 0 { row.3 } else { 0 };
            }
        }
        Some(Self(set))
    }
    /// The options of `__attribute__((target("...")))`.
    pub fn parse(list: &str) -> Res<Self> {
        let mut set = Self::default();
        for name in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let more = match name {
                // Instructions that only a program can ask for, which it
                // does with an assembly statement.
                "adx" | "cx16" | "movbe" | "rdrnd" | "xsave" => Some(Self(0)),
                "arch=x86-64" => Some(Self(0)),
                "arch=x86-64-v2" => Self::named("sse4.2"),
                "arch=x86-64-v3" | "arch=haswell" => {
                    let all = ["avx2", "bmi", "bmi2", "f16c", "fma", "lzcnt"].map(Self::named);
                    all.into_iter().flatten().reduce(Self::with)
                }
                _ if name.starts_with("tune=") => Some(Self(0)),
                _ => Self::named(name),
            };
            let Some(more) = more else {
                fail!("unsupported target option '{name}'");
            };
            set = set.with(more);
        }
        Ok(set)
    }
    /// The macros that announce the extensions.
    pub fn macros(self) -> impl Iterator<Item = &'static str> {
        let rows = TABLE.iter().enumerate();
        rows.filter(move |&(i, _)| self.0 >> i & 1 != 0)
            .map(|(_, row)| row.2)
    }
    /// The same set for the code generator.
    pub fn target(self) -> Option<Box<TargetFeatures>> {
        let rows = TABLE.iter().enumerate();
        let on = rows.filter(|&(i, _)| self.0 >> i & 1 != 0);
        TargetFeatures::new(on.map(|(_, row)| row.1.to_owned()).collect())
    }
}

/// An intrinsic of <immintrin.h>.
#[derive(Clone, Copy)]
pub struct Intrinsic {
    row: &'static table::Row,
    wide: bool,
}
/// The IR of a call to an intrinsic.
pub struct Action {
    code: Plan,
    wide: bool,
    imm: Vec<i64>,
}
enum Plan {
    Code(&'static Code),
    Ops(Ops),
    /// The function of the backend: the operands that it takes and what it
    /// returns.
    Call(Vec<usize>, Vec<Type>),
    Nothing,
}
/// A function that the backend knows.
pub struct Import {
    pub symbol: String,
    pub signature: Signature,
}

/// The IR type of a letter of the table.
fn register(c: char) -> Type {
    match c {
        'x'..='z' => Type::V128,
        'X'..='Z' => Type::V256,
        'b' | 'B' => Type::I8,
        'h' | 'H' => Type::I16,
        'i' | 'u' | '#' => Type::I32,
        'f' => Type::F32,
        'g' => Type::F64,
        _ => Type::I64,
    }
}
fn signature(types: &[(char, Pointer)]) -> Signature {
    let ty = |&(c, pointer): &(char, Pointer)| match pointer {
        Pointer::No => register(c),
        _ => Type::PTR,
    };
    let params = types[1..].iter().filter(|t| t.0 != '#').map(ty);
    let returns = types[..1].iter().filter(|t| t.0 != '0').map(ty);
    Signature::new(&params.collect::<Vec<_>>(), &returns.collect::<Vec<_>>())
}

impl Intrinsic {
    pub fn named(name: &str) -> Option<Self> {
        static NAMES: OnceLock<Map<String, Intrinsic>> = OnceLock::new();
        let names = NAMES.get_or_init(|| {
            let rows = table::TABLES.iter().flat_map(|rows| rows.iter());
            rows.flat_map(|row| {
                let names = table::names(row).into_iter();
                names.map(move |(name, wide)| (name, Self { row, wide }))
            })
            .collect()
        });
        names.get(name).copied()
    }
    /// The extension that its function has to have.
    pub fn needs(self) -> &'static str {
        table::needs(self.row, self.wide)
    }
    /// The types of the result and of the parameters.
    pub fn types(self) -> Vec<(char, Pointer)> {
        table::types(self.row, self.wide)
    }
    /// How to compute it with these constant operands. None if one of them is
    /// out of range.
    pub fn plan(self, imm: Vec<i64>) -> Option<(Action, Option<Import>)> {
        let wide = self.wide;
        let mut code = &self.row.3;
        if let Code::Two(narrow, all) = code {
            code = if wide { all } else { narrow };
        }
        let import = |name: &str, signature| {
            let mut symbol = format!("{X86_INTRINSIC_PREFIX}{name}");
            if let [imm] = imm[..] {
                symbol += &format!("_{}", imm & 0xff);
            }
            lookup_x86_intrinsic(&symbol).map(|_| Import { symbol, signature })
        };
        let types = self.types();
        let (code, import) = match *code {
            Code::Raw(name) => {
                let import = import(name, signature(&types))?;
                let n = import.signature.params.len();
                let returns = import.signature.returns.iter().map(|r| r.ty).collect();
                (Plan::Call((0..n).collect(), returns), Some(import))
            }
            Code::Asm(code) => {
                let symbol = format!("{X86_ASM_PREFIX}{code}");
                let signature = Signature::default();
                (
                    Plan::Call(vec![], vec![]),
                    Some(Import { symbol, signature }),
                )
            }
            Code::With(name, types, _) => {
                let types: Vec<_> = types.chars().map(|c| (c, Pointer::No)).collect();
                (Plan::Code(code), Some(import(name, signature(&types))?))
            }
            Code::Llvm(names, lanes) => {
                let name = match names.split_once('/') {
                    Some((narrow, all)) => {
                        if wide {
                            all
                        } else {
                            narrow
                        }
                    }
                    None => names,
                };
                let operand = |(&(c, pointer), lane): (&(char, Pointer), char)| {
                    let ty = if pointer == Pointer::No {
                        register(c)
                    } else {
                        Type::PTR
                    };
                    match lane {
                        '-' => OperandTy::Scalar(ty),
                        _ => {
                            let lane = table::lane_type(lane);
                            OperandTy::Vector {
                                lane,
                                lanes: ty.bits() / lane.bits(),
                            }
                        }
                    }
                };
                let all: Vec<_> = types.iter().zip(lanes.chars()).map(operand).collect();
                let (ret, args) = all.split_at(all.len().min(1));
                let ret = if types[0].0 == '0' { &[] } else { ret };
                match llvm_intrinsic::x86::lookup(name, args, ret, &mut |_| imm.first().copied())? {
                    Lowering::Nothing => (Plan::Nothing, None),
                    Lowering::Ops(ops) => (Plan::Ops(ops), None),
                    Lowering::Call(call) => {
                        let signature = Signature::new(&call.params, &call.returns);
                        let operands = call.operands.iter().map(|&i| i.into()).collect();
                        let symbol = call.symbol;
                        let plan = Plan::Call(operands, call.returns.to_vec());
                        (plan, Some(Import { symbol, signature }))
                    }
                }
            }
            _ => (Plan::Code(code), None),
        };
        Some((Action { code, wide, imm }, import))
    }
}

impl Action {
    pub fn emit(
        &self,
        b: &mut FunctionBuilder<'_>,
        args: &[Value],
        callee: Option<FuncId>,
    ) -> Value {
        match &self.code {
            Plan::Nothing => Value::INVALID,
            Plan::Ops(ops) => ops.emit(b, args, false),
            Plan::Call(operands, returns) => {
                let args: Vec<_> = operands.iter().map(|&i| args[i]).collect();
                let call = b.call(callee.unwrap(), &args, returns);
                match returns.is_empty() {
                    true => Value::INVALID,
                    false => b.func.first_result(call),
                }
            }
            Plan::Code(code) => {
                let mut emit = table::Emit {
                    b,
                    wide: self.wide,
                    imm: &self.imm,
                    callee,
                };
                emit.code(code, args)
            }
        }
    }
}
