//! Direct calls between modules that describe one function in two ways.
//!
//! Rust and Clang describe the same C function differently. Clang passes a
//! structure in the registers of its class and no longer says it was one, and
//! extends a narrow result in the callee; rustc gives each piece its own size.
//! Two C files can disagree too: one without a prototype, or that ignores the
//! result. The machine code agrees, but the merge only keeps a call direct when
//! the two signatures are equal, and the inliner only sees direct calls.

use forge_ir as ir;
use ir::{AbiParam, ArgExt, ArgPurpose, FuncId, Function, InstData, Signature, Symbol, Type, UnaryOp, Value, VecShape};
use rustc_hash::FxHashSet;

/// The function whose address `callee` is.
pub fn known_callee(body: &Function, callee: Value) -> Option<FuncId> {
    match *body.value_inst_data(callee)? {
        InstData::SymbolAddr { sym: Symbol::Func(f), offset: 0 } => Some(f),
        _ => None,
    }
}

/// Makes direct the indirect calls of known functions for which `wanted` holds
/// and whose arguments and results convert to the function's own signature.
/// Returns the functions of the calls that stay.
pub fn direct_calls(body: &mut Function, decls: &ir::ModuleDecls, wanted: impl Fn(FuncId) -> bool) -> Vec<FuncId> {
    let mut kept = Vec::new();
    let mut addresses: FxHashSet<Value> = FxHashSet::default();
    for bi in 0..body.layout.len() {
        let block = body.layout[bi].index();
        let mut k = 0;
        while k < body.blocks[block].insts.len() {
            let inst = body.blocks[block].insts[k];
            k += 1;
            let InstData::CallIndirect { sig, callee, args } = *body.inst(inst) else { continue };
            let Some(f) = known_callee(body, callee).filter(|&f| wanted(f)) else { continue };
            let target = &decls.funcs[f.index()];
            let next = body.blocks[block].insts.get(k).map(|&i| body.inst(i));
            let invoked = matches!(next, Some(InstData::Invoke { .. }));
            let Some(Plan { params, returns }) = plan(&body.sigs[sig.index()], &target.sig, target.linkage.is_definition(), invoked) else {
                kept.push(f);
                continue;
            };
            addresses.insert(body.resolve(callee));
            let mut around = Around { body, near: inst, insts: Vec::new() };
            let values = around.body.list(args).to_vec();
            let values = around.convert(&params, &values);
            let (body, before) = (around.body, around.insts);
            let args = body.make_list(&values);
            let call = InstData::Call { callee: f, args };
            let mut placed = before;
            match returns {
                None => {
                    *body.inst_mut(inst) = call;
                    placed.push(inst);
                }
                Some(returns) => {
                    let types: Vec<Type> = target.sig.returns.iter().map(|r| r.ty).collect();
                    let new = body.make_inst(call, &types);
                    body.copy_loc(inst, new);
                    let results: Vec<Value> = body.inst_results(new).collect();
                    let mut around = Around { body, near: inst, insts: Vec::new() };
                    let results = around.convert(&returns, &results);
                    placed.push(new);
                    placed.append(&mut around.insts);
                    let old: Vec<Value> = body.inst_results(inst).collect();
                    for (old, new) in old.into_iter().zip(results) {
                        body.replace_uses(old, new);
                    }
                }
            }
            let added = placed.len();
            body.blocks[block].insts.splice(k - 1..k, placed);
            k += added - 1;
        }
    }
    drop_unused(body, addresses);
    kept
}

/// Removes the instructions that make `values` when nothing uses them: a
/// function whose address is taken is one the optimizer knows less about.
fn drop_unused(body: &mut Function, mut values: FxHashSet<Value>) {
    if values.is_empty() {
        return;
    }
    for (_, inst) in body.layout_insts() {
        body.for_each_arg(inst, |v| {
            values.remove(&body.resolve(v));
        });
    }
    let dead: FxHashSet<ir::Inst> = values.into_iter().filter_map(|v| body.value_inst(v)).collect();
    if !dead.is_empty() {
        for b in &mut body.blocks {
            b.insts.retain(|i| !dead.contains(i));
        }
    }
}

/// How to make one value of a signature from those of the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Same,
    /// An integer of another width. The flag: the value is signed.
    Int(Type, bool),
    /// A float of another type with the same low bits, or a vector with the
    /// float in its low lane.
    Float(Type, Type),
    /// An `i128` from its two halves, and the other way around.
    Join,
    Split,
}

/// What turns a call into one with the callee's signature.
#[derive(Debug, PartialEq, Eq)]
struct Plan {
    params: Vec<Step>,
    /// `None` when the results are the same values.
    returns: Option<Vec<Step>>,
}

/// How to call a function of signature `to` where the caller has `from`.
/// `None` if they differ by more than how they describe the same values.
/// `defined`: the program has the function's body, so that its code and the
/// call change together. The call is the one an `invoke` belongs to if
/// `invoked`: nothing can come between the two.
fn plan(from: &Signature, to: &Signature, defined: bool, invoked: bool) -> Option<Plan> {
    if from.call_conv != to.call_conv || from.variadic_from.is_some() || to.variadic_from.is_some() {
        return None;
    }
    // Swift's own registers: no other language has a way to say them.
    if from.uses_swift_regs() || to.uses_swift_regs() {
        return None;
    }
    let params = steps(&from.params, &to.params)?;
    if !defined {
        // Code this module does not have, such as the C library's: it gets
        // exactly what the call passed, and where the call passed it.
        let same = |(a, b): (&AbiParam, &AbiParam)| {
            a.ty == b.ty && a.ext == b.ext && shape(a.purpose) == shape(b.purpose) && start(a) == start(b)
        };
        if from.params.len() != to.params.len() || !from.params.iter().zip(&to.params).all(same) {
            return None;
        }
    }
    let same = |(a, b): (&AbiParam, &AbiParam)| a.ty == b.ty;
    let returns = if from.returns.len() == to.returns.len() && from.returns.iter().zip(&to.returns).all(same) {
        None
    } else if invoked || !defined {
        return None;
    } else if from.returns.is_empty() {
        // A caller that ignores the result.
        Some(Vec::new())
    } else {
        Some(steps(&to.returns, &from.returns)?)
    };
    Some(Plan { params, returns })
}

/// The part of a parameter's role both sides must agree on. That a structure
/// is in registers, or that a pointer is to the callee's own copy of one, only
/// Rust's side says.
fn shape(purpose: ArgPurpose) -> (u8, u32) {
    match purpose {
        ArgPurpose::Normal | ArgPurpose::Aggregate { .. } | ArgPurpose::ByRef => (0, 0),
        ArgPurpose::StructReturn => (1, 0),
        ArgPurpose::ByVal { size, .. } => (2, size),
        ArgPurpose::SwiftSelf => (3, 0),
        ArgPurpose::SwiftError => (4, 0),
        ArgPurpose::SwiftAsync => (5, 0),
    }
}

/// At which multiple a parameter starts on the stack. Two descriptions of one
/// structure can differ there: C compiled for macOS with `-mabi=aapcs` and any
/// other declaration, where a structure of one member is no aggregate at all.
fn start(p: &AbiParam) -> u32 {
    match p.purpose {
        ArgPurpose::Aggregate { align, .. } => u32::from(align),
        _ => p.ty.bytes(),
    }
}

fn steps(from: &[AbiParam], to: &[AbiParam]) -> Option<Vec<Step>> {
    let (mut i, mut j) = (0, 0);
    let mut steps = Vec::with_capacity(to.len());
    let halves = |p: &[AbiParam]| matches!(p, [a, b, ..] if a.ty == Type::I64 && b.ty == Type::I64);
    while i < from.len() && j < to.len() {
        let (a, b) = (from[i], to[j]);
        if a.ty == Type::I128 && b.ty == Type::I64 && halves(&to[j..]) {
            steps.push(Step::Split);
            (i, j) = (i + 1, j + 2);
            continue;
        }
        if b.ty == Type::I128 && a.ty == Type::I64 && halves(&from[i..]) {
            steps.push(Step::Join);
            (i, j) = (i + 2, j + 1);
            continue;
        }
        if shape(a.purpose) != shape(b.purpose) {
            return None;
        }
        let small = |t: Type| matches!(t, Type::I8 | Type::I16 | Type::I32 | Type::I64);
        steps.push(match (a.ty, b.ty) {
            (a, b) if a == b => Step::Same,
            (x, y) if small(x) && small(y) => Step::Int(y, a.ext == ArgExt::Sext),
            (x @ (Type::F32 | Type::F64), y @ (Type::F32 | Type::F64 | Type::V128)) => Step::Float(x, y),
            (Type::V128, y @ (Type::F32 | Type::F64)) => Step::Float(Type::V128, y),
            _ => return None,
        });
        (i, j) = (i + 1, j + 1);
    }
    (i == from.len() && j == to.len()).then_some(steps)
}

/// New instructions around a call.
struct Around<'a> {
    body: &'a mut Function,
    near: ir::Inst,
    insts: Vec<ir::Inst>,
}

impl Around<'_> {
    fn emit(&mut self, data: InstData, ty: Type) -> Value {
        let inst = self.body.make_inst(data, &[ty]);
        self.body.copy_loc(self.near, inst);
        self.insts.push(inst);
        self.body.first_result(inst)
    }

    fn unary(&mut self, op: UnaryOp, ty: Type, arg: Value) -> Value {
        self.emit(InstData::Unary { op, ty, arg }, ty)
    }

    fn binary(&mut self, op: ir::BinaryOp, a: Value, b: Value) -> Value {
        self.emit(InstData::Binary { op, args: [a, b] }, Type::I128)
    }

    fn convert(&mut self, steps: &[Step], values: &[Value]) -> Vec<Value> {
        let mut values = values.iter().copied();
        let mut out = Vec::with_capacity(steps.len());
        for &step in steps {
            let v = values.next().expect("a value for each step");
            match step {
                Step::Same => out.push(v),
                Step::Int(ty, signed) => {
                    let op = match ty.bytes() < self.body.value_type(v).bytes() {
                        true => UnaryOp::Trunc,
                        false if signed => UnaryOp::Sext,
                        false => UnaryOp::Uext,
                    };
                    out.push(self.unary(op, ty, v));
                }
                Step::Float(from, to) => out.push(self.float(from, to, v)),
                Step::Split => {
                    out.push(self.unary(UnaryOp::Trunc, Type::I64, v));
                    let by = self.emit(InstData::Iconst { ty: Type::I128, imm: 64 }, Type::I128);
                    let high = self.binary(ir::BinaryOp::Ushr, v, by);
                    out.push(self.unary(UnaryOp::Trunc, Type::I64, high));
                }
                Step::Join => {
                    let high = values.next().expect("both halves");
                    let low = self.unary(UnaryOp::Uext, Type::I128, v);
                    let high = self.unary(UnaryOp::Uext, Type::I128, high);
                    let by = self.emit(InstData::Iconst { ty: Type::I128, imm: 64 }, Type::I128);
                    let high = self.binary(ir::BinaryOp::Ishl, high, by);
                    out.push(self.binary(ir::BinaryOp::Bor, low, high));
                }
            }
        }
        out
    }

    fn float(&mut self, from: Type, to: Type, v: Value) -> Value {
        let lanes = |t: Type| if t == Type::F32 { VecShape::F32x4 } else { VecShape::F64x2 };
        match (from, to) {
            (Type::V128, _) => self.emit(InstData::ExtractLane { shape: lanes(to), lane: 0, arg: v }, to),
            (_, Type::V128) => {
                let zero = self.emit(InstData::Vconst { bits: [0; 2] }, Type::V128);
                self.emit(InstData::InsertLane { shape: lanes(from), lane: 0, args: [zero, v] }, Type::V128)
            }
            _ => {
                let bits = self.unary(UnaryOp::Bitcast, from.as_int(), v);
                let op = if to.bytes() < from.bytes() { UnaryOp::Trunc } else { UnaryOp::Uext };
                let bits = self.unary(op, to.as_int(), bits);
                self.unary(UnaryOp::Bitcast, to, bits)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signature(text: &str) -> Signature {
        let m = ir::parse::parse_module(&format!("decl @f{text} import\n")).unwrap();
        m.decls.funcs[0].sig.clone()
    }

    #[test]
    fn only_descriptions_of_the_same_values_convert() {
        let plan = |from: &str, to: &str, defined, invoked| plan(&signature(from), &signature(to), defined, invoked);
        let converts = |from: &str, to: &str| plan(from, to, true, false).is_some();
        for (from, to) in [
            ("(i8 aggregate 1 8)", "(i64)"),
            ("(i64 aggregate 2 8, i32)", "(i64 aggregate 2 8, i64)"),
            ("(i64 byref)", "(i64)"),
            ("(i128) -> i128", "(i64, i64) -> i64, i64"),
            ("(i32, i128, i8)", "(i32, i64, i64, i8)"),
            ("(i64, i64)", "(i128)"),
            ("(f64)", "(v128)"),
            ("(f64, f32)", "(v128, f32)"),
            ("() -> f64", "() -> f32"),
            ("()", "() -> i32"),
        ] {
            assert!(converts(from, to), "{from} {to}");
        }
        for (from, to) in [
            ("(i32)", "()"),
            ("()", "(i32)"),
            ("(i64)", "(f64)"),
            ("(i32)", "(f32)"),
            ("() -> i32", "()"),
            ("() -> i32", "() -> f32"),
            ("(i64 sret)", "(i64)"),
            ("(i128)", "(i64)"),
            ("(i128)", "(i64, i32)"),
        ] {
            assert!(!converts(from, to), "{from} {to}");
        }
        // Code the program does not have gets what the caller passed.
        assert!(plan("(i32) -> i8 zext", "(i32) -> i8", false, false).is_some());
        for (from, to) in [("(i32)", "(i64)"), ("(i8 zext)", "(i8)"), ("() -> i64", "() -> i32")] {
            assert!(plan(from, to, false, false).is_none(), "{from} {to}");
        }
        // A structure that starts elsewhere on the stack: both sides change
        // together, or none does.
        let (aapcs, own) = ("(f32 aggregate 2 4 align 8, f32)", "(f32 aggregate 2 4, f32)");
        for (from, to) in [(aapcs, own), (own, aapcs)] {
            assert!(plan(from, to, true, false).is_some());
            assert!(plan(from, to, false, false).is_none(), "{from} {to}");
        }
        assert!(plan(own, "(f32, f32)", false, false).is_some());
        // One of a single member, which other declarations call a plain number.
        for (aapcs, own) in [("(f32 aggregate 1 4 align 8)", "(f32)"), ("(v128 aggregate 1 16 align 8)", "(v128)"), (aapcs, "(f32, f32)")] {
            for (from, to) in [(aapcs, own), (own, aapcs)] {
                assert!(plan(from, to, true, false).is_some());
                assert!(plan(from, to, false, false).is_none(), "{from} {to}");
            }
        }
        // Nothing can come between a call and its `invoke`.
        assert!(plan("(i32) -> i64", "(i64) -> i64", true, true).is_some());
        assert!(plan("() -> i32", "() -> i64", true, true).is_none());
    }
}
