//! Soundness analysis for sibling tail calls in functions with stack slots.

use forge_ir::{ArgPurpose, Block, BlockCall, Function, Inst, InstData, MemOpKind, ModuleDecls, NOCAPTURE_MAX_ARGS, Signature, Type, UnaryOp, Value, ValueDef, ValueList};
use smallvec::SmallVec;

use crate::isa::LibCall;
use crate::legalize::{func_id_libcall, libcall_signature};

/// Pure IR candidate check for sibling tail calls, shared by backends.
#[allow(clippy::too_many_arguments)]
pub fn find_tail_call_candidate(
    f: &Function,
    decls: &ModuleDecls,
    block: Block,
    ret: Inst,
    ret_args: ValueList,
    hoisted_empty: bool,
    has_stack_addr: bool,
    allow_callee: impl Fn(forge_ir::FuncId, Option<LibCall>, &Signature) -> bool,
    allow_discarded_ret: impl Fn(&Signature) -> bool,
    abi_ok: impl Fn(&Signature, ValueList) -> bool,
) -> Option<Inst> {
    if !hoisted_empty {
        return None;
    }
    let insts = f.block_insts(block);
    let k = insts.iter().position(|&i| i == ret)?;
    let mut call_pos = k.checked_sub(1)?;
    while matches!(*f.inst(insts[call_pos]), InstData::Unary { op: UnaryOp::NonNull, .. }) {
        call_pos = call_pos.checked_sub(1)?;
    }
    let call = insts[call_pos];
    let lib_sig;
    let (sig, args) = match *f.inst(call) {
        InstData::Call { callee, args } => {
            let lc = func_id_libcall(callee);
            let sig = match lc {
                Some(lc) => {
                    lib_sig = libcall_signature(lc);
                    &lib_sig
                }
                None => &decls.func(callee).sig,
            };
            if !allow_callee(callee, lc, sig) {
                return None;
            }
            (sig, args)
        }
        InstData::CallIndirect { sig, args, .. } => (&f.sigs[sig.index()], args),
        _ => return None,
    };
    let discarded = allow_discarded_ret(sig);
    if sig.variadic_from.is_some() || (!discarded && sig.returns != f.sig.returns) {
        return None;
    }
    let strip_nonnull = |mut v: Value| {
        loop {
            v = f.resolve(v);
            if let ValueDef::Result(d, 0) = f.value_def(v)
                && let InstData::Unary { op: UnaryOp::NonNull, arg, .. } = *f.inst(d)
            {
                v = arg;
                continue;
            }
            return v;
        }
    };
    let results: SmallVec<[Value; 2]> = f.inst_results(call).collect();
    let ret_vals = f.list(ret_args);
    if !discarded && (ret_vals.len() != results.len() || !ret_vals.iter().zip(&results).all(|(&a, &r)| strip_nonnull(a) == r)) {
        return None;
    }
    let nflat: usize = sig.params.iter().map(|p| if p.ty == Type::I128 { 2 } else { 1 }).sum();
    if nflat != f.list(args).len() {
        return None;
    }
    if !abi_ok(sig, args) {
        return None;
    }
    if has_stack_addr && stack_addr_escapes_to_tail_call(f, decls, block, call) {
        return None;
    }
    Some(call)
}

/// Returns `true` if any stack-frame address (`StackAddr`, `VariadicStart`, or
/// a `ByVal` incoming slot) might escape to or outlive `tail_call` in
/// `tail_block`.
pub fn stack_addr_escapes_to_tail_call(
    f: &Function,
    decls: &ModuleDecls,
    tail_block: Block,
    tail_call: Inst,
) -> bool {
    if f.sig.params.iter().any(|p| matches!(p.purpose, ArgPurpose::ByVal { .. })) {
        return true;
    }

    let nb = f.blocks.len();
    let mut preds: Vec<Vec<u32>> = vec![Vec::new(); nb];
    for &b in &f.layout {
        let Some(t) = f.terminator(b) else { continue };
        f.for_each_dest(t, |bc| {
            preds[bc.block.index()].push(b.0);
        });
    }

    // Reverse BFS from `tail_block`: blocks that cannot reach `tail_block`
    // (such as cold error-return or panic paths) never execute before it.
    let mut can_reach = vec![false; nb];
    let mut work = Vec::with_capacity(nb);
    can_reach[tail_block.index()] = true;
    work.push(tail_block.0);
    while let Some(b) = work.pop() {
        for &p in &preds[b as usize] {
            if !can_reach[p as usize] {
                can_reach[p as usize] = true;
                work.push(p);
            }
        }
    }

    // Seed stack-derived taint from `StackAddr` instructions in reaching blocks.
    let mut tainted = vec![false; f.values.len()];
    let mut any_stack_addr = false;
    for &b in &f.layout {
        if !can_reach[b.index()] {
            continue;
        }
        for &inst in f.block_insts(b) {
            match *f.inst(inst) {
                InstData::VariadicStart => return true,
                InstData::StackAddr { .. } => {
                    tainted[f.first_result(inst).index()] = true;
                    any_stack_addr = true;
                }
                _ => {}
            }
        }
    }
    if !any_stack_addr {
        return false;
    }

    let is_tainted = |tainted: &[bool], v: Value| tainted[f.resolve(v).index()];
    let propagate_block_call = |tainted: &mut [bool], bc: BlockCall| -> bool {
        if !can_reach[bc.block.index()] {
            return false;
        }
        let mut changed = false;
        let params = f.block_params(bc.block);
        for (&arg, &param) in f.list(bc.args).iter().zip(params.iter()) {
            if is_tainted(tainted, arg) && !tainted[param.index()] {
                tainted[param.index()] = true;
                changed = true;
            }
        }
        changed
    };

    // Propagate stack-address derivation to a fixpoint and check every use.
    loop {
        let mut changed = false;
        for &b in &f.layout {
            if !can_reach[b.index()] {
                continue;
            }
            for &inst in f.block_insts(b) {
                if inst == tail_call {
                    match *f.inst(inst) {
                        InstData::Call { args, .. } => {
                            if f.list(args).iter().any(|&a| is_tainted(&tainted, a)) {
                                return true;
                            }
                        }
                        InstData::CallIndirect { callee, args, .. } => {
                            if is_tainted(&tainted, callee)
                                || f.list(args).iter().any(|&a| is_tainted(&tainted, a))
                            {
                                return true;
                            }
                        }
                        _ => return true,
                    }
                    continue;
                }

                match *f.inst(inst) {
                    InstData::StackAddr { .. }
                    | InstData::Lifetime { .. }
                    | InstData::Iconst { .. }
                    | InstData::Fconst { .. }
                    | InstData::Vconst { .. }
                    | InstData::SymbolAddr { .. }
                    | InstData::TlsAddr { .. }
                    | InstData::Fence { .. }
                    | InstData::LandingPad
                    | InstData::Trap { .. }
                    | InstData::Load { .. }
                    | InstData::AtomicLoad { .. }
                    | InstData::Icmp { .. }
                    | InstData::Fcmp { .. } => {}

                    InstData::VariadicStart => return true,

                    // Never allow storing a stack-derived pointer into memory
                    // (even into another stack slot, which could later be read
                    // or memcpy'd out).
                    InstData::Store { value, .. }
                    | InstData::AtomicStore { value, .. }
                    | InstData::AtomicRmw { value, .. } => {
                        if is_tainted(&tainted, value) {
                            return true;
                        }
                    }
                    InstData::AtomicCas { expected, replacement, .. } => {
                        if is_tainted(&tainted, expected) || is_tainted(&tainted, replacement) {
                            return true;
                        }
                    }
                    InstData::MemOp { kind, args: [_dst, src_or_byte, len] } => {
                        if (kind == MemOpKind::Set && is_tainted(&tainted, src_or_byte))
                            || is_tainted(&tainted, len)
                        {
                            return true;
                        }
                    }

                    InstData::Jump { dest } => {
                        changed |= propagate_block_call(&mut tainted, dest);
                    }
                    InstData::Brif { then_dest, else_dest, .. } => {
                        changed |= propagate_block_call(&mut tainted, then_dest);
                        changed |= propagate_block_call(&mut tainted, else_dest);
                    }
                    InstData::Switch { arg, table } => {
                        if is_tainted(&tainted, arg) {
                            return true;
                        }
                        let sw = &f.switches[table.index()];
                        changed |= propagate_block_call(&mut tainted, sw.default);
                        for &(_, dest) in &sw.cases {
                            changed |= propagate_block_call(&mut tainted, dest);
                        }
                    }
                    InstData::Invoke { normal, unwind, .. } => {
                        changed |= propagate_block_call(&mut tainted, normal);
                        changed |= propagate_block_call(&mut tainted, unwind);
                    }
                    InstData::Return { args } => {
                        if b != tail_block && f.list(args).iter().any(|&a| is_tainted(&tainted, a)) {
                            return true;
                        }
                    }

                    InstData::Call { callee, args } => {
                        let arg_list = f.list(args);
                        if arg_list.iter().any(|&a| is_tainted(&tainted, a)) {
                            let mut result_tainted = false;
                            if let Some(lc) = func_id_libcall(callee) {
                                let ok = matches!(
                                    lc,
                                    LibCall::Memcpy | LibCall::Memmove | LibCall::Memset
                                );
                                if !ok {
                                    return true;
                                }
                                // They return the destination they were given.
                                result_tainted = arg_list.first().is_some_and(|&a| is_tainted(&tainted, a));
                            } else {
                                let d = decls.func(callee);
                                if d.name.starts_with("__forge_") && !d.name.starts_with("__forge_cold_") {
                                    return true;
                                }
                                let mut ai = 0usize;
                                for (k, p) in d.sig.params.iter().enumerate() {
                                    let slots = if p.ty == Type::I128 { 2 } else { 1 };
                                    let param_tainted = (ai..ai + slots)
                                        .any(|j| arg_list.get(j).is_some_and(|&a| is_tainted(&tainted, a)));
                                    if param_tainted {
                                        let nc = matches!(p.purpose, ArgPurpose::StructReturn | ArgPurpose::ByRef)
                                            || (k < NOCAPTURE_MAX_ARGS && (d.nocapture >> k) & 1 != 0);
                                        if !nc {
                                            return true;
                                        }
                                        // The call keeps no usable pointer, but the value it
                                        // returns can name the storage again.
                                        result_tainted |= matches!(p.purpose, ArgPurpose::StructReturn | ArgPurpose::ByRef);
                                    }
                                    ai += slots;
                                }
                                if arg_list[ai.min(arg_list.len())..].iter().any(|&a| is_tainted(&tainted, a)) {
                                    return true;
                                }
                            }
                            if result_tainted {
                                for r in f.inst_results(inst) {
                                    if !tainted[r.index()] {
                                        tainted[r.index()] = true;
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    InstData::CallIndirect { sig, callee, args } => {
                        if is_tainted(&tainted, callee) {
                            return true;
                        }
                        let arg_list = f.list(args);
                        if arg_list.iter().any(|&a| is_tainted(&tainted, a)) {
                            let sig = &f.sigs[sig.index()];
                            let mut result_tainted = false;
                            let mut ai = 0usize;
                            for p in &sig.params {
                                let slots = if p.ty == Type::I128 { 2 } else { 1 };
                                let param_tainted = (ai..ai + slots)
                                    .any(|j| arg_list.get(j).is_some_and(|&a| is_tainted(&tainted, a)));
                                if param_tainted {
                                    if !matches!(p.purpose, ArgPurpose::StructReturn | ArgPurpose::ByRef) {
                                        return true;
                                    }
                                    result_tainted = true;
                                }
                                ai += slots;
                            }
                            if arg_list[ai.min(arg_list.len())..].iter().any(|&a| is_tainted(&tainted, a)) {
                                return true;
                            }
                            if result_tainted {
                                for r in f.inst_results(inst) {
                                    if !tainted[r.index()] {
                                        tainted[r.index()] = true;
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }

                    InstData::Unary { arg, .. }
                    | InstData::Splat { arg, .. }
                    | InstData::ExtractLane { arg, .. }
                    | InstData::VUnary { arg, .. }
                    | InstData::VReduce { arg, .. }
                    | InstData::VBitmask { arg, .. }
                    | InstData::VHalf { arg, .. } => {
                        if is_tainted(&tainted, arg) {
                            for r in f.inst_results(inst) {
                                if !tainted[r.index()] {
                                    tainted[r.index()] = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                    InstData::Binary { args: [a, b], .. }
                    | InstData::Overflow { args: [a, b], .. }
                    | InstData::InsertLane { args: [a, b], .. }
                    | InstData::VBinary { args: [a, b], .. }
                    | InstData::VIcmp { args: [a, b], .. }
                    | InstData::VFcmp { args: [a, b], .. }
                    | InstData::Shuffle { args: [a, b], .. }
                    | InstData::VConcat { args: [a, b] } => {
                        if is_tainted(&tainted, a) || is_tainted(&tainted, b) {
                            for r in f.inst_results(inst) {
                                if !tainted[r.index()] {
                                    tainted[r.index()] = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                    InstData::Select { cond, args: [a, b] } => {
                        if is_tainted(&tainted, cond) || is_tainted(&tainted, a) || is_tainted(&tainted, b) {
                            for r in f.inst_results(inst) {
                                if !tainted[r.index()] {
                                    tainted[r.index()] = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                    InstData::VSelect { args: [m, a, b] } => {
                        if is_tainted(&tainted, m) || is_tainted(&tainted, a) || is_tainted(&tainted, b) {
                            for r in f.inst_results(inst) {
                                if !tainted[r.index()] {
                                    tainted[r.index()] = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        if !changed {
            return false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_ir::parse::parse_module;
    use forge_ir::{Linkage, Signature};

    fn check_escapes(ir: &str, set_nocapture: Option<(&str, u32)>) -> bool {
        let mut m = parse_module(&ir.replace(" | ", "\n").replace(';', "\n  ")).unwrap();
        if let Some((name, mask)) = set_nocapture {
            let id = m.decls.func_by_name(name).unwrap();
            m.decls.funcs[id.index()].nocapture = mask;
        }
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let (tail_block, tail_call) = f.layout.iter().find_map(|&b| {
            let ins = f.block_insts(b);
            let mut pos = ins.iter().position(|&i| matches!(f.inst(i), InstData::Return { .. }))?.checked_sub(1)?;
            while matches!(f.inst(ins[pos]), InstData::Unary { op: forge_ir::UnaryOp::NonNull, .. }) {
                pos = pos.checked_sub(1)?;
            }
            matches!(f.inst(ins[pos]), InstData::CallIndirect { .. }).then_some((b, ins[pos]))
        }).expect("expected a tail call before return");
        stack_addr_escapes_to_tail_call(f, &m.decls, tail_block, tail_call)
    }

    #[test]
    fn stack_addr_escape_cases() {
        let cases: &[(&str, &str, &str, &str, &str, Option<(&str, u32)>, bool)] = &[
            ("unreachable_error_block", "decl @err_out(i64, i64) import", "(i64, i64)", "ss0 = slot 16 align 8; sig0 = (i64, i64) -> i64",
             "block0(fp: i64, x: i64):; z = iconst.i64 0; c = icmp eq x, z; brif c, block1, block2 | block1:; p = stack_addr ss0; call @err_out(p, x); return z | block2:; r = call_indirect sig0, fp(fp, x); return r", None, false),
            ("sret_without_nocapture", "decl @make_val(i64 sret, i64) import | decl @inspect(i64) -> i64 import", "(i64, i64)", "ss0 = slot 16 align 8; sig0 = (i64, i64) -> i64",
             "block0(fp: i64, x: i64):; p = stack_addr ss0; call @make_val(p, x); y = call @inspect(p); r = call_indirect sig0, fp(fp, y); return r", None, true),
            ("sret_with_nocapture", "decl @make_val(i64 sret, i64) import | decl @inspect(i64) -> i64 import", "(i64, i64)", "ss0 = slot 16 align 8; sig0 = (i64, i64) -> i64",
             "block0(fp: i64, x: i64):; p = stack_addr ss0; call @make_val(p, x); y = call @inspect(p); r = call_indirect sig0, fp(fp, y); return r", Some(("inspect", 1)), false),
            ("byref_can_return_pointer", "decl @alias(i64 byref) -> i64 import", "(i64)", "ss0 = slot 8 align 8; sig0 = (i64) -> i64",
             "block0(fp: i64):; p = stack_addr ss0; q = call @alias(p); r = call_indirect sig0, fp(q); return r", None, true),
            ("passed_directly", "", "(i64)", "ss0 = slot 8 align 8; sig0 = (i64) -> i64",
             "block0(fp: i64):; p = stack_addr ss0; r = call_indirect sig0, fp(p); return r", None, true),
            ("stored_to_memory", "", "(i64, i64)", "ss0 = slot 8 align 8; ss1 = slot 8 align 8; sig0 = (i64, i64) -> i64",
             "block0(fp: i64, dst: i64):; p = stack_addr ss0; q = stack_addr ss1; store p, q; v = load.i64 q; r = call_indirect sig0, fp(v, dst); return r", None, true),
            ("arithmetic_and_phi", "", "(i64, i64)", "ss0 = slot 16 align 8; sig0 = (i64) -> i64",
             "block0(fp: i64, cond: i64):; p = stack_addr ss0; k = iconst.i64 8; p2 = iadd p, k; brif cond, block1(p2), block1(cond) | block1(arg: i64):; r = call_indirect sig0, fp(arg); return r", None, true),
        ];
        for &(name, decls, params, hdr, body, nocap, want) in cases {
            let ir = format!("{decls}\nfunc @f{params} -> i64 export {{\n  {hdr}\n{body}\n}}");
            assert_eq!(check_escapes(&ir, nocap), want, "{name}");
        }
    }

    #[test]
    fn a_memcpy_result_is_its_destination() {
        let mut decls = ModuleDecls::default();
        let sink = decls.declare_func("sink", Signature::new(&[Type::I64], &[Type::I64]), Linkage::Import);
        let mut f = Function::new("f", Signature::new(&[], &[Type::I64]));
        let (ss0, entry) = (f.create_stack_slot(8, 8), f.append_block());
        let emit = |f: &mut Function, d: InstData, tys: &[Type]| {
            let i = f.make_inst(d, tys);
            f.append_inst(entry, i);
            i
        };
        let p_i = emit(&mut f, InstData::StackAddr { slot: ss0, offset: 0 }, &[Type::I64]);
        let len_i = emit(&mut f, InstData::Iconst { ty: Type::I64, imm: 8 }, &[Type::I64]);
        let (p, len) = (f.first_result(p_i), f.first_result(len_i));
        let args = f.make_list(&[p, p, len]);
        let cp = emit(&mut f, InstData::Call { callee: crate::legalize::libcall_func_id(LibCall::Memcpy), args }, &[Type::I64]);
        let q = f.first_result(cp);
        let args = f.make_list(&[q]);
        let tail = emit(&mut f, InstData::Call { callee: sink, args }, &[Type::I64]);
        let r = f.first_result(tail);
        let args = f.make_list(&[r]);
        emit(&mut f, InstData::Return { args }, &[]);
        assert!(stack_addr_escapes_to_tail_call(&f, &decls, entry, tail));
    }
}

