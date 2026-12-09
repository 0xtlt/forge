//! Soundness analysis for sibling tail calls in functions with stack slots.
//!
//! A function that takes the address of a stack slot (`InstData::StackAddr`)
//! can still lower a call right before `return` as a sibling tail call
//! provided no pointer derived from any stack slot can outlive the departing
//! frame when execution reaches `tail_call`.

use forge_ir::{ArgPurpose, Block, BlockCall, Function, Inst, InstData, MemOpKind, ModuleDecls, NOCAPTURE_MAX_ARGS, Type, Value};

use crate::isa::LibCall;
use crate::legalize::func_id_libcall;

/// Returns `true` if any stack-frame address (`StackAddr`, `VariadicStart`, or
/// a `ByVal` incoming slot) might escape to or outlive `tail_call` in
/// `tail_block`.
///
/// Only called by backends when the function actually has a `StackAddr` /
/// `VariadicStart` / `ByVal` and `tail_call` already passed all ABI checks.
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
                            if let Some(lc) = func_id_libcall(callee) {
                                let ok = matches!(
                                    lc,
                                    LibCall::Memcpy | LibCall::Memmove | LibCall::Memset
                                );
                                if !ok {
                                    return true;
                                }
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
                                    }
                                    ai += slots;
                                }
                                if arg_list[ai.min(arg_list.len())..].iter().any(|&a| is_tainted(&tainted, a)) {
                                    return true;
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
                            let mut ai = 0usize;
                            for p in &sig.params {
                                let slots = if p.ty == Type::I128 { 2 } else { 1 };
                                let param_tainted = (ai..ai + slots)
                                    .any(|j| arg_list.get(j).is_some_and(|&a| is_tainted(&tainted, a)));
                                if param_tainted
                                    && !matches!(p.purpose, ArgPurpose::StructReturn | ArgPurpose::ByRef)
                                {
                                    return true;
                                }
                                ai += slots;
                            }
                            if arg_list[ai.min(arg_list.len())..].iter().any(|&a| is_tainted(&tainted, a)) {
                                return true;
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

    fn check_escapes(ir: &str, func_name: &str, set_nocapture: Option<(&str, u32)>) -> bool {
        let mut m = parse_module(ir).unwrap();
        if let Some((name, mask)) = set_nocapture {
            let id = m.decls.func_by_name(name).unwrap();
            m.decls.funcs[id.index()].nocapture = mask;
        }
        let fid = m.decls.func_by_name(func_name).unwrap();
        let f = m.body(fid).unwrap();
        let (tail_block, tail_call) = f
            .layout
            .iter()
            .find_map(|&b| {
                let ins = f.block_insts(b);
                let ret_pos = ins.iter().position(|&i| matches!(f.inst(i), InstData::Return { .. }))?;
                let mut pos = ret_pos.checked_sub(1)?;
                while matches!(f.inst(ins[pos]), InstData::Unary { op: forge_ir::UnaryOp::NonNull, .. }) {
                    pos = pos.checked_sub(1)?;
                }
                matches!(f.inst(ins[pos]), InstData::CallIndirect { .. }).then_some((b, ins[pos]))
            })
            .expect("expected a tail call before return");
        stack_addr_escapes_to_tail_call(f, &m.decls, tail_block, tail_call)
    }

    #[test]
    fn unreachable_error_block_stack_addr_does_not_escape() {
        let ir = r#"
decl @err_out(i64, i64) import
func @f(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
  sig0 = (i64, i64) -> i64
block0(fp: i64, x: i64):
  z = iconst.i64 0
  c = icmp eq x, z
  brif c, block1, block2
block1:
  p = stack_addr ss0
  call @err_out(p, x)
  return z
block2:
  r = call_indirect sig0, fp(fp, x)
  return r
}
"#;
        assert!(!check_escapes(ir, "f", None));
    }

    #[test]
    fn sret_and_nocapture_calls_do_not_escape() {
        let ir = r#"
decl @make_val(i64 sret, i64) import
decl @inspect(i64) -> i64 import
func @f(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
  sig0 = (i64, i64) -> i64
block0(fp: i64, x: i64):
  p = stack_addr ss0
  call @make_val(p, x)
  y = call @inspect(p)
  r = call_indirect sig0, fp(fp, y)
  return r
}
"#;
        assert!(check_escapes(ir, "f", None), "without nocapture on @inspect, must be conservative");
        assert!(!check_escapes(ir, "f", Some(("inspect", 1))), "with nocapture on @inspect, safe to tail-call");
    }

    #[test]
    fn stack_addr_passed_to_tail_call_escapes() {
        let ir = r#"
func @f(i64) -> i64 export {
  ss0 = slot 8 align 8
  sig0 = (i64) -> i64
block0(fp: i64):
  p = stack_addr ss0
  r = call_indirect sig0, fp(p)
  return r
}
"#;
        assert!(check_escapes(ir, "f", None));
    }

    #[test]
    fn stack_addr_stored_to_memory_escapes() {
        let ir = r#"
func @f(i64, i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
  sig0 = (i64, i64) -> i64
block0(fp: i64, dst: i64):
  p = stack_addr ss0
  q = stack_addr ss1
  store p, q
  v = load.i64 q
  r = call_indirect sig0, fp(v, dst)
  return r
}
"#;
        assert!(check_escapes(ir, "f", None));
    }

    #[test]
    fn stack_addr_through_arithmetic_and_phi_escapes() {
        let ir = r#"
func @f(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
  sig0 = (i64) -> i64
block0(fp: i64, cond: i64):
  p = stack_addr ss0
  k = iconst.i64 8
  p2 = iadd p, k
  brif cond, block1(p2), block1(cond)
block1(arg: i64):
  r = call_indirect sig0, fp(arg)
  return r
}
"#;
        assert!(check_escapes(ir, "f", None));
    }
}

