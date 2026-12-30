//! Sibling tail calls: the soundness analysis for functions with stack slots,
//! and the guaranteed ones ([`settle`]).
//!
//! A function that takes the address of a stack slot (`InstData::StackAddr`)
//! can still lower a call right before `return` as a sibling tail call
//! provided no pointer derived from any stack slot can outlive the departing
//! frame when execution reaches `tail_call`.

use forge_ir::{
    ArgPurpose, Block, BlockCall, FuncId, Function, Inst, InstData, MemOpKind, ModuleDecls, NOCAPTURE_MAX_ARGS, Type, Value, ValueDef,
};

use crate::isa::{CodegenError, LibCall};
use crate::legalize::func_id_libcall;

/// Whether `inst` is a call that has to be a jump
/// ([`forge_ir::CallConv::SwiftTail`]).
pub fn is_guaranteed(f: &Function, decls: &ModuleDecls, inst: Inst) -> bool {
    match *f.inst(inst) {
        InstData::Call { callee, .. } => func_id_libcall(callee).is_none() && decls.func(callee).sig.is_swift_tail(),
        InstData::CallIndirect { sig, .. } => f.sigs[sig.index()].is_swift_tail(),
        _ => false,
    }
}

/// Puts a `return` right after each guaranteed tail call of `f`. The optimizer
/// may have left the two in blocks of their own, or have found that the callee
/// never comes back and ended the block with a trap. `None` when there is
/// nothing to do. An error when something else would run after such a call, or
/// when `f` is not a function that may end with one.
pub fn settle(f: &Function, decls: &ModuleDecls) -> Result<Option<Function>, CodegenError> {
    let mut ends: Vec<(Block, usize)> = Vec::new();
    let mut any = false;
    for &b in &f.layout {
        let insts = f.block_insts(b);
        let Some(at) = insts.iter().position(|&i| is_guaranteed(f, decls, i)) else { continue };
        any = true;
        if at + 2 == insts.len() && matches!(*f.inst(insts[at + 1]), InstData::Return { .. }) {
            continue;
        }
        let nothing_left = |insts: &[Inst]| insts.iter().all(|&i| f.inst(i).is_removable_if_unused() || matches!(*f.inst(i), InstData::Lifetime { .. }));
        let mut rest = &insts[at + 1..];
        let mut steps = 0;
        loop {
            let ends = rest.split_last().filter(|(_, body)| nothing_left(body)).map(|(&last, _)| *f.inst(last));
            match ends {
                Some(InstData::Return { .. } | InstData::Trap { .. }) => break,
                Some(InstData::Jump { dest }) if steps <= f.layout.len() => rest = f.block_insts(dest.block),
                _ => return Err(CodegenError::Unsupported("a guaranteed tail call with code after it".into())),
            }
            steps += 1;
        }
        ends.push((b, at));
    }
    if any && !f.sig.is_swift_tail() {
        return Err(CodegenError::Unsupported("a guaranteed tail call in a function of another convention".into()));
    }
    if ends.is_empty() {
        return Ok(None);
    }
    let mut g = f.clone();
    for (b, at) in ends {
        let ret = g.make_inst(InstData::Return { args: forge_ir::ValueList::EMPTY }, &[]);
        let insts = &mut g.blocks[b.index()].insts;
        insts.truncate(at + 1);
        insts.push(ret);
    }
    // What only followed such a call is no longer reached.
    let mut reached = vec![false; g.blocks.len()];
    let mut work: Vec<Block> = g.entry_block().into_iter().collect();
    while let Some(b) = work.pop() {
        if !std::mem::replace(&mut reached[b.index()], true) {
            work.extend(g.successors(b));
        }
    }
    g.layout.retain(|b| reached[b.index()]);
    g.emit_order.retain(|b| reached[b.index()]);
    Ok(Some(g))
}

/// Returns `true` if any stack-frame address (`StackAddr`, `VariadicStart`, or
/// a `ByVal` incoming slot) might escape to or outlive `tail_call` in
/// `tail_block`.
///
/// Only called by backends when the function actually has a `StackAddr` /
/// `VariadicStart` / `ByVal` and `tail_call` already passed all ABI checks.
pub fn stack_addr_escapes_to_tail_call(f: &Function, decls: &ModuleDecls, tail_block: Block, tail_call: Inst) -> bool {
    if f.sig.params.iter().any(|p| matches!(p.purpose, ArgPurpose::ByVal { .. })) {
        return true;
    }

    // These read nothing but the object's own header, and work only as tail
    // calls: they look at the return address of the function they end. Where
    // else the address of a slot went is nothing to them.
    if let InstData::Call { callee, args } = *f.inst(tail_call)
        && func_id_libcall(callee).is_none()
        && matches!(decls.func(callee).name.as_str(), "objc_autoreleaseReturnValue" | "objc_retainAutoreleaseReturnValue")
    {
        return f.list(args).iter().any(|&a| can_be_stack_addr(f, decls, a));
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
                    | InstData::ReturnAddress
                    | InstData::EhTypeId { .. }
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
                    InstData::Fma { args: [m, a, b] }
                    | InstData::VFma { args: [m, a, b], .. }
                    | InstData::VSelect { args: [m, a, b] } => {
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

/// Whether `v` can be the address of a stack slot or one computed from it: by
/// another name, as the parameter of a block, through arithmetic, or returned
/// by a function that returns its argument.
///
/// For the address of an object. One that another function returned, or that a
/// load read, is not in this frame: the only objects there are blocks, and one
/// that is returned or kept is a copy in the heap.
fn can_be_stack_addr(f: &Function, decls: &ModuleDecls, v: Value) -> bool {
    let mut seen = vec![false; f.values.len()];
    let mut work = vec![v];
    while let Some(v) = work.pop() {
        let v = f.resolve(v);
        if std::mem::replace(&mut seen[v.index()], true) {
            continue;
        }
        let inst = match f.value_def(v) {
            ValueDef::Result(inst, _) => inst,
            ValueDef::Param(block, k) => {
                for t in f.layout.iter().filter_map(|&b| f.terminator(b)) {
                    f.for_each_dest(t, |bc| {
                        if bc.block == block {
                            work.extend(f.list(bc.args).get(k as usize));
                        }
                    });
                }
                continue;
            }
            ValueDef::Alias(_) => unreachable!("resolved"),
        };
        match *f.inst(inst) {
            InstData::StackAddr { .. } | InstData::VariadicStart => return true,
            InstData::Icmp { .. } | InstData::Fcmp { .. } => {}
            InstData::Select { args, .. } => work.extend(args),
            InstData::Call { callee, args } if returns_its_argument(decls, callee) => work.extend(f.list(args).first()),
            ref data if data.is_pure() || matches!(data, InstData::Binary { .. }) => f.for_each_arg(inst, |a| work.push(a)),
            _ => {}
        }
    }
    false
}

/// Whether `callee` returns its first argument.
fn returns_its_argument(decls: &ModuleDecls, callee: FuncId) -> bool {
    match func_id_libcall(callee) {
        Some(lc) => matches!(lc, LibCall::Memcpy | LibCall::Memmove | LibCall::Memset),
        None => matches!(
            decls.func(callee).name.as_str(),
            "objc_retain"
                | "objc_autorelease"
                | "objc_retainAutorelease"
                | "objc_autoreleaseReturnValue"
                | "objc_retainAutoreleaseReturnValue"
                | "objc_retainAutoreleasedReturnValue"
                | "objc_claimAutoreleasedReturnValue"
                | "objc_unsafeClaimAutoreleasedReturnValue"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_ir::parse::parse_module;
    use forge_ir::{Linkage, Signature};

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

    /// The runtime reads the object's header and the return address: a slot
    /// whose address went elsewhere is nothing to it.
    #[test]
    fn autorelease_of_a_return_value_is_a_tail_call() {
        let escapes = |callee: &str, arg: &str| {
            let src = format!(
                "decl @use(i64) import\ndecl @{callee}(i64) -> i64 import\nfunc @f(i64) -> i64 export {{\n  ss0 = slot 16 align 8\n\
                 block0(x: i64):\n  a = stack_addr ss0\n  call @use(a)\n  r = call @{callee}({arg})\n  return r\n}}\n"
            );
            let m = parse_module(&src).unwrap();
            let (_, f) = m.defined_funcs().next().unwrap();
            let block = f.entry_block().unwrap();
            let insts = f.block_insts(block);
            stack_addr_escapes_to_tail_call(f, &m.decls, block, insts[insts.len() - 2])
        };
        for callee in ["objc_autoreleaseReturnValue", "objc_retainAutoreleaseReturnValue"] {
            assert!(!escapes(callee, "x") && escapes(callee, "a"), "{callee}");
        }
        assert!(escapes("objc_retain", "x"));
    }

    /// The address of a slot is one by any name, and the object of these calls
    /// must not be in the frame they leave.
    #[test]
    fn an_object_in_the_frame_is_autoreleased_before_the_frame_goes() {
        let parse = |body: &str| {
            let src = format!(
                "decl @use(i64) -> i64 import\ndecl @objc_retain(i64) -> i64 import\ndecl @objc_autoreleaseReturnValue(i64) -> i64 import\n\
                 func @f(i64, i64) -> i64 export {{\n  ss0 = slot 32 align 8\nblock0(x: i64, y: i64):\n  a = stack_addr ss0\n  k = iconst.i64 8\n{body}\
                 \x20 r = call @objc_autoreleaseReturnValue(o)\n  return r\n}}\n"
            );
            parse_module(&src).unwrap()
        };
        let escapes = |f: &Function, decls: &ModuleDecls| {
            let block = *f.layout.iter().find(|&&b| matches!(f.terminator(b).map(|t| f.inst(t)), Some(InstData::Return { .. }))).unwrap();
            let insts = f.block_insts(block);
            stack_addr_escapes_to_tail_call(f, decls, block, insts[insts.len() - 2])
        };
        for (body, expected) in [
            // Computed from it.
            ("  o = iadd a, k\n", true),
            ("  b = band a, y\n  c = isub b, k\n  o = nonnull.i64 c\n", true),
            ("  o = select y, x, a\n", true),
            // The parameter of a block, also of a loop.
            ("  jump block1(a)\nblock1(o: i64):\n", true),
            ("  brif y, block1(x), block1(a)\nblock1(o: i64):\n", true),
            ("  b = iadd a, k\n  jump block1(x, b)\nblock1(p: i64, q: i64):\n  brif y, block1(q, q), block2(p)\nblock2(o: i64):\n", true),
            // Returned as it was passed.
            ("  o = call @objc_retain(a)\n", true),
            // Others, next to one that went elsewhere.
            ("  o = call @use(a)\n", false),
            ("  u = call @use(a)\n  o = load.i64 a\n", false),
            ("  u = call @use(a)\n  c = icmp eq a, y\n  o = select c, x, y\n", false),
            ("  u = call @use(a)\n  jump block1(x, a)\nblock1(p: i64, q: i64):\n  brif y, block1(p, q), block2(p)\nblock2(o: i64):\n", false),
        ] {
            let m = parse(body);
            let (_, f) = m.defined_funcs().next().unwrap();
            assert_eq!(escapes(f, &m.decls), expected, "{body}");
        }
        // Another name, which a pass leaves behind.
        let m = parse("  u = call @use(a)\n  o = iadd x, k\n");
        let mut f = m.defined_funcs().next().unwrap().1.clone();
        assert!(!escapes(&f, &m.decls));
        let insts = f.block_insts(f.entry_block().unwrap()).to_vec();
        let (slot, object) = (f.first_result(insts[0]), f.first_result(insts[3]));
        f.replace_uses(object, slot);
        assert!(escapes(&f, &m.decls));
    }

    /// Functions of the runtime library have no declaration.
    #[test]
    fn a_library_function_can_be_the_tail_call() {
        let decls = ModuleDecls::default();
        let mut f = Function::new("f", Signature::new(&[Type::I128, Type::I128], &[Type::I128]));
        let slot = f.create_stack_slot(8, 8);
        let entry = f.append_block();
        let (x, y) = (f.append_block_param(entry, Type::I128), f.append_block_param(entry, Type::I128));
        let addr = f.make_inst(InstData::StackAddr { slot, offset: 0 }, &[Type::I64]);
        let args = f.make_list(&[x, y]);
        let tail = f.make_inst(InstData::Call { callee: crate::legalize::libcall_func_id(LibCall::Udivti3), args }, &[Type::I128]);
        let args = f.make_list(&[f.first_result(tail)]);
        let ret = f.make_inst(InstData::Return { args }, &[]);
        for i in [addr, tail, ret] {
            f.append_inst(entry, i);
        }
        assert!(!stack_addr_escapes_to_tail_call(&f, &decls, entry, tail));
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
    fn a_memcpy_result_is_its_destination() {
        // memcpy returns its destination, so a stack address passed as it is
        // still in the result the tail call receives.
        let mut decls = ModuleDecls::default();
        let sink = decls.declare_func("sink", Signature::new(&[Type::I64], &[Type::I64]), Linkage::Import);
        let mut f = Function::new("f", Signature::new(&[], &[Type::I64]));
        let ss0 = f.create_stack_slot(8, 8);
        let entry = f.append_block();
        let p_inst = f.make_inst(InstData::StackAddr { slot: ss0, offset: 0 }, &[Type::I64]);
        let p = f.first_result(p_inst);
        let len_inst = f.make_inst(InstData::Iconst { ty: Type::I64, imm: 8 }, &[Type::I64]);
        let len = f.first_result(len_inst);
        let args = f.make_list(&[p, p, len]);
        let cp = f.make_inst(
            InstData::Call { callee: crate::legalize::libcall_func_id(LibCall::Memcpy), args },
            &[Type::I64],
        );
        let q = f.first_result(cp);
        let args = f.make_list(&[q]);
        let tail = f.make_inst(InstData::Call { callee: sink, args }, &[Type::I64]);
        let r = f.first_result(tail);
        let args = f.make_list(&[r]);
        let ret = f.make_inst(InstData::Return { args }, &[]);
        for i in [p_inst, len_inst, cp, tail, ret] {
            f.append_inst(entry, i);
        }
        assert!(stack_addr_escapes_to_tail_call(&f, &decls, entry, tail));
    }

    #[test]
    fn a_byref_call_can_return_its_pointer() {
        // The ABI only promises that a `byref` callee keeps no usable
        // pointer; a pointer it returns is usable again.
        let ir = r#"
decl @alias(i64 byref) -> i64 import
func @f(i64) -> i64 export {
  ss0 = slot 8 align 8
  sig0 = (i64) -> i64
block0(fp: i64):
  p = stack_addr ss0
  q = call @alias(p)
  r = call_indirect sig0, fp(q)
  return r
}
"#;
        assert!(check_escapes(ir, "f", None));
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


#[cfg(test)]
mod settle_tests {
    use super::*;

    fn settled(body: &str) -> Result<String, String> {
        let src = format!(
            "decl @next(i64 swiftasync, i64) swifttailcc import\ndecl @plain() import\n\
             func @f(i64 swiftasync, i64) swifttailcc export {{\nblock0(v0: i64, v1: i64):\n{body}}}\n"
        );
        let m = forge_ir::parse::parse_module(&src).unwrap();
        let f = m.bodies.iter().flatten().next().unwrap();
        match settle(f, &m.decls) {
            Ok(Some(g)) => {
                let mut text = String::new();
                forge_ir::print::write_function(&mut text, &g, Some(&m.decls), None).unwrap();
                Ok(text)
            }
            Ok(None) => Ok("as it was".into()),
            Err(e) => Err(e.to_string()),
        }
    }

    #[test]
    fn a_return_follows_each_guaranteed_tail_call() {
        assert_eq!(settled("  call @next(v0, v1)\n  return\n").unwrap(), "as it was");
        assert_eq!(settled("  call @plain()\n  jump block1\nblock1:\n  return\n").unwrap(), "as it was");
        // A return of their own for two calls that shared one.
        let shared = "  brif v1, block1, block2\nblock1:\n  call @next(v0, v1)\n  jump block3\nblock2:\n  call @next(v1, v0)\n  jump block3\nblock3:\n  return\n";
        let text = settled(shared).unwrap();
        assert_eq!((text.matches("return").count(), text.matches("block3").count()), (2, 0), "{text}");
        // The optimizer knows that it never comes back.
        let text = settled("  call @next(v0, v1)\n  trap 1\n").unwrap();
        assert!(text.contains("return") && !text.contains("trap"), "{text}");
    }

    #[test]
    fn nothing_may_run_after_a_guaranteed_tail_call() {
        for after in ["  call @plain()\n  return\n", "  store v1, v0\n  return\n", "  jump block1\nblock1:\n  call @plain()\n  return\n", "  jump block1\nblock1:\n  jump block1\n"] {
            let why = settled(&format!("  call @next(v0, v1)\n{after}")).unwrap_err();
            assert!(why.contains("code after it"), "{after}: {why}");
        }
        let m = forge_ir::parse::parse_module(
            "decl @next(i64 swiftasync) swifttailcc import\nfunc @f(i64) export {\nblock0(v0: i64):\n  call @next(v0)\n  return\n}\n",
        )
        .unwrap();
        assert!(settle(m.bodies.iter().flatten().next().unwrap(), &m.decls).is_err());
    }
}
