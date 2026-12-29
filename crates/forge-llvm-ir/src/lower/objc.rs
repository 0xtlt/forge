//! Preserve the ARC facts that disappear when Clang's intrinsics turn into
//! ordinary runtime calls and the pointer allocas become SSA variables.
use crate::ast::{
    CallConv, Callee, Constant, Function, GlobalRef, InstKind as I, Operand, TailCallKind, Type,
};

fn scalar(ty: &Type<'_>) -> bool {
    matches!(ty, Type::Int(1 | 8 | 16 | 32 | 64) | Type::Float | Type::Double)
}

/// One message returning a scalar, with no possible late use of an
/// interior pointer. Record non-pointer operands before pointers and i64
/// become indistinguishable. Promotion and ownership are checked in SSA.
pub(super) fn forwarder(f: &Function<'_>) -> Option<u8> {
    let [block] = &f.blocks[..] else { return None };
    let simple = |ty: &Type| *ty == Type::Ptr(0) || scalar(ty);
    if f.personality.is_some()
        || f.varargs
        || f.cconv != CallConv::C
        || !scalar(&f.ret_ty)
        || !f.params.iter().all(|p| simple(&p.ty))
    {
        return None;
    }
    let mut sent = None;
    let mut retains = 0;
    for inst in &block.insts {
        match &inst.kind {
            // Any memory access left after promotion rules out the transform.
            I::Alloca { ty, num_elements: None, inalloca: false, swifterror: false, .. }
            | I::Store { val_ty: ty, volatile: false, atomic: None, .. } if sent.is_none() && simple(ty) => {}
            I::Load { ty, volatile: false, atomic: None, .. } if simple(ty) => {}
            I::Call {
                tail: TailCallKind::None | TailCallKind::Tail,
                callee: Callee::Global(GlobalRef::Named(name)),
                cconv: CallConv::C,
                fn_ty: None,
                forwards_varargs: false,
                attached_call: None,
                operand_bundles,
                imprecise_release,
                no_arc_exceptions,
                args,
                ret_ty,
                ..
            } if operand_bundles.is_empty() => {
                let unary = args.len() == 1 && args[0].ty == Type::Ptr(0);
                match *name {
                    "llvm.objc.retain" if sent.is_none() && unary && *ret_ty == Type::Ptr(0) => retains += 1,
                    "llvm.objc.release" if sent.is_some() && unary && ret_ty.is_void() && *imprecise_release => {}
                    _ if sent.is_none()
                        && *no_arc_exceptions
                        && *ret_ty == f.ret_ty
                        && name.starts_with("objc_msgSend$")
                        && name.len() > "objc_msgSend$".len()
                        && (2..=8).contains(&args.len())
                        && name.matches(':').count() == args.len() - 2
                        && args[0].ty == Type::Ptr(0)
                        && args[1].ty == Type::Ptr(0)
                        && matches!(args[1].val, Operand::Const(Constant::Undef))
                        && args[2..].iter().all(|a| simple(&a.ty)) =>
                    {
                        let mut scalars = 0;
                        for (i, arg) in args.iter().enumerate() {
                            if scalar(&arg.ty) {
                                scalars |= 1 << i;
                            }
                        }
                        sent = Some(scalars);
                    }
                    _ => return None,
                }
            }
            I::Ret { .. } => {}
            // Includes invokes, ARC use barriers, weak operations, calls
            // that can drop the last owner, and all other control flow.
            _ => return None,
        }
    }
    sent.filter(|_| retains != 0)
}

/// Keep weak operations and all exceptional edges on the ordinary path.
/// In particular the ARC exception marker is not a nounwind guarantee.
pub(super) fn allows_cleanup(f: &Function<'_>) -> bool {
    f.personality.is_none()
        && f.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .all(|inst| match &inst.kind {
                I::Invoke { .. } => false,
                I::Call {
                    callee: Callee::Global(GlobalRef::Named(name)),
                    ..
                } => {
                    !(name.starts_with("llvm.objc.") || name.starts_with("objc_"))
                        || !name.contains("Weak")
                }
                _ => true,
            })
}

/// Match a genuine ARC retain whose token initialized a promoted store.
/// Only integer constants may have survived between this call and its
/// balancing release. Check both the source intrinsic and the SSA call.
fn cancel_retain(
    fx: &mut super::func::Fx<'_, '_, '_>,
    keep: &crate::ast::Inst<'_>,
    object: forge_ir::Value,
) -> Option<()> {
    use forge_ir::InstData as D;
    let I::Call {
        callee: Callee::Global(GlobalRef::Named("llvm.objc.retain")),
        ret_ty: Type::Ptr(0),
        cconv: CallConv::C,
        fn_ty: None,
        forwards_varargs: false,
        tail: TailCallKind::None | TailCallKind::Tail,
        attached_call: None,
        operand_bundles,
        args,
        ..
    } = &keep.kind else { return None };
    if !operand_bundles.is_empty() || args.len() != 1 || args[0].ty != Type::Ptr(0) {
        return None;
    }
    let &super::func::LV::S(retained) = fx.vals.get(&keep.dest?)? else { return None };
    let block = fx.b.current_block()?;
    let f = &mut fx.b.func;
    let i = f.value_inst(retained)?;
    let D::Call { callee, args } = *f.inst(i) else { return None };
    let callee = fx.cx.out.decls.func(callee);
    let &[old] = f.list(args) else { return None };
    let insts = f.block_insts(block);
    let at = insts.iter().rposition(|&j| !matches!(f.inst(j), D::Iconst { .. }))?;
    if insts[at] != i || callee.linkage != forge_ir::Linkage::Import || callee.name != "objc_retain" || f.resolve(old) != f.resolve(object) {
        return None;
    }
    f.replace_uses(retained, old);
    f.blocks[block.index()].insts.remove(at);
    Some(())
}

/// Clang assigns a new strong value to a local by retaining it, reading
/// the old value, assigning the result and releasing the old one. If both
/// have become the *same* SSA value, the two calls cancel. Verify both
/// the LLVM sequence and that promotion removed all intervening memory
/// accesses. The local already owns the value, including after the pair.
fn self_assignment(
    fx: &mut super::func::Fx<'_, '_, '_>,
    before: &[crate::ast::Inst<'_>],
    object: forge_ir::Value,
) -> Option<()> {
    let [.., keep, read, write] = before else {
        return None;
    };
    let I::Load {
        ptr: Operand::Local(src),
        ty: Type::Ptr(0),
        volatile: false,
        atomic: None,
        ..
    } = &read.kind
    else {
        return None;
    };
    let I::Store {
        ptr: Operand::Local(dst),
        val: Operand::Local(value),
        val_ty: Type::Ptr(0),
        volatile: false,
        atomic: None,
        ..
    } = &write.kind
    else {
        return None;
    };
    if src != dst || *value != keep.dest? || !matches!(keep.kind, I::Call { .. }) {
        return None;
    }
    // The returned retain token can initialize the promoted slot and be
    // tested for nil. Never cancel it if the token itself is forwarded,
    // escapes to memory or is used by another ownership operation.
    for user in fx.f.blocks.iter().flat_map(|b| &b.insts) {
        if std::ptr::eq(user, write) || matches!(user.kind, I::ICmp { .. }) {
            continue;
        }
        let mut escapes = false;
        super::func::each_operand(&user.kind, &mut |arg| {
            escapes |= matches!(arg, Operand::Local(id) if id == value);
        });
        if escapes {
            return None;
        }
    }
    cancel_retain(fx, keep, object)
}

// A return through a strong local often copies its ownership into a
// promoted result slot. There must be no observable operation at all
// between the +1 and -1, including ARC barriers erased by lowering.
// Both the store of the retain token and the reload must have vanished.
fn transfer_result(
    fx: &mut super::func::Fx<'_, '_, '_>,
    before: &[crate::ast::Inst<'_>],
    object: forge_ir::Value,
) -> Option<()> {
    if fx.f.ret_ty != Type::Ptr(0) {
        return None;
    }
    let mut rest = before;
    while let [prefix @ .., last] = rest {
        match &last.kind {
            I::Load { ty: Type::Ptr(0), volatile: false, atomic: None, .. }
            | I::Store { val_ty: Type::Int(_), val: Operand::Const(_), volatile: false, atomic: None, .. }
            | I::Call { callee: Callee::Global(GlobalRef::Named("llvm.lifetime.end.p0")), .. } => rest = prefix,
            _ => break,
        }
    }
    let [.., keep, write] = rest else { return None };
    let I::Store { val: Operand::Local(token), val_ty: Type::Ptr(0), volatile: false, atomic: None, .. } = &write.kind else {
        return None;
    };
    if keep.dest != Some(*token) {
        return None;
    }
    cancel_retain(fx, keep, object)
}

// A strong field is commonly nil on its first assignment. Keep the
// release exactly where it is for every non-null old value. In particular
// this does not shorten the lifetime of a precise local.
fn field_assignment(before: &[crate::ast::Inst<'_>]) -> bool {
    let [.., field, read, write] = before else {
        return false;
    };
    matches!((&field.kind, &read.kind, &write.kind), (
        I::GetElementPtr { inbounds:true, base_ty: Type::Int(8), .. },
        I::Load {ty:Type::Ptr(0), ptr:Operand::Local(src), volatile:false, atomic:None, ..},
        I::Store {val_ty:Type::Ptr(0),ptr:Operand::Local(dst), volatile:false, atomic:None, ..}
    ) if src==dst && field.dest == Some(*src))
}

// A promoted local can also be known nil on just one edge. The test
// must be of the very same SSA value, with no possible second entrance.
fn nil_edge(b: &forge_ir::builder::FunctionBuilder<'_>, object: forge_ir::Value) -> Option<()> {
    use forge_ir::{InstData as D, IntCC};
    let block = b.current_block()?;
    let pred = b.single_predecessor(block)?;
    let f = &b.func;
    let D::Brif { cond, then_dest, else_dest } = *f.inst(f.terminator(pred)?) else { return None };
    let D::Icmp { cc, args: [a, z] } = *f.value_inst_data(cond)? else { return None };
    let equal = (cc == IntCC::Eq && then_dest.block == block) || (cc == IntCC::Ne && else_dest.block == block);
    (equal && f.resolve(a) == f.resolve(object) && f.iconst_value(z) == Some(0)).then_some(())
}

// Clang extends the lifetime of the receiver of an interior-pointer
// message with retainAutorelease. Tagged pointers have no reference
// count on the same Apple ABI as the release guard below. A heap object
// still executes the operation in place, before the original message.
// Do not touch the distinct autoreleased-return-value handshake.
fn retain_autorelease<'a>(fx: &mut super::func::Fx<'_, '_, 'a>, inst: &crate::ast::Inst<'a>) -> bool {
    use super::func::LV;
    let I::Call {
        callee: Callee::Global(GlobalRef::Named("llvm.objc.retainAutorelease")),
        ret_ty: Type::Ptr(0),
        cconv: CallConv::C,
        fn_ty: None,
        forwards_varargs: false,
        tail: TailCallKind::None | TailCallKind::Tail,
        attached_call: None,
        operand_bundles,
        args,
        ..
    } = &inst.kind else { return false };
    let [arg] = &args[..] else { return false };
    let Operand::Local(local) = &arg.val else { return false };
    let Some(&LV::S(object)) = fx.vals.get(local) else { return false };
    let name = "objc_retainAutorelease";
    let decls = &fx.cx.out.decls;
    if !fx.cx.target.has_claim_autoreleased() || !operand_bundles.is_empty() || arg.ty != Type::Ptr(0)
        || decls.func_by_name(name).is_some_and(|id| decls.func(id).linkage != forge_ir::Linkage::Import)
    {
        return false;
    }
    let heap = fx.b.create_block();
    let done = fx.b.create_block();
    let tagged = fx.b.icmp_imm(forge_ir::IntCC::Slt, object, 0);
    fx.b.brif(tagged, done, &[], heap, &[]);
    fx.b.seal_block(heap);
    fx.b.switch_to_block(heap);
    fx.libcall(name, &[object], forge_ir::Type::I64);
    fx.b.jump(done, &[]);
    fx.b.seal_block(done);
    fx.b.switch_to_block(done);
    // The intrinsic's parameter is 'returned'.
    fx.define(inst.dest, LV::S(object));
    true
}

pub(super) fn cleanup<'a>(
    fx: &mut super::func::Fx<'_, '_, 'a>,
    insts: &[crate::ast::Inst<'a>],
) -> bool {
    let Some((inst, before)) = insts.split_last() else {
        return false;
    };
    let I::Call {
        callee: Callee::Global(GlobalRef::Named("llvm.objc.release")),
        cconv: CallConv::C,
        fn_ty: None,
        forwards_varargs: false,
        imprecise_release,
        tail: TailCallKind::None | TailCallKind::Tail,
        attached_call: None,
        operand_bundles,
        args,
        ret_ty: Type::Void,
        ..
    } = &inst.kind
    else {
        return retain_autorelease(fx, inst);
    };
    let [arg] = &args[..] else { return false };
    if !operand_bundles.is_empty() || arg.ty != Type::Ptr(0) || inst.dest.is_some() {
        return false;
    }
    if matches!(arg.val, Operand::Const(Constant::Null)) {
        return true;
    }
    let Operand::Local(local) = &arg.val else {
        return false;
    };
    let Some(&super::func::LV::S(object)) = fx.vals.get(local) else {
        return false;
    };
    if fx.b.func.iconst_value(object) == Some(0) || nil_edge(&fx.b, object).is_some() {
        return true;
    }
    if *imprecise_release && transfer_result(fx, before, object).is_some() {
        return true;
    }
    let replaced = matches!(before, [.., read, _] if read.dest == Some(*local));
    if *imprecise_release && replaced && self_assignment(fx, before, object).is_some() {
        return true;
    }

    if !fx.cx.target.has_claim_autoreleased() {
        return false;
    }
    let skip = if replaced && field_assignment(before) {
        forge_ir::IntCC::Eq
    } else {
        // On Apple's 64-bit ARM Objective-C ABI a tagged pointer has bit
        // 63 set. It has no reference count. Guard only imprecise cleanups
        // of claimed results. Keep the return-value handshake intact.
        let Some(&forge_ir::InstData::Call { callee, .. }) = fx.b.func.value_inst_data(object)
        else {
            return false;
        };
        let callee = fx.cx.out.decls.func(callee);
        if !*imprecise_release
            || callee.linkage != forge_ir::Linkage::Import
            || callee.name != "objc_claimAutoreleasedReturnValue"
        {
            return false;
        }
        forge_ir::IntCC::Slt
    };
    let cleanup = fx.b.create_block();
    let done = fx.b.create_block();
    let trivial = fx.b.icmp_imm(skip, object, 0);
    fx.b.brif(trivial, done, &[], cleanup, &[]);
    fx.b.switch_to_block(cleanup);
    fx.libcall_of("objc_release", &[object], &[]);
    fx.b.jump(done, &[]);
    fx.b.switch_to_block(done);
    true
}
