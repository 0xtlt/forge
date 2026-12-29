//! Preserve the ARC facts that disappear when Clang's intrinsics turn into
//! ordinary runtime calls and the pointer allocas become SSA variables.
use crate::ast::{
    CallConv, Callee, Constant, Function, GlobalRef, InstKind as I, Operand, TailCallKind, Type,
};

/// A single, non-consuming message whose integer result is returned directly.
/// The optimizer must still prove that *every* retain is of an incoming
/// parameter and is balanced, with no other observable use of the object.
pub(super) fn forwarder(f: &Function<'_>) -> bool {
    let [block] = &f.blocks[..] else { return false };
    if f.personality.is_some()
        || f.varargs
        || f.cconv != CallConv::C
        || !matches!(f.ret_ty, Type::Int(32 | 64))
        || !f.params.iter().all(|p| p.ty == Type::Ptr(0))
    {
        return false;
    }
    let mut sent = false;
    let mut retains = 0;
    for inst in &block.insts {
        match &inst.kind {
            // Any memory access left after promotion rules out the transform.
            I::Alloca {
                ty: Type::Ptr(0),
                num_elements: None,
                inalloca: false,
                swifterror: false,
                ..
            }
            | I::Store {
                val_ty: Type::Ptr(0),
                volatile: false,
                atomic: None,
                ..
            } if !sent => {}
            I::Load {
                ty: Type::Ptr(0),
                volatile: false,
                atomic: None,
                ..
            } => {}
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
            } if operand_bundles.is_empty() && args.iter().all(|a| a.ty == Type::Ptr(0)) => {
                match *name {
                    "llvm.objc.retain" if !sent && args.len() == 1 && *ret_ty == Type::Ptr(0) => {
                        retains += 1
                    }
                    "llvm.objc.release"
                        if sent && args.len() == 1 && ret_ty.is_void() && *imprecise_release => {}
                    _ if !sent
                        && *no_arc_exceptions
                        && *ret_ty == f.ret_ty
                        && name.starts_with("objc_msgSend$")
                        && name.len() > "objc_msgSend$".len()
                        && (2..=8).contains(&args.len())
                        && name.matches(':').count() == args.len() - 2
                        && matches!(args[1].val, Operand::Const(Constant::Undef)) =>
                    {
                        sent = true;
                    }
                    _ => return false,
                }
            }
            I::Ret { .. } => {}
            // Includes invokes, ARC use barriers, weak operations, calls
            // that can drop the last owner, and all other control flow.
            _ => return false,
        }
    }
    sent && retains != 0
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
    let I::Call {
        callee: Callee::Global(GlobalRef::Named("llvm.objc.retain")),
        ret_ty: Type::Ptr(0),
        cconv: CallConv::C,
        fn_ty: None,
        forwards_varargs: false,
        tail: TailCallKind::None | TailCallKind::Tail,
        operand_bundles,
        attached_call: None,
        ..
    } = &keep.kind
    else {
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
    if src != dst || *value != keep.dest? || !operand_bundles.is_empty() {
        return None;
    }
    let super::func::LV::S(retained) = *fx.vals.get(value)? else {
        return None;
    };
    let block = fx.b.current_block()?;
    let f = &mut fx.b.func;
    let &i = f.block_insts(block).last()?;
    let forge_ir::InstData::Call { callee, args } = *f.inst(i) else {
        return None;
    };
    let callee = fx.cx.out.decls.func(callee);
    let &[old] = f.list(args) else { return None };
    if callee.linkage != forge_ir::Linkage::Import
        || callee.name != "objc_retain"
        || f.value_inst(retained)? != i
        || f.resolve(old) != f.resolve(object)
    {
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
    f.replace_uses(retained, old);
    f.blocks[block.index()].insts.pop();
    Some(())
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

pub(super) fn cleanup(
    fx: &mut super::func::Fx<'_, '_, '_>,
    insts: &[crate::ast::Inst<'_>],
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
        return false;
    };
    let [arg] = &args[..] else { return false };
    if !operand_bundles.is_empty() || arg.ty != Type::Ptr(0) || inst.dest.is_some() {
        return false;
    }
    let Operand::Local(local) = &arg.val else {
        return false;
    };
    let Some(&super::func::LV::S(object)) = fx.vals.get(local) else {
        return false;
    };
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
