//! Zig builds an @Vector from a local byte array by inserting one
//! element per iteration. A fixed, side-effect-free fill of all lanes
//! can read that array in one unaligned load.
use super::Edit;
use forge_llvm_ir::ast::{
    BasicBlock, BinaryOp, Constant, Function, ICmpPred, Inst, InstKind, LocalRef, Operand, Type,
};
use forge_llvm_ir::lex::{Lexer, TokenKind};
use std::collections::HashMap;

type Uses<'a> = HashMap<LocalRef<'a>, usize>;

pub(super) fn fold(source: &str, function: &Function<'_>, edits: &mut Vec<Edit>) {
    if source.contains("indirectbr ") || source.contains("callbr ") {
        return;
    }
    // Include definitions in these counts. Local block labels, unlike
    // references to them, have no '%' in their definitions.
    let mut uses = Uses::new();
    let mut lexer = Lexer::new(source);
    loop {
        let name = match lexer.next_token().kind {
            TokenKind::Eof => break,
            TokenKind::LocalId(n) => LocalRef::Numbered(n),
            TokenKind::LocalName(s) | TokenKind::LocalQuoted(s) => LocalRef::Named(s),
            _ => continue,
        };
        *uses.entry(name).or_default() += 1;
    }
    for head in &function.blocks {
        if let Some(pair) = fill(source, &function.blocks, head, &uses) {
            edits.extend(pair);
        }
    }
}

fn load<'a>(inst: &Inst<'a>, expected: &Type<'_>) -> Option<LocalRef<'a>> {
    match &inst.kind {
        InstKind::Load { ty, ptr: Operand::Local(ptr), volatile: false, atomic: None, .. } if ty == expected => Some(*ptr),
        _ => None,
    }
}

fn store(inst: &Inst<'_>, expected: &Type<'_>, value: Operand<'_>, ptr: LocalRef<'_>) -> bool {
    matches!(&inst.kind, InstKind::Store { val_ty, val, ptr: Operand::Local(p), volatile: false, atomic: None, .. }
        if val_ty == expected && val == &value && *p == ptr)
}

fn fill(source: &str, blocks: &[BasicBlock<'_>], head: &BasicBlock<'_>, uses: &Uses<'_>) -> Option<[Edit; 2]> {
    use InstKind::*;
    use LocalRef::Numbered;
    use Operand::{Const, Local};
    use Type::Int;
    let [index, address, byte, old, insert, write, last, branch] = head.insts.as_slice() else { return None };
    let InsertElement { vec_ty, vec, elem_ty: Int(8), elem, idx_ty: Int(64), idx } = &insert.kind else { return None };
    let vector = Type::Vector { count: 16, scalable: false, elem: Box::new(Int(8)) };
    let i = index.dest?;
    let slot = load(index, &Int(64))?;
    let dst = load(old, &vector)?;
    let GetElementPtr { base_ty, ptr: Local(src), indices, .. } = &address.kind else { return None };
    if *base_ty != Type::Array(1, Box::new(Int(8))) || indices.as_slice() != [(Int(64), Local(i))]
        || load(byte, &Int(8))? != address.dest? || *vec_ty != vector || *vec != Local(old.dest?)
        || *elem != Local(byte.dest?) || *idx != Local(i) || !store(write, &vector, Local(insert.dest?), dst)
    {
        return None;
    }
    // Three distinct local allocations. The old partial vector may only
    // feed the insertion. The temporary counter must not escape.
    let allocated = |name, expected: &Type<'_>| blocks[0].insts.iter().any(|inst| {
        inst.dest == Some(name) && matches!(&inst.kind, Alloca { ty, num_elements: None, addrspace: None | Some(0), inalloca: false, swifterror: false, .. } if ty == expected)
    });
    if !allocated(*src, &Type::Array(16, Box::new(Int(8)))) || !allocated(slot, &Int(64)) || !allocated(dst, &vector)
        || uses.get(&old.dest?) != Some(&2) || uses.get(&slot) != Some(&4)
    {
        return None;
    }
    let ICmp { pred: ICmpPred::Eq, ty: Int(64), lhs: Local(lhs), rhs: Const(Constant::Int("15")), .. } = last.kind else { return None };
    let CondBr { cond: Local(test), false_target: step, .. } = branch.kind else { return None };
    let label = head.label?;
    if lhs != i || test != last.dest? || uses.get(&label) != Some(&2) || uses.get(&step) != Some(&1) {
        return None;
    }
    let back = |inst: &Inst<'_>| matches!(inst.kind, Br { target } if target == label);
    let step_block = blocks.iter().find(|b| b.label == Some(step))?;
    let [next, update, jump] = step_block.insts.as_slice() else { return None };
    let Binary { op: BinaryOp::Add, ty: Int(64), lhs: Local(arg), rhs: Const(Constant::Int("1")), .. } = next.kind else { return None };
    if arg != i || !store(update, &Int(64), Local(next.dest?), slot) || !back(jump) {
        return None;
    }
    let start = blocks.iter().find(|b| b.label != Some(step) && b.insts.last().is_some_and(back))?;
    let [.., init, _] = start.insts.as_slice() else { return None };
    if !store(init, &Int(64), Const(Constant::Int("0")), slot) {
        return None;
    }
    // Execute just the final iteration, retaining all its SSA results
    // and the counter's final value. Do not change any branch or phi.
    let (Numbered(buf), Numbered(n), Numbered(v), Numbered(x), Numbered(k)) = (*src, i, insert.dest?, old.dest?, byte.dest?) else { return None };
    let original = format!("%{v} = insertelement <16 x i8> %{x}, i8 %{k}, i64 %{n}");
    let read = format!("%{v} = load <16 x i8>, ptr %{buf}, align 1");
    let from = "store i64 0, ptr ";
    source.get(init.offset..)?.strip_prefix(from)?;
    Some([Edit { at: init.offset, len: from.len(), replacement: "store i64 15, ptr ".into() }, Edit::new(source, insert.offset, &original, read)?])
}

#[cfg(test)]
mod tests {
    use super::super::tests::rewritten;

    const PACK: &str = r#"define internal <16 x i8> @pack(ptr %0) {
Entry:
  %1 = alloca [16 x i8], align 1
  %2 = alloca i64, align 8
  %3 = alloca <16 x i8>, align 16
  call void @llvm.memcpy.p0.p0.i64(ptr align 1 %1, ptr align 1 %0, i64 16, i1 false)
  store i64 0, ptr %2, align 8
  br label %Loop
Loop:
  %4 = load i64, ptr %2, align 8
  %5 = getelementptr inbounds [1 x i8], ptr %1, i64 %4
  %6 = load i8, ptr %5, align 1
  %7 = load <16 x i8>, ptr %3, align 16
  %8 = insertelement <16 x i8> %7, i8 %6, i64 %4
  store <16 x i8> %8, ptr %3, align 16
  %9 = icmp eq i64 %4, 15
  br i1 %9, label %Exit, label %Next
Exit:
  %10 = load <16 x i8>, ptr %3, align 16
  ret <16 x i8> %10
Next:
  %11 = add nuw i64 %4, 1
  store i64 %11, ptr %2, align 8
  br label %Loop
}
"#;

    #[test]
    fn one_unaligned_load_fills_all_lanes() {
        let out = rewritten(PACK);
        assert!(out.contains("store i64 15, ptr %2, align 8"));
        assert!(out.contains("%8 = load <16 x i8>, ptr %1, align 1"));
        assert!(!out.contains("insertelement"));
    }

    #[test]
    fn preserve_partial_fills_escapes_other_entries_and_observable_accesses() {
        for input in [
            PACK.replace("store i64 0", "store i64 1"),
            PACK.replace("%4, 15", "%4, 14"),
            PACK.replace("%4, 1\n", "%4, 2\n"),
            PACK.replace("load i8", "load volatile i8"),
            PACK.replace("store <16", "store volatile <16"),
            PACK.replace("ptr %1, i64 %4", "ptr %0, i64 %4"),
            PACK.replace("  ret <16 x i8> %10", "  ret <16 x i8> %7"),
            PACK.replace("  ret ", "  call void @escape(ptr %2)\n  ret "),
            PACK.replace("Exit:\n", "Other:\n  br label %Loop\nExit:\n"),
            PACK.replace("Next:\n", "Next:\n  call void @side_effect()\n"),
        ] {
            assert_ne!(input, PACK);
            assert_eq!(rewritten(&input), input);
        }
    }
}
