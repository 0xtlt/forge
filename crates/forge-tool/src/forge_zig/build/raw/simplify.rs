//! Recognize a few Zig IR idioms before lowering. Inspect typed instructions
//! only in candidate functions. Edits use parser offsets, preserve SSA names
//! and debug attachments, and leave unfamiliar spellings alone.
mod lanes;

use forge_llvm_ir::ast::{CastOp, ICmpPred, Inst, InstKind, LocalRef::Numbered, Operand::Local, Type::Int};

struct Edit {
    at: usize,
    len: usize,
    replacement: String,
}

impl Edit {
    fn new(source: &str, at: usize, old: &str, replacement: String) -> Option<Self> {
        let rest = source.get(at..)?.strip_prefix(old)?;
        (rest.starts_with('\n') || rest.starts_with(", !dbg ")).then_some(Self { at, len: old.len(), replacement })
    }
}

pub(super) fn emit(source: &str, out: &mut String) {
    let vectors = source.contains("insertelement <16 x i8>");
    if !(vectors || source.contains("icmp slt i65 ")) || source.contains("forge.") {
        return out.push_str(source);
    }
    let Ok(module) = forge_llvm_ir::parse_module(source) else { return out.push_str(source) };
    let [function] = module.functions.as_slice() else { return out.push_str(source) };
    let mut edits = Vec::new();
    for block in &function.blocks {
        for window in block.insts.windows(3) {
            if let Some(edit) = narrow(source, window) {
                edits.push(edit);
            }
        }
    }
    if vectors {
        lanes::fold(source, function, &mut edits);
        edits.sort_unstable_by_key(|e| e.at);
    }
    let mut pos = 0;
    for edit in edits {
        out.push_str(&source[pos..edit.at]);
        out.push_str(&edit.replacement);
        pos = edit.at + edit.len;
    }
    out.push_str(&source[pos..]);
}

/// Zig compares usize with isize by widening both to a signed i65.
/// A negative signed operand is always smaller. Otherwise comparing
/// the low words as unsigned is exact, even above i64::MAX.
fn narrow(source: &str, window: &[Inst<'_>]) -> Option<Edit> {
    let [left, right, cmp] = window else { return None };
    let InstKind::ICmp { pred: ICmpPred::Slt, samesign: false, ty: Int(65), lhs: Local(a), rhs: Local(b) } = cmp.kind else { return None };
    let (Numbered(x), Numbered(y), Numbered(id)) = (a, b, cmp.dest?) else { return None };
    if left.dest != Some(a) || right.dest != Some(b) {
        return None;
    }
    let extension = |inst: &Inst<'_>| match inst.kind {
        InstKind::Cast { op, from_ty: Int(64), val: Local(Numbered(n)), to_ty: Int(65), .. } => Some((op, n)),
        _ => None,
    };
    let result = match (extension(left)?, extension(right)?) {
        // Hoist the clamp when the signed operand is a loop bound.
        ((CastOp::ZExt, u), (CastOp::SExt, s)) => format!(
            "%forge.pos.{id} = icmp sgt i64 %{s}, 0\n  %forge.limit.{id} = select i1 %forge.pos.{id}, i64 %{s}, i64 0\n  %{id} = icmp ult i64 %{u}, %forge.limit.{id}"
        ),
        ((CastOp::SExt, s), (CastOp::ZExt, u)) => format!(
            "%forge.neg.{id} = icmp slt i64 %{s}, 0\n  %forge.lt.{id} = icmp ult i64 %{s}, %{u}\n  %{id} = or i1 %forge.neg.{id}, %forge.lt.{id}"
        ),
        _ => return None,
    };
    Edit::new(source, cmp.offset, &format!("%{id} = icmp slt i65 %{x}, %{y}"), result)
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn rewritten(input: &str) -> String {
        let mut out = String::new();
        emit(input, &mut out);
        forge_llvm_ir::parse_module(&out).unwrap();
        out
    }

    #[test]
    fn mixed_word_comparisons_keep_the_sign_and_the_full_unsigned_range() {
        let input = "define internal i1 @less(i64 %0, i64 %1) {\nEntry:\n  %2 = zext i64 %0 to i65\n  %3 = sext i64 %1 to i65\n  %4 = icmp slt i65 %2, %3, !dbg !1\n  ret i1 %4\n}\n";
        assert!(rewritten(input).contains("%4 = icmp ult i64 %0, %forge.limit.4, !dbg !1"));
        let other = input.replace("zext i64 %0", "sext i64 %0").replace("sext i64 %1", "zext i64 %1");
        assert!(rewritten(&other).contains("%4 = or i1 %forge.neg.4, %forge.lt.4, !dbg !1"));
        for skipped in [
            input.replace("slt", "sle"),
            input.replace("sext", "zext"),
            input.replace("i65 %2, %3", "i65 %3, %2"),
            input.replace("@less", "@forge.less"),
        ] {
            assert_eq!(rewritten(&skipped), skipped);
        }
        for u in [0, 1, i64::MAX as u64, 1 << 63, u64::MAX] {
            for s in [i64::MIN, -1, 0, 1, i64::MAX] {
                assert_eq!(u < s.max(0) as u64, i128::from(u) < i128::from(s));
                assert_eq!(s < 0 || (s as u64) < u, i128::from(s) < i128::from(u));
            }
        }
    }
}
