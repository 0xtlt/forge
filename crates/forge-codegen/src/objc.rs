//! Objects that an Objective-C function returns to the function that takes
//! them.
//!
//! A method returns an object it does not own, so it puts the object in the
//! autorelease pool, and its caller retains it. The runtime leaves both out
//! when it sees that the caller takes the object right after the call: it
//! reads the code at the return address (x86-64: `mov rdi, rax` and the call;
//! arm64: `mov x29, x29`), or compares the return addresses of the two calls.
//! With anything else between them the program is as correct, but slower, and
//! the object lives until the pool ends.

use forge_ir::{Block, Function, Inst, InstData, ModuleDecls, ValueDef};
use smallvec::SmallVec;

use crate::{Edit, Loc, PReg, PRegSet, RegClass};

/// The widest [`RegClass::Vector`] value, in spill-slot units.
const MAX_VECTOR_UNITS: u32 = 8;

/// Whether the runtime function `name` takes the object of the call before it.
pub fn takes_returned_object(name: &str) -> bool {
    name.starts_with("objc_")
        && matches!(name, "objc_retainAutoreleasedReturnValue" | "objc_claimAutoreleasedReturnValue" | "objc_unsafeClaimAutoreleasedReturnValue")
}

/// `f` with the calls that take a returned object right after the call that
/// returns it, or `None` if they are already: the arithmetic that an
/// optimization put between the two goes after both.
///
/// Only instructions that are [pure](InstData::is_pure) move. The call that
/// takes the object can run its `-dealloc`
/// (`objc_unsafeClaimAutoreleasedReturnValue` releases it), which sees every
/// store and fence before the call and changes what a load after it reads. With
/// one of these between the two calls, the object waits for the pool.
pub fn takers_first(f: &Function, decls: &ModuleDecls) -> Option<Function> {
    let mut moves: Vec<(Block, usize, usize)> = Vec::new();
    let mut edges = None;
    for &b in &f.layout {
        let insts = f.block_insts(b);
        for (k, &taker) in insts.iter().enumerate() {
            let InstData::Call { callee, args } = *f.inst(taker) else { continue };
            let &[object] = f.list(args) else { continue };
            let ValueDef::Result(call, _) = f.value_def(f.resolve(object)) else { continue };
            if !is_call(f, call) || crate::legalize::func_id_libcall(callee).is_some() || !takes_returned_object(&decls.func(callee).name) {
                continue;
            }
            let first = match insts[..k].iter().rposition(|&i| is_call(f, i)) {
                Some(before) if insts[before] == call => before + 1,
                None if edges.get_or_insert_with(|| only_edges(f))[b.index()] == Some(call) => 0,
                _ => continue,
            };
            // (The call of an `invoke` stays at the end of its block.)
            if first < k && insts[first..k].iter().all(|&i| f.inst(i).is_pure()) && f.invoking_call(b) != Some(taker) {
                moves.push((b, first, k));
            }
        }
    }
    if moves.is_empty() {
        return None;
    }
    let mut g = f.clone();
    for (b, first, k) in moves {
        g.blocks[b.index()].insts[first..=k].rotate_right(1);
    }
    Some(g)
}

fn is_call(f: &Function, inst: Inst) -> bool {
    matches!(f.inst(inst), InstData::Call { .. } | InstData::CallIndirect { .. })
}

/// The call of each block that comes right after it and after nothing else:
/// the normal edge of the call's `invoke` leads there.
fn only_edges(f: &Function) -> Vec<Option<Inst>> {
    let mut calls = vec![None; f.blocks.len()];
    let mut ways = vec![0u32; f.blocks.len()];
    for &p in &f.layout {
        for s in f.successors(p) {
            ways[s.index()] += 1;
        }
        if let &[.., call, last] = f.block_insts(p)
            && let InstData::Invoke { normal, .. } = f.inst(last)
        {
            calls[normal.block.index()] = Some(call);
        }
    }
    for (call, &n) in calls.iter_mut().zip(&ways) {
        if n != 1 {
            *call = None;
        }
    }
    calls
}

/// What [`join_calls`] needs to know of an instruction.
pub enum Step {
    /// A copy, `(destination, source)`.
    Copy(PReg, PReg),
    /// A call: the registers it reads and those it may write, and whether it
    /// [`takes_returned_object`].
    Call { used: PRegSet, clobbers: PRegSet, takes: bool },
    /// The end of a block: a jump.
    Goto(u32),
    /// The end of a block whose last call is an `invoke`: its normal edge.
    Invoke(u32),
    Other,
}

/// A block of machine code: its label and instructions, from the first to the
/// one after the last.
pub struct CodeBlock {
    pub id: u32,
    pub start: u32,
    pub end: u32,
}

/// Puts each call that takes a returned object right after the call that
/// returns it: the allocator's `edits` that are between the two, and have
/// nothing to do with either, go after the second.
///
/// The two can be in different blocks, when the first is an `invoke`. Nothing
/// moves when the second is one: what is after the call of an `invoke` is not
/// done on its unwind edge, where a spilled value can be needed too.
/// `successors` gives the targets of the last instruction of a block. The first
/// block is the function's entry.
pub fn join_calls(
    edits: &mut Vec<Edit>,
    blocks: &[CodeBlock],
    step: impl Fn(u32) -> Step,
    mut successors: impl FnMut(u32, &mut SmallVec<[u32; 4]>),
) {
    let labels = blocks.iter().map(|b| b.id as usize + 1).max().unwrap_or(0);
    // Where each label is, and how many ways lead to it.
    let mut at: Vec<Option<&CodeBlock>> = vec![None; labels];
    let mut ways = vec![0u32; labels];
    let mut targets = SmallVec::new();
    if let Some(entry) = blocks.first() {
        ways[entry.id as usize] += 1;
    }
    for b in blocks.iter().filter(|b| b.end > b.start) {
        at[b.id as usize] = Some(b);
        targets.clear();
        successors(b.end - 1, &mut targets);
        for &t in &targets {
            ways[t as usize] += 1;
        }
    }
    let mut between = Between::default();
    for block in blocks {
        for call in block.start..block.end {
            if !matches!(step(call), Step::Call { .. }) {
                continue;
            }
            between.copies.clear();
            between.gaps.clear();
            let (mut i, mut end, mut first) = (call + 1, block.end, call + 1);
            while i < end {
                match step(i) {
                    Step::Copy(d, s) => between.copies.push((d, s)),
                    Step::Call { used, clobbers, takes: true } => {
                        let ends = (i + 1..end).map(&step).find(|s| !matches!(s, Step::Copy(..) | Step::Other));
                        if !matches!(ends, Some(Step::Invoke(_))) {
                            between.gaps.push((first, i));
                            between.sink(edits, i, used, clobbers);
                        }
                        break;
                    }
                    Step::Goto(label) | Step::Invoke(label) if between.gaps.len() < MAX_JUMPS && ways[label as usize] == 1 => {
                        let Some(next) = at[label as usize] else { break };
                        between.gaps.push((first, i));
                        (i, end, first) = (next.start, next.end, next.start);
                        continue;
                    }
                    _ => break,
                }
                i += 1;
            }
        }
    }
}

/// Blocks between an `invoke` and the code after it: its edge and the rest.
const MAX_JUMPS: usize = 4;

/// The code between two calls.
#[derive(Default)]
struct Between {
    /// First and last instruction of each part.
    gaps: Vec<(u32, u32)>,
    copies: Vec<(PReg, PReg)>,
}

impl Between {
    /// Moves the edits of the gaps to the one after `taker`, if they commute
    /// with what stays and with `taker`, which reads `used` and may write
    /// `clobbers`.
    fn sink(&self, edits: &mut Vec<Edit>, taker: u32, used: PRegSet, clobbers: PRegSet) {
        let (mut read, mut written) = (used, clobbers);
        for &(d, s) in &self.copies {
            written.insert(d);
            read.insert(s);
        }
        // The slots of the edits that stay, and the first unit after each.
        let mut slots: Vec<(u32, u32)> = Vec::new();
        let units = |e: &Edit, s: u32| (s, s + if e.class == RegClass::Vector { MAX_VECTOR_UNITS } else { 1 });
        // From the last one, so each moves over those that stay after it.
        let mut moved = Vec::new();
        for &(first, last) in self.gaps.iter().rev() {
            let lo = edits.partition_point(|e| e.gap < first);
            for k in (lo..edits.partition_point(|e| e.gap <= last)).rev() {
                let e = edits[k];
                let apart = |s: u32| {
                    let (start, end) = units(&e, s);
                    slots.iter().all(|&(a, b)| end <= a || b <= start)
                };
                let from = match e.from {
                    Loc::Reg(r) => !written.contains(r),
                    Loc::Stack(s) => apart(s),
                    Loc::Remat(_) => true,
                    _ => false,
                };
                let to = match e.to {
                    Loc::Reg(r) => !written.contains(r) && !read.contains(r),
                    Loc::Stack(s) => apart(s),
                    _ => false,
                };
                if from && to {
                    moved.push(Edit { gap: taker + 1, ..edits.remove(k) });
                    continue;
                }
                for (loc, set) in [(e.from, &mut read), (e.to, &mut written)] {
                    match loc {
                        Loc::Reg(r) | Loc::RematBase(_, Some(r)) => set.insert(r),
                        Loc::Stack(s) => slots.push(units(&e, s)),
                        _ => {}
                    }
                }
            }
        }
        let k = edits.partition_point(|e| e.gap <= taker);
        edits.splice(k..k, moved.into_iter().rev());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const R: [PReg; 4] = [PReg(0), PReg(1), PReg(20), PReg(21)];

    /// What `takers_first` makes of `@f`, or `None`.
    fn first(text: &str) -> Option<String> {
        let decls = "unwind\ndecl @msg(i64) -> i64 import\ndecl @objc_claimAutoreleasedReturnValue(i64) -> i64 import\n\
                     decl @objc_unsafeClaimAutoreleasedReturnValue(i64) -> i64 import\ndecl @objc_retain(i64) -> i64 import\n";
        let m = forge_ir::parse::parse_module(&format!("{decls}{text}")).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let g = takers_first(f, &m.decls)?;
        forge_ir::verify::verify_function(&g, Some(&m.decls)).unwrap();
        Some(forge_ir::print::function_to_string(&g, Some(&m.decls)))
    }

    /// The lines of `text` that have each of `words`, in this order.
    #[track_caller]
    fn assert_order(text: &str, words: &[&str]) {
        let lines: Vec<&str> = text.lines().collect();
        let at: Vec<usize> = words.iter().map(|w| lines.iter().position(|l| l.contains(w)).unwrap_or_else(|| panic!("{w}:\n{text}"))).collect();
        assert!(at.is_sorted(), "{words:?}:\n{text}");
    }

    #[test]
    fn arithmetic_goes_after_the_call_that_takes_the_object() {
        let body = |between: &str, taker: &str| {
            format!(
                "func @f(i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64):\n  v2 = call @msg(v0)\n{between}  v4 = call @{taker}(v2)\n  v5 = iadd v4, v3\n  return v5\n}}\n"
            )
        };
        let claim = "objc_claimAutoreleasedReturnValue";
        let moved = first(&body("  v3 = bxor v0, v1\n", claim)).unwrap();
        assert_order(&moved, &["@msg", claim, "bxor", "iadd", "return"]);
        // There already, not such a call, or a call between the two.
        assert_eq!(first(&body("", claim).replace("v4, v3", "v4, v1")), None);
        assert_eq!(first(&body("  v3 = bxor v0, v1\n", "objc_retain")), None);
        assert_eq!(first(&body("  v3 = call @msg(v1)\n", claim)), None);
    }

    #[test]
    fn arithmetic_after_an_invoke_goes_after_the_call_too() {
        let claim = "objc_claimAutoreleasedReturnValue";
        let body = |pad: &str| {
            format!(
                "func @f(i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64):\n  v2 = call @msg(v0)\n  invoke block1, unwind block2\n\
                 block1:\n  v3 = bxor v0, v1\n  v4 = call @{claim}(v2)\n  v5 = iadd v4, v3\n  return v5\n\
                 block2:\n  v6 = landingpad\n{pad}}}\n"
            )
        };
        let moved = first(&body("  return v6\n")).unwrap();
        assert_order(&moved, &["block1", claim, "bxor", "iadd"]);
    }

    /// The call can run `-dealloc`, which sees the memory that the function
    /// wrote before it, and writes what the function reads after it.
    #[test]
    fn memory_and_traps_stay_before_the_call_that_takes_the_object() {
        let body = |taker: &str, between: &str| {
            format!(
                "func @f(i64, i64) -> i64 export {{\n  ss0 = slot 8 align 8\nblock0(v0: i64, v1: i64):\n  v2 = call @msg(v0)\n{between}  v3 = call @{taker}(v2)\n  return v1\n}}\n"
            )
        };
        let sum = "  v10 = iadd v0, v1\n";
        for taker in ["objc_unsafeClaimAutoreleasedReturnValue", "objc_claimAutoreleasedReturnValue"] {
            for impure in [
                "  store v1, v0\n",
                "  store volatile v1, v0\n",
                "  v4 = load.i64 v0\n",
                "  v4 = load.i64 volatile v0\n",
                "  fence seqcst\n",
                "  fence acquire\n",
                "  v4 = atomic_load.i64 relaxed v0\n",
                "  atomic_store release v1, v0\n",
                "  v4 = atomic_rmw.i64 add relaxed v0, v1\n",
                "  v4 = atomic_cas.i64 seqcst v0, v1, v1\n",
                "  memcpy v0, v1, v1\n",
                "  memset v0, v1, v1\n",
                "  v4 = sdiv v0, v1\n",
                "  v4 = urem v0, v1\n",
                "  lifetime_end ss0\n",
            ] {
                for between in [impure.to_string(), format!("{sum}{impure}"), format!("{impure}{sum}")] {
                    assert_eq!(first(&body(taker, &between)), None, "{between}");
                }
            }
            // Values and registers: the call goes over all of them.
            let moved = first(&body(taker, &format!("{sum}  v11 = iconst.i64 7\n  v12 = imul v10, v11\n  v13 = stack_addr ss0\n  v14 = icmp eq v12, v13\n  v15 = select v14, v0, v1\n"))).unwrap();
            assert_order(&moved, &["@msg", taker, "iadd", "imul", "stack_addr", "icmp", "select", "return"]);
        }
    }

    /// The call that takes the object is an `invoke`: it stays the last one
    /// of its block.
    #[test]
    fn the_call_of_an_invoke_stays_at_the_end() {
        let body = |end: &str| {
            format!(
                "func @f(i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64):\n  v2 = call @msg(v0)\n  v3 = bxor v0, v1\n  v4 = call @objc_unsafeClaimAutoreleasedReturnValue(v2)\n{end}}}\n"
            )
        };
        assert_eq!(first(&body("  invoke block1, unwind block2\nblock1:\n  return v3\nblock2:\n  v5 = landingpad\n  return v3\n")), None);
        assert!(first(&body("  jump block1\nblock1:\n  return v3\n")).is_some());
    }

    fn edit(gap: u32, from: Loc, to: Loc) -> Edit {
        Edit { gap, from, to, class: RegClass::Int }
    }

    /// Calls write `r0` and `r1`, and the taking one reads `r1`.
    fn call(takes: bool) -> Step {
        let clobbers = PRegSet::EMPTY.with(R[0]).with(R[1]);
        Step::Call { used: if takes { PRegSet::EMPTY.with(R[1]) } else { PRegSet::EMPTY }, clobbers, takes }
    }

    /// `call; copy r1 = r0; taker; return`.
    fn joined(mut edits: Vec<Edit>) -> Vec<Edit> {
        let step = |i| match i {
            1 | 3 => call(i == 3),
            2 => Step::Copy(R[1], R[0]),
            _ => Step::Other,
        };
        join_calls(&mut edits, &[CodeBlock { id: 0, start: 0, end: 5 }], step, |_, _| ());
        assert!(edits.is_sorted_by_key(|e| e.gap));
        edits
    }

    #[test]
    fn what_has_nothing_to_do_with_the_object_goes_after_both_calls() {
        use Loc::*;
        let spill = |gap| edit(gap, Reg(R[2]), Stack(0));
        let reload = |gap| edit(gap, Stack(1), Reg(R[2]));
        let (argument, later) = (edit(1, Stack(7), Reg(R[0])), edit(4, Reg(R[0]), Reg(R[3])));
        // In their order, before what the gap has.
        assert_eq!(joined(vec![argument, spill(2), reload(3), later]), [argument, spill(4), reload(4), later]);
        // A value of the call, and what depends on such an edit.
        let result = edit(2, Reg(R[0]), Reg(R[3]));
        let its_spill = edit(3, Reg(R[3]), Stack(4));
        assert_eq!(joined(vec![result, its_spill, spill(3)]), [result, edit(4, Reg(R[3]), Stack(4)), spill(4)]);
        let argument = edit(3, Reg(R[3]), Reg(R[1]));
        assert_eq!(joined(vec![result, argument]), [result, argument]);
        assert_eq!(joined(vec![edit(2, Reg(R[2]), Reg(R[3])), argument]), [edit(2, Reg(R[2]), Reg(R[3])), argument]);
        // A vector's slot takes several units.
        let vector = Edit { class: RegClass::Vector, ..edit(3, Stack(0), Reg(R[1])) };
        assert_eq!(joined(vec![edit(2, Reg(R[2]), Stack(1)), vector]), [edit(2, Reg(R[2]), Stack(1)), vector]);
    }

    /// Code that only the normal edge of an `invoke` leads to does not spill
    /// what its landing pad reloads.
    #[test]
    fn a_spill_stays_before_the_call_of_an_invoke() {
        let spill = edit(3, Loc::Reg(R[2]), Loc::Stack(0));
        // `call; copy r1 = r0; taker; [copy;] end`.
        let joined = |copies: u32, end: fn() -> Step| {
            let mut edits = vec![spill];
            let last = 4 + copies;
            let step = |i| match i {
                1 | 3 => call(i == 3),
                2 => Step::Copy(R[1], R[0]),
                i if i == last => end(),
                i if i > 3 && i < last => Step::Copy(R[3], R[0]),
                _ => Step::Other,
            };
            let blocks = [(0, 0, last + 1), (1, last + 1, last + 2), (2, last + 2, last + 3)].map(|(id, start, end)| CodeBlock { id, start, end });
            join_calls(&mut edits, &blocks, step, |i, out| if i == last { out.extend([1, 2]) });
            edits
        };
        for copies in [0, 1] {
            assert_eq!(joined(copies, || Step::Invoke(1)), [spill]);
            assert_eq!(joined(copies, || Step::Goto(1)), [Edit { gap: 4, ..spill }]);
            assert_eq!(joined(copies, || call(false)), [Edit { gap: 4, ..spill }]);
        }
    }

    /// The call is an `invoke`, whose normal edge has a block, and then the
    /// taking call. `ways`: how many jumps lead to that one's block.
    #[test]
    fn the_normal_edge_of_an_invoke_is_followed() {
        let spill = |gap| edit(gap, Loc::Reg(R[2]), Loc::Stack(0));
        let blocks = [(0, 0, 2), (2, 2, 4), (3, 4, 5), (1, 5, 8)].map(|(id, start, end)| CodeBlock { id, start, end });
        let step = |i| match i {
            0 | 6 => call(i == 6),
            1 => Step::Invoke(2),
            2 | 5 => Step::Copy(R[1], R[0]),
            3 => Step::Goto(1),
            _ => Step::Other,
        };
        for (pad_returns, expected) in [(false, [spill(0), spill(7), spill(7)]), (true, [spill(0), spill(3), spill(5)])] {
            let mut edits = vec![spill(0), spill(3), spill(5)];
            join_calls(&mut edits, &blocks, step, |last, out| match last {
                1 => out.extend([2, 3]),
                3 => out.push(1),
                4 if pad_returns => out.push(1),
                _ => {}
            });
            assert_eq!(edits, expected);
        }
    }
}
