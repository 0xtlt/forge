//! Aggressive dead code elimination.
//!
//! Marks live everything reachable (through operands, and from block params
//! to the matching incoming branch arguments) from the roots: instructions
//! with side effects and the non-argument operands of terminators. Removes
//! every unmarked instruction and every unmarked block param (with its
//! branch arguments), which also deletes dead block-param cycles such as
//! unused loop-carried values. Linear time.
//!
//! A call of libc's `memcmp`, `bcmp` or `strlen` whose result nothing uses
//! is no root: they only read. (`slice.binary_search_by(|x| if key <
//! x.start { Greater } else if key > x.end { Less } else { Equal })` only
//! asks whether the answer is `Greater` inside its loop: for keys that
//! compare as bytes, the second `memcmp` is left with no reader.)

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::*;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    dce_with(f, Some(cx.decls))
}

pub fn dce(f: &mut Function) -> bool {
    dce_with(f, None)
}

/// A call that only reads memory and returns: removable when its result is
/// unused. Not the call an `invoke` belongs to (none of these unwinds, but
/// the terminator must keep its call).
fn reader_call(f: &Function, decls: Option<&ModuleDecls>, b: Block, i: Inst) -> bool {
    let (Some(decls), InstData::Call { callee, .. }) = (decls, f.inst(i)) else { return false };
    let d = decls.func(*callee);
    d.linkage == Linkage::Import
        && matches!(d.name.as_str(), "memcmp" | "bcmp" | "strlen")
        && !decls.may_unwind(*callee)
        && !matches!(f.block_insts(b), [.., c, t] if *c == i && matches!(f.inst(*t), InstData::Invoke { .. }))
}

#[derive(Default)]
struct DceScratch {
    arg_heads: Vec<usize>,
    arg_lists: Vec<(ValueList, usize)>,
    live_val: Vec<u64>,
    live_inst: Vec<u64>,
    work: Vec<Value>,
}

thread_local! {
    static DCE_SCRATCH: std::cell::RefCell<DceScratch> = std::cell::RefCell::new(DceScratch::default());
}

fn recycle_scratch(sc: DceScratch) {
    if sc.arg_heads.capacity() <= 1 << 16 && sc.arg_lists.capacity() <= 1 << 16 && sc.live_val.capacity() <= 1 << 16 && sc.live_inst.capacity() <= 1 << 16 && sc.work.capacity() <= 1 << 16 {
        let _ = DCE_SCRATCH.try_with(|s| *s.borrow_mut() = sc);
    }
}

#[inline]
fn reset_bits(v: &mut Vec<u64>, n: usize) {
    v.clear();
    v.resize(n.div_ceil(64), 0);
}

#[inline]
fn insert_bit(v: &mut [u64], i: usize) -> bool {
    let (w, b) = (i / 64, 1u64 << (i % 64));
    let was = v[w] & b != 0;
    v[w] |= b;
    !was
}

#[inline]
fn has_bit(v: &[u64], i: usize) -> bool {
    v[i / 64] & (1u64 << (i % 64)) != 0
}

fn dce_with(f: &mut Function, decls: Option<&ModuleDecls>) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    if f.layout.len() == 1 && matches!(f.block_insts(entry), [t] if f.inst(*t).is_terminator()) {
        return false;
    }
    let mut sc = DCE_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    // For marking a live parameter, only the incoming argument lists matter.
    // Each head is a one-based index so that zero denotes an empty chain.
    sc.arg_heads.clear();
    sc.arg_lists.clear();
    reset_bits(&mut sc.live_val, f.values.len());
    reset_bits(&mut sc.live_inst, f.insts.len());
    sc.work.clear();

    macro_rules! mark {
        ($v:expr) => {{
            let v = $v;
            if insert_bit(&mut sc.live_val, v.index()) {
                sc.work.push(v);
            }
        }};
    }

    macro_rules! mark_inst_args {
        ($i:expr) => {{
            match *f.inst($i) {
                InstData::Iconst { .. }
                | InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::StackAddr { .. }
                | InstData::SymbolAddr { .. }
                | InstData::TlsAddr { .. }
                | InstData::Trap { .. }
                | InstData::LandingPad
                | InstData::Fence { .. }
                | InstData::VariadicStart => {}
                InstData::Unary { arg, .. }
                | InstData::Load { addr: arg, .. }
                | InstData::AtomicLoad { addr: arg, .. }
                | InstData::Splat { arg, .. } => mark!(arg),
                InstData::Binary { args: [a, b2], .. }
                | InstData::Icmp { args: [a, b2], .. }
                | InstData::Fcmp { args: [a, b2], .. }
                | InstData::Overflow { args: [a, b2], .. }
                | InstData::Store { value: a, addr: b2, .. }
                | InstData::AtomicStore { value: a, addr: b2, .. } => {
                    mark!(a);
                    mark!(b2);
                }
                InstData::Select { cond, args: [a, b2] } => {
                    mark!(cond);
                    mark!(a);
                    mark!(b2);
                }
                InstData::Call { args, .. } => {
                    for &a in f.list(args) {
                        mark!(a);
                    }
                }
                _ => f.for_each_arg($i, |a| mark!(a)),
            }
        }};
    }

    macro_rules! record_dest {
        ($dest:expr) => {{
            let dest = $dest;
            if !dest.args.is_empty() {
                if sc.arg_heads.is_empty() {
                    sc.arg_heads.resize(f.blocks.len(), 0);
                }
                let head = &mut sc.arg_heads[dest.block.index()];
                sc.arg_lists.push((dest.args, *head));
                *head = sc.arg_lists.len();
            }
        }};
    }

    let mut num_insts = 0usize;
    let mut live_inst_count = 0usize;
    let mut has_overflow = false;
    let mut has_params = false;
    for &b in &f.layout {
        let block = &f.blocks[b.index()];
        num_insts += block.insts.len();
        has_params |= b != entry && !block.params.is_empty();
        let Some((&last, body)) = block.insts.split_last() else { continue };
        for &i in body {
            match *f.inst(i) {
                InstData::Iconst { .. }
                | InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::Binary { .. }
                | InstData::Unary { .. }
                | InstData::Icmp { .. }
                | InstData::Fcmp { .. }
                | InstData::Select { .. }
                | InstData::StackAddr { .. }
                | InstData::SymbolAddr { .. }
                | InstData::TlsAddr { .. } => {}
                InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE) => {}
                InstData::Overflow { .. } => has_overflow = true,
                ref d if d.is_removable_if_unused() => {}
                _ => {
                    if !reader_call(f, decls, b, i) {
                        if insert_bit(&mut sc.live_inst, i.index()) {
                            live_inst_count += 1;
                        }
                        mark_inst_args!(i);
                    }
                }
            }
        }
        let ld = f.inst(last);
        match *ld {
            InstData::Jump { dest } => {
                if insert_bit(&mut sc.live_inst, last.index()) {
                    live_inst_count += 1;
                }
                record_dest!(dest);
            }
            InstData::Brif { cond, then_dest, else_dest } => {
                if insert_bit(&mut sc.live_inst, last.index()) {
                    live_inst_count += 1;
                }
                record_dest!(then_dest);
                record_dest!(else_dest);
                mark!(cond);
            }
            InstData::Invoke { normal, unwind, .. } => {
                if insert_bit(&mut sc.live_inst, last.index()) {
                    live_inst_count += 1;
                }
                record_dest!(normal);
                record_dest!(unwind);
            }
            InstData::Switch { arg, table } => {
                if insert_bit(&mut sc.live_inst, last.index()) {
                    live_inst_count += 1;
                }
                let sw = &f.switches[table.index()];
                for &(_, bc) in &sw.cases {
                    record_dest!(bc);
                }
                record_dest!(sw.default);
                mark!(arg);
            }
            InstData::Return { args } => {
                if insert_bit(&mut sc.live_inst, last.index()) {
                    live_inst_count += 1;
                }
                for &v in f.list(args) {
                    mark!(v);
                }
            }
            InstData::Trap { .. } => {
                if insert_bit(&mut sc.live_inst, last.index()) {
                    live_inst_count += 1;
                }
            }
            _ => {
                if ld.is_removable_if_unused() {
                    has_overflow |= matches!(ld, InstData::Overflow { .. });
                } else if !reader_call(f, decls, b, last) {
                    if insert_bit(&mut sc.live_inst, last.index()) {
                        live_inst_count += 1;
                    }
                    mark_inst_args!(last);
                }
            }
        }
    }
    while let Some(v) = sc.work.pop() {
        match f.values[v.index()].def {
            ValueDef::Result(i, _) => {
                if insert_bit(&mut sc.live_inst, i.index()) {
                    live_inst_count += 1;
                    mark_inst_args!(i);
                }
            }
            ValueDef::Param(b, idx) => {
                let mut cursor = sc.arg_heads.get(b.index()).copied().unwrap_or(0);
                while cursor != 0 {
                    let (args, next) = sc.arg_lists[cursor - 1];
                    if let Some(&a) = f.list(args).get(idx as usize) {
                        mark!(a);
                    }
                    cursor = next;
                }
            }
            ValueDef::Alias(t) => mark!(t),
        }
    }

    // All marked instructions are placed (a root or the definition of a
    // live operand), and each placed instruction occurs exactly once.
    let remove_insts = live_inst_count != num_insts;
    if !remove_insts && !has_overflow && !has_params {
        recycle_scratch(sc);
        return false;
    }

    // Only a parameter deletion needs the terminators and edge indices.
    // The sweep changes arguments but keeps every terminator and destination.
    let mut incoming = None;
    let mut changed = false;
    let mut replaced = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        if remove_insts {
            let insts = &mut f.blocks[b.index()].insts;
            let n = insts.len();
            insts.retain(|i| has_bit(&sc.live_inst, i.index()));
            changed |= insts.len() != n;
        }
        // Overflow ops whose flag is dead become plain arithmetic.
        if has_overflow {
            for k in 0..f.blocks[b.index()].insts.len() {
                let i = f.blocks[b.index()].insts[k];
                if let InstData::Overflow { op, args } = *f.inst(i)
                    && !has_bit(&sc.live_val, f.result(i, 1).index())
                {
                    let bop = match op {
                        OverflowOp::Uadd | OverflowOp::Sadd => BinaryOp::Iadd,
                        OverflowOp::Usub | OverflowOp::Ssub => BinaryOp::Isub,
                        OverflowOp::Umul | OverflowOp::Smul => BinaryOp::Imul,
                    };
                    let r0 = f.result(i, 0);
                    let (ni, nv) = make1(f, InstData::Binary { op: bop, args }, f.value_type(r0));
                    f.replace_uses(r0, nv);
                    f.blocks[b.index()].insts[k] = ni;
                    replaced = true;
                }
            }
        }
        if b != entry {
            let params = &f.blocks[b.index()].params;
            if params.iter().any(|p| !has_bit(&sc.live_val, p.index())) {
                let keep: SmallVec<[bool; 8]> = params.iter().map(|p| has_bit(&sc.live_val, p.index())).collect();
                let edges = incoming.get_or_insert_with(|| incoming_edges(f));
                remove_block_params(f, b, &keep, &edges[b.index()]);
                changed = true;
            }
        }
    }
    recycle_scratch(sc);
    if replaced {
        resolve_aliases(f);
    }
    changed | replaced
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_ir::parse::parse_module;
    use forge_ir::verify::verify_function;

    #[test]
    fn removes_dead_loop_parameter_cycle() {
        let mut m = parse_module(r#"
func @f(i64, i8, i64) -> i64 export {
block0(v0: i64, v1: i8, v2: i64):
  v3 = iconst.i64 1
  jump block1(v0, v3)
block1(v4: i64, v5: i64):
  v6 = iadd v4, v3
  v7 = iadd v5, v3
  brif v1, block1(v6, v7), block2(v6)
block2(v8: i64):
  return v8
}
"#).unwrap();
        let f = m.bodies[0].as_mut().unwrap();
        let [entry, header, exit] = *f.layout else { unreachable!() };
        verify_function(f, Some(&m.decls)).unwrap();
        assert!(dce(f));
        assert_eq!(f.block_params(entry).len(), 3);
        assert_eq!(f.block_params(header).len(), 1);
        assert_eq!(f.block_params(exit).len(), 1);
        assert_eq!(f.block_insts(header).len(), 2);
        assert_eq!(edge(f, f.terminator(header).unwrap(), 0).args.len(), 1);
        assert!(!dce(f));
        verify_function(f, Some(&m.decls)).unwrap();
    }

    #[test]
    fn simplifies_overflow_when_all_instructions_are_live() {
        let mut m = parse_module(r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2, v3 = uadd_overflow v0, v1
  return v2
}
"#).unwrap();
        let f = m.bodies[0].as_mut().unwrap();
        let b = f.layout[0];
        assert!(dce(f));
        assert!(matches!(f.inst(f.block_insts(b)[0]), InstData::Binary { op: BinaryOp::Iadd, .. }));
        assert!(find_aliased_operand(f).is_none());
        assert!(!dce(f));
        verify_function(f, Some(&m.decls)).unwrap();
    }
}
