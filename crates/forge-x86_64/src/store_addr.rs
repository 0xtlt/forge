//! A word read in one block and written in the next is addressed twice.
//!
//! ```text
//! block1:                                  block1:
//!   x = ishl k, 3                            x = ishl k, 3
//!   a = iadd table, x                        a = iadd table, x
//!   old = load.i64 a                         old = load.i64 a
//!   new = icmp eq old, unset                 new = icmp eq old, unset
//!   brif new, block2, block3           =>    brif new, block2, block3
//! block2:                                  block2:
//!   store t, a                               x2 = ishl k, 3
//!                                            a2 = iadd table, x2
//!                                            store t, a2
//! ```
//! Lowering folds a sum into the accesses of its own block, as
//! `[table + k*8]`. One use in another block kept `a` in a register from the
//! read to the write, and that `lea` was the only reason for it where `table`
//! and `k` are read later too. The sum is computed again next to the store,
//! which then folds it: `cmp [table + k*8], -1` and `mov [table + k*8], t`.
//!
//! No access moves, and both still happen under the same conditions: only
//! how the second address is spelled changes. It is done for one load and one
//! store with nothing but arithmetic and other plain accesses in between (no
//! call, barrier, atomic or volatile access), and where no operand has to
//! live longer for it.
//!
//! The address of a stack slot is left alone. It folds into the access as
//! `[rsp + slot + k*8 + disp]`, and where the slot is comes with the layout
//! of the frame, long after the displacement was found to fit in 32 bits.

use forge_ir::*;
use smallvec::SmallVec;

/// Instructions read to find out whether an operand stays live.
const MAX_LIVE_SEARCH: usize = 512;

/// `nonnull` markers looked through for one value. Code that never runs may
/// hold a cycle of them.
const MAX_MARKERS: usize = 64;

/// `base + (index << shift) + disp`. `shift` is the amount in the IR, or none
/// for a plain sum.
#[derive(Clone, Copy)]
struct Address {
    base: Value,
    index: Value,
    shift: Option<Value>,
    disp: i32,
}

struct Scan<'f> {
    f: &'f Function,
    /// Uses by instructions whose own results are used.
    uses: Vec<u32>,
    /// The block of each instruction, but for those that compute nothing used.
    home: Vec<Block>,
    /// Edges into each block, and where the last of them is from.
    edges: Vec<(u32, Block)>,
}

/// The operands of `v` if it is a 64-bit sum.
fn sum(f: &Function, v: Value) -> Option<(Inst, [Value; 2])> {
    let d = f.value_inst(v)?;
    match *f.inst(d) {
        InstData::Binary { op: BinaryOp::Iadd, args } if f.value_type(f.first_result(d)) == Type::I64 => Some((d, args.map(|x| f.resolve(x)))),
        _ => None,
    }
}

/// `v` behind its `nonnull` markers, which share its register, or `None`
/// behind more than [`MAX_MARKERS`].
fn unmarked(f: &Function, v: Value) -> Option<Value> {
    let mut v = f.resolve(v);
    for _ in 0..=MAX_MARKERS {
        let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) else { return Some(v) };
        v = f.resolve(arg);
    }
    None
}

/// The blocks that the entry leads to.
fn reachable(f: &Function) -> Vec<bool> {
    let mut seen = vec![false; f.blocks.len()];
    let mut todo: Vec<Block> = f.entry_block().into_iter().collect();
    while let Some(b) = todo.pop() {
        if !std::mem::replace(&mut seen[b.index()], true)
            && let Some(t) = f.terminator(b)
        {
            f.for_each_dest(t, |d| todo.push(d.block));
        }
    }
    seen
}

fn constant(f: &Function, v: Value) -> Option<i64> {
    match f.value_inst_data(v) {
        Some(&InstData::Iconst { imm, .. }) => Some(imm),
        _ => None,
    }
}

/// A load or store of one general or floating-point register.
fn scalar(f: &Function, d: &InstData) -> Option<Value> {
    let (ty, flags, addr) = match *d {
        InstData::Load { ty, flags, addr, .. } => (ty, flags, addr),
        InstData::Store { value, flags, addr, .. } => (f.value_type(value), flags, addr),
        _ => return None,
    };
    (!ty.is_vector() && ty.bits() <= 64 && !flags.contains(MemFlags::VOLATILE)).then(|| f.resolve(addr))
}

/// `d` only computes, or is a plain access.
fn plain(d: &InstData) -> bool {
    match d {
        InstData::Load { flags, .. } | InstData::Store { flags, .. } => !flags.contains(MemFlags::VOLATILE),
        d => d.is_pure(),
    }
}

impl Scan<'_> {
    /// How the store `i` of `b` can spell its address itself.
    fn plan(&self, b: Block, i: Inst) -> Option<Address> {
        let f = self.f;
        let InstData::Store { offset, .. } = *f.inst(i) else { return None };
        let a = scalar(f, f.inst(i))?;
        let (mut def, mut args) = sum(f, a)?;
        let from = self.home[def.index()];
        if from == b || (1, from) != self.edges[b.index()] || self.uses[a.index()] != 2 {
            return None;
        }
        // The other use: a load in the block before, with nothing but plain
        // instructions from there to the store.
        let insts = f.block_insts(from);
        let (&last, body) = insts.split_last()?;
        if !matches!(f.inst(last), InstData::Jump { .. } | InstData::Brif { .. }) {
            return None;
        }
        let read = body
            .iter()
            .rev()
            .take_while(|&&x| x != def && plain(f.inst(x)))
            .any(|&x| matches!(f.inst(x), InstData::Load { .. }) && scalar(f, f.inst(x)) == Some(a));
        if !read {
            return None;
        }
        // A constant behind the sum joins the displacement.
        let mut disp = offset;
        if let Some((t, c)) = match args {
            [t, k] | [k, t] if let Some(c) = constant(f, k) => Some((t, c)),
            _ => None,
        } {
            disp = disp.checked_add(i32::try_from(c).ok()?)?;
            (def, args) = sum(f, t)?;
            if self.uses[t.index()] != 1 || self.home[def.index()] != from {
                return None;
            }
        }
        let [x, y] = args;
        let word = |v: Value| f.value_type(v) == Type::I64 && constant(f, v).is_none();
        if !word(x) || !word(y) {
            return None;
        }
        let scaled = |v: Value| match f.value_inst_data(v) {
            Some(&InstData::Binary { op: BinaryOp::Ishl, args: [index, by] }) => {
                let index = f.resolve(index);
                (matches!(constant(f, by), Some(1..=3)) && word(index)).then(|| (index, f.resolve(by)))
            }
            _ => None,
        };
        for (base, v) in [(x, y), (y, x)] {
            if let Some((index, by)) = scaled(v)
                && self.stays(base, b, i)
                && self.stays(index, b, i)
            {
                return Some(Address { base, index, shift: Some(by), disp });
            }
        }
        (self.stays(x, b, i) && self.stays(y, b, i)).then_some(Address { base: x, index: y, shift: None, disp })
    }

    /// `v` is in a register at the store `at` of `b` for a later use, whatever
    /// the address of the store is. The address of a stack slot never is: it
    /// would join the displacement, which may then be too large. The address
    /// of a symbol or a thread-local is computed where it is used, and would
    /// be once more.
    fn stays(&self, v: Value, b: Block, at: Inst) -> bool {
        let f = self.f;
        let Some(v) = unmarked(f, v) else { return false };
        let home = match f.value_def(v) {
            ValueDef::Param(b, _) => b,
            ValueDef::Result(d, _) => match *f.inst(d) {
                InstData::StackAddr { .. } | InstData::SymbolAddr { .. } | InstData::TlsAddr { .. } => return false,
                _ => self.home[d.index()],
            },
            ValueDef::Alias(_) => return false,
        };
        let reads = |i: Inst| {
            if self.home[i.index()] == Block::INVALID || matches!(f.inst(i), InstData::Unary { op: UnaryOp::NonNull, .. }) {
                return false;
            }
            let mut found = false;
            f.for_each_arg(i, |x| found |= unmarked(f, x) == Some(v));
            found
        };
        // From the store on, then the blocks below, up to the next time `v`
        // is computed.
        let mut left = MAX_LIVE_SEARCH;
        let mut seen: SmallVec<[Block; 16]> = SmallVec::from_slice(&[b]);
        let mut next = 0;
        while let Some(&x) = seen.get(next) {
            next += 1;
            let insts = f.block_insts(x);
            let start = if x == b { insts.iter().position(|&i| i == at).unwrap_or(insts.len()) } else { 0 };
            for &i in &insts[start..] {
                if left == 0 {
                    return false;
                }
                left -= 1;
                if reads(i) {
                    return true;
                }
            }
            let Some(t) = f.terminator(x) else { return false };
            f.for_each_dest(t, |d| {
                if d.block != home && !seen.contains(&d.block) {
                    seen.push(d.block);
                }
            });
        }
        false
    }
}

/// `f` with the stores that can address a word the block before read without
/// its address, or `None` when there is none.
pub(crate) fn readdress(f: &Function) -> Option<Function> {
    // Cheap test first: a store through a sum that its block does not compute.
    let through_sum = |insts: &[Inst], at: usize| match *f.inst(insts[at]) {
        // Its own sums are mostly right before it.
        InstData::Store { addr, .. } => sum(f, addr).is_some_and(|(d, _)| !insts[..at].iter().rev().any(|&i| i == d)),
        _ => false,
    };
    let candidate = |insts: &[Inst]| (0..insts.len()).any(|at| through_sum(insts, at));
    if !f.layout.iter().any(|&b| candidate(f.block_insts(b))) {
        return None;
    }
    let mut s = Scan {
        f,
        uses: vec![0; f.values.len()],
        home: vec![Block::INVALID; f.insts.len()],
        edges: vec![(0, Block::INVALID); f.blocks.len()],
    };
    for (b, i) in f.layout_insts() {
        s.home[i.index()] = b;
        f.for_each_arg(i, |v| s.uses[f.resolve(v).index()] += 1);
        f.for_each_dest(i, |d| {
            let e = &mut s.edges[d.block.index()];
            *e = (e.0 + 1, b);
        });
    }
    // What nothing reads is not emitted: the sums `rebase` leaves behind.
    for &b in f.layout.iter().rev() {
        for &i in f.block_insts(b).iter().rev() {
            if f.inst(i).is_pure() && f.inst_results(i).all(|r| s.uses[r.index()] == 0) {
                s.home[i.index()] = Block::INVALID;
                f.for_each_arg(i, |v| s.uses[f.resolve(v).index()] -= 1);
            }
        }
    }
    let runs = reachable(f);
    let mut plans: Vec<(Block, Inst, Address)> = Vec::new();
    for &b in &f.layout {
        if !runs[b.index()] || s.edges[b.index()].0 != 1 {
            continue;
        }
        for &i in f.block_insts(b).iter().take_while(|&&i| plain(f.inst(i))) {
            if let Some(address) = s.plan(b, i) {
                plans.push((b, i, address));
            }
        }
    }
    if plans.is_empty() {
        return None;
    }
    let mut g = f.clone();
    for (b, i, Address { base, index, shift, disp }) in plans {
        let mut new: SmallVec<[Inst; 2]> = SmallVec::new();
        let mut add = |op: BinaryOp, args: [Value; 2]| {
            let d = g.make_inst(InstData::Binary { op, args }, &[Type::I64]);
            g.copy_loc(i, d);
            new.push(d);
            g.first_result(d)
        };
        let index = shift.map_or(index, |by| add(BinaryOp::Ishl, [index, by]));
        let a = add(BinaryOp::Iadd, [base, index]);
        let InstData::Store { ref mut addr, ref mut offset, .. } = g.insts[i.index()] else { unreachable!() };
        (*addr, *offset) = (a, disp);
        let insts = &mut g.blocks[b.index()].insts;
        let at = insts.iter().position(|&x| x == i).expect("the store is in its block");
        insts.splice(at..at, new);
    }
    Some(g)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first visit of `k` in a table of marks, and the mark it gets.
    const MARK: &str = r#"
decl @g(i64) import
func @f(i64, i64, i64) -> i64 export {
block0(table: i64, k: i64, t: i64):
  unset = iconst.i64 -1
  by = iconst.i64 3
  x = ishl k, by
  a = iadd table, x
  old = load.i64 a
  new = icmp eq old, unset
  brif new, block1, block2
block1:
  store t, a
  jump block2
block2:
  r = bxor k, t
  last = load.i64 table
  s = iadd r, last
  return s
}"#;

    fn with(src: &str, from: &str, to: &str) -> String {
        assert!(src.contains(from), "{from}\n{src}");
        src.replace(from, to)
    }

    fn readdressed(src: &str) -> Option<String> {
        let m = forge_ir::parse::parse_module(src).unwrap_or_else(|e| panic!("{e:?}\n{src}"));
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e:?}\n{src}"));
        let (id, f) = m.defined_funcs().next().unwrap();
        let g = readdress(f)?;
        let mut after = m.clone();
        after.bodies[id.index()] = Some(Box::new(g));
        forge_ir::verify::verify_module(&after).unwrap_or_else(|e| panic!("{e:?}\n{src}"));
        // Nothing else to do, and nothing done twice.
        let g = after.bodies[id.index()].as_ref().unwrap();
        assert!(readdress(g).is_none(), "{src}");
        Some(forge_ir::print::function_to_string(g, Some(&m.decls)))
    }

    /// The instructions of block1, where the store is.
    fn store_block(src: &str) -> Vec<String> {
        let text = readdressed(src).unwrap_or_else(|| panic!("left alone:\n{src}"));
        let block = text.split("block1:\n").nth(1).unwrap().split("block2").next().unwrap().to_string();
        block.lines().map(|l| l.trim().to_string()).collect()
    }

    #[track_caller]
    fn refused(src: &str) {
        if let Some(text) = readdressed(src) {
            panic!("{src}\n{text}");
        }
    }

    #[test]
    fn the_store_computes_its_own_address() {
        for by in 1..=3 {
            let block = store_block(&with(MARK, "by = iconst.i64 3", &format!("by = iconst.i64 {by}")));
            assert!(block[0].contains("= ishl") && block[1].contains("= iadd") && block[2].starts_with("store"), "{block:?}");
        }
        // The operands of the sum the other way around.
        let block = store_block(&with(MARK, "iadd table, x", "iadd x, table"));
        assert!(block[0].contains("= ishl") && block[1].contains("= iadd") && block[2].starts_with("store"), "{block:?}");
        // No shift: one sum.
        let block = store_block(&with(MARK, "iadd table, x", "iadd table, k"));
        assert!(block[0].contains("= iadd") && block[1].starts_with("store"), "{block:?}");
        // The second way out of the branch, and no branch at all.
        assert!(readdressed(&with(MARK, "brif new, block1, block2", "brif new, block2, block1")).is_some());
        assert!(readdressed(&with(MARK, "brif new, block1, block2", "jump block1")).is_some());
        // The index is only kept as the value of the store.
        assert!(readdressed(&with(&with(MARK, "store t, a", "store k, a"), "bxor k, t", "bxor t, t")).is_some());
        // A shifted index that stays instead of the index.
        let block = store_block(&with(MARK, "bxor k, t", "bxor x, t"));
        assert!(block[0].contains("= iadd") && block[1].starts_with("store"), "{block:?}");
    }

    #[test]
    fn displacements_up_to_the_last_that_fits() {
        let offset = |at: i64| with(MARK, "store t, a", &format!("store t, a{at:+}"));
        for at in [i64::from(i32::MIN), -8, 8, i64::from(i32::MAX)] {
            let block = store_block(&offset(at));
            assert!(block[2].ends_with(&format!("{at:+}")), "{block:?}");
        }
        // A constant behind the sum, added to the one of the store.
        let behind = |c: i64, at: i64| with(&offset(at), "a = iadd table, x", &format!("c = iconst.i64 {c}\n  a0 = iadd table, x\n  a = iadd a0, c"));
        for (c, at, sum) in [(16, 8, 24), (-16, 8, -8), (0x7fff_fff7, 8, 0x7fff_ffff), (-0x7fff_fff8, -8, -0x8000_0000)] {
            let block = store_block(&behind(c, at));
            assert!(block[2].ends_with(&format!("{sum:+}")), "{block:?}");
        }
        for (c, at) in [(0x7fff_fff8, 8), (-0x7fff_fff9, -8), (1 << 31, 8), (1 << 40, 8)] {
            refused(&behind(c, at));
        }
        // That sum is also read without the constant.
        refused(&with(&behind(16, 8), "old = load.i64 a", "old0 = load.i64 a0\n  old1 = load.i64 a\n  old = bxor old0, old1"));
    }

    #[test]
    fn other_indices_keep_one_address() {
        for by in [0, 4, 5, 63] {
            let src = with(MARK, "by = iconst.i64 3", &format!("by = iconst.i64 {by}"));
            refused(&src);
        }
        refused(&with(MARK, "x = ishl k, by", "x = ishl k, t"));
        refused(&with(MARK, "x = ishl k, by", "x = imul k, t"));
        // The shift wraps in 32 bits before the extension: the word that
        // stays is not the one that is scaled.
        let narrow = with(MARK, "x = ishl k, by", "low = trunc.i32 k\n  by32 = iconst.i32 3\n  x32 = ishl low, by32\n  x = uext.i64 x32");
        refused(&narrow);
        // An extended index is fine, if it is the one that stays.
        let wide = with(MARK, "x = ishl k, by", "low = trunc.i32 k\n  e = uext.i64 low\n  x = ishl e, by");
        refused(&wide);
        assert!(readdressed(&with(&wide, "bxor k, t", "bxor e, t")).is_some());
    }

    #[test]
    fn no_operand_lives_longer_for_it() {
        // Neither the index nor its multiple is read again.
        refused(&with(MARK, "bxor k, t", "bxor t, t"));
        // The table is not.
        refused(&with(MARK, "last = load.i64 table", "last = load.i64 t"));
        // Read before the store only.
        let before = with(&with(MARK, "bxor k, t", "bxor t, t"), "store t, a", "u = bxor k, t\n  store u, a");
        refused(&before);
        assert!(readdressed(&with(&before, "store u, a", "store u, a\n  store k, table")).is_some());
        // In a loop the next turn has another index, and the same table.
        let turns = r#"
func @f(i64, i64) -> i64 export {
block0(table: i64, n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  by = iconst.i64 3
  jump block3(zero)
block3(k: i64):
  x = ishl k, by
  a = iadd table, x
  old = load.i64 a
  brif old, block1, block2
block1:
  store n, a
  jump block2
block2:
  k2 = iadd k, one
  more = icmp ult k2, n
  brif more, block3(k2), block4
block4:
  return zero
}"#;
        assert!(readdressed(turns).is_some());
        refused(&with(turns, "k2 = iadd k, one", "k2 = load.i64 table"));
    }

    #[test]
    fn one_load_and_one_store_and_nothing_else() {
        // The address is read as a number, stored, or handed on.
        refused(&with(MARK, "bxor k, t", "bxor k, a").replace("jump block2", "return t"));
        refused(&with(MARK, "new = icmp eq old, unset", "new = icmp eq a, unset"));
        refused(&with(MARK, "store t, a", "store a, a"));
        // Another access through it, in either block or later.
        refused(&with(MARK, "new = icmp eq old, unset", "old2 = load.i64 a+8\n  both = bxor old, old2\n  new = icmp eq both, unset"));
        refused(&with(MARK, "store t, a", "store t, a\n  store k, a+8"));
        refused(&with(MARK, "last = load.i64 table", "last = load.i64 table\n  z = load.i64 a"));
        // Two stores, one in each arm.
        refused(&with(MARK, "brif new, block1, block2", "brif new, block1, block3\nblock3:\n  store k, a\n  jump block2"));
        // A store first, or no load there.
        refused(&with(MARK, "old = load.i64 a\n", "store k, a\n  old = load.i64 table\n"));
        // Further than the next block, and into a block with two ways in.
        refused(&with(MARK, "block1:\n", "block1:\n  brif k, block3, block2\nblock3:\n"));
        refused(&with(MARK, "brif new, block1, block2", "brif new, block1, block3\nblock3:\n  brif k, block1, block2"));
        refused(&with(MARK, "brif new, block1, block2", "brif new, block1, block1"));
        // The sum comes from a block further up.
        refused(&with(MARK, "old = load.i64 a", "jump block3\nblock3:\n  old = load.i64 a"));
    }

    #[test]
    fn plain_accesses_with_nothing_between_them() {
        for (from, to) in [
            ("old = load.i64 a", "old = load.i64 volatile a"),
            ("store t, a", "store volatile t, a"),
            ("old = load.i64 a", "old = atomic_load.i64 relaxed a"),
            ("old = load.i64 a", "old = atomic_load.i64 acquire a"),
            ("store t, a", "atomic_store relaxed t, a"),
            ("store t, a", "atomic_store release t, a"),
            ("old = load.i64 a", "old = load.i64 a\n  fence seqcst"),
            ("store t, a", "fence seqcst\n  store t, a"),
            ("old = load.i64 a", "old = load.i64 a\n  call @g(k)"),
            ("store t, a", "call @g(k)\n  store t, a"),
            ("old = load.i64 a", "old = load.i64 a\n  z = load.i64 volatile table"),
        ] {
            refused(&with(MARK, from, to));
        }
        // After the store, and before the load, they change nothing.
        assert!(readdressed(&with(MARK, "store t, a", "store t, a\n  call @g(k)")).is_some());
        assert!(readdressed(&with(MARK, "old = load.i64 a", "call @g(k)\n  old = load.i64 a")).is_some());
        // Other plain stores may be between them.
        assert!(readdressed(&with(MARK, "store t, a", "store k, table\n  store t, a")).is_some());
        // The edge of a call that unwinds, or of a switch.
        let invoke = with(MARK, "brif new, block1, block2", "call @g(k)\n  invoke block1, unwind block3\nblock3: cold\n  pad = landingpad\n  return t");
        refused(&format!("unwind{invoke}"));
        refused(&with(MARK, "brif new, block1, block2", "switch old, block2 [1: block1]"));
    }

    #[test]
    fn markers_and_dead_sums_are_no_uses() {
        // The table is read through its marker only, before and after.
        let marked = with(&with(MARK, "  unset =", "  safe = nonnull.i64 table\n  unset ="), "iadd table, x", "iadd safe, x");
        assert!(readdressed(&marked).is_some());
        assert!(readdressed(&with(&marked, "load.i64 table", "load.i64 safe")).is_some());
        // A marker that nothing reads does not keep its operand.
        refused(&with(&marked, "last = load.i64 table", "z = nonnull.i64 table\n  last = load.i64 t"));
        // Dead arithmetic on the address and on the index.
        assert!(readdressed(&with(MARK, "old = load.i64 a", "old = load.i64 a\n  z = iadd a, k\n  z2 = iadd z, k")).is_some());
        refused(&with(MARK, "r = bxor k, t", "z = bxor k, t\n  r = bxor t, t"));
    }

    #[test]
    fn symbols_and_slots() {
        let symbol = with(&with(MARK, "decl @g", "data @t local rodata align 1 = \"\\00\"\ndecl @g"), "by = iconst.i64 3", "by = iconst.i64 3\n  q = symbol_addr @t");
        refused(&with(&symbol, "iadd table, x", "iadd q, x").replace("last = load.i64 table", "last = load.i64 q"));
        // A slot is `[rsp + slot + ...]`, at whatever alignment, on either
        // side of the sum, scaled or not, and behind a marker.
        for align in [1, 8, 16, 32] {
            let src = with(MARK, "block0(", &format!("  ss0 = slot 64 align {align}\nblock0("));
            let slot = |sum: &str| with(&with(&src, "by = iconst.i64 3", "by = iconst.i64 3\n  q = stack_addr ss0\n  safe = nonnull.i64 q"), "iadd table, x", sum);
            for sum in ["iadd q, x", "iadd x, q", "iadd q, k", "iadd k, q", "iadd safe, x", "iadd k, safe"] {
                refused(&slot(sum));
                // ...also where the slot is read again later.
                refused(&with(&slot(sum), "last = load.i64 table", "last = load.i64 q"));
            }
        }
    }

    /// The slot joins a displacement that has no room left for it: where the
    /// frame puts it 16 bytes above rsp, `[rsp + 16 + k + 0x7fffffff]` is an
    /// address 4 GiB too low.
    #[test]
    fn a_slot_does_not_join_the_last_displacement() {
        let src = |slot: &str| {
            format!(
                "func @f(i64, i64) -> i64 export {{
  ss0 = slot 64 align 16
  ss1 = slot 64 align 16
block0(k: i64, t: i64):
  unset = iconst.i64 -1
  q = stack_addr {slot}
  a = iadd q, k
  old = load.i64 a
  new = icmp eq old, unset
  brif new, block1, block2
block1:
  store t, a+2147483647
  jump block2
block2:
  r = bxor k, t
  last = load.i64 q
  s = iadd r, last
  return s
}}"
            )
        };
        refused(&src("ss0"));
        refused(&src("ss1"));
        // The same from a register has the room.
        let heap = src("ss0").replace("q = stack_addr ss0", "q = load.i64 t");
        let block = store_block(&heap);
        assert!(block[0].contains("= iadd") && block[1].ends_with("+2147483647"), "{block:?}");
    }

    /// [`readdressed`] on a thread of its own, which has a minute.
    fn in_time(src: String) -> Option<String> {
        let (done, result) = std::sync::mpsc::channel();
        std::thread::spawn(move || done.send(readdressed(&src)));
        result.recv_timeout(std::time::Duration::from_secs(60)).expect("no end")
    }

    #[test]
    fn markers_that_go_around_in_code_that_never_runs() {
        // Each of two markers is the other one's operand, and the base (or
        // the index) of an address that would fit otherwise.
        for sum in ["iadd x, k", "iadd k, x", "iadd x, s", "iadd s, x"] {
            let src = format!(
                "func @f(i64, i64) -> i64 export {{
block0(k: i64, t: i64):
  unset = iconst.i64 -1
  by = iconst.i64 3
  return k
block1:
  x = nonnull.i64 y
  s = ishl k, by
  a = {sum}
  old = load.i64 a
  new = icmp eq old, unset
  brif new, block2, block3
block2:
  y = nonnull.i64 x
  store t, a
  jump block1
block3:
  last = load.i64 x
  r = iadd k, last
  return r
}}"
            );
            assert_eq!(in_time(src), None, "{sum}");
        }
        // The same address in a block that runs, next to such a cycle.
        let beside = with(MARK, "  return s\n", "  return s\nblock3:\n  p = nonnull.i64 q\n  jump block4\nblock4:\n  q = nonnull.i64 p\n  jump block3\n");
        assert!(in_time(beside).is_some());
    }

    #[test]
    fn a_long_chain_of_markers_is_followed_up_to_its_limit() {
        let chain = |n: usize| {
            let mut markers = String::from("  m0 = nonnull.i64 table\n");
            for k in 1..n {
                markers += &format!("  m{k} = nonnull.i64 m{}\n", k - 1);
            }
            let src = with(MARK, "  unset =", &format!("{markers}  unset ="));
            with(&src, "iadd table, x", &format!("iadd m{}, x", n - 1))
        };
        assert!(readdressed(&chain(1)).is_some());
        assert!(readdressed(&chain(MAX_MARKERS)).is_some());
        refused(&chain(MAX_MARKERS + 1));
    }

    #[test]
    fn code_that_never_runs_is_left_as_it_is() {
        let never = MARK.replace("block0(table: i64, k: i64, t: i64):\n", "block0(table: i64, k: i64, t: i64):\n  return k\nblock3:\n");
        refused(&never);
    }

    /// What the two accesses become: one address each, no `lea` for either.
    #[test]
    fn both_accesses_take_a_scaled_index() {
        use crate::inst::{AMode, AluOp, MInst};
        for (ty, by) in [("i8", 0), ("i16", 1), ("i32", 2), ("i64", 3)] {
            for at in [0, 8, -8, 4096] {
                let src = with(MARK, "by = iconst.i64 3", &format!("by = iconst.i64 {by}\n  v = KEEP")).replace("load.i64 a", &format!("load.{ty} a{at:+}"));
                let src = with(&with(&src, "unset = iconst.i64", &format!("unset = iconst.{ty}")), "store t, a", &format!("store v, a{at:+}"));
                let src = src.replace("v = KEEP", &if ty == "i64" { "v = iadd t, t".into() } else { format!("v = trunc.{ty} t") });
                let src = if by == 0 { src.replace("iadd table, x", "iadd table, k") } else { src };
                let m = forge_ir::parse::parse_module(&src).unwrap_or_else(|e| panic!("{e:?}\n{src}"));
                let (_, f) = m.defined_funcs().next().unwrap();
                let lower = |f: &Function| {
                    let mut c = crate::lower::LowerCtx::default();
                    crate::lower::Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
                    c.insts.clone()
                };
                let sums = |code: &[MInst]| code.iter().filter(|i| matches!(i, MInst::Lea { .. } | MInst::Alu { op: AluOp::Add, .. })).count();
                let code = lower(&readdress(f).unwrap());
                assert!(!code.iter().any(|i| matches!(i, MInst::Lea { .. })), "{code:?}");
                assert_eq!(sums(&lower(f)), sums(&code) + 1, "{src}");
                let modes: Vec<AMode> = code
                    .iter()
                    .filter_map(|i| match *i {
                        MInst::CmpMemImm { mem, .. } | MInst::Store { mem, .. } => Some(mem),
                        _ => None,
                    })
                    .collect();
                let [AMode::Index { base: b1, index: i1, shift: s1, disp: d1 }, AMode::Index { base: b2, index: i2, shift: s2, disp: d2 }] = modes[..] else {
                    panic!("{code:?}")
                };
                assert_eq!((b1, i1, s1, d1), (b2, i2, s2, d2), "{code:?}");
                assert_eq!((s1, d1), (by, at), "{code:?}");
            }
        }
    }
}
