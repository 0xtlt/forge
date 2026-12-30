//! Linear searches of constant tables become switches.
//!
//! ```text
//! h(i):  brif (i < 6), b, out
//! b:     k = load [table + 2 * i]          (a constant table: 33 7 35 9 61 2)
//!        brif (x == k), found, next        =>   switch x, out
//! found: s = load [table + 2 * i + 2]             [33: join(7), 35: join(9), 61: join(2)]
//!        jump join(s)
//! next:  jump h(i + 2)
//! ```
//! Generated lexers keep the characters a state accepts in such tables, and
//! `[..].contains(&x)` on constants is one too. The loop runs here, once:
//! everything in it but the searched value must come out constant, trip after
//! trip, until it ends. What is left is the list of the values it compares
//! `x` with and where each match leaves the loop (the first match of a value
//! wins, as in a switch). The block a match goes to is evaluated as well when
//! it only computes constants, such as the other half of the entry.

use forge_ir::analysis::Loop;
use forge_ir::*;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::{PassCtx, devirt, fold, util};

/// Most comparisons turned into cases. (A sparse switch is a binary search:
/// its size is what has a limit.)
const MAX_CASES: usize = 128;
/// Fewer are cheaper unrolled.
const MIN_CASES: usize = 3;
/// Most instructions and blocks evaluated per loop.
const MAX_STEPS: usize = 8192;
/// Blocks of the loops looked at.
const MAX_BLOCKS: usize = 6;
/// Blocks followed after a match.
const MAX_FOLLOWED: usize = 3;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Val {
    Bits(u128),
    Address(DataId, i64),
    /// Not a constant, and defined outside the loop.
    Outer(Value),
    /// `x == k` (or `x != k`) with `x` defined outside the loop.
    Test { eq: bool, x: Value, k: u64 },
}

type Args = SmallVec<[Val; 4]>;

struct Plan {
    /// The one edge into the loop.
    entry: (Inst, u32),
    key: Value,
    cases: Vec<(u64, Block, Args)>,
    default: (Block, Args),
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if f.opt_size != OptSize::None || !util::may_have_loops(f) {
        return false;
    }
    let plans = {
        let ana = util::analyses_loops(f);
        let li = ana.li();
        let data = devirt::DataReader::new(cx.decls);
        let mut edges = None;
        let mut plans: Vec<Plan> = Vec::new();
        for (n, l) in li.loops.iter().enumerate() {
            if l.blocks.len() > MAX_BLOCKS || li.loops.iter().any(|o| o.parent == Some(n as u32)) {
                continue;
            }
            let edges = edges.get_or_insert_with(|| util::incoming_edges(f));
            plans.extend(plan(f, &data, l, &li.loops, edges));
        }
        plans
    };
    if plans.is_empty() {
        return false;
    }
    for p in plans {
        rewrite(f, p);
    }
    util::remove_unreachable_blocks(f);
    true
}

struct Eval<'a> {
    f: &'a Function,
    data: &'a devirt::DataReader<'a>,
    env: FxHashMap<Value, Val>,
    steps: usize,
}

impl Eval<'_> {
    fn get(&mut self, v: Value) -> Val {
        let v = self.f.resolve(v);
        if let Some(&x) = self.env.get(&v) {
            return x;
        }
        let x = match self.f.value_inst_data(v) {
            Some(&InstData::SymbolAddr { sym: Symbol::Data(id), offset }) => Val::Address(id, offset.into()),
            _ => util::iconst_of(self.f, v).map_or(Val::Outer(v), |(_, n)| Val::Bits(n)),
        };
        self.env.insert(v, x);
        x
    }

    fn bits(&mut self, v: Value) -> Option<u128> {
        if let Val::Bits(n) = self.get(v) { Some(n) } else { None }
    }

    /// What an edge passes, if it can be made in front of the loop.
    fn args(&mut self, bc: BlockCall) -> Option<Args> {
        let f = self.f;
        let can = |v: &Val| match *v {
            Val::Address(_, off) => i32::try_from(off).is_ok(),
            Val::Test { .. } => false,
            _ => true,
        };
        f.list(bc.args).iter().map(|&a| Some(self.get(a)).filter(can)).collect()
    }

    fn enter(&mut self, b: Block, args: &Args) {
        for (&p, &a) in self.f.block_params(b).iter().zip(args) {
            self.env.insert(p, a);
        }
    }

    /// Evaluates the instructions of `b` before its terminator.
    fn body(&mut self, b: Block) -> Option<()> {
        let f = self.f;
        let (_, body) = f.block_insts(b).split_last()?;
        // (And one for the block: not every way around the loop has others.)
        self.steps += 1;
        for &i in body {
            self.steps += 1;
            if f.num_results(i) != 1 {
                return None;
            }
            let r = f.first_result(i);
            let v = self.inst(*f.inst(i), f.value_type(r))?;
            self.env.insert(r, v);
        }
        Some(())
    }

    fn inst(&mut self, d: InstData, ty: Type) -> Option<Val> {
        use Val::*;
        if !ty.is_int() || ty.bits() > 64 {
            return None;
        }
        Some(match d {
            InstData::Iconst { .. } => Bits(util::inst_const_bits(&d)?.1),
            InstData::SymbolAddr { sym: Symbol::Data(id), offset } => Address(id, offset.into()),
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => self.get(arg),
            InstData::Unary { op, arg, .. } => {
                let x = self.bits(arg)?;
                Bits(fold::unary(op, self.f.value_type(arg), ty, x)?)
            }
            InstData::Binary { op, args: [a, b] } => match (self.get(a), self.get(b)) {
                (Bits(x), Bits(y)) => Bits(fold::binary(op, ty, x, y)?),
                (Address(id, off), Bits(n)) | (Bits(n), Address(id, off)) if op == BinaryOp::Iadd && ty == Type::I64 => {
                    Address(id, off.checked_add(n as i64)?)
                }
                _ => return None,
            },
            InstData::Icmp { cc, args: [a, b] } => {
                let cty = self.f.value_type(a);
                if !cty.is_int() || cty.bits() > 64 {
                    return None;
                }
                match (self.get(a), self.get(b)) {
                    (Bits(x), Bits(y)) => Bits(fold::icmp(cc, cty, x, y).into()),
                    (Outer(x), Bits(k)) | (Bits(k), Outer(x)) if matches!(cc, IntCC::Eq | IntCC::Ne) => {
                        Test { eq: cc == IntCC::Eq, x, k: util::mask(cty, k) as u64 }
                    }
                    _ => return None,
                }
            }
            InstData::Select { cond, args: [a, b] } => {
                let c = self.bits(cond)?;
                self.get(if c != 0 { a } else { b })
            }
            InstData::Load { flags, addr, offset, .. } if !flags.contains(MemFlags::VOLATILE) => {
                let Address(id, off) = self.get(addr) else { return None };
                match self.data.read_slot(self.f.ptr_32, id, off.checked_add(offset.into())?, ty)? {
                    devirt::Slot::Bits(n) => Bits(n),
                    devirt::Slot::Addr(Symbol::Data(id), off) => Address(id, off.into()),
                    devirt::Slot::Addr(..) => return None,
                }
            }
            _ => return None,
        })
    }
}

/// For the blocks that define the values of `def_block`, the other blocks
/// that use them.
fn uses_across(f: &Function, def_block: &FxHashMap<Value, Block>) -> FxHashMap<Block, FxHashSet<Block>> {
    let mut users: FxHashMap<Block, FxHashSet<Block>> = FxHashMap::default();
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |v| {
                if let Some(&d) = def_block.get(&f.resolve(v))
                    && d != b
                {
                    users.entry(d).or_default().insert(b);
                }
            });
        }
    }
    users
}

fn plan(f: &Function, data: &devirt::DataReader, l: &Loop, loops: &[Loop], edges: &util::IncomingEdges) -> Option<Plan> {
    let h = l.header;
    let inside = |b: Block| l.blocks.contains(&b);
    // (The terminators of the loop's own blocks are its back edges.)
    let own: SmallVec<[Inst; 8]> = l.blocks.iter().filter_map(|&b| f.terminator(b)).collect();
    let mut entries = edges[h.index()].iter().filter(|(t, _)| !own.contains(t));
    let (&entry, None) = (entries.next()?, entries.next()) else { return None };
    if matches!(f.inst(entry.0), InstData::Invoke { .. }) {
        return None;
    }
    let mut e = Eval { f, data, env: FxHashMap::default(), steps: 0 };
    let first = e.args(util::edge(f, entry.0, entry.1 as usize))?;
    e.enter(h, &first);

    let mut key = None;
    // (value, edge out of the loop, the values it passes), and the state of
    // the loop then, for the blocks after it.
    let mut found: Vec<(u64, BlockCall, FxHashMap<Value, Val>)> = Vec::new();
    let mut seen: FxHashSet<u64> = FxHashSet::default();
    let mut b = h;
    let default = loop {
        e.body(b)?;
        let next = match *f.inst(f.terminator(b)?) {
            InstData::Jump { dest } => dest,
            InstData::Brif { cond, then_dest, else_dest } => match e.get(cond) {
                Val::Bits(c) => if c != 0 { then_dest } else { else_dest },
                Val::Test { eq, x, k } => {
                    if *key.get_or_insert(x) != x {
                        return None;
                    }
                    let (hit, miss) = if eq { (then_dest, else_dest) } else { (else_dest, then_dest) };
                    if inside(hit.block) {
                        return None;
                    }
                    if seen.insert(k) {
                        if found.len() == MAX_CASES {
                            return None;
                        }
                        found.push((k, hit, e.env.clone()));
                    }
                    miss
                }
                _ => return None,
            },
            _ => return None,
        };
        let args = e.args(next)?;
        if !inside(next.block) {
            break (next.block, args);
        }
        // (A loop that is no search stops at its first trip.)
        if e.steps > MAX_STEPS || (next.block == h && found.is_empty()) {
            return None;
        }
        e.enter(next.block, &args);
        b = next.block;
    };
    let key = key?;
    if found.len() < MIN_CASES {
        return None;
    }

    // Values used outside their block, by the blocks of interest.
    let mut def_block: FxHashMap<Value, Block> = FxHashMap::default();
    let mut define = |b: Block| {
        for &p in f.block_params(b) {
            def_block.insert(p, b);
        }
        for &i in f.block_insts(b) {
            def_block.extend(f.inst_results(i).map(|r| (r, b)));
        }
    };
    let mut after: Vec<Block> = Vec::new();
    for (_, bc, _) in &found {
        let mut t = bc.block;
        for _ in 0..MAX_FOLLOWED {
            if inside(t) {
                break;
            }
            // (Another match may have come by already, from further up: this
            // one gets further down.)
            if !after.contains(&t) {
                after.push(t);
            }
            let Some(&InstData::Jump { dest }) = f.terminator(t).map(|t| f.inst(t)) else { break };
            t = dest.block;
        }
    }
    l.blocks.iter().chain(&after).for_each(|&b| define(b));
    let users = uses_across(f, &def_block);

    let mut passed: FxHashSet<Block> = FxHashSet::default();
    let mut kept: FxHashSet<Block> = FxHashSet::from_iter([default.0]);
    let mut cases = Vec::with_capacity(found.len());
    for (k, bc, env) in found {
        e.env = env;
        let (mut to, mut args) = (bc.block, e.args(bc)?);
        for _ in 0..MAX_FOLLOWED {
            // A block whose values others use has to stay on the way there,
            // and so does the header of another loop, which would get a
            // second way in.
            if inside(to) || to == default.0 || users.contains_key(&to) || loops.iter().any(|o| o.header == to) {
                break;
            }
            let Some(&InstData::Jump { dest }) = f.terminator(to).map(|t| f.inst(t)) else { break };
            let before = e.env.clone();
            e.enter(to, &args);
            let next = e.body(to).and_then(|()| e.args(dest));
            let Some(next) = next else {
                e.env = before;
                break;
            };
            passed.insert(to);
            (to, args) = (dest.block, next);
        }
        if inside(to) {
            return None;
        }
        kept.insert(to);
        cases.push((k, to, args));
    }
    // What the loop computes may be used after it only by blocks that go
    // with it: those passed over, that nothing else enters.
    let goes = |b: &Block| {
        passed.contains(b)
            && !kept.contains(b)
            && edges[b.index()].iter().all(|(t, _)| own.contains(t))
    };
    let used_after = l.blocks.iter().filter_map(|b| users.get(b)).flatten();
    if !used_after.filter(|&&u| !inside(u)).all(goes) {
        return None;
    }
    Some(Plan { entry, key, cases, default })
}

fn rewrite(f: &mut Function, p: Plan) {
    let s = f.create_block();
    let to = util::edge(f, p.entry.0, p.entry.1 as usize).block;
    let at = f.layout.iter().position(|&b| b == to).expect("the loop is in the layout");
    f.layout.insert(at, s);
    f.blocks[s.index()].cold = f.blocks[to.index()].cold;

    let mut made: FxHashMap<(Type, u128), Value> = FxHashMap::default();
    let mut insts = Vec::new();
    let mut call = |f: &mut Function, block: Block, args: &Args| {
        let vals: SmallVec<[Value; 4]> = (args.iter().enumerate())
            .map(|(n, a)| {
                let ty = f.value_type(f.block_params(block)[n]);
                let (i, v) = match *a {
                    Val::Outer(v) => return v,
                    Val::Bits(n) => {
                        if let Some(&v) = made.get(&(ty, n)) {
                            return v;
                        }
                        let c = util::make_const(f, ty, n).expect("an integer constant");
                        made.insert((ty, n), c.1);
                        c
                    }
                    Val::Address(id, off) => util::make1(f, InstData::SymbolAddr { sym: Symbol::Data(id), offset: off as i32 }, ty),
                    Val::Test { .. } => unreachable!("not passed on"),
                };
                insts.push(i);
                v
            })
            .collect();
        BlockCall { block, args: f.make_list(&vals) }
    };
    let cases = p.cases.iter().map(|(k, b, args)| (*k, call(f, *b, args))).collect();
    let default = call(f, p.default.0, &p.default.1);
    let table = f.create_switch(SwitchData { cases, default });
    insts.push(f.make_inst(InstData::Switch { arg: p.key, table }, &[]));
    f.blocks[s.index()].insts = insts;
    let args = f.make_list(&[]);
    *util::edge_mut(f, p.entry.0, p.entry.1 as usize) = BlockCall { block: s, args };
}
