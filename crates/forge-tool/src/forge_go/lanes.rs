//! Loops Forge writes as vector code itself: what one element becomes, as an
//! expression, and the Forge IR that computes it on whole vectors.
//!
//! [`Kernel::of`] reads the body of a loop [`super::codegen`] has matched
//! (one element at index `i` of each slice, no access beyond) into a graph of
//! lane operations. Two ways through the body become a choice between their
//! values. Every operation here computes on each lane the exact bits Go's
//! instruction computes on one element:
//!
//! * integer arithmetic wraps, comparisons are Go's;
//! * `+`, `-`, `*`, `/` and the square root of floats are the IEEE-754
//!   operations, rounded once, in the source's order of operands and never
//!   reassociated. Where Go fuses `x*y + z` (always on arm64, sometimes on
//!   amd64 from `GOAMD64=v3` on) so does the kernel, and the compiler drops
//!   the kernel if it fused another number of them in the end;
//! * comparisons of floats are false for a NaN, as Go's are. The builtin `min`
//!   and `max` are one instruction on arm64, with a vector form; on amd64 Go
//!   computes them in several, and they are declined.
//!
//! No operation mixes lanes but the last step of an integer minimum, maximum
//! or count, where the order does not matter: there are no float reductions.
//!
//! [`Kernel::emit`] writes the code: four vectors at a time, then one, and the
//! last elements as one vector that overlaps those before it. For a map that
//! one is read before anything is written. A count gives the elements it has
//! seen already no weight.

use std::collections::{BTreeSet, HashMap, HashSet};

use super::codegen::{Arch, Combine, Loop, Request, Slots, Start, Target, Ty, Value};

/// A node of the graph.
type N = usize;

/// The type of a lane: an integer, a float, or the result of a comparison,
/// as a mask of this many bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Lane {
    Int(u8),
    Float(u8),
    Mask(u8),
}

impl Lane {
    fn bits(self) -> u8 {
        match self {
            Lane::Int(b) | Lane::Float(b) | Lane::Mask(b) => b,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Op {
    /// Element `i` of the slice whose pointer is in this register.
    Elem(u8),
    /// An integer or a float argument register.
    Arg(u8),
    FloatArg(u8),
    Const(u64),
    /// What the loop has accumulated so far.
    Acc,
    /// An operation of Forge IR with the `v` of its vector form left out.
    Bin(&'static str),
    Un(&'static str),
    /// An explicit conversion to the type a float has: not fused across.
    Round,
    /// The builtin `min` (and `max`) of floats.
    FloatMin { max: bool },
    /// Shifts and a rotation by a constant less than the width.
    Shift(&'static str, u8),
    Rotate(u8),
    /// `x*y + z` rounded once; with `negate`, `z - x*y`.
    Fused { negate: bool },
    Cmp(&'static str),
    /// 1 where the mask is set, else 0: something to count.
    One,
    /// The first where the mask is set, else the second.
    Select,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Node {
    op: Op,
    args: Vec<N>,
    lane: Lane,
}

#[derive(Debug, Default)]
struct Graph {
    nodes: Vec<Node>,
    index: HashMap<Node, N>,
}

impl Graph {
    fn add(&mut self, op: Op, args: &[N], lane: Lane) -> N {
        let node = Node { op, args: args.to_vec(), lane };
        if let Some(&n) = self.index.get(&node) {
            return n;
        }
        self.nodes.push(node.clone());
        self.index.insert(node, self.nodes.len() - 1);
        self.nodes.len() - 1
    }

    /// Whether `n` or anything it is computed from satisfies `f`.
    fn any(&self, n: N, f: &dyn Fn(&Op) -> bool) -> bool {
        f(&self.nodes[n].op) || self.nodes[n].args.iter().any(|&a| self.any(a, f))
    }

    /// Whether `n` is the same for every element.
    fn invariant(&self, n: N) -> bool {
        !self.any(n, &|op| matches!(op, Op::Elem(_) | Op::Acc))
    }

    /// Whether `x` is one more than `y`, the accumulator.
    fn counts(&self, x: N, y: N) -> bool {
        let Node { op, args, .. } = &self.nodes[x];
        let of = |n: N| self.nodes[n].op;
        *op == Op::Bin("iadd") && of(y) == Op::Acc && args.contains(&y) && args.iter().any(|&a| of(a) == Op::Const(1))
    }

    /// The one choice that counting where `&&` or `||` of two conditions holds
    /// is, out of those it is compiled to.
    fn joined(&mut self, mask: N, x: N, y: N) -> Option<(N, N, N)> {
        let inner = |g: &Graph, n: N| match (g.nodes[n].op, g.nodes[n].args.as_slice()) {
            (Op::Select, &[m, p, q]) if (g.counts(p, q) || g.counts(q, p)) && g.nodes[m].lane == g.nodes[mask].lane => Some((m, p, q)),
            _ => None,
        };
        let lane = self.nodes[mask].lane;
        // Whether the inner choice is made where the mask is set.
        let (set, (m, p, q), other) = match (inner(self, x), inner(self, y)) {
            (Some((m, p, q)), Some((m2, p2, q2))) if (p, q) == (p2, q2) => {
                let not = self.add(Op::Un("bnot"), &[mask], lane);
                let here = self.add(Op::Bin("band"), &[mask, m], lane);
                let there = self.add(Op::Bin("band"), &[not, m2], lane);
                return Some((self.add(Op::Bin("bor"), &[here, there], lane), p, q));
            }
            (Some(choice), None) => (true, choice, y),
            (None, Some(choice)) => (false, choice, x),
            _ => return None,
        };
        let here = if set { mask } else { self.add(Op::Un("bnot"), &[mask], lane) };
        if other == q {
            return Some((self.add(Op::Bin("band"), &[here, m], lane), p, q));
        }
        let there = if set { self.add(Op::Un("bnot"), &[mask], lane) } else { mask };
        (other == p).then(|| (self.add(Op::Bin("bor"), &[there, m], lane), p, q))
    }

    /// `x` where `mask` is set, else `y`: a minimum or maximum of integers
    /// when it is one.
    fn select(&mut self, mask: N, x: N, y: N) -> Result<N, String> {
        if x == y {
            return Ok(x);
        }
        let (lane, other) = (self.nodes[x].lane, self.nodes[y].lane);
        if lane != other || matches!(lane, Lane::Mask(_)) {
            return Err("a choice of another type".into());
        }
        let Node { op, args, lane: Lane::Mask(width) } = &self.nodes[mask] else { return Err("a choice without a comparison".into()) };
        if let (Op::Cmp(cc @ ("slt" | "sle" | "ult" | "ule")), [a, b]) = (op, args.as_slice())
            && matches!(lane, Lane::Int(_))
            && self.nodes[*a].lane == lane
            && ((*a, *b) == (x, y) || (*a, *b) == (y, x))
        {
            let name = match (&cc[..1], *a == x) {
                ("s", true) => "smin",
                ("s", false) => "smax",
                (_, true) => "umin",
                (_, false) => "umax",
            };
            return Ok(self.add(Op::Bin(name), &[x, y], lane));
        }
        let width = *width;
        if let Some((mask, x, y)) = self.joined(mask, x, y) {
            return Ok(self.add(Op::Select, &[mask, x, y], lane));
        }
        // Whether to count an element has the elements' width.
        if width != lane.bits() && !self.counts(x, y) && !self.counts(y, x) {
            return Err("a comparison of another width than what it chooses".into());
        }
        Ok(self.add(Op::Select, &[mask, x, y], lane))
    }
}

/// What a kernel does with its expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// Stores it to the slice whose pointer is in this register.
    Map(u8),
    /// Keeps the smallest or largest, from `init` on.
    Extreme(&'static str),
    /// Counts the elements for which the mask is set, from `init` on.
    Count,
}

/// Where an accumulator starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Init {
    None,
    Const(u64),
    Arg(u8),
    /// The first element of the slice whose pointer is in this register.
    First(u8),
}

#[derive(Debug)]
pub(crate) struct Kernel {
    graph: Graph,
    root: N,
    kind: Kind,
    init: Init,
    /// The accumulator.
    acc: Option<Ty>,
    bound: u8,
    /// The bits of a lane.
    bits: u8,
    /// The registers of the pointers of the slices it reads.
    pub reads: BTreeSet<u8>,
}

/// Reads the body of a loop into a graph.
struct Reader<'a> {
    rq: &'a Request,
    lp: &'a Loop,
    target: Target,
    graph: Graph,
    memo: HashMap<u32, N>,
    /// The values accounted for.
    used: HashSet<u32>,
    reads: BTreeSet<u8>,
    /// What is left of the paths to follow.
    budget: u32,
    /// The sums of a product Go could fuse, and those it does fuse.
    fusable: (u32, u32),
}

impl Reader<'_> {
    fn node(&mut self, id: u32) -> Result<N, String> {
        let v = self.rq.resolve(id);
        if let Some(&n) = self.memo.get(&v.id) {
            return Ok(n);
        }
        let n = self.read(v)?;
        self.used.insert(v.id);
        self.memo.insert(v.id, n);
        Ok(n)
    }

    fn read(&mut self, v: &Value) -> Result<N, String> {
        let lane = match v.ty {
            Ty::Int { bits, .. } => Lane::Int(bits),
            Ty::Float(bits) => Lane::Float(bits),
            Ty::Bool => Lane::Mask(0),
            _ => return Err(format!("operation {}", v.op)),
        };
        let bits = lane.bits();
        let op = v.op.as_str();
        match op {
            "Const8" | "Const16" | "Const32" | "Const64" => return Ok(self.graph.add(Op::Const(v.aux_int as u64 & ones(bits)), &[], lane)),
            // The auxiliary integer has the bits of a float64.
            "Const64F" => return Ok(self.graph.add(Op::Const(v.aux_int as u64), &[], lane)),
            "Const32F" => {
                let c = f64::from_bits(v.aux_int as u64) as f32;
                return Ok(self.graph.add(Op::Const(u64::from(c.to_bits())), &[], lane));
            }
            "ArgIntReg" => {
                let (reg, _) = self.rq.arg(v.id).ok_or("an argument register")?;
                return Ok(self.graph.add(Op::Arg(reg), &[], lane));
            }
            "ArgFloatReg" => {
                let reg = u8::try_from(v.aux_int).map_err(|_| "an argument register")?;
                return Ok(self.graph.add(Op::FloatArg(reg), &[], lane));
            }
            "Load" => {
                let reg = self.rq.element(v, self.lp, &mut self.used).ok_or("a load of another element")?;
                self.reads.insert(reg);
                return Ok(self.graph.add(Op::Elem(reg), &[], lane));
            }
            "Phi" if v.id == self.lp.other => return Ok(self.graph.add(Op::Acc, &[], lane)),
            "Phi" => return self.merge(v),
            _ => {}
        }
        let args = v.args.iter().map(|&a| self.node(a)).collect::<Result<Vec<N>, _>>()?;
        if op == "CondSelect" {
            let [x, y, mask] = args[..] else { return Err("operation CondSelect".into()) };
            return self.graph.select(mask, x, y);
        }
        if let Some(cc) = super::codegen::compare(op).or_else(|| float_compare(op)) {
            let width = self.graph.nodes[args[0]].lane;
            return match (width, args.as_slice()) {
                (Lane::Int(b) | Lane::Float(b), [_, _]) => Ok(self.graph.add(Op::Cmp(cc), &args, Lane::Mask(b))),
                _ => Err(format!("operation {op}")),
            };
        }
        if let ("AndB" | "OrB" | "Not", Some(&first)) = (op, args.first()) {
            let mask = self.graph.nodes[first].lane;
            if args.iter().any(|&a| self.graph.nodes[a].lane != mask) {
                return Err("comparisons of two widths".into());
            }
            let op = match op {
                "AndB" => Op::Bin("band"),
                "OrB" => Op::Bin("bor"),
                _ => Op::Un("bnot"),
            };
            return Ok(self.graph.add(op, &args, mask));
        }
        if matches!(lane, Lane::Mask(_)) {
            return Err(format!("operation {op}"));
        }
        // A condition as a number, however wide.
        if let ("CvtBoolToUint8" | "ZeroExt8to16" | "ZeroExt8to32" | "ZeroExt8to64", &[x]) = (op, args.as_slice()) {
            let Node { op: one, args: of, lane: from } = self.graph.nodes[x].clone();
            return match (from, one) {
                (Lane::Mask(_), _) if op.starts_with("Cvt") => Ok(self.graph.add(Op::One, &[x], lane)),
                (_, Op::One) => Ok(self.graph.add(Op::One, &of, lane)),
                _ => Err(format!("operation {op}")),
            };
        }
        // From here on, the operands have the type of the result, but for
        // the amount of a shift.
        if let Some((kind, x_bits, _)) = super::codegen::shift(op) {
            let amount = self.rq.constant(v.args[1]).and_then(|k| u8::try_from(k).ok()).filter(|&k| k < x_bits);
            let k = amount.ok_or("a shift by an amount that is no constant")?;
            let name = match kind {
                'l' => "ishl",
                'u' => "ushr",
                _ => "sshr",
            };
            return Ok(self.graph.add(Op::Shift(name, k), &args[..1], lane));
        }
        if op.starts_with("RotateLeft") {
            let k = self.rq.constant(v.args[1]).ok_or("a rotation by an amount that is no constant")?;
            return Ok(self.graph.add(Op::Rotate((k & i64::from(bits - 1)) as u8), &args[..1], lane));
        }
        if args.iter().any(|&a| self.graph.nodes[a].lane != lane) {
            return Err(format!("operation {op}"));
        }
        if let Lane::Int(_) = lane {
            if let Some(name) = super::codegen::binary(op) {
                return Ok(self.graph.add(Op::Bin(name), &args, lane));
            }
            if let Some(name) = super::codegen::unary(op) {
                return Ok(self.graph.add(Op::Un(name), &args, lane));
            }
            return Err(format!("operation {op}"));
        }
        self.float(v, &args, lane)
    }

    fn float(&mut self, v: &Value, args: &[N], lane: Lane) -> Result<N, String> {
        let op = v.op.as_str();
        let name = op.strip_suffix(if lane.bits() == 64 { "64F" } else { "32F" });
        let is = |g: &Graph, n: N, op: Op| g.nodes[n].op == op;
        let mul = Op::Bin("fmul");
        let op = match (name.unwrap_or(op), args) {
            ("Add" | "Sub", &[x, y]) => {
                let sub = name == Some("Sub");
                let products = (self.fuses(v, 0, sub), self.fuses(v, 1, sub));
                self.fusable.0 += u32::from([0, 1].iter().any(|&i| self.product(v, i).is_some() && self.target.fuses()));
                self.fusable.1 += u32::from(products != (false, false));
                if products == (false, false) {
                    Op::Bin(if sub { "fsub" } else { "fadd" })
                } else if !self.target.fma || products == (true, true) {
                    return Err("a fused multiplication that depends on the compiler".into());
                } else {
                    // The product, and what it is added to or taken from.
                    let (product, z) = if products.0 { (x, y) } else { (y, x) };
                    let [a, b] = self.graph.nodes[product].args[..] else { return Err("a product".into()) };
                    let z = if sub && products.0 { self.graph.add(Op::Un("fneg"), &[z], lane) } else { z };
                    return Ok(self.graph.add(Op::Fused { negate: sub && products.1 }, &[a, b, z], lane));
                }
            }
            // arm64 has an instruction for a negated product, which takes part
            // in fusing too.
            ("Mul", &[x, y]) if self.target.arch == Arch::Arm64 && [x, y].iter().any(|&n| is(&self.graph, n, Op::Un("fneg"))) => {
                return Err("a negated product".into());
            }
            ("Neg", &[x]) if self.target.arch == Arch::Arm64 && is(&self.graph, x, mul) => return Err("a negated product".into()),
            ("Mul", &[_, _]) => mul,
            ("Neg", &[_]) => Op::Un("fneg"),
            ("Div", &[_, _]) => Op::Bin("fdiv"),
            ("Sqrt", &[_]) => Op::Un("sqrt"),
            ("Sqrt32", &[_]) if lane == Lane::Float(32) => Op::Un("sqrt"),
            ("Abs", &[_]) if lane == Lane::Float(64) => Op::Un("fabs"),
            ("Round", &[_]) => Op::Round,
            ("Min" | "Max", &[_, _]) if self.target.arch == Arch::Arm64 => Op::FloatMin { max: name == Some("Max") },
            _ => return Err(format!("operation {op}")),
        };
        Ok(self.graph.add(op, args, lane))
    }

    /// The multiplication that is argument `i` of `sum`, if it is one.
    fn product(&self, sum: &Value, i: usize) -> Option<&Value> {
        let m = self.rq.resolve(*sum.args.get(i)?);
        (m.op.starts_with("Mul") && matches!(m.ty, Ty::Float(_))).then_some(m)
    }

    /// Whether Go fuses `sum` with the multiplication that is its argument
    /// `i`. The compiler checks how many it did fuse once it knows. On amd64
    /// it fuses additions only, and first makes a load part of the instruction
    /// that uses it, which is then no longer one it fuses.
    fn fuses(&self, sum: &Value, i: usize, sub: bool) -> bool {
        let Some(m) = self.product(sum, i) else { return false };
        if self.target.arch == Arch::Arm64 {
            return true;
        }
        let rq = self.rq;
        let folds = |into: &Value, load: u32, other: u32| {
            let (load, other) = (rq.resolve(load), rq.resolve(other));
            let inside = self.lp.region.contains(&rq.home(other.id)) || rq.home(other.id) == self.lp.header;
            load.op == "Load" && rq.home(load.id) == rq.home(into.id) && rq.uses(load.id) == 1 && rq.uses(other.id) == 1 && inside
        };
        let (Some(&z), &[x, y]) = (sum.args.get(1 - i), m.args.as_slice()) else { return false };
        self.target.fuses() && !sub && !folds(sum, z, m.id) && !folds(m, x, y) && !folds(m, y, x)
    }

    /// The value of a phi where ways through the body meet: a choice by the
    /// conditions that lead there.
    fn merge(&mut self, phi: &Value) -> Result<N, String> {
        let home = self.rq.home(phi.id);
        if !self.lp.region.contains(&home) {
            return Err("a value of another loop".into());
        }
        self.way(self.lp.first, phi, home)?.ok_or_else(|| "control flow".into())
    }

    /// What `phi` of block `to` is on the ways from block `at` there: `None`
    /// when there is none.
    fn way(&mut self, at: u32, phi: &Value, to: u32) -> Result<Option<N>, String> {
        self.budget = self.budget.checked_sub(1).ok_or("too many ways through the body")?;
        let b = self.rq.block(at);
        let succs = if self.lp.proven.contains(&at) { &b.succs[..1] } else { &b.succs[..] };
        let mut values = Vec::new();
        for &s in succs {
            values.push(if s == to {
                let preds = &self.rq.block(to).preds;
                if preds.iter().filter(|&&p| p == at).count() != 1 || preds.len() != phi.args.len() {
                    return Err("a repeated edge".into());
                }
                let k = preds.iter().position(|&p| p == at).ok_or("an edge")?;
                Some(self.node(phi.args[k])?)
            } else if s == self.lp.header {
                None
            } else {
                self.way(s, phi, to)?
            });
        }
        match values[..] {
            [one] => Ok(one),
            [Some(x), Some(y)] => {
                let mask = self.node(b.controls[0])?;
                self.graph.select(mask, x, y).map(Some)
            }
            [x, y] => {
                // Where the other way goes does not matter for this phi.
                self.node(b.controls[0])?;
                Ok(x.or(y))
            }
            _ => Err("control flow".into()),
        }
    }
}

fn ones(bits: u8) -> u64 {
    u64::MAX >> (64 - u32::from(bits))
}

fn float_compare(op: &str) -> Option<&'static str> {
    let name = op.strip_suffix("64F").or_else(|| op.strip_suffix("32F"))?;
    [("Less", "lt"), ("Leq", "le"), ("Eq", "eq"), ("Neq", "ne")].into_iter().find(|(n, _)| *n == name).map(|(_, cc)| cc)
}

impl Reader<'_> {
    fn kernel(&self, root: N, kind: Kind, init: Init) -> Kernel {
        let acc = match kind {
            Kind::Map(_) => None,
            _ => Some(self.rq.value(self.lp.other).ty),
        };
        Kernel { graph: Graph::default(), root, kind, init, acc, bound: self.lp.bound, bits: self.graph.nodes[root].lane.bits(), reads: BTreeSet::new() }
    }

    fn map(&mut self) -> Result<(&'static str, Kernel), String> {
        let memory = self.rq.value(self.lp.other);
        let store = self.rq.resolve(memory.args[self.lp.from_latch]);
        let ("Store", &[address, value, before]) = (store.op.as_str(), store.args.as_slice()) else {
            return Err(format!("operation {}", store.op));
        };
        if self.rq.resolve(before).id != memory.id {
            return Err("more than one store".into());
        }
        // Every way through the body goes by the store.
        if self.avoidable(self.rq.home(store.id)) {
            return Err("a store some elements skip".into());
        }
        let (to, size) = self.rq.address(address, self.lp, &mut self.used).ok_or("a store to another element")?;
        let root = self.node(value)?;
        self.used.insert(store.id);
        let node = &self.graph.nodes[root];
        if matches!(node.lane, Lane::Mask(_)) || u64::from(node.lane.bits()) != size * 8 {
            return Err("a store of another width".into());
        }
        if matches!(node.op, Op::Elem(_)) {
            return Err("a copy".into());
        }
        Ok(("map", self.kernel(root, Kind::Map(to), Init::None)))
    }

    /// Whether a way through the body leaves `block` out.
    fn avoidable(&self, block: u32) -> bool {
        let mut seen = HashSet::from([block]);
        let mut work = vec![self.lp.first];
        while let Some(at) = work.pop() {
            if at == self.lp.header {
                return true;
            }
            if seen.insert(at) {
                let succs = &self.rq.block(at).succs;
                work.extend(if self.lp.proven.contains(&at) { &succs[..1] } else { &succs[..] });
            }
        }
        false
    }

    fn reduction(&mut self) -> Result<(&'static str, Kernel), String> {
        let acc = self.rq.value(self.lp.other);
        let Ty::Int { bits, .. } = acc.ty else { return Err("the accumulator".into()) };
        let init = self.init(self.rq.resolve(acc.args[self.lp.from_entry]), bits)?;
        let next = self.node(acc.args[self.lp.from_latch])?;
        let is_acc = |op: &Op| *op == Op::Acc;
        let Node { op, args, .. } = self.graph.nodes[next].clone();
        let of = |g: &Graph, n: N| g.nodes[n].op;
        match (op, args.as_slice()) {
            (Op::Bin(name @ ("smin" | "smax" | "umin" | "umax")), &[x, y]) => {
                let x = if of(&self.graph, x) == Op::Acc { y } else { x };
                if of(&self.graph, args[0]) != Op::Acc && of(&self.graph, args[1]) != Op::Acc || self.graph.any(x, &is_acc) {
                    return Err("an accumulator used twice".into());
                }
                Ok(("minmax", self.kernel(x, Kind::Extreme(name), init)))
            }
            (Op::Select, &[mask, x, y]) if self.graph.counts(x, y) => self.count(mask, init),
            (Op::Select, &[mask, x, y]) if self.graph.counts(y, x) => {
                let lane = self.graph.nodes[mask].lane;
                let mask = self.graph.add(Op::Un("bnot"), &[mask], lane);
                self.count(mask, init)
            }
            (Op::Bin("iadd"), &[x, y]) if of(&self.graph, x) == Op::Acc && of(&self.graph, y) == Op::One => {
                let mask = self.graph.nodes[y].args[0];
                self.count(mask, init)
            }
            (Op::Bin("iadd"), &[y, x]) if of(&self.graph, x) == Op::Acc && of(&self.graph, y) == Op::One => {
                let mask = self.graph.nodes[y].args[0];
                self.count(mask, init)
            }
            _ => Err("neither a minimum, a maximum nor a count".into()),
        }
    }

    fn count(&self, mask: N, init: Init) -> Result<(&'static str, Kernel), String> {
        if self.graph.any(mask, &|op| *op == Op::Acc) {
            return Err("an accumulator used twice".into());
        }
        if !matches!(init, Init::Const(_) | Init::Arg(_)) {
            return Err("the accumulator's start".into());
        }
        Ok(("count", self.kernel(mask, Kind::Count, init)))
    }

    /// Where the accumulator starts.
    fn init(&mut self, v: &Value, bits: u8) -> Result<Init, String> {
        if let Some(c) = self.rq.constant(v.id) {
            return Ok(Init::Const(c as u64 & ones(bits)));
        }
        if let Some((reg, _)) = self.rq.arg(v.id) {
            return Ok(Init::Arg(reg));
        }
        match (v.op.as_str(), v.args.as_slice()) {
            ("Load", &[ptr, _]) if self.lp.before.contains(&v.id) => {
                let reg = self.rq.first_element(ptr, bits).ok_or("the accumulator's start")?;
                Ok(Init::First(reg))
            }
            _ => Err("the accumulator's start".into()),
        }
    }
}

impl Kernel {
    /// The kernel of a loop whose other header phi is the memory (a map) or
    /// an integer accumulator.
    pub(crate) fn of(rq: &Request, lp: &Loop, target: Target) -> Result<(&'static str, Kernel), (&'static str, String)> {
        let mut r =
            Reader { rq, lp, target, graph: Graph::default(), memo: HashMap::new(), used: HashSet::new(), reads: BTreeSet::new(), budget: 256, fusable: (0, 0) };
        let map = rq.value(lp.other).ty == Ty::Mem;
        let what = if map { "map" } else { "reduction" };
        let no = |why: String| (if map { "map" } else { "-" }, format!("loop body is not a supported {what} ({why})"));
        let found = if map { r.map() } else { r.reduction() };
        let (shape, mut kernel) = found.map_err(no)?;
        // Nothing the body does is left out.
        for &b in &lp.region {
            for &id in &rq.block(b).values {
                let v = rq.value(id);
                let known = r.used.contains(&id) || lp.used.contains(&id) || super::codegen::idle(&v.op);
                if !known {
                    return Err(no(format!("operation {}", v.op)));
                }
            }
        }
        if r.fusable.1 != 0 && r.fusable.0 != r.fusable.1 {
            return Err(no("fused multiplications that depend on the compiler".into()));
        }
        kernel.graph = r.graph;
        kernel.reads = r.reads;
        if kernel.reads.is_empty() {
            return Err(no("it reads no slice".into()));
        }
        Ok((shape, kernel))
    }
}

/// The IR of a kernel being written.
struct Writer<'a> {
    k: &'a Kernel,
    target: Target,
    slots: &'a mut Slots,
    declared: BTreeSet<String>,
    /// What the entry block computes for all elements.
    entry: String,
    temps: u32,
    /// Values that are the same for every element, by node and vector width.
    shared: HashMap<(N, u32), String>,
    floats: Vec<u8>,
}

/// One vector of elements.
struct Part<'a> {
    /// The bits of a vector.
    width: u32,
    text: &'a mut String,
    /// The vector of each slice read, by its pointer register.
    elems: HashMap<u8, String>,
    memo: HashMap<N, String>,
}

impl Kernel {
    /// The fewest elements it runs for: at least one whole vector.
    pub(crate) fn least(&self, target: Target, least: i64) -> i64 {
        let width = if self.kind == Kind::Count { 128 } else { target.width() };
        least.max(i64::from(width) / i64::from(self.bits))
    }

    /// The nodes its expression is made of, each once.
    fn nodes(&self) -> impl Iterator<Item = &Node> {
        let (mut seen, mut work) = (BTreeSet::new(), vec![self.root]);
        while let Some(n) = work.pop() {
            if seen.insert(n) {
                work.extend(&self.graph.nodes[n].args);
            }
        }
        seen.into_iter().map(|n| &self.graph.nodes[n])
    }

    /// Why a longer loop cannot be done by calling the function for a part of
    /// it at a time, if it cannot. Each call is given the number of turns of
    /// its part in the registers `replaced` says, and slices that start with
    /// the part.
    pub(crate) fn uncut(&self, replaced: impl Fn(u8) -> bool) -> Option<&'static str> {
        let lengths = self.nodes().any(|node| matches!(node.op, Op::Arg(reg) if replaced(reg)));
        if lengths || matches!(self.init, Init::Arg(reg) if replaced(reg)) {
            return Some("it computes with a length");
        }
        // A part starts with its own first element: one more of those the loop
        // reduces, when it reduces elements as they are.
        match self.init {
            Init::First(reg) if self.graph.nodes[self.root].op != Op::Elem(reg) => Some("it starts with an element it does not reduce"),
            _ => None,
        }
    }

    /// How the results of two parts of the loop make that of both; a map has
    /// none.
    pub(crate) fn combine(&self) -> Option<Combine> {
        let op = match self.kind {
            Kind::Map(_) => return None,
            Kind::Extreme(name) => name,
            Kind::Count => "add",
        };
        // As Go writes a constant of the accumulator's type.
        let shift = 64 - self.acc.and_then(Ty::bits).map_or(64, u32::from);
        let constant = |c: u64| Start::Const(((c << shift) as i64) >> shift);
        let start = match self.init {
            Init::Arg(reg) => Start::Arg(reg),
            Init::Const(c) => constant(c),
            // Each part starts with an element of its own, one it reduces
            // ([`Kernel::uncut`]), and all of them with what changes none.
            Init::First(_) => constant(match op {
                "smin" => u64::MAX >> (shift + 1),
                "smax" => !(u64::MAX >> (shift + 1)),
                "umin" => u64::MAX,
                _ => 0,
            }),
            Init::None => Start::Const(0),
        };
        Some(Combine { op, start })
    }

    /// The register of the pointer of the slice it writes.
    pub(crate) fn writes(&self) -> Option<u8> {
        match self.kind {
            Kind::Map(to) => Some(to),
            _ => None,
        }
    }

    /// The registers of the pointers of the slices it accesses.
    pub(crate) fn slices(&self) -> BTreeSet<u8> {
        let mut slices = self.reads.clone();
        slices.extend(self.writes());
        if let Init::First(reg) = self.init {
            slices.insert(reg);
        }
        slices
    }

    /// How many fused multiplications Go's code must have.
    pub(crate) fn fused(&self) -> usize {
        self.nodes().filter(|node| matches!(node.op, Op::Fused { .. })).count()
    }

    /// The power of two of the size of an element.
    pub(crate) fn shift(&self) -> u8 {
        (self.bits / 8).trailing_zeros() as u8
    }

    /// The argument registers it takes.
    pub(crate) fn registers(&self) -> BTreeSet<u8> {
        let mut regs = self.slices();
        regs.insert(self.bound);
        if let Init::Arg(reg) = self.init {
            regs.insert(reg);
        }
        regs.extend(self.nodes().filter_map(|node| match node.op {
            Op::Arg(reg) => Some(reg),
            _ => None,
        }));
        regs
    }
}

impl Kernel {
    /// Forge IR for the kernel, a function of `slots` and of the first float
    /// registers.
    pub(crate) fn emit(&self, rq: &Request, target: Target, slots: &mut Slots) -> Result<String, String> {
        let mut w =
            Writer { k: self, target, slots, declared: BTreeSet::new(), entry: String::new(), temps: 0, shared: HashMap::new(), floats: Vec::new() };
        let body = match self.kind {
            Kind::Map(to) => w.map(to)?,
            Kind::Extreme(op) => w.extreme(op)?,
            Kind::Count => w.count()?,
        };
        let mut text = String::new();
        for name in &w.declared {
            text += &format!("decl {name} import\n");
        }
        let floats = w.floats.iter().max().map_or(0, |&n| n + 1);
        let mut params: Vec<(String, String)> = (0..w.slots.len()).map(|i| (format!("p{i}"), "i64".into())).collect();
        for n in 0..floats {
            let bits = rq.floats.get(&n).ok_or("a float argument register")?;
            params.push((format!("q{n}"), format!("f{bits}")));
        }
        let types: Vec<&str> = params.iter().map(|(_, t)| t.as_str()).collect();
        let result = if self.acc.is_some() { " -> i64" } else { "" };
        let features = if target.width() == 256 { WIDE_FEATURES } else { "" };
        text += &format!("func @k({}){result} export{features} {{\n", types.join(", "));
        let params: Vec<String> = params.iter().map(|(n, t)| format!("{n}: {t}")).collect();
        text += &format!("block0({}):\n{}{body}}}\n", params.join(", "), w.entry);
        Ok(text)
    }
}

/// What `GOAMD64=v3` lets Forge use.
pub(crate) const WIDE_FEATURES: &str = " target_features \"avx2,fma\"";

/// Vectors computed at a time in the main loop.
const UNROLL: u32 = 4;

impl<'a> Writer<'a> {
    fn temp(&mut self) -> String {
        self.temps += 1;
        format!("t{}", self.temps)
    }

    /// Appends an instruction to `text`; the name of its result.
    fn push(&mut self, text: &mut String, inst: &str) -> String {
        let t = self.temp();
        *text += &format!("  {t} = {inst}\n");
        t
    }

    /// Appends an instruction to the entry block.
    fn enter(&mut self, inst: &str) -> String {
        let t = self.temp();
        self.entry += &format!("  {t} = {inst}\n");
        t
    }

    fn lanes(&self, width: u32) -> u32 {
        width / u32::from(self.k.bits)
    }

    fn shape(&self, width: u32, float: bool) -> String {
        format!("{}{}x{}", if float { 'f' } else { 'i' }, self.k.bits, self.lanes(width))
    }

    /// A vector whose lanes all are the constant `c`.
    fn constant(&mut self, c: u64, width: u32) -> Result<String, String> {
        let bits = u32::from(self.k.bits);
        let mut all = c;
        let mut have = bits;
        while have < 64 {
            all |= all << have;
            have *= 2;
        }
        // The other constants come in a register: in the code they would be
        // a literal pool.
        let x = if all == 0 || all == u64::MAX { self.enter(&format!("iconst.i64 {}", all as i64)) } else { self.slots.constant(all)? };
        Ok(self.enter(&format!("splat.i64x{} {x}", width / 64)))
    }

    /// A vector whose lanes all are the low `bits` of the general register
    /// `x`.
    fn splat(&mut self, text: &mut String, x: &str, bits: u8, width: u32) -> String {
        if bits == 64 {
            return self.push(text, &format!("splat.i64x{} {x}", width / 64));
        }
        let low = self.push(text, &format!("trunc.i{bits} {x}"));
        if bits == 8 && self.target.arch == Arch::Amd64 && width == 128 {
            // SSE2 alone has no instruction for it.
            let wide = self.push(text, &format!("uext.i32 {low}"));
            let ones = self.push(text, &format!("iconst.i32 {}", 0x0101_0101));
            let four = self.push(text, &format!("imul {wide}, {ones}"));
            return self.push(text, &format!("splat.i32x4 {four}"));
        }
        self.push(text, &format!("splat.i{bits}x{} {low}", width / u32::from(bits)))
    }

    /// The vector of node `n` for the elements of `part`.
    fn lower(&mut self, n: N, part: &mut Part) -> Result<String, String> {
        let k = self.k;
        let Node { op, args, lane } = &k.graph.nodes[n];
        let width = part.width;
        let shared = k.graph.invariant(n);
        let seen = if shared { self.shared.get(&(n, width)) } else { part.memo.get(&n) };
        if let Some(name) = seen {
            return Ok(name.clone());
        }
        let name = match *op {
            Op::Elem(reg) => part.elems.get(&reg).cloned().ok_or("an element")?,
            Op::Acc => return Err("an accumulator".into()),
            Op::Const(c) => self.constant(c, width)?,
            Op::Arg(reg) => {
                let x = self.slots.name(reg)?;
                let mut entry = std::mem::take(&mut self.entry);
                let name = self.splat(&mut entry, &x, k.bits, width);
                self.entry = entry;
                name
            }
            Op::FloatArg(reg) => {
                if reg > 7 {
                    return Err("float arguments past the eighth register".into());
                }
                self.floats.push(reg);
                let shape = self.shape(width, true);
                self.enter(&format!("splat.{shape} q{reg}"))
            }
            _ => {
                let mut names = Vec::new();
                for &a in args {
                    names.push(self.lower(a, part)?);
                }
                let mut text = if shared { std::mem::take(&mut self.entry) } else { std::mem::take(part.text) };
                let name = self.operation(&mut text, *op, *lane, &k.graph, args, &names, width);
                *(if shared { &mut self.entry } else { &mut *part.text }) = text;
                name?
            }
        };
        if shared {
            self.shared.insert((n, width), name.clone());
        } else {
            part.memo.insert(n, name.clone());
        }
        Ok(name)
    }

    #[allow(clippy::too_many_arguments)]
    fn operation(&mut self, text: &mut String, op: Op, lane: Lane, graph: &Graph, args: &[N], x: &[String], width: u32) -> Result<String, String> {
        let bits = self.k.bits;
        if lane.bits() != bits {
            return Err("lanes of two widths".into());
        }
        let amd64 = self.target.arch == Arch::Amd64;
        let (int, float) = (self.shape(width, false), self.shape(width, true));
        let whole = format!("i64x{}", width / 64);
        let none = |what: &str| Err(format!("no vector instruction for {what} of {bits} bits"));
        match op {
            Op::Bin(name @ ("band" | "bor" | "bxor")) => Ok(self.push(text, &format!("v{name}.{whole} {}, {}", x[0], x[1]))),
            Op::Un("bnot") => Ok(self.push(text, &format!("vbnot.{whole} {}", x[0]))),
            Op::Bin(name @ ("iadd" | "isub")) => Ok(self.push(text, &format!("v{name}.{int} {}, {}", x[0], x[1]))),
            Op::Bin("imul") if bits == 64 || amd64 && bits == 8 => none("a multiplication"),
            Op::Bin("imul") => Ok(self.push(text, &format!("vimul.{int} {}, {}", x[0], x[1]))),
            Op::Bin(name @ ("smin" | "smax" | "umin" | "umax")) => self.extreme_of(text, name, &x[0], &x[1], width),
            Op::Un("ineg") => Ok(self.push(text, &format!("vineg.{int} {}", x[0]))),
            Op::Bin(name) => Ok(self.push(text, &format!("v{name}.{float} {}, {}", x[0], x[1]))),
            // On amd64 they are operations on the sign bit.
            Op::Un("fneg") if amd64 => {
                let sign = self.constant(1 << (bits - 1), width)?;
                Ok(self.push(text, &format!("vbxor.{whole} {}, {sign}", x[0])))
            }
            Op::Un("fabs") if amd64 => {
                let rest = self.constant(ones(bits - 1), width)?;
                Ok(self.push(text, &format!("vband.{whole} {}, {rest}", x[0])))
            }
            Op::Un(name) => Ok(self.push(text, &format!("v{name}.{float} {}", x[0]))),
            Op::Round => Ok(x[0].clone()),
            Op::FloatMin { max } => {
                // FMIN and FMAX: the instructions of Go's scalar code, on vectors.
                let word = 0x4e20_f400u32 | u32::from(!max) << 23 | u32::from(bits == 64) << 22;
                let f = self.raw(&format!("{word:08x}_Dnm"), 2);
                Ok(self.push(text, &format!("call {f}({}, {})", x[0], x[1])))
            }
            Op::Fused { negate } if !amd64 => {
                // FMLA and FMLS. The factors are the other way around in Go's
                // instruction, and FMLS gives a NaN in the first its sign.
                let word = 0x4e20_cc00u32 | u32::from(negate) << 23 | u32::from(bits == 64) << 22;
                let f = self.raw(&format!("{word:08x}_Dnmt"), 3);
                Ok(self.push(text, &format!("call {f}({}, {}, {})", x[1], x[0], x[2])))
            }
            Op::Fused { negate: false } => {
                let f = format!("@__forge_x86_vfmadd_p{}_{width}", if bits == 64 { 'd' } else { 's' });
                self.declared.insert(format!("{f}(v{width}, v{width}, v{width}) -> v{width}"));
                Ok(self.push(text, &format!("call {f}({}, {}, {})", x[0], x[1], x[2])))
            }
            Op::Fused { .. } => none("a fused subtraction"),
            Op::Shift(_, 0) | Op::Rotate(0) => Ok(x[0].clone()),
            Op::Shift(name, _) if amd64 && (bits == 8 || bits == 64 && name == "sshr") => none("a shift"),
            Op::Shift(name, by) => self.shift(text, name, by, &x[0], width),
            Op::Rotate(_) if amd64 && bits == 8 => none("a rotation"),
            Op::Rotate(by) => {
                let high = self.shift(text, "ishl", by, &x[0], width)?;
                let low = self.shift(text, "ushr", bits - by, &x[0], width)?;
                Ok(self.push(text, &format!("vbor.{whole} {high}, {low}")))
            }
            Op::Cmp(cc @ ("ult" | "ule")) if amd64 => {
                // SSE and AVX2 compare signed numbers only.
                if bits == 64 {
                    let sign = self.constant(1 << 63, width)?;
                    let a = self.push(text, &format!("vbxor.{whole} {}, {sign}", x[0]));
                    let b = self.push(text, &format!("vbxor.{whole} {}, {sign}", x[1]));
                    return Ok(self.push(text, &format!("vicmp.{int} s{} {a}, {b}", &cc[1..])));
                }
                // a <= b when a is the smaller; a < b unless b <= a.
                let (a, b) = if cc == "ule" { (&x[0], &x[1]) } else { (&x[1], &x[0]) };
                let least = self.push(text, &format!("vumin.{int} {a}, {b}"));
                let at_most = self.push(text, &format!("vicmp.{int} eq {least}, {a}"));
                Ok(if cc == "ule" { at_most } else { self.push(text, &format!("vbnot.{whole} {at_most}")) })
            }
            Op::Cmp(cc) => {
                let of_floats = matches!(graph.nodes[args[0]].lane, Lane::Float(_));
                let (kind, shape) = if of_floats { ("vfcmp", float) } else { ("vicmp", int) };
                Ok(self.push(text, &format!("{kind}.{shape} {cc} {}, {}", x[0], x[1])))
            }
            Op::Select => Ok(self.push(text, &format!("vselect {}, {}, {}", x[0], x[1], x[2]))),
            Op::Elem(_) | Op::Arg(_) | Op::FloatArg(_) | Op::Const(_) | Op::Acc | Op::One => Err("an operand".into()),
        }
    }

    /// Declares the AArch64 instruction `word` of `args` vectors: its name.
    fn raw(&mut self, word: &str, args: usize) -> String {
        let f = format!("@__forge_a64_raw_{word}_{}", "v128".repeat(args + 1));
        self.declared.insert(format!("{f}({}) -> v128", vec!["v128"; args].join(", ")));
        f
    }

    fn shift(&mut self, text: &mut String, name: &str, by: u8, x: &str, width: u32) -> Result<String, String> {
        let int = self.shape(width, false);
        let by = self.push(text, &format!("iconst.i{} {by}", self.k.bits));
        let by = self.push(text, &format!("splat.{int} {by}"));
        Ok(self.push(text, &format!("v{name}.{int} {x}, {by}")))
    }

    /// The smallest or largest of each pair of lanes.
    fn extreme_of(&mut self, text: &mut String, name: &str, a: &str, b: &str, width: u32) -> Result<String, String> {
        let int = self.shape(width, false);
        if self.target.arch != Arch::Amd64 || self.k.bits != 64 {
            return Ok(self.push(text, &format!("v{name}.{int} {a}, {b}")));
        }
        let (mut x, mut y) = (a.to_string(), b.to_string());
        if name.starts_with('u') {
            let whole = format!("i64x{}", width / 64);
            let sign = self.constant(1 << 63, width)?;
            x = self.push(text, &format!("vbxor.{whole} {a}, {sign}"));
            y = self.push(text, &format!("vbxor.{whole} {b}, {sign}"));
        }
        let greater = self.push(text, &format!("vicmp.{int} sgt {x}, {y}"));
        let (first, second) = if name.ends_with("max") { (a, b) } else { (b, a) };
        Ok(self.push(text, &format!("vselect {greater}, {first}, {second}")))
    }

    /// Loads the vector at byte `offset` of `at` (a name) from each slice.
    fn load<'t>(&mut self, text: &'t mut String, width: u32, at: &str, offset: u32) -> Result<Part<'t>, String> {
        let mut elems = HashMap::new();
        for &reg in &self.k.reads {
            let base = self.slots.name(reg)?;
            let address = self.push(text, &format!("iadd {base}, {at}"));
            elems.insert(reg, self.push(text, &format!("load.v{width} {address}+{offset}")));
        }
        Ok(Part { width, text, elems, memo: HashMap::new() })
    }

    fn map(&mut self, to: u8) -> Result<String, String> {
        let width = self.target.width();
        let (lanes, bytes, shift, vectors) = (self.lanes(width), width / 8, self.k.shift(), UNROLL);
        let (n, to) = (self.slots.name(self.k.bound)?, self.slots.name(to)?);
        let root = self.k.root;
        // The last vector, before anything is written.
        let mut start = String::new();
        start += &format!("  lanes = iconst.i64 {lanes}\n  last = isub {n}, lanes\n  by = iconst.i64 {shift}\n  zero = iconst.i64 0\n");
        start += "  lastat = ishl last, by\n";
        let mut part = self.load(&mut start, width, "lastat", 0)?;
        let last = self.lower(root, &mut part)?;
        start += &format!("  mask = iconst.i64 {}\n  many = band last, mask\n", -i64::from(lanes * vectors));
        start += "  any = icmp sgt many, zero\n  brif any, block1(zero), block2(zero)\n";
        let mut main = String::from("block1(i: i64):\n  at = ishl i, by\n");
        let mut results = Vec::new();
        for v in 0..vectors {
            let mut part = self.load(&mut main, width, "at", v * bytes)?;
            results.push(self.lower(root, &mut part)?);
        }
        main += &format!("  out = iadd {to}, at\n");
        for (v, r) in results.iter().enumerate() {
            main += &format!("  store {r}, out+{}\n", v as u32 * bytes);
        }
        main += &format!("  step = iconst.i64 {}\n  i2 = iadd i, step\n", lanes * vectors);
        main += "  more = icmp slt i2, many\n  brif more, block1(i2), block2(i2)\n";
        main += "block2(j: i64):\n  left = icmp slt j, last\n  brif left, block3(j), block4\n";
        let mut one = String::from("block3(k: i64):\n  at1 = ishl k, by\n");
        let mut part = self.load(&mut one, width, "at1", 0)?;
        let r = self.lower(root, &mut part)?;
        one += &format!("  out1 = iadd {to}, at1\n  store {r}, out1\n  k2 = iadd k, lanes\n");
        one += "  more1 = icmp slt k2, last\n  brif more1, block3(k2), block4\n";
        Ok(format!("{start}{main}{one}block4:\n  out2 = iadd {to}, lastat\n  store {last}, out2\n  return\n"))
    }

    /// The accumulator's start, as a value of 64 bits.
    fn init(&mut self, text: &mut String) -> Result<String, String> {
        let signed = matches!(self.k.acc, Some(Ty::Int { signed: true, .. }));
        Ok(match self.k.init {
            Init::None => return Err("no accumulator".into()),
            Init::Const(c) => self.push(text, &format!("iconst.i64 {}", c as i64)),
            Init::Arg(reg) => self.slots.name(reg)?,
            Init::First(reg) => {
                let at = self.slots.name(reg)?;
                let bits = self.k.bits;
                let x = self.push(text, &format!("load.i{bits} {at}"));
                if bits == 64 { x } else { self.push(text, &format!("{}.i64 {x}", if signed { "sext" } else { "uext" })) }
            }
        })
    }

    /// The end of a reduction: returns the low `bits` of the general value
    /// `x` as the accumulator's type.
    fn result(&mut self, text: &mut String, x: &str, bits: u8) -> Result<(), String> {
        let Some(Ty::Int { signed, bits: acc }) = self.k.acc else { return Err("the accumulator".into()) };
        let mut x = x.to_string();
        if acc < bits {
            x = self.push(text, &format!("trunc.i{acc} {x}"));
        }
        if acc.min(bits) < 64 {
            x = self.push(text, &format!("{}.i64 {x}", if signed { "sext" } else { "uext" }));
        }
        *text += &format!("  return {x}\n");
        Ok(())
    }

    fn extreme(&mut self, op: &'static str) -> Result<String, String> {
        let width = self.target.width();
        let (lanes, bytes, shift) = (self.lanes(width), width / 8, self.k.shift());
        let (n, root, vector) = (self.slots.name(self.k.bound)?, self.k.root, format!("v{width}"));
        let mut start = String::new();
        let all = match self.k.init {
            // As a constant it is spread already.
            Init::Const(c) => self.constant(c, width)?,
            _ => {
                let x = self.init(&mut start)?;
                self.splat(&mut start, &x, self.k.bits, width)
            }
        };
        start += &format!("  lanes = iconst.i64 {lanes}\n  last = isub {n}, lanes\n  by = iconst.i64 {shift}\n  zero = iconst.i64 0\n");
        start += &format!("  mask = iconst.i64 {}\n  many = band {n}, mask\n", -i64::from(lanes * UNROLL));
        start += &format!("  any = icmp sgt many, zero\n  brif any, block1(zero, {all}, {all}, {all}, {all}), block2(zero, {all})\n");
        let mut main = format!("block1(i: i64, a0: {vector}, a1: {vector}, a2: {vector}, a3: {vector}):\n  at = ishl i, by\n");
        let mut best = Vec::new();
        for v in 0..UNROLL {
            let mut part = self.load(&mut main, width, "at", v * bytes)?;
            let x = self.lower(root, &mut part)?;
            best.push(self.extreme_of(&mut main, op, &format!("a{v}"), &x, width)?);
        }
        main += &format!("  step = iconst.i64 {}\n  i2 = iadd i, step\n  more = icmp slt i2, many\n", lanes * UNROLL);
        main += &format!("  brif more, block1(i2, {}), block5\nblock5:\n", best.join(", "));
        let x = self.extreme_of(&mut main, op, &best[0], &best[1], width)?;
        let y = self.extreme_of(&mut main, op, &best[2], &best[3], width)?;
        let x = self.extreme_of(&mut main, op, &x, &y, width)?;
        main += &format!("  jump block2(many, {x})\n");
        main += &format!("block2(j: i64, b: {vector}):\n  left = icmp slt j, last\n  brif left, block3(j, b), block4(b)\n");
        main += &format!("block3(k: i64, c: {vector}):\n  at1 = ishl k, by\n");
        let mut part = self.load(&mut main, width, "at1", 0)?;
        let x = self.lower(root, &mut part)?;
        let x = self.extreme_of(&mut main, op, "c", &x, width)?;
        main += &format!("  k2 = iadd k, lanes\n  more1 = icmp slt k2, last\n  brif more1, block3(k2, {x}), block4({x})\n");
        // The last vector: an element seen twice changes nothing.
        main += &format!("block4(d: {vector}):\n  lastat = ishl last, by\n");
        let mut part = self.load(&mut main, width, "lastat", 0)?;
        let x = self.lower(root, &mut part)?;
        let x = self.extreme_of(&mut main, op, "d", &x, width)?;
        let shape = self.shape(width, false);
        let x = if self.target.arch == Arch::Amd64 && self.k.bits == 64 && matches!(op, "umin" | "umax") {
            // The unsigned qword reduction would load a sign mask from a
            // literal pool. Go kernels must take that mask in a register.
            let sign = self.constant(1 << 63, width)?;
            let biased = self.push(&mut main, &format!("vbxor.{shape} {x}, {sign}"));
            let signed = if op == "umin" { "smin" } else { "smax" };
            let reduced = self.push(&mut main, &format!("vreduce_{signed}.{shape} {biased}"));
            let mask = self.slots.constant(1 << 63)?;
            self.push(&mut main, &format!("bxor {reduced}, {mask}"))
        } else {
            self.push(&mut main, &format!("vreduce_{op}.{shape} {x}"))
        };
        self.result(&mut main, &x, self.k.bits)?;
        Ok(start + &main)
    }

    /// The sum of the lanes of `x`, counts of less than 2^bits in all, as an
    /// `i64`.
    fn sum(&mut self, text: &mut String, x: &str, width: u32) -> Result<String, String> {
        let bits = self.k.bits;
        if bits != 8 {
            let shape = self.shape(width, false);
            let s = self.push(text, &format!("vreduce_iadd.{shape} {x}"));
            return Ok(if bits == 64 { s } else { self.push(text, &format!("uext.i64 {s}")) });
        }
        if width == 256 {
            let low = self.push(text, &format!("vhalf.lo {x}"));
            let high = self.push(text, &format!("vhalf.hi {x}"));
            let (low, high) = (self.sum(text, &low, 128)?, self.sum(text, &high, 128)?);
            return Ok(self.push(text, &format!("iadd {low}, {high}")));
        }
        if self.target.arch == Arch::Arm64 {
            // UADDLV.
            let f = "@__forge_a64_raw_6e303800_Dn_f32v128";
            self.declared.insert(format!("{f}(v128) -> f32"));
            let s = self.push(text, &format!("call {f}({x})"));
            let s = self.push(text, &format!("bitcast.i32 {s}"));
            return Ok(self.push(text, &format!("uext.i64 {s}")));
        }
        let f = "@__forge_x86_psadbw";
        self.declared.insert(format!("{f}(v128, v128) -> v128"));
        let zero = self.push(text, "iconst.i64 0");
        let zero = self.push(text, &format!("splat.i64x2 {zero}"));
        let s = self.push(text, &format!("call {f}({x}, {zero})"));
        Ok(self.push(text, &format!("vreduce_iadd.i64x2 {s}")))
    }

    /// Counts in each lane by taking away the mask, which is -1. The bound
    /// keeps a lane of 8 bits from overflowing: at most 64 vectors a lane in
    /// the main loop, whose lanes are added in pairs.
    fn count(&mut self) -> Result<String, String> {
        let width = self.target.width();
        let (bytes, shift, root) = (width / 8, self.k.shift(), self.k.root);
        let (lanes, few) = (self.lanes(width), self.lanes(128));
        let (n, vector) = (self.slots.name(self.k.bound)?, format!("v{width}"));
        let mut start = String::new();
        let init = self.init(&mut start)?;
        start += &format!("  zero = iconst.i64 0\n  none = splat.i64x{} zero\n  none1 = splat.i64x2 zero\n", width / 64);
        start += &format!("  by = iconst.i64 {shift}\n  few = iconst.i64 {few}\n  last = isub {n}, few\n");
        start += &format!("  mask = iconst.i64 {}\n  many = band {n}, mask\n", -i64::from(lanes * UNROLL));
        start += &format!("  any = icmp sgt many, zero\n  brif any, block1(zero, none, none, none, none), block2(zero, {init})\n");
        let mut main = format!("block1(i: i64, a0: {vector}, a1: {vector}, a2: {vector}, a3: {vector}):\n  at = ishl i, by\n");
        let mut counts = Vec::new();
        let shape = self.shape(width, false);
        for v in 0..UNROLL {
            let mut part = self.load(&mut main, width, "at", v * bytes)?;
            let x = self.lower(root, &mut part)?;
            counts.push(self.push(&mut main, &format!("visub.{shape} a{v}, {x}")));
        }
        main += &format!("  step = iconst.i64 {}\n  i2 = iadd i, step\n  more = icmp slt i2, many\n", lanes * UNROLL);
        main += &format!("  brif more, block1(i2, {}), block5\nblock5:\n", counts.join(", "));
        let x = self.push(&mut main, &format!("viadd.{shape} {}, {}", counts[0], counts[1]));
        let y = self.push(&mut main, &format!("viadd.{shape} {}, {}", counts[2], counts[3]));
        let total = if self.k.bits == 8 {
            let (x, y) = (self.sum(&mut main, &x, width)?, self.sum(&mut main, &y, width)?);
            self.push(&mut main, &format!("iadd {x}, {y}"))
        } else {
            let x = self.push(&mut main, &format!("viadd.{shape} {x}, {y}"));
            self.sum(&mut main, &x, width)?
        };
        let total = self.push(&mut main, &format!("iadd {total}, {init}"));
        main += &format!("  jump block2(many, {total})\n");
        // The rest, 128 bits at a time.
        let shape = self.shape(128, false);
        main += "block2(j: i64, s: i64):\n  left = icmp slt j, last\n  brif left, block3(j, none1), block4(j, none1)\n";
        main += "block3(k: i64, b: v128):\n  at1 = ishl k, by\n";
        let mut part = self.load(&mut main, 128, "at1", 0)?;
        let x = self.lower(root, &mut part)?;
        let x = self.push(&mut main, &format!("visub.{shape} b, {x}"));
        main += &format!("  k2 = iadd k, few\n  more1 = icmp slt k2, last\n  brif more1, block3(k2, {x}), block4(k2, {x})\n");
        // The last vector: the bytes before element `l` count for nothing.
        main += "block4(l: i64, c: v128):\n  lastat = ishl last, by\n";
        let mut part = self.load(&mut main, 128, "lastat", 0)?;
        let x = self.lower(root, &mut part)?;
        let low = self.slots.constant(0x0706_0504_0302_0100)?;
        let high = self.slots.constant(0x0f0e_0d0c_0b0a_0908)?;
        let index = self.enter(&format!("splat.i64x2 {low}"));
        let index = self.enter(&format!("insertlane.i64x2 {index}, {high}, 1"));
        main += &format!("  rest = isub {n}, l\n  bytes = ishl rest, by\n  top = iconst.i64 15\n  seen = isub top, bytes\n");
        let seen = self.splat(&mut main, "seen", 8, 128);
        let fresh = self.push(&mut main, &format!("vicmp.i8x16 sgt {index}, {seen}"));
        let x = self.push(&mut main, &format!("vband.i64x2 {x}, {fresh}"));
        let x = self.push(&mut main, &format!("visub.{shape} c, {x}"));
        let x = self.sum(&mut main, &x, 128)?;
        let x = self.push(&mut main, &format!("iadd {x}, s"));
        self.result(&mut main, &x, 64)?;
        Ok(start + &main)
    }
}

#[cfg(test)]
mod tests {
    use super::super::codegen::answer;
    use super::super::profile::Selection;
    use std::sync::LazyLock;

    /// Requests go1.27.4's compiler made for functions of
    /// `tests/go_codegen/lanes.go`.
    static REQUESTS: LazyLock<String> = LazyLock::new(|| include_str!("requests.txt").replace("\r\n", "\n"));

    /// The request for `name` on `arch`: `arm64`, or `amd64` and its level. It
    /// is for a kernel only, so that the answer says why there is none.
    fn request(name: &str, arch: &str) -> String {
        let (arch, level) = arch.split_once(" v").unwrap_or((arch, ""));
        let found = REQUESTS.split_inclusive("\nend\n").find(|r| r.contains(&format!("\nfunc k.{name}\n")) && r.contains(&format!("\ngoarch {arch} ")));
        let found = &changed(found.unwrap_or_else(|| panic!("no {name} for {arch}")), "\ngeneral 1\n", "\ngeneral 0\n");
        if level.is_empty() { found.into() } else { found.replace("\ngoarch amd64 1 ", &format!("\ngoarch amd64 {level} ")) }
    }

    fn ask(request: &str) -> String {
        answer(request.as_bytes(), &Selection::All)
    }

    /// The lines of an answer before its instructions, without its alignment.
    fn head(answer: &str) -> String {
        let keep = |line: &&str| ["ok", "reject", "cold", "guard", "combine", "uncut", "move", "const"].contains(&line.split(' ').next().unwrap_or(""));
        let lines: Vec<String> = answer
            .lines()
            .filter(keep)
            .map(|line| match line.split(' ').collect::<Vec<_>>()[..] {
                ["ok", shape, _, fused] => format!("ok {shape} {fused}"),
                _ => line.into(),
            })
            .collect();
        lines.join("; ")
    }

    /// `request` with `from` replaced by `to`, which must be in it once.
    fn changed(request: &str, from: &str, to: &str) -> String {
        assert_eq!(request.matches(from).count(), 1, "{from:?} in {request}");
        request.replace(from, to)
    }

    #[test]
    fn kernels_have_every_guard_they_need() {
        let seen = "const 2 0706050403020100; const 4 0f0e0d0c0b0a0908";
        let seen_amd64 = "move 1 0; move 2 1; const 3 0706050403020100; const 4 0f0e0d0c0b0a0908";
        for (name, arch, want) in [
            ("MinFirst", "arm64", "ok minmax 0; guard ge 1 8; guard le 1 4096; combine smin const 2147483647"),
            ("MaxFrom", "arm64", "ok minmax 0; guard ge 1 8; guard le 1 4096; combine umax arg 3"),
            ("CountU8", "arm64", &format!("ok count 0; guard ge 1 16; guard le 1 4096; combine add const 0; {seen}")),
            // Both lengths, and the array written apart from each one read.
            (
                "AddU32",
                "arm64",
                "ok map 0; guard ge 1 8; guard le 1 4096; guard gr 4 1; guard gr 7 1; guard dj 0 3 1 2; guard dj 0 6 1 2",
            ),
            // `for i := range y { y[i] = a*x[i] + y[i] }`: the bound is y's.
            ("SaxpyF64", "arm64", "ok map 1; guard ge 4 8; guard le 4 4096; guard gr 1 4; guard dj 3 0 4 3"),
            ("ClampF64", "arm64", "ok map 0; guard ge 1 8; guard le 1 4096"),
            ("ClampBuiltin", "arm64", "ok map 0; guard ge 1 8; guard le 1 4096"),
            ("MaxU64", "amd64 v2", "ok minmax 0; guard ge 1 8; guard le 1 4096; combine umax const 0; move 0 0; move 1 1; const 2 8000000000000000"),
            ("CountU8", "amd64 v1", &format!("ok count 0; guard ge 1 16; guard le 1 4096; guard sse41; combine add const 0; {seen_amd64}")),
            ("CountU8", "amd64 v3", &format!("ok count 0; guard ge 1 16; guard le 1 4096; combine add const 0; {seen_amd64}")),
            ("XorU32", "amd64 v1", "ok map 0; guard ge 1 8; guard le 1 4096; move 1 0; move 2 1"),
            ("MulAdd", "amd64 v3", "ok map 0; guard ge 4 8; guard le 4 4096; guard gr 1 4; guard dj 0 3 4 2; move 2 0; move 3 7"),
        ] {
            assert_eq!(head(&ask(&request(name, arch))), want, "{name} {arch}");
        }
    }

    /// Each part of a long loop has its own lengths and starts with its own
    /// first element.
    #[test]
    fn a_loop_whose_parts_compute_something_else_is_not_cut() {
        let (length, first) = ("it computes with a length", "it starts with an element it does not reduce");
        for (name, arch, why) in [
            ("Flip", "arm64", length),
            ("Below", "arm64", length),
            ("CountFromLen", "arm64", length),
            ("MinFrom", "arm64", first),
            ("MinFrom", "amd64 v1", first),
            ("MaxByteFromFirst", "arm64", first),
        ] {
            let answer = ask(&request(name, arch));
            assert!(answer.starts_with("ok "), "{name} {arch}: {answer}");
            assert!(answer.contains(&format!("\nuncut {why}\n")) && !answer.contains("\ncombine "), "{name} {arch}: {answer}");
        }
        for name in ["MinFirst", "MaxFrom", "CountU8", "AddU32"] {
            assert!(!ask(&request(name, "arm64")).contains("\nuncut "), "{name}");
        }
    }

    #[test]
    fn code_for_a_newer_processor_than_gos_is_declined() {
        // PCMPGTQ is SSE4.2.
        assert_eq!(ask(&request("MaxU64", "amd64 v1")), "reject minmax needs V2 instructions, for GOAMD64=v1\n");
        let avx = |answer: &str| answer.lines().any(|line| line.starts_with("x c5") || line.starts_with("x c4"));
        for name in ["CountU8", "XorU32", "MulAdd", "SaxpyF64", "ClampF32"] {
            assert!(!avx(&ask(&request(name, "amd64 v2"))), "{name}");
            assert!(avx(&ask(&request(name, "amd64 v3"))), "{name}");
        }
    }

    #[test]
    fn multiplications_are_fused_where_go_fuses_them() {
        let fused = |request: &str| head(&ask(request)).split("; ").next().unwrap().to_string();
        assert_eq!(fused(&request("SaxpyF64", "arm64")), "ok map 1");
        assert_eq!(fused(&request("ResidualF64", "arm64")), "ok map 1");
        // Go makes the load of `y[i]` part of the addition first; the sum of
        // `src[i]*k` and an argument it fuses.
        assert_eq!(fused(&request("SaxpyF64", "amd64 v3")), "ok map 0");
        assert_eq!(fused(&request("ScaleF64", "amd64 v3")), "ok map 1");
        assert_eq!(fused(&request("ScaleF64", "amd64 v2")), "ok map 0");
        // An explicit conversion keeps the two apart.
        let rounded = changed(&request("SaxpyF64", "arm64"), "Add64F f64 0 - 26,36", "Add64F f64 0 - 60,36");
        let rounded = changed(&rounded, "v 47 4 Store", "v 60 4 Round64F f64 0 - 26\nv 47 4 Store");
        assert_eq!(fused(&rounded), "ok map 0");
        // GOFMAHASH picks some places, and two products leave Go a choice.
        let unsure = "reject map loop body is not a supported map (a fused multiplication that depends on the compiler)\n";
        assert_eq!(ask(&changed(&request("SaxpyF64", "arm64"), "goarch arm64 0 1", "goarch arm64 0 0")), unsure);
        assert_eq!(ask(&request("Blend", "arm64")), unsure);
    }

    #[test]
    fn float_sums_and_other_orders_are_declined() {
        // A sum of floats as the function's accumulator: the order matters.
        let sum = request("CountU8", "arm64")
            .replace("param slice 1 0", "param slice 8 0")
            .replace("result i64", "result f64")
            .replace("v 31 2 Phi i64 0 - 9,32", "v 31 2 Phi f64 0 - 50,32")
            .replace("v 9 1 Const64", "v 50 1 Const64F f64 0 - -\nv 9 1 Const64")
            .replace("v 18 3 AddPtr ptr 0 - 37,11", "v 51 3 Const64 u64 3 - -\nv 52 3 Lsh64x64 i64 1 - 11,51\nv 18 3 AddPtr ptr 0 - 37,52")
            .replace("v 20 3 Load u8", "v 20 3 Load f64")
            .replace("v 22 3 Eq8 bool 0 - 20,8\nv 25 3 Add64 i64 0 - 31,24\nv 32 3 CondSelect i64 0 - 25,31,22", "v 32 3 Add64F f64 0 - 31,20");
        assert_eq!(ask(&sum), "reject - loop body is not a supported reduction (the accumulator)\n");
        // amd64 has no one instruction for Go's `min` and `max` of floats.
        let builtin = request("ClampBuiltin", "arm64").replace("goarch arm64 0 1", "goarch amd64 3 1");
        assert!(ask(&builtin).starts_with("reject map loop body is not a supported map (operation M"), "{}", ask(&builtin));
    }

    #[test]
    fn changed_loops_are_declined() {
        let no = |request: &str, why: &str| {
            let answer = ask(request);
            assert!(answer.starts_with("reject ") && answer.contains(why), "{why}: {answer}");
        };
        let saxpy = request("SaxpyF64", "arm64");
        // `v 34` is the address of `y[i]`, `v 47` the store to it.
        no(&changed(&saxpy, "v 34 4 AddPtr ptr 0 - 44,31", "v 34 4 AddPtr ptr 0 - 44,12"), "another element");
        no(&changed(&saxpy, "Lsh64x64 i64 1 - 12,30", "Lsh64x64 i64 1 - 50,30"), "another element");
        no(&changed(&saxpy, "v 30 4 Const64 u64 3", "v 30 4 Const64 u64 2"), "another element");
        // A load of what the loop has stored, and a store that is not last.
        no(&changed(&saxpy, "v 36 4 Load f64 0 - 34,53", "v 36 4 Load f64 0 - 34,47"), "");
        no(&changed(&saxpy, "v 50 4 Add64", "v 48 4 Store mem 0 type:f64 23,37,47\nv 50 4 Add64").replace("- 1,47", "- 1,48"), "more than one store");
        no(&changed(&saxpy, "v 53 2 Phi mem 0 - 1,47", "v 53 2 Phi mem 0 - 1,53"), "");
        // A store of something else than what the slice holds.
        no(&changed(&saxpy, "v 47 4 Store mem 0 type:f64 34,37,53", "v 47 4 Store mem 0 type:f64 34,12,53"), "");
        no(&changed(&saxpy, "v 47 4 Store mem 0 type:f64 34,37,53", "v 47 4 Store mem 0 type:f64 34,36,53"), "");
        // A bounds check of an index that is not the counter.
        no(&changed(&saxpy, "v 19 3 IsInBounds bool 0 - 12,42", "v 19 3 IsInBounds bool 0 - 50,42"), "control flow");
        // Work the kernel would leave out.
        no(&changed(&saxpy, "v 47 4 Store", "v 48 4 Mul64F f64 0 - 25,25\nv 47 4 Store"), "operation Mul64F");
        no(&request("SomeStores", "arm64"), "not a supported map");
        let count = request("CountU8", "arm64");
        // `n += 2`, a count that depends on itself, one that stops.
        no(&changed(&count, "v 24 1 Const64 i64 1", "v 60 1 Const64 i64 2 - -\nv 24 1 Const64 i64 1").replace("- 31,24", "- 31,60"), "");
        no(&changed(&count, "Add64 i64 0 - 31,24", "Add64 i64 0 - 31,31"), "");
        no(&changed(&count, "CondSelect i64 0 - 25,31,22", "CondSelect i64 0 - 25,24,22"), "");
        no(&changed(&count, "v 22 3 Eq8 bool 0 - 20,8", "v 60 3 Trunc64to8 u8 0 - 31\nv 22 3 Eq8 bool 0 - 20,60"), "Trunc64to8");
    }

    #[test]
    fn functions_left_out_are_cold() {
        let only = Selection::Only(vec!["Saxpy*".into()]);
        let count = request("CountU8", "arm64");
        assert!(answer(count.as_bytes(), &only).starts_with("cold count "), "{}", answer(count.as_bytes(), &only));
        assert!(answer(request("SaxpyF64", "arm64").as_bytes(), &only).starts_with("ok map "));
        // One that has no fast path is declined all the same.
        assert!(answer(request("Blend", "arm64").as_bytes(), &only).starts_with("reject map "));
    }

    /// Whatever bytes of a request change, there is an answer.
    #[test]
    fn damaged_requests_get_an_answer() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 16) as usize % n
        };
        for request in REQUESTS.split_inclusive("\nend\n") {
            for _ in 0..40 {
                let mut lines: Vec<String> = request.lines().map(str::to_string).collect();
                let at = next(lines.len());
                match next(4) {
                    0 => drop(lines.remove(at)),
                    1 => lines.insert(at, lines[at].clone()),
                    2 => {
                        let other = next(lines.len());
                        lines.swap(at, other);
                    }
                    _ => {
                        let mut words: Vec<String> = lines[at].split([' ', ',']).map(str::to_string).collect();
                        let word = next(words.len());
                        words[word] = next(60).to_string();
                        lines[at] = words.join(" ");
                    }
                }
                let answer = ask(&(lines.join("\n") + "\n"));
                let known = ["ok ", "reject "].iter().any(|start| answer.starts_with(start));
                assert!(known && answer != "reject - internal error\n", "{answer}{}", lines.join("\n"));
            }
        }
    }
}
