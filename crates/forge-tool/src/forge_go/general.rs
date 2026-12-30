//! General functions: any Go function, translated whole from Go's SSA form to
//! Forge IR.
//!
//! The kernels of [`super::codegen`] run beside Go's code. This one replaces
//! it: Go keeps a wrapper that runs Forge's code as one operation, in the
//! middle of an ordinary Go function with Go's own prologue, frame and stack
//! maps. The operation computes; whatever needs Go stays in Go:
//!
//! * **Panics.** A way that cannot reach a return (a failed bounds check, a
//!   division by zero, a call of `panic` with all that prepares it) is an
//!   *exit*: the code returns its number and the values Go's blocks need, and
//!   the wrapper goes on with a copy of those blocks. The panic, its message
//!   and its traceback are Go's. A nil pointer is tested and leaves the same
//!   way.
//! * **Preemption.** The code cannot be interrupted, so it never runs long.
//!   A loop that may is cut: after about [`BUDGET`] cycles of work the code
//!   *yields* at the loop's header, returning the number of the loop and
//!   every value live there. The wrapper, at a point Go's scheduler and
//!   garbage collector know, yields the processor if they ask for it and
//!   calls the code again, which goes on from there.
//! * **Calls.** They are calls of Forge's code, with their pointers in slots
//!   of the wrapper's frame ([`calls`]). A function that has some does not
//!   leave to yield: it calls the scheduler where it is.
//!
//! So the code is a function from a *state* (registers) to a state: its
//! parameters are the *fixed inputs* (Go's arguments and the addresses it
//! takes), the state of the loop to go on with and its number, 0 at first; its
//! results the values that leave and the number that says what they are. The
//! classes of the state keep pointers apart from numbers, for the stack maps.
//! A number made from a pointer would hide it from them: a function that has
//! one live where it yields is declined ([`Build::keep_pointers`]).
//!
//! Going on in the middle of a nest of loops would make a graph that no
//! optimizer understands. A nested loop is continued in a copy instead: of
//! that loop, then of what follows it in the body of the loop around it, then
//! of that one, up to the outermost loop, which is entered at its header.
//!
//! Memory is as ordered as in Go's code, and so are its traps: a load is not
//! known to be safe to move before the check that guards it. Multiplications
//! Go fuses with an addition are fused here, and no others.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::codegen::{self, Arch, Aux, Block, How, Request, Ty, Value};
use super::lanes::WIDE_FEATURES;

mod calls;
mod ranges;

/// The work the code does at most before it yields, in cycles, about
/// ([`weight`]): some 20 microseconds, and the cost of yielding is lost in it.
pub(crate) const BUDGET: i64 = 1 << 16;
/// The work of a loop of a known number of turns that is not cut.
const BOUNDED: i64 = 1 << 12;
/// The most pieces of code, copies included.
const MAX_NODES: usize = 1500;
/// The most exits, the most bytes cleared or copied at once, and the most
/// blocks of the Go code behind an exit.
const MAX_EXITS: usize = 200;
const MAX_BULK: i64 = 2048;
const MAX_COLD: usize = 16;
/// The fewest operations worth replacing outside of loops, and the fewest that
/// compute in one turn of a loop that may be short, with calls and without.
pub(super) const MIN_WORK: usize = 32;
const MIN_TURN: usize = 16;
/// Why a function stays in Go that Go compiles about as well.
pub(crate) const LITTLE_WORK: &str = "too little work";
/// Why a function stays in Go that would run for long without yielding.
const MUCH_WORK: &str = "much work outside of a loop, or in one turn";

/// What a register that enters or leaves holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Class {
    Pointer,
    Int,
    F64,
    F32,
}

impl Class {
    const ALL: [Class; 4] = [Class::Pointer, Class::Int, Class::F64, Class::F32];

    pub(crate) fn parse(letter: char) -> Option<Class> {
        Class::ALL.into_iter().find(|c| c.letter() == letter)
    }

    /// Whether the register is a general one.
    pub(crate) fn general(self) -> bool {
        matches!(self, Class::Pointer | Class::Int)
    }

    pub(crate) fn of(ty: Ty) -> Result<Class, String> {
        Ok(match ty {
            Ty::Ptr => Class::Pointer,
            Ty::Int { .. } | Ty::Bool => Class::Int,
            Ty::Float(64) => Class::F64,
            Ty::Float(_) => Class::F32,
            _ => return Err(format!("a value of type {ty:?}")),
        })
    }

    pub(crate) fn letter(self) -> char {
        match self {
            Class::Pointer => 'p',
            Class::Int => 'i',
            Class::F64 => 'd',
            Class::F32 => 's',
        }
    }

    fn ir(self) -> &'static str {
        match self {
            Class::Pointer | Class::Int => "i64",
            Class::F64 => "f64",
            Class::F32 => "f32",
        }
    }
}

/// Where the code leaves to Go.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Way {
    /// To successor `succ` of block `from`.
    Edge { from: u32, succ: usize },
    /// The pointer that nil check `check` tests is nil.
    Nil { check: u32 },
}

/// An exit: where it goes and the result slot of each value Go needs there.
#[derive(Clone, Debug)]
pub(crate) struct Exit {
    pub way: Way,
    pub live: Vec<(u32, usize)>,
}

/// What calls the scheduler, where a loop of a function with calls yields: no
/// operation of Go's, whose numbers start at 1.
pub(crate) const PAUSE: u32 = 0;

/// A call in the code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Site {
    /// Go's operation, or [`PAUSE`].
    pub value: u32,
    /// What is called, or `None` for Go's write barrier.
    pub how: Option<How>,
    /// Whether the stack may move and a collection run there.
    pub safepoint: bool,
    /// The pointer slots that are live across it.
    pub mask: u64,
}

/// A function, translated.
#[derive(Debug)]
pub(crate) struct General {
    pub ir: String,
    /// The Go values the first parameters are.
    pub inputs: Vec<u32>,
    /// The classes of the parameters after those, the state, and for each the
    /// Go value it holds when the code starts, if any: an input that nothing
    /// needs later shares the register.
    pub state: Vec<Class>,
    pub start: Vec<Option<u32>>,
    /// The classes of the results but for the last, which says what they are
    /// if there are yields or exits.
    pub out: Vec<Class>,
    /// The headers of the loops that yield, which have the numbers from 1 on.
    /// Those after are exits.
    pub yields: Vec<u32>,
    /// The slot of each result of Go's function.
    pub results: Vec<usize>,
    pub exits: Vec<Exit>,
    /// The calls, in the order of the functions the IR imports for them.
    pub sites: Vec<Site>,
    /// How many pointer slots, which are one slot of the IR together.
    pub pointers: usize,
    /// Whether the code writes memory, and whether it divides integers.
    pub stores: bool,
    pub divides: bool,
    /// How many of Go's multiplications it fuses: at least as many
    /// instructions, for what the code has twice.
    pub fused: usize,
}

/// A variable of the graph being built: a Go value, or one of these.
type Var = u32;
/// How much work is left before the code yields.
const FUEL: Var = 1 << 31;
/// Where this turn of cutting loop `i` ends.
const LIMIT: Var = 1 << 30;
/// The parts of the tuple of a value.
const FIRST: Var = 1 << 28;
const SECOND: Var = 1 << 29;

/// A name in the IR: an index of [`Build::names`].
type Name = usize;

/// How a loop is cut.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Cut {
    /// It has few turns.
    No,
    /// It is an innermost loop that counts: run to a nearer limit first.
    Strip(Count),
    /// Count the work at its header.
    Fuel,
}

/// The counter of a loop: `iv` steps by `step` while it compares with `bound`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Count {
    iv: u32,
    bound: u32,
    step: i64,
    /// `iv <= bound` (or `bound <= iv`) rather than `<`.
    or_equal: bool,
    signed: bool,
    bits: u8,
    /// Whether a step from below the bound may go over the largest number (or
    /// under the smallest): the counter is then on the other side of the bound
    /// again, and the loop may have any number of turns.
    wraps: bool,
    /// How many turns it has at most, when it starts and ends with a constant.
    turns: Option<i64>,
}

#[derive(Debug)]
struct Nest {
    header: u32,
    blocks: HashSet<u32>,
    parent: Option<usize>,
    inner: bool,
    cut: Cut,
    /// The work of one turn, that of cut loops inside left out.
    cost: i64,
    /// Its number, when it yields.
    yields: Option<usize>,
    /// What is live at its header.
    live: Vec<u32>,
    /// What follows it in the loop around it, with itself.
    tail: HashSet<u32>,
}

/// An edge of the graph: to a node, with the variables its phis take.
#[derive(Debug, Clone)]
struct Edge {
    to: usize,
    args: Vec<Var>,
    /// Its index among the predecessors of `to`.
    at: usize,
}

#[derive(Debug, Clone)]
enum End {
    None,
    Jump(Edge),
    If(Name, Edge, Edge),
    Switch(Name, Vec<Edge>),
    Return(Vec<Name>),
}

#[derive(Debug, Default)]
struct Param {
    name: Name,
    /// The value each predecessor passes.
    args: Vec<Name>,
}

/// A piece of code without control flow.
#[derive(Debug)]
struct Node {
    cold: bool,
    phis: Vec<Var>,
    params: Vec<Param>,
    text: String,
    defs: HashMap<Var, Name>,
    /// The variables it needs from before.
    needs: HashMap<Var, Name>,
    consts: HashMap<u32, Name>,
    preds: Vec<usize>,
    end: End,
}

/// What a node is for, so that each is made once.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Key {
    /// A block, in copy `.0` (0 is the function itself, `i + 1` the one that
    /// goes on from loop `i`).
    Block(usize, u32),
    /// The start of a turn of a loop that counts its work.
    Check(usize, usize),
    /// What runs before a loop that yields, in a function with calls: both for
    /// one that starts and for one that goes on, so that what the loop does not
    /// change is the same all along it.
    Before(usize, usize),
}

/// What a name holds, for the calls it is live across.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Holds {
    Number,
    /// A pointer of Go's: it goes to a slot Go's stack maps know.
    Pointer,
    /// A number made from a pointer, which nothing may hide from them.
    Hidden,
}

struct Build<'a> {
    rq: &'a Request,
    hot: HashSet<u32>,
    /// Those of `hot` that seldom run.
    seldom: HashSet<u32>,
    loops: Vec<Nest>,
    /// The innermost loop of each block, and the loop each header starts.
    loop_of: HashMap<u32, usize>,
    headed: HashMap<u32, usize>,
    order: HashMap<u32, Vec<u32>>,
    nodes: Vec<Node>,
    made: HashMap<Key, usize>,
    work: Vec<Key>,
    types: Vec<&'static str>,
    holds: Vec<Holds>,
    alias: Vec<Option<Name>>,
    fixed: HashMap<u32, Name>,
    inputs: Vec<u32>,
    /// The variables on the stack of Go's function that live in the code's own
    /// frame, and their slots.
    locals: HashMap<i64, usize>,
    slots: Vec<i64>,
    exits: Vec<(usize, Way)>,
    returns: Vec<(usize, Vec<u32>)>,
    /// The node of each yield and its loop.
    yielding: Vec<(usize, usize)>,
    fuel: bool,
    stores: bool,
    divides: bool,
    /// Go's values that are a fused multiplication.
    fused: BTreeSet<u32>,
    declared: BTreeSet<String>,
    /// Whether the code calls functions or has write barriers.
    calls: bool,
    sites: Vec<Site>,
    /// The results of each call that are used: the values and which.
    taken: HashMap<u32, Vec<(u32, usize)>>,
    /// The numbers made from a pointer, and the addresses in the code's own
    /// frame.
    hidden: HashSet<u32>,
    framed: HashSet<u32>,
}

/// Translates the function, or says why it stays in Go.
pub(crate) fn translate(rq: &mut Request, always: bool) -> Result<General, String> {
    let first = lower(rq, always);
    if matches!(&first, Err(why) if why == calls::HIDDEN_CALL) {
        return ranges::retry(rq, always);
    }
    first
}

fn lower(rq: &Request, always: bool) -> Result<General, String> {
    let mut b = begin(rq)?;
    if !always && !b.pays() {
        return Err(LITTLE_WORK.into());
    }
    b.keep_pointers()?;
    b.place_locals()?;
    b.run()
}

/// Finds the loops of the function, and how each is cut.
fn begin(rq: &Request) -> Result<Build<'_>, String> {
    let hot = hot(rq)?;
    let (loops, loop_of, headed) = nests(rq, &hot)?;
    let mut order = HashMap::new();
    for &id in &hot {
        order.insert(id, schedule(rq, rq.block(id))?);
    }
    let mut b = Build {
        rq,
        seldom: seldom(rq, &hot),
        hot,
        loops,
        loop_of,
        headed,
        order,
        nodes: Vec::new(),
        made: HashMap::new(),
        work: Vec::new(),
        types: Vec::new(),
        holds: Vec::new(),
        alias: Vec::new(),
        fixed: HashMap::new(),
        inputs: Vec::new(),
        locals: HashMap::new(),
        slots: Vec::new(),
        exits: Vec::new(),
        returns: Vec::new(),
        yielding: Vec::new(),
        fuel: false,
        stores: false,
        divides: false,
        fused: BTreeSet::new(),
        declared: BTreeSet::new(),
        calls: false,
        sites: Vec::new(),
        taken: HashMap::new(),
        hidden: HashSet::new(),
        framed: HashSet::new(),
    };
    b.find_calls()?;
    b.cut_loops()?;
    Ok(b)
}

/// The blocks from which the function may return; the others only panic.
fn hot(rq: &Request) -> Result<HashSet<u32>, String> {
    let mut reached = HashSet::from([rq.entry]);
    let mut stack = vec![rq.entry];
    while let Some(id) = stack.pop() {
        stack.extend(rq.block(id).succs.iter().copied().filter(|&s| reached.insert(s)));
    }
    let mut hot = HashSet::new();
    let mut stack: Vec<u32> = rq.blocks.iter().filter(|b| b.kind == "Ret" && reached.contains(&b.id)).map(|b| b.id).collect();
    while let Some(id) = stack.pop() {
        if hot.insert(id) {
            stack.extend(rq.block(id).preds.iter().copied().filter(|p| reached.contains(p)));
        }
    }
    if hot.contains(&rq.entry) { Ok(hot) } else { Err("no way to a return".into()) }
}

/// The hot successors of a block.
fn hot_succs<'a>(rq: &'a Request, hot: &'a HashSet<u32>, id: u32) -> impl Iterator<Item = u32> + 'a {
    rq.block(id).succs.iter().copied().filter(move |s| hot.contains(s))
}

/// The blocks that code goes to only by ways Go says it seldom takes, such as
/// where a slice grows.
fn seldom(rq: &Request, hot: &HashSet<u32>) -> HashSet<u32> {
    let mut out: HashSet<u32> = hot.iter().copied().filter(|&b| b != rq.entry).collect();
    loop {
        let often = |&b: &u32| {
            rq.block(b).preds.iter().filter(|p| hot.contains(p) && !out.contains(p)).any(|&p| {
                let p = rq.block(p);
                p.succs.iter().enumerate().any(|(i, &s)| s == b && p.seldom != Some(i))
            })
        };
        let gone: Vec<u32> = out.iter().copied().filter(often).collect();
        if gone.is_empty() {
            return out;
        }
        gone.iter().for_each(|b| {
            out.remove(b);
        });
    }
}

/// The inputs that start in a register of the state, and which.
type Starts = HashMap<(Class, usize), u32>;

type Nests = (Vec<Nest>, HashMap<u32, usize>, HashMap<u32, usize>);

/// The loops of the function, each before those inside it; every one has a
/// single way in.
fn nests(rq: &Request, hot: &HashSet<u32>) -> Result<Nests, String> {
    // Reverse postorder.
    let mut order = Vec::new();
    let mut seen = HashSet::from([rq.entry]);
    let mut stack = vec![(rq.entry, 0usize)];
    while let Some((id, i)) = stack.pop() {
        if let Some(s) = hot_succs(rq, hot, id).nth(i) {
            stack.push((id, i + 1));
            if seen.insert(s) {
                stack.push((s, 0));
            }
        } else {
            order.push(id);
        }
    }
    order.reverse();
    let at: HashMap<u32, usize> = order.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    // Dominators.
    let mut idom = vec![usize::MAX; order.len()];
    idom[0] = 0;
    loop {
        let mut changed = false;
        for (i, &id) in order.iter().enumerate().skip(1) {
            let mut new = usize::MAX;
            for p in rq.block(id).preds.iter().filter_map(|p| at.get(p)).copied().filter(|&p| idom[p] != usize::MAX) {
                if new == usize::MAX {
                    new = p;
                    continue;
                }
                let (mut a, mut b) = (p, new);
                while a != b {
                    while a > b {
                        a = idom[a];
                    }
                    while b > a {
                        b = idom[b];
                    }
                }
                new = a;
            }
            changed |= idom[i] != new;
            idom[i] = new;
        }
        if !changed {
            break;
        }
    }
    let dominates = |a: usize, mut b: usize| {
        while b > a {
            b = idom[b];
        }
        a == b
    };
    let mut bodies: BTreeMap<usize, HashSet<u32>> = BTreeMap::new();
    for (i, &id) in order.iter().enumerate() {
        for s in hot_succs(rq, hot, id).map(|s| at[&s]).filter(|&s| s <= i) {
            if !dominates(s, i) {
                return Err("a loop with two ways in".into());
            }
            let body = bodies.entry(s).or_default();
            body.insert(order[s]);
            let mut stack = vec![id];
            while let Some(id) = stack.pop() {
                if body.insert(id) {
                    stack.extend(rq.block(id).preds.iter().copied().filter(|p| at.contains_key(p)));
                }
            }
        }
    }
    let mut loops: Vec<Nest> = Vec::new();
    for (s, blocks) in bodies {
        let header = order[s];
        // Those found so far have an earlier header: the last that has this
        // one is the innermost around it.
        let parent = loops.iter().rposition(|l| l.blocks.contains(&header));
        if let Some(p) = parent {
            loops[p].inner = false;
        }
        loops.push(Nest { header, blocks, parent, inner: true, cut: Cut::No, cost: 0, yields: None, live: Vec::new(), tail: HashSet::new() });
    }
    let mut loop_of = HashMap::new();
    for (i, l) in loops.iter().enumerate() {
        for &b in &l.blocks {
            loop_of.insert(b, i);
        }
    }
    let headed = loops.iter().enumerate().map(|(i, l)| (l.header, i)).collect();
    Ok((loops, loop_of, headed))
}

/// The values of a block in an order that runs each after its arguments, and
/// each read of memory before the next write.
fn schedule(rq: &Request, b: &Block) -> Result<Vec<u32>, String> {
    let here: HashSet<u32> = b.values.iter().copied().filter(|&id| rq.value(id).op != "Phi").collect();
    let memory = |v: &Value| v.args.iter().map(|&a| rq.resolve(a)).find(|a| a.ty == Ty::Mem).map(|a| a.id);
    // What makes another memory: a call does too.
    let writes = |v: &Value| v.ty == Ty::Mem || calls(v);
    let mut readers: HashMap<u32, Vec<u32>> = HashMap::new();
    for &id in &here {
        let v = rq.value(id);
        if !writes(v)
            && let Some(m) = memory(v)
        {
            readers.entry(m).or_default().push(id);
        }
    }
    for list in readers.values_mut() {
        list.sort_unstable();
    }
    let mut done = HashSet::new();
    let mut open = HashSet::new();
    let mut out = Vec::new();
    for &id in &b.values {
        let mut stack = vec![(id, false)];
        while let Some((id, ready)) = stack.pop() {
            if done.contains(&id) || !here.contains(&id) {
                continue;
            }
            if ready {
                done.insert(id);
                out.push(id);
                continue;
            }
            if !open.insert(id) {
                return Err("a cycle".into());
            }
            stack.push((id, true));
            let v = rq.value(id);
            if writes(v)
                && let Some(before) = memory(v).and_then(|m| readers.get(&m))
            {
                stack.extend(before.iter().filter(|&&r| r != id).map(|&r| (r, false)));
            }
            stack.extend(v.args.iter().map(|&a| (a, false)));
        }
    }
    // Nil checks come first among what reads the same memory, as in Go.
    Ok(out)
}

/// Whether `v` calls a function, or Go's write barrier.
fn calls(v: &Value) -> bool {
    matches!(v.aux, Aux::Call(_)) || v.op == "WB"
}

/// The operations whose values the code is given, in their order: arguments in
/// registers, then in memory, and addresses.
const INPUTS: [&str; 5] = ["ArgIntReg", "ArgFloatReg", "Arg", "Addr", "LocalAddr"];

/// An operation that takes no instruction here.
fn free(op: &str) -> bool {
    codegen::idle(op)
        || matches!(
            op,
            "Phi" | "InitMem" | "SP" | "SB" | "ArgIntReg" | "ArgFloatReg" | "Arg" | "Addr" | "LocalAddr" | "OffPtr" | "VarDef" | "VarLive" | "MakeResult" | "Convert" | "Select0" | "Select1" | "SelectN" | "WBend" | "KeepAlive"
        )
}

/// Whether `op` computes a number, rather than moves or compares some.
fn computes(op: &str) -> bool {
    ["Add", "Sub", "Mul", "Hmul", "Div", "Mod", "And", "Or", "Xor", "Com", "Neg", "Lsh", "Rsh", "Rotate", "Bswap", "BitRev", "BitLen", "Ctz", "PopCount", "Sqrt", "FMA"]
        .iter()
        .any(|name| op.starts_with(name))
        && !op.ends_with("Ptr")
}

/// About how many cycles `v` takes of those the code may run for, when what it
/// needs is in the cache. A pointer read from memory counts for more: what it
/// points to often is not, and what follows waits for it.
fn weight(v: &Value) -> i64 {
    let op = v.op.as_str();
    if free(op) {
        return 0;
    }
    let pieces = v.aux_int.clamp(0, MAX_BULK) / 16 + 1;
    match op {
        "Zero" => pieces,
        "Move" => 2 * pieces,
        "Load" if v.ty == Ty::Ptr => 16,
        // What it calls asks the scheduler itself, or is short.
        _ if calls(v) => 24,
        "Sqrt" | "Div64F" => 20,
        "Sqrt32" | "Div32F" => 12,
        _ if op.starts_with("Div") || op.starts_with("Mod") => if v.ty.bits() == Some(64) { 40 } else { 25 },
        _ => 1,
    }
}

impl Build<'_> {
    /// The work of block `id`, once.
    fn work_of(&self, id: u32) -> i64 {
        self.rq.block(id).values.iter().map(|&v| weight(self.rq.value(v))).sum()
    }

    /// Whether the function has enough work of its own for its code to gain
    /// more than it costs to enter and leave. Calls cost what they cost in Go's
    /// code, and a loop that may end in its middle is often short.
    fn pays(&self) -> bool {
        let often = |id: &u32| self.hot.contains(id) && !self.seldom.contains(id);
        let values = |id: u32| self.rq.block(id).values.iter().map(|&v| self.rq.value(v));
        let works = |v: &&Value| !free(&v.op) && v.ty != Ty::Mem && !calls(v);
        let once = self.hot.iter().filter(|id| !self.loop_of.contains_key(id) && often(id));
        let mut once = once.flat_map(|&id| values(id)).filter(works).count();
        for (i, l) in self.loops.iter().enumerate() {
            let own: Vec<u32> = l.blocks.iter().copied().filter(|id| self.loop_of[id] == i && often(id)).collect();
            let within = || own.iter().flat_map(|&id| values(id));
            if l.cut == Cut::No && l.parent.is_none() {
                let turns = self.count(i).and_then(|c| c.turns).and_then(|n| usize::try_from(n).ok());
                once = once.saturating_add(turns.unwrap_or(0).saturating_mul(within().filter(works).count()));
            }
            let sums = within().filter(|v| computes(&v.op)).count();
            let calls = within().any(calls);
            let ends = own.iter().any(|&b| b != l.header && hot_succs(self.rq, &self.hot, b).any(|s| !l.blocks.contains(&s)));
            let long = matches!(l.cut, Cut::Strip(_)) && !ends || l.parent.is_some();
            if !calls && long || sums >= if calls { MIN_WORK } else { MIN_TURN } {
                return true;
            }
        }
        once >= MIN_WORK
    }

    /// Chooses how each loop is cut and numbers those that yield.
    fn cut_loops(&mut self) -> Result<(), String> {
        let rq = self.rq;
        let mut turns: Vec<Option<i64>> = vec![None; self.loops.len()];
        let mut whole: Vec<i64> = vec![0; self.loops.len()];
        for i in (0..self.loops.len()).rev() {
            let l = &self.loops[i];
            let own: i64 = l.blocks.iter().filter(|b| self.loop_of[b] == i).map(|&b| self.work_of(b)).sum();
            let within: Vec<usize> = (0..self.loops.len()).filter(|&k| self.loops[k].parent == Some(i)).collect();
            let bounded = within.iter().all(|&k| self.loops[k].cut == Cut::No);
            let cost = 1 + own + within.iter().filter(|&&k| self.loops[k].cut == Cut::No).map(|&k| whole[k]).sum::<i64>();
            let count = self.count(i);
            turns[i] = count.as_ref().and_then(|c| c.turns);
            let cut = match (count, turns[i]) {
                (_, Some(n)) if bounded && n.saturating_mul(cost) <= BOUNDED => {
                    whole[i] = n * cost;
                    Cut::No
                }
                (Some(c), _) if bounded && !c.wraps && c.bits >= 32 && c.step.unsigned_abs() <= 1 << 10 => Cut::Strip(c),
                _ => Cut::Fuel,
            };
            if cost > BUDGET {
                return Err(MUCH_WORK.into());
            }
            let l = &mut self.loops[i];
            (l.cut, l.cost) = (cut, cost);
        }
        // What runs once.
        let once: i64 = self.hot.iter().filter(|b| !self.loop_of.contains_key(b)).map(|&b| self.work_of(b)).sum();
        let loops = self.loops.iter().zip(&whole).filter(|(l, _)| l.parent.is_none() && l.cut == Cut::No);
        if once + loops.map(|(_, work)| work).sum::<i64>() > BUDGET {
            return Err(MUCH_WORK.into());
        }
        let mut n = 0;
        for i in 0..self.loops.len() {
            if self.loops[i].cut != Cut::No {
                n += 1;
                // With calls, the code calls the scheduler where it is.
                self.loops[i].yields = (!self.calls).then_some(n);
            }
        }
        self.fuel = self.loops.iter().any(|l| l.cut == Cut::Fuel);
        if n > 24 {
            return Err(format!("{n} loops"));
        }
        for i in 0..self.loops.len() {
            if self.loops[i].yields.is_some() {
                self.loops[i].live = self.live_at(self.loops[i].header);
            }
            let Some(parent) = self.loops[i].parent else { continue };
            // What follows in the loop around it.
            let (outer, l) = (&self.loops[parent], &self.loops[i]);
            let mut tail = l.blocks.clone();
            let mut stack: Vec<u32> = l.blocks.iter().copied().collect();
            while let Some(b) = stack.pop() {
                let next = hot_succs(rq, &self.hot, b).filter(|s| outer.blocks.contains(s) && *s != outer.header);
                stack.extend(next.filter(|&s| tail.insert(s)));
            }
            self.loops[i].tail = tail;
        }
        Ok(())
    }

    /// Declines a function with a number made from a pointer live where it
    /// yields. The garbage collector may run there, and the stack may move: Go
    /// keeps what a pointer points to, and corrects one to the stack, but a
    /// number stays what it was. Go's own `for _, x := range s` has one when
    /// the elements of `s` have another size than 1, 2, 4 and 8 bytes: the
    /// address of the next one. Go's compiler makes it a pointer again before
    /// anything may stop the loop.
    fn keep_pointers(&mut self) -> Result<(), String> {
        let rq = self.rq;
        let values: Vec<&Value> = rq.blocks.iter().filter(|b| self.hot.contains(&b.id)).flat_map(|b| &b.values).map(|&v| rq.value(v)).collect();
        // Through copies, phis and arithmetic, until it is a pointer again or
        // only says whether two are equal.
        let mut hidden: HashSet<u32> = HashSet::new();
        loop {
            let before = hidden.len();
            for v in &values {
                let number = !matches!(v.ty, Ty::Ptr | Ty::Mem | Ty::Bool | Ty::Results) && !v.op.contains("Load");
                if number && v.args.iter().any(|a| rq.value(*a).ty == Ty::Ptr || hidden.contains(a)) {
                    hidden.insert(v.id);
                }
            }
            if hidden.len() == before {
                break;
            }
        }
        if self.loops.iter().filter(|l| l.yields.is_some()).flat_map(|l| &l.live).any(|v| hidden.contains(v)) {
            return Err("a number made from a pointer is live where a loop yields".into());
        }
        self.hidden = hidden;
        Ok(())
    }

    /// The counter of loop `i`, when its header decides by one whether to go
    /// on.
    fn count(&self, i: usize) -> Option<Count> {
        let (rq, l) = (self.rq, &self.loops[i]);
        let h = rq.block(l.header);
        let (&[inside, outside], &[control]) = (h.succs.as_slice(), h.controls.as_slice()) else { return None };
        if h.kind != "If" || !l.blocks.contains(&inside) || l.blocks.contains(&outside) || !self.hot.contains(&outside) {
            return None;
        }
        // The header runs again after a yield.
        if h.values.iter().map(|&v| rq.value(v)).any(|v| calls(v) || matches!(v.op.as_str(), "Store" | "Zero" | "Move")) {
            return None;
        }
        let c = rq.resolve(control);
        let &[x, y] = c.args.as_slice() else { return None };
        let or_equal = match codegen::compare(&c.op)? {
            "slt" | "ult" => false,
            "sle" | "ule" => true,
            _ => return None,
        };
        let signed = !c.op.ends_with('U');
        let (x, y) = (rq.resolve(x), rq.resolve(y));
        let counter = |v: &Value| -> Option<i64> {
            if v.op != "Phi" || rq.home(v.id) != l.header {
                return None;
            }
            let mut step = None;
            for (&p, &a) in h.preds.iter().zip(&v.args) {
                if !l.blocks.contains(&p) {
                    continue;
                }
                let next = rq.resolve(a);
                let &[a, b] = next.args.as_slice() else { return None };
                let by = match next.op.strip_suffix(char::is_numeric).map(|o| o.trim_end_matches(char::is_numeric)) {
                    Some("Add") if rq.resolve(a).id == v.id => rq.constant(b)?,
                    Some("Add") if rq.resolve(b).id == v.id => rq.constant(a)?,
                    Some("Sub") if rq.resolve(a).id == v.id => rq.constant(b)?.checked_neg()?,
                    _ => return None,
                };
                if *step.get_or_insert(by) != by {
                    return None;
                }
            }
            step
        };
        let invariant = |v: &Value| !l.blocks.contains(&rq.home(v.id)) || rq.constant(v.id).is_some();
        let (iv, bound, step) = match (counter(x), counter(y)) {
            (Some(step), _) if step > 0 && invariant(y) => (x, y, step),
            (_, Some(step)) if step < 0 && invariant(x) => (y, x, step),
            _ => return None,
        };
        let bits = iv.ty.bits()?;
        // The last number from which the loop takes one more step: one next to
        // the bound, or the bound.
        let (low, high) = if signed { (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1) } else { (0, (1i128 << bits) - 1) };
        let wraps = match rq.constant(bound.id).map(i128::from).filter(|end| (low..=high).contains(end)) {
            Some(end) => {
                let last = if or_equal { end } else { end - i128::from(step.signum()) };
                !(low..=high).contains(&(last + i128::from(step)))
            }
            None => or_equal || step.unsigned_abs() != 1,
        };
        // The number of turns, when it starts and ends with a constant.
        let mut starts = h.preds.iter().zip(&iv.args).filter(|(p, _)| !l.blocks.contains(p)).map(|(_, &a)| rq.constant(a));
        let turns = match (starts.next(), starts.next(), rq.constant(bound.id)) {
            (Some(Some(start)), None, Some(end)) if !wraps && (signed || start >= 0 && end >= 0) => {
                let room = if step > 0 { end.checked_sub(start) } else { start.checked_sub(end) };
                room.map(|room| if room < 0 { 0 } else { room / step.abs() + 1 })
            }
            _ => None,
        };
        Some(Count { iv: iv.id, bound: bound.id, step, or_equal, signed, bits, wraps, turns })
    }

    /// Whether `id` is there at any time without being computed: a constant,
    /// or an input.
    fn given(&self, id: u32) -> bool {
        let op = self.rq.resolve(id).op.as_str();
        op.starts_with("Const") || matches!(op, "ArgIntReg" | "ArgFloatReg" | "Arg" | "Addr" | "LocalAddr" | "SP" | "SB" | "InitMem")
    }

    /// The values a use of `v` needs: itself, or those of which it is another
    /// name.
    fn needed(&self, id: u32, out: &mut Vec<Var>) {
        let v = self.rq.resolve(id);
        if v.ty == Ty::Mem || v.ty == Ty::Results || self.given(v.id) {
            return;
        }
        out.push(v.id);
    }

    /// What is live at the start of block `header`, its phis included.
    fn live_at(&self, header: u32) -> Vec<u32> {
        let rq = self.rq;
        let mut live: BTreeSet<u32> = BTreeSet::new();
        // A value is live when a use is reached from here without passing its
        // definition, which dominates its uses: when its block is passed, the
        // definition is too, unless it is this very block.
        let mut reached = HashSet::new();
        let mut stack = vec![header];
        while let Some(b) = stack.pop() {
            if reached.insert(b) {
                stack.extend(hot_succs(rq, &self.hot, b));
            }
        }
        let mut uses: Vec<(u32, u32)> = Vec::new(); // a value, and the block it is used in
        let used = |id: u32, at: u32, uses: &mut Vec<(u32, u32)>| {
            let mut vars = Vec::new();
            self.needed(id, &mut vars);
            uses.extend(vars.into_iter().map(|v| (v, at)));
        };
        for &id in &reached {
            let b = rq.block(id);
            for &v in &b.values {
                let v = rq.value(v);
                if v.op == "Phi" {
                    for (&p, &a) in b.preds.iter().zip(&v.args) {
                        if reached.contains(&p) && v.ty != Ty::Mem {
                            used(a, p, &mut uses);
                        }
                    }
                } else {
                    for &a in &v.args {
                        used(a, id, &mut uses);
                    }
                }
            }
            for &c in &b.controls {
                used(c, id, &mut uses);
            }
            for (_, v) in self.cold_uses(id) {
                used(v, id, &mut uses);
            }
        }
        for (v, at) in uses {
            if live.contains(&v) {
                continue;
            }
            let home = rq.home(v);
            if home == header {
                if rq.value(v).op == "Phi" {
                    live.insert(v);
                }
                continue;
            }
            // Is the block of the use reached without passing its home?
            let mut seen = HashSet::from([header]);
            let mut stack = vec![header];
            let mut found = at == header;
            while let Some(b) = stack.pop().filter(|_| !found) {
                for s in hot_succs(rq, &self.hot, b) {
                    if s != home && seen.insert(s) {
                        found |= s == at;
                        stack.push(s);
                    }
                }
            }
            if found {
                live.insert(v);
            }
        }
        for &v in &rq.block(header).values {
            let v = rq.value(v);
            if v.op == "Phi" && v.ty != Ty::Mem {
                live.insert(v.id);
            }
        }
        live.into_iter().collect()
    }

    /// The values that Go's code behind the exits of block `id` takes: the
    /// exit's successor index and each value.
    fn cold_uses(&self, id: u32) -> Vec<(usize, u32)> {
        let b = self.rq.block(id);
        let cold = b.succs.iter().enumerate().filter(|(_, s)| !self.hot.contains(s));
        cold.flat_map(|(i, _)| self.behind(id, i).unwrap_or_default().into_iter().map(move |v| (i, v))).collect()
    }

    /// The values of hot blocks that the blocks behind successor `succ` of
    /// block `from` use.
    fn behind(&self, from: u32, succ: usize) -> Result<Vec<u32>, String> {
        let rq = self.rq;
        let first = rq.block(from).succs[succ];
        let mut blocks = HashSet::from([first]);
        let mut stack = vec![first];
        while let Some(b) = stack.pop() {
            stack.extend(rq.block(b).succs.iter().copied().filter(|&s| blocks.insert(s)));
            if blocks.len() > MAX_COLD {
                return Err("a long way to a panic".into());
            }
        }
        let mut out = BTreeSet::new();
        let mut take = |id: u32| {
            let v = rq.resolve(id);
            if !blocks.contains(&rq.home(v.id)) && v.ty != Ty::Mem && !matches!(v.op.as_str(), "Addr" | "LocalAddr" | "SP" | "SB" | "InitMem") && !v.op.starts_with("Const") {
                out.insert(v.id);
            }
        };
        // Which of the edges from here to the first block this one is.
        let nth = rq.block(from).succs[..succ].iter().filter(|&&s| s == first).count();
        for &id in &blocks {
            let b = rq.block(id);
            for &v in &b.values {
                let v = rq.value(v);
                if v.op == "Phi" {
                    let mut seen = 0;
                    for (&p, &a) in b.preds.iter().zip(&v.args) {
                        let this = id == first && p == from && { seen += 1; seen == nth + 1 };
                        if blocks.contains(&p) || this {
                            take(a);
                        }
                    }
                } else {
                    v.args.iter().for_each(|&a| take(a));
                }
            }
            b.controls.iter().for_each(|&c| take(c));
        }
        Ok(out.into_iter().collect())
    }

    /// Decides for each variable on the stack whether it lives in the code's
    /// own frame, where the optimizer keeps its elements in registers, or
    /// stays where it is, reached through its address.
    fn place_locals(&mut self) -> Result<(), String> {
        let rq = self.rq;
        let mut sizes: BTreeMap<i64, i64> = BTreeMap::new();
        let mut elsewhere: HashSet<i64> = HashSet::new();
        for b in &rq.blocks {
            for v in b.values.iter().map(|&v| rq.value(v)).filter(|v| v.op == "LocalAddr") {
                let Some(l) = rq.local(v) else {
                    if self.hot.contains(&b.id) {
                        return Err("a variable on the stack".into());
                    }
                    continue;
                };
                if self.hot.contains(&b.id) {
                    if l.pointers {
                        // The collector finds them in Go's frame only.
                        elsewhere.insert(l.index);
                    }
                    sizes.insert(l.index, l.size);
                } else {
                    elsewhere.insert(l.index);
                }
            }
        }
        // Every use must be an access at a known place.
        let mut base: HashMap<u32, (i64, i64)> = HashMap::new();
        let ids: Vec<u32> = rq.blocks.iter().filter(|b| self.hot.contains(&b.id)).flat_map(|b| b.values.iter().copied()).collect();
        for _ in 0..8 {
            for &id in &ids {
                let v = rq.value(id);
                let known = match v.op.as_str() {
                    "LocalAddr" => rq.local(v).map(|l| (l.index, 0)),
                    "OffPtr" => v.args.first().and_then(|a| base.get(a)).map(|&(l, at)| (l, at + v.aux_int)),
                    "Copy" => v.args.first().and_then(|a| base.get(a)).copied(),
                    _ => None,
                };
                if let Some(known) = known {
                    base.insert(id, known);
                }
            }
        }
        for &id in &ids {
            let v = rq.value(id);
            for (i, a) in v.args.iter().enumerate() {
                let Some(&(l, at)) = base.get(a) else { continue };
                let size = match (v.op.as_str(), i) {
                    ("OffPtr" | "Copy", _) => continue,
                    ("Load", 0) => v.ty.size(),
                    ("Store", 0) => rq.value(v.args[1]).ty.size(),
                    ("Zero", 0) | ("Move", _) => Some(v.aux_int),
                    _ => None,
                };
                let inside = size.is_some_and(|s| at >= 0 && s <= sizes[&l] && at <= sizes[&l] - s);
                if !inside {
                    elsewhere.insert(l);
                }
            }
        }
        for b in rq.blocks.iter().filter(|b| self.hot.contains(&b.id)) {
            elsewhere.extend(b.controls.iter().filter_map(|c| base.get(c)).map(|&(l, _)| l));
            elsewhere.extend(self.cold_uses(b.id).iter().filter_map(|(_, v)| base.get(v)).map(|&(l, _)| l));
        }
        // What the frame holds is lost when the code yields.
        for l in self.loops.iter().filter(|l| l.yields.is_some()) {
            for &local in sizes.keys() {
                if !elsewhere.contains(&local) && self.kept(local, l.header, &base) {
                    elsewhere.insert(local);
                }
            }
        }
        let mut frame = 0;
        for (index, size) in sizes {
            if !elsewhere.contains(&index) && frame + size <= 1024 {
                frame += size;
                self.locals.insert(index, self.slots.len());
                self.slots.push((size + 7) & !7);
            }
        }
        self.framed = base.iter().filter(|(_, (l, _))| self.locals.contains_key(l)).map(|(&v, _)| v).collect();
        Ok(())
    }

    /// Whether what `local` holds at the start of block `from` may be read.
    fn kept(&self, local: i64, from: u32, base: &HashMap<u32, (i64, i64)>) -> bool {
        let rq = self.rq;
        let mut seen = HashSet::from([from]);
        let mut stack = vec![from];
        while let Some(b) = stack.pop() {
            let mut gone = false;
            for &id in &self.order[&b] {
                let v = rq.value(id);
                if v.op == "VarDef" && rq.local(v).is_some_and(|l| l.index == local) {
                    gone = true;
                    break;
                }
                if matches!(v.op.as_str(), "Load" | "Store" | "Move" | "Zero") && v.args.iter().any(|a| base.get(a).is_some_and(|&(l, _)| l == local)) {
                    return true;
                }
            }
            if !gone {
                stack.extend(hot_succs(rq, &self.hot, b).filter(|&s| seen.insert(s)));
            }
        }
        false
    }

    // ------------------------------------------------------------ the graph

    fn name(&mut self, ty: &'static str) -> Name {
        self.types.push(ty);
        self.holds.push(Holds::Number);
        self.alias.push(None);
        self.types.len() - 1
    }

    /// Notes what name `n` of variable `var` holds.
    fn note(&mut self, var: Var, n: Name) {
        if !self.calls || var & (FUEL | LIMIT) != 0 {
            return;
        }
        let v = self.rq.value(var & !(FIRST | SECOND));
        if self.hidden.contains(&v.id) {
            self.holds[n] = Holds::Hidden;
        } else if v.ty == Ty::Ptr && !self.framed.contains(&v.id) {
            self.holds[n] = Holds::Pointer;
        }
    }

    /// Makes name `n` the value of `var` from here on in node `at`.
    fn define(&mut self, at: usize, var: Var, n: Name) {
        self.note(var, n);
        self.nodes[at].defs.insert(var, n);
    }

    fn resolve(&self, mut n: Name) -> Name {
        while let Some(m) = self.alias[n] {
            n = m;
        }
        n
    }

    fn node(&mut self, cold: bool) -> Result<usize, String> {
        if self.nodes.len() >= MAX_NODES {
            return Err("too much code".into());
        }
        self.nodes.push(Node {
            cold,
            phis: Vec::new(),
            params: Vec::new(),
            text: String::new(),
            defs: HashMap::new(),
            needs: HashMap::new(),
            consts: HashMap::new(),
            preds: Vec::new(),
            end: End::None,
        });
        Ok(self.nodes.len() - 1)
    }

    /// Appends `inst` to node `at`: the name of its result.
    fn push(&mut self, at: usize, ty: &'static str, inst: &str) -> Name {
        let n = self.name(ty);
        self.nodes[at].text += &format!("  %{n}% = {inst}\n");
        n
    }

    fn effect(&mut self, at: usize, inst: &str) {
        self.nodes[at].text += &format!("  {inst}\n");
    }

    fn int(&mut self, at: usize, ty: &'static str, value: i64) -> Name {
        self.push(at, ty, &format!("iconst.{ty} {value}"))
    }

    /// The IR type of a variable.
    fn var_type(&self, var: Var) -> Result<&'static str, String> {
        if var == FUEL {
            return Ok("i64");
        }
        if var & LIMIT != 0 {
            let Cut::Strip(c) = &self.loops[(var & !LIMIT) as usize].cut else { return Err("a limit".into()) };
            return ir_type(self.rq.value(c.iv).ty);
        }
        if var & (FIRST | SECOND) != 0 {
            let v = self.rq.value(var & !(FIRST | SECOND));
            return Ok(if v.op == "Mul64uover" && var & SECOND != 0 { "i8" } else { "i64" });
        }
        ir_type(self.rq.value(var).ty)
    }

    /// The name of variable `var` at this point of node `at`.
    fn read(&mut self, at: usize, var: Var) -> Result<Name, String> {
        if let Some(&n) = self.nodes[at].defs.get(&var) {
            return Ok(n);
        }
        let mut var = var;
        if var & (FUEL | LIMIT | FIRST | SECOND) == 0 {
            let v = self.rq.resolve(var);
            var = v.id;
            if let Some(&n) = self.nodes[at].defs.get(&var) {
                return Ok(n);
            }
            if let Some(&n) = self.fixed.get(&var) {
                return Ok(n);
            }
            if v.op.starts_with("Const") {
                return self.constant(at, v.id);
            }
            if self.calls && v.op == "Addr" {
                return Ok(self.symbol(at, v.id));
            }
            if self.near(v) {
                // Where it is used: across a call, the pointer it is made from
                // is enough.
                let n = self.compute(at, v)?;
                self.note(v.id, n);
                return Ok(n);
            }
            if self.given(v.id) {
                return Err(format!("operation {}", v.op));
            }
        }
        if let Some(&n) = self.nodes[at].needs.get(&var) {
            return Ok(n);
        }
        let ty = self.var_type(var)?;
        let n = self.name(ty);
        self.note(var, n);
        self.nodes[at].needs.insert(var, n);
        Ok(n)
    }

    fn constant(&mut self, at: usize, id: u32) -> Result<Name, String> {
        if let Some(&n) = self.nodes[at].consts.get(&id) {
            return Ok(n);
        }
        let v = self.rq.value(id);
        let ty = ir_type(v.ty)?;
        let n = match v.op.as_str() {
            "Const8" | "Const16" | "Const32" | "Const64" | "ConstBool" => self.int(at, ty, v.aux_int),
            "ConstNil" => self.int(at, ty, 0),
            "Const64F" => self.push(at, ty, &format!("fconst.f64 {}", v.aux_int as u64)),
            "Const32F" => {
                let bits = (f64::from_bits(v.aux_int as u64) as f32).to_bits();
                self.push(at, ty, &format!("fconst.f32 {bits}"))
            }
            op => return Err(format!("operation {op}")),
        };
        self.nodes[at].consts.insert(id, n);
        Ok(n)
    }

    fn edge(&mut self, from: usize, to: usize, args: Vec<Var>) -> Edge {
        self.nodes[to].preds.push(from);
        Edge { to, args, at: self.nodes[to].preds.len() - 1 }
    }

    /// The node of `key`, made the first time.
    fn at(&mut self, key: Key) -> Result<usize, String> {
        if let Some(&n) = self.made.get(&key) {
            return Ok(n);
        }
        let home = match key {
            Key::Block(_, id) => id,
            Key::Check(_, l) | Key::Before(_, l) => self.loops[l].header,
        };
        let n = self.node(self.seldom.contains(&home))?;
        self.nodes[n].phis = match key {
            // The check before it has them.
            Key::Block(_, id) if self.headed.get(&id).is_some_and(|&l| self.loops[l].cut == Cut::Fuel) => Vec::new(),
            _ => self.phis(home),
        };
        for phi in self.nodes[n].phis.clone() {
            let ty = self.var_type(phi)?;
            let name = self.name(ty);
            self.nodes[n].params.push(Param { name, args: Vec::new() });
            self.define(n, phi, name);
        }
        self.made.insert(key, n);
        self.work.push(key);
        Ok(n)
    }

    /// The variables that block `id` starts with.
    fn phis(&self, id: u32) -> Vec<Var> {
        let rq = self.rq;
        rq.block(id).values.iter().copied().filter(|&v| rq.value(v).op == "Phi" && rq.value(v).ty != Ty::Mem).collect()
    }

    /// The copy that block `to` belongs to when it is entered from `copy`.
    fn copy_of(&self, copy: usize, to: u32) -> usize {
        let mut copy = copy;
        while copy != 0 && !self.loops[copy - 1].tail.contains(&to) {
            // Out of the loop around, or around again: on to its own copy.
            let parent = self.loops[copy - 1].parent.expect("a copy is of a loop in another");
            copy = if self.loops[parent].parent.is_some() { parent + 1 } else { 0 };
        }
        copy
    }

    /// The edge from node `from` (of block `block` in `copy`) along the
    /// block's successor `succ`, with whatever lies between them.
    fn go(&mut self, from: usize, copy: usize, block: u32, succ: usize) -> Result<Edge, String> {
        let rq = self.rq;
        let b = rq.block(block);
        let to = b.succs[succ];
        if !self.hot.contains(&to) {
            return self.leave(from, Way::Edge { from: block, succ });
        }
        // Which of the target's predecessors this edge is.
        let nth = b.succs[..succ].iter().filter(|&&s| s == to).count();
        let target = rq.block(to);
        let mut seen = 0;
        let index = target.preds.iter().position(|&p| p == block && { seen += 1; seen == nth + 1 }).ok_or("an edge")?;
        let phis = target.values.iter().map(|&v| rq.value(v)).filter(|v| v.op == "Phi" && v.ty != Ty::Mem);
        let args = phis.map(|v| v.args.get(index).copied().ok_or("a phi")).collect::<Result<Vec<_>, _>>()?;
        // Around a loop, rather than into it.
        let target = self.copy_of(copy, to);
        let around = self.headed.get(&to).is_some_and(|&l| self.loops[l].blocks.contains(&block)) && (target == copy || !self.calls);
        self.enter(from, target, to, args, around)
    }

    /// The edge from node `from` to block `to` in `copy`, which goes `around`
    /// the loop `to` starts or into it.
    fn enter(&mut self, from: usize, copy: usize, to: u32, args: Vec<Var>, around: bool) -> Result<Edge, String> {
        let Some(&l) = self.headed.get(&to) else {
            let n = self.at(Key::Block(copy, to))?;
            return Ok(self.edge(from, n, args));
        };
        if self.calls && !around && self.loops[l].cut != Cut::No {
            let n = self.at(Key::Before(copy, l))?;
            return Ok(self.edge(from, n, args));
        }
        match self.loops[l].cut.clone() {
            Cut::No => {
                let n = self.at(Key::Block(copy, to))?;
                Ok(self.edge(from, n, args))
            }
            Cut::Fuel => {
                let n = self.at(Key::Check(copy, l))?;
                Ok(self.edge(from, n, args))
            }
            Cut::Strip(count) => {
                let n = self.at(Key::Block(copy, to))?;
                if around {
                    return Ok(self.edge(from, n, args));
                }
                // Into it: set the limit first, in a node of its own.
                let between = self.node(self.nodes[from].cold)?;
                let into = self.edge(from, between, Vec::new());
                let phis = self.nodes[n].phis.clone();
                let iv = phis.iter().position(|&p| p == count.iv).ok_or("a counter")?;
                self.limit(between, l, &count, args[iv])?;
                let on = self.edge(between, n, args);
                self.nodes[between].end = End::Jump(on);
                Ok(into)
            }
        }
    }

    /// Sets the limit of loop `l`, which starts with the counter at `start`:
    /// its bound, or as far as the budget goes.
    fn limit(&mut self, at: usize, l: usize, c: &Count, start: Var) -> Result<(), String> {
        let ty = self.var_type(c.iv)?;
        let cost = self.loops[l].cost;
        let turns = (BUDGET / cost).max(1);
        let turns = 1i64 << turns.ilog2();
        let far = turns * c.step.abs();
        let (start, bound) = (self.read(at, start)?, self.read(at, c.bound)?);
        let up = c.step > 0;
        let (low, high) = if up { (start, bound) } else { (bound, start) };
        let sign = if c.signed { 's' } else { 'u' };
        let test = if c.or_equal { format!("{sign}le") } else { format!("{sign}lt") };
        let runs = self.push(at, "i8", &format!("icmp {test} %{low}%, %{high}%"));
        let room = self.push(at, ty, &format!("isub %{high}%, %{low}%"));
        let by = self.int(at, ty, far);
        let more = self.push(at, "i8", &format!("icmp {} %{room}%, %{by}%", if c.or_equal { "uge" } else { "ugt" }));
        let cut = self.push(at, "i8", &format!("band %{runs}%, %{more}%"));
        let step = self.int(at, ty, if c.or_equal { far - 1 } else { far });
        let near = self.push(at, ty, &format!("{} %{start}%, %{step}%", if up { "iadd" } else { "isub" }));
        let limit = self.push(at, ty, &format!("select %{cut}%, %{near}%, %{bound}%"));
        self.nodes[at].defs.insert(LIMIT | l as u32, limit);
        if self.fuel {
            // Pay for all its turns now.
            let room = self.push(at, ty, &format!("select %{cut}%, %{by}%, %{room}%"));
            let zero = self.int(at, ty, 0);
            let room = self.push(at, ty, &format!("select %{runs}%, %{room}%, %{zero}%"));
            let room = if ty == "i64" { room } else { self.push(at, "i64", &format!("uext.i64 %{room}%")) };
            let each = self.int(at, "i64", (cost / c.step.abs()).max(1));
            let paid = self.push(at, "i64", &format!("imul %{room}%, %{each}%"));
            let fuel = self.read(at, FUEL)?;
            let fuel = self.push(at, "i64", &format!("isub %{fuel}%, %{paid}%"));
            self.nodes[at].defs.insert(FUEL, fuel);
        }
        Ok(())
    }

    /// The edge from `from` to a node that leaves to Go.
    fn leave(&mut self, from: usize, way: Way) -> Result<Edge, String> {
        let n = self.node(true)?;
        self.exits.push((n, way));
        Ok(self.edge(from, n, Vec::new()))
    }

    /// The edge from `from` to a node that yields at loop `l`, in `copy`.
    fn pause(&mut self, from: usize, copy: usize, l: usize) -> Result<Edge, String> {
        let n = self.node(true)?;
        if self.calls {
            let edge = self.edge(from, n, Vec::new());
            let site = self.sites.len();
            self.declared.insert(format!("@c{site}() gocc"));
            self.effect(n, &format!("call @c{site}()"));
            self.sites.push(Site { value: PAUSE, how: Some(How::Static), safepoint: true, mask: 0 });
            if self.fuel {
                let fuel = self.int(n, "i64", BUDGET);
                self.nodes[n].defs.insert(FUEL, fuel);
            }
            let header = self.loops[l].header;
            let phis = self.phis(header);
            let on = self.enter(n, copy, header, phis, matches!(self.loops[l].cut, Cut::Fuel))?;
            self.nodes[n].end = End::Jump(on);
            return Ok(edge);
        }
        self.yielding.push((n, l));
        Ok(self.edge(from, n, Vec::new()))
    }

    /// Writes what runs before loop `l` in a function with calls.
    fn before(&mut self, copy: usize, l: usize) -> Result<(), String> {
        let at = self.made[&Key::Before(copy, l)];
        let (header, phis) = (self.loops[l].header, self.nodes[at].phis.clone());
        let on = match self.loops[l].cut.clone() {
            Cut::Strip(count) => {
                self.limit(at, l, &count, count.iv)?;
                let n = self.at(Key::Block(copy, header))?;
                self.edge(at, n, phis)
            }
            _ => {
                let n = self.at(Key::Check(copy, l))?;
                self.edge(at, n, phis)
            }
        };
        self.nodes[at].end = End::Jump(on);
        Ok(())
    }

    /// Writes the check before the header of loop `l`.
    fn check(&mut self, copy: usize, l: usize) -> Result<(), String> {
        let at = self.made[&Key::Check(copy, l)];
        let fuel = self.read(at, FUEL)?;
        let cost = self.int(at, "i64", self.loops[l].cost);
        let left = self.push(at, "i64", &format!("isub %{fuel}%, %{cost}%"));
        self.nodes[at].defs.insert(FUEL, left);
        let zero = self.int(at, "i64", 0);
        let spent = self.push(at, "i8", &format!("icmp slt %{left}%, %{zero}%"));
        let pause = self.pause(at, copy, l)?;
        let header = self.at(Key::Block(copy, self.loops[l].header))?;
        let on = self.edge(at, header, Vec::new());
        self.nodes[at].end = End::If(spent, pause, on);
        Ok(())
    }

    /// Writes block `id` of `copy`.
    fn block(&mut self, copy: usize, id: u32) -> Result<(), String> {
        let rq = self.rq;
        let b = rq.block(id);
        let mut at = self.made[&Key::Block(copy, id)];
        for v in self.order[&id].clone() {
            at = self.value(at, rq.value(v))?;
        }
        let strip = self.headed.get(&id).copied().filter(|&l| matches!(self.loops[l].cut, Cut::Strip(_)));
        let end = match (b.kind.as_str(), b.succs.len(), b.controls.as_slice()) {
            ("Plain", 1, _) => End::Jump(self.go(at, copy, id, 0)?),
            ("If", 2, &[control]) => {
                if let Some(l) = strip
                    && let Cut::Strip(c) = self.loops[l].cut.clone()
                {
                    // To the limit, and then see whether it is the bound.
                    let (iv, limit, bound) = (self.read(at, c.iv)?, self.read(at, LIMIT | l as u32)?, self.read(at, c.bound)?);
                    let test = format!("{}{}", if c.signed { 's' } else { 'u' }, if c.or_equal { "le" } else { "lt" });
                    let compare = |iv: Name, end: Name| if c.step > 0 { format!("icmp {test} %{iv}%, %{end}%") } else { format!("icmp {test} %{end}%, %{iv}%") };
                    let on = self.push(at, "i8", &compare(iv, limit));
                    let body = self.go(at, copy, id, 0)?;
                    let after = self.node(self.nodes[at].cold)?;
                    let out = self.edge(at, after, Vec::new());
                    let more = self.push(after, "i8", &compare(iv, bound));
                    self.nodes[after].needs.clear();
                    // Both names come from the node before, the only way here.
                    let pause = self.pause(after, copy, l)?;
                    let exit = self.go(after, copy, id, 1)?;
                    self.nodes[after].end = End::If(more, pause, exit);
                    self.nodes[at].end = End::If(on, body, out);
                    return Ok(());
                }
                let c = self.read(at, control)?;
                let (yes, no) = (self.go(at, copy, id, 0)?, self.go(at, copy, id, 1)?);
                End::If(c, yes, no)
            }
            ("JumpTable", n, &[control]) if n > 0 => {
                let index = self.read(at, control)?;
                let edges = (0..n).map(|i| self.go(at, copy, id, i)).collect::<Result<Vec<_>, _>>()?;
                End::Switch(index, edges)
            }
            ("Ret", 0, &[result]) => {
                let mr = rq.resolve(result);
                let Some((&memory, results)) = mr.args.split_last() else { return Err("a return".into()) };
                if mr.op != "MakeResult" || rq.value(memory).ty != Ty::Mem {
                    return Err("a return".into());
                }
                self.returns.push((at, results.to_vec()));
                return Ok(());
            }
            (kind, _, _) => return Err(format!("a block of kind {kind}")),
        };
        self.nodes[at].end = end;
        Ok(())
    }

    // ------------------------------------------------------------ operations

    /// Whether `v` is the address of a part of what a pointer points to, which
    /// code with calls makes again at each use.
    fn near(&self, v: &Value) -> bool {
        self.calls && v.op == "OffPtr" && !self.framed.contains(&v.id)
    }

    /// In a leaf consisting of loads from the initial memory, Go can
    /// check an argument before entering the code. Require the first
    /// memory use to be the only check and keep its original position.
    fn entry_check(&self, check: &Value) -> bool {
        let rq = self.rq;
        let [b] = rq.blocks.as_slice() else { return false };
        let [ptr, mem] = check.args.as_slice() else { return false };
        if b.kind != "Ret"
            || self.calls
            || check.ty != Ty::Ptr
            || rq.value(*ptr).op != "ArgIntReg"
            || rq.value(*ptr).ty != Ty::Ptr
            || rq.value(*mem).op != "InitMem"
        {
            return false;
        }
        let mut uses = self.order[&b.id].iter().map(|&id| rq.value(id)).filter(|v| v.args.iter().any(|&a| rq.resolve(a).ty == Ty::Mem));
        uses.next().is_some_and(|v| v.id == check.id) && uses.all(|v| matches!(v.op.as_str(), "Load" | "MakeResult"))
    }

    /// Writes the operation of `v` in node `at`; the node that goes on.
    fn value(&mut self, at: usize, v: &Value) -> Result<usize, String> {
        let op = v.op.as_str();
        if v.ty == Ty::Mem {
            self.memory(at, v)?;
            return Ok(at);
        }
        if calls(v) {
            self.call(at, v)?;
            return Ok(at);
        }
        if op == "SelectN" {
            // Defined with its call.
            return Ok(at);
        }
        if self.given(v.id) || self.near(v) || matches!(op, "Copy" | "MakeResult" | "InlMark" | "PanicBounds") {
            return Ok(at);
        }
        if op == "NilCheck" {
            let ptr = arg(v, 0)?;
            let p = self.read(at, ptr)?;
            // Pass the checked value in the argument's register. It is the
            // same pointer, and no panic status or exit dispatch is needed.
            if self.entry_check(v)
                && let Some(input) = self.inputs.iter_mut().find(|id| **id == ptr)
            {
                *input = v.id;
                self.nodes[at].defs.insert(v.id, p);
                return Ok(at);
            }
            let zero = self.int(at, "i64", 0);
            let nil = self.push(at, "i8", &format!("icmp eq %{p}%, %{zero}%"));
            let next = self.node(self.nodes[at].cold)?;
            let out = self.leave(at, Way::Nil { check: v.id })?;
            let on = self.edge(at, next, Vec::new());
            self.nodes[at].end = End::If(nil, out, on);
            self.nodes[next].defs.insert(v.id, p);
            self.nodes[at].defs.insert(v.id, p);
            return Ok(next);
        }
        if self.calls && op == "Convert" {
            // A name of its own: it does not hold what the other does.
            let (x, zero) = (self.read(at, arg(v, 0)?)?, self.int(at, "i64", 0));
            let n = self.push(at, "i64", &format!("iadd %{x}%, %{zero}%"));
            self.define(at, v.id, n);
            return Ok(at);
        }
        let n = match self.tuple(at, v)? {
            Some(()) => return Ok(at),
            None => self.compute(at, v)?,
        };
        self.define(at, v.id, n);
        Ok(at)
    }

    /// The operations with two results, kept apart as two variables.
    fn tuple(&mut self, at: usize, v: &Value) -> Result<Option<()>, String> {
        let (first, second) = match v.op.as_str() {
            "Mul64uhilo" => {
                let (x, y) = (self.read(at, arg(v, 0)?)?, self.read(at, arg(v, 1)?)?);
                (self.push(at, "i64", &format!("umulhi %{x}%, %{y}%")), self.push(at, "i64", &format!("imul %{x}%, %{y}%")))
            }
            "Mul64uover" => {
                let (x, y) = (self.read(at, arg(v, 0)?)?, self.read(at, arg(v, 1)?)?);
                let high = self.push(at, "i64", &format!("umulhi %{x}%, %{y}%"));
                let zero = self.int(at, "i64", 0);
                (self.push(at, "i64", &format!("imul %{x}%, %{y}%")), self.push(at, "i8", &format!("icmp ne %{high}%, %{zero}%")))
            }
            op @ ("Add64carry" | "Sub64borrow") => {
                let (x, y, c) = (self.read(at, arg(v, 0)?)?, self.read(at, arg(v, 1)?)?, self.read(at, arg(v, 2)?)?);
                let add = op == "Add64carry";
                let inst = if add { "iadd" } else { "isub" };
                let a = self.push(at, "i64", &format!("{inst} %{x}%, %{y}%"));
                let r = self.push(at, "i64", &format!("{inst} %{a}%, %{c}%"));
                let (o1, o2) = if add { (format!("%{a}%, %{x}%"), format!("%{r}%, %{a}%")) } else { (format!("%{x}%, %{y}%"), format!("%{a}%, %{c}%")) };
                let o1 = self.push(at, "i8", &format!("icmp ult {o1}"));
                let o2 = self.push(at, "i8", &format!("icmp ult {o2}"));
                let o = self.push(at, "i8", &format!("bor %{o1}%, %{o2}%"));
                (r, self.push(at, "i64", &format!("uext.i64 %{o}%")))
            }
            "Select0" | "Select1" => {
                let t = self.rq.resolve(arg(v, 0)?).id;
                let n = self.read(at, t | if v.op == "Select0" { FIRST } else { SECOND })?;
                self.define(at, v.id, n);
                return Ok(Some(()));
            }
            _ => return Ok(None),
        };
        self.define(at, v.id | FIRST, first);
        self.define(at, v.id | SECOND, second);
        Ok(Some(()))
    }

    fn compute(&mut self, at: usize, v: &Value) -> Result<Name, String> {
        let op = v.op.as_str();
        let ty = ir_type(v.ty).map_err(|_| format!("operation {op}"))?;
        let unsupported = || Err(format!("operation {op}"));
        let mut x = Vec::new();
        for &a in &v.args {
            if self.rq.value(a).ty != Ty::Mem {
                x.push(self.read(at, a)?);
            }
        }
        let kinds: Vec<&'static str> = x.iter().map(|&n| self.types[n]).collect();
        let is_float = |ty: &str| ty.starts_with('f');
        // The operations on integers the kernels know too. The value may be
        // narrower than the operation: the rest of its result is not used.
        if let (Some(name), &[a, b]) = (codegen::binary(op), x.as_slice())
            && !is_float(ty)
        {
            let b = if name == "rotl" { self.resize(at, b, kinds[0]) } else { b };
            let n = self.push(at, kinds[0], &format!("{name} %{a}%, %{b}%"));
            return Ok(self.resize(at, n, ty));
        }
        if let (Some(name), &[a]) = (codegen::unary(op), x.as_slice())
            && !is_float(ty)
        {
            let n = self.push(at, kinds[0], &format!("{name}.{} %{a}%", kinds[0]));
            return Ok(self.resize(at, n, ty));
        }
        if let (Some(cc), &[a, b]) = (codegen::compare(op), x.as_slice()) {
            return Ok(self.push(at, "i8", &format!("icmp {cc} %{a}%, %{b}%")));
        }
        if let (Some(name), &[a]) = (codegen::conversion(op), x.as_slice()) {
            return Ok(self.push(at, ty, &format!("{name}.{ty} %{a}%")));
        }
        if let (Some((kind, bits, _)), &[a, b]) = (codegen::shift(op), x.as_slice()) {
            let n = self.shift(at, kind, i64::from(bits), kinds[0], a, b, v.aux_int != 0);
            return Ok(self.resize(at, n, ty));
        }
        if let Some((name, width)) = op.strip_suffix('F').and_then(|o| o.strip_suffix("64").map(|n| (n, "f64")).or_else(|| o.strip_suffix("32").map(|n| (n, "f32")))) {
            let cc = match name {
                "Less" => Some("lt"),
                "Leq" => Some("le"),
                "Eq" => Some("eq"),
                "Neq" => Some("ne"),
                _ => None,
            };
            if let (Some(cc), &[a, b]) = (cc, x.as_slice()) {
                return Ok(self.push(at, "i8", &format!("fcmp {cc} %{a}%, %{b}%")));
            }
            let inst = match (name, x.as_slice()) {
                ("Add" | "Sub", &[a, b]) => match self.fuse(at, v)? {
                    Some(n) => return Ok(n),
                    None => format!("{} %{a}%, %{b}%", if name == "Add" { "fadd" } else { "fsub" }),
                },
                ("Mul", &[a, b]) => format!("fmul %{a}%, %{b}%"),
                ("Div", &[a, b]) => format!("fdiv %{a}%, %{b}%"),
                ("Neg", &[a]) => format!("fneg.{ty} %{a}%"),
                // Rounds to the precision it has: it keeps Go from fusing.
                ("Round", &[a]) => return Ok(a),
                ("Cvt32to" | "Cvt64to", &[a]) => format!("stof.{ty} %{a}%"),
                ("Cvt32Uto" | "Cvt64Uto", &[a]) => format!("utof.{ty} %{a}%"),
                ("Cvt64Fto", &[a]) if ty == "f32" => format!("fdemote.f32 %{a}%"),
                ("Cvt32Fto", &[a]) if ty == "f64" => format!("fpromote.f64 %{a}%"),
                ("Min" | "Max", &[a, b]) if self.rq.target.arch == Arch::Arm64 => {
                    // FMIN, FMAX Dd, Dn, Dm.
                    let word = 0x1e20_4800u32 | u32::from(name == "Min") << 12 | u32::from(width == "f64") << 22;
                    return Ok(self.raw(at, word, "Dnm", ty, &[a, b]));
                }
                _ => return unsupported(),
            };
            return Ok(self.push(at, ty, &inst));
        }
        let inst = match (op, x.as_slice()) {
            ("Convert" | "CvtBoolToUint8", &[a]) => return Ok(a),
            ("AddPtr", &[a, b]) => format!("iadd %{a}%, %{b}%"),
            ("SubPtr", &[a, b]) => format!("isub %{a}%, %{b}%"),
            ("OffPtr", &[a]) => {
                let by = self.int(at, "i64", v.aux_int);
                format!("iadd %{a}%, %{by}%")
            }
            ("EqPtr" | "EqB", &[a, b]) => format!("icmp eq %{a}%, %{b}%"),
            ("NeqPtr" | "NeqB", &[a, b]) => format!("icmp ne %{a}%, %{b}%"),
            ("AndB", &[a, b]) => format!("band %{a}%, %{b}%"),
            ("OrB", &[a, b]) => format!("bor %{a}%, %{b}%"),
            ("Not", &[a]) => {
                let one = self.int(at, "i8", 1);
                format!("bxor %{a}%, %{one}%")
            }
            ("IsNonNil", &[a]) => {
                let zero = self.int(at, "i64", 0);
                format!("icmp ne %{a}%, %{zero}%")
            }
            ("IsInBounds", &[a, b]) => format!("icmp ult %{a}%, %{b}%"),
            ("IsSliceInBounds", &[a, b]) => format!("icmp ule %{a}%, %{b}%"),
            ("CondSelect", &[a, b, c]) => format!("select %{c}%, %{a}%, %{b}%"),
            ("Slicemask", &[a]) => {
                let n = self.push(at, ty, &format!("ineg.{ty} %{a}%"));
                let top = self.int(at, ty, if ty == "i64" { 63 } else { 31 });
                format!("sshr %{n}%, %{top}%")
            }
            ("Hmul64", &[a, b]) => format!("smulhi %{a}%, %{b}%"),
            ("Hmul64u", &[a, b]) => format!("umulhi %{a}%, %{b}%"),
            ("Hmul32" | "Hmul32u", &[a, b]) => {
                let ext = if op == "Hmul32" { "sext" } else { "uext" };
                let a = self.push(at, "i64", &format!("{ext}.i64 %{a}%"));
                let b = self.push(at, "i64", &format!("{ext}.i64 %{b}%"));
                let p = self.push(at, "i64", &format!("imul %{a}%, %{b}%"));
                let by = self.int(at, "i64", 32);
                let h = self.push(at, "i64", &format!("ushr %{p}%, %{by}%"));
                format!("trunc.i32 %{h}%")
            }
            ("Avg64u" | "Avg32u", &[a, b]) => {
                // (a+b)/2 for a >= b, without the carry.
                let d = self.push(at, ty, &format!("isub %{a}%, %{b}%"));
                let one = self.int(at, ty, 1);
                let h = self.push(at, ty, &format!("ushr %{d}%, %{one}%"));
                format!("iadd %{h}%, %{b}%")
            }
            ("Sqrt" | "Sqrt32", &[a]) => format!("sqrt.{ty} %{a}%"),
            ("Floor", &[a]) => format!("floor.{ty} %{a}%"),
            ("Ceil", &[a]) => format!("ceil.{ty} %{a}%"),
            ("Trunc", &[a]) => format!("ftrunc.{ty} %{a}%"),
            ("RoundToEven", &[a]) => format!("nearest.{ty} %{a}%"),
            ("Round", &[a]) => format!("round.{ty} %{a}%"),
            ("Abs", &[a]) => format!("fabs.{ty} %{a}%"),
            ("Copysign", &[a, b]) => format!("fcopysign %{a}%, %{b}%"),
            ("FMA", &[a, b, c]) if self.rq.target.arch == Arch::Arm64 => {
                self.fused.insert(v.id);
                return Ok(self.raw(at, 0x1f40_0000, "Dnma", ty, &[b, a, c]));
            }
            // FCVTZS and FCVTZU: what is out of range becomes the nearest
            // number, and NaN 0. Go's amd64 code does otherwise.
            ("Cvt32Fto32" | "Cvt32Fto64" | "Cvt64Fto32" | "Cvt64Fto64", &[a]) if self.rq.target.arch == Arch::Arm64 => format!("ftos_sat.{ty} %{a}%"),
            ("Cvt32Fto32U" | "Cvt32Fto64U" | "Cvt64Fto32U" | "Cvt64Fto64U", &[a]) if self.rq.target.arch == Arch::Arm64 => format!("ftou_sat.{ty} %{a}%"),
            ("Load", &[a]) => format!("load.{ty} %{a}%"),
            _ => return self.bits_or_division(at, v, &x, &kinds, ty),
        };
        Ok(self.push(at, ty, &inst))
    }

    /// Counting and reversing bits, and division.
    fn bits_or_division(&mut self, at: usize, v: &Value, x: &[Name], kinds: &[&'static str], ty: &'static str) -> Result<Name, String> {
        let op = v.op.as_str();
        let unsupported = || Err(format!("operation {op}"));
        if let (&[a], &[from]) = (x, kinds) {
            let name = op.trim_end_matches("NonZero").trim_end_matches(char::is_numeric);
            let inst = match name {
                "Ctz" => "ctz",
                "PopCount" => "popcnt",
                "Bswap" => "bswap",
                "BitRev" => "bitrev",
                "BitLen" => "clz",
                _ => return unsupported(),
            };
            if !from.starts_with('i') || !ty.starts_with('i') {
                return unsupported();
            }
            let mut n = self.push(at, from, &format!("{inst}.{from} %{a}%"));
            if name == "BitLen" {
                let width = self.int(at, from, width_of(from));
                n = self.push(at, from, &format!("isub %{width}%, %{n}%"));
            }
            return Ok(self.resize(at, n, ty));
        }
        let (name, unsigned) = match op.strip_suffix('u') {
            Some(op) => (op, true),
            None => (op, false),
        };
        let name = name.trim_end_matches(char::is_numeric);
        let &[a, b] = x else { return unsupported() };
        if !matches!(name, "Div" | "Mod") || !ty.starts_with('i') || kinds[1] != ty {
            return unsupported();
        }
        self.divides = true;
        let inst = match (name, unsigned) {
            ("Div", true) => "udiv",
            ("Div", false) => "sdiv",
            (_, true) => "urem",
            _ => "srem",
        };
        if width_of(ty) < 32 {
            // No quotient of these is out of range in 32 bits.
            let ext = if unsigned { "uext" } else { "sext" };
            let a = self.push(at, "i32", &format!("{ext}.i32 %{a}%"));
            let b = self.push(at, "i32", &format!("{ext}.i32 %{b}%"));
            let q = self.push(at, "i32", &format!("{inst} %{a}%, %{b}%"));
            return Ok(self.resize(at, q, ty));
        }
        let constant = self.rq.constant(v.args[1]);
        if !unsigned && constant.is_none() && self.rq.target.arch == Arch::Arm64 {
            // SDIV Rd, Rn, Rm: the smallest number divided by -1 is itself, as
            // in Go.
            let q = self.raw(at, 0x1ac0_0c00 | u32::from(ty == "i64") << 31, "Dnm", ty, &[a, b]);
            if name == "Div" {
                return Ok(q);
            }
            let whole = self.push(at, ty, &format!("imul %{q}%, %{b}%"));
            return Ok(self.push(at, ty, &format!("isub %{a}%, %{whole}%")));
        }
        let safe = unsigned || v.aux_int != 0 || constant.is_some_and(|c| c != -1);
        if safe {
            return Ok(self.push(at, ty, &format!("{inst} %{a}%, %{b}%")));
        }
        // The smallest number divided by -1 is itself in Go: divide by 1 then.
        let (minus, one) = (self.int(at, ty, -1), self.int(at, ty, 1));
        let is = self.push(at, "i8", &format!("icmp eq %{b}%, %{minus}%"));
        let by = self.push(at, ty, &format!("select %{is}%, %{one}%, %{b}%"));
        let q = self.push(at, ty, &format!("{inst} %{a}%, %{by}%"));
        let other = if name == "Div" { self.push(at, ty, &format!("ineg.{ty} %{a}%")) } else { self.int(at, ty, 0) };
        Ok(self.push(at, ty, &format!("select %{is}%, %{other}%, %{q}%")))
    }

    /// The sum or difference `v` fused with a product, where Go fuses it.
    fn fuse(&mut self, at: usize, v: &Value) -> Result<Option<Name>, String> {
        let rq = self.rq;
        let wide = v.op.ends_with("64F");
        let mul = if wide { "Mul64F" } else { "Mul32F" };
        let neg = if wide { "Neg64F" } else { "Neg32F" };
        // A product, and whether it is negated after.
        let product = |id: u32| -> Option<(&Value, bool)> {
            let m = rq.resolve(id);
            if m.op == mul {
                return Some((m, false));
            }
            let inner = rq.resolve(*m.args.first()?);
            (m.op == neg && (inner.op == mul || inner.op == neg)).then_some((inner, true))
        };
        let (x, y) = (arg(v, 0)?, arg(v, 1)?);
        let found = (product(x), product(y));
        if !rq.target.fuses() || matches!(found, (None, None)) {
            return Ok(None);
        }
        let depends = || Err("a fused multiplication that depends on the compiler".to_string());
        let simple = |(m, negated): (&Value, bool)| m.op == mul && !negated && m.args.iter().all(|&a| rq.resolve(a).op != neg);
        // Go's rules look at the second operand first.
        let (second, (m, negated)) = match found {
            _ if !rq.target.fma || rq.target.arch != Arch::Arm64 => return depends(),
            (Some(a), Some(b)) if !simple(a) || !simple(b) => return depends(),
            (_, Some(m)) => (true, m),
            (Some(m), None) => (false, m),
            (None, None) => return Ok(None),
        };
        if m.op != mul {
            return depends();
        }
        let ty = if wide { "f64" } else { "f32" };
        let (a, b) = (self.read(at, arg(m, 0)?)?, self.read(at, arg(m, 1)?)?);
        let z = self.read(at, if second { x } else { y })?;
        let sub = v.op.starts_with("Sub");
        // FMADD z+ab, FMSUB z-ab, FNMSUB ab-z, FNMADD -ab-z.
        let word = match (sub, second, negated) {
            (false, _, false) | (true, true, true) => 0x1f00_0000u32,
            (false, _, true) | (true, true, false) => 0x1f00_8000,
            (true, false, false) => 0x1f20_8000,
            (true, false, true) => 0x1f20_0000,
        };
        self.fused.insert(v.id);
        // The factors are the other way around in Go's instruction.
        Ok(Some(self.raw(at, word | u32::from(wide) << 22, "Dnma", ty, &[b, a, z])))
    }

    /// An AArch64 instruction, with the fields its operands are in.
    fn raw(&mut self, at: usize, word: u32, fields: &str, ty: &'static str, args: &[Name]) -> Name {
        let f = format!("@__forge_a64_raw_{word:08x}_{fields}_{}", ty.repeat(args.len() + 1));
        self.declared.insert(format!("{f}({}) -> {ty}", vec![ty; args.len()].join(", ")));
        let args: Vec<String> = args.iter().map(|n| format!("%{n}%")).collect();
        self.push(at, ty, &format!("call {f}({})", args.join(", ")))
    }

    /// `n` in a wider or narrower unsigned type.
    fn resize(&mut self, at: usize, n: Name, ty: &'static str) -> Name {
        match width_of(self.types[n]).cmp(&width_of(ty)) {
            std::cmp::Ordering::Less => self.push(at, ty, &format!("uext.{ty} %{n}%")),
            std::cmp::Ordering::Greater => self.push(at, ty, &format!("trunc.{ty} %{n}%")),
            std::cmp::Ordering::Equal => n,
        }
    }

    /// Go's shifts: an amount of the width or more shifts everything out.
    #[allow(clippy::too_many_arguments)]
    fn shift(&mut self, at: usize, kind: char, bits: i64, ty: &'static str, x: Name, y: Name, bounded: bool) -> Name {
        let op = match kind {
            'l' => "ishl",
            'u' => "ushr",
            _ => "sshr",
        };
        if bounded {
            let n = self.resize(at, y, ty);
            return self.push(at, ty, &format!("{op} %{x}%, %{n}%"));
        }
        let from = self.types[y];
        let width = self.int(at, from, bits);
        let big = self.push(at, "i8", &format!("icmp uge %{y}%, %{width}%"));
        if kind == 'r' {
            let top = self.int(at, from, bits - 1);
            let y = self.push(at, from, &format!("select %{big}%, %{top}%, %{y}%"));
            let n = self.resize(at, y, ty);
            return self.push(at, ty, &format!("sshr %{x}%, %{n}%"));
        }
        let n = self.resize(at, y, ty);
        let shifted = self.push(at, ty, &format!("{op} %{x}%, %{n}%"));
        let zero = self.int(at, ty, 0);
        self.push(at, ty, &format!("select %{big}%, %{zero}%, %{shifted}%"))
    }

    /// The operations that make a new memory.
    fn memory(&mut self, at: usize, v: &Value) -> Result<(), String> {
        match v.op.as_str() {
            // Of the variables on the stack, and of where calls were inlined;
            // the memory a call leaves.
            "InitMem" | "Copy" | "VarDef" | "VarLive" | "InlMark" | "SelectN" | "Select1" | "WBend" => return Ok(()),
            "KeepAlive" => {
                if self.calls {
                    let x = self.read(at, arg(v, 0)?)?;
                    self.effect(at, &format!("{} %{x}%", calls::KEEP));
                }
                return Ok(());
            }
            // Go's write barriers are operations of their own by now: what is
            // left to do here is to write, whatever the type.
            "Store" => {
                let Aux::Stored(ty) = v.aux else { return Err("a store of no number".into()) };
                if !matches!(ty, Ty::Int { .. } | Ty::Bool | Ty::Float(_) | Ty::Ptr) || ir_type(ty)? != ir_type(self.rq.value(arg(v, 1)?).ty)? {
                    return Err(format!("a store of type {ty:?}"));
                }
                let (to, x) = (self.read(at, arg(v, 0)?)?, self.read(at, arg(v, 1)?)?);
                self.effect(at, &format!("store %{x}%, %{to}%"));
            }
            op @ ("Zero" | "Move") => {
                // A collection may read a pointer at any time: it is written
                // at once.
                if !self.rq.plain(v) && v.aux_int % 8 != 0 {
                    return Err("memory with pointers".into());
                }
                if !(0..=MAX_BULK).contains(&v.aux_int) {
                    return Err(format!("{} bytes at once", v.aux_int));
                }
                let to = self.read(at, arg(v, 0)?)?;
                let from = if op == "Move" { Some(self.read(at, arg(v, 1)?)?) } else { None };
                let mut done = 0;
                let mut zeros: HashMap<&str, Name> = HashMap::new();
                for (ty, size) in [("v128", 16), ("i64", 8), ("i32", 4), ("i16", 2), ("i8", 1)] {
                    while v.aux_int - done >= size {
                        let x = match (from, zeros.get(ty)) {
                            (Some(from), _) => self.push(at, ty, &format!("load.{ty} %{from}%+{done}")),
                            (None, Some(&zero)) => zero,
                            (None, None) => {
                                let zero = if ty == "v128" { self.push(at, ty, "vconst 0, 0") } else { self.int(at, ty, 0) };
                                zeros.insert(ty, zero);
                                zero
                            }
                        };
                        self.effect(at, &format!("store %{x}%, %{to}%+{done}"));
                        done += size;
                    }
                }
            }
            op => return Err(format!("operation {op}")),
        }
        self.stores = true;
        Ok(())
    }

    // ------------------------------------------------------------ the whole

    /// The given values that the code may need after it has yielded.
    fn needed_later(&self) -> HashSet<u32> {
        let rq = self.rq;
        let mut stack: Vec<u32> = self.loops.iter().filter(|l| l.yields.is_some()).map(|l| l.header).collect();
        let mut reached: HashSet<u32> = stack.iter().copied().collect();
        while let Some(b) = stack.pop() {
            stack.extend(hot_succs(rq, &self.hot, b).filter(|&s| reached.insert(s)));
        }
        let mut later = HashSet::new();
        for &id in &reached {
            let b = rq.block(id);
            for v in b.values.iter().map(|&v| rq.value(v)) {
                let args = v.args.iter().enumerate().filter(|&(i, _)| v.op != "Phi" || b.preds.get(i).is_none_or(|p| reached.contains(p)));
                later.extend(args.map(|(_, &a)| rq.resolve(a).id));
            }
            later.extend(b.controls.iter().map(|&c| rq.resolve(c).id));
            later.extend(self.cold_uses(id).into_iter().map(|(_, v)| rq.resolve(v).id));
        }
        later
    }

    /// Declares the inputs: the parameters Go's values come in, in the order
    /// of Go's own registers, and what is made of them. `room` is the number of
    /// registers of each class in the state. Returns the classes of the
    /// inputs, and those that start in the state instead: the values and where.
    fn take_inputs(&mut self, entry: usize, room: &HashMap<Class, usize>) -> Result<(Vec<Class>, Starts), String> {
        let rq = self.rq;
        let later = self.needed_later();
        let mut start = Starts::new();
        let mut used: BTreeSet<u32> = BTreeSet::new();
        for &id in &self.hot {
            let b = rq.block(id);
            let phi_args = b.values.iter().map(|&v| rq.value(v)).flat_map(|v| v.args.iter().copied());
            for a in phi_args.chain(b.controls.iter().copied()).chain(self.cold_uses(id).into_iter().map(|(_, v)| v)) {
                let v = rq.resolve(a);
                if INPUTS.contains(&v.op.as_str()) && !(self.calls && v.op == "Addr") {
                    used.insert(v.id);
                }
            }
        }
        let rank = |id: &u32| {
            let v = rq.value(*id);
            let kind = INPUTS.iter().position(|o| *o == v.op);
            (kind, v.aux_int, v.id)
        };
        let mut used: Vec<u32> = used.into_iter().collect();
        used.sort_by_key(rank);
        let mut classes = Vec::new();
        let mut addresses: HashMap<i64, Name> = HashMap::new();
        for id in used {
            let v = rq.value(id);
            if let Some(l) = rq.local(v).filter(|_| v.op == "LocalAddr") {
                if let Some(slot) = self.locals.get(&l.index) {
                    let n = self.push(entry, "i64", &format!("stack_addr ss{slot}"));
                    self.fixed.insert(id, n);
                    continue;
                }
                // One address is enough.
                if let Some(&n) = addresses.get(&l.index) {
                    self.fixed.insert(id, n);
                    continue;
                }
            }
            let class = Class::of(v.ty)?;
            if !later.contains(&id) && v.op.starts_with("Arg") && ir_type(v.ty)? == class.ir() {
                let free = (0..room.get(&class).copied().unwrap_or(0)).find(|&k| !start.contains_key(&(class, k)));
                if let Some(k) = free {
                    start.insert((class, k), id);
                    continue;
                }
            }
            let mut n = self.name(class.ir());
            self.note(id, n);
            self.nodes[entry].params.push(Param { name: n, args: Vec::new() });
            classes.push(class);
            self.inputs.push(id);
            if let Some(l) = rq.local(v) {
                addresses.insert(l.index, n);
            }
            n = self.resize_class(entry, n, v.ty)?;
            self.fixed.insert(id, n);
        }
        Ok((classes, start))
    }

    /// A value of type `ty` out of the register `n`, whose other bits say
    /// nothing.
    fn resize_class(&mut self, at: usize, n: Name, ty: Ty) -> Result<Name, String> {
        let ty = ir_type(ty)?;
        Ok(if ty.starts_with('i') { self.resize(at, n, ty) } else { n })
    }

    fn run(mut self) -> Result<General, String> {
        let rq = self.rq;
        let entry = self.node(false)?;
        if self.fuel {
            let fuel = self.int(entry, "i64", BUDGET);
            self.nodes[entry].defs.insert(FUEL, fuel);
        }
        // The state: a register for each value live at a loop that yields, the
        // same one for all the loops a value is live at when it can be.
        let yields = self.loops.iter().filter(|l| l.yields.is_some()).count();
        let mut slots: BTreeMap<Class, Vec<BTreeSet<u32>>> = BTreeMap::new();
        let mut states: Vec<Vec<(u32, Class, usize)>> = Vec::new();
        for l in self.loops.iter().filter(|l| l.yields.is_some()) {
            let mut state = Vec::new();
            let mut taken: HashSet<(Class, usize)> = HashSet::new();
            let mut late = Vec::new();
            for &v in &l.live {
                let class = Class::of(rq.value(v).ty)?;
                let list = slots.entry(class).or_default();
                match list.iter().position(|s| s.contains(&v)).filter(|&k| taken.insert((class, k))) {
                    Some(k) => state.push((v, class, k)),
                    None => late.push((v, class)),
                }
            }
            for (v, class) in late {
                let list = slots.entry(class).or_default();
                let k = (0..).find(|&k| !taken.contains(&(class, k))).unwrap_or(0);
                taken.insert((class, k));
                if k == list.len() {
                    list.push(BTreeSet::new());
                }
                list[k].insert(v);
                state.push((v, class, k));
            }
            states.push(state);
        }
        let room = slots.iter().map(|(&class, list)| (class, list.len())).collect();
        let (inputs, started) = self.take_inputs(entry, &room)?;
        let (mut state, mut start) = (Vec::new(), Vec::new());
        let mut state_names: HashMap<(Class, usize), Name> = HashMap::new();
        for class in Class::ALL {
            for k in 0..slots.get(&class).map_or(0, Vec::len) {
                let n = self.name(class.ir());
                let first = started.get(&(class, k)).copied();
                if class == Class::Pointer && self.calls {
                    self.holds[n] = Holds::Pointer;
                }
                if let Some(id) = first {
                    self.fixed.insert(id, n);
                }
                start.push(first);
                self.nodes[entry].params.push(Param { name: n, args: Vec::new() });
                state_names.insert((class, k), n);
                state.push(class);
            }
        }
        // Start, or go on with a loop.
        if yields > 0 {
            let resume = self.name("i64");
            self.nodes[entry].params.push(Param { name: resume, args: Vec::new() });
            let begin = self.node(false)?;
            let zero = self.int(entry, "i64", 0);
            let first = self.push(entry, "i8", &format!("icmp eq %{resume}%, %{zero}%"));
            let on = self.edge(entry, begin, Vec::new());
            let mut at = entry;
            let mut test = first;
            let mut yes = on;
            let cut: Vec<usize> = (0..self.loops.len()).filter(|&l| self.loops[l].yields.is_some()).collect();
            for (i, &l) in cut.iter().enumerate() {
                let resumed = self.node(true)?;
                for &(v, class, k) in &states[i] {
                    let n = self.resize_class(resumed, state_names[&(class, k)], rq.value(v).ty)?;
                    self.define(resumed, v, n);
                }
                let copy = if self.loops[l].parent.is_some() { l + 1 } else { 0 };
                let header = self.loops[l].header;
                let phis = self.phis(header);
                let into = self.enter(resumed, copy, header, phis, false)?;
                self.nodes[resumed].end = End::Jump(into);
                if i + 1 == cut.len() {
                    let no = self.edge(at, resumed, Vec::new());
                    self.nodes[at].end = End::If(test, yes.clone(), no);
                } else {
                    let next = self.node(true)?;
                    let no = self.edge(at, next, Vec::new());
                    self.nodes[at].end = End::If(test, yes.clone(), no);
                    at = next;
                    let number = self.int(at, "i64", i as i64 + 1);
                    test = self.push(at, "i8", &format!("icmp eq %{resume}%, %{number}%"));
                    yes = self.edge(at, resumed, Vec::new());
                }
            }
            let into = self.enter(begin, 0, rq.entry, Vec::new(), false)?;
            self.nodes[begin].end = End::Jump(into);
        } else {
            let begin = self.enter(entry, 0, rq.entry, Vec::new(), false)?;
            self.nodes[entry].end = End::Jump(begin);
        }
        while let Some(key) = self.work.pop() {
            match key {
                Key::Block(copy, id) => self.block(copy, id)?,
                Key::Check(copy, l) => self.check(copy, l)?,
                Key::Before(copy, l) => self.before(copy, l)?,
            }
        }
        self.finish(entry, inputs, (state, start), states, yields)
    }

    /// Writes what leaves the code, joins the variables, and prints it all.
    fn finish(mut self, entry: usize, inputs: Vec<Class>, (state, start): (Vec<Class>, Vec<Option<u32>>), states: Vec<Vec<(u32, Class, usize)>>, yields: usize) -> Result<General, String> {
        let rq = self.rq;
        // The same exit of two copies is one.
        let mut exits: Vec<(Way, Vec<u32>)> = Vec::new();
        let mut exit_of = Vec::new();
        for (node, way) in self.exits.clone() {
            let k = match exits.iter().position(|(w, _)| *w == way) {
                Some(k) => k,
                None => {
                    let live = match way {
                        Way::Edge { from, succ } => self.behind(from, succ)?,
                        Way::Nil { check } => vec![rq.resolve(arg(rq.value(check), 0)?).id],
                    };
                    exits.push((way, live));
                    exits.len() - 1
                }
            };
            exit_of.push((node, k));
        }
        if exits.len() > MAX_EXITS {
            return Err(format!("{} ways to panic", exits.len()));
        }
        let status = yields > 0 || !exits.is_empty();
        let results: Vec<u32> = self.returns.first().map(|(_, r)| r.clone()).ok_or("no return")?;
        let mut classes = Vec::new();
        for &r in &results {
            classes.push(Class::of(rq.value(r).ty)?);
        }
        for (_, r) in &self.returns {
            let same = r.len() == classes.len() && r.iter().zip(&classes).all(|(&r, &c)| Class::of(rq.value(r).ty) == Ok(c));
            if !same {
                return Err("returns of different types".into());
            }
        }
        // The result slots: as many of each class as the one that leaves with
        // the most of it has. Alone, Go's results stay in their order.
        let number = |list: &[Class]| -> Vec<(Class, usize)> {
            let mut seen: BTreeMap<Class, usize> = BTreeMap::new();
            list.iter().map(|&c| { let k = seen.entry(c).or_insert(0); *k += 1; (c, *k - 1) }).collect()
        };
        let returned = number(&classes);
        // A value leaves in the same slot whatever the exit: Go's blocks that
        // several exits lead to then have one name for it.
        let mut slot_of: BTreeMap<u32, (Class, usize)> = BTreeMap::new();
        for &v in exits.iter().flat_map(|(_, live)| live) {
            if slot_of.contains_key(&v) {
                continue;
            }
            let class = Class::of(rq.value(v).ty)?;
            let with: HashSet<(Class, usize)> =
                exits.iter().filter(|(_, live)| live.contains(&v)).flat_map(|(_, live)| live).filter_map(|w| slot_of.get(w)).copied().collect();
            let k = (0..).find(|&k| !with.contains(&(class, k))).unwrap_or(0);
            slot_of.insert(v, (class, k));
        }
        let exit_slots: Vec<Vec<(Class, usize)>> = exits.iter().map(|(_, live)| live.iter().map(|v| slot_of[v]).collect()).collect();
        let mut out = Vec::new();
        let mut slot_at: HashMap<(Class, usize), usize> = HashMap::new();
        if status {
            let all = returned.iter().chain(exit_slots.iter().flatten()).copied().chain(states.iter().flatten().map(|&(_, c, k)| (c, k)));
            let all: BTreeSet<(Class, usize)> = all.collect();
            for (i, (class, k)) in all.into_iter().enumerate() {
                slot_at.insert((class, k), i);
                out.push(class);
            }
        } else {
            out = classes.clone();
            slot_at.extend(returned.iter().enumerate().map(|(i, &s)| (s, i)));
        }
        let leave = |b: &mut Self, at: usize, values: Vec<(u32, (Class, usize))>, number: usize| -> Result<(), String> {
            let mut regs: Vec<Option<Name>> = vec![None; out.len()];
            for (v, slot) in values {
                let n = b.read(at, v)?;
                let n = if matches!(slot.0, Class::Pointer | Class::Int) { b.resize(at, n, "i64") } else { n };
                regs[slot_at[&slot]] = Some(n);
            }
            let mut zeros: HashMap<Class, Name> = HashMap::new();
            let mut list = Vec::new();
            for (reg, &class) in regs.into_iter().zip(&out) {
                list.push(match reg {
                    Some(n) => n,
                    None => *zeros.entry(class).or_insert_with(|| {
                        let ty = class.ir();
                        if ty == "i64" { b.int(at, ty, 0) } else { b.push(at, ty, &format!("fconst.{ty} 0")) }
                    }),
                });
            }
            if status {
                list.push(b.int(at, "i64", number as i64));
            }
            b.nodes[at].end = End::Return(list);
            Ok(())
        };
        for (at, results) in self.returns.clone() {
            leave(&mut self, at, results.into_iter().zip(returned.iter().copied()).collect(), 0)?;
        }
        for (at, l) in self.yielding.clone() {
            let k = self.loops[l].yields.ok_or("a yield")?;
            leave(&mut self, at, states[k - 1].iter().map(|&(v, c, k)| (v, (c, k))).collect(), k)?;
        }
        for &(at, k) in &exit_of {
            let live = exits[k].1.iter().copied().zip(exit_slots[k].iter().copied()).collect();
            leave(&mut self, at, live, yields + k + 1)?;
        }
        self.join()?;
        let pointers = if self.calls { self.spill(entry)? } else { 0 };
        let (ints, floats) = codegen::registers(rq.target.arch);
        let number = |list: &[Class], other: usize| {
            let n = list.iter().filter(|c| matches!(c, Class::F64 | Class::F32)).count();
            (list.len() - n + other, n)
        };
        let given = number(&[&inputs[..], &state].concat(), usize::from(yields > 0));
        let left = number(&out, usize::from(status));
        for (n, most, what) in [(given.0.max(left.0), ints, "numbers"), (given.1.max(left.1), floats, "floats")] {
            if n > most {
                return Err(format!("{n} {what} live where it leaves or goes on, for {most} registers"));
            }
        }
        let signature: Vec<&str> = inputs.iter().chain(&state).map(|c| c.ir()).chain((yields > 0).then_some("i64")).collect();
        let returns: Vec<&str> = out.iter().map(|c| c.ir()).chain(status.then_some("i64")).collect();
        let mut ir: String = self.declared.iter().map(|d| if d.starts_with("data ") { format!("{d}\n") } else { format!("decl {d} import\n") }).collect();
        let features = if rq.target.width() == 256 { WIDE_FEATURES } else { "" };
        let arrow = if returns.is_empty() { String::new() } else { format!(" -> {}", returns.join(", ")) };
        ir += &format!("func @k({}){arrow} gocc export{features} {{\n", signature.join(", "));
        for (i, size) in self.slots.iter().enumerate() {
            ir += &format!("  ss{i} = slot {size} align 16\n");
        }
        if pointers > 0 {
            ir += &format!("  ss{} = slot {} align 8\n", self.slots.len(), codegen::pointers_size(pointers));
        }
        ir += &self.print(entry);
        ir += "}\n";
        Ok(General {
            ir,
            inputs: self.inputs,
            state,
            start,
            yields: self.loops.iter().filter(|l| l.yields.is_some()).map(|l| l.header).collect(),
            results: returned.iter().map(|s| slot_at[s]).collect(),
            exits: exits
                .into_iter()
                .zip(exit_slots)
                .map(|((way, live), slots)| Exit { way, live: live.into_iter().zip(slots).map(|(v, s)| (v, slot_at[&s])).collect() })
                .collect(),
            out,
            pointers,
            sites: self.sites,
            stores: self.stores,
            divides: self.divides,
            fused: self.fused.len(),
        })
    }

    /// Finds where each variable a node needs comes from: from its only
    /// predecessor, or from each of them as a parameter.
    fn join(&mut self) -> Result<(), String> {
        let edges: Vec<(usize, Edge)> = self.nodes.iter().enumerate().flat_map(|(i, n)| n.end.edges().into_iter().map(move |e| (i, e.clone()))).collect();
        // The phis.
        for (from, e) in &edges {
            for (k, &a) in e.args.iter().enumerate() {
                let n = self.read(*from, a)?;
                let args = &mut self.nodes[e.to].params[k].args;
                if args.len() <= e.at {
                    args.resize(e.at + 1, usize::MAX);
                }
                args[e.at] = n;
            }
        }
        let mut done: HashSet<(usize, Var)> = HashSet::new();
        loop {
            let mut open: Vec<(usize, Var, Name)> = Vec::new();
            for (i, node) in self.nodes.iter().enumerate() {
                open.extend(node.needs.iter().filter(|(v, _)| !done.contains(&(i, **v))).map(|(&v, &n)| (i, v, n)));
            }
            if open.is_empty() {
                break;
            }
            open.sort_unstable();
            for (i, var, name) in open {
                done.insert((i, var));
                let preds = self.nodes[i].preds.clone();
                match preds.as_slice() {
                    [] => return Err("a value used before it is computed".into()),
                    &[p] => {
                        let n = self.read(p, var)?;
                        self.alias[name] = Some(n);
                    }
                    _ => {
                        let args = preds.iter().map(|&p| self.read(p, var)).collect::<Result<Vec<_>, _>>()?;
                        self.nodes[i].params.push(Param { name, args });
                    }
                }
            }
        }
        self.collapse();
        Ok(())
    }

    /// Makes a parameter that is always the same value that value.
    fn collapse(&mut self) {
        loop {
            let mut changed = false;
            for i in 1..self.nodes.len() {
                for k in 0..self.nodes[i].params.len() {
                    let p = &self.nodes[i].params[k];
                    if self.alias[p.name].is_some() {
                        continue;
                    }
                    let mut only = None;
                    let one = p.args.iter().map(|&a| self.resolve(a)).filter(|&a| a != p.name).all(|a| *only.get_or_insert(a) == a);
                    if let (true, Some(n)) = (one, only) {
                        self.alias[self.nodes[i].params[k].name] = Some(n);
                        changed = true;
                    }
                }
            }
            if !changed {
                return;
            }
        }
    }

    fn print(&self, entry: usize) -> String {
        let name = |n: Name| format!("v{}", self.resolve(n));
        let target = |e: &Edge| -> String {
            let params = self.nodes[e.to].params.iter().filter(|p| self.alias[p.name].is_none());
            let args: Vec<String> = params.map(|p| name(p.args[e.at])).collect();
            if args.is_empty() { format!("block{}", e.to) } else { format!("block{}({})", e.to, args.join(", ")) }
        };
        let mut out = String::new();
        // In the order they were made, the entry first; the rest go last.
        let mut order: Vec<usize> = (0..self.nodes.len()).collect();
        order.sort_by_key(|&i| (i != entry, self.nodes[i].cold));
        for i in order {
            let node = &self.nodes[i];
            let params: Vec<String> = node.params.iter().filter(|p| self.alias[p.name].is_none()).map(|p| format!("v{}: {}", p.name, self.types[p.name])).collect();
            out += &if params.is_empty() { format!("block{i}:") } else { format!("block{i}({}):", params.join(", ")) };
            out += if node.cold { " cold\n" } else { "\n" };
            for (k, part) in node.text.split('%').enumerate() {
                // Every other part is a name.
                out += &if k % 2 == 1 { name(part.parse().unwrap_or(0)) } else { part.to_string() };
            }
            out += &match &node.end {
                End::None => "  trap 0\n".to_string(),
                End::Jump(e) => format!("  jump {}\n", target(e)),
                End::If(c, yes, no) => format!("  brif {}, {}, {}\n", name(*c), target(yes), target(no)),
                End::Switch(x, edges) => {
                    let cases: Vec<String> = edges.iter().enumerate().skip(1).map(|(i, e)| format!("{i}: {}", target(e))).collect();
                    format!("  switch {}, {} [{}]\n", name(*x), target(&edges[0]), cases.join(", "))
                }
                End::Return(list) => format!("  return {}\n", list.iter().map(|&n| name(n)).collect::<Vec<_>>().join(", ")),
            };
        }
        out
    }
}

impl End {
    fn edges(&self) -> Vec<&Edge> {
        match self {
            End::None | End::Return(_) => Vec::new(),
            End::Jump(e) => vec![e],
            End::If(_, a, b) => vec![a, b],
            End::Switch(_, list) => list.iter().collect(),
        }
    }
}

fn arg(v: &Value, i: usize) -> Result<u32, String> {
    v.args.get(i).copied().ok_or_else(|| format!("{} without an argument", v.op))
}

fn ir_type(ty: Ty) -> Result<&'static str, String> {
    Ok(match ty {
        Ty::Bool | Ty::Int { bits: 8, .. } => "i8",
        Ty::Int { bits: 16, .. } => "i16",
        Ty::Int { bits: 32, .. } => "i32",
        Ty::Int { .. } | Ty::Ptr => "i64",
        Ty::Float(64) => "f64",
        Ty::Float(_) => "f32",
        _ => return Err(format!("a value of type {ty:?}")),
    })
}

fn width_of(ty: &str) -> i64 {
    ty[1..].parse().unwrap_or(64)
}

#[cfg(test)]
mod tests {
    use super::super::codegen::{Request, answer};
    use super::super::profile::Selection;
    use super::{Cut, begin};
    use std::sync::LazyLock;

    /// What Go's compiler asks about functions of `go_codegen/whole.go`, for
    /// each architecture.
    static REQUESTS: LazyLock<String> = LazyLock::new(|| include_str!("wholes.txt").replace("\r\n", "\n"));
    /// The same for functions of `go_codegen/calls.go`.
    static CALLS: LazyLock<String> = LazyLock::new(|| include_str!("calls.txt").replace("\r\n", "\n"));

    fn request(name: &str, arch: &str) -> &'static str {
        let is = |r: &&str| ["w", "c"].iter().any(|package| r.contains(&format!("\nfunc {package}.{name}\n"))) && r.contains(&format!("\ngoarch {arch} "));
        let found = REQUESTS.split_inclusive("\nend\n").chain(CALLS.split_inclusive("\nend\n")).find(is);
        found.unwrap_or_else(|| panic!("no {name} for {arch}"))
    }

    fn ask(request: &str) -> String {
        answer(request.as_bytes(), &Selection::Only(vec!["*".into()]))
    }

    /// The lines of an answer before its code, without its alignment.
    fn head(answer: &str) -> Vec<String> {
        let code = ["w", "x", "xs", "ld", "st", "b", "j", "cbz", "cbnz", "tbz", "tbnz", "ret", "call", "pause", "sym", "sl", "ss"];
        let lines = answer.lines().take_while(|line| !code.contains(&line.split(' ').next().unwrap_or("")));
        lines.map(|line| line.strip_prefix("ok general ").map_or(line.to_string(), |rest| format!("ok {}", rest.split_once(' ').map_or("", |r| r.1)))).collect()
    }

    fn changed(text: &str, from: &str, to: &str) -> String {
        assert!(text.contains(from), "no {from:?} in {text}");
        text.replacen(from, to, 1)
    }

    #[test]
    fn a_leaf_load_takes_the_checked_pointer_as_its_input() {
        // Go 1.27's request for two little-endian uint16s packed into a uint32.
        let source = "forge-go-codegen 4
func main.ReadSmall
goos darwin
goarch arm64 0 1
param other 0
result u32
general 1
entry 1
block 1 Ret - - 22
v 1 1 InitMem mem 0 - -
v 6 1 ArgIntReg ptr 0 aux -
v 8 1 NilCheck ptr 0 - 6,1
v 11 1 OffPtr ptr 0 - 8
v 21 1 Copy u32 0 - 7
v 22 1 MakeResult results 0 - 21,1
v 7 1 Load u32 0 - 11,1
end
";
        for arch in ["arm64 0", "amd64 1"] {
            let source = changed(source, "arm64 0", arch);
            let got = ask(&source);
            assert!(got.contains("\nin 8\nstate -\nout i\nyields -\nstart -\nresult 0\n") && !got.contains("\nnil "), "{got}");

            // Another check, or any earlier memory read, must retain the
            // original control flow and Go's exit for the panic.
            for op in ["NilCheck ptr", "Load u32"] {
                let more = changed(&source, "v 8 1 NilCheck", &format!("v 9 1 {op} 0 - 6,1\nv 8 1 NilCheck"));
                let got = ask(&more);
                assert!(got.contains("\nin 6\n") && got.contains("\nnil 8 "), "{got}");
            }
        }
    }

    #[test]
    fn whole_functions_say_what_they_are_given_return_and_leave_with() {
        for arch in ["arm64", "amd64"] {
            for (name, want) in [
                // Both numbers change in the loop, so they start as its state.
                ("GCD", "state ii|out ii|yields 1|result 0|"),
                // The list is a pointer, which the stack may move under.
                ("Walk", "state pii|out pii|yields 1|result 1,2|"),
                // A panic is Go's: what it needs comes back.
                ("Search", "state ii|out ii|yields 1|result 0,1|exit exit "),
                ("Fill", "state ii|out ii|yields 1|result 0|exit "),
                // A yield for each of its loops.
                ("MatMul", "state iiid|out iiid|yields 3|result -|exit exit exit "),
            ] {
                let got = ask(request(name, arch));
                assert!(got.starts_with("ok general ") && got.ends_with("ret\nend\n"), "{arch} {name}: {got}");
                let lines = head(&got);
                let of = |key: &str| {
                    let shown = |l: &String| match key {
                        "exit" => "exit ".into(),
                        // The headers of the loops, whose numbers are Go's.
                        "yields " => format!("yields {}|", l.split(',').count()),
                        _ => format!("{l}|"),
                    };
                    lines.iter().filter(|l| l.starts_with(key)).map(shown).collect::<String>()
                };
                let shown = ["state ", "out ", "yields ", "result ", "exit"].map(of).concat();
                assert_eq!(shown, want, "{arch} {name}: {lines:?}");
                assert!(lines[1].starts_with("frame "), "{lines:?}");
            }
        }
    }

    #[test]
    fn what_it_cannot_compile_is_gos_and_it_says_why() {
        let (gcd, walk) = (request("GCD", "arm64"), request("Walk", "arm64"));
        for (text, why) in [
            (changed(gcd, " Mod64 ", " Frob64 "), "operation Frob64"),
            (changed(walk, " Load ", " AtomicLoad64 "), "operation AtomicLoad64"),
            (changed(gcd, "\ngeneral 1\n", "\ngeneral 0\n"), "loop condition"),
            (request("Many", "amd64").into(), "13 numbers live where it leaves or goes on, for 11 registers"),
        ] {
            assert_eq!(ask(&text), format!("reject - {why}\n"));
        }
        // One nobody asked for costs no time.
        assert_eq!(answer(gcd.as_bytes(), &Selection::Only(vec!["Walk".into()])), "cold general not among --forge-go-only\n");
    }

    /// The stack may move and a collection may run where a loop yields, and
    /// neither knows a number for the pointer it was.
    #[test]
    fn a_number_made_from_a_pointer_does_not_live_where_a_loop_yields() {
        let no = "reject - a number made from a pointer is live where a loop yields\n";
        for arch in ["arm64", "amd64"] {
            for name in ["Mix", "Two"] {
                assert_eq!(ask(request(name, arch)), no, "{arch} {name}");
            }
            // The same loop by index has the slice's pointer, and a number.
            let got = ask(request("MixAt", arch));
            assert!(got.starts_with("ok general ") && !got.contains("\nyields -\n"), "{arch}: {got}");
        }
        // It is one after arithmetic, and whatever the loop does with it.
        let mix = request("Mix", "arm64");
        let far = changed(mix, "v 12 1 Convert u64 0 - 21,1", "v 50 1 Convert u64 0 - 21,1\nv 12 1 Sub64 u64 0 - 41,50");
        assert_eq!(ask(&far), no);
        let unused = changed(mix, "v 18 4 Convert ptr 0 - 48,1", "v 18 4 AddPtr ptr 0 - 21,36");
        assert_eq!(ask(&changed(&unused, "v 25 4 Xor64 u64 0 - 47,44", "v 25 4 Xor64 u64 0 - 47,48")), no);
    }

    /// What takes long counts for more than one operation.
    #[test]
    fn work_is_weighed_before_a_loop_yields() {
        let yields = |text: &str| head(&ask(text)).iter().any(|line| line.starts_with("yields ") && line != "yields -");
        for arch in ["arm64", "amd64"] {
            // 64 turns, each copies 2048 bytes; or 16.
            let rows = request("Rows", arch);
            assert!(yields(rows), "{arch}");
            assert!(!yields(&changed(rows, " Move mem 2048 ", " Move mem 16 ")), "{arch}");
            // Too much in one turn.
            let copies: String = (0..300).map(|n| format!("v {} 4 Move mem 2048 plain 28,20,{}\n", 100 + n, if n == 0 { 30 } else { 99 + n })).collect();
            let text = changed(&changed(rows, "v 35 2 Phi mem 0 - 1,30", "v 35 2 Phi mem 0 - 1,399"), "block 5 ", &(copies + "block 5 "));
            assert_eq!(ask(&text), "reject - much work outside of a loop, or in one turn\n", "{arch}");
        }
    }

    /// A counter that may go past the largest number of its type starts over,
    /// so nothing says how often its loop runs: each turn pays for itself, and
    /// asks whether another goroutine waits.
    #[test]
    fn a_counter_that_wraps_counts_no_turns() {
        let cuts = |text: &str| {
            let rq = Request::parse(text).unwrap();
            begin(&rq).unwrap().loops.iter().map(|l| l.cut.clone()).collect::<Vec<_>>()
        };
        for arch in ["arm64", "amd64"] {
            let wraps8 = request("Wraps8", arch);
            let wraps32 = request("Wraps32", arch);
            for (what, text) in [
                // for s := int8(0); s < 120; s += 16: after 112 comes -128.
                ("int8", wraps8.to_string()),
                // for i := int32(0); i <= limit; i += 2, with any limit.
                ("int32", wraps32.to_string()),
                ("int64", request("Wraps64", arch).to_string()),
            ] {
                assert_eq!(cuts(&text), [Cut::Fuel], "{arch} {what}");
                assert!(ask(&text).contains("\nyields ") && !ask(&text).contains("\nyields -\n"), "{arch} {what}");
            }
            // The last number before the bound is 112 - 16, and the next one
            // is still an int8: seven turns, and one more look.
            let ends = changed(wraps8, " Const8 i8 120 ", " Const8 i8 112 ");
            assert_eq!(cuts(&ends), [Cut::No], "{arch}");
            assert!(ask(&ends).contains("\nyields -\n"), "{arch}");
        }
    }

    /// The pointers that live across a call are in the slots its stack map
    /// names, and the loops ask where they are.
    #[test]
    fn calls_have_a_stack_map_and_go_on() {
        for arch in ["arm64", "amd64"] {
            let with = |name: &str, start: &str| {
                let got = ask(request(name, arch));
                assert!(got.starts_with("ok general ") && got.ends_with("end\n"), "{arch} {name}: {got}");
                got.lines().filter(|l| l.starts_with(start)).map(str::to_string).collect::<Vec<_>>()
            };
            // The slice, for partition and the first of the calls of itself.
            assert_eq!(with("QuickSort", "slots "), ["slots 1"], "{arch}");
            let calls = with("QuickSort", "call ");
            assert!(calls.len() == 3 && calls.iter().all(|c| c.ends_with(" 1")), "{arch}: {calls:?}");
            assert_eq!(with("QuickSort", "yields "), ["yields -"], "{arch}");
            assert!(with("QuickSort", "pause ").len() >= 2, "{arch}");
            // Go's write barrier is none of those, and no safepoint.
            assert_eq!(with("Turn", "pause "), ["pause 1"], "{arch}");
            let barriers = with("Turn", "call ");
            assert!(barriers.len() == 1 && barriers[0].ends_with(" 0"), "{arch}: {barriers:?}");
            assert_eq!(with("Turn", "sym ").len(), 1, "{arch}");
            // A range cursor can hold an offset if the loop has no
            // other use for its numeric value. Only a pointer to the
            // backing array should cross the scheduler call.
            assert_eq!(with("Areas", "yields "), ["yields -"], "{arch}");
            assert!(with("Areas", "pause ").iter().any(|s| s != "pause 0"), "{arch}");
            let areas = request("Areas", arch);
            for (from, to) in [("0 - 60,15,7,58", "0 - 60,15,7,62,58"), ("0 - 51,52", "0 - 51,16"), ("v 52 1 Const64 u64 16", "v 52 1 Const64 u64 0")] {
                assert_eq!(ask(&changed(areas, from, to)), "reject - a number made from a pointer is live across a call\n", "{arch}");
            }
        }
    }

    /// Without being asked for, a function must have work of its own.
    #[test]
    fn calls_and_short_loops_are_no_work() {
        for arch in ["arm64", "amd64"] {
            for (name, pays) in [("MatMul", true), ("Rows", true), ("Many", true), ("GCD", false), ("Walk", false), ("Search", false), ("QuickSort", true), ("Turn", false), ("Insert", false), ("Apply", false)] {
                if name == "Many" && arch == "arm64" {
                    continue; // Only there for the registers of amd64.
                }
                let got = answer(request(name, arch).as_bytes(), &Selection::All);
                assert_eq!(got != "reject - too little work\n", pays, "{arch} {name}: {got}");
            }
        }
    }

    #[test]
    fn no_request_ends_the_helper() {
        for arch in ["arm64", "amd64"] {
            for name in ["GCD", "Walk", "Search", "Fill", "MatMul", "QuickSort", "Turn", "Insert"] {
                let text = request(name, arch);
                let lines: Vec<&str> = text.lines().collect();
                for gone in 0..lines.len() {
                    // A line short, or twice.
                    let without: Vec<&str> = lines.iter().enumerate().filter(|(i, _)| *i != gone).map(|(_, l)| *l).collect();
                    let twice: Vec<&str> = lines.iter().enumerate().flat_map(|(i, l)| std::iter::repeat_n(*l, 1 + usize::from(i == gone))).collect();
                    for lines in [without, twice] {
                        let got = ask(&(lines.join("\n") + "\n"));
                        assert!(got.starts_with("ok ") || got.starts_with("reject "), "{name} {gone}: {got}");
                    }
                }
            }
        }
    }
}
