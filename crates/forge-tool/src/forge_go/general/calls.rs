//! The calls of a function translated whole, and the pointers that are live
//! across them.
//!
//! A call is an ordinary instruction of Forge's code, between two functions of
//! the `gocc` convention: Go's compiler emits it in the end, with the stack map
//! of that very place. What the map must tell is where the pointers are: the
//! collector keeps what they lead to, and the stack may move. So no pointer
//! stays in a register or among what the register allocator spills. Each one
//! that is needed after a call goes to a *pointer slot* before it, a variable
//! of Go's frame, and is read again from there after. Both are volatile for
//! Forge's optimizer: it can neither keep the old value nor move the accesses
//! over the call.
//!
//! A pointer is written to its slot once, as late and as far out of the loops
//! as it can be: where all the calls it must survive are still ahead. It is
//! read after a call only where something uses it before the next one. The
//! slots of a call's *mask* are those that are read later; the rest are not
//! live there, and what they point to may go.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::{Arch, Aux, Build, Class, End, Holds, How, Name, Param, Site, Ty, Value, arg, calls, codegen};

/// Starts the line of something that must stay alive until there. It is not
/// printed.
pub(super) const KEEP: &str = "keep";

pub(super) const HIDDEN_CALL: &str = "a number made from a pointer is live across a call";
/// The most pointer slots: the bits of a mask.
const MAX_SLOTS: usize = 64;

/// A set of small numbers.
#[derive(Clone, PartialEq, Eq)]
struct Set(Vec<u64>);

impl Set {
    fn new(n: usize) -> Set {
        Set(vec![0; n.div_ceil(64)])
    }

    fn add(&mut self, i: usize) {
        self.0[i / 64] |= 1 << (i % 64);
    }

    fn remove(&mut self, i: usize) {
        self.0[i / 64] &= !(1 << (i % 64));
    }

    fn join(&mut self, other: &Set) {
        for (a, b) in self.0.iter_mut().zip(&other.0) {
            *a |= b;
        }
    }

    fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        // Preserve ascending slot order and skip every absent bit.
        self.0.iter().enumerate().flat_map(|(word, &bits)| {
            let mut left = bits;
            std::iter::from_fn(move || {
                if left == 0 {
                    return None;
                }
                let bit = left.trailing_zeros() as usize;
                left &= left - 1;
                Some(word * 64 + bit)
            })
        })
    }
}

/// An instruction of a node.
#[derive(Clone, Debug)]
struct Line {
    text: String,
    defs: Vec<Name>,
    uses: Vec<Name>,
    /// The call it is, if the stack may move there.
    site: Option<usize>,
    /// Whether it only keeps something alive.
    keeps: bool,
}

/// The order of a graph's nodes from the entry on, and the immediate dominator
/// of each.
struct Tree {
    /// The place of each node in the order.
    at: Vec<usize>,
    order: Vec<usize>,
    /// By place.
    idom: Vec<usize>,
    /// The nodes of each loop, by its header.
    loops: BTreeMap<usize, HashSet<usize>>,
}

impl Tree {
    fn new(entry: usize, succs: &[Vec<usize>], preds: &[Vec<usize>]) -> Tree {
        let mut at = vec![usize::MAX; succs.len()];
        let mut order = Vec::new();
        let mut seen = vec![false; succs.len()];
        seen[entry] = true;
        let mut stack = vec![(entry, 0)];
        while let Some((n, i)) = stack.pop() {
            if let Some(&s) = succs[n].get(i) {
                stack.push((n, i + 1));
                if !std::mem::replace(&mut seen[s], true) {
                    stack.push((s, 0));
                }
            } else {
                order.push(n);
            }
        }
        order.reverse();
        for (i, &n) in order.iter().enumerate() {
            at[n] = i;
        }
        let mut t = Tree { at, idom: vec![usize::MAX; order.len()], order, loops: BTreeMap::new() };
        t.idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for i in 1..t.order.len() {
                let from = preds[t.order[i]].iter().map(|&p| t.at[p]).filter(|&p| p != usize::MAX && t.idom[p] != usize::MAX);
                let new = from.reduce(|a, b| t.common(a, b)).unwrap_or(usize::MAX);
                changed |= t.idom[i] != new;
                t.idom[i] = new;
            }
        }
        for (i, &n) in t.order.iter().enumerate() {
            for &h in &succs[n] {
                if t.common(t.at[h], i) != t.at[h] {
                    continue;
                }
                let body = t.loops.entry(h).or_default();
                body.insert(h);
                let mut stack = vec![n];
                while let Some(n) = stack.pop() {
                    if body.insert(n) {
                        stack.extend(preds[n].iter().copied().filter(|&p| t.at[p] != usize::MAX));
                    }
                }
            }
        }
        t
    }

    /// The closest place that dominates both.
    fn common(&self, mut a: usize, mut b: usize) -> usize {
        while a != b {
            if a > b {
                a = self.idom[a];
            } else {
                b = self.idom[b];
            }
        }
        a
    }

    fn dominates(&self, a: usize, b: usize) -> bool {
        self.common(self.at[a], self.at[b]) == self.at[a]
    }
}

/// What each place of the graph knows of a pointer after the calls.
#[derive(Default)]
struct Versions {
    /// The name that has it at the start of a node.
    before: HashMap<usize, Name>,
}

impl Build<'_> {
    /// Looks for the calls of the function, and what uses their results.
    pub(super) fn find_calls(&mut self) -> Result<(), String> {
        let rq = self.rq;
        for b in rq.blocks.iter().filter(|b| self.hot.contains(&b.id)) {
            for v in b.values.iter().map(|&v| rq.value(v)) {
                self.calls |= calls(v);
                if v.op == "SelectN" && v.ty != Ty::Mem {
                    let call = arg(v, 0)?;
                    let which = usize::try_from(v.aux_int).map_err(|_| "a result of a call")?;
                    self.taken.entry(call).or_default().push((v.id, which));
                }
            }
        }
        Ok(())
    }

    /// The address of the variable or the function that `id` names.
    pub(super) fn symbol(&mut self, at: usize, id: u32) -> Name {
        if let Some(&n) = self.nodes[at].consts.get(&id) {
            return n;
        }
        self.declared.insert(format!("data @s{id} import rodata align 8 = \"\""));
        let n = self.push(at, "i64", &format!("symbol_addr @s{id}"));
        self.nodes[at].consts.insert(id, n);
        n
    }

    /// Writes the call `v`.
    pub(super) fn call(&mut self, at: usize, v: &Value) -> Result<(), String> {
        let rq = self.rq;
        let site = self.sites.len();
        let Aux::Call(call) = v.aux else {
            // Go's write barrier: the room for so many pointers in its buffer.
            if !(1..=8).contains(&v.aux_int) {
                return Err("a write barrier".into());
            }
            let f = format!("@{}_{site}", forge::ir::GO_LIGHT_PREFIX);
            self.declared.insert(format!("{f}() -> i64 gocc"));
            let n = self.push(at, "i64", &format!("call {f}()"));
            self.nodes[at].defs.insert(v.id | super::FIRST, n);
            self.sites.push(Site { value: v.id, how: None, safepoint: false, mask: 0 });
            return Ok(());
        };
        let call = &rq.calls[call];
        let Some((_, given)) = v.args.split_last() else { return Err("a call".into()) };
        let first = match call.how {
            How::Static => 0,
            How::Closure => 2,
            How::Inter => 1,
        };
        if given.len() != first + call.args.len() {
            return Err("a call with arguments in memory".into());
        }
        let (code, given) = given.split_at(first);
        let mut args = Vec::new();
        let mut types = Vec::new();
        for (&a, &class) in given.iter().zip(&call.args) {
            if Class::of(rq.value(a).ty)? != class {
                return Err("an argument in another register".into());
            }
            let n = self.read(at, a)?;
            args.push(if class.general() { self.resize(at, n, "i64") } else { n });
            types.push(class.ir());
        }
        // The address of the code goes after the arguments, where the function
        // does not look, and that of the function value before it: Go's
        // compiler moves it to where it belongs. On amd64 that is the ninth
        // register, where the other must not be.
        let ints = call.args.iter().filter(|c| c.general()).count();
        if call.how == How::Closure && ints == 7 && rq.target.arch == Arch::Amd64 {
            args.push(self.int(at, "i64", 0));
            types.push("i64");
        }
        for &a in code.iter().rev() {
            args.push(self.read(at, a)?);
            types.push("i64");
        }
        let (most, floats) = codegen::registers(rq.target.arch);
        let used = types.iter().filter(|t| **t == "i64").count();
        if used > most || types.len() - used > floats {
            return Err(format!("a call with {} arguments", types.len()));
        }
        let names: Vec<Name> = call.results.iter().map(|c| self.name(c.ir())).collect();
        let arrow = if names.is_empty() { String::new() } else { format!(" -> {}", call.results.iter().map(|c| c.ir()).collect::<Vec<_>>().join(", ")) };
        self.declared.insert(format!("@c{site}({}){arrow} gocc", types.join(", ")));
        let list = |names: &[Name]| names.iter().map(|n| format!("%{n}%")).collect::<Vec<_>>().join(", ");
        let to = if names.is_empty() { String::new() } else { format!("{} = ", list(&names)) };
        self.effect(at, &format!("{to}call @c{site}({})", list(&args)));
        self.sites.push(Site { value: v.id, how: Some(call.how), safepoint: call.safepoint, mask: 0 });
        for (id, which) in self.taken.get(&v.id).cloned().unwrap_or_default() {
            let (Some(&n), Some(&class)) = (names.get(which), call.results.get(which)) else { return Err("a result of a call".into()) };
            let ty = rq.value(id).ty;
            if Class::of(ty)? != class {
                return Err("a result in another register".into());
            }
            let n = self.resize_class(at, n, ty)?;
            self.define(at, id, n);
        }
        Ok(())
    }

    fn lines(&self, node: usize) -> Vec<Line> {
        let parse = |text: &str| {
            let (before, _) = text.split_once(" = ").unwrap_or(("", text));
            let defined = before.matches('%').count() / 2;
            let mut names: Vec<Name> = text.split('%').skip(1).step_by(2).map(|n| self.resolve(n.parse().unwrap_or(0))).collect();
            let uses = names.split_off(defined);
            let site = text.split_once("call @c").and_then(|(_, rest)| rest.split_once('(')).and_then(|(n, _)| n.parse::<usize>().ok());
            let site = site.filter(|&s| self.sites[s].safepoint);
            Line { text: text.into(), defs: names, uses, site, keeps: text.trim_start().starts_with(KEEP) }
        };
        self.nodes[node].text.lines().map(parse).collect()
    }

    /// What the end of a node uses, with what it passes to the next ones.
    fn used_last(&self, node: usize) -> Vec<Name> {
        let end = &self.nodes[node].end;
        let mut uses: Vec<Name> = match end {
            End::If(c, ..) | End::Switch(c, _) => vec![*c],
            End::Return(list) => list.clone(),
            End::None | End::Jump(_) => Vec::new(),
        };
        for e in end.edges() {
            uses.extend(self.nodes[e.to].params.iter().filter(|p| self.alias[p.name].is_none()).map(|p| p.args[e.at]));
        }
        uses.into_iter().map(|n| self.resolve(n)).collect()
    }

    /// Puts the pointers that are live across a call in slots. Returns how many
    /// slots there are.
    pub(super) fn spill(&mut self, entry: usize) -> Result<usize, String> {
        let count = self.nodes.len();
        let mut lines: Vec<Vec<Line>> = (0..count).map(|n| self.lines(n)).collect();
        let succs: Vec<Vec<usize>> = self.nodes.iter().map(|n| n.end.edges().iter().map(|e| e.to).collect()).collect();
        let preds: Vec<Vec<usize>> = self.nodes.iter().map(|n| n.preds.clone()).collect();
        let tree = Tree::new(entry, &succs, &preds);
        if tree.order.len() != count {
            return Err("code that is not reached".into());
        }
        // The names to follow, and where each is defined: a node, and the line
        // after it.
        // Names are dense indices allocated by Build::name. Some names are
        // rematerialized and have no corresponding liveness bit.
        let mut index = vec![None; self.holds.len()];
        let mut names: Vec<Name> = Vec::new();
        let mut defined: Vec<(usize, usize)> = Vec::new();
        for (n, node) in self.nodes.iter().enumerate() {
            let params = node.params.iter().filter(|p| self.alias[p.name].is_none()).map(|p| (p.name, 0));
            for (name, at) in params.chain(lines[n].iter().enumerate().flat_map(|(i, l)| l.defs.iter().map(move |&d| (d, i + 1)))) {
                let made = at.checked_sub(1).map_or("", |line| lines[n][line].text.split_once(" = ").map_or("", |(_, made)| made));
                // What takes one instruction to make again is not kept.
                let again = ["iconst", "fconst", "symbol_addr", "stack_addr"].iter().any(|op| made.starts_with(op));
                if self.holds[name] != Holds::Number || !again {
                    index[name] = Some(names.len());
                    names.push(name);
                    defined.push((n, at));
                }
            }
        }
        let total = names.len();
        let last: Vec<Vec<usize>> = (0..count).map(|n| self.used_last(n).iter().filter_map(|&u| index[u]).collect()).collect();
        // What is live, going up the lines of a node from what is live at its
        // end. With `near`, only what is used before the next call.
        let up = |n: usize, live: &mut Set, near: bool, see: &mut dyn FnMut(usize, &Set)| {
            last[n].iter().for_each(|&u| live.add(u));
            for (i, line) in lines[n].iter().enumerate().rev() {
                for d in line.defs.iter().filter_map(|&d| index[d]) {
                    live.remove(d);
                }
                see(i, live);
                if near && line.site.is_some() {
                    live.0.fill(0);
                }
                if !(near && line.keeps) {
                    line.uses.iter().filter_map(|&u| index[u]).for_each(|u| live.add(u));
                }
            }
            let params = self.nodes[n].params.iter().filter_map(|p| index[p.name]);
            params.for_each(|p| live.remove(p));
        };
        let flow = |near: bool| {
            let mut start = vec![Set::new(total); count];
            let mut scratch = Set::new(total);
            let mut changed = true;
            while changed {
                changed = false;
                for &n in tree.order.iter().rev() {
                    scratch.0.fill(0);
                    succs[n].iter().for_each(|&s| scratch.join(&start[s]));
                    up(n, &mut scratch, near, &mut |_, _| ());
                    if scratch != start[n] {
                        std::mem::swap(&mut start[n], &mut scratch);
                        changed = true;
                    }
                }
            }
            start
        };
        let live = flow(false);
        let end = |start: &[Set], n: usize| {
            let mut live = Set::new(total);
            succs[n].iter().for_each(|&s| live.join(&start[s]));
            live
        };
        // What each call is crossed by, and what is used right after it.
        let mut crossed: Vec<(usize, usize, Set)> = Vec::new(); // by node and line
        for (n, lines) in lines.iter().enumerate() {
            if lines.iter().any(|line| line.site.is_some()) {
                up(n, &mut end(&live, n), false, &mut |i, live| {
                    if lines[i].site.is_some() {
                        crossed.push((n, i, live.clone()));
                    }
                });
            }
        }
        let mut spilled: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
        for (n, i, live) in &crossed {
            for p in live.iter() {
                if self.holds[names[p]] == Holds::Hidden {
                    return Err(HIDDEN_CALL.into());
                }
                spilled.entry(p).or_default().push((*n, *i));
            }
        }
        // The register allocator keeps the numbers. But it may write one at each
        // turn of a loop for a call that seldom runs, so there this does.
        let number: Vec<bool> = names.iter().map(|&n| self.holds[n] == Holds::Number).collect();
        spilled.retain(|&p, calls| !number[p] || calls.iter().all(|&(n, _)| self.nodes[n].cold));
        if spilled.is_empty() {
            return Ok(0);
        }
        // Where each is written to its slot, before this line of this node: once,
        // outside of the loops it does not change in, or before each call when
        // all of them seldom run.
        let mut written: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
        let mut each: HashSet<usize> = HashSet::new();
        for (&p, calls) in &spilled {
            let (home, from) = defined[p];
            let at = calls.iter().map(|&(n, _)| tree.at[n]).reduce(|a, b| tree.common(a, b)).unwrap_or(0);
            let mut node = tree.order[at];
            while let Some((&header, _)) = tree.loops.iter().find(|(_, body)| body.contains(&node) && !body.contains(&home)) {
                node = tree.order[tree.idom[tree.at[header]]];
            }
            if !self.nodes[node].cold && calls.iter().all(|&(n, _)| self.nodes[n].cold) {
                written.insert(p, calls.clone());
                each.insert(p);
                continue;
            }
            let line = calls.iter().filter(|(n, _)| *n == node).map(|&(_, i)| i).min().unwrap_or(lines[node].len());
            if !tree.dominates(home, node) || node == home && line < from {
                return Err("a pointer before it is computed".into());
            }
            written.insert(p, vec![(node, line)]);
        }
        // Two share a slot when neither is written while the other is live.
        let mut apart: BTreeMap<usize, BTreeSet<usize>> = spilled.keys().map(|&p| (p, BTreeSet::new())).collect();
        let mut meet = |p: usize, q: usize| {
            if p != q {
                apart.entry(p).or_default().insert(q);
                apart.entry(q).or_default().insert(p);
            }
        };
        for (_, _, live) in &crossed {
            let live: Vec<usize> = live.iter().filter(|p| spilled.contains_key(p)).collect();
            for (i, &p) in live.iter().enumerate() {
                for &q in &live[..i] {
                    meet(p, q);
                }
            }
        }
        let mut writes: HashMap<usize, Vec<(usize, usize)>> = HashMap::new(); // by node: the line and the pointer
        for (&p, places) in &written {
            for &(n, i) in places {
                writes.entry(n).or_default().push((i, p));
            }
        }
        for (&n, list) in &writes {
            let mut see = |i: usize, live: &Set| {
                for &(_, p) in list.iter().filter(|(line, _)| *line == i) {
                    for q in live.iter().filter(|q| written.contains_key(q)) {
                        // Written in many places, it may be anywhere.
                        if each.contains(&q) || written[&q].iter().any(|&(m, j)| if m == n { j <= i } else { tree.dominates(m, n) }) {
                            meet(p, q);
                        }
                    }
                }
            };
            let mut live = end(&live, n);
            last[n].iter().for_each(|&u| live.add(u));
            see(lines[n].len(), &live);
            up(n, &mut live, false, &mut |i, live| {
                // Before the line rather than after it.
                let mut live = live.clone();
                lines[n][i].uses.iter().filter_map(|&u| index[u]).for_each(|u| live.add(u));
                see(i, &live);
            });
        }
        let mut slot: HashMap<usize, usize> = HashMap::new();
        for (&p, others) in &apart {
            let taken: BTreeSet<usize> = others.iter().filter(|&&q| number[q] == number[p]).filter_map(|q| slot.get(q)).copied().collect();
            slot.insert(p, (0..).find(|s| !taken.contains(s)).unwrap_or(0));
        }
        let most = |numbers: bool| slot.iter().filter(|(p, _)| number[**p] == numbers).map(|(_, s)| s + 1).max().unwrap_or(0);
        let (slots, kept) = (most(false), most(true));
        if slots > MAX_SLOTS {
            return Err(format!("{slots} pointers live across calls"));
        }
        for (n, i, live) in &crossed {
            if let Some(site) = lines[*n][*i].site {
                self.sites[site].mask = live.iter().filter(|&p| !number[p]).fold(0, |mask, p| mask | 1 << slot[&p]);
            }
        }
        // A rejected function or one with no spills needs no reload
        // analysis. Compute the second fixed point only for the survivors.
        let near = flow(true);
        let mut again: HashMap<(usize, usize), Set> = HashMap::new();
        for (n, lines) in lines.iter().enumerate() {
            if lines.iter().any(|line| line.site.is_some()) {
                up(n, &mut end(&near, n), true, &mut |i, set| {
                    if lines[i].site.is_some() {
                        again.insert((n, i), set.clone());
                    }
                });
            }
        }
        // The names that have each pointer again.
        let base = self.slots.len() + kept;
        let first = self.slots.len();
        self.slots.extend(std::iter::repeat_n(8, kept));
        // A pointer is in a part of one slot, which the collector knows.
        let place = |p: usize| if number[p] { format!("ss{} + 0", first + slot[&p]) } else { format!("ss{base} + {}", 8 * slot[&p]) };
        let mut read: HashMap<(usize, usize), Vec<(usize, Name)>> = HashMap::new();
        for (&at, near) in &again {
            let back: Vec<usize> = near.iter().filter(|p| spilled.contains_key(p)).collect();
            for p in back {
                let n = self.name(self.types[names[p]]);
                read.entry(at).or_default().push((p, n));
            }
        }
        let mut versions: HashMap<usize, Versions> = spilled.keys().map(|&p| (p, Versions::default())).collect();
        let mut ends: HashMap<(usize, usize), Name> = HashMap::new(); // what a node leaves: by pointer and node
        for p in spilled.keys() {
            ends.insert((*p, defined[*p].0), names[*p]);
        }
        let mut order: Vec<_> = read.iter().collect();
        order.sort_unstable_by_key(|(at, _)| **at);
        for (&(n, _), list) in order {
            for &(p, name) in list {
                ends.insert((p, n), name); // The last call of the node wins.
            }
        }
        for n in 0..count {
            let mut now: HashMap<usize, Name> = HashMap::new();
            let mut text = String::new();
            for i in 0..=lines[n].len() {
                let mut due: Vec<usize> = writes.get(&n).into_iter().flatten().filter(|(line, _)| *line == i).map(|(_, p)| *p).collect();
                due.sort_unstable();
                for p in due {
                    // Read again since, it may have another name there.
                    let from = if each.contains(&p) { self.renamed(&[names[p]], n, &defined, &index, &mut now, &mut versions, &ends)[0] } else { names[p] };
                    let a = self.name("i64");
                    text += &format!("  %{a}% = stack_addr {}\n  store volatile %{from}%, %{a}%\n", place(p));
                }
                let Some(line) = lines[n].get(i).cloned() else { break };
                if line.keeps {
                    continue;
                }
                let fresh = self.renamed(&line.uses, n, &defined, &index, &mut now, &mut versions, &ends);
                // The names of its results stay.
                let mut at = 0;
                for (k, part) in line.text.split('%').enumerate() {
                    if k % 2 == 0 {
                        text += part;
                        continue;
                    }
                    let name = if at < line.defs.len() { line.defs[at] } else { fresh[at - line.defs.len()] };
                    text += &format!("%{name}%");
                    at += 1;
                }
                text += "\n";
                for &(p, name) in read.get(&(n, i)).into_iter().flatten() {
                    let a = self.name("i64");
                    text += &format!("  %{a}% = stack_addr {}\n  %{name}% = load.{} volatile %{a}%\n", place(p), self.types[names[p]]);
                    now.insert(p, name);
                }
            }
            self.nodes[n].text = text;
            lines[n].clear();
            // The end of the node.
            let mut end = std::mem::replace(&mut self.nodes[n].end, End::None);
            match &mut end {
                End::If(c, ..) | End::Switch(c, _) => *c = self.renamed(&[*c], n, &defined, &index, &mut now, &mut versions, &ends)[0],
                End::Return(list) => *list = self.renamed(list, n, &defined, &index, &mut now, &mut versions, &ends),
                End::None | End::Jump(_) => {}
            }
            for e in end.edges() {
                for k in 0..self.nodes[e.to].params.len() {
                    let p = &self.nodes[e.to].params[k];
                    // Those made here already have the name they need.
                    if self.alias[p.name].is_none()
                        && let Some(&a) = p.args.get(e.at)
                        && a < self.holds.len()
                    {
                        let new = self.renamed(&[a], n, &defined, &index, &mut now, &mut versions, &ends)[0];
                        self.nodes[e.to].params[k].args[e.at] = new;
                    }
                }
            }
            self.nodes[n].end = end;
        }
        self.collapse();
        Ok(slots)
    }

    /// The names that have the values of `uses` at this point of node `n`:
    /// those that `now` has were read again in this node.
    #[allow(clippy::too_many_arguments)]
    fn renamed(
        &mut self,
        uses: &[Name],
        n: usize,
        defined: &[(usize, usize)],
        index: &[Option<usize>],
        now: &mut HashMap<usize, Name>,
        versions: &mut HashMap<usize, Versions>,
        ends: &HashMap<(usize, usize), Name>,
    ) -> Vec<Name> {
        let mut out = Vec::new();
        for &u in uses {
            let u = self.resolve(u);
            let Some(p) = index.get(u).copied().flatten().filter(|p| versions.contains_key(p)) else {
                out.push(u);
                continue;
            };
            let name = match now.get(&p) {
                Some(&name) => name,
                None if defined[p].0 == n => u,
                None => self.version(p, u, n, versions, ends),
            };
            now.insert(p, name);
            out.push(name);
        }
        out
    }

    /// The name that has pointer `p`, first called `first`, at the start of node
    /// `n`, where it is not defined.
    fn version(&mut self, p: usize, first: Name, n: usize, versions: &mut HashMap<usize, Versions>, ends: &HashMap<(usize, usize), Name>) -> Name {
        let known = |versions: &HashMap<usize, Versions>, n: usize| versions.get(&p).and_then(|v| v.before.get(&n)).copied();
        // Up the nodes with one way in, then one name for each of the ways in.
        let mut work = vec![n];
        while let Some(&n) = work.last() {
            if known(versions, n).is_some() {
                work.pop();
                continue;
            }
            let preds = self.nodes[n].preds.clone();
            if let &[from] = preds.as_slice() {
                let Some(name) = ends.get(&(p, from)).copied().or_else(|| known(versions, from)) else {
                    work.push(from);
                    continue;
                };
                versions.entry(p).or_default().before.insert(n, name);
                work.pop();
                continue;
            }
            // Its own name first: the ways in may come from after it.
            let name = self.name(self.types[first]);
            versions.entry(p).or_default().before.insert(n, name);
            let mut args = Vec::new();
            for from in preds {
                args.push(match ends.get(&(p, from)) {
                    Some(&name) => name,
                    None => self.version(p, first, from, versions, ends),
                });
            }
            self.nodes[n].params.push(Param { name, args });
            work.pop();
        }
        known(versions, n).unwrap_or(first)
    }
}
