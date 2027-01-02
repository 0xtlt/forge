//! Splits a compiled crate into the objects of its codegen units.
//!
//! The optimizer sees the crate as one module, and the linker loads an
//! archive member as a whole. So the definitions of a library go back to
//! objects of the granularity rustc asked for (see [`Units`]), and loading
//! one of them never brings in a symbol that the source of its codegen unit
//! has no path to:
//!
//! * What a unit defines, and the linker or only this crate knows by name,
//!   is in the object of that unit.
//! * What no single unit owns (a copy of an `#[inline]` function that stands
//!   for the other units' copies, a helper the optimizer made, a constant) is
//!   in the object of the unit that uses it, or in one for several units.
//!   Each of these would load everything that object refers to without it
//!   (see [`share`]).
//! * Small anonymous constants are copied to each object that refers to them,
//!   and so are strings, which the linker merges.
//!
//! A local symbol that another object refers to becomes a hidden one, with a
//! name no other crate has.

use forge_codegen::{CompiledFunction, RelocKind, RelocTarget};
use forge_ir::body_cache::SymbolRefs;
use forge_ir::units::Units;
use forge_ir::{
    DataDecl, DataId, DataKind, DebugInfo, FuncDecl, FuncId, Linkage, ModuleDecls, Personality, Symbol, pack_loc, unpack_loc,
};
use rustc_hash::{FxHashMap, FxHashSet};
use std::cmp::Reverse;
use std::sync::Mutex;

use crate::fold::ANON_DATA_PREFIX;

/// One of the objects of a split crate.
pub struct UnitObject {
    /// The index in [`Units::names`], or past its end for an object that
    /// belongs to several units.
    pub index: usize,
    pub decls: ModuleDecls,
    pub funcs: Vec<(FuncId, CompiledFunction)>,
}

const NONE: u32 = u32::MAX;

/// The size up to which a copy of a constant is less than a symbol for it.
const COPIED_BYTES: usize = 16;

/// What decides the object of a definition.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    /// Not defined in the module.
    Absent,
    Unit(u32),
    /// Wherever it is used.
    Free,
    /// A copy everywhere it is used.
    Copied,
}

/// The references between the definitions of the module. A node is a
/// function, a data object after all the functions, or an external dependency
/// without its own IR declaration.
struct Graph {
    funcs: usize,
    targets: Vec<u32>,
    /// Per node, its part of `targets`.
    ranges: Vec<(u32, u32)>,
}

impl Graph {
    fn node(&self, s: Symbol) -> usize {
        match s {
            Symbol::Func(f) => f.index(),
            Symbol::Data(d) => self.funcs + d.index(),
        }
    }

    fn refs(&self, node: usize) -> &[u32] {
        let (from, to) = self.ranges[node];
        &self.targets[from as usize..to as usize]
    }

    fn add(&mut self, node: usize, refs: impl Iterator<Item = Symbol>) {
        let from = self.targets.len() as u32;
        for s in refs {
            let t = self.node(s) as u32;
            self.targets.push(t);
        }
        self.ranges[node] = (from, self.targets.len() as u32);
    }

    fn external(&mut self) -> u32 {
        let node = self.ranges.len() as u32;
        self.ranges.push((0, 0));
        node
    }

    fn new(decls: &ModuleDecls, funcs: &mut [(FuncId, CompiledFunction)]) -> Self {
        let mut g = Graph {
            funcs: decls.funcs.len(),
            targets: Vec::new(),
            ranges: vec![(0, 0); decls.funcs.len() + decls.datas.len()],
        };
        let mut refs = Vec::new();
        let mut libcalls = FxHashMap::default();
        for (id, cf) in funcs {
            cf.map_symbols(&mut |s| {
                refs.push(s);
                Some(s)
            });
            refs.extend(personality(decls, cf).map(Symbol::Func));
            g.add(id.index(), refs.drain(..));
            // map_symbols only visits IR symbols. A runtime call is a
            // strong requirement even if a source declaration is weak.
            for r in &cf.relocs {
                if let RelocTarget::LibCall(call) = r.target {
                    let target = *libcalls.entry(call.symbol_name()).or_insert_with(|| g.external());
                    g.targets.push(target);
                }
            }
            g.ranges[id.index()].1 = g.targets.len() as u32;
        }
        for (i, d) in decls.datas.iter().enumerate() {
            g.add(g.funcs + i, d.relocs.iter().map(|r| r.target));
        }
        g
    }
}

/// The declaration of the personality routine `cf` needs, if the module has
/// one: the writers look for it by name.
fn personality(decls: &ModuleDecls, cf: &CompiledFunction) -> Option<FuncId> {
    if cf.lsda.is_empty() {
        return None;
    }
    let own = if cf.personality == Personality::Rust { decls.personality } else { None };
    own.or_else(|| decls.func_by_name(cf.personality.symbol()))
}

/// Where everything goes.
struct Plan {
    /// Per node, the object that defines it ([`NONE`]: none, or copies).
    owner: Vec<u32>,
    /// Per node, whether it is local to the module and not to its object.
    shared: Vec<bool>,
    /// Per object, imports that were weak before the merge.
    weak: Vec<FxHashSet<u32>>,
    /// Per object, the constants it has a copy of.
    copies: Vec<Vec<u32>>,
}

fn places(decls: &ModuleDecls, funcs: &[(FuncId, CompiledFunction)], units: &Units) -> Vec<Place> {
    let count = units.names.len() as u32;
    let mut place = vec![Place::Absent; decls.funcs.len() + decls.datas.len()];
    for (id, _) in funcs {
        place[id.index()] = match decls.home.get(id.index()) {
            Some(&unit) if unit < count => Place::Unit(unit),
            _ => Place::Free,
        };
    }
    let datas = &mut place[decls.funcs.len()..];
    for (p, d) in datas.iter_mut().zip(&decls.datas) {
        if !d.linkage.is_definition() {
            continue;
        }
        let anonymous = d.linkage == Linkage::Local && d.name.starts_with(ANON_DATA_PREFIX);
        let plain = d.kind == DataKind::ReadOnly && d.section.is_none() && !d.used && !d.compiler_used;
        let constant = plain && d.relocs.is_empty() && (d.mergeable_string || d.bytes.len() <= COPIED_BYTES);
        *p = match units.of_data(&d.name) {
            _ if anonymous && constant => Place::Copied,
            Some(unit) if !anonymous => Place::Unit(unit),
            _ => Place::Free,
        };
    }
    for a in &decls.data_aliases {
        let p = &mut datas[a.target.index()];
        if *p == Place::Copied {
            *p = Place::Free;
        }
    }
    place
}

/// A set of small numbers.
#[derive(Clone, PartialEq)]
struct Bits(Vec<u64>);

impl Bits {
    fn new(len: usize) -> Self {
        Bits(vec![0; len.div_ceil(64)])
    }
    fn insert(&mut self, i: usize) {
        self.0[i / 64] |= 1 << (i % 64);
    }
    fn contains(&self, i: usize) -> bool {
        self.0[i / 64] & (1 << (i % 64)) != 0
    }
    fn add(&mut self, other: &Bits) {
        self.0.iter_mut().zip(&other.0).for_each(|(a, b)| *a |= b);
    }
    fn keep(&mut self, other: &Bits) {
        self.0.iter_mut().zip(&other.0).for_each(|(a, b)| *a &= b);
    }
    fn within(&self, other: &Bits) -> bool {
        self.0.iter().zip(&other.0).all(|(a, b)| a & !b == 0)
    }
}

/// An object for definitions that several units use.
struct Shared {
    /// What loading it makes the linker look for, itself or through the
    /// other objects of this kind that it loads.
    needs: Bits,
    /// What every unit that loads it needs in any case.
    allowed: Bits,
    /// The other objects of this kind that it loads.
    loads: Bits,
}

/// Puts the free definitions that several units use in as few objects as it
/// can. Returns the one of each such node, or [`NONE`].
///
/// An object per set of users would be exact, and be hundreds of them for a
/// large crate, with a function or two in each. Two sets can share one when
/// that makes no unit load anything new: all that one set refers to, each
/// user of the other refers to as well.
fn share(decls: &ModuleDecls, graph: &Graph, place: &[Place], users: &[Vec<u32>], members: &[Vec<u32>]) -> (Vec<u32>, usize) {
    let units = members.len();
    let of_node = |n: usize| place[n] == Place::Free && users[n].len() > 1;
    // What a shared definition can need: a unit, for a symbol that only its
    // object can have, or a symbol, which another archive may define too.
    let mut number = vec![NONE; place.len()];
    let mut count = units;
    for n in (0..place.len()).filter(|&n| of_node(n)) {
        for &t in graph.refs(n) {
            let t = t as usize;
            if number[t] == NONE {
                number[t] = match place[t] {
                    Place::Free | Place::Copied => continue,
                    Place::Unit(u) if hidden(decls, graph, t) => u,
                    Place::Unit(_) | Place::Absent => {
                        count += 1;
                        count as u32 - 1
                    }
                };
            }
        }
    }
    // What each unit needs as it is. Needing another unit brings the symbols
    // that one defines.
    let mut defines = vec![Bits::new(count); units];
    for (u, own) in members.iter().enumerate() {
        defines[u].insert(u);
        own.iter().map(|&n| number[n as usize]).filter(|&e| e != NONE).for_each(|e| defines[u].insert(e as usize));
    }
    let mut needed = defines.clone();
    for (n, p) in place.iter().enumerate() {
        let own;
        let by: &[u32] = match p {
            Place::Unit(u) => {
                own = [*u];
                &own
            }
            _ => &users[n],
        };
        for &t in graph.refs(n) {
            let t = t as usize;
            match place[t] {
                Place::Unit(v) if hidden(decls, graph, t) => {
                    by.iter().for_each(|&u| needed[u as usize].add(&defines[v as usize]));
                }
                _ if number[t] != NONE => by.iter().for_each(|&u| needed[u as usize].insert(number[t] as usize)),
                _ => {}
            }
        }
    }

    let mut sets: FxHashMap<&[u32], Vec<u32>> = FxHashMap::default();
    for n in (0..place.len()).filter(|&n| of_node(n)) {
        sets.entry(&users[n]).or_default().push(n as u32);
    }
    let mut sets: Vec<(&[u32], Vec<u32>)> = sets.into_iter().collect();
    // What a definition refers to has all its users, and maybe more: it has
    // its object by then, or is of the same set.
    sets.sort_unstable_by_key(|(set, _)| (Reverse(set.len()), *set));
    let limit = sets.len();
    let mut objects: Vec<Shared> = Vec::new();
    let mut object_of = vec![NONE; place.len()];
    for (set, nodes) in sets {
        let (mut needs, mut loads) = (Bits::new(count), Bits::new(limit));
        for &t in nodes.iter().flat_map(|&n| graph.refs(n as usize)) {
            if number[t as usize] != NONE {
                needs.insert(number[t as usize] as usize);
            } else if object_of[t as usize] != NONE {
                let o = object_of[t as usize] as usize;
                if !loads.contains(o) {
                    loads.insert(o);
                    loads.add(&objects[o].loads);
                    needs.add(&objects[o].needs);
                }
            }
        }
        let mut allowed = needed[set[0] as usize].clone();
        set[1..].iter().for_each(|&u| allowed.keep(&needed[u as usize]));
        let found = objects.iter().position(|o| needs.within(&o.allowed) && o.needs.within(&allowed));
        let o = found.unwrap_or(objects.len());
        match objects.get_mut(o) {
            None => objects.push(Shared { needs, allowed, loads }),
            Some(own) => {
                own.needs.add(&needs);
                own.allowed.keep(&allowed);
                own.loads.add(&loads);
                let own = Shared { needs: own.needs.clone(), allowed: own.allowed.clone(), loads: own.loads.clone() };
                for (i, other) in objects.iter_mut().enumerate() {
                    if other.loads.contains(o) {
                        other.needs.add(&own.needs);
                        other.loads.add(&own.loads);
                    }
                    if own.loads.contains(i) {
                        other.allowed.keep(&own.allowed);
                    }
                }
            }
        }
        nodes.iter().for_each(|&n| object_of[n as usize] = o as u32);
    }
    (object_of, objects.len())
}

/// Whether only the object that defines this node can define its symbol.
fn hidden(decls: &ModuleDecls, graph: &Graph, n: usize) -> bool {
    let linkage = match n.checked_sub(graph.funcs) {
        None => decls.funcs[n].linkage,
        Some(d) => decls.datas[d].linkage,
    };
    matches!(linkage, Linkage::Local | Linkage::Hidden)
}

/// The units that can load each free or copied definition, in order.
fn collect_users(
    graph: &Graph,
    place: &[Place],
    members: &[Vec<u32>],
    weak: impl Fn(usize, u32, u32) -> bool,
) -> Vec<Vec<u32>> {
    let mut users: Vec<Vec<u32>> = vec![Vec::new(); place.len()];
    let mut stack: Vec<u32> = Vec::new();
    for (u, own) in members.iter().enumerate() {
        let u = u as u32;
        stack.extend(own);
        while let Some(n) = stack.pop() {
            for &t in graph.refs(n as usize) {
                let of = &mut users[t as usize];
                if matches!(place[t as usize], Place::Free | Place::Copied)
                    && of.last() != Some(&u)
                    && !weak(n as usize, t, u)
                {
                    of.push(u);
                    stack.push(t);
                }
            }
        }
    }
    users
}

/// Give weak references a separate external node so grouping cannot turn
/// them into strong requirements. Return the original node of each one.
fn weak_targets(
    decls: &ModuleDecls,
    graph: &mut Graph,
    units: &Units,
    place: &mut [Place],
    members: &mut Vec<Vec<u32>>,
) -> FxHashMap<u32, u32> {
    let mut targets = FxHashMap::default();
    let mut original = FxHashMap::default();
    for (name, uses) in units.weak_imports() {
        let symbol = decls.func_by_name(name).map(Symbol::Func).or_else(|| decls.data_by_name(name).map(Symbol::Data));
        let Some(symbol) = symbol else { continue };
        let node = graph.node(symbol);
        let weak = graph.external();
        targets.insert(node as u32, (weak, uses));
    }
    if !targets.is_empty() {
        let funcs = graph.funcs;
        let source = |n: usize| match n.checked_sub(funcs) {
            None => &decls.funcs[n].name,
            Some(d) => &decls.datas[d].name,
        };
        // Identify consumers before combining their bindings. Following
        // a weak edge here would let an optional user influence the
        // imports of the definition it points to.
        let users = collect_users(graph, place, members, |n, t, u| {
            targets.get(&t).is_some_and(|(_, uses)| uses.is_weak(source(n), &[u]))
        });
        for (n, &p) in place.iter().enumerate() {
            let consumers = match &p {
                Place::Unit(unit) => std::slice::from_ref(unit),
                _ => &users[n][..],
            };
            let (start, end) = graph.ranges[n];
            for t in &mut graph.targets[start as usize..end as usize] {
                if let Some(&(weak, uses)) = targets.get(t)
                    && uses.is_weak(source(n), consumers)
                {
                    original.insert(weak, *t);
                    *t = weak;
                }
            }
        }
        // A definition reached only weakly needs its own archive member.
        // Make it a root so its dependencies follow it, even when one
        // of them points back to the importing unit.
        let mut roots: Vec<_> = original
            .values()
            .copied()
            .filter(|&t| place[t as usize] == Place::Free && users[t as usize].is_empty())
            .collect();
        roots.sort_unstable();
        for t in roots {
            place[t as usize] = Place::Unit(members.len() as u32);
            members.push(vec![t]);
        }
    }
    original
}

fn plan(decls: &ModuleDecls, graph: &mut Graph, mut place: Vec<Place>, units: &Units) -> Plan {
    place.resize(graph.ranges.len(), Place::Absent);
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); units.names.len()];
    for (n, p) in place.iter().enumerate() {
        if let Place::Unit(u) = p {
            members[*u as usize].push(n as u32);
        }
    }
    let original = weak_targets(decls, graph, units, &mut place, &mut members);
    let count = members.len();
    let nodes = graph.ranges.len();
    place.resize(nodes, Place::Absent);
    // Shared references now have their final binding for all consumers.
    let users = collect_users(graph, &place, &members, |_, _, _| false);
    let (shared_object, objects) = share(decls, graph, &place, &users, &members);
    let mut objects = count + objects;
    let mut owner = vec![NONE; nodes];
    let mut left = Vec::new();
    for (n, p) in place.iter().enumerate() {
        owner[n] = match (p, &users[n][..]) {
            (Place::Absent | Place::Copied, _) => continue,
            (Place::Unit(u), _) => *u,
            (Place::Free, []) => {
                left.push(n);
                continue;
            }
            (Place::Free, &[u]) => u,
            (Place::Free, _) => count as u32 + shared_object[n],
        };
    }
    // What nothing uses, such as the initializer of the profile counters,
    // stays with what it uses.
    let mut stack: Vec<u32> = Vec::new();
    loop {
        let before = left.len();
        left.retain(|&n| {
            let to = graph.refs(n).iter().map(|&t| owner[t as usize]).find(|&o| o != NONE);
            let Some(o) = to else { return true };
            owner[n] = o;
            stack.push(n as u32);
            false
        });
        // The profile flush routine follows the counters. Its metadata
        // and any further allocations it reaches must follow it too.
        while let Some(n) = stack.pop() {
            for &t in graph.refs(n as usize) {
                let i = t as usize;
                if place[i] == Place::Free && owner[i] == NONE {
                    owner[i] = owner[n as usize];
                    stack.push(t);
                }
            }
        }
        left.retain(|&n| owner[n] == NONE);
        if left.len() == before {
            break;
        }
    }
    // Disconnected definitions have no reason to load the first unit.
    if !left.is_empty() {
        for n in left {
            owner[n] = objects as u32;
        }
        objects += 1;
    }

    let mut of_object: Vec<Vec<u32>> = vec![Vec::new(); objects];
    for (n, &o) in owner.iter().enumerate() {
        if o != NONE {
            of_object[o as usize].push(n as u32);
        }
    }
    let local = |n: usize| match n.checked_sub(graph.funcs) {
        None => decls.funcs[n].linkage == Linkage::Local,
        Some(d) => decls.datas[d].linkage == Linkage::Local,
    };
    let mut weak = vec![FxHashSet::default(); objects];
    let mut shared = vec![false; nodes];
    let mut seen = vec![NONE; nodes];
    let mut copies: Vec<Vec<u32>> = Vec::with_capacity(of_object.len());
    for (o, own) in of_object.iter().enumerate() {
        let o = o as u32;
        let mut copied = Vec::new();
        stack.extend(own);
        while let Some(n) = stack.pop() {
            for &t in graph.refs(n as usize) {
                // A weak edge visits its own node. Visiting the original
                // node as well makes the import strong in this object.
                if std::mem::replace(&mut seen[t as usize], o) == o {
                    continue;
                }
                let symbol = if let Some(&symbol) = original.get(&t) {
                    weak[o as usize].insert(symbol);
                    symbol
                } else {
                    t
                };
                let i = symbol as usize;
                if place[i] == Place::Copied {
                    copied.push(symbol);
                    stack.push(symbol);
                } else if owner[i] != NONE && owner[i] != o && local(i) {
                    shared[i] = true;
                }
            }
        }
        weak[o as usize].retain(|&t| seen[t as usize] != o);
        copied.sort_unstable();
        copies.push(copied);
    }
    Plan { owner, shared, weak, copies }
}

/// An object being put together, whose declarations have numbers of their own.
struct Builder<'a> {
    from: &'a ModuleDecls,
    shared: &'a [bool],
    tag: &'a str,
    weak: &'a FxHashSet<u32>,
    out: ModuleDecls,
    funcs: FxHashMap<FuncId, FuncId>,
    datas: FxHashMap<DataId, DataId>,
}

impl Builder<'_> {
    fn name(&self, node: usize, name: &str) -> String {
        if self.shared[node] { format!("{name}.llvm.{}", self.tag) } else { name.to_owned() }
    }

    fn import(&self, node: usize, linkage: Linkage) -> Linkage {
        if self.weak.contains(&(node as u32)) {
            Linkage::WeakImport
        } else if linkage.is_definition() {
            Linkage::Import
        } else {
            linkage
        }
    }

    fn define_func(&mut self, id: FuncId) {
        let d = self.from.func(id);
        let linkage = if self.shared[id.index()] { Linkage::Hidden } else { d.linkage };
        let name = self.name(id.index(), &d.name);
        self.add_func(id, FuncDecl { name, linkage, local_abi: self.shared[id.index()], ..d.clone() });
    }

    fn add_func(&mut self, id: FuncId, d: FuncDecl) -> FuncId {
        let new = self.out.declare_func(&d.name, d.sig.clone(), d.linkage);
        self.out.funcs[new.index()] = d;
        self.funcs.insert(id, new);
        new
    }

    fn func(&mut self, id: FuncId) -> FuncId {
        if let Some(&f) = self.funcs.get(&id) {
            return f;
        }
        let d = self.from.func(id);
        let linkage = self.import(id.index(), d.linkage);
        let name = self.name(id.index(), &d.name);
        self.add_func(id, FuncDecl { name, linkage, used: false, comdat: None, local_abi: self.shared[id.index()], ..d.clone() })
    }

    /// Declares `id` as defined in this object, without its relocations.
    fn define_data(&mut self, id: DataId) {
        let node = self.from.funcs.len() + id.index();
        let d = self.from.data(id);
        let linkage = if self.shared[node] { Linkage::Hidden } else { d.linkage };
        let name = self.name(node, &d.name);
        self.add_data(id, DataDecl { name, linkage, ..d.clone() });
    }

    fn add_data(&mut self, id: DataId, d: DataDecl) -> DataId {
        let new = self.out.declare_data(&d.name, d.linkage, d.kind);
        self.out.datas[new.index()] = d;
        self.datas.insert(id, new);
        new
    }

    fn data(&mut self, id: DataId) -> DataId {
        if let Some(&d) = self.datas.get(&id) {
            return d;
        }
        let d = self.from.data(id);
        let import = DataDecl {
            name: self.name(self.from.funcs.len() + id.index(), &d.name),
            linkage: self.import(self.from.funcs.len() + id.index(), d.linkage),
            kind: d.kind,
            align: d.align,
            bytes: Vec::new(),
            relocs: Vec::new(),
            used: false,
            compiler_used: false,
            elf_hidden: d.elf_hidden,
            mergeable_string: false,
            section: None,
            comdat: None,
        };
        self.add_data(id, import)
    }

    fn symbol(&mut self, s: Symbol) -> Symbol {
        match s {
            Symbol::Func(f) => Symbol::Func(self.func(f)),
            Symbol::Data(d) => Symbol::Data(self.data(d)),
        }
    }
}

/// What goes to one object, as indices of the module's tables.
#[derive(Default)]
struct Contents {
    /// In the order of the module's code.
    funcs: Vec<(FuncId, CompiledFunction)>,
    datas: Vec<DataId>,
    debug_funcs: Vec<u32>,
    debug_vars: Vec<u32>,
    data_aliases: Vec<u32>,
    func_aliases: Vec<u32>,
}

/// Splits the module of `decls`, whose compiled functions are `funcs`, and
/// gives each object to `emit`, on several threads. Returns the results in
/// the order of the objects. A unit without definitions left has no object,
/// except the first one.
pub fn split_units<T: Send>(
    mut decls: ModuleDecls,
    mut funcs: Vec<(FuncId, CompiledFunction)>,
    units: &Units,
    emit: impl Fn(UnitObject) -> T + Sync,
) -> Vec<T> {
    let mut graph = Graph::new(&decls, &mut funcs);
    let place = places(&decls, &funcs, units);
    let Plan { owner, shared, weak, copies } = plan(&decls, &mut graph, place, units);
    drop(graph);
    let tag = if shared.contains(&true) { units.promotion_tag(&decls, &funcs) } else { String::new() };

    // A promoted Wasm function needs one table entry even if only
    // other objects take its address. Keep its entry through folding
    // and tell the writer to define the return-pointer thunk here.
    if decls.ptr_32 {
        let mut address = |id: FuncId| {
            let d = &mut decls.funcs[id.index()];
            if shared[id.index()] && forge_wasm::abi::multivalue_returns(d) {
                d.addr_significant = true;
            }
        };
        for r in funcs.iter().flat_map(|(_, cf)| &cf.relocs) {
            if let (RelocKind::WasmTableIndexSleb, RelocTarget::Func(id)) = (r.kind, r.target) {
                address(id);
            }
        }
        for r in decls.datas.iter().flat_map(|d| &d.relocs) {
            if let Symbol::Func(id) = r.target {
                address(id);
            }
        }
    }

    let nf = decls.funcs.len();
    let mut contents: Vec<Contents> = Vec::new();
    contents.resize_with(copies.len(), Default::default);
    for (id, cf) in funcs {
        contents[owner[id.index()] as usize].funcs.push((id, cf));
    }
    for i in 0..decls.datas.len() {
        if owner[nf + i] != NONE {
            contents[owner[nf + i] as usize].datas.push(DataId::new(i));
        }
    }
    for (c, copied) in contents.iter_mut().zip(copies) {
        c.datas.extend(copied.into_iter().map(|n| DataId::new(n as usize - nf)));
        c.datas.sort_unstable();
    }
    for (i, a) in decls.data_aliases.iter().enumerate() {
        contents[owner[nf + a.target.index()] as usize].data_aliases.push(i as u32);
    }
    for (i, a) in decls.func_aliases.iter().enumerate() {
        contents[owner[a.target.index()] as usize].func_aliases.push(i as u32);
    }
    let debug = decls.debug.take();
    if let Some(dbg) = &debug {
        for (i, f) in dbg.funcs.iter().enumerate() {
            if let Some(c) = contents.get_mut(owner[f.func.index()] as usize) {
                c.debug_funcs.push(i as u32);
            }
        }
        for (i, v) in dbg.vars.iter().enumerate() {
            if let Some(c) = contents.get_mut(owner[v.func.index()] as usize) {
                c.debug_vars.push(i as u32);
            }
        }
    }
    let undefined = std::mem::take(&mut decls.undefined);
    let settings = decls.settings();
    let objects: Vec<(usize, Mutex<Option<Contents>>)> = contents
        .into_iter()
        .enumerate()
        .filter(|(i, c)| *i == 0 || !c.funcs.is_empty() || !c.datas.is_empty())
        .map(|(i, c)| (i, Mutex::new(Some(c))))
        .collect();
    let threads = forge_ir::threads::limit().max(1);
    crate::par_chunks(objects.len(), 1, threads, |k, _| {
        let (index, contents) = &objects[k];
        let contents = contents.lock().unwrap().take().expect("an object is written once");
        let mut out = settings.clone();
        if *index == 0 {
            out.undefined.clone_from(&undefined);
        }
        let b = Builder {
            from: &decls,
            shared: &shared,
            tag: &tag,
            weak: &weak[*index],
            out,
            funcs: FxHashMap::default(),
            datas: FxHashMap::default(),
        };
        let name = units.names.get(*index).map(|name| (name.as_str(), units.names[0].as_str()));
        emit(build(b, contents, debug.as_deref(), name, *index))
    })
}

fn build(mut b: Builder<'_>, contents: Contents, debug: Option<&DebugInfo>, name: Option<(&str, &str)>, index: usize) -> UnitObject {
    let Contents { mut funcs, datas, debug_funcs, debug_vars, data_aliases, func_aliases } = contents;
    let mut ids: Vec<FuncId> = funcs.iter().map(|(id, _)| *id).collect();
    ids.sort_unstable();
    for id in ids {
        b.define_func(id);
    }
    for &id in &datas {
        b.define_data(id);
    }
    for id in &datas {
        let new = b.datas[id];
        let mut relocs = std::mem::take(&mut b.out.datas[new.index()].relocs);
        for r in &mut relocs {
            r.target = b.symbol(r.target);
        }
        b.out.datas[new.index()].relocs = relocs;
    }
    for (id, cf) in &mut funcs {
        if let Some(p) = personality(b.from, cf) {
            let p = b.func(p);
            if cf.personality == Personality::Rust {
                b.out.personality = Some(p);
            }
        }
        cf.map_symbols(&mut |s| Some(b.symbol(s)));
        *id = b.funcs[id];
    }
    for i in data_aliases {
        let a = &b.from.data_aliases[i as usize];
        let target = b.datas[&a.target];
        b.out.add_data_alias_at(&a.name, target, a.offset, a.linkage);
    }
    for i in func_aliases {
        let a = &b.from.func_aliases[i as usize];
        let target = b.funcs[&a.target];
        b.out.add_func_alias(&a.name, target, a.linkage);
    }
    if let Some(from) = debug {
        // Only the files that the object's own code names.
        let mut files: Vec<String> = Vec::new();
        let mut numbers: FxHashMap<u32, u32> = FxHashMap::default();
        let mut file = |n: u32| {
            let Some(path) = from.files.get(n as usize) else { return n };
            *numbers.entry(n).or_insert_with(|| {
                files.push(path.clone());
                files.len() as u32 - 1
            })
        };
        let mut dbg = DebugInfo {
            producer: from.producer.clone(),
            name: from.name.clone(),
            comp_dir: from.comp_dir.clone(),
            level: from.level,
            ..Default::default()
        };
        if let Some((own, first)) = name
            && let Some(krate) = from.name.strip_suffix(first)
        {
            dbg.name = format!("{krate}{own}");
        }
        for i in debug_funcs {
            let mut f = from.funcs[i as usize].clone();
            f.file = file(f.file);
            f.func = b.funcs[&f.func];
            dbg.funcs.push(f);
        }
        for i in debug_vars {
            let mut v = from.vars[i as usize].clone();
            v.file = file(v.file);
            v.func = b.funcs[&v.func];
            dbg.vars.push(v);
        }
        for (_, l) in funcs.iter_mut().flat_map(|(_, cf)| &mut cf.lines).filter(|(_, l)| *l != 0) {
            let (n, line, col) = unpack_loc(*l);
            *l = pack_loc(file(n), line, col);
        }
        dbg.files = files;
        b.out.debug = Some(Box::new(dbg));
    }
    UnitObject { index, decls: b.out, funcs }
}

#[cfg(test)]
mod tests;
