//! Atoms that live and die together in a link with section garbage
//! collection, for the COFF and ELF writers.

use forge_codegen::{CompiledFunction, RelocTarget, UnwindInfo};
use forge_ir::{DataDecl, FuncDecl, FuncId, Linkage, ModuleDecls, Symbol as IrSymbol};
use rustc_hash::FxHashMap;

/// Words of memory for the exact sets below. A module that needs more, with
/// thousands of exported definitions, gets sets that are finer than needed.
const EXACT_WORDS: usize = 1 << 20;

/// The functions of an object, then its data declarations, as the linker sees
/// them: what each one refers to, and which ones it keeps together.
pub(crate) struct Retention {
    /// The set of each atom. The linker keeps exactly the atoms it would keep
    /// with a section for each, with a section for each set.
    pub(crate) sets: Vec<usize>,
    /// The atoms that refer to each atom.
    refs: Vec<Vec<usize>>,
    /// Atoms that refer to something outside the object.
    outside: Vec<bool>,
}

/// Compute sets of atoms that the linker must retain or discard together:
/// those that the same `own` atoms reach. `own_func` and `own_data` say which
/// atoms something else than a relocation of this object can refer to.
pub(crate) fn retention(
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    fcanon: &[u32],
    dcanon: &[u32],
    own_func: impl Fn(&FuncDecl) -> bool,
    own_data: impl Fn(&DataDecl) -> bool,
) -> Retention {
    let nf = funcs.len();
    let n = nf + dcanon.len();
    let mut function = vec![None; decls.funcs.len()];
    let mut independent = vec![false; n];
    // Another object can define these too, and the linker can keep that
    // definition: a reference to one says nothing about this copy.
    let mut replaceable = vec![false; n];
    let fixed = |l: Linkage| matches!(l, Linkage::Local | Linkage::Export | Linkage::Hidden);
    for (k, (id, _)) in funcs.iter().enumerate() {
        let (rep, d) = (fcanon[k] as usize, decls.func(*id));
        function[id.index()] = Some(rep);
        independent[rep] |= own_func(d);
        replaceable[rep] |= !fixed(d.linkage) || d.group().is_some();
    }
    // Unwind tables and libcalls can name definitions implicitly.
    if let Some(id) = decls.personality.or_else(|| decls.func_by_name("rust_eh_personality"))
        && let Some(k) = function[id.index()]
    {
        independent[k] = true;
    }
    for (i, d) in decls.datas.iter().enumerate().filter(|(_, d)| d.linkage.is_definition()) {
        let rep = nf + dcanon[i] as usize;
        independent[rep] |= own_data(d);
        replaceable[rep] |= !fixed(d.linkage) || d.group().is_some();
    }
    let mut refs = vec![Vec::new(); n];
    let mut outside = vec![false; n];
    let data = |d: forge_ir::DataId| {
        let rep = dcanon[d.index()] as usize;
        decls.datas[rep].linkage.is_definition().then_some(nf + rep)
    };
    let mut record = |source: usize, target: Option<usize>| match target {
        Some(target) if source != target && refs[target].last() != Some(&source) => refs[target].push(source),
        Some(_) => {}
        None => outside[source] = true,
    };
    for (k, (_, cf)) in funcs.iter().enumerate() {
        if fcanon[k] as usize != k { continue; }
        if let UnwindInfo::WindowsX64 { cxx: Some(info), .. } = &cf.unwind {
            for d in info.try_blocks.iter().flat_map(|t| &t.handlers).filter_map(|h| h.type_descriptor) {
                record(k, data(d));
            }
        }
        for r in &cf.relocs {
            match r.target {
                RelocTarget::Func(f) => record(k, function[f.index()]),
                RelocTarget::Data(d) => record(k, data(d)),
                RelocTarget::LibCall(call) => {
                    if let Some(i) = decls.func_by_name(call.symbol_name()).and_then(|f| function[f.index()]) {
                        independent[i] = true;
                    }
                    if let Some(d) = decls.data_by_name(call.symbol_name()) {
                        independent[nf + dcanon[d.index()] as usize] = true;
                    }
                    record(k, None);
                }
                RelocTarget::WasmStackPointer | RelocTarget::WasmIndirectTable | RelocTarget::WasmType(_) | RelocTarget::WasmUmulhi64 | RelocTarget::WasmTlsBase | RelocTarget::WasmCppException => {}
            }
        }
    }
    for (i, d) in decls.datas.iter().enumerate() {
        if dcanon[i] as usize != i { continue; }
        for r in &d.relocs {
            let target = match r.target {
                IrSymbol::Func(f) => function[f.index()],
                IrSymbol::Data(d) => data(d),
            };
            record(nf + i, target);
        }
    }
    for (own, other) in independent.iter_mut().zip(&replaceable) { *own |= other; }
    // Atoms on a cycle of references live together, whoever keeps one.
    let (component, order) = components(&refs, &replaceable);
    // A component comes after those that refer to it, so one walk sees the
    // final set of every referrer. Equal keys are equal conditions to live.
    let roots = order.iter().filter(|c| c.iter().any(|&i| independent[i])).count();
    let words = roots.div_ceil(64);
    let exact = words * order.len() <= EXACT_WORDS;
    let mut rows = vec![0u64; if exact { words * order.len() } else { 0 }];
    let mut sets: Vec<usize> = (0..n).collect();
    let mut known: FxHashMap<Vec<u64>, usize> = FxHashMap::default();
    let mut root = 0;
    for (c, atoms) in order.iter().enumerate() {
        let own = atoms.iter().any(|&i| independent[i]);
        let sources = atoms.iter().filter(|&&i| !replaceable[i]).flat_map(|&i| &refs[i]).filter(|&&s| component[s] != c);
        let mut key = Vec::new();
        if exact {
            // The independent components that reach this one.
            key.resize(words, 0);
            for &s in sources {
                let from = component[s] * words;
                for (to, bits) in key.iter_mut().zip(&rows[from..from + words]) { *to |= bits; }
            }
            if own {
                key[root / 64] |= 1 << (root % 64);
                root += 1;
            }
            rows[c * words..(c + 1) * words].copy_from_slice(&key);
        } else if !own {
            // The sets that refer to it. One alone also decides.
            key.extend(sources.map(|&s| sets[s] as u64));
            key.sort_unstable();
            key.dedup();
        }
        let set = match key[..] {
            [only] if !exact => only as usize,
            [] if !exact => atoms[0],
            _ => *known.entry(key).or_insert(atoms[0]),
        };
        for &i in atoms { sets[i] = set; }
    }
    Retention { sets, refs, outside }
}

impl Retention {
    /// The sets that are not worth sections of their own: they keep nothing
    /// but each other, and hold little. `size` is what each atom adds, or
    /// `None` when it has a section of its own whatever its set.
    pub(crate) fn negligible(&self, limit: usize, size: impl Fn(usize) -> Option<usize>) -> Vec<bool> {
        let n = self.sets.len();
        let mut bytes = vec![0usize; n];
        let mut small = vec![true; n];
        for i in 0..n {
            let set = self.sets[i];
            match size(i) {
                Some(size) => bytes[set] = bytes[set].saturating_add(size),
                None => small[set] = false,
            }
            small[set] &= !self.outside[i];
        }
        let mut members = vec![Vec::new(); n];
        for i in 0..n {
            small[i] &= bytes[i] <= limit;
            members[self.sets[i]].push(i);
        }
        let mut pending: Vec<usize> = (0..n).filter(|&i| self.sets[i] == i && !small[i]).collect();
        while let Some(set) = pending.pop() {
            for &source in members[set].iter().flat_map(|&i| &self.refs[i]) {
                let from = self.sets[source];
                if std::mem::replace(&mut small[from], false) { pending.push(from); }
            }
        }
        small
    }
}

/// The strongly connected components of the references, without those to a
/// `replaceable` atom. Referrers come first.
fn components(refs: &[Vec<usize>], replaceable: &[bool]) -> (Vec<usize>, Vec<Vec<usize>>) {
    // Tarjan's algorithm on the edges from an atom to its referrers: it
    // completes a component after all that it can reach.
    const NEW: usize = usize::MAX;
    let n = refs.len();
    let edges = |i: usize| if replaceable[i] { &[][..] } else { &refs[i][..] };
    let (mut index, mut low) = (vec![NEW; n], vec![0; n]);
    let (mut component, mut order) = (vec![NEW; n], Vec::new());
    let (mut stack, mut walk, mut next) = (Vec::new(), Vec::new(), 0);
    for start in 0..n {
        if index[start] != NEW { continue; }
        walk.push((start, 0));
        while let Some((i, at)) = walk.last_mut() {
            let i = *i;
            if *at == 0 {
                (index[i], low[i]) = (next, next);
                next += 1;
                stack.push(i);
            }
            if let Some(&to) = edges(i).get(*at) {
                *at += 1;
                if index[to] == NEW {
                    walk.push((to, 0));
                } else if component[to] == NEW {
                    low[i] = low[i].min(index[to]);
                }
                continue;
            }
            walk.pop();
            if let Some(&(parent, _)) = walk.last() { low[parent] = low[parent].min(low[i]); }
            if low[i] == index[i] {
                let at = stack.iter().rposition(|&s| s == i).expect("on the stack");
                let mut atoms = stack.split_off(at);
                atoms.sort_unstable();
                for &a in &atoms { component[a] = order.len(); }
                order.push(atoms);
            }
        }
    }
    (component, order)
}
