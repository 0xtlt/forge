//! The same program with other symbol IDs and other numbers in the names
//! the compiler makes, as an edit elsewhere leaves it.

use forge_ir::body_cache::SymbolRefs;
use forge_ir::*;

/// Names a counter ends: what `body_cache` calls numbered.
const NUMBERED: [&str; 6] =
    ["forge_cold_args_", "forge_cold_return_", "__forge_cold_", "forge.dealloc.", "__forge_alloc.lut.", "__forge_alloc."];

fn next(state: &mut u64) -> u64 {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    state.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

/// `new[old]`, a random order of `0..n`.
fn permutation(n: usize, state: &mut u64) -> Vec<usize> {
    let mut p: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        p.swap(i, (next(state) % (i as u64 + 1)) as usize);
    }
    p
}

fn permuted<T>(items: Vec<T>, new: &[usize]) -> Vec<T> {
    let mut slots: Vec<Option<T>> = items.iter().map(|_| None).collect();
    for (old, item) in items.into_iter().enumerate() {
        slots[new[old]] = Some(item);
    }
    slots.into_iter().map(Option::unwrap).collect()
}

/// `m` with its functions and its data in a random order, and other numbers
/// in the numbered names of its local symbols. Debug information is dropped.
pub fn shuffled(m: &Module, seed: u64) -> Module {
    let mut state = seed | 1;
    let mut m = m.clone();
    let funcs = permutation(m.decls.funcs.len(), &mut state);
    let datas = permutation(m.decls.datas.len(), &mut state);
    let func = |id: FuncId| FuncId::new(funcs[id.index()]);
    let data = |id: DataId| DataId::new(datas[id.index()]);
    let symbol = |s: Symbol| match s {
        Symbol::Func(f) => Symbol::Func(func(f)),
        Symbol::Data(d) => Symbol::Data(data(d)),
    };
    m.bodies.resize_with(funcs.len(), || None);
    m.bodies = permuted(std::mem::take(&mut m.bodies), &funcs);
    for f in m.bodies.iter_mut().flatten() {
        // A removed instruction can still name a declaration that is gone.
        f.map_symbols(&mut |s| {
            let declared = match s {
                Symbol::Func(f) => f.index() < funcs.len(),
                Symbol::Data(d) => d.index() < datas.len(),
            };
            Some(if declared { symbol(s) } else { s })
        });
    }
    let d = &mut m.decls;
    d.debug = None;
    d.funcs = permuted(std::mem::take(&mut d.funcs), &funcs);
    d.datas = permuted(std::mem::take(&mut d.datas), &datas);
    if !d.home.is_empty() {
        d.home.resize(funcs.len(), u32::MAX);
        d.home = permuted(std::mem::take(&mut d.home), &funcs);
    }
    d.personality = d.personality.map(func);
    for a in &mut d.data_aliases {
        a.target = data(a.target);
    }
    for r in d.datas.iter_mut().flat_map(|d| &mut d.relocs) {
        r.target = symbol(r.target);
    }
    // One counter, from a random start: no two names meet, nor one of `m`'s.
    let mut number = 1_000_000 + next(&mut state) % 1_000_000;
    let mut renumber = |name: &mut String| {
        let prefix = NUMBERED.iter().find(|p| name.strip_prefix(**p).is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_digit())));
        if let Some(prefix) = prefix {
            *name = format!("{prefix}{number}");
            number += 1 + number % 7;
        }
    };
    for (i, f) in d.funcs.iter_mut().enumerate().filter(|(_, f)| f.linkage == Linkage::Local) {
        renumber(&mut f.name);
        if let Some(body) = &mut m.bodies[i] {
            body.name.clone_from(&f.name);
        }
    }
    for data in d.datas.iter_mut().filter(|d| d.linkage == Linkage::Local) {
        renumber(&mut data.name);
    }
    d.rebuild_indices();
    m
}
