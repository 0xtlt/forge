//! Aliases of functions and objects. The target can be defined after its
//! alias, or be an alias itself, so that nothing is known of it before the
//! end of the translation unit. Until then an alias is an import.
use super::*;
use forge_ir::{
    DataAlias, DataDecl, DataId, FuncAlias, Function, InstData, MemFlags, StackSlot, Type,
};

pub(super) struct Alias {
    symbol: Symbol,
    target: String,
    site: Tok,
    linkage: Linkage,
}
#[derive(Default)]
pub(super) struct Aliases {
    list: Vec<Alias>,
    index: Map<Symbol, usize>,
}
impl Aliases {
    pub(super) fn contains(&self, symbol: Symbol) -> bool {
        self.index.contains_key(&symbol)
    }
    // False if the symbol already is one.
    pub(super) fn insert(&mut self, symbol: Symbol, target: String, site: Tok) -> bool {
        let i = self.list.len();
        self.list.push(Alias {
            symbol,
            target,
            site,
            linkage: Linkage::Export,
        });
        self.index.insert(symbol, i).is_none()
    }
    pub(super) fn linkage(&mut self, symbol: Symbol) -> Option<&mut Linkage> {
        let &i = self.index.get(&symbol)?;
        Some(&mut self.list[i].linkage)
    }
    pub(super) fn symbols(&self) -> impl Iterator<Item = Symbol> {
        self.list.iter().map(|a| a.symbol)
    }
    // The definition behind each alias, in the order of their declarations.
    pub(super) fn targets(&self, m: &Module, p: &Pool) -> Res<Vec<Symbol>> {
        self.list
            .iter()
            .map(|alias| {
                self.target(alias, m)
                    .map_err(|e| format!("{}: {e} of alias '{}'", p.loc(alias.site), alias.target))
            })
            .collect()
    }
    fn target(&self, alias: &Alias, m: &Module) -> Res<Symbol> {
        let mut at = alias;
        for _ in 0..=self.list.len() {
            let func = m.decls.func_by_name(&at.target).map(Symbol::Func);
            let symbol = func
                .or_else(|| m.decls.data_by_name(&at.target).map(Symbol::Data))
                .ok_or("unknown target")?;
            if let Some(&i) = self.index.get(&symbol) {
                at = &self.list[i];
                continue;
            }
            let defined = match (alias.symbol, symbol) {
                (Symbol::Func(_), Symbol::Func(id)) => m.decls.func(id).linkage.is_definition(),
                (Symbol::Data(a), Symbol::Data(id)) => {
                    let (a, d) = (m.decls.data(a), m.decls.data(id));
                    if (a.kind == DataKind::ThreadLocal) != (d.kind == DataKind::ThreadLocal) {
                        fail!("thread-local mismatch with the target");
                    }
                    d.linkage.is_definition()
                }
                _ => fail!("wrong kind for the target"),
            };
            if !defined {
                fail!("undefined target");
            }
            return Ok(symbol);
        }
        fail!("cycle in the target")
    }
    // Adds the symbols to the module, whose linkages are final. Returns the
    // objects that the optimizer must not take for constants. C still does.
    pub(super) fn define(
        &self,
        m: &mut Module,
        targets: &[Symbol],
        readonly: &Set<DataId>,
        elf: bool,
    ) -> Res<Set<DataId>> {
        // Another definition can replace a weak symbol, be it the alias or
        // its target. On ELF a program can also replace those that a shared
        // library exports. Any other alias of an object is that object: the
        // optimizer takes two names for two objects.
        let replaceable = |linkage: Linkage| linkage.is_weak() || elf && linkage == Linkage::Export;
        let linkage_of = |m: &Module, target: Symbol| match target {
            Symbol::Func(id) => m.decls.func(id).linkage,
            Symbol::Data(id) => m.decls.data(id).linkage,
        };
        let mut same = Map::default();
        let mut apart = Vec::new();
        for (alias, &target) in self.list.iter().zip(targets) {
            if alias.linkage == Linkage::Local && replaceable(linkage_of(m, target)) {
                detach(m, target, &mut same, &mut apart);
            }
        }
        for (alias, &target) in self.list.iter().zip(targets) {
            let linkage = alias.linkage;
            let internal = linkage == Linkage::Local;
            match (alias.symbol, target) {
                (Symbol::Func(id), Symbol::Func(to)) => {
                    let name = m.decls.func(id).name.clone();
                    let d = &mut m.decls.funcs[to.index()];
                    if d.linkage.is_available_externally() {
                        fail!(
                            "unsupported alias '{name}' of an inline function without external definition"
                        );
                    }
                    if internal {
                        // Nothing else can name it.
                        same.insert(alias.symbol, target);
                    } else if d.linkage == Linkage::Local {
                        // The callers of the alias are not all here.
                        d.used = true;
                        m.decls.func_aliases.push(FuncAlias {
                            name,
                            target: to,
                            linkage,
                        });
                    } else {
                        m.decls.add_func_alias(&name, to, linkage);
                    }
                }
                (Symbol::Data(id), Symbol::Data(to)) => {
                    let name = m.decls.data(id).name.clone();
                    if [linkage, m.decls.data(to).linkage]
                        .into_iter()
                        .any(replaceable)
                    {
                        apart.push((id, to));
                    } else {
                        same.insert(alias.symbol, target);
                    }
                    if !internal {
                        let d = &mut m.decls.datas[to.index()];
                        d.compiler_used |= d.linkage == Linkage::Local;
                        m.decls.data_aliases.push(DataAlias {
                            name,
                            target: to,
                            linkage,
                            offset: 0,
                        });
                    }
                }
                _ => unreachable!(),
            }
        }
        if !same.is_empty() {
            let funcs = &m.decls.funcs;
            let replace = |s: &mut Symbol| {
                if let Some(&to) = same.get(s) {
                    *s = to;
                }
            };
            for f in m.bodies.iter_mut().flatten() {
                for inst in &f.insts {
                    if let InstData::Call { callee, .. } = *inst
                        && let Some(&Symbol::Func(to)) = same.get(&Symbol::Func(callee))
                        && funcs[to.index()].sig != funcs[callee.index()].sig
                    {
                        fail!(
                            "unsupported call of '{}' with other parameters than those of its target",
                            funcs[callee.index()].name
                        );
                    }
                }
                f.for_each_symbol_mut(replace);
            }
            for d in &mut m.decls.datas {
                d.relocs.iter_mut().for_each(|r| replace(&mut r.target));
            }
        }
        hide(m, &apart, readonly, elf)
    }
}
// Another file can replace the definition, but a static alias still names the
// one of this file. Give that definition a name of its own, and make the name
// that can be replaced an alias of it.
fn detach(
    m: &mut Module,
    target: Symbol,
    same: &mut Map<Symbol, Symbol>,
    apart: &mut Vec<(DataId, DataId)>,
) {
    let decls = &mut m.decls;
    let (name, linkage) = match target {
        Symbol::Func(id) => (decls.func(id).name.clone(), decls.func(id).linkage),
        Symbol::Data(id) => (decls.data(id).name.clone(), decls.data(id).linkage),
    };
    let mut own = format!("{name}.local");
    let import = match target {
        Symbol::Func(id) => {
            while !decls.redeclare_func(id, &own, Linkage::Local) {
                own.push('_');
            }
            let d = &mut decls.funcs[id.index()];
            d.used = true;
            let sig = d.sig.clone();
            let import = decls.declare_func(&name, sig, Linkage::Import);
            decls.func_aliases.push(FuncAlias {
                name,
                target: id,
                linkage,
            });
            Symbol::Func(import)
        }
        Symbol::Data(id) => {
            while !decls.redeclare_data(id, &own, Linkage::Local) {
                own.push('_');
            }
            let d = &mut decls.datas[id.index()];
            d.compiler_used = true;
            let kind = if d.kind == DataKind::ThreadLocal {
                DataKind::ThreadLocal
            } else {
                DataKind::Zeroed
            };
            let import = decls.declare_data(&name, Linkage::Import, kind);
            decls.data_aliases.push(DataAlias {
                name,
                target: id,
                linkage,
                offset: 0,
            });
            apart.push((import, id));
            Symbol::Data(import)
        }
    };
    same.insert(target, import);
}
// Two symbols, but one object in most programs. If both names are used, take
// the address of the first from memory, where the optimizer cannot tell one
// from the other.
fn hide(
    m: &mut Module,
    apart: &[(DataId, DataId)],
    readonly: &Set<DataId>,
    elf: bool,
) -> Res<Set<DataId>> {
    if apart.is_empty() {
        return Ok(Set::default());
    }
    // The optimizer also reads the addresses in constant objects, but never
    // those in thread-local ones, which must stay thread-local.
    let constant = |i: usize, d: &DataDecl| {
        d.kind == DataKind::ReadOnly
            || d.kind != DataKind::ThreadLocal && readonly.contains(&DataId::new(i))
    };
    let mut used = Set::default();
    for f in m.bodies.iter().flatten() {
        f.for_each_symbol(|s| {
            used.insert(s);
        });
    }
    for (i, d) in m.decls.datas.iter().enumerate() {
        if constant(i, d) {
            used.extend(d.relocs.iter().map(|r| r.target));
        }
    }
    let used = |id| used.contains(&Symbol::Data(id));
    let hidden: Set<DataId> = apart
        .iter()
        .filter(|&&(id, to)| {
            let other = |&(a, t): &(DataId, DataId)| t == to && a != id && used(a);
            used(id) && (used(to) || apart.iter().any(other))
        })
        .map(|&(id, _)| id)
        .collect();
    if hidden.is_empty() {
        return Ok(Set::default());
    }
    let is_hidden = |r: &DataReloc| matches!(r.target, Symbol::Data(id) if hidden.contains(&id));
    let mut holders = Set::default();
    for (i, d) in m.decls.datas.iter_mut().enumerate() {
        if constant(i, d) && d.relocs.iter().any(is_hidden) {
            d.kind = DataKind::Writable;
            holders.insert(DataId::new(i));
        }
    }
    let mut cells = Map::default();
    for f in m.bodies.iter_mut().flatten() {
        let mut slot = None;
        for b in f.layout.clone() {
            let mut pos = 0;
            while let Some(&inst) = f.blocks[b.index()].insts.get(pos) {
                pos += 1;
                let (id, offset) = match *f.inst(inst) {
                    InstData::SymbolAddr {
                        sym: Symbol::Data(id),
                        offset,
                    } => (id, offset),
                    InstData::TlsAddr { data } if hidden.contains(&data) => {
                        if !elf {
                            fail!(
                                "unsupported use of thread-local '{}' under two names, one of them weak",
                                m.decls.data(data).name
                            );
                        }
                        let slot = *slot.get_or_insert_with(|| f.create_stack_slot(8, 8));
                        pos += reload_address(f, b, pos - 1, inst, slot);
                        continue;
                    }
                    _ => continue,
                };
                if !hidden.contains(&id) {
                    continue;
                }
                let cell = *cells.entry((id, offset)).or_insert_with(|| {
                    let reloc = DataReloc {
                        offset: 0,
                        target: Symbol::Data(id),
                        addend: offset.into(),
                        rel32: false,
                    };
                    let decls = &mut m.decls;
                    let cell = decls.anon_data(DataKind::Writable, 8, vec![0; 8], vec![reloc]);
                    decls.datas[cell.index()].compiler_used = true;
                    cell
                });
                load_address(f, b, pos - 1, inst, cell);
                pos += 1;
            }
        }
    }
    Ok(holders)
}
// No cell can hold the address of a thread-local object, which each thread
// computes. Writes it to the stack and reads it back, which the optimizer must
// leave as it is. Returns the number of instructions before the last one.
fn reload_address(
    f: &mut Function,
    b: forge_ir::Block,
    pos: usize,
    inst: forge_ir::Inst,
    slot: StackSlot,
) -> usize {
    let flags = MemFlags::VOLATILE;
    let tls = f.make_inst(*f.inst(inst), &[Type::PTR]);
    let place = f.make_inst(InstData::StackAddr { slot, offset: 0 }, &[Type::PTR]);
    let (value, addr) = (f.first_result(tls), f.first_result(place));
    let store = InstData::Store {
        flags,
        value,
        addr,
        offset: 0,
    };
    let before = [tls, place, f.make_inst(store, &[])];
    for (i, &new) in before.iter().enumerate() {
        f.blocks[b.index()].insts.insert(pos + i, new);
    }
    *f.inst_mut(inst) = InstData::Load {
        ty: Type::PTR,
        flags,
        addr,
        offset: 0,
    };
    before.len()
}
// Makes the address that an instruction computes a load from a cell.
fn load_address(
    f: &mut Function,
    b: forge_ir::Block,
    pos: usize,
    inst: forge_ir::Inst,
    cell: DataId,
) {
    let sym = Symbol::Data(cell);
    let addr = f.make_inst(InstData::SymbolAddr { sym, offset: 0 }, &[Type::PTR]);
    f.blocks[b.index()].insts.insert(pos, addr);
    *f.inst_mut(inst) = InstData::Load {
        ty: Type::PTR,
        flags: MemFlags(0),
        addr: f.first_result(addr),
        offset: 0,
    };
}
