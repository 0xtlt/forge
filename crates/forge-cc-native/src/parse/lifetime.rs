//! Start and end functions are ordered by definition within each priority.
//! ELF sorts the priority sections at link time. Darwin orders just this
//! translation unit and registers its end functions against its DSO.
use super::*;
use forge_ir::{Function, Signature, Type, builder::FunctionBuilder};

pub(super) fn note(
    list: &mut Vec<(FuncId, u16)>,
    id: FuncId,
    priority: Option<u16>,
    definition: bool,
) {
    let prior = list.iter().position(|&(f, _)| f == id);
    if priority.is_some() || (definition && prior.is_some()) {
        let priority = prior.map(|i| list.remove(i).1).or(priority).unwrap();
        list.push((id, priority));
    }
}

fn section(m: &mut Module, id: FuncId, priority: u16, apple: bool, base: &str) {
    let reloc = DataReloc {
        offset: 0,
        target: Symbol::Func(id),
        addend: 0,
        rel32: false,
    };
    let kind = if apple {
        DataKind::MachOInitFuncs
    } else {
        DataKind::Writable
    };
    let slot = m.decls.anon_data(kind, 8, vec![0; 8], vec![reloc]);
    let data = &mut m.decls.datas[slot.index()];
    data.used = true;
    if !apple {
        data.section = Some(if priority == u16::MAX {
            base.into()
        } else {
            format!("{base}.{priority:05}")
        });
    }
}

fn registration(m: &mut Module, entries: &[(FuncId, u16)]) -> Res<FuncId> {
    let abi = Signature::new(&[Type::I64; 3], &[Type::I32]);
    let register = m.declare_func("__cxa_atexit", abi.clone(), Linkage::Import);
    if m.decls.func(register).sig != abi {
        fail!("incompatible declaration of __cxa_atexit");
    }
    let handle = m.declare_data("__dso_handle", Linkage::Import, DataKind::Writable);
    let mut name = format!(".register_fini.{}", m.decls.funcs.len());
    while m.decls.func_by_name(&name).is_some() || m.decls.data_by_name(&name).is_some() {
        name.push('_');
    }
    let sig = Signature::new(&[], &[]);
    let id = m.declare_func(&name, sig.clone(), Linkage::Local);
    let mut f = Function::new(&name, sig);
    let mut ssa = SsaState::default();
    let mut b = FunctionBuilder::new(&mut f, &mut ssa);
    let entry = b.create_block();
    b.switch_to_block(entry);
    let null = b.iconst(Type::I64, 0);
    let dso = b.symbol_addr(Symbol::Data(handle), 0);
    for &(id, _) in entries {
        let callback = b.symbol_addr(Symbol::Func(id), 0);
        b.call(register, &[callback, null, dso], &[Type::I32]);
    }
    b.ret(&[]);
    b.seal_all_blocks();
    b.finalize();
    m.define_func(id, f);
    Ok(id)
}

pub(super) fn emit(
    m: &mut Module,
    mut start: Vec<(FuncId, u16)>,
    mut end: Vec<(FuncId, u16)>,
    apple: bool,
) -> Res<()> {
    for (name, list) in [("constructor", &mut start), ("destructor", &mut end)] {
        if list
            .iter()
            .any(|&(id, _)| m.decls.func(id).linkage.is_available_externally())
        {
            fail!("unsupported {name} on an inline function without external definition");
        }
        // An attribute on a declaration supplied by another file has no effect.
        list.retain(|&(id, _)| m.decls.func(id).linkage.is_definition());
    }
    end.sort_by_key(|&(_, priority)| priority);
    if apple {
        for group in end.chunk_by(|x, y| x.1 == y.1) {
            start.push((registration(m, group)?, group[0].1));
        }
    } else {
        for (id, priority) in end {
            section(m, id, priority, false, ".fini_array");
        }
    }
    start.sort_by_key(|&(_, priority)| priority);
    for (id, priority) in start {
        section(m, id, priority, apple, ".init_array");
    }
    Ok(())
}

// Each declaration extends a persistent chain. Store pairs of cursors on
// scope exits, so nested branches share the callbacks in the syntax tree.
#[derive(Default)]
pub(super) struct Scopes {
    pub(super) head: usize,
    pub(super) stop: usize,
    pub(super) again: usize,
    pub(super) case: usize,
    pub(super) labels: Map<Id, usize>,
}

impl Scopes {
    pub(super) fn edge(&self, body: &mut Body, s: S, target: usize) {
        if self.head != target {
            body.exits.insert(s, (self.head, target));
        }
    }

    pub(super) fn leave(&mut self, body: &mut Body, s: S, target: usize) {
        self.edge(body, s, target);
        self.head = target;
    }

    pub(super) fn resolve(&mut self, body: &mut Body) -> Res<()> {
        if body.callbacks.is_empty() {
            return Ok(());
        }
        for (s, stmt) in body.stmts.iter().enumerate() {
            match *stmt {
                Stmt::Indirect(_) => fail!("computed goto with cleanup variables"),
                Stmt::Goto(name) => {
                    let s = s as S;
                    let head = body.exits.get(&s).map_or(0, |pair| pair.0);
                    let target = self.labels.get(&name).copied().unwrap_or(0);
                    let mut at = head;
                    while at != target {
                        if at == 0 {
                            fail!("jump bypasses initialization of a cleanup variable");
                        }
                        at = body.callbacks[at - 1].0;
                    }
                    if target != 0 {
                        body.exits.insert(s, (head, target));
                    }
                }
                _ => {}
            }
        }
        self.labels.clear();
        Ok(())
    }
}

impl Parser<'_> {
    pub(super) fn cleanup_declaration(&mut self, ty: Ty, local: u32, name: Id) -> Res<()> {
        let Some(Binding::Object(t, op @ Op::Global(Symbol::Func(_)))) = self.lookup(name) else {
            fail!("cleanup requires a declared function");
        };
        let proto = self.ts.function(t).ok_or("cleanup requires a function")?;
        self.ts.check_callable(proto)?;
        let f = &self.ts.protos[proto as usize];
        let &[(_, param)] = f.params.as_slice() else {
            fail!("cleanup function requires one pointer parameter");
        };
        if !matches!(self.ts.kind(param), Kind::Ptr(_)) || f.var {
            fail!("cleanup function requires one pointer parameter");
        }
        let ret = f.ret;
        let local = self.body.expr(ty, Op::Local(local));
        let arg = self.address_of(local)?;
        self.check_assign(param, arg)
            .map_err(|_| "incompatible cleanup function")?;
        let callee = self.body.expr(t, op);
        let args = self.body.add_args(smallvec::smallvec![arg]);
        let call = self.body.expr(ret, Op::Call(callee, proto, args));
        self.body.callbacks.push((self.lifetime.head, call));
        self.lifetime.head = self.body.callbacks.len();
        Ok(())
    }

    pub(super) fn controlled_body(&mut self, switch: bool) -> Res<S> {
        let scopes = &mut self.lifetime;
        let saved = (scopes.stop, scopes.again, scopes.case);
        scopes.stop = scopes.head;
        if switch {
            scopes.case = scopes.head;
        } else {
            scopes.again = scopes.head;
        }
        let body = self.statement()?;
        let scopes = &mut self.lifetime;
        (scopes.stop, scopes.again, scopes.case) = saved;
        Ok(body)
    }
}
