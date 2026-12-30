//! Functions that pass on their variable arguments with
//! __builtin_va_arg_pack(), as the C library writes wrappers such as error().
//! GCC always inlines them. Here each list of types of arguments has a copy of
//! the function, with one more parameter for each. The copies are read after
//! the definition that calls them.
use super::*;

#[derive(Default)]
pub(super) struct Forwarding {
    // Where the bodies start, and the name in C.
    bodies: Map<FuncId, (usize, Id)>,
    copies: Map<(FuncId, Vec<Ty>), (FuncId, u32)>,
    pending: Vec<(FuncId, (usize, Id), u32, usize)>,
    // The parameters that stand for the variable arguments of the function
    // that is being read.
    arguments: Option<Vec<E>>,
}

impl Parser<'_> {
    /// The end of the function body that starts here, if it does this.
    pub(super) fn forwarding_body(&self) -> Option<usize> {
        let (mut depth, mut found) = (0, false);
        for (i, t) in self.tokens.iter().enumerate().skip(self.pos) {
            match self.p.get(t.id) {
                "{" => depth += 1,
                "}" => depth -= 1,
                name => found |= name.starts_with("__builtin_va_arg_pack"),
            }
            if depth == 0 {
                return found.then_some(i + 1);
            }
        }
        None
    }
    /// Leaves out the body. Any other use of the function is one of the
    /// function of the library.
    pub(super) fn forwarding_function(&mut self, id: FuncId, name: Id, end: usize) {
        self.forwarding.bodies.insert(id, (self.pos, name));
        self.pos = end;
    }
    /// The actual definition takes the place of the inline one.
    pub(super) fn forget_forwarding(&mut self, id: FuncId) {
        self.forwarding.bodies.remove(&id);
    }
    pub(super) fn forward_locals(&mut self, more: Option<&[(u32, Ty)]>) {
        let body = &mut self.body;
        let mut value = |&(i, t): &(u32, Ty)| body.expr(t, Op::Local(i));
        self.forwarding.arguments = more.map(|v| v.iter().map(&mut value).collect());
    }
    /// The function and the prototype for a call with these arguments.
    pub(super) fn forward(&mut self, by: &str, callee: E, proto: u32, args: &[E]) -> Res<(E, u32)> {
        let Op::Global(Symbol::Func(id)) = self.body.get(callee).op else {
            return Ok((callee, proto));
        };
        // Its other names are those of the function of the library.
        let of = self.forwarding.bodies.get(&id);
        if of.is_none_or(|&(_, name)| self.p.get(name) != by) {
            return Ok((callee, proto));
        }
        let ends = self.body.noreturn.contains(&callee);
        let (copy, proto) = self.forwarding_copy(id, proto, args)?;
        let ty = self.ts.add(Kind::Func(proto));
        self.ts.ptr(ty);
        let callee = self.body.expr(ty, Op::Global(Symbol::Func(copy)));
        if ends {
            self.body.noreturn.insert(callee);
        }
        Ok((callee, proto))
    }
    fn forwarding_copy(&mut self, id: FuncId, proto: u32, args: &[E]) -> Res<(FuncId, u32)> {
        let f = &self.ts.protos[proto as usize];
        let (ret, mut params, fixed) = (f.ret, f.params.clone(), f.params.len());
        let more: Vec<_> = args[params.len()..]
            .iter()
            .map(|&e| self.ts.decay(self.body.ty(e)).default_argument())
            .collect();
        params.extend(more.iter().map(|&t| (0, t)));
        let key = (id, more);
        if let Some(&copy) = self.forwarding.copies.get(&key) {
            return Ok(copy);
        }
        if self.forwarding.copies.len() == 1 << 12 {
            fail!("too many lists of arguments that functions forward");
        }
        let own = self.ts.protos.len() as u32;
        self.ts.protos.push(Prototype {
            ret,
            params,
            var: false,
            unspecified: false,
        });
        let sig = abi::plan(&self.ts, own)?.sig;
        let decl = self.m.decls.func(id).clone();
        let name = format!("{}.pack.{}", decl.name, self.forwarding.copies.len());
        let copy = self.m.declare_func(&name, sig, Linkage::Local);
        let to = &mut self.m.decls.funcs[copy.index()];
        to.inline = decl.inline;
        to.target_features = decl.target_features;
        to.explicit_target_features = decl.explicit_target_features;
        self.links.entry(Symbol::Func(copy)).or_default().internal = true;
        if let Some(&more) = self.targets.get(&id) {
            self.targets.insert(copy, more);
        }
        let body = self.forwarding.bodies[&id];
        self.forwarding.pending.push((copy, body, own, fixed));
        self.forwarding.copies.insert(key, (copy, own));
        Ok((copy, own))
    }
    /// Reads the copies that the last definition asked for.
    pub(super) fn forwarding_copies(&mut self) -> Res<()> {
        if self.forwarding.pending.is_empty() {
            return Ok(());
        }
        let back = self.pos;
        while let Some((copy, (body, name), proto, fixed)) = self.forwarding.pending.pop() {
            self.body.clear();
            self.pos = body;
            let own = self.targets.get(&copy).copied().unwrap_or_default();
            self.ts.features = self.features.with(own);
            let plan = abi::plan(&self.ts, proto)?;
            self.define(copy, name, proto, plan, Some(fixed))?;
        }
        self.pos = back;
        Ok(())
    }
    /// The variable arguments, as arguments of a call.
    pub(super) fn argument_pack(&mut self) -> Res<Option<Vec<E>>> {
        if !self.eat("__builtin_va_arg_pack") {
            return Ok(None);
        }
        self.expect("(")?;
        self.expect(")")?;
        if self.peek() != ")" {
            fail!("__builtin_va_arg_pack() has to be the last argument");
        }
        let pack = self.forwarding.arguments.clone();
        Ok(Some(pack.ok_or(
            "unsupported __builtin_va_arg_pack() in this function",
        )?))
    }
    /// Every copy would have its own one.
    pub(super) fn static_object(&self, t: Ty) -> Res<()> {
        if self.forwarding.arguments.is_some() && t.0 & CONST == 0 {
            fail!("unsupported static object in a function that forwards its arguments");
        }
        Ok(())
    }
    pub(super) fn argument_pack_len(&mut self) -> Res<E> {
        self.pos += 1;
        self.expect("(")?;
        self.expect(")")?;
        let pack = self.forwarding.arguments.as_ref();
        let n = pack.ok_or("unsupported __builtin_va_arg_pack_len() in this function")?;
        let n = n.len() as i64;
        Ok(self.body.expr(INT, Op::Num(n)))
    }
}
