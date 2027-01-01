//! Lower only zero tests of the C library strcmp. The actual value and
//! even the sign of a nonzero result are deliberately left to libc.
use super::*;
use ast::ICmpPred;
use forge_ir::{DataKind, Linkage};
use rustc_hash::FxHashSet;

// Check *all* uses, including phis and users in other blocks. Scan only
// functions with a candidate, and only once even for a long chain of tests.
fn equality_only<'a>(f: &Function<'a>) -> FxHashSet<LocalRef<'a>> {
    let instructions = || f.blocks.iter().flat_map(|b| &b.insts);
    let mut results = instructions()
        .filter(|i| matches!(i.kind, InstKind::Call { callee: Callee::Global(GlobalRef::Named("strcmp")), .. }))
        .filter_map(|i| i.dest)
        .collect::<FxHashSet<_>>();
    for inst in instructions() {
        if let InstKind::ICmp { pred: ICmpPred::Eq | ICmpPred::Ne, ty: Type::Int(32), lhs, rhs, .. } = &inst.kind
            && (matches!(lhs, Operand::Const(Constant::Int("0"))) || matches!(rhs, Operand::Const(Constant::Int("0"))))
        {
            continue;
        }
        each_operand(&inst.kind, &mut |arg| {
            if let Operand::Local(id) = arg {
                results.remove(id);
            }
        });
    }
    results
}

impl<'a> Fx<'_, '_, 'a> {
    fn short_literal(&self, arg: &CallArg<'a>) -> Option<u8> {
        let Operand::Const(Constant::Global(g)) = &arg.val else {
            return None;
        };
        let &GSym::Data { id, tls: false, off: 0 } = self.cx.globals.get(g)? else {
            return None;
        };
        let data = self.cx.out.decls.data(id);
        // data_sizes excludes externally initialized globals.
        if data.linkage != Linkage::Local || data.kind != DataKind::ReadOnly || !data.relocs.is_empty() || !self.cx.data_sizes.contains_key(&id)
        {
            return None;
        }
        match data.bytes.as_slice() {
            [0] => Some(0),
            [c, 0] => Some(*c),
            _ => None,
        }
    }

    pub(super) fn short_strcmp(&mut self, callee: &Function<'a>, site: &CallSite<'_, 'a>, dest: LocalRef<'a>) -> LResult<bool> {
        let [a, b] = site.args else { return Ok(false) };
        let ordinary = |attrs: &[Attr]| attrs.iter().all(|a| matches!(a, Attr::NoUndef));
        let disabled = |a: &Attr| match a {
            Attr::Other("nobuiltin") | Attr::NoReturn => true,
            Attr::StringFlag(s) | Attr::KeyValue(s, _) => s.starts_with("no-builtin"),
            _ => false,
        };
        if !callee.is_declaration
            || callee.linkage != ast::Linkage::External
            || callee.name != GlobalRef::Named("strcmp")
            || callee.varargs
            || callee.cconv != CallConv::C
            || callee.ret_ty != Type::Int(32)
            || !ordinary(&callee.ret_attrs)
            || callee.params.len() != 2
            || !callee.params.iter().all(|p| p.ty == Type::Ptr(0) && ordinary(&p.attrs))
            || site.must_tail
            || site.fn_ty.is_some()
            || site.cconv != CallConv::C
            || *site.ret_ty != Type::Int(32)
            || !ordinary(site.ret_attrs)
            || !site.args.iter().all(|p| p.ty == Type::Ptr(0) && ordinary(&p.attrs))
            || self.cx.attrs(&callee.fn_attrs, &callee.attr_groups).any(disabled)
            || self.cx.attrs(site.fn_attrs, site.attr_groups).any(disabled)
            || self.cx.attrs(&self.f.fn_attrs, &self.f.attr_groups).any(disabled)
        {
            return Ok(false);
        }
        let Some((byte, arg)) = self.short_literal(b).map(|c| (c, a)).or_else(|| self.short_literal(a).map(|c| (c, b))) else {
            return Ok(false);
        };
        if !self.strcmp_tests.get_or_insert_with(|| equality_only(self.f)).contains(&dest) {
            return Ok(false);
        }
        let ptr = self.val(&arg.ty, &arg.val)?;
        let first = self.b.load(FType::I8, MemFlags::ALIGNED, ptr, 0);
        let result = if byte == 0 {
            first
        } else {
            // A one-byte object containing just NUL is a valid input.
            // Neither a wider load nor a speculative second load is legal.
            let check_end = self.b.create_block();
            let done = self.b.create_block();
            let result = self.b.append_block_param(done, FType::I8);
            let matched = self.b.icmp_imm(IntCC::Eq, first, i64::from(byte));
            let different = self.b.iconst(FType::I8, 1);
            self.b.brif(matched, check_end, &[], done, &[different]);
            self.b.seal_block(check_end);
            self.b.switch_to_block(check_end);
            let second = self.b.load(FType::I8, MemFlags::ALIGNED, ptr, 1);
            self.b.jump(done, &[second]);
            self.b.seal_block(done);
            self.b.switch_to_block(done);
            result
        };
        let value = self.b.int_cast(result, FType::I32, false);
        self.define(Some(dest), LV::S(value));
        Ok(true)
    }
}
