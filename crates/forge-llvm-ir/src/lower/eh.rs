//! Exceptions: `invoke`, `landingpad`, `resume` and `llvm.eh.typeid.for`.
//!
//! | LLVM | Forge |
//! |---|---|
//! | `personality ptr @__gxx_personality_v0` | [`EhTable::personality`] |
//! | `personality ptr @__objc_personality_v0` | the same: its tables are those of C++, with `OBJC_EHTYPE_*` for types |
//! | `invoke f() to %n unwind %u` | a call, then [`InstData::Invoke`] with the action of `%u`'s `landingpad` |
//! | `landingpad { ptr, i32 }` | a two-result [`InstData::LandingPad`] |
//! | `resume { ptr, i32 } %v` | `__forge_eh_resume(v.0, v.1)` and a trap |
//! | `llvm.eh.typeid.for(@T)` | [`InstData::EhTypeId`] |
//!
//! Nothing may come between a call and its `invoke`: what it computes would
//! not run when the call unwinds. The arguments of the unwind edge are made
//! before the call, and the conversions of its results in a block of their own
//! on the normal edge.
//!
//! What the runtime's functions (`__cxa_*`, `__dynamic_cast`,
//! `std::terminate`) do is only what their declarations say, as for any other
//! import: `__cxa_end_catch` runs the destructor of the exception, which may
//! throw.

use forge_ir::{BlockCall, EH_RESUME, EhAction, EhClause, EhTable, FuncId, InstData, Linkage, Personality, Signature, Type as FType};

use super::consts::{self, SV, decode_name};
use super::error::{LResult, ReasonKind, malformed, unsupported};
use super::func::{Fx, LV};
use super::{GSym, ModCx};
use crate::ast::{Attr, Callee, Constant, Function, GlobalRef, InstKind, LandingPadClause, LocalRef, Operand, Type};

/// The unwind edge of a call being lowered.
pub(super) struct Unwind {
    dest: BlockCall,
    action: u32,
}

impl Unwind {
    /// The `invoke` that ends a block whose call goes on at `normal`.
    pub fn terminator(self, normal: BlockCall) -> InstData {
        InstData::Invoke { normal, unwind: self.dest, action: self.action }
    }
}

/// The personality routine of a definition.
pub(super) fn personality(cx: &mut ModCx<'_, '_>, f: &Function<'_>) -> LResult<Option<Personality>> {
    let Some((ty, routine)) = &f.personality else { return Ok(None) };
    // (Through a cast in IR older than opaque pointers.)
    let name = match consts::fold(&mut cx.layouts, ty, routine)? {
        SV::Addr { g: GlobalRef::Named(n), off: 0 } => decode_name(n),
        _ => return unsupported(ReasonKind::Exceptions, "personality that is not a function"),
    };
    match known_personality(&name) {
        // (The one of another runtime than Apple's reads other tables.)
        Some(p) if p != Personality::ObjC || cx.target.macho() => Ok(Some(p)),
        _ => unsupported(ReasonKind::Exceptions, format!("personality @{name}")),
    }
}

fn known_personality(name: &str) -> Option<Personality> {
    [Personality::Cxx, Personality::C, Personality::ObjC].into_iter().find(|p| p.symbol() == name)
}

/// Whether the personality routine `c` is one whose tables Forge writes.
pub(crate) fn has_tables(c: &Constant<'_>) -> bool {
    matches!(c, Constant::Global(GlobalRef::Named(n)) if known_personality(&decode_name(n)).is_some())
}

impl ModCx<'_, '_> {
    /// `__forge_eh_resume`. Unlike what [`Self::import`] declares, it unwinds.
    fn eh_resume(&mut self) -> FuncId {
        if let Some(id) = self.out.decls.func_by_name(EH_RESUME) {
            return id;
        }
        let id = self.out.declare_func(EH_RESUME, Signature::new(&[FType::I64, FType::I32], &[]), Linkage::Import);
        self.out.decls.funcs[id.index()].noreturn = true;
        id
    }
}

impl<'a> Fx<'_, '_, 'a> {
    /// The tables of the function, which needs a personality to have any.
    fn eh_table(&mut self) -> LResult<&mut EhTable> {
        let Some(personality) = self.personality else { return malformed("landing pad in a function without a personality") };
        Ok(self.b.func.eh.get_or_insert_with(|| Box::new(EhTable::new(personality))))
    }

    /// Whether the call of an `invoke` can unwind. One that cannot is a call
    /// and a jump, and its landing pad has an edge less.
    ///
    /// Inline assembly never does: what is marked `unwind` is refused where
    /// the assembly is lowered. Neither does an intrinsic: the few that LLVM
    /// allows here and that can are not lowered.
    pub(super) fn invoke_unwinds(&self, callee: &Callee<'a>, fn_attrs: &[Attr<'a>], attr_groups: &[u32]) -> bool {
        if self.cx.attrs(fn_attrs, attr_groups).any(|a| matches!(a, Attr::NoUnwind)) {
            return false;
        }
        let global = match callee {
            Callee::InlineAsm(_) => return false,
            Callee::Global(g) | Callee::Const(Constant::Global(g)) => g,
            Callee::Local(_) | Callee::Const(_) => return true,
        };
        match self.cx.globals.get(global) {
            Some(GSym::Intrinsic { .. }) => false,
            Some(GSym::Func { id, .. }) => !self.cx.out.decls.funcs[id.index()].nounwind,
            _ => true,
        }
    }

    /// The edge from the current block to the landing pad `target`. It may
    /// make instructions: for before the call.
    pub(super) fn unwind_edge(&mut self, target: LocalRef<'a>) -> LResult<Unwind> {
        let action = self.pad_action(target)?;
        let (block, args) = self.edge(target)?;
        Ok(Unwind { dest: self.b.func.block_call(block, &args), action })
    }

    /// The number of what the `landingpad` of block `target` does.
    fn pad_action(&mut self, target: LocalRef<'a>) -> LResult<u32> {
        let block = self.label(target)?;
        if let Some(&n) = self.pad_actions.get(&block) {
            return Ok(n);
        }
        let first = self.f.blocks[block].insts.iter().find(|i| !matches!(i.kind, InstKind::Phi { .. }));
        let Some(InstKind::LandingPad { cleanup, clauses, .. }) = first.map(|i| &i.kind) else {
            return malformed("unwind destination without a landingpad");
        };
        let mut action = EhAction { cleanup: *cleanup, clauses: Vec::with_capacity(clauses.len()) };
        for c in clauses {
            let clause = match c {
                LandingPadClause::Catch(_, Constant::Null) => EhClause::CatchAll,
                LandingPadClause::Catch(ty, c) => EhClause::Catch(self.catch_type(ty, c)?),
                LandingPadClause::Filter(ty, list) => EhClause::Filter(self.filter_types(ty, list)?),
            };
            action.clauses.push(clause);
        }
        if self.personality == Some(Personality::C) && !action.clauses.is_empty() {
            return unsupported(ReasonKind::Exceptions, "catch clause with the personality of C");
        }
        if !action.cleanup && action.clauses.is_empty() {
            return malformed("landingpad without a clause");
        }
        // Nothing after a catch-all matters, the cleanup included.
        let action = action.nested_in(&EhAction::default());
        let n = self.eh_table()?.action_number(action);
        self.pad_actions.insert(block, n);
        Ok(n)
    }

    /// The types of a `filter`: those an exception specification allows.
    fn filter_types(&mut self, ty: &Type<'a>, list: &Constant<'a>) -> LResult<Vec<u32>> {
        match list {
            Constant::Array(elems) => elems.iter().map(|(ty, c)| self.catch_type(ty, c)).collect(),
            // `throw()`: `[0 x ptr] zeroinitializer`. With more elements, the
            // list holds null pointers, which are no types.
            Constant::ZeroInitializer if matches!(ty, Type::Array(0, _)) => Ok(Vec::new()),
            _ => unsupported(ReasonKind::Exceptions, "exception specification that is not a list of types"),
        }
    }

    /// The number of a type information object (`_ZTI*`) in the tables.
    fn catch_type(&mut self, ty: &Type<'a>, c: &Constant<'a>) -> LResult<u32> {
        let data = match consts::fold(&mut self.cx.layouts, ty, c)? {
            SV::Addr { g, off: 0 } => match self.cx.globals.get(&g) {
                Some(GSym::Data { id, tls: false, off: 0 }) => *id,
                _ => return unsupported(ReasonKind::Exceptions, "catch of what is not a type information object"),
            },
            _ => return unsupported(ReasonKind::Exceptions, "catch of a constant expression"),
        };
        Ok(self.eh_table()?.type_index(data))
    }

    /// `landingpad`: the exception and the selector.
    pub(super) fn landing_pad(&mut self, ty: &Type<'a>) -> LResult<LV> {
        self.check_exception_type(ty)?;
        self.eh_table()?;
        let (exception, selector) = self.b.landingpad_with_selector();
        Ok(LV::Agg([exception, selector].into()))
    }

    /// `resume`: goes on unwinding with what a landing pad got.
    pub(super) fn resume(&mut self, ty: &Type<'a>, val: &Operand<'a>) -> LResult<()> {
        self.check_exception_type(ty)?;
        self.eh_table()?;
        let lv = self.operand(ty, val)?;
        let args = self.scalars(lv)?;
        let callee = self.cx.eh_resume();
        self.b.call(callee, &args, &[]);
        self.b.trap(1);
        Ok(())
    }

    fn check_exception_type(&mut self, ty: &Type<'a>) -> LResult<()> {
        match ty {
            Type::Struct { fields, packed: false } if matches!(fields[..], [Type::Ptr(0), Type::Int(32)]) => Ok(()),
            _ => unsupported(ReasonKind::Exceptions, "landing pad of another type than { ptr, i32 }"),
        }
    }

    /// `llvm.eh.typeid.for(ptr @T)`: the selector of a catch of `T`.
    pub(super) fn eh_typeid(&mut self, ty: &Type<'a>, val: &Operand<'a>) -> LResult<LV> {
        let Operand::Const(c) = val else { return unsupported(ReasonKind::Exceptions, "llvm.eh.typeid.for of a variable") };
        let t = self.catch_type(ty, c)?;
        Ok(LV::S(self.b.eh_typeid(t)))
    }
}
