//! Unwind edges ([`InstData::Invoke`]) in the form code generation needs,
//! and what a function's landing pads catch ([`EhTable`]).

use crate::entity::*;
use crate::function::*;
use crate::inst::*;

/// The personality routine that reads the unwind tables (the LSDA) of a
/// function with landing pads. It is a property of the body, not of the
/// module: after a merge, Rust and C++ functions with pads sit side by side,
/// each with its own routine.
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug, Default)]
pub enum Personality {
    /// The module's Rust routine: [`ModuleDecls::personality`](crate::ModuleDecls::personality),
    /// `rust_eh_personality` when not set. Its pads use actions 0 and 1 only.
    #[default]
    Rust,
    /// `__gxx_personality_v0`: C++ catch clauses, filters and cleanups.
    Cxx,
    /// `__gcc_personality_v0`: C with `__attribute__((cleanup))`, cleanups only.
    C,
    /// `__objc_personality_v0`: `@catch`, `@finally` and cleanups of Objective-C.
    /// It reads the tables of [`Personality::Cxx`], whose types may then be
    /// `OBJC_EHTYPE_*` too.
    ObjC,
}

impl Personality {
    pub const ALL: [Personality; 4] = [Personality::Rust, Personality::Cxx, Personality::C, Personality::ObjC];

    /// The name in the text format.
    pub fn name(self) -> &'static str {
        match self {
            Personality::Rust => "rust",
            Personality::Cxx => "cxx",
            Personality::C => "c",
            Personality::ObjC => "objc",
        }
    }

    pub fn from_name(s: &str) -> Option<Personality> {
        Personality::ALL.into_iter().find(|p| p.name() == s)
    }

    /// The routine's symbol (for [`Personality::Rust`], the one a module
    /// uses when it names none).
    pub fn symbol(self) -> &'static str {
        match self {
            Personality::Rust => "rust_eh_personality",
            Personality::Cxx => "__gxx_personality_v0",
            Personality::C => "__gcc_personality_v0",
            Personality::ObjC => "__objc_personality_v0",
        }
    }

    /// Two-bit encoding (wire format).
    pub fn bits(self) -> u8 {
        self as u8
    }

    pub fn from_bits(b: u8) -> Option<Personality> {
        Personality::ALL.get(b as usize).copied()
    }
}

/// [`InstData::Invoke`]'s action of a cleanup: the pad runs and resumes.
pub const ACTION_CLEANUP: u32 = 0;
/// [`InstData::Invoke`]'s action of a pad that catches every exception.
pub const ACTION_CATCH_ALL: u32 = 1;
/// The action number of `EhTable::actions[0]`.
pub const FIRST_TABLE_ACTION: u32 = 2;

/// The pseudo-function that resumes unwinding with the exception and
/// selector a landing pad received (LLVM's `resume { ptr, i32 }`):
/// `call @__forge_eh_resume(exc, sel)`. Code generation calls
/// `_Unwind_Resume(exc)` for it; until then the selector is known, so
/// that a resume inlined under a landing pad of the same frame can jump
/// there with both values (see `forge_opt::cfg_simplify::chain_resumes`).
pub const EH_RESUME: &str = "__forge_eh_resume";

/// The start of the name of a slot that the unwind tables of an ELF object
/// read an address through: `DW.ref.<symbol>`, a hidden copy of which is in
/// every object that needs one.
pub const ELF_SLOT: &str = "DW.ref.";

/// Is `name` a function that resumes unwinding (`_Unwind_Resume`, [`EH_RESUME`])?
pub fn is_resume_name(name: &str) -> bool {
    name == "_Unwind_Resume" || name == EH_RESUME
}

/// Declares `_Unwind_Resume(ptr)` when the module has [`EH_RESUME`] and
/// not it: code generation calls it in its place (see
/// `forge_codegen::eh::prepare`). Returns whether it declared it.
pub fn declare_unwind_resume(m: &mut crate::Module) -> bool {
    if m.decls.func_by_name(EH_RESUME).is_none() || m.decls.func_by_name("_Unwind_Resume").is_some() {
        return false;
    }
    let ptr = m.decls.ptr_ty();
    let id = m.declare_func("_Unwind_Resume", crate::Signature::new(&[ptr], &[]), crate::Linkage::Import);
    m.decls.funcs[id.index()].noreturn = true;
    true
}

/// One clause of an [`EhAction`], in the order the personality routine
/// tries them. Type numbers index [`EhTable::types`].
#[derive(serde::Serialize, serde::Deserialize, Clone, PartialEq, Eq, Hash, Debug)]
pub enum EhClause {
    /// `catch T`: the selector is then `EhTypeId { ty }`'s value.
    Catch(u32),
    /// `catch (...)` (`catch ptr null`).
    CatchAll,
    /// An exception specification (`throw(A, B)`; empty: `throw()`): it
    /// matches the exceptions of no type listed, with a negative selector.
    Filter(Vec<u32>),
}

/// What a landing pad does with an exception: its clauses, then a cleanup
/// if `cleanup` (LLVM's `landingpad` clauses and `cleanup` flag).
#[derive(serde::Serialize, serde::Deserialize, Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct EhAction {
    pub cleanup: bool,
    pub clauses: Vec<EhClause>,
}

impl EhAction {
    /// The content of action 0 or 1 of any function.
    pub fn fixed(action: u32) -> Option<EhAction> {
        match action {
            ACTION_CLEANUP => Some(EhAction { cleanup: true, clauses: Vec::new() }),
            ACTION_CATCH_ALL => Some(EhAction { cleanup: false, clauses: vec![EhClause::CatchAll] }),
            _ => None,
        }
    }

    /// The action of an edge inlined under another one (`self` inner,
    /// `outer` the edge of the call that took the body): the inner
    /// clauses, then the outer ones, a cleanup if either has one. The
    /// personality routine stops at the first clause that matches, so
    /// nothing after a catch-all can, a cleanup included. For actions 0
    /// and 1 this is the larger of the two.
    pub fn nested_in(&self, outer: &EhAction) -> EhAction {
        let mut clauses = Vec::with_capacity(self.clauses.len() + outer.clauses.len());
        let mut catch_all = false;
        for c in self.clauses.iter().chain(&outer.clauses) {
            clauses.push(c.clone());
            if *c == EhClause::CatchAll {
                catch_all = true;
                break;
            }
        }
        EhAction { cleanup: (self.cleanup || outer.cleanup) && !catch_all, clauses }
    }

    /// The same action with type numbers `types[t]` for `t`.
    pub fn renumbered(&self, types: &[u32]) -> EhAction {
        let clauses = self
            .clauses
            .iter()
            .map(|c| match c {
                EhClause::Catch(t) => EhClause::Catch(types[*t as usize]),
                EhClause::CatchAll => EhClause::CatchAll,
                EhClause::Filter(l) => EhClause::Filter(l.iter().map(|&t| types[t as usize]).collect()),
            })
            .collect();
        EhAction { cleanup: self.cleanup, clauses }
    }

    /// The type numbers the clauses name.
    pub fn types(&self) -> impl Iterator<Item = u32> + '_ {
        self.clauses.iter().flat_map(|c| match c {
            EhClause::Catch(t) => std::slice::from_ref(t),
            EhClause::CatchAll => &[][..],
            EhClause::Filter(l) => l.as_slice(),
        }).copied()
    }
}

/// The unwind tables of a function whose personality is not the module's
/// Rust routine, or whose pads have catch clauses: the routine, the type
/// information objects the clauses name (C++ `_ZTI*`), and the actions
/// [`InstData::Invoke::action`] numbers from [`FIRST_TABLE_ACTION`] on.
#[derive(serde::Serialize, serde::Deserialize, Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct EhTable {
    pub personality: Personality,
    pub types: Vec<DataId>,
    pub actions: Vec<EhAction>,
}

impl EhTable {
    pub fn new(personality: Personality) -> Self {
        EhTable { personality, types: Vec::new(), actions: Vec::new() }
    }

    /// The number of type `data`, added if new.
    pub fn type_index(&mut self, data: DataId) -> u32 {
        match self.types.iter().position(|&t| t == data) {
            Some(k) => k as u32,
            None => {
                self.types.push(data);
                (self.types.len() - 1) as u32
            }
        }
    }

    /// The [`InstData::Invoke`] action number of `action`: 0 or 1 for
    /// those contents, else the table's entry, added if new.
    pub fn action_number(&mut self, action: EhAction) -> u32 {
        if !action.cleanup && action.clauses == [EhClause::CatchAll] {
            return ACTION_CATCH_ALL;
        }
        if action.cleanup && action.clauses.is_empty() {
            return ACTION_CLEANUP;
        }
        let k = match self.actions.iter().position(|a| *a == action) {
            Some(k) => k,
            None => {
                self.actions.push(action);
                self.actions.len() - 1
            }
        };
        FIRST_TABLE_ACTION + k as u32
    }

    /// The content of action `n` (`None`: out of range).
    pub fn action(&self, n: u32) -> Option<EhAction> {
        EhAction::fixed(n).or_else(|| self.actions.get((n - FIRST_TABLE_ACTION) as usize).cloned())
    }
}

/// How the LSDA numbers what a landing pad's selector can be. The type
/// table lists [`EhTable::types`] in order, then one null entry for the
/// catch-alls: `catch T` of type `ty` selects `ty + 1` (what
/// [`InstData::EhTypeId`] is), `catch (...)` selects `types.len() + 1`, a
/// cleanup 0. A filter selects `-(1 + offset)`, `offset` being where its
/// list starts in the filter area that follows the type table: each list
/// is its type numbers (ULEB128, from 1) and a 0, lists of equal content
/// shared. The interpreter, the back ends and `forge_codegen::build_lsda`
/// all go by this.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct EhLayout {
    /// The number of typed entries (`types.len()`).
    pub types: u32,
    /// The filter area, and the selector of each distinct list.
    pub filters: Vec<u8>,
    pub filter_lists: Vec<(Vec<u32>, i32)>,
}

impl EhLayout {
    pub fn of(f: &Function) -> EhLayout {
        Self::of_table(f.eh.as_deref())
    }

    /// The layout of a function with table `eh`.
    pub fn of_table(eh: Option<&EhTable>) -> EhLayout {
        let Some(eh) = eh else { return EhLayout::default() };
        let mut l = EhLayout { types: eh.types.len() as u32, ..Default::default() };
        for a in &eh.actions {
            for c in &a.clauses {
                if let EhClause::Filter(list) = c
                    && !l.filter_lists.iter().any(|(x, _)| x == list)
                {
                    let selector = -(1 + l.filters.len() as i32);
                    for &t in list {
                        uleb(&mut l.filters, u64::from(t) + 1);
                    }
                    l.filters.push(0);
                    l.filter_lists.push((list.clone(), selector));
                }
            }
        }
        l
    }

    /// The selector of `catch T` for type number `ty`.
    pub fn type_selector(ty: u32) -> i32 {
        ty as i32 + 1
    }

    /// The selector of `catch (...)`.
    pub fn catch_all_selector(&self) -> i32 {
        self.types as i32 + 1
    }

    /// The selector of a filter with this list.
    pub fn filter_selector(&self, list: &[u32]) -> i32 {
        self.filter_lists.iter().find(|(x, _)| x == list).map_or(0, |&(_, s)| s)
    }

    /// The selector of `clause`.
    pub fn selector(&self, clause: &EhClause) -> i32 {
        match clause {
            EhClause::Catch(t) => Self::type_selector(*t),
            EhClause::CatchAll => self.catch_all_selector(),
            EhClause::Filter(list) => self.filter_selector(list),
        }
    }
}

/// How [`Function::import_eh`] or [`Function::prune_eh`] renumbers
/// actions (`actions[n]` for action `n`) and types (`types[ty]`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct EhImport {
    pub actions: Vec<u32>,
    pub types: Vec<u32>,
}

impl EhImport {
    /// Renumbers what `d` names (an `invoke` action, an `eh_typeid` type).
    #[inline]
    pub fn apply(&self, d: &mut InstData) {
        match d {
            InstData::Invoke { action, .. } => *action = self.actions[*action as usize],
            InstData::EhTypeId { ty } => *ty = self.types[*ty as usize],
            _ => {}
        }
    }
}

fn uleb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            break;
        }
        out.push(b | 0x80);
    }
}

impl Function {
    /// The personality routine of the function's landing pads.
    pub fn personality(&self) -> Personality {
        self.eh.as_ref().map_or(Personality::Rust, |t| t.personality)
    }

    /// The content of the `invoke` action `n` (see [`InstData::Invoke`]).
    pub fn eh_action(&self, n: u32) -> Option<EhAction> {
        match &self.eh {
            Some(t) => t.action(n),
            None => EhAction::fixed(n),
        }
    }

    /// Does any instruction need the function's [`EhTable`]: an action
    /// past [`ACTION_CATCH_ALL`], a selector, a type number?
    pub fn uses_eh_table(&self) -> bool {
        self.layout_insts().any(|(_, i)| match *self.inst(i) {
            InstData::Invoke { action, .. } => action >= FIRST_TABLE_ACTION,
            InstData::LandingPad => self.num_results(i) == 2,
            InstData::EhTypeId { .. } => true,
            _ => false,
        })
    }

    /// Has the function landing pads, or code that reads its [`EhTable`]?
    pub fn has_eh_pads(&self) -> bool {
        self.has_invoke() || self.uses_eh_table()
    }

    /// [`Self::has_eh_pads`] over every block, laid out or not. The
    /// inliners lay out the blocks of the bodies they copy at the end of a
    /// round only: a pad copied earlier in the round, which needs the
    /// routine the function has now, is in no layout yet. (A block that
    /// optimizations dropped counts too: the function then keeps its
    /// routine when it could have taken another.)
    pub fn has_eh_pads_in_any_block(&self) -> bool {
        self.blocks.iter().flat_map(|b| &b.insts).any(|&i| {
            matches!(self.insts[i.index()], InstData::Invoke { .. } | InstData::LandingPad | InstData::EhTypeId { .. })
        })
    }

    /// Can a copy of `callee`'s body go into this function as far as
    /// unwinding is concerned (inlining)? Its landing pads keep their
    /// personality routine: the two must have the same, unless one of
    /// them has no pads (the caller then takes the callee's routine). The
    /// caller's pads include those of the bodies already copied into it
    /// in the same round, laid out or not
    /// ([`Self::has_eh_pads_in_any_block`]).
    pub fn eh_compatible(&self, callee: &Function) -> bool {
        self.personality() == callee.personality() || !callee.has_eh_pads() || !self.has_eh_pads_in_any_block()
    }

    /// Prepares this function to take a copy of `callee`'s body (see
    /// [`Function::eh_compatible`]): its table takes the callee's types
    /// and actions. Returns how to renumber the copy's
    /// [`InstData::Invoke`] actions and [`InstData::EhTypeId`] types, or
    /// `None` when they keep their numbers.
    pub fn import_eh(&mut self, callee: &Function) -> Option<EhImport> {
        if self.personality() != callee.personality() {
            if !callee.has_eh_pads() {
                return None;
            }
            // The caller's pads would change routine (see `eh_compatible`).
            assert!(!self.has_eh_pads_in_any_block(), "import_eh: {} cannot take {}", self.name, callee.name);
            self.eh = callee.eh.as_ref().filter(|t| t.personality != Personality::Rust).map(|t| Box::new(EhTable::new(t.personality)));
        }
        let t = callee.eh.as_ref().filter(|t| !t.types.is_empty() || !t.actions.is_empty())?;
        let mine = self.eh.get_or_insert_with(|| Box::new(EhTable::new(t.personality)));
        let types: Vec<u32> = t.types.iter().map(|&d| mine.type_index(d)).collect();
        let mut actions = vec![ACTION_CLEANUP, ACTION_CATCH_ALL];
        for a in &t.actions {
            actions.push(mine.action_number(a.renumbered(&types)));
        }
        Some(EhImport { actions, types })
    }

    /// Drops the types and actions of the [`EhTable`] that no instruction
    /// uses any more (optimizations remove landing pads), renumbering the
    /// rest. Returns whether the table changed.
    pub fn prune_eh(&mut self) -> bool {
        let Some(t) = self.eh.as_ref().filter(|t| !t.types.is_empty() || !t.actions.is_empty()) else { return false };
        let mut used_actions = vec![false; t.actions.len()];
        let mut used_types = vec![false; t.types.len()];
        for (_, i) in self.layout_insts() {
            match *self.inst(i) {
                InstData::Invoke { action, .. } if action >= FIRST_TABLE_ACTION => {
                    let k = (action - FIRST_TABLE_ACTION) as usize;
                    used_actions[k] = true;
                    for ty in t.actions[k].types() {
                        used_types[ty as usize] = true;
                    }
                }
                InstData::EhTypeId { ty } => used_types[ty as usize] = true,
                _ => {}
            }
        }
        if used_actions.iter().all(|&u| u) && used_types.iter().all(|&u| u) {
            return false;
        }
        let mut types = vec![u32::MAX; t.types.len()];
        let mut table = EhTable::new(t.personality);
        for (k, &d) in t.types.iter().enumerate() {
            if used_types[k] {
                types[k] = table.types.len() as u32;
                table.types.push(d);
            }
        }
        let mut actions = vec![ACTION_CLEANUP, ACTION_CATCH_ALL];
        for (k, a) in t.actions.iter().enumerate() {
            actions.push(if used_actions[k] { table.action_number(a.renumbered(&types)) } else { u32::MAX });
        }
        let map = EhImport { actions, types };
        let mut placed = vec![false; self.insts.len()];
        for (_, i) in self.layout_insts() {
            placed[i.index()] = true;
        }
        for (k, d) in self.insts.iter_mut().enumerate() {
            if placed[k] {
                map.apply(d);
                continue;
            }
            // The instructions of no block in the layout (dead blocks,
            // removed instructions) may name what went: numbers in range
            // all the same, for `verify::check_indices` reads them all.
            match d {
                InstData::Invoke { action, .. } => {
                    *action = map.actions.get(*action as usize).copied().filter(|&a| a != u32::MAX).unwrap_or(ACTION_CLEANUP);
                }
                InstData::EhTypeId { ty } => match map.types.get(*ty as usize).copied().filter(|&t| t != u32::MAX) {
                    Some(t) => *ty = t,
                    None => *d = InstData::Iconst { ty: crate::Type::I32, imm: 0 },
                },
                _ => {}
            }
        }
        self.eh = Some(Box::new(table));
        true
    }

    /// Does any block end in an `invoke`?
    pub fn has_invoke(&self) -> bool {
        self.layout.iter().any(|&b| {
            self.blocks[b.index()].insts.last().is_some_and(|&t| matches!(self.insts[t.index()], InstData::Invoke { .. }))
        })
    }

    /// The invoking call of `block`: the last call before its `invoke`.
    /// (Right before it, except inside a pass that put instructions at
    /// the end of the block: those run on the normal edge only, and
    /// [`split_invoke_tails`] moves them there.)
    pub fn invoking_call(&self, block: Block) -> Option<Inst> {
        let insts = &self.blocks[block.index()].insts;
        let n = insts.len();
        if n < 2 || !matches!(self.insts[insts[n - 1].index()], InstData::Invoke { .. }) {
            return None;
        }
        insts[..n - 1].iter().rev().copied().find(|i| self.insts[i.index()].is_call())
    }

    /// Where to insert an instruction at the end of `block` so that it runs
    /// whichever edge is taken: before the terminator, or before the
    /// invoking call of a block that ends in an `invoke` (what follows that
    /// call does not run when it unwinds). Not for instructions that use
    /// the call's results.
    pub fn end_insert_pos(&self, block: Block) -> usize {
        let insts = &self.blocks[block.index()].insts;
        match self.invoking_call(block) {
            Some(c) => insts.iter().position(|&i| i == c).unwrap(),
            None => insts.len().saturating_sub(1),
        }
    }
}

/// The cleanup code of `f`: per block, whether no path from the entry
/// reaches it without crossing an unwind edge (landing pads and what they
/// alone lead to). Blocks unreachable from the entry are also marked.
/// Empty for a function without `invoke`.
pub fn cleanup_blocks(f: &Function) -> Vec<bool> {
    if !f.has_invoke() {
        return Vec::new();
    }
    let mut pad = vec![true; f.blocks.len()];
    let mut stack: Vec<Block> = f.entry_block().into_iter().collect();
    while let Some(x) = stack.pop() {
        if !std::mem::replace(&mut pad[x.index()], false) {
            continue;
        }
        let Some(t) = f.terminator(x) else { continue };
        match *f.inst(t) {
            InstData::Invoke { normal, .. } => stack.push(normal.block),
            _ => f.for_each_dest(t, |bc| stack.push(bc.block)),
        }
    }
    pad
}

/// MSVC C++ EH: the data object that a `catch (rust_panic&)` handler names,
/// a copy of std's `TypeDescriptor` for Rust panics (`__CxxFrameHandler3`
/// matches type descriptors by name). A module that catches Rust panics on
/// MSVC defines it.
pub const MSVC_CATCH_TYPEINFO: &str = "__forge_eh_catch_typeinfo";

/// Does `f` catch: has it a call that unwinds to a pad with catch clauses?
pub fn catches(f: &Function) -> bool {
    f.layout.iter().any(|&b| {
        f.blocks[b.index()].insts.last().is_some_and(|&t| matches!(f.insts[t.index()], InstData::Invoke { action, .. } if action != ACTION_CLEANUP))
    })
}

/// Is an instruction left between an invoking call and its `invoke`?
pub fn has_invoke_tail(f: &Function) -> bool {
    f.layout.iter().any(|&b| {
        let insts = &f.blocks[b.index()].insts;
        let n = insts.len();
        n >= 2
            && matches!(f.insts[insts[n - 1].index()], InstData::Invoke { .. })
            && !f.insts[insts[n - 2].index()].is_call()
            && insts[..n - 1].iter().any(|i| f.insts[i.index()].is_call())
    })
}

/// Moves the instructions between an invoking call and its `invoke` to a
/// new block on the normal edge (they only run when the call returns), so
/// that no value defined after the call looks available on the unwind
/// path. Returns whether `f` changed.
pub fn split_invoke_tails(f: &mut Function) -> bool {
    let mut changed = false;
    // A split inserts a block into the layout: walk by index so the blocks
    // shifted behind it (the last ones included) are still visited.
    let mut bi = 0;
    while bi < f.layout.len() {
        let b = f.layout[bi];
        bi += 1;
        let Some(t) = f.terminator(b) else { continue };
        let InstData::Invoke { normal, .. } = *f.inst(t) else { continue };
        let insts = &f.blocks[b.index()].insts;
        let Some(p) = insts[..insts.len() - 1].iter().rposition(|&i| f.insts[i.index()].is_call()) else { continue };
        if p + 2 == insts.len() {
            continue;
        }
        changed = true;
        let tail: Vec<Inst> = insts[p + 1..insts.len() - 1].to_vec();
        let nb = f.create_block();
        f.layout.insert(bi, nb);
        bi += 1;
        f.blocks[nb.index()].cold = f.blocks[b.index()].cold;
        f.blocks[b.index()].insts.retain(|i| !tail.contains(i));
        f.blocks[nb.index()].insts = tail;
        let j = f.make_inst(InstData::Jump { dest: normal }, &[]);
        f.append_inst(nb, j);
        if let InstData::Invoke { normal, .. } = f.inst_mut(t) {
            *normal = BlockCall { block: nb, args: ValueList::EMPTY };
        }
        if !f.emit_order.is_empty() {
            let at = f.emit_order.iter().position(|&x| x == b).map_or(f.emit_order.len(), |k| k + 1);
            f.emit_order.insert(at, nb);
        }
    }
    changed
}

/// True when [`split_unwind_edges`] would change `f`.
pub fn needs_unwind_split(f: &Function) -> bool {
    if !f.has_invoke() {
        return false;
    }
    let in_edges = in_edges(f);
    has_invoke_tail(f)
        || f.layout.iter().any(|&b| match f.terminator(b).map(|t| *f.inst(t)) {
            Some(InstData::Invoke { unwind, .. }) => {
                f.invoking_call(b).is_none() || !unwind.args.is_empty() || in_edges[unwind.block.index()] != Incoming::One
            }
            _ => false,
        })
}

/// Only single-predecessor blocks can stay as they are. Once a shared
/// destination has been converted, reuse its entry to remember whether
/// its new predecessors should also pass the exception pointer.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Incoming {
    None,
    One,
    Many,
    Split,
    SplitWithException,
}

fn in_edges(f: &Function) -> Vec<Incoming> {
    let mut n = vec![Incoming::None; f.blocks.len()];
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |bc| {
                let state = &mut n[bc.block.index()];
                *state = if *state == Incoming::None { Incoming::One } else { Incoming::Many };
            });
        }
    }
    n
}

/// Rewrites the unwind edges into the form the backends lower:
/// * an `invoke` is preceded by its invoking call (one without a call left
///   becomes a jump; instructions after the call move to a new block on the
///   normal edge);
/// * every unwind destination has that `invoke` as its only predecessor
///   and takes no block arguments: other edges get a block of their own
///   holding the `landingpad` and the argument passing.
///
/// Returns whether `f` changed.
pub fn split_unwind_edges(f: &mut Function) -> bool {
    if !f.has_invoke() {
        return false;
    }
    // 1. Shape of the invoke blocks.
    let mut changed = split_invoke_tails(f);
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let Some(t) = f.terminator(b) else { continue };
        let InstData::Invoke { normal, .. } = *f.inst(t) else { continue };
        if f.invoking_call(b).is_none() {
            *f.inst_mut(t) = InstData::Jump { dest: normal };
            changed = true;
        }
    }
    // 2. Unwind destinations.
    let mut incoming = in_edges(f);
    let mut has_exc_param = false;
    // Per block: the result types of the `landingpad` that parameters
    // replaced (the exception pointer, and the selector if it had one).
    let mut exc_param: Vec<Option<smallvec::SmallVec<[crate::Type; 2]>>> = vec![None; f.blocks.len()];
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let Some(t) = f.terminator(b) else { continue };
        let InstData::Invoke { unwind, .. } = *f.inst(t) else { continue };
        let u = unwind.block;
        let state = &mut incoming[u.index()];
        if unwind.args.is_empty() && *state == Incoming::One {
            continue;
        }
        changed = true;
        if !matches!(*state, Incoming::Split | Incoming::SplitWithException) {
            *state = Incoming::Split;
            let lp = f.blocks[u.index()].insts.iter().copied().find(|&i| matches!(f.insts[i.index()], InstData::LandingPad));
            if let Some(lp) = lp {
                let results: smallvec::SmallVec<[Value; 2]> = f.inst_results(lp).collect();
                let tys: smallvec::SmallVec<[crate::Type; 2]> = results.iter().map(|&r| f.value_type(r)).collect();
                for &r in &results {
                    let p = f.append_block_param(u, f.value_type(r));
                    f.replace_uses(r, p);
                }
                f.blocks[u.index()].insts.retain(|&i| i != lp);
                exc_param[u.index()] = Some(tys);
                *state = Incoming::SplitWithException;
                has_exc_param = true;
            }
        }
        let s = f.append_block();
        f.blocks[s.index()].cold = true;
        if !f.emit_order.is_empty() {
            f.emit_order.push(s);
        }
        let tys = exc_param[u.index()].clone().unwrap_or_else(|| smallvec::smallvec![f.ptr_ty()]);
        let lp = f.make_inst(InstData::LandingPad, &tys);
        f.append_inst(s, lp);
        let mut dest = unwind;
        if *state == Incoming::SplitWithException {
            let results: smallvec::SmallVec<[Value; 2]> = f.inst_results(lp).collect();
            for result in results {
                f.list_push(&mut dest.args, result);
            }
        }
        let j = f.make_inst(InstData::Jump { dest }, &[]);
        f.append_inst(s, j);
        if let InstData::Invoke { unwind, .. } = f.inst_mut(t) {
            *unwind = BlockCall { block: s, args: ValueList::EMPTY };
        }
    }
    // Other edges into a destination that now takes the exception pointer
    // as a parameter pass a null pointer (they are not unwind edges).
    if has_exc_param {
        for bi in 0..f.layout.len() {
            let b = f.layout[bi];
            let Some(t) = f.terminator(b) else { continue };
            let mut short = smallvec::SmallVec::<[(BlockCall, ValueList); 2]>::new();
            f.for_each_dest(t, |bc| {
                // Newly appended edge blocks have no parameters.
                if incoming.get(bc.block.index()) == Some(&Incoming::SplitWithException) && bc.args.len() < f.block_params(bc.block).len() {
                    short.push((*bc, bc.args));
                }
            });
            if short.is_empty() {
                continue;
            }
            // A null exception and a zero selector.
            let mut zeros: smallvec::SmallVec<[(crate::Type, Value); 2]> = smallvec::SmallVec::new();
            let n = f.blocks[b.index()].insts.len();
            let at = if f.invoking_call(b).is_some() { n - 2 } else { n - 1 };
            for (dest, args) in &mut short {
                for ty in exc_param[dest.block.index()].clone().unwrap_or_default() {
                    let z = match zeros.iter().find(|z| z.0 == ty) {
                        Some(z) => z.1,
                        None => {
                            let z = f.make_inst(InstData::Iconst { ty, imm: 0 }, &[ty]);
                            f.blocks[b.index()].insts.insert(at, z);
                            let zv = f.first_result(z);
                            zeros.push((ty, zv));
                            zv
                        }
                    };
                    f.list_push(args, z);
                }
            }
            let mut k = 0;
            f.for_each_dest_mut(t, |bc| {
                if k < short.len() && *bc == short[k].0 {
                    bc.args = short[k].1;
                    k += 1;
                }
            });
        }
    }
    if changed {
        f.resolve_all_aliases();
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::{FunctionBuilder, SsaState};
    use crate::{FuncId, Signature, Type};

    #[test]
    fn personalities_keep_their_number_and_name() {
        for (k, p) in Personality::ALL.into_iter().enumerate() {
            assert_eq!((p.bits() as usize, Personality::from_bits(p.bits())), (k, Some(p)));
            assert_eq!(Personality::from_name(p.name()), Some(p));
        }
        assert_eq!((Personality::from_bits(4), Personality::from_name("gnu")), (None, None));
        // The numbers are in stored objects.
        assert_eq!(Personality::ObjC.bits(), 3);
    }

    #[test]
    fn shared_unwind_destinations_are_split_once_and_only_pads_take_an_exception() {
        for landingpad in [false, true] {
            let mut f = Function::new("shared", Signature::new(&[], &[]));
            let mut ssa = SsaState::default();
            let mut b = FunctionBuilder::new(&mut f, &mut ssa);
            let [first, second, normal, target] = [(); 4].map(|_| b.create_block());
            for (block, next) in [(first, second), (second, normal)] {
                b.switch_to_block(block);
                let _ = b.call(FuncId(0), &[], &[]);
                b.invoke(next, target, false);
            }
            b.switch_to_block(normal);
            let c = b.iconst(Type::I8, 1);
            b.brif(c, target, &[], target, &[]);
            b.switch_to_block(target);
            if landingpad {
                b.landingpad();
            }
            b.trap(1);
            b.finalize();

            assert!(needs_unwind_split(&f));
            assert!(split_unwind_edges(&mut f));
            assert_eq!(f.blocks.len(), 6);
            assert_eq!(f.block_params(target).len(), usize::from(landingpad));
            for block in [first, second] {
                let InstData::Invoke { unwind, .. } = *f.inst(f.terminator(block).unwrap()) else { panic!() };
                assert!(unwind.args.is_empty());
                assert_ne!(unwind.block, target);
                let [lp, jump] = *f.block_insts(unwind.block) else { panic!() };
                let InstData::Jump { dest } = *f.inst(jump) else { panic!() };
                assert_eq!(dest.block, target);
                assert_eq!(f.list(dest.args), landingpad.then(|| f.first_result(lp)).as_slice());
            }
            f.for_each_dest(f.terminator(normal).unwrap(), |bc| {
                assert_eq!(bc.args.len(), usize::from(landingpad));
                if landingpad {
                    let arg = f.list(bc.args)[0];
                    assert!(matches!(f.value_inst_data(arg), Some(InstData::Iconst { imm: 0, .. })));
                }
            });
            assert!(!needs_unwind_split(&f));
            assert!(!split_unwind_edges(&mut f));
        }
    }

    #[test]
    fn splitting_a_tail_visits_the_blocks_shifted_behind_it() {
        // Two invoke blocks with a tail after the invoking call. Splitting
        // the first inserts a block into the layout; the second, then last,
        // must still be split.
        let mut f = Function::new("tails", Signature::new(&[], &[]));
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let first = b.create_block();
        let last = b.create_block();
        for block in [first, last] {
            b.switch_to_block(block);
            let _ = b.call(FuncId(0), &[], &[]);
            let _ = b.iconst(Type::I64, 7);
            b.invoke(last, last, false);
        }
        b.seal_all_blocks();
        assert!(has_invoke_tail(&f), "{f}");
        assert!(split_invoke_tails(&mut f));
        assert!(!has_invoke_tail(&f), "{f}");
    }
}
