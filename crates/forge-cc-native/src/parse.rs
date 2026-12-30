//! Recursive descent for declarations and statements, precedence climbing
//! for expressions. Finish and lower each definition before reading the next.
mod alias;
mod assembly;
mod atomic;
mod binary64;
mod classify;
mod forwarding;
mod lifetime;
mod range;
mod vector;
use crate::{
    Config, Res, abi, elf,
    lex::*,
    lower,
    sema::*,
    x86::{self, Features},
};
use forge_ir::{DataKind, DataReloc, FuncId, Linkage, Module, Symbol, builder::SsaState};
use rustc_hash::{FxHashMap as Map, FxHashSet as Set};
use smallvec::SmallVec;

#[derive(Clone, Copy)]
enum Binding {
    Object(Ty, Op),
    Alias(Ty),
    EnumAlias(usize, Id),
    Enum(i64),
}
#[derive(Default)]
struct Scope {
    names: Map<Id, Binding>,
    tags: Map<Id, Ty>,
    // Whether the record to come is packed, and its alignment, from the
    // attributes of its tag. None if the definition is unsupported: that of an
    // enum, or that of a parameter in the body.
    layouts: Map<Id, Option<(bool, u32)>>,
}
#[derive(Clone, Default)]
struct Attributes {
    bound: Option<E>,
    // The priority, u16::MAX if none is given.
    constructor: Option<u16>,
    destructor: Option<u16>,
    cleanup: Option<Id>,
    transparent: bool,
    gnu_inline: bool,
    noinline: bool,
    always_inline: bool,
    used: bool,
    returns_twice: bool,
    noreturn: bool,
    packed: bool,
    link: LinkageAttrs,
    align: u32,
    // From _Alignas.
    standard_align: bool,
    mode: &'static str,
    // The size of a vector, 0 for the type itself.
    vector: u32,
    target: Option<Features>,
    alias: Option<String>,
    section: Option<String>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
enum AttrSite {
    Enum,
    Enumerator,
    Record,
    Member,
    Function,
    Object,
    Local,
    Typedef,
    Alias,
    Parameter,
    TypeName,
    // That of a record or an enum, without its members. On Darwin the parser
    // has already taken what a definition to come gets from it.
    Tag,
    EmptyDeclaration,
}
impl Attributes {
    // Every non-hint attribute must have a consumer at this particular
    // site. GCC and Clang warn about most of the others and go on, so that
    // a program that asks for the attribute with __has_attribute may well
    // have one there. The rest changes the program for one of them at least,
    // or is an error.
    fn check(&self, site: AttrSite, apple: bool) -> Res<()> {
        use AttrSite::*;
        let link = &self.link;
        let function = matches!(site, Function);
        let global = matches!(site, Function | Object);
        let typed = matches!(site, Record | Enum | Typedef);
        // Only GCC aligns the type in a type name, and only Clang an enum.
        let aligned = matches!(site, Record | Member | Function | Object | Local | Typedef)
            || !self.standard_align && site == (if apple { Enum } else { TypeName });
        let unaligned = match site {
            _ if self.standard_align => false,
            Enum => !apple,
            TypeName => apple,
            _ => matches!(site, Tag | EmptyDeclaration),
        };
        let none = matches!(site, TypeName | Tag | EmptyDeclaration);
        let shaped = matches!(site, Member | Object | Local | Typedef | Parameter);
        // Name, presence, whether it belongs here, whether it is ignored.
        for (name, set, placed, ignored) in [
            (
                "packed",
                self.packed,
                matches!(site, Enum | Record | Member),
                true,
            ),
            ("aligned", self.align != 0, aligned, unaligned),
            ("mode", !self.mode.is_empty(), shaped, false),
            (
                "vector_size",
                self.vector != 0,
                shaped || site == TypeName,
                false,
            ),
            ("target", self.target.is_some(), function, site != Alias),
            ("weak", link.weak, global || site == Alias, site != Local),
            // (That of a type only means something in C++.)
            (
                "visibility",
                link.visibility.is_some(),
                global || typed || site == Alias,
                true,
            ),
            ("section", self.section.is_some(), global, none),
            ("alias", self.alias.is_some(), site == Alias, false),
            ("used", self.used, global || site == Alias, true),
            ("cleanup", self.cleanup.is_some(), site == Local, false),
            ("noinline", self.noinline, function, true),
            (
                "variable array bound",
                self.bound.is_some(),
                site == Local,
                false,
            ),
            (
                "constructor",
                self.constructor.is_some(),
                function,
                site != Alias,
            ),
            (
                "destructor",
                self.destructor.is_some(),
                function,
                site != Alias,
            ),
            (
                "transparent_union",
                self.transparent,
                matches!(site, Record | Typedef),
                true,
            ),
            ("gnu_inline", self.gnu_inline, function, true),
            ("returns_twice", self.returns_twice, function, site != Alias),
        ] {
            if !set || placed {
                continue;
            }
            let context = match site {
                TypeName => "type name".to_owned(),
                EmptyDeclaration => "empty declaration".to_owned(),
                _ => format!("{site:?}").to_lowercase(),
            };
            if !ignored {
                fail!("unsupported attribute '{name}' on {context}");
            }
            eprintln!("warning: ignoring attribute '{name}' on {context}");
        }
        Ok(())
    }
    // The type that the attributes make of the declared one.
    fn mode(&self, ts: &mut Types, t: Ty) -> Res<Ty> {
        if self.vector != 0 {
            // At the end of a pointer or of an array too.
            let qualifiers = t.0 & (CONST | VOL);
            return Ok(match ts.kind(t) {
                Kind::Ptr(to) => {
                    let to = self.mode(ts, to)?;
                    ts.ptr(to).qual(qualifiers)
                }
                Kind::Array(of, n) => {
                    let of = self.mode(ts, of)?;
                    ts.array(of, n)?
                }
                _ => {
                    let supported = if ts.x86 {
                        matches!(self.vector, 16 | 32)
                    } else {
                        matches!(self.vector, 8 | 16)
                    };
                    let vector =
                        Ty::vector(t, self.vector).filter(|_| supported && self.mode.is_empty());
                    vector
                        .ok_or("unsupported vector_size for this target or element type")?
                        .qual(qualifiers)
                }
            });
        }
        let mode = match (self.mode, t.signed()) {
            ("", _) => return Ok(t),
            ("TC", _) if t.plain() == COMPLEX => FLOAT128.complex().unwrap(),
            _ if !t.integer() || t.plain() == BOOL => {
                fail!("unsupported mode({}) on this type", self.mode)
            }
            ("QI", true) => I8,
            ("QI", false) => U8,
            ("HI", true) => I16,
            ("HI", false) => U16,
            ("SI", true) => INT,
            ("SI", false) => UINT,
            ("DI" | "word", true) => LONG,
            ("DI" | "word", false) => ULONG,
            _ => fail!("unsupported mode({}) on an integer", self.mode),
        };
        Ok(mode.qual(t.0 & (CONST | VOL)))
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Visibility {
    Default,
    Hidden,
    // ELF only: other modules see the symbol, but cannot replace it.
    Protected,
}

// A static prototype and a hidden extern both start out as imports in the
// IR. Keep their C linkage separately until all declarations have been seen.
#[derive(Clone, Copy, Default)]
struct LinkageAttrs {
    internal: bool,
    weak: bool,
    visibility: Option<Visibility>,
    external_definition: bool,
}
impl LinkageAttrs {
    fn merge(&mut self, other: Self, name: &str) {
        if self.visibility.is_some()
            && other.visibility.is_some()
            && self.visibility != other.visibility
        {
            // GCC keeps the first explicit visibility on redeclaration.
            eprintln!(
                "warning: conflicting visibility for '{name}', keeping the first declaration"
            );
        }
        self.internal |= other.internal;
        self.external_definition |= other.external_definition;
        self.weak |= other.weak;
        self.visibility = self.visibility.or(other.visibility);
    }
    fn linkage(self, defined: bool) -> Linkage {
        match (
            defined,
            self.internal,
            self.weak,
            self.visibility == Some(Visibility::Hidden),
        ) {
            (false, _, true, _) => Linkage::WeakImport,
            (false, ..) => Linkage::Import,
            (true, true, ..) => Linkage::Local,
            (_, _, true, true) => Linkage::WeakHidden,
            (_, _, true, false) => Linkage::Weak,
            (_, _, false, true) => Linkage::Hidden,
            _ => Linkage::Export,
        }
    }
}
#[derive(Default)]
struct Storage {
    infer: bool,
    attrs: Attributes,
    alias: bool,
    enum_alias: Option<(usize, Id)>,
    local: bool,
    external: bool,
    inline: bool,
    thread: bool,
}
type InitPath = SmallVec<[(Ty, u32, u32); 4]>;

enum Derive {
    Pointer(u32),
    Array(Option<u32>),
    Function(Vec<(Id, Ty)>, bool, bool),
}

// A block under an if and a parenthesized expression each use two frames.
const MAX_PARSE_FRAMES: usize = 512;
const MAX_TYPE_DEPTH: usize = 128;

struct Parser<'a> {
    c23: bool,
    nesting: usize,
    range_entries_left: u32,
    p: &'a Pool,
    tokens: &'a [Tok],
    visibility_stack: Vec<Visibility>,
    packs: Vec<u32>,
    pack: u32,
    pos: usize,
    ts: Types,
    scopes: Vec<Scope>,
    // Those with a layout in the parameters of the declaration at file scope.
    parameter_tags: Vec<Id>,
    body: Body,
    m: Module,
    deferred_protos: Map<FuncId, u32>,
    links: Map<Symbol, LinkageAttrs>,
    // Those of the functions without an attribute, and of each other one.
    features: Features,
    targets: Map<FuncId, Features>,
    // Whether the command line asks for all of them.
    module_features: Features,
    binary64: Option<binary64::Imports>,
    initialized: Set<forge_ir::DataId>,
    object_align: Map<forge_ir::DataId, u32>,
    sections: Map<Symbol, String>,
    // In the order of their definitions, with their priorities.
    constructors: Vec<(FuncId, u16)>,
    destructors: Vec<(FuncId, u16)>,
    readonly: Set<forge_ir::DataId>,
    // The ones that are also volatile: never read at compile time.
    volatile: Set<forge_ir::DataId>,
    // String literals. (Not __func__, which is an array like another.)
    literals: Set<forge_ir::DataId>,
    builtins: bool,
    // An alias has its own declaration and linkage. The object writer
    // binds imports of that name to the definition at the target.
    aliases: alias::Aliases,
    // Definitions that another one of the same function may replace.
    provisional: Map<FuncId, Id>,
    // Those whose name in C is not the one of the symbol.
    renamed: Vec<(FuncId, Id)>,
    // Those that a declaration calls by their symbol, in any scope.
    unrenamed: Set<FuncId>,
    forwarding: forwarding::Forwarding,
    ssa: SsaState,
    current: Option<(FuncId, Id)>,
    // Uninitialized declarations of the open blocks, with the number of
    // switches around each. A label may still let a jump skip them.
    undefined: Vec<(S, u32)>,
    switches: u32,
    lifetime: lifetime::Scopes,
    func_name: Option<(Ty, Symbol)>,
    result: Ty,
}
fn alignment(n: i64) -> Res<u32> {
    if n == 0 || (n > 0 && n <= 1 << 29 && (n as u32).is_power_of_two()) {
        Ok(n as u32)
    } else {
        fail!("invalid alignment")
    }
}
pub struct TranslationUnit {
    pub module: Module,
    // ELF symbols whose visibility the IR does not say.
    pub visibilities: Map<String, u8>,
    pub functions: forge::FunctionOptions,
}

pub fn parse(opt: &Config, p: &Pool, tokens: &[Tok]) -> Res<TranslationUnit> {
    let mut c = Parser {
        c23: opt.standard == crate::Standard::C23,
        nesting: 0,
        range_entries_left: 1 << 20,
        p,
        tokens,
        visibility_stack: vec![],
        packs: vec![],
        pack: u32::MAX,
        pos: 0,
        ts: Types::new(opt),
        scopes: vec![Scope::default()],
        parameter_tags: vec![],
        body: Body::default(),
        m: Module::new(),
        deferred_protos: Map::default(),
        links: Map::default(),
        features: opt.features,
        targets: Map::default(),
        module_features: opt.features,
        binary64: (opt.hosted && opt.ld64 && !opt.apple() && !opt.no_builtin)
            .then(|| binary64::Imports::new(opt, p)),
        initialized: Set::default(),
        object_align: Map::default(),
        sections: Map::default(),
        constructors: Vec::new(),
        destructors: Vec::new(),
        readonly: Set::default(),
        volatile: Set::default(),
        literals: Set::default(),
        builtins: !opt.no_builtin,
        aliases: Default::default(),
        provisional: Map::default(),
        renamed: vec![],
        unrenamed: Set::default(),
        forwarding: Default::default(),
        ssa: SsaState::default(),
        current: None,
        undefined: Vec::new(),
        switches: 0,
        lifetime: lifetime::Scopes::default(),
        func_name: None,
        result: VOID,
    };
    while c.id() != 0 {
        if c.eat(";") {
            continue;
        }
        if let Err(e) = c.declaration().and_then(|_| c.forwarding_copies()) {
            return Err(format!(
                "{}: {e} (near '{}')",
                p.loc(c.tokens[c.pos]),
                c.peek()
            ));
        }
        c.body.clear();
        c.parameter_tags.clear();
    }
    // The optimizer knows a function by its symbol only.
    for &(id, name) in &c.renamed {
        let decl = &mut c.m.decls.funcs[id.index()];
        let returns = |name| !c.ts.noreturn.contains(&name);
        let symbol = p.find(&decl.name).filter(|_| c.unrenamed.contains(&id));
        decl.noreturn &= !returns(name) && !symbol.is_some_and(returns);
    }
    // A prototype may precede the record definition. Calls already use
    // the layout visible at their site. Finish the matching import before
    // verification, leaving opaque, uncalled declarations unclassified.
    for (id, proto) in c.deferred_protos {
        let decl = &mut c.m.decls.funcs[id.index()];
        if !decl.linkage.is_definition() && !c.ts.incomplete_signature(proto) {
            decl.sig = abi::call_plan(&c.ts, proto)?.sig;
        }
    }
    let targets = c.aliases.targets(&c.m, p)?;
    for (symbol, target) in c.aliases.symbols().zip(&targets) {
        if let (Symbol::Func(id), Symbol::Func(to)) = (symbol, target)
            && c.ts.returns_twice.contains_key(to)
        {
            let name = c.m.decls.func(id).name.clone();
            c.ts.returns_twice.insert(id, name);
        }
    }
    // A later prototype can add returns_twice to a previously used name.
    // Inspect emitted uses only, including static pointer initializers.
    if !c.ts.returns_twice.is_empty() {
        for f in c.m.bodies.iter_mut().flatten() {
            for inst in &f.insts {
                match *inst {
                    forge_ir::InstData::Call { callee, .. } => {
                        f.has_returns_twice |= c.ts.returns_twice.contains_key(&callee);
                    }
                    forge_ir::InstData::SymbolAddr { sym, .. } => c.ts.check_symbol(sym)?,
                    _ => {}
                }
            }
        }
        for d in &c.m.decls.datas {
            for r in &d.relocs {
                c.ts.check_symbol(r.target)?;
            }
        }
    }
    let mut visibilities = Map::default();
    for (symbol, attrs) in c.links {
        if !opt.apple() && attrs.visibility == Some(Visibility::Protected) && !attrs.internal {
            let name = match symbol {
                Symbol::Func(id) => &c.m.decls.func(id).name,
                Symbol::Data(id) => &c.m.decls.data(id).name,
            };
            visibilities.insert(name.clone(), elf::STV_PROTECTED);
        }
        if let Some(linkage) = c.aliases.linkage(symbol) {
            *linkage = attrs.linkage(true);
            continue;
        }
        let (name, linkage) = match symbol {
            Symbol::Func(id) => {
                let decl = &mut c.m.decls.funcs[id.index()];
                (&decl.name, &mut decl.linkage)
            }
            Symbol::Data(id) => {
                let decl = &mut c.m.decls.datas[id.index()];
                (&decl.name, &mut decl.linkage)
            }
        };
        *linkage = if matches!(symbol, Symbol::Func(_))
            && linkage.is_definition()
            && !attrs.external_definition
            && !attrs.internal
        {
            Linkage::AvailableExternally
        } else {
            attrs.linkage(linkage.is_definition())
        };
        if !opt.apple() && !linkage.is_definition() && attrs.visibility == Some(Visibility::Hidden)
        {
            visibilities.insert(name.clone(), elf::STV_HIDDEN);
        }
    }
    // These name the functions as the program does. If another file replaces
    // one of them, that is the one to start, even if `define` gives the
    // definition of this file another name.
    lifetime::emit(&mut c.m, c.constructors, c.destructors, opt.apple())?;
    let unread = c
        .aliases
        .define(&mut c.m, &targets, &c.readonly, !opt.apple())?;
    if let Some(imports) = c.binary64 {
        imports.adapt(&mut c.m, &c.ts, &c.aliases, p)?;
    }
    c.m.decls.unreachable_traps = c.ts.optimize;
    c.m.decls.join_loads = true;
    if c.ts.optimize && !opt.no_builtin {
        lower_library_copies(&mut c.m, &c.ts, p, &c.scopes[0], &c.aliases);
    }
    // No declaration of these objects lacks const, so nothing may store to
    // them (C11 6.7.3p6). They go in read-only sections and the optimizer may
    // use their contents. An extern declaration says nothing about the
    // definition in another translation unit.
    for &id in c.readonly.difference(&c.volatile) {
        let d = &mut c.m.decls.datas[id.index()];
        if d.linkage.is_definition()
            && !unread.contains(&id)
            && matches!(d.kind, DataKind::Writable | DataKind::Zeroed)
        {
            d.kind = DataKind::ReadOnly;
        }
    }
    let mut functions = forge::FunctionOptions {
        // Keep quadratic analyses within a bounded working set.
        block_budget: Some(lower::BLOCK_BUDGET),
        // As Clang. A header's `static inline` function may call one that
        // this program does not link.
        remove_unused: true,
        ..Default::default()
    };
    let mut kinds = Map::default();
    for (symbol, spec) in c.sections {
        let key = if opt.apple() {
            spec.split(',')
                .take(2)
                .map(str::trim)
                .collect::<Vec<_>>()
                .join(",")
        } else {
            spec.clone()
        };
        let kind = match symbol {
            Symbol::Func(_) => None,
            // An extern declaration alone contributes no section contents.
            Symbol::Data(id) if !c.m.decls.data(id).linkage.is_definition() => continue,
            // What the optimizer may not read is still constant in C.
            Symbol::Data(id) => Some(c.readonly.contains(&id)),
        };
        if let Some(prior) = kinds.insert(key, kind)
            && prior != kind
        {
            if prior.is_some() && kind.is_some() {
                fail!("conflicting read-only and writable data in section '{spec}'");
            }
            fail!("conflicting code and data in section '{spec}'");
        }
        match symbol {
            Symbol::Func(id) => {
                functions
                    .sections
                    .insert(c.m.decls.func(id).name.clone(), spec);
            }
            Symbol::Data(id) => {
                let d = &mut c.m.decls.datas[id.index()];
                if c.readonly.contains(&id) && !unread.contains(&id) {
                    d.kind = DataKind::ReadOnly;
                }
                d.section = Some(spec);
            }
        }
    }
    if c.ts.optimize
        && opt.hosted
        && !opt.no_builtin
        && let Some(name) = p.find("printf")
        && let Some(&Binding::Object(ty, Op::Global(Symbol::Func(id)))) =
            c.scopes[0].names.get(&name)
        && c.m.decls.func(id).name == "printf"
        && !c.aliases.contains(Symbol::Func(id))
        && !c.ts.returns_twice.contains_key(&id)
        && let Kind::Func(index) = c.ts.kind(ty)
        && let proto = &c.ts.protos[index as usize]
        && proto.var
        && !proto.unspecified
        && proto.ret.plain() == INT
        && let [(_, fmt)] = proto.params[..]
        && matches!(c.ts.kind(fmt), Kind::Ptr(t) if t == c.ts.char_ty.qual(CONST))
    {
        forge::simplify_c_output(&mut c.m);
    }
    // Equal string literals may share their storage (C11 6.4.5p7).
    forge_ir::merge_identical_consts(&mut c.m);
    Ok(TranslationUnit {
        module: c.m,
        visibilities,
        functions,
    })
}

// Recognize standard copy and fill declarations only after linkage and all
// definitions are known. A same-named local, alias or weak import is
// an ordinary call. Keep the arguments in SSA and return the destination.
fn lower_library_copies(
    m: &mut Module,
    ts: &Types,
    pool: &Pool,
    scope: &Scope,
    aliases: &alias::Aliases,
) {
    use forge_ir::{InstData, MemOpKind, Type, UnaryOp};
    let mut copies = Map::default();
    for (&name, &binding) in &scope.names {
        let kind = match pool.get(name) {
            "memcpy" => MemOpKind::Copy,
            "memmove" => MemOpKind::Move,
            "memset" => MemOpKind::Set,
            _ => continue,
        };
        let Binding::Object(t, Op::Global(Symbol::Func(id))) = binding else {
            continue;
        };
        let Kind::Func(index) = ts.kind(t) else {
            continue;
        };
        let proto = &ts.protos[index as usize];
        let [(_, dst), (_, src), (_, len)] = proto.params[..] else {
            continue;
        };
        let d = m.decls.func(id);
        if d.linkage == Linkage::Import
            && d.name == pool.get(name)
            && !aliases.contains(Symbol::Func(id))
            && !ts.returns_twice.contains_key(&id)
            && !proto.var
            && !proto.unspecified
            && matches!(ts.kind(proto.ret), Kind::Ptr(VOID))
            && matches!(ts.kind(dst), Kind::Ptr(VOID))
            && match kind {
                MemOpKind::Set => src.plain() == INT,
                _ => matches!(ts.kind(src), Kind::Ptr(t) if t == VOID.qual(CONST)),
            }
            && len.plain() == ULONG
        {
            copies.insert(id, kind);
        }
    }
    if copies.is_empty() {
        return;
    }
    for f in m.bodies.iter_mut().flatten() {
        for bi in 0..f.layout.len() {
            let b = f.layout[bi];
            let mut pos = 0;
            while let Some(&call) = f.blocks[b.index()].insts.get(pos) {
                pos += 1;
                let InstData::Call { callee, args } = *f.inst(call) else {
                    continue;
                };
                let Some(&kind) = copies.get(&callee) else {
                    continue;
                };
                let &[dst, src, len] = f.list(args) else {
                    continue;
                };
                if f.num_results(call) != 1
                    || f.value_type(f.first_result(call)) != Type::I64
                    || [dst, len].iter().any(|&v| f.value_type(v) != Type::I64)
                {
                    continue;
                }
                let want = if kind == MemOpKind::Set {
                    Type::I32
                } else {
                    Type::I64
                };
                if f.value_type(src) != want {
                    continue;
                }
                let mut src = src;
                if kind == MemOpKind::Set {
                    let byte = f.make_inst(
                        InstData::Unary {
                            op: UnaryOp::Trunc,
                            ty: Type::I8,
                            arg: src,
                        },
                        &[Type::I8],
                    );
                    f.blocks[b.index()].insts.insert(pos - 1, byte);
                    src = f.first_result(byte);
                    pos += 1;
                }
                let inst = f.make_inst(
                    InstData::MemOp {
                        kind,
                        args: [dst, src, len],
                    },
                    &[],
                );
                f.replace_uses(f.first_result(call), dst);
                f.blocks[b.index()].insts[pos - 1] = inst;
            }
        }
    }
}

// The payload that a NaN takes from a string, if it is a number.
fn nan_payload(bytes: &[u8]) -> Option<u64> {
    let text = std::str::from_utf8(bytes.split(|&c| c == 0).next()?).ok()?;
    if text.is_empty() {
        return Some(0);
    }
    if !text
        .bytes()
        .all(|c| c.is_ascii_hexdigit() || c == b'x' || c == b'X')
    {
        return None;
    }
    number(text).ok().map(|n| n.0)
}

// The operation and the type that the name of an overflow builtin gives, as in
// __builtin_umull_overflow.
fn typed_overflow(name: &str) -> Option<(forge_ir::OverflowOp, Ty)> {
    use forge_ir::OverflowOp as O;
    let name = name.strip_prefix("__builtin_")?.strip_suffix("_overflow")?;
    let (sign, rest) = name.split_at_checked(1)?;
    let (op, size) = rest.split_at_checked(3)?;
    let signed = sign == "s";
    let op = match (op, signed) {
        _ if !signed && sign != "u" => return None,
        ("add", true) => O::Sadd,
        ("add", false) => O::Uadd,
        ("sub", true) => O::Ssub,
        ("sub", false) => O::Usub,
        ("mul", true) => O::Smul,
        ("mul", false) => O::Umul,
        _ => return None,
    };
    let types = match size {
        "" => [INT, UINT],
        "l" => [LONG, ULONG],
        "ll" => [LLONG, ULLONG],
        _ => return None,
    };
    Some((op, types[usize::from(!signed)]))
}
pub fn has_typed_overflow(name: &str) -> bool {
    typed_overflow(name).is_some()
}

impl<'a> Parser<'a> {
    // Share one limit across grammar productions: a type name can contain
    // an expression, which can contain a statement, another type name, etc.
    fn nested<T>(&mut self, parse: impl FnOnce(&mut Self) -> Res<T>) -> Res<T> {
        if self.nesting >= MAX_PARSE_FRAMES {
            fail!("parser nesting limit exceeded");
        }
        self.nesting += 1;
        let result = parse(self);
        self.nesting -= 1;
        result
    }
    fn id(&self) -> Id {
        self.tokens[self.pos].id
    }
    // Keep the original token spelling until after preprocessing: these
    // are language keywords, so #ifdef and # do not see a macro.
    fn keyword(&self, id: Id) -> &'a str {
        let s = self.p.get(id);
        if !self.c23 {
            return s;
        }
        match s {
            "bool" => "_Bool",
            "alignas" => "_Alignas",
            "alignof" => "_Alignof",
            "thread_local" => "_Thread_local",
            "typeof_unqual" => "__typeof_unqual__",
            "static_assert" => "_Static_assert",
            _ => s,
        }
    }
    fn peek(&self) -> &'a str {
        self.keyword(self.id())
    }
    fn look(&self) -> &'a str {
        self.tokens
            .get(self.pos + 1)
            .map_or("", |t| self.keyword(t.id))
    }
    fn eat(&mut self, s: &str) -> bool {
        if self.peek() == s {
            self.pos += 1;
            true
        } else {
            false
        }
    }
    fn expect(&mut self, s: &str) -> Res<()> {
        if !self.eat(s) {
            fail!("expected '{s}'");
        }
        Ok(())
    }
    fn name(&mut self) -> Res<Id> {
        let id = self.id();
        if !ident(self.peek()) {
            fail!("expected identifier");
        }
        if matches!(
            self.peek(),
            "asm"
                | "__asm__"
                | "__asm"
                | "__attribute__"
                | "__declspec"
                | "typeof"
                | "__typeof__"
                | "__extension__"
                | "__int128"
        ) {
            fail!("unsupported extension '{}'", self.peek());
        }
        self.pos += 1;
        Ok(id)
    }
    fn lookup(&self, id: Id) -> Option<Binding> {
        self.scopes
            .iter()
            .rev()
            .find_map(|s| s.names.get(&id).copied())
    }
    fn bind(&mut self, id: Id, b: Binding) -> Res<()> {
        if let Some(&old) = self.scopes.last().unwrap().names.get(&id) {
            match (old, b) {
                (Binding::EnumAlias(i, x), Binding::EnumAlias(j, y)) if (i, x) == (j, y) => {}
                (Binding::EnumAlias(i, tag), Binding::Alias(t))
                    if t.integer() && self.scopes[i].tags.get(&tag) == Some(&t) => {}
                (Binding::Alias(a), Binding::Alias(b)) if self.ts.compatible(a, b) => {}
                (Binding::Object(a, Op::Global(x)), Binding::Object(b, Op::Global(y)))
                    if x == y && self.ts.compatible(a, b) =>
                {
                    if let Kind::Func(i) = self.ts.kind(b)
                        && self.ts.protos[i as usize].unspecified
                    {
                        return Ok(());
                    }
                }
                _ => fail!("conflicting declaration of '{}'", self.p.get(id)),
            }
        }
        self.scopes.last_mut().unwrap().names.insert(id, b);
        Ok(())
    }
    fn starts_type(&self) -> bool {
        self.bracket_attributes()
            || matches!(
                self.peek(),
                "void"
                    | "_Atomic"
                    | "_Thread_local"
                    | "__thread"
                    | "_Float16"
                    | "__float128"
                    | "_Complex"
                    | "__complex__"
                    | "__complex"
                    | "__int128"
                    | "__uint128_t"
                    | "__int128_t"
                    | "_Bool"
                    | "char"
                    | "short"
                    | "int"
                    | "long"
                    | "signed"
                    | "unsigned"
                    | "float"
                    | "double"
                    | "enum"
                    | "struct"
                    | "union"
                    | "const"
                    | "volatile"
                    | "restrict"
                    | "static"
                    | "extern"
                    | "inline"
                    | "typedef"
                    | "auto"
                    | "register"
                    | "__attribute__"
                    | "__attribute"
                    | "__typeof__"
                    | "typeof"
                    | "__typeof"
                    | "__typeof_unqual__"
                    | "__auto_type"
                    | "_Alignas"
                    | "_Noreturn"
            )
            || matches!(
                self.lookup(self.id()),
                Some(Binding::Alias(_) | Binding::EnumAlias(..))
            )
    }
    fn quals(&mut self) -> u32 {
        let mut q = 0;
        loop {
            match self.peek() {
                "const" => q |= CONST,
                "volatile" => q |= VOL,
                "restrict" => q |= RESTRICT,
                "_Atomic" if self.look() != "(" => q |= ATOMIC,
                _ => break,
            }
            self.pos += 1;
        }
        q
    }
    fn section(&mut self, symbol: Symbol, name: &str, section: Option<String>) {
        if let Some(spec) = section {
            if let Some(prior) = self.sections.get(&symbol)
                && *prior != spec
            {
                eprintln!("warning: conflicting section for '{name}': '{prior}' and '{spec}'");
                // GCC retains the first section, Darwin Clang the last.
                if !self.ts.apple {
                    return;
                }
            }
            self.sections.insert(symbol, spec);
        }
    }
    fn bracket_attributes(&self) -> bool {
        self.peek() == "[" && self.look() == "["
    }
    fn attributes(&mut self, attrs: &mut Attributes) -> Res<()> {
        loop {
            let bracket = self.bracket_attributes();
            if bracket {
                self.pos += 2;
            } else if self.eat("__attribute__") || self.eat("__attribute") {
                self.expect("(")?;
                self.expect("(")?;
            } else {
                return Ok(());
            }
            let close = if bracket { "]" } else { ")" };
            while !self.eat(close) {
                if self.eat(",") {
                    continue;
                }
                let scoped = bracket && self.look() == ":";
                if scoped {
                    if self.peek().trim_matches('_') != "gnu" {
                        fail!("unsupported attribute namespace");
                    }
                    self.pos += 1;
                    self.expect(":")?;
                    self.expect(":")?;
                }
                let name = match self.peek().trim_matches('_') {
                    "nodiscard" if bracket && !scoped => "warn_unused_result",
                    "maybe_unused" if bracket && !scoped => "unused",
                    name => name,
                };
                self.name()?;
                match name {
                    "visibility" | "alias" | "section" => {
                        self.expect("(")?;
                        let mut parentheses = 1;
                        while self.eat("(") {
                            parentheses += 1;
                        }
                        let mut bytes = self.string()?;
                        bytes.pop();
                        let value =
                            String::from_utf8(bytes).map_err(|_| "invalid attribute string")?;
                        for _ in 0..parentheses {
                            self.expect(")")?;
                        }
                        if name == "section" {
                            if value.is_empty() || value.contains('\0') {
                                fail!("invalid section name");
                            }
                            if self.ts.apple {
                                let mut fields = value.split(',').map(str::trim);
                                for _ in 0..2 {
                                    if fields.next().is_none_or(|s| s.is_empty() || s.len() > 16) {
                                        fail!(
                                            "Mach-O section requires segment,section (1 to 16 bytes each)"
                                        );
                                    }
                                }
                            }
                            if attrs.section.as_ref().is_some_and(|s| *s != value) {
                                fail!("conflicting section attributes");
                            }
                            attrs.section = Some(value);
                        } else if name == "alias" {
                            attrs.alias = Some(value);
                        } else {
                            attrs.link.visibility = Some(match value.as_str() {
                                "hidden" | "internal" => Visibility::Hidden,
                                "default" => Visibility::Default,
                                "protected" if self.ts.apple => {
                                    eprintln!(
                                        "warning: no protected visibility on this target, using the default one"
                                    );
                                    Visibility::Default
                                }
                                "protected" => Visibility::Protected,
                                _ => fail!("unsupported visibility '{value}'"),
                            });
                        }
                    }
                    "cleanup" => {
                        self.expect("(")?;
                        attrs.cleanup = Some(self.name()?);
                        self.expect(")")?;
                    }
                    "constructor" | "destructor" => {
                        let mut priority = u16::MAX;
                        if self.eat("(") && !self.eat(")") {
                            priority = u16::try_from(self.const_expr()?)
                                .map_err(|_| format!("{name} priority not in 0 to 65535"))?;
                            self.expect(")")?;
                        }
                        if name == "constructor" {
                            attrs.constructor = Some(priority);
                        } else {
                            attrs.destructor = Some(priority);
                        }
                    }
                    "transparent_union" => attrs.transparent = true,
                    "used" => attrs.used = true,
                    "noinline" => attrs.noinline = true,
                    "always_inline" => attrs.always_inline = true,
                    "returns_twice" => attrs.returns_twice = true,
                    // A hint: only the declaration of a function reads it.
                    "noreturn" => attrs.noreturn = true,
                    "gnu_inline" => attrs.gnu_inline = true,
                    "weak" | "weak_import" => attrs.link.weak = true,
                    "packed" => attrs.packed = true,
                    "vector_size" => {
                        self.expect("(")?;
                        let n = self.const_expr()?;
                        self.expect(")")?;
                        attrs.vector = u32::try_from(n)
                            .ok()
                            .filter(|&n| n != 0)
                            .ok_or("invalid vector size")?;
                    }
                    "target" if self.ts.apple => {
                        self.expect("(")?;
                        let name = self.string()?;
                        if !matches!(&name[..], b"crc\0" | b"+crc\0") {
                            fail!("unsupported ARM target");
                        }
                        self.expect(")")?;
                        // CRC is already enabled on all supported Apple CPUs.
                        attrs.target = Some(Features::default());
                    }
                    "target" if self.ts.x86 => {
                        self.expect("(")?;
                        while !self.eat(")") {
                            let mut list = self.string()?;
                            list.pop();
                            let list =
                                String::from_utf8(list).map_err(|_| "invalid target options")?;
                            let more = Features::parse(&list)?;
                            attrs.target = Some(attrs.target.unwrap_or_default().with(more));
                            if self.peek() != ")" {
                                self.expect(",")?;
                            }
                        }
                    }
                    "mode" => {
                        self.expect("(")?;
                        let mode = self.peek().trim_matches('_');
                        let known = ["QI", "HI", "SI", "DI", "word", "TC"];
                        attrs.mode = known
                            .into_iter()
                            .find(|&m| m == mode)
                            .ok_or("unsupported machine mode")?;
                        self.pos += 1;
                        self.expect(")")?;
                    }
                    "aligned" => {
                        let n = if self.eat("(") && !self.eat(")") {
                            let n = self.const_expr()?;
                            self.expect(")")?;
                            n
                        } else {
                            16
                        };
                        if n == 0 {
                            fail!("invalid aligned attribute");
                        }
                        attrs.align = attrs.align.max(alignment(n)?);
                    }
                    // Only hints and diagnostics that don't affect layout,
                    // calling convention or execution can be skipped.
                    "optimize" => {
                        // These options only choose what to spend time on.
                        // Without optimization is another matter: a program
                        // asks for it to keep stores that nothing reads.
                        self.expect("(")?;
                        while !self.eat(")") {
                            if self.peek().starts_with('"') {
                                let mut list = self.string()?;
                                list.pop();
                                let known = |s: &[u8]| {
                                    let s = s.strip_prefix(b"-f").unwrap_or(s);
                                    let s = s.strip_prefix(b"no-").unwrap_or(s);
                                    matches!(
                                        s.strip_prefix(b"-").unwrap_or(s),
                                        b"O1"
                                            | b"O2"
                                            | b"O3"
                                            | b"Os"
                                            | b"O"
                                            | b"tree-vectorize"
                                            | b"tree-slp-vectorize"
                                            | b"unroll-loops"
                                            | b"unroll-all-loops"
                                    )
                                };
                                if let Some(s) = list.split(|&c| c == b',').find(|s| !known(s)) {
                                    let s = String::from_utf8_lossy(s);
                                    fail!("unsupported attribute 'optimize' with option '{s}'");
                                }
                            } else if self.const_expr()? == 0 {
                                fail!("unsupported attribute 'optimize' with option '0'");
                            }
                            if self.peek() != ")" {
                                self.expect(",")?;
                            }
                        }
                    }
                    _ if attribute_hint(name) || name == "availability" => {
                        if !self.eat("(") {
                            continue;
                        }
                        let mut d = 1;
                        while d > 0 {
                            match self.peek() {
                                "" => fail!("unterminated attribute"),
                                "(" => d += 1,
                                ")" => d -= 1,
                                _ => (),
                            }
                            self.pos += 1;
                        }
                    }
                    _ => fail!("unsupported attribute '{name}'"),
                }
            }
            self.expect(close)?;
        }
    }
    fn spec(&mut self) -> Res<(Ty, Storage)> {
        self.nested(Self::spec_inner)
    }
    fn spec_inner(&mut self) -> Res<(Ty, Storage)> {
        let mut storage = Storage::default();
        let (mut q, mut signed, mut unsigned, mut shorts, mut longs) = (0, false, false, 0, 0);
        let (mut base, mut complex) = (None, false);
        loop {
            q |= self.quals();
            if self.bracket_attributes() {
                self.attributes(&mut storage.attrs)?;
                continue;
            }
            match self.peek() {
                "__attribute__" | "__attribute" => {
                    self.attributes(&mut storage.attrs)?;
                    continue;
                }
                "_Atomic" if base.is_none() && self.look() == "(" => {
                    self.pos += 2;
                    let t = self.type_name()?;
                    self.expect(")")?;
                    if t != t.plain() {
                        fail!("unsupported atomic type");
                    }
                    base = Some(self.ts.qualified(t, ATOMIC)?);
                    continue;
                }
                "_Alignas" => {
                    self.pos += 1;
                    self.expect("(")?;
                    let a = if self.starts_type() {
                        let t = self.type_name()?;
                        self.ts.align(t)
                    } else {
                        alignment(self.const_expr()?)?
                    };
                    self.expect(")")?;
                    storage.attrs.align = storage.attrs.align.max(a);
                    storage.attrs.standard_align = true;
                    continue;
                }
                "typeof" | "__typeof" | "__typeof__" | "__typeof_unqual__" if base.is_none() => {
                    let unqual = self.peek() == "__typeof_unqual__";
                    self.pos += 1;
                    self.expect("(")?;
                    base = Some(if self.starts_type() {
                        self.type_name()?
                    } else {
                        let e = self.expr(1)?;
                        self.body.ty(e)
                    });
                    if unqual {
                        base = base.map(Ty::plain);
                    }
                    self.expect(")")?;
                    continue;
                }
                "typedef" => storage.alias = true,
                "extern" => storage.external = true,
                "static" => storage.local = true,
                "__thread" | "_Thread_local" => storage.thread = true,
                "inline" => storage.inline = true,
                "__auto_type" => storage.infer = true,
                "auto" if self.c23 => storage.infer = true,
                "register" | "auto" => {}
                "_Noreturn" => storage.attrs.noreturn = true,
                "_Complex" | "__complex__" | "__complex" => complex = true,
                "signed" => signed = true,
                "unsigned" => unsigned = true,
                "long" => longs += 1,
                "short" => shorts += 1,
                "struct" | "union" if base.is_none() => {
                    base = Some(self.record()?);
                    continue;
                }
                "enum" if base.is_none() => {
                    base = Some(self.enumeration(&mut storage)?);
                    continue;
                }
                s if base.is_none() => {
                    base = Some(match s {
                        "_Float16" => HALF,
                        "__float128" => FLOAT128,
                        "__int128" | "__int128_t" => I128,
                        "__uint128_t" => U128,
                        "char" => self.ts.char_ty,
                        "int" => INT,
                        "_Bool" => BOOL,
                        "void" => VOID,
                        "float" => FLOAT,
                        "double" => DOUBLE,
                        _ if !signed && !unsigned && shorts + longs == 0 => {
                            match self.lookup(self.id()) {
                                Some(Binding::Alias(t)) => t,
                                Some(Binding::EnumAlias(scope, tag)) => {
                                    let t = self.scopes[scope].tags[&tag];
                                    if t == VOID {
                                        if !storage.alias {
                                            fail!("incomplete enum type");
                                        }
                                        storage.enum_alias = Some((scope, tag));
                                    }
                                    t
                                }
                                _ => break,
                            }
                        }
                        _ => break,
                    });
                }
                _ => break,
            }
            self.pos += 1;
        }
        if signed && unsigned
            || shorts > 1
            || longs > 2
            || (shorts > 0 && longs > 0)
            || storage.local && storage.external
        {
            fail!("invalid declaration specifiers");
        }
        // An explicitly typed auto declaration still declares the given type.
        if base.is_some() || signed || unsigned || shorts + longs > 0 || complex {
            storage.infer = false;
        }
        let mut t = match base {
            None if storage.infer => VOID,
            Some(t) => t,
            None if complex => DOUBLE,
            None if signed || unsigned || longs + shorts > 0 => INT,
            _ => fail!("expected C type specifier, unsupported syntax"),
        };
        if t == DOUBLE && longs == 1 && shorts == 0 {
            t = if self.ts.ld64 { LDOUBLE64 } else { EXTENDED };
            longs = 0;
        }
        if complex {
            t = t.complex().ok_or("unsupported complex type")?;
        }
        if longs + shorts > 0 && t != INT {
            fail!("unsupported type width (including long double)");
        }
        if shorts > 0 {
            t = I16;
        } else if longs > 0 {
            t = if longs == 2 { LLONG } else { LONG };
        }
        if signed || unsigned {
            t = match (t, unsigned) {
                (I8 | U8 | SCHAR_PLAIN | UCHAR_PLAIN, true) => U8,
                (I8 | U8 | SCHAR_PLAIN | UCHAR_PLAIN, false) => I8,
                (INT, true) => UINT,
                (LONG, true) => ULONG,
                (LLONG, true) => ULLONG,
                (I128, true) => U128,
                (I16, true) => U16,
                (INT | I16 | LONG | LLONG | I128, false) => t,
                _ => fail!("invalid signedness"),
            };
        }
        Ok((self.ts.qualified(t, q)?, storage))
    }
    fn enumeration(&mut self, storage: &mut Storage) -> Res<Ty> {
        self.expect("enum")?;
        let mut attrs = Attributes::default();
        self.attributes(&mut attrs)?;
        let tag = if ident(self.peek()) {
            Some(self.name()?)
        } else {
            None
        };
        // The colon after an enum tag may instead introduce a generic
        // association or a bit-field width.
        let fixed = if self.peek() == ":" && {
            self.pos += 1;
            let is_type = self.starts_type();
            self.pos -= 1;
            is_type
        } {
            self.pos += 1;
            let (ty, storage) = self.spec()?;
            storage.attrs.check(AttrSite::TypeName, self.ts.apple)?;
            if !ty.integer() {
                fail!("invalid enum representation");
            }
            Some(ty)
        } else {
            None
        };
        if !self.eat("{") {
            if let Some(id) = tag.filter(|_| self.ts.apple && (attrs.packed || attrs.align != 0)) {
                let scope = self.scopes.last_mut().unwrap();
                if !scope.tags.get(&id).is_some_and(|t| t.integer()) {
                    // Clang gives them to a definition in the same scope.
                    scope.layouts.insert(id, None);
                    (attrs.packed, attrs.align) = (false, 0);
                }
            }
            attrs.check(AttrSite::Tag, self.ts.apple)?;
            if let Some(t) = fixed {
                return Ok(t);
            }
            let id = tag.ok_or("expected enum tag")?;
            // Reserve the tag in its declaring scope. VOID stands for an
            // enum whose representation is unknown until its definition.
            let scope = self
                .scopes
                .iter()
                .rposition(|s| s.tags.contains_key(&id))
                .unwrap_or(self.scopes.len() - 1);
            let t = *self.scopes[scope].tags.entry(id).or_insert(VOID);
            if t.integer() {
                return Ok(t);
            }
            if t != VOID {
                fail!("conflicting enum tag");
            }
            if storage.alias || self.peek() == ";" {
                storage.enum_alias = Some((scope, id));
                return Ok(VOID);
            }
            fail!("unknown enum");
        }
        let layouts = &mut self.scopes.last_mut().unwrap().layouts;
        if tag.is_some_and(|id| layouts.remove(&id).is_some()) {
            fail!("unsupported definition of an enum with attributes on a tag before it");
        }
        let (mut min, mut max) = (0, 0);
        let mut v = 0;
        while !self.eat("}") {
            let name = self.name()?;
            let mut item = Attributes::default();
            self.attributes(&mut item)?;
            item.check(AttrSite::Enumerator, self.ts.apple)?;
            if self.eat("=") {
                v = self.const_expr()?;
            }
            if i32::try_from(v).is_err() && u32::try_from(v).is_err() {
                fail!("enum value outside int range");
            }
            min = min.min(v);
            max = max.max(v);
            self.bind(name, Binding::Enum(v))?;
            v += 1;
            if !self.eat(",") {
                self.expect("}")?;
                break;
            }
        }
        self.attributes(&mut attrs)?;
        attrs.check(AttrSite::Enum, self.ts.apple)?;
        let underlying = if let Some(t) = fixed {
            if attrs.packed {
                fail!("unsupported packed attribute on fixed-width enum");
            }
            t
        } else if attrs.packed {
            let candidates = if min < 0 {
                [I8, I16, INT, LONG]
            } else {
                [U8, U16, UINT, ULONG]
            };
            candidates
                .into_iter()
                .find(|t| t.truncate(min) == min && t.truncate(max) == max)
                .unwrap()
        } else if min < 0 {
            INT
        } else {
            UINT
        };
        let mut underlying = self.ts.enumeration(underlying);
        if self.ts.apple {
            underlying = underlying.aligned(attrs.align);
        }
        if let Some(id) = tag
            && self
                .scopes
                .last_mut()
                .unwrap()
                .tags
                .insert(id, underlying)
                .is_some_and(|old| old != VOID)
        {
            fail!("conflicting enum tag");
        }
        Ok(underlying)
    }
    fn record(&mut self) -> Res<Ty> {
        let union = self.eat("union");
        if !union {
            self.expect("struct")?;
        }
        let mut attrs = Attributes::default();
        self.attributes(&mut attrs)?;
        let tag = if ident(self.peek()) {
            Some(self.name()?)
        } else {
            None
        };
        let def = self.eat("{");
        let known = tag.and_then(|id| {
            if def {
                self.scopes.last()?.tags.get(&id).copied()
            } else {
                self.scopes
                    .iter()
                    .rev()
                    .find_map(|s| s.tags.get(&id).copied())
            }
        });
        let t = if let Some(t) = known {
            t
        } else {
            let i = self.ts.records.len() as u32;
            self.ts.records.push(Record {
                depth: 0,
                sysv: Default::default(),
                homogeneous: Default::default(),
                has_unnamed_bits: false,
                layout_only: false,
                anonymous: vec![],
                fields: vec![],
                names: Map::default(),
                union,
                member_align: 1,
                size: 0,
                align: 1,
            });
            let t = self.ts.add(Kind::Record(i));
            if let Some(id) = tag {
                self.scopes.last_mut().unwrap().tags.insert(id, t);
            } else if !def {
                fail!("expected record name");
            }
            t
        };
        let Kind::Record(idx) = self.ts.kind(t) else {
            fail!("conflicting tag");
        };
        let rec = &self.ts.records[idx as usize];
        if rec.union != union || (def && rec.depth != 0) {
            fail!("conflicting record definition");
        }
        let scope = self.scopes.last_mut().unwrap();
        // As Clang on Darwin, the definition in the same scope gets the
        // layout that the tags before it ask for. GCC ignores it.
        if !def {
            let id = tag.ok_or("expected record name")?;
            let defined = rec.depth != 0 && scope.tags.get(&id) == Some(&t);
            if self.ts.apple && !defined && (attrs.packed || attrs.align != 0) {
                let layout = scope.layouts.entry(id).or_insert(Some((false, 0)));
                if let Some((packed, align)) = layout {
                    *packed |= attrs.packed;
                    *align = attrs.align.max(*align);
                }
                (attrs.packed, attrs.align) = (false, 0);
            }
            attrs.check(AttrSite::Tag, self.ts.apple)?;
            return Ok(t);
        }
        if let Some(layout) = tag.and_then(|id| scope.layouts.remove(&id)) {
            let (packed, align) = layout
                .ok_or("unsupported definition of a record with attributes in the parameters")?;
            attrs.packed |= packed;
            attrs.align = attrs.align.max(align);
        }
        let mut fields = vec![];
        let mut names = Map::default();
        let mut anonymous = vec![];
        // Trailing record attributes apply to every member, including
        // unnamed bit-fields. Delay layout until the closing brace.
        let mut members = vec![];
        while !self.eat("}") {
            if self.peek() == "_Static_assert" {
                self.declaration()?;
                continue;
            }
            let (base, storage) = self.spec()?;
            loop {
                let mut member = storage.attrs.clone();
                // Only an anonymous record or an unnamed bit-field can omit
                // the member declarator. In int (T), T names the member even
                // if a typedef with the same spelling is visible.
                let (name, ty) = if matches!(self.peek(), ":" | ";") {
                    (0, base)
                } else {
                    self.declarator(base, false, &mut member)?
                };
                self.attributes(&mut member)?;
                let width = if self.eat(":") {
                    let width = self.const_expr()?;
                    self.attributes(&mut member)?;
                    Some(width)
                } else {
                    None
                };
                member.check(AttrSite::Member, self.ts.apple)?;
                let ty = member.mode(&mut self.ts, ty)?;
                // A complete GNU union of zero-length arrays has zero
                // size but still contributes alignment to its parent.
                if !self.ts.complete_object(ty) && !matches!(self.ts.kind(ty), Kind::Array(_, None))
                {
                    fail!("incomplete record member");
                }
                let width = if let Some(width) = width {
                    if !ty.integer() || ty.wide() || ty.0 & (VOL | ATOMIC) != 0 {
                        fail!("invalid or volatile bit-field type");
                    }
                    if width < 0
                        || width > i64::from(self.ts.size(ty) * 8)
                        || (ty.plain() == BOOL && width > 1)
                        || (width == 0 && name != 0)
                    {
                        fail!("invalid bit-field width");
                    }
                    Some(width as u8)
                } else {
                    None
                };
                members.push((name, ty, width, member.align, member.packed));
                if !self.eat(",") {
                    break;
                }
            }
            self.expect(";")?;
        }
        self.attributes(&mut attrs)?;
        attrs.check(AttrSite::Record, self.ts.apple)?;
        let mut bit_cursor = 0u64;
        let mut has_unnamed_bits = false;
        let (mut size, mut align) = (0u32, 1u32);
        // A chain of separately declared records has shallow syntax
        // but recursive layout and ABI walks. Count by-value edges only.
        let mut depth = 1;
        for (name, ty, width, explicit, packed) in members {
            let mut elem = ty;
            let mut layers = 1;
            while let Kind::Array(t, _) = self.ts.kind(elem) {
                layers += 1;
                elem = t;
            }
            depth = depth.max(layers + self.ts.record(elem).map_or(0, |r| r.depth));
            if depth > MAX_TYPE_DEPTH {
                fail!("record nesting limit exceeded");
            }
            let natural = self.ts.align(ty);
            let packed = packed || attrs.packed;
            // With a packing pragma, a bit-field contributes its capped
            // natural alignment even when packed. Its bits still pack tightly.
            let a = if packed && (width.is_none() || self.pack == u32::MAX) {
                1
            } else {
                natural
            }
            .max(explicit)
            .min(self.pack);
            if name != 0 && names.insert(name, fields.len() as u32).is_some() {
                fail!("duplicate record member");
            }
            if let Some(width) = width {
                if union {
                    bit_cursor = 0;
                }
                let unit = u64::from(self.ts.size(ty)) * 8;
                // A zero-width separator still advances to the declared
                // type boundary. Packing allows a nonempty field to cross it.
                if width == 0 {
                    bit_cursor = bit_cursor.next_multiple_of(u64::from(natural) * 8);
                } else {
                    has_unnamed_bits |= name == 0;
                    if explicit != 0 {
                        bit_cursor =
                            bit_cursor.next_multiple_of(u64::from(explicit.min(self.pack)) * 8);
                    }
                    if !packed
                        && self.pack == u32::MAX
                        && bit_cursor % unit + u64::from(width) > unit
                    {
                        bit_cursor = bit_cursor.next_multiple_of(unit);
                    }
                }
                let offset = (bit_cursor / 8) as u32;
                let bits = Bits {
                    shift: (bit_cursor % 8) as u8,
                    width,
                    signed: ty.signed(),
                };
                bit_cursor += u64::from(width);
                size = size.max(bit_cursor.div_ceil(8) as u32);
                // AAPCS64 includes unnamed bit-fields in record alignment.
                if name != 0 || (!self.ts.x86 && !self.ts.apple) {
                    align = align.max(if width == 0 { natural } else { a });
                }
                if name != 0 {
                    // Preserve _Bool until assignment conversion. Other
                    // small fields have their promoted expression type.
                    let ty = if width <= 32 && ty.plain() != BOOL {
                        (if width == 32 && !ty.signed() {
                            UINT
                        } else {
                            INT
                        })
                        .qual(ty.0 & CONST)
                    } else {
                        ty
                    };
                    fields.push(Field {
                        align: a,
                        ty,
                        offset,
                        bits: Some(bits),
                    });
                }
            } else {
                align = align.max(a);
                if name == 0 {
                    anonymous.push(fields.len() as u32);
                    let nested = self
                        .ts
                        .record(ty)
                        .ok_or("unnamed member requires a struct or union")?;
                    for &key in nested.names.keys() {
                        if names.insert(key, fields.len() as u32).is_some() {
                            fail!("duplicate anonymous member");
                        }
                    }
                }
                let offset = if union { 0 } else { size.next_multiple_of(a) };
                size = size.max(
                    offset
                        .checked_add(self.ts.size(ty))
                        .filter(|&v| v < i32::MAX as u32)
                        .ok_or("record too large")?,
                );
                bit_cursor = u64::from(size) * 8;
                fields.push(Field {
                    align: a,
                    ty,
                    offset,
                    bits: None,
                });
            }
        }
        let member_align = align;
        align = align.max(attrs.align);
        let layout_only = fields.iter().any(|f| self.ts.layout_only(f.ty));
        self.ts.records[idx as usize] = Record {
            depth,
            sysv: Default::default(),
            homogeneous: Default::default(),
            has_unnamed_bits,
            layout_only,
            fields,
            anonymous,
            names,
            union,
            member_align,
            align,
            size: size.next_multiple_of(align),
        };
        if attrs.transparent {
            self.transparent_union(t);
        }
        Ok(t)
    }
    fn transparent_union(&mut self, t: Ty) {
        if let Some(why) = self.ts.opaque_union(t) {
            eprintln!("warning: ignoring attribute 'transparent_union': {why}");
        } else {
            self.ts.transparent.insert(t.plain());
        }
    }
    // The member of a transparent union that an argument initializes. GCC
    // prefers one of the type of the argument, and converts it only to a
    // pointer. Clang takes the first one that it can be assigned to.
    fn transparent_member(&self, union: Ty, e: E) -> Option<Ty> {
        let fields = &self.ts.record(union)?.fields;
        let members = || fields.iter().filter(|f| f.bits.is_none()).map(|f| f.ty);
        let given = self.ts.decay(self.body.ty(e));
        let assigns = |t: &Ty| self.check_assign(*t, e).is_ok();
        let gcc =
            |t: &Ty| self.ts.compatible(*t, given) || self.ts.base(*t).is_some() && assigns(t);
        let exact = members().find(gcc).filter(|_| !self.ts.apple);
        exact.or_else(|| members().find(assigns))
    }
    fn derived(
        &mut self,
        abstract_ok: bool,
        attrs: &mut Attributes,
        d: &mut SmallVec<[Derive; 4]>,
    ) -> Res<Id> {
        self.nested(|p| p.derived_inner(abstract_ok, attrs, d))
    }
    fn derived_inner(
        &mut self,
        abstract_ok: bool,
        attrs: &mut Attributes,
        d: &mut SmallVec<[Derive; 4]>,
    ) -> Res<Id> {
        // Inside the declarator, `noreturn` is about the type at that place:
        // in `void (__attribute__((noreturn)) *f(int))(int)`, the function
        // that f returns a pointer to. Taken for f, it would drop the code
        // after each call. Ignoring it only costs an optimization.
        let noreturn = attrs.noreturn;
        let mut ptrs = SmallVec::<[u32; 4]>::new();
        while self.eat("*") {
            let mut q = self.quals();
            while matches!(self.peek(), "__attribute__" | "__attribute") {
                self.attributes(attrs)?;
                q |= self.quals();
            }
            ptrs.push(q);
        }
        let name = if self.eat("(") {
            // In an abstract declarator, () or a parameter type list
            // starts a function suffix, even when the type is a typedef.
            let start = self.pos;
            // Attributes may prefix a nested declarator or the first
            // parameter type. Only commit them after disambiguating.
            let mut nested = None;
            if matches!(self.peek(), "__attribute__" | "__attribute") {
                let mut a = attrs.clone();
                self.attributes(&mut a)?;
                nested = Some(a);
            }
            if abstract_ok && (self.peek() == ")" || self.starts_type()) {
                self.pos = start - 1;
                0
            } else {
                if let Some(a) = nested {
                    *attrs = a;
                }
                let name = self.derived(abstract_ok, attrs, d)?;
                self.attributes(attrs)?;
                self.expect(")")?;
                name
            }
        } else if ident(self.peek()) || !abstract_ok {
            self.name()?
        } else {
            0
        };
        loop {
            if self.eat("[") {
                self.eat("static");
                self.quals();
                let n = if self.eat("]") {
                    None
                } else {
                    let bound = self.expr(2)?;
                    self.expect("]")?;
                    match self.required_integer(bound) {
                        Ok(n) if (0..=i32::MAX as i64).contains(&n) => Some(n as u32),
                        Ok(_) => fail!("invalid array length"),
                        Err(_)
                            if self.current.is_some()
                                && !abstract_ok
                                && d.is_empty()
                                && self.body.ty(bound).integer()
                                && attrs.bound.is_none() =>
                        {
                            attrs.bound = Some(bound);
                            None
                        }
                        Err(e) => fail!("array bound must be constant: {e}"),
                    }
                };
                d.push(Derive::Array(n));
            } else if self.eat("(") {
                let mut params = vec![];
                let mut var = false;
                let unspecified = self.peek() == ")";
                let outside = std::mem::take(&mut self.scopes.last_mut().unwrap().layouts);
                if self.peek() == "void" && self.look() == ")" {
                    self.pos += 2;
                } else if !self.eat(")") {
                    loop {
                        if self.eat("...") {
                            var = true;
                            self.expect(")")?;
                            break;
                        }
                        let (base, mut storage) = self.spec()?;
                        let (id, ty) = self.declarator(base, true, &mut storage.attrs)?;
                        self.attributes(&mut storage.attrs)?;
                        storage.attrs.check(AttrSite::Parameter, self.ts.apple)?;
                        let ty = storage.attrs.mode(&mut self.ts, ty)?;
                        if ty == VOID {
                            fail!("parameter of void type");
                        }
                        let adjusted =
                            if matches!(self.ts.kind(ty), Kind::Array(..) | Kind::Func(_)) {
                                self.ts.decay(ty)
                            } else {
                                ty
                            };
                        params.push((id, adjusted));
                        if self.eat(")") {
                            break;
                        }
                        self.expect(",")?;
                    }
                }
                // These tags belong to the body, if there is one.
                let scope = self.scopes.last_mut().unwrap();
                let inside = std::mem::replace(&mut scope.layouts, outside);
                self.parameter_tags.extend(inside.into_keys());
                d.push(Derive::Function(params, var, unspecified));
            } else {
                break;
            }
        }
        d.extend(ptrs.into_iter().rev().map(Derive::Pointer));
        attrs.noreturn = noreturn;
        Ok(name)
    }
    fn declarator(
        &mut self,
        mut t: Ty,
        abstract_ok: bool,
        attrs: &mut Attributes,
    ) -> Res<(Id, Ty)> {
        let mut derived = SmallVec::new();
        let name = self.derived(abstract_ok, attrs, &mut derived)?;
        // Include pointer and array layers inherited through typedefs.
        // Later size, qualification and compatibility checks recurse on them.
        let mut layers = derived.len();
        let mut base = t;
        while let Some(inner) = self.ts.base(base) {
            layers += 1;
            base = inner;
        }
        if layers > MAX_TYPE_DEPTH {
            fail!("declarator nesting limit exceeded");
        }
        for k in derived.into_iter().rev() {
            t = match k {
                Derive::Pointer(q) => self.ts.ptr(t).qual(q),
                Derive::Array(n) => self.ts.array(t, n)?,
                Derive::Function(params, var, unspecified) => {
                    if matches!(self.ts.kind(t), Kind::Array(..) | Kind::Func(_)) {
                        fail!("invalid function result");
                    }
                    let i = self.ts.protos.len() as u32;
                    self.ts.protos.push(Prototype {
                        ret: t.plain(),
                        params,
                        var,
                        unspecified,
                    });
                    let t = self.ts.add(Kind::Func(i));
                    self.ts.ptr(t);
                    t
                }
            };
        }
        Ok((name, t))
    }
    fn type_name(&mut self) -> Res<Ty> {
        let (t, mut storage) = self.spec()?;
        let (n, t) = self.declarator(t, true, &mut storage.attrs)?;
        storage.attrs.check(AttrSite::TypeName, self.ts.apple)?;
        if n != 0 {
            fail!("unexpected identifier in type name");
        }
        let t = storage.attrs.mode(&mut self.ts, t)?;
        // Checked above: Clang ignores it.
        Ok(if self.ts.apple {
            t
        } else {
            t.aligned(storage.attrs.align)
        })
    }
    fn local(&mut self, name: Id, ty: Ty) -> Res<u32> {
        let id = self.body.locals.len() as u32;
        self.body.locals.push(Local {
            align: 0,
            ty,
            memory: self.ts.aggregate(ty) || ty.0 & (VOL | ATOMIC) != 0,
        });
        // Unnamed definition parameters still occupy their ABI positions.
        if name != 0 {
            self.bind(name, Binding::Object(ty, Op::Local(id)))?;
        }
        Ok(id)
    }
    fn declaration(&mut self) -> Res<S> {
        if let Some(action) = self.peek().strip_prefix("#pragma GCC visibility ") {
            let visibility = match action {
                "push(hidden)" | "push(internal)" => Some(Visibility::Hidden),
                "push(default)" => Some(Visibility::Default),
                "push(protected)" if self.ts.apple => Some(Visibility::Default),
                "push(protected)" => Some(Visibility::Protected),
                "pop" => None,
                _ => fail!("invalid #pragma GCC visibility"),
            };
            if let Some(vis) = visibility {
                self.visibility_stack.push(vis);
            } else {
                self.visibility_stack
                    .pop()
                    .ok_or("unmatched #pragma GCC visibility pop")?;
            }
            self.pos += 1;
            return Ok(NONE);
        }
        if self.eat("__forge_target") {
            if self.current.is_some() {
                fail!("#pragma GCC target inside a function");
            }
            let bits = self.peek().parse().map_err(|_| "invalid target options")?;
            self.pos += 1;
            self.features = Features::from_bits(bits);
            return Ok(NONE);
        }
        if self.eat("__forge_pack") {
            self.expect("(")?;
            if self.eat("pop") {
                self.pack = self.packs.pop().ok_or("unmatched pack(pop)")?;
            } else {
                if self.eat("push") {
                    self.packs.push(self.pack);
                    if self.eat(")") {
                        return Ok(NONE);
                    }
                    self.expect(",")?;
                }
                self.pack = if self.peek() == ")" {
                    u32::MAX
                } else {
                    match alignment(self.const_expr()?)? {
                        0 => u32::MAX,
                        n => n,
                    }
                };
            }
            self.expect(")")?;
            return Ok(NONE);
        }
        if self.eat("_Static_assert") {
            self.expect("(")?;
            let n = self.const_expr()?;
            if self.eat(",") {
                if !self.peek().starts_with('"') {
                    fail!("expected assertion message");
                }
                if n == 0 {
                    fail!("static assertion failed: {}", self.peek());
                }
                self.string()?;
            } else if n == 0 {
                fail!("static assertion failed");
            }
            self.expect(")")?;
            self.expect(";")?;
            return Ok(NONE);
        }
        let (base, st) = self.spec()?;
        if self.eat(";") {
            st.attrs.check(AttrSite::EmptyDeclaration, self.ts.apple)?;
            return Ok(NONE);
        }
        let mut ops = vec![];
        loop {
            let mut attrs = st.attrs.clone();
            self.attributes(&mut attrs)?;
            let file = self.tokens[self.pos].file;
            let (name, mut t) = self.declarator(base, false, &mut attrs)?;
            let symbol;
            let asm_label = self.eat("__asm__") || self.eat("__asm");
            let text = if asm_label {
                self.expect("(")?;
                let mut bytes = self.string()?;
                bytes.pop();
                self.expect(")")?;
                symbol = String::from_utf8(bytes).map_err(|_| "invalid assembly label")?;
                if self.ts.apple {
                    symbol
                        .strip_prefix('_')
                        .ok_or("asm label requires a leading underscore on Darwin")?
                } else {
                    &symbol
                }
            } else {
                self.p.get(name)
            };
            self.attributes(&mut attrs)?;
            // The initializer of an inferred object precedes its binding.
            // Retain its expression tree instead of parsing side effects twice.
            let inferred = if st.infer {
                if t.plain() != VOID || st.alias || st.external || st.inline || self.peek() != "=" {
                    fail!("inferred declaration requires an initialized identifier");
                }
                self.pos += 1;
                let expr = self.expr(2)?;
                if self.peek() == "," {
                    fail!("multiple inferred declarators");
                }
                let ty = self.ts.decay(self.body.ty(expr));
                if !self.ts.complete_object(ty) {
                    fail!("cannot infer an incomplete type");
                }
                t = self
                    .ts
                    .qualified(ty, t.0 & (CONST | VOL | RESTRICT | ATOMIC))?;
                let init = self.body.inits.len() as u32;
                self.body.inits.push(vec![Init {
                    off: 0,
                    ty: t,
                    expr,
                    bits: None,
                }]);
                Some(init)
            } else {
                None
            };
            let automatic = self.current.is_some() && !st.local && !st.external;
            let site = if attrs.alias.is_some() {
                AttrSite::Alias
            } else if st.alias {
                AttrSite::Typedef
            } else if matches!(self.ts.kind(t), Kind::Func(_)) {
                AttrSite::Function
            } else if automatic {
                AttrSite::Local
            } else {
                AttrSite::Object
            };
            attrs.check(site, self.ts.apple)?;
            t = attrs.mode(&mut self.ts, t)?;
            if !st.local && !st.alias && !automatic && attrs.link.visibility.is_none() {
                attrs.link.visibility = self.visibility_stack.last().copied();
            }
            attrs.link.internal = st.local;
            if st.thread
                && (st.alias
                    || automatic
                    || matches!(self.ts.kind(t), Kind::Func(_))
                    || attrs.section.is_some())
            {
                fail!("invalid thread-local declaration");
            }
            if let Some(target) = attrs.alias {
                if st.alias || self.current.is_some() {
                    fail!("alias requires a declaration at file scope");
                }
                let (sym, linkage) = if let Kind::Func(proto) = self.ts.kind(t) {
                    if self.ts.incomplete_signature(proto) {
                        fail!("incomplete record in function signature");
                    }
                    let sig = abi::call_plan(&self.ts, proto)?.sig;
                    let id = self.m.declare_func(text, sig, Linkage::Import);
                    (Symbol::Func(id), self.m.decls.func(id).linkage)
                } else {
                    let kind = if st.thread {
                        DataKind::ThreadLocal
                    } else {
                        DataKind::Zeroed
                    };
                    let id = self.m.declare_data(text, Linkage::Import, kind);
                    if (self.m.decls.data(id).kind == DataKind::ThreadLocal) != st.thread {
                        fail!("conflicting thread-local declarations");
                    }
                    if st.thread {
                        self.ts.thread_local.insert(id);
                    }
                    (Symbol::Data(id), self.m.decls.data(id).linkage)
                };
                let site = self.tokens[self.pos];
                if linkage.is_definition() || !self.aliases.insert(sym, target, site) {
                    fail!("duplicate alias definition of '{text}'");
                }
                let merged = self.links.entry(sym).or_default();
                merged.merge(attrs.link, text);
                self.bind(name, Binding::Object(t, Op::Global(sym)))?;
            } else if let Some((scope, tag)) = st.enum_alias {
                if t != VOID || attrs.align != 0 {
                    fail!("unsupported derived type of incomplete enum");
                }
                self.bind(name, Binding::EnumAlias(scope, tag))?;
            } else if st.alias {
                if attrs.transparent {
                    let tagged = |s: &Scope| s.tags.values().any(|&u| u == t.plain());
                    self.transparent_union(t);
                    // GCC leaves the union with the tag as it is, unlike
                    // Clang. Only their registers could tell.
                    if !self.ts.apple
                        && !abi::passed_alike(&self.ts, t)
                        && self.scopes.iter().any(tagged)
                    {
                        fail!("unsupported transparent typedef of a union with a tag");
                    }
                }
                self.bind(name, Binding::Alias(t.aligned(attrs.align)))?;
            } else if let Kind::Func(proto) = self.ts.kind(t) {
                let mut def = self.peek() == "{";
                if def && self.current.is_some() {
                    fail!("nested functions are unsupported");
                }
                // One that forwards its variable arguments is only there for
                // the copies that the calls make of it.
                let gnu_inline = attrs.gnu_inline && st.inline && st.external;
                let forwards = def && gnu_inline && self.ts.protos[proto as usize].var;
                let forwarding = forwards.then(|| self.forwarding_body()).flatten();
                def &= forwarding.is_none();
                attrs.link.internal |= gnu_inline && forwarding.is_none();
                let plan = if def {
                    Some(abi::plan(&self.ts, proto)?)
                } else if self.ts.incomplete_signature(proto) {
                    None
                } else {
                    Some(abi::call_plan(&self.ts, proto)?)
                };
                let sig = plan.as_ref().map(|p| p.sig.clone()).unwrap_or_default();
                let id = self.m.declare_func(text, sig, attrs.link.linkage(def));
                if let Some(imports) = &mut self.binary64 {
                    imports.declare(id, proto, &self.ts, file);
                    if def && st.inline {
                        imports.inline.insert(id);
                    }
                }
                let symbol = Symbol::Func(id);
                let internal = self.links.get(&symbol).is_some_and(|l| l.internal);
                if (def || st.local && !internal) && self.aliases.contains(symbol) {
                    fail!("conflicting definition of alias '{text}'");
                }
                if def {
                    // GNU C forgets an extern inline definition, only there
                    // to be inlined, when it reads the actual one.
                    if self.provisional.remove(&id).is_some() {
                        self.m.bodies[id.index()] = None;
                        self.links.entry(symbol).or_default().internal = false;
                    }
                    if gnu_inline {
                        self.provisional.insert(id, name);
                    }
                    self.forget_forwarding(id);
                }
                lifetime::note(&mut self.constructors, id, attrs.constructor, def);
                lifetime::note(&mut self.destructors, id, attrs.destructor, def);
                self.section(Symbol::Func(id), text, attrs.section);
                let merged = self.links.entry(Symbol::Func(id)).or_default();
                merged.merge(attrs.link, text);
                // C99 inline supplies an external definition only if a
                // file-scope declaration is extern or lacks inline. In GNU
                // C, only extern leaves it out.
                merged.external_definition |=
                    self.current.is_none() && (!st.inline || st.external || attrs.gnu_inline);
                let decl = &mut self.m.decls.funcs[id.index()];
                // A prototype can refine an earlier import declared with ().
                if !decl.linkage.is_definition() {
                    let unspecified = self.ts.protos[proto as usize].unspecified;
                    if let Some(plan) = &plan {
                        if !unspecified {
                            self.deferred_protos.remove(&id);
                            decl.sig = plan.sig.clone();
                        }
                    } else if unspecified {
                        self.deferred_protos.entry(id).or_insert(proto);
                    } else {
                        self.deferred_protos.insert(id, proto);
                    }
                }
                if let Some(more) = attrs.target {
                    self.targets.insert(id, more);
                }
                if def {
                    let own = self.targets.get(&id).copied().unwrap_or_default();
                    self.ts.features = self.features.with(own);
                    decl.target_features = self.ts.features.target();
                    decl.explicit_target_features = self.ts.features != self.module_features;
                }
                decl.used |= attrs.used;
                decl.align = decl.align.max(attrs.align);
                decl.linkage = merged.linkage(decl.linkage.is_definition());
                if attrs.returns_twice
                    || [text, self.p.get(name)].iter().any(|s| {
                        matches!(
                            s.trim_start_matches('_'),
                            "setjmp"
                                | "sigsetjmp"
                                | "builtin_setjmp"
                                | "vfork"
                                | "getcontext"
                                | "savectx"
                        )
                    })
                {
                    self.ts.returns_twice.insert(id, text.to_owned());
                }
                if attrs.noreturn {
                    decl.noreturn = true;
                    self.ts.noreturn.insert(name);
                }
                if attrs.noinline {
                    decl.inline = forge_ir::InlineHint::Never;
                } else if attrs.always_inline && decl.inline != forge_ir::InlineHint::Never {
                    decl.inline = forge_ir::InlineHint::Always;
                }
                if text != self.p.get(name) {
                    self.renamed.push((id, name));
                } else {
                    self.unrenamed.insert(id);
                }
                if text != self.p.get(name)
                    && let Some(Binding::Object(old, Op::Global(Symbol::Func(prior)))) =
                        self.lookup(name)
                    && self.ts.compatible(old, t)
                    && !self.m.decls.func(prior).linkage.is_definition()
                {
                    self.scopes.last_mut().unwrap().names.remove(&name);
                }
                self.bind(name, Binding::Object(t, Op::Global(Symbol::Func(id))))?;
                if def {
                    self.ts.check_callable(proto)?;
                    if self.m.body(id).is_some() {
                        fail!("function redefinition");
                    }
                    let plan = plan.expect("definition requires a complete signature");
                    self.define(id, name, proto, plan, None)?;
                    return Ok(NONE);
                }
                if let Some(end) = forwarding {
                    self.forwarding_function(id, name, end);
                    return Ok(NONE);
                }
            } else {
                if t.layout_only() && !st.external {
                    fail!(
                        "object requires an unsupported scalar type (long double, 128-bit, half or complex)"
                    );
                }
                let has = inferred.is_some() || self.eat("=");
                if attrs.bound.is_none()
                    && (t.plain() == VOID || (!self.ts.complete_object(t) && !has && !st.external))
                {
                    fail!("incomplete object '{text}'");
                }
                if let Some(bound) = attrs.bound {
                    let Kind::Array(elem, None) = self.ts.kind(t) else {
                        fail!("unsupported variably modified type");
                    };
                    if !automatic || has || attrs.align != 0 || self.ts.align(elem) > 16 {
                        fail!("unsupported variable-length array declaration");
                    }
                    if attrs.cleanup.is_some() {
                        fail!("unsupported cleanup of a variable length array");
                    }
                    self.require_allocators()?;
                    let ptr = self.local(0, ULONG)?;
                    let bytes = self.local(0, ULONG)?;
                    self.bind(name, Binding::Object(t, Op::Vla(ptr, bytes)))?;
                    ops.push(
                        self.body
                            .stmt(Stmt::Vla(ptr, bytes, bound, self.ts.size(elem))),
                    );
                } else if automatic {
                    let id = self.local(name, t)?;
                    if attrs.align > 0 || self.ts.align(t) > 16 && t.lanes().is_none() {
                        let l = &mut self.body.locals[id as usize];
                        l.align = attrs.align;
                        l.memory = true;
                    }
                    if has {
                        let init = if let Some(init) = inferred {
                            init
                        } else {
                            self.initializer(&mut t)?
                        };
                        self.body.locals[id as usize].ty = t;
                        self.scopes
                            .last_mut()
                            .unwrap()
                            .names
                            .insert(name, Binding::Object(t, Op::Local(id)));
                        ops.push(self.body.stmt(Stmt::Init(id, init)));
                    } else if self.ts.optimize {
                        let s = self.body.stmt(Stmt::Indeterminate(id, true));
                        self.undefined.push((s, self.switches));
                        ops.push(s);
                    }
                    if let Some(callback) = attrs.cleanup {
                        self.cleanup_declaration(t, id, callback)?;
                    }
                } else {
                    let private;
                    let sym = if st.local && self.current.is_some() {
                        private = format!(".static.{}.{text}", self.m.decls.datas.len());
                        &private
                    } else {
                        text
                    };
                    let kind = if st.thread {
                        DataKind::ThreadLocal
                    } else if has {
                        DataKind::Writable
                    } else {
                        DataKind::Zeroed
                    };
                    // A tentative declaration must never replace initialized
                    // bytes, even when it follows a weak definition.
                    let id = self.m.declare_data(sym, Linkage::Import, kind);
                    if asm_label && let Some(imports) = &mut self.binary64 {
                        imports.asm_data.insert(id);
                    }
                    if (self.m.decls.data(id).kind == DataKind::ThreadLocal) != st.thread {
                        fail!("conflicting thread-local declarations");
                    }
                    if st.thread {
                        self.ts.thread_local.insert(id);
                    }
                    let alias = self.aliases.contains(Symbol::Data(id));
                    let internal = |l: &LinkageAttrs| l.internal;
                    let private = self.links.get(&Symbol::Data(id)).is_some_and(internal);
                    if alias && (has || st.local && !private) {
                        fail!("conflicting definition of alias '{text}'");
                    }
                    self.section(Symbol::Data(id), text, attrs.section);
                    let mut elem = t;
                    while let Kind::Array(inner, _) = self.ts.kind(elem) {
                        elem = inner;
                    }
                    if st.local {
                        self.static_object(elem)?;
                    }
                    if elem.0 & CONST != 0 {
                        self.readonly.insert(id);
                        if elem.0 & VOL != 0 {
                            self.volatile.insert(id);
                        }
                    }
                    let merged = self.links.entry(Symbol::Data(id)).or_default();
                    merged.merge(attrs.link, text);
                    let prev = &mut self.m.decls.datas[id.index()];
                    let define = !alias && (!st.external || has);
                    prev.used |= attrs.used;
                    prev.linkage = merged.linkage(define || prev.linkage.is_definition());
                    // The declared alignment of an lvalue may be lower
                    // than the alignment we choose for its storage.
                    if attrs.align != 0 {
                        let a = self.object_align.entry(id).or_default();
                        *a = (*a).max(attrs.align);
                    }
                    let align = prev.align.max(self.ts.align(t)).max(attrs.align);
                    prev.align = align;
                    if merged.internal && matches!(self.ts.kind(t), Kind::Array(..)) {
                        self.ts.private_arrays.insert(Symbol::Data(id));
                    }
                    let already_initialized = self.initialized.contains(&id);
                    if has && already_initialized {
                        fail!("duplicate definition of '{text}'");
                    }
                    if has {
                        self.initialized.insert(id);
                        prev.kind = kind;
                    }
                    self.bind(name, Binding::Object(t, Op::Global(Symbol::Data(id))))?;
                    if define && !already_initialized {
                        let init = if inferred.is_some() {
                            inferred
                        } else if has {
                            Some(self.initializer(&mut t)?)
                        } else {
                            None
                        };
                        self.scopes
                            .last_mut()
                            .unwrap()
                            .names
                            .insert(name, Binding::Object(t, Op::Global(Symbol::Data(id))));
                        let (data, relocs) = self.data(t, init)?;
                        if st.local
                            && self.current.is_some()
                            && let Kind::Array(elem, Some(n)) = self.ts.kind(t)
                            && elem.0 & VOL == 0
                            && matches!(self.ts.kind(elem), Kind::Ptr(_))
                            && let Some(i) = init
                        {
                            let writable = elem.0 & CONST == 0;
                            self.body.label_table(Symbol::Data(id), i, n, writable);
                        }
                        self.m.decls.define_data(id, align, data, relocs);
                    }
                }
            }
            if !self.eat(",") {
                break;
            }
        }
        self.expect(";")?;
        Ok(match ops.len() {
            0 => NONE,
            1 => ops[0],
            _ => self.body.stmt(Stmt::Block(ops)),
        })
    }

    // Reads and lowers the body of a function. `fixed` is the number of the
    // parameters that are not one of the arguments of a call.
    fn define(
        &mut self,
        id: FuncId,
        name: Id,
        proto: u32,
        plan: abi::Plan,
        fixed: Option<usize>,
    ) -> Res<()> {
        self.current = Some((id, name));
        self.func_name = None;
        self.result = self.ts.protos[proto as usize].ret;
        self.scopes.push(Scope {
            layouts: self.parameter_tags.drain(..).map(|id| (id, None)).collect(),
            ..Default::default()
        });
        let mut locals = vec![];
        for i in 0..self.ts.protos[proto as usize].params.len() {
            let (name, t) = self.ts.protos[proto as usize].params[i];
            locals.push((self.local(name, t)?, t));
        }
        self.forward_locals(fixed.map(|n| &locals[n..]));
        let stmt = self.block(false)?;
        self.scopes.pop();
        self.lifetime.resolve(&mut self.body)?;
        self.body.settle_label_tables();
        let f = lower::function(
            self.p,
            &self.ts,
            &self.body,
            &mut self.ssa,
            &self.m.decls.func(id).name,
            plan,
            proto,
            stmt,
        )?;
        self.m.define_func(id, f);
        self.current = None;
        Ok(())
    }
    fn const_expr(&mut self) -> Res<i64> {
        let e = self.expr(3)?;
        self.required_integer(e)
    }
    fn required_integer(&self, e: E) -> Res<i64> {
        ConstUse::required(|usage| self.body.integer(self.p, &self.ts, e, usage))
    }
    fn field(&self, t: Ty, name: Id) -> Res<Field> {
        let r = self
            .ts
            .record(t)
            .ok_or("member access requires a struct or union")?;
        let &i = r
            .names
            .get(&name)
            .ok_or_else(|| format!("unknown member '{}'", self.p.get(name)))?;
        let f = r.fields[i as usize];
        if r.anonymous.contains(&i) {
            let mut child = self.field(f.ty, name)?;
            child.offset += f.offset;
            child.align = child.align.min(f.align);
            return Ok(child);
        }
        Ok(f)
    }
    // An intrinsic that nothing declares. The header, which has the types,
    // has to be there.
    fn processor_intrinsic(&self, name: &str) -> Option<x86::Intrinsic> {
        let header = || {
            let types = self.lookup(self.p.find("__m128i")?);
            matches!(types, Some(Binding::Alias(_))).then_some(())
        };
        if !self.ts.x86 || !name.starts_with("__builtin_") {
            header().filter(|()| self.ts.x86)?;
        }
        x86::Intrinsic::named(name)
    }
    fn call_processor(&mut self, name: &str, intrinsic: x86::Intrinsic) -> Res<E> {
        let needs = intrinsic.needs();
        if !self.ts.features.contains(Features::parse(needs)?) {
            fail!("'{name}' needs target(\"{needs}\")");
        }
        let mut types = vec![];
        for (c, pointer) in intrinsic.types() {
            let t = match c {
                'x' => Ty::vector(LLONG, 16).unwrap(),
                'y' => Ty::vector(FLOAT, 16).unwrap(),
                'z' => Ty::vector(DOUBLE, 16).unwrap(),
                'X' => Ty::vector(LLONG, 32).unwrap(),
                'Y' => Ty::vector(FLOAT, 32).unwrap(),
                'Z' => Ty::vector(DOUBLE, 32).unwrap(),
                'b' => self.ts.char_ty,
                'B' => U8,
                'h' => I16,
                'H' => U16,
                'i' | '#' => INT,
                'u' => UINT,
                'l' => LLONG,
                'm' => ULLONG,
                'f' => FLOAT,
                'g' => DOUBLE,
                _ => VOID,
            };
            types.push(match pointer {
                x86::Pointer::No => (t, c == '#'),
                x86::Pointer::Mutable => (self.ts.ptr(t), false),
                x86::Pointer::Const => (self.ts.ptr(t.qual(CONST)), false),
            });
        }
        self.expect("(")?;
        let (mut args, mut imm) = (SmallVec::new(), vec![]);
        for (i, &(t, constant)) in types[1..].iter().enumerate() {
            if i > 0 {
                self.expect(",")?;
            }
            let e = self.expr(2)?;
            self.check_assign(t, e)?;
            if constant {
                let n = self.required_integer(e)?;
                if !(-128..256).contains(&n) {
                    fail!("invalid constant operand of '{name}'");
                }
                imm.push(n);
            } else {
                args.push(self.body.expr(t, Op::Cast(e)));
            }
        }
        self.expect(")")?;
        let Some((action, import)) = intrinsic.plan(imm) else {
            fail!("invalid constant operand of '{name}'");
        };
        let callee = import.map(|import| {
            let id = self
                .m
                .declare_func(&import.symbol, import.signature, Linkage::Import);
            self.m.decls.funcs[id.index()].nounwind = true;
            id
        });
        let (i, a) = (self.body.processor.len(), self.body.args.len());
        self.body.processor.push((action, callee));
        self.body.args.push(args);
        Ok(self
            .body
            .expr(types[0].0, Op::Processor(i as u32, a as u32)))
    }
    fn check_assign(&self, t: Ty, e: E) -> Res<()> {
        let a = self.ts.decay(self.body.ty(e));
        if self.ts.base(t).is_none() && self.ts.compatible(t, a) {
            return Ok(());
        }
        if t.plain() == BOOL && self.ts.scalar(a) {
            return Ok(());
        }
        if t.plain() == NULLPTR
            && (a.integer() || self.ts.base(a) == Some(VOID))
            && !self.body.folded.contains_key(&e)
            && self.body.constant(self.p, &self.ts, e) == Ok(0)
        {
            return Ok(());
        }
        if let Some(b) = self.ts.base(t) {
            if a == NULLPTR {
                return Ok(());
            }
            if let Some(c) = self.ts.base(a) {
                if self.ts.can_assign_pointee(b, c) {
                    return Ok(());
                }
            } else if a.integer()
                && !self.body.folded.contains_key(&e)
                && self.body.constant(self.p, &self.ts, e) == Ok(0)
            {
                return Ok(());
            }
        } else if (t.integer() || t.float()) && (a.integer() || a.float()) {
            return Ok(());
        }
        fail!("incompatible assignment, argument or result")
    }
    fn address_of(&mut self, e: E) -> Res<E> {
        let t = self.lvalue(e, false)?;
        match self.body.get(e).op {
            Op::Member(_, Field { bits: Some(_), .. }) => fail!("address of bit-field"),
            Op::Local(i) => self.body.locals[i as usize].memory = true,
            _ => {}
        }
        let ty = self.ts.ptr(t);
        Ok(self.body.expr(ty, Op::Addr(e)))
    }
    fn lvalue(&self, e: E, write: bool) -> Res<Ty> {
        let Expr { ty, mut op, .. } = self.body.get(e);
        // A dot expression is an lvalue only if its base is one. An arrow
        // has an explicit Deref base, and compound literals are lvalues.
        while let Op::Member(base, _) = op {
            op = self.body.get(base).op;
        }
        if !matches!(
            op,
            Op::Local(_) | Op::Global(_) | Op::Deref(_) | Op::Compound(_) | Op::Vla(..)
        ) || write
            && (ty.0 & CONST != 0 || matches!(self.ts.kind(ty), Kind::Array(..) | Kind::Func(_)))
        {
            fail!("expected a modifiable lvalue");
        }
        Ok(ty)
    }
    fn step(&mut self, e: E, inc: bool, post: bool) -> Res<E> {
        let t = self.lvalue(e, true)?;
        self.ts.binary("+", t, INT)?;
        Ok(self.body.expr(t.plain(), Op::Step(e, inc, post)))
    }
    // A vector of the same scalar in each lane. GNU C refuses a value that
    // the lanes may be unable to hold.
    fn splat(&mut self, t: Ty, e: E) -> Res<E> {
        let (lane, _) = t.lanes().unwrap();
        let from = self.body.ty(e);
        let narrower = self.ts.size(from) <= self.ts.size(lane);
        let fits = if from.float() {
            lane.float() && (narrower || self.constant_bits(lane, e).is_ok())
        } else {
            let n = self.body.constant(self.p, &self.ts, e);
            from.integer()
                && match n {
                    Ok(_) if lane.float() => true,
                    Ok(n) => {
                        let bits = lane.ir().bits();
                        bits == 64 || (-1 << (bits - 1)..1 << bits).contains(&n)
                    }
                    Err(_) => lane.integer() && narrower,
                }
        };
        if !fits {
            fail!("the lanes of the vector cannot hold the scalar operand");
        }
        let e = self.lane(lane, e);
        Ok(self.body.expr(t.plain(), Op::Splat(e)))
    }
    // The value of a lane, with a constant converted now.
    fn lane(&mut self, lane: Ty, e: E) -> E {
        let op = match self.constant_bits(lane, e) {
            Ok(n) if lane.integer() => Op::Num(n),
            Ok(n) if lane == FLOAT => Op::Real(f64::from(f32::from_bits(n as u32))),
            Ok(n) => Op::Real(f64::from_bits(n as u64)),
            Err(_) => Op::Cast(e),
        };
        self.body.expr(lane, op)
    }
    fn broadcast(&mut self, op: &str, a: E, b: E) -> Res<(E, E)> {
        let (x, y) = (self.body.ty(a), self.body.ty(b));
        Ok(match (x.lanes(), y.lanes()) {
            _ if matches!(op, "," | "&&" | "||") => (a, b),
            (Some(_), None) => (a, self.splat(x, b)?),
            (None, Some(_)) => (self.splat(y, a)?, b),
            _ => (a, b),
        })
    }
    // GNU C subscripts a vector as an array of its lanes.
    fn lanes_in_memory(&mut self, e: E) -> Res<E> {
        let ty = self.body.ty(e);
        let Some((lane, _)) = ty.lanes() else {
            return Ok(e);
        };
        let object = if self.lvalue(e, false).is_ok() {
            e
        } else {
            let init = self.body.inits.len() as u32;
            self.body.inits.push(vec![Init {
                off: 0,
                ty,
                expr: e,
                bits: None,
            }]);
            self.body.expr(ty, Op::Compound(init))
        };
        let address = self.address_of(object)?;
        let lanes = self.ts.ptr(lane.qual(ty.0 & (CONST | VOL)));
        Ok(self.body.expr(lanes, Op::Cast(address)))
    }
    // The braces around the lanes of a vector.
    fn vector_literal(&mut self, t: Ty) -> Res<E> {
        let (lane, n) = t.lanes().unwrap();
        self.expect("{")?;
        if self.peek() == "}" {
            fail!("empty initializer is unsupported in C99 and C11");
        }
        let mut lanes = SmallVec::new();
        while !self.eat("}") {
            let e = self.expr(2)?;
            if lanes.is_empty() && self.ts.compatible(t, self.body.ty(e)) {
                self.eat(",");
                self.expect("}")?;
                return Ok(e);
            }
            if lanes.len() == n as usize {
                fail!("excess lanes in the initializer of a vector");
            }
            self.check_assign(lane, e)?;
            lanes.push(self.lane(lane, e));
            if !self.eat(",") {
                self.expect("}")?;
                break;
            }
        }
        while lanes.len() < n as usize {
            let zero = self.body.expr(INT, Op::Num(0));
            lanes.push(self.lane(lane, zero));
        }
        let args = self.body.args.len() as u32;
        self.body.args.push(lanes);
        Ok(self.body.expr(t.plain(), Op::Lanes(args)))
    }
    fn binary(&mut self, id: Id, a: E, b: E) -> Res<E> {
        let op = self.p.get(id);
        let (a, b) = self.broadcast(op, a, b)?;
        let ty = self.ts.binary(op, self.body.ty(a), self.body.ty(b))?;
        if matches!(op, "&&" | "||") {
            let (a, b) = (self.truth(a), self.truth(b));
            return Ok(self.body.expr(ty, Op::Binary(id, a, b)));
        }
        let null = |e| self.body.constant(self.p, &self.ts, e) == Ok(0);
        if matches!(op, "==" | "!=")
            && (self.literal(a).is_some() && null(b) || self.literal(b).is_some() && null(a))
        {
            return Ok(self.body.expr(ty, Op::Num(i64::from(op == "!="))));
        }
        if matches!(
            op,
            "+" | "-"
                | "*"
                | "/"
                | "%"
                | "<<"
                | ">>"
                | "&"
                | "|"
                | "^"
                | "=="
                | "!="
                | "<"
                | "<="
                | ">"
                | ">="
        ) {
            return Ok(self.body.arithmetic(ty, id, a, b));
        }
        Ok(self.body.expr(ty, Op::Binary(id, a, b)))
    }
    // The string literal that a constant address points into, and where.
    fn literal(&self, e: E) -> Option<(forge_ir::DataId, i64)> {
        self.ts.base(self.body.ty(e))?;
        match self.relocation(e) {
            Ok((Symbol::Data(id), n)) if self.literals.contains(&id) => Some((id, n)),
            _ => None,
        }
    }
    // Whether an address, or an integer of its width, is that of the first
    // byte of a literal: the only addresses that __builtin_constant_p counts.
    fn literal_start(&self, e: E) -> bool {
        matches!(self.relocation(e), Ok((Symbol::Data(id), 0)) if self.literals.contains(&id))
    }
    // A condition. The address of a literal is never null, and a constant
    // may depend on that.
    fn truth(&mut self, e: E) -> E {
        if self.literal(e).is_some() {
            self.body.expr(INT, Op::Num(1))
        } else {
            e
        }
    }
    // The bytes from an address in a literal to the end of that literal.
    fn literal_bytes(&self, e: E) -> Option<&[u8]> {
        let (id, n) = self.literal(e)?;
        self.m.decls.data(id).bytes.get(usize::try_from(n).ok()?..)
    }
    // The same in an object that no declaration lets the program change.
    fn constant_bytes(&self, e: E) -> Option<&[u8]> {
        let Ok((symbol @ Symbol::Data(id), n)) = self.relocation(e) else {
            return None;
        };
        let d = self.m.decls.data(id);
        if !self.initialized.contains(&id)
            || !self.readonly.contains(&id)
            || self.volatile.contains(&id)
            || !d.relocs.is_empty()
            || self.links.get(&symbol).is_some_and(|l| l.weak)
        {
            return None;
        }
        d.bytes.get(usize::try_from(n).ok()?..)
    }
    fn deref(&mut self, ty: Ty, addr: E) -> E {
        let e = self.body.expr(ty, Op::Deref(addr));
        let base = match self.body.get(addr).op {
            Op::Index(a, _) => a,
            _ => addr,
        };
        if let Op::Global(Symbol::Data(id)) = self.body.get(base).op
            && self.literals.contains(&id)
            && let Some(&[c, ..]) = self.literal_bytes(addr)
        {
            self.body.folded.insert(e, i64::from(c));
        }
        e
    }
    // What a library call returns for literals, if that is known.
    fn library_value(&self, name: &str, callee: E, args: &[E]) -> Option<i64> {
        let name = match name.strip_prefix("__builtin_") {
            Some(name) => name,
            None if self.builtins => name,
            None => return None,
        };
        if !matches!(name, "strlen" | "memcmp") {
            return None;
        }
        let Op::Global(symbol @ Symbol::Func(id)) = self.body.get(callee).op else {
            return None;
        };
        let decl = self.m.decls.func(id);
        if decl.name != name
            || decl.linkage.is_definition()
            || self.links.get(&symbol).is_some_and(|l| l.internal)
        {
            return None;
        }
        match *args {
            [s] if name == "strlen" => {
                let bytes = self.literal_bytes(s).or_else(|| self.constant_bytes(s))?;
                let n = bytes.iter().position(|&c| c == 0)?;
                Some(n as i64)
            }
            [a, b, n] if name == "memcmp" => {
                let n = usize::try_from(self.body.constant(self.p, &self.ts, n).ok()?).ok()?;
                let (a, b) = (
                    self.literal_bytes(a)?.get(..n)?,
                    self.literal_bytes(b)?.get(..n)?,
                );
                Some(a.cmp(b) as i64)
            }
            _ => None,
        }
    }
    // C11 6.5.15 combines the qualifications of both pointed-to types.
    // A null pointer constant takes the other operand's type.
    fn conditional_type(&mut self, left: E, right: E) -> Res<Ty> {
        let a = self.ts.decay(self.body.ty(left));
        let b = self.ts.decay(self.body.ty(right));
        if let (Some(x), Some(y)) = (self.ts.base(a), self.ts.base(b)) {
            if x == VOID && self.body.constant(self.p, &self.ts, left) == Ok(0) {
                return Ok(b);
            }
            if y == VOID && self.body.constant(self.p, &self.ts, right) == Ok(0) {
                return Ok(a);
            }
            let base = self.ts.conditional_pointee(x, y)?;
            return Ok(self.ts.ptr(base));
        }
        self.ts.common(a, b)
    }
    fn expr(&mut self, min: u8) -> Res<E> {
        self.nested(|p| p.expr_inner(min))
    }
    fn expr_inner(&mut self, min: u8) -> Res<E> {
        // Only strictly increasing precedences can be pending. Do not
        // charge parser recursion for those bounded, left-associative levels.
        let mut pending = SmallVec::<[(u8, Id, E); 10]>::new();
        let mut a = self.unary()?;
        loop {
            self.body.check_depth(a)?;
            let op = self.peek();
            let level = prec(op);
            if pending.last().is_some_and(|&(l, _, _)| l >= level) {
                let (_, id, left) = pending.pop().unwrap();
                a = self.binary(id, left, a)?;
                continue;
            }
            if level < min {
                break;
            }
            let id = self.id();
            self.pos += 1;
            if level >= 4 {
                pending.push((level, id, a));
                a = self.unary()?;
            } else if op == "?" {
                if !self.ts.scalar(self.body.ty(a)) {
                    fail!("non-scalar condition");
                }
                a = self.truth(a);
                let b = self.expr(1)?;
                self.expect(":")?;
                let c = self.expr(3)?;
                let t = self.conditional_type(b, c)?;
                a = self.body.expr(t, self.binary64_conditional(a, b, c));
            } else if level == 2 {
                let ty = self.lvalue(a, true)?;
                let mut b = self.expr(level)?;
                if op == "=" {
                    self.check_assign(ty, b)?;
                } else {
                    b = self.broadcast(op, a, b)?.1;
                    if ty.0 & ATOMIC != 0 && !ty.integer() {
                        fail!("atomic compound assignment requires an integer");
                    }
                    let calc = self.ts.binary(&op[..op.len() - 1], ty, self.body.ty(b))?;
                    if self.ts.base(ty).is_some() != self.ts.base(calc).is_some() {
                        fail!("invalid compound assignment to pointer or integer");
                    }
                }
                a = self.body.expr(ty.plain(), Op::Assign(id, a, b));
            } else {
                let b = self.expr(level + 1)?;
                a = self.binary(id, a, b)?;
            }
        }
        Ok(a)
    }
    fn string(&mut self) -> Res<Vec<u8>> {
        let mut data = vec![];
        while self.peek().starts_with('"') {
            data.extend(literal(self.peek())?);
            self.pos += 1;
        }
        data.push(0);
        Ok(data)
    }
    fn require_allocators(&mut self) -> Res<()> {
        let mut import = |name, ret: &[forge_ir::Type]| -> Res<FuncId> {
            let sig = forge_ir::Signature::new(&[forge_ir::Type::I64], ret);
            let id = self.m.declare_func(name, sig.clone(), Linkage::Import);
            if self.m.decls.func(id).sig != sig {
                fail!("incompatible declaration of '{name}'");
            }
            Ok(id)
        };
        self.body.allocators = Some((
            import("malloc", &[forge_ir::Type::I64])?,
            import("free", &[])?,
        ));
        Ok(())
    }
    // Keep the offset until the end so a pointer can move backwards within
    // the same array. Reading a pointer variable never gives the extent of
    // its storage. The builtin's pointer operand is unevaluated.
    fn object_extent(&self, e: E, place: bool, mode: i64, depth: u8) -> Option<(u32, i128)> {
        let next = depth.checked_sub(1)?;
        let Expr { ty, op, .. } = self.body.get(e);
        let array = matches!(self.ts.kind(ty), Kind::Array(..));
        let inner = mode & 1 != 0;
        let designator = place || array;
        let whole = || self.ts.complete_object(ty).then(|| (self.ts.size(ty), 0));
        let (ptr, index, sign) = match op {
            Op::Local(_) | Op::Global(Symbol::Data(_)) | Op::Compound(_) if designator => {
                return whole();
            }
            Op::Deref(addr) if designator => {
                if inner && array && !place && matches!(self.body.get(addr).op, Op::Index(..)) {
                    return whole();
                }
                return self.object_extent(addr, false, mode, next);
            }
            Op::Member(parent, field) if designator => {
                if inner && self.ts.complete_object(ty) {
                    // A final one-element array is often a variable-sized
                    // tail. With an unknown enclosing object its maximum
                    // size is unknown too.
                    if mode == 1
                        && matches!(self.ts.kind(ty), Kind::Array(_, Some(0 | 1)))
                        && self.ts.record(self.body.ty(parent))?.fields.last()?.offset
                            == field.offset
                        && self.object_extent(parent, true, 0, next).is_none()
                    {
                        return None;
                    }
                    return whole();
                }
                let (size, offset) = self.object_extent(parent, true, mode, next)?;
                return Some((size, offset.checked_add(i128::from(field.offset))?));
            }
            Op::Addr(target) => return self.object_extent(target, true, mode, next),
            Op::Cast(a) if self.ts.base(self.body.ty(a)).is_some() => {
                return self.object_extent(a, false, mode, next);
            }
            Op::Cond(test, a, b) => {
                let yes = self.body.constant(self.p, &self.ts, test).ok()? != 0;
                return self.object_extent(if yes { a } else { b }, false, mode, next);
            }
            Op::Index(a, b) => (a, b, 1),
            Op::Binary(id, a, b) => match self.p.get(id) {
                "+" if self.ts.base(self.body.ty(a)).is_none() => (b, a, 1),
                "+" => (a, b, 1),
                "-" => (a, b, -1),
                _ => return None,
            },
            _ => return None,
        };
        let elem = self.ts.base(self.body.ty(ptr))?;
        let width = i128::from(self.ts.size(elem).max(1));
        let n = self.body.constant(self.p, &self.ts, index).ok()?;
        let n = if self.body.ty(index).signed() {
            i128::from(n)
        } else {
            i128::from(n as u64)
        };
        let (size, offset) = self.object_extent(ptr, false, mode, next)?;
        Some((size, offset.checked_add(sign * n * width)?))
    }

    fn remaining_bytes(&self, ptr: E, mode: i64, depth: u8) -> Option<i64> {
        let next = depth.checked_sub(1)?;
        if let Op::Cond(test, a, b) = self.body.get(ptr).op
            && self.body.constant(self.p, &self.ts, test).is_err()
        {
            if mode == 3 || !self.body.pure_hint(self.p, test) {
                return None;
            }
            let a = self.remaining_bytes(a, mode, next)?;
            let b = self.remaining_bytes(b, mode, next)?;
            return Some(if mode < 2 { a.max(b) } else { a.min(b) });
        }
        let (size, offset) = self.object_extent(ptr, false, mode, depth)?;
        if (0..=i128::from(size)).contains(&offset) {
            Some(i64::from(size) - offset as i64)
        } else if mode == 1 {
            // An address outside a member may still point into the record.
            self.remaining_bytes(ptr, 0, next)
        } else {
            Some(0)
        }
    }

    fn object_size_builtin(&mut self) -> Res<E> {
        self.expect("(")?;
        let ptr = self.expr(2)?;
        let ty = self.ts.ptr(VOID.qual(CONST));
        self.check_assign(ty, ptr)?;
        self.expect(",")?;
        let mode = self.const_expr()?;
        self.expect(")")?;
        if !(0..=3).contains(&mode) {
            fail!("object size mode must be an integer from 0 to 3");
        }
        let unknown = if mode < 2 { -1 } else { 0 };
        let size = self.remaining_bytes(ptr, mode, 64).unwrap_or(unknown);
        Ok(self.body.expr(ULONG, Op::Num(size)))
    }

    // Memory builtins also work without including a library header. Declare
    // the external symbol only if this translation unit actually uses it.
    fn memory_builtin(&mut self, s: &str) -> Res<E> {
        let name = s.trim_start_matches("__builtin_");
        let p = self.ts.ptr(VOID);
        let c = self.ts.ptr(VOID.qual(CONST));
        let (ret, args) = match name {
            "strlen" => (ULONG, vec![c]),
            "memcmp" => (INT, vec![c, c, ULONG]),
            "__memcpy_chk" | "__memmove_chk" => (p, vec![p, c, ULONG, ULONG]),
            "__memset_chk" => (p, vec![p, INT, ULONG, ULONG]),
            "memset" => (p, vec![p, INT, ULONG]),
            _ => (p, vec![p, c, ULONG]),
        };
        // Preserve the copy semantics through inlining. A constant length
        // can then become ordinary loads and stores, including after folding.
        if ret == p && args.len() == 3 && self.eat("(") {
            use forge_ir::MemOpKind;
            let kind = match name {
                "memcpy" => MemOpKind::Copy,
                "memmove" => MemOpKind::Move,
                "memset" => MemOpKind::Set,
                _ => unreachable!(),
            };
            let dst = self.expr(2)?;
            self.expect(",")?;
            let src = self.expr(2)?;
            self.expect(",")?;
            let len = self.expr(2)?;
            self.expect(")")?;
            for (ty, expr) in args.into_iter().zip([dst, src, len]) {
                self.check_assign(ty, expr)?;
            }
            return Ok(self.body.expr(ret, Op::Memory(kind, dst, src, len)));
        }
        let idx = self.ts.protos.len() as u32;
        self.ts.protos.push(Prototype {
            ret,
            params: args.into_iter().map(|t| (0, t)).collect(),
            var: false,
            unspecified: false,
        });
        let ty = self.ts.add(Kind::Func(idx));
        self.ts.ptr(ty);
        let sig = abi::plan(&self.ts, idx).expect("scalar signature").sig;
        let id = self.m.declare_func(name, sig.clone(), Linkage::Import);
        if self.m.decls.func(id).sig != sig {
            fail!("incompatible declaration of '{name}'");
        }
        Ok(self.body.expr(ty, Op::Global(Symbol::Func(id))))
    }
    fn library_nan(&mut self, name: &str, tag: E) -> Res<E> {
        let ret = if name == "nanf" { FLOAT } else { DOUBLE };
        let text = self.ts.ptr(self.ts.char_ty.qual(CONST));
        let proto = self.ts.protos.len() as u32;
        self.ts.protos.push(Prototype {
            ret,
            params: vec![(0, text)],
            var: false,
            unspecified: false,
        });
        let ty = self.ts.add(Kind::Func(proto));
        self.ts.ptr(ty);
        let sig = abi::plan(&self.ts, proto)?.sig;
        let id = self.m.declare_func(name, sig.clone(), Linkage::Import);
        if self.m.decls.func(id).sig != sig {
            fail!("incompatible declaration of '{name}'");
        }
        let callee = self.body.expr(ty, Op::Global(Symbol::Func(id)));
        let args = self.body.args.len() as u32;
        self.body.args.push(SmallVec::from_slice(&[tag]));
        Ok(self.body.expr(ret, Op::Call(callee, proto, args)))
    }
    fn generic_selection(&mut self) -> Res<E> {
        self.expect("_Generic")?;
        self.expect("(")?;
        let control = self.expr(2)?;
        let ty = self.ts.decay(self.body.ty(control));
        let mut associations = Map::<u64, SmallVec<[Ty; 1]>>::default();
        let control_key = self.ts.association_key(ty);
        let (mut selected, mut fallback) = (None, None);
        loop {
            self.expect(",")?;
            let default = self.eat("default");
            let matches = if default {
                if fallback.is_some() {
                    fail!("duplicate default generic association");
                }
                false
            } else {
                let t = self.type_name()?;
                if !self.ts.complete_object(t) {
                    fail!("generic association requires a complete object type");
                }
                let key = self.ts.association_key(t);
                let bucket = associations.entry(key).or_default();
                if bucket.iter().any(|&a| self.ts.same_type(a, t)) {
                    fail!("compatible types in generic associations");
                }
                bucket.push(t);
                key == control_key && self.ts.same_type(ty, t)
            };
            self.expect(":")?;
            // Check every expression. Only the chosen expression is
            // reachable from the enclosing AST, retaining its value category.
            let value = self.expr(2)?;
            if default {
                fallback = Some(value);
            } else if matches && selected.replace(value).is_some() {
                fail!("multiple matching generic associations");
            }
            if self.eat(")") {
                return selected
                    .map(|e| self.binary64_association(e, fallback))
                    .or(fallback)
                    .ok_or_else(|| "no matching generic association".into());
            }
        }
    }
    fn unary(&mut self) -> Res<E> {
        self.nested(Self::unary_inner)
    }
    fn unary_inner(&mut self) -> Res<E> {
        let id = self.id();
        let s = self.peek();
        let mut a = match s {
            "nullptr" if self.c23 => {
                self.pos += 1;
                self.body.expr(NULLPTR, Op::Num(0))
            }
            "true" | "false" if self.c23 => {
                self.pos += 1;
                self.body.expr(BOOL, Op::Num(i64::from(s == "true")))
            }
            "__builtin_signbit" | "__builtin_signbitf" | "__builtin_signbitl" => {
                self.pos += 1;
                self.expect("(")?;
                let v = self.expr(2)?;
                self.expect(")")?;
                let src = match s {
                    "__builtin_signbitf" => FLOAT,
                    // <math.h> has it for a type that the argument has not.
                    "__builtin_signbitl" if !self.ts.ld64 => EXTENDED,
                    "__builtin_signbitl" => LDOUBLE64,
                    _ => self.body.ty(v).plain(),
                };
                if !src.float() && src != EXTENDED {
                    fail!("expected floating argument");
                }
                if src != EXTENDED {
                    self.check_assign(src, v)?;
                }
                let cast = self.body.expr(src, Op::Cast(v));
                self.body.expr(INT, Op::SignBit(cast))
            }
            "__builtin_va_arg_pack_len" => self.argument_pack_len()?,
            "__builtin_reduce_add"
            | "__builtin_elementwise_max"
            | "__builtin_elementwise_min"
            | "__builtin_elementwise_add_sat"
            | "__builtin_elementwise_sub_sat"
            | "__builtin_forge_neon_check"
            | "__builtin_forge_neon_lane"
            | "__builtin_forge_neon_tbl1"
            | "__builtin_forge_neon_tbl2"
            | "__builtin_forge_neon_pairwise_long"
                if !self.ts.x86 =>
            {
                self.neon(s)?
            }
            "__builtin_shufflevector" => self.vector_shuffle()?,
            "__builtin_convertvector" => self.vector_convert()?,
            "__builtin_choose_expr" => {
                self.pos += 1;
                self.expect("(")?;
                let first = self.const_expr()? != 0;
                self.expect(",")?;
                let a = self.expr(2)?;
                self.expect(",")?;
                let b = self.expr(2)?;
                self.expect(")")?;
                if first { a } else { b }
            }
            "__builtin_bzero" => {
                self.pos += 1;
                self.expect("(")?;
                let ptr = self.expr(2)?;
                self.expect(",")?;
                let n = self.expr(2)?;
                self.expect(")")?;
                let t = self.ts.ptr(VOID);
                self.check_assign(t, ptr)?;
                self.check_assign(ULONG, n)?;
                let zero = self.body.expr(INT, Op::Num(0));
                self.body
                    .expr(VOID, Op::Memory(forge_ir::MemOpKind::Set, ptr, zero, n))
            }
            "__builtin_prefetch" => {
                self.pos += 1;
                self.expect("(")?;
                let addr = self.expr(2)?;
                let ptr = self.ts.ptr(VOID.qual(CONST | VOL));
                self.check_assign(ptr, addr)?;
                let addr = self.body.expr(ptr, Op::Cast(addr));
                let mut hint = [0, 3];
                for (value, max) in hint.iter_mut().zip([1, 3]) {
                    if !self.eat(",") {
                        break;
                    }
                    *value = self.const_expr()?;
                    if !(0..=max).contains(value) {
                        fail!("invalid prefetch hint");
                    }
                }
                self.expect(")")?;
                use forge_ir::Type::I32;
                let sig = forge_ir::Signature::new(&[forge_ir::Type::PTR, I32, I32, I32], &[]);
                let name = if self.ts.x86 {
                    "__forge_x86_prefetch"
                } else {
                    "__forge_a64_prefetch"
                };
                let id = self.m.declare_func(name, sig, Linkage::Import);
                self.m.decls.funcs[id.index()].nounwind = true;
                self.body
                    .expr(VOID, Op::Prefetch(id, addr, hint[0] == 1, hint[1] as u8))
            }
            "_Generic" => self.generic_selection()?,
            "sizeof" | "_Alignof" => {
                self.pos += 1;
                let pos = self.pos;
                let mut object_align = 0;
                let t = if self.eat("(") && self.starts_type() {
                    let t = self.type_name()?;
                    self.expect(")")?;
                    t
                } else {
                    self.pos = pos;
                    let e = self.unary()?;
                    object_align = match self.body.get(e).op {
                        Op::Member(_, field) => {
                            if field.bits.is_some() {
                                fail!("size of bit-field");
                            }
                            field.align
                        }
                        Op::Vla(_, bytes) if s == "sizeof" => {
                            let size = self.body.expr(ULONG, Op::Local(bytes));
                            return Ok(self.body.expr(ULONG, Op::Cast(size)));
                        }
                        Op::Local(i) => self.body.locals[i as usize].align,
                        Op::Global(Symbol::Data(id)) => {
                            self.object_align.get(&id).copied().unwrap_or(0)
                        }
                        _ => 0,
                    };
                    self.body.ty(e)
                };
                let n = if s == "sizeof" {
                    self.ts.size(t)
                } else {
                    if object_align == 0 {
                        self.ts.align(t)
                    } else {
                        object_align
                    }
                };
                if !self.ts.complete_object(t)
                    && (s == "sizeof" || !matches!(self.ts.kind(t), Kind::Array(..)))
                {
                    fail!("size or alignment of incomplete type");
                }
                return Ok(self.body.expr(ULONG, Op::Num(n as i64)));
            }
            "__builtin_object_size" => {
                self.pos += 1;
                self.object_size_builtin()?
            }
            "__builtin___memcpy_chk"
            | "__builtin___memmove_chk"
            | "__builtin___memset_chk"
            | "__builtin_memcpy"
            | "__builtin_memmove"
            | "__builtin_memset"
            | "__builtin_memcmp"
            | "__builtin_strlen" => {
                self.pos += 1;
                self.memory_builtin(s)?
            }
            "__builtin_expect" | "__builtin_expect_with_probability" => {
                self.pos += 1;
                self.expect("(")?;
                let x = self.expr(2)?;
                self.check_assign(LONG, x)?;
                self.expect(",")?;
                let expected = self.expr(2)?;
                self.check_assign(LONG, expected)?;
                let probability = if s == "__builtin_expect_with_probability" {
                    self.expect(",")?;
                    let p = self.expr(2)?;
                    self.check_assign(DOUBLE, p)?;
                    let value = ConstUse::required(|usage| {
                        self.body.real(self.p, &self.ts, p, DOUBLE, usage)
                    })?;
                    if !(0.0..=1.0).contains(&value) {
                        fail!("invalid probability in '{s}'");
                    }
                    value
                } else {
                    1.0
                };
                self.expect(")")?;
                let op = match self.body.constant(self.p, &self.ts, expected) {
                    Ok(n) if probability > 0.5 => Op::Expect(x, n != 0),
                    // A low probability of one particular nonzero value
                    // does not imply a high probability of zero.
                    Ok(0) if probability < 0.5 => Op::Expect(x, true),
                    Ok(_) => Op::Cast(x),
                    Err(_) => Op::DynamicExpect(x, expected),
                };
                self.body.expr(LONG, op)
            }
            _ if unary_builtin(s).is_some() => {
                use forge_ir::UnaryOp as U;
                let (op, ty) = unary_builtin(s).unwrap();
                if ty == LDOUBLE64 && !self.ts.ld64 {
                    fail!("unsupported extended precision builtin")
                }
                self.pos += 1;
                self.expect("(")?;
                let x = self.expr(2)?;
                self.expect(")")?;
                self.check_assign(ty, x)?;
                let v = self.body.expr(ty, Op::Cast(x));
                let e = self.body.expr(ty, Op::Intrinsic(op, v));
                if matches!(op, U::Clz | U::Ctz | U::Popcnt) {
                    self.body.expr(INT, Op::Cast(e))
                } else {
                    e
                }
            }
            "__func__" | "__FUNCTION__" | "__PRETTY_FUNCTION__" if self.current.is_some() => {
                self.pos += 1;
                // C gives the function name static storage and array type.
                let (t, sym) = if let Some(value) = self.func_name {
                    value
                } else {
                    let (_, name) = self.current.unwrap();
                    let mut data = self.p.get(name).as_bytes().to_vec();
                    data.push(0);
                    let t = self
                        .ts
                        .array(self.ts.char_ty.qual(CONST), data.len() as u32)?;
                    let id = self.m.decls.anon_const(1, data, vec![]);
                    let value = (t, Symbol::Data(id));
                    self.func_name = Some(value);
                    value
                };
                self.body.expr(t, Op::Global(sym))
            }
            "__builtin_nan" | "__builtin_nanf" => {
                self.pos += 1;
                self.expect("(")?;
                let start = self.pos;
                let mut payload = None;
                if self.peek().starts_with('"') {
                    payload = nan_payload(&self.string()?);
                }
                let mut tag = NONE;
                if payload.is_none() || self.peek() != ")" {
                    self.pos = start;
                    tag = self.expr(2)?;
                    payload = self.literal_bytes(tag).and_then(nan_payload);
                }
                self.expect(")")?;
                if tag != NONE {
                    let text = self.ts.ptr(self.ts.char_ty.qual(CONST));
                    self.check_assign(text, tag)?;
                }
                match payload {
                    Some(value) if s.ends_with('f') => {
                        let bits = f32::NAN.to_bits() | (value as u32 & 0x003fffff);
                        self.body.expr(FLOAT, Op::Real(f32::from_bits(bits) as f64))
                    }
                    Some(value) => {
                        let bits = f64::NAN.to_bits() | (value & 0x0007ffffffffffff);
                        self.body.expr(DOUBLE, Op::Real(f64::from_bits(bits)))
                    }
                    // The library reads any other payload, as for GCC and
                    // Clang.
                    None => self.library_nan(&s["__builtin_".len()..], tag)?,
                }
            }
            "__builtin_infl"
            | "__builtin_inf"
            | "__builtin_inff"
            | "__builtin_huge_val"
            | "__builtin_huge_valf" => {
                if s == "__builtin_infl" && !self.ts.ld64 {
                    fail!("unsupported extended precision builtin");
                }
                self.pos += 1;
                self.expect("(")?;
                self.expect(")")?;
                self.body.expr(
                    if s.ends_with("ff") || s.ends_with("valf") {
                        FLOAT
                    } else {
                        DOUBLE
                    },
                    Op::Real(f64::INFINITY),
                )
            }
            "&&" if self.current.is_some() => {
                self.pos += 1;
                let id = self.name()?;
                let ty = self.ts.ptr(VOID);
                self.body.label_address(ty, id)
            }
            "__builtin_add_overflow" | "__builtin_sub_overflow" | "__builtin_mul_overflow" => {
                use forge_ir::OverflowOp as O;
                self.pos += 1;
                self.expect("(")?;
                let a = self.expr(2)?;
                self.expect(",")?;
                let b = self.expr(2)?;
                self.expect(",")?;
                let p = self.expr(2)?;
                self.expect(")")?;
                let t = self
                    .ts
                    .base(self.body.ty(p))
                    .ok_or("overflow result must be an integer pointer")?;
                if !matches!(t.plain(), INT | UINT | LONG | ULONG | LLONG | ULLONG)
                    || t.0 & CONST != 0
                {
                    fail!("overflow requires a writable 32 or 64 bit integer");
                }
                for e in [a, b] {
                    let u = self.body.ty(e);
                    let fits = u.integer()
                        && (u.ir().bytes() < t.ir().bytes() && (t.signed() || !u.signed())
                            || u.plain() == t.plain()
                            || self.body.constant(self.p, &self.ts, e).is_ok_and(|v| {
                                t.truncate(v) == v && (u.signed() == t.signed() || v >= 0)
                            }));
                    if !fits {
                        fail!("overflow operand range is wider than its destination");
                    }
                }
                let op = match (s, t.signed()) {
                    ("__builtin_add_overflow", true) => O::Sadd,
                    ("__builtin_add_overflow", false) => O::Uadd,
                    ("__builtin_sub_overflow", true) => O::Ssub,
                    ("__builtin_sub_overflow", false) => O::Usub,
                    (_, true) => O::Smul,
                    (_, false) => O::Umul,
                };
                self.body.expr(BOOL, Op::Overflow(op, a, b, p))
            }
            _ if let Some((op, t)) = typed_overflow(s) => {
                self.pos += 1;
                self.expect("(")?;
                let a = self.expr(2)?;
                self.expect(",")?;
                let b = self.expr(2)?;
                self.expect(",")?;
                let p = self.expr(2)?;
                self.expect(")")?;
                let to = self.ts.ptr(t);
                self.check_assign(t, a)?;
                self.check_assign(t, b)?;
                self.check_assign(to, p)?;
                let [a, b] = [a, b].map(|e| self.body.expr(t, Op::Cast(e)));
                self.body.expr(BOOL, Op::Overflow(op, a, b, p))
            }
            "__builtin_types_compatible_p" => {
                self.pos += 1;
                self.expect("(")?;
                let a = self.type_name()?;
                self.expect(",")?;
                let b = self.type_name()?;
                self.expect(")")?;
                self.body
                    .expr(INT, Op::Num(i64::from(self.ts.builtin_compatible(a, b))))
            }
            "__builtin_constant_p" => {
                self.pos += 1;
                self.expect("(")?;
                let e = self.expr(2)?;
                self.expect(")")?;
                let known = self.body.constant(self.p, &self.ts, e).is_ok()
                    || self
                        .body
                        .real(self.p, &self.ts, e, DOUBLE, ConstUse::Fold)
                        .is_ok()
                    || self.literal_start(e);
                self.body.expr(INT, Op::Num(i64::from(known)))
            }
            "__builtin_assume_aligned" => {
                self.pos += 1;
                self.expect("(")?;
                let ptr = self.expr(2)?;
                if self.ts.base(self.body.ty(ptr)).is_none() {
                    fail!("expected pointer for alignment assumption");
                }
                self.expect(",")?;
                let n = self.const_expr()?;
                if alignment(n)? == 0 {
                    fail!("invalid alignment assumption");
                }
                let t = self.ts.ptr(VOID);
                let ptr = self.body.expr(t, Op::Cast(ptr));
                let comma = self.id();
                let ptr = if self.eat(",") {
                    // How far the pointer is from an aligned address, with
                    // its side effects.
                    let offset = self.expr(2)?;
                    self.check_assign(LONG, offset)?;
                    if self.body.constant(self.p, &self.ts, offset).is_ok() {
                        ptr
                    } else {
                        self.body.expr(t, Op::Binary(comma, offset, ptr))
                    }
                } else {
                    ptr
                };
                self.expect(")")?;
                ptr
            }
            "__builtin_unreachable" | "__builtin_trap" => {
                self.pos += 1;
                self.expect("(")?;
                self.expect(")")?;
                self.body
                    .expr(VOID, Op::Unreachable(s == "__builtin_unreachable"))
            }
            "__builtin_alloca" => {
                self.pos += 1;
                self.expect("(")?;
                let n = self.expr(2)?;
                self.expect(")")?;
                if !self.body.ty(n).integer() {
                    fail!("invalid allocation size");
                }
                self.require_allocators()?;
                let t = self.ts.ptr(VOID);
                self.body.expr(t, Op::Alloca(n))
            }
            "__builtin_frame_address" => {
                self.pos += 1;
                self.expect("(")?;
                if self.const_expr()? != 0 {
                    fail!("only the current frame address is available");
                }
                self.expect(")")?;
                let t = self.ts.ptr(VOID);
                self.body.expr(t, Op::Frame)
            }
            "__atomic_load"
            | "__atomic_store"
            | "__atomic_exchange"
            | "__atomic_compare_exchange"
            | "__atomic_load_n"
            | "__atomic_store_n"
            | "__atomic_exchange_n"
            | "__atomic_compare_exchange_n"
            | "__atomic_thread_fence"
            | "__atomic_test_and_set"
            | "__atomic_clear"
            | "__atomic_signal_fence"
            | "__sync_bool_compare_and_swap"
            | "__sync_val_compare_and_swap"
            | "__sync_lock_test_and_set"
            | "__sync_lock_release" => self.atomic_builtin(s)?,
            s if atomic::gnu_rmw(s).is_some() => self.atomic_builtin(s)?,
            s if s.starts_with("__forge_atomic_") => self.atomic_builtin(s)?,
            "__sync_synchronize" => {
                self.pos += 1;
                self.expect("(")?;
                self.expect(")")?;
                self.body
                    .expr(VOID, Op::Fence(forge_ir::AtomicOrdering::SeqCst))
            }
            "__forge_va_start" => {
                self.pos += 1;
                self.expect("(")?;
                self.expect(")")?;
                let (id, _) = self.current.ok_or("va_start outside a function")?;
                if self.m.decls.func(id).sig.variadic_from.is_none() {
                    fail!("va_start requires a variadic function");
                }
                let ptr = self.ts.ptr(VOID);
                self.body.expr(ptr, Op::VaStart)
            }
            "__forge_va_arg" => {
                self.pos += 1;
                self.expect("(")?;
                let cursor = self.expr(2)?;
                self.expect(",")?;
                let t = self.type_name()?;
                self.expect(")")?;
                let base = self
                    .ts
                    .base(self.body.ty(cursor))
                    .ok_or("va_arg requires a va_list")?;
                let expected = if self.ts.apple {
                    8
                } else if self.ts.x86 {
                    24
                } else {
                    32
                };
                if self.ts.size(base) != expected {
                    fail!("va_arg requires a target va_list");
                }
                if !matches!(
                    t.plain(),
                    INT | UINT | LONG | ULONG | LLONG | ULLONG | I128 | U128 | DOUBLE | LDOUBLE64
                ) && !matches!(self.ts.kind(t), Kind::Ptr(_))
                    && !abi::variadic_words(&self.ts, t)
                    && !abi::variadic_indirect(&self.ts, t)
                {
                    fail!("unsupported variadic argument class");
                }
                self.body.expr(t, Op::VaArg(cursor))
            }
            "__builtin_offsetof" => {
                self.pos += 1;
                self.expect("(")?;
                let mut t = self.type_name()?;
                self.expect(",")?;
                let mut offset = 0i64;
                let mut variable = SmallVec::<[(E, Ty); 4]>::new();
                loop {
                    let name = self.name()?;
                    let f = self.field(t, name)?;
                    if f.bits.is_some() {
                        fail!("offsetof on bit-field");
                    }
                    offset = offset.wrapping_add(i64::from(f.offset));
                    t = f.ty;
                    while self.eat("[") {
                        let Kind::Array(elem, _) = self.ts.kind(t) else {
                            fail!("offsetof index requires an array");
                        };
                        let index = self.expr(1)?;
                        self.expect("]")?;
                        if !self.body.ty(index).integer() {
                            fail!("noninteger array index");
                        }
                        t = elem;
                        if let Ok(n) = self.body.constant(self.p, &self.ts, index) {
                            offset =
                                offset.wrapping_add(n.wrapping_mul(i64::from(self.ts.size(t))));
                        } else {
                            variable.push((index, t));
                        }
                    }
                    if !self.eat(".") {
                        break;
                    }
                }
                self.expect(")")?;
                let mut n = self.body.expr(ULONG, Op::Num(offset));
                // GNU C also takes the indices of a running program. Step
                // from the constant part as from an address.
                for (index, elem) in variable {
                    let ptr = self.ts.ptr(elem);
                    let from = self.body.expr(ptr, Op::Cast(n));
                    let to = self.body.expr(ptr, Op::Index(from, index));
                    n = self.body.expr(ULONG, Op::Cast(to));
                    self.body.check_depth(n)?;
                }
                return Ok(n);
            }
            "++" | "--" => {
                self.pos += 1;
                let a = self.unary()?;
                return self.step(a, s == "++", false);
            }
            "+" | "-" | "!" | "~" | "*" | "&" => {
                self.pos += 1;
                let e = self.unary()?;
                let t = self.body.ty(e);
                if s == "&" {
                    return self.address_of(e);
                }
                if s == "*" {
                    // Decay followed by indirection yields the original
                    // designator. Keep direct calls (including setjmp) direct.
                    if matches!(self.ts.kind(t), Kind::Func(_)) {
                        return Ok(e);
                    }
                    let t = self
                        .ts
                        .base(t)
                        .filter(|x| x.plain() != VOID)
                        .ok_or("dereference requires typed pointer")?;
                    return Ok(self.deref(t, e));
                }
                let lane = t.lanes().filter(|_| s != "!").map_or(t, |l| l.0);
                if !(lane.integer() || lane.float() && s != "~" || s == "!" && self.ts.scalar(t)) {
                    fail!("invalid unary operand");
                }
                let e = if s == "!" { self.truth(e) } else { e };
                return Ok(self
                    .body
                    .expr(if s == "!" { INT } else { t.promote() }, Op::Unary(id, e)));
            }
            "(" => {
                self.pos += 1;
                if self.peek() == "{" && self.current.is_some() {
                    let block = self.block(true)?;
                    self.expect(")")?;
                    let Stmt::Block(list) = &self.body.stmts[block as usize] else {
                        unreachable!()
                    };
                    let last = list.last().copied();
                    let value = if let Some(last) = last
                        && let Stmt::Eval(e) = self.body.stmts[last as usize]
                    {
                        let Stmt::Block(list) = &mut self.body.stmts[block as usize] else {
                            unreachable!()
                        };
                        list.pop();
                        e
                    } else {
                        NONE
                    };
                    let t = if value == NONE {
                        VOID
                    } else {
                        self.ts.decay(self.body.ty(value))
                    };
                    self.body.expr(t, Op::Block(block, value))
                } else if self.starts_type() {
                    let mut t = self.type_name()?;
                    self.expect(")")?;
                    if self.peek() == "{" {
                        let init = self.initializer(&mut t)?;
                        if self.current.is_none() {
                            let (data, relocs) = self.data(t, Some(init))?;
                            let id = self.m.decls.anon_data(
                                DataKind::Writable,
                                self.ts.align(t),
                                data,
                                relocs,
                            );
                            self.body.expr(t, Op::Global(Symbol::Data(id)))
                        } else {
                            self.body.expr(t, Op::Compound(init))
                        }
                    } else {
                        let v = self.unary()?;
                        // GNU C allows a cast to the same structure or union type.
                        if matches!(self.ts.kind(t), Kind::Record(_))
                            && self.ts.compatible(t, self.body.ty(v))
                        {
                            return Ok(self.body.expr(t.plain(), Op::Cast(v)));
                        }
                        let from = self.body.ty(v);
                        if t != VOID && (t.lanes().is_some() || from.lanes().is_some()) {
                            // The same bits, also as an integer of that size.
                            let class = |t: Ty| t.lanes().is_some() || t.integer();
                            if !class(t) || !class(from) || self.ts.size(t) != self.ts.size(from) {
                                fail!("invalid cast of a vector");
                            }
                            return Ok(self.body.expr(t.plain(), Op::Cast(v)));
                        }
                        if t != VOID
                            && (!self.ts.scalar(t)
                                || !self.ts.scalar(self.body.ty(v))
                                || matches!(self.ts.kind(t), Kind::Array(..) | Kind::Func(_)))
                        {
                            fail!("invalid cast");
                        }
                        let v = if t.plain() == BOOL { self.truth(v) } else { v };
                        return Ok(self.body.expr(t.plain(), Op::Cast(v)));
                    }
                } else {
                    let e = self.expr(1)?;
                    self.expect(")")?;
                    e
                }
            }
            _ if s.starts_with('"') => {
                let data = self.string()?;
                let t = self.ts.array(self.ts.char_ty, data.len() as u32)?;
                let id = self.m.decls.anon_const(1, data, vec![]);
                self.literals.insert(id);
                self.body.expr(t, Op::Global(Symbol::Data(id)))
            }
            _ if s.starts_with('\'') => {
                self.pos += 1;
                let c = literal(s)?;
                if c.len() != 1 {
                    fail!("unsupported multibyte character constant");
                }
                self.body
                    .expr(INT, Op::Num(self.ts.char_ty.truncate(c[0] as i64)))
            }
            _ if s
                .as_bytes()
                .first()
                .is_some_and(|x| x.is_ascii_digit() || *x == b'.') =>
            {
                self.pos += 1;
                let text = crate::lex::digits(s, self.c23)?;
                let s = text.as_ref();
                let hex = s.starts_with("0x") || s.starts_with("0X");
                let exponent = if hex { ['p', 'P'] } else { ['e', 'E'] };
                if s.contains('.') || s.contains(exponent) {
                    let (ty, digits) = if let Some(v) = s.strip_suffix(['f', 'F']) {
                        (FLOAT, v)
                    } else if let Some(v) = s.strip_suffix(['l', 'L']) {
                        if !self.ts.ld64 {
                            fail!(
                                "long double literal requires binary128 support or explicit -mlong-double-64"
                            );
                        }
                        (LDOUBLE64, v)
                    } else {
                        (DOUBLE, s)
                    };
                    let value = if hex {
                        hex_float(digits, ty == FLOAT)
                    } else if ty == FLOAT {
                        digits.parse::<f32>().ok().map(f64::from)
                    } else {
                        digits.parse::<f64>().ok()
                    }
                    .ok_or_else(|| format!("unsupported floating literal '{s}'"))?;
                    self.body.expr(ty, Op::Real(value))
                } else {
                    let (v, u, w) = number(s)?;
                    self.body.expr(
                        match (u, w) {
                            (_, true)
                                if s.trim_end_matches(['u', 'U']).ends_with("ll")
                                    || s.trim_end_matches(['u', 'U']).ends_with("LL") =>
                            {
                                if u {
                                    ULLONG
                                } else {
                                    LLONG
                                }
                            }
                            (true, true) => ULONG,
                            (false, true) => LONG,
                            (true, false) => UINT,
                            _ => INT,
                        },
                        Op::Num(v as i64),
                    )
                }
            }
            _ if s.starts_with("__builtin_")
                && let Some(e) = self.floating_builtin(&s["__builtin_".len()..])? =>
            {
                e
            }
            _ if ident(s) => {
                self.name()?;
                match self.lookup(id) {
                    Some(Binding::Enum(v)) => self
                        .body
                        .expr(if v > i32::MAX as i64 { UINT } else { INT }, Op::Num(v)),
                    Some(Binding::Object(t, op)) => {
                        if let Op::Global(Symbol::Func(id)) = op
                            && let Some(imports) = &mut self.binary64
                        {
                            imports
                                .references
                                .entry(id)
                                .or_insert(self.tokens[self.pos - 1]);
                        }
                        let e = self.body.expr(t, op);
                        if self.ts.noreturn.contains(&id) {
                            self.body.noreturn.insert(e);
                        }
                        if let Op::Global(Symbol::Func(f)) = op
                            && self.provisional.get(&f).is_some_and(|&name| name != id)
                        {
                            // It would be the inline definition again.
                            fail!("unsupported second name of an extern inline function");
                        }
                        e
                    }
                    None if let Some(intrinsic) = self.processor_intrinsic(s) => {
                        self.call_processor(s, intrinsic)?
                    }
                    _ => fail!("undeclared identifier or unsupported syntax '{s}'"),
                }
            }
            _ => fail!("expected expression, found '{s}'"),
        };
        loop {
            self.body.check_depth(a)?;
            let ty = self.body.ty(a);
            match self.peek() {
                "(" => {
                    let site = self.tokens[self.pos];
                    self.pos += 1;
                    let proto = self
                        .ts
                        .function(ty)
                        .ok_or("called expression is not a function")?;
                    if self.ts.incomplete_signature(proto) {
                        fail!("incomplete record in function signature");
                    }
                    let mut args = SmallVec::new();
                    if !self.eat(")") {
                        let mut pack = vec![];
                        loop {
                            if let Some(more) = self.argument_pack()? {
                                pack = more;
                                pack.reverse();
                                if pack.is_empty() {
                                    self.pos += 1;
                                    break;
                                }
                            }
                            let mut b = match pack.pop() {
                                Some(e) => e,
                                None => self.expr(2)?,
                            };
                            let f = &self.ts.protos[proto as usize];
                            if let Some(param) = f.params.get(args.len()) {
                                let t = param.1;
                                // Such a call cannot be reached, see
                                // Types::check_layout.
                                let from = self.body.ty(b);
                                let unused = t.layout_only() && (from.integer() || from.float());
                                let whole = match unused {
                                    true => Ok(()),
                                    false => self.check_assign(t, b),
                                };
                                if whole.is_err() && self.ts.transparent.contains(&t.plain()) {
                                    let member = self.transparent_member(t, b).ok_or(
                                        "no member of the transparent union has the type of the argument",
                                    )?;
                                    if !self.ts.aggregate(member) {
                                        b = self.body.expr(member.plain(), Op::Cast(b));
                                    }
                                } else {
                                    whole?;
                                }
                            } else if f.unspecified {
                                let ty = self.ts.decay(self.body.ty(b));
                                if ty == VOID
                                    || ty.layout_only()
                                    || ty.lanes().is_some()
                                    || self.ts.size(ty) == 0
                                {
                                    fail!("invalid argument to function without prototype");
                                }
                            } else if !f.var {
                                fail!("too many arguments");
                            } else if !self.ts.scalar(self.body.ty(b))
                                && !abi::variadic_words(&self.ts, self.body.ty(b))
                                && !abi::variadic_indirect(&self.ts, self.body.ty(b))
                            {
                                fail!("variadic aggregate arguments are unsupported");
                            }
                            args.push(b);
                            if !pack.is_empty() {
                                continue;
                            }
                            if self.eat(")") {
                                break;
                            }
                            self.expect(",")?;
                        }
                    }
                    let f = &self.ts.protos[proto as usize];
                    if args.len() < f.params.len() {
                        fail!("missing function arguments");
                    }
                    let ret = f.ret;
                    // Keep the promoted types (including aggregates) on
                    // the call site without turning () into a prototype.
                    let proto = if f.unspecified && !args.is_empty() {
                        let params = args
                            .iter()
                            .map(|&e| (0, self.ts.decay(self.body.ty(e)).default_argument()))
                            .collect();
                        let index = self.ts.protos.len() as u32;
                        self.ts.protos.push(Prototype {
                            ret,
                            params,
                            var: false,
                            unspecified: true,
                        });
                        index
                    } else {
                        proto
                    };
                    let i = self.body.args.len() as u32;
                    self.note_format(a, proto, &args, site);
                    let value = self.library_value(s, a, &args);
                    let (callee, proto) = self.forward(s, a, proto, &args)?;
                    self.body.args.push(args);
                    a = self.body.expr(ret, Op::Call(callee, proto, i));
                    if let Some(n) = value {
                        self.body.folded.insert(a, n);
                    }
                }
                "[" => {
                    self.pos += 1;
                    let b = self.expr(1)?;
                    self.expect("]")?;
                    a = self.lanes_in_memory(a)?;
                    let (ptr, index) = if self.ts.base(self.body.ty(a)).is_some() {
                        (a, b)
                    } else {
                        (b, a)
                    };
                    let elem = self
                        .ts
                        .base(self.body.ty(ptr))
                        .filter(|&t| self.ts.size(t) > 0)
                        .ok_or("subscript requires complete element type")?;
                    if !self.body.ty(index).integer() {
                        fail!("noninteger array index");
                    }
                    let addr = self
                        .body
                        .expr(self.ts.decay(self.body.ty(ptr)), Op::Index(ptr, index));
                    a = self.deref(elem, addr);
                }
                "." | "->" => {
                    if self.eat("->") {
                        let base = self.ts.base(ty).ok_or("expected pointer before '->'")?;
                        a = self.body.expr(base, Op::Deref(a));
                    } else {
                        self.pos += 1;
                    }
                    let name = self.name()?;
                    let t = self.body.ty(a);
                    let f = self.field(t, name)?;
                    if f.bits.is_some() && t.0 & VOL != 0 {
                        fail!("volatile bit-field access is unsupported");
                    }
                    a = self.body.expr(
                        self.ts.qualified(f.ty, t.0 & (CONST | VOL))?,
                        Op::Member(a, f),
                    );
                }
                "++" | "--" => {
                    let inc = self.peek() == "++";
                    self.pos += 1;
                    a = self.step(a, inc, true)?;
                }
                _ => break,
            }
        }
        Ok(a)
    }

    fn initializer(&mut self, ty: &mut Ty) -> Res<u32> {
        let mut v = vec![];
        self.init_at(ty, 0, &mut v, &mut Map::default())?;
        let id = self.body.inits.len() as u32;
        self.body.inits.push(v);
        Ok(id)
    }
    fn init_at(
        &mut self,
        t: &mut Ty,
        off: u32,
        v: &mut Vec<Init>,
        active: &mut Map<(Ty, u32), u32>,
    ) -> Res<()> {
        self.nested(|p| p.init_at_inner(t, off, v, active))
    }
    fn init_at_inner(
        &mut self,
        t: &mut Ty,
        off: u32,
        v: &mut Vec<Init>,
        active: &mut Map<(Ty, u32), u32>,
    ) -> Res<()> {
        if let Kind::Array(elem, n) = self.ts.kind(*t)
            && matches!(elem.plain(), I8 | U8 | SCHAR_PLAIN | UCHAR_PLAIN)
            && self.peek().starts_with('"')
        {
            let bytes = self.string()?;
            if let Some(n) = n {
                if n as usize + 1 < bytes.len() {
                    fail!("string too long for array");
                }
            } else {
                *t = self.ts.array(elem, bytes.len() as u32)?;
            }
            for (i, c) in bytes
                .into_iter()
                .take(self.ts.size(*t) as usize)
                .enumerate()
            {
                v.push(Init {
                    off: off + i as u32,
                    ty: elem,
                    expr: self.body.expr(INT, Op::Num(c as i64)),
                    bits: None,
                });
            }
            return Ok(());
        }
        if t.lanes().is_some() && self.peek() == "{" {
            let expr = self.vector_literal(*t)?;
            v.push(Init {
                off,
                ty: *t,
                expr,
                bits: None,
            });
            return Ok(());
        }
        if !self.eat("{") {
            if matches!(self.ts.kind(*t), Kind::Array(..)) {
                fail!("expected brace or string array initializer");
            }
            let e = self.expr(2)?;
            self.check_assign(*t, e)?;
            v.push(Init {
                off,
                ty: *t,
                expr: e,
                bits: None,
            });
            return Ok(());
        }
        if self.c23 && self.eat("}") {
            if !self.ts.complete_object(*t) {
                fail!("empty initializer for incomplete type");
            }
            // A whole aggregate is cleared before individual writes. If
            // an enclosing aggregate copy preceded this subobject, clear
            // that piece again. A scalar needs an ordinary zero expression
            // for bit-field writes, static data and register locals.
            if !self.ts.aggregate(*t) {
                let expr = self.body.expr(INT, Op::Num(0));
                v.push(Init {
                    off,
                    ty: *t,
                    expr,
                    bits: None,
                });
            } else if v.iter().any(|entry| {
                entry.expr != NONE
                    && self.ts.aggregate(entry.ty)
                    && entry.off <= off
                    && off < entry.off + self.ts.size(entry.ty)
            }) {
                v.push(Init {
                    off,
                    ty: *t,
                    expr: NONE,
                    bits: None,
                });
            }
            return Ok(());
        }
        if self.string_array(*t) {
            self.init_at(t, off, v, active)?;
            self.eat(",");
            return self.expect("}");
        }
        // Each frame points at the next child of one enclosing aggregate.
        // Keep the entire path after a designator or an elided brace.
        let mut path = InitPath::new();
        path.push((*t, off, 0));
        let mut count = 0;
        let mut high_water = off;
        let first = v.len();
        if self.peek() == "}" {
            fail!("empty initializer is unsupported in C99 and C11");
        }
        while !self.eat("}") {
            let designated = matches!(self.peek(), "." | "[");
            if designated {
                path.truncate(1);
            }
            let mut ranges = range::Ranges::default();
            let mut field = if designated {
                self.designated(&mut path, &mut ranges)?
            } else {
                self.next_child(path.last_mut().unwrap(), false)?
            };
            if designated {
                while matches!(self.peek(), "." | "[") {
                    path.push((field.ty, field.offset, 0));
                    field = self.designated(&mut path, &mut ranges)?;
                }
                self.expect("=")?;
            }
            count = count.max(path[0].2);
            let mut value = None;
            while self.ts.aggregate(field.ty)
                && (value.is_some() || self.peek() != "{" && !self.string_array(field.ty))
            {
                if self.ts.record(field.ty).is_some()
                    && (value.is_some() || !self.peek().starts_with('"'))
                {
                    let e = if let Some(e) = value {
                        e
                    } else {
                        self.expr(2)?
                    };
                    value = Some(e);
                    if self.ts.compatible(field.ty, self.body.ty(e)) {
                        break;
                    }
                }
                path.push((field.ty, field.offset, 0));
                field = self.next_child(path.last_mut().unwrap(), false)?;
            }
            let Field {
                mut ty,
                offset: pos,
                bits,
                ..
            } = field;
            ranges.select(&self.ts, &path, field, active).replace(
                &self.ts,
                v,
                first,
                &mut high_water,
            );
            let mark = v.len();
            if let Some(expr) = value {
                self.check_assign(ty, expr)?;
                if self.ts.record(ty).is_some_and(|r| r.union) {
                    // A whole-union copy has no known active member.
                    active.insert((ty, pos), 0);
                }
                v.push(Init {
                    off: pos,
                    ty,
                    expr,
                    bits,
                });
            } else {
                self.init_at(&mut ty, pos, v, active)?;
            }
            if bits.is_some() {
                if mark + 1 != v.len() {
                    fail!("invalid bit-field initializer");
                }
                v[mark].bits = bits;
            }
            ranges.expand(
                &self.ts,
                &mut path,
                field,
                (v, mark),
                active,
                &mut self.range_entries_left,
            )?;
            while path.len() > 1 {
                let &(parent, _, next) = path.last().unwrap();
                let done = match self.ts.kind(parent) {
                    Kind::Array(_, n) => n.is_some_and(|len| next >= len),
                    Kind::Record(r) => {
                        let r = &self.ts.records[r as usize];
                        r.union || next as usize >= r.fields.len()
                    }
                    _ => true,
                };
                if !done {
                    break;
                }
                path.pop();
            }
            if !self.eat(",") {
                self.expect("}")?;
                break;
            }
        }
        if let Kind::Array(a, None) = self.ts.kind(*t) {
            *t = self.ts.array(a, count)?;
        }
        Ok(())
    }
    fn string_array(&self, ty: Ty) -> bool {
        matches!(self.ts.kind(ty), Kind::Array(a, _) if matches!(a.plain(), I8 | U8 | SCHAR_PLAIN | UCHAR_PLAIN))
            && self.peek().starts_with('"')
    }
    // A promoted name may cross several unnamed records. Keep each frame
    // so the next positional initializer resumes after the designated field.
    fn designated(&mut self, path: &mut InitPath, ranges: &mut range::Ranges) -> Res<Field> {
        if self.eat("[") {
            let frame = path.last_mut().unwrap();
            let Kind::Array(ty, _) = self.ts.kind(frame.0) else {
                fail!("expected array for index designator")
            };
            let lo = u32::try_from(self.const_expr()?).map_err(|_| "invalid index")?;
            frame.2 = lo;
            let first = self.next_child(frame, false)?;
            if self.eat("...") {
                let hi = u32::try_from(self.const_expr()?).map_err(|_| "invalid index")?;
                if hi < lo {
                    fail!("invalid initializer range");
                }
                frame.2 = hi;
                self.next_child(frame, false)?;
                ranges.add(
                    path.len(),
                    hi - lo,
                    self.ts.size(ty),
                    self.range_entries_left,
                )?;
            }
            self.expect("]")?;
            return Ok(first);
        }
        if self.peek() == "." {
            let name = self.tokens[self.pos + 1].id;
            loop {
                let frame = path.last_mut().unwrap();
                let record = self
                    .ts
                    .record(frame.0)
                    .ok_or("expected record for field designator")?;
                let &n = record.names.get(&name).ok_or("unknown designator")?;
                if !record.anonymous.contains(&n) {
                    break;
                }
                let child = record.fields[n as usize];
                frame.2 = n + 1;
                let start = frame.1 + child.offset;
                path.push((child.ty, start, 0));
            }
        }
        self.next_child(path.last_mut().unwrap(), true)
    }
    fn next_child(&mut self, frame: &mut (Ty, u32, u32), designated: bool) -> Res<Field> {
        let (parent, start, mut n) = *frame;
        let field = match self.ts.kind(parent) {
            Kind::Array(ty, len) => {
                let stride = self.ts.size(ty);
                if len.is_some_and(|len| n >= len) || n >= i32::MAX as u32 / stride {
                    fail!("initializer index outside array");
                }
                Field {
                    align: self.ts.align(ty),
                    ty,
                    offset: start + n * stride,
                    bits: None,
                }
            }
            Kind::Record(r) => {
                if designated {
                    self.expect(".")?;
                    let name = self.name()?;
                    n = *self.ts.records[r as usize]
                        .names
                        .get(&name)
                        .ok_or("unknown designator")?;
                }
                let r = &self.ts.records[r as usize];
                if r.union && frame.2 != 0 && !designated {
                    fail!("excess union initializer");
                }
                let mut f = *r
                    .fields
                    .get(n as usize)
                    .ok_or("excess record initializer")?;
                if self.ts.size(f.ty) == 0 {
                    fail!("flexible member initializer is unsupported");
                }
                f.offset += start;
                f
            }
            _ if n > 0 || designated => fail!("excess scalar initializer"),
            _ => Field {
                align: self.ts.align(parent),
                ty: parent,
                offset: start,
                bits: None,
            },
        };
        frame.2 = n + 1;
        Ok(field)
    }
    // The symbol and offset of a constant address: a pointer, an array, a
    // function or an integer that is as wide as a pointer.
    fn relocation(&self, e: E) -> Res<(Symbol, i64)> {
        let Expr { ty, op, .. } = self.body.get(e);
        let (a, b, sign) = match op {
            // Arrays and functions stand for their address. The value of
            // any other object is not constant.
            Op::Global(_) | Op::Member(..) | Op::Deref(_)
                if matches!(self.ts.kind(ty), Kind::Array(..) | Kind::Func(_)) =>
            {
                return self.place(e);
            }
            Op::Global(_) | Op::Member(..) | Op::Deref(_) => {
                fail!("pointer initializer must be an address constant")
            }
            Op::Addr(a) => return self.place(a),
            // A narrower integer loses a part of the address.
            Op::Cast(a) | Op::Expect(a, _) if self.ts.size(ty) == 8 && !ty.float() => {
                return self.relocation(a);
            }
            Op::Cond(a, b, c) => {
                return self.relocation(if self.required_integer(a)? != 0 { b } else { c });
            }
            Op::Index(a, b) => (a, b, 1),
            Op::Binary(id, a, b) => match self.p.get(id) {
                "+" if self.ts.base(self.body.ty(a)).is_none() => (b, a, 1),
                "+" => (a, b, 1),
                "-" => (a, b, -1),
                _ => fail!("invalid address constant"),
            },
            _ => fail!("unsupported address constant"),
        };
        let base = self
            .ts
            .base(self.body.ty(a))
            .ok_or("invalid address base")?;
        let (s, o) = self.relocation(a)?;
        let n = self.ts.size(base);
        if n != 1 && self.ts.base(self.body.ty(b)).is_some() {
            fail!("a difference of pointers is not an address constant");
        }
        Ok((s, o + sign * self.required_integer(b)? * n as i64))
    }
    // The symbol and offset of a static object or a function.
    fn place(&self, e: E) -> Res<(Symbol, i64)> {
        match self.body.get(e).op {
            Op::Global(s) => {
                self.ts.check_symbol(s)?;
                if matches!(s, Symbol::Data(id) if self.ts.thread_local.contains(&id)) {
                    fail!("thread-local address in static initializer");
                }
                Ok((s, 0))
            }
            Op::Deref(a) => self.relocation(a),
            Op::Member(a, f) if f.bits.is_none() => {
                let (s, o) = self.place(a)?;
                Ok((s, o + f.offset as i64))
            }
            _ => fail!("unsupported address constant"),
        }
    }
    // The bits of a numeric constant in an object of type ty.
    fn constant_bits(&self, ty: Ty, e: E) -> Res<i64> {
        if ty.float() {
            let v = ConstUse::required(|usage| self.body.real(self.p, &self.ts, e, ty, usage))?;
            return Ok(if ty.plain() == FLOAT {
                i64::from((v as f32).to_bits())
            } else {
                v.to_bits() as i64
            });
        }
        if ty.integer() && self.body.ty(e).float() {
            return ConstUse::required(|usage| {
                self.body.real_to_int(self.p, &self.ts, e, ty, usage)
            });
        }
        Ok(ty.truncate(self.required_integer(e)?))
    }
    fn constant_lanes(&self, e: E, out: &mut [u8]) -> Res<()> {
        match self.body.get(e).op {
            Op::Cast(a) if self.body.ty(a).lanes().is_some() => self.constant_lanes(a, out),
            Op::Compound(i) if let [Init { expr, .. }] = self.body.inits[i as usize][..] => {
                self.constant_lanes(expr, out)
            }
            Op::Lanes(args) => {
                let (lane, _) = self.body.ty(e).lanes().unwrap();
                let lanes = out.chunks_mut(self.ts.size(lane) as usize);
                for (&arg, out) in self.body.args[args as usize].iter().zip(lanes) {
                    let bits = self.constant_bits(lane, arg)?.to_le_bytes();
                    out.copy_from_slice(&bits[..out.len()]);
                }
                Ok(())
            }
            _ => fail!("nonconstant static initializer"),
        }
    }
    fn data(&self, t: Ty, init: Option<u32>) -> Res<(Vec<u8>, Vec<DataReloc>)> {
        let mut buf = vec![0; self.ts.size(t) as usize];
        let mut relocs = vec![];
        if let Some(i) = init {
            for &Init {
                off,
                ty,
                expr: e,
                bits,
            } in &self.body.inits[i as usize]
            {
                if self.ts.aggregate(ty) {
                    fail!("unsupported static aggregate copy");
                }
                if ty.lanes().is_some() {
                    self.constant_lanes(e, &mut buf[off as usize..])?;
                    continue;
                }
                if ty.wide() {
                    let value = ConstUse::required(|usage| {
                        if self.body.ty(e).float() {
                            self.body.real_to_bits(self.p, &self.ts, e, ty, usage)
                        } else {
                            self.body.integer_bits(self.p, &self.ts, e, usage)
                        }
                    })?;
                    buf.get_mut(off as usize..off as usize + 16)
                        .ok_or("initializer out of bounds")?
                        .copy_from_slice(&value.to_le_bytes());
                    continue;
                }
                let known = self.constant_bits(ty, e);
                let value = if ty.float() || ty.integer() && self.body.ty(e).float() {
                    known?
                } else if let Ok(n) = known {
                    n
                } else if self.ts.size(ty) == 8 && bits.is_none() {
                    let (target, addend) = self.relocation(e).map_err(|err| {
                        if ty.integer() {
                            "nonconstant static initializer".into()
                        } else {
                            err
                        }
                    })?;
                    relocs.push(DataReloc {
                        offset: off,
                        target,
                        addend,
                        rel32: false,
                    });
                    continue;
                } else {
                    fail!("nonconstant static initializer");
                };
                if let Some(bits) = bits {
                    for chunk in bits.chunks() {
                        let start = off as usize + chunk.offset as usize;
                        let word = ((value as u64 >> chunk.consumed) << chunk.shift) & chunk.mask;
                        for (dst, byte) in buf[start..][..chunk.ty.bytes() as usize]
                            .iter_mut()
                            .zip(word.to_le_bytes())
                        {
                            *dst |= byte;
                        }
                    }
                    continue;
                }
                let n = self.ts.size(ty) as usize;
                buf.get_mut(off as usize..off as usize + n)
                    .ok_or("initializer out of bounds")?
                    .copy_from_slice(&value.to_le_bytes()[..n]);
            }
        }
        Ok((buf, relocs))
    }
    fn parens(&mut self) -> Res<E> {
        self.expect("(")?;
        let e = self.expr(1)?;
        self.expect(")")?;
        if !self.ts.scalar(self.body.ty(e)) {
            fail!("expected scalar condition");
        }
        Ok(e)
    }
    fn block(&mut self, nested: bool) -> Res<S> {
        self.expect("{")?;
        let head = self.lifetime.head;
        if nested {
            self.scopes.push(Scope::default());
        }
        let undefined = self.undefined.len();
        let mut list = vec![];
        while !self.eat("}") {
            let s = if self.attribute_statement()? {
                NONE
            } else if self.starts_type()
                || self.peek().starts_with("#pragma GCC visibility ")
                || matches!(
                    self.peek(),
                    "_Static_assert" | "__forge_pack" | "__forge_target"
                )
            {
                self.declaration()?
            } else {
                self.statement()?
            };
            if s != NONE {
                list.push(s);
            }
        }
        if nested {
            self.scopes.pop();
        }
        self.undefined.truncate(undefined);
        let s = self.body.stmt(Stmt::Block(list));
        self.lifetime.leave(&mut self.body, s, head);
        Ok(s)
    }
    // `__attribute__((fallthrough));`: the empty statement with attributes.
    fn attribute_statement(&mut self) -> Res<bool> {
        if !self.bracket_attributes() && !matches!(self.peek(), "__attribute__" | "__attribute") {
            return Ok(false);
        }
        let start = self.pos;
        self.attributes(&mut Attributes::default())?;
        let empty = self.eat(";");
        if !empty {
            self.pos = start;
        }
        Ok(empty)
    }
    fn statement(&mut self) -> Res<S> {
        self.nested(Self::statement_inner)
    }
    fn statement_inner(&mut self) -> Res<S> {
        // Labels prefix one statement. They neither introduce a scope
        // nor consume one parser or lowering frame per label.
        let mut labels = Vec::new();
        loop {
            let label = match self.peek() {
                "case" => {
                    self.pos += 1;
                    Stmt::Case(Some(self.const_expr()?))
                }
                "default" => {
                    self.pos += 1;
                    Stmt::Case(None)
                }
                _ if ident(self.peek()) && self.look() == ":" => Stmt::Label(self.name()?),
                _ => break,
            };
            self.expect(":")?;
            if labels.len() >= MAX_CHAIN {
                fail!("label count limit exceeded");
            }
            let case = matches!(label, Stmt::Case(_));
            if case && self.lifetime.head != self.lifetime.case {
                fail!("case bypasses initialization of a cleanup variable");
            }
            if let Stmt::Label(name) = label
                && self.lifetime.head != 0
            {
                self.lifetime.labels.insert(name, self.lifetime.head);
            }
            self.skippable_declarations(case);
            labels.push(self.body.stmt(label));
            if !case {
                self.attributes(&mut Attributes::default())?;
            }
        }
        let stmt = self.unlabeled()?;
        if labels.is_empty() {
            return Ok(stmt);
        }
        labels.push(stmt);
        Ok(self.body.stmt(Stmt::Block(labels)))
    }
    // A jump to this label may enter the scope of the declarations before
    // it. The cases of a switch that itself follows a declaration cannot.
    fn skippable_declarations(&mut self, case: bool) {
        for &(s, switches) in &self.undefined {
            if (!case || switches >= self.switches)
                && let Stmt::Indeterminate(_, dominates) = &mut self.body.stmts[s as usize]
            {
                *dominates = false;
            }
        }
    }
    fn unlabeled(&mut self) -> Res<S> {
        if self.attribute_statement()? {
            return Ok(NONE);
        }
        let head = self.lifetime.head;
        let s = match self.peek() {
            "asm" | "__asm" | "__asm__" => self.assembly()?,
            "{" => return self.block(true),
            ";" => {
                self.pos += 1;
                return Ok(NONE);
            }
            "if" => {
                let mut arms = SmallVec::new();
                while self.eat("if") {
                    if arms.len() >= MAX_CHAIN {
                        fail!("branch count limit exceeded");
                    }
                    arms.push((self.parens()?, self.statement()?));
                    if !self.eat("else") {
                        return Ok(self.body.stmt(Stmt::If(arms, NONE)));
                    }
                }
                Stmt::If(arms, self.statement()?)
            }
            "while" => {
                self.pos += 1;
                let cond = self.parens()?;
                let body = self.controlled_body(false)?;
                Stmt::Loop {
                    pre: NONE,
                    cond,
                    body,
                    step: NONE,
                    post: false,
                }
            }
            "do" => {
                self.pos += 1;
                let body = self.controlled_body(false)?;
                self.expect("while")?;
                let cond = self.parens()?;
                self.expect(";")?;
                Stmt::Loop {
                    pre: NONE,
                    cond,
                    body,
                    step: NONE,
                    post: true,
                }
            }
            "for" => {
                self.pos += 1;
                self.expect("(")?;
                self.scopes.push(Scope::default());
                let pre = if self.starts_type() {
                    self.declaration()?
                } else if self.eat(";") {
                    NONE
                } else {
                    let e = self.expr(1)?;
                    self.expect(";")?;
                    self.body.stmt(Stmt::Eval(e))
                };
                let cond = if self.eat(";") {
                    NONE
                } else {
                    let e = self.expr(1)?;
                    self.expect(";")?;
                    if !self.ts.scalar(self.body.ty(e)) {
                        fail!("invalid for condition");
                    }
                    e
                };
                let step = if self.eat(")") {
                    NONE
                } else {
                    let e = self.expr(1)?;
                    self.expect(")")?;
                    e
                };
                let body = self.controlled_body(false)?;
                self.scopes.pop();
                Stmt::Loop {
                    pre,
                    cond,
                    body,
                    step,
                    post: false,
                }
            }
            "switch" => {
                self.pos += 1;
                let e = self.parens()?;
                if self.body.ty(e).wide() {
                    fail!("unsupported 128-bit switch");
                }
                if !self.body.ty(e).integer() {
                    fail!("expected integer switch");
                }
                self.switches += 1;
                let body = self.controlled_body(true)?;
                self.switches -= 1;
                Stmt::Switch(e, body)
            }
            "break" => {
                self.pos += 1;
                self.expect(";")?;
                Stmt::Break
            }
            "continue" => {
                self.pos += 1;
                self.expect(";")?;
                Stmt::Continue
            }
            "goto" => {
                self.pos += 1;
                let jump = if self.eat("*") {
                    let e = self.expr(1)?;
                    if self.ts.base(self.body.ty(e)).is_none() {
                        fail!("computed goto requires a pointer");
                    }
                    Stmt::Indirect(e)
                } else {
                    Stmt::Goto(self.name()?)
                };
                self.expect(";")?;
                jump
            }
            "return" => {
                self.pos += 1;
                if self.eat(";") {
                    if self.result != VOID {
                        fail!("missing return value");
                    }
                    Stmt::Ret(NONE)
                } else {
                    let e = self.expr(1)?;
                    self.check_assign(self.result, e)?;
                    self.expect(";")?;
                    Stmt::Ret(e)
                }
            }
            _ => {
                let e = self.expr(1)?;
                self.expect(";")?;
                Stmt::Eval(e)
            }
        };
        let s = self.body.stmt(s);
        let life = &mut self.lifetime;
        match self.body.stmts[s as usize] {
            Stmt::Loop { .. } => life.leave(&mut self.body, s, head),
            Stmt::Ret(_) | Stmt::Goto(_) => life.edge(&mut self.body, s, 0),
            Stmt::Continue => life.edge(&mut self.body, s, life.again),
            Stmt::Break => life.edge(&mut self.body, s, life.stop),
            _ => {}
        }
        Ok(s)
    }
}
