//! Hosted Linux libc still uses its platform long-double ABI when a TU
//! opts into -mlong-double-64. Adapt standard calls at that boundary, not
//! user functions or the platform declarations visible to C type checking.
use super::*;
use forge_ir::{DataId, InstData};

#[derive(Default)]
pub(super) struct Imports {
    // Block-scope extern declarations can outlive their C bindings in IR.
    protos: Map<FuncId, u32>,
    pub(super) references: Map<FuncId, Tok>,
    pub(super) inline: Set<FuncId>,
    pub(super) asm_data: Set<DataId>,
    system_files: Set<u16>,
    platform: Set<FuncId>,
    calls: Vec<(FuncId, FormatUse, Tok)>,
}

enum FormatUse {
    Monetary,
    Dynamic,
    Print(DataId),
    Scan {
        original: DataId,
        target: DataId,
        start: usize,
        bytes: Vec<u8>,
    },
}

#[derive(Clone, Copy)]
enum Format {
    Print,
    Scan { gnu: bool },
    Monetary,
}

impl Parser<'_> {
    // glibc's x86 iscanonical selects float, then double, then falls
    // back to __iscanonicall. There is no double symbol to redirect to.
    // Drop that fallback only after a size test has selected an earlier
    // arm. Actual calls and addresses still require the ABI diagnostic.
    pub(super) fn binary64_conditional(&self, test: E, yes: E, no: E) -> Op {
        if self.binary64.is_some()
            && let Op::Binary(op, x, y) = self.body.get(test).op
            && self.p.get(op) == "=="
            && self.body.ty(x) == ULONG
            && self.body.ty(y) == ULONG
            && let (Op::Num(x), Op::Num(y)) = (self.body.get(x).op, self.body.get(y).op)
            && x == y
        {
            let last = match self.body.get(no).op {
                Op::Cond(_, _, fallback) => fallback,
                _ => no,
            };
            if let Op::Call(callee, ..) = self.body.get(last).op
                && let Op::Global(Symbol::Func(id)) = self.body.get(callee).op
                && self.m.decls.func(id).name == "__iscanonicall"
            {
                return Op::Cast(yes);
            }
        }
        Op::Cond(test, yes, no)
    }

    // The same macro written with _Generic. The association for double,
    // which is the default one, does for a binary64 long double.
    pub(super) fn binary64_association(&self, selected: E, fallback: Option<E>) -> E {
        match (self.body.get(selected).op, fallback) {
            (Op::Call(callee, ..), Some(fallback))
                if self.binary64.is_some()
                    && let Op::Global(Symbol::Func(id)) = self.body.get(callee).op
                    && self.m.decls.func(id).name == "__iscanonicall" =>
            {
                fallback
            }
            _ => selected,
        }
    }

    pub(super) fn note_format(&mut self, callee: E, proto: u32, args: &[E], site: Tok) {
        if self.binary64.is_none() {
            return;
        }
        let f = &self.ts.protos[proto as usize];
        if !f.var {
            return;
        }
        let mut op = self.body.get(callee).op;
        while let Op::Addr(e) | Op::Deref(e) | Op::Cast(e) = op {
            op = self.body.get(e).op;
        }
        let Op::Global(Symbol::Func(id)) = op else {
            return;
        };
        let (kind, index) = match self.m.decls.func(id).name.as_str() {
            "printf" => (Format::Print, 0),
            "fprintf" | "sprintf" | "dprintf" | "asprintf" | "__asprintf" => (Format::Print, 1),
            "snprintf" => (Format::Print, 2),
            "strfmon" => (Format::Monetary, 2),
            "strfmon_l" => (Format::Monetary, 3),
            "scanf" => (Format::Scan { gnu: true }, 0),
            "fscanf" | "sscanf" => (Format::Scan { gnu: true }, 1),
            "__isoc99_scanf" | "__isoc23_scanf" => (Format::Scan { gnu: false }, 0),
            "__isoc99_fscanf" | "__isoc99_sscanf" | "__isoc23_fscanf" | "__isoc23_sscanf" => {
                (Format::Scan { gnu: false }, 1)
            }
            _ => return,
        };
        let ret = if matches!(kind, Format::Monetary) {
            LONG
        } else {
            INT
        };
        if f.ret.plain() != ret
            || f.params.len() != index + 1
            || !self
                .ts
                .base(f.params[index].1)
                .is_some_and(|t| t.plain() == self.ts.char_ty)
        {
            return;
        }
        let format = args[index];
        let values = &args[index + 1..];
        if matches!(kind, Format::Scan { .. }) {
            // A suppressed conversion may have no argument. Even when a
            // destination was converted to void *, the format sets its width.
            if self.scan_format(id, kind, format, 0, site)
                || !values.iter().any(|&a| self.scan_destination(a))
            {
                return;
            }
        } else if !values.iter().any(|&a| self.body.ty(a).plain() == LDOUBLE64) {
            return;
        }
        let usage = match kind {
            Format::Print => match self.body.get(format).op {
                Op::Global(Symbol::Data(d)) if self.m.decls.data(d).kind == DataKind::ReadOnly => {
                    FormatUse::Print(d)
                }
                _ => FormatUse::Dynamic,
            },
            Format::Scan { .. } => FormatUse::Dynamic,
            Format::Monetary => FormatUse::Monetary,
        };
        self.binary64
            .as_mut()
            .unwrap()
            .calls
            .push((id, usage, site));
    }

    fn scan_destination(&self, mut a: E) -> bool {
        loop {
            if self
                .ts
                .base(self.body.ty(a))
                .is_some_and(|p| matches!(p.plain(), LDOUBLE64 | VOID))
            {
                return true;
            }
            match self.body.get(a).op {
                Op::Cast(inner) => a = inner,
                Op::Cond(_, b, c) => return self.scan_destination(b) || self.scan_destination(c),
                Op::Binary(op, _, b) if self.p.get(op) == "," => a = b,
                _ => return false,
            }
        }
    }

    // Follow only pointer-preserving operations, never a load through a
    // pointer. Keep the original expression (and all its side effects).
    fn scan_format(&mut self, id: FuncId, kind: Format, e: E, offset: i64, site: Tok) -> bool {
        let Expr { ty, op, .. } = self.body.get(e);
        match op {
            Op::Cast(a)
                if matches!(self.ts.kind(ty), Kind::Ptr(_))
                    || (ty.integer() && self.ts.size(ty) == 8) =>
            {
                self.scan_format(id, kind, a, offset, site)
            }
            Op::Addr(a) => match self.body.get(a).op {
                Op::Deref(ptr) => self.scan_format(id, kind, ptr, offset, site),
                _ => self.scan_format(id, kind, a, offset, site),
            },
            Op::Binary(op, _, b) if self.p.get(op) == "," => {
                self.scan_format(id, kind, b, offset, site)
            }
            Op::Cond(test, a, b) => {
                if let Ok(n) = self.body.constant(self.p, &self.ts, test) {
                    return self.scan_format(id, kind, if n != 0 { a } else { b }, offset, site);
                }
                // Visit both possible strings, even if one is unknown.
                self.scan_format(id, kind, a, offset, site)
                    & self.scan_format(id, kind, b, offset, site)
            }
            Op::Index(a, b) | Op::Binary(_, a, b) => {
                let (ptr, index, sign) = match op {
                    Op::Index(..) => (a, b, 1),
                    Op::Binary(op, ..) => match self.p.get(op) {
                        "+" if self.body.ty(a).integer() => (b, a, 1),
                        "+" => (a, b, 1),
                        "-" => (a, b, -1),
                        _ => return false,
                    },
                    _ => unreachable!(),
                };
                let Some(elem) = self.ts.base(self.body.ty(ptr)) else {
                    return false;
                };
                if self.ts.size(elem) == 0 || !self.body.ty(index).integer() {
                    return false;
                }
                let Some(next) = self
                    .body
                    .constant(self.p, &self.ts, index)
                    .ok()
                    .and_then(|n| n.checked_mul(sign * i64::from(self.ts.size(elem))))
                    .and_then(|n| offset.checked_add(n))
                else {
                    return false;
                };
                self.scan_format(id, kind, ptr, next, site)
            }
            Op::Global(Symbol::Data(d)) => {
                let Kind::Array(elem, _) = self.ts.kind(ty) else {
                    return false;
                };
                let data = self.m.decls.data(d);
                if elem.plain() != self.ts.char_ty
                    || data.linkage != Linkage::Local
                    || (data.kind != DataKind::ReadOnly
                        && (elem.0 & (CONST | VOL | ATOMIC) != CONST
                            || !self.initialized.contains(&d)
                            || data.kind == DataKind::ThreadLocal))
                {
                    return false;
                }
                let Some(bytes) = data.bytes.get(offset as usize..) else {
                    return false;
                };
                let Some(end) = bytes.iter().position(|&b| b == 0) else {
                    return false;
                };
                let mut format = bytes[..=end].to_vec();
                if adapt_format(&mut format, kind) {
                    // Each literal has its own declaration. A named array
                    // needs a private copy for this occurrence alone.
                    let target = if data.kind == DataKind::ReadOnly {
                        d
                    } else {
                        let new = self
                            .m
                            .decls
                            .anon_const(data.align, data.bytes.clone(), vec![]);
                        self.body.exprs[e as usize].op = Op::Global(Symbol::Data(new));
                        new
                    };
                    let usage = FormatUse::Scan {
                        original: d,
                        target,
                        start: offset as usize,
                        bytes: format,
                    };
                    self.binary64
                        .as_mut()
                        .unwrap()
                        .calls
                        .push((id, usage, site));
                }
                true
            }
            _ => false,
        }
    }
}

// printf consumes double with no modifier. scanf needs a lowercase l
// for double *, and '%' inside a scanset does not start a conversion.
fn adapt_format(bytes: &mut Vec<u8>, kind: Format) -> bool {
    let mut changed = false;
    let mut i = 0;
    let mut out = 0;
    while i < bytes.len() {
        let c = bytes[i];
        bytes[out] = c;
        out += 1;
        i += 1;
        if c != b'%' {
            continue;
        }
        while i < bytes.len() && b"0123456789$#0- +'I.*".contains(&bytes[i]) {
            bytes[out] = bytes[i];
            i += 1;
            out += 1;
        }
        if bytes.get(i) == Some(&b'L') && bytes.get(i + 1).is_some_and(|c| b"aAeEfFgG".contains(c))
        {
            changed = true;
            match kind {
                Format::Print => i += 1,
                Format::Scan { .. } => bytes[i] = b'l',
                Format::Monetary => unreachable!(),
            }
        }
        if let Format::Scan { gnu } = kind {
            // Only the legacy glibc entry points interpret a as the
            // allocation modifier. ISO %a is a floating conversion.
            if gnu
                && bytes.get(i) == Some(&b'a')
                && matches!(bytes.get(i + 1), Some(b'[' | b's' | b'S'))
            {
                i += 1;
            }
            // Skip the optional allocation and wide-character modifiers.
            while matches!(bytes.get(i), Some(b'm' | b'l')) {
                i += 1;
            }
            if bytes.get(i) == Some(&b'[') {
                i += 1;
                i += usize::from(bytes.get(i) == Some(&b'^'));
                i += usize::from(bytes.get(i) == Some(&b']'));
                while i < bytes.len() && bytes[i] != b']' {
                    i += 1;
                }
            }
            out = i;
        }
        if i < bytes.len() {
            bytes[out] = bytes[i];
            i += 1;
            out += 1;
        }
    }
    bytes.truncate(out);
    changed
}

// Match the C prototype as well as the IR signature: all pointers lower
// to the same integer type, including the output parameters of frexp/modf.
fn counterpart<'a>(
    name: &'a str,
    proto: &Prototype,
    ts: &Types,
    real: Ty,
) -> Option<(&'a str, bool)> {
    let ret = proto.ret.plain();
    let params = proto.params.as_slice();
    let ptr = |t, to| ts.base(t).is_some_and(|p| p.plain() == to);
    let unary = matches!(params, [(_, x)] if x.plain() == real);
    let binary = matches!(params, [(_, x), (_, y)] if x.plain() == real && y.plain() == real);
    let base = match name {
        "strtold" => "strtod",
        "strtold_l" => "strtod_l",
        _ => name.strip_suffix('l')?,
    };
    let valid = match base {
        "strtod" | "strtod_l" if matches!(name, "strtold" | "strtold_l") => {
            ret == real
                && matches!(params, [(_, s), (_, end), rest @ ..]
                if ptr(*s, ts.char_ty) && ts.base(*end).is_some_and(|p| ptr(p, ts.char_ty))
                && match (base, rest) {
                    ("strtod", []) => true,
                    ("strtod_l", [(_, loc)]) => matches!(ts.kind(*loc), Kind::Ptr(_)),
                    _ => false,
                })
        }
        "nan" => ret == real && matches!(params, [(_, s)] if ptr(*s, ts.char_ty)),
        "ilogb" | "isnan" | "__isnan" | "isinf" | "__isinf" | "finite" | "__finite"
        | "__fpclassify" | "__signbit" | "__issignaling" => ret == INT && unary,
        "__iseqsig" => ret == INT && binary,
        "lround" | "lrint" => ret == LONG && unary,
        "llround" | "llrint" => ret == LLONG && unary,
        "ceil" | "floor" | "trunc" | "nearbyint" | "rint" | "round" | "fabs" | "sqrt" | "cbrt"
        | "exp" | "exp2" | "exp10" | "expm1" | "log" | "log2" | "log10" | "log1p" | "logb"
        | "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "sinh" | "cosh" | "tanh" | "asinh"
        | "acosh" | "atanh" | "erf" | "erfc" | "tgamma" | "lgamma" => ret == real && unary,
        "fmax" | "fmin" | "fdim" | "fmod" | "remainder" | "hypot" | "pow" | "atan2"
        | "copysign" | "nextafter" => ret == real && binary,
        "fma" => ret == real && params.len() == 3 && params.iter().all(|p| p.1.plain() == real),
        "ldexp" | "scalbn" | "scalbln" | "frexp" | "modf" => {
            ret == real
                && matches!(params,
                [(_, x), (_, y)] if x.plain() == real && match base {
                    "frexp" => ptr(*y, INT),
                    "modf" => ptr(*y, real),
                    "scalbln" => y.plain() == LONG,
                    _ => y.plain() == INT,
                })
        }
        _ => return None,
    };
    Some((base, valid && !proto.var && !proto.unspecified))
}

// Hand-written prototypes may also refer to glibc. In particular the
// narrowing functions return float or double, never long double.
fn unsupported_import(name: &str, proto: &Prototype, ts: &Types) -> bool {
    if proto.var || proto.unspecified {
        return false;
    }
    let ret = proto.ret.plain();
    let args = proto.params.as_slice();
    let real = LDOUBLE64;
    let all_real = |n| args.len() == n && args.iter().all(|p| p.1.plain() == real);
    let ptr = |t, to| ts.base(t).is_some_and(|p| p.plain() == to);
    match name {
        "__iscanonicall" => ret == INT && all_real(1),
        "faddl" | "fsubl" | "fmull" | "fdivl" => ret == FLOAT && all_real(2),
        "daddl" | "dsubl" | "dmull" | "ddivl" => ret == DOUBLE && all_real(2),
        "fsqrtl" => ret == FLOAT && all_real(1),
        "dsqrtl" => ret == DOUBLE && all_real(1),
        "ffmal" => ret == FLOAT && all_real(3),
        "dfmal" => ret == DOUBLE && all_real(3),
        "j1l" | "y0l" | "y1l" | "exp2m1l" | "sinpil" | "ceilf64x" | "sqrtf64x" => {
            ret == real && all_real(1)
        }
        "jnl" | "ynl" => {
            ret == real && matches!(args, [(_, n), (_, x)] if n.plain() == INT && x.plain() == real)
        }
        "fminimuml" => ret == real && all_real(2),
        "canonicalizel" => ret == INT && args.len() == 2 && args.iter().all(|p| ptr(p.1, real)),
        "fromfpl" => {
            matches!(ret, LONG | LLONG)
                && matches!(args, [(_, x), (_, r), (_, w)] if x.plain() == real && r.plain() == INT && w.plain() == UINT)
        }
        "strtof64x" => {
            ret == real
                && matches!(args, [(_, s), (_, end)] if ptr(*s, ts.char_ty) && ts.base(*end).is_some_and(|p| ptr(p, ts.char_ty)))
        }
        "strfromf64x" => {
            ret == INT
                && matches!(args, [(_, s), (_, n), (_, f), (_, x)] if ptr(*s, ts.char_ty) && n.plain() == ULONG && ptr(*f, ts.char_ty) && x.plain() == real)
        }
        "qecvt" | "qfcvt" => {
            ptr(ret, ts.char_ty)
                && matches!(args, [(_, x), (_, n), (_, d), (_, s)] if x.plain() == real && n.plain() == INT && ptr(*d, INT) && ptr(*s, INT))
        }
        _ => false,
    }
}

impl Imports {
    pub(super) fn new(opt: &Config, p: &Pool) -> Self {
        let system_files = p
            .files
            .iter()
            .enumerate()
            .filter_map(|(i, file)| {
                opt.system
                    .iter()
                    .any(|dir| std::path::Path::new(file).starts_with(dir))
                    .then_some(i as u16)
            })
            .collect();
        Self {
            system_files,
            ..Self::default()
        }
    }

    pub(super) fn declare(&mut self, id: FuncId, proto: u32, ts: &Types, file: u16) {
        if self.system_files.contains(&file) {
            self.platform.insert(id);
        }
        if ts.protos[proto as usize].unspecified {
            self.protos.entry(id).or_insert(proto);
        } else {
            self.protos.insert(id, proto);
        }
    }

    fn resolve(
        &self,
        m: &mut Module,
        ts: &Types,
        aliases: &alias::Aliases,
        id: FuncId,
        other: &str,
    ) -> Res<FuncId> {
        let d = m.decls.func(id);
        let linkage = d.linkage;
        if !matches!(linkage, Linkage::Import | Linkage::WeakImport) {
            fail!("incompatible linkage");
        }
        if let Some(to) = m.decls.func_by_name(other) {
            let target = m.decls.func(to);
            // A header may also declare the strong double variant. A
            // declaration alone must not strengthen a weak use.
            let weak_only = linkage == Linkage::WeakImport
                && target.linkage == Linkage::Import
                && !self.references.contains_key(&to);
            if target.sig != d.sig
                || (target.linkage != linkage && !weak_only)
                || aliases.contains(Symbol::Func(to))
                || !self.protos.get(&to).is_some_and(|&p| {
                    counterpart(&d.name, &ts.protos[p as usize], ts, DOUBLE) == Some((other, true))
                })
            {
                fail!("conflicting '{other}' function or linkage");
            }
            m.decls.funcs[to.index()].linkage = linkage;
            return Ok(to);
        }
        let sig = d.sig.clone();
        if let Some(data) = m.decls.data_by_name(other) {
            // A private object has no ABI name to preserve. Leave an
            // explicit asm label alone. IR references use data IDs.
            let private = format!(".static.{}.{other}", data.index());
            if m.decls.data(data).linkage != Linkage::Local
                || self.asm_data.contains(&data)
                || m.decls.data_by_name(&private).is_some()
                || m.decls.func_by_name(&private).is_some()
            {
                fail!("conflicting '{other}' object");
            }
            m.decls.datas[data.index()].name = private;
            m.decls.rebuild_indices();
        }
        Ok(m.declare_func(other, sig, linkage))
    }

    pub(super) fn adapt(
        self,
        m: &mut Module,
        ts: &Types,
        aliases: &alias::Aliases,
        pool: &Pool,
    ) -> Res<()> {
        let mut originals = Map::default();
        for &(id, ref usage, site) in &self.calls {
            let d = m.decls.func(id);
            if d.linkage.is_definition() || aliases.contains(Symbol::Func(id)) {
                // A definition or alias after the call must see the
                // original address as well as the original format.
                if let FormatUse::Scan {
                    original, target, ..
                } = usage
                    && original != target
                {
                    originals.insert(*target, *original);
                }
                continue;
            }
            match usage {
                FormatUse::Monetary => fail!(
                    "{}: cannot adapt Linux import '{}' for binary64 long double: unsupported monetary format",
                    pool.loc(site),
                    d.name
                ),
                FormatUse::Dynamic => fail!(
                    "{}: binary64 long double requires a statically known format for '{}' on Linux",
                    pool.loc(site),
                    d.name
                ),
                FormatUse::Print(literal) => {
                    if !adapt_format(&mut m.decls.datas[literal.index()].bytes, Format::Print) {
                        continue;
                    }
                }
                FormatUse::Scan {
                    target,
                    start,
                    bytes,
                    ..
                } => {
                    m.decls.datas[target.index()].bytes[*start..start + bytes.len()]
                        .copy_from_slice(bytes);
                }
            }
            if m.decls.func(id).linkage != Linkage::Import {
                fail!(
                    "{}: cannot adapt Linux import '{}' for binary64 long double with this linkage",
                    pool.loc(site),
                    m.decls.func(id).name
                );
            }
        }
        let mut mapping = Map::default();
        for (&id, &index) in &self.protos {
            let d = m.decls.func(id);
            if d.linkage.is_definition() || aliases.contains(Symbol::Func(id)) {
                continue;
            }
            let proto = &ts.protos[index as usize];
            let affected = |t: Ty| {
                t.plain() == LDOUBLE64 || ts.base(t).is_some_and(|p| p.plain() == LDOUBLE64)
            };
            if !affected(proto.ret) && !proto.params.iter().any(|p| affected(p.1)) {
                continue;
            }
            let Some((other, valid)) = counterpart(&d.name, proto, ts, LDOUBLE64) else {
                // These interfaces also use the platform long-double ABI.
                // Arbitrary external names may belong to another binary64 TU.
                if self.platform.contains(&id)
                    || unsupported_import(&d.name, proto, ts)
                    || matches!(
                        d.name.as_str(),
                        "nexttoward"
                            | "nexttowardf"
                            | "nexttowardl"
                            | "remquol"
                            | "sincosl"
                            | "lgammal_r"
                            | "wcstold"
                            | "wcstold_l"
                            | "strfroml"
                            | "roundevenl"
                            | "llogbl"
                            | "j0l"
                            | "dreml"
                            | "scalbl"
                            | "significandl"
                            | "gammal"
                            | "fmaximuml"
                            | "floorf64x"
                            | "qgcvt"
                    )
                {
                    mapping.insert(id, Err("unsupported platform ABI".to_owned()));
                }
                continue;
            };
            // Only reject a conflict if code actually refers to the symbol.
            // Including math.h alone must not constrain a definition of floor.
            if !self.references.contains_key(&id) {
                continue;
            }
            let result = if valid {
                let name = other.to_owned();
                self.resolve(m, ts, aliases, id, &name)
            } else {
                Err("incompatible prototype".to_owned())
            };
            mapping.insert(id, result);
        }
        if mapping.is_empty() && originals.is_empty() {
            return Ok(());
        }
        // A never-referenced static inline definition need not be emitted,
        // even at O0. Do not leave an unresolved call in its dead body.
        if mapping.values().any(Result::is_err) {
            for id in self.inline {
                let d = m.decls.func(id);
                if d.linkage != Linkage::Local || d.used || self.references.contains_key(&id) {
                    continue;
                }
                let mut conflict = false;
                if let Some(body) = m.body(id) {
                    body.for_each_symbol(|sym| {
                        if let Symbol::Func(f) = sym {
                            conflict |= matches!(mapping.get(&f), Some(Err(_)));
                        }
                    });
                }
                if conflict {
                    m.bodies[id.index()] = None;
                }
            }
        }
        let replace = |id: &mut FuncId| -> Res<()> {
            match mapping.get(id) {
                Some(Ok(to)) => *id = *to,
                Some(Err(reason)) => fail!(
                    "{}cannot adapt Linux import '{}' for binary64 long double: {reason}",
                    self.references
                        .get(id)
                        .map(|&t| format!("{}: ", pool.loc(t)))
                        .unwrap_or_default(),
                    m.decls.funcs[id.index()].name
                ),
                None => {}
            }
            Ok(())
        };
        for f in m.bodies.iter_mut().flatten() {
            for inst in &mut f.insts {
                match inst {
                    InstData::SymbolAddr {
                        sym: Symbol::Data(d),
                        ..
                    } => {
                        if let Some(&original) = originals.get(d) {
                            *d = original;
                        }
                    }
                    InstData::Call { callee, .. }
                    | InstData::SymbolAddr {
                        sym: Symbol::Func(callee),
                        ..
                    } => replace(callee)?,
                    _ => {}
                }
            }
        }
        for d in &mut m.decls.datas {
            for r in &mut d.relocs {
                if let Symbol::Func(id) = &mut r.target {
                    replace(id)?;
                }
            }
        }
        Ok(())
    }
}

#[test]
fn formats_preserve_escaped_and_unrelated_text() {
    let mut bytes = b"%%Lg %2$+*.17Lf %La %lld Lg %s\0".to_vec();
    adapt_format(&mut bytes, Format::Print);
    assert_eq!(bytes, b"%%Lg %2$+*.17f %a %lld Lg %s\0");
    let mut bytes = b"%%Lf %*[^]%Lf] %1$10Lf %La %lld\0".to_vec();
    adapt_format(&mut bytes, Format::Scan { gnu: false });
    assert_eq!(bytes, b"%%Lf %*[^]%Lf] %1$10lf %la %lld\0");
    let mut legacy = b"%a[%Lf] %a[^]%LG] %Lf\0".to_vec();
    let mut iso = legacy.clone();
    adapt_format(&mut legacy, Format::Scan { gnu: true });
    adapt_format(&mut iso, Format::Scan { gnu: false });
    assert_eq!(legacy, b"%a[%Lf] %a[^]%LG] %lf\0");
    assert_eq!(iso, b"%a[%lf] %a[^]%lG] %lf\0");
}
