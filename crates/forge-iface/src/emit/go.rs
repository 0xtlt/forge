//! One cgo package per contract. The aggregate main knows only scalars and
//! pointers, so cgo's package-local C types never appear in a Go signature.
use super::*;

/// Compiled beside the image's existing native registry.
pub fn go_handles() -> &'static str {
    include_str!("go_handles.c")
}

pub fn go_main(entry: bool, imports: &[&str]) -> String {
    let mut uses = String::new();
    for n in imports {
        writeln!(uses, "import _ \"forge.local/hub/{n}\"").unwrap();
    }
    let mut s = include_str!("go_entry.go.in").replace("// HUB_IMPORTS", &uses);
    if !entry {
        s.push_str("\nfunc main() {}\n");
    }
    s
}

fn value(t: &str) -> String {
    match t {
        "unit" => String::new(),
        "usize" => "uint".into(),
        "isize" => "int".into(),
        "bool" => "bool".into(),
        _ if scalar(t) => match &t[..1] {
            "i" => format!("int{}", &t[1..]),
            "u" => format!("uint{}", &t[1..]),
            _ => format!("float{}", &t[1..]),
        },
        _ => title(&local(t)),
    }
}

fn ty(t: &Type, export: bool) -> String {
    match t {
        Type::Value(n) | Type::Own(n) => value(n),
        Type::Borrow(n) if export => format!("Borrow{}", value(n)),
        Type::Borrow(n) => format!("{}Ref", value(n)),
        Type::OwnedString => "OwnedString".into(),
        Type::OwnedBytes => "OwnedBytes".into(),
        Type::OwnedVec(_) => format!("Owned{}Vec", title(&value(t.element().unwrap()))),
        Type::StrView if !export => "string".into(),
        _ if export => format!("View[{}]", value(t.view().unwrap())),
        _ => format!("[]{}", value(t.view().unwrap())),
    }
}

fn results(f: &Function, l: &LoweredFunction) -> String {
    let mut fields = vec![];
    if l.value != "unit" {
        fields.push(ty(f.success(), false))
    }
    if l.optional {
        fields.push("bool".into())
    }
    if l.error.is_some() {
        fields.push("error".into())
    }
    match fields.as_slice() {
        [] => String::new(),
        [one] => one.clone(),
        _ => format!("({})", fields.join(", ")),
    }
}

fn adopt(t: &Type) -> &'static str {
    if matches!(t, Type::Own(_)) {
        "AdoptHandle"
    } else {
        "AdoptBuffer"
    }
}

fn assert_layout(s: &mut String, expr: &str, expected: u64) {
    writeln!(s, "var _ [{expected}]byte = [unsafe.{expr}]byte{{}}").unwrap();
}

impl Interface {
    pub fn go_type_imports(&self) -> BTreeSet<&str> {
        self.contract
            .types
            .keys()
            .filter_map(|n| n.split_once('.').map(|(m, _)| m))
            .collect()
    }

    fn go_types(&self, s: &mut String, export: bool) {
        for (n, d) in &self.contract.types {
            let name = value(n);
            if let Some((module, original)) = n.split_once('.') {
                let producer = format!("fh1_{module}");
                let base = value(original);
                writeln!(s, "type {name} = {producer}.{base}").unwrap();
                match d {
                    Definition::Resource => {
                        writeln!(
                            s,
                            "type Borrow{name} = {producer}.Borrow{base}\ntype {name}Ref = {producer}.{base}Ref"
                        )
                        .unwrap();
                    }
                    Definition::Enum(cases) => {
                        for case in cases.values() {
                            let c = title(case);
                            writeln!(s, "const {name}{c} = {producer}.{base}{c}").unwrap();
                        }
                    }
                    Definition::Variant(cases) => {
                        for case in cases.values() {
                            let c = title(&case.name);
                            let (param, arg) = match &case.payload {
                                Some(t) => (format!("v {}", ty(t, false)), "v"),
                                None => (String::new(), ""),
                            };
                            writeln!(
                                s,
                                "func {name}{c}({param}) {name} {{ return {producer}.{base}{c}({arg}) }}"
                            )
                            .unwrap();
                        }
                    }
                    Definition::Record(_) => {}
                }
                continue;
            }
            match d {
                Definition::Record(fields) => {
                    writeln!(s, "type {name} struct {{").unwrap();
                    for f in fields {
                        writeln!(s, "{} {}", title(&f.name), ty(&f.ty, false)).unwrap()
                    }
                    s.push_str("}\n");
                    for (f, off) in fields.iter().zip(&self.layouts[n].offsets) {
                        assert_layout(s, &format!("Offsetof({name}{{}}.{})", title(&f.name)), *off)
                    }
                }
                Definition::Variant(cases) => {
                    let l = &self.layouts[n];
                    writeln!(s, "type {name} struct {{ tag uint32").unwrap();
                    if let Some(off) = l.offsets.get(1) {
                        writeln!(s, "payload [{}]uint{}", (l.size - off) / l.align, 8 * l.align).unwrap();
                    }
                    s.push_str("}\n");
                    if let Some(off) = l.offsets.get(1) {
                        assert_layout(s, &format!("Offsetof({name}{{}}.payload)"), *off)
                    }
                    for (tag, case) in cases {
                        let c = title(&case.name);
                        if let Some(t) = &case.payload {
                            let t = ty(t, false);
                            writeln!(
                                s,
                                "func {name}{c}(v {t}) (x {name}) {{
x.tag = {tag}
*(*{t})(unsafe.Pointer(&x.payload)) = v
return
}}
func (x {name}) {c}() ({t}, bool) {{
if x.tag != {tag} {{ var zero {t}; return zero, false }}
return *(*{t})(unsafe.Pointer(&x.payload)), true
}}"
                            )
                            .unwrap();
                        } else {
                            writeln!(
                                s,
                                "func {name}{c}() {name} {{ return {name}{{tag:{tag}}} }}
func (x {name}) Is{c}() bool {{ return x.tag == {tag} }}"
                            )
                            .unwrap()
                        }
                    }
                }
                Definition::Enum(cases) => {
                    writeln!(s, "type {name} uint32").unwrap();
                    for (code, case) in cases {
                        writeln!(s, "const {name}{} {name} = {code}", title(case)).unwrap()
                    }
                    let domain = &self.id;
                    writeln!(
                        s,
                        "func (v {name}) Domain() string {{ return {domain:?} }}
func (v {name}) Code() uint32 {{ return uint32(v) }}
func (v {name}) Error() string {{
switch v {{"
                    )
                    .unwrap();
                    for (code, case) in cases {
                        writeln!(s, "case {code}: return \"{domain}.{case}\"").unwrap()
                    }
                    s.push_str("}; panic(\"invalid Hub error\")\n}\n");
                    continue;
                }
                Definition::Resource => {
                    writeln!(
                        s,
                        "type fh1{name} struct{{}}
type {name} = fh1.Handle[fh1{name}]
type {name}Ref = fh1.Ref[fh1{name}]
type Borrow{name} struct {{ fh1.Borrow[fh1{name}] }}"
                    )
                    .unwrap();
                    if export {
                        let tag = self.tag(n);
                        writeln!(
                            s,
                            "func (v Borrow{name}) Value() any {{
id, end := fh1.Begin(v)
defer end()
return cgo.Handle(C.fh1_go_id(C.uint64_t(id), {tag})).Value().(goValue).value
}}
func New{name}(value any, drop func(any)) (v {name}) {{
h := cgo.NewHandle(goValue{{value, drop}})
id := C.fh1_new_go({tag}, C.uint64_t(h))
if id == 0 {{ h.Delete(); panic(\"Hub resource allocation failed\") }}
fh1.AdoptHandle(&v, unsafe.Pointer(&id))
return
}}
func With{name}(m {name}Ref, fn func(Borrow{name})) {{
id, end := fh1.Begin(m)
defer end()
runtime.LockOSThread()
defer runtime.UnlockOSThread()
C.fh1_begin(C.uint64_t(id), {tag})
defer C.fh1_end(C.uint64_t(id))
var b Borrow{name}
fh1.Lend(&b.Borrow, id)
fn(b)
}}"
                        )
                        .unwrap()
                    }
                    continue;
                }
            }
            let l = &self.layouts[n];
            assert_layout(s, &format!("Sizeof({name}{{}})"), l.size);
            assert_layout(s, &format!("Alignof({name}{{}})"), l.align);
        }
        let mut seen = BTreeSet::new();
        for f in self.contract.functions.values() {
            for t in f.params.iter().map(|p| &p.ty).chain([f.success()]) {
                let Some(elt) = t.element() else { continue };
                let name = ty(t, false);
                if !seen.insert(name.clone()) {
                    continue;
                }
                let elem = value(elt);
                let (input, shared) = match t {
                    Type::OwnedString => ("string".into(), "fh1.OwnedString".into()),
                    Type::OwnedBytes => ("[]byte".into(), "fh1.OwnedBytes".into()),
                    _ => (format!("[]{elem}"), format!("OwnedVec[{elem}]")),
                };
                writeln!(
                    s,
                    "type {name} = {shared}
func New{name}(src {input}, capacity int) (v {name}) {{
data := fh1.NewBuffer(&v, []{elem}(src), capacity)
C.{}(data, C.size_t(len(src)))
return
}}",
                    self.check(if *t == Type::OwnedString { "StrView" } else { elt })
                )
                .unwrap();
            }
        }
    }

    /// The public relay keeps const-correct prototypes. Only the private
    /// transition drops const, with a matching assertion against cmd/go's header.
    pub fn go_relay(&self, archive: bool) -> String {
        let mut s = self.c_types();
        if archive {
            s.push_str("#include \"group.h\"\n");
        }
        for (n, l) in &self.lowered {
            let f = &self.contract.functions[n];
            let sym = &l.symbol;
            let suffix = if f.ownership() { "_impl" } else { "" };
            let ret = c::ty(self, &l.returns);
            let mut raw = vec![];
            let mut private = vec![];
            let mut args = vec![];
            for p in &l.params {
                let a = &p.name;
                let t = c::ty(self, &p.ty);
                let qualifier = if p.mode == Mode::Read { "const " } else { "" };
                let ptr = if p.mode == Mode::Value { "" } else { "*" };
                raw.push(format!("{qualifier}{t} {ptr}{a}"));
                private.push(if ptr.is_empty() { t } else { "void *".into() });
                args.push(if p.mode == Mode::Read {
                    format!("(void *){a}")
                } else {
                    a.clone()
                });
            }
            let proto = |v: Vec<String>| {
                if v.is_empty() { "void".into() } else { v.join(", ") }
            };
            let private = proto(private);
            let raw = proto(raw);
            writeln!(
                s,
                "extern {ret} go_{sym}({private});
_Static_assert(_Generic(&go_{sym}, {ret} (*)({private}):1, default:0), \"cgo prototype\");
{ret} {sym}{suffix}({raw}) {{"
            )
            .unwrap();
            if !f.ownership() {
                for (j, p) in f.params.iter().enumerate() {
                    if p.ty.view().is_some() {
                        writeln!(s, "{}(a{j},n{j});", self.check(view_key(&p.ty))).unwrap()
                    } else if let Type::Value(t) = &p.ty {
                        if self.contract.record(t) {
                            writeln!(s, "{}(a{j},1);", self.check(t)).unwrap()
                        } else {
                            s.push_str(&c::bounds(self, t, &format!("a{j}")));
                        }
                    }
                }
            }
            let prefix = if ret == "void" { "" } else { "return " };
            writeln!(s, "{prefix}go_{sym}({});\n}}", args.join(", ")).unwrap();
        }
        s
    }

    /// Generated in package main, separately from the cgo import package.
    pub fn go_exports(&self, implementation: &str) -> String {
        if self.lowered.is_empty() {
            return format!("package main\nimport _ {implementation:?}\n");
        }
        let mut s = format!(
            "package main\n// #include <stdint.h>\nimport \"C\"\nimport (\napi \"forge.local/hub/{}\"\nimpl {implementation:?}\n",
            self.module()
        );
        if self
            .lowered
            .values()
            .any(|l| l.params.iter().any(|p| p.mode != Mode::Value))
        {
            s.push_str("\"unsafe\"\n");
        }
        s.push_str(")\n");
        for (n, l) in &self.lowered {
            let sym = &l.symbol;
            let mut args = vec![format!("impl.{}", title(n))];
            let params = join(l.params.iter().map(|p| {
                let a = &p.name;
                if p.mode == Mode::Value {
                    args.push(format!("{}({a})", value(&p.ty)));
                    format!("{a} C.{}", c::ty(self, &p.ty))
                } else {
                    args.push(a.clone());
                    format!("{a} unsafe.Pointer")
                }
            }));
            let mut ret = String::new();
            let mut call = format!("api.Fh1{sym}({})", args.join(", "));
            let mut end = String::new();
            if l.returns != "unit" {
                ret = format!("C.{}", c::ty(self, &l.returns));
                call = format!("r := {call}");
                end = format!("return {ret}(r)");
            }
            writeln!(
                s,
                "//export go_{sym}\nfunc go_{sym}({params}) {ret} {{
done := false
defer fh1Fence(&done)
{call}
done = true
{end}
}}"
            )
            .unwrap();
        }
        s
    }
}

impl Interface {
    pub fn go_header(&self, side: Side) -> String {
        let mut s = self.generate(Language::C, Side::Import);
        if side == Side::Export && self.go_resources() {
            s.push_str(
                "void fh1GoDelete(uint64_t);
uint64_t fh1_go_create(uint64_t, uint64_t, void (*)(uint64_t));
uint64_t fh1_go_id(uint64_t, uint64_t);
static inline uint64_t fh1_new_go(uint64_t type, uint64_t id) {
    return fh1_go_create(type, id, fh1GoDelete);
}\n",
            );
        }
        s
    }
    fn go_resources(&self) -> bool {
        self.contract
            .types
            .iter()
            .any(|(n, d)| !n.contains('.') && matches!(d, Definition::Resource))
    }
    fn go_enum_check(&self, s: &mut String, t: &str, v: &str) {
        if let Some(cases) = self.cases(t) {
            let cases = join(cases.keys().map(u32::to_string));
            writeln!(s, "switch {v} {{ case {cases}: default: C.abort() }}").unwrap()
        }
    }

    fn go_import(&self, s: &mut String, n: &str, f: &Function, l: &LoweredFunction) {
        let params = join(
            f.params
                .iter()
                .enumerate()
                .map(|(j, p)| format!("a{j} {}", ty(&p.ty, false))),
        );
        writeln!(s, "func {}({params}) {} {{", title(n), results(f, l)).unwrap();
        let mut args = vec![];
        let mut keep = String::new();
        let mut moves = Vec::new();
        for (j, p) in f.params.iter().enumerate() {
            let a = format!("a{j}");
            if let Some(elt) = p.ty.view() {
                let t = c::ty(self, elt);
                let data = if p.ty == Type::StrView {
                    "StringData"
                } else {
                    "SliceData"
                };
                writeln!(
                    s,
                    "var p{j} *C.{t}
if len({a}) != 0 {{ p{j} = (*C.{t})(unsafe.Pointer(unsafe.{data}({a}))) }}"
                )
                .unwrap();
                args.extend([format!("p{j}"), format!("C.uintptr_t(len({a}))")]);
                writeln!(keep, "runtime.KeepAlive({a})").unwrap();
            } else if p.ty.transfer() {
                let raw = if matches!(p.ty, Type::Own(_)) {
                    "uint64_t"
                } else {
                    "fa_buffer_v1"
                };
                writeln!(s, "var v{j} C.{raw}").unwrap();
                moves.push(format!("fh1.To({a}, unsafe.Pointer(&v{j}))"));
                args.push(format!("&v{j}"));
            } else if matches!(p.ty, Type::Borrow(_)) {
                writeln!(s, "h{j}, end{j} := fh1.Begin({a})\ndefer end{j}()").unwrap();
                args.push(format!("C.uint64_t(h{j})"));
            } else if let Type::Value(t) = &p.ty {
                if self.contract.record(t) {
                    args.push(format!("(*C.{})(unsafe.Pointer(&{a}))", c::ty(self, t)));
                } else if t == "bool" {
                    args.push(format!("C.uint32_t(bit({a}))"));
                } else {
                    args.push(format!("C.{}({a})", c::ty(self, &self.contract.widen(t))));
                }
            }
        }
        if l.presence() {
            s.push_str("var present C.uint8_t\n");
            args.push("&present".into())
        }
        let success = ty(f.success(), false);
        if l.out {
            writeln!(s, "var out C.{}", c::ty(self, &l.value)).unwrap();
            args.push("&out".into());
        }
        if !moves.is_empty() {
            writeln!(s, "fh1.Move({})", moves.join(", ")).unwrap();
        }
        let assign = if l.returns != "unit" { "r := " } else { "" };
        writeln!(s, "{assign}C.{}({})\n{keep}", l.symbol, args.join(", ")).unwrap();
        if let Some(e) = &l.error {
            s.push_str("if r != 0 {\n");
            self.go_enum_check(s, e, "r");
            if l.out {
                writeln!(s, "var zero {success}").unwrap();
            }
            writeln!(
                s,
                "return {}{}{}(r)\n}}",
                if l.out { "zero, " } else { "" },
                if l.optional { "false, " } else { "" },
                value(e)
            )
            .unwrap();
        }
        if l.optional {
            let has = if l.presence() { "present" } else { "r" };
            writeln!(
                s,
                "if {has} > 1 {{ C.abort() }}
if {has} == 0 {{ var zero {success}; return zero, false{} }}",
                if l.presence() { ", nil" } else { "" }
            )
            .unwrap()
        }
        let mut returned = vec![];
        if l.out {
            writeln!(s, "C.{}(unsafe.Pointer(&out), 1)", self.output_check(n)).unwrap();
            let expr = match f.success() {
                t if t.transfer() => {
                    let adopt = adopt(t);
                    writeln!(s, "var result {success}\nfh1.{adopt}(&result, unsafe.Pointer(&out))").unwrap();
                    "result".into()
                }
                _ => format!("*(*{success})(unsafe.Pointer(&out))"),
            };
            returned.push(expr);
        } else if l.value != "unit" {
            self.go_enum_check(s, &l.value, "r");
            if l.value == "bool" {
                s.push_str("if r > 1 { C.abort() }\n");
                returned.push("r != 0".into())
            } else {
                if matches!(l.value.as_str(), "u8" | "u16" | "i8" | "i16") {
                    writeln!(s, "if C.{}({success}(r)) != r {{ C.abort() }}", c::ty(self, &l.returns)).unwrap()
                }
                returned.push(format!("{success}(r)"))
            }
        }
        if l.optional {
            returned.push("true".into())
        }
        if l.error.is_some() {
            returned.push("nil".into())
        }
        writeln!(s, "return {}\n}}", returned.join(", ")).unwrap()
    }

    fn go_export(&self, s: &mut String, n: &str, f: &Function, l: &LoweredFunction) {
        let mut params = vec![format!(
            "fn func({}) {}",
            join(f.params.iter().map(|p| ty(&p.ty, true))),
            results(f, l)
        )];
        params.extend(l.params.iter().map(|p| {
            format!(
                "{} {}",
                p.name,
                if p.mode == Mode::Value {
                    value(&p.ty)
                } else {
                    "unsafe.Pointer".into()
                }
            )
        }));
        writeln!(
            s,
            "func Fh1{}({}) {} {{",
            l.symbol,
            params.join(", "),
            value(&l.returns)
        )
        .unwrap();
        let mut args = vec![];
        for (j, p) in f.params.iter().enumerate() {
            let a = format!("a{j}");
            let t = ty(&p.ty, true);
            let arg = if let Some(elt) = p.ty.view() {
                format!("{t}{{unsafe.Slice((*{})({a}), n{j})}}", value(elt))
            } else if matches!(p.ty, Type::Borrow(_)) {
                writeln!(s, "var v{j} {t}\nfh1.Lend(&v{j}.Borrow, {a})").unwrap();
                format!("v{j}")
            } else if p.ty.transfer() {
                let adopt = adopt(&p.ty);
                writeln!(s, "var v{j} {t}\nfh1.{adopt}(&v{j}, {a})\ndefer v{j}.Close()").unwrap();
                format!("v{j}")
            } else if self.contract.record(p.ty.pod().unwrap()) {
                format!("*(*{t})({a})")
            } else if t == "bool" {
                format!("{a} != 0")
            } else {
                format!("{t}({a})")
            };
            args.push(arg);
        }
        let mut lhs = vec![];
        if l.value != "unit" {
            lhs.push("v")
        }
        if l.optional {
            lhs.push("ok")
        }
        if l.error.is_some() {
            lhs.push("err")
        }
        if !lhs.is_empty() {
            write!(s, "{} := ", lhs.join(", ")).unwrap()
        }
        writeln!(s, "fn({})", args.join(", ")).unwrap();
        if let Some(e) = &l.error {
            writeln!(s, "if err != nil {{\ncode := uint32(err.({}))", value(e)).unwrap();
            self.go_enum_check(s, e, "code");
            s.push_str("return code\n}\n");
        }
        if l.presence() {
            s.push_str("*(*uint8)(present) = uint8(bit(ok))\n")
        }
        if l.optional {
            s.push_str("if !ok { return 0 }\n")
        }
        if l.out {
            if f.success().transfer() {
                s.push_str("fh1.Move(fh1.To(v, out))\n")
            } else {
                writeln!(
                    s,
                    "*(*{})(out) = v\nC.{}(out, 1)",
                    value(&l.value),
                    self.output_check(n)
                )
                .unwrap()
            }
        }
        if l.error.is_some() {
            s.push_str("return 0\n")
        } else if l.optional {
            s.push_str("return 1\n")
        } else if l.returns != "unit" {
            self.go_enum_check(s, &l.value, "v");
            if l.value == "bool" {
                s.push_str("return bit(v)\n")
            } else {
                writeln!(s, "return {}(v)", value(&l.returns)).unwrap()
            }
        }
        s.push_str("}\n");
    }
}
impl Generator<'_> {
    pub(super) fn go(&self) -> String {
        let i = self.i;
        let mut s = format!(
            "package {}\n// #include \"hub.h\"\nimport \"C\"\nimport \"unsafe\"\n",
            i.module()
        );
        let views = i
            .contract
            .functions
            .values()
            .any(|f| f.params.iter().any(|p| p.ty.view().is_some()));
        for module in i.go_type_imports() {
            writeln!(s, "import fh1_{module} \"forge.local/hub/{module}\"").unwrap()
        }
        if views || (self.export && i.go_resources()) {
            s.push_str("import \"runtime\"\n")
        }
        if i.uses_ownership() {
            s.push_str("import \"forge.local/hub/internal/fh1\"\n")
        }
        if self.export && i.go_resources() {
            s.push_str("import \"runtime/cgo\"\n")
        }
        assert_layout(&mut s, "Sizeof(uint(0))", u64::from(i.target.pointer_bits / 8));
        s.push_str("func bit(x bool) uint32 { if x { return 1 }; return 0 }\n");
        if self.export && views {
            s.push_str(
                "type View[T any] struct { data []T }
func NewView[T any](data []T) View[T] { return View[T]{data} }\nfunc (v View[T]) Len() int { return len(v.data) }
func (v View[T]) At(i int) T { return v.data[i] }
func (v View[T]) Copy() []T { return append([]T(nil), v.data...) }\n",
            )
        }
        if i.uses_ownership() {
            s.push_str("type OwnedVec[T any] = fh1.OwnedVec[T]\nfunc Live() uint { return fh1.Live() }\nfunc Domain() uint { return fh1.Domain() }\n")
        }
        if self.export && i.go_resources() {
            s.push_str(
                "type goValue struct { value any; drop func(any) }
func (v goValue) Drop() { if v.drop != nil { v.drop(v.value) } }\n",
            )
        }
        i.go_types(&mut s, self.export);
        for (n, f) in &i.contract.functions {
            let l = &i.lowered[n];
            // Go callers may also reach a Go provider through its contract,
            // with the same move and borrow rules as a native provider.
            i.go_import(&mut s, n, f, l);
            if self.export {
                i.go_export(&mut s, n, f, l)
            }
        }
        s
    }
}
