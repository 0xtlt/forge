//! Blood `fh1` codegen (Phase 1: scalars, views, records, enums, variants, Option, Result).
//!
//! Emits five composable artifacts for a Forge Hub Blood module:
//! - `hub.<dep>/lib.blood`: `@repr(C)` types, layout checks, `shareable extern service Service`,
//!   and safe typed Blood wrapper functions calling `fh1_...` C ABI symbols.
//! - `hub.exports/lib.blood`: exported `@repr(C)` types and layout checks for a Blood provider.
//! - `hub_bridge/lib.blood`: `@export("fh1_blood_<sym>")` adapters calling `<ns>.<fn>` using
//!   `std.ffi.MutPtr<T>` for `Mode::Write` out-pointers, plus `@export("fh1_blood_start_<mod>")`
//!   for mixed Blood `bin` entries.
//! - C trap-checking relay `.c`: exposes public `fh1_...` symbols, validates inputs/outputs,
//!   calls `fh1_blood_...`, enforces `<rt_prefix>_last_trap_code() != 0 -> abort()`, and
//!   carries `fh1_guard_...` sentinel references.
//! - C entry launcher `.c`: `int main(int, char**)` calling `fh1_blood_start_<mod>()`,
//!   checking `<rt_prefix>_last_trap_code() != 0 -> abort()`, and carrying `fh1_guard_...`
//!   sentinel references.
use super::*;

/// Configuration for a mixed Blood `bin` entry point inside `hub_bridge`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BloodEntry<'a> {
    /// Hub module name (used for `@export("fh1_blood_start_<module>")`).
    pub module: &'a str,
    /// Blood namespace of the user package (e.g. `"app"` or `"app.cli"`).
    pub namespace: &'a str,
    /// Non-`main` Blood entry function name (Blood v0.0.28 forbids calling `main` from `@export`).
    pub function: &'a str,
    /// True if the entry function returns `u8` exit status; false if it returns `()`.
    pub returns_u8: bool,
}

fn valid_c_ident(s: &str) -> bool {
    let bytes = s.as_bytes();
    !bytes.is_empty()
        && (bytes[0].is_ascii_alphabetic() || bytes[0] == b'_')
        && bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || *b == b'_')
}

fn valid_blood_namespace(s: &str) -> bool {
    !s.is_empty()
        && s.split('.')
            .all(|seg| !seg.is_empty() && valid_c_ident(seg))
}

fn namespace_path(ns: &str) -> String {
    ns.split('.').map(ident).collect::<Vec<_>>().join(".")
}

fn is_blood_keyword(name: &str) -> bool {
    matches!(
        name,
        "all"
            | "assert"
            | "buf"
            | "bundle"
            | "copy"
            | "ensures"
            | "fail"
            | "fails"
            | "fork"
            | "from"
            | "is"
            | "layer"
            | "linear"
            | "needs"
            | "prop"
            | "provide"
            | "quote"
            | "race"
            | "race_ok"
            | "recur"
            | "region"
            | "scope"
            | "service"
            | "shareable"
            | "simd"
            | "str"
            | "view"
            | "with_timeout"
    )
}

fn ident(name: &str) -> String {
    if is_blood_keyword(name) {
        format!("r#{name}")
    } else {
        name.to_owned()
    }
}

fn scalar_ty(t: &str, pointer_bits: u8) -> String {
    match t {
        "unit" => "()".into(),
        "usize" => {
            if pointer_bits == 32 {
                "u32".into()
            } else {
                "u64".into()
            }
        }
        "isize" => {
            if pointer_bits == 32 {
                "i32".into()
            } else {
                "i64".into()
            }
        }
        _ => t.to_owned(),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TypeScope {
    /// Emitting inside the package that defines `i`'s local types (`hub.<dep>` or `hub.exports`).
    Local,
    /// Emitting inside `hub_bridge`, where `i`'s local types live under `hub.exports.<Name>`.
    Bridge,
}

fn alias<'a>(bindings: Option<&'a Bindings>, i: &Interface, n: &str) -> Option<(&'a str, &'a str)> {
    let (module, name) = bindings?.owners.get(n)?;
    (module != i.module()).then_some((module.as_str(), name.as_str()))
}

fn type_path(i: &Interface, bindings: Option<&Bindings>, scope: TypeScope, t: &str) -> String {
    if t == "unit" || scalar(t) {
        return scalar_ty(t, i.target.pointer_bits);
    }
    if let Some((module, name)) = alias(bindings, i, t) {
        return format!("hub.{}.{}", ident(module), ident(name));
    }
    let name = ident(&local(t));
    match scope {
        TypeScope::Local => name,
        TypeScope::Bridge => format!("hub.exports.{name}"),
    }
}

fn value_ty(i: &Interface, bindings: Option<&Bindings>, scope: TypeScope, t: &Type) -> String {
    match t {
        Type::StrView => "str".into(),
        Type::BytesView => "[u8]".into(),
        Type::Slice(inner) => format!("[{}]", type_path(i, bindings, scope, inner.pod().unwrap())),
        Type::Value(n) => type_path(i, bindings, scope, n),
        _ => unreachable!("ownership types rejected by blood_validate"),
    }
}

fn result_ty(
    i: &Interface,
    bindings: Option<&Bindings>,
    scope: TypeScope,
    l: &LoweredFunction,
) -> String {
    let mut ret = type_path(i, bindings, scope, &l.value);
    if l.optional {
        ret = format!("Option<{ret}>");
    }
    if let Some(e) = &l.error {
        ret = format!("Result<{ret}, {}>", type_path(i, bindings, scope, e));
    }
    ret
}

/// True iff reading a `@repr(C, union)` member of type `t` requires safe byte decoding
/// instead of a direct union field read. Blood v0.0.28 only permits non-`Unsafe` reads on
/// fixed-width numeric scalars, rejecting `bool` and all nominal structs/enums/variants.
fn needs_byte_decode(t: &str) -> bool {
    !matches!(
        t,
        "i8" | "i16"
            | "i32"
            | "i64"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "f32"
            | "f64"
            | "usize"
            | "isize"
    )
}

fn variant_words(l: &Layout) -> (u64, u64, &'static str) {
    let payload_off = l.offsets[1];
    let payload_bytes = l.size - payload_off;
    let word_bytes = l.align;
    let count = payload_bytes / word_bytes;
    let word_ty = if word_bytes == 8 { "u64" } else { "u32" };
    (word_bytes, count, word_ty)
}

fn dummy_value(i: &Interface, bindings: Option<&Bindings>, scope: TypeScope, t: &str) -> String {
    match t {
        "bool" => "false".into(),
        "f32" => "0.0f32".into(),
        "f64" => "0.0f64".into(),
        "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64" => format!("0{t}"),
        "usize" | "isize" => format!("0{}", scalar_ty(t, i.target.pointer_bits)),
        _ => {
            let path = type_path(i, bindings, scope, t);
            match &i.contract.types[t] {
                Definition::Enum(cases) => {
                    let first = cases.keys().next().unwrap();
                    format!("{path} {{ raw: {first}u32 }}")
                }
                Definition::Record(fields) => {
                    let parts = fields
                        .iter()
                        .map(|f| {
                            format!(
                                "{}: {}",
                                ident(&f.name),
                                dummy_value(i, bindings, scope, f.ty.pod().unwrap())
                            )
                        })
                        .collect::<Vec<_>>()
                        .join(", ");
                    format!("{path} {{ {parts} }}")
                }
                Definition::Variant(cases) => {
                    if let Some(c) = cases.values().find(|c| c.payload.is_none()) {
                        format!("{path}.{}()", ident(&c.name))
                    } else {
                        let c = cases.values().next().unwrap();
                        let arg = dummy_value(
                            i,
                            bindings,
                            scope,
                            c.payload.as_ref().unwrap().pod().unwrap(),
                        );
                        format!("{path}.{}({arg})", ident(&c.name))
                    }
                }
                Definition::Resource => unreachable!("ownership types rejected by blood_validate"),
            }
        }
    }
}

fn decode_from_bytes(
    i: &Interface,
    bindings: Option<&Bindings>,
    scope: TypeScope,
    t: &str,
    off: u64,
) -> String {
    match t {
        "bool" => format!("fh1_dec_bool(b, {off})"),
        "u8" => format!("b[{off}]"),
        "i8" => format!("b[{off}].to_i8()"),
        "u16" => format!("fh1_le_u16(b, {off})"),
        "i16" => format!("fh1_le_u16(b, {off}).to_i16()"),
        "u32" => format!("fh1_le_u32(b, {off})"),
        "i32" => format!("fh1_le_u32(b, {off}).to_i32()"),
        "u64" => format!("fh1_le_u64(b, {off})"),
        "i64" => format!("fh1_le_u64(b, {off}).to_i64()"),
        "usize" => {
            if i.target.pointer_bits == 32 {
                format!("fh1_le_u32(b, {off})")
            } else {
                format!("fh1_le_u64(b, {off})")
            }
        }
        "isize" => {
            if i.target.pointer_bits == 32 {
                format!("fh1_le_u32(b, {off}).to_i32()")
            } else {
                format!("fh1_le_u64(b, {off}).to_i64()")
            }
        }
        "f32" => format!("std.f32.from_bits(fh1_le_u32(b, {off}))"),
        "f64" => format!("std.f64.from_bits(fh1_le_u64(b, {off}))"),
        _ => {
            let path = type_path(i, bindings, scope, t);
            match &i.contract.types[t] {
                Definition::Enum(_) => format!("{path} {{ raw: fh1_le_u32(b, {off}) }}"),
                Definition::Record(fields) => {
                    let parts = fields
                        .iter()
                        .zip(&i.layouts[t].offsets)
                        .map(|(f, fo)| {
                            format!(
                                "{}: {}",
                                ident(&f.name),
                                decode_from_bytes(
                                    i,
                                    bindings,
                                    scope,
                                    f.ty.pod().unwrap(),
                                    off + fo
                                )
                            )
                        })
                        .collect::<Vec<_>>()
                        .join(", ");
                    format!("{path} {{ {parts} }}")
                }
                Definition::Variant(_) => {
                    let l = &i.layouts[t];
                    if l.offsets.len() == 1 {
                        format!("{path} {{ tag: fh1_le_u32(b, {off}) }}")
                    } else {
                        let (word_bytes, count, _) = variant_words(l);
                        let reader = if word_bytes == 8 {
                            "fh1_le_u64"
                        } else {
                            "fh1_le_u32"
                        };
                        let base = off + l.offsets[1];
                        let words = (0..count)
                            .map(|k| format!("{reader}(b, {})", base + k * word_bytes))
                            .collect::<Vec<_>>()
                            .join(", ");
                        format!("{path} {{ tag: fh1_le_u32(b, {off}), payload: [{words}] }}")
                    }
                }
                Definition::Resource => unreachable!("ownership types rejected by blood_validate"),
            }
        }
    }
}

fn emit_byte_helpers(s: &mut String) {
    s.push_str(
        "priv fn fh1_dec_bool(b: [u8], off: u64) -> bool {
    let v = b[off]
    assert v <= 1
    v != 0
}

priv fn fh1_le_u16(b: [u8], off: u64) -> u16 {
    b[off].to_u16() | (b[off + 1].to_u16() << 8)
}

priv fn fh1_le_u32(b: [u8], off: u64) -> u32 {
    b[off].to_u32()
        | (b[off + 1].to_u32() << 8)
        | (b[off + 2].to_u32() << 16)
        | (b[off + 3].to_u32() << 24)
}

priv fn fh1_le_u64(b: [u8], off: u64) -> u64 {
    b[off].to_u64()
        | (b[off + 1].to_u64() << 8)
        | (b[off + 2].to_u64() << 16)
        | (b[off + 3].to_u64() << 24)
        | (b[off + 4].to_u64() << 32)
        | (b[off + 5].to_u64() << 40)
        | (b[off + 6].to_u64() << 48)
        | (b[off + 7].to_u64() << 56)
}

",
    );
}

fn emit_enum_decoder(
    i: &Interface,
    bindings: Option<&Bindings>,
    scope: TypeScope,
    t: &str,
    s: &mut String,
) {
    let cases = i.cases(t).unwrap();
    let path = type_path(i, bindings, scope, t);
    let helper = format!("fh1_decode_{}", local(t));
    let first = cases.keys().next().unwrap();
    writeln!(s, "priv fn {helper}(v: u32) -> {path} {{").unwrap();
    writeln!(s, "    match v {{").unwrap();
    for code in cases.keys() {
        writeln!(s, "        {code} => {path} {{ raw: {code}u32 }},").unwrap();
    }
    writeln!(
        s,
        "        _ => {{ assert false; {path} {{ raw: {first}u32 }} }},"
    )
    .unwrap();
    writeln!(s, "    }}").unwrap();
    writeln!(s, "}}\n").unwrap();
}

fn enum_valid_expr(cases: &BTreeMap<u32, String>, var: &str) -> String {
    cases
        .keys()
        .map(|code| format!("{var} == {code}"))
        .collect::<Vec<_>>()
        .join(" || ")
}

fn emit_type(
    i: &Interface,
    bindings: Option<&Bindings>,
    n: &str,
    seen: &mut BTreeSet<String>,
    emitted: &mut Vec<String>,
    s: &mut String,
) {
    if scalar(n) || alias(bindings, i, n).is_some() || !seen.insert(n.into()) {
        return;
    }
    let name = ident(&local(n));
    match &i.contract.types[n] {
        Definition::Resource => unreachable!("ownership types rejected by blood_validate"),
        Definition::Enum(cases) => {
            writeln!(s, "@repr(transparent) @derive(Copy, Eq)").unwrap();
            writeln!(s, "pub struct {name} {{").unwrap();
            writeln!(s, "    pub raw: u32").unwrap();
            writeln!(s, "}}\n").unwrap();
            for (code, case) in cases {
                writeln!(
                    s,
                    "pub fn {name}.{}() -> {name} {{ {name} {{ raw: {code}u32 }} }}",
                    ident(case)
                )
                .unwrap();
            }
            if !cases.values().any(|k| k == "from_u32") {
                writeln!(s, "pub fn {name}.from_u32(v: u32) -> Option<{name}> {{").unwrap();
                writeln!(s, "    match v {{").unwrap();
                for code in cases.keys() {
                    writeln!(s, "        {code} => .Some({name} {{ raw: {code}u32 }}),").unwrap();
                }
                writeln!(s, "        _ => .None,").unwrap();
                writeln!(s, "    }}").unwrap();
                writeln!(s, "}}").unwrap();
            }
            s.push('\n');
        }
        Definition::Record(fields) => {
            for f in fields {
                emit_type(i, bindings, f.ty.pod().unwrap(), seen, emitted, s);
            }
            writeln!(s, "@repr(C) @derive(Copy, Eq)").unwrap();
            writeln!(s, "pub struct {name} {{").unwrap();
            for f in fields {
                let ft = type_path(i, bindings, TypeScope::Local, f.ty.pod().unwrap());
                writeln!(s, "    pub {}: {ft}", ident(&f.name)).unwrap();
            }
            writeln!(s, "}}\n").unwrap();
        }
        Definition::Variant(cases) => {
            for c in cases.values() {
                if let Some(t) = &c.payload {
                    emit_type(i, bindings, t.pod().unwrap(), seen, emitted, s);
                }
            }
            let l = &i.layouts[n];
            if l.offsets.len() == 1 {
                writeln!(s, "@repr(C) @derive(Copy, Eq)").unwrap();
                writeln!(s, "pub struct {name} {{").unwrap();
                writeln!(s, "    pub tag: u32").unwrap();
                writeln!(s, "}}\n").unwrap();
                for (tag, case) in cases {
                    let k = ident(&case.name);
                    writeln!(
                        s,
                        "pub fn {name}.{k}() -> {name} {{ {name} {{ tag: {tag}u32 }} }}"
                    )
                    .unwrap();
                    writeln!(
                        s,
                        "pub fn {name}.is_{}(x: {name}) -> bool {{ x.tag == {tag} }}",
                        case.name
                    )
                    .unwrap();
                }
                s.push('\n');
            } else {
                let (_, count, word_ty) = variant_words(l);
                let payload_bytes = l.size - l.offsets[1];
                let cast = format!("fh1_cast_{}", local(n));
                let needs_bytes = cases
                    .values()
                    .filter_map(|c| c.payload.as_ref())
                    .any(|t| needs_byte_decode(t.pod().unwrap()));

                writeln!(s, "@repr(C, union)").unwrap();
                writeln!(s, "priv struct {cast} {{").unwrap();
                writeln!(s, "    raw: [{word_ty}; {count}]").unwrap();
                if needs_bytes {
                    writeln!(s, "    bytes: [u8; {payload_bytes}]").unwrap();
                }
                for case in cases.values() {
                    if let Some(t) = &case.payload {
                        let ft = type_path(i, bindings, TypeScope::Local, t.pod().unwrap());
                        writeln!(s, "    {}: {ft}", ident(&case.name)).unwrap();
                    }
                }
                writeln!(s, "}}\n").unwrap();

                writeln!(s, "@repr(C) @derive(Copy)").unwrap();
                writeln!(s, "pub struct {name} {{").unwrap();
                writeln!(s, "    pub tag: u32").unwrap();
                writeln!(s, "    pub payload: [{word_ty}; {count}]").unwrap();
                writeln!(s, "}}\n").unwrap();

                for (tag, case) in cases {
                    let k = ident(&case.name);
                    if let Some(t) = &case.payload {
                        let inner = t.pod().unwrap();
                        let ft = type_path(i, bindings, TypeScope::Local, inner);
                        writeln!(s, "pub fn {name}.{k}(v: {ft}) -> {name} {{").unwrap();
                        writeln!(s, "    let u = {cast} {{ {k}: v }}").unwrap();
                        writeln!(s, "    {name} {{ tag: {tag}u32, payload: u.raw }}").unwrap();
                        writeln!(s, "}}").unwrap();

                        writeln!(
                            s,
                            "pub fn {name}.as_{}(x: {name}) -> Option<{ft}> {{",
                            case.name
                        )
                        .unwrap();
                        writeln!(s, "    if x.tag == {tag} {{").unwrap();
                        writeln!(s, "        let u = {cast} {{ raw: x.payload }}").unwrap();
                        if needs_byte_decode(inner) {
                            writeln!(s, "        let b = u.bytes").unwrap();
                            let expr = decode_from_bytes(i, bindings, TypeScope::Local, inner, 0);
                            writeln!(s, "        .Some({expr})").unwrap();
                        } else {
                            writeln!(s, "        .Some(u.{k})").unwrap();
                        }
                        writeln!(s, "    }} else {{").unwrap();
                        writeln!(s, "        .None").unwrap();
                        writeln!(s, "    }}").unwrap();
                        writeln!(s, "}}").unwrap();
                    } else {
                        writeln!(s, "pub fn {name}.{k}() -> {name} {{").unwrap();
                        writeln!(
                            s,
                            "    {name} {{ tag: {tag}u32, payload: [0{word_ty}; {count}] }}"
                        )
                        .unwrap();
                        writeln!(s, "}}").unwrap();
                        writeln!(
                            s,
                            "pub fn {name}.is_{}(x: {name}) -> bool {{ x.tag == {tag} }}",
                            case.name
                        )
                        .unwrap();
                    }
                }
                s.push('\n');

                writeln!(s, "impl std.Eq for {name} {{").unwrap();
                writeln!(s, "    fn eq(a: {name}, b: {name}) -> bool {{").unwrap();
                writeln!(s, "        if a.tag != b.tag {{ return false }}").unwrap();
                writeln!(s, "        match a.tag {{").unwrap();
                for (tag, case) in cases {
                    if case.payload.is_some() {
                        writeln!(
                            s,
                            "            {tag} => a.as_{}() == b.as_{}(),",
                            case.name, case.name
                        )
                        .unwrap();
                    } else {
                        writeln!(s, "            {tag} => true,").unwrap();
                    }
                }
                writeln!(s, "            _ => false,").unwrap();
                writeln!(s, "        }}").unwrap();
                writeln!(s, "    }}").unwrap();
                writeln!(s, "}}\n").unwrap();
            }
        }
    }
    emitted.push(n.into());
}

fn emit_types_and_layouts(i: &Interface, bindings: Option<&Bindings>, s: &mut String) {
    let needs_bytes = i.contract.types.iter().any(|(n, d)| {
        alias(bindings, i, n).is_none()
            && matches!(d, Definition::Variant(cases) if i.layouts[n].offsets.len() > 1
                && cases.values().filter_map(|c| c.payload.as_ref()).any(|t| needs_byte_decode(t.pod().unwrap())))
    });
    if needs_bytes {
        emit_byte_helpers(s);
    }
    let mut seen = BTreeSet::new();
    let mut emitted = Vec::new();
    for n in i.contract.types.keys() {
        emit_type(i, bindings, n, &mut seen, &mut emitted, s);
    }
    writeln!(s, "pub fn fh1_assert_layouts() {{").unwrap();
    for n in &emitted {
        let l = &i.layouts[n];
        let name = ident(&local(n));
        writeln!(s, "    assert std.mem.size_of<{name}>() == {}", l.size).unwrap();
        writeln!(s, "    assert std.mem.align_of<{name}>() == {}", l.align).unwrap();
    }
    writeln!(s, "}}\n").unwrap();
}

fn encode_scalar(i: &Interface, t: &str, expr: &str) -> String {
    if t == "bool" {
        format!("if {expr} {{ 1u32 }} else {{ 0u32 }}")
    } else if i.cases(t).is_some() {
        format!("{expr}.raw")
    } else if matches!(t, "u8" | "u16") {
        format!("{expr}.to_u32()")
    } else if matches!(t, "i8" | "i16") {
        format!("{expr}.to_i32()")
    } else {
        expr.to_owned()
    }
}

fn decode_scalar(i: &Interface, t: &str, var: &str, check: &mut String) -> String {
    if t == "bool" {
        writeln!(check, "    assert {var} <= 1").unwrap();
        format!("{var} != 0")
    } else if i.cases(t).is_some() {
        format!("fh1_decode_{}({var})", local(t))
    } else if t == "u8" {
        writeln!(check, "    assert {var} <= 255").unwrap();
        format!("{var}.to_u8()")
    } else if t == "u16" {
        writeln!(check, "    assert {var} <= 65535").unwrap();
        format!("{var}.to_u16()")
    } else if t == "i8" {
        writeln!(check, "    assert {var} >= -128 && {var} <= 127").unwrap();
        format!("{var}.to_i8()")
    } else if t == "i16" {
        writeln!(check, "    assert {var} >= -32768 && {var} <= 32767").unwrap();
        format!("{var}.to_i16()")
    } else {
        var.to_owned()
    }
}

fn import_checked_types(i: &Interface) -> BTreeSet<&str> {
    i.lowered
        .values()
        .filter(|l| l.out)
        .map(|l| l.value.as_str())
        .collect()
}

impl Bindings {
    /// Hub module names whose `hub.<m>` package is referenced by nominal types inside `i`.
    /// Callers use this to populate `deps` in `hub_dep_<mod>/package.blood` or `hub_exports/package.blood`.
    pub fn blood_type_deps(&self, i: &Interface) -> BTreeSet<String> {
        let mut deps = BTreeSet::new();
        for n in i.contract.types.keys() {
            if let Some((module, _)) = alias(Some(self), i, n) {
                deps.insert(module.to_owned());
            }
        }
        deps
    }
}

impl Interface {
    /// Reject contracts that use `fh1` features not yet supported by Blood (Phase 1).
    pub fn blood_validate(&self) -> Result<(), String> {
        if self.uses_ownership() {
            return Err(format!(
                "Blood Hub bindings do not yet support ownership or resource types (OwnedBytes, OwnedString, OwnedVec, Own, Borrow) in contract '{}'",
                self.id
            ));
        }
        for (name, def) in &self.contract.types {
            let ty = name.rsplit('.').next().unwrap();
            if matches!(ty, "Service" | "String" | "Substring") {
                return Err(format!(
                    "reserved Blood type name '{name}' in contract '{}'",
                    self.id
                ));
            }
            // These method names stay reserved even when written as raw identifiers.
            let reserved = |case: &&str| matches!(*case, "copy" | "clone");
            let constructor = match def {
                Definition::Enum(cases) => cases.values().map(String::as_str).find(reserved),
                Definition::Variant(cases) => {
                    cases.values().map(|c| c.name.as_str()).find(reserved)
                }
                _ => None,
            };
            if let Some(case) = constructor {
                return Err(format!(
                    "reserved Blood constructor '{name}.{case}' in contract '{}'",
                    self.id
                ));
            }
        }
        Ok(())
    }

    /// True if `hub.<dep>` defines a `shareable extern service Service`.
    pub fn blood_has_service(&self) -> bool {
        !self.lowered.is_empty()
    }

    /// Defining modules of nominal types imported into this contract.
    pub fn blood_type_imports(&self) -> BTreeSet<&str> {
        self.contract
            .types
            .keys()
            .filter_map(|n| n.split_once('.').map(|(m, _)| m))
            .collect()
    }

    /// Exact list of C FFI symbols referenced by `hub.<dep>`'s `extern service Service`.
    pub fn blood_import_ffi_symbols(&self) -> Result<Vec<String>, String> {
        self.blood_validate()?;
        let mut syms = Vec::new();
        for l in self.lowered.values() {
            syms.push(l.symbol.clone());
        }
        for t in import_checked_types(self) {
            syms.push(self.check(t));
        }
        Ok(syms)
    }

    /// Emit `hub.<dep>/lib.blood`: `@repr(C)` types, layout checks, `shareable extern service Service`,
    /// and safe typed Blood wrapper functions.
    pub fn blood_import(&self, bindings: Option<&Bindings>) -> Result<String, String> {
        self.blood_validate()?;
        let mut s = String::new();
        writeln!(s, "namespace hub.{}\n", ident(self.module())).unwrap();
        emit_types_and_layouts(self, bindings, &mut s);

        // Emit private enum decoders for any enum returned by value or as a Result error.
        let mut enum_decoders = BTreeSet::new();
        for l in self.lowered.values() {
            if let Some(e) = &l.error {
                enum_decoders.insert(e.as_str());
            }
            if !l.out && self.cases(&l.value).is_some() {
                enum_decoders.insert(l.value.as_str());
            }
        }
        for e in enum_decoders {
            emit_enum_decoder(self, bindings, TypeScope::Local, e, &mut s);
        }

        if !self.lowered.is_empty() {
            writeln!(s, "pub shareable extern service Service {{").unwrap();
            for (n, f) in &self.contract.functions {
                let l = &self.lowered[n];
                let mut raw_params = Vec::new();
                for (j, p) in f.params.iter().enumerate() {
                    if let Some(elt) = p.ty.view() {
                        raw_params.push(format!(
                            "a{j}: [{}]",
                            type_path(self, bindings, TypeScope::Local, elt)
                        ));
                    } else {
                        let t = p.ty.pod().unwrap();
                        let wire = if self.contract.record(t) {
                            type_path(self, bindings, TypeScope::Local, t)
                        } else {
                            scalar_ty(&self.contract.widen(t), self.target.pointer_bits)
                        };
                        raw_params.push(format!("a{j}: {wire}"));
                    }
                }
                if l.presence() {
                    raw_params.push("mut present: u8".into());
                }
                if l.out {
                    raw_params.push(format!(
                        "mut out: {}",
                        type_path(self, bindings, TypeScope::Local, &l.value)
                    ));
                }
                let ret = if l.returns == "unit" {
                    String::new()
                } else {
                    format!(" -> {}", scalar_ty(&l.returns, self.target.pointer_bits))
                };
                writeln!(
                    s,
                    "    fn fh1_call_{n}({}){ret} = {:?}",
                    raw_params.join(", "),
                    l.symbol
                )
                .unwrap();
            }
            for t in import_checked_types(self) {
                writeln!(
                    s,
                    "    fn fh1_check_{}(xs: [{}]) = {:?}",
                    local(t),
                    type_path(self, bindings, TypeScope::Local, t),
                    self.check(t)
                )
                .unwrap();
            }
            writeln!(s, "}}\n").unwrap();

            for (n, f) in &self.contract.functions {
                let l = &self.lowered[n];
                let params = f
                    .params
                    .iter()
                    .enumerate()
                    .map(|(j, p)| {
                        format!(
                            "a{j}: {}",
                            value_ty(self, bindings, TypeScope::Local, &p.ty)
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                let ret = result_ty(self, bindings, TypeScope::Local, l);
                let ret_sig = if ret == "()" {
                    String::new()
                } else {
                    format!(" -> {ret}")
                };
                writeln!(
                    s,
                    "pub fn {}({params}){ret_sig} needs {{ Service }} {{",
                    ident(n)
                )
                .unwrap();

                let mut args = Vec::new();
                for (j, p) in f.params.iter().enumerate() {
                    let a = format!("a{j}");
                    if p.ty.view().is_some() {
                        args.push(a);
                    } else {
                        let t = p.ty.pod().unwrap();
                        if self.contract.record(t) {
                            args.push(a);
                        } else {
                            args.push(encode_scalar(self, t, &a));
                        }
                    }
                }
                if l.presence() {
                    writeln!(s, "    let present: u8 = 0u8").unwrap();
                    args.push("mut present".into());
                }
                if l.out {
                    let vty = type_path(self, bindings, TypeScope::Local, &l.value);
                    let init = dummy_value(self, bindings, TypeScope::Local, &l.value);
                    writeln!(s, "    let out: {vty} = {init}").unwrap();
                    args.push("mut out".into());
                }
                if l.returns == "unit" {
                    writeln!(s, "    Service.fh1_call_{n}({})", args.join(", ")).unwrap();
                } else {
                    writeln!(s, "    let raw = Service.fh1_call_{n}({})", args.join(", ")).unwrap();
                }
                if let Some(e) = &l.error {
                    writeln!(s, "    if raw != 0 {{").unwrap();
                    writeln!(s, "        return .Err(fh1_decode_{}(raw))", local(e)).unwrap();
                    writeln!(s, "    }}").unwrap();
                }
                if l.optional {
                    let flag = if l.presence() { "present" } else { "raw" };
                    let none = if l.error.is_some() {
                        ".Ok(.None)"
                    } else {
                        ".None"
                    };
                    writeln!(s, "    if {flag} == 0 {{ return {none} }}").unwrap();
                    writeln!(s, "    assert {flag} == 1").unwrap();
                }
                let mut val = if l.out {
                    writeln!(s, "    Service.fh1_check_{}([out])", local(&l.value)).unwrap();
                    "out".to_owned()
                } else if l.value == "unit" {
                    "()".to_owned()
                } else {
                    decode_scalar(self, &l.value, "raw", &mut s)
                };
                if l.optional {
                    val = format!(".Some({val})");
                }
                if l.error.is_some() {
                    val = format!(".Ok({val})");
                }
                if ret != "()" {
                    writeln!(s, "    {val}").unwrap();
                }
                writeln!(s, "}}\n").unwrap();
            }
        }
        Ok(s)
    }

    /// Emit `hub.exports/lib.blood`: exported nominal types and layout checks for a Blood provider.
    pub fn blood_exports_types(&self, bindings: Option<&Bindings>) -> Result<String, String> {
        self.blood_validate()?;
        let mut s = String::from("namespace hub.exports\n\n");
        emit_types_and_layouts(self, bindings, &mut s);
        Ok(s)
    }

    /// Emit the C trap-checking relay `.c` source for a Blood provider module.
    pub fn blood_relay(
        &self,
        rt_prefix: &str,
        guard_name: Option<&str>,
        imports: &[&Interface],
    ) -> Result<String, String> {
        self.blood_validate()?;
        if !valid_c_ident(rt_prefix) {
            return Err(format!("invalid Blood runtime prefix '{rt_prefix}'"));
        }
        let mut s = self.c_types();
        writeln!(s, "extern int32_t {rt_prefix}_last_trap_code(void);").unwrap();
        if let Some(name) = guard_name {
            s.push_str(&guard(Language::Blood, name, imports));
        }
        for (n, f) in &self.contract.functions {
            let l = &self.lowered[n];
            let sym = &l.symbol;
            let blood_sym = format!("fh1_blood_{sym}");
            let ret = c::ty(self, &l.returns);
            let mut raw = Vec::new();
            let mut call_args = Vec::new();
            for p in &l.params {
                let a = &p.name;
                let t = c::ty(self, &p.ty);
                match p.mode {
                    Mode::Read => raw.push(format!("const {t} *{a}")),
                    Mode::Write | Mode::Take => raw.push(format!("{t} *{a}")),
                    Mode::Value => raw.push(format!("{t} {a}")),
                }
            }
            for (j, p) in f.params.iter().enumerate() {
                if p.ty.view().is_some() {
                    call_args.push(format!("n{j} ? a{j} : NULL"));
                    call_args.push(format!("n{j}"));
                } else {
                    call_args.push(format!("a{j}"));
                }
            }
            if l.presence() {
                call_args.push("&fh1_has".into());
            }
            if l.out {
                call_args.push("&fh1_value".into());
            }
            let proto = if raw.is_empty() {
                "void".into()
            } else {
                raw.join(", ")
            };
            writeln!(s, "extern {ret} {blood_sym}({proto});").unwrap();
            writeln!(s, "{ret} {sym}({proto}) {{").unwrap();
            if l.presence() {
                writeln!(s, "if (!present) abort();").unwrap();
            }
            if l.out {
                writeln!(s, "if (!out) abort();").unwrap();
            }
            for (j, p) in f.params.iter().enumerate() {
                if p.ty.view().is_some() {
                    writeln!(s, "{}(a{j}, n{j});", self.check(view_key(&p.ty))).unwrap();
                } else if let Type::Value(t) = &p.ty {
                    if self.contract.record(t) {
                        writeln!(s, "{}(a{j}, 1);", self.check(t)).unwrap();
                    } else {
                        s.push_str(&c::bounds(self, t, &format!("a{j}")));
                    }
                }
            }
            if l.presence() {
                writeln!(s, "uint8_t fh1_has;").unwrap();
            }
            if l.out {
                writeln!(s, "{} fh1_value;", c::ty(self, &l.value)).unwrap();
            }
            if ret == "void" {
                writeln!(s, "{blood_sym}({});", call_args.join(", ")).unwrap();
            } else {
                writeln!(
                    s,
                    "{ret} fh1_status = {blood_sym}({});",
                    call_args.join(", ")
                )
                .unwrap();
            }
            writeln!(s, "if ({rt_prefix}_last_trap_code() != 0) abort();").unwrap();
            if l.status() {
                if let Some(e) = &l.error {
                    writeln!(s, "if (fh1_status) {{").unwrap();
                    s.push_str(&c::bounds(self, e, "fh1_status"));
                    writeln!(s, "return fh1_status;\n}}").unwrap();
                }
                if l.optional && !l.presence() {
                    writeln!(
                        s,
                        "if (fh1_status > 1) abort();\nif (!fh1_status) return 0;"
                    )
                    .unwrap();
                }
                if l.presence() {
                    writeln!(
                        s,
                        "if (fh1_has > 1) abort();\n*present = fh1_has;\nif (!fh1_has) return 0;"
                    )
                    .unwrap();
                }
                if l.out {
                    writeln!(
                        s,
                        "{}(&fh1_value, 1);\n*out = fh1_value;",
                        self.output_check(n)
                    )
                    .unwrap();
                }
                writeln!(s, "return fh1_status;").unwrap();
            } else if l.out {
                writeln!(
                    s,
                    "{}(&fh1_value, 1);\n*out = fh1_value;",
                    self.output_check(n)
                )
                .unwrap();
            } else if l.value != "unit" {
                s.push_str(&c::bounds(self, &l.value, "fh1_status"));
                writeln!(s, "return fh1_status;").unwrap();
            }
            writeln!(s, "}}").unwrap();
        }
        Ok(s)
    }
}

/// Exact list of C FFI `@export` symbols emitted by `blood_bridge`.
pub fn blood_bridge_ffi_symbols(
    own: Option<&Interface>,
    entry_module: Option<&str>,
) -> Result<Vec<String>, String> {
    let mut syms = Vec::new();
    if let Some(i) = own {
        i.blood_validate()?;
        for l in i.lowered.values() {
            syms.push(format!("fh1_blood_{}", l.symbol));
        }
    }
    if let Some(module) = entry_module {
        if !module_name(module) {
            return Err(format!("invalid Blood entry module name '{module}'"));
        }
        syms.push(format!("fh1_blood_start_{module}"));
    }
    Ok(syms)
}

/// Emit `hub_bridge/lib.blood` containing `@export("fh1_blood_<sym>")` adapters for `own`
/// and/or `@export("fh1_blood_start_<mod>")` for a mixed Blood `bin` entry.
pub fn blood_bridge(
    user_namespace: &str,
    own: Option<&Interface>,
    imports: &[&Interface],
    bindings: Option<&Bindings>,
    entry: Option<&BloodEntry<'_>>,
) -> Result<String, String> {
    if !valid_blood_namespace(user_namespace) {
        return Err(format!("invalid Blood namespace '{user_namespace}'"));
    }
    if let Some(i) = own {
        i.blood_validate()?;
    }
    for dep in imports {
        dep.blood_validate()?;
    }
    let mut services = BTreeSet::new();
    for dep in imports {
        if dep.blood_has_service() {
            services.insert(format!("hub.{}.Service", ident(dep.module())));
        }
    }

    let mut s = String::from("namespace hub_bridge\n\n");

    if let Some(i) = own {
        let mut enum_decoders = BTreeSet::new();
        for f in i.contract.functions.values() {
            for p in &f.params {
                if let Type::Value(t) = &p.ty
                    && i.cases(t).is_some()
                {
                    enum_decoders.insert(t.as_str());
                }
            }
        }
        for e in enum_decoders {
            emit_enum_decoder(i, bindings, TypeScope::Bridge, e, &mut s);
        }

        for (n, f) in &i.contract.functions {
            let l = &i.lowered[n];
            let export_sym = format!("fh1_blood_{}", l.symbol);
            let mut params = Vec::new();
            for (j, p) in f.params.iter().enumerate() {
                if let Some(elt) = p.ty.view() {
                    params.push(format!(
                        "a{j}: [{}]",
                        type_path(i, bindings, TypeScope::Bridge, elt)
                    ));
                } else {
                    let t = p.ty.pod().unwrap();
                    let wire = if i.contract.record(t) {
                        type_path(i, bindings, TypeScope::Bridge, t)
                    } else {
                        scalar_ty(&i.contract.widen(t), i.target.pointer_bits)
                    };
                    params.push(format!("a{j}: {wire}"));
                }
            }
            if l.presence() {
                params.push("present: std.ffi.MutPtr<u8>".into());
            }
            if l.out {
                params.push(format!(
                    "out: std.ffi.MutPtr<{}>",
                    type_path(i, bindings, TypeScope::Bridge, &l.value)
                ));
            }
            let ret_sig = if l.returns == "unit" {
                String::new()
            } else {
                format!(" -> {}", scalar_ty(&l.returns, i.target.pointer_bits))
            };
            writeln!(s, "@export({export_sym:?})").unwrap();
            writeln!(s, "pub fn fh1_blood_{n}({}){ret_sig} {{", params.join(", ")).unwrap();

            let mut providers: Vec<String> = services.iter().cloned().collect();
            if l.presence() || l.out {
                providers.push("std.Unsafe".into());
            }
            let indent = if providers.is_empty() {
                "    "
            } else {
                writeln!(s, "    provide {{ {} }} {{", providers.join(", ")).unwrap();
                "        "
            };

            let mut call_args = Vec::new();
            for (j, p) in f.params.iter().enumerate() {
                let a = format!("a{j}");
                if p.ty == Type::StrView {
                    writeln!(
                        s,
                        "{indent}let x{j} = try {{ std.text.from_utf8_slice({a})? }} catch {{ _ => {{ assert false; \"\" }} }}"
                    )
                    .unwrap();
                    call_args.push(format!("x{j}"));
                } else if p.ty.view().is_some() {
                    call_args.push(a);
                } else {
                    let t = p.ty.pod().unwrap();
                    if i.contract.record(t) {
                        call_args.push(a);
                    } else {
                        let mut check = String::new();
                        let expr = decode_scalar(i, t, &a, &mut check);
                        for line in check.lines() {
                            writeln!(s, "{indent}{}", line.trim_start()).unwrap();
                        }
                        call_args.push(expr);
                    }
                }
            }

            let call = format!(
                "{}.{}({})",
                namespace_path(user_namespace),
                ident(n),
                call_args.join(", ")
            );
            if let Some(e) = &l.error {
                let valid = enum_valid_expr(i.cases(e).unwrap(), "e.raw");
                writeln!(s, "{indent}match {call} {{").unwrap();
                writeln!(s, "{indent}    .Err(e) => {{").unwrap();
                writeln!(s, "{indent}        assert {valid}").unwrap();
                writeln!(s, "{indent}        e.raw").unwrap();
                writeln!(s, "{indent}    }},").unwrap();
                if l.optional {
                    writeln!(s, "{indent}    .Ok(opt) => match opt {{").unwrap();
                    writeln!(s, "{indent}        .None => {{").unwrap();
                    writeln!(s, "{indent}            present.write(0u8)").unwrap();
                    writeln!(s, "{indent}            0u32").unwrap();
                    writeln!(s, "{indent}        }},").unwrap();
                    writeln!(s, "{indent}        .Some(v) => {{").unwrap();
                    writeln!(s, "{indent}            present.write(1u8)").unwrap();
                    writeln!(s, "{indent}            out.write(v)").unwrap();
                    writeln!(s, "{indent}            0u32").unwrap();
                    writeln!(s, "{indent}        }},").unwrap();
                    writeln!(s, "{indent}    }},").unwrap();
                } else if l.out {
                    writeln!(s, "{indent}    .Ok(v) => {{").unwrap();
                    writeln!(s, "{indent}        out.write(v)").unwrap();
                    writeln!(s, "{indent}        0u32").unwrap();
                    writeln!(s, "{indent}    }},").unwrap();
                } else {
                    writeln!(s, "{indent}    .Ok(_) => 0u32,").unwrap();
                }
                writeln!(s, "{indent}}}").unwrap();
            } else if l.optional {
                writeln!(s, "{indent}match {call} {{").unwrap();
                writeln!(s, "{indent}    .None => 0u32,").unwrap();
                writeln!(s, "{indent}    .Some(v) => {{").unwrap();
                writeln!(s, "{indent}        out.write(v)").unwrap();
                writeln!(s, "{indent}        1u32").unwrap();
                writeln!(s, "{indent}    }},").unwrap();
                writeln!(s, "{indent}}}").unwrap();
            } else if l.out {
                writeln!(s, "{indent}let v = {call}").unwrap();
                writeln!(s, "{indent}out.write(v)").unwrap();
            } else if l.value == "unit" {
                writeln!(s, "{indent}{call}").unwrap();
            } else if let Some(cases) = i.cases(&l.value) {
                let valid = enum_valid_expr(cases, "v.raw");
                writeln!(s, "{indent}let v = {call}").unwrap();
                writeln!(s, "{indent}assert {valid}").unwrap();
                writeln!(s, "{indent}v.raw").unwrap();
            } else {
                writeln!(s, "{indent}let v = {call}").unwrap();
                writeln!(s, "{indent}{}", encode_scalar(i, &l.value, "v")).unwrap();
            }

            if !providers.is_empty() {
                writeln!(s, "    }}").unwrap();
            }
            writeln!(s, "}}\n").unwrap();
        }
    }

    if let Some(entry) = entry {
        if !module_name(entry.module) {
            return Err(format!(
                "invalid Blood entry module name '{}'",
                entry.module
            ));
        }
        if !valid_blood_namespace(entry.namespace) {
            return Err(format!(
                "invalid Blood entry namespace '{}'",
                entry.namespace
            ));
        }
        if !valid_c_ident(entry.function) || entry.function == "main" {
            return Err(format!(
                "invalid Blood entry function '{}': Blood v0.0.28 forbids calling 'main' from @export",
                entry.function
            ));
        }
        let start_sym = format!("fh1_blood_start_{}", entry.module);
        let mut providers = vec!["std.sys.Host".to_owned()];
        providers.extend(services.iter().cloned());
        writeln!(s, "@export({start_sym:?})").unwrap();
        writeln!(s, "pub fn {start_sym}() -> u8 {{").unwrap();
        writeln!(s, "    provide {{ {} }} {{", providers.join(", ")).unwrap();
        if entry.returns_u8 {
            writeln!(
                s,
                "        {}.{}()",
                namespace_path(entry.namespace),
                ident(entry.function)
            )
            .unwrap();
        } else {
            writeln!(
                s,
                "        {}.{}()",
                namespace_path(entry.namespace),
                ident(entry.function)
            )
            .unwrap();
            writeln!(s, "        0u8").unwrap();
        }
        writeln!(s, "    }}").unwrap();
        writeln!(s, "}}\n").unwrap();
    }

    Ok(s)
}

/// Emit the tiny C entry launcher `.c` source for a mixed Blood `bin` module.
pub fn blood_entry_launcher(
    module: &str,
    rt_prefix: &str,
    guard_name: Option<&str>,
    imports: &[&Interface],
) -> Result<String, String> {
    if !module_name(module) {
        return Err(format!("invalid Blood entry module name '{module}'"));
    }
    if !valid_c_ident(rt_prefix) {
        return Err(format!("invalid Blood runtime prefix '{rt_prefix}'"));
    }
    let mut s = String::from("#include <stdint.h>\n#include <stdlib.h>\n");
    writeln!(s, "extern uint8_t fh1_blood_start_{module}(void);").unwrap();
    writeln!(s, "extern int32_t {rt_prefix}_last_trap_code(void);").unwrap();
    if let Some(name) = guard_name {
        s.push_str(&guard(Language::Blood, name, imports));
    }
    writeln!(
        s,
        "int main(int argc, char **argv) {{
    (void)argc;
    (void)argv;
    uint8_t fh1_status = fh1_blood_start_{module}();
    if ({rt_prefix}_last_trap_code() != 0) abort();
    return (int)fh1_status;
}}"
    )
    .unwrap();
    Ok(s)
}

impl Generator<'_> {
    pub(super) fn blood(&self) -> String {
        if self.export {
            blood_bridge(self.i.module(), Some(self.i), &[], self.bindings, None)
                .unwrap_or_else(|e| panic!("{e}"))
        } else {
            self.i
                .blood_import(self.bindings)
                .unwrap_or_else(|e| panic!("{e}"))
        }
    }
}
