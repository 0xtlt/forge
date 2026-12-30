//! The public entry is C for every ownership-bearing operation. It validates
//! the whole frame, then moves into guarded locals and calls the language
//! adapter. Pure value calls retain their direct ABI.
use super::*;

const SDK: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/", env!("FORGE_ALLOC_HEADER")));
const HEADER: &str = include_str!("ownership.h");
const INTERNAL: &str = include_str!("ownership_internal.h");

pub fn go_ownership() -> (String, &'static str) {
    (format!("{SDK}{HEADER}{INTERNAL}"), include_str!("ownership.go.in"))
}

pub fn ownership_runtime(forge: bool, hardened: bool, objc: bool) -> String {
    let mut s = String::from("#ifndef _WIN32\n#define _POSIX_C_SOURCE 200809L\n#endif\n#include <stdlib.h>\n");
    if forge {
        s.push_str("#define FH1_FORGE 1\n");
    }
    if hardened {
        s.push_str("#define FH1_HARDENED 1\n");
    }
    s.push_str(SDK);
    s.push_str(HEADER);
    s.push_str(INTERNAL);
    s.push_str(include_str!("ownership.c"));
    if objc {
        s.push_str(include_str!("ownership_objc.h"));
        s.push_str(include_str!("ownership.m"));
    }
    s
}
impl Interface {
    pub(super) fn runtime_symbol(&self) -> String {
        format!("{}_runtime", self.sentinel)
    }
    pub(super) fn ownership_header(&self, s: &mut String, published: bool) {
        s.push_str(SDK);
        s.push_str(HEADER);
        if published {
            let symbol = self.runtime_symbol();
            writeln!(
                s,
                "extern const fh1_runtime {symbol};\n#define {}_fh1 {symbol}",
                self.module()
            )
            .unwrap();
        } else {
            s.push_str(INTERNAL);
        }
    }
    /// A shared library exposes only the publishing contract's runtime table.
    pub fn shared_header(&self) -> String {
        Generator {
            i: self,
            export: false,
            bindings: None,
        }
        .c_header(true)
    }
    pub fn uses_ownership(&self) -> bool {
        self.contract.functions.values().any(Function::ownership)
            || self.contract.types.values().any(|d| matches!(d, Definition::Resource))
    }
    pub fn adapters(&self) -> impl Iterator<Item = String> + '_ {
        self.lowered
            .iter()
            .filter(|(n, _)| self.contract.functions[*n].ownership())
            .map(|(_, l)| format!("{}_impl", l.symbol))
    }
    pub(super) fn tag(&self, n: &str) -> String {
        let mut h = Hasher::derive_key("forge hub resource type v1");
        let (package, m) = self.id.rsplit_once('/').unwrap();
        let (m, n) = n.split_once('.').unwrap_or((m, n));
        h.field(package);
        h.field(m);
        h.field(n);
        format!("0x{}", &h.hex()[..16])
    }
    pub(super) fn check_owner(&self, t: &Type, ptr: &str, s: &mut String) {
        if let Type::Own(r) = t {
            writeln!(s, "fh1_check_handle(*{ptr}, {}ULL);", self.tag(r)).unwrap();
        } else {
            let elt = t.element().unwrap();
            let l = &self.layouts[elt];
            let key = if *t == Type::OwnedString { "StrView" } else { elt };
            writeln!(
                s,
                "fh1_validate({ptr},{},{});\n{}(({ptr})->data, ({ptr})->len/{});",
                l.size,
                l.align,
                self.check(key),
                l.size
            )
            .unwrap();
        }
    }
    pub(super) fn boundary(&self, n: &str, f: &Function, s: &mut String) {
        let l = &self.lowered[n];
        let ret = c::ty(self, &l.returns);
        let sig = join(l.params.iter().map(|p| {
            let (qualifier, ptr) = match p.mode {
                Mode::Read => ("const ", "*"),
                Mode::Value => ("", ""),
                _ => ("", "*"),
            };
            format!("{qualifier}{} {ptr}{}", c::ty(self, &p.ty), p.name)
        }));
        let sig = if sig.is_empty() { "void" } else { &sig };
        let sym = &l.symbol;
        writeln!(s, "extern {ret} {sym}_impl({sig});\n{ret} {sym}({sig}) {{").unwrap();
        let mut ranges = vec![];
        for p in &l.params {
            if p.mode == Mode::Value {
                continue;
            }
            let a = &p.name;
            let name = c::ty(self, &p.ty);
            let count = if p.mode == Mode::Read && f.params[a[1..].parse::<usize>().unwrap()].ty.view().is_some() {
                format!("n{}", &a[1..])
            } else {
                "1".into()
            };
            writeln!(s, "fh1_range({a},{count},sizeof({name}),_Alignof({name}));").unwrap();
            ranges.push((a.clone(), format!("{count} * sizeof({name})"), p.mode != Mode::Read));
        }
        let mut takes = String::new();
        let mut release = String::new();
        let mut handles = vec![];
        let mut loans = vec![];
        for (j, p) in f.params.iter().enumerate() {
            let a = format!("a{j}");
            if p.ty.view().is_some() {
                writeln!(s, "{}({a},n{j});", self.check(view_key(&p.ty))).unwrap();
            } else if let Type::Value(t) = &p.ty {
                if self.contract.record(t) {
                    writeln!(s, "{}({a},1);", self.check(t)).unwrap();
                } else {
                    s.push_str(&c::bounds(self, t, &a))
                }
            } else if let Type::Borrow(r) = &p.ty {
                loans.push((a.clone(), format!("{}ULL", self.tag(r))));
                writeln!(release, "fh1_end({a});").unwrap();
                handles.push((a, false));
            } else {
                self.check_owner(&p.ty, &a, s);
                let (ty, take, drop) = if p.ty.element().is_some() {
                    ranges.push((format!("{a}->data"), format!("{a}->capacity"), true));
                    ("fa_buffer_v1", "fh1_move", "fh1_destroy")
                } else {
                    handles.push((format!("*{a}"), true));
                    ("uint64_t", "fh1_take", "fh1_close")
                };
                writeln!(takes, "{ty} local{j}={take}({a});").unwrap();
                writeln!(release, "{drop}(&local{j});").unwrap();
            }
        }
        for (j, (a, len, exclusive)) in ranges.iter().enumerate() {
            for (b, size, other) in &ranges[..j] {
                if *exclusive || *other {
                    writeln!(s, "fh1_disjoint({a},{len},{b},{size});").unwrap();
                }
            }
        }
        for (j, (a, own)) in handles.iter().enumerate() {
            for (b, other) in &handles[..j] {
                if *own || *other {
                    writeln!(s, "if ({a}=={b}) abort();").unwrap();
                }
            }
        }
        if !loans.is_empty() {
            let ids = join(loans.iter().map(|(a, _)| a.clone()));
            let tags = join(loans.iter().map(|(_, tag)| tag.clone()));
            writeln!(s,"extern void fh1_begin_many(const uint64_t *,const uint64_t *,size_t);\nfh1_begin_many((const uint64_t[]){{{ids}}},(const uint64_t[]){{{tags}}},{});",loans.len()).unwrap();
        }
        s.push_str(&takes);
        if l.out {
            writeln!(s, "{} value;", c::ty(self, &l.value)).unwrap();
        }
        if l.presence() {
            s.push_str("uint8_t has;\n");
        }
        let args = join(l.params.iter().map(|p| match p.mode {
            Mode::Take => format!("&local{}", &p.name[1..]),
            Mode::Write if p.name == "out" => "&value".into(),
            Mode::Write => "&has".into(),
            _ => p.name.clone(),
        }));
        if ret != "void" {
            write!(s, "{ret} status=").unwrap();
        }
        writeln!(s, "{sym}_impl({args});\n{release}").unwrap();
        if let Some(e) = &l.error {
            s.push_str("if (status) {\n");
            s.push_str(&c::bounds(self, e, "status"));
            s.push_str("return status; }\n");
        }
        if l.presence() {
            s.push_str("if (has>1) abort(); *present=has; if (!has) return 0;\n");
        } else if l.optional {
            s.push_str("if (status>1) abort(); if (!status) return 0;\n");
        }
        if l.out {
            if f.success().transfer() {
                writeln!(s, "{}(&value,1);", self.output_check(n)).unwrap();
                if f.success().element().is_some() {
                    s.push_str("if (!value.len) fh1_destroy(&value);\n");
                }
            } else {
                writeln!(s, "{}(&value,1);", self.check(&l.value)).unwrap();
            }
            s.push_str("*out=value;\n");
        }
        if ret != "void" {
            s.push_str("return status;\n");
        }
        s.push_str("}\n");
    }
}
