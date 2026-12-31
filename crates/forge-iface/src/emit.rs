//! Emitters consume one side of a resolved interface. The other language
//! is intentionally absent from this API.
use super::*;
use std::fmt::Write;

mod blood;
pub use blood::{BloodEntry, blood_bridge, blood_bridge_ffi_symbols, blood_entry_launcher};
mod c;
mod ownership;
pub use ownership::{go_ownership, ownership_runtime};
mod js;
mod php;
pub use js::{js_bindings, node_addon, validate_js_bindings};
pub use php::{php_bindings, validate_php_bindings};
mod clang;
mod go;
pub use go::{go_handles, go_main};
mod swift;
pub use c::validate_c_symbols;
pub use clang::title;
mod rust;
mod zig;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Language {
    C,
    Rust,
    Zig,
    Cpp,
    ObjC,
    ObjCpp,
    Swift,
    Go,
    Blood,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Import,
    Export,
}

/// One nominal definition per compilation, including types reachable only
/// through two or more imported contracts. Prefer the defining facade.
pub struct Bindings {
    owners: BTreeMap<String, (String, String)>,
    owned: bool,
}
impl Bindings {
    pub fn new(imports: &[&Interface], export: Option<&Interface>) -> Self {
        let mut owners = BTreeMap::new();
        for i in imports {
            for n in i.contract.types.keys() {
                let binding = (i.module().to_owned(), local(n));
                if n.contains('.') {
                    owners.entry(n.clone()).or_insert(binding);
                } else {
                    owners.insert(format!("{}.{n}", i.module()), binding);
                }
            }
        }
        let owned = imports.iter().copied().chain(export).any(Interface::uses_ownership);
        Self { owners, owned }
    }
    pub fn ownership(&self, lang: Language) -> &'static str {
        if !self.owned {
            return "";
        }
        match lang {
            Language::Rust => include_str!("emit/ownership.rs.in"),
            Language::Swift => include_str!("emit/ownership.swift"),
            Language::Zig => include_str!("emit/ownership.zig"),
            _ => "",
        }
    }
    pub fn generate(&self, i: &Interface, lang: Language, side: Side) -> String {
        i.emit(lang, side, Some(self))
    }
}

impl Interface {
    /// Script clients borrow inputs for a single call. Do this before code
    /// generation so even an unused ownership function fails at plan time.
    fn validate_script_contract(&self) -> Result<(), String> {
        if self.uses_ownership() {
            return Err(format!(
                "{}: JS/TS/PHP clients in Phase 1 do not support ownership \
                 (OwnedBytes, OwnedString, OwnedVec, Own, Borrow or resource)",
                self.module()
            ));
        }
        Ok(())
    }

    pub fn generate(&self, lang: Language, side: Side) -> String {
        self.emit(lang, side, None)
    }
    fn emit(&self, lang: Language, side: Side, bindings: Option<&Bindings>) -> String {
        let mut adapter;
        let i = if side == Side::Export && lang != Language::Go && self.uses_ownership() {
            adapter = self.clone();
            for (name, l) in &mut adapter.lowered {
                if self.contract.functions[name].ownership() {
                    l.symbol.push_str("_impl");
                }
            }
            &adapter
        } else {
            self
        };
        let g = Generator {
            i,
            export: side == Side::Export,
            bindings,
        };
        match lang {
            Language::C => g.c(lang),
            Language::Cpp | Language::ObjC | Language::ObjCpp => g.clang(lang),
            Language::Swift => g.swift(),
            Language::Go => g.go(),
            Language::Blood => g.blood(),
            Language::Rust => g.rust(),
            Language::Zig => g.zig(),
        }
    }
    /// Common native companion. Kept apart from optimizable business code.
    pub fn support(&self) -> String {
        c::support(self)
    }
    /// Validators referenced by a published header are part of its contract.
    pub fn public_symbols(&self) -> impl Iterator<Item = String> + '_ {
        std::iter::once(self.sentinel.clone())
            .chain(self.lowered.values().map(|l| l.symbol.clone()))
            .chain(self.validators())
            .chain(self.uses_ownership().then(|| self.runtime_symbol()))
    }
    pub fn c_types(&self) -> String {
        c::types(self)
    }
    pub fn native_types(&self, lang: Language) -> String {
        clang::types(self, lang)
    }
    fn cases(&self, t: &str) -> Option<&BTreeMap<u32, String>> {
        if let Some(Definition::Enum(c)) = self.contract.types.get(t) {
            Some(c)
        } else {
            None
        }
    }
    fn check(&self, t: &str) -> String {
        format!("{}_check_{}", self.sentinel, local(t))
    }
    fn output_check(&self, n: &str) -> String {
        if self.contract.functions[n].success().transfer() {
            format!("{}_adopt_{n}", self.sentinel)
        } else {
            self.check(&self.lowered[n].value)
        }
    }
    fn validators(&self) -> impl Iterator<Item = String> + '_ {
        self.checked().into_iter().map(|t| self.check(t)).chain(
            self.contract
                .functions
                .iter()
                .filter(|(_, f)| f.success().transfer())
                .map(|(n, _)| self.output_check(n)),
        )
    }
    fn checked(&self) -> BTreeSet<&str> {
        let mut types = BTreeSet::new();
        for (n, f) in &self.contract.functions {
            for p in &f.params {
                if let Some(t) = p.ty.view() {
                    types.insert(if p.ty == Type::StrView { "StrView" } else { t });
                } else if let Type::Value(t) = &p.ty
                    && self.contract.record(t)
                {
                    types.insert(t);
                }
            }
            for t in f.params.iter().map(|p| &p.ty).chain([f.success()]) {
                if let Some(elt) = t.element() {
                    types.insert(if *t == Type::OwnedString { "StrView" } else { elt });
                }
            }
            let l = &self.lowered[n];
            if l.out && !f.success().transfer() {
                types.insert(&l.value);
            }
        }
        types
    }
}
fn local(t: &str) -> String {
    t.replace('.', "_")
}
fn join(parts: impl Iterator<Item = String>) -> String {
    parts.collect::<Vec<_>>().join(", ")
}
fn view_key(t: &Type) -> &str {
    if *t == Type::StrView {
        "StrView"
    } else {
        t.view().unwrap()
    }
}
struct Generator<'a> {
    i: &'a Interface,
    export: bool,
    bindings: Option<&'a Bindings>,
}
impl Generator<'_> {
    fn alias(&self, n: &str) -> Option<(&str, &str)> {
        let (module, name) = self.bindings?.owners.get(n)?;
        (module != self.i.module()).then_some((module, name))
    }
}

/// Each client keeps its own relocation even if all its calls disappear.
pub fn guard(lang: Language, name: &str, imports: &[&Interface]) -> String {
    let mut s = String::new();
    if imports.is_empty() {
        return s;
    }
    if lang == Language::Swift {
        let refs = imports
            .iter()
            .map(|i| format!("UInt32({})", i.sentinel))
            .collect::<Vec<_>>()
            .join(" &+ ");
        return format!(
            "#if compiler(>=6.3)\n@c({name})\n#else\n@_cdecl(\"{name}\")\n#endif\npublic func fh1_guard() -> UInt32 {{ {refs} }}\n"
        );
    }
    for i in imports {
        let symbol = &i.sentinel;
        match lang {
            Language::Cpp | Language::ObjCpp => writeln!(s, "extern \"C\" const unsigned char {symbol};"),
            Language::Swift | Language::Go | Language::Blood | Language::ObjC | Language::C => {
                writeln!(s, "extern const unsigned char {symbol};")
            }
            Language::Rust => writeln!(s, "unsafe extern \"C\" {{ static {symbol}: u8; }}"),
            Language::Zig => writeln!(s, "extern const {symbol}: u8;"),
        }
        .unwrap()
    }
    let refs = join(imports.iter().map(|i| format!("&{}", i.sentinel)));
    let count = imports.len();
    if matches!(lang, Language::Cpp | Language::ObjCpp) {
        s.push_str("extern \"C\"\n");
    }
    match lang {
        Language::Go | Language::Blood | Language::Swift | Language::Cpp | Language::ObjC | Language::ObjCpp | Language::C => writeln!(
            s,
            "#ifdef __ELF__\n__attribute__((used,retain))\n#else\n__attribute__((used))\n#endif\nconst void *const {name}[] = {{ {refs} }};"
        ),
        Language::Rust => writeln!(
            s,
            "#[used]\n#[unsafe(export_name=\"{name}\")]\nstatic FH1_GUARD: [&u8; {count}] = unsafe {{ [{refs}] }};"
        ),
        Language::Zig => writeln!(s, "export const {name}: [{count}]*const u8 = .{{ {refs} }};"),
    }
    .unwrap();
    s
}
