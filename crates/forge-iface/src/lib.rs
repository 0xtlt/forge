//! Compiler-independent, synchronous Forge Hub contracts.
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

mod emit;
mod hash;
mod lower;
mod parse;
pub use emit::*;
pub use hash::Hasher;
pub use lower::*;
pub use parse::{inline, parse};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Type {
    Value(String),
    OwnedBytes,
    OwnedString,
    OwnedVec(Box<Type>),
    Own(String),
    Borrow(String),
    BytesView,
    StrView,
    Slice(Box<Type>),
    Option(Box<Type>),
    Result(Box<Type>, String),
}
impl Type {
    fn element(&self) -> Option<&str> {
        match self {
            Self::OwnedBytes | Self::OwnedString => Some("u8"),
            Self::OwnedVec(t) => Some(t.pod().expect("resolved element")),
            _ => None,
        }
    }
    fn transfer(&self) -> bool {
        matches!(
            self,
            Self::OwnedBytes | Self::OwnedString | Self::OwnedVec(_) | Self::Own(_)
        )
    }
    fn pod(&self) -> Result<&str, String> {
        match self {
            Self::Value(n) if n != "unit" => Ok(n),
            _ => Err(format!("expected nonempty POD value, found {self:?}")),
        }
    }
    fn view(&self) -> Option<&str> {
        match self {
            Self::BytesView | Self::StrView => Some("u8"),
            Self::Slice(t) => Some(t.pod().unwrap()),
            _ => None,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Field {
    pub name: String,
    pub ty: Type,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Definition {
    Resource,
    Record(Vec<Field>),
    Enum(BTreeMap<u32, String>),
    Variant(BTreeMap<u32, Case>),
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Case {
    pub name: String,
    pub payload: Option<Type>,
}
impl Definition {
    fn members(&mut self) -> Vec<&mut Type> {
        match self {
            Self::Record(fields) => fields.iter_mut().map(|f| &mut f.ty).collect(),
            Self::Variant(cases) => cases.values_mut().filter_map(|c| c.payload.as_mut()).collect(),
            Self::Resource | Self::Enum(_) => vec![],
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Function {
    pub params: Vec<Field>,
    pub result: Type,
}
impl Function {
    fn success(&self) -> &Type {
        let t = if let Type::Result(t, _) = &self.result {
            t.as_ref()
        } else {
            &self.result
        };
        if let Type::Option(t) = t { t } else { t }
    }
    fn ownership(&self) -> bool {
        self.success().transfer()
            || self
                .params
                .iter()
                .any(|p| p.ty.transfer() || matches!(p.ty, Type::Borrow(_)))
    }
}
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Contract {
    pub types: BTreeMap<String, Definition>,
    pub functions: BTreeMap<String, Function>,
}

pub fn identifier(n: &str) -> bool {
    n.as_bytes().first().is_some_and(u8::is_ascii_alphabetic)
        && n.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        && !n.starts_with("fh1_")
        && !n
            .strip_prefix(['i', 'u'])
            .is_some_and(|width| !width.is_empty() && width.bytes().all(|b| b.is_ascii_digit()))
        && !"Self in anyopaque usize isize f16 f32 f64 f80 f128 comptime_float comptime_int anyerror noreturn
        c_char c_short c_ushort c_int c_uint c_long c_ulong c_longlong c_ulonglong c_longdouble
        fa_buffer_v1 OwnedBytes OwnedString OwnedVec Own Borrow resource
        abstract addrspace align alignas alignof allowzero and and_eq anyframe anytype as asm async auto
        await become bitand bitor bool box break callconv case catch char char16_t char32_t char8_t class
        co_await co_return co_yield compl comptime concept const const_cast consteval constexpr constinit
        continue crate decltype default defer delete do double dyn dynamic_cast else enum errdefer error explicit
        export extern false final float fn for friend gen goto if impl inline int let linksection long loop macro
        match mod move mut mutable namespace new noalias noexcept noinline nosuspend not not_eq null nullptr
        opaque operator or or_eq orelse override packed priv private protected pub public ref register
        reinterpret_cast requires restrict resume return self short signed sizeof static static_assert
        static_cast struct super suspend switch template test this thread_local threadlocal throw trait true try
        type typedef typeid typename typeof undefined union unreachable unsafe unsigned unsized use using
        usingnamespace var virtual void volatile wchar_t where while xor xor_eq yield"
            .split_whitespace()
            .any(|k| k == n)
}
// Zig variant fields and constructor parameters, and the Swift initializer.
fn reserved_variant_case(name: &str) -> bool {
    matches!(name, "tag" | "payload" | "v" | "init")
}
pub fn module_name(n: &str) -> bool {
    identifier(n) && n.bytes().all(|b| !b.is_ascii_uppercase())
}
fn scalar(n: &str) -> bool {
    matches!(
        n,
        "bool" | "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64" | "usize" | "isize" | "f32" | "f64"
    )
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Target {
    pub triple: String,
    pub minimum_os: String,
    pub cpu: String,
    pub pointer_bits: u8,
    pub endian: String,
    pub convention: String,
}
impl Target {
    pub fn new(triple: &str, pointer_bits: u8) -> Self {
        Self {
            triple: triple.into(),
            minimum_os: String::new(),
            cpu: "baseline".into(),
            pointer_bits,
            endian: "little".into(),
            convention: "platform-c".into(),
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Layout {
    pub size: u64,
    pub align: u64,
    pub offsets: Vec<u64>,
}
fn align_up(n: u64, a: u64) -> Result<u64, String> {
    n.checked_add(a - 1)
        .map(|v| v & !(a - 1))
        .ok_or_else(|| "layout overflow".into())
}

impl Contract {
    fn layout(
        &self,
        name: &str,
        word: u64,
        layouts: &mut BTreeMap<String, Layout>,
        stack: &mut BTreeSet<String>,
    ) -> Result<Layout, String> {
        if let Some(l) = layouts.get(name) {
            return Ok(l.clone());
        }
        if stack.len() > 128 || !stack.insert(name.into()) {
            return Err(format!("recursive or excessively deep record {name}"));
        }
        let mut offsets = Vec::new();
        if name == "fa_buffer_v1" {
            let l = Layout {
                size: 8 + 6 * word,
                align: word,
                offsets: vec![
                    0,
                    4,
                    8,
                    8 + word,
                    8 + 2 * word,
                    8 + 3 * word,
                    8 + 4 * word,
                    8 + 5 * word,
                ],
            };
            layouts.insert(name.into(), l.clone());
            stack.remove(name);
            return Ok(l);
        }
        let size = match name {
            "bool" | "i8" | "u8" => 1,
            "i16" | "u16" => 2,
            "i32" | "u32" | "f32" => 4,
            "i64" | "u64" | "f64" => 8,
            "isize" | "usize" => word,
            _ => match self.types.get(name) {
                Some(Definition::Resource) => return Err(format!("{name} requires Own or Borrow")),
                Some(Definition::Enum(_)) => 4,
                Some(Definition::Variant(cases)) => {
                    let (mut width, mut alignment) = (0, 1);
                    for payload in cases.values().filter_map(|c| c.payload.as_ref()) {
                        let l = self.layout(payload.pod()?, word, layouts, stack)?;
                        width = width.max(l.size);
                        alignment = alignment.max(l.align);
                    }
                    offsets.push(0);
                    let offset = align_up(4, alignment)?;
                    if width > 0 {
                        offsets.push(offset);
                    }
                    let align = alignment.max(4);
                    let end = offset
                        .checked_add(align_up(width, alignment)?)
                        .ok_or("layout overflow")?;
                    let l = Layout {
                        size: align_up(end, align)?,
                        align,
                        offsets,
                    };
                    stack.remove(name);
                    layouts.insert(name.into(), l.clone());
                    return Ok(l);
                }
                Some(Definition::Record(fields)) => {
                    let (mut size, mut align) = (0, 1);
                    for f in fields {
                        let l = self.layout(f.ty.pod()?, word, layouts, stack)?;
                        size = align_up(size, l.align)?;
                        offsets.push(size);
                        size = size.checked_add(l.size).ok_or("layout overflow")?;
                        align = align.max(l.align);
                    }
                    let l = Layout {
                        size: align_up(size, align)?,
                        align,
                        offsets,
                    };
                    stack.remove(name);
                    layouts.insert(name.into(), l.clone());
                    return Ok(l);
                }
                None => return Err(format!("unknown POD type {name}")),
            },
        };
        stack.remove(name);
        let l = Layout {
            size,
            align: size,
            offsets,
        };
        layouts.insert(name.into(), l.clone());
        Ok(l)
    }

    /// Copy the reachable nominal definitions, preserving their defining module.
    pub fn imports(&mut self, deps: &BTreeMap<String, &Interface>) -> Result<(), String> {
        fn names(t: &Type, out: &mut Vec<String>) {
            match t {
                Type::Value(n) | Type::Own(n) | Type::Borrow(n) if n.contains('.') => out.push(n.clone()),
                Type::OwnedVec(t) | Type::Slice(t) | Type::Result(t, _) | Type::Option(t) => names(t, out),
                _ => {}
            }
        }
        let mut todo = vec![];
        for ty in self.types.values_mut().flat_map(Definition::members) {
            names(ty, &mut todo);
        }
        for f in self.functions.values() {
            for p in &f.params {
                names(&p.ty, &mut todo)
            }
            names(&f.result, &mut todo)
        }
        while let Some(n) = todo.pop() {
            if self.types.contains_key(&n) {
                continue;
            }
            let (m, k) = n.split_once('.').unwrap();
            let mut def = deps
                .get(m)
                .and_then(|i| i.contract.types.get(k))
                .ok_or_else(|| format!("{n} must name a type from a direct dependency"))?
                .clone();
            for member in def.members() {
                if let Type::Value(ty) = member
                    && !scalar(ty)
                {
                    if !ty.contains('.') {
                        *ty = format!("{m}.{ty}")
                    }
                    todo.push(ty.clone());
                }
            }
            self.types.insert(n, def);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Interface {
    pub schema: u32,
    pub id: String,
    pub target: Target,
    pub abi: String,
    pub contract: Contract,
    pub layouts: BTreeMap<String, Layout>,
    pub lowered: BTreeMap<String, LoweredFunction>,
    pub abi_hash: String,
    pub api_hash: String,
    pub sentinel: String,
}
impl Interface {
    pub fn resolve(
        package: &str,
        major: u32,
        module: &str,
        target: Target,
        contract: Contract,
    ) -> Result<Self, String> {
        if !module_name(package) || !module_name(module) || !matches!(target.pointer_bits, 32 | 64) {
            return Err("invalid package, module or pointer width".into());
        }
        let mut bindings = BTreeSet::from(["Buffer".to_owned(), "DropFn".to_owned(), "Resource".to_owned()]);
        for (name, def) in &contract.types {
            let local = name.replace('.', "_");
            if !name.split('.').all(identifier) || !bindings.insert(local.clone()) {
                return Err(format!("invalid or colliding type name {name}"));
            }
            if let Definition::Variant(cases) = def {
                let mut seen = BTreeSet::new();
                if cases.is_empty()
                    || cases
                        .values()
                        .any(|c| !identifier(&c.name) || reserved_variant_case(&c.name) || !seen.insert(&c.name))
                {
                    return Err(format!("invalid variant {name}"));
                }
            } else if let Definition::Enum(cases) = def {
                if cases.is_empty()
                    || !cases.values().all(|v| identifier(v))
                    || !bindings.insert(format!("{local}Error"))
                {
                    return Err(format!("invalid or colliding enum {name}"));
                }
            } else if let Definition::Record(fields) = def
                && (fields.is_empty() || !fields.iter().all(|f| identifier(&f.name)))
            {
                return Err(format!("invalid record {name}"));
            }
        }
        for name in contract.functions.keys() {
            if !identifier(name) || !bindings.insert(name.clone()) {
                return Err(format!("invalid or colliding binding {name}"));
            }
        }
        let mut layouts = BTreeMap::new();
        let mut lowered = BTreeMap::new();
        let mut layout = |n: &str| {
            contract
                .layout(
                    n,
                    u64::from(target.pointer_bits / 8),
                    &mut layouts,
                    &mut BTreeSet::new(),
                )
                .map(|_| ())
        };
        for (n, d) in &contract.types {
            if !matches!(d, Definition::Resource) {
                layout(n)?
            }
        }
        for (name, f) in &contract.functions {
            let l = contract.lower(f).map_err(|e| format!("{module}.{name}: {e}"))?;
            for t in f.params.iter().map(|p| &p.ty).chain([f.success()]) {
                if let Some(elt) = t.element() {
                    layout(elt)?;
                }
            }
            for p in &l.params {
                layout(&p.ty)?
            }
            for p in &f.params {
                if let Type::Value(n) = &p.ty {
                    layout(n)?
                }
            }
            if l.value != "unit" {
                layout(&l.value)?
            }
            lowered.insert(name.clone(), l);
        }
        let mut i = Self {
            schema: 1,
            id: format!("{package}/{major}/{module}"),
            target,
            abi: "fh1".into(),
            contract,
            layouts,
            lowered,
            abi_hash: String::new(),
            api_hash: String::new(),
            sentinel: String::new(),
        };
        i.abi_hash = i.fingerprint();
        let mut h = Hasher::derive_key("forge hub api v1");
        h.field(&i.abi_hash);
        h.field(serde_json::to_vec(&i.contract).unwrap());
        i.api_hash = h.hex();
        let prefix = format!("fh1_p{}{package}_v{major}_m{}{module}", package.len(), module.len());
        i.sentinel = format!("{prefix}_contract_h{}", i.abi_hash);
        for (name, l) in &mut i.lowered {
            l.symbol = format!("{prefix}_f{}{name}_h{}", name.len(), i.abi_hash)
        }
        validate_c_symbols([&i])?;
        let helpers = i.swift_ownership_names().collect::<BTreeSet<_>>();
        for name in i.contract.types.keys() {
            if helpers.contains(&title(&name.replace('.', "_"))) {
                return Err(format!("colliding Swift ownership type {name}"));
            }
        }
        Ok(i)
    }
    pub fn module(&self) -> &str {
        self.id.rsplit('/').next().unwrap()
    }
    pub fn json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap()
    }
    pub fn from_json(s: &str) -> Result<Self, String> {
        let i: Self = serde_json::from_str(s).map_err(|e| e.to_string())?;
        let parts: Vec<_> = i.id.split('/').collect();
        let [package, major, module] = parts.as_slice() else {
            return Err("invalid contract identity".into());
        };
        let verified = Self::resolve(
            package,
            major.parse().map_err(|_| "invalid major")?,
            module,
            i.target.clone(),
            i.contract.clone(),
        )?;
        if verified.json() != s.trim() {
            return Err("noncanonical or stale interface, regenerate with forge build".into());
        }
        Ok(verified)
    }
    pub fn diff(&self, new: &Self) -> Vec<String> {
        let mut changes = vec![];
        if self.id != new.id || self.target != new.target || self.abi != new.abi {
            changes.push("breaking: identity, target or ABI changed".into())
        }
        fn compare<T: Eq>(kind: &str, a: &BTreeMap<String, T>, b: &BTreeMap<String, T>, out: &mut Vec<String>) {
            for (name, old) in a {
                match b.get(name) {
                    None => out.push(format!("breaking: removed {kind} {name}")),
                    Some(v) if old != v => out.push(format!("breaking: changed {kind} {name}")),
                    _ => {}
                }
            }
            for n in b.keys().filter(|n| !a.contains_key(*n)) {
                out.push(format!("compatible: added {kind} {n}"))
            }
        }
        compare("type", &self.contract.types, &new.contract.types, &mut changes);
        compare(
            "function",
            &self.contract.functions,
            &new.contract.functions,
            &mut changes,
        );
        changes
    }
}

#[cfg(test)]
mod tests;
