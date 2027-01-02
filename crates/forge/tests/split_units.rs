//! A crate compiled as one module still has one object per codegen unit:
//! the linker loads archive members whole, so a member must not bring in
//! the symbols of another codegen unit. These tests only write objects, so
//! they run on any host.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

use forge::ir::units::Units;
use forge::ir::{Linkage, Module, merge_modules, parse::parse_module};
use object::{Object as _, ObjectSymbol as _};

/// Two codegen units that only share `@twice`, an inline function that both
/// have a copy of. `@b_secret` and `@b_state` are private to the crate, and
/// used by the other unit. Each unit has the same anonymous constant.
const A: &str = r#"
decl @ext(i64) -> i64 import
decl @b_secret(i64) -> i64 import
data @__forge_alloc.0 local rodata align 8 = "constant"
func @twice(i64) -> i64 hidden {
block0(x: i64):
  p = symbol_addr @__forge_alloc.0
  c = load.i64 p
  y = call @ext(c)
  z = iadd y, x
  return z
}
func @a_entry(i64) -> i64 export {
block0(x: i64):
  p = symbol_addr @__forge_alloc.0
  c = load.i64 p
  y = call @twice(c)
  z = iadd y, x
  return z
}
"#;

const B: &str = r#"
decl @ext(i64) -> i64 import
decl @twice(i64) -> i64 import
data @__forge_alloc.0 local rodata align 8 = "constant"
data @b_state local data align 8 = "\01\00\00\00\00\00\00\00"
func @b_secret(i64) -> i64 hidden {
block0(x: i64):
  p = symbol_addr @b_state
  s = load.i64 p
  y = call @ext(s)
  z = iadd y, x
  return z
}
func @b_entry(i64) -> i64 export {
block0(x: i64):
  p = symbol_addr @__forge_alloc.0
  c = load.i64 p
  y = call @b_secret(c)
  z = iadd y, x
  return z
}
"#;

/// Links the units the way the driver does: what only the crate refers to is
/// local to the module.
fn link(units: &[(&str, String)], private: &[&str]) -> (Module, Units) {
    let modules: Vec<Module> = units.iter().map(|(_, src)| parse_module(src).unwrap()).collect();
    let units = Units::from_modules(units.iter().map(|(name, _)| name.to_string()).collect(), &modules, "00C0FFEE".into());
    let mut m = merge_modules(modules);
    for d in m.decls.funcs.iter_mut().filter(|d| private.contains(&d.name.as_str())) {
        assert!(d.linkage.is_definition(), "{}", d.name);
        d.linkage = Linkage::Local;
    }
    (m, units)
}

fn compile(m: Module, units: &Units, triple: &str, opt_level: forge::OptLevel) -> BTreeMap<usize, Vec<u8>> {
    let opts = forge::CompileOptions { triple: triple.to_owned(), opt_level, verify: true, ..Default::default() };
    let objects = Mutex::new(BTreeMap::new());
    forge::compile_module_units(m, &opts, units, None, &|index, bytes| {
        assert!(objects.lock().unwrap().insert(index, bytes).is_none(), "{triple}: two objects {index}");
        Ok(())
    })
    .unwrap_or_else(|e| panic!("{triple}: {e}"));
    objects.into_inner().unwrap()
}

/// The global symbols that an object defines, and those it needs.
fn symbols(bytes: &[u8]) -> (BTreeSet<String>, BTreeSet<String>) {
    let file = object::File::parse(bytes).unwrap();
    let macho = file.format() == object::BinaryFormat::MachO;
    let (mut defined, mut undefined) = (BTreeSet::new(), BTreeSet::new());
    for s in file.symbols() {
        let Ok(name) = s.name() else { continue };
        let name = if macho { name.strip_prefix('_').unwrap_or(name) } else { name };
        if s.is_undefined() && !name.is_empty() {
            undefined.insert(name.to_owned());
        } else if s.is_definition() && s.is_global() {
            defined.insert(name.to_owned());
        }
    }
    (defined, undefined)
}

fn names(list: &[&str]) -> BTreeSet<String> {
    list.iter().map(|s| s.to_string()).collect()
}

fn promoted(defined: &BTreeSet<String>, base: &str) -> String {
    let prefix = format!("{base}.llvm.00C0FFEE");
    let name = defined.iter().find(|n| n.starts_with(&prefix)).unwrap();
    let digest = &name[prefix.len()..];
    assert_eq!(digest.len(), 32);
    assert!(digest.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_lowercase()));
    name.clone()
}

const NATIVE: &[&str] =
    &["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu", "x86_64-apple-darwin", "aarch64-apple-darwin", "x86_64-pc-windows-msvc"];

fn supported(triple: &str) -> bool {
    !triple.contains("windows") || std::env::var("FORGE_EXPERIMENTAL_WINDOWS").as_deref() == Ok("1")
}

#[test]
fn each_unit_has_an_object_with_its_own_definitions() {
    for triple in NATIVE.iter().filter(|t| supported(t)) {
        let (m, units) = link(&[("k.a", A.into()), ("k.b", B.into())], &["twice", "b_secret"]);
        let objects = compile(m, &units, triple, forge::OptLevel::O0);
        assert_eq!(objects.keys().copied().collect::<Vec<_>>(), [0, 1], "{triple}");
        // Nothing else uses the copy of `twice`, and nothing names
        // `b_secret` from the other object: both stay local.
        assert_eq!(symbols(&objects[&0]), (names(&["a_entry"]), names(&["ext"])), "{triple}");
        assert_eq!(symbols(&objects[&1]), (names(&["b_entry"]), names(&["ext"])), "{triple}");
        for bytes in objects.values() {
            assert!(bytes.windows(8).any(|w| w == b"constant"), "{triple}: each object has its own constants");
        }
    }
}

#[test]
fn a_private_symbol_two_units_use_is_hidden_and_unique_to_the_crate() {
    for triple in NATIVE.iter().filter(|t| supported(t)) {
        let a = A.replace("call @twice(c)", "call @b_secret(c)");
        let (m, units) = link(&[("k.a", a), ("k.b", B.into())], &["b_secret"]);
        let objects = compile(m, &units, triple, forge::OptLevel::O0);
        let (_, needed) = symbols(&objects[&0]);
        let (defined, _) = symbols(&objects[&1]);
        let secret = promoted(&defined, "b_secret");
        assert_eq!(needed, names(&["ext", &secret]), "{triple}");
        assert_eq!(defined, names(&["b_entry", &secret]), "{triple}");
        let file = object::File::parse(&*objects[&1]).unwrap();
        let secret = file.symbols().find(|s| s.name().is_ok_and(|n| n.contains("b_secret"))).unwrap();
        if file.format() != object::BinaryFormat::Coff {
            assert_eq!(secret.scope(), object::SymbolScope::Linkage, "{triple}: not visible outside the image");
        }
    }
}

/// A copy of an inline function belongs to no unit. In the object of one of
/// them, it would bring that unit in for the other.
#[test]
fn what_two_units_share_has_an_object_of_its_own() {
    for triple in NATIVE.iter().filter(|t| supported(t)) {
        let twice = &A[A.find("func @twice").unwrap()..A.find("func @a_entry").unwrap()];
        let b = B.replace("decl @twice(i64) -> i64 import\n", twice).replace("call @b_secret(c)", "call @twice(c)");
        let one_copy = |src: String| src.replace("@twice(i64) -> i64 hidden", "@twice(i64) -> i64 once_odr_hidden");
        let (m, units) = link(&[("k.a", one_copy(A.into())), ("k.b", one_copy(b))], &["twice"]);
        let objects = compile(m, &units, triple, forge::OptLevel::O0);
        assert_eq!(objects.keys().copied().collect::<Vec<_>>(), [0, 1, 2], "{triple}");
        let twice = promoted(&symbols(&objects[&2]).0, "twice");
        assert_eq!(symbols(&objects[&0]), (names(&["a_entry"]), names(&[&twice])), "{triple}");
        assert_eq!(symbols(&objects[&1]).1, names(&["ext", &twice]), "{triple}");
        assert_eq!(symbols(&objects[&2]), (names(&[&twice]), names(&["ext"])), "{triple}");
    }
}

/// Units that use different shared definitions can have them in one object,
/// unless that makes one of them need a symbol that it has no use for.
#[test]
fn shared_objects_are_merged_when_no_unit_loads_more() {
    let shared = |name: &str, needs: &str| {
        format!("func @{name}(i64) -> i64 once_odr_hidden {{\nblock0(x: i64):\n  y = call @{needs}(x)\n  return y\n}}\n")
    };
    let unit = |u: &str, needs: [&str; 2], calls: &[&str], also: &str| {
        let mut s = String::from("decl @ext(i64) -> i64 import\ndecl @other(i64) -> i64 import\n");
        for (name, needs) in ["ab", "bc"].iter().zip(needs).filter(|(name, _)| calls.contains(name)) {
            s += &shared(name, needs);
        }
        s += &format!("func @{u}_entry(i64) -> i64 export {{\nblock0(x: i64):\n  v = call @{also}(x)\n");
        for c in calls {
            s += &format!("  {c}_r = call @{c}(x)\n");
        }
        s + "  return v\n}\n"
    };
    // `ab` is for units a and b, `bc` for b and c.
    for (needs, count) in [(["ext", "ext"], 1), (["ext", "other"], 2)] {
        let units = [("k.a", unit("a", needs, &["ab"], "ext")), ("k.b", unit("b", needs, &["ab", "bc"], "ext")), ("k.c", unit("c", needs, &["bc"], "ext"))];
        let (m, units) = link(&units, &["ab", "bc"]);
        let objects = compile(m, &units, "x86_64-unknown-linux-gnu", forge::OptLevel::O0);
        assert_eq!(objects.len(), 3 + count, "{needs:?}");
        let shared: BTreeSet<String> = objects.range(3..).flat_map(|(_, b)| symbols(b).0).collect();
        assert_eq!(shared, names(&[&promoted(&shared, "ab"), &promoted(&shared, "bc")]), "{needs:?}");
    }
}

/// A large constant is there once, in an object that refers to nothing.
#[test]
fn a_large_constant_two_units_use_is_not_copied() {
    for triple in NATIVE.iter().filter(|t| supported(t)) {
        let large = |src: &str| src.replace("= \"constant\"", "= \"a constant that is too long to have twice\"");
        let (m, units) = link(&[("k.a", large(A)), ("k.b", large(B))], &["twice", "b_secret"]);
        let mut m = m;
        forge::ir::merge_identical_consts(&mut m);
        let objects = compile(m, &units, triple, forge::OptLevel::O0);
        assert_eq!(objects.keys().copied().collect::<Vec<_>>(), [0, 1, 2], "{triple}");
        let with = objects.values().filter(|b| b.windows(13).any(|w| w == b"that is too l")).count();
        assert_eq!(with, 1, "{triple}");
        assert_eq!(symbols(&objects[&2]).1, names(&[]), "{triple}");
    }
}

/// The optimizer keeps one of several functions with the same body. Callers
/// of the others must not need the codegen unit of the one it kept.
#[test]
fn merged_duplicates_do_not_tie_units_together() {
    let unit = |u: &str| {
        let mut s = format!("decl @ext(i64) -> i64 import\nfunc @{u}_body(i64) -> i64 hidden {{\nblock0(x: i64):\n  v0 = call @ext(x)\n");
        for k in 0..200 {
            s += &format!("  v{} = call @ext(v{k})\n", k + 1);
        }
        s + &format!("  return v200\n}}\nfunc @{u}_entry(i64) -> i64 export {{\nblock0(x: i64):\n  y = call @{u}_body(x)\n  z = iadd y, x\n  return z\n}}\nfunc @{u}_other(i64) -> i64 export {{\nblock0(x: i64):\n  y = call @{u}_body(x)\n  z = bxor y, x\n  return z\n}}\n")
    };
    let (m, units) = link(&[("k.a", unit("a")), ("k.b", unit("b"))], &["a_body", "b_body"]);
    let objects = compile(m, &units, "x86_64-unknown-linux-gnu", forge::OptLevel::O2);
    let all: Vec<_> = objects.values().map(|b| symbols(b)).collect();
    let bodies = all.iter().flat_map(|(defined, _)| defined).filter(|n| n.contains("_body")).count();
    assert_eq!(bodies, 1, "the bodies were not merged: {all:?}");
    for (own, other) in [(0, 1), (1, 0)] {
        let (defined, needed) = (&all[other].0, &all[own].1);
        assert!(defined.is_disjoint(needed), "object {own} needs {needed:?} of {defined:?}");
    }
}

#[test]
fn an_empty_unit_has_no_object_but_the_first_one_has() {
    let (m, units) = link(&[("k.a", "decl @ext(i64) -> i64 import\n".into()), ("k.b", B.into()), ("k.c", String::new())], &[]);
    let objects = compile(m, &units, "x86_64-unknown-linux-gnu", forge::OptLevel::O0);
    assert_eq!(objects.keys().copied().collect::<Vec<_>>(), [0, 1]);
    assert_eq!(symbols(&objects[&0]).0, names(&[]));
}

/// The objects are written by several threads.
#[test]
fn objects_are_the_same_every_time() {
    let build = || {
        let (m, units) = link(&[("k.a", A.into()), ("k.b", B.into())], &["twice", "b_secret"]);
        compile(m, &units, "x86_64-unknown-linux-gnu", forge::OptLevel::O2)
    };
    let first = build();
    assert!((0..8).all(|_| build() == first));
}

#[test]
fn wasm_units_have_objects_too() {
    let unit = |u: &str, other: &str| {
        format!(
            "ptr32\ndecl @{other}_secret(i32) -> i32 import\ndata @__forge_alloc.0 local rodata align 4 = \"constant\"\n\
             func @{u}_secret(i32) -> i32 hidden {{\nblock0(x: i32):\n  p = symbol_addr @__forge_alloc.0\n  c = load.i32 p\n  y = iadd c, x\n  return y\n}}\n\
             func @{u}_entry(i32) -> i32 export {{\nblock0(x: i32):\n  y = call @{other}_secret(x)\n  return y\n}}\n"
        )
    };
    let (m, units) = link(&[("k.a", unit("a", "b")), ("k.b", unit("b", "a"))], &["a_secret", "b_secret"]);
    let objects = compile(m, &units, "wasm32-unknown-unknown", forge::OptLevel::O0);
    assert_eq!(objects.keys().copied().collect::<Vec<_>>(), [0, 1]);
    for (index, own, other) in [(0, "a", "b"), (1, "b", "a")] {
        let bytes = &objects[&index];
        assert_eq!(&bytes[..4], b"\0asm");
        let has = |name: String| bytes.windows(name.len()).any(|w| w == name.as_bytes());
        assert!(has(format!("{own}_entry")) && !has(format!("{other}_entry")));
        assert!(has(format!("{own}_secret.llvm.00C0FFEE")) && has(format!("{other}_secret.llvm.00C0FFEE")));
    }
}

/// A local function returns two results on the operand stack, and keeps
/// doing so when another object calls it. Its address is a function with the
/// usual convention, defined once and imported wherever needed.
#[test]
fn wasm_private_functions_keep_their_signature_across_objects() {
    let b = "ptr32\nfunc @b_pair(i32) -> i32, i32 hidden {\nblock0(x: i32):\n  y = iadd x, x\n  return y, x\n}\n\
             func @b_entry(i32) -> i32 export {\nblock0(x: i32):\n  p, q = call @b_pair(x)\n  y = iadd p, q\n  return y\n}\n";
    let a = |also: &str, result: &str| {
        format!(
            "ptr32\ndecl @b_pair(i32) -> i32, i32 import\nfunc @a_entry(i32) -> i32 export {{\nblock0(x: i32):\n  \
             p, q = call @b_pair(x)\n  y = iadd p, q\n{also}  return {result}\n}}\n"
        )
    };
    let has = |bytes: &[u8], what: &[u8]| bytes.windows(what.len()).any(|w| w == what);
    // (i32) -> (i32, i32), and (i32, i32) -> ().
    let (multi, sret): (&[u8], &[u8]) = (&[0x60, 1, 0x7F, 2, 0x7F, 0x7F], &[0x60, 2, 0x7F, 0x7F, 0]);
    for (also, result, address) in [("", "y", false), ("  f = symbol_addr @b_pair\n  z = iadd y, f\n", "z", true)] {
        let (m, units) = link(&[("k.a", a(also, result)), ("k.b", b.into())], &["b_pair"]);
        let objects = compile(m, &units, "wasm32-unknown-unknown", forge::OptLevel::O0);
        assert!(has(&objects[&0], multi) && has(&objects[&1], multi), "{address}");
        assert_eq!((has(&objects[&0], sret), has(&objects[&1], sret)), (address, address));
        for object in objects.values() {
            assert_eq!(has(object, b".sret"), address);
        }
    }
}
