use super::*;
use forge_interp::{Interpreter, Val};
use ir::{ArgPurpose, Function, Type};
use std::process::Command;

fn parse(text: &str) -> ir::Module {
    ir::parse::parse_module(text).unwrap()
}

fn text(m: &ir::Module) -> String {
    ir::print::module_to_string(m)
}

// ---- archives ----

const TARGETS: [(&str, bool); 3] = [("aarch64-apple-darwin", true), ("x86_64-unknown-linux-gnu", false), ("aarch64-unknown-linux-gnu", false)];

/// What `forge cc` writes for the module `source`.
fn object(target: &str, source: &str, payload: bool) -> Vec<u8> {
    let module = parse(source);
    let ir_payload = payload.then(|| ir::c_payload::encode(&module, ir::c_payload::SourceLang::C, 2, ir::OptSize::None).unwrap());
    let opts = forge::CompileOptions { triple: target.into(), ir_payload, ..Default::default() };
    forge::compile_module(module, &opts).unwrap()
}

fn function(name: &str, value: i32) -> String {
    format!("func @{name}() -> i32 export {{\nblock0:\n  v0 = iconst.i32 {value}\n  return v0\n}}\n")
}

#[derive(Clone, Copy, Debug)]
enum Style {
    /// `name/`, long names in a table (GNU and System V).
    Gnu,
    /// `#1/<length>`, the name before the contents (BSD and macOS).
    Bsd,
}

fn archive(style: Style, members: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = b"!<arch>\n".to_vec();
    let add = |out: &mut Vec<u8>, name: &str, parts: &[&[u8]]| {
        let size: usize = parts.iter().map(|p| p.len()).sum();
        out.extend_from_slice(format!("{name:<16}{:<12}{:<6}{:<6}{:<8}{size:<10}`\n", 0, 0, 0, 644).as_bytes());
        parts.iter().for_each(|p| out.extend_from_slice(p));
        if size % 2 != 0 {
            out.push(b'\n');
        }
    };
    let mut table = String::new();
    let offsets: Vec<usize> = members.iter().map(|(name, _)| { let at = table.len(); table.push_str(name); table.push_str("/\n"); at }).collect();
    if let Style::Gnu = style {
        add(&mut out, "//", &[table.as_bytes()]);
    }
    for (&(name, data), offset) in members.iter().zip(offsets) {
        match style {
            Style::Gnu if name.len() < 16 => add(&mut out, &format!("{name}/"), &[data]),
            Style::Gnu => add(&mut out, &format!("/{offset}"), &[data]),
            Style::Bsd => add(&mut out, &format!("#1/{}", name.len()), &[name.as_bytes(), data]),
        }
    }
    out
}

fn read(archive: &[u8], darwin: bool) -> Result<Objects, String> {
    let mut objects = Objects::default();
    read_archive(archive, darwin, &mut objects).map(|()| objects)
}

/// The members of a crate that has no other object.
fn merge(modules: Vec<ir::Module>) -> Option<(ir::Module, usize)> {
    merge_members(Objects { modules, ..Default::default() }).unwrap()
}

/// What the crate of `m` says its other objects define.
fn native(m: &ir::Module) -> Vec<&str> {
    let list = m.decls.datas.iter().find(|d| d.name == NATIVE);
    list.map(|d| std::str::from_utf8(&d.bytes).unwrap().split('\0').collect()).unwrap_or_default()
}

fn names(m: &ir::Module) -> Vec<&str> {
    let mut names: Vec<&str> = global_names(m).collect();
    names.sort_unstable();
    names
}

#[test]
fn archives_give_the_modules_of_forge_s_objects_and_no_others() {
    for (target, darwin) in TARGETS {
        let (one, two) = (object(target, &function("one", 1), true), object(target, &function("two", 2), true));
        let clang = object(target, &function("three", 3), false);
        let members: [(&str, &[u8]); 5] = [
            ("one.o", &one),
            ("a_name_longer_than_sixteen_bytes.o", &two),
            ("native-with-a-long-name.o", &clang),
            ("notes.txt", b"not an object"),
            ("empty.o", b""),
        ];
        for style in [Style::Gnu, Style::Bsd] {
            let found = read(&archive(style, &members), darwin).unwrap();
            assert_eq!(found.modules.iter().map(names).collect::<Vec<_>>(), [["one"], ["two"]], "{target} {style:?}");
            assert_eq!(found.native.iter().collect::<Vec<_>>(), ["three"]);
            let (merged, count) = merge_members(found).unwrap().unwrap();
            assert_eq!((names(&merged), count, native(&merged)), (vec!["one", "two"], 2, vec!["three"]));
            assert!(merged.bodies.iter().flatten().all(|b| b.opt_cap == 2 && !b.pre_opt));
            assert_eq!(member_lists(&merged).len(), 2);
        }
        // Only what Forge did not compile.
        let bytes = archive(Style::Gnu, &members[2..]);
        assert!(!has_payload(&bytes) && has_payload(&archive(Style::Gnu, &members)));
        assert!(merge_members(read(&bytes, darwin).unwrap()).unwrap().is_none());
    }
    assert!(read(b"!<thin>\none.o/          0           0     0     644     4         `\n", false).unwrap().modules.is_empty());
}

/// Most archives have no payload. They are not even parsed, unless another
/// one of the crate has some.
#[test]
fn archives_without_a_payload_only_say_what_they_define() {
    let dir = std::env::temp_dir().join(format!("forge-c-native-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let write = |name: &str, bytes: &[u8]| {
        std::fs::write(dir.join(name), bytes).unwrap();
        dir.join(name)
    };
    for (target, darwin) in TARGETS {
        let c = [function("one", 1) + &function("both", 1), function("two", 2)].map(|f| object(target, &f, true));
        let asm = write("libnative.a", &archive(Style::Gnu, &[("n.o", &object(target, &(function("both", 2) + &function("three", 3)), false))]));
        let c = write("libc.a", &archive(Style::Gnu, &[("one.o", &c[0]), ("two.o", &c[1])]));
        let not_an_archive = write("libx.a", b"GROUP(liby.a)");
        assert!(collect(&[asm.clone(), not_an_archive.clone()], darwin, target).unwrap().is_none());
        assert!(collect(&[c.clone(), not_an_archive], darwin, target).is_err());
        // The object of the other archive may be loaded for `three`: it would
        // bring a second `both`.
        let (m, count) = collect(&[c, asm], darwin, target).unwrap().unwrap();
        assert_eq!((names(&m), count, native(&m)), (vec!["two"], 1, vec!["both", "one", "three"]), "{target}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn each_member_is_optimized_once_and_alone() {
    let dir = std::env::temp_dir().join(format!("forge-c-early-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let one = "decl @two() -> i32 import\nfunc @inner() -> i32 local {\nblock0:\n  v0 = iconst.i32 5\n  return v0\n}\n\
        func @one() -> i32 export {\nblock0:\n  v0 = call @inner()\n  v1 = call @two()\n  v2 = iadd v0, v1\n  return v2\n}\n";
    for (target, darwin) in TARGETS {
        let (one, two) = (object(target, one, true), object(target, &function("two", 2), true));
        let path = dir.join("libc.a");
        std::fs::write(&path, archive(Style::Gnu, &[("one.o", &one), ("two.o", &two)])).unwrap();
        let (mut m, count) = collect(&[path], darwin, target).unwrap().unwrap();
        assert_eq!((count, names(&m)), (2, vec!["one", "two"]));
        assert!(m.bodies.iter().flatten().all(|b| b.pre_opt && b.opt_cap == 2));
        // `two` is another object, which the linker may take from elsewhere.
        assert!(!text(&m).contains("call @inner") && text(&m).contains("call @two"), "{m}");
        assert_eq!(member_lists(&m).iter().map(|l| m.decls.datas[l.index()].relocs.len()).collect::<Vec<_>>(), [1, 1]);
        link(&mut m, &[true], Settled::default(), |_| true);
        let [one, two] = ["one", "two"].map(|n| m.decls.func_by_name(n).unwrap());
        assert!(m.decls.from_another_module(one, two));
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A function has the features of the processor it was compiled for only where
/// its code gains from them: a caller without them does not get its body.
#[test]
fn functions_keep_the_features_their_code_gains_from() {
    let source = r#"decl @fmaf(f32, f32, f32) -> f32 import
decl @__forge_a64_asm_d50320ff_Dn_ll(i64) -> i64 import
decl @__forge_a64_raw_0e80a400_Dnm_v128v128v128(v128, v128, v128) -> v128 import
func @mix(i64, i64) -> i64 export target_features "FEATURES" {
block0(v0: i64, v1: i64):
  v2 = bxor v0, v1
  v3 = iconst.i64 27
  v4 = rotl v2, v3
  return v4
}
func @branches(i64) -> i64 export target_features "FEATURES" {
block0(v0: i64):
  v1 = iconst.i64 5
  v2 = icmp ult v0, v1
  brif v2, block1, block2(v0)
block1:
  v3 = call @mix(v0, v1)
  jump block2(v3)
block2(v4: i64):
  return v4
}
func @strip(i64) -> i64 export target_features "FEATURES" {
block0(v0: i64):
  v1 = call @__forge_a64_asm_d50320ff_Dn_ll(v0)
  return v1
}
func @bits(i64) -> i64 export target_features "FEATURES" {
block0(v0: i64):
  v1 = popcnt.i64 v0
  return v1
}
func @fused(f32) -> f32 export target_features "FEATURES" {
block0(v0: f32):
  v1 = call @fmaf(v0, v0, v0)
  return v1
}
func @lanes(v128) -> v128 export target_features "FEATURES" {
block0(v0: v128):
  v1 = viadd.i32x4 v0, v0
  return v1
}
func @count(i64) -> i64 export target_features "FEATURES" {
block0(v0: i64):
  v1 = iconst.i64 0
  jump block1(v0, v1)
block1(v2: i64, v3: i64):
  v4 = iconst.i64 1
  v5 = iadd v3, v2
  v6 = isub v2, v4
  brif v6, block1(v6, v5), block2
block2:
  return v5
}
func @dot(v128, v128) -> v128 export target_features "FEATURES" {
block0(v0: v128, v1: v128):
  v2 = call @__forge_a64_raw_0e80a400_Dnm_v128v128v128(v0, v0, v1)
  return v2
}
"#;
    for (x86, features, kept) in [(true, "avx2,bmi2", &["bits", "fused", "lanes", "count", "dot"][..]), (false, "bf16,i8mm", &["dot"])] {
        let mut m = parse(&source.replace("FEATURES", features));
        forget_features(&mut m, x86);
        let with: Vec<&str> = m.decls.funcs.iter().filter(|f| f.target_features.is_some()).map(|f| f.name.as_str()).collect();
        assert_eq!(with, kept, "x86: {x86}");
    }
}

/// What zig makes for the machine it runs on is inlined into Rust compiled for
/// any machine.
#[test]
fn a_function_for_a_newer_processor_is_inlined_into_rust() {
    let dir = std::env::temp_dir().join(format!("forge-c-features-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let rust = "decl @mix(i32) -> i32 import\nfunc @main() -> i32 export {\nblock0:\n  v0 = iconst.i32 4\n  v1 = call @mix(v0)\n  return v1\n}\n";
    for (target, darwin) in TARGETS {
        let features = if target.starts_with("x86_64") { "avx2,bmi2" } else { "i8mm" };
        let c = format!("func @mix(i32) -> i32 export target_features \"{features}\" {{\nblock0(v0: i32):\n  v1 = iconst.i32 3\n  v2 = imul v0, v1\n  return v2\n}}\n");
        let path = dir.join("libk.a");
        std::fs::write(&path, archive(Style::Gnu, &[("k.o", &object(target, &c, true))])).unwrap();
        let (c, _) = collect(&[path], darwin, target).unwrap().unwrap();
        let (mut m, _) = link_parts(vec![parse(rust), c], &[]);
        forge::optimize_module(&mut m, forge::OptLevel::O2);
        let said = text(&m);
        assert!(!said.contains("call @mix") && said.contains("iconst.i32 12"), "{target}: {said}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn damaged_archives_are_errors_or_archives_without_c() {
    let one = object("x86_64-unknown-linux-gnu", &function("one", 1), true);
    for style in [Style::Gnu, Style::Bsd] {
        let whole = archive(style, &[("a_name_longer_than_sixteen_bytes.o", &one), ("one.o", &one)]);
        for len in 0..whole.len() {
            let _ = read(&whole[..len], false);
        }
        for at in 0..whole.len() {
            let mut bytes = whole.clone();
            bytes[at] ^= 0x55;
            let _ = read(&bytes, false);
        }
    }
    // A payload cut short drops the C of its crate, not only its member.
    let start = one.windows(8).position(|w| w == b"\xffFCCIR1\n").unwrap();
    let mut bytes = one.clone();
    bytes[start + 8] ^= 1;
    assert!(read(&archive(Style::Gnu, &[("one.o", &bytes)]), false).is_err());
    assert!(read(b"not an archive", false).is_err());
}

/// An object with a symbol its module does not have could be loaded for that
/// symbol, and would bring the others a second time.
#[test]
fn objects_with_more_symbols_than_their_module_stay_native() {
    for (target, darwin) in TARGETS {
        let object = object(target, &(function("one", 1) + &function("two", 2)), true);
        let defined = object_globals(&object, darwin, false);
        assert_eq!(defined, ["one", "two"], "{target}");
        assert!(defines_all(&parse(&(function("one", 1) + &function("two", 2))), &defined));
        assert!(!defines_all(&parse(&function("one", 1)), &defined));
    }
}

/// The slots through which unwind tables name the personality routine and the
/// types of `catch` clauses are no reason to leave an object out.
#[test]
fn objects_with_exceptions_are_members() {
    let source = "unwind\ndata @_ZTIi import rodata align 8 zero 8\ndecl @throws() import\nfunc @one() export {\n  personality cxx\n  eh_type @_ZTIi\n  eh_action catch 0\n\
        block0:\n  call @throws()\n  invoke block1, action 2 block2\nblock1:\n  return\nblock2: cold\n  v0, v1 = landingpad\n  trap 1\n}\n";
    for (target, darwin) in TARGETS {
        let found = read(&archive(Style::Gnu, &[("one.o", &object(target, source, true))]), darwin).unwrap();
        assert_eq!((found.modules.len(), found.native.len()), (1, 0), "{target}");
    }
}

/// The payload of an object with the code `source`.
fn payload(source: &str) -> Vec<u8> {
    ir::c_payload::encode(&parse(source), ir::c_payload::SourceLang::Cxx, 2, ir::OptSize::None).unwrap()
}

#[test]
fn members_the_linker_must_choose_between_stay_native() {
    let member = |names: &[&str]| parse(&names.iter().map(|n| function(n, 1)).collect::<String>());
    let (merged, count) = merge(vec![member(&["a", "b"]), member(&["b", "c"]), member(&["d"])]).unwrap();
    assert_eq!((names(&merged), count, native(&merged)), (vec!["d"], 1, vec!["a", "b", "c"]));
    // With an object that is not Forge's.
    let objects = |modules| Objects { modules, native: ["b".to_string()].into_iter().collect(), ..Default::default() };
    let (merged, count) = merge_members(objects(vec![member(&["a", "b"]), member(&["d"])])).unwrap().unwrap();
    assert_eq!((names(&merged), count, native(&merged)), (vec!["d"], 1, vec!["a", "b"]));
    // No member left: only the list of what the native objects define.
    let (alone, count) = merge_members(objects(vec![member(&["a", "b"])])).unwrap().unwrap();
    assert_eq!((names(&alone), count, native(&alone)), (vec![], 0, vec!["a", "b"]));
    assert!(merge(vec![]).is_none());
    // The code generator's own calls, and names only Rust has.
    for name in ["memcpy", "strlen", "_ZN3foo3bar17h0123456789abcdefE", "_RNvC3foo3bar"] {
        assert!(read_member(&payload(&function(name, 1))).unwrap().is_none(), "{name}");
    }
    // (C++'s look like Rust's of old, without the hash.)
    assert!(read_member(&payload(&function("_ZN3foo3barEv", 1))).unwrap().is_some());
    // `ld -r` makes one member of several files.
    let joined = [payload(&function("a", 1)), payload(&function("b", 2))].concat();
    assert_eq!(names(&read_member(&joined).unwrap().unwrap()), ["a", "b"]);
    assert!(read_member(b"").unwrap().is_none());
}

#[test]
fn a_damaged_file_is_no_module() {
    let dir = std::env::temp_dir().join(format!("forge-c-ir-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = beside(&dir.join("liba.forge-lto"));
    assert!(is_c(&path) && !is_c(&dir.join("liba.forge-lto")));
    let (module, _) = merge(vec![parse(&function("one", 1))]).unwrap();
    super::super::write(&path, &module, &[], &[], 3, ir::OptSize::None).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    assert!(bytes.starts_with(b"forge-lto 7 0 0 3\n"));
    assert!(readable(&path));
    // With something only C++ has, it is one an older plugin does not read.
    let (module, _) = merge(vec![parse(&odr("one", 1))]).unwrap();
    super::super::write(&path, &module, &[], &[], 3, ir::OptSize::None).unwrap();
    assert!(std::fs::read(&path).unwrap().starts_with(b"forge-lto 9 0 0 3\n") && readable(&path));
    std::fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();
    assert!(!readable(&path));
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(!readable(&path));
}

// ---- the whole-program step ----

/// Merges `rust` and the C of crates given as lists of members.
fn whole_program(rust: &str, c: &[&[&str]], named: &[&str]) -> (ir::Module, Stats) {
    let mut parts = vec![parse(rust)];
    parts.extend(c.iter().map(|members| merge(members.iter().map(|m| parse(m)).collect()).unwrap().0));
    link_parts(parts, named)
}

/// What the driver does with the program's module, the first of `parts`, and
/// C modules.
fn link_parts(mut parts: Vec<ir::Module>, named: &[&str]) -> (ir::Module, Stats) {
    let is_c: Vec<bool> = (0..parts.len()).map(|i| i > 0).collect();
    let settled = settle_definitions(&mut parts, &is_c);
    let mut m = ir::try_merge_modules(parts).unwrap();
    let stats = link(&mut m, &is_c, settled, |name| named.contains(&name));
    ir::merge_identical_consts_with_statics(&mut m);
    ir::verify::verify_module(&m).unwrap();
    (m, stats)
}

fn linkage(m: &ir::Module, name: &str) -> Linkage {
    let func = m.decls.func_by_name(name).map(|f| m.decls.funcs[f.index()].linkage);
    func.or_else(|| m.decls.data_by_name(name).map(|d| m.decls.datas[d.index()].linkage)).unwrap()
}

const MAIN: &str = "decl @used() -> i32 import\nfunc @main() -> i32 export {\nblock0:\n  v0 = call @used()\n  return v0\n}\n";

#[test]
fn a_member_comes_whole_or_not_at_all() {
    let used = "data @table export rodata align 4 = \"\\01\\00\\00\\00\"\ndecl @helper() -> i32 import\n\
        func @used() -> i32 export {\nblock0:\n  v0 = call @helper()\n  return v0\n}\n"
        .to_string() + &function("beside", 3);
    let helper = function("helper", 2);
    // Its constructor, and what it needs of another library, come with it.
    let other = "decl @elsewhere() import\nfunc @ctor() local {\nblock0:\n  call @elsewhere()\n  return\n}\n\
        data @init local data align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\" reloc 0 @ctor used section \".init_array\"\n"
        .to_string() + &function("other", 4);
    let c: [&[&str]; 1] = [&[&used, &helper, &other]];
    let (m, stats) = whole_program(MAIN, &c, &[]);
    assert_eq!(stats, Stats { funcs: 3, crates: 1, indirect: 0 });
    for name in ["used", "beside", "table", "helper"] {
        assert_eq!(linkage(&m, name), Linkage::Export, "{name}");
    }
    assert_eq!(linkage(&m, "other"), Linkage::Import);
    let init = m.decls.data_by_name("init").unwrap();
    assert!(!m.decls.datas[init.index()].is_root() && m.decls.datas[init.index()].relocs.is_empty());
    assert!(member_lists(&m).iter().all(|l| m.decls.datas[l.index()].relocs.is_empty() && m.decls.datas[l.index()].bytes.is_empty()));
    // Something outside the module names it.
    let (m, stats) = whole_program(MAIN, &c, &["other"]);
    assert_eq!((linkage(&m, "other"), stats.funcs), (Linkage::Export, 5));
    let init = m.decls.data_by_name("init").unwrap();
    assert!(m.decls.datas[init.index()].is_root());
}

#[test]
fn a_symbol_defined_twice_is_left_to_the_linker() {
    let used = function("used", 1) + &function("twice", 2);
    // Two C crates.
    let (m, stats) = whole_program(MAIN, &[&[&used], &[&function("twice", 3), &function("free", 4)]], &["free"]);
    assert_eq!((linkage(&m, "used"), linkage(&m, "twice"), linkage(&m, "free")), (Linkage::Import, Linkage::Import, Linkage::Export));
    assert_eq!(stats, Stats { funcs: 1, crates: 1, indirect: 0 });
    // C and Rust: Rust's definition is the one that stays.
    let rust = MAIN.to_string() + &function("twice", 5);
    let (m, _) = whole_program(&rust, &[&[&used]], &[]);
    assert_eq!((linkage(&m, "used"), linkage(&m, "twice")), (Linkage::Import, Linkage::Export));
    assert!(text(&m).contains("iconst.i32 5"));
    // A function that Rust declares as data.
    let rust = "data @used import data align 1 zero 0\nfunc @main() -> i64 export {\nblock0:\n  v0 = symbol_addr @used\n  return v0\n}\n";
    if let Ok(rust) = ir::parse::parse_module(rust) {
        let mut parts = vec![rust, merge(vec![parse(&used)]).unwrap().0];
        settle_definitions(&mut parts, &[false, true]);
        assert_eq!(linkage(&parts[1], "used"), Linkage::Import);
    }
}

/// The native objects of one crate, against the members of another.
#[test]
fn a_symbol_of_another_crate_s_native_object_is_left_to_the_linker() {
    let c = merge(vec![parse(&(function("used", 1) + &function("twice", 2))), parse(&function("free", 4))]).unwrap().0;
    let objects = Objects { modules: vec![parse(&function("other", 3))], native: ["asm_only", "twice"].map(str::to_string).into_iter().collect(), ..Default::default() };
    let with_native = merge_members(objects).unwrap().unwrap().0;
    let (m, stats) = link_parts(vec![parse(MAIN), c, with_native], &["free", "other"]);
    let linkages = ["used", "twice", "free", "other"].map(|n| linkage(&m, n));
    assert_eq!(linkages, [Linkage::Import, Linkage::Import, Linkage::Export, Linkage::Export]);
    assert_eq!(stats, Stats { funcs: 2, crates: 2, indirect: 0 });
    assert_eq!((native(&m), m.decls.func_by_name("asm_only")), (vec![""], None));
}

/// A constant of Rust's that has the contents of a C table is no use of it.
#[test]
fn a_rust_constant_does_not_bring_the_c_that_has_an_equal_one() {
    let constant = "data @__forge_alloc.1 local rodata align 4 = \"\\01\\02\\03\\04\"\n";
    let rust = constant.to_string() + &MAIN.replace("v0 = call @used()", "v1 = symbol_addr @__forge_alloc.1\n  v0 = load.i32 notrap aligned v1");
    let other = "data @table hidden rodata align 4 = \"\\01\\02\\03\\04\"\ndecl @elsewhere() import\nfunc @ctor() local {\nblock0:\n  call @elsewhere()\n  return\n}\n\
        data @init local data align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\" reloc 0 @ctor used section \".init_array\"\n"
        .to_string() + &function("other", 4);
    let (m, stats) = whole_program(&rust, &[&[&other]], &[]);
    assert_eq!(stats, Stats::default());
    assert_eq!((linkage(&m, "table"), linkage(&m, "other")), (Linkage::Import, Linkage::Import));
    assert!(!m.decls.datas[m.decls.data_by_name("init").unwrap().index()].is_root());
    assert!(text(&m).contains("symbol_addr @__forge_alloc.1"));
    // In a program that has the table, one copy is enough.
    let (m, _) = whole_program(&rust, &[&[&other]], &["other"]);
    assert!(text(&m).contains("symbol_addr @table") && m.decls.data_by_name("__forge_alloc.1").is_none());
}

/// The linker loads nothing for a weak reference, and leaves it null when
/// nothing else asks for the object.
#[test]
fn a_weak_reference_does_not_bring_a_member() {
    let nothing = "func @main() -> i32 export {\nblock0:\n  v0 = iconst.i32 0\n  return v0\n}\n";
    let weak = MAIN.replace("-> i32 import", "-> i32 weak_import");
    let user = weak.replace("@main", "@user");
    let used = function("used", 1) + &function("more", 2);
    // In Rust, in another crate, and in another member of the same crate.
    for (rust, c, funcs) in [
        (weak.as_str(), &[&[used.as_str()][..]][..], 0),
        (nothing, &[&[&used], &[&user]], 1),
        (nothing, &[&[&used, &user, &function("third", 3)]], 1),
    ] {
        let (m, stats) = whole_program(rust, c, &["user"]);
        assert_eq!((linkage(&m, "used"), stats.funcs, stats.indirect), (Linkage::WeakImport, funcs, 0));
        assert!(m.decls.func_by_name("more").is_none_or(|f| m.bodies[f.index()].is_none()));
    }
    // Signatures that differ: the call waits for what the linker finds.
    let other_type = weak.replace("@used()", "@used(i32)").replace("v0 = call @used(i32)", "v1 = iconst.i32 1\n  v0 = call @used(v1)");
    let (m, stats) = whole_program(&other_type, &[&[&used]], &[]);
    assert_eq!((linkage(&m, "used"), stats), (Linkage::WeakImport, Stats::default()));

    // With the member there for another reason, it is what the weak one gets.
    let both = weak.replace("decl", "decl @more() -> i32 import\ndecl").replace("  return v0", "  v1 = call @more()\n  return v1");
    let (m, stats) = whole_program(&both, &[&[&used]], &[]);
    assert_eq!((linkage(&m, "used"), linkage(&m, "more"), stats.funcs), (Linkage::Export, Linkage::Export, 2));
    let (m, stats) = whole_program(MAIN, &[&[&used], &[&user]], &["user"]);
    assert_eq!((linkage(&m, "used"), stats.funcs), (Linkage::Export, 3));
}

/// A symbol of a system library that may lack it, which C that stays out
/// needs: only the weak use is in the program.
#[test]
fn a_member_that_stays_out_makes_no_weak_reference_strong() {
    let rust = MAIN.replace("-> i32 import", "-> i32 import\ndecl @system() -> i32 weak_import").replace("  return", "  v1 = symbol_addr @system\n  return");
    let needs = MAIN.replace("@used", "@system").replace("@main", "@needs");
    let c: [&[&str]; 1] = [&[&function("used", 1), &needs]];
    let (m, stats) = whole_program(&rust, &c, &[]);
    assert_eq!((linkage(&m, "system"), stats.funcs), (Linkage::WeakImport, 1));
    let (m, stats) = whole_program(&rust, &c, &["needs"]);
    assert_eq!((linkage(&m, "system"), stats.funcs), (Linkage::Import, 2));
}

/// The same in one crate, whose members share a module.
#[test]
fn a_member_s_weak_reference_stays_weak_next_to_a_strong_one() {
    let weak = "decl @system() -> i32 weak_import\nfunc @used() -> i32 export {\nblock0:\n  v0 = symbol_addr @system\n  v1 = iconst.i32 1\n  return v1\n}\n".to_string();
    let needs = MAIN.replace("@used", "@system").replace("@main", "@needs");
    let reached = |m: &ir::Module| -> Vec<Linkage> {
        let system = m.decls.func_by_name("system").unwrap();
        let uses = |b: &&Function| b.layout_insts().any(|(_, i)| matches!(b.inst(i), InstData::SymbolAddr { sym: Symbol::Func(f), .. } if *f == system));
        m.bodies.iter().flatten().filter(uses).map(|_| m.decls.funcs[system.index()].linkage).collect()
    };
    for members in [[weak.as_str(), &needs, &function("free", 2)], [&needs, &function("free", 2), &weak]] {
        let (c, count) = merge(members.iter().map(|m| parse(m)).collect()).unwrap();
        assert_eq!((names(&c), count, native(&c)), (vec!["free", "needs"], 2, vec!["used"]));
        let (m, stats) = link_parts(vec![parse(MAIN), c], &["free"]);
        assert_eq!((linkage(&m, "used"), stats.funcs, reached(&m)), (Linkage::Import, 1, vec![]));
    }
    // With no strong one, or one in a member that is native as well, both the
    // member and its weak reference are in the program.
    let also = weak.replace("@used", "@also");
    let twice = needs.clone() + &function("twice", 1);
    for members in [&[weak.as_str(), &also][..], &[&weak, &twice, &function("twice", 2)]] {
        let (c, _) = merge(members.iter().map(|m| parse(m)).collect()).unwrap();
        let (m, _) = link_parts(vec![parse(MAIN), c], &[]);
        assert_eq!((linkage(&m, "used"), reached(&m)), (Linkage::Export, vec![Linkage::WeakImport]));
    }
}

// ---- C++ ----

/// A definition any object may have a copy of, for its own use.
fn odr(name: &str, value: i32) -> String {
    function(name, value).replace("export", "once_odr")
}

/// `main` calls each of `names`.
fn calls(name: &str, callees: &[&str]) -> String {
    let decls: String = callees.iter().map(|c| format!("decl @{c}() -> i32 import\n")).collect();
    decls + &caller(name, callees)
}

fn caller(name: &str, callees: &[&str]) -> String {
    let body: String = callees.iter().enumerate().map(|(i, c)| format!("  v{i} = call @{c}()\n")).collect();
    format!("func @{name}() -> i32 export {{\nblock0:\n{body}  return v0\n}}\n")
}

#[test]
fn members_share_the_copies_of_a_template() {
    // Three files with the same instance, one of which the program reaches.
    let file = |name: &str| odr("_Z3maxIiEiv", 1) + &caller(name, &["_Z3maxIiEiv"]);
    let files = [file("used"), file("other"), odr("_Z3maxIiEiv", 1) + &function("third", 3)];
    let (c, count) = merge(files.iter().map(|f| parse(f)).collect()).unwrap();
    assert_eq!((names(&c), count, native(&c).len()), (vec!["_Z3maxIiEiv", "other", "third", "used"], 3, 0));
    assert_eq!(member_lists(&c).len(), 3);
    let (m, stats) = link_parts(vec![parse(MAIN), c.clone()], &[]);
    assert_eq!(stats, Stats { funcs: 2, crates: 1, indirect: 0 });
    let linkages = ["_Z3maxIiEiv", "used", "other", "third"].map(|n| linkage(&m, n));
    assert_eq!(linkages, [Linkage::Local, Linkage::Export, Linkage::Import, Linkage::Import]);
    // In two crates it is still one function, of no module in particular.
    let second = merge(vec![parse(&file("more"))]).unwrap().0;
    let (m, stats) = link_parts(vec![parse(&calls("main", &["used", "more"])), c, second], &[]);
    assert_eq!(stats, Stats { funcs: 3, crates: 2, indirect: 0 });
    let shared = m.decls.func_by_name("_Z3maxIiEiv").unwrap();
    assert_eq!((m.decls.home[shared.index()], linkage(&m, "_Z3maxIiEiv")), (ir::HOME_SHARED, Linkage::Local));
}

/// The linker loads an object for a symbol the one that uses it does not
/// have, even one that is a copy of others.
#[test]
fn a_copy_another_file_lacks_brings_the_one_that_has_it() {
    let has = odr("_Z3onev", 1).replace("once_odr", "weak_odr") + &function("beside", 2);
    let (m, stats) = whole_program(&calls("main", &["_Z3onev"]), &[&[&has]], &[]);
    assert_eq!((linkage(&m, "beside"), stats.funcs), (Linkage::Export, 2));
    let own = odr("_Z3onev", 1) + &caller("used", &["_Z3onev"]);
    let (m, stats) = whole_program(MAIN, &[&[&own, &has]], &[]);
    assert_eq!((linkage(&m, "beside"), stats.funcs), (Linkage::Import, 2));
    assert!(linkage(&m, "_Z3onev").is_definition());
}

#[test]
fn a_copy_and_another_definition_are_left_to_the_linker() {
    let file = odr("_Z3onev", 1) + &caller("used", &["_Z3onev"]);
    let strong = function("_Z3onev", 9) + &function("free", 1);
    // In the same crate, in another one, and in Rust's module.
    let same = merge(vec![parse(&file), parse(&strong), parse(&function("alone", 1))]).unwrap();
    assert_eq!((names(&same.0), same.1), (vec!["alone"], 1));
    let (m, stats) = whole_program(MAIN, &[&[&file], &[&strong]], &["free"]);
    assert_eq!((["used", "free", "_Z3onev"].map(|n| linkage(&m, n)), stats.funcs), ([Linkage::Import; 3], 0));
    let (m, stats) = whole_program(&(MAIN.to_string() + &function("_Z3onev", 9)), &[&[&file]], &[]);
    assert_eq!((["used", "_Z3onev"].map(|n| linkage(&m, n)), stats.funcs), ([Linkage::Import, Linkage::Export], 0));
    assert!(text(&m).contains("iconst.i32 9"));
}

/// A native object that uses a symbol, or a linker that exports it, needs the
/// merged module's copy; one that has a copy needs nothing.
#[test]
fn copies_something_else_uses_stay() {
    let file = odr("_Z3onev", 1) + &caller("used", &["_Z3onev"]);
    let objects = |native: &[&str], used: &[&str]| {
        let of = |names: &[&str]| names.iter().map(|n| n.to_string()).collect();
        merge_members(Objects { modules: vec![parse(&file)], native: of(native), used: of(used) }).unwrap().unwrap().0
    };
    for (native_, used, named, expected) in [
        (&[][..], &[][..], &[][..], Linkage::Local),
        (&["_Z3onev"], &[], &[], Linkage::OnceOdr),
        (&[], &["_Z3onev"], &[], Linkage::WeakOdr),
        (&[], &[], &["_Z3onev"], Linkage::WeakOdr),
    ] {
        let c = objects(native_, used);
        assert_eq!(native(&c).len(), native_.len() + used.len());
        let (m, stats) = link_parts(vec![parse(MAIN), c], named);
        assert_eq!((linkage(&m, "_Z3onev"), linkage(&m, "used"), stats.funcs), (expected, Linkage::Export, 2), "{native_:?} {used:?} {named:?}");
        assert!(m.decls.datas.iter().all(|d| d.name != NATIVE || d.bytes.is_empty()));
    }
    // In another crate than the one with the copy.
    let other = merge_members(Objects { modules: vec![parse(&function("free", 1))], native: Default::default(), used: ["_Z3onev".to_string()].into_iter().collect() });
    let (m, _) = link_parts(vec![parse(MAIN), objects(&[], &[]), other.unwrap().unwrap().0], &[]);
    assert_eq!(linkage(&m, "_Z3onev"), Linkage::WeakOdr);
}

/// A crate whose members all stay native keeps the copies another crate has
/// of what its objects use or define from becoming private.
#[test]
fn a_crate_without_merged_members_still_names_its_symbols() {
    let file = odr("_Z3onev", 1) + &caller("used", &["_Z3onev"]);
    let of = |names: &[&str]| names.iter().map(|n| n.to_string()).collect();
    // The member defines `twice`, as a native object does: the linker chooses.
    let user = function("twice", 1) + &calls("free", &["_Z3onev"]);
    for (member, native, expected) in [
        (user.clone(), &["twice"][..], Linkage::WeakOdr),
        (odr("_Z3onev", 2) + &function("twice", 1), &["twice"], Linkage::OnceOdr),
    ] {
        let (other, count) = merge_members(Objects { modules: vec![parse(&member)], native: of(native), used: Default::default() }).unwrap().unwrap();
        assert_eq!((count, member_lists(&other).len()), (0, 0));
        let (m, stats) = link_parts(vec![parse(MAIN), crate_of(&file), other], &[]);
        assert_eq!((linkage(&m, "_Z3onev"), stats.crates), (expected, 1), "{member}");
        assert!(m.decls.datas.iter().all(|d| d.name != NATIVE || d.bytes.is_empty()));
    }
    // Without that crate, the copy is the program's own.
    let (m, _) = link_parts(vec![parse(MAIN), crate_of(&file)], &[]);
    assert_eq!(linkage(&m, "_Z3onev"), Linkage::Local);
}

/// An inline function that nothing outside the program's module knows is like
/// a `static` one. Two copies of it may be in the program: not of a variable,
/// nor of a function whose address the source may compare.
#[test]
fn inline_functions_no_other_object_knows_are_private() {
    let uses = |name: &str| format!("func @used() -> i32 export {{\nblock0:\n  v0 = symbol_addr @{name}\n  v1 = load.i32 notrap aligned v0\n  return v1\n}}\n");
    let call = caller("used", &["_Z3onev"]);
    let one = odr("_Z3onev", 1);
    let variable = |name: &str, kind: &str| (name.to_string(), format!("data @{name} once_odr {kind} align 8 zero 8\n{}", uses(name)));
    let with = |text: String| ("_Z3onev".to_string(), text + &call);
    let named = |name: &str| (name.to_string(), odr(name, 1) + &caller("used", &[name]));
    let of = |names: &[&str]| names.iter().map(|n| n.to_string()).collect();
    for ((name, file), expected) in [
        (with(one.clone()), Linkage::Local),
        (with(one.replace("once_odr", "once_odr_hidden")), Linkage::Local),
        (with(one.replace("once_odr", "once_odr addr_significant")), Linkage::OnceOdr),
        // An explicit instantiation, which other objects leave to this one.
        (with(one.replace("once_odr", "weak_odr")), Linkage::WeakOdr),
        // A constructor with its aliases, and a group of two.
        (with("func_alias @_ZN1AC1Ev once_odr @_Z3onev\n".to_string() + &one), Linkage::WeakOdr),
        (with(one.replace("once_odr", "once_odr comdat @_ZN1AC5Ev") + &odr("_Z3twov", 2).replace("once_odr", "once_odr comdat @_ZN1AC5Ev")), Linkage::OnceOdr),
        // The wrapper and the initialization of a `thread_local`.
        (named("_ZTW1v"), Linkage::OnceOdr),
        (named("_ZTH1v"), Linkage::OnceOdr),
        // Variables, their guards, type information and its name, constants.
        (variable("_ZZ3onevE1n", "data"), Linkage::OnceOdr),
        (variable("_ZGVZ3onevE1n", "data"), Linkage::OnceOdr),
        (variable("_ZTI1A", "rodata"), Linkage::OnceOdr),
        (variable("_ZTS1A", "rodata"), Linkage::OnceOdr),
        (variable("_ZN1A1kE", "rodata"), Linkage::OnceOdr),
    ] {
        let (m, _) = link_parts(vec![parse(MAIN), crate_of(&file)], &[]);
        assert_eq!(linkage(&m, &name), expected, "{file}");
        // In the module of another crate too: one copy for both.
        let parts = vec![parse(&calls("main", &["used", "more"])), crate_of(&file), crate_of(&file.replace("@used", "@more"))];
        let (m, _) = link_parts(parts, &[]);
        assert_eq!(linkage(&m, &name), expected, "{file}");
    }

    // What another object of this crate, or of another one, has or uses.
    let file = one.clone() + &call;
    let other = one + &function("other", 1);
    for (native, used, expected) in [(&["_Z3onev"][..], &[][..], Linkage::OnceOdr), (&[], &["_Z3onev"], Linkage::WeakOdr), (&["_Z3twov"], &["_Z4fourv"], Linkage::Local)] {
        let next_to = |file: &str| merge_members(Objects { modules: vec![parse(file)], native: of(native), used: of(used) }).unwrap().unwrap().0;
        for crates in [vec![next_to(&file)], vec![crate_of(&file), next_to(&other)]] {
            let (m, _) = link_parts([vec![parse(MAIN)], crates].concat(), &[]);
            assert_eq!(linkage(&m, "_Z3onev"), expected, "{native:?} {used:?}");
        }
    }
    // A member that the linker gets after all comes with its own copy.
    let parts = [file.clone(), other + &function("twice", 1), function("twice", 2)].map(|f| crate_of(&f));
    let (m, _) = link_parts([vec![parse(MAIN)], parts.to_vec()].concat(), &[]);
    assert_eq!(["_Z3onev", "twice"].map(|n| linkage(&m, n)), [Linkage::OnceOdr, Linkage::Import]);
}

/// The C module of a crate of one file.
fn crate_of(file: &str) -> ir::Module {
    merge(vec![parse(file)]).unwrap().0
}

#[test]
fn both_names_of_a_constructor_bring_its_member() {
    let file = function("_ZN1AC2Ev", 1) + "func_alias @_ZN1AC1Ev export @_ZN1AC2Ev\n" + &function("beside", 2);
    let (c, _) = merge(vec![parse(&file), parse(&function("free", 1))]).unwrap();
    assert_eq!(names(&c), ["_ZN1AC1Ev", "_ZN1AC2Ev", "beside", "free"]);
    let (m, stats) = link_parts(vec![parse(&calls("main", &["_ZN1AC1Ev"])), c.clone()], &[]);
    assert_eq!((linkage(&m, "_ZN1AC2Ev"), linkage(&m, "beside"), stats.funcs, m.decls.func_aliases.len()), (Linkage::Export, Linkage::Export, 2, 1));
    let (m, stats) = link_parts(vec![parse(&calls("main", &["free"])), c.clone()], &[]);
    assert_eq!((linkage(&m, "_ZN1AC2Ev"), stats.funcs, m.decls.func_aliases.len()), (Linkage::Import, 1, 0));
    let (m, _) = link_parts(vec![parse(&calls("main", &["free"])), c.clone()], &["_ZN1AC1Ev"]);
    assert_eq!((linkage(&m, "_ZN1AC2Ev"), m.decls.func_aliases.len()), (Linkage::Export, 1));
    // Another definition of the alias alone is a second one.
    let (m, stats) = link_parts(vec![parse(&(calls("main", &["beside"]) + &function("_ZN1AC1Ev", 3))), c], &[]);
    assert_eq!((linkage(&m, "beside"), stats.funcs, m.decls.func_aliases.len()), (Linkage::Import, 0, 0));
}

/// Functions of two files that have one name and nothing else in common.
#[test]
fn anonymous_namespaces_are_not_merged() {
    let file = |name: &str, value: i32| {
        function("_ZN12_GLOBAL__N_14helpEv", value).replace("export", "local") + &caller(name, &["_ZN12_GLOBAL__N_14helpEv"])
    };
    let (c, _) = merge(vec![parse(&file("used", 5)), parse(&file("other", 7))]).unwrap();
    let (m, _) = link_parts(vec![parse(&calls("main", &["used", "other"])), c], &[]);
    for (name, value) in [("used", 5), ("other", 7)] {
        assert_eq!(Interpreter::new(&m).call(name, &[]).unwrap(), [Val::new(Type::I32, value as u128)]);
    }
}

/// What a file asks the linker to find whatever uses it, as `<iostream>` does
/// for a static libstdc++, is asked for by the programs with that file.
#[test]
fn symbols_a_file_asks_for_come_with_it() {
    let file = function("used", 1) + "undefined @_ZSt21ios_base_library_initv\n";
    let (c, _) = merge(vec![parse(&file), parse(&function("free", 1))]).unwrap();
    assert!(c.decls.undefined.is_empty());
    let (m, _) = link_parts(vec![parse(MAIN), c.clone()], &[]);
    assert_eq!(m.decls.undefined, ["_ZSt21ios_base_library_initv"]);
    let (m, _) = link_parts(vec![parse(&calls("main", &["free"])), c], &[]);
    assert!(m.decls.undefined.is_empty());
}

/// The one copy of an inline function would use one file's `static` variable,
/// and that file's constructor may not run in this program.
#[test]
fn a_file_whose_copies_use_its_own_variables_stays_native() {
    let state = "data @_ZL5state local data align 4 = \"\\01\\00\\00\\00\"\n";
    let reads = |linkage: &str| {
        let body = "  v0 = symbol_addr @_ZL5state\n  v1 = load.i32 notrap aligned v0\n  return v1\n";
        state.to_string() + &format!("func @_Z3getv() -> i32 {linkage} {{\nblock0:\n{body}}}\n") + &function("used", 1)
    };
    let count = |a: &str, b: &str| merge(vec![parse(a), parse(b)]).map(|(m, count)| (count, native(&m).join(" ")));
    let another = reads("once_odr").replace("@used", "@another");
    assert_eq!(count(&reads("once_odr"), &another), Some((0, "_Z3getv another used".into())));
    let constant = |source: &str| source.replace("local data", "local rodata");
    assert_eq!(count(&constant(&reads("once_odr")), &constant(&another)), Some((2, "".into())));
    // Through a local function, and from a table.
    let through = "func @inner() local {\nblock0:\n  v0 = symbol_addr @_ZL5state\n  store aligned v0, v0\n  return\n}\ndata @_ZTV1A once_odr rodata align 8 zero 8 reloc 0 @inner\n";
    let through = |name: &str| format!("{state}{through}{}", function(name, 1));
    assert_eq!(copies_with_state(&parse(&through("used"))), ["_ZTV1A"]);
    assert_eq!(count(&through("used"), &through("another")), Some((0, "_ZTV1A another used".into())));

    // The only copy is as good as a function of the file's own.
    let c = merge(vec![parse(&reads("once_odr")), parse(&function("free", 1))]).unwrap().0;
    assert_eq!(native(&c), ["\x02_Z3getv"]);
    let (m, stats) = link_parts(vec![parse(&calls("main", &["_Z3getv"])), c.clone()], &[]);
    assert_eq!((linkage(&m, "used"), stats.funcs), (Linkage::Export, 2));
    // Another crate has one, in a module or in a native object.
    let with_module = merge(vec![parse(&odr("_Z3getv", 2)), parse(&function("other", 1))]).unwrap().0;
    let of = |names: &[&str]| names.iter().map(|n| n.to_string()).collect();
    let with_native = merge_members(Objects { modules: vec![parse(&function("other", 1))], native: of(&["_Z3getv"]), used: of(&[]) }).unwrap().unwrap().0;
    for another in [with_module, with_native] {
        for reverse in [false, true] {
            let mut crates = vec![c.clone(), another.clone()];
            if reverse {
                crates.reverse();
            }
            let (m, stats) = link_parts([vec![parse(&calls("main", &["used", "other"]))], crates].concat(), &[]);
            assert_eq!((["used", "_Z3getv", "other"].map(|n| m.decls.func_by_name(n).map(|_| linkage(&m, n))), stats.funcs), ([Some(Linkage::Import), m.decls.func_by_name("_Z3getv").map(|_| Linkage::Import), Some(Linkage::Export)], 1));
        }
    }
}

/// An inline variable and its guard are in one group: a program has both of
/// one object.
#[test]
fn a_group_is_reached_whole() {
    let file = "data @_ZZ3onevE1n once_odr data align 4 zero 4 comdat @_ZZ3onevE1n\ndata @_ZGVZ3onevE1n once_odr data align 8 zero 8 comdat @_ZZ3onevE1n\n\
        func @used() -> i64 export {\nblock0:\n  v0 = symbol_addr @_ZGVZ3onevE1n\n  return v0\n}\n"
        .to_string();
    let (m, _) = whole_program(&calls("main", &["used"]).replace("i32", "i64"), &[&[&file]], &[]);
    for name in ["_ZZ3onevE1n", "_ZGVZ3onevE1n"] {
        assert_eq!(linkage(&m, name), Linkage::OnceOdr, "{name}");
    }
    let (m, _) = whole_program(MAIN, &[&[&file]], &[]);
    assert_eq!(linkage(&m, "_ZZ3onevE1n"), Linkage::OnceOdr);
}

/// Only the C function's own promise holds for all of its callers.
#[test]
fn a_c_function_that_lets_exceptions_through_does_for_every_caller() {
    let promised = format!("unwind\n{}", MAIN.replace("-> i32 import", "-> i32 import nounwind"));
    let unwinds = |rust: &str, c: &str| {
        let (m, _) = whole_program(rust, &[&[c]], &[]);
        m.decls.may_unwind(m.decls.func_by_name("used").unwrap())
    };
    let plain = format!("unwind\n{MAIN}");
    let c = function("used", 1);
    assert!(unwinds(&plain, &c) && unwinds(&promised, &c));
    let never = c.replace("export {", "export nounwind {");
    assert!(!unwinds(&plain, &never) && !unwinds(&promised, &never));

    // Rust built with `panic=abort` does not unwind for all that.
    let rust = MAIN.to_string() + "decl @_RNvimport() import\nfunc @_RNvlocal() local {\nblock0:\n  call @_RNvimport()\n  return\n}\n";
    let (m, _) = whole_program(&rust, &[&[&format!("unwind\n{c}")]], &[]);
    let may_unwind = |name| m.decls.may_unwind(m.decls.func_by_name(name).unwrap());
    assert_eq!(["used", "main", "_RNvimport", "_RNvlocal"].map(may_unwind), [true, false, false, false]);
}

#[test]
fn options_that_need_the_objects_apart_leave_the_c_out() {
    for arg in [
        "-Wl,--whole-archive", "-Wl,-all_load", "-Wl,-force_load,libx.a", "/WHOLEARCHIVE:x", "-Wl,--wrap=malloc", "-Wl,--wrap,malloc",
        "-Wl,-wrap,malloc", "--wrap=malloc", "-Wl,--gc-sections,--wrap=malloc", "--wrap",
    ] {
        assert!(needs_objects_apart(arg), "{arg}");
    }
    for arg in ["-Wl,--gc-sections", "-L/src/my-wrap=1/lib", "-lwrap", "-Wl,--no-wrapper", "wrap", "-Wl,-rpath,/wrap", "-o"] {
        assert!(!needs_objects_apart(arg), "{arg}");
    }
}

#[test]
fn c_data_other_objects_can_write_is_never_frozen() {
    let member = "data @shared export data align 4 = \"\\01\\00\\00\\00\"\ndata @own local data align 4 = \"\\02\\00\\00\\00\"\n\
        func @used() -> i32 export {\nblock0:\n  v0 = symbol_addr @shared\n  v1 = load.i32 notrap aligned v0\n  v2 = symbol_addr @own\n  v3 = load.i32 notrap aligned v2\n  v4 = iadd v1, v3\n  return v4\n}\n";
    let (mut m, _) = whole_program(MAIN, &[&[member]], &[]);
    let none = std::collections::HashSet::<String>::new();
    assert_eq!(super::super::freeze_unwritten_statics(&mut m, &none, &none, None), 1);
    let kind = |name: &str| m.decls.datas[m.decls.data_by_name(name).unwrap().index()].kind;
    assert_eq!((kind("shared"), kind("own")), (ir::DataKind::Writable, ir::DataKind::ReadOnly));
}

// ---- signatures ----

#[test]
fn calls_that_do_not_convert_stay_indirect_and_are_counted() {
    let rust = "decl @used(f32) -> i32 import\nfunc @main() -> i32 export {\nblock0:\n  v0 = fconst.f32 0x0\n  v1 = call @used(v0)\n  v2 = call @used(v0)\n  v3 = iadd v1, v2\n  return v3\n}\n\
        func @_RNvdead() -> i32 local {\nblock0:\n  v0 = fconst.f32 0x0\n  v1 = call @used(v0)\n  return v1\n}\n";
    let c = "func @used(i32) -> i32 export {\nblock0(v0: i32):\n  return v0\n}\n";
    let (m, stats) = whole_program(rust, &[&[c]], &[]);
    assert_eq!(stats, Stats { funcs: 1, crates: 1, indirect: 2 });
    assert_eq!(text(&m).matches("call_indirect").count(), 3);
}

/// One C type and what Rust calls it.
struct Row {
    name: String,
    c: String,
    rust: String,
    /// Size and offset of each field: the bytes that must arrive.
    fields: Vec<(usize, usize)>,
    size: usize,
    scalar: bool,
}

/// Integers of each width, `_Bool`, floats and pointers; then structures by
/// their fields: each class of System V (INTEGER, SSE, both, and memory), the
/// homogeneous floats of AAPCS64, sizes around 4, 8, 16, 24 and 32 bytes, and
/// the ones returned through a pointer (`sret`).
fn table() -> Vec<Row> {
    let scalars = [
        ("i8", "signed char", 1), ("u8", "unsigned char", 1), ("i16", "short", 2), ("u16", "unsigned short", 2),
        ("i32", "int", 4), ("u32", "unsigned", 4), ("i64", "long long", 8), ("u64", "unsigned long long", 8),
        ("i128", "__int128", 16), ("u128", "unsigned __int128", 16), ("bool", "_Bool", 1), ("f32", "float", 4),
        ("f64", "double", 8), ("*const u8", "const unsigned char *", 8), ("*mut u8", "unsigned char *", 8),
    ];
    let mut rows: Vec<Row> = scalars
        .iter()
        .map(|&(rust, c, size)| Row {
            name: rust.replace("*const u8", "cptr").replace("*mut u8", "ptr"),
            c: c.into(),
            rust: rust.into(),
            fields: vec![(size, 0)],
            size,
            scalar: true,
        })
        .collect();
    let structs = [
        "b", "BB", "BBB", "BBBB", "BBBBB", "h", "hh", "hhh", "i", "ii", "iii", "iiii", "iiiii", "l", "ll", "lll", "llll", "lb", "li", "il",
        "pl", "ib", "lh", "f", "ff", "fff", "ffff", "fffff", "d", "dd", "ddd", "dddd", "ddddd", "di", "id", "fi", "if", "df", "fd", "ffi",
        "iff", "ffd", "dl", "ld", "db", "ffB", "lf",
    ];
    for fields in structs {
        let (mut offset, mut align, mut at) = (0usize, 1, Vec::new());
        for f in fields.bytes() {
            let size = match f {
                b'b' | b'B' => 1,
                b'h' => 2,
                b'i' | b'f' => 4,
                _ => 8,
            };
            offset = offset.next_multiple_of(size);
            at.push((size, offset));
            offset += size;
            align = align.max(size);
        }
        let name = format!("S_{}", fields.bytes().map(|b| if b == b'B' { 'u' } else { b as char }).collect::<String>());
        rows.push(Row { c: name.clone(), rust: name.clone(), name, fields: at, size: offset.next_multiple_of(align), scalar: false });
    }
    rows
}

/// The functions of each row, in C: by value alone, next to other arguments,
/// after the registers are used up, and a call back into Rust.
fn c_source(rows: &[Row]) -> String {
    let mut s = String::new();
    for Row { name, c, scalar, .. } in rows {
        if !scalar {
            let types = [(b'b', "signed char"), (b'u', "unsigned char"), (b'h', "short"), (b'i', "int"), (b'l', "long long"), (b'p', "void *"), (b'f', "float"), (b'd', "double")];
            let of = |f: u8| types.iter().find(|t| t.0 == f).unwrap().1;
            let fields: String = name.bytes().skip(2).enumerate().map(|(i, f)| format!("{} f{i}; ", of(f))).collect();
            s += &format!("typedef struct {{ {fields}}} {c};\n");
        }
        s += &format!(
            "{c} id_{name}({c} v) {{ return v; }}\n\
             {c} mix_{name}(int a, {c} v, double d, {c} w, const unsigned char *p) {{ return w; }}\n\
             {c} last_{name}({c} a, {c} b, {c} c, {c} d, {c} e, {c} f) {{ return f; }}\n\
             {c} back_{name}(int a, {c} v, double d, {c} w, const unsigned char *p);\n\
             void call_{name}(const {c} *a, const {c} *b, {c} *out) {{ *out = back_{name}(1, *a, 2.0, *b, 0); }}\n"
        );
    }
    s
}

fn rust_source(rows: &[Row]) -> String {
    let mut s = String::from(
        "#![feature(no_core, lang_items)]\n#![no_core]\n#![crate_type = \"rlib\"]\n#![allow(dead_code, improper_ctypes, improper_ctypes_definitions, non_camel_case_types)]\n\
         #[lang = \"pointee_sized\"] pub trait PointeeSized {}\n#[lang = \"meta_sized\"] pub trait MetaSized: PointeeSized {}\n\
         #[lang = \"sized\"] pub trait Sized: MetaSized {}\n#[lang = \"copy\"] pub trait Copy {}\n\
         impl<T> Copy for *const T {}\nimpl<T> Copy for *mut T {}\n",
    );
    for ty in ["i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128", "bool", "f32", "f64"] {
        s += &format!("impl Copy for {ty} {{}}\n");
    }
    for Row { name, rust, scalar, .. } in rows {
        if !scalar {
            let of = |f: u8| match f {
                b'b' => "i8",
                b'u' => "u8",
                b'h' => "i16",
                b'i' => "i32",
                b'l' => "i64",
                b'p' => "*mut u8",
                b'f' => "f32",
                _ => "f64",
            };
            let fields: String = name.bytes().skip(2).map(|f| format!("pub {}, ", of(f))).collect();
            s += &format!("#[repr(C)] pub struct {rust}({fields});\nimpl Copy for {rust} {{}}\n");
        }
        let mix = format!("(a: i32, v: {rust}, d: f64, w: {rust}, p: *const u8) -> {rust}");
        s += &format!(
            "unsafe extern \"C\" {{\n  fn id_{name}(v: {rust}) -> {rust};\n  fn mix_{name}{mix};\n\
             fn last_{name}(a: {rust}, b: {rust}, c: {rust}, d: {rust}, e: {rust}, f: {rust}) -> {rust};\n}}\n\
             #[unsafe(no_mangle)] pub extern \"C\" fn back_{name}{mix} {{ w }}\n\
             #[unsafe(no_mangle)] pub unsafe extern \"C\" fn use_id_{name}(_: *const {rust}, b: *const {rust}, out: *mut {rust}) {{ unsafe {{ *out = id_{name}(*b) }} }}\n\
             #[unsafe(no_mangle)] pub unsafe extern \"C\" fn use_mix_{name}(a: *const {rust}, b: *const {rust}, out: *mut {rust}) {{ unsafe {{ *out = mix_{name}(1, *a, 2.0, *b, 0 as *const u8) }} }}\n\
             #[unsafe(no_mangle)] pub unsafe extern \"C\" fn use_last_{name}(a: *const {rust}, b: *const {rust}, out: *mut {rust}) {{ unsafe {{ *out = last_{name}(*a, *a, *a, *a, *a, *b) }} }}\n"
        );
    }
    s
}

/// A Clang whose LLVM IR Forge reads, for any target.
fn clang() -> Option<String> {
    let names = std::iter::once("clang".to_string()).chain((15..40).rev().map(|v| format!("clang-{v}")));
    let found = names.into_iter().find(|name| {
        let out = Command::new(name).arg("-v").output();
        let text = out.map(|o| String::from_utf8_lossy(&o.stderr).into_owned()).unwrap_or_default();
        text.split_once("clang version ").and_then(|t| t.1.split('.').next()?.parse::<u32>().ok()).is_some_and(|m| m >= 15)
    });
    if found.is_none() {
        eprintln!("skipped: no Clang 15 or newer");
    }
    found
}

fn run(cmd: &mut Command) -> Vec<u8> {
    let out = cmd.output().unwrap();
    assert!(out.status.success(), "{cmd:?}:\n{}", String::from_utf8_lossy(&out.stderr));
    out.stdout
}

/// Cargo may keep a fresh rlib after a copy, cleanup or cache restore loses
/// a companion file. Check both kinds with actual rlibs and a native link.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn recorded_modules_are_required_in_strict_mode_and_warn_in_auto() {
    use super::super::clean_rustc_cmd;
    use std::fs;

    let Some(plugin) = crate::source_tests::plugin() else { return };
    let version = String::from_utf8(run(clean_rustc_cmd().arg("-vV"))).unwrap();
    let host = version.lines().find_map(|s| s.strip_prefix("host: ")).unwrap();
    let dir = std::env::temp_dir().join(format!("forge-recorded-modules-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir(&dir).unwrap();
    let native = object(host, &function("native_value", 37), true);
    fs::write(dir.join("libnative.a"), archive(Style::Gnu, &[("native.o", &native)])).unwrap();
    let rustc = |mode: &str| {
        let mut cmd = clean_rustc_cmd();
        cmd.current_dir(&dir)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            // (As cargo does outside LTO profiles: the rlibs hold no copy.)
            .args(["--edition=2024", "-O", "-Cpanic=abort", "-Cembed-bitcode=no", "-Lnative=."])
            .env("FORGE_LTO", mode);
        cmd
    };
    for (name, mode, source) in [
        ("dep", "1", r#"#[link(name = "native", kind = "static")]
            unsafe extern "C" { fn native_value() -> i32; }
            #[inline(never)] pub fn value() -> i32 { unsafe { native_value() } }"#),
        ("other", "1", "#[inline(never)] pub fn plus(a: i32) -> i32 { a + 4 }"),
        ("off", "0", "#[inline(never)] pub fn one() -> i32 { 1 }"),
    ] {
        let source_path = dir.join(format!("{name}.rs"));
        fs::write(&source_path, source).unwrap();
        run(rustc(mode).arg("--crate-type=rlib").arg(source_path));
    }
    fs::write(dir.join("app.rs"), "fn main() { assert_eq!(other::plus(dep::value()) + off::one(), 42); }").unwrap();
    let app = dir.join("app");
    let link = |mode: &str, native: bool, success: bool, trace: bool| {
        let _ = fs::remove_file(&app);
        let mut cmd = rustc(mode);
        cmd.args(["app.rs", "--extern", "dep=libdep.rlib", "--extern", "other=libother.rlib", "--extern", "off=liboff.rlib"])
            .env("FORGE_LTO_NATIVE", if native { "1" } else { "0" })
            .env("__FORGE_LTO_CACHE", dir.join("cache"))
            .env("__FORGE_LTO_CACHE_ID", "record-test");
        if trace {
            cmd.env("FORGE_TIME", "1");
        }
        let out = cmd.output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        assert_eq!(out.status.success(), success, "FORGE_LTO={mode}: {err}");
        assert_eq!(app.is_file(), success, "{err}");
        if success {
            run(&mut Command::new(&app));
        }
        err
    };
    let diagnostic = "FORGE_LTO: the whole-program module of crate `dep`";
    let err = link("auto", true, true, true);
    assert!(err.contains("whole program of 3 crates") && !err.contains("warning:"), "{err}");
    assert!(!dir.join("liboff.forge-lto").exists());

    for ext in ["forge-lto", "forge-c-ir"] {
        let name = format!("libdep.{ext}");
        let path = dir.join(&name);
        let original = fs::read(&path).unwrap();
        let mut changed = original.clone();
        let at = changed.len() * 3 / 4;
        changed[at] ^= 0xff;
        fs::remove_file(&path).unwrap();
        let err = link("0", true, true, false);
        assert!(!err.contains(diagnostic), "{err}");
        if ext == "forge-c-ir" {
            let err = link("1", false, true, false);
            assert!(!err.contains(diagnostic), "{err}");
        }
        let extended = [original.as_slice(), b"\n"].concat();
        let cases = [None, Some(&original[..original.len() / 2]), Some(&changed), Some(&extended)];
        for (i, damage) in cases.into_iter().enumerate() {
            if let Some(bytes) = damage {
                fs::write(&path, bytes).unwrap();
            }
            let why = if damage.is_some() { "corrupt" } else { "missing" };
            for (mode, level) in [("1", "error:"), ("auto", "warning:")] {
                let err = link(mode, true, mode == "auto", i == 0);
                assert!(err.lines().any(|s| [level, diagnostic, why, &name].iter().all(|word| s.contains(word))), "{err}");
                if mode == "auto" {
                    assert!(err.contains("Using native code"), "{err}");
                    if i == 0 && ext == "forge-lto" {
                        assert!(err.contains("whole program of 2 crates"), "{err}");
                    }
                }
            }
        }
        fs::write(&path, original).unwrap();
        let err = link("1", true, true, false);
        assert!(!err.contains(diagnostic), "{err}");
    }

    // A deferred Rust module has a separate identity in the stub. A hit
    // on the whole-program object must still check the body, even if the
    // header and the length are unchanged. The C record still applies.
    run(rustc("1").args(["--crate-type=rlib", "dep.rs"]).env("FORGE_LAZY_LIBS", "1").env("__FORGE_LAZY_LIB", "1"));
    link("1", true, true, true);
    let err = link("1", true, true, true);
    assert!(err.contains("whole program from the store"), "{err}");
    let path = dir.join("libdep.forge-lto");
    let mut bytes = fs::read(&path).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(&path, &bytes).unwrap();
    let err = link("1", true, false, false);
    assert!(err.contains("the deferred module of crate `dep` is corrupt"), "{err}");
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(path, bytes).unwrap();
    fs::remove_file(dir.join("libdep.forge-c-ir")).unwrap();
    let err = link("1", true, false, false);
    assert!(err.contains(diagnostic) && err.contains("libdep.forge-c-ir"), "{err}");
    let err = link("auto", true, true, true);
    assert!(err.contains("warning:") && err.contains("libdep.forge-c-ir"), "{err}");
    assert!(err.contains("Skipping whole-program LTO for this link"), "{err}");
    assert!(!err.contains("whole program of") && !err.contains("whole program from the store"), "{err}");
    fs::remove_dir_all(dir).unwrap();
}

/// A compiler cache keeps the outputs rustc declares, and only those. The
/// dependencies of an LTO profile must still merge from their rlibs.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn lto_dependencies_merge_from_their_rlibs_alone() {
    use super::super::clean_rustc_cmd;
    use std::fs;

    let Some(plugin) = crate::source_tests::plugin() else { return };
    let version = String::from_utf8(run(clean_rustc_cmd().arg("-vV"))).unwrap();
    let host = version.lines().find_map(|s| s.strip_prefix("host: ")).unwrap();
    let dir = std::env::temp_dir().join(format!("forge-rlib-copies-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir(&dir).unwrap();
    let native = object(host, &function("native_value", 37), true);
    fs::write(dir.join("libnative.a"), archive(Style::Gnu, &[("native.o", &native)])).unwrap();
    for (name, source) in [
        ("leaf", r#"#[link(name = "native", kind = "static")]
            unsafe extern "C" { fn native_value() -> i32; }
            #[inline(never)] pub fn value() -> i32 { unsafe { native_value() } }"#),
        ("dep", r#"extern crate leaf;
            #[unsafe(no_mangle)] pub extern "C" fn dep_only() -> i32 { 7 }
            #[inline(never)] pub fn x(a: i32) -> i32 { a + leaf::value() }"#),
        ("lib", r#"#[unsafe(no_mangle)] pub extern "C" fn tiny(a: i32) -> i32 { dep::x(a) }"#),
        ("app", "fn main() { assert_eq!(dep::x(5), 42); }"),
    ] {
        fs::write(dir.join(format!("{name}.rs")), source).unwrap();
    }
    fs::write(dir.join("main.c"), "int tiny(int); int dep_only(void);\nint main(void) { return tiny(5) != 42 || dep_only() != 7; }\n").unwrap();
    let rustc = || {
        let mut cmd = clean_rustc_cmd();
        cmd.current_dir(&dir)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2024", "-Copt-level=s", "-Ccodegen-units=1", "-Cpanic=abort", "-Lnative=.", "-L."])
            .env("FORGE_TIME", "1")
            .env_remove("FORGE_LTO");
        cmd
    };
    for name in ["leaf", "dep"] {
        run(rustc().args(["--crate-type=rlib", "-Clinker-plugin-lto", "--emit=dep-info,metadata,link"]).arg(format!("{name}.rs")));
    }
    let link = |kind: &str, lto: &str| {
        let (source, output) = match kind {
            "bin" => ("app.rs", "app".to_owned()),
            "cdylib" => ("lib.rs", format!("libtiny.{}", if cfg!(target_os = "macos") { "dylib" } else { "so" })),
            _ => ("lib.rs", "libtiny.a".to_owned()),
        };
        let out = rustc().args([source, "--crate-type", kind, lto, "--extern", "dep=libdep.rlib", "-o"]).arg(dir.join(&output)).output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{kind} {lto}: {err}");
        if kind != "bin" {
            let mut cc = Command::new("cc");
            cc.current_dir(&dir).args(["main.c", &output, "-o", "app"]).arg(format!("-Wl,-rpath,{}", dir.display()));
            if cfg!(target_os = "linux") {
                cc.args(["-lpthread", "-ldl", "-lm"]);
            }
            run(&mut cc);
        }
        run(&mut Command::new(dir.join("app")));
        err
    };
    let merged = |state: &str| {
        for (kind, lto) in [("cdylib", "-Clto=fat"), ("cdylib", "-Clto=thin"), ("staticlib", "-Clto=fat"), ("bin", "-Clto=fat")] {
            let err = link(kind, lto);
            assert!(err.contains("whole program of 3 crates"), "{state}, {kind} {lto}: {err}");
            // (A staticlib keeps its C native.)
            assert_eq!(err.contains("C: 1 fns from 1 crates"), kind != "staticlib", "{state}, {kind} {lto}: {err}");
            assert!(!err.contains("warning:") && !err.contains("FORGE_LTO:"), "{state}, {kind} {lto}: {err}");
        }
    };
    let modules = ["libleaf.forge-lto", "libleaf.forge-c-ir", "libdep.forge-lto"].map(|name| dir.join(name));
    assert!(modules.iter().all(|path| path.is_file()));
    merged("with the modules beside the rlibs");
    for path in &modules {
        fs::write(path, "of another build").unwrap();
    }
    merged("with stale modules beside the rlibs");
    for path in &modules {
        fs::remove_file(path).unwrap();
    }
    merged("with the rlibs alone");
    assert!(modules.iter().all(|path| !path.exists()), "a link must not write beside its dependencies");
    fs::remove_dir_all(dir).unwrap();
}

/// Restoring only the new rlib must not resurrect C code from an older build.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn recorded_absence_of_c_ir_overrides_a_stale_sidecar() {
    use super::super::clean_rustc_cmd;
    use std::fs;

    let Some(plugin) = crate::source_tests::plugin() else { return };
    let version = String::from_utf8(run(clean_rustc_cmd().arg("-vV"))).unwrap();
    let host = version.lines().find_map(|s| s.strip_prefix("host: ")).unwrap();
    let dir = std::env::temp_dir().join(format!("forge-stale-c-ir-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("new")).unwrap();
    let rustc = || {
        let mut cmd = clean_rustc_cmd();
        cmd.current_dir(&dir)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2024", "-O", "-Cpanic=abort", "-Lnative=."]);
        cmd
    };
    fs::write(dir.join("dep.rs"), r#"#[link(name = "native", kind = "static")]
        unsafe extern "C" { fn native_value() -> i32; }
        #[inline(never)] pub fn value() -> i32 { unsafe { native_value() } }"#).unwrap();
    let build = |out: &str, native: &[u8]| {
        fs::write(dir.join("libnative.a"), archive(Style::Gnu, &[("native.o", native)])).unwrap();
        run(rustc().args(["--crate-type=rlib", "-Clinker-plugin-lto", "dep.rs", "--out-dir", out]));
    };
    build(".", &object(host, &function("native_value", 37), true));
    fs::remove_file(dir.join("libdep.forge-lto")).unwrap();
    fs::write(dir.join("native.c"), "int native_value(void) { return 99; }").unwrap();
    run(Command::new("cc").current_dir(&dir).args(["-c", "native.c", "-o", "native.o"]));
    build("new", &fs::read(dir.join("native.o")).unwrap());
    assert!(!dir.join("new/libdep.forge-c-ir").exists());
    fs::copy(dir.join("new/libdep.rlib"), dir.join("libdep.rlib")).unwrap();
    fs::remove_file(dir.join("libnative.a")).unwrap();
    assert!(dir.join("libdep.forge-c-ir").is_file());
    assert!(!dir.join("libdep.forge-lto").exists());

    fs::write(dir.join("app.rs"), "fn main() { assert_eq!(dep::value(), 99); }").unwrap();
    run(rustc().args(["app.rs", "-Clto=fat", "--extern", "dep=libdep.rlib"]));
    run(&mut Command::new(dir.join("app")));
    fs::remove_dir_all(dir).unwrap();
}

/// The signatures the plugin gives `extern "C"` functions against the ones the
/// C front end gives their definitions: equal, or with a conversion that makes
/// every call between the two direct. The values are checked by running the
/// merged module, structures after the registers are used up included.
#[test]
fn rust_and_c_agree_on_every_signature() {
    let (Some(plugin), Some(clang)) = (crate::source_tests::plugin(), clang()) else { return };
    let rows = table();
    let dir = std::env::temp_dir().join(format!("forge-c-abi-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (c, rs, rlib) = (dir.join("t.c"), dir.join("t.rs"), dir.join("libt.rlib"));
    std::fs::write(&c, c_source(&rows)).unwrap();
    std::fs::write(&rs, rust_source(&rows)).unwrap();
    for (target, _) in TARGETS {
        let ll = run(Command::new(&clang).args([&format!("--target={target}"), "-w", "-O2", "-Xclang", "-disable-llvm-passes", "-S", "-emit-llvm", "-o", "-"]).arg(&c));
        let ll = String::from_utf8(ll).unwrap();
        let ast = forge_llvm_ir::parse::parse(&ll).unwrap();
        let c = forge_llvm_ir::lower::lower_module(&ast, &Default::default()).unwrap().module;
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        run(Command::new(rustc)
            .args(["--edition=2024", "--target", target, "-O", "-o"])
            .args([&rlib, &rs])
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .envs([("FORGE_LTO", "1"), ("FORGE_LTO_RAW", "1")]));
        let rust = super::super::fetch(&[rlib.with_extension("forge-lto")], false, u64::MAX).unwrap().1;
        let super::super::Deps::Parsed(mut rust) = rust else { panic!("parsed whole") };
        let mut rust = rust.pop().unwrap().module;
        rust.decls.rebuild_indices();

        let mut converted = 0;
        for row in &rows {
            for (name, from, to) in [("id", &rust, &c), ("mix", &rust, &c), ("last", &rust, &c), ("back", &c, &rust)] {
                let name = format!("{name}_{}", row.name);
                let sig = |m: &ir::Module| m.decls.funcs[m.decls.func_by_name(&name).unwrap().index()].sig.clone();
                let (from, to) = (sig(from), sig(to));
                converted += usize::from(from != to);
                // What has one description in both languages needs nothing.
                // (An `i128` is two registers to Clang on x86-64.)
                if row.scalar && row.size < 16 {
                    assert_eq!(from.params, to.params, "{target} {name}");
                }
                assert_eq!(from.params.iter().any(|p| p.purpose == ArgPurpose::StructReturn), to.params.iter().any(|p| p.purpose == ArgPurpose::StructReturn));
            }
        }
        assert!(converted > 0, "{target}: nothing to convert");

        let mut parts = vec![rust, merge(vec![c]).unwrap().0];
        let weak = settle_definitions(&mut parts, &[false, true]);
        let mut m = ir::try_merge_modules(parts).unwrap();
        assert!(text(&m).contains("call_indirect"));
        let stats = link(&mut m, &[false, true], weak, |_| true);
        ir::verify::verify_module(&m).unwrap();
        assert_eq!(stats, Stats { funcs: 4 * rows.len(), crates: 1, indirect: 0 }, "{target}");
        assert!(!text(&m).contains("call_indirect"), "{target}");

        for row in &rows {
            for call in ["use_id", "use_mix", "use_last", "call"] {
                let mut it = Interpreter::new(&m);
                let [a, b, out] = [0, 1, 2].map(|_| it.mem.malloc(row.size.next_multiple_of(16) as u64).unwrap());
                for i in 0..row.size as u64 {
                    let byte = if row.rust == "bool" { 1 } else { (0x91 + 7 * i) as u8 };
                    it.mem.fill(a + i, 0x22, 1).unwrap();
                    it.mem.fill(b + i, byte, 1).unwrap();
                    it.mem.fill(out + i, !byte, 1).unwrap();
                }
                let name = format!("{call}_{}", row.name);
                it.call(name.as_str(), &[Val::ptr(a), Val::ptr(b), Val::ptr(out)]).unwrap_or_else(|e| panic!("{target} {name}: {e:?}"));
                for &(size, at) in &row.fields {
                    let field = |p: u64| it.mem.slice(p + at as u64, size as u64).unwrap().to_vec();
                    assert_eq!(field(out), field(b), "{target} {name}: the field at {at}");
                }
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- copies of what other objects define ----

/// What a C++ file has of a function that the C++ library, or another file,
/// defines (`extern template`): a body for the inliner, no definition.
fn available(name: &str, value: i32) -> String {
    function(name, value).replace("export", "available_externally")
}

/// Such a copy is no member's definition: it clashes with none, the native
/// object that defines it leaves the member merged, and a real definition from
/// another member wins over it. With none, it stays a copy.
#[test]
fn a_copy_of_another_object_s_function_defines_nothing() {
    let file = available("_ZNSs4sizeEv", 1) + &caller("used", &["_ZNSs4sizeEv"]);
    // The C++ library has it.
    let objects = Objects { modules: vec![parse(&file)], native: ["_ZNSs4sizeEv".to_string()].into_iter().collect(), ..Default::default() };
    let (merged, count) = merge_members(objects).unwrap().unwrap();
    assert_eq!((names(&merged), count), (vec!["used"], 1));
    let (m, stats) = whole_program(MAIN, &[&[&file]], &[]);
    assert_eq!((linkage(&m, "_ZNSs4sizeEv"), linkage(&m, "used"), stats.funcs), (Linkage::AvailableExternally, Linkage::Export, 2));
    // Another file instantiates it: that definition is the one that stays.
    let instance = odr("_ZNSs4sizeEv", 7).replace("once_odr", "weak_odr") + &function("beside", 2);
    for files in [[file.as_str(), instance.as_str()], [instance.as_str(), file.as_str()]] {
        let (m, _) = whole_program(MAIN, &[&files[..]], &[]);
        assert_eq!(linkage(&m, "_ZNSs4sizeEv"), Linkage::WeakOdr);
        assert!(text(&m).contains("iconst.i32 7") && !text(&m).contains("iconst.i32 1\n"), "{}", text(&m));
    }
}

/// A copy nothing calls brings nothing: what its body names is only used
/// once the inliner puts it somewhere, as the linker would see it.
#[test]
fn a_copy_nothing_calls_brings_no_member() {
    let file = function("used", 1);
    let with_copy = "decl @helper() -> i32 import\n".to_string()
        + &available("_ZNSs6appendEv", 1).replace("v0 = iconst.i32 1", "v0 = call @helper()")
        + &function("beside", 2);
    let helper = function("helper", 3);
    let (m, stats) = whole_program(MAIN, &[&[&file, &with_copy, &helper]], &[]);
    assert_eq!(["used", "beside", "helper"].map(|n| linkage(&m, n)), [Linkage::Export, Linkage::Import, Linkage::Import]);
    assert_eq!(stats.funcs, 1);
    // Called, it does.
    let main = calls("main", &["used", "_ZNSs6appendEv"]);
    let (m, _) = whole_program(&main, &[&[&file, &with_copy, &helper]], &[]);
    assert_eq!(linkage(&m, "helper"), Linkage::Export);
}

/// The calls of a copy that the inliner leaves are strong references: a
/// member that only uses the symbol weakly is not merged with it.
#[test]
fn a_copy_is_a_strong_use() {
    let weak = "decl @foo() -> i32 weak_import\n".to_string() + &caller("weakly", &["foo"]);
    let strong = available("foo", 1) + &caller("strongly", &["foo"]);
    let (merged, count) = merge(vec![parse(&weak), parse(&strong)]).unwrap();
    assert_eq!((names(&merged), count, native(&merged)), (vec!["strongly"], 1, vec!["weakly"]));
}

/// Every C++ file that uses `std::string` has the same copies of its members:
/// they belong to no member, so two of them never clash, and a call of one
/// brings no other file.
#[test]
fn copies_of_one_function_in_many_files_bring_nothing() {
    let file = |name: &str| available("_ZNSs9push_backEc", 1) + &caller(name, &["_ZNSs9push_backEc"]);
    // Two crates.
    let main = calls("main", &["one", "two"]);
    let (m, stats) = whole_program(&main, &[&[&file("one")], &[&file("two")]], &[]);
    assert_eq!(["one", "two"].map(|n| linkage(&m, n)), [Linkage::Export; 2]);
    assert_eq!((linkage(&m, "_ZNSs9push_backEc"), stats.crates), (Linkage::AvailableExternally, 2));
    // One crate: the file the program does not reach stays out.
    let (m, _) = whole_program(&calls("main", &["one"]), &[&[&file("one"), &file("two")]], &[]);
    assert_eq!(["one", "two"].map(|n| linkage(&m, n)), [Linkage::Export, Linkage::Import]);
}
