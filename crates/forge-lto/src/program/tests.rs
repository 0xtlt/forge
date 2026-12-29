use super::*;
use forge_interp::Interpreter;
use std::collections::BTreeSet;

/// An object `forge cc` wrote from `text`. Its symbols are those of the
/// module, without the copies it has no use for.
fn forge(text: &str) -> Input {
    let m = ir::parse::parse_module(text).unwrap();
    let mut symbols = Symbols::default();
    for (name, linkage) in globals(&m).filter(|(_, l)| !l.is_discardable()) {
        if linkage.is_weak() { &mut symbols.weak } else { &mut symbols.strong }.push(name.to_owned());
    }
    symbols.used = [Linkage::Import, Linkage::WeakImport].iter().flat_map(|&l| crate::symbols::used_names(&m, l)).map(str::to_owned).collect();
    Input { name: "forge.o".into(), symbols, module: Some(m) }
}

/// An object of another compiler.
fn native(strong: &[&str], weak: &[&str], used: &[&str]) -> Input {
    let names = |names: &[&str]| names.iter().map(|n| n.to_string()).collect();
    Input { name: "native.o".into(), symbols: Symbols { strong: names(strong), weak: names(weak), used: names(used), ..Symbols::default() }, module: None }
}

fn visible(names: &[&str]) -> Visible {
    Visible { names: names.iter().map(|n| n.to_string()).collect(), ..Visible::default() }
}

fn function(name: &str, linkage: &str, value: i32) -> String {
    format!("func @{name}() -> i32 {linkage} {{\nblock0:\n  v0 = iconst.i32 {value}\n  return v0\n}}\n")
}

/// `name` returns the sum of what `callees` return.
fn calls(name: &str, linkage: &str, callees: &[&str]) -> String {
    let mut text = format!("func @{name}() -> i32 {linkage} {{\nblock0:\n  v0 = iconst.i32 0\n");
    for (i, callee) in callees.iter().enumerate() {
        text += &format!("  v{} = call @{callee}()\n  v{} = iadd v{}, v{}\n", 2 * i + 1, 2 * i + 2, 2 * i, 2 * i + 1);
    }
    text + &format!("  return v{}\n}}\n", 2 * callees.len())
}

fn decls(names: &[&str]) -> String {
    names.iter().map(|n| format!("decl @{n}() -> i32 import\n")).collect()
}

fn linkage(m: &ir::Module, name: &str) -> Linkage {
    let func = m.decls.func_by_name(name).map(|f| m.decls.func(f).linkage);
    func.or_else(|| m.decls.data_by_name(name).map(|d| m.decls.data(d).linkage)).unwrap()
}

fn run(m: &ir::Module, name: &str) -> i64 {
    let id = m.decls.func_by_name(name).unwrap();
    Interpreter::new(m).call(id, &[]).unwrap()[0].as_i64()
}

/// Why the inputs that stay native do.
fn reasons(p: &Program) -> Vec<(usize, &str)> {
    p.left.iter().map(|(i, why)| (*i, why.as_str())).collect()
}

#[test]
fn tentative_storage_stays_with_the_native_linker() {
    let mut inputs = vec![forge("data @counter export common align 32 zero 64\n")];
    let left = leave_out(&mut inputs);
    assert_eq!(left.len(), 1);
    assert!(left[0].1.contains("common"));
    assert!(inputs[0].module.is_none());
}

#[test]
fn only_what_something_else_names_stays_visible() {
    let a = forge(&(decls(&["b", "n"]) + &calls("main", "export", &["b", "n"]) + &function("unused", "export", 9)));
    let b = forge(&(function("b", "export", 2) + &function("for_native", "export", 3) + "data @shown export data align 4 = \"\\01\\00\\00\\00\"\ndata @own export data align 4 = \"\\01\\00\\00\\00\"\n"));
    let p = link(vec![a, native(&["n"], &[], &["for_native", "shown"]), b], &visible(&["main"])).unwrap();
    assert_eq!((p.merged.as_slice(), p.left.len(), p.internalized), (&[0, 2][..], 0, 3));
    for name in ["main", "for_native", "shown"] {
        assert_eq!(linkage(&p.module, name), Linkage::Export, "{name}");
        assert!(p.defines.iter().any(|n| n == name));
    }
    for name in ["b", "unused", "own"] {
        assert_eq!(linkage(&p.module, name), Linkage::Local, "{name}");
        assert!(p.gone.contains(name) && !p.defines.iter().any(|n| n == name));
    }
    assert_eq!(linkage(&p.module, "n"), Linkage::Import);
    assert!(p.module.decls.whole_program && !p.gone.contains("n"));
}

#[test]
fn a_shared_library_keeps_what_it_exports() {
    let text = function("api", "export", 1) + &function("inner", "hidden", 2) + &function("inline", "once_odr", 3) + &calls("use", "export", &["inner", "inline"]);
    let p = link(vec![forge(&text)], &Visible { exported: true, ..Visible::default() }).unwrap();
    let linkages = ["api", "use", "inner", "inline"].map(|n| linkage(&p.module, n));
    assert_eq!(linkages, [Linkage::Export, Linkage::Export, Linkage::Local, Linkage::OnceOdr]);
    assert_eq!(p.defines.iter().collect::<BTreeSet<_>>(), BTreeSet::from([&"api".to_string(), &"use".to_string()]));
}

#[test]
fn the_strong_definition_replaces_the_weak_one() {
    let a = || forge(&(function("hook", "weak", 1) + &calls("main", "export", &["hook"])));
    let strong = || forge(&function("hook", "export", 2));
    for inputs in [vec![a(), strong()], vec![strong(), a()]] {
        let p = link(inputs, &visible(&["main"])).unwrap();
        assert_eq!((run(&p.module, "main"), p.merged.len(), p.left.len()), (2, 2, 0));
        assert_eq!(linkage(&p.module, "hook"), Linkage::Local);
    }
    // In a native object: the module asks for it.
    let p = link(vec![a(), native(&["hook"], &[], &[])], &visible(&["main"])).unwrap();
    assert_eq!((linkage(&p.module, "hook"), p.gone.contains("hook")), (Linkage::Import, false));
    // The only one is the program's own.
    let p = link(vec![a()], &visible(&["main"])).unwrap();
    assert_eq!((run(&p.module, "main"), linkage(&p.module, "hook")), (1, Linkage::Local));
    // Nobody but the linker says which of two weak ones it is.
    for other in [forge(&function("hook", "weak", 2)), native(&[], &["hook"], &[])] {
        let error = link(vec![a(), other], &visible(&["main"])).unwrap_err();
        assert!(error.contains("`hook` has several definitions"), "{error}");
    }
}

#[test]
fn copies_of_an_inline_function_are_one() {
    let copy = function("inline", "once_odr", 7);
    let a = || forge(&(decls(&["b"]) + &copy + &calls("main", "export", &["inline", "b"])));
    let b = || forge(&(copy.clone() + &calls("b", "export", &["inline"])));
    let p = link(vec![a(), b()], &visible(&["main"])).unwrap();
    assert_eq!((run(&p.module, "main"), linkage(&p.module, "inline")), (14, Linkage::Local));
    // Another compiler's copy: the linker unites them.
    let p = link(vec![a(), b(), native(&[], &["inline"], &[])], &visible(&["main"])).unwrap();
    assert_eq!(linkage(&p.module, "inline"), Linkage::OnceOdr);
    // One that asks for it without a copy of its own needs this one.
    let p = link(vec![a(), b(), native(&[], &[], &["inline"])], &visible(&["main"])).unwrap();
    assert_eq!(linkage(&p.module, "inline"), Linkage::WeakOdr);
    assert!(p.defines.contains(&"inline".to_string()));
    // Copies, and a definition that is none.
    let p = link(vec![a(), b(), native(&["inline"], &[], &[]), forge(&function("main2", "export", 1))], &visible(&["main"])).unwrap();
    assert_eq!(p.merged, [3]);
    assert_eq!(p.left.len(), 2);
}

#[test]
fn type_information_and_variables_behind_functions_stay_shared() {
    let text = "data @_ZTI1T once_odr rodata align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\"\n".to_string()
        + &function("_ZTW1x", "once_odr", 1) + &function("_ZTH1x", "export", 1) + &calls("main", "export", &["_ZTW1x"]);
    let p = link(vec![forge(&text)], &visible(&["main"])).unwrap();
    assert_eq!(["_ZTI1T", "_ZTW1x", "_ZTH1x"].map(|n| linkage(&p.module, n)), [Linkage::OnceOdr, Linkage::OnceOdr, Linkage::Export]);
}

#[test]
fn objects_that_cannot_be_merged_stay_native_with_what_they_name() {
    let main = || forge(&(decls(&["memcpy", "used"]) + &calls("main", "export", &["memcpy", "used"])));
    let runtime = forge(&(decls(&["helper"]) + &calls("memcpy", "export", &["helper"])));
    let helper = || forge(&(function("helper", "export", 5) + &function("used", "export", 6)));
    let p = link(vec![main(), runtime, helper()], &visible(&["main"])).unwrap();
    assert_eq!((p.merged.as_slice(), reasons(&p)), (&[0, 2][..], vec![(1, "it defines `memcpy`, which compilers call by its name")]));
    assert_eq!(["helper", "used"].map(|n| linkage(&p.module, n)), [Linkage::Export, Linkage::Local]);
    // An object with a symbol its module does not have.
    let mut more = helper();
    more.symbols.strong.push("from_assembly".into());
    let p = link(vec![main(), more], &visible(&["main"])).unwrap();
    assert_eq!((p.merged.as_slice(), reasons(&p)), (&[0][..], vec![(1, "its object defines more than its module")]));
    assert!(!p.gone.contains("used"));
    // Copies with a variable of their own, next to a native copy.
    let counter = "data @count local data align 4 = \"\\01\\00\\00\\00\"\nfunc @next() -> i32 once_odr {\nblock0:\n  v0 = symbol_addr @count\n  v1 = load.i32 notrap aligned v0\n  return v1\n}\n";
    let counting = || forge(&(counter.to_string() + &calls("tick", "export", &["next"])));
    let p = link(vec![main(), counting(), native(&[], &["next"], &[])], &visible(&["main"])).unwrap();
    assert!(p.merged == [0] && p.left[0].1.contains("`next` uses a variable of its own"), "{:?}", p.left);
    assert_eq!(link(vec![main(), counting()], &visible(&["main"])).unwrap().merged, [0, 1]);
    assert!(link(vec![native(&["main"], &[], &[])], &visible(&["main"])).unwrap_err().contains("no object has Forge's IR"));
}

/// `ld -r` joins Forge's objects and those of other compilers, and the module
/// only speaks of the first ones.
#[test]
fn an_object_with_more_than_its_module_stays_native() {
    let text = decls(&["f"]) + &function("part", "export", 1) + &calls("use", "export", &["f"]);
    let datas = [
        "data @table local data align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\" reloc 0 @part used section \".init_array\"\n",
        "data @one local data align 4 = \"\\01\" used section \"myset\"\ndata @two local data align 4 = \"\\02\\00\\00\\00\" used section \"myset\"\n",
        "data @usual local data align 4 = \"\\02\\00\\00\\00\" used section \".data.mine\"\n",
    ];
    let stays = |text: &str, change: &dyn Fn(&mut Input)| {
        let mut input = forge(text);
        change(&mut input);
        let p = link(vec![forge(&function("main", "export", 0)), input], &visible(&["main"])).unwrap();
        p.left.into_iter().next().map(|(_, why)| why)
    };
    let with = |text: &str, sections: &[(&str, u64)]| {
        stays(text, &|i| i.symbols.sections = sections.iter().map(|(name, size)| (name.to_string(), *size)).collect())
    };
    let with_datas = text.clone() + &datas.concat();
    assert_eq!((with(&text, &[]), with(&with_datas, &[(".init_array", 8), ("myset", 8)])), (None, None));
    // The constructor of another file, its part of a set, or the code of its
    // own that runs before `main`.
    for (text, sections, name) in [
        (&text, &[(".init_array", 8)][..], ".init_array"),
        (&text, &[(".fini_array.00101", 8)], ".fini_array.00101"),
        (&text, &[(".init", 4)], ".init"),
        (&with_datas, &[(".init_array", 16), ("myset", 8)], ".init_array"),
        (&with_datas, &[(".init_array", 8), ("myset", 12)], "myset"),
        (&with_datas, &[("myset", 8)], ".init_array"),
    ] {
        assert_eq!(with(text, sections), Some(format!("the section `{name}` of its object is not that of its module")));
    }
    // What a Mach-O object tells the linker, which its command repeats.
    let options = text.clone() + "data @o0 local data align 1 = \"-lswiftCore\\00\" used section \"LC_LINKER_OPTION\"\ndata @o1 local data align 1 = \"-lswiftCore\\00\" used section \"LC_LINKER_OPTION\"\n";
    assert_eq!(with(&options, &[("LC_LINKER_OPTION", 12)]), None);
    assert!(with(&options, &[]).is_some() && with(&text, &[("LC_LINKER_OPTION", 12)]).is_some());
    assert_eq!(stays(&text, &|i| i.symbols.foreign = true), Some("another compiler wrote a part of its object".into()));
    let used = |names: &[&str]| stays(&text, &|i| i.symbols.used.extend(names.iter().map(|n| n.to_string())));
    assert_eq!(used(&["g"]), Some("its object uses `g`, which its module does not".into()));
    // What the code generator calls.
    assert_eq!(used(&["memcpy", "__udivti3", "_tlv_bootstrap"]), None);
    let label = |i: &mut Input| {
        let m = i.module.as_mut().unwrap();
        let f = m.decls.func_by_name("f").unwrap();
        m.decls.funcs[f.index()].name = "\x01_f".into();
    };
    assert_eq!(stays(&text, &label), None);
}

/// What native objects need of an input left out counts as well, so that comes
/// after every other reason.
#[test]
fn constructors_keep_their_order() {
    let file = |name: &str, constructors: bool| {
        let mut input = forge(&function(name, "export", 1));
        input.symbols.constructors = constructors;
        input
    };
    let theirs = |constructors: bool| {
        let mut input = native(&["n"], &[], &["late"]);
        input.symbols.constructors = constructors;
        input
    };
    let inputs = |native| vec![theirs(true), file("main", true), file("early", true), theirs(native), file("plain", false), file("late", true)];
    let p = link(inputs(true), &visible(&["main"]));
    // (Two native objects with one symbol, which the linker would refuse.)
    let p = p.unwrap();
    assert_eq!((p.merged.as_slice(), reasons(&p)), (&[1, 2, 4][..], vec![(5, "its constructors run after those of native.o")]));
    let p = link(inputs(false), &visible(&["main"])).unwrap();
    assert_eq!((p.merged.as_slice(), p.left.len()), (&[1, 2, 4, 5][..], 0));
}

#[test]
fn another_personality_routine_is_for_the_linker() {
    let throws = |name: &str, personality: &str| {
        let mut input = forge(&(decls(&[personality]) + &function(name, "export", 1)));
        let m = input.module.as_mut().unwrap();
        m.decls.personality = m.decls.func_by_name(personality);
        input
    };
    let (cxx, c) = (throws("main", "__gxx_personality_v0"), throws("c", "__gcc_personality_v0"));
    let p = link(vec![cxx, c, forge(&function("plain", "export", 1))], &visible(&["main"])).unwrap();
    assert_eq!((p.merged.as_slice(), reasons(&p)), (&[0, 2][..], vec![(1, "its exceptions have another personality routine")]));
}

#[test]
fn calls_of_another_signature_are_direct_where_they_can_be() {
    // `int f(int)`, called by a file that ignores the result.
    let main = "decl @f(i32) import\nfunc @main() -> i32 export {\nblock0:\n  v0 = iconst.i32 1\n  call @f(v0)\n  return v0\n}\n";
    let f = "func @f(i32) -> i32 export {\nblock0(v0: i32):\n  return v0\n}\n";
    let p = link(vec![forge(main), forge(f)], &visible(&["main"])).unwrap();
    assert!(!ir::print::module_to_string(&p.module).contains("call_indirect"));
    assert_eq!(run(&p.module, "main"), 1);
}

#[test]
fn both_names_of_a_constructor_go_when_nothing_else_has_them() {
    let class = || {
        let mut input = forge(&function("_ZN1CC2Ev", "weak_odr", 4));
        let m = input.module.as_mut().unwrap();
        let target = m.decls.func_by_name("_ZN1CC2Ev").unwrap();
        m.decls.add_func_alias("_ZN1CC1Ev", target, Linkage::WeakOdr);
        m.decls.funcs[target.index()].comdat = Some("_ZN1CC5Ev".into());
        input.symbols.weak.push("_ZN1CC1Ev".into());
        input
    };
    let main = || forge(&(decls(&["_ZN1CC1Ev"]) + &calls("main", "export", &["_ZN1CC1Ev"])));
    let p = link(vec![main(), class()], &visible(&["main"])).unwrap();
    assert!(p.module.decls.func_aliases.is_empty());
    assert_eq!((run(&p.module, "main"), linkage(&p.module, "_ZN1CC2Ev")), (4, Linkage::Local));
    let p = link(vec![main(), class(), native(&[], &[], &["_ZN1CC1Ev"])], &visible(&["main"])).unwrap();
    assert_eq!((p.module.decls.func_aliases.len(), linkage(&p.module, "_ZN1CC2Ev")), (1, Linkage::WeakOdr));
}

#[test]
fn each_function_keeps_the_level_of_its_file() {
    let at = |name: &str, level, size| {
        let mut input = forge(&function(name, "export", 1));
        for body in input.module.as_mut().unwrap().bodies.iter_mut().flatten() {
            (body.opt_cap, body.opt_size) = (level, size);
        }
        input
    };
    let p = link(vec![at("main", 1, OptSize::None), at("x", 3, OptSize::MinSize)], &visible(&["main"])).unwrap();
    assert_eq!(level(&p.module), (3, OptSize::None));
    let p = link(vec![at("main", 2, OptSize::Size), at("x", 2, OptSize::MinSize)], &visible(&["main"])).unwrap();
    assert_eq!(level(&p.module), (2, OptSize::Size));
}

/// What `objcopy` did to an object after it was compiled, its module does not
/// have.
#[test]
fn an_object_whose_symbols_changed_stays_native() {
    let text = function("strong", "export", 1) + &function("weak", "weak", 2) + &function("copy", "once_odr", 3);
    let changed = |change: &dyn Fn(&mut Symbols)| {
        let mut input = forge(&text);
        change(&mut input.symbols);
        let main = calls("main", "export", &["strong"]);
        let p = link(vec![forge(&(decls(&["strong"]) + &main)), input], &visible(&["main"])).unwrap();
        (p.merged, p.left.into_iter().map(|(i, why)| (i, why.contains("no longer"))).collect::<Vec<_>>())
    };
    let (merged, stays) = (vec![0, 1], (vec![0], vec![(1, true)]));
    assert_eq!(changed(&|_| {}), (merged.clone(), vec![]));
    // A copy the object has no use for can be there or not.
    assert_eq!(changed(&|s| s.weak.push("copy".into())), (merged, vec![]));
    assert_eq!(changed(&|s| s.strong.clear()), stays);
    assert_eq!(changed(&|s| s.weak.clear()), stays);
    assert_eq!(changed(&|s| s.weak.append(&mut s.strong)), stays);
    assert_eq!(changed(&|s| s.strong.append(&mut s.weak)), stays);
    assert_eq!(changed(&|s| s.strong.push("copy".into())), stays);
}

#[test]
fn the_object_of_the_program_has_its_symbols() {
    let main = decls(&["inner"]) + &calls("main", "export", &["inner"]);
    let p = link(vec![forge(&main), forge(&function("inner", "export", 1))], &visible(&["main"])).unwrap();
    let object = |strong: &[&str], used: &[&str]| native(strong, &[], used).symbols;
    assert_eq!(p.check(&object(&["main"], &["puts"])), Ok(()));
    assert!(p.check(&object(&[], &[])).unwrap_err().contains("does not define `main`"));
    assert!(p.check(&object(&["main"], &["inner"])).unwrap_err().contains("asks for `inner`"));
}

/// A copy of what another object defines (C++'s `extern template`) is no
/// definition: several files have one, the native object that defines the
/// function keeps it, and a file that instantiates it gives its own.
#[test]
fn copies_of_other_objects_functions_define_nothing() {
    let copy = |value| function("shared", "available_externally", value);
    let file = |name: &str| copy(1) + &calls(name, "export", &["shared"]);
    let main = decls(&["one", "two"]) + &calls("main", "export", &["one", "two"]);
    let files = || vec![forge(&main), forge(&file("one")), forge(&file("two"))];
    assert!(files()[1].symbols.used.contains(&"shared".to_string()));
    let mut inputs = files();
    inputs.push(native(&["shared"], &[], &[]));
    let p = link(inputs, &visible(&["main"])).unwrap();
    assert_eq!((p.merged.len(), p.left.len(), linkage(&p.module, "shared")), (3, 0, Linkage::AvailableExternally));
    assert!(!p.gone.contains("shared") && !p.defines.contains(&"shared".to_string()));
    let mut inputs = files();
    inputs.push(forge(&function("shared", "weak_odr", 1)));
    let p = link(inputs, &visible(&["main"])).unwrap();
    assert_eq!((p.merged.len(), linkage(&p.module, "shared")), (4, Linkage::Local));
}

/// The address of an inline function is the same in the program and in its
/// shared libraries, if the loader unites the two copies.
#[test]
fn addresses_of_inline_functions_are_those_of_the_loader() {
    let main = function("called", "once_odr", 1)
        + &function("taken", "once_odr addr_significant", 2)
        + &function("own", "once_odr_hidden addr_significant", 3)
        + &calls("main", "export", &["called"])
        + "func @address() -> i64 export {\nblock0:\n  v0 = symbol_addr @taken\n  return v0\n}\n"
        + "func @address2() -> i64 export {\nblock0:\n  v0 = symbol_addr @own\n  return v0\n}\n";
    for (united, taken) in [(false, Linkage::Local), (true, Linkage::OnceOdr)] {
        let visible = Visible { united, ..visible(&["main", "address", "address2"]) };
        let p = link(vec![forge(&main)], &visible).unwrap();
        assert_eq!(["called", "taken", "own"].map(|n| linkage(&p.module, n)), [Linkage::Local, taken, Linkage::Local]);
    }
}

/// `STB_GNU_UNIQUE` is one of several copies, and a section of constructors is
/// noticed.
#[test]
fn symbols_of_elf_objects() {
    use object::write::{Object, SectionId, StandardSegment, Symbol, SymbolSection};
    let mut o = Object::new(object::BinaryFormat::Elf, object::Architecture::Aarch64, object::Endianness::Little);
    let data: SectionId = o.section_id(object::write::StandardSection::Data);
    let mut add = |name: &str, bind: u8, section: SymbolSection| {
        o.add_symbol(Symbol {
            name: name.into(), value: 0, size: 8, kind: SymbolKind::Data, scope: object::SymbolScope::Dynamic, weak: bind == 2, section,
            flags: object::SymbolFlags::Elf { st_info: bind << 4 | 1, st_other: 0 },
        });
    };
    add("strong", 1, SymbolSection::Section(data));
    add("weak", 2, SymbolSection::Section(data));
    add("unique", 10, SymbolSection::Section(data));
    add("used", 1, SymbolSection::Undefined);
    o.append_section_data(data, &[0; 8], 8);
    let names = |n: &[&str]| n.iter().map(|n| n.to_string()).collect::<Vec<_>>();
    let mut read = Symbols::read(&o.write().unwrap()).unwrap();
    read.weak.sort();
    assert_eq!((read.strong, read.weak, read.used, read.constructors), (names(&["strong"]), names(&["unique", "weak"]), names(&["used"]), false));
    assert!(read.sections.is_empty() && !read.foreign);
    for (name, size) in [(".init_array", 8), ("myset", 3), (".note.of.mine", 4), (".text.f", 4), ("myset", 2), (".data.rel.ro", 8), ("none", 0)] {
        let section = o.add_section(o.segment_name(StandardSegment::Data).to_vec(), name.into(), object::SectionKind::Data);
        o.append_section_data(section, &[0; 8][..size], 1);
    }
    o.add_section(Vec::new(), b".comment".to_vec(), object::SectionKind::OtherString);
    o.add_file_symbol(b"joined.o".to_vec());
    let read = Symbols::read(&o.write().unwrap()).unwrap();
    assert!(read.constructors && !read.foreign);
    o.add_file_symbol(b"r.c".to_vec());
    assert!(Symbols::read(&o.write().unwrap()).unwrap().foreign);
    let sections: Vec<(&str, u64)> = read.sections.iter().map(|(n, size)| (n.as_str(), *size)).collect();
    assert_eq!(sections, [(".init_array", 8), (".note.of.mine", 4), ("myset", 5)]);
}

#[test]
fn an_unindexed_rust_member_is_not_a_native_lto_input() {
    use ir::c_payload::{self, SourceLang};
    let member = |lang, name| {
        let module = ir::parse::parse_module(&function(name, "export", 3)).unwrap();
        let payload = c_payload::encode(&module, lang, 3, OptSize::None).unwrap();
        crate::symbols::read_member(&payload).unwrap()
    };
    assert!(member(SourceLang::Rust, "fh1_score").is_none());
    assert!(member(SourceLang::C, "_RNvCs4demo8callback").is_none());
    assert!(member(SourceLang::C, "fh1_score").is_some());
}

#[test]
fn closed_components_follow_one_way_edges_and_native_roots() {
    use crate::partition::components;
    let a = forge(&(decls(&["b"]) + &calls("a", "export", &["b"])));
    let b = forge(&(decls(&["c"]) + &calls("b", "export", &["c"])));
    let c = forge(&function("c", "export", 3));
    let leaf = forge(&function("leaf", "export", 5));
    let caller = native(&[], &[], &["a", "leaf"]);
    let inputs = [(&a.symbols, true), (&leaf.symbols, true), (&c.symbols, true), (&b.symbols, true), (&caller.symbols, false)];
    let parts = components(&inputs, &visible(&[])).unwrap();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].members, [0, 2, 3]);
    assert_eq!(parts[0].roots, [1, 0, 0]);
    assert_eq!(parts[1].members, [1]);
    assert_eq!(parts[1].roots, [1]);
    assert_eq!(components(&inputs, &visible(&["c"])).unwrap()[0].roots, [1, 1, 0]);

    let exported = Visible { exported: true, ..Visible::default() };
    assert!(components(&[inputs[0], inputs[2], inputs[3]], &exported).is_none());
    assert!(components(&inputs[..3], &exported).is_none()); // unresolved b
    for extra in [native(&["leaf"], &[], &[]), native(&[], &["leaf"], &[])] {
        assert!(components(&[inputs[1], inputs[2], (&extra.symbols, false)], &exported).is_none());
    }
    for change in 0..5 {
        let mut other = c.symbols.clone();
        match change {
            0 => other.strong.push("leaf".into()),
            1 => other.weak.push("hook".into()),
            2 => other.constructors = true,
            3 => other.foreign = true,
            _ => { other.sections.insert("__TEXT,__swift5_types".into(), 4); }
        }
        assert!(components(&[inputs[1], (&other, true)], &exported).is_none());
    }
}

#[test]
fn native_independence_alone_cannot_certify_the_ir() {
    use crate::partition::policy;
    let leaf = forge(&function("leaf", "export", 5));
    let m = leaf.module.as_ref().unwrap();
    let eligible = |m: &ir::Module| policy(m, &leaf.symbols).is_some();
    assert!(eligible(m));
    let mut joins = m.clone();
    joins.decls.join_loads = true;
    assert_ne!(policy(&joins, &leaf.symbols), policy(m, &leaf.symbols));
    let mut alias = m.clone();
    alias.decls.add_func_alias("other", FuncId::new(0), Linkage::Export);
    assert!(!eligible(&alias));
    let mut group = m.clone();
    group.decls.funcs[0].comdat = Some("group".into());
    assert!(!eligible(&group));
    for linkage in [Linkage::Weak, Linkage::WeakOdr, Linkage::OnceOdr, Linkage::AvailableExternally, Linkage::Hidden] {
        let mut other = m.clone();
        other.decls.funcs[0].linkage = linkage;
        assert!(!eligible(&other));
    }
    // The input object's optimizer erased the last reference. The program
    // optimizer still sees a declaration, even when there is no relocation.
    let caller = forge(&(decls(&["leaf"]) + &calls("use", "export", &["leaf"])));
    let m = caller.module.unwrap();
    assert!(policy(&m, &caller.symbols).is_some());
    assert!(policy(&m, &Symbols { used: vec![], ..caller.symbols }).is_none());
    let address = forge(&(function("leaf", "export", 1)
        + "func @address() -> i64 export {\nblock0:\n  v0 = symbol_addr @leaf\n  return v0\n}\n"));
    assert!(policy(&address.module.unwrap(), &address.symbols).is_none());
}
