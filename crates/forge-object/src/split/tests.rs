use super::*;
use forge_codegen::{CodegenContext, LibCall, Reloc, Triple};
use forge_ir::{DataReloc, Module, Signature};
use std::process::Command;

fn units(count: usize) -> Units {
    Units::new((0..count).map(|u| format!("unit{u}")).collect(), vec![], "00C0FFEE".into())
}

fn merge(parts: Vec<Module>) -> (ModuleDecls, Units) {
    let input = units(parts.len());
    let (module, units) = Units::merge(input.names, parts, input.tag).unwrap();
    (module.decls, units)
}

fn function(d: &mut ModuleDecls, name: &str, home: u32) -> FuncId {
    let linkage = if home == NONE { Linkage::Local } else { Linkage::Export };
    let id = d.declare_func(name, Signature::new(&[], &[]), linkage);
    d.home.push(home);
    id
}

fn body(targets: &[RelocTarget]) -> CompiledFunction {
    let relocs = targets
        .iter()
        .map(|&target| Reloc {
            target,
            offset: 0,
            addend: 0,
            kind: RelocKind::X86PcRel32,
        })
        .collect();
    CompiledFunction {
        relocs,
        ..Default::default()
    }
}

#[test]
fn promoted_symbols_distinguish_builds_with_the_same_crate_id() {
    let build = |value| {
        let mut d = ModuleDecls::default();
        let data = d.anon_const(1, vec![value; 32], vec![]);
        let code = [function(&mut d, "a", 0), function(&mut d, "b", 1)].map(|id| (id, body(&[RelocTarget::Data(data)])));
        let names = split_units(d, code.into(), &units(2), |o| o.decls.datas[0].name.clone());
        assert_eq!(names.len(), 3);
        assert!(names.iter().all(|n| n == &names[0]));
        assert!(names[0].starts_with("__forge_alloc.0.llvm.00C0FFEE"));
        names
    };
    assert_eq!(build(1), build(1));
    assert_ne!(build(1), build(2));
}

#[test]
fn profile_metadata_follows_shared_counters_instead_of_loading_unit_zero() {
    let mut d = ModuleDecls::default();
    let counters = d.declare_data("counters", Linkage::Local, DataKind::Zeroed);
    let text = d.anon_const(1, vec![42; 32], vec![]);
    let pointer = DataReloc {
        offset: 0,
        target: Symbol::Data(text),
        addend: 0,
        rel32: false,
    };
    let metadata = d.anon_const(8, vec![0; 8], vec![pointer]);
    let counter = RelocTarget::Data(counters);
    let code = vec![
        (function(&mut d, "accessor_fn", 0), body(&[counter])),
        (function(&mut d, "used_fn", 1), body(&[counter])),
        (function(&mut d, "flush", NONE), body(&[RelocTarget::Data(metadata), counter])),
    ];
    let objects = split_units(d, code, &units(2), |o| o);
    assert_eq!(objects.len(), 3);
    assert_eq!(objects[0].decls.datas.len(), 1);
    let shared = &objects[2].decls;
    assert!(shared.func_by_name("flush").is_some());
    assert_eq!(shared.datas.len(), 3);
    assert!(shared.datas.iter().all(|d| d.linkage.is_definition()));
}

#[test]
fn a_shared_helper_does_not_inherit_another_helpers_libcall() {
    let mut d = ModuleDecls::default();
    let ab = function(&mut d, "ab", NONE);
    let bc = function(&mut d, "bc", NONE);
    let code = vec![
        (ab, body(&[])),
        (bc, body(&[RelocTarget::LibCall(LibCall::Udivti3)])),
        (function(&mut d, "a", 0), body(&[RelocTarget::Func(ab)])),
        (
            function(&mut d, "b", 1),
            body(&[RelocTarget::Func(ab), RelocTarget::Func(bc)]),
        ),
        (function(&mut d, "c", 2), body(&[RelocTarget::Func(bc)])),
    ];
    let objects = split_units(d, code, &units(3), |o| o);
    assert_eq!(objects.len(), 5);
    let needed = &objects[0].decls.funcs[1].name;
    let helper = objects
        .iter()
        .find(|o| o.index >= 3 && o.decls.func_by_name(needed).is_some())
        .unwrap();
    assert_eq!(helper.funcs.len(), 1);
    assert!(helper.funcs[0].1.relocs.is_empty());
}

#[test]
fn wasm_function_addresses_in_two_units_share_one_table_entry() {
    let ir = r#"ptr32
func @pair(i32) -> i32, i32 local {
block0(x: i32):
  return x, x
}
func @ptr_a() -> i32 export {
block0:
  p = symbol_addr @pair
  return p
}
func @ptr_b() -> i32 export {
block0:
  p = symbol_addr @pair
  return p
}
"#;
    let mut m = forge_ir::parse::parse_module(ir).unwrap();
    m.decls.home = vec![0, 1, 2];
    let triple = Triple::parse("wasm32-unknown-unknown").unwrap();
    let isa = forge_wasm::isa(triple.clone());
    let mut ctx = CodegenContext::new();
    let code = m
        .defined_funcs()
        .map(|(id, f)| (id, isa.compile_function(&m.decls, f, &mut ctx).unwrap()))
        .collect();
    let objects = split_units(m.decls, code, &units(3), |o| {
        crate::write_object(&triple, &o.decls, &o.funcs, &Default::default()).unwrap()
    });
    assert_eq!(objects.len(), 3);
    assert!(objects.iter().all(|obj| obj.windows(5).any(|s| s == b".sret")));

    let sysroot = Command::new("rustc").args(["--print", "sysroot"]).output().unwrap();
    let root = String::from_utf8(sysroot.stdout).unwrap();
    let lld = std::path::Path::new(root.trim())
        .join("lib/rustlib")
        .join(Triple::host().text)
        .join("bin")
        .join(format!("rust-lld{}", std::env::consts::EXE_SUFFIX));
    if !lld.is_file()
        || !Command::new("node")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
    {
        return;
    }
    let dir = std::env::temp_dir().join(format!("forge-wasm-pointer-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut link = Command::new(lld);
    link.current_dir(&dir).args([
        "-flavor",
        "wasm",
        "--no-entry",
        "--export=ptr_a",
        "--export=ptr_b",
        "-o",
        "test.wasm",
    ]);
    for (i, obj) in objects.iter().enumerate() {
        let path = dir.join(format!("{i}.o"));
        std::fs::write(&path, obj).unwrap();
        link.arg(path);
    }
    let output = link.output().unwrap();
    let js = r#"
        const mod = new WebAssembly.Module(require('node:fs').readFileSync('test.wasm'));
        const {ptr_a, ptr_b} = new WebAssembly.Instance(mod).exports;
        require('node:assert/strict').notEqual(ptr_a(), 0);
        require('node:assert/strict').equal(ptr_a(), ptr_b());
    "#;
    let run = Command::new("node").current_dir(&dir).args(["-e", js]).output().unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
}

#[test]
fn shared_imports_keep_the_strength_of_their_consumers() {
    let parts = [Linkage::WeakImport, Linkage::WeakImport, Linkage::Import].map(|linkage| {
        let mut m = Module::new();
        m.declare_func("hook", Signature::new(&[], &[]), linkage);
        m.declare_data("flag", linkage, DataKind::ReadOnly);
        m
    });
    let (mut d, units) = merge(parts.into());
    let hook = d.func_by_name("hook").unwrap();
    let flag = d.data_by_name("flag").unwrap();
    assert_eq!(d.func(hook).linkage, Linkage::Import);
    assert_eq!(d.data(flag).linkage, Linkage::Import);
    let ab = function(&mut d, "ab", NONE);
    let bc = function(&mut d, "bc", NONE);
    let imports = [RelocTarget::Func(hook), RelocTarget::Data(flag)];
    let code = vec![
        (ab, body(&imports)),
        (bc, body(&imports)),
        (function(&mut d, "a", 0), body(&[RelocTarget::Func(ab)])),
        (
            function(&mut d, "b", 1),
            body(&[RelocTarget::Func(ab), RelocTarget::Func(bc)]),
        ),
        (function(&mut d, "c", 2), body(&[RelocTarget::Func(bc)])),
    ];
    let objects = split_units(d, code, &units, |o| o);
    assert_eq!(objects.len(), 5);
    for o in &objects[3..] {
        let linkage = if o.decls.funcs[0].name.starts_with("ab.") {
            Linkage::WeakImport
        } else {
            Linkage::Import
        };
        assert_eq!(o.decls.func(o.decls.func_by_name("hook").unwrap()).linkage, linkage);
        assert_eq!(o.decls.data(o.decls.data_by_name("flag").unwrap()).linkage, linkage);
    }
}

fn pointer(target: Symbol) -> DataReloc {
    DataReloc {
        offset: 0,
        target,
        addend: 0,
        rel32: false,
    }
}

fn pointer_pair(first: DataId, second: DataId) -> Vec<DataReloc> {
    vec![
        pointer(Symbol::Data(first)),
        DataReloc { offset: 8, ..pointer(Symbol::Data(second)) },
    ]
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn weak_pointers_do_not_extract_the_defining_archive_member() {
    use object::{Object, ObjectSymbol};

    let mut a = Module::new();
    let helper = a.declare_data("helper", Linkage::WeakImport, DataKind::ReadOnly);
    let hook = a.declare_data("hook", Linkage::WeakImport, DataKind::ReadOnly);
    let probe = a.declare_data("probe", Linkage::Export, DataKind::Writable);
    a.decls.define_data(probe, 8, vec![0; 16], pointer_pair(helper, hook));

    let mut b = Module::new();
    let helper = b.declare_data("helper", Linkage::Export, DataKind::ReadOnly);
    let hook = b.declare_data("hook", Linkage::Export, DataKind::ReadOnly);
    b.decls.define_data(helper, 8, vec![0; 8], vec![pointer(Symbol::Data(hook))]);
    b.decls.define_data(hook, 1, vec![1], vec![]);
    let (d, units) = merge(vec![a, b]);
    let objects = split_units(d, vec![], &units, |o| {
        crate::write_object(&Triple::host(), &o.decls, &o.funcs, &Default::default()).unwrap()
    });
    let check = |bytes: &[u8], defined| {
        let file = object::File::parse(bytes).unwrap();
        for name in ["helper", "hook"] {
            let symbol = file.symbol_by_name(name).unwrap();
            assert_eq!(symbol.is_definition(), defined, "{name}");
            assert_eq!(symbol.is_undefined() && symbol.is_weak(), !defined, "{name}");
        }
    };
    assert_eq!(objects.len(), 2);
    check(&objects[0], false);
    check(&objects[1], true);

    // Link just the probe, then force both members as a control.
    let dir = std::env::temp_dir().join(format!("forge-weak-archive-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let run = |cmd: &str, args: &[&str]| {
        let out = Command::new(cmd).current_dir(&dir).args(args).output().unwrap();
        assert!(out.status.success(), "{cmd}: {}", String::from_utf8_lossy(&out.stderr));
    };
    std::fs::write(dir.join("a.o"), &objects[0]).unwrap();
    std::fs::write(dir.join("b.o"), &objects[1]).unwrap();
    run("ar", &["rcs", "lib.a", "a.o", "b.o"]);
    run("ld", &["-r", "-u", "probe", "lib.a", "-o", "probe.o"]);
    run("ld", &["-r", "-u", "probe", "-u", "helper", "lib.a", "-o", "both.o"]);
    let probe = std::fs::read(dir.join("probe.o")).unwrap();
    let both = std::fs::read(dir.join("both.o")).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    check(&probe, false);
    check(&both, true);
}

#[test]
fn a_weak_pointer_does_not_make_its_unit_own_a_shared_definition() {
    let mut a = Module::new();
    a.declare_data("hook", Linkage::Import, DataKind::ReadOnly);
    let helper = a.declare_data("helper", Linkage::WeakImport, DataKind::ReadOnly);
    let cell = a.decls.anon_const(8, vec![0; 8], vec![pointer(Symbol::Data(helper))]);
    let probe = a.declare_data("probe", Linkage::Export, DataKind::Writable);
    a.decls.define_data(probe, 8, vec![0; 8], vec![pointer(Symbol::Data(cell))]);

    // Two copies of helper leave it without a unique home. Only a
    // strong reference should bring the surviving copy into a unit.
    let mut b = Module::new();
    let helper = b.declare_data("helper", Linkage::WeakOdr, DataKind::ReadOnly);
    let probe = b.declare_data("probe", Linkage::Import, DataKind::Writable);
    let hook = b.declare_data("hook", Linkage::WeakImport, DataKind::ReadOnly);
    b.decls.define_data(helper, 8, vec![0; 16], pointer_pair(probe, hook));
    let (d, units) = merge(vec![a, b.clone(), b]);
    let objects = split_units(d, vec![], &units, |o| o.decls);
    let helper = |d: &ModuleDecls| d.data(d.data_by_name("helper").unwrap()).linkage;
    assert_eq!(helper(&objects[0]), Linkage::WeakImport);
    assert_eq!(objects.len(), 2);
    assert_eq!(helper(&objects[1]), Linkage::WeakOdr);
    // The optional user in A cannot strengthen helper's own imports.
    let d = &objects[1];
    assert_eq!(d.data(d.data_by_name("hook").unwrap()).linkage, Linkage::WeakImport);
}

#[test]
fn moved_pointer_cell_keeps_its_weak_import() {
    let mut a = Module::new();
    let hook = a.declare_func("hook", Signature::new(&[], &[]), Linkage::WeakImport);
    a.decls.anon_const(8, vec![0; 8], vec![pointer(Symbol::Func(hook))]);
    let mut b = Module::new();
    b.declare_func("hook", Signature::new(&[], &[]), Linkage::Import);
    let parts = vec![a, b, Module::new()];
    let (mut d, units) = merge(parts);
    let hook = d.func_by_name("hook").unwrap();
    // After inlining, only unit 2 uses the pointer. It never declared hook.
    let code = vec![
        (function(&mut d, "required", 1), body(&[RelocTarget::Func(hook)])),
        (function(&mut d, "inlined", 2), body(&[RelocTarget::Data(DataId::new(0))])),
    ];
    let objects = split_units(d, code, &units, |o| o);
    for (unit, linkage) in [(1, Linkage::Import), (2, Linkage::WeakImport)] {
        let d = &objects[unit].decls;
        assert_eq!(d.func(d.func_by_name("hook").unwrap()).linkage, linkage);
    }
}

#[test]
fn renamed_writable_cell_keeps_its_weak_import_when_moved() {
    let cell = |linkage| {
        let mut m = Module::new();
        let hook = m.declare_func("hook", Signature::new(&[], &[]), linkage);
        m.decls.anon_data(DataKind::Writable, 8, vec![0; 8], vec![pointer(Symbol::Func(hook))]);
        m
    };
    let parts = vec![cell(Linkage::Import), cell(Linkage::WeakImport), Module::new(), Module::new()];
    let (mut d, units) = merge(parts);
    let strong = d.data_by_name("__forge_anon.0").unwrap();
    let weak = d.data_by_name("__forge_anon.0.m1").unwrap();
    let code = vec![
        (function(&mut d, "required", 3), body(&[RelocTarget::Data(strong)])),
        (function(&mut d, "inlined", 2), body(&[RelocTarget::Data(weak)])),
    ];
    let objects = split_units(d, code, &units, |o| o);
    // Neither destination declared hook. Only the second cell is optional.
    for (unit, name, linkage) in [(2, "__forge_anon.0.m1", Linkage::WeakImport), (3, "__forge_anon.0", Linkage::Import)] {
        let moved = &objects.iter().find(|o| o.index == unit).unwrap().decls;
        assert!(moved.data(moved.data_by_name(name).unwrap()).linkage.is_definition());
        assert_eq!(moved.func(moved.func_by_name("hook").unwrap()).linkage, linkage);
    }
}

#[test]
fn inlined_imports_keep_the_binding_of_the_original_call_path() {
    let source = |name, linkage| {
        forge_ir::parse::parse_module(&format!(
            "decl @hook() -> i64 {linkage}\nfunc @{name}() -> i64 export {{\nblock0:\n  p = symbol_addr @hook\n  return p\n}}\n"
        ))
        .unwrap()
    };
    let caller = |name, callee, linkage| {
        forge_ir::parse::parse_module(&format!(
            "decl @{callee}() -> i64 {linkage}\nfunc @{name}() -> i64 export {{\nblock0:\n  p = call @{callee}()\n  return p\n}}\n"
        ))
        .unwrap()
    };
    let parts = vec![
        source("optional", "weak_import"),
        source("required", "import"),
        caller("a", "optional", "import"),
        caller("b", "required", "import"),
        caller("c", "required", "weak_import"),
    ];
    let (d, units) = merge(parts);
    let hook = d.func_by_name("hook").unwrap();
    // Both helpers have been inlined. No caller declared hook, and
    // only b had a strong path all the way to it.
    let code = ["a", "b", "c"].map(|name| (d.func_by_name(name).unwrap(), body(&[RelocTarget::Func(hook)])));
    let objects = split_units(d, code.into(), &units, |o| (o.index, o.decls));
    for (unit, linkage) in [(2, Linkage::WeakImport), (3, Linkage::Import), (4, Linkage::WeakImport)] {
        let (_, d) = objects.iter().find(|(i, _)| *i == unit).unwrap();
        assert_eq!(d.func(d.func_by_name("hook").unwrap()).linkage, linkage);
    }
}
