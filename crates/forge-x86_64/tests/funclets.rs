//! MSVC C++ EH (`__CxxFrameHandler3`): a function with unwind edges is
//! compiled as its parent and funclets, laid out as one function with
//! several `.pdata` ranges and a `FuncInfo`. These tests check the layout
//! and the tables on any host; the C++ exceptions that run through them
//! are in `crates/forge/tests/e2e_unwind.rs` (`x86_64-pc-windows-msvc`
//! hosts).

use forge_codegen::{CodegenContext, CompiledFunction, CxxFuncInfo, CxxHandler, RelocKind, RelocTarget, Triple, UnwindInfo, Win64Range};
use forge_ir::Module;
use forge_ir::parse::parse_module;

const DECLS: &str = "unwind
decl @thrower(i64) -> i64 import
decl @note(i64) import nounwind
decl @_Unwind_Resume(ptr) import cold
";

fn module(body: &str) -> Module {
    let m = parse_module(&format!("{DECLS}{body}")).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    m
}

fn compile(m: &Module, name: &str) -> Result<CompiledFunction, forge_codegen::CodegenError> {
    let (_, f) = m.defined_funcs().find(|(_, f)| f.name == name).unwrap();
    let isa = forge_x86_64::isa(Triple::parse("x86_64-pc-windows-msvc").unwrap());
    isa.compile_function(&m.decls, f, &mut CodegenContext::default())
}

/// The parent's length, the further ranges and the C++ EH tables.
fn parts(cf: &CompiledFunction) -> (u32, &[Win64Range], &CxxFuncInfo) {
    let UnwindInfo::WindowsX64 { code_len, ranges, cxx: Some(cxx), .. } = &cf.unwind else { panic!("no C++ EH tables: {:?}", cf.unwind) };
    assert!(cf.lsda.is_empty());
    (*code_len, ranges, cxx)
}

/// Offsets of the `call rel32`s to `name`.
fn calls_to(m: &Module, cf: &CompiledFunction, name: &str) -> Vec<u32> {
    let id = m.decls.func_by_name(name).unwrap();
    cf.relocs.iter().filter(|r| r.target == RelocTarget::Func(id) && r.kind == RelocKind::X86CallPc32).map(|r| r.offset - 1).collect()
}

fn find(code: &[u8], at: u32, bytes: &[u8]) -> bool {
    code[at as usize..].starts_with(bytes)
}

fn has(code: &[u8], bytes: &[u8]) -> bool {
    code.windows(bytes.len()).any(|w| w == bytes)
}

/// `jmp rel32` at `at`: its target.
fn jmp_target(code: &[u8], at: u32) -> u32 {
    assert_eq!(code[at as usize], 0xE9);
    let rel = i32::from_le_bytes(code[at as usize + 1..at as usize + 5].try_into().unwrap());
    (at as i64 + 5 + rel as i64) as u32
}

/// mov [rsp+16], rdx; push rbp: the funclet saves the parent's frame where
/// the CRT looks for it.
const FUNCLET_ENTRY: [u8; 6] = [0x48, 0x89, 0x54, 0x24, 0x10, 0x55];
/// mov rbp, rdx
const MOV_RBP_RDX: [u8; 3] = [0x48, 0x89, 0xD5];

const CLEANUP: &str = "func @cleanup(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 100
  v2 = iadd v0, v1
  v3 = call @thrower(v0)
  invoke block1, unwind block2
block1:
  v4 = iadd v3, v2
  return v4
block2: cold
  v5 = landingpad
  call @note(v2)
  call @_Unwind_Resume(v5)
  trap 1
}
";

#[test]
fn a_cleanup_runs_in_a_funclet_entered_with_its_selector() {
    let m = module(CLEANUP);
    let cf = compile(&m, "cleanup").unwrap();
    let (parent_len, ranges, cxx) = parts(&cf);
    // push rbp; mov rbp, rsp: the parent keeps its prologue.
    assert!(find(&cf.code, 0, &[0x55, 0x48, 0x89, 0xE5]));
    // mov qword [rbp+d], -2: UnwindHelp.
    assert!(cf.code[..parent_len as usize].windows(8).any(|w| w[..3] == [0x48, 0xC7, 0x45] && w[4..] == [0xFE, 0xFF, 0xFF, 0xFF]));
    // The cleanup funclet, then its entry: mov ecx, 0; jmp funclet.
    let [funclet, entry] = ranges else { panic!("{ranges:?}") };
    assert!(!funclet.handler && !entry.handler);
    assert_eq!(funclet.start % 16, 0);
    assert!(find(&cf.code, funclet.start, &FUNCLET_ENTRY));
    assert!(has(&cf.code[funclet.start as usize..funclet.end as usize], &MOV_RBP_RDX));
    assert!(find(&cf.code, entry.start, &[0xB9, 0, 0, 0, 0]));
    assert_eq!(jmp_target(&cf.code, entry.start + 5), funclet.start);
    assert_eq!(entry.record, [1, 0, 0, 0]);
    // One state: the call to @thrower, which runs the entry.
    assert_eq!(cxx.unwind_map.len(), 1);
    assert_eq!((cxx.unwind_map[0].to_state, cxx.unwind_map[0].action), (-1, Some(entry.start)));
    assert!(cxx.try_blocks.is_empty());
    let [call] = calls_to(&m, &cf, "thrower")[..] else { panic!() };
    assert_eq!(cxx.ip_to_state, [(0, -1), (call + 1, 0), (call + 6, -1)]);
    // The funclet reads the parent's value from the parent's frame.
    let [note] = calls_to(&m, &cf, "note")[..] else { panic!() };
    assert!(note > funclet.start && note < funclet.end);
}

const CATCHER: &str = "func @catcher(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 1000
  v2 = iadd v0, v1
  v3 = call @thrower(v0)
  invoke block1, catch block2
block1:
  return v3
block2: cold
  v5 = landingpad
  call @note(v2)
  v7 = iconst.i64 -1
  return v7
}
";

#[test]
fn a_catch_all_funclet_returns_its_landing_in_the_parent() {
    let m = module(CATCHER);
    let cf = compile(&m, "catcher").unwrap();
    let (parent_len, ranges, cxx) = parts(&cf);
    let [funclet] = ranges else { panic!("{ranges:?}") };
    assert!(funclet.handler);
    assert!(find(&cf.code, funclet.start, &FUNCLET_ENTRY));
    // try 0, handler state 1: `catch (...)`, whose funclet frame is
    // push rbp + 32 bytes; the parent's frame is 16 bytes above it.
    let [t] = &cxx.try_blocks[..] else { panic!() };
    assert_eq!((t.try_low, t.try_high, t.catch_high), (0, 0, 1));
    assert_eq!(t.handlers, [CxxHandler { adjectives: 0x40, type_descriptor: None, catch_obj: 0, handler: funclet.start, frame: 8 + 32 + 16 }]);
    assert_eq!(cxx.unwind_map.iter().map(|e| (e.to_state, e.action)).collect::<Vec<_>>(), [(-1, None), (-1, None)]);
    let [call] = calls_to(&m, &cf, "thrower")[..] else { panic!() };
    assert_eq!(cxx.ip_to_state, [(0, -1), (call + 1, 0), (call + 6, -1), (funclet.start, 1)]);
    // lea rax, [catcher + landing]: a block of the parent.
    let id = m.decls.func_by_name("catcher").unwrap();
    let [landing] = cf.relocs.iter().filter(|r| r.target == RelocTarget::Func(id)).collect::<Vec<_>>()[..] else { panic!() };
    assert_eq!(landing.kind, RelocKind::X86PcRel32);
    assert!(landing.offset > funclet.start && landing.offset < funclet.end);
    assert!(landing.addend > call as i64 + 5 && landing.addend < parent_len as i64, "{landing:?}");
}

#[test]
fn a_rust_catch_takes_the_panic_by_reference_and_anything_else_as_null() {
    let src = r#"data @??_7type_info@@6B@ import rodata align 8 = ""
data @__forge_eh_catch_typeinfo weak rodata align 8 = "\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00rust_panic\00" reloc 0 @??_7type_info@@6B@
func @catcher(i64) -> i64 export {
block0(v0: i64):
  v1 = call @thrower(v0)
  invoke block1, catch block2
block1:
  return v1
block2: cold
  v2 = landingpad
  v3 = load.i64 v2
  return v3
}
"#;
    let m = module(src);
    let cf = compile(&m, "catcher").unwrap();
    let (_, ranges, cxx) = parts(&cf);
    let [body, entry] = ranges else { panic!("{ranges:?}") };
    assert!(body.handler && entry.handler);
    let [t] = &cxx.try_blocks[..] else { panic!() };
    let [by_ref, all] = &t.handlers[..] else { panic!() };
    let typeinfo = m.decls.data_by_name("__forge_eh_catch_typeinfo");
    assert_eq!((by_ref.adjectives, by_ref.type_descriptor, by_ref.handler), (0x8, typeinfo, body.start));
    assert!(by_ref.catch_obj > 0);
    // catch (...): mov qword [rdx + catch object], 0; jmp body.
    assert_eq!((all.adjectives, all.type_descriptor, all.handler, all.frame), (0x40, None, entry.start, by_ref.frame));
    assert!(find(&cf.code, entry.start, &[0x48, 0xC7, 0x82]));
    assert_eq!(cf.code[entry.start as usize + 3..entry.start as usize + 11], [by_ref.catch_obj.to_le_bytes(), [0; 4]].concat()[..]);
    assert_eq!(jmp_target(&cf.code, entry.start + 11), body.start);
    // The stub runs in no state, the body in the handler's.
    assert!(cxx.ip_to_state.contains(&(body.start, 1)) && cxx.ip_to_state.contains(&(entry.start, -1)));

    // Without the type descriptor, the module cannot catch Rust panics.
    let m = module(&src[src.find("func @").unwrap()..]);
    let e = compile(&m, "catcher").unwrap_err().to_string();
    assert!(e.contains("__forge_eh_catch_typeinfo"), "{e}");
}

#[test]
fn shapes_without_funclets_are_refused() {
    // A cleanup that continues in a catch handler (what `chain_resumes`
    // makes of a resume into a catch pad on other targets).
    let m = module(
        "func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = call @thrower(v0)
  invoke block1, unwind block2
block1:
  v2 = call @thrower(v1)
  invoke block3, catch block4
block3:
  return v2
block2: cold
  v3 = landingpad
  call @note(v0)
  jump block5(v3)
block4: cold
  v4 = landingpad
  jump block5(v4)
block5(v5: ptr): cold
  v6 = iconst.i64 -1
  return v6
}
",
    );
    let e = compile(&m, "f").unwrap_err().to_string();
    assert!(e.contains("f: MSVC C++ EH: ") && e.contains("cleanup code returns"), "{e}");
}

#[test]
fn i128_values_are_legalized_in_each_piece() {
    // A call returning i128 and the value live into the cleanup: the
    // pieces are outlined from the function as written, then legalized.
    let m = module(
        "decl @wide(i64) -> i128 import
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = call @wide(v0)
  v2 = call @thrower(v0)
  invoke block1, unwind block2
block1:
  v3 = trunc.i64 v1
  v4 = iadd v3, v2
  return v4
block2: cold
  v5 = landingpad
  v6 = trunc.i64 v1
  call @note(v6)
  call @_Unwind_Resume(v5)
  trap 1
}
",
    );
    let cf = compile(&m, "f").unwrap();
    let (_, ranges, cxx) = parts(&cf);
    let [funclet, _entry] = ranges else { panic!("{ranges:?}") };
    let [note] = calls_to(&m, &cf, "note")[..] else { panic!() };
    assert!(note > funclet.start && note < funclet.end);
    assert_eq!(cxx.unwind_map.len(), 1);
}
