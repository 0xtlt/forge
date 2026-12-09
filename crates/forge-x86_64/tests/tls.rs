//! ELF thread-local models: local/initial exec are plain instructions, general dynamic calls `__tls_get_addr`.

use forge_codegen::{CodegenContext, CompiledFunction, LibCall, RelocKind, RelocTarget, TlsModel, TlsOptions, Triple};
use forge_ir::parse::parse_module;

const LINUX: &str = "x86_64-unknown-linux-gnu";

// A defined local, an imported variable, and two values live across the accesses.
const IR: &str = r#"
data @local local tls align 4 zero 4
data @shared export tls align 4 zero 4
data @ext import tls align 4 zero 4
data @wide local tls align 8 zero 8
func @bump(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  p = tls_addr @local
  x = load.i32 p
  one = iconst.i32 1
  y = iadd x, one
  store y, p
  q = tls_addr @ext
  store v0, q
  s = iadd v0, v1
  return s
}
func @shared_addr() -> i64 export {
block0:
  p = tls_addr @shared
  return p
}
func @read() -> i64 export {
block0:
  p = tls_addr @wide
  v = load.i64 p
  return v
}
func @read_at() -> i64 export {
block0:
  p = tls_addr @wide
  v = load.i64 p+4
  return v
}
func @write(i64) -> i64 export {
block0(v0: i64):
  p = tls_addr @wide
  store v0, p
  return v0
}
func @read_write(i64) -> i64 export {
block0(v0: i64):
  p = tls_addr @wide
  v = load.i64 p
  store v0, p
  return v
}
"#;

fn compile(triple: &str, tls: TlsOptions, name: &str) -> CompiledFunction {
    let m = parse_module(IR).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().find(|(_, f)| f.name == name).unwrap();
    let isa = forge_x86_64::isa_with_tls(Triple::parse(triple).unwrap(), tls);
    isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap()
}

fn kinds(cf: &CompiledFunction) -> Vec<RelocKind> {
    cf.relocs.iter().map(|r| r.kind).collect()
}

fn calls_tls_get_addr(cf: &CompiledFunction) -> bool {
    cf.relocs.iter().any(|r| r.target == RelocTarget::LibCall(LibCall::TlsGetAddr))
}

/// Leaf code without a frame (compact unwind `MODE_STACK_IMMD`, return address only).
fn frameless(cf: &CompiledFunction) -> bool {
    cf.unwind == forge_codegen::UnwindInfo::CompactUnwind(0x0201_0000)
}

/// Positions of `mov r64, qword ptr fs:[0]`.
fn thread_pointer_loads(code: &[u8]) -> usize {
    code.windows(9).filter(|w| w[0] == 0x64 && w[1] & 0xfb == 0x48 && w[2] == 0x8b && w[3] & 0xc7 == 0x04 && w[4] == 0x25 && w[5..] == [0; 4]).count()
}

#[test]
fn executable_uses_local_exec_and_initial_exec_without_clobbers() {
    let cf = compile(LINUX, TlsOptions::executable(), "bump");
    assert_eq!(kinds(&cf), [RelocKind::X86TpOff32, RelocKind::X86GotTpOff32], "{:02x?}", cf.code);
    assert!(!calls_tls_get_addr(&cf));
    assert_eq!(thread_pointer_loads(&cf.code), 2);
    assert!(frameless(&cf), "a leaf with TLS accesses keeps no frame: {:02x?}", cf.code);
    // The local-exec offset is the disp32 of a `lea r, [r + disp32]` (absolute, no addend).
    let le = cf.relocs[0];
    assert_eq!((le.addend, cf.code[le.offset as usize - 2]), (0, 0x8D));
    assert_eq!(cf.code[le.offset as usize - 1] & 0xC0, 0x80);
    // The initial-exec GOT entry is RIP-relative on `add r64, [rip + disp32]`.
    let ie = cf.relocs[1];
    assert_eq!(&cf.code[ie.offset as usize - 2..ie.offset as usize - 1], [0x03]);
    assert_eq!(cf.code[ie.offset as usize - 1] & 0xC7, 0x05);
    // An exported definition binds locally in an executable.
    assert_eq!(kinds(&compile(LINUX, TlsOptions::executable(), "shared_addr")), [RelocKind::X86TpOff32]);
}

#[test]
fn shared_object_code_calls_tls_get_addr() {
    let cf = compile(LINUX, TlsOptions::default(), "bump");
    assert_eq!(kinds(&cf), [RelocKind::X86TlsGd, RelocKind::X86CallPc32, RelocKind::X86TlsGd, RelocKind::X86CallPc32]);
    assert!(calls_tls_get_addr(&cf));
    assert!(!kinds(&cf).iter().any(|k| matches!(k, RelocKind::X86TpOff32 | RelocKind::X86GotTpOff32)));
    assert!(!frameless(&cf));
}

#[test]
fn requested_model_and_non_pic_static_code() {
    // `-Z tls-model=initial-exec` in a library: every access is initial exec.
    let ie = TlsOptions { model: TlsModel::InitialExec, ..TlsOptions::default() };
    assert_eq!(kinds(&compile(LINUX, ie, "bump")), [RelocKind::X86GotTpOff32, RelocKind::X86GotTpOff32]);
    // Non-PIC code for a library (`relocation-model=static`): own locals local exec, the rest initial exec.
    let st = TlsOptions { shared: false, local_definitions: false, model: TlsModel::GeneralDynamic };
    assert_eq!(kinds(&compile(LINUX, st, "bump")), [RelocKind::X86TpOff32, RelocKind::X86GotTpOff32]);
    assert_eq!(kinds(&compile(LINUX, st, "shared_addr")), [RelocKind::X86GotTpOff32]);
    // Local dynamic is lowered as general dynamic.
    let ld = TlsOptions { model: TlsModel::LocalDynamic, ..TlsOptions::default() };
    assert!(calls_tls_get_addr(&compile(LINUX, ld, "bump")));
}

#[test]
fn other_formats_ignore_the_elf_options() {
    let cf = compile("x86_64-apple-darwin", TlsOptions::executable(), "bump");
    assert_eq!(kinds(&cf), [RelocKind::X86TlvPcRel32, RelocKind::X86TlvPcRel32]);
}

#[test]
fn high_registers_encode_rex_bits() {
    // Many live values push the TLS address into r8..r15 at some point.
    let mut ir = String::from("data @t local tls align 8 zero 64\nfunc @many(i64, i64, i64, i64, i64, i64) -> i64 export {\nblock0(a0: i64, a1: i64, a2: i64, a3: i64, a4: i64, a5: i64):\n");
    for k in 0..12 {
        ir += &format!("  p{k} = tls_addr @t\n  o{k} = iconst.i64 {}\n  q{k} = iadd p{k}, o{k}\n  l{k} = load.i64 q{k}\n", k * 4);
    }
    ir += "  s0 = iadd l0, a0\n";
    for k in 1..12 {
        ir += &format!("  s{k} = iadd s{}, l{k}\n", k - 1);
    }
    ir += "  t0 = iadd s11, a1\n  t1 = iadd t0, a2\n  t2 = iadd t1, a3\n  t3 = iadd t2, a4\n  t4 = iadd t3, a5\n  return t4\n}\n";
    let m = parse_module(&ir).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().next().unwrap();
    let isa = forge_x86_64::isa_with_tls(Triple::parse(LINUX).unwrap(), TlsOptions::executable());
    let cf = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap();
    assert!(!calls_tls_get_addr(&cf));
    for r in &cf.relocs {
        assert_eq!(r.kind, RelocKind::X86TpOff32);
        // lea: REX.W with R == B (same register), opcode 8D, mod 10, reg == rm.
        let at = r.offset as usize;
        let (rex, modrm) = if cf.code[at - 1] == 0x24 { (cf.code[at - 4], cf.code[at - 2]) } else { (cf.code[at - 3], cf.code[at - 1]) };
        assert_eq!(rex & 0xF8, 0x48);
        assert_eq!((rex >> 2) & 1, rex & 1);
        assert_eq!(modrm >> 6, 2);
        assert_eq!((modrm >> 3) & 7, modrm & 7);
    }
}

#[test]
fn a_single_use_local_exec_address_folds_into_the_access() {
    // One use of the address: the fs-relative access carries the TPOFF32
    // relocation, and the `mov r, fs:0` / `lea r, [r + disp]`
    // materialization is gone (no LEA is left in the code).
    let no_lea = |code: &[u8]| !code.windows(2).any(|w| w[0] & 0xF8 == 0x48 && w[1] == 0x8D);
    for (name, opcode) in [("read", 0x8B), ("write", 0x89)] {
        let cf = compile(LINUX, TlsOptions::executable(), name);
        assert_eq!(kinds(&cf), [RelocKind::X86TpOff32], "{name}: {:02x?}", cf.code);
        assert!(no_lea(&cf.code), "{name}: {:02x?}", cf.code);
        let at = cf.relocs[0].offset as usize;
        // fs: REX(.W) op /r SIB=25 disp32
        assert_eq!(cf.code[at - 5], 0x64, "{name}: {:02x?}", cf.code);
        assert_eq!(cf.code[at - 4] & 0xF8, 0x48, "{name}: {:02x?}", cf.code);
        assert_eq!(cf.code[at - 3], opcode, "{name}: {:02x?}", cf.code);
        assert_eq!(cf.code[at - 2] & 0xC7, 0x04, "{name}: {:02x?}", cf.code);
        assert_eq!(cf.code[at - 1], 0x25, "{name}: {:02x?}", cf.code);
        assert_eq!(cf.relocs[0].addend, 0);
    }
    // The access offset is the relocation addend.
    let cf = compile(LINUX, TlsOptions::executable(), "read_at");
    assert_eq!(cf.relocs[0].addend, 4);
    // Two uses of the address: it is materialized once and both accesses use it.
    let cf = compile(LINUX, TlsOptions::executable(), "read_write");
    assert_eq!(thread_pointer_loads(&cf.code), 1, "{:02x?}", cf.code);
}
