//! Machine-level shrink-wrapping tests for SysV x86-64.

use forge_codegen::{CompiledFunction, Triple, UnwindInfo};

fn compile(ir: &str, triple: &str) -> (forge_ir::Module, forge_ir::FuncId, CompiledFunction) {
    let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (id, body) = module.defined_funcs().next().unwrap();
    let isa = forge_x86_64::isa(Triple::parse(triple).unwrap());
    let cf = isa.compile_function(&module.decls, body, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"));
    (module, id, cf)
}

const PUSH_RBP: u8 = 0x55;
const RET: u8 = 0xC3;

/// Where the frame record's prologue starts: from the compact unwind
/// encoding (Mach-O), or from the DWARF CFI (ELF), whose first row follows
/// the prologue's `push rbp`.
fn prologue_offset(triple: &str, cf: &CompiledFunction) -> u32 {
    match cf.unwind {
        UnwindInfo::CompactUnwindAt { encoding, prologue_offset } => {
            assert_eq!(encoding & 0x0f00_0000, 0x0100_0000, "{triple}: RBP_FRAME mode expected");
            prologue_offset
        }
        UnwindInfo::DwarfCfi(ref cfi) if !triple.contains("apple") => match cfi[..] {
            [op, ..] if op & 0xc0 == 0x40 => u32::from(op & 0x3f) - 1, // DW_CFA_advance_loc
            [0x02, delta, ..] => u32::from(delta) - 1,                 // DW_CFA_advance_loc1
            _ => panic!("{triple}: CFI starts with no advance: {cfi:02x?}"),
        },
        ref u => panic!("{triple}: expected a shrink-wrapped frame record, got {u:?}"),
    }
}

const EARLY_RET_IR: &str = r#"
decl @slow(i64, i64) -> i64 import
func @bloom(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, bloom: i64):
  brif bloom, block_body, block_ret
block_ret:
  z = iconst.i64 0
  return z
block_body:
  r1 = call @slow(a, b)
  r2 = call @slow(r1, a)
  s = iadd r2, b
  return s
}
"#;

#[test]
fn early_return_emits_before_push_rbp() {
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-apple-darwin"] {
        let (_, _, cf) = compile(EARLY_RET_IR, triple);
        let prologue_offset = prologue_offset(triple, &cf);
        assert!(prologue_offset > 0, "{triple}: prologue_offset must be > 0");
        assert_eq!(cf.code[prologue_offset as usize], PUSH_RBP, "{triple}: expected push rbp at prologue_offset {prologue_offset}");
        let pre = &cf.code[..prologue_offset as usize];
        assert!(pre.contains(&RET), "{triple}: expected bare ret before prologue: {pre:02x?}");
    }
}

#[test]
fn shared_return_block_clones_early_ret_and_preserves_body_epilogue() {
    let ir = r#"
decl @slow(i64) -> i64 import
func @shared_ret(i64, i64) export {
block0(a: i64, b: i64):
  brif a, block_body, block_done
block_body:
  r = call @slow(b)
  store r, a
  jump block_done
block_done:
  return
}
"#;
    let (_, _, cf) = compile(ir, "x86_64-unknown-linux-gnu");
    let prologue_offset = prologue_offset("x86_64-unknown-linux-gnu", &cf);
    assert_eq!(cf.code[prologue_offset as usize], PUSH_RBP);
    assert!(cf.code[..prologue_offset as usize].contains(&RET), "missing pre-prologue ret");
    assert!(cf.code[prologue_offset as usize..].contains(&RET), "missing post-prologue ret");
}

#[test]
fn win64_skips_shrink_wrapping() {
    let (_, _, cf) = compile(EARLY_RET_IR, "x86_64-pc-windows-msvc");
    assert!(matches!(cf.unwind, UnwindInfo::WindowsX64 { .. }), "got {:?}", cf.unwind);
    assert_eq!(cf.code[0], PUSH_RBP, "Win64 must keep push rbp at offset 0");
}

#[test]
fn explicit_win64_off_windows_skips_shrink_wrapping() {
    let ir = r#"
decl @slow(i64) -> i64 import
func @check(i64) -> i64 win64cc export {
block0(v0: i64):
  z = iconst.i64 0
  c = icmp eq v0, z
  brif c, block_fast, block_slow
block_fast:
  one = iconst.i64 1
  r = iadd v0, one
  return r
block_slow:
  s = call @slow(v0)
  return s
}
"#;
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-apple-darwin"] {
        let (_, _, cf) = compile(ir, triple);
        assert!(matches!(cf.unwind, UnwindInfo::DwarfCfi(_)), "{triple}: expected DwarfCfi, got {:?}", cf.unwind);
        assert_eq!(cf.code[0], PUSH_RBP, "{triple}: explicit win64cc must keep push rbp at offset 0");
    }
}

#[test]
fn guard_load_live_across_call_redirects_to_scratch_temp() {
    let ir = r#"
decl @work(i64, i64) -> i64 import
func @len_guard(i64, i64) -> i64 export {
block0(ptr: i64, acc: i64):
  len = load.i64 ptr
  one = iconst.i64 1
  many = icmp ugt len, one
  brif many, block_body, block_ret
block_ret:
  z = iconst.i64 0
  return z
block_body:
  r = call @work(ptr, acc)
  s = iadd r, len
  return s
}
"#;
    let (_, _, cf) = compile(ir, "x86_64-unknown-linux-gnu");
    let prologue_offset = prologue_offset("x86_64-unknown-linux-gnu", &cf);
    assert!(prologue_offset > 0, "expected guard load live across call to shrink-wrap: {:02x?}", cf.code);
    assert_eq!(cf.code[prologue_offset as usize], PUSH_RBP);
    assert!(cf.code[..prologue_offset as usize].contains(&RET));
}

#[test]
fn tail_merge_shared_return_tail_preserves_post_prologue_epilogue() {
    // Reproduces the Stage 2 PGO `Storage::get_or_init_slow` SIGTRAP:
    // `block_fast` (cold early return) and `block_slow` (hot slow path after a
    // call) both return `p` (kept in a callee-saved register across `@init`).
    // `tail_merge` splits `block_slow` into a terminatorless prefix falling
    // through into a shared `mov rax, rbx; ret` tail; `shrink_wrap` must
    // preserve that implicit fallthrough so the post-prologue path keeps its
    // epilogue and `ret` instead of falling off the end into `int3` padding.
    let ir = r#"
decl @init() -> i64 import
func @get_or_init_slow(i64) -> i64 export {
block0(p: i64):
  flag = load.i8 p+16
  z = iconst.i8 0
  alive = icmp ne flag, z
  brif alive, block_fast, block_slow
block_fast: cold
  return p
block_slow:
  v = call @init()
  store v, p
  one = iconst.i8 1
  store one, p+16
  return p
}
"#;
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-apple-darwin"] {
        let (_, _, cf) = compile(ir, triple);
        let prologue_offset = prologue_offset(triple, &cf);
        assert_eq!(cf.code[prologue_offset as usize], PUSH_RBP, "{triple}: expected push rbp at prologue_offset");
        assert!(cf.code[..prologue_offset as usize].contains(&RET), "{triple}: missing pre-prologue ret: {:02x?}", cf.code);
        assert!(cf.code[prologue_offset as usize..].contains(&RET), "{triple}: missing post-prologue ret: {:02x?}", cf.code);
        assert_eq!(cf.code.last().copied(), Some(RET), "{triple}: post-prologue slow path fell off the end: {:02x?}", cf.code);
    }
}

#[test]
fn early_return_folds_deferred_zero_and_skips_empty_guard_trampoline() {
    // `block_pre` only initializes an accumulator `acc = 0` live across `@slow`
    // and jumps into `block_body`; both `block_body` and `block_early` share the
    // return block `block_ret` that adds `acc + n`. On the early-return path,
    // `acc = 0` is sunk into `deferred`, `block_ret` folds `0 + n` to `n`, and
    // `block_pre` (empty after sinking) forwards straight to `prologue_label`
    // with no trampoline `jmp` in the pre-prologue prefix.
    let ir = r#"
decl @slow(i64) -> i64 import
func @f(i64) -> i64 export {
block0(n: i64):
  two = iconst.i64 2
  small = icmp ult n, two
  z = iconst.i64 0
  brif small, block_ret(n, z), block_pre
block_pre:
  jump block_body(n, z)
block_body(x: i64, acc: i64):
  r = call @slow(x)
  s = iadd acc, r
  jump block_ret(x, s)
block_ret(v: i64, a: i64):
  out = iadd v, a
  return out
}
"#;
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-apple-darwin"] {
        let (_, _, cf) = compile(ir, triple);
        let po = prologue_offset(triple, &cf);
        assert!(po > 0, "{triple}: expected shrink-wrapping: {:02x?}", cf.code);
        assert_eq!(cf.code[po as usize], PUSH_RBP, "{triple}: expected push rbp at {po}");
        let pre = &cf.code[..po as usize];
        assert!(pre.contains(&RET), "{triple}: missing pre-prologue ret: {pre:02x?}");
        assert!(!pre.contains(&0xEB), "{triple}: unexpected trampoline jmp in pre-prologue: {pre:02x?}");
    }
}
