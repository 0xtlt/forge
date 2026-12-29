//! [`forge_aarch64::A64_SYSCALL`]: one `svc #0` in the function itself, its
//! operands in the registers of the Linux kernel.

use forge_codegen::Triple;

fn words(ir: &str) -> Vec<u32> {
    let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, body) = module.defined_funcs().next().unwrap();
    let isa = forge_aarch64::isa(Triple::parse("aarch64-unknown-linux-gnu").unwrap());
    let f = isa.compile_function(&module.decls, body, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"));
    assert!(f.relocs.is_empty(), "a call: {:?}", f.relocs);
    f.code.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect()
}

/// `mov x<d>, x<s>`
fn mov(d: u32, s: u32) -> u32 {
    0xaa00_03e0 | s << 16 | d
}

const SVC: u32 = forge_aarch64::SVC;
const RET: u32 = 0xd65f_03c0;

#[test]
fn operands_are_where_the_kernel_reads_them() {
    let code = words(
        "decl @__forge_a64_syscall(i64, i64, i64, i64, i64, i64, i64) -> i64 import
func @f(i64, i64, i64, i64, i64, i64, i64) -> i64 export {
block0(n: i64, a: i64, b: i64, c: i64, d: i64, e: i64, g: i64):
  r = call @__forge_a64_syscall(n, a, b, c, d, e, g)
  return r
}
",
    );
    // Each argument moves before the register it leaves gets the next one.
    let moves = [mov(8, 0), mov(0, 1), mov(1, 2), mov(2, 3), mov(3, 4), mov(4, 5), mov(5, 6)];
    let at = code.iter().position(|&w| w == moves[0]).unwrap_or_else(|| panic!("{code:08x?}"));
    assert_eq!(code[at..at + 8], [&moves[..], &[SVC]].concat(), "{code:08x?}");
    assert_eq!(code.last(), Some(&RET));
}

/// What the function needs afterwards stays in registers the kernel keeps: no
/// frame, and none of the registers of the call.
#[test]
fn other_registers_are_kept() {
    let code = words(
        "decl @__forge_a64_syscall(i64, i64) -> i64 import
func @f(i64, i64, i64) -> i64 export {
block0(n: i64, a: i64, b: i64):
  r = call @__forge_a64_syscall(n, a)
  s = call @__forge_a64_syscall(b, r)
  t = iadd s, b
  u = iadd t, a
  return u
}
",
    );
    assert_eq!(code.iter().filter(|&&w| w == SVC).count(), 2, "{code:08x?}");
    // (Loads and stores: bits 27 and 25 are 1 and 0.)
    assert!(code.iter().all(|w| w >> 25 & 0b101 != 0b100), "memory used: {code:08x?}");
    // The second call has the first one's result in x0, and `b` in x8.
    let second = code.iter().rposition(|&w| w == SVC).unwrap();
    let between = &code[code.iter().position(|&w| w == SVC).unwrap() + 1..second];
    assert!(between.iter().all(|&w| w & 0x1f != 0 || w == mov(0, 0)), "x0 overwritten: {code:08x?}");
}

#[test]
fn simd_values_spill_across_the_system_call() {
    let code = words(
        "decl @__forge_a64_syscall(i64) -> i64 import
func @f(i64, f64) -> f64 export {
block0(n: i64, a: f64):
  r = call @__forge_a64_syscall(n)
  return a
}
",
    );
    let at = code.iter().position(|&w| w == SVC).unwrap();
    // A live double cannot stay even in v8-v15 when Z registers are clobbered.
    let memory = |w: &u32| w >> 25 & 0b101 == 0b100;
    assert!(code[..at].iter().any(memory) && code[at + 1..].iter().any(memory), "{code:08x?}");
}

#[test]
fn other_signatures_are_refused() {
    let ir = "decl @__forge_a64_syscall(i32) -> i64 import
func @f(i32) -> i64 export {
block0(n: i32):
  r = call @__forge_a64_syscall(n)
  return r
}
";
    let module = forge_ir::parse::parse_module(ir).unwrap();
    let (_, body) = module.defined_funcs().next().unwrap();
    let isa = forge_aarch64::isa(Triple::parse("aarch64-unknown-linux-gnu").unwrap());
    assert!(isa.compile_function(&module.decls, body, &mut Default::default()).is_err());
}
