//! Inline `asm!` (`X86_ASM_PREFIX` calls) runs in the function itself, operands in fixed registers.

use std::path::Path;
use std::process::Command;

use forge_codegen::{CompiledFunction, RelocKind, RelocTarget, Triple};

fn compile(ir: &str) -> CompiledFunction {
    let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, body) = module.defined_funcs().next().unwrap();
    let isa = forge_x86_64::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    isa.compile_function(&module.decls, body, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"))
}

fn has(code: &[u8], bytes: &[u8]) -> bool {
    code.windows(bytes.len()).any(|w| w == bytes)
}

fn hex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

fn no_args(desc: &str) -> CompiledFunction {
    let f = compile(&format!(
        "decl @__forge_x86_asm_{desc}() -> i64 import\nfunc @f() -> i64 export {{\nblock0:\n  v0 = call @__forge_x86_asm_{desc}()\n  return v0\n}}\n"
    ));
    assert!(f.relocs.is_empty(), "no call: {:?}", f.relocs);
    assert!(has(&f.code, &hex(desc.split('_').next().unwrap())));
    f
}

/// `mov rax, rsp`, `mov rax, rbp` and `lea rax, [rip]` in the function, which gets an rbp frame.
fn frame_readers() -> [CompiledFunction; 3] {
    let push_rbp_mov_rbp_rsp = [0x55, 0x48, 0x89, 0xE5];
    let sp = no_args("4889e0_oq0_t");
    let fp = no_args("4889e8_oq0_t");
    let pc = no_args("488d0500000000_oq0");
    for f in [&sp, &fp] {
        assert!(f.code.starts_with(&push_rbp_mov_rbp_rsp), "{:02x?}", f.code);
    }
    [sp, fp, pc]
}

/// `f(a, b) = asm(a) + a + b` where the code returns `a` and overwrites r12 (callee-saved), rcx, rdi and rsi.
fn clobbers() -> CompiledFunction {
    let desc = "4c89d049c7c4ffffffff48c7c1ffffffff48c7c7ffffffff48c7c6ffffffff_iq10_oq0_kg12_kg1_kg7_kg6";
    let f = compile(&format!(
        "decl @__forge_x86_asm_{desc}(i64) -> i64 import\nfunc @f(i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64):\n  v2 = call @__forge_x86_asm_{desc}(v0)\n  v3 = iadd v2, v0\n  v4 = iadd v3, v1\n  return v4\n}}\n"
    ));
    assert!(f.relocs.is_empty());
    assert!(has(&f.code, &[0x41, 0x54]) && has(&f.code, &[0x41, 0x5C]), "r12 saved and restored: {:02x?}", f.code);
    f
}

#[test]
fn symbol_operands_become_relocations_of_the_code() {
    let desc = "488d0500000000833d0000000005_s_oq0_r3p0a0_r9p0am1";
    let f = compile(&format!(
        "data @k local rodata align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\"\ndecl @__forge_x86_asm_{desc}(i64) -> i64 import\nfunc @f() -> i64 export {{\nblock0:\n  v0 = symbol_addr @k\n  v1 = call @__forge_x86_asm_{desc}(v0)\n  return v1\n}}\n"
    ));
    let at = f.code.windows(3).position(|w| w == [0x48, 0x8D, 0x05]).unwrap() as u32;
    assert_eq!(f.relocs.len(), 2, "the address itself is never materialized: {:?}", f.relocs);
    for (r, (off, addend)) in f.relocs.iter().zip([(3, 0), (9, -1)]) {
        assert_eq!((r.offset, r.kind, r.addend), (at + off, RelocKind::X86PcRel32, addend));
        assert!(matches!(r.target, RelocTarget::Data(_)));
    }
}

#[test]
fn malformed_descriptors_are_errors() {
    let module = forge_ir::parse::parse_module(
        "decl @__forge_x86_asm_90_iq4(i64) import\nfunc @f(i64) export {\nblock0(v0: i64):\n  call @__forge_x86_asm_90_iq4(v0)\n  return\n}\n",
    )
    .unwrap();
    let (_, body) = module.defined_funcs().next().unwrap();
    let isa = forge_x86_64::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    assert!(isa.compile_function(&module.decls, body, &mut Default::default()).is_err());
}

#[test]
fn win64_inline_asm_using_xmm5_switches_float_scratch_to_xmm15() {
    let compile_win64 = |ir: &str| {
        let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
        forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
        let (_, body) = module.defined_funcs().next().unwrap();
        let isa = forge_x86_64::isa(Triple::parse("x86_64-pc-windows-msvc").unwrap());
        isa.compile_function(&module.decls, body, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"))
    };
    let xorps_xmm5 = [0x0F, 0x57, 0xED];
    let xorps_xmm15 = [0x45, 0x0F, 0x57, 0xFF];
    // `movups [rbp - 0x10], xmm15` / `movups xmm15, [rbp - 0x10]`
    let save_xmm15 = [0x44, 0x0F, 0x11, 0x7D, 0xF0];
    let restore_xmm15 = [0x44, 0x0F, 0x10, 0x7D, 0xF0];
    // `addsd xmm5, xmm0` = f2 0f 58 e8; `fmin` exercises `frame.xscratch`.
    let with_xmm5 = compile_win64(
        "decl @__forge_x86_asm_f20f58e8_id5_id0_od5(f64, f64) -> f64 import\n\
         func @f(f64, f64) -> f64 export {\n\
         block0(a: f64, b: f64):\n\
           m = fmin a, b\n\
           r = call @__forge_x86_asm_f20f58e8_id5_id0_od5(m, b)\n\
           return r\n\
         }\n",
    );
    assert!(has(&with_xmm5.code, &xorps_xmm15), "expected xmm15 scratch: {:02x?}", with_xmm5.code);
    assert!(!has(&with_xmm5.code, &xorps_xmm5), "xmm5 scratch collides with asm operand: {:02x?}", with_xmm5.code);
    assert!(
        has(&with_xmm5.code, &save_xmm15) && has(&with_xmm5.code, &restore_xmm15),
        "Win64 must save and restore xmm15: {:02x?}",
        with_xmm5.code
    );

    // Without xmm5 in inline asm, Win64 keeps volatile xmm5 as float scratch.
    let without_xmm5 = compile_win64(
        "decl @__forge_x86_asm_90() import\n\
         func @f(f64, f64) -> f64 export {\n\
         block0(a: f64, b: f64):\n\
           call @__forge_x86_asm_90()\n\
           m = fmin a, b\n\
           return m\n\
         }\n",
    );
    assert!(has(&without_xmm5.code, &xorps_xmm5), "expected volatile xmm5 scratch: {:02x?}", without_xmm5.code);
    assert!(!has(&without_xmm5.code, &save_xmm15), "unexpected xmm15 save: {:02x?}", without_xmm5.code);

    // Win64 inline asm with explicit xmm15 input/output must save and restore xmm15.
    // `addsd xmm15, xmm0` = f2 44 0f 58 f8
    let with_xmm15 = compile_win64(
        "decl @__forge_x86_asm_f2440f58f8_id15_id0_od15(f64, f64) -> f64 import\n\
         func @f(f64, f64) -> f64 export {\n\
         block0(a: f64, b: f64):\n\
           r = call @__forge_x86_asm_f2440f58f8_id15_id0_od15(a, b)\n\
           return r\n\
         }\n",
    );
    assert!(has(&with_xmm15.code, &[0xF2, 0x44, 0x0F, 0x58, 0xF8]), "expected in-place asm: {:02x?}", with_xmm15.code);
    assert!(with_xmm15.relocs.is_empty(), "expected no out-of-line call: {:?}", with_xmm15.relocs);
    // Win64 saves xmm15 in prologue (`44 0f 11 7c/7d ...`) and restores it in epilogue (`44 0f 10 7c/7d ...`).
    assert!(
        has(&with_xmm15.code, &[0x44, 0x0F, 0x11, 0x7D]) || has(&with_xmm15.code, &[0x44, 0x0F, 0x11, 0x7C]),
        "Win64 must save xmm15: {:02x?}",
        with_xmm15.code
    );
    assert!(
        has(&with_xmm15.code, &[0x44, 0x0F, 0x10, 0x7D]) || has(&with_xmm15.code, &[0x44, 0x0F, 0x10, 0x7C]),
        "Win64 must restore xmm15: {:02x?}",
        with_xmm15.code
    );
}

#[test]
fn r11_and_xmm15_operands_emit_in_place() {
    // `mov r11, rsp` = 49 89 e3 (reads function's own rsp into r11)
    let r11_sp = compile(
        "decl @__forge_x86_asm_4989e3_oq11_t() -> i64 import\n\
         func @f() -> i64 export {\n\
         block0:\n\
           v0 = call @__forge_x86_asm_4989e3_oq11_t()\n\
           return v0\n\
         }\n",
    );
    assert!(r11_sp.relocs.is_empty());
    assert!(has(&r11_sp.code, &[0x49, 0x89, 0xE3]), "{:02x?}", r11_sp.code);

    // `add r11, rdi; addsd xmm15, xmm0` = 49 01 fb f2 44 0f 58 f8
    let both = compile(
        "decl @__forge_x86_asm_4901fbf2440f58f8_iq11_iq7_id15_id0_oq11_od15(i64, i64, f64, f64) -> i64, f64 import\n\
         func @f(i64, i64, f64, f64) -> i64 export {\n\
         block0(a: i64, b: i64, x: f64, y: f64):\n\
           v0, v1 = call @__forge_x86_asm_4901fbf2440f58f8_iq11_iq7_id15_id0_oq11_od15(a, b, x, y)\n\
           v2 = bitcast.i64 v1\n\
           v3 = iadd v0, v2\n\
           return v3\n\
         }\n",
    );
    assert!(both.relocs.is_empty());
    assert!(has(&both.code, &[0x49, 0x01, 0xFB, 0xF2, 0x44, 0x0F, 0x58, 0xF8]), "{:02x?}", both.code);

    // Different input/output types on xmm15: f32 in (`is15`), v128 out (`ov15`).
    // `pshufd xmm15, xmm15, 0` = 66 45 0f 70 ff 00
    let diff_ty = compile(
        "decl @__forge_x86_asm_66450f70ff00_is15_ov15(f32) -> v128 import\n\
         func @f(f32) -> v128 export {\n\
         block0(x: f32):\n\
           v0 = call @__forge_x86_asm_66450f70ff00_is15_ov15(x)\n\
           return v0\n\
         }\n",
    );
    assert!(diff_ty.relocs.is_empty());
    assert!(has(&diff_ty.code, &[0x66, 0x45, 0x0F, 0x70, 0xFF, 0x00]), "{:02x?}", diff_ty.code);
}

#[test]
fn frame_registers_and_rip_are_the_functions_own() {
    let [sp, fp, pc] = frame_readers();
    let f = clobbers();
    let funcs = [&sp, &fp, &pc, &f];
    let mut asm = String::from(".text\n");
    for (i, f) in funcs.iter().enumerate() {
        let bytes: Vec<_> = f.code.iter().map(|b| b.to_string()).collect();
        asm += &format!(".globl f{i}\n.p2align 4\nf{i}: .byte {}\nf{i}_end:\n.globl f{i}_end\n", bytes.join(","));
    }
    // r12 holds a canary across f3; the frame pointer f1 reads links to the caller's.
    let c = r#"#include <stdint.h>
#include <stdio.h>
uint64_t f0(void), f1(void), f2(void), f3(uint64_t, uint64_t);
extern char f2_end[];
__attribute__((noinline)) int frames(void) {
    volatile char local = 0;
    uint64_t sp = f0(), fp = f1(), pc = f2();
    int bad = 0;
    if (!(sp < (uint64_t)&local && (uint64_t)&local - sp < 4096)) { printf("sp %llx local %p\n", (long long)sp, (void *)&local); bad = 1; }
    if (*(uint64_t *)fp != (uint64_t)__builtin_frame_address(0)) { printf("fp %llx\n", (long long)fp); bad = 1; }
    if (!(pc >= (uint64_t)f2 && pc < (uint64_t)f2_end)) { printf("pc %llx\n", (long long)pc); bad = 1; }
    return bad;
}
int main(void) {
    uint64_t r12, out;
    __asm__ volatile("mov $0x1234567, %%r12\n\tmov $5, %%edi\n\tmov $100, %%esi\n\tcall f3\n\tmov %%r12, %0" : "=r"(r12), "=a"(out) : : "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "memory");
    int bad = frames();
    if (out != 110 || r12 != 0x1234567) { printf("f3 %llu r12 %llx\n", (unsigned long long)out, (unsigned long long)r12); bad = 1; }
    if (!bad) puts("ok");
    return bad;
}
"#;
    if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        eprintln!("x86-64 Linux programs do not run here: only compiled");
        return;
    }
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let [s, o, exe] = ["s", "c", "exe"].map(|e| dir.join(format!("x64-inline-asm.{e}")));
    std::fs::write(&s, asm).unwrap();
    std::fs::write(&o, c).unwrap();
    let built = Command::new("cc").args(["-O0", "-fno-omit-frame-pointer", "-w"]).arg(&s).arg(&o).arg("-o").arg(&exe).output().unwrap();
    assert!(built.status.success(), "{}", String::from_utf8_lossy(&built.stderr));
    let out = Command::new(&exe).output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success() && text == "ok\n", "{}\n{text}{}", out.status, String::from_utf8_lossy(&out.stderr));
    for f in [s, o, exe] {
        let _ = std::fs::remove_file(f);
    }
}
