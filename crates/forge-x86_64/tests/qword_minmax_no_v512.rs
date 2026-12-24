//! `FORGE_NO_V512=1` suppresses EVEX qword min/max (`vpminsq`, `vpmaxsq`,
//! `vpminuq`, `vpmaxuq`) at 128 and 256 bits, including folded memory loads
//! and horizontal vector reductions.
//! (A test binary of its own: the knob is read once.)

use forge_codegen::{CodegenContext, TargetIsa, Triple};
use forge_x86_64::X64Isa;

#[test]
fn no_v512_suppresses_evex_qword_minmax() {
    // SAFETY: the only test of this binary, before any code is compiled.
    unsafe { std::env::set_var("FORGE_NO_V512", "1") };
    let isa = X64Isa::new(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    for (ty, shape) in [("v128", "i64x2"), ("v256", "i64x4")] {
        for (op, opc) in [("smin", 0x39u8), ("umin", 0x3bu8), ("smax", 0x3du8), ("umax", 0x3fu8)] {
            let ir = format!(
                r#"
func @f(ptr, {ty}) -> i64 export target_features "avx512f,avx512vl" {{
block0(p: ptr, seed: {ty}):
  x = load.{ty} notrap p
  v = v{op}.{shape} seed, x
  r = vreduce_{op}.{shape} v
  return r
}}
"#
            );
            let module = forge_ir::parse::parse_module(&ir).unwrap();
            forge_ir::verify::verify_module(&module).unwrap();
            let (_, body) = module.defined_funcs().next().unwrap();
            let compiled = isa.compile_function(&module.decls, body, &mut CodegenContext::default()).unwrap();
            // EVEX.66.0F38.W1 opcode (vpminsq/vpminuq/vpmaxsq/vpmaxuq):
            // 0x62, P0 (mm=02), P1 (W=1, bit2=1, pp=01 -> 0x85), P2, opcode.
            let has_evex_minmax = compiled
                .code
                .windows(5)
                .any(|w| w[0] == 0x62 && (w[1] & 0x0f) == 0x02 && (w[2] & 0x87) == 0x85 && w[4] == opc);
            assert!(
                !has_evex_minmax,
                "{op}.{shape} emitted EVEX opcode {opc:#04x} under FORGE_NO_V512=1: {:02x?}",
                compiled.code
            );
            // Must lower natively with VEX vpcmpgtq (0F 38 37) + vpblendvb (0F 3A 4C),
            // never spilling through a scratch stack frame (`sub rsp, ...`).
            let has_vpcmpgtq = compiled.code.windows(4).any(|w| {
                w[0] == 0xc4 && (w[1] & 0x1f) == 0x02 && (w[2] & 0x03) == 0x01 && w[3] == 0x37
            });
            let has_vpblendvb = compiled.code.windows(4).any(|w| {
                w[0] == 0xc4 && (w[1] & 0x1f) == 0x03 && (w[2] & 0x03) == 0x01 && w[3] == 0x4c
            });
            assert!(
                has_vpcmpgtq && has_vpblendvb,
                "{op}.{shape} should lower via VEX vpcmpgtq + vpblendvb under FORGE_NO_V512=1: {:02x?}",
                compiled.code
            );
            let has_sub_rsp = compiled
                .code
                .windows(3)
                .any(|w| w == [0x48, 0x83, 0xec] || w == [0x48, 0x81, 0xec]);
            assert!(
                !has_sub_rsp,
                "{op}.{shape} must not allocate a scratch stack frame under FORGE_NO_V512=1: {:02x?}",
                compiled.code
            );
        }
    }

    // Also suppress 128/256-bit EVEX `vpsraq`/`vpsravq` and `vprol*`/`vpror*` under FORGE_NO_V512=1.
    for (ty, shape, lane) in [
        ("v128", "i64x2", "i64"),
        ("v256", "i64x4", "i64"),
        ("v128", "i32x4", "i32"),
        ("v256", "i32x8", "i32"),
    ] {
        let cases = [
            format!(
                "func @f({ty}) -> {ty} export target_features \"avx512f,avx512vl\" {{\n\
                 block0(a: {ty}):\n  k = iconst.{lane} 7\n  s = splat.{shape} k\n  r = vsshr.{shape} a, s\n  return r\n}}\n"
            ),
            format!(
                "func @f({ty}, {ty}) -> {ty} export target_features \"avx512f,avx512vl\" {{\n\
                 block0(a: {ty}, b: {ty}):\n  r = vsshr.{shape} a, b\n  return r\n}}\n"
            ),
            format!(
                "func @f({ty}) -> {ty} export target_features \"avx512f,avx512vl\" {{\n\
                 block0(a: {ty}):\n  k = iconst.{lane} 7\n  s = splat.{shape} k\n  r = vrotl.{shape} a, s\n  return r\n}}\n"
            ),
            format!(
                "func @f({ty}, {ty}) -> {ty} export target_features \"avx512f,avx512vl\" {{\n\
                 block0(a: {ty}, b: {ty}):\n  r = vrotr.{shape} a, b\n  return r\n}}\n"
            ),
        ];
        for ir in cases {
            let module = forge_ir::parse::parse_module(&ir).unwrap();
            forge_ir::verify::verify_module(&module).unwrap();
            let (_, body) = module.defined_funcs().next().unwrap();
            let compiled = isa.compile_function(&module.decls, body, &mut CodegenContext::default()).unwrap();
            assert!(
                !compiled.code.contains(&0x62),
                "{shape} emitted EVEX byte 0x62 under FORGE_NO_V512=1:\n{ir}\ncode: {:02x?}",
                compiled.code
            );
        }
    }
}
