//! `FORGE_NO_POW2_SWITCH=1` keeps a switch on powers of two on the value.
//! (A test binary of its own: the knob is read once.)

use forge_codegen::Triple;

#[test]
fn the_knob_keeps_the_switch_on_the_value() {
    // SAFETY: the only test of this binary, before any code is compiled.
    unsafe { std::env::set_var("FORGE_NO_POW2_SWITCH", "1") };
    let mut src = String::from("func @f(i64, i64) -> i64 export {\nblock0(n: i64, y: i64):\n s = trunc.i32 n\n switch s, block1 [");
    let keys: Vec<String> = (0..8).map(|k| format!("{}: block{}", 1u64 << k, k + 2)).collect();
    src += &keys.join(", ");
    src += "]\n";
    for b in 1..10 {
        src += &format!("block{b}:\n k{b} = iconst.i64 {b}\n z{b} = bxor y, y\n r{b} = iadd z{b}, k{b}\n return r{b}\n");
    }
    src += "}\n";
    let module = forge_ir::parse::parse_module(&src).unwrap();
    let (_, body) = module.defined_funcs().next().unwrap();
    let isa = forge_x86_64::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    let f = isa.compile_function(&module.decls, body, &mut Default::default()).unwrap();
    // No `bsf`.
    assert!(!f.code.windows(2).any(|w| w == [0x0f, 0xbc]), "{:02x?}", f.code);
}
