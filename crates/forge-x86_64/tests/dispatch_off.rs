//! `FORGE_X86_NO_DISPATCH_COPIES=1` keeps one dispatch per `switch`.
//! (A test binary of its own: the knob is read once.)

use forge_codegen::Triple;

#[test]
fn the_knob_keeps_one_dispatch() {
    // SAFETY: the only test of this binary, before any code is compiled.
    unsafe { std::env::set_var("FORGE_X86_NO_DISPATCH_COPIES", "1") };
    let mut src = String::from(
        "func @f(i64) -> i64 export {\nblock0(p: i64):\n jump block1(p, p)\nblock1(c: i64, acc: i64):\n m = iconst.i64 7\n \
         op = band c, m\n s = iconst.i64 3\n rest = ushr c, s\n switch op, block9 [0: block2, 1: block3, 2: block4, 3: block5, 4: block6, 5: block7, 6: block8]\n\
         block2:\n return acc\n",
    );
    for b in 3..10 {
        src += &format!("block{b}:\n k{b} = iconst.i64 {}\n t{b} = imul acc, k{b}\n jump block1(rest, t{b})\n", b * 11);
    }
    src += "}\n";
    let module = forge_ir::parse::parse_module(&src).unwrap();
    let (_, body) = module.defined_funcs().next().unwrap();
    let isa = forge_x86_64::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    let f = isa.compile_function(&module.decls, body, &mut Default::default()).unwrap();
    // add r64, r64; jmp r64 (the bytes of a jump alone may also be in the table)
    let dispatch = |w: &&[u8]| w[0] & 0xf8 == 0x48 && w[1] == 0x01 && w[3] == 0xff && w[4] & 0xf8 == 0xe0;
    assert_eq!(f.code.windows(5).filter(dispatch).count(), 1, "{:02x?}", f.code);
}
