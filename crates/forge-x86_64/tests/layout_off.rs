//! `FORGE_X86_NO_EDGE_HOIST=1` and `FORGE_X86_NO_TAIL_MERGE=1`: the moves
//! of an edge stay in a block of their own after the branch, and every
//! block keeps its own end. (A test binary of its own: the knobs are read
//! once.)

use forge_codegen::Triple;

fn compile(ir: &str) -> Vec<u8> {
    let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, body) = module.defined_funcs().next().unwrap();
    let mut body = body.clone();
    body.emit_order = body.layout.clone();
    let isa = forge_x86_64::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    isa.compile_function(&module.decls, &body, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}")).code
}

#[test]
fn the_knobs_keep_edge_blocks_and_repeated_ends() {
    // SAFETY: the only test of this binary, before any code is compiled.
    unsafe {
        std::env::set_var("FORGE_X86_NO_EDGE_HOIST", "1");
        std::env::set_var("FORGE_X86_NO_TAIL_MERGE", "1");
    }
    // mov rcx, rdi; imul rcx, rsi; cmp rdi, rsi; jne 1; mov rax, rcx; jmp 2;
    // 1: lea rax, [rdi + 100]; 2: add rax, rcx; add rax, rdi; ret
    let edge = compile(
        "func @f(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n k = iconst.i64 100\n d = imul a, b\n c = icmp eq a, b\n brif c, block2(d), block1\n\
         block1:\n s = iadd a, k\n jump block2(s)\nblock2(v: i64):\n t = iadd v, d\n r = iadd t, a\n return r\n}\n",
    );
    assert_eq!(
        edge,
        [0x48, 0x89, 0xf9, 0x48, 0x0f, 0xaf, 0xce, 0x48, 0x39, 0xf7, 0x75, 0x05, 0x48, 0x89, 0xc8, 0xeb, 0x04, 0x48, 0x8d, 0x47, 0x64, 0x48, 0x01, 0xc8, 0x48, 0x01, 0xf8, 0xc3],
        "{edge:02x?}"
    );
    // Both arms store `x` at `p + 8` (`mov [rdi + 8], rsi`).
    let ends = compile(
        "func @f(i64, i64) -> i64 export {\nblock0(p: i64, x: i64):\n k = iconst.i64 5\n c = icmp ult x, k\n brif c, block1, block2\n\
         block1:\n a = iadd x, k\n store a, p\n store x, p+8\n store k, p+16\n jump block3\n\
         block2:\n b = imul x, k\n store b, p\n store x, p+8\n store k, p+16\n jump block3\nblock3:\n r = load.i64 p\n return r\n}\n",
    );
    assert_eq!(ends.windows(4).filter(|w| *w == [0x48, 0x89, 0x77, 0x08]).count(), 2, "{ends:02x?}");
}
