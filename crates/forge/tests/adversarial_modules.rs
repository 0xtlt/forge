//! Corrupted `forge-lto 4` payloads that still decode and verify must
//! compile to an object or fail with an error, on every backend and object
//! format, without panicking: the writers trust what the decoders and the
//! verifier let through (data relocation slots, alignments, symbol ids).

use std::panic::{AssertUnwindSafe, catch_unwind};

use forge::ir::{parse::parse_module, sidecar, verify::verify_module};

const SAMPLE: &str = r#"
decl @ext(i64) -> i64 import
data @tbl local rodata align 8 = "\00\00\00\00\00\00\00\00abcdefgh" reloc 0 @ext+4
data @buf local data align 16 = "0123456789abcdef"
func @sum(i64, i64) -> i64 export {
  ss0 = slot 4096 align 64
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  store v0, v2+8
  v3 = symbol_addr @tbl
  v4 = load.i64 v3+8
  v5 = call @ext(v4)
  v6 = iadd v5, v1
  switch v6, block1 [0: block2, 7: block1]
block1:
  return v6
block2: cold
  trap 3
}
"#;

fn next(state: &mut u64) -> u64 {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    state.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

#[test]
fn decoded_modules_compile_or_fail_cleanly() {
    let m = parse_module(SAMPLE).unwrap();
    let wire = sidecar::encode_wire_module(&m).unwrap();
    let triples = ["aarch64-apple-darwin", "x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc", "aarch64-unknown-linux-gnu"];
    let mut state = 0x0bad_5eed_u64;
    let (mut decoded, mut compiled) = (0, 0);
    let scale: usize = std::env::var("FORGE_FUZZ_SCALE").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    for _ in 0..3000 * scale {
        let mut input = wire.clone();
        for _ in 0..1 + next(&mut state) % 3 {
            let at = (next(&mut state) % input.len() as u64) as usize;
            let byte = next(&mut state) as u8;
            input[at] = match byte % 4 {
                0 => input[at] ^ (1 << (byte >> 5)),
                1 => 0xff,
                2 => 0,
                _ => byte,
            };
        }
        let Ok(module) = sidecar::decode_wire_module(&input) else { continue };
        decoded += 1;
        if verify_module(&module).is_err() {
            continue;
        }
        let text = forge::ir::print::module_to_string(&module);
        for (k, triple) in triples.into_iter().enumerate() {
            let opt_level = if k % 2 == 0 { forge::OptLevel::O0 } else { forge::OptLevel::O2 };
            let opts = forge::CompileOptions { triple: triple.into(), opt_level, verify: true, threads: 1, ..Default::default() };
            let module = module.clone();
            let r = catch_unwind(AssertUnwindSafe(|| forge::compile_module(module, &opts)));
            match r {
                Ok(Ok(_)) => compiled += 1,
                Ok(Err(_)) => {}
                Err(_) => panic!("{triple} {opt_level:?}: compiling a decoded module panicked:\n{text}\npayload {input:02x?}"),
            }
        }
    }
    assert!(decoded > 0 && compiled > 0, "{decoded} decoded, {compiled} compiled");
}
