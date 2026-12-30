mod common;
use common::guards::is_ccmp;
use forge_codegen::{CodegenContext, Triple};
use forge_ir::{parse::parse_module, verify::verify_module};

fn words(ty: &str, body: &str) -> Vec<u32> {
    let source = format!(
        r#"func @test({ty},{ty},{ty},{ty}) -> {ty} export {{
block0(a:{ty}, b:{ty}, c:{ty}, d:{ty}):
  p = bxor a, b
  q = bxor c, d
  x = bor p, q
  {body}
}}"#
    );
    let m = parse_module(&source).unwrap();
    verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().next().unwrap();
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    isa.compile_function(&m.decls, f, &mut CodegenContext::default())
        .unwrap()
        .code
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| u32::from_le_bytes(b))
        .collect()
}

#[test]
fn branch_or_select_on_a_pair_of_differences() {
    for ty in ["i32", "i64"] {
        for body in [
            "brif x, block1, block2\nblock1:\n  return a\nblock2:\n  return c",
            "v = select x, a, c\n  return v",
        ] {
            let code = words(ty, body);
            assert_eq!(code.iter().filter(|&&w| is_ccmp(w)).count(), 1, "{code:x?}");
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            {
                let jit = common::guards::Jit::new(&code);
                let values = [0, 1, 7, 0x80000000, 1 << 32, 1 << 63, u64::MAX];
                let mask = if ty == "i32" {
                    u64::from(u32::MAX)
                } else {
                    u64::MAX
                };
                for a in values {
                    for b in values {
                        for c in values {
                            for d in values {
                                let unequal = ((a ^ b) | (c ^ d)) & mask != 0;
                                let want = if unequal { a } else { c };
                                assert_eq!(jit.call([a, b, c, d]) & mask, want & mask);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn retain_every_bit_for_live_masks() {
    for body in [
        "return x",
        "v = select x, a, x\n  return v",
        "v = select x, p, c\n  return v",
        "one = iconst.i64 1\n  flip = bxor x, one\n  v = select flip, a, c\n  return v",
    ] {
        let code = words("i64", body);
        assert!(code.iter().all(|&w| !is_ccmp(w)), "{code:x?}");
    }
}
