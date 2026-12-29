//! An input pointer can be read on entry and lose that guarantee later.
use forge_ir::{parse::parse_module, print::module_to_string, sidecar, verify::verify_module};
use forge_opt::{OptLevel, PassCtx, run_passes};

const SAMPLE: &str = r#"
decl @release(i64) import
func @choose(i64, i8) -> i64 export {
  entry_deref_args 0 24
block0(p: i64, long: i8):
  brif long, block1, block2
block1:
  length = load.i64 aligned p+8
  jump block3(length)
block2:
  value = iconst.i64 2
  jump block3(value)
block3(len: i64):
  return len
}
"#;

fn expect(src: &str, branchless: bool) {
    for arm in [true, false] {
        let mut m = parse_module(src).unwrap();
        m.decls.aarch64 = arm;
        m.decls.x86_64 = !arm;
        verify_module(&m).unwrap();
        let data = sidecar::encode_wire_module(&m).unwrap();
        let mut restored = sidecar::decode_wire_module(&data).unwrap();
        verify_module(&restored).unwrap();
        let text = module_to_string(&restored);
        assert!(text.contains("entry_deref_args 0 24"), "{text}");
        let id = restored.decls.func_by_name("choose").unwrap();
        let cx = PassCtx {
            decls: &restored.decls,
            level: OptLevel::O2,
            attrs: None,
        };
        let f = restored.bodies[id.index()].as_mut().unwrap();
        run_passes(&["compact", "ifconv"], f, &cx);
        verify_module(&restored).unwrap();
        let text = module_to_string(&restored);
        assert_eq!(text.contains("select "), branchless, "{text}");
    }
}

#[test]
fn conditional_read_before_any_barrier() {
    expect(SAMPLE, true);
    expect(&SAMPLE.replace("p+8", "p+16"), true);
    expect(
        &SAMPLE.replace("brif long", "jump block4\nblock4:\n  brif long"),
        true,
    );
}

#[test]
fn preserve_bounds_invalidation_and_alignment() {
    for s in [
        SAMPLE.replace("p+8", "p+24"),
        SAMPLE.replace("p+8", "p+12"),
        SAMPLE.replace("p+8", "p-8"),
        SAMPLE.replace("load.i64 aligned", "load.i64 volatile"),
        SAMPLE.replace("  brif long", "  call @release(p)\n  brif long"),
        SAMPLE.replace("  brif long", "  fence acquire\n  brif long"),
        SAMPLE.replace("  brif long", "  a = atomic_load.i64 acquire p\n  brif long"),
        SAMPLE.replace(
            "  brif long",
            "  brif long, block4, block5\nblock4:\n  call @release(p)\n  jump block5\nblock5:\n  brif long",
        ),
    ] {
        expect(&s, false);
    }
}

#[test]
fn out_of_range_entry_facts_are_rejected() {
    for bound in ["2 24", "0 0", "1 8"] {
        let text = SAMPLE.replace("0 24", bound);
        assert!(verify_module(&parse_module(&text).unwrap()).is_err());
    }
}

#[test]
fn private_returns_still_observe_call_barriers() {
    let returning = SAMPLE
        .replace("jump block3(length)", "return length")
        .replace(
            "jump block3(value)\nblock3(len: i64):\n  return len",
            "return value",
        );
    expect(&returning, true);
    for effect in ["call @release(p)", "fence acquire"] {
        expect(
            &returning.replace("  brif long", &format!("  {effect}\n  brif long")),
            false,
        );
    }
    expect(&returning.replace("p+8", "p+24"), false);
}

#[test]
fn byte_readability_does_not_imply_natural_alignment() {
    for arm in [true, false] {
        let source = SAMPLE.replace("entry_deref_args", "entry_read_args");
        let mut m = parse_module(&source).unwrap();
        m.decls.aarch64 = arm;
        m.decls.x86_64 = !arm;
        verify_module(&m).unwrap();
        let data = sidecar::encode_wire_module(&m).unwrap();
        let mut restored = sidecar::decode_wire_module(&data).unwrap();
        verify_module(&restored).unwrap();
        let text = module_to_string(&restored);
        assert!(text.contains("entry_read_args 0 24"), "{text}");
        assert!(!text.contains("entry_deref_args"), "{text}");
        let id = restored.decls.func_by_name("choose").unwrap();
        let cx = PassCtx {
            decls: &restored.decls,
            level: OptLevel::O2,
            attrs: None,
        };
        let f = restored.bodies[id.index()].as_mut().unwrap();
        run_passes(&["compact", "ifconv"], f, &cx);
        verify_module(&restored).unwrap();
        let text = module_to_string(&restored);
        assert!(!text.contains("select "), "{text}");
        assert!(text.contains("entry_read_args 0 24"), "{text}");
        for bound in ["2 24", "0 0", "1 8"] {
            let text = source.replace("0 24", bound);
            assert!(verify_module(&parse_module(&text).unwrap()).is_err());
        }
    }
}
