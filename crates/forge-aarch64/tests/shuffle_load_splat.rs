//! Broadcast a lane straight from memory when the original vector load may narrow.
use forge_aarch64::encode::enc_ld1r;
use forge_codegen::{CodegenContext, Triple};
use forge_ir::parse::parse_module;

fn check(
    size: u8,
    lane: usize,
    flags: &str,
    load_offset: &str,
    same: bool,
    effect: bool,
    escape: bool,
    want: bool,
) {
    let es = 1 << size;
    let other = if same { "" } else { " zero = vconst 0, 0\n" };
    let places = (0..16)
        .map(|i| (lane * es + i % es + if same { 0 } else { 16 }).to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let args = if same { "v, v" } else { "zero, v" };
    let pre = if effect {
        " q = iconst.i64 3\n store q, p\n"
    } else {
        ""
    };
    let post = if escape { " store v, p\n" } else { "" };
    let ir = format!(
        "func @splat(i64) -> v128 export {{\nblock0(p: i64):\n v = load.v128 {flags} p{load_offset}\n{other}{pre} r = shuffle {args}, [{places}]\n{post} return r\n}}"
    );
    let m = parse_module(&ir).unwrap_or_else(|e| panic!("{e}: {ir}"));
    forge_ir::verify::verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().next().unwrap();
    for triple in [
        "aarch64-apple-darwin",
        "aarch64-unknown-linux-gnu",
        "aarch64-pc-windows-msvc",
    ] {
        let isa = forge_aarch64::isa(Triple::parse(triple).unwrap());
        let cf = isa
            .compile_function(&m.decls, f, &mut CodegenContext::default())
            .unwrap();
        let words: Vec<u32> = cf
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        assert_eq!(
            words.iter().any(|w| w & !0x3ff == enc_ld1r(size, 0, 0)),
            want,
            "{triple}: {words:08x?}\n{ir}"
        );
    }
}

#[test]
fn single_use_notrap_shuffle_splats_load_directly() {
    for size in 0..4 {
        for lane in [0, 16 / (1 << size) - 1] {
            for same in [false, true] {
                check(size, lane, "notrap", "", same, false, false, true);
            }
        }
    }
}

#[test]
fn trapping_volatile_shared_and_effect_separated_loads_keep_their_form() {
    check(1, 1, "", "", true, false, false, false);
    check(1, 1, "notrap volatile", "", true, false, false, false);
    check(1, 1, "notrap", "", true, false, true, false);
    check(1, 1, "notrap", "", true, true, false, false);
    check(1, 1, "notrap", "+65536", true, false, false, false);
}
