use forge_ir::{
    DataKind, DataReloc, InstData, Linkage, Module, Signature, Symbol, Type, parse::parse_module,
    verify::verify_module,
};

fn example() -> Module {
    let mut m = parse_module(
        r#"
data @formats local rodata align 1 = "x%s\0a\00%c\00\0a\00%s\00%%\00"
decl @printf(i64) -> i32 import
func @write(i64,i32) -> i32 export {
block0(s:i64, ch:i32):
  base = symbol_addr @formats
  one = iconst.i64 1
  line = iadd base, one
  w1 = call @printf(line, s)
  five = iconst.i64 5
  c = iadd base, five
  w2 = call @printf(c, ch)
  eight = iconst.i64 8
  nl = iadd base, eight
  w3 = call @printf(nl)
  ten = iconst.i64 10
  text = iadd base, ten
  w4 = call @printf(text, s)
  w5 = call @printf(base, s)
  w6 = call @printf(s)
  result = call @printf(line, s)
  return result
}
"#,
    )
    .unwrap();
    let printf = m.decls.func_by_name("printf").unwrap();
    m.decls.funcs[printf.index()].sig.variadic_from = Some(1);
    verify_module(&m).unwrap();
    m
}

fn calls(m: &mut Module) -> Vec<String> {
    forge_opt::simplify_c_output(m);
    verify_module(m).unwrap();
    m.bodies
        .iter()
        .flatten()
        .flat_map(|f| {
            f.layout_insts().filter_map(|(_, inst)| {
                if let InstData::Call { callee, .. } = *f.inst(inst) {
                    Some(m.decls.func(callee).name.clone())
                } else {
                    None
                }
            })
        })
        .collect()
}

#[test]
fn unused_line_and_character_output() {
    let mut m = example();
    let expected = [
        "puts", "putchar", "putchar", "printf", "printf", "printf", "printf",
    ];
    assert_eq!(calls(&mut m), expected);
    assert_eq!(calls(&mut m), expected);
}

#[test]
fn unknown_formats_and_incompatible_imports() {
    for case in 0..7 {
        let mut m = example();
        match case {
            0 => m.decls.datas[0].kind = DataKind::Writable,
            1 => m.decls.datas[0].linkage = Linkage::Weak,
            2 => {
                m.declare_func(
                    "puts",
                    Signature::new(&[Type::I32], &[Type::I32]),
                    Linkage::Import,
                );
                m.declare_data("putchar", Linkage::Import, DataKind::Writable);
            }
            3 => m.decls.datas[0].bytes.fill(b'%'),
            4 => {
                let target = Symbol::Func(m.decls.func_by_name("printf").unwrap());
                m.decls.datas[0].relocs.push(DataReloc {
                    offset: 2,
                    target,
                    addend: 0,
                    rel32: false,
                });
            }
            5 => m.decls.funcs[0].linkage = Linkage::WeakImport,
            _ => m.decls.funcs[0].noreturn = true,
        }
        assert_eq!(calls(&mut m), ["printf"; 7]);
    }
}
