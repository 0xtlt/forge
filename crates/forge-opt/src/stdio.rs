//! Simple output calls for frontends that opt in to hosted C library semantics.

use crate::alias::{Base, decompose};
use crate::devirt::DataReader;
use crate::util::{make_const, use_counts};
use forge_ir::{Function, InstData, Linkage, Module, ModuleDecls, Signature, Symbol, Type, Value};

enum Output {
    Line(Value),
    Character(Value),
    Byte(u8),
}

fn output(d: &ModuleDecls, f: &Function, args: &[Value]) -> Option<Output> {
    let (&fmt, rest) = args.split_first()?;
    let (Base::Sym(Symbol::Data(id)), off) = decompose(f, fmt, 0) else {
        return None;
    };
    let data = DataReader::new(d);
    let read = |len| data.read_plain_bytes(false, id, off, len);
    match rest {
        [s] if f.value_type(*s) == Type::I64 && read(4)? == b"%s\n\0" => Some(Output::Line(*s)),
        [c] if f.value_type(*c) == Type::I32 && read(3)? == b"%c\0" => Some(Output::Character(*c)),
        [] => match *read(2)? {
            [b'%', b'%'] if read(3)?[2] == 0 => Some(Output::Byte(b'%')),
            [c, 0] if c.is_ascii() && c != 0 && c != b'%' => Some(Output::Byte(c)),
            _ => None,
        },
        _ => None,
    }
}

fn available(d: &ModuleDecls, name: &str, sig: &Signature) -> bool {
    d.data_by_name(name).is_none()
        && !d.data_aliases.iter().any(|a| a.name == name)
        && !d.func_aliases.iter().any(|a| a.name == name)
        && d.func_by_name(name).is_none_or(|id| {
            let decl = d.func(id);
            decl.linkage == Linkage::Import
                && decl.wasm_import.is_none()
                && !decl.noreturn
                && decl.sig == *sig
        })
}

/// Replace a few constant formats with the corresponding line or character
/// operation. The caller must allow C builtins. The return conventions differ,
/// so leave calls with any live use (even an error check) intact.
pub fn simplify_c_output(m: &mut Module) {
    let Some(printf) = m.decls.func_by_name("printf") else {
        return;
    };
    let puts = Signature::new(&[Type::I64], &[Type::I32]);
    let putchar = Signature::new(&[Type::I32], &[Type::I32]);
    let mut variadic = puts.clone();
    variadic.variadic_from = Some(1);
    if !available(&m.decls, "printf", &variadic) {
        return;
    }
    let line = available(&m.decls, "puts", &puts);
    let character = available(&m.decls, "putchar", &putchar);
    let mut edits = Vec::new();
    for index in 0..m.bodies.len() {
        let Some(f) = &m.bodies[index] else { continue };
        if f.ptr_32 {
            continue;
        }
        let mut uses = None;
        for &b in &f.layout {
            let block = f.block_insts(b);
            for (pos, &i) in block.iter().enumerate() {
                let InstData::Call { callee, args } = *f.inst(i) else {
                    continue;
                };
                if callee != printf
                    || f.num_results(i) != 1
                    || block
                        .get(pos + 1)
                        .is_some_and(|&next| matches!(f.inst(next), InstData::Invoke { .. }))
                {
                    continue;
                }
                let Some(op) = output(&m.decls, f, f.list(args)) else {
                    continue;
                };
                let result = f.first_result(i);
                if f.resolve(result) == result
                    && f.value_type(result) == Type::I32
                    && uses.get_or_insert_with(|| use_counts(f))[result.index()] == 0
                {
                    edits.push((b, pos, i, op));
                }
            }
        }
        // Insert literals back to front to preserve instruction positions.
        for (b, pos, i, op) in edits.drain(..).rev() {
            let callee = match op {
                Output::Line(_) if line => m.declare_func("puts", puts.clone(), Linkage::Import),
                Output::Character(_) | Output::Byte(_) if character => {
                    m.declare_func("putchar", putchar.clone(), Linkage::Import)
                }
                _ => continue,
            };
            let f = m.bodies[index].as_mut().unwrap();
            let arg = match op {
                Output::Line(v) | Output::Character(v) => v,
                Output::Byte(c) => {
                    let (inst, value) = make_const(f, Type::I32, u128::from(c)).unwrap();
                    f.blocks[b.index()].insts.insert(pos, inst);
                    value
                }
            };
            let args = f.make_list(&[arg]);
            *f.inst_mut(i) = InstData::Call { callee, args };
        }
    }
}
