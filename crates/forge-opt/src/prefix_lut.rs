//! Fold repeated searches of immutable data into a small direct lookup
//! for keys that fit in a byte. Larger keys keep the original search.
//! Only traces that reach a return through integer operations and reads of
//! known, non-interposable constants qualify.
use crate::{devirt, fold, util};
use forge_ir::*;

// The table costs 256 bytes plus a range check on the fallback path.
// Require every entry to bypass a substantial chain of constant reads.
const MIN_LOADS: usize = 8;

#[derive(Clone, Copy)]
enum Val {
    Bits(u128),
    Address(DataId, i64),
}

impl Val {
    fn bits(self) -> Option<u128> {
        if let Self::Bits(n) = self { Some(n) } else { None }
    }
}

fn evaluate(f: &Function, decls: &ModuleDecls, key: Value, input: u8, values: &mut [Option<Val>]) -> Option<u8> {
    use Val::*;
    values.fill(None);
    values[key.index()] = Some(Bits(input.into()));
    let mut b = f.entry_block()?;
    let mut loads = 0;
    let mut budget = 384usize;
    for _ in 0..f.layout.len() {
        for &i in f.block_insts(b) {
            budget = budget.checked_sub(1)?;
            let get = |v: Value| values[f.resolve(v).index()];
            let bits = |v| get(v)?.bits();
            let d = *f.inst(i);
            let edge = match d {
                InstData::Jump { dest } => Some(dest),
                InstData::Brif { cond, then_dest, else_dest } => Some(if bits(cond)? != 0 { then_dest } else { else_dest }),
                InstData::Return { args } if loads >= MIN_LOADS => return u8::try_from(bits(*f.list(args).first()?)?).ok(),
                _ => None,
            };
            if let Some(bc) = edge {
                // Only walk forward edges. Values then have a single dynamic
                // definition, including a key loaded in the entry block.
                if bc.block.index() <= b.index() {
                    return None;
                }
                b = bc.block;
                let args: smallvec::SmallVec<[_; 4]> = f.list(bc.args).iter().map(|&v| get(v)).collect();
                for (&p, a) in f.block_params(b).iter().zip(args) {
                    values[p.index()] = a;
                }
                break;
            }
            if f.num_results(i) != 1 {
                return None;
            }
            let r = f.first_result(i);
            let ty = f.value_type(r);
            if !ty.is_int() || ty.bits() > 64 {
                return None;
            }
            let value = match d {
                InstData::Iconst { .. } => Bits(util::inst_const_bits(&d)?.1),
                InstData::SymbolAddr { sym: Symbol::Data(id), offset } => Address(id, offset.into()),
                InstData::Unary { op: UnaryOp::NonNull, arg, .. } => get(arg)?,
                InstData::Unary { op, arg, .. } => Bits(fold::unary(op, f.value_type(arg), ty, bits(arg)?)?),
                InstData::Binary { op, args: [a, b] } if d.is_pure() => match (get(a)?, get(b)?) {
                    (Bits(x), Bits(y)) => Bits(fold::binary(op, ty, x, y)?),
                    (Address(id, off), Bits(n)) | (Bits(n), Address(id, off)) if op == BinaryOp::Iadd => {
                        Address(id, off.checked_add(n as i64)?)
                    }
                    _ => return None,
                },
                InstData::Icmp { cc, args: [a, b] } => Bits(fold::icmp(cc, f.value_type(a), bits(a)?, bits(b)?) as u128),
                InstData::Select { cond, args: [a, b] } => get(if bits(cond)? != 0 { a } else { b })?,
                InstData::Load { flags, addr, offset, .. } if !flags.contains(MemFlags::VOLATILE) => {
                    if r == key {
                        Bits(input.into())
                    } else {
                        let Address(id, off) = get(addr)? else { return None };
                        if !decls.datas.get(id.index())?.relocs.is_empty() {
                            return None;
                        }
                        let off = off.checked_add(offset.into())?;
                        let devirt::Slot::Bits(n) = devirt::DataReader::new(decls).read_slot(f.ptr_32, id, off, ty)? else { return None };
                        loads += 1;
                        Bits(n)
                    }
                }
                _ => return None,
            };
            values[r.index()] = Some(value);
        }
    }
    None
}

fn plan(f: &Function, decls: &ModuleDecls) -> Option<(Value, Option<usize>, Vec<u8>)> {
    if f.ptr_32
        || crate::capped(crate::OptLevel::O3, f) != crate::OptLevel::O3
        || f.pgo_entry_count.is_some()
        || f.sig.params.len() != 1
        || f.sig.returns.len() != 1
        || f.sig.returns[0].ty != Type::I8
        // Cap work per candidate, including the per-input value resets.
        || f.insts.len() > 512
        || f.insts.len() < 32
        || f.values.len() > 1024
        || f.pool.len() > 2048
        || f.sig.variadic_from.is_some()
        || f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Load { .. })).nth(MIN_LOADS - 1).is_none()
        || f.sig.params[0].purpose != ArgPurpose::Normal
    {
        return None;
    }
    let entry = f.entry_block()?;
    let &[arg] = f.block_params(entry) else { return None };
    let mut key = arg;
    let mut keep = None;
    for (pos, &i) in f.block_insts(entry).iter().enumerate() {
        if let InstData::Load { addr, .. } = *f.inst(i)
            && addr == arg
        {
            key = f.first_result(i);
            keep = Some(pos);
            break;
        }
    }
    if !matches!(f.value_type(key), Type::I16 | Type::I32 | Type::I64) {
        return None;
    }
    let mut values = vec![None; f.values.len()];
    let bytes = (0..=u8::MAX).map(|n| evaluate(f, decls, key, n, &mut values)).collect::<Option<Vec<_>>>()?;
    Some((key, keep, bytes))
}

pub(super) fn run(module: &mut Module) {
    for f in module.bodies.iter_mut().flatten() {
        let Some((key, keep, bytes)) = plan(f, &module.decls) else { continue };
        let id = crate::switch_lut::define_lut_data(&mut module.decls, 1, bytes, vec![]);
        let entry = f.entry_block().unwrap();
        let slow = f.append_block();
        let fast = f.append_block();
        // The key load addresses the argument directly. All other operations
        // before it have also been proven safe to skip on the fast path.
        let mut original = std::mem::take(&mut f.blocks[entry.index()].insts);
        if let Some(pos) = keep {
            f.append_inst(entry, original.remove(pos));
        }
        f.blocks[slow.index()].insts = original;
        let ty = module.decls.ptr_ty();
        let key_ty = f.value_type(key);
        let emit = |f: &mut Function, b, d, ty| {
            let (i, v) = util::make1(f, d, ty);
            f.append_inst(b, i);
            v
        };
        let limit = emit(f, entry, InstData::Iconst { ty: key_ty, imm: 256 }, key_ty);
        let cond = emit(f, entry, InstData::Icmp { cc: IntCC::Ult, args: [key, limit] }, Type::I8);
        let then_dest = f.block_call(fast, &[]);
        let else_dest = f.block_call(slow, &[]);
        let guard = f.make_inst(InstData::Brif { cond, then_dest, else_dest }, &[]);
        f.append_inst(entry, guard);
        let base = emit(f, fast, InstData::SymbolAddr { sym: Symbol::Data(id), offset: 0 }, ty);
        let idx = if key_ty == ty { key } else { emit(f, fast, InstData::Unary { op: UnaryOp::Uext, arg: key, ty }, ty) };
        let addr = emit(f, fast, InstData::Binary { op: BinaryOp::Iadd, args: [base, idx] }, ty);
        let flags = MemFlags::NOTRAP.with(MemFlags::READONLY).with(MemFlags::ALIGNED);
        let v = emit(f, fast, InstData::Load { flags, ty: Type::I8, addr, offset: 0 }, Type::I8);
        let args = f.make_list(&[v]);
        let ret = f.make_inst(InstData::Return { args }, &[]);
        f.append_inst(fast, ret);
        f.emit_order.clear();
        crate::layout::layout(f, Some(&module.decls));
        crate::compact::compact(f);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Val as Input};
    use forge_ir::{parse::parse_module, verify::verify_module};

    // Eight dependent reads with a dynamic key. Each lookup wraps at 16.
    fn source(by_ref: bool) -> String {
        let mut src = String::from("data @map local rodata align 1 = \"f65a94ed018372bc\"\n");
        if by_ref {
            src += "func @lookup(i64) -> i8 export {\nblock0(p: i64):\n  key = load.i32 p\n";
        } else {
            src += "func @lookup(i32) -> i8 export {\nblock0(key: i32):\n";
        }
        src += "  table = symbol_addr @map\n  mask = iconst.i64 15\n  x0 = uext.i64 key\n";
        for i in 0..8 {
            src += &format!("  n{i} = band x{i}, mask\n  p{i} = iadd table, n{i}\n  b{i} = load.i8 p{i}\n  x{} = uext.i64 b{i}\n", i + 1);
        }
        src += "  k = iconst.i32 100\n  test = icmp ult key, k\n  brif test, block1(b7), block1(b6)\nblock1(y: i8):\n  return y\n}\n";
        if by_ref {
            src += "func @driver(i32) -> i8 export {\n  ss0 = slot 4 align 4\nblock0(x: i32):\n  a = stack_addr ss0\n  store x, a\n  r = call @lookup(a)\n  return r\n}\n";
        }
        src
    }

    fn example(by_ref: bool) -> Module {
        let m = parse_module(&source(by_ref)).unwrap();
        verify_module(&m).unwrap();
        m
    }

    #[test]
    fn small_key_table_and_original_search_agree() {
        for by_ref in [false, true] {
            let orig = example(by_ref);
            let mut opt = orig.clone();
            run(&mut opt);
            verify_module(&opt).unwrap();
            assert_eq!(opt.decls.datas.len(), 2);
            let mut before = Interpreter::new(&orig);
            let mut after = Interpreter::new(&opt);
            let name = if by_ref { "driver" } else { "lookup" };
            for key in (0..=256).chain([257, 1024, i32::MAX, -1]) {
                let args = [Input::i32(key)];
                assert_eq!(before.call(name, &args).unwrap(), after.call(name, &args).unwrap(), "key={key}");
            }
        }
    }

    #[test]
    fn keeps_an_indirect_key_read_once_and_rejects_a_volatile_key() {
        for volatile in [false, true] {
            let mut m = example(true);
            let f = m.bodies[0].as_mut().unwrap();
            let entry = f.entry_block().unwrap();
            let key_load = f.block_insts(entry)[0];
            if volatile {
                let InstData::Load { flags, .. } = f.inst_mut(key_load) else { unreachable!() };
                *flags = MemFlags::VOLATILE;
            }
            // An unrelated constant can precede the key in the entry block.
            f.blocks[entry.index()].insts.swap(0, 1);
            verify_module(&m).unwrap();
            run(&mut m);
            verify_module(&m).unwrap();
            assert_eq!(m.decls.datas.len(), if volatile { 1 } else { 2 });
            let f = m.bodies[0].as_ref().unwrap();
            let p = f.block_params(f.entry_block().unwrap())[0];
            assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Load { addr, .. } if addr == p)).count(), 1);
        }
    }

    #[test]
    fn rejects_a_side_effect_or_an_unknown_read_even_on_just_one_trace() {
        for (effect, allowed) in [("", true), ("store key, p", false), ("another = load.i32 p+4", false)] {
            // Only 255 reaches the extra instruction. The whole table must be rejected.
            let src = source(true).replace("  table = symbol_addr @map", &format!(
                "  last = iconst.i32 255\n  end = icmp eq key, last\n  brif end, block2, block3\nblock2:\n  {effect}\n  jump block3\nblock3:\n  table = symbol_addr @map"
            ));
            let mut m = parse_module(&src).unwrap();
            verify_module(&m).unwrap();
            run(&mut m);
            verify_module(&m).unwrap();
            assert_eq!(m.decls.datas.len(), if allowed { 2 } else { 1 }, "{effect}");
        }
    }

    #[test]
    fn a_wide_key_uses_the_original_search_without_truncating_the_guard() {
        let src = source(false).replace("i32", "i64").replace("uext.i64 key", "iconst.i64 0")
            .replace("iconst.i64 100", "iconst.i64 256");
        let orig = parse_module(&src).unwrap();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        run(&mut opt);
        verify_module(&opt).unwrap();
        assert_eq!(opt.decls.datas.len(), 2);
        let mut before = Interpreter::new(&orig);
        let mut after = Interpreter::new(&opt);
        let small = before.call("lookup", &[Input::u64(0)]).unwrap();
        for key in [256, 1 << 32, 1 << 63, u64::MAX] {
            let args = [Input::u64(key)];
            let want = before.call("lookup", &args).unwrap();
            assert_ne!(want, small);
            assert_eq!(after.call("lookup", &args).unwrap(), want, "key={key}");
        }
    }

    #[test]
    fn respects_function_optimization_limits_and_profile_data() {
        let mut m = example(false);
        let f = m.bodies[0].as_mut().unwrap();
        f.opt_cap = 2;
        assert!(plan(f, &m.decls).is_none());
        f.opt_cap = 0;
        f.opt_size = OptSize::Size;
        assert!(plan(f, &m.decls).is_none());
        f.opt_size = OptSize::None;
        f.pgo_entry_count = Some(42);
        assert!(plan(f, &m.decls).is_none());
    }

    #[test]
    fn rejects_mutable_interposable_relocated_volatile_and_out_of_bounds_reads() {
        for mode in 0..6 {
            let mut m = example(false);
            let data = &mut m.decls.datas[0];
            match mode {
                0 => data.kind = DataKind::Writable,
                1 => data.linkage = Linkage::Weak,
                2 => data.linkage = Linkage::Export,
                3 => data.bytes.truncate(15),
                4 => data.relocs.push(DataReloc { offset: 0, target: Symbol::Data(DataId(0)), addend: 0, rel32: false }),
                _ => {
                    let f = m.bodies[0].as_mut().unwrap();
                    for d in &mut f.insts {
                        if let InstData::Load { flags, .. } = d {
                            *flags = MemFlags::VOLATILE;
                            break;
                        }
                    }
                }
            }
            run(&mut m);
            assert_eq!(m.decls.datas.len(), 1, "mode={mode}");
        }
    }
}
