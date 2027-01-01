//! Avoid a wide reload spanning several narrow stores just before a
//! stack copy. On x86 this pattern can stall until the stores retire.
//! Both aggregates may escape after the copy, so keep the original
//! initialization and write its SSA values to the destination as well.

use crate::{OptLevel, PassCtx};
use forge_ir::*;
use smallvec::SmallVec;

type Fields = SmallVec<[(Value, i32); 10]>;

fn slot(f: &Function, addr: Value, size: u32) -> Option<StackSlot> {
    let &InstData::StackAddr { slot, offset } = f.value_inst_data(addr)? else { return None };
    (u32::try_from(offset).ok()?.checked_add(size)? <= f.slots[slot.index()].size).then_some(slot)
}

fn fields(f: &Function, before: &[Inst], [dst, src, count]: [Value; 3]) -> Option<Fields> {
    let n = u32::try_from(f.iconst_value(count)?).ok()?;
    if !(16..=128).contains(&n) || !n.is_multiple_of(8) || slot(f, dst, n)? == slot(f, src, n)? {
        return None;
    }
    // A fully covered range with a fragmented word. Limit the stores
    // to the cost of the inline vector copy, including its scalar tail.
    let budget = 2 * n.div_ceil(16);
    let mut end = n;
    let mut fields = Fields::new();
    let mut fragmented = false;
    for &i in before.iter().rev().take(16) {
        let (value, offset) = match *f.inst(i) {
            InstData::Iconst { .. } => continue,
            InstData::Store { addr, value, offset, flags } if addr == src && !flags.contains(MemFlags::VOLATILE) => (value, offset),
            _ => return None,
        };
        let width = f.value_type(value).bytes();
        if width > 16 || end.checked_sub(width)? != u32::try_from(offset).ok()?
            || fields.len() >= budget as usize || fields.len() == fields.inline_size()
        {
            return None;
        }
        fragmented |= width < 8;
        fields.push((value, offset));
        end -= width;
        if end == 0 {
            return fragmented.then_some(fields);
        }
    }
    None
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if cx.level != OptLevel::O3 || !cx.decls.x86_64 || f.opt_size.level() != 0 || f.slots.len() < 2 {
        return false;
    }
    let mut changed = false;
    for pos in 0..f.layout.len() {
        let b = f.layout[pos];
        if f.blocks[b.index()].cold {
            continue;
        }
        let mut start = 0;
        let mut result = Vec::new();
        for j in 0..f.block_insts(b).len() {
            let i = f.block_insts(b)[j];
            let InstData::MemOp { kind: MemOpKind::Copy, args } = *f.inst(i) else { continue };
            let Some(values) = fields(f, &f.block_insts(b)[..j], args) else { continue };
            result.extend_from_slice(&f.block_insts(b)[start..j]);
            // Copy at the original point. In particular, never transfer
            // an alignment promise from the source to the destination.
            for (value, offset) in values.into_iter().rev() {
                let st = f.make_inst(InstData::Store { addr: args[0], offset, value, flags: MemFlags::default() }, &[]);
                f.copy_loc(i, st);
                result.push(st);
            }
            start = j + 1;
        }
        if start != 0 {
            result.extend_from_slice(&f.block_insts(b)[start..]);
            f.blocks[b.index()].insts = result;
            changed = true;
        }
    }
    if changed {
        crate::dce::dce(f);
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_ir::{parse::parse_module, verify::verify_module};
    use forge_interp::{Val, check_refines, run_outcome};

    const SOURCE: &str = r#"
func @copy(i32, i32, i64) -> i64 export {
  ss0 = slot 24 align 16
  ss1 = slot 32 align 8
block0(a: i32, b: i32, c: i64):
  src = stack_addr ss0
  dst = stack_addr ss1+1
  store aligned a, src
  store aligned b, src+4
  store aligned c, src+8
  store aligned c, src+16
  n = iconst.i64 24
  memcpy dst, src, n
  first = load.i64 dst
  tail = load.i64 dst+16
  old = load.i64 src+8
  x = iadd first, tail
  y = isub x, old
  return y
}
"#;

    #[test]
    fn forward_without_consuming_the_source_or_its_alignment() {
        let mut m = parse_module(SOURCE).unwrap();
        m.decls.x86_64 = true;
        verify_module(&m).unwrap();
        let before = m.clone();
        let id = m.decls.func_by_name("copy").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert!(run(f, &cx));
        assert!(!run(f, &cx));
        let stores: Vec<_> = f.layout_insts().filter_map(|(_, i)| match *f.inst(i) {
            InstData::Store { flags, .. } => Some(flags),
            InstData::MemOp { .. } => panic!("copy remained"),
            _ => None,
        }).collect();
        assert_eq!(stores.len(), 8);
        assert!(stores[4..].iter().all(|flags| !flags.contains(MemFlags::ALIGNED)));
        verify_module(&m).unwrap();
        for a in [0, -1, 123, i32::MIN] {
            let args = [Val::i32(a), Val::i32(!a), Val::i64(12054)];
            check_refines(&run_outcome(&before, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
        }
    }

    #[test]
    fn reject_overlap_gaps_escapes_volatile_and_unknown_size() {
        for (old, new) in [
            ("ss1+1", "ss0"),
            ("ss1+1", "ss1+9"),
            ("src+4", "src+5"),
            ("src+4", "src+3"),
            ("store aligned a", "store volatile a"),
            ("store aligned c, src+8", "store c, dst\n  store c, src+8"),
            ("memcpy dst, src, n", "memcpy dst, src, c"),
            ("memcpy", "memmove"),
        ] {
            let mut m = parse_module(&SOURCE.replace(old, new)).unwrap();
            m.decls.x86_64 = true;
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            assert!(!run(m.bodies[0].as_mut().unwrap(), &cx), "{new}");
        }
    }
}
