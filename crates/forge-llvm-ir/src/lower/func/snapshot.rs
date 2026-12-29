//! Large first-class aggregates stay in private storage. A load takes a
//! snapshot immediately, and insertvalue copies before modifying a field.
//! These addresses never escape into LLVM pointers, calls or loop-carried
//! phis. Thus one fixed slot per definition suffices even inside a loop.
//! The existing ABI handles indirect parameters and results unchanged.

use super::*;
use crate::lower::ty::{MAX_LEAVES, struct_fields};
use forge_ir::{DataKind, DataReloc, Linkage, MemOpKind};

/// Count without expanding arrays. Charge empty aggregates too so nested
/// arrays of zero-sized values cannot force unbounded scalarization.
fn weight(ty: &Type<'_>, m: &Module<'_>, depth: usize, fuel: &mut usize) -> LResult<usize> {
    if depth > 64 || *fuel == 0 {
        return unsupported(ReasonKind::Type, "aggregate type exceeds traversal budget");
    }
    *fuel -= 1;
    if let Type::Array(len, elem) = ty {
        let n = usize::try_from(*len).unwrap_or(usize::MAX);
        return Ok(n.saturating_mul(weight(elem, m, depth + 1, fuel)?).max(1));
    }
    if let Some((_, fields)) = struct_fields(ty, &m.named_types)? {
        let mut sum = 0usize;
        for field in fields {
            sum = sum.saturating_add(weight(field, m, depth + 1, fuel)?);
            if sum > MAX_LEAVES {
                break;
            }
        }
        return Ok(sum.max(1));
    }
    Ok(1)
}

/// The chained fixups of Mach-O need aligned pointers, and a packed type can
/// have them anywhere. Cuts the image `bytes` into runs, each moved so that
/// its pointers are aligned to 8 bytes, and moves `relocs`, which are in the
/// order of their offsets, along. Returns the bytes to emit, and where each
/// run starts in the image and in these bytes.
fn align_pointers(bytes: &[u8], relocs: &mut [DataReloc]) -> (Vec<u8>, Vec<(i64, i64)>) {
    let pad = relocs.first().map_or(0, |r| (r.offset as usize).wrapping_neg() % 8);
    let mut out = vec![0; pad];
    let mut runs = vec![(0, pad as i64)];
    let mut start = 0;
    for r in relocs {
        let at = r.offset as usize;
        if !(out.len() + at - start).is_multiple_of(8) {
            out.extend_from_slice(&bytes[start..at]);
            out.resize(out.len().next_multiple_of(8), 0);
            runs.push((at as i64, out.len() as i64));
            start = at;
        }
        // (Less than twice the size of a snapshot.)
        r.offset = (out.len() + at - start) as u32;
    }
    out.extend_from_slice(&bytes[start..]);
    (out, runs)
}

impl<'a> Fx<'_, '_, 'a> {
    pub(super) fn large(&self, ty: &Type<'a>) -> LResult<bool> {
        let mut fuel = 16384;
        Ok(weight(ty, self.m, 0, &mut fuel)? > MAX_LEAVES)
    }

    fn snapshot_size(&mut self, ty: &Type<'a>) -> LResult<u32> {
        let size = self.cx.layouts.size_of(ty).map_err(lerr)?;
        if size == 0 || size > 1 << 20 {
            return unsupported(ReasonKind::Type, "aggregate snapshot outside 1 byte..1 MiB");
        }
        Ok(size as u32)
    }

    fn snapshot_slot(&mut self, ty: &Type<'a>) -> LResult<Value> {
        let size = self.snapshot_size(ty)?;
        let align = self.cx.layouts.abi_align_of(ty).map_err(lerr)?;
        if align > 64 || u64::from(self.snapshot_bytes) + u64::from(size) + align > 2 << 20 {
            return unsupported(ReasonKind::Type, "aggregate snapshot frame budget exceeded");
        }
        self.snapshot_bytes += size + align as u32;
        let slot = self.b.func.create_stack_slot(size, align as u32);
        self.slot_sizes.insert(slot, u64::from(size));
        self.cx.stats.stack_slots += 1;
        Ok(self.b.stack_addr(slot, 0))
    }

    fn snapshot(&mut self, ty: &Type<'a>, address: Value) -> LV {
        self.snapshot_in_runs(ty, address, vec![(0, 0)])
    }

    fn snapshot_in_runs(&mut self, ty: &Type<'a>, address: Value, runs: Vec<(i64, i64)>) -> LV {
        let index = self.snapshots.len();
        self.snapshots.push((ty.clone(), runs.into()));
        LV::Snapshot(address, index)
    }

    /// Copies a snapshot of type `ty` to `dst`, each run straight to its place:
    /// only a constant has several, and it overlaps nothing that is written to.
    fn copy_snapshot(&mut self, ty: &Type<'a>, dst: Value, (src, index): (Value, usize)) -> LResult<()> {
        let size = i64::from(self.snapshot_size(ty)?);
        let runs = self.snapshots[index].1.clone();
        for (i, &(from, at)) in runs.iter().enumerate() {
            let end = runs.get(i + 1).map_or(size, |next| next.0);
            let to = self.b.iadd_imm(dst, from);
            let src = self.b.iadd_imm(src, at);
            let len = self.b.iconst(FType::I64, end - from);
            self.b.memop(MemOpKind::Copy, to, src, len);
        }
        Ok(())
    }

    pub(super) fn snapshot_load(&mut self, ty: &Type<'a>, src: Value, volatile: bool) -> LResult<LV> {
        if volatile {
            return unsupported(ReasonKind::Type, "large volatile aggregate load");
        }
        let dst = self.snapshot_slot(ty)?;
        let size = self.snapshot_size(ty)?;
        let len = self.b.iconst(FType::I64, i64::from(size));
        self.b.memop(MemOpKind::Copy, dst, src, len);
        Ok(self.snapshot(ty, dst))
    }

    pub(super) fn snapshot_store(
        &mut self,
        ty: &Type<'a>,
        dst: Value,
        src: (Value, usize),
        volatile: bool,
    ) -> LResult<()> {
        if volatile {
            return unsupported(ReasonKind::Type, "large volatile aggregate store");
        }
        self.copy_snapshot(ty, dst, src)
    }

    pub(super) fn snapshot_constant(&mut self, ty: &Type<'a>, c: &Constant<'a>) -> LResult<LV> {
        let size = self.snapshot_size(ty)?;
        if matches!(c, Constant::ZeroInitializer | Constant::Undef | Constant::Poison | Constant::Null) {
            let dst = self.snapshot_slot(ty)?;
            let zero = self.b.iconst(FType::I8, 0);
            let len = self.b.iconst(FType::I64, i64::from(size));
            self.b.memop(MemOpKind::Set, dst, zero, len);
            return Ok(self.snapshot(ty, dst));
        }
        // Reuse the global initializer layout, including padding and relocations.
        let name = format!("__forge_aggregate.{}", self.cx.out.decls.datas.len());
        if self.cx.out.decls.data_by_name(&name).is_some() || self.cx.out.decls.func_by_name(&name).is_some() {
            return unsupported(ReasonKind::Type, "aggregate constant symbol collision");
        }
        let align = self.cx.layouts.abi_align_of(ty).map_err(lerr)?;
        let Ok(mut align) = u32::try_from(align) else {
            return unsupported(ReasonKind::Type, "alignment above 4 GiB");
        };
        let img = consts::image(&mut self.cx.layouts, GlobalRef::Numbered(u32::MAX), ty, Some(c))?;
        let mut relocs = crate::lower::relocs_of(self.cx, &img)?;
        let (mut bytes, mut runs) = (img.bytes, vec![(0, 0)]);
        if self.cx.target.macho() && !relocs.is_empty() {
            (bytes, runs) = align_pointers(&bytes, &mut relocs);
            align = align.max(8);
        }
        let id = self.cx.out.declare_data(&name, Linkage::Local, DataKind::ReadOnly);
        self.cx.out.decls.define_data(id, align, bytes, relocs);
        // The value stays there, in several runs or less aligned than its type:
        // to put it together would take a stack slot of its size at each use.
        let pad = runs[0].1;
        runs.iter_mut().for_each(|run| run.1 -= pad);
        let addr = self.b.symbol_addr(Symbol::Data(id), pad as i32);
        Ok(self.snapshot_in_runs(ty, addr, runs))
    }

    fn snapshot_member(&mut self, ty: &Type<'a>, indices: &[u32]) -> LResult<(Type<'a>, i64)> {
        let mut current = ty.clone();
        let mut offset = 0;
        for &idx in indices {
            let (next, delta) = if let Type::Array(n, elem) = &current {
                if u64::from(idx) >= *n {
                    return malformed("array index out of range");
                }
                let stride = self.cx.layouts.size_of(elem).map_err(lerr)?;
                (elem.as_ref().clone(), u64::from(idx) * stride)
            } else {
                let Some((packed, fields)) = struct_fields(&current, &self.m.named_types)? else {
                    return malformed("expected aggregate in member path");
                };
                let Some(field) = fields.get(idx as usize) else {
                    return malformed("struct index out of range");
                };
                let off = self.cx.layouts.struct_field_offset(packed, fields, idx as usize).map_err(lerr)?;
                (field.clone(), off)
            };
            offset += delta;
            current = next;
        }
        // The enclosing layout was checked by snapshot_size.
        Ok((current, offset as i64))
    }

    pub(super) fn snapshot_extract(
        &mut self,
        ty: &Type<'a>,
        (src, index): (Value, usize),
        indices: &[u32],
    ) -> LResult<LV> {
        let (field, off) = self.snapshot_member(ty, indices)?;
        let runs = self.snapshots[index].1.clone();
        // The run that has the byte `off`, and where that byte is from `src`.
        let place = |off: i64| {
            let run = runs.partition_point(|run| run.0 <= off) - 1;
            (run, runs[run].1 + off - runs[run].0)
        };
        if self.large(&field)? {
            let end = off + self.cx.layouts.size_of(&field).map_err(lerr)? as i64;
            let (first, start) = place(off);
            let addr = self.b.iadd_imm(src, start);
            let rest = runs[first + 1..].iter().take_while(|run| run.0 < end);
            let part = std::iter::once((0, 0)).chain(rest.map(|run| (run.0 - off, run.1 - start))).collect();
            return Ok(self.snapshot_in_runs(&field, addr, part));
        }
        let scalar = sc_of(&field)?;
        let fields = match scalar {
            Some(sc) => vec![(sc, 0)],
            None => leaves(&mut self.cx.layouts, &field)?,
        };
        let mut values = Vec::with_capacity(fields.len());
        for (sc, delta) in fields {
            let off = off + delta as i64;
            let (run, at) = place(off);
            // (A run starts at a pointer, which no other scalar contains.)
            if runs.get(run + 1).is_some_and(|next| next.0 < off + i64::from(sc.store_bytes())) {
                return unsupported(ReasonKind::Type, "scalar in two parts of an aggregate constant");
            }
            values.push(self.load_sc(sc, src, at, 1, false)?);
        }
        Ok(if scalar.is_some() { LV::S(values[0]) } else { LV::Agg(values.into()) })
    }

    pub(super) fn snapshot_insert(
        &mut self,
        ty: &Type<'a>,
        src: (Value, usize),
        indices: &[u32],
        elem_ty: &Type<'a>,
        elem: &Operand<'a>,
    ) -> LResult<LV> {
        let (field, off) = self.snapshot_member(ty, indices)?;
        if field != *elem_ty {
            return malformed("insertvalue of a mismatched field type");
        }
        let dst = self.snapshot_slot(ty)?;
        self.copy_snapshot(ty, dst, src)?;
        let value = self.operand(elem_ty, elem)?;
        if let LV::Snapshot(address, index) = value {
            let at = self.b.iadd_imm(dst, off);
            self.copy_snapshot(elem_ty, at, (address, index))?;
        } else {
            let values = self.scalars(value)?;
            let fields = leaves(&mut self.cx.layouts, elem_ty)?;
            if values.len() != fields.len() {
                return malformed("insertvalue of a mismatched aggregate");
            }
            for (v, (sc, delta)) in values.into_iter().zip(fields) {
                self.store_sc(sc, v, dst, off + delta as i64, 1, false)?;
            }
        }
        Ok(self.snapshot(ty, dst))
    }
}
