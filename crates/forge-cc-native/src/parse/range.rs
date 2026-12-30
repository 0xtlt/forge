//! GNU array ranges can select whole records, fields inside records, or
//! several dimensions. Work with offsets into the first selected element.
//! Parsing an expression anew at each destination would repeat side effects.
use super::*;

#[derive(Default)]
pub(super) struct Ranges {
    // Depth just below the array, number of elements and byte stride.
    dims: SmallVec<[(usize, u32, u32); 1]>,
    last: u32,
}

impl Ranges {
    pub(super) fn add(&mut self, depth: usize, delta: u32, stride: u32, limit: u32) -> Res<()> {
        if delta == 0 {
            return Ok(());
        }
        let n = delta + 1;
        self.last = (self.last + 1)
            .checked_mul(n)
            .map(|v| v - 1)
            .filter(|&v| v <= limit)
            .ok_or("too many initializers in range")?;
        self.dims.push((depth, n, stride));
        Ok(())
    }

    // Only the enclosing ranges change an object's address. An array
    // inside a union does not introduce a new union at each index.
    fn offset(&self, mut i: u32, depth: usize) -> u32 {
        let mut offset = 0;
        for &(d, count, stride) in self.dims.iter().rev() {
            if d <= depth {
                offset += (i % count) * stride;
            }
            i /= count;
        }
        offset
    }

    pub(super) fn select(
        &self,
        ts: &Types,
        path: &InitPath,
        field: Field,
        active: &mut Map<(Ty, u32), u32>,
    ) -> Selections {
        let mut spans = SmallVec::<[Span; 1]>::new();
        // Keep a single interval for large contiguous initializers, such
        // as a jump table with hundreds of thousands of entries.
        let linear = matches!(&self.dims[..], [(depth, _, stride)]
            if *depth == path.len() && *stride == ts.size(field.ty) && field.bits.is_none());
        let last = if linear { 0 } else { self.last };
        for i in 0..=last {
            let mut selected = field;
            selected.offset += self.offset(i, path.len());
            let mut end =
                selected.offset + field.bits.map_or_else(|| ts.size(field.ty), Bits::bytes);
            if linear {
                end += self.last * ts.size(field.ty);
            }
            let mut switched = false;
            for (depth, &(parent, base, next)) in path.iter().enumerate() {
                if !ts.record(parent).is_some_and(|r| r.union) {
                    continue;
                }
                let start = base + self.offset(i, depth);
                if active
                    .insert((parent, start), next)
                    .is_some_and(|old| old != next)
                    && !switched
                {
                    // Switching members replaces the entire union, even if
                    // the designator ends at a bit or byte.
                    switched = true;
                    selected = Field {
                        align: ts.align(parent),
                        ty: parent,
                        offset: start,
                        bits: None,
                    };
                    end = start + ts.size(parent);
                }
            }
            if spans.last().is_none_or(|s| s.end <= selected.offset) {
                spans.push(Span {
                    field: selected,
                    end,
                    reset: false,
                });
            }
        }
        Selections(spans)
    }

    pub(super) fn expand(
        &self,
        ts: &Types,
        path: &mut InitPath,
        field: Field,
        entries: (&mut Vec<Init>, usize),
        active: &mut Map<(Ty, u32), u32>,
        limit: &mut u32,
    ) -> Res<()> {
        if self.last == 0 {
            return Ok(());
        }
        let (v, mark) = entries;
        let items = v.len() - mark;
        let extra = (items.max(1) as u32)
            .checked_mul(self.last)
            .ok_or("too many initializers in range")?;
        *limit = limit
            .checked_sub(extra)
            .ok_or("too many initializers in range")?;
        if ts.aggregate(field.ty) {
            let end = field.offset + ts.size(field.ty);
            let unions: Vec<_> = active
                .iter()
                .filter_map(|(&(ty, off), &member)| {
                    (field.offset..end)
                        .contains(&off)
                        .then_some((ty, off, member))
                })
                .collect();
            for (ty, off, member) in unions {
                for i in 1..=self.last {
                    active.insert((ty, off + self.offset(i, path.len())), member);
                }
            }
        }
        // Keep copies of one expression consecutive. The automatic
        // initializer emitter evaluates each such run exactly once.
        if items == 1 {
            let item = v[mark];
            for i in 1..=self.last {
                v.push(Init {
                    off: item.off + self.offset(i, path.len()),
                    ..item
                });
            }
        } else if items > 1 {
            let template = v.split_off(mark);
            for item in template {
                for i in 0..=self.last {
                    v.push(Init {
                        off: item.off + self.offset(i, path.len()),
                        ..item
                    });
                }
            }
        }
        // Subsequent positional initializers resume at the last selection.
        for (depth, (_, start, _)) in path.iter_mut().enumerate() {
            *start += self.offset(self.last, depth);
        }
        Ok(())
    }
}

struct Span {
    field: Field,
    end: u32,
    reset: bool,
}

pub(super) struct Selections(SmallVec<[Span; 1]>);

impl Selections {
    // Drop overwritten writes and relocations before either emitter
    // populates its zeroed storage (C11 6.7.9p19-21).
    pub(super) fn replace(mut self, ts: &Types, v: &mut Vec<Init>, first: usize, high: &mut u32) {
        let spans = &mut self.0;
        if spans[0].field.offset < *high {
            let mut index = 0;
            v.retain(|prev| {
                let before = index < first;
                index += 1;
                if before {
                    return true;
                }
                let i = spans.partition_point(|s| s.end <= prev.off);
                let Some(span) = spans.get(i) else {
                    return true;
                };
                let start = span.field.offset;
                if ts.aggregate(prev.ty) {
                    let end = prev.off + ts.size(prev.ty);
                    if prev.off < start || end > span.end {
                        // A larger copy still supplies siblings. Reset the
                        // selected aggregates before their individual writes.
                        for s in &mut spans[i..] {
                            if s.end > end {
                                break;
                            }
                            s.reset |= prev.off <= s.field.offset && ts.aggregate(s.field.ty);
                        }
                        return true;
                    }
                }
                prev.off < start
                    || span.field.bits.is_some_and(|b| {
                        prev.off != start || prev.bits.is_none_or(|p| p.shift != b.shift)
                    })
            });
            for s in spans.iter().filter(|s| s.reset) {
                v.push(Init {
                    off: s.field.offset,
                    ty: s.field.ty,
                    expr: NONE,
                    bits: None,
                });
            }
        }
        *high = (*high).max(spans.last().unwrap().end);
    }
}
