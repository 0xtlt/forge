//! Fold fully used three- and four-field 32-bit records into LD3/LD4.4S.
//! The permutation is bitwise, so this works for integer and float records.
use super::*;

pub(super) struct StridedLoad {
    pub(super) anchor: Inst,
    addr: Value,
    offset: i32,
    out: SmallVec<[Value; 4]>,
}

fn available(f: &Function, c: &LowerCtx, b: Block, i: Inst) -> bool {
    c.inst_block[i.index()] == b.0 && !c.fused[i.index()] && c.hoist_to[i.index()] == NONE
        && !c.sink_cold[i.index()] && f.resolve(f.first_result(i)) == f.first_result(i)
}

/// Walk back exactly three shuffles: a permutation of `mid`, which
/// combines `lo` and one load, where `lo` combines the other two loads.
/// Return the field number and the instructions that produce it.
fn field(f: &Function, c: &LowerCtx, b: Block, loads: [Value; 3], last: Inst) -> Option<(usize, [Inst; 3])> {
    let shuffle = |i: Inst| {
        let InstData::Shuffle { args, idx } = *f.inst(i) else { return None };
        available(f, c, b, i).then(|| (args.map(|v| f.resolve(v)), idx))
    };
    let ([x, y], top) = shuffle(last)?;
    if x != y || c.uses[x.index()] != 2 || c.uses[f.first_result(last).index()] == 0 {
        return None;
    }
    let mid = f.value_inst(x)?;
    let (pair, mix) = shuffle(mid)?;
    let direct = pair.iter().position(|v| loads.contains(v))?;
    let other = pair[1 - direct];
    if c.uses[other.index()] != 1 {
        return None;
    }
    let lo = f.value_inst(other)?;
    let (bottom, pick) = shuffle(lo)?;
    let base = |v| loads.iter().position(|&q| q == v).map(|k| 16 * k);
    let bases = [base(bottom[0])?, base(bottom[1])?];
    let third = base(pair[direct])?;
    // Compose byte indices back to the original 48 bytes. Checking every
    // byte also proves that all three loads are distinct inputs to the chain.
    let source = |j: usize| {
        let i = top[j] as usize;
        let m = mix[i & 15] as usize;
        if i >= 32 || m >= 32 {
            return None;
        }
        if m / 16 == direct {
            Some(third + m % 16)
        } else {
            let k = pick[m % 16] as usize;
            Some(bases.get(k / 16)? + k % 16)
        }
    };
    let field = source(0)? / 4;
    if field >= 3 || !(0..16).all(|j| source(j) == Some(12 * (j / 4) + 4 * field + j % 4)) {
        return None;
    }
    Some((field, [lo, mid, last]))
}

struct LoadGroup<const N: usize> {
    loads: [Value; N],
    mem: [Inst; N],
    addr: Value,
    offset: i32,
    end: usize,
}

// Match an exact contiguous footprint at the first load. The remaining
// loads must be the next effects, so the widened operation cannot cross
// a store, a trap, or an unrelated read.
fn match_loads<const N: usize>(
    f: &Function, c: &LowerCtx, b: Block, insts: &[Inst], uses: u32,
) -> Option<LoadGroup<N>> {
    let InstData::Load { ty: Type::V128, flags, addr, offset } = *f.inst(insts[0]) else { return None };
    if flags.contains(MemFlags::VOLATILE) || !flags.contains(MemFlags::NOTRAP) {
        return None;
    }
    let addr = f.resolve(addr);
    let mut rest = insts.iter().copied().enumerate();
    let mut loads = [Value::INVALID; N];
    let mut mem = [Inst::INVALID; N];
    let mut end = 0;
    for k in 0..N {
        let (pos, i) = rest.find(|&(_, i)| {
            let d = f.inst(i);
            !d.is_pure() || d.reads_memory() || d.writes_memory()
        })?;
        let InstData::Load { ty: Type::V128, flags: fl, addr: p, offset: off } = *f.inst(i) else { return None };
        if fl != flags || off != offset.checked_add(16 * k as i32)? || f.resolve(p) != addr || !available(f, c, b, i) {
            return None;
        }
        loads[k] = f.first_result(i);
        if c.uses[loads[k].index()] != uses {
            return None;
        }
        mem[k] = i;
        end = pos + 1;
    }
    Some(LoadGroup { loads, mem, addr, offset, end })
}

fn match_ld3(f: &Function, c: &mut LowerCtx, b: Block, insts: &[Inst]) -> Option<StridedLoad> {
    let LoadGroup { loads, mem, addr, offset, end } = match_loads::<3>(f, c, b, insts, 3)?;
    let anchor = mem[0];
    let mut out = [Value::INVALID; 3];
    let mut chains = [[Inst::INVALID; 3]; 3];
    for &last in &insts[end..] {
        let Some((k, chain)) = field(f, c, b, loads, last) else { continue };
        if out[k] != Value::INVALID {
            return None;
        }
        out[k] = f.first_result(last);
        chains[k] = chain;
        if !out.contains(&Value::INVALID) {
            // Each chain consumes each load once. The exact use counts of
            // lo and mid exclude sharing. Only the final results stay live.
            for [lo, mid, last] in chains {
                c.fused[last.index()] = true;
                for i in [lo, mid] {
                    c.fused[i.index()] = true;
                    c.uses[f.first_result(i).index()] = 0;
                }
            }
            for &i in &mem[1..] {
                c.fused[i.index()] = true;
                c.uses[f.first_result(i).index()] = 0;
            }
            // Leave the anchor live for backward selection. Its original
            // base operand already dominates it, even at a nonzero offset.
            return Some(StridedLoad { anchor, addr, offset, out: out.into_iter().collect() });
        }
    }
    None
}

// The regular four-field deinterleave uses two shuffles for each pair
// of fields, then two output shuffles that share those intermediates.
// Compose two levels back to the four original loads. Check every byte
// rather than depending on the order of the shuffle operands.
fn field4(f: &Function, c: &LowerCtx, b: Block, loads: [Value; 4], last: Inst) -> Option<(usize, [Inst; 2])> {
    let InstData::Shuffle { args, idx } = *f.inst(last) else { return None };
    if !available(f, c, b, last) || c.uses[f.first_result(last).index()] == 0 {
        return None;
    }
    let mut mids = [Inst::INVALID; 2];
    let mut picks = [[0; 16]; 2];
    let mut bases = [[0; 2]; 2];
    for (k, v) in args.into_iter().map(|v| f.resolve(v)).enumerate() {
        let i = f.value_inst(v)?;
        let InstData::Shuffle { args, idx } = *f.inst(i) else { return None };
        if !available(f, c, b, i) || c.uses[v.index()] != 2 {
            return None;
        }
        mids[k] = i;
        picks[k] = idx;
        for (a, v) in args.into_iter().enumerate() {
            bases[k][a] = 16 * loads.iter().position(|&q| q == f.resolve(v))?;
        }
    }
    let source = |j: usize| {
        let top = usize::from(idx[j]);
        let inner = usize::from(*picks.get(top / 16)?.get(top % 16)?);
        Some(*bases.get(top / 16)?.get(inner / 16)? + inner % 16)
    };
    let field = source(0)? / 4;
    if field >= 4 || !(0..16).all(|j| source(j) == Some(16 * (j / 4) + 4 * field + j % 4)) {
        return None;
    }
    Some((field, mids))
}

fn match_ld4(f: &Function, c: &mut LowerCtx, b: Block, insts: &[Inst]) -> Option<StridedLoad> {
    let LoadGroup { loads, mem, addr, offset, end } = match_loads::<4>(f, c, b, insts, 2)?;
    let mut out = [Value::INVALID; 4];
    let mut finals = [Inst::INVALID; 4];
    let mut mids = SmallVec::<[(Inst, u8); 4]>::new();
    for &last in &insts[end..] {
        let Some((k, pair)) = field4(f, c, b, loads, last) else { continue };
        if out[k] != Value::INVALID {
            return None;
        }
        out[k] = f.first_result(last);
        finals[k] = last;
        for i in pair {
            if let Some((_, n)) = mids.iter_mut().find(|(prior, _)| *prior == i) {
                *n += 1;
            } else {
                mids.push((i, 1));
            }
        }
        if !out.contains(&Value::INVALID) {
            // Exact use counts exclude extra consumers of the loads or
            // intermediates; only the four final field values stay live.
            if mids.len() != 4 || mids.iter().any(|&(_, n)| n != 2) {
                return None;
            }
            for i in finals {
                c.fused[i.index()] = true;
            }
            for i in mids.into_iter().map(|(i, _)| i).chain(mem[1..].iter().copied()) {
                c.fused[i.index()] = true;
                c.uses[f.first_result(i).index()] = 0;
            }
            return Some(StridedLoad { anchor: mem[0], addr, offset, out: out.into_iter().collect() });
        }
    }
    None
}

pub(super) fn recognize(f: &Function, c: &mut LowerCtx, b: Block) -> Vec<StridedLoad> {
    let mut plans = Vec::new();
    let insts = f.block_insts(b);
    if c.fast || f.ptr_32 || insts.len() < 13 {
        return plans;
    }
    // A part takes 12 instructions. Allow interleaving with nearby work
    // but bound the search per load even in large unrolled blocks.
    const WINDOW: usize = 64;
    for pos in 0..insts.len() - 12 {
        let inst = insts[pos];
        if !matches!(f.inst(inst), InstData::Load { ty: Type::V128, .. }) {
            continue;
        }
        let window = &insts[pos..insts.len().min(pos + WINDOW)];
        let plan = match c.uses[f.first_result(inst).index()] {
            3 => match_ld3(f, c, b, window),
            2 => match_ld4(f, c, b, window),
            _ => None,
        };
        if let Some(plan) = plan {
            plans.push(plan);
        }
    }
    plans
}

impl Lower<'_> {
    pub(super) fn lower_strided_load(&mut self, p: StridedLoad) {
        // VecLdSt models all registers in the fixed tuple as physical defs.
        const FIRST: u8 = 28;
        let word = match p.out.len() {
            3 => 0x4c40_4800, // LD3.4S
            4 => 0x4c40_0800, // LD4.4S
            _ => unreachable!(),
        };
        debug_assert!(crate::inst::ldst_valid(word) && usize::from(crate::inst::ldst_regs(word)) == p.out.len());
        // Only one of the original address uses remains.
        for _ in 1..p.out.len() {
            self.consume(p.addr);
        }
        let rn = self.addr_reg(p.addr, i64::from(p.offset), 16, p.anchor);
        self.emit(MInst::VecLdSt { word, rn, first: FIRST });
        for (k, v) in p.out.into_iter().enumerate() {
            let rd = self.vreg(v);
            self.emit(MInst::VMov { rd, rn: vr(FIRST + k as u8) });
        }
    }
}
