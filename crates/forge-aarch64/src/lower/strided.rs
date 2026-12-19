//! Fold the vectorizer's three fully used 32-bit fields into LD3.4S.
//! The permutation is bitwise, so this works for integer and float records.
use super::*;

pub(super) struct Ld3 {
    pub(super) anchor: Inst,
    addr: Value,
    offset: i32,
    out: [Value; 3],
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

fn match_group(f: &Function, c: &mut LowerCtx, b: Block, insts: &[Inst]) -> Option<Ld3> {
    let anchor = insts[0];
    let InstData::Load { ty: Type::V128, flags, addr, offset } = *f.inst(anchor) else { return None };
    if flags.contains(MemFlags::VOLATILE) || !flags.contains(MemFlags::NOTRAP) {
        return None;
    }
    // Keep the first load's address and position. The next two effects
    // must be the adjacent loads: no trap, store or other read may cross.
    let addr = f.resolve(addr);
    let mut rest = insts.iter().copied();
    let mut loads = [Value::INVALID; 3];
    let mut mem = [Inst::INVALID; 3];
    for k in 0..3 {
        let i = rest.find(|&i| {
            let d = f.inst(i);
            !d.is_pure() || d.reads_memory() || d.writes_memory()
        })?;
        let InstData::Load { ty: Type::V128, flags: fl, addr: p, offset: off } = *f.inst(i) else { return None };
        if fl != flags || off != offset.checked_add(16 * k as i32)? || f.resolve(p) != addr || !available(f, c, b, i) {
            return None;
        }
        loads[k] = f.first_result(i);
        if c.uses[loads[k].index()] != 3 {
            return None;
        }
        mem[k] = i;
    }
    let mut out = [Value::INVALID; 3];
    let mut chains = [[Inst::INVALID; 3]; 3];
    for last in rest {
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
            return Some(Ld3 { anchor, addr, offset, out });
        }
    }
    None
}

pub(super) fn recognize(f: &Function, c: &mut LowerCtx, b: Block) -> Vec<Ld3> {
    let mut plans = Vec::new();
    let insts = f.block_insts(b);
    if c.fast || f.ptr_32 || insts.len() < 13 {
        return plans;
    }
    // A part takes 12 instructions. Allow interleaving with nearby work
    // but bound the search per load even in large unrolled blocks.
    const WINDOW: usize = 64;
    for pos in 0..insts.len() - 12 {
        if matches!(f.inst(insts[pos]), InstData::Load { ty: Type::V128, .. })
            && let Some(plan) = match_group(f, c, b, &insts[pos..insts.len().min(pos + WINDOW)])
        {
            plans.push(plan);
        }
    }
    plans
}

impl Lower<'_> {
    pub(super) fn lower_strided_ld3(&mut self, p: Ld3) {
        // Same consecutive scratch registers as `lower_vec_triple`.
        const FIRST: u8 = 28;
        const LD3_4S: u32 = 0x4c40_4800;
        debug_assert!(crate::inst::ldst_valid(LD3_4S) && crate::inst::ldst_regs(LD3_4S) == 3);
        // Only one of the original three address uses remains.
        self.consume(p.addr);
        self.consume(p.addr);
        let rn = self.addr_reg(p.addr, i64::from(p.offset), 16, p.anchor);
        self.emit(MInst::VecLdSt { word: LD3_4S, rn, first: FIRST });
        for (k, v) in p.out.into_iter().enumerate() {
            let rd = self.vreg(v);
            self.emit(MInst::VMov { rd, rn: vr(FIRST + k as u8) });
        }
    }
}
