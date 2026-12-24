//! Register allocator tests: unified randomized differential harness (scalar,
//! 128/256/512-bit vector, upper registers, cold blocks, RematBase), plus
//! targeted tests for range scanning, copy/coalescing, hotness/eviction,
//! reload forwarding, spill-store sinking, and spill-slot coloring.

use super::*;
use OperandKind::{Def, EarlyDef, Use};

const FB: u8 = 64;

impl RegAllocator {
    fn dump(&self) -> String {
        let mut s = String::new();
        for (i, it) in self.intervals.iter().enumerate() {
            s += &format!(
                "int{i} %{} {:?} reg={} spilled={} uses={:?}\n",
                it.vreg,
                it.ranges.iter().map(|r| (r.from, r.to)).collect::<Vec<_>>(),
                it.reg,
                it.spilled,
                it.uses(&self.uses).iter().map(|u| (u >> 1, u & 1)).collect::<Vec<_>>()
            );
        }
        for (p, f) in self.fixed.iter().enumerate() {
            if !f.is_empty() {
                s += &format!("fixed p{p}: {:?}\n", f.iter().map(|r| (r.from, r.to)).collect::<Vec<_>>());
            }
        }
        s
    }
}

const _: () = {
    const fn assert_sync_unwind_safe<T: Sync + std::panic::RefUnwindSafe>() {}
    assert_sync_unwind_safe::<RegAllocator>();
};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 { self.next() % n }
}

fn seeds(default: u64) -> u64 {
    std::env::var("FORGE_RA_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

fn pset(regs: &[PReg]) -> PRegSet {
    regs.iter().fold(PRegSet::EMPTY, |s, &r| s.with(r))
}

fn env(nregs: usize) -> RegEnv {
    let callee = pset(&[PReg(nregs as u8 - 2), PReg(nregs as u8 - 1)]);
    RegEnv {
        allocatable: [(0..nregs as u8).map(PReg).collect(), vec![PReg(100), PReg(101)]],
        callee_saved: callee,
        partially_saved: PRegSet::EMPTY,
        vector_units: 2,
    }
}

fn int_env(n: u8) -> RegEnv {
    RegEnv { allocatable: [(0..n).map(PReg).collect(), vec![]], callee_saved: PRegSet::EMPTY, partially_saved: PRegSet::EMPTY, vector_units: 2 }
}

fn venv(nf: usize) -> (RegEnv, PRegSet, PRegSet) {
    let ints: Vec<PReg> = (0..4).map(PReg).collect();
    let floats: Vec<PReg> = (0..nf as u8).map(|i| PReg(FB + i)).collect();
    let (mut callee, mut partial) = (PRegSet::EMPTY.with(PReg(3)), PRegSet::EMPTY);
    for (i, &r) in floats.iter().enumerate() {
        if i >= nf / 2 {
            callee.insert(r);
            if i + 1 < nf { partial.insert(r); }
        }
    }
    let clob = ints.iter().chain(&floats).filter(|r| !callee.contains(**r)).fold(PRegSet::EMPTY, |s, &r| s.with(r));
    (RegEnv { allocatable: [ints, floats], callee_saved: callee, partially_saved: partial, vector_units: 2 }, clob, partial)
}

// ---------------------------------------------------------------------------
// Fluent RaFunc builder for targeted unit tests

#[derive(Default)]
struct RaBuilder {
    f: RaFunc,
}

impl RaBuilder {
    fn new() -> Self { Self::default() }
    fn v(&mut self) -> VReg { self.f.new_vreg(RegClass::Int) }
    fn vc(&mut self, c: RegClass) -> VReg { self.f.new_vreg(c) }
    fn vs<const K: usize>(&mut self) -> [VReg; K] { std::array::from_fn(|_| self.v()) }
    fn vcs<const K: usize>(&mut self, c: RegClass) -> [VReg; K] { std::array::from_fn(|_| self.vc(c)) }
    fn vn(&mut self, n: usize) -> Vec<VReg> { (0..n).map(|_| self.v()).collect() }
    fn clob(&mut self, regs: &[PReg]) -> u16 { self.f.add_clobber_set(pset(regs)) }
    fn remat(&mut self, vs: &[VReg]) -> &mut Self {
        self.f.remat.resize(self.f.vreg_class.len(), false);
        for &v in vs { self.f.remat[v.index()] = true; }
        self
    }
    fn blk(&mut self) -> &mut Self {
        self.f.begin_block();
        if !self.f.block_cold.is_empty() { self.f.block_cold.push(false); }
        self
    }
    fn cold(&mut self) -> &mut Self {
        self.f.begin_block();
        let n = self.f.blocks.len();
        self.f.block_cold.resize(n, false);
        self.f.block_cold[n - 1] = true;
        self
    }
    fn params(&mut self, ps: &[VReg]) -> &mut Self { for &p in ps { self.f.add_param(p); } self }
    fn op(&mut self, ops: &[(Reg, OperandKind)], flags: u8, clob: u16) -> &mut Self {
        let s = self.f.operands.len() as u32;
        self.f.operands.extend(ops.iter().map(|&(r, k)| Operand::new(r, k)));
        self.f.add_inst(s, flags, clob);
        self
    }
    fn def(&mut self, r: impl Into<Reg>) -> &mut Self { self.op(&[(r.into(), Def)], 0, NO_CLOBBER) }
    fn defs(&mut self, vs: &[VReg]) -> &mut Self { for &v in vs { self.def(v); } self }
    fn uses(&mut self, vs: &[VReg]) -> &mut Self {
        let ops: Vec<_> = vs.iter().map(|&v| (v.into(), Use)).collect();
        self.op(&ops, 0, NO_CLOBBER)
    }
    fn def_uses(&mut self, d: VReg, us: &[VReg]) -> &mut Self {
        let mut ops = vec![(d.into(), Def)];
        ops.extend(us.iter().map(|&u| (u.into(), Use)));
        self.op(&ops, 0, NO_CLOBBER)
    }
    fn reuse(&mut self, d: impl Into<Reg>, u: impl Into<Reg>) -> &mut Self {
        self.op(&[(d.into(), Def), (u.into(), Use)], INST_REUSE_HINT, NO_CLOBBER)
    }
    fn mov(&mut self, d: impl Into<Reg>, s: impl Into<Reg>) -> &mut Self {
        self.op(&[(d.into(), Def), (s.into(), Use)], INST_IS_MOVE, NO_CLOBBER)
    }
    fn nop(&mut self) -> &mut Self { self.op(&[], 0, NO_CLOBBER) }
    fn call(&mut self, clob: u16) -> &mut Self { self.op(&[], 0, clob) }
    fn succ(&mut self, ss: &[u32]) -> &mut Self { for &s in ss { self.f.add_succ(s); } self }
    fn args(&mut self, vs: &[VReg]) -> &mut Self { for &v in vs { self.f.add_arg(v); } self }
    fn edge(&mut self, to: u32, vs: &[VReg]) -> &mut Self { self.nop().succ(&[to]).args(vs) }
    fn run(&self, e: &RegEnv) -> (RegAllocator, RaOutput) { self.run_with(e, |_| {}) }
    fn run_with(&self, e: &RegEnv, cfg: impl FnOnce(&mut RegAllocator)) -> (RegAllocator, RaOutput) {
        let (mut ra, mut out) = (RegAllocator::new(), RaOutput::default());
        cfg(&mut ra);
        ra.run(&self.f, e, &mut out).unwrap();
        (ra, out)
    }
}

// ---------------------------------------------------------------------------
// Unified differential harness (scalar N=1 and vector N=2,4,8)

#[derive(Clone, Debug)]
enum TI {
    Const(VReg, u64),
    AddImm(VReg, VReg, u64),
    Op(VReg, VReg, VReg, u8),
    OpEarly(VReg, VReg, VReg),
    Mov(VReg, VReg),
    Out(VReg),
    Call,
    CallR(VReg),
    ToPreg(PReg, VReg),
    CallP(PReg, Option<PReg>, PReg),
    FromPreg(VReg, PReg),
    CondBr(VReg),
    Jump,
    Ret,
}

struct Prog {
    f: RaFunc,
    insts: Vec<TI>,
}

fn op(a: u64, b: u64, k: u8) -> u64 {
    match k % 4 {
        0 => a.wrapping_add(b),
        1 => a.wrapping_mul(31) ^ b,
        2 => a.wrapping_sub(b).rotate_left(7),
        _ => a ^ b.wrapping_mul(0x9e3779b97f4a7c15),
    }
}

fn vconst_n<const N: usize>(c: RegClass, x: u64) -> [u64; N] {
    let mut v = [0u64; N];
    v[0] = x;
    if c == RegClass::Vector {
        const MIX: [u64; 7] = [
            0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210, 0xa5a5_5a5a_f0f0_0f0f, 0x0f1e_2d3c_4b5a_6978,
            0x8796_a5b4_c3d2_e1f0, 0x1357_9bdf_0246_8ace, 0xeca8_6420_fdb9_7531,
        ];
        for k in 1..N { v[k] = x.rotate_left(16 * k as u32 + 1) ^ MIX[k - 1]; }
    }
    v
}

fn vcall_n<const N: usize>(x: [u64; N]) -> [u64; N] {
    std::array::from_fn(|k| if k % 2 == 0 { x[k].wrapping_mul(3 + 2 * k as u64) ^ (7 + k as u64) } else { x[k].rotate_left(9 + 4 * k as u32) ^ 0x55 })
}

fn low_n<const N: usize>(x: u64, mut fill: impl FnMut() -> u64) -> [u64; N] {
    std::array::from_fn(|k| if k == 0 { x } else { fill() })
}

fn emit_ti(f: &mut RaFunc, insts: &mut Vec<TI>, t: TI, mut flags: u8, caller: PRegSet) {
    let s = f.operands.len() as u32;
    let mut clob = NO_CLOBBER;
    let mut push = |r: Reg, k: OperandKind| f.operands.push(Operand::new(r, k));
    match &t {
        TI::Const(d, _) => push((*d).into(), Def),
        TI::AddImm(d, a, _) | TI::Mov(d, a) => { push((*d).into(), Def); push((*a).into(), Use); }
        TI::Op(d, a, b, _) => { push((*d).into(), Def); push((*a).into(), Use); push((*b).into(), Use); }
        TI::OpEarly(d, a, b) => { push((*d).into(), EarlyDef); push((*a).into(), Use); push((*b).into(), Use); }
        TI::Out(a) | TI::CondBr(a) => push((*a).into(), Use),
        TI::Call => clob = f.add_clobber_set(caller),
        TI::CallR(a) => { push((*a).into(), Use); clob = f.add_clobber_set(caller); }
        TI::ToPreg(p, v) => { push((*p).into(), Def); push((*v).into(), Use); flags |= INST_IS_MOVE; }
        TI::FromPreg(v, p) => { push((*v).into(), Def); push((*p).into(), Use); flags |= INST_IS_MOVE; }
        TI::CallP(a, b2, r) => {
            push((*r).into(), Def);
            push((*a).into(), Use);
            if let Some(x) = b2 { push((*x).into(), Use); }
            clob = f.add_clobber_set(caller);
        }
        TI::Jump | TI::Ret => {}
    }
    f.add_inst(s, flags, clob);
    insts.push(t);
}

/// Generates a random SSA program: scalar (`!vec_mode`, `n = nregs`) or mixed
/// Float/Vector (`vec_mode`, `n = nf`).
fn gen_random(seed: u64, n: usize, vec_mode: bool) -> Prog {
    let mut rng = Rng(seed.wrapping_mul(0x2545F4914F6CDD1D) | 1);
    let caller = if vec_mode { venv(n).1 } else { (0..n - 2).fold(PRegSet::EMPTY, |s, r| s.with(PReg(r as u8))) };
    let mut f = RaFunc::default();
    let mut insts = Vec::new();
    let k = 2 + rng.below(if vec_mode { 5 } else { 4 }) as usize;
    let pclass: Vec<RegClass> = (0..k)
        .map(|_| if !vec_mode { RegClass::Int } else if rng.below(3) == 0 { RegClass::Float } else { RegClass::Vector })
        .collect();
    let nmain = 2 + rng.below(if vec_mode { 5 } else { 6 }) as usize;
    let exit = 3 * nmain as u32;
    let params: Vec<Vec<VReg>> = (0..=nmain)
        .map(|b| {
            if b == 0 { Vec::new() } else {
                std::iter::once(f.new_vreg(RegClass::Int)).chain(pclass.iter().map(|&c| f.new_vreg(c))).collect()
            }
        })
        .collect();
    let pick = |rng: &mut Rng, f: &RaFunc, avail: &[VReg], c: Option<RegClass>| loop {
        let v = avail[rng.below(avail.len() as u64) as usize];
        if c.is_none_or(|c| f.vreg_class[v.index()] == c) { return v; }
    };
    let mut globals = Vec::new();
    for (b, bps) in params[..nmain].iter().enumerate() {
        f.begin_block();
        for &p in bps { f.add_param(p); }
        let mut avail = globals.clone();
        avail.extend_from_slice(&bps[if vec_mode { bps.len().min(1) } else { 0 }..]);
        let rand_cls = |rng: &mut Rng| if !vec_mode { RegClass::Int } else if rng.below(2) == 0 { RegClass::Float } else { RegClass::Vector };
        if b == 0 {
            for _ in 0..rng.below(if vec_mode { 8 } else { 6 }) {
                let v = f.new_vreg(rand_cls(&mut rng));
                emit_ti(&mut f, &mut insts, TI::Const(v, rng.next()), 0, caller);
                globals.push(v);
                avail.push(v);
            }
        }
        let fuel = if b == 0 {
            let v = f.new_vreg(RegClass::Int);
            emit_ti(&mut f, &mut insts, TI::Const(v, 3 + rng.below(25)), 0, caller);
            v
        } else {
            bps[0]
        };
        let need: &[RegClass] = if vec_mode { &[RegClass::Float, RegClass::Vector] } else { &[RegClass::Int] };
        for &c in need {
            if !avail.iter().any(|v| f.vreg_class[v.index()] == c) {
                let v = f.new_vreg(c);
                emit_ti(&mut f, &mut insts, TI::Const(v, rng.next()), 0, caller);
                avail.push(v);
            }
        }
        for _ in 0..rng.below(if vec_mode { 16 } else { 14 }) {
            let kind = rng.below(if vec_mode { 10 } else { 12 });
            match kind {
                0 => {
                    let v = f.new_vreg(rand_cls(&mut rng));
                    emit_ti(&mut f, &mut insts, TI::Const(v, rng.next()), 0, caller);
                    avail.push(v);
                }
                1 => emit_ti(&mut f, &mut insts, TI::Call, 0, caller),
                2 => { let a = pick(&mut rng, &f, &avail, None); emit_ti(&mut f, &mut insts, TI::Out(a), 0, caller); }
                3 => {
                    let a = pick(&mut rng, &f, &avail, None);
                    let d = f.new_vreg(f.vreg_class[a.index()]);
                    emit_ti(&mut f, &mut insts, TI::Mov(d, a), INST_IS_MOVE, caller);
                    avail.push(d);
                }
                4 => {
                    let a = pick(&mut rng, &f, &avail, None);
                    let c = f.vreg_class[a.index()];
                    if vec_mode {
                        let r = PReg(FB);
                        emit_ti(&mut f, &mut insts, TI::ToPreg(r, a), 0, caller);
                        emit_ti(&mut f, &mut insts, TI::CallP(r, None, r), 0, caller);
                        let d = f.new_vreg(c);
                        emit_ti(&mut f, &mut insts, TI::FromPreg(d, r), 0, caller);
                        avail.push(d);
                    } else {
                        let b2 = pick(&mut rng, &f, &avail, None);
                        emit_ti(&mut f, &mut insts, TI::ToPreg(PReg(0), a), 0, caller);
                        emit_ti(&mut f, &mut insts, TI::ToPreg(PReg(1), b2), 0, caller);
                        emit_ti(&mut f, &mut insts, TI::CallP(PReg(0), Some(PReg(1)), PReg(0)), 0, caller);
                        let d = f.new_vreg(RegClass::Int);
                        emit_ti(&mut f, &mut insts, TI::FromPreg(d, PReg(0)), 0, caller);
                        avail.push(d);
                    }
                }
                5 if !vec_mode => {
                    let (a, b2, d) = (pick(&mut rng, &f, &avail, None), pick(&mut rng, &f, &avail, None), f.new_vreg(RegClass::Int));
                    emit_ti(&mut f, &mut insts, TI::OpEarly(d, a, b2), 0, caller);
                    avail.push(d);
                }
                6 if !vec_mode => {
                    let (a, d) = (pick(&mut rng, &f, &avail, None), f.new_vreg(RegClass::Int));
                    emit_ti(&mut f, &mut insts, TI::AddImm(d, a, (rng.next() & 0xff) + 1), 0, caller);
                    avail.push(d);
                }
                7 if !vec_mode => {
                    let a = pick(&mut rng, &f, &avail, None);
                    emit_ti(&mut f, &mut insts, TI::CallR(a), 0, caller);
                    if rng.below(2) == 0 { emit_ti(&mut f, &mut insts, TI::CallR(a), 0, caller); }
                }
                _ => {
                    let a = pick(&mut rng, &f, &avail, None);
                    let c = f.vreg_class[a.index()];
                    let b2 = pick(&mut rng, &f, &avail, vec_mode.then_some(c));
                    let (d, ok) = (f.new_vreg(c), rng.next() as u8);
                    let flags = if vec_mode {
                        if ok >> 6 == 0 { INST_REUSE_HINT | INST_REUSE_COMMUTES } else { 0 }
                    } else {
                        match ok >> 5 { 0..=2 => INST_REUSE_HINT | INST_REUSE_COMMUTES, 3 => INST_REUSE_HINT, _ => 0 }
                    };
                    emit_ti(&mut f, &mut insts, TI::Op(d, a, b2, ok), flags, caller);
                    avail.push(d);
                }
            }
        }
        let (one, t) = (f.new_vreg(RegClass::Int), f.new_vreg(RegClass::Int));
        emit_ti(&mut f, &mut insts, TI::Const(one, u64::MAX), 0, caller);
        emit_ti(&mut f, &mut insts, TI::Op(t, fuel, one, 0), 0, caller);
        emit_ti(&mut f, &mut insts, TI::CondBr(t), 0, caller);
        let target = rng.below(nmain as u64 - 1) as usize + 1;
        f.add_succ((3 * b + 1) as u32);
        f.add_succ((3 * b + 2) as u32);
        for dest in [3 * target as u32, exit] {
            f.begin_block();
            emit_ti(&mut f, &mut insts, TI::Jump, 0, caller);
            f.add_succ(dest);
            f.add_arg(t);
            for (i, &c) in pclass.iter().enumerate() {
                let a = if vec_mode && b > 0 && rng.below(3) != 0 {
                    let j = (i + 1 + rng.below(k as u64) as usize) % k;
                    if pclass[j] == c { bps[1 + j] } else { bps[1 + i] }
                } else {
                    pick(&mut rng, &f, &avail, vec_mode.then_some(c))
                };
                f.add_arg(a);
            }
        }
    }
    f.begin_block();
    for &p in &params[nmain] { f.add_param(p); }
    for &p in &params[nmain][usize::from(vec_mode)..] { emit_ti(&mut f, &mut insts, TI::Out(p), 0, caller); }
    emit_ti(&mut f, &mut insts, TI::Ret, 0, caller);
    if !vec_mode {
        if seed % 3 != 0 {
            f.cheap_remat = seed % 4 == 1;
            f.remat.resize(f.vreg_class.len(), false);
            for t in &insts { if let TI::Const(d, _) = t { f.remat[d.index()] = true; } }
        }
        if seed % 2 == 0 {
            f.remat_base.resize(f.vreg_class.len(), VReg(NONE));
            for t in &insts { if let TI::AddImm(d, a, _) = t { f.remat_base[d.index()] = *a; } }
        }
    }
    Prog { f, insts }
}

fn shuffle(p: &Prog, seed: u64) -> Prog {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let nb = p.f.blocks.len();
    let mut perm: Vec<usize> = (0..nb).collect();
    for i in (2..nb).rev() { perm.swap(i, 1 + (rng.next() as usize) % i); }
    let mut inv = vec![0u32; nb];
    for (newi, &oldi) in perm.iter().enumerate() { inv[oldi] = newi as u32; }
    let mut f = RaFunc {
        vreg_class: p.f.vreg_class.clone(),
        clobbers: p.f.clobbers.clone(),
        remat: p.f.remat.clone(),
        cheap_remat: p.f.cheap_remat,
        remat_base: p.f.remat_base.clone(),
        ..Default::default()
    };
    let mut insts = Vec::new();
    for &ob in &perm {
        let bl = p.f.blocks[ob];
        f.begin_block();
        for &v in p.f.block_params(ob) { f.add_param(v); }
        for i in bl.inst_start..bl.inst_end {
            let ri = p.f.insts[i as usize];
            let s0 = f.operands.len() as u32;
            f.operands.extend_from_slice(p.f.inst_operands(i as usize));
            f.add_inst(s0, ri.flags, ri.clobber);
            insts.push(p.insts[i as usize].clone());
        }
        for &sb in p.f.block_succs(ob) { f.add_succ(inv[sb as usize]); }
        for &a in p.f.block_args(ob) { f.add_arg(a); }
    }
    Prog { f, insts }
}

fn run_ref<const N: usize>(p: &Prog) -> Vec<u64> {
    let f = &p.f;
    let cls = |v: VReg| f.vreg_class[v.index()];
    let mut vals = vec![[0u64; N]; f.vreg_class.len()];
    let mut preg = [[0u64; N]; 128];
    let (mut out, mut b) = (Vec::new(), 0usize);
    for _ in 0..100_000 {
        let bl = f.blocks[b];
        let mut next = None;
        for i in bl.inst_start..bl.inst_end {
            match p.insts[i as usize] {
                TI::Const(d, c) => vals[d.index()] = vconst_n(cls(d), c),
                TI::AddImm(d, a, k) => vals[d.index()] = low_n(vals[a.index()][0].wrapping_add(k), || 0),
                TI::Op(d, a, x, k) => {
                    let (va, vx) = (vals[a.index()], vals[x.index()]);
                    vals[d.index()] = if cls(d) == RegClass::Vector { std::array::from_fn(|w| op(va[w], vx[w], k)) } else { low_n(op(va[0], vx[0], k), || 0) };
                }
                TI::OpEarly(d, a, x) => vals[d.index()] = low_n(op(vals[a.index()][0], vals[x.index()][0], 3), || 0),
                TI::Mov(d, a) => vals[d.index()] = vals[a.index()],
                TI::Out(a) => {
                    out.push(vals[a.index()][0]);
                    if cls(a) == RegClass::Vector { out.extend_from_slice(&vals[a.index()][1..]); }
                }
                TI::Call => {}
                TI::CallR(a) => out.push(vals[a.index()][0]),
                TI::ToPreg(r, v) => preg[r.index()] = vals[v.index()],
                TI::CallP(a, b2, r) => {
                    preg[r.index()] = match b2 {
                        Some(x) => low_n(preg[a.index()][0].wrapping_mul(3) ^ preg[x.index()][0], || 0),
                        None => vcall_n(preg[a.index()]),
                    };
                }
                TI::FromPreg(v, r) => vals[v.index()] = if cls(v) == RegClass::Vector { preg[r.index()] } else { low_n(preg[r.index()][0], || 0) },
                TI::CondBr(a) => { let s = f.block_succs(b); next = Some(if vals[a.index()][0] != 0 { s[0] } else { s[1] } as usize); }
                TI::Jump => next = Some(f.block_succs(b)[0] as usize),
                TI::Ret => return out,
            }
        }
        let nb = next.unwrap();
        let args: Vec<_> = f.block_args(b).iter().map(|a| vals[a.index()]).collect();
        for (p, v) in f.block_params(nb).iter().zip(args) { vals[p.index()] = v; }
        b = nb;
    }
    panic!("reference run did not terminate");
}

fn run_alloc<const N: usize>(p: &Prog, o: &RaOutput, env: &RegEnv, seed: u64) -> Vec<u64> {
    let f = &p.f;
    let cls = |v: VReg| f.vreg_class[v.index()];
    let mut rng = Rng(seed | 1);
    let mut regs = [low_n::<N>(0xdead_beef_u64, || 0xfeed_u64); 128];
    let mut stack = vec![0xbad_u64; o.num_spill_slots as usize];
    let (mut scratch, mut out, mut b) = (0u64, Vec::new(), 0usize);
    let consts: std::collections::HashMap<u32, u64> = p.insts.iter().filter_map(|t| if let TI::Const(d, c) = t { Some((d.0, *c)) } else { None }).collect();
    let add_imms: std::collections::HashMap<u32, u64> = p.insts.iter().filter_map(|t| if let TI::AddImm(d, _, k) = t { Some((d.0, *k)) } else { None }).collect();
    let clobber = |cl: u16, regs: &mut [[u64; N]; 128], rng: &mut Rng| {
        if cl != NO_CLOBBER {
            for r in f.clobbers[cl as usize].iter() { regs[r.index()] = std::array::from_fn(|_| rng.next()); }
        }
        let keep = if N == 2 { 1 } else { 2 };
        for r in env.partially_saved.iter() {
            for w in &mut regs[r.index()][keep.min(N)..] { *w = rng.next(); }
        }
    };
    for _ in 0..100_000 {
        let bl = f.blocks[b];
        let mut next = None;
        for i in bl.inst_start..bl.inst_end {
            let mut ei = o.edits.partition_point(|e| e.gap < i);
            while ei < o.edits.len() && o.edits[ei].gap == i {
                let e = o.edits[ei];
                let wide = e.class == RegClass::Vector;
                let slot = |s: u32| {
                    assert!(!wide || s.is_multiple_of(2), "{}-bit spill slot {s} not 16-byte aligned", 64 * N);
                    let end = s + if wide { N as u32 } else { 1 };
                    assert!(end <= o.num_spill_slots, "slot {s}..{end} out of spill area {}", o.num_spill_slots);
                    s as usize
                };
                let v: [u64; N] = match e.from {
                    Loc::Reg(r) => regs[r.index()],
                    Loc::Stack(s) => { let s = slot(s); if wide { std::array::from_fn(|k| stack[s + k]) } else { low_n(stack[s], || 0) } }
                    Loc::Scratch => { assert!(!wide, "wide value through 64-bit scratch"); low_n(scratch, || 0) }
                    Loc::Remat(v) => low_n(consts[&v], || 0),
                    Loc::RematBase(v, base) => low_n(base.map_or(scratch, |r| regs[r.index()][0]).wrapping_add(add_imms[&v]), || 0),
                };
                match e.to {
                    Loc::Reg(r) => regs[r.index()] = if wide { v } else { low_n(v[0], || rng.next()) },
                    Loc::Stack(s) => { let s = slot(s); let n = if wide { N } else { 1 }; stack[s..s + n].copy_from_slice(&v[..n]); }
                    Loc::Scratch => { assert!(!wide, "wide value through 64-bit scratch"); scratch = v[0]; }
                    Loc::Remat(_) | Loc::RematBase(_, _) => panic!("move into remat"),
                }
                ei += 1;
            }
            if o.dead_remat_defs.iter().any(|&(_, d)| d == i) { continue; }
            let ri = f.insts[i as usize];
            let al = |k: usize| o.allocs[ri.op_start as usize + k].index();
            match p.insts[i as usize] {
                TI::Const(d, c) => { let v = vconst_n::<N>(cls(d), c); regs[al(0)] = if cls(d) == RegClass::Vector { v } else { low_n(v[0], || rng.next()) }; }
                TI::AddImm(_, _, k) => regs[al(0)] = low_n(regs[al(1)][0].wrapping_add(k), || rng.next()),
                TI::Op(d, _, _, k) => {
                    let (va, vx) = (regs[al(1)], regs[al(2)]);
                    regs[al(0)] = if cls(d) == RegClass::Vector { std::array::from_fn(|w| op(va[w], vx[w], k)) } else { low_n(op(va[0], vx[0], k), || rng.next()) };
                }
                TI::OpEarly(..) => {
                    let (a, x) = (regs[al(1)][0], regs[al(2)][0]);
                    regs[al(0)] = low_n(0x5555, || 0);
                    assert!(al(0) != al(1) && al(0) != al(2), "early def shares register with use");
                    regs[al(0)] = low_n(op(a, x, 3), || rng.next());
                }
                TI::Mov(d, _) | TI::FromPreg(d, _) => { let v = regs[al(1)]; regs[al(0)] = if cls(d) == RegClass::Vector { v } else { low_n(v[0], || rng.next()) }; }
                TI::ToPreg(_, a) => { let v = regs[al(1)]; regs[al(0)] = if cls(a) == RegClass::Vector { v } else { low_n(v[0], || rng.next()) }; }
                TI::Out(a) => {
                    out.push(regs[al(0)][0]);
                    if cls(a) == RegClass::Vector { out.extend_from_slice(&regs[al(0)][1..]); }
                }
                TI::Call => clobber(ri.clobber, &mut regs, &mut rng),
                TI::CallR(_) => { out.push(regs[al(0)][0]); clobber(ri.clobber, &mut regs, &mut rng); }
                TI::CallP(_, b2, _) => {
                    let v = match b2 {
                        Some(_) => low_n(regs[al(1)][0].wrapping_mul(3) ^ regs[al(2)][0], || 0),
                        None => vcall_n(regs[al(1)]),
                    };
                    clobber(ri.clobber, &mut regs, &mut rng);
                    regs[al(0)] = v;
                }
                TI::CondBr(_) => { let s = f.block_succs(b); next = Some(if regs[al(0)][0] != 0 { s[0] } else { s[1] } as usize); }
                TI::Jump => next = Some(f.block_succs(b)[0] as usize),
                TI::Ret => return out,
            }
        }
        b = next.unwrap();
    }
    panic!("allocated run did not terminate");
}

fn fuzz_int(count: u64, cold: bool) {
    let (mut ra, mut o) = (RegAllocator::new(), RaOutput::default());
    for seed in 1..seeds(count) {
        let nregs = 4 + (seed % 5) as usize;
        let p = gen_random(seed, nregs, false);
        let mut p = if seed % 2 == 0 { shuffle(&p, seed) } else { p };
        if cold {
            let mut rng = Rng(seed ^ 0x517c_c1b7_2722_0a95);
            p.f.block_cold = (0..p.f.blocks.len()).map(|b| b != 0 && rng.below(4) == 0).collect();
        }
        let e = env(nregs);
        ra.set_loop_spill_costs(seed % 4 < 2);
        ra.run(&p.f, &e, &mut o).unwrap_or_else(|err| panic!("seed {seed}: {err}\n{}", ra.dump()));
        assert_eq!(run_ref::<1>(&p), run_alloc::<1>(&p, &o, &e, seed), "seed {seed} nregs {nregs}\nedits {:?}", o.edits);
    }
}

fn fuzz_vec<const N: usize>(count: u64, with_upper: bool, vary_costs: bool) {
    let (mut ra, mut o) = (RegAllocator::new(), RaOutput::default());
    let (mut cycles, mut placed) = (0usize, 0usize);
    for seed in 1..seeds(count) {
        let nf = 3 + (seed % if with_upper { 5 } else { 6 }) as usize;
        let mut p = gen_random(seed, nf, true);
        let (mut e, _, _) = venv(nf);
        e.vector_units = N as u32;
        if vary_costs { ra.set_loop_spill_costs(seed % 2 == 0); }
        if with_upper {
            let upper: Vec<PReg> = (0..1 + (seed % 3) as u8).map(|i| PReg(FB + nf as u8 + i)).collect();
            e.allocatable[1].extend(&upper);
            p.f.upper = pset(&upper);
            let mut rng = Rng(seed | 1);
            p.f.upper_ok = (0..p.f.vreg_class.len()).map(|_| rng.below(2) == 0).collect();
            p.f.upper_first = p.f.upper_ok.iter().map(|&ok| ok && rng.below(2) == 0).collect();
        }
        ra.run(&p.f, &e, &mut o).unwrap_or_else(|err| panic!("seed {seed}: {err}\n{}", ra.dump()));
        if ra.vector_scratch_slot != NONE { cycles += 1; }
        if with_upper {
            for it in &ra.intervals {
                if it.reg != NO_REG && p.f.upper.contains(PReg(it.reg)) {
                    assert!(p.f.upper_ok[it.vreg as usize], "seed {seed}: v{} in upper p{}", it.vreg, it.reg);
                    placed += 1;
                }
            }
            for (op, &r) in p.f.operands.iter().zip(&o.allocs) {
                if let Some(v) = op.reg.as_vreg() { assert!(!p.f.upper.contains(r) || p.f.upper_ok[v.index()]); }
            }
        }
        assert_eq!(run_ref::<N>(&p), run_alloc::<N>(&p, &o, &e, seed), "seed {seed} nf {nf} N={N}\nedits {:?}", o.edits);
    }
    if with_upper {
        assert!(placed > 1000, "only {placed} pieces took an upper register");
    } else {
        assert!(cycles > 10, "only {cycles} programs broke a {}-bit cycle", 64 * N);
    }
}

#[test] fn random_programs() { fuzz_int(5000, false); }
#[test] fn random_programs_with_cold_blocks() { fuzz_int(2000, true); }
#[test] fn random_vector_programs() { fuzz_vec::<2>(4000, false, true); }
#[test] fn random_vector_programs_with_upper_registers() { fuzz_vec::<2>(2000, true, false); }
#[test] fn random_vector_256_programs() { fuzz_vec::<4>(2000, false, false); }
#[test] fn random_vector_512_programs() { fuzz_vec::<8>(2000, false, false); }

#[test]
fn random_programs_with_remat_base() {
    let mut hits = 0usize;
    for seed in 100..250 {
        let nregs = 4 + (seed as usize % 3);
        let p = gen_random(seed * 2, nregs, false);
        let e = env(nregs);
        let o = alloc_checked(&p, &e);
        if o.edits.iter().any(|ed| matches!(ed.from, Loc::RematBase(_, _))) { hits += 1; }
        alloc_checked(&shuffle(&p, seed), &e);
    }
    assert!(hits > 0, "fuzz test should actually exercise RematBase");
}

// ---------------------------------------------------------------------------
// Hand-written Prog builder & helpers

struct TBlock { params: Vec<VReg>, insts: Vec<(TI, u8)>, succs: Vec<u32>, args: Vec<VReg> }

fn blk(params: &[VReg], insts: Vec<(TI, u8)>, succs: &[u32], args: &[VReg]) -> TBlock {
    TBlock { params: params.to_vec(), insts, succs: succs.to_vec(), args: args.to_vec() }
}

fn blk0(params: &[VReg], insts: &[TI], succs: &[u32], args: &[VReg]) -> TBlock {
    blk(params, insts.iter().cloned().map(|t| (t, 0)).collect(), succs, args)
}

fn vregs<const K: usize>() -> [VReg; K] { std::array::from_fn(|i| VReg(i as u32)) }

fn build(nv: usize, nregs: usize, blocks: Vec<TBlock>) -> Prog {
    let mut f = RaFunc::default();
    for _ in 0..nv { f.new_vreg(RegClass::Int); }
    let mut insts = Vec::new();
    let caller = (0..nregs as u8 - 2).fold(PRegSet::EMPTY, |s, r| s.with(PReg(r)));
    for b in blocks {
        f.begin_block();
        for p in b.params { f.add_param(p); }
        for (t, flags) in b.insts { emit_ti(&mut f, &mut insts, t, flags, caller); }
        for s in b.succs { f.add_succ(s); }
        for a in b.args { f.add_arg(a); }
    }
    Prog { f, insts }
}

fn alloc_checked(p: &Prog, e: &RegEnv) -> RaOutput {
    let (mut ra, mut o) = (RegAllocator::new(), RaOutput::default());
    ra.run(&p.f, e, &mut o).unwrap();
    assert_eq!(run_alloc::<1>(p, &o, e, 7), run_ref::<1>(p), "edits {:?}\n{}", o.edits, ra.dump());
    o
}

fn moves_before_jump(p: &Prog, o: &RaOutput, b: usize) -> (usize, bool) {
    let gap = p.f.blocks[b].inst_end - 1;
    let at: Vec<&Edit> = o.edits.iter().filter(|e| e.gap == gap).collect();
    (at.len(), at.iter().any(|e| e.from == Loc::Scratch || e.to == Loc::Scratch))
}

fn reg_at(p: &Prog, o: &RaOutput, i: usize, k: usize) -> PReg {
    o.allocs[p.f.insts[i].op_start as usize + k]
}

// ---------------------------------------------------------------------------
// Targeted allocation, coalescing, remat & vector tests

#[test]
fn simple_straight_line() {
    let [v0, v1, v2] = vregs();
    let p = build(3, 4, vec![blk0(&[], &[TI::Const(v0, 1), TI::Const(v1, 2), TI::Op(v2, v0, v1, 0), TI::Out(v2), TI::Ret], &[], &[])]);
    let o = alloc_checked(&p, &env(4));
    assert!(o.edits.is_empty(), "{:?}", o.edits);
    assert_eq!(run_ref::<1>(&p), [3]);
}

#[test]
fn spilled_param_and_argument_share_a_slot() {
    let [a, m1, x, n, p, i, t, q, j, j2, w, z] = vregs();
    let prog = build(12, 4, vec![
        blk0(&[], &[TI::Const(a, 3), TI::Const(m1, u64::MAX), TI::Const(x, 7), TI::Const(n, 4), TI::Jump], &[1], &[x, n]),
        blk0(&[p, i], &[TI::Call, TI::Op(t, a, i, 0), TI::CondBr(t)], &[2, 3], &[]),
        blk0(&[], &[TI::Jump], &[4], &[p, i]),
        blk0(&[], &[TI::Jump], &[4], &[p, i]),
        blk0(&[q, j], &[TI::Op(j2, j, m1, 0), TI::Op(w, a, j2, 0), TI::Op(z, w, m1, 0), TI::Out(z), TI::CondBr(j2)], &[5, 6], &[]),
        blk0(&[], &[TI::Jump], &[1], &[q, j2]),
        blk0(&[], &[TI::Out(q), TI::Out(a), TI::Ret], &[], &[]),
    ]);
    let o = alloc_checked(&prog, &env(4));
    assert_eq!(run_ref::<1>(&prog).len(), 6);
    assert_eq!(o.edits.iter().filter(|m| matches!((m.from, m.to), (Loc::Stack(_), Loc::Stack(_)))).count(), 0);
}

#[test]
fn split_value_matches_most_switch_edges() {
    let mut g = RaBuilder::new();
    let val = g.v();
    let (p1, p02, p01) = (g.clob(&[PReg(1)]), g.clob(&[PReg(0), PReg(2)]), g.clob(&[PReg(0), PReg(1)]));
    g.blk().def(val).call(p1).nop().succ(&[1, 2, 3]);
    for c in [p02, p01, p01] { g.blk().call(c).uses(&[val]).nop(); }
    let (_, out) = g.run(&int_env(3));
    assert_eq!(out.allocs, [PReg(2), PReg(1), PReg(2), PReg(2)]);
    assert_eq!(out.edits, [Edit { gap: g.f.blocks[1].inst_start, from: Loc::Reg(PReg(2)), to: Loc::Reg(PReg(1)), class: RegClass::Int }]);
    assert_eq!(out.num_spill_slots, 0);
}

#[test]
fn merge_coalesces_three_of_four_predecessors() {
    let mut g = RaBuilder::new();
    let param = g.v();
    let (p0, p1) = (g.clob(&[PReg(1)]), g.clob(&[PReg(0)]));
    g.blk().nop().succ(&[1, 2, 3, 4]);
    for c in [p0, p1, p1, p1] {
        let arg = g.v();
        g.blk().def(arg).call(c).edge(5, &[arg]);
    }
    g.blk().params(&[param]).uses(&[param]);
    let (_, out) = g.run(&int_env(2));
    assert_eq!(out.allocs, [PReg(0), PReg(1), PReg(1), PReg(1), PReg(1)]);
    assert_eq!(out.edits, [Edit { gap: g.f.blocks[1].inst_end - 1, from: Loc::Reg(PReg(0)), to: Loc::Reg(PReg(1)), class: RegClass::Int }]);
    assert_eq!(out.num_spill_slots, 0);
}

#[test]
fn reuse_hint_cannot_introduce_a_callee_saved_register() {
    let mut g = RaBuilder::new();
    let v = g.v();
    g.blk().reuse(v, PReg(3)).uses(&[v]);
    let e = env(4);
    let (_, out) = g.run(&e);
    assert!(out.used.intersect(e.callee_saved).is_empty());
    assert_eq!(out.allocs, [PReg(0), PReg(3), PReg(0)]);
}

#[test]
fn vector_recolor_respects_partial_call_clobbers() {
    let (caller, partial, full) = (PReg(64), PReg(65), PReg(66));
    let e = RegEnv { allocatable: [vec![], vec![caller, partial, full]], callee_saved: pset(&[partial, full]), partially_saved: pset(&[partial]), vector_units: 2 };
    let mut g = RaBuilder::new();
    let (scalar, vec_v, call) = (g.vc(RegClass::Float), g.vc(RegClass::Vector), g.clob(&[caller]));
    g.blk().mov(scalar, partial).uses(&[scalar]).edge(1, &[]);
    g.blk().def(partial).reuse(vec_v, partial).call(call).uses(&[vec_v]);
    let (_, out) = g.run(&e);
    assert_eq!(out.allocs, [partial, partial, partial, partial, full, partial, full]);
    assert_eq!(out.num_spill_slots, 0);
}

#[test]
fn recoloring_does_not_add_vector_cycle_spills() {
    let (r0, r1, r2) = (PReg(64), PReg(65), PReg(66));
    let e = RegEnv { allocatable: [vec![], vec![r0, r1, r2]], callee_saved: PRegSet::EMPTY, partially_saved: PRegSet::EMPTY, vector_units: 2 };
    let mut g = RaBuilder::new();
    let [a, b, x, y] = g.vcs(RegClass::Vector);
    g.blk().defs(&[a, b]).edge(1, &[a, b]);
    let jump = g.f.blocks[0].inst_end - 1;
    g.blk().params(&[x, y]).uses(&[x, y]);
    let mut ra = RegAllocator::new();
    ra.prepare(&g.f, &e).unwrap();
    ra.find_loops(&g.f, &e);
    ra.build_intervals(&g.f, &e).unwrap();
    ra.group_pieces(g.f.vreg_class.len());
    for (it, r) in ra.intervals.iter_mut().zip([r0, r1, r1, r0]) { it.reg = r.0; }
    ra.before_float_recolor.push((b.0, r2.0));
    ra.collect_transfers(&g.f);
    let mut edits = Vec::new();
    ra.resolve_edits(&g.f, &mut edits).unwrap();
    assert_eq!((ra.intervals[b.index()].reg, ra.num_slots), (r2.0, 0));
    assert_eq!(edits, [
        Edit { gap: jump, from: Loc::Reg(r0), to: Loc::Reg(r1), class: RegClass::Vector },
        Edit { gap: jump, from: Loc::Reg(r2), to: Loc::Reg(r0), class: RegClass::Vector },
    ]);
}

#[test]
fn value_that_changes_register_at_a_call_is_put_in_one() {
    let [y, z, x, c] = vregs();
    let p = build(4, 4, vec![
        blk0(&[], &[TI::Const(y, 1), TI::Const(z, 2), TI::Call, TI::Const(x, 5), TI::Const(c, 1), TI::CondBr(c)], &[1, 2], &[]),
        blk0(&[], &[TI::Call, TI::Jump], &[3], &[]),
        blk0(&[], &[TI::Jump], &[3], &[]),
        blk0(&[], &[TI::Out(x), TI::Out(y), TI::Out(z), TI::Ret], &[], &[]),
    ]);
    let o = alloc_checked(&p, &env(4));
    assert_eq!(run_ref::<1>(&p), [5, 1, 2]);
    assert_eq!(o.edits.iter().filter(|m| matches!((m.from, m.to), (Loc::Reg(_), Loc::Reg(_)))).count(), 0);
}

#[test]
fn value_evicted_before_a_loop_is_reloaded_on_its_entry() {
    let [a, b, c, d, e, n, m1, i, t, i2] = vregs();
    let p = build(10, 4, vec![
        blk0(&[], &[TI::Const(a, 5), TI::Const(b, 6), TI::Const(c, 7), TI::Const(d, 8), TI::Op(e, b, c, 0), TI::Out(e), TI::Out(b), TI::Out(c), TI::Out(d), TI::Const(n, 3), TI::Const(m1, u64::MAX), TI::Jump], &[1], &[n]),
        blk0(&[i], &[TI::Op(i2, i, m1, 0), TI::Op(t, a, i2, 0), TI::Out(t), TI::CondBr(i2)], &[2, 3], &[]),
        blk0(&[], &[TI::Jump], &[1], &[i2]),
        blk0(&[], &[TI::Ret], &[], &[]),
    ]);
    let o = alloc_checked(&p, &env(4));
    assert_eq!(run_ref::<1>(&p).len(), 7);
    let reloads: Vec<u32> = o.edits.iter().filter(|m| matches!(m.from, Loc::Stack(_))).map(|m| m.gap).collect();
    assert!(reloads.len() == 1 && reloads[0] < p.f.blocks[1].inst_start, "{:?}", o.edits);
}

#[test]
fn reloaded_value_waits_in_its_slot_for_a_use_past_a_join() {
    let [a, b, c, d, e, k] = vregs();
    for kv in [0, 1] {
        let p = build(6, 4, vec![
            blk0(&[], &[TI::Const(a, 5), TI::Const(b, 6), TI::Const(c, 7), TI::Const(d, 8), TI::Op(e, b, c, 0), TI::Out(e), TI::Out(b), TI::Out(c), TI::Out(d), TI::Const(k, kv), TI::CondBr(k)], &[1, 2], &[]),
            blk0(&[], &[TI::CondBr(k)], &[3, 4], &[]),
            blk0(&[], &[TI::Out(a), TI::Jump], &[5], &[]),
            blk0(&[], &[TI::Jump], &[5], &[]),
            blk0(&[], &[TI::Jump], &[5], &[]),
            blk0(&[], &[TI::Out(a), TI::Ret], &[], &[]),
        ]);
        let o = alloc_checked(&p, &env(4));
        assert_eq!(run_ref::<1>(&p).len(), if kv == 0 { 6 } else { 5 });
        let reloads: Vec<u32> = o.edits.iter().filter(|m| matches!(m.from, Loc::Stack(_))).map(|m| m.gap).collect();
        assert_eq!(reloads, [p.f.blocks[2].inst_start, p.f.blocks[5].inst_start]);
    }
}

#[test]
fn upper_first_vregs_leave_the_lower_registers_to_the_others() {
    let lower: Vec<PReg> = (0..4).map(|i| PReg(FB + i)).collect();
    let upper: Vec<PReg> = (4..8).map(|i| PReg(FB + i)).collect();
    let e = RegEnv { allocatable: [vec![], lower.iter().chain(&upper).copied().collect()], callee_saved: PRegSet::EMPTY, partially_saved: PRegSet::EMPTY, vector_units: 2 };
    let run = |n: usize, low: usize| {
        let mut g = RaBuilder::new();
        let vs: Vec<VReg> = (0..n).map(|_| g.vc(RegClass::Vector)).collect();
        g.f.upper = pset(&upper);
        g.f.upper_ok = vec![true; n];
        g.f.upper_first = (0..n).map(|i| i < n - low).collect();
        g.blk().defs(&vs);
        for &v in &vs { g.uses(&[v]); }
        g.nop();
        let (_, out) = g.run(&e);
        assert_eq!(out.num_spill_slots, 0);
        out.allocs[..n].to_vec()
    };
    let r = run(6, 2);
    assert!(r[..4].iter().all(|p| upper.contains(p)) && r[4..].iter().all(|p| lower.contains(p)), "{r:?}");
    assert!(run(3, 1).iter().all(|p| lower.contains(p)));
}

#[test]
fn loop_counter_that_crosses_a_call_stays_in_one_register() {
    let [n, i0, i, c, j] = vregs();
    let p = build(5, 5, vec![
        blk0(&[], &[TI::Const(n, 9), TI::Const(i0, 0), TI::Jump], &[1], &[i0]),
        blk0(&[i], &[TI::Op(c, i, n, 2), TI::CondBr(c)], &[2, 3], &[]),
        blk0(&[], &[TI::Op(j, i, n, 0), TI::Call, TI::Jump], &[1], &[j]),
        blk0(&[], &[TI::Out(n), TI::Ret], &[], &[]),
    ]);
    let o = alloc_checked(&p, &env(5));
    assert_eq!(o.edits.iter().filter(|m| m.gap >= 3 && matches!((m.from, m.to), (Loc::Reg(_), Loc::Reg(_)))).count(), 0);
}

// ---------------------------------------------------------------------------
// Post-allocation edit passes (forward_reloads, sink_spill_stores, color_spill_slots, find_loops)

const N: (Option<u8>, &[u8]) = (None, &[]);
type EditTestBlock<'a> = (&'a [(Option<u8>, &'a [u8])], &'a [u32]);

fn edit_func(blocks: &[EditTestBlock<'_>]) -> (RaFunc, Vec<PReg>) {
    let (mut f, mut allocs) = (RaFunc::default(), Vec::new());
    for (insts, succs) in blocks {
        f.begin_block();
        for (def, clobbers) in insts.iter() {
            let s = f.operands.len() as u32;
            if let Some(p) = def {
                let v = f.new_vreg(RegClass::Int);
                f.operands.push(Operand::new(v.into(), Def));
                allocs.push(PReg(*p));
            }
            let c = if clobbers.is_empty() { NO_CLOBBER } else { f.add_clobber_set(clobbers.iter().fold(PRegSet::EMPTY, |s, &r| s.with(PReg(r)))) };
            f.add_inst(s, 0, c);
        }
        for &s in *succs { f.add_succ(s); }
    }
    (f, allocs)
}

fn mv(gap: u32, from: Loc, to: Loc) -> Edit { Edit { gap, from, to, class: RegClass::Int } }
fn rloc(n: u8) -> Loc { Loc::Reg(PReg(n)) }

fn forwarded(f: &RaFunc, e: &RegEnv, allocs: &[PReg], edits: Vec<Edit>) -> Vec<Edit> {
    let mut o = RaOutput { allocs: allocs.to_vec(), edits, ..Default::default() };
    forward_reloads(f, e, &mut o);
    o.edits
}

fn colored(f: &RaFunc, allocs: &[PReg], edits: Vec<Edit>, slots: u32) -> RaOutput {
    let mut o = RaOutput { allocs: allocs.to_vec(), edits, num_spill_slots: slots, ..Default::default() };
    color_spill_slots(f, &env(4), &[], &mut o);
    o
}

#[test]
fn reload_of_a_value_still_in_its_register_is_a_register_move() {
    let (f, allocs) = edit_func(&[(&[(Some(3), &[]), (Some(0), &[]), N], &[1, 2]), (&[N], &[3]), (&[(Some(3), &[]), N], &[3]), (&[N], &[])]);
    let (p1, p2, p3, s0) = (rloc(1), rloc(2), rloc(3), Loc::Stack(0));
    let edits = vec![mv(1, p3, s0), mv(3, s0, p1), mv(5, s0, p2), mv(6, s0, p3), mv(6, s0, p3)];
    assert_eq!(forwarded(&f, &env(5), &allocs, edits), [mv(1, p3, s0), mv(3, p3, p1), mv(5, s0, p2), mv(5, p2, p3)]);
}

#[test]
fn forwarding_a_register_copy_keeps_the_rematerialized_definition() {
    let (f, allocs) = edit_func(&[(&[(Some(3), &[]), N, N], &[])]);
    let reload = mv(1, Loc::Remat(0), rloc(1));
    let mut out = RaOutput { allocs, edits: vec![reload, mv(2, rloc(1), rloc(3))], dead_remat_defs: vec![(0, 0)], ..Default::default() };
    forward_reloads(&f, &env(5), &mut out);
    assert_eq!(out.edits, [reload]);
    assert!(out.dead_remat_defs.is_empty());
}

#[test]
fn reload_at_a_loop_start_moves_to_the_way_in() {
    let j: &[(Option<u8>, &[u8])] = &[N];
    let (f, allocs) = edit_func(&[(&[(Some(3), &[]), (Some(3), &[]), N], &[1]), (&[N, N], &[2, 3]), (j, &[1]), (j, &[])]);
    let (p3, s0) = (rloc(3), Loc::Stack(0));
    assert_eq!(forwarded(&f, &env(5), &allocs, vec![mv(1, p3, s0), mv(3, s0, p3)]), [mv(1, p3, s0), mv(2, s0, p3)]);

    let (f, allocs) = edit_func(&[
        (&[(Some(3), &[]), (Some(3), &[]), N], &[1]), (&[N, N], &[2, 4]), (j, &[1]), (j, &[]), (&[(Some(3), &[]), N], &[5, 3]), (j, &[1]),
    ]);
    let edits = vec![mv(1, p3, s0), mv(3, s0, p3)];
    assert_eq!(forwarded(&f, &env(5), &allocs, edits.clone()), edits);
}

#[test]
fn spill_store_moves_to_the_way_that_reloads() {
    let j: &[(Option<u8>, &[u8])] = &[N];
    let (f, allocs) = edit_func(&[(&[(Some(3), &[]), N], &[1, 2]), (&[(None, &[3]), N], &[3]), (j, &[3]), (j, &[])]);
    let (p3, s0) = (rloc(3), Loc::Stack(0));
    let sink = |f: &RaFunc, allocs: &[PReg], edits: Vec<Edit>| {
        let mut o = RaOutput { allocs: allocs.to_vec(), edits, num_spill_slots: 1, ..Default::default() };
        sink_spill_stores(f, &env(5), &mut o);
        o.edits
    };
    assert_eq!(sink(&f, &allocs, vec![mv(1, p3, s0), mv(3, s0, p3)]), [mv(2, p3, s0), mv(3, s0, p3)]);
    assert_eq!(sink(&f, &allocs, vec![mv(1, p3, s0)]), []);
    let both = vec![mv(1, p3, s0), mv(3, s0, p3), mv(4, s0, p3)];
    assert_eq!(sink(&f, &allocs, both.clone()), both);

    let (f, allocs) = edit_func(&[(&[(Some(3), &[]), (Some(3), &[]), N], &[1, 2]), (&[(None, &[3]), N], &[3]), (j, &[3]), (j, &[])]);
    let edits = vec![mv(1, p3, s0), mv(4, s0, p3)];
    assert_eq!(sink(&f, &allocs, edits.clone()), edits);
}

#[test]
fn moves_after_a_call_that_ends_a_block_are_not_made_on_its_unwind_edge() {
    let j: &[(Option<u8>, &[u8])] = &[N, N];
    let (mut f, allocs) = edit_func(&[(&[(Some(3), &[]), (Some(4), &[]), (None, &[0, 1, 2]), N], &[1, 2]), (j, &[3]), (j, &[3]), (&[N], &[])]);
    f.insts[3].flags = INST_UNWINDS;
    let (p1, p3, p4, s0) = (rloc(1), rloc(3), rloc(4), Loc::Stack(0));
    let edits = vec![mv(1, p3, s0), mv(3, p4, s0), mv(4, s0, p1), mv(6, s0, p1)];
    let mut o = RaOutput { allocs: allocs.clone(), edits: edits.clone(), num_spill_slots: 1, ..Default::default() };
    sink_spill_stores(&f, &env(5), &mut o);
    assert_eq!(o.edits, edits);
    assert_eq!(forwarded(&f, &env(5), &allocs, edits.clone()), edits);
    f.insts[3].flags = 0;
    assert_eq!(forwarded(&f, &env(5), &allocs, edits.clone()), [edits[0], edits[1], mv(4, p4, p1), mv(6, p4, p1)]);
}

#[test]
fn unsettled_forward_reloads_do_not_cross_unwind_edge() {
    let j: &[(Option<u8>, &[u8])] = &[N, N];
    let mut blocks: Vec<EditTestBlock<'_>> = vec![
        (&[(Some(3), &[]), (Some(4), &[]), (None, &[0, 1, 2]), N], &[1, 2]), (j, &[3]), (j, &[3]), (&[(Some(4), &[]), N], &[12]),
    ];
    for s in [&[][..], &[4], &[5], &[6], &[7], &[8], &[9], &[10], &[11]] { blocks.push((&[N], s)); }
    let (mut f, allocs) = edit_func(&blocks);
    f.insts[3].flags = INST_UNWINDS;
    let edits = vec![mv(1, rloc(3), Loc::Stack(0)), mv(3, rloc(4), Loc::Stack(0)), mv(4, Loc::Stack(0), rloc(1)), mv(6, Loc::Stack(0), rloc(1)), mv(9, rloc(4), Loc::Stack(1))];
    assert_eq!(forwarded(&f, &env(5), &allocs, edits.clone()), edits);
}

#[test]
fn spill_slots_share_places_unless_both_are_needed() {
    let (f, allocs) = edit_func(&[(&[N; 8], &[])]);
    let s = Loc::Stack;
    let o = colored(&f, &allocs, vec![mv(0, rloc(0), rloc(1))], 5);
    assert_eq!((o.num_spill_slots, o.edits), (0, vec![mv(0, rloc(0), rloc(1))]));
    let seq = |a, b| vec![mv(0, rloc(0), s(a)), mv(1, s(a), rloc(1)), mv(2, rloc(1), s(b)), mv(3, s(b), rloc(2)), mv(4, rloc(2), s(a)), mv(5, s(a), rloc(0))];
    let o = colored(&f, &allocs, seq(3, 7), 8);
    assert_eq!((o.num_spill_slots, o.edits), (1, seq(0, 0)));
    let mut both = seq(3, 7);
    both[4].to = s(5);
    let o = colored(&f, &allocs, both, 8);
    assert_eq!(o.num_spill_slots, 2);
    assert_ne!(o.edits[2].to, o.edits[4].from);
    let o = colored(&f, &allocs, vec![mv(0, rloc(0), s(1)), mv(1, s(1), rloc(2)), mv(1, rloc(3), s(4)), mv(2, s(4), rloc(0))], 6);
    assert_eq!((o.num_spill_slots, o.edits[1], o.edits[2]), (1, mv(1, s(0), rloc(2)), mv(1, rloc(3), s(0))));
    assert_eq!(colored(&f, &allocs, vec![mv(0, rloc(0), s(0)), mv(1, rloc(1), s(1)), mv(2, s(0), rloc(0))], 2).num_spill_slots, 2);
    let o = colored(&f, &allocs, vec![mv(0, rloc(0), s(1)), mv(1, s(1), s(3)), mv(2, s(3), rloc(0)), mv(3, s(1), rloc(0))], 4);
    assert_eq!((o.num_spill_slots, o.edits.len()), (1, 3));
    let o = colored(&f, &allocs, vec![mv(0, rloc(0), s(1)), mv(1, s(1), s(3)), mv(2, rloc(1), s(1)), mv(3, s(3), rloc(0)), mv(4, s(1), rloc(0))], 4);
    assert_eq!((o.num_spill_slots, o.edits.len()), (2, 5));
}

#[test]
fn spill_slot_places_keep_pairs_and_vector_alignment() {
    let (f, allocs) = edit_func(&[(&[N; 6], &[])]);
    let wide = |gap, from, to| Edit { gap, from, to, class: RegClass::Vector };
    let s = Loc::Stack;
    let o = colored(&f, &allocs, vec![mv(0, rloc(5), s(6)), mv(1, rloc(0), s(9)), mv(1, rloc(1), s(2)), mv(3, s(2), rloc(1)), mv(3, s(9), rloc(0)), mv(4, s(6), rloc(5))], 10);
    assert_eq!(o.num_spill_slots, 3);
    let slots: Vec<u32> = o.edits.iter().map(|e| if let (Loc::Stack(x), _) | (_, Loc::Stack(x)) = (e.from, e.to) { x } else { unreachable!() }).collect();
    assert_eq!((slots[1] + 1, slots[3] + 1), (slots[2], slots[4]));
    let v = |n| Loc::Reg(PReg(FB + n));
    let o = colored(&f, &allocs, vec![wide(0, v(0), s(2)), mv(0, rloc(0), s(7)), wide(1, s(2), v(0)), wide(2, v(1), s(4)), wide(3, s(4), v(1)), mv(4, s(7), rloc(0))], 8);
    assert_eq!((o.num_spill_slots, o.edits[0].to, o.edits[3].to, o.edits[1].to), (4, s(2), s(2), s(0)));
}

#[test]
fn spill_slots_live_around_a_loop_or_on_an_unwind_edge_keep_their_place() {
    let (s, j) = (Loc::Stack, &[N][..]);
    let edits = vec![mv(0, rloc(0), s(0)), mv(1, s(0), rloc(0)), mv(2, rloc(1), s(1)), mv(3, s(1), rloc(1))];
    let (f, a) = edit_func(&[(j, &[1]), (&[N; 4], &[2, 3]), (j, &[1]), (j, &[])]);
    assert_eq!(colored(&f, &a, edits.clone(), 2).num_spill_slots, 2);
    let (f, a) = edit_func(&[(j, &[1]), (&[N; 4], &[2, 3]), (j, &[3]), (j, &[])]);
    assert_eq!(colored(&f, &a, edits, 2).num_spill_slots, 1);

    let (mut f, a) = edit_func(&[(&[N, N, (None, &[0]), N], &[1, 2]), (j, &[]), (j, &[])]);
    let edits = vec![mv(0, rloc(3), s(0)), mv(1, rloc(1), s(1)), mv(2, s(1), rloc(1)), mv(3, rloc(4), s(0)), mv(5, s(0), rloc(1))];
    assert_eq!(colored(&f, &a, edits.clone(), 2).num_spill_slots, 1);
    f.insts[3].flags = INST_UNWINDS;
    assert_eq!(colored(&f, &a, edits, 2).num_spill_slots, 2);
}

#[test]
fn slots_of_calls_in_a_row_share_the_frame() {
    let mut g = RaBuilder::new();
    let c = g.clob(&[PReg(0), PReg(1), PReg(2), PReg(3)]);
    g.blk();
    for _ in 0..3 {
        let [a, b] = g.vs();
        g.op(&[(a.into(), Def), (b.into(), Def)], 0, NO_CLOBBER).call(c).uses(&[a, b]);
    }
    let (_, o) = g.run(&int_env(4));
    assert_eq!(o.num_spill_slots, 2, "{:?}", o.edits);
}

fn loops_of(succs: &[&[u32]]) -> Vec<Option<(u32, u32)>> {
    let (mut f, mut ra) = (RaFunc::default(), RegAllocator::new());
    for s in succs { f.begin_block(); f.add_inst(0, 0, NO_CLOBBER); s.iter().for_each(|&x| f.add_succ(x)); }
    ra.pred_start.push(0);
    for b in 0..succs.len() as u32 {
        ra.preds.extend((0..succs.len() as u32).filter(|&p| succs[p as usize].contains(&b)));
        ra.pred_start.push(ra.preds.len() as u32);
    }
    ra.find_loops(&f, &int_env(0));
    (0..succs.len()).map(|b| Some(ra.loop_inner[b]).filter(|&h| h != NONE).map(|h| (h, ra.loop_end[h as usize]))).collect()
}

#[test]
fn rarely_run_blocks_at_the_end_do_not_make_loops() {
    assert_eq!(loops_of(&[&[1, 4], &[2], &[3], &[], &[2]]), [None; 5]);
    let l = Some((1, 3));
    assert_eq!(loops_of(&[&[1], &[2, 5], &[3], &[1, 4], &[], &[2]]), [None, l, l, l, None, None]);
    assert_eq!(loops_of(&[&[1], &[2, 5], &[3], &[1, 4], &[], &[6, 7], &[2], &[1]]), [None, l, l, l, None, None, None, None]);
    let l = Some((2, 3));
    assert_eq!(loops_of(&[&[1, 5], &[2], &[3, 4], &[2], &[], &[2]]), [None, None, l, l, None, None]);
    let l = Some((3, 5));
    assert_eq!(loops_of(&[&[1, 3], &[2], &[], &[4], &[5, 6], &[3], &[1]]), [None, None, None, l, l, l, None]);
    let l = Some((2, 5));
    assert_eq!(loops_of(&[&[1, 6], &[2], &[3, 4], &[5], &[5], &[2, 7], &[1], &[]]), [None, None, l, l, l, l, None, None]);
}

#[test]
fn loops_laid_out_below_their_body_are_loops() {
    let l = Some((1, 3));
    assert_eq!(loops_of(&[&[3], &[2], &[3], &[1, 4], &[]]), [None, l, l, l, None]);
    assert_eq!(loops_of(&[&[3], &[2, 5], &[3], &[1, 4], &[], &[2]]), [None, l, l, l, None, None]);
    let l = Some((1, 4));
    assert_eq!(loops_of(&[&[3], &[2], &[3], &[4, 5], &[1], &[]]), [None, l, l, l, l, None]);
}

#[test]
fn values_already_in_the_register_are_not_moved_there() {
    let (f, allocs) = edit_func(&[(&[N; 6], &[])]);
    let (s, e) = (Loc::Stack, env(6));
    let first = [mv(0, rloc(1), s(0)), mv(1, rloc(1), rloc(2))];
    assert_eq!(forwarded(&f, &e, &allocs, [first[0], first[1], mv(2, s(0), rloc(2)), mv(3, rloc(2), rloc(1))].to_vec()), first);
    let first = [mv(0, rloc(1), s(0)), mv(1, rloc(1), s(1)), mv(2, rloc(1), rloc(2))];
    assert_eq!(forwarded(&f, &e, &allocs, [first[0], first[1], first[2], mv(3, s(0), rloc(2)), mv(4, s(1), rloc(2))].to_vec()), first);
}

#[test]
fn constants_still_in_their_register_are_not_loaded_again() {
    let (mut f, allocs) = edit_func(&[(&[(Some(3), &[]), N], &[1, 2]), (&[N, N], &[3]), (&[(Some(3), &[]), N], &[3]), (&[N, (None, &[3]), N], &[])]);
    let (r3, c, e) = (rloc(3), Loc::Remat(0), env(5));
    f.remat = vec![true, false];
    assert_eq!(forwarded(&f, &e, &allocs, vec![mv(1, c, r3), mv(3, c, r3), mv(6, c, r3), mv(7, c, r3), mv(8, c, r3)]), [mv(6, c, r3), mv(8, c, r3)]);
    let other = vec![mv(1, c, rloc(4)), Edit { gap: 3, from: c, to: r3, class: RegClass::Float }];
    assert_eq!(forwarded(&f, &e, &allocs, other.clone()), other);
}

#[test]
fn calls_keep_scalars_in_partially_saved_registers() {
    let (f, allocs) = edit_func(&[(&[N, (None, &[0]), N], &[])]);
    let mut e = env(5);
    e.partially_saved.insert(PReg(FB));
    let v = Loc::Reg(PReg(FB));
    for (class, gone) in [(RegClass::Float, true), (RegClass::Vector, false)] {
        let edits = vec![Edit { gap: 0, from: v, to: Loc::Stack(0), class }, Edit { gap: 2, from: Loc::Stack(0), to: v, class }];
        assert_eq!(forwarded(&f, &e, &allocs, edits).len(), if gone { 1 } else { 2 });
    }
    let (f, allocs) = edit_func(&[(&[N, (None, &[0]), N], &[1, 2]), (&[N, N], &[3]), (&[N], &[3]), (&[N], &[])]);
    for (class, gap) in [(RegClass::Float, 3), (RegClass::Vector, 1)] {
        let edits = vec![Edit { gap: 1, from: v, to: Loc::Stack(0), class }, Edit { gap: 4, from: Loc::Stack(0), to: v, class }];
        let mut o = RaOutput { allocs: allocs.clone(), edits, num_spill_slots: 2, ..Default::default() };
        sink_spill_stores(&f, &e, &mut o);
        assert_eq!(o.edits[0].gap, gap, "{class:?}");
    }
}

fn swap_loop(op_k: u8, flags: u8, n: u64, nregs: usize) -> Prog {
    let [x, y, k, m1, px, py, i, t, i2] = vregs();
    build(9, nregs, vec![
        blk0(&[], &[TI::Const(x, 0), TI::Const(y, 1), TI::Const(k, n), TI::Const(m1, u64::MAX), TI::Jump], &[1], &[x, y, k]),
        blk0(&[px, py, i], &[TI::CondBr(i)], &[2, 3], &[]),
        blk(&[], vec![(TI::Op(t, px, py, op_k), flags), (TI::Op(i2, i, m1, 0), 0), (TI::Jump, 0)], &[1], &[py, t, i2]),
        blk0(&[], &[TI::Out(px), TI::Ret], &[], &[]),
    ])
}

#[test]
fn loop_swap_closes_no_move_cycle() {
    assert_eq!(run_ref::<1>(&swap_loop(0, 0, 9, 8)), [34]);
    for op_k in 0..4 {
        for flags in [0, INST_REUSE_HINT, INST_REUSE_HINT | INST_REUSE_COMMUTES] {
            for nregs in 5..9 {
                let p = swap_loop(op_k, flags, 9, nregs);
                let o = alloc_checked(&p, &env(nregs));
                let (moves, scratch) = moves_before_jump(&p, &o, 2);
                let op_regs = &o.allocs[p.f.insts[p.f.blocks[2].inst_start as usize].op_start as usize..][..3];
                let copy = flags & INST_REUSE_HINT != 0 && op_regs[0] != op_regs[1] && !(flags & INST_REUSE_COMMUTES != 0 && op_regs[0] == op_regs[2]);
                assert!(moves + usize::from(copy) <= if flags == 0 { 2 } else { 3 } && (!scratch || flags != 0), "op {op_k} flags {flags} nregs {nregs}: {:?}", o.edits);
            }
        }
    }
}

#[test]
fn commuting_result_takes_the_register_of_its_dying_input() {
    let [c, x, y, z] = vregs();
    let prog = |flags| build(4, 6, vec![blk(&[], vec![
        (TI::Const(c, 1), 0), (TI::Const(x, 5), 0), (TI::Const(y, 7), 0), (TI::Out(c), 0),
        (TI::Op(z, x, y, 0), flags), (TI::Out(z), 0), (TI::Out(x), 0), (TI::Ret, 0),
    ], &[], &[])]);
    let p = prog(INST_REUSE_HINT | INST_REUSE_COMMUTES);
    let o = alloc_checked(&p, &env(6));
    assert!(o.edits.is_empty());
    assert_eq!(reg_at(&p, &o, 4, 0), reg_at(&p, &o, 4, 2));
    let p = prog(INST_REUSE_HINT);
    let o = alloc_checked(&p, &env(6));
    assert_ne!(reg_at(&p, &o, 4, 0), reg_at(&p, &o, 4, 1));
}

#[test]
fn loop_parameters_follow_their_hottest_copies() {
    let [s, n, m1, ps, i, c, s2, i2] = vregs();
    for nregs in 7..9 {
        let p = build(9, nregs, vec![
            blk0(&[], &[TI::Const(s, 3), TI::Const(n, 6), TI::Const(m1, u64::MAX), TI::Jump], &[1], &[s, n]),
            blk0(&[ps, i], &[TI::Call, TI::CondBr(i)], &[2, 3], &[]),
            blk(&[], vec![(TI::Mov(c, ps), INST_IS_MOVE), (TI::Op(s2, c, i, 1), INST_REUSE_HINT), (TI::Op(i2, i, m1, 0), 0), (TI::Jump, 0)], &[1], &[s2, i2]),
            blk0(&[], &[TI::Out(ps), TI::Ret], &[], &[]),
        ]);
        let o = alloc_checked(&p, &env(nregs));
        assert_eq!(moves_before_jump(&p, &o, 2).0, 0, "nregs {nregs}: {:?}", o.edits);
    }
}

#[test]
fn reloads_moved_to_several_predecessors_stay_in_gap_order() {
    let j: &[(Option<u8>, &[u8])] = &[N];
    let two: &[(Option<u8>, &[u8])] = &[(Some(3), &[]), (Some(4), &[]), N];
    let (f, allocs) = edit_func(&[(two, &[1, 5]), (two, &[3]), (two, &[3]), (&[N, N], &[]), (j, &[3]), (j, &[2, 4])]);
    let (p3, p4, s0, s2) = (rloc(3), rloc(4), Loc::Stack(0), Loc::Stack(2));
    let mut o = RaOutput { allocs, edits: vec![mv(2, p3, s0), mv(2, p4, s2), mv(9, s0, p3), mv(9, s2, p4)], num_spill_slots: 3, ..Default::default() };
    forward_reloads(&f, &env(6), &mut o);
    let reloads = [mv(5, s0, p3), mv(5, s2, p4), mv(8, s0, p3), mv(8, s2, p4)];
    assert!(o.edits[2..] == reloads && o.edits.is_sorted_by_key(|e| e.gap));
    sink_spill_stores(&f, &env(6), &mut o);
    assert_eq!(o.edits[2..], reloads);
}

#[test]
fn remat_base_avoids_spill_slot_when_base_stays_live() {
    let [base, other, derived, res] = vregs();
    let mut p = build(4, 4, vec![blk0(&[], &[TI::Const(base, 1000), TI::Const(other, 7), TI::AddImm(derived, base, 24), TI::Call, TI::Out(other), TI::Op(res, derived, base, 0), TI::Out(res), TI::Ret], &[], &[])]);
    p.f.remat_base = vec![VReg(NONE); 4];
    p.f.remat_base[derived.index()] = base;
    let o = alloc_checked(&p, &env(4));
    assert_eq!(o.num_spill_slots, 0);
    assert!(o.edits.iter().any(|e| matches!(e.from, Loc::RematBase(v, Some(_)) if v == derived.0)));
    assert!(o.dead_remat_defs.iter().any(|&(v, _)| v == derived.0));
    assert!(!o.dead_remat_defs.iter().any(|&(v, _)| v == base.0));
}

#[test]
fn remat_base_falls_back_when_base_is_spilled_or_dead() {
    let [base, derived, k1, k2, res] = vregs();
    let mut p = build(5, 4, vec![blk0(&[], &[TI::Const(base, 500), TI::AddImm(derived, base, 24), TI::Const(k1, 11), TI::Const(k2, 22), TI::Call, TI::Out(k1), TI::Out(k2), TI::Op(res, derived, k1, 0), TI::Out(res), TI::Ret], &[], &[])]);
    p.f.remat_base = vec![VReg(NONE); 5];
    p.f.remat_base[derived.index()] = base;
    let o = alloc_checked(&p, &env(4));
    assert!(!o.edits.iter().any(|e| matches!(e.from, Loc::RematBase(v, _) if v == derived.0)));
}

#[test]
fn non_commuting_reuse_avoids_rm_in_hints_and_recolor() {
    let [seed, x, y, z, w, k] = vregs();
    let p = build(6, 6, vec![blk(&[], vec![
        (TI::Const(seed, 7), 0), (TI::Mov(y, seed), INST_IS_MOVE), (TI::Const(x, 11), 0),
        (TI::Op(z, x, y, 1), INST_REUSE_HINT), (TI::Mov(w, z), INST_IS_MOVE), (TI::Op(k, w, x, 0), INST_REUSE_HINT),
        (TI::Out(k), 0), (TI::Out(x), 0), (TI::Ret, 0),
    ], &[], &[])]);
    let o = alloc_checked(&p, &env(6));
    assert_ne!(reg_at(&p, &o, 3, 0), reg_at(&p, &o, 3, 2));

    let [ix, iy, px, py, cnt, z2, cnt2, cnt3] = vregs();
    let p_loop = build(8, 6, vec![
        blk0(&[], &[TI::Const(ix, 5), TI::Const(iy, 9), TI::Const(cnt, 4), TI::Jump], &[1], &[ix, iy, cnt]),
        blk0(&[px, py, cnt2], &[TI::CondBr(cnt2)], &[2, 3], &[]),
        blk(&[], vec![(TI::Op(z2, px, py, 3), INST_REUSE_HINT), (TI::AddImm(cnt3, cnt2, u64::MAX), 0), (TI::Jump, 0)], &[1], &[px, z2, cnt3]),
        blk0(&[], &[TI::Out(px), TI::Out(py), TI::Ret], &[], &[]),
    ]);
    let o_loop = alloc_checked(&p_loop, &env(6));
    let op_idx = p_loop.f.blocks[2].inst_start as usize;
    assert_ne!(reg_at(&p_loop, &o_loop, op_idx, 0), reg_at(&p_loop, &o_loop, op_idx, 2));

    let [sx, sy, sz] = vregs();
    let tight = build(3, 2, vec![blk(&[], vec![
        (TI::Const(sx, 10), 0), (TI::Const(sy, 3), 0), (TI::Op(sz, sx, sy, 1), INST_REUSE_HINT), (TI::Out(sz), 0), (TI::Out(sx), 0), (TI::Ret, 0),
    ], &[], &[])]);
    assert_eq!(alloc_checked(&tight, &env(2)).num_spill_slots, 0);
}

#[test]
fn cheap_remat_value_keeps_no_callee_saved_register_across_a_call() {
    let [k] = vregs();
    for cheap in [false, true] {
        let mut p = build(1, 4, vec![blk0(&[], &[TI::Const(k, 7), TI::Out(k), TI::Call, TI::Out(k), TI::Ret], &[], &[])]);
        p.f.remat = vec![true];
        p.f.cheap_remat = cheap;
        let e = env(4);
        let o = alloc_checked(&p, &e);
        assert_eq!(o.used.intersect(e.callee_saved).is_empty(), cheap);
    }
}

#[test]
fn cheap_remat_value_read_by_a_call_keeps_a_register_through_it() {
    let [k, x, y] = vregs();
    let shapes: [&[TI]; 5] = [
        &[TI::Const(k, 7), TI::CallR(k), TI::CallR(k), TI::Ret],
        &[TI::Const(k, 7), TI::CallR(k), TI::CallR(k), TI::Out(k), TI::Ret],
        &[TI::Const(k, 7), TI::CallR(k), TI::Call, TI::CallR(k), TI::Out(k), TI::Ret],
        &[TI::Const(k, 7), TI::Call, TI::CallR(k), TI::Call, TI::CallR(k), TI::Ret],
        &[TI::Const(x, 9), TI::AddImm(y, x, 1), TI::Const(k, 7), TI::CallR(k), TI::CallR(k), TI::Out(y), TI::Out(k), TI::Ret],
    ];
    for nregs in [3, 4, 6] {
        for (si, shape) in shapes.iter().enumerate() {
            for cheap in [false, true] {
                let mut p = build(3, nregs, vec![blk0(&[], shape, &[], &[])]);
                p.f.remat = vec![true, false, false];
                p.f.cheap_remat = cheap;
                let (mut ra, mut o, e) = (RegAllocator::new(), RaOutput::default(), env(nregs));
                ra.run(&p.f, &e, &mut o).unwrap();
                assert_eq!(run_alloc::<1>(&p, &o, &e, 1), run_ref::<1>(&p), "shape {si} nregs {nregs} cheap {cheap}");
                if cheap && si == 2 {
                    assert!(!ra.intervals.iter().any(|it| it.vreg == 0 && it.reg != NO_REG && it.covers(5)));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Range scan tests

mod range_scan_tests {
    use super::*;

    fn rs(v: &[(u32, u32)]) -> Vec<Range> { v.iter().map(|&(from, to)| Range { from, to }).collect() }

    fn naive(a: &[Range], b: &[Range], from: u32) -> Option<u32> {
        let covers = |l: &[Range], p: u32| l.iter().any(|r| r.from <= p && p < r.to);
        let end = a.iter().chain(b).map(|r| r.to).max().unwrap_or(0);
        (from..end).find(|&p| covers(a, p) && covers(b, p))
    }

    #[test]
    fn overlap_at_from_is_found_whatever_the_bound() {
        let (a, cur) = (rs(&[(0, 4), (10, 20)]), rs(&[(12, 14), (16, 30)]));
        assert_eq!(next_intersection(&a, &cur, 12), Some(12));
        assert_eq!(next_intersection_below(&a, &cur, 12, 13), Some(12));
        assert_eq!((next_intersection_below(&a, &cur, 12, 12), next_intersection_below(&a, &cur, 12, 0)), (None, None));
    }

    #[test]
    fn intersection_at_or_after_the_bound_is_skipped() {
        let (a, cur) = (rs(&[(0, 10), (40, 50)]), rs(&[(20, 60)]));
        assert_eq!((next_intersection(&a, &cur, 20), next_intersection_below(&a, &cur, 20, 41)), (Some(40), Some(40)));
        assert_eq!((next_intersection_below(&a, &cur, 20, 40), next_intersection_below(&a, &cur, 20, 30)), (None, None));
    }

    #[test]
    fn holes_and_touching_ends_do_not_intersect() {
        let (a, cur) = (rs(&[(0, 10), (20, 30)]), rs(&[(10, 20)]));
        assert_eq!((next_intersection(&a, &cur, 10), next_intersection(&cur, &a, 10)), (None, None));
        let cur = rs(&[(10, 21)]);
        assert_eq!((next_intersection(&a, &cur, 10), next_intersection_below(&a, &cur, 10, 21), next_intersection_below(&a, &cur, 10, 20)), (Some(20), Some(20), None));
        let a: Vec<Range> = (0..100).map(|k| Range { from: 4 * k, to: 4 * k + 2 }).collect();
        let b: Vec<Range> = (0..100).map(|k| Range { from: 4 * k + 2, to: 4 * k + 4 }).collect();
        assert_eq!(next_intersection(&a, &b, 0), None);
        assert_eq!(next_intersection(&a, &rs(&[(2, 4), (397, 399)]), 0), Some(397));
    }

    #[test]
    fn matches_a_position_by_position_scan() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let list = |rng: &mut Rng| {
            let (mut v, mut p) = (Vec::new(), rng.below(6) as u32);
            for _ in 0..rng.below(12) {
                let len = 1 + rng.below(5) as u32;
                v.push(Range { from: p, to: p + len });
                p += len + 1 + rng.below(6) as u32;
            }
            v
        };
        for _ in 0..20_000 {
            let (a, b, from, limit) = (list(&mut rng), list(&mut rng), rng.below(60) as u32, rng.below(80) as u32);
            let want = naive(&a, &b, from);
            assert_eq!(next_intersection(&a, &b, from), want);
            assert_eq!(next_intersection_below(&a, &b, from, limit), want.filter(|&p| p < limit));
            for i in 0..=a.len() {
                let pos = rng.below(70) as u32;
                assert_eq!(seek_range(&a, i, pos), i + a[i..].iter().position(|r| r.to > pos).unwrap_or(a.len() - i));
                assert_eq!(seek_hint(&a, rng.below(16) as u32, pos), a.iter().position(|r| r.to > pos).unwrap_or(a.len()));
                assert_eq!(next_intersection_hinted(&a, rng.below(16) as u32, &b, from, limit), want.filter(|&p| p < limit));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Copy optimization tests

mod copy_optimization_tests {
    use super::*;

    #[test]
    fn argument_register_can_hold_a_value_still_used_at_the_call() {
        let mut g = RaBuilder::new();
        let (val, arg, clob) = (g.v(), PReg(0), g.clob(&[PReg(0)]));
        let e = RegEnv { allocatable: [vec![PReg(1), PReg(0)], vec![]], callee_saved: pset(&[PReg(1)]), partially_saved: PRegSet::EMPTY, vector_units: 2 };
        g.blk().def(val).mov(arg, val).op(&[(val.into(), Use), (arg.into(), Use)], 0, clob);
        let (_, out) = g.run(&e);
        assert_eq!((out.allocs, out.edits.is_empty(), out.used.contains(PReg(1))), (vec![PReg(0); 5], true, false));
        g.uses(&[val]);
        let (_, out) = g.run(&e);
        assert_eq!((out.allocs, out.edits.is_empty()), (vec![PReg(1), PReg(0), PReg(1), PReg(1), PReg(0), PReg(1)], true));
    }

    #[test]
    fn argument_copy_preserves_other_fixed_values_before_and_after_it() {
        let e = int_env(2);
        for prior_use in [false, true] {
            let mut g = RaBuilder::new();
            let (val, arg) = (g.v(), PReg(0));
            g.blk().def(val);
            if prior_use { g.op(&[(arg.into(), Use)], 0, NO_CLOBBER); }
            g.mov(arg, val).op(&[(arg.into(), Use), (val.into(), Use)], 0, NO_CLOBBER);
            if !prior_use { g.op(&[(arg.into(), EarlyDef), (val.into(), Use)], 0, NO_CLOBBER); }
            let (_, out) = g.run(&e);
            assert_eq!((out.allocs[0], out.allocs.last(), out.edits.is_empty()), (PReg(1), Some(&PReg(1)), true));
        }
    }

    fn copy_group() -> RegAllocator {
        let mut a = RegAllocator::new();
        a.fixed.resize_with(PREG_LIMIT as usize, Vec::new);
        a.fixed_copy.resize(4, None);
        for (id, (reg, from, to)) in [(0, 0, 4), (0, 8, 12), (1, 2, 6), (1, 10, 14)].into_iter().enumerate() {
            a.intervals.push(Interval { vreg: id as u32, class: RegClass::Int, ranges: smallvec::smallvec![Range { from, to }], use_range: 0..0, reg, spilled: false, lazy_until: 0, scan: 0 });
        }
        a.copy_links = vec![
            CopyLink { from: PREG_LIMIT, to: PREG_LIMIT + 1, weight: 1 },
            CopyLink { from: PREG_LIMIT, to: 1, weight: 1 },
            CopyLink { from: PREG_LIMIT + 1, to: 1, weight: 1 },
        ];
        a.affinity_start = vec![0, 2, 4, 4, 4];
        a.affinities = vec![(PREG_LIMIT + 1, 1), (1, 1), (PREG_LIMIT, 1), (1, 1)];
        a
    }

    #[test]
    fn coalesced_group_swaps_with_two_blockers() {
        let (mut a, mut occ) = (copy_group(), Vec::new());
        a.recolor_groups(&mut occ, &mut CopyScores::new(), false);
        assert_eq!(a.intervals.iter().map(|it| it.reg).collect::<Vec<_>>(), [1, 1, 0, 0]);
        assert_eq!(occ[0].iter().map(|&(_, id)| id).collect::<Vec<_>>(), [2, 3]);
        assert_eq!(occ[1].iter().map(|&(_, id)| id).collect::<Vec<_>>(), [0, 1]);
    }

    #[test]
    fn copy_group_swap_respects_fixed_registers_and_hot_copies() {
        for fixed in [false, true] {
            let (mut a, mut occ) = (copy_group(), Vec::new());
            if fixed {
                a.fixed[0].push(Range { from: 4, to: 5 });
                a.fixed_nonempty.insert(PReg(0));
            } else {
                a.affinities.push((1, 4));
                a.affinity_start[3..].fill(5);
            }
            a.build_occ(&mut occ);
            assert!(!a.swap_copy_group(&mut occ, &[0, 1], 0, 1));
            assert_eq!(a.intervals.iter().map(|it| it.reg).collect::<Vec<_>>(), [0, 0, 1, 1]);
        }
    }

    #[test]
    fn callee_pair_mate_is_free_for_recolor() {
        let mut a = RegAllocator::default();
        let e = RegEnv { allocatable: [vec![PReg(0), PReg(19), PReg(20)], vec![]], callee_saved: pset(&[PReg(19), PReg(20)]), partially_saved: PRegSet::EMPTY, vector_units: 2 };
        a.set_callee_pairs(&[(PReg(19), PReg(20))], &e);
        assert_eq!((a.callee_mate(PReg(19)), a.callee_mate(PReg(20)), a.callee_mate(PReg(21))), (Some(PReg(20)), Some(PReg(19)), None));
        a.intervals.push(Interval { vreg: 0, class: RegClass::Int, reg: NO_REG, spilled: false, ranges: smallvec::smallvec![Range { from: 0, to: 2 }], use_range: 0..0, scan: 0, lazy_until: 0 });
        a.last_reg = vec![NO_REG];
        a.copy_class = vec![0];
        a.class_reg = vec![NO_REG];
        a.assign(0, PReg(19), &e);
        assert!(a.used_callee.contains(PReg(19)) && a.used_callee.contains(PReg(20)));
    }
}

// ---------------------------------------------------------------------------
// Hotness & eviction heuristic tests

mod hotness_eviction_tests {
    use super::*;

    fn spill_moves_in(f: &RaFunc, out: &RaOutput, b: usize) -> (usize, usize) {
        let bl = &f.blocks[b];
        let count = |store: bool| {
            out.edits.iter().filter(|e| (bl.inst_start..bl.inst_end).contains(&e.gap) && matches!(if store { e.to } else { e.from }, Loc::Stack(_))).count()
        };
        (count(true), count(false))
    }

    fn hot_stack_edits<'a>(f: &RaFunc, out: &'a RaOutput, from_b: usize, to_b: usize) -> Vec<&'a Edit> {
        let (s, e) = (f.blocks[from_b].inst_start, f.blocks[to_b].inst_end);
        out.edits.iter().filter(|ed| ed.gap >= s && ed.gap < e && (matches!(ed.from, Loc::Stack(_)) || matches!(ed.to, Loc::Stack(_)))).collect()
    }

    #[test]
    fn cold_block_does_not_evict_hot_loop_registers() {
        let mut g = RaBuilder::new();
        let [a, b, t0, t1] = g.vs();
        g.blk().defs(&[a, b]).edge(1, &[]);
        g.blk().uses(&[a, b]).uses(&[a, b]).succ(&[2, 3]);
        g.cold().defs(&[t0, t1]).uses(&[t1]).uses(&[t0]).succ(&[4]);
        g.blk().uses(&[a, b]).succ(&[4]);
        g.blk().uses(&[a, b]).succ(&[5, 6]);
        g.blk().edge(1, &[]);
        g.blk().uses(&[a, b]);
        let (ra, out) = g.run(&int_env(3));
        assert_eq!((ra.block_weight[2], ra.loop_inner[2], ra.spill_slot[a.index()], ra.spill_slot[b.index()]), (0, NONE, NONE, NONE));
        assert_ne!(ra.spill_slot[t0.index()], NONE);
        assert!(out.edits.iter().all(|e| ra.inst_block[e.gap as usize] == 2), "{:?}", out.edits);

        // Cold backedge laid out at the end must not extend hot loop_end.
        let mut g2 = RaBuilder::new();
        let [h0, h1, h2, cold_p, cold_arg] = g2.vs();
        g2.blk().defs(&[h0, h1, h2]).edge(1, &[]);
        g2.blk().uses(&[h0, h1, h2]).succ(&[2, 5]);
        g2.blk().uses(&[h0, h1, h2]).succ(&[3, 4]);
        g2.blk().edge(1, &[]);
        g2.blk().uses(&[h0, h1, h2]);
        g2.cold().def(cold_arg).edge(6, &[cold_arg]);
        g2.cold().params(&[cold_p]).nop().uses(&[cold_p]).succ(&[1]);
        let (ra2, _) = g2.run(&int_env(3));
        assert_eq!((ra2.loop_end[1], ra2.block_weight[5], ra2.block_weight[6]), (3, 0, 0));
    }

    #[test]
    fn vm_dispatch_rare_arm_spills_temp_not_hot_loop_state() {
        let mut g = RaBuilder::new();
        let [ip, sp, vm, t0, t1] = g.vs();
        g.blk().defs(&[ip, sp, vm]).edge(1, &[]);
        g.blk().uses(&[ip, sp, vm]).succ(&[2, 3, 4, 5, 6, 7]);
        for _ in 2..=4 { g.blk().uses(&[ip, sp, vm]).succ(&[1]); }
        g.blk().defs(&[t0, t1]).uses(&[t1]).uses(&[t0]).succ(&[1]);
        g.blk().uses(&[ip, sp, vm]).succ(&[1]);
        g.blk().uses(&[ip, sp, vm]);
        let (ra, out) = g.run(&int_env(4));
        for v in [ip, sp, vm] { assert_eq!(ra.spill_slot[v.index()], NONE, "\n{}", ra.dump()); }
        assert_ne!(ra.spill_slot[t0.index()], NONE);
        assert!(out.edits.iter().all(|e| ra.inst_block[e.gap as usize] == 5), "{:?}", out.edits);
    }

    #[test]
    fn all_tier2_eviction_always_makes_progress() {
        let mut g = RaBuilder::new();
        let [h0, h1, h2, cur] = g.vs();
        g.blk().defs(&[h0, h1, h2]).edge(1, &[]);
        g.blk().uses(&[h0, h1, h2]).succ(&[2, 3, 4, 5]);
        for _ in 2..=3 { g.blk().uses(&[h0, h1]).uses(&[h0, h0]).succ(&[1]); }
        g.blk().def_uses(cur, &[h0]).uses(&[cur]).succ(&[1]);
        g.blk().uses(&[h0, h1, h2]);
        let (ra, _) = g.run(&int_env(3));
        assert_eq!((ra.spill_slot[h0.index()], ra.spill_slot[h1.index()]), (NONE, NONE));
        assert_ne!(ra.spill_slot[h2.index()], NONE);
    }

    #[test]
    fn non_branching_loop_uses_furthest_next_use() {
        let mut g = RaBuilder::new();
        let [a, b, c, tmp, tmp2] = g.vs();
        g.blk().defs(&[a, b, c]).edge(1, &[]);
        g.blk().def_uses(tmp, &[a, b]).def_uses(tmp2, &[a, b]).uses(&[tmp, tmp2]).uses(&[a, b]).uses(&[c, c, c]).succ(&[2, 3]);
        g.blk().edge(1, &[]);
        g.blk().uses(&[a, b, c]);
        let (ra, _) = g.run(&int_env(4));
        assert!(!ra.loop_branching[1] && ra.spill_slot[tmp.index()] == NONE && ra.spill_slot[c.index()] != NONE);
    }

    #[test]
    fn branching_loop_header_uses_furthest_next_use() {
        let mut g = RaBuilder::new();
        let [a, b, c, tmp, tmp2] = g.vs();
        g.blk().defs(&[a, b, c]).edge(1, &[]);
        g.blk().def_uses(tmp, &[a, b]).def_uses(tmp2, &[a, b]).uses(&[tmp, tmp2]).uses(&[a, b]).succ(&[2, 3, 4]);
        g.blk().uses(&[c, c, c]).succ(&[1]);
        g.blk().uses(&[a, b]).succ(&[1]);
        g.blk().uses(&[a, b, c]);
        let (ra, _) = g.run(&int_env(4));
        assert!(ra.loop_branching[1] && ra.spill_slot[tmp.index()] == NONE && ra.spill_slot[c.index()] != NONE);
    }

    #[test]
    fn pgo_block_weight_scaling_handles_zero_and_u64_max_without_overflow() {
        assert_eq!((scale_pgo_weight(0, 0), scale_pgo_weight(0, u64::MAX), scale_pgo_weight(1, 100), scale_pgo_weight(100, 100)), (0, 0, 1, 100));
        let ws = [1, 1_000, 1_000_000, u64::MAX].map(|c| scale_pgo_weight(c, u64::MAX));
        assert!(0 < ws[0] && ws[0] < ws[1] && ws[1] < ws[2] && ws[2] < ws[3] && ws[3] <= MAX_PGO_BLOCK_WEIGHT);

        let mut g = RaBuilder::new();
        let [a, b, c] = g.vs();
        g.blk().defs(&[c, a, b]).succ(&[1, 2]);
        g.blk().uses(&[a, b]).succ(&[3]);
        g.blk().uses(&[c]).succ(&[3]);
        g.blk().uses(&[a]);
        g.f.block_pgo = vec![100, u64::MAX, 0, 100];
        let (ra, _) = g.run(&int_env(2));
        assert!(ra.block_weight[2] == 0 && ra.block_weight[1] > ra.block_weight[0] && ra.block_weight[1] <= MAX_PGO_BLOCK_WEIGHT);
        assert!(ra.spill_slot[a.index()] == NONE && ra.spill_slot[b.index()] == NONE && ra.spill_slot[c.index()] != NONE);
    }

    #[test]
    fn dormant_live_through_value_evicts_before_inner_loop_temp() {
        let mut g = RaBuilder::new();
        let [dormant, a, b, tmp] = g.vs();
        g.blk().defs(&[dormant, a, b]).succ(&[1]);
        g.blk().uses(&[a]).succ(&[2, 3, 4]);
        g.blk().def_uses(tmp, &[a]).uses(&[b]).uses(&[tmp, a]).succ(&[1]);
        g.blk().uses(&[b]).succ(&[1]);
        g.blk().edge(5, &[]);
        g.blk().uses(&[dormant, dormant, dormant]).succ(&[6, 7]);
        g.blk().edge(5, &[]);
        g.blk().uses(&[a, b, dormant]);
        let (ra, _) = g.run(&int_env(3));
        assert!(ra.loop_branching[1] && ra.spill_slot[tmp.index()] == NONE && ra.spill_slot[dormant.index()] != NONE);
    }

    #[test]
    fn sink_spill_stores_sinks_adjacent_slots_when_no_pairs_or_colder() {
        let mut g = RaBuilder::new();
        let _ = g.vs::<2>();
        g.blk().nop().nop().succ(&[1, 2]);
        g.blk().nop();
        g.blk().nop().nop();
        let mut out = RaOutput {
            edits: vec![mv(1, rloc(0), Loc::Stack(0)), mv(1, rloc(1), Loc::Stack(1)), mv(3, Loc::Stack(0), rloc(0)), mv(3, Loc::Stack(1), rloc(1))],
            num_spill_slots: 2,
            ..Default::default()
        };
        sink_spill_stores_with(&g.f, &int_env(4), &[10, 10, 1], false, &mut out);
        assert!(out.edits.iter().filter(|e| matches!(e.to, Loc::Stack(_))).all(|e| e.gap >= 3), "{:?}", out.edits);
    }

    #[test]
    fn fast_mode_allocates_and_colors_large_spill_frames() {
        let e = int_env(3);
        let mut g = RaBuilder::new();
        let c = g.clob(&[PReg(0), PReg(1), PReg(2)]);
        g.blk();
        for _ in 0..40 { let v = g.v(); g.def(v).call(c).uses(&[v]); }
        let (mut ra, mut out) = g.run_with(&e, |ra| ra.set_fast(true));
        assert!(out.allocs.len() == g.f.operands.len() && out.edits.is_sorted_by_key(|e| e.gap) && out.num_spill_slots <= 4);

        let mut sm = RaBuilder::new();
        let cs = sm.clob(&[PReg(0), PReg(1), PReg(2)]);
        let [a, b] = sm.vs();
        sm.blk().defs(&[a, b]).call(cs).uses(&[a, b]);
        ra.run(&sm.f, &e, &mut out).unwrap();
        assert!(out.allocs.len() == sm.f.operands.len() && out.edits.is_sorted_by_key(|e| e.gap) && out.num_spill_slots >= 2);
    }

    #[test]
    fn fast_mode_clears_stale_float_recolor_state() {
        let mut e = int_env(2);
        e.allocatable[RegClass::Float.bank()] = vec![PReg(16), PReg(17)];
        let mut big = RaBuilder::new();
        let [a, b] = big.vcs(RegClass::Vector);
        big.blk().defs(&[a, b]);
        let mut chain = vec![a, b];
        for _ in 0..4 {
            let next = big.vc(RegClass::Vector);
            let prev = *chain.last().unwrap();
            big.mov(next, prev);
            chain.push(next);
        }
        big.op(&[(PReg(16).into(), Def), (chain[0].into(), Use)], 0, NO_CLOBBER)
            .op(&[(PReg(17).into(), Def), (chain[1].into(), Use)], 0, NO_CLOBBER)
            .mov(PReg(16), *chain.last().unwrap());
        let (mut ra, mut out) = big.run_with(&e, |ra| ra.set_fast(false));
        assert!(!ra.before_float_recolor.is_empty());

        ra.set_fast(true);
        assert!(ra.before_float_recolor.is_empty());
        let mut sm = RaBuilder::new();
        let [a, b, p0, p1] = sm.vcs(RegClass::Vector);
        sm.blk().mov(a, PReg(16)).mov(b, PReg(17)).edge(1, &[b, a]);
        sm.blk().params(&[p0, p1]).mov(PReg(16), p0).mov(PReg(17), p1);
        ra.run(&sm.f, &e, &mut out).unwrap();
        assert!(ra.before_float_recolor.is_empty() && out.allocs.len() == sm.f.operands.len());
    }

    #[test]
    fn branching_loop_spills_single_use_params_and_trims_dead_tails() {
        let e = RegEnv { allocatable: [(0..4).map(PReg).collect(), vec![]], callee_saved: pset(&[PReg(2), PReg(3)]), partially_saved: PRegSet::EMPTY, vector_units: 2 };
        let mut g = RaBuilder::new();
        let clob = g.clob(&[PReg(0), PReg(1)]);
        let (init, params) = (g.vn(5), g.vn(5));
        g.blk().defs(&init).edge(1, &init);
        let (t1, t2) = (g.v(), g.v());
        g.blk().params(&params).def_uses(t1, &[params[0]]).uses(&[t1]).succ(&[2]);
        g.blk().def_uses(t2, &[params[1]]).uses(&[t2]).succ(&[3, 4, 5, 6]);
        for use_p in [params[2], params[3], params[4], params[0]] {
            let u = g.v();
            g.blk().def_uses(u, &[use_p]).call(clob).uses(&[u]).edge(1, &params);
        }
        let (ra, out) = g.run_with(&e, |ra| ra.set_branching_loop_heuristics(true));
        assert!(ra.loop_spine[1] && ra.loop_spine[2] && ra.loop_many_params[1]);
        assert!(ra.spill_slot[params[0].index()] == NONE && ra.spill_slot[params[1].index()] == NONE && ra.spill_slot[params[2].index()] != NONE);
        for (arm, max_reloads) in [(4usize, 1usize), (5, 1), (6, 0)] {
            let n = out.edits.iter().filter(|e| e.gap == g.f.blocks[arm].inst_start && matches!(e.from, Loc::Stack(_))).count();
            assert!(n <= max_reloads, "arm {arm}: {n} > {max_reloads}");
        }
        let (ra_off, out_off) = g.run(&e);
        assert!(ra_off.loop_spine.is_empty() && ra_off.loop_many_params.is_empty());
        assert_eq!(ra_off.vreg_hot_flags[params[1].index()] & VREG_USED_IN_HEADER, 0);
        let w_hdr = ra_off.block_weight[1];
        assert_eq!((ra_off.hot_tier(params[1].0, w_hdr, 1, 1, true), ra_off.hot_tier(params[2].0, w_hdr, 1, 1, true)), (1, 1));
        assert_eq!((ra.hot_tier(params[1].0, ra.block_weight[1], 1, 1, true), ra.hot_tier(params[2].0, ra.block_weight[1], 1, 1, true)), (3, 0));
        assert_ne!((out.allocs, out.edits), (out_off.allocs, out_off.edits));
        let (_, out_fast) = g.run_with(&e, |ra| { ra.set_branching_loop_heuristics(true); ra.set_fast(true); });
        assert!(out_fast.edits.is_sorted_by_key(|e| e.gap));
    }

    #[test]
    fn hot_block_arg_only_interval_stays_in_register_before_cold_calls() {
        let e = RegEnv { allocatable: [(0..4).map(PReg).collect(), vec![]], callee_saved: pset(&[PReg(3)]), partially_saved: PRegSet::EMPTY, vector_units: 2 };
        let mut g = RaBuilder::new();
        let clob = g.clob(&[PReg(0), PReg(1), PReg(2)]);
        let [hold, init, hdr, mid, cond] = g.vs();
        g.blk().defs(&[hold, init]).edge(1, &[init]);
        g.blk().params(&[hdr]).def_uses(cond, &[hdr, hold]).uses(&[cond]).succ(&[2, 11]);
        g.blk().edge(3, &[hdr]);
        g.blk().params(&[mid]).uses(&[cond]).succ(&[4, 6]);
        g.blk().uses(&[hold]).succ(&[9, 5]);
        g.blk().edge(8, &[]);
        g.blk().uses(&[hold]).succ(&[10, 7]);
        g.blk().edge(8, &[]);
        g.blk().uses(&[hold]).edge(1, &[mid]);
        g.cold().call(clob).edge(8, &[]);
        g.cold().call(clob).edge(8, &[]);
        g.blk().uses(&[hold]);
        let (ra, out) = g.run(&e);
        assert!(hot_stack_edits(&g.f, &out, 1, 8).is_empty(), "{:?}\n{}", out.edits, ra.dump());
    }

    #[test]
    fn hot_block_arg_only_interval_outranks_remat_constant_under_pressure() {
        let mut g = RaBuilder::new();
        let [k, init, hdr, mid, t1, t2, t3, c] = g.vs();
        g.remat(&[k]);
        g.blk().defs(&[k, init]).edge(1, &[init]);
        g.blk().params(&[hdr]).def_uses(c, &[hdr, k]).uses(&[c]).succ(&[2, 4]);
        g.blk().edge(3, &[hdr]);
        g.blk().params(&[mid]).defs(&[t1, t2]).def_uses(t3, &[t1, t2]).uses(&[t3]).succ(&[1]).args(&[mid]);
        g.blk().uses(&[k]);
        let (ra, _) = g.run(&int_env(3));
        assert_eq!(ra.spill_slot[mid.index()], NONE, "\n{}", ra.dump());
    }

    #[test]
    fn sink_spill_stores_colder_boundary_respects_restore_and_side_entries() {
        let (r0, r1, e) = (PReg(0), PReg(1), int_env(2));
        let run_case = |restore_r0: bool, side_entry: bool| {
            let mut g = RaBuilder::new();
            let clob = g.clob(&[r0]);
            g.blk().def(r0).nop().succ(&[1, 2]);
            g.blk().call(clob).edge(2, &[]);
            g.blk().op(&[(r1.into(), Use)], 0, NO_CLOBBER).succ(&[3, 4]);
            g.blk().op(&[(r0.into(), Use)], 0, NO_CLOBBER).edge(4, &[]);
            g.blk().nop();
            if side_entry { g.blk().edge(2, &[]); }
            let mut out = RaOutput {
                allocs: vec![r0, r1, r0],
                edits: vec![
                    mv(g.f.blocks[0].inst_start + 1, Loc::Reg(r0), Loc::Stack(0)),
                    mv(g.f.blocks[1].inst_end - 1, Loc::Stack(0), Loc::Reg(if restore_r0 { r0 } else { r1 })),
                    mv(g.f.blocks[3].inst_start, Loc::Stack(0), Loc::Reg(r0)),
                ],
                used: pset(&[r0, r1]),
                num_spill_slots: 1,
                dead_remat_defs: Vec::new(),
            };
            let weights: &[u32] = if side_entry { &[16, 0, 16, 0, 16, 16] } else { &[16, 0, 16, 0, 16] };
            sink_spill_stores_with(&g.f, &e, weights, false, &mut out);
            let stores: Vec<u32> = out.edits.iter().filter(|ed| ed.to == Loc::Stack(0)).map(|ed| ed.gap).collect();
            (g.f, stores)
        };
        let (f, st) = run_case(true, false);
        assert!(st.contains(&f.blocks[1].inst_start) && st.contains(&f.blocks[3].inst_start) && !st.contains(&(f.blocks[0].inst_start + 1)));
        for (restore, side) in [(false, false), (true, true)] {
            let (f, st) = run_case(restore, side);
            assert!(st.contains(&(f.blocks[0].inst_start + 1)));
        }
    }

    #[test]
    fn share_slots_keeps_cold_only_reg_edge_slots_separate_for_sinking() {
        let e = RegEnv { allocatable: [(0..4).map(PReg).collect(), vec![]], callee_saved: pset(&[PReg(3)]), partially_saved: PRegSet::EMPTY, vector_units: 2 };
        let mut g = RaBuilder::new();
        let clob = g.clob(&[PReg(0), PReg(1), PReg(2)]);
        let [hold, init, hdr, cond, esc, push] = g.vs();
        g.blk().defs(&[hold, init]).edge(1, &[init]);
        g.blk().params(&[hdr]).def_uses(cond, &[hdr, hold]).uses(&[cond]).succ(&[2, 3, 12]);
        g.blk().edge(4, &[hdr]);
        g.blk().edge(7, &[hdr]);
        g.blk().params(&[esc]).uses(&[hold]).succ(&[10, 5]);
        g.blk().edge(6, &[]);
        g.blk().uses(&[hold]).edge(7, &[esc]);
        g.blk().params(&[push]).uses(&[hold]).succ(&[11, 8]);
        g.blk().edge(9, &[]);
        g.blk().uses(&[hold]).edge(1, &[push]);
        g.cold().call(clob).edge(6, &[]);
        g.cold().call(clob).edge(9, &[]);
        g.blk().uses(&[hold]);
        let (ra, out) = g.run(&e);
        assert!(hot_stack_edits(&g.f, &out, 1, 9).is_empty(), "{:?}\n{}", out.edits, ra.dump());
    }

    #[test]
    fn outer_block_arg_only_value_does_not_evict_outer_reg_used_value_in_inner_loop() {
        let mut g = RaBuilder::new();
        let [reg_used, init_arg, arg_only, b4_p, t1, t2, t3, out_v] = g.vs();
        g.blk().defs(&[reg_used, init_arg]).edge(1, &[init_arg]);
        g.blk().params(&[arg_only]).edge(2, &[]);
        g.blk().defs(&[t1, t2]).def_uses(t3, &[t1, t2]).uses(&[t3]).succ(&[3, 4]);
        g.blk().edge(2, &[]);
        g.blk().edge(5, &[arg_only]);
        g.blk().params(&[b4_p]).def_uses(out_v, &[reg_used, b4_p]).uses(&[out_v, reg_used]).succ(&[6, 7]);
        g.blk().edge(1, &[b4_p]);
        g.blk().uses(&[reg_used]);
        let (ra, _) = g.run(&int_env(3));
        assert!(ra.spill_slot[reg_used.index()] == NONE && ra.spill_slot[arg_only.index()] != NONE, "\n{}", ra.dump());
    }

    #[test]
    fn past_last_reg_use_with_remaining_block_arg_is_evicted_before_live_reg_use() {
        let mut g = RaBuilder::new();
        let [past, live, t1, t2, t3, exit_p] = g.vs();
        g.blk().edge(1, &[]);
        g.blk().defs(&[past, live]).def_uses(t1, &[past]).def(t2).def_uses(t3, &[t1, t2]).uses(&[t3]).succ(&[2, 3]);
        g.blk().edge(4, &[past]);
        g.blk().uses(&[live]).succ(&[1]);
        g.blk().params(&[exit_p]).uses(&[exit_p]);
        let (ra, _) = g.run(&int_env(3));
        assert!(ra.spill_slot[live.index()] == NONE && ra.spill_slot[past.index()] != NONE, "\n{}", ra.dump());
    }

    fn carried_and_invariant_loop(arms: usize) -> RaBuilder {
        let mut g = RaBuilder::new();
        let [x, y, a0, b0, c0, a, b, c, t, u, a1, b1, c1] = g.vs();
        g.blk().defs(&[x, y, a0, b0, c0]).edge(1, &[a0, b0, c0]);
        g.blk().params(&[a, b, c]).def(t).def_uses(u, &[t]).uses(&[t, u]).uses(&[x]).uses(&[y]);
        for (new, old) in [(a1, a), (b1, b), (c1, c)] { g.def_uses(new, &[old]); }
        g.nop();
        for k in 0..=arms { g.f.add_succ(2 + k as u32); }
        for _ in 0..arms { g.blk().edge(1, &[a1, b1, c1]); }
        g.blk().uses(&[a1, b1, c1]);
        g
    }

    #[test]
    fn loop_spill_costs_evict_invariants_before_loop_carried_values() {
        let g = carried_and_invariant_loop(1);
        let turn = |costs: bool| {
            let (ra, out) = g.run_with(&int_env(5), |ra| ra.set_loop_spill_costs(costs));
            let ((s1, r1), (s2, r2)) = (spill_moves_in(&g.f, &out, 1), spill_moves_in(&g.f, &out, 2));
            assert_eq!(ra.int_loop_spill_weight(&out), 4 * (s1 + r1 + s2 + r2) as u64);
            (s1 + s2, r1 + r2)
        };
        assert!(turn(false).0 > 0);
        assert_eq!(turn(true), (0, 2));
    }

    #[test]
    fn loop_spill_costs_keep_constants_that_the_loop_reads() {
        let mut g = RaBuilder::new();
        let [k, o, p0, p, t, u, p1] = g.vs();
        g.remat(&[k]);
        g.blk().defs(&[k, o, p0]).edge(1, &[p0]);
        g.blk().params(&[p]).def_uses(t, &[p]).def_uses(u, &[t]).uses(&[t, u]).uses(&[k]).def_uses(p1, &[p]).succ(&[2, 3]);
        g.blk().edge(1, &[p1]);
        g.blk().uses(&[o]);
        let (ra, out) = g.run_with(&int_env(4), |ra| ra.set_loop_spill_costs(true));
        let in_loop = g.f.blocks[1].inst_start..g.f.blocks[2].inst_end;
        assert!(!out.edits.iter().any(|e| in_loop.contains(&e.gap) && e.from != e.to), "{:?}\n{}", out.edits, ra.dump());
    }

    #[test]
    fn loop_spill_costs_leave_dispatch_loops_alone() {
        let loop_moves = |arms: usize, costs: bool| {
            let g = carried_and_invariant_loop(arms);
            let (_, out) = g.run_with(&int_env(5), |ra| ra.set_loop_spill_costs(costs));
            (1..2 + arms).map(|b| spill_moves_in(&g.f, &out, b)).collect::<Vec<_>>()
        };
        assert_ne!(loop_moves(MAX_TURN_ARMS - 1, false), loop_moves(MAX_TURN_ARMS - 1, true));
        assert_eq!(loop_moves(MAX_TURN_ARMS, false), loop_moves(MAX_TURN_ARMS, true));
    }

    #[test]
    fn cascading_branch_loop_prefers_shallower_fast_path_for_phi_coalescing() {
        let mut g = RaBuilder::new();
        let [v_fast, v_shared, v_arm2, v_arm3, v_arm4, phi, v_sum, v_next, v_init] = g.vs();
        g.blk().def(v_init).edge(1, &[v_init]);
        g.blk().params(&[v_sum]).def(v_fast).uses(&[v_fast]).succ(&[2, 3]);
        g.blk();
        let b2_gap = g.f.insts.len() as u32;
        g.edge(8, &[v_fast]);
        g.blk().def_uses(v_shared, &[v_fast]).uses(&[v_fast]).succ(&[4, 5]);
        g.blk().reuse(v_arm2, v_shared).edge(8, &[v_arm2]);
        g.blk().uses(&[v_fast]).succ(&[6, 7]);
        g.blk().reuse(v_arm3, v_shared).edge(8, &[v_arm3]);
        g.blk().def_uses(v_arm4, &[v_shared]).edge(8, &[v_arm4]);
        g.blk().params(&[phi]).def_uses(v_next, &[v_sum, phi]).succ(&[9, 10]);
        g.blk().edge(1, &[v_next]);
        g.blk().uses(&[v_next]);
        let (ra, out) = g.run(&int_env(4));
        assert!(ra.copy_weight[2] > ra.copy_weight[4] && ra.copy_weight[4] > ra.copy_weight[6]);
        assert_eq!(ra.last_reg[phi.index()], ra.last_reg[v_fast.index()], "\n{}", ra.dump());
        assert_eq!(out.edits.iter().filter(|e| e.gap == b2_gap).count(), 0);
    }
}
