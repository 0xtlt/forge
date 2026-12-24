//! Parallel-move sequentialization.

use crate::reg::PReg;

/// A value location after register allocation.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Loc {
    Reg(PReg),
    /// A spill slot: offset in 8-byte units from the start of the spill
    /// area (which the ISA aligns to 16 bytes). Values of class
    /// [`crate::RegClass::Vector`] take two units at an even index.
    Stack(u32),
    /// The ISA's reserved scratch register (an integer register wide enough
    /// to hold any 64-bit value). The register allocator never leaves a
    /// `Vector`-class move with this location: it breaks 128-bit cycles
    /// through a dedicated 16-byte spill slot instead.
    Scratch,
    /// A spilled rematerializable value (vreg number): a "load" from it
    /// recomputes the value (e.g. re-materializes a constant). Only ever a
    /// move source.
    Remat(u32),
    /// A spilled 1-input rematerializable value (vreg number, e.g. `AddImm` /
    /// `Lea`), recomputed from its base register (`Some(r)` = physical
    /// register `r`, `None` = [`Loc::Scratch`]). Only ever a move source.
    RematBase(u32, Option<PReg>),
}

impl Loc {
    /// The physical register read by this source location, if any.
    #[inline]
    pub fn read_reg(self) -> Option<PReg> {
        match self {
            Loc::Reg(r) | Loc::RematBase(_, Some(r)) => Some(r),
            _ => None,
        }
    }

    /// Whether this location reads or writes [`Loc::Scratch`].
    #[inline]
    pub fn uses_scratch(self) -> bool {
        matches!(self, Loc::Scratch | Loc::RematBase(_, None))
    }

    #[inline]
    fn reads(self, loc: Loc) -> bool {
        self == loc
            || match (self, loc) {
                (Loc::RematBase(_, Some(r)), Loc::Reg(d)) => r == d,
                (Loc::RematBase(_, None), Loc::Scratch) => true,
                _ => false,
            }
    }
}

/// Sequentializes the parallel move `moves` (`(src, dst, tag)` triples with
/// distinct destinations) and appends the result to `out`. `work` is
/// scratch space.
pub fn sequentialize<T: Copy + std::fmt::Debug>(
    moves: &[(Loc, Loc, T)],
    work: &mut Vec<(Loc, Loc, T)>,
    out: &mut Vec<(Loc, Loc, T)>,
) {
    sequence(moves, work, out, |_, _| false);
}

/// As in [`sequentialize`], with permission to reuse a completed register
/// copy when its tag describes the same value width as the pending read.
pub(crate) fn sequentialize_with_fanout<T: Copy + std::fmt::Debug + Eq>(
    moves: &[(Loc, Loc, T)],
    work: &mut Vec<(Loc, Loc, T)>,
    out: &mut Vec<(Loc, Loc, T)>,
) {
    sequence(moves, work, out, |a, b| a == b);
}

fn sequence<T: Copy + std::fmt::Debug>(
    moves: &[(Loc, Loc, T)],
    work: &mut Vec<(Loc, Loc, T)>,
    out: &mut Vec<(Loc, Loc, T)>,
    can_reuse: impl Fn(T, T) -> bool,
) {
    let start = out.len();
    work.clear();
    work.extend(moves.iter().copied().filter(|(s, d, _)| s != d));
    debug_assert!(
        {
            let mut ds: Vec<Loc> = work.iter().map(|m| m.1).collect();
            let n = ds.len();
            ds.sort_by_key(|l| format!("{l:?}"));
            ds.dedup();
            ds.len() == n
        },
        "parallel move with duplicate destinations: {moves:?}"
    );
    while !work.is_empty() {
        // Emit any move whose destination is not read by another pending move.
        let mut progressed = false;
        let mut i = 0;
        while i < work.len() {
            let d = work[i].1;
            if !work.iter().any(|m| m.0.reads(d)) {
                out.push(work.swap_remove(i));
                progressed = true;
            } else {
                i += 1;
            }
        }
        if progressed {
            continue;
        }
        // The remaining moves are cycles with one reader of each
        // destination. A completed fanout still holds the initial value
        // of that source, and its destination will not be written again.
        // Only search small bundles to bound the extra work.
        if moves.len() <= 32
            && let Some((reader, backup)) = out[start..].iter().find_map(|&(src, dst, tag)| {
                if !matches!(dst, Loc::Reg(_)) {
                    return None;
                }
                let reader = work.iter().position(|m| m.0 == src && can_reuse(tag, m.2))?;
                Some((reader, dst))
            })
        {
            work[reader].0 = backup;
            continue;
        }
        // Only cycles remain: save one destination in the scratch location
        // (with the tag of the value it holds, i.e. of a move reading it)
        // and redirect its readers.
        let d = work[0].1;
        let tag = work.iter().find(|m| m.0.reads(d)).map_or(work[0].2, |m| m.2);
        out.push((d, Loc::Scratch, tag));
        for m in work.iter_mut() {
            if m.0 == d {
                m.0 = Loc::Scratch;
            } else if let (Loc::RematBase(v, Some(r)), Loc::Reg(dr)) = (m.0, d)
                && r == dr
            {
                m.0 = Loc::RematBase(v, None);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(n: u8) -> Loc { Loc::Reg(PReg(n)) }

    fn sim(moves: &[(Loc, Loc)], addends: &[i64]) -> Vec<(Loc, Loc, ())> {
        let tagged: Vec<_> = moves.iter().map(|&(s, d)| (s, d, ())).collect();
        let (mut work, mut out) = (Vec::new(), Vec::new());
        sequentialize_with_fanout(&tagged, &mut work, &mut out);
        let key = |l: Loc| match l {
            Loc::Reg(p) => p.0 as usize,
            Loc::Stack(s) => 100 + s as usize,
            Loc::Scratch => 999,
            Loc::Remat(v) => 500 + v as usize,
            Loc::RematBase(_, _) => unreachable!(),
        };
        let eval = |st: &[i64], l: Loc| match l {
            Loc::RematBase(v, base) => st[key(base.map_or(Loc::Scratch, Loc::Reg))] + addends[v as usize],
            other => st[key(other)],
        };
        let mut st: Vec<i64> = (0..1000).map(|i| 100 + i as i64).collect();
        let init = st.clone();
        for &(s, d, _) in &out { st[key(d)] = eval(&st, s); }
        for &(s, d) in moves { assert_eq!(st[key(d)], eval(&init, s), "{moves:?} -> {out:?}"); }
        out
    }

    #[test]
    fn cycles_and_fanout() {
        for case in [
            &[(r(0), r(1)), (r(1), r(2)), (r(2), r(0))][..],
            &[(r(0), r(1)), (r(1), r(0))],
            &[(r(0), r(1)), (r(0), r(2)), (r(1), r(3)), (r(3), r(0))],
            &[(Loc::Stack(1), Loc::Stack(2)), (Loc::Stack(2), Loc::Stack(1)), (r(4), r(5))],
            &[(r(0), r(1)), (r(1), r(0)), (r(2), r(3)), (r(3), r(2))],
        ] { sim(case, &[]); }
    }

    #[test]
    fn scratch_save_takes_the_saved_value_tag() {
        let moves = [(r(0), r(1), true), (r(1), r(0), false)];
        let (mut work, mut out) = (Vec::new(), Vec::new());
        sequentialize(&moves, &mut work, &mut out);
        for &(s, d, t) in &out {
            let want = if d == Loc::Scratch { moves.iter().find(|m| m.0 == s) } else { moves.iter().find(|m| m.1 == d) };
            assert_eq!(t, want.unwrap().2, "{out:?}");
        }
    }

    #[test]
    fn cycle_reuses_fanout_destination() {
        assert_eq!(sim(&[(r(0), r(1)), (r(1), r(0)), (r(0), r(2))], &[]), [(r(0), r(2), ()), (r(1), r(0), ()), (r(2), r(1), ())]);
        let moves = [(r(0), r(1)), (r(1), r(2)), (r(2), r(0)), (r(1), r(3))];
        assert_eq!(sim(&moves, &[]).len(), moves.len());
    }

    #[test]
    fn cycle_does_not_reuse_narrower_fanout_or_previous_bundle() {
        let prior = (r(0), r(3), true);
        let (mut work, mut out) = (Vec::new(), vec![prior]);
        sequentialize_with_fanout(&[(r(0), r(1), true), (r(1), r(0), true), (r(0), r(2), false)], &mut work, &mut out);
        assert_eq!((out[0], out[1], out.len()), (prior, (r(0), r(2), false), 5));
        assert!(out[2..].iter().any(|&(_, d, tag)| d == Loc::Scratch && tag));
    }

    #[test]
    fn remat_base_respects_read_dependencies_and_cycles() {
        assert_eq!(std::mem::size_of::<Loc>(), 8);
        let rb = |v, p| Loc::RematBase(v, Some(PReg(p)));
        sim(&[(r(3), r(1)), (rb(0, 1), r(4))], &[16]);
        sim(&[(rb(0, 2), r(1)), (rb(1, 1), r(2))], &[16, 32]);
        sim(&[(rb(0, 2), r(1)), (r(1), r(2))], &[8]);
    }
}
