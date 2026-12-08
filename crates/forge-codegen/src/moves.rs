//! Parallel-move sequentialization.
//!
//! A parallel move `{d1 <- s1, d2 <- s2, ...}` reads every source before
//! writing any destination. [`sequentialize`] turns it into an equivalent
//! sequence of ordinary moves, breaking cycles with a single scratch
//! location ([`Loc::Scratch`], a register the ISA reserves for this). Each
//! move carries a tag (the register allocator uses the value's
//! [`crate::RegClass`], so the ISA knows how many bits to copy); the move
//! saving a location into the scratch gets the tag of the value it saves.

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

    fn run(moves: &[(Loc, Loc)]) -> Vec<(Loc, Loc, ())> {
        let mut out = Vec::new();
        let mut work = Vec::new();
        let tagged: Vec<(Loc, Loc, ())> = moves.iter().map(|&(s, d)| (s, d, ())).collect();
        sequentialize_with_fanout(&tagged, &mut work, &mut out);
        // Simulate.
        let key = |l: Loc| match l {
            Loc::Reg(p) => p.0 as usize,
            Loc::Stack(s) => 100 + s as usize,
            Loc::Scratch => 999,
            Loc::Remat(v) => 500 + v as usize,
            Loc::RematBase(_, _) => unreachable!("RematBase tested separately"),
        };
        let mut st: Vec<i64> = (0..1000).map(|i| i as i64).collect();
        let init = st.clone();
        for (s, d, _) in &out {
            st[key(*d)] = st[key(*s)];
        }
        for (s, d) in moves {
            assert_eq!(st[key(*d)], init[key(*s)], "{moves:?} -> {out:?}");
        }
        out
    }

    #[test]
    fn cycles_and_fanout() {
        let r = |n| Loc::Reg(PReg(n));
        run(&[(r(0), r(1)), (r(1), r(2)), (r(2), r(0))]);
        run(&[(r(0), r(1)), (r(1), r(0))]);
        run(&[(r(0), r(1)), (r(0), r(2)), (r(1), r(3)), (r(3), r(0))]);
        run(&[(Loc::Stack(1), Loc::Stack(2)), (Loc::Stack(2), Loc::Stack(1)), (r(4), r(5))]);
        run(&[(r(0), r(1)), (r(1), r(0)), (r(2), r(3)), (r(3), r(2)), (r(4), r(2))].iter().copied().filter(|m| m.1 != r(2) || m.0 == r(3)).collect::<Vec<_>>());
    }

    #[test]
    fn scratch_save_takes_the_saved_value_tag() {
        // r0 holds a "wide" value moving to r1; r1 holds a narrow value
        // moving to r0. Whatever is saved in the scratch keeps its own tag.
        let r = |n| Loc::Reg(PReg(n));
        let moves = [(r(0), r(1), true), (r(1), r(0), false)];
        let (mut work, mut out) = (Vec::new(), Vec::new());
        sequentialize(&moves, &mut work, &mut out);
        let wide_of = |l: Loc| moves.iter().find(|m| m.0 == l).unwrap().2;
        for &(s, d, t) in &out {
            if d == Loc::Scratch {
                assert_eq!(t, wide_of(s), "{out:?}");
            } else {
                assert_eq!(t, moves.iter().find(|m| m.1 == d).unwrap().2, "{out:?}");
            }
        }
    }

    #[test]
    fn cycle_reuses_fanout_destination() {
        let r = |n| Loc::Reg(PReg(n));
        assert_eq!(
            run(&[(r(0), r(1)), (r(1), r(0)), (r(0), r(2))]),
            [(r(0), r(2), ()), (r(1), r(0), ()), (r(2), r(1), ())]
        );
        let moves = [(r(0), r(1)), (r(1), r(2)), (r(2), r(0)), (r(1), r(3))];
        assert_eq!(run(&moves).len(), moves.len());
    }

    #[test]
    fn cycle_does_not_reuse_narrower_fanout_or_previous_bundle() {
        let r = |n| Loc::Reg(PReg(n));
        let cycle = [(r(0), r(1), true), (r(1), r(0), true)];
        let mut work = Vec::new();
        let prior = (r(0), r(3), true);
        let mut out = vec![prior];
        sequentialize_with_fanout(&[cycle[0], cycle[1], (r(0), r(2), false)], &mut work, &mut out);
        assert_eq!(out[0], prior);
        assert_eq!(out[1], (r(0), r(2), false));
        assert_eq!(out.len(), 5);
        assert!(out[2..].iter().any(|&(_, d, tag)| d == Loc::Scratch && tag));
    }

    #[test]
    fn remat_base_respects_read_dependencies_and_cycles() {
        assert_eq!(std::mem::size_of::<Loc>(), 8);
        let r = |n| Loc::Reg(PReg(n));
        let sim = |moves: &[(Loc, Loc, ())], addends: &[i64]| {
            let mut work = Vec::new();
            let mut out = Vec::new();
            sequentialize_with_fanout(moves, &mut work, &mut out);
            let mut regs = [0i64; 16];
            for (i, reg) in regs.iter_mut().enumerate() {
                *reg = 100 + i as i64;
            }
            let init = regs;
            let mut scratch = -1i64;
            for &(s, d, _) in &out {
                let val = match s {
                    Loc::Reg(p) => regs[p.0 as usize],
                    Loc::Scratch => scratch,
                    Loc::RematBase(v, Some(p)) => regs[p.0 as usize] + addends[v as usize],
                    Loc::RematBase(v, None) => scratch + addends[v as usize],
                    _ => unreachable!(),
                };
                match d {
                    Loc::Reg(p) => regs[p.0 as usize] = val,
                    Loc::Scratch => scratch = val,
                    _ => unreachable!(),
                }
            }
            for &(s, d, _) in moves {
                let want = match s {
                    Loc::Reg(p) => init[p.0 as usize],
                    Loc::RematBase(v, Some(p)) => init[p.0 as usize] + addends[v as usize],
                    _ => unreachable!(),
                };
                let Loc::Reg(p) = d else { unreachable!() };
                assert_eq!(regs[p.0 as usize], want, "{moves:?} -> {out:?}");
            }
        };
        // Non-cyclic: r1 is overwritten while r4 reads r1 via RematBase.
        sim(&[(r(3), r(1), ()), (Loc::RematBase(0, Some(PReg(1))), r(4), ())], &[16]);
        // Cycle: r1 <- r2 + 16, r2 <- r1 + 32.
        sim(
            &[
                (Loc::RematBase(0, Some(PReg(2))), r(1), ()),
                (Loc::RematBase(1, Some(PReg(1))), r(2), ()),
            ],
            &[16, 32],
        );
        // Mixed cycle: r1 <- r2 + 8, r2 <- r1.
        sim(&[(Loc::RematBase(0, Some(PReg(2))), r(1), ()), (r(1), r(2), ())], &[8]);
    }
}
