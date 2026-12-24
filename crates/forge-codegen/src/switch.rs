//! Target-independent switch lowering analysis: dense jump-table cluster
//! detection, binary/linear compare tree planning, power-of-two exponent
//! selection, and register-bitmap mask planning.

use forge_ir::{BinaryOp, BlockCall, Function, InstData, Type, Value};
use smallvec::SmallVec;

const NONE: u32 = u32::MAX;

/// Consecutive case values with the same destination.
#[derive(Clone, Copy)]
pub struct SwitchRange {
    pub lo: u64,
    pub hi: u64,
    pub dest: BlockCall,
}

#[derive(Clone, Copy)]
pub enum SwitchTest {
    Below(u64),
    BelowEq(u64),
    InRange(u64, u64),
}

#[derive(Clone, Copy)]
pub enum TreeNode {
    Cond { id: u32, test: SwitchTest, taken: u32, not_taken: u32 },
    Pivot { id: u32, pivot: u64, eq: u32, lt: u32, gt: u32 },
    JumpTable { id: u32, min: u64, span: u64, start: u32, len: u32, guard_miss: Option<u32> },
}

/// How a switch on powers of two finds the exponent of its selector.
#[derive(Copy, Clone)]
pub enum Pow2Sel {
    /// The selector is `1 << n`: `n` modulo the width.
    Count(Value),
    /// Its trailing zeros, when it has a single bit set.
    Ctz,
}

/// Finds the largest contiguous dense jump-table cluster `ranges[a..b]`
/// (`b - a >= min_ranges`, `span < 3 * n`, `span < 1 << 16`).
pub fn find_dense_cluster(ranges: &[SwitchRange], min_ranges: usize) -> Option<(usize, usize)> {
    let m = ranges.len();
    if !(min_ranges..=512).contains(&m) {
        return None;
    }
    let mut pref = SmallVec::<[u128; 64]>::with_capacity(m + 1);
    pref.push(0);
    for r in ranges {
        let len = u128::from(r.hi - r.lo) + 1;
        pref.push(pref.last().unwrap() + len);
    }
    let mut best: Option<(usize, usize)> = None;
    let mut best_len = min_ranges - 1;
    for i in 0..m {
        if m - i <= best_len {
            break;
        }
        let lo = ranges[i].lo;
        for j in (i + best_len + 1..=m).rev() {
            let span = ranges[j - 1].hi - lo;
            if span >= (1 << 16) {
                continue;
            }
            let n = pref[j] - pref[i];
            if u128::from(span) < 3 * n {
                best = Some((i, j));
                best_len = j - i;
                break;
            }
        }
    }
    best
}

/// Checks whether a switch whose keys within `arg`'s type are all powers of
/// two can dispatch on their exponents instead of a compare tree. Counts the
/// new use of `n` when selecting [`Pow2Sel::Count`].
#[allow(clippy::too_many_arguments)]
pub fn pow2_switch(
    f: &Function,
    cur_block: u32,
    inst_block: &[u32],
    fused: &[bool],
    uses: &mut [u32],
    arg: Value,
    cases: &[(u64, BlockCall)],
    iconst: impl Fn(Value) -> Option<u64>,
) -> Option<Pow2Sel> {
    let ty = f.value_type(f.resolve(arg));
    if !matches!(ty, Type::I8 | Type::I16 | Type::I32 | Type::I64) {
        return None;
    }
    let mut keys: SmallVec<[u64; 16]> = SmallVec::new();
    for &(key, _) in cases {
        if key > ty.mask() {
            continue;
        }
        if !key.is_power_of_two() {
            return None;
        }
        keys.push(u64::from(key.trailing_zeros()));
    }
    keys.sort_unstable();
    keys.dedup();
    if keys.len() < 3 || keys[keys.len() - 1] - keys[0] >= 3 * keys.len() as u64 {
        return None;
    }
    if let Some(d) = f.value_inst(f.resolve(arg))
        && inst_block[d.index()] == cur_block
        && !fused[d.index()]
        && let InstData::Binary { op: BinaryOp::Ishl, args: [one, n] } = *f.inst(d)
        && iconst(one) == Some(1)
        && matches!(f.value_type(f.resolve(n)), Type::I8 | Type::I16 | Type::I32 | Type::I64)
    {
        let n = f.resolve(n);
        uses[n.index()] += 1;
        return Some(Pow2Sel::Count(n));
    }
    (keys.len() >= 6).then_some(Pow2Sel::Ctz)
}

/// Checks whether `ranges` can lower to a register-bitmap test; returns
/// `Some(second_dest_index)` if so (`None` inside means all cases share one
/// destination, with misses going to `default`).
pub fn can_use_bitmap(
    ranges: &[SwitchRange],
    n: u64,
    exhaustive: bool,
    same_edge: impl Fn(BlockCall, BlockCall) -> bool,
) -> Option<Option<usize>> {
    let first = ranges.first()?;
    let span = ranges.last()?.hi - first.lo;
    let second = ranges.iter().position(|r| !same_edge(r.dest, first.dest));
    let full = span.checked_add(1) == Some(n);
    let ok = n >= 3
        && ranges.len() > 1
        && span < 64
        && second.is_none_or(|j| {
            ranges.len() > 2
                && (full || exhaustive)
                && ranges[j + 1..].iter().all(|r| same_edge(r.dest, first.dest) || same_edge(r.dest, ranges[j].dest))
        });
    ok.then_some(second)
}

/// Builds the 64-bit membership mask for `ranges` relative to `ranges[0].lo`,
/// discarding redundant edges other than index `0` and `second`.
pub fn bitmap_mask(
    ranges: &[SwitchRange],
    second: Option<usize>,
    same_edge: impl Fn(BlockCall, BlockCall) -> bool,
    mut discard: impl FnMut(BlockCall),
) -> u64 {
    let lo = ranges[0].lo;
    let mut mask = 0u64;
    for (i, r) in ranges.iter().enumerate() {
        if same_edge(r.dest, ranges[0].dest) {
            mask |= (u64::MAX >> (63 - (r.hi - r.lo))) << (r.lo - lo);
        }
        if i != 0 && Some(i) != second {
            discard(r.dest);
        }
    }
    mask
}

/// Backend hooks for [`build_tree_nodes`].
pub trait SwitchTreeHost {
    fn new_mblock_id(&mut self) -> u32;
    fn edge_target(&mut self, bc: BlockCall) -> u32;
    fn edge_target_ex(&mut self, bc: BlockCall, force: bool) -> u32;
    fn dup_args(&mut self, bc: BlockCall);
    fn jt_targets_mut(&mut self) -> &mut Vec<u32>;
}

/// Plans compare-tree and embedded jump-table nodes for `ranges`. Returns
/// `(nodes, default_uses)`.
pub fn build_tree_nodes<H: SwitchTreeHost>(
    host: &mut H,
    ranges: &[SwitchRange],
    default: BlockCall,
    min_cluster: usize,
) -> (Vec<TreeNode>, u32) {
    let mut nodes = Vec::new();
    let force = ranges.len() > 3;
    let mut ndef = 0;
    tree_nodes_rec(host, ranges, default, force, min_cluster, Some(0), None, NONE, &mut nodes, &mut ndef);
    (nodes, ndef)
}

#[allow(clippy::too_many_arguments)]
fn tree_nodes_rec<H: SwitchTreeHost>(
    host: &mut H,
    ranges: &[SwitchRange],
    default: BlockCall,
    force: bool,
    min_cluster: usize,
    lower_bound: Option<u64>,
    upper_bound: Option<u64>,
    id: u32,
    nodes: &mut Vec<TreeNode>,
    ndef: &mut u32,
) {
    if ranges.len() <= 3 {
        let mut cur_id = id;
        let mut lb = lower_bound;
        for (k, &r) in ranges.iter().enumerate() {
            let t = host.edge_target(r.dest);
            let next = if k + 1 == ranges.len() {
                if *ndef > 0 {
                    host.dup_args(default);
                }
                *ndef += 1;
                host.edge_target_ex(default, force)
            } else {
                host.new_mblock_id()
            };
            let test = if lb == Some(r.lo) && r.lo < r.hi {
                lb = r.hi.checked_add(1);
                SwitchTest::BelowEq(r.hi)
            } else {
                lb = if lb == Some(r.lo) && r.lo == r.hi { r.hi.checked_add(1) } else { None };
                SwitchTest::InRange(r.lo, r.hi)
            };
            nodes.push(TreeNode::Cond { id: cur_id, test, taken: t, not_taken: next });
            cur_id = next;
        }
        return;
    }
    if let Some((a, b)) = find_dense_cluster(ranges, min_cluster) {
        if a == 0 && b == ranges.len() {
            let hi = ranges[b - 1].hi;
            let n: u128 = ranges.iter().map(|r| u128::from(r.hi - r.lo) + 1).sum();
            let mut min = ranges[0].lo;
            if lower_bound == Some(0) && min <= 3 && hi < (1 << 16) && u128::from(hi) < 3 * n {
                min = 0;
            }
            let span = hi - min;
            let holes = u128::from(span) + 1 != n;
            let in_bounds = lower_bound.is_some_and(|lb| lb >= min) && upper_bound.is_some_and(|ub| ub <= hi);
            let guard_miss = if !in_bounds {
                if *ndef > 0 {
                    host.dup_args(default);
                }
                *ndef += 1;
                Some(host.edge_target_ex(default, force))
            } else {
                None
            };
            let miss = if holes {
                if *ndef > 0 {
                    host.dup_args(default);
                }
                *ndef += 1;
                host.edge_target_ex(default, force)
            } else {
                NONE
            };
            let start = host.jt_targets_mut().len();
            host.jt_targets_mut().resize(start + span as usize + 1, miss);
            for r in ranges {
                let dest = host.edge_target(r.dest);
                host.jt_targets_mut()[start + (r.lo - min) as usize..=start + (r.hi - min) as usize].fill(dest);
            }
            nodes.push(TreeNode::JumpTable { id, min, span, start: start as u32, len: span as u32 + 1, guard_miss });
            return;
        }
        let left = host.new_mblock_id();
        let right = host.new_mblock_id();
        if a == 0 {
            let hi = ranges[b - 1].hi;
            nodes.push(TreeNode::Cond { id, test: SwitchTest::BelowEq(hi), taken: left, not_taken: right });
            tree_nodes_rec(host, &ranges[..b], default, force, min_cluster, lower_bound, Some(hi), left, nodes, ndef);
            tree_nodes_rec(host, &ranges[b..], default, force, min_cluster, hi.checked_add(1), upper_bound, right, nodes, ndef);
        } else {
            let lo = ranges[a].lo;
            nodes.push(TreeNode::Cond { id, test: SwitchTest::Below(lo), taken: left, not_taken: right });
            tree_nodes_rec(host, &ranges[..a], default, force, min_cluster, lower_bound, lo.checked_sub(1), left, nodes, ndef);
            tree_nodes_rec(host, &ranges[a..], default, force, min_cluster, Some(lo), upper_bound, right, nodes, ndef);
        }
        return;
    }
    let mid = ranges.len() / 2;
    let left = host.new_mblock_id();
    let right = host.new_mblock_id();
    let pivot = ranges[mid];
    if pivot.lo == pivot.hi {
        let eq = host.edge_target(pivot.dest);
        nodes.push(TreeNode::Pivot { id, pivot: pivot.lo, eq, lt: left, gt: right });
        tree_nodes_rec(host, &ranges[..mid], default, force, min_cluster, lower_bound, pivot.lo.checked_sub(1), left, nodes, ndef);
        tree_nodes_rec(host, &ranges[mid + 1..], default, force, min_cluster, pivot.hi.checked_add(1), upper_bound, right, nodes, ndef);
    } else {
        nodes.push(TreeNode::Cond { id, test: SwitchTest::Below(pivot.lo), taken: left, not_taken: right });
        tree_nodes_rec(host, &ranges[..mid], default, force, min_cluster, lower_bound, pivot.lo.checked_sub(1), left, nodes, ndef);
        tree_nodes_rec(host, &ranges[mid..], default, force, min_cluster, Some(pivot.lo), upper_bound, right, nodes, ndef);
    }
}
