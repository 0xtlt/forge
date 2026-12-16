//! Source locations of machine instructions (debug info): a backend keeps
//! one [`forge_ir::pack_loc`] location per machine instruction, in a table
//! parallel to its instruction list (empty without debug info), and its
//! emitter turns the changes of location into line-table rows.
//!
//! The table is best effort: a pass that removes instructions passes its
//! mask to [`compact_locs`]; a table that no longer has the length of the
//! instruction list is dropped, and the rows fall back to one per block
//! and per call.

/// After a pass removed the instructions `gone` marks (`now` are left):
/// removes their entries from `locs`. Nothing to do without debug info
/// (`locs` is empty) or when the pass removed nothing.
pub fn compact_locs(locs: &mut Vec<u64>, gone: &[bool], now: usize) {
    if locs.is_empty() || locs.len() == now {
        return;
    }
    let mut k = 0;
    locs.retain(|_| {
        let keep = !gone.get(k).copied().unwrap_or(false);
        k += 1;
        keep
    });
    if locs.len() != now {
        locs.clear();
    }
}

/// A line-table row for the code emitted from offset `at` on, at `loc`:
/// nothing when `loc` is none (0) or is the location in effect (`cur`).
/// A row no code was emitted for is replaced.
#[inline]
pub fn line_row(lines: &mut Vec<(u32, u64)>, cur: &mut u64, at: u32, loc: u64) {
    if loc == 0 || loc == *cur {
        return;
    }
    *cur = loc;
    match lines.last_mut() {
        Some(l) if l.0 == at => l.1 = loc,
        _ => lines.push((at, loc)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locations_follow_removed_instructions() {
        let mut locs = vec![1, 2, 3, 4, 5];
        compact_locs(&mut locs, &[false, true, false, true, false], 3);
        assert_eq!(locs, [1, 3, 5]);
        // Nothing removed: the mask is another pass's.
        compact_locs(&mut locs, &[true, true, true], 3);
        assert_eq!(locs, [1, 3, 5]);
        // The mask does not explain the new length: no table.
        compact_locs(&mut locs, &[true, false, false], 1);
        assert!(locs.is_empty());
        compact_locs(&mut locs, &[true], 0);
        assert!(locs.is_empty());
    }

    #[test]
    fn rows_start_where_the_location_changes() {
        let (mut lines, mut cur) = (Vec::new(), 0);
        for (at, loc) in [(0, 7), (4, 7), (8, 0), (8, 9), (8, 3), (12, 3), (16, 7)] {
            line_row(&mut lines, &mut cur, at, loc);
        }
        assert_eq!(lines, [(0, 7), (8, 3), (16, 7)]);
        // A block starts: its first row is written whatever came before.
        cur = 0;
        line_row(&mut lines, &mut cur, 20, 7);
        assert_eq!(lines, [(0, 7), (8, 3), (16, 7), (20, 7)]);
    }
}
