//! Recount of every page, to check the equations in [`page`](crate::page).

use crate::domain::Domain;
use crate::os::Os;
use crate::page::{PageDesc, State};
use core::sync::atomic::Ordering;

/// Sums over all pages of a domain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Totals {
    /// Pages with blocks.
    pub pages: usize,
    /// Blocks in these pages.
    pub blocks: usize,
    /// Blocks that were never reserved.
    pub unreserved: usize,
    /// Blocks in local lists.
    pub local_free: usize,
    /// Sum of `out`.
    pub out: usize,
    /// Reserved blocks that were not served.
    pub unserved: usize,
    /// Remote frees that were not taken back.
    pub returning: usize,
    /// Freed blocks waiting in the hardened FIFO quarantine.
    pub quarantined: usize,
    /// Pages that threads own.
    pub active_pages: usize,
    /// Pages of 256 KiB among them.
    pub active_medium: usize,
    /// Bytes that the owned pages have reserved.
    pub active_bytes: usize,
}

impl Totals {
    /// Blocks that callers own.
    pub fn live(&self) -> usize {
        self.out - self.unserved - self.returning - self.quarantined
    }
}

/// Number of blocks in one list, or `None` if it leaves the page or is longer than the page.
unsafe fn count(limit: usize, mut next: impl FnMut() -> Option<bool>) -> Option<usize> {
    let mut found = 0;
    while next()? {
        found += 1;
        if found > limit {
            return None;
        }
    }
    Some(found)
}

unsafe fn audit_page(
    page: *mut PageDesc,
    page_quarantined: usize,
    totals: &mut Totals,
) -> Option<()> {
    unsafe {
        let hot = &(*page).hot;
        let shared = &(*page).shared;
        let stride = shared.stride as usize;
        let blocks = hot.bytes / stride;

        let mut head = hot.head;
        let local_free = count(blocks, || {
            if head.is_null() {
                return Some(false);
            }
            let offset = head.addr().wrapping_sub(hot.lo.addr());
            if offset >= hot.bytes || !offset.is_multiple_of(stride) {
                return None;
            }
            let next =
                crate::page::mask_local_link(head.cast::<usize>().read(), hot.key, head.addr());
            head = head.with_addr(next);
            Some(true)
        })?;

        let mut returning = 0;
        #[cfg(feature = "hardened")]
        for first in [(*page).owned.pending, shared.remote.load(Ordering::Acquire)] {
            let mut id = first;
            returning += count(blocks, || {
                if id == 0 {
                    return Some(false);
                }
                if id as usize > blocks {
                    return None;
                }
                id = shared
                    .base
                    .add((id as usize - 1) * stride)
                    .cast::<u32>()
                    .read()
                    ^ shared.key_remote;
                Some(true)
            })?;
        }

        #[cfg(not(feature = "hardened"))]
        {
            for (i, word) in PageDesc::return_words(page).iter().enumerate() {
                let bits = word.load(Ordering::Acquire);
                let remaining = blocks - i * 64;
                if remaining < 64 && bits >> remaining != 0 {
                    return None;
                }
                returning += bits.count_ones() as usize;
            }
        }
        let unreserved = (hot.bytes - PageDesc::engaged(page)) / stride;
        let unserved = (hot.end.addr() - hot.cur.addr()) / stride;
        if blocks != unreserved + local_free + hot.out
            || unserved + returning + page_quarantined > hot.out
        {
            return None;
        }
        #[cfg(feature = "hardened")]
        {
            if shared.bitmap.is_null() || shared.slot_count as usize != blocks {
                return None;
            }
            let words = 1usize << (*page).owned.bitmap_bucket;
            let mut live_bits = 0usize;
            for w in 0..words {
                let bits = (*shared.bitmap.add(w)).load(Ordering::Acquire);
                let first_slot = w * 64;
                if first_slot >= blocks {
                    if bits != 0 {
                        return None;
                    }
                } else if first_slot + 64 > blocks {
                    let valid = (1u64 << (blocks - first_slot)) - 1;
                    if bits & !valid != 0 {
                        return None;
                    }
                    live_bits += bits.count_ones() as usize;
                } else {
                    live_bits += bits.count_ones() as usize;
                }
            }
            let expected_live = hot.out - unserved - returning - page_quarantined;
            if live_bits != expected_live {
                return None;
            }
        }
        totals.pages += 1;
        totals.blocks += blocks;
        totals.unreserved += unreserved;
        totals.local_free += local_free;
        totals.out += hot.out;
        totals.unserved += unserved;
        totals.returning += returning;
        totals.quarantined += page_quarantined;
        if (*page).owned.state == State::Active {
            totals.active_pages += 1;
            totals.active_medium += ((*page).owned.grains != 1) as usize;
            totals.active_bytes += PageDesc::engaged(page);
        }
        Some(())
    }
}

impl<O: Os> Domain<O> {
    /// Recounts every page. `None` if one of them breaks an equation.
    ///
    /// # Safety
    ///
    /// No other thread may use the domain during the call.
    pub unsafe fn audit(&self) -> Option<Totals> {
        let mut totals = Totals::default();
        let mut intact = true;
        #[cfg(feature = "hardened")]
        let mut total_quarantined_entries = 0usize;
        #[cfg(feature = "hardened")]
        unsafe {
            let mut quarantined_bytes = 0usize;
            for shard in self.quarantine_shards() {
                match shard.audit(|entry| {
                    total_quarantined_entries += 1;
                    let valid_state =
                        matches!((*entry.page).owned.state, State::Active | State::Depot);
                    let valid_slot = PageDesc::slot_index(entry.page, entry.block.addr());
                    let bit_clear = valid_slot.is_some_and(|slot| {
                        let bitmap = (*entry.page).shared.bitmap;
                        !bitmap.is_null()
                            && ((*bitmap.add(slot >> 6)).load(Ordering::Acquire)
                                & (1u64 << (slot & 63)))
                                == 0
                    });
                    intact &= valid_state && bit_clear;
                }) {
                    Some(bytes) => quarantined_bytes += bytes,
                    None => intact = false,
                }
            }
            if quarantined_bytes > crate::quarantine::QUARANTINE_CAP_BYTES {
                intact = false;
            }
        }
        unsafe {
            self.segments().for_each_page(|page| {
                if matches!((*page).owned.state, State::Active | State::Depot) {
                    #[cfg(feature = "hardened")]
                    let page_q = {
                        let mut n = 0usize;
                        for shard in self.quarantine_shards() {
                            let _ = shard.audit(|entry| {
                                if entry.page == page {
                                    n += 1;
                                }
                            });
                        }
                        n
                    };
                    #[cfg(not(feature = "hardened"))]
                    let page_q = 0usize;
                    intact &= audit_page(page, page_q, &mut totals).is_some();
                }
            });
        }
        #[cfg(feature = "hardened")]
        if totals.quarantined != total_quarantined_entries {
            intact = false;
        }
        intact.then_some(totals)
    }
}
