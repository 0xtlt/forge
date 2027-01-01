//! Map from an address to the descriptor of its block.
//!
//! The key is `address / page size`. Four levels of 512 entries cover 48 bits
//! with pages of 4 KiB. Larger pages leave the top of the root unused.
//!
//! The owner of a range publishes the entries before it hands a pointer out, and
//! clears them after the last block came back. So a lookup for a live block
//! always finds its descriptor. Nodes are never freed.

use crate::arena::Arena;
use crate::large::LargeDesc;
use crate::os::Os;
use crate::page::PageDesc;
use core::mem::replace;
use core::ptr::null_mut;
use core::sync::atomic::{AtomicPtr, Ordering};

const BITS: u32 = 9;
const FANOUT: usize = 1 << BITS;
const LEVELS: u32 = 4;
/// Addresses that the map covers.
const ADDRESS_BITS: u32 = 48;
/// Nodes below the root on the way to one entry.
#[cfg(not(feature = "hardened"))]
pub const PATH_NODES: usize = LEVELS as usize - 1;
/// Set in the entries that point to a [`LargeDesc`].
const LARGE: usize = 1;

/// Entries of a node point to nodes, and entries of the last level to descriptors.
#[repr(C, align(4096))]
pub struct Node([AtomicPtr<u8>; FANOUT]);

/// Only cache a leaf, never the descriptor it points to. Leaves live for
/// the whole domain. A page at the same address may change on every lookup.
pub(crate) struct Leaf {
    prefix: usize,
    node: *const Node,
}

impl Leaf {
    pub const EMPTY: Self = Self {
        prefix: usize::MAX,
        node: core::ptr::null(),
    };
}

/// The descriptor of an address.
pub enum Entry {
    /// The address is in no block of this domain.
    Nothing,
    /// The address is in a page.
    Page(*mut PageDesc),
    /// The address starts a reservation of its own.
    Large(*mut LargeDesc),
}

impl Entry {
    pub(crate) fn encode(self) -> *mut u8 {
        match self {
            Entry::Nothing => null_mut(),
            Entry::Page(page) => page.cast(),
            Entry::Large(large) => large.cast::<u8>().map_addr(|address| address | LARGE),
        }
    }
}

/// Nodes for one insertion that can not fail.
#[cfg(not(feature = "hardened"))]
pub struct Path([*mut Node; PATH_NODES]);

pub struct Radix {
    root: Node,
}

/// Position of `key` in a node `level` steps below the root.
#[inline(always)]
fn index(key: usize, level: u32) -> usize {
    (key >> ((LEVELS - 1 - level) * BITS)) & (FANOUT - 1)
}

#[inline(always)]
unsafe fn slot<'a>(node: *const Node, index: usize) -> &'a AtomicPtr<u8> {
    unsafe { (*node).0.get_unchecked(index) }
}

impl Radix {
    pub const fn new() -> Self {
        Self {
            root: Node([const { AtomicPtr::new(null_mut()) }; FANOUT]),
        }
    }

    /// Whether the map covers a range.
    pub fn covers(start: usize, bytes: usize) -> bool {
        start
            .checked_add(bytes)
            .is_some_and(|end| end <= 1 << ADDRESS_BITS)
    }

    #[inline(always)]
    pub fn get(&self, address: usize, page_shift: u32) -> Entry {
        let mut leaf = Leaf::EMPTY;
        // SAFETY: this is a fresh cache.
        unsafe { self.get_cached(address, page_shift, &mut leaf) }
    }

    /// # Safety
    ///
    /// The leaf must be empty or have come from this same radix tree.
    #[inline(always)]
    pub(crate) unsafe fn get_cached(
        &self,
        address: usize,
        page_shift: u32,
        leaf: &mut Leaf,
    ) -> Entry {
        if address >> ADDRESS_BITS != 0 {
            return Entry::Nothing;
        }
        let key = address >> page_shift;
        let prefix = key >> BITS;
        if leaf.prefix != prefix {
            let Some(node) = self.find(key) else {
                return Entry::Nothing;
            };
            *leaf = Leaf { prefix, node };
        }
        // SAFETY: this leaf is permanent, but we must reload its slot.
        let entry = unsafe { slot(leaf.node, index(key, LEVELS - 1)) }.load(Ordering::Acquire);
        if entry.is_null() {
            Entry::Nothing
        } else if entry.addr() & LARGE != 0 {
            Entry::Large(entry.map_addr(|address| address & !LARGE).cast())
        } else {
            Entry::Page(entry.cast())
        }
    }

    #[inline]
    fn find(&self, key: usize) -> Option<*const Node> {
        let mut node: *const Node = &self.root;
        for level in 0..LEVELS - 1 {
            // SAFETY: the node is the root or came out of the map, where nodes stay forever.
            node = unsafe { slot(node, index(key, level)) }
                .load(Ordering::Acquire)
                .cast();
            if node.is_null() {
                return None;
            }
        }
        Some(node)
    }

    /// The last node for `key`. Missing nodes come from `spare` first and from `supply` then.
    ///
    /// Null if `supply` has none. A node that another thread made superfluous stays in `spare`.
    unsafe fn leaf(
        &self,
        key: usize,
        spare: &mut *mut Node,
        mut supply: impl FnMut() -> *mut Node,
    ) -> *const Node {
        let mut node: *const Node = &self.root;
        for level in 0..LEVELS - 1 {
            let slot = unsafe { slot(node, index(key, level)) };
            let mut child = slot.load(Ordering::Acquire);
            if child.is_null() {
                let fresh = if spare.is_null() {
                    supply()
                } else {
                    replace(spare, null_mut())
                };
                if fresh.is_null() {
                    return null_mut();
                }
                match slot.compare_exchange(
                    null_mut(),
                    fresh.cast(),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => child = fresh.cast(),
                    Err(winner) => {
                        *spare = fresh;
                        child = winner;
                    }
                }
            }
            node = child.cast();
        }
        node
    }

    /// Creates the nodes for a range, so that [`set`](Self::set) can not fail there.
    pub fn prepare(
        &self,
        arena: &Arena,
        os: &impl Os,
        start: usize,
        bytes: usize,
        page_shift: u32,
    ) -> bool {
        let mut key = start >> page_shift;
        let last = (start + bytes - 1) >> page_shift;
        let mut spare = null_mut();
        let mut complete = true;
        while complete && key <= last {
            // SAFETY: nodes from the arena are zeroed and unused.
            complete = !unsafe { self.leaf(key, &mut spare, || arena.node(os)) }.is_null();
            key = (key | (FANOUT - 1)) + 1;
        }
        Self::give_back(arena, os, spare);
        complete
    }

    /// Takes the nodes for the insertion of any one address out of `arena`.
    #[cfg(not(feature = "hardened"))]
    pub fn path(arena: &Arena, os: &impl Os) -> Option<Path> {
        let mut path = Path([null_mut(); PATH_NODES]);
        for index in 0..PATH_NODES {
            path.0[index] = arena.node(os);
            if path.0[index].is_null() {
                Self::drop_path(arena, os, path);
                return None;
            }
        }
        Some(path)
    }

    /// Returns the nodes of a path that was not needed.
    #[cfg(not(feature = "hardened"))]
    pub fn drop_path(arena: &Arena, os: &impl Os, path: Path) {
        for node in path.0 {
            Self::give_back(arena, os, node);
        }
    }

    fn give_back(arena: &Arena, os: &impl Os, node: *mut Node) {
        if !node.is_null() {
            // SAFETY: the node is not in the map.
            unsafe { arena.recycle_node(os, node) };
        }
    }

    /// Publishes `entry` for one address. Can not fail.
    #[cfg(not(feature = "hardened"))]
    pub fn set_with(
        &self,
        arena: &Arena,
        os: &impl Os,
        mut path: Path,
        address: usize,
        page_shift: u32,
        entry: Entry,
    ) {
        let key = address >> page_shift;
        let mut spare = null_mut();
        let mut nodes = path.0.iter_mut();
        // SAFETY: the path has one unused node for each level.
        unsafe {
            let supply = || {
                nodes
                    .next()
                    .map_or(null_mut(), |node| replace(node, null_mut()))
            };
            let leaf = self.leaf(key, &mut spare, supply);
            slot(leaf, index(key, LEVELS - 1)).store(entry.encode(), Ordering::Release);
        }
        Self::give_back(arena, os, spare);
        Self::drop_path(arena, os, path);
    }

    /// Publishes `page` for a range, or clears the range.
    ///
    /// # Safety
    ///
    /// [`prepare`](Self::prepare) must have succeeded for the range, and the caller must own it.
    pub unsafe fn set(&self, start: usize, bytes: usize, page_shift: u32, page: *mut PageDesc) {
        let mut key = start >> page_shift;
        let end = (start + bytes) >> page_shift;
        while key < end {
            unsafe {
                let leaf = self.leaf(key, &mut null_mut(), null_mut);
                let stop = end.min((key | (FANOUT - 1)) + 1);
                while key < stop {
                    slot(leaf, index(key, LEVELS - 1)).store(page.cast(), Ordering::Release);
                    key += 1;
                }
            }
        }
    }

    // The slot outlives every descriptor. A retained reservation cannot
    // change address while it waits on a queue.
    #[cfg(not(feature = "hardened"))]
    pub(crate) unsafe fn retire(
        &self,
        address: usize,
        page_shift: u32,
        leaf: &Leaf,
    ) -> *const AtomicPtr<u8> {
        let key = address >> page_shift;
        unsafe {
            let node = if leaf.prefix == key >> BITS {
                leaf.node
            } else {
                self.leaf(key, &mut null_mut(), null_mut)
            };
            let entry = slot(node, index(key, LEVELS - 1));
            entry.store(null_mut(), Ordering::Release);
            entry
        }
    }

    /// Replaces the entry of one address whose nodes exist.
    ///
    /// # Safety
    ///
    /// As for [`set`](Self::set).
    pub unsafe fn set_one(&self, address: usize, page_shift: u32, entry: Entry) {
        let key = address >> page_shift;
        unsafe {
            let leaf = self.leaf(key, &mut null_mut(), null_mut);
            slot(leaf, index(key, LEVELS - 1)).store(entry.encode(), Ordering::Release);
        }
    }

    /// Atomically clears a [`Entry::Large`] entry matching `expected`, returning `true` only for
    /// the caller that won the claim.
    #[cfg(feature = "hardened")]
    pub fn take_large(&self, address: usize, page_shift: u32, expected: *mut LargeDesc) -> bool {
        if address >> ADDRESS_BITS != 0 {
            return false;
        }
        let key = address >> page_shift;
        let mut node: *const Node = &self.root;
        for level in 0..LEVELS - 1 {
            // SAFETY: the node is the root or came out of the map, where nodes stay forever.
            node = unsafe { slot(node, index(key, level)) }
                .load(Ordering::Acquire)
                .cast();
            if node.is_null() {
                return false;
            }
        }
        let expected_tagged = Entry::Large(expected).encode();
        // SAFETY: as above.
        unsafe { slot(node, index(key, LEVELS - 1)) }
            .compare_exchange(
                expected_tagged,
                null_mut(),
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }
}
