//! Pages that no thread owns, one depot for each class and group of threads.
//!
//! A page is here while it has live blocks and no owner. Threads keep freeing
//! into it through [`PageDesc::publish`], without a word to the depot. So a depot
//! looks at its full pages in turn, a few at a time.

use crate::os::Os;
use crate::page::{PageDesc, State};
use crate::sync::Lock;
use core::cell::UnsafeCell;
use core::mem::replace;
use core::ptr::null_mut;
use core::sync::atomic::{AtomicU32, Ordering};

/// Pages linked through `owned.next`.
struct Queue {
    first: *mut PageDesc,
    last: *mut PageDesc,
}

struct Lists {
    /// Pages with room when they came.
    partial: Queue,
    /// Pages without room when they came or when they were last looked at.
    full: Queue,
}

pub struct Depot {
    lock: Lock,
    /// Pages in both lists. Read without the lock to skip empty depots.
    count: AtomicU32,
    lists: UnsafeCell<Lists>,
}

impl Queue {
    const EMPTY: Queue = Queue {
        first: null_mut(),
        last: null_mut(),
    };

    unsafe fn push_first(&mut self, page: *mut PageDesc) {
        unsafe { (*page).owned.next = self.first };
        if self.first.is_null() {
            self.last = page;
        }
        self.first = page;
    }

    unsafe fn push_last(&mut self, page: *mut PageDesc) {
        unsafe {
            (*page).owned.next = null_mut();
            if self.first.is_null() {
                self.first = page
            } else {
                (*self.last).owned.next = page
            }
        }
        self.last = page;
    }

    unsafe fn pop(&mut self) -> *mut PageDesc {
        let page = self.first;
        if !page.is_null() {
            self.first = unsafe { (*page).owned.next };
        }
        page
    }

    /// Puts a page first if it is at least as full as the first one, and second otherwise.
    ///
    /// So the next thread gets a full page, which lets the others become empty, and neither this
    /// nor `pop` looks at more than one other page.
    unsafe fn push_by_use(&mut self, page: *mut PageDesc) {
        unsafe {
            let first = self.first;
            if first.is_null() || (*page).hot.out >= (*first).hot.out {
                return self.push_first(page);
            }
            (*page).owned.next = (*first).owned.next;
            (*first).owned.next = page;
            if self.last == first {
                self.last = page;
            }
        }
    }

    /// The first page that got a block back, among `budget` pages. The others go to the end.
    unsafe fn pop_refilled(&mut self, budget: &mut u32, maintenance: bool) -> *mut PageDesc {
        unsafe {
            let last = self.last;
            while *budget != 0 && !self.first.is_null() {
                *budget -= 1;
                let page = self.pop();
                #[cfg(not(feature = "hardened"))]
                let ready = if maintenance {
                    PageDesc::all_returned(page)
                } else {
                    PageDesc::has_returns(page)
                };
                #[cfg(feature = "hardened")]
                let ready = {
                    let _ = maintenance;
                    PageDesc::has_returns(page)
                };
                if ready {
                    return page;
                }
                self.push_last(page);
                if page == last {
                    break;
                }
            }
            null_mut()
        }
    }
}

impl Depot {
    pub const fn new() -> Self {
        Self {
            lock: Lock::new(),
            count: AtomicU32::new(0),
            lists: UnsafeCell::new(Lists {
                partial: Queue::EMPTY,
                full: Queue::EMPTY,
            }),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.count.load(Ordering::Relaxed) == 0
    }

    fn with(&self, os: &impl Os, body: impl FnOnce(&mut Lists) -> *mut PageDesc) -> *mut PageDesc {
        self.lock.with(os, || {
            // SAFETY: the lock gives this closure the lists.
            let page = body(unsafe { &mut *self.lists.get() });
            if !page.is_null() {
                let count = self.count.load(Ordering::Relaxed);
                self.count.store(count - 1, Ordering::Relaxed);
                // SAFETY: the page left the list, so it belongs to this thread.
                unsafe { (*page).owned.state = State::Active };
            }
            page
        })
    }

    /// Takes a page with room, or null. Looks at no more than `budget` full pages.
    pub fn take(&self, os: &impl Os, budget: &mut u32) -> *mut PageDesc {
        if self.is_empty() {
            return null_mut();
        }
        // SAFETY: pages in the lists belong to the holder of the lock.
        self.with(os, |lists| unsafe {
            let page = lists.partial.pop();
            if page.is_null() {
                lists.full.pop_refilled(budget, false)
            } else {
                page
            }
        })
    }

    /// Takes a page that got blocks back since it came, for maintenance.
    pub fn take_refilled(&self, os: &impl Os, full: bool, mut budget: u32) -> *mut PageDesc {
        if self.is_empty() {
            return null_mut();
        }
        // SAFETY: as above.
        self.with(os, |lists| unsafe {
            let queue = if full {
                &mut lists.full
            } else {
                &mut lists.partial
            };
            queue.pop_refilled(&mut budget, true)
        })
    }

    /// Adds a page with live blocks.
    ///
    /// # Safety
    ///
    /// The caller owns the page and gives it up.
    pub unsafe fn put(&self, os: &impl Os, page: *mut PageDesc, shard: u32) {
        unsafe {
            (*page).shared.shard.store(shard as u8, Ordering::Relaxed);
            (*page).owned.state = State::Depot;
            let room = PageDesc::has_room(page);
            self.lock.with(os, || {
                let lists = &mut *self.lists.get();
                if room {
                    lists.partial.push_by_use(page)
                } else {
                    lists.full.push_last(page)
                }
                self.count
                    .store(self.count.load(Ordering::Relaxed) + 1, Ordering::Relaxed);
            });
        }
    }

    /// Takes every page, linked through `owned.next`.
    pub fn take_all(&self, os: &impl Os) -> *mut PageDesc {
        if self.is_empty() {
            return null_mut();
        }
        self.lock.with(os, || {
            // SAFETY: the lock gives this closure the lists.
            unsafe {
                let lists = &mut *self.lists.get();
                let partial = replace(&mut lists.partial, Queue::EMPTY);
                let full = replace(&mut lists.full, Queue::EMPTY);
                self.count.store(0, Ordering::Relaxed);
                if full.first.is_null() {
                    return partial.first;
                }
                (*full.last).owned.next = partial.first;
                full.first
            }
        })
    }
}
