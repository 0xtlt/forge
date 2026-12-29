//! Engine of the Forge allocator.
//!
//! The crate only uses `core`. Everything it needs from the machine comes
//! through [`Os`], so the same code runs on a real operating system and on the
//! simulated one of the tests.
//!
//! # Structure
//!
//! * [`classes`]: 80 block sizes, shared with the compiler.
//! * [`page`]: one page holds blocks of one class. Its owner uses it without
//!   atomic operations in the standard profile. Other threads publish
//!   returns to an off-page bitmap or, in hardened mode, a checked stack.
//! * [`heap`]: the pages that one thread owns.
//! * `segment`, `radix`, `arena`: address space, the map from an address to its
//!   descriptor, and memory for descriptors.
//! * [`domain`]: one instance of the allocator. It connects all of the above.
//!
//! # Rules that hold everywhere
//!
//! * No lock is held during a call to the operating system, and no thread holds
//!   two locks.
//! * The engine never allocates through a global allocator and never unwinds.
//! * A block that a caller owns is never read or written.
#![no_std]
#![warn(missing_docs)]

mod arena;
mod audit;
pub mod classes;
mod cold;
mod depot;
pub mod domain;
pub mod heap;
mod large;
pub mod os;
pub mod page;
#[cfg(feature = "hardened")]
mod quarantine;
mod radix;
mod segment;
pub mod sync;

pub use audit::Totals;
pub use classes::{
    CANARY_BYTES, CLASS_COUNT, HARDENED_CANARY_BYTES, LAYOUT_ID, LAYOUT_ID_FAST,
    LAYOUT_ID_HARDENED, SMALL_ALIGN_MAX, SMALL_MAX, class_page_bytes, class_stride, size_class,
    usable_stride,
};
pub use domain::{Domain, Stats};
pub use heap::ThreadHeap;
pub use os::{Entropy, EntropyQuality, GuardError, Os, Platform, Purged, Reservation};
