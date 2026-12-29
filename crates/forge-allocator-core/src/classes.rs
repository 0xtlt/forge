//! Size classes, version 1.
//!
//! The compiler and the engine must agree on this table and on the layout of
//! [`Hot`]. [`LAYOUT_ID`] covers both.

use crate::heap::ThreadHeap;
use crate::page::Hot;
use core::mem::offset_of;

/// Number of size classes.
pub const CLASS_COUNT: usize = 80;
/// Largest block that a page holds. Larger requests get their own reservation.
pub const SMALL_MAX: usize = 32 << 10;
/// Largest alignment that a page gives.
pub const SMALL_ALIGN_MAX: usize = 4 << 10;
/// Page of the classes below [`FIRST_MEDIUM_CLASS`].
pub const SMALL_PAGE: usize = 64 << 10;
/// Page of the other classes.
pub const MEDIUM_PAGE: usize = 256 << 10;
/// First class with pages of [`MEDIUM_PAGE`] bytes.
pub const FIRST_MEDIUM_CLASS: usize = 56;

/// Version of the table and of the `Hot` layout.
pub const ABI_VERSION: u32 = 1;
/// Version of the local freelist link encoding (`next ^ Hot::key ^ (slot_addr >> 3)`).
pub const FREELIST_ENCODING_VERSION: u32 = 2;
/// Tail canary bytes reserved at the end of every small/medium slot in the `hardened` profile.
pub const HARDENED_CANARY_BYTES: usize = 8;
/// Tail canary bytes reserved in every small/medium slot for the active build profile.
pub const CANARY_BYTES: usize = if cfg!(feature = "hardened") {
    HARDENED_CANARY_BYTES
} else {
    0
};

/// Usable payload capacity of a small/medium slot of `stride` bytes for the active build profile.
///
/// In normal mode this equals `stride`; in `hardened` mode the final 8 bytes hold the slot canary.
#[inline(always)]
pub const fn usable_stride(stride: usize) -> usize {
    #[cfg(feature = "hardened")]
    {
        stride.saturating_sub(HARDENED_CANARY_BYTES)
    }
    #[cfg(not(feature = "hardened"))]
    {
        stride
    }
}

/// Every stride divides into 8 steps between two powers of two, above 128.
const fn compute_stride(class: usize) -> usize {
    if class < 16 {
        (class + 1) * 8
    } else {
        let power = 7 + (class - 16) / 8;
        let step = (class - 16) % 8 + 1;
        (1 << power) + (step << (power - 3))
    }
}

static STRIDES: [u16; CLASS_COUNT] = {
    let mut table = [0; CLASS_COUNT];
    let mut class = 0;
    while class < CLASS_COUNT {
        table[class] = compute_stride(class) as u16;
        class += 1;
    }
    table
};

/// Size of the blocks of `class`.
///
/// # Panics
///
/// Panics if `class` is not below [`CLASS_COUNT`].
#[inline]
pub const fn class_stride(class: usize) -> usize {
    assert!(class < CLASS_COUNT);
    compute_stride(class)
}

/// [`class_stride`] with one load, for the paths where `class` is not a constant.
///
/// # Safety
///
/// `class` must be below [`CLASS_COUNT`].
#[inline(always)]
pub(crate) unsafe fn stride_unchecked(class: usize) -> usize {
    unsafe { *STRIDES.get_unchecked(class) as usize }
}

/// Size of the pages that hold the blocks of `class`.
#[inline]
pub const fn class_page_bytes(class: usize) -> usize {
    if class < FIRST_MEDIUM_CLASS {
        SMALL_PAGE
    } else {
        MEDIUM_PAGE
    }
}

// All strides are multiples of eight. Each eight-byte interval therefore
// has one class. Generate the inverse table from the ABI table itself.
const CLASSES: [u8; SMALL_MAX / 8] = {
    let mut table = [0; SMALL_MAX / 8];
    let mut class = 0;
    let mut i = 0;
    while i < table.len() {
        if i * 8 == compute_stride(class) {
            class += 1;
        }
        table[i] = class as u8;
        i += 1;
    }
    table
};

/// Unadjusted class lookup for raw block `size` bytes at a multiple of `align`.
#[inline(always)]
const fn size_class_raw(size: usize, align: usize) -> Option<usize> {
    let rounded = size.wrapping_add(align.wrapping_sub(1)) & align.wrapping_neg();
    // Zero and the sizes that wrap around become the largest integer here.
    let last = rounded.wrapping_sub(1);
    if last >= SMALL_MAX || align > SMALL_ALIGN_MAX {
        return None;
    }
    Some(CLASSES[last >> 3] as usize)
}

/// First class whose blocks hold `size` bytes at a multiple of `align`.
///
/// `align` must be a power of two. The result is `None` for a size of zero and
/// for requests that need their own reservation. Under the `hardened` feature,
/// an additional 8-byte tail canary is reserved inside the slot (`stride - 8 >= size`),
/// so requests with `size + 8 > SMALL_MAX` return `None`.
///
/// Rounding `size` up to `align` first is enough. Below the result, each class
/// between two powers of two is a multiple of the step there. An alignment up to
/// that step changes nothing, and a larger one makes the rounded size a stride.
#[inline(always)]
pub const fn size_class(size: usize, align: usize) -> Option<usize> {
    #[cfg(feature = "hardened")]
    {
        if size == 0 {
            return None;
        }
        let Some(needed) = size.checked_add(HARDENED_CANARY_BYTES) else {
            return None;
        };
        size_class_raw(needed, align)
    }
    #[cfg(not(feature = "hardened"))]
    {
        size_class_raw(size, align)
    }
}

const fn compute_layout_id(hardened: bool) -> u64 {
    const fn mix(hash: u64, value: usize) -> u64 {
        let mut hash = hash;
        let bytes = (value as u64).to_le_bytes();
        let mut i = 0;
        while i < bytes.len() {
            hash = (hash ^ bytes[i] as u64).wrapping_mul(0x0000_0100_0000_01b3);
            i += 1;
        }
        hash
    }
    let mut hash = mix(0xcbf2_9ce4_8422_2325, ABI_VERSION as usize);
    let mut class = 0;
    while class < CLASS_COUNT {
        hash = mix(hash, compute_stride(class));
        hash = mix(hash, class_page_bytes(class));
        class += 1;
    }
    let fields = [
        SMALL_MAX,
        SMALL_ALIGN_MAX,
        size_of::<usize>(),
        cfg!(target_endian = "big") as usize,
        FREELIST_ENCODING_VERSION as usize,
        offset_of!(ThreadHeap, current),
        offset_of!(Hot, cur),
        offset_of!(Hot, end),
        offset_of!(Hot, lo),
        offset_of!(Hot, bytes),
        offset_of!(Hot, head),
        offset_of!(Hot, out),
        offset_of!(Hot, key),
        offset_of!(Hot, next_batch),
    ];
    let mut i = 0;
    while i < fields.len() {
        hash = mix(hash, fields[i]);
        i += 1;
    }
    if hardened {
        hash = mix(hash, 1);
        hash = mix(hash, HARDENED_CANARY_BYTES);
    }
    hash
}

/// Layout identity of the fast (`--allocator=forge`) profile.
pub const LAYOUT_ID_FAST: u64 = compute_layout_id(false);

/// Layout identity of the hardened (`--allocator=forge-hardened`) profile.
pub const LAYOUT_ID_HARDENED: u64 = compute_layout_id(true);

/// Identity of the table and of the `Hot` layout for the active build profile.
///
/// Code that inlines the allocation sequences must refuse to link with a runtime
/// that reports another value.
pub const LAYOUT_ID: u64 = if cfg!(feature = "hardened") {
    LAYOUT_ID_HARDENED
} else {
    LAYOUT_ID_FAST
};

const _: () = assert!(LAYOUT_ID_FAST != LAYOUT_ID_HARDENED);
