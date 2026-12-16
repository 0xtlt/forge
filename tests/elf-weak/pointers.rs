#![feature(linkage)]

type Callback = Option<unsafe extern "C" fn(i32) -> i32>;

unsafe extern "C" {
    #[linkage = "extern_weak"]
    static forge_present_fn: Callback;
    #[linkage = "extern_weak"]
    static forge_missing_fn: Callback;
    #[linkage = "extern_weak"]
    static forge_present_data: *const u32;
    #[linkage = "extern_weak"]
    static forge_missing_data: *const u32;
}

// The initializer also takes the address of the Rust pointer cell.
static MISSING_CELL: &Callback = unsafe { &forge_missing_fn };

pub fn check() {
    unsafe {
        assert!(forge_missing_fn.is_none());
        assert!(std::hint::black_box(MISSING_CELL).is_none());
        assert_eq!(forge_present_fn.unwrap()(41), 42);
        assert!(forge_missing_data.is_null());
        assert_eq!(*forge_present_data, 0x1357_2468);
    }
}
