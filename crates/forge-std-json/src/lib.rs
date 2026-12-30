//! C ABI v1. Rust clients call forge_json directly. Only this library
//! translates raw pointers. The C layout and ownership rules are documented
//! in include/forge_std_json.h.
#![deny(unsafe_op_in_unsafe_fn)]
use forge_json::{CompactStr, Encoder, Error};
use std::ptr;

const OK: i32 = 0;
const INVALID_JSON: i32 = 1;
const BAD_ARGUMENT: i32 = 2;
const NOT_FOUND: i32 = 3;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Bytes {
    ptr: *const u8,
    len: usize,
}

impl Bytes {
    fn view(s: &str) -> Self {
        Self {
            ptr: s.as_ptr(),
            len: s.len(),
        }
    }

    // SAFETY: the caller keeps the range readable and immutable for 'a.
    unsafe fn read<'a>(self) -> Option<&'a [u8]> {
        if self.len == 0 {
            return Some(&[]);
        }
        if self.ptr.is_null() || self.len > isize::MAX as usize {
            return None;
        }
        // SAFETY: checked null and size above. The caller supplies one live allocation.
        Some(unsafe { std::slice::from_raw_parts(self.ptr, self.len) })
    }

    unsafe fn text<'a>(self) -> Option<&'a str> {
        // SAFETY: same readable input contract as read.
        std::str::from_utf8(unsafe { self.read()? }).ok()
    }
}

#[repr(C)]
pub struct JsonError {
    offset: usize,
    line: usize,
    column: usize,
    message: Bytes,
}

unsafe fn report(out: *mut JsonError, err: Error) -> i32 {
    if !out.is_null() {
        let detail = JsonError {
            offset: err.offset,
            line: err.line,
            column: err.column,
            message: Bytes::view(err.message),
        };
        // SAFETY: the caller supplies exclusive output storage. The message is static.
        unsafe { out.write(detail) };
    }
    INVALID_JSON
}

#[no_mangle]
pub extern "C" fn forge_std_json_abi_version() -> u32 {
    1
}

/// # Safety
/// Supply readable bytes and an exclusive, uninitialized output slot.
#[no_mangle]
pub unsafe extern "C" fn forge_rt_str_init(text: Bytes, out: *mut CompactStr) -> i32 {
    if out.is_null() {
        return BAD_ARGUMENT;
    }
    // SAFETY: text is readable for the duration of this call.
    let Some(s) = (unsafe { text.text() }) else {
        return BAD_ARGUMENT;
    };
    // SAFETY: out is a fresh, aligned slot. The result owns a copy.
    unsafe { out.write(s.into()) };
    OK
}

/// # Safety
/// The source is live and initialized. The destination is a distinct, empty slot.
#[no_mangle]
pub unsafe extern "C" fn forge_rt_str_clone(value: *const CompactStr, out: *mut CompactStr) -> i32 {
    if value.is_null() || out.is_null() || ptr::eq(value, out) {
        return BAD_ARGUMENT;
    }
    // SAFETY: both slots satisfy the contract above.
    unsafe { out.write((*value).clone()) };
    OK
}

/// # Safety
/// A non-null pointer must name a live initialized slot. The returned bytes
/// must not be modified, and expire when that slot is dropped.
#[no_mangle]
pub unsafe extern "C" fn forge_rt_str_view(value: *const CompactStr) -> Bytes {
    // SAFETY: the live slot is readable or null.
    match unsafe { value.as_ref() } {
        Some(s) => Bytes::view(s),
        None => Bytes {
            ptr: ptr::null(),
            len: 0,
        },
    }
}

/// # Safety
/// Drop only a live initialized slot, once, with no remaining borrows.
#[no_mangle]
pub unsafe extern "C" fn forge_rt_str_drop(value: *mut CompactStr) {
    if !value.is_null() {
        // SAFETY: caller uniquely owns this initialized value.
        unsafe { ptr::drop_in_place(value) };
    }
}

/// # Safety
/// The input range must be readable for the call.
#[no_mangle]
pub unsafe extern "C" fn forge_std_json_scan_string(bytes: Bytes) -> usize {
    // SAFETY: the input is borrowed only during the call.
    unsafe { bytes.read() }.map_or(usize::MAX, forge_json::string_boundary)
}

/// # Safety
/// Supply readable input and an optional exclusive error slot.
#[no_mangle]
pub unsafe extern "C" fn forge_std_json_validate(json: Bytes, error: *mut JsonError) -> i32 {
    // SAFETY: the input is borrowed only during validation.
    let Some(input) = (unsafe { json.read() }) else {
        return BAD_ARGUMENT;
    };
    match forge_json::validate(input) {
        Ok(()) => OK,
        // SAFETY: error is null or writable.
        Err(e) => unsafe { report(error, e) },
    }
}

/// # Safety
/// Inputs must be readable. Outputs must be exclusive. The returned bytes
/// borrow json and must not outlive it or be modified.
#[no_mangle]
pub unsafe extern "C" fn forge_std_json_get(
    json: Bytes,
    key: Bytes,
    out: *mut Bytes,
    error: *mut JsonError,
) -> i32 {
    if out.is_null() {
        return BAD_ARGUMENT;
    }
    // SAFETY: the caller supplied readable byte ranges.
    let Some(input) = (unsafe { json.read() }) else {
        return BAD_ARGUMENT;
    };
    // SAFETY: the key stays live through the lookup.
    let Some(key) = (unsafe { key.text() }) else {
        return BAD_ARGUMENT;
    };
    match forge_json::get_raw(input, key) {
        Ok(Some(s)) => {
            // SAFETY: out is writable and the view points into json.
            unsafe { out.write(Bytes::view(s)) };
            OK
        }
        Ok(None) => NOT_FOUND,
        // SAFETY: error is null or writable.
        Err(e) => unsafe { report(error, e) },
    }
}

/// # Safety
/// Supply readable input, an empty aligned string slot and an optional error slot.
#[no_mangle]
pub unsafe extern "C" fn forge_std_json_decode_string(
    json: Bytes,
    out: *mut CompactStr,
    error: *mut JsonError,
) -> i32 {
    if out.is_null() {
        return BAD_ARGUMENT;
    }
    // SAFETY: the input is readable during decoding.
    let Some(input) = (unsafe { json.read() }) else {
        return BAD_ARGUMENT;
    };
    match forge_json::from_slice::<CompactStr>(input) {
        Ok(s) => {
            // SAFETY: out is a writable slot. The string owns its bytes.
            unsafe { out.write(s) };
            OK
        }
        // SAFETY: error is null or writable.
        Err(e) => unsafe { report(error, e) },
    }
}

/// # Safety
/// Supply readable text and an exclusive, empty string slot.
#[no_mangle]
pub unsafe extern "C" fn forge_std_json_encode_string(text: Bytes, out: *mut CompactStr) -> i32 {
    if out.is_null() {
        return BAD_ARGUMENT;
    }
    // SAFETY: the input is readable during encoding.
    let Some(s) = (unsafe { text.text() }) else {
        return BAD_ARGUMENT;
    };
    let mut buffer = Encoder::with_capacity(s.len().saturating_add(2));
    buffer.string(s);
    // SAFETY: out is writable. The result owns its bytes.
    unsafe { out.write(buffer.as_str().into()) };
    OK
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::MaybeUninit;

    #[test]
    fn native_lifetimes() {
        for n in [0, 1, 22, 23, 24, 25, 1000] {
            let input = "x".repeat(n);
            let mut a = MaybeUninit::uninit();
            let mut b = MaybeUninit::uninit();
            let mut c = MaybeUninit::uninit();
            // SAFETY: independent aligned slots. Check each initialization before use,
            // then release each slot exactly once.
            unsafe {
                assert_eq!(forge_rt_str_init(Bytes::view(&input), a.as_mut_ptr()), OK);
                assert_eq!(forge_rt_str_clone(a.as_ptr(), b.as_mut_ptr()), OK);
                forge_rt_str_drop(a.as_mut_ptr());
                let view = forge_rt_str_view(b.as_ptr());
                assert_eq!(view.text().unwrap(), input);
                assert_eq!(forge_std_json_encode_string(view, c.as_mut_ptr()), OK);
                forge_rt_str_drop(b.as_mut_ptr());
                let encoded = forge_rt_str_view(c.as_ptr());
                assert_eq!(forge_std_json_validate(encoded, ptr::null_mut()), OK);
                assert_eq!(
                    forge_std_json_decode_string(encoded, a.as_mut_ptr(), ptr::null_mut()),
                    OK
                );
                forge_rt_str_drop(c.as_mut_ptr());
                assert_eq!(forge_rt_str_view(a.as_ptr()).text().unwrap(), input);
                forge_rt_str_drop(a.as_mut_ptr());
            }
        }
    }

    #[test]
    fn errors_and_borrowed_fields() {
        let mut err = MaybeUninit::uninit();
        let mut value = MaybeUninit::uninit();
        // SAFETY: non-null input slices borrow literals. All outputs have their own storage.
        unsafe {
            let key = Bytes::view("x");
            let input = Bytes::view(r#"{"x":[1]}"#);
            assert_eq!(
                forge_std_json_get(input, key, value.as_mut_ptr(), err.as_mut_ptr()),
                OK
            );
            assert_eq!(value.assume_init().text().unwrap(), "[1]");
            assert_eq!(
                forge_std_json_validate(Bytes::view("]"), err.as_mut_ptr()),
                INVALID_JSON
            );
            assert_eq!(err.assume_init().offset, 0);
            let bad = Bytes {
                ptr: ptr::null(),
                len: 1,
            };
            assert_eq!(forge_std_json_scan_string(bad), usize::MAX);
            assert_eq!(forge_std_json_validate(bad, ptr::null_mut()), BAD_ARGUMENT);
            forge_rt_str_drop(ptr::null_mut());
        }
    }
}
