use crate::exports::*;
pub fn make_bytes() -> OwnedBytes {
    OwnedBytes::copy_from(&[42], 4).unwrap()
}
pub fn pass_bytes(b: OwnedBytes) -> OwnedBytes {
    b
}
pub fn make_text() -> OwnedString {
    OwnedString::copy_from("A\0B", 12).unwrap()
}
pub fn pass_text(b: OwnedString) -> OwnedString {
    b
}
pub fn make_vec() -> OwnedVec<AlignedRecord> {
    OwnedVec::copy_from(&[AlignedRecord { value: 42 }], 4).unwrap()
}
pub fn pass_vec(b: OwnedVec<AlignedRecord>) -> OwnedVec<AlignedRecord> {
    b
}
static SAMPLE: u64 = 42;
unsafe extern "C" fn dispose(_: *mut std::ffi::c_void) {}
pub fn create_meter() -> Own<Meter> {
    unsafe { Own::create((&raw const SAMPLE).cast_mut().cast(), dispose).unwrap() }
}
pub fn relay_meter(m: Own<Meter>) -> Own<Meter> {
    m
}
pub fn read_meter(m: &Meter) -> u64 {
    unsafe { *m.context().cast::<u64>() }
}
pub fn fail_after(_: OwnedBytes, _: Own<Meter>) -> Result<OwnedBytes, Fault> {
    Err(Fault::invalid)
}
pub fn domain_address() -> usize {
    unsafe { fh1_domain() as usize }
}
