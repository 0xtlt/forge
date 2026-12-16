// Linked as a separate object so both imports remain weak in the consumer.
#![no_std]

#[unsafe(no_mangle)]
pub extern "C" fn forge_present_fn(value: i32) -> i32 {
    value + 1
}

#[unsafe(no_mangle)]
pub static forge_present_data: u32 = 0x1357_2468;
