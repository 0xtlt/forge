#![feature(f128)]
use abi_provider::*;

fn main() {
    assert_eq!(private_asm_word(), 0x1234_5678);
    assert_eq!(weighted(1, 2, 3, 4, 5, 6, 7, 11.0), 151);
    assert_eq!(invoke_sysv(core::hint::black_box(weighted)), 151);
    let record = core::hint::black_box(records as extern "C" fn(Three, Large, f64, u64, Three) -> Large);
    assert_eq!(record(Three([1, 3, 5]), Large([17, 19, 23]), 7.5, 29, Three([2, 4, 8])), Large([22, 36, 27]));
    let x = core::hint::black_box(0x7766_5544_3322_1100_ffee_ddcc_bbaa_9988u128);
    assert_eq!(wide_c(x, !x), x.rotate_left(33) ^ !x);
    assert_eq!(wide_rust(7, 11, 13, x, 17), (x + 31).rotate_left(11) ^ 17);
    let a = core::hint::black_box(1.25f128);
    let b = core::hint::black_box(2.5f128);
    assert_eq!(quad_rust(1, 2, 3, a, b).to_bits(), 3.75f128.to_bits());
    assert_eq!(quad_c(a, b).to_bits(), 3.125f128.to_bits());
    assert_eq!(quad_c(b, a).to_bits(), (-2.5f128).to_bits());
    assert_eq!(quad_widen(-17, 0.75).to_bits(), (-16.25f128).to_bits());
    assert_eq!(quad_narrow(-1.5), (-1, 0, -1.5));
    let (i, u, f) = quad_narrow(f128::NAN);
    assert!(i == 0 && u == 0 && f.is_nan());
    assert_eq!(quad_narrow(f128::INFINITY), (i128::MAX, u32::MAX, f64::INFINITY));
    assert_eq!(quad_narrow(f128::NEG_INFINITY), (i128::MIN, 0, f64::NEG_INFINITY));
    assert_eq!(pair("windows", 3), "dows");
    unsafe { WORDS[2] += WORDS[0]; assert_eq!(WORDS[2], 24); }
    assert_eq!(bump(), 8);
    std::thread::spawn(|| unsafe {
        let initial = COUNTER;
        assert_eq!(initial, 7);
        COUNTER += 3;
        assert_eq!(bump(), 11);
    }).join().unwrap();
    assert_eq!(bump(), 9);
    println!("ABI and statics matched");
}
