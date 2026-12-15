// JavaScript ToInt32 truncates toward zero and wraps modulo 2^32.
#[cfg(target_arch = "aarch64")]
fn main() {
    use std::arch::aarch64::__jcvt;
    use std::hint::black_box;

    if !std::arch::is_aarch64_feature_detected!("jsconv") {
        return;
    }
    for (x, expected) in [
        (-0.0, 0),
        (42.75, 42),
        (-42.75, -42),
        (2_147_483_648.0, i32::MIN),
        (-2_147_483_649.0, i32::MAX),
        (4_294_967_297.5, 1),
        (-4_294_967_297.5, -1),
        (f64::MAX, 0),
        (f64::INFINITY, 0),
        (f64::NEG_INFINITY, 0),
        (f64::NAN, 0),
    ] {
        assert_eq!(unsafe { __jcvt(black_box(x)) }, expected, "{x}");
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {}
