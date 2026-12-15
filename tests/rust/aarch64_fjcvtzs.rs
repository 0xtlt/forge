// JavaScript ToInt32 truncates toward zero and wraps modulo 2^32.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "jsconv")]
#[inline(never)]
unsafe fn eq_select_and_branch_across_jcvt(a: i64, b: i64, x: f64) -> i64 {
    use std::arch::aarch64::__jcvt;
    let cond = a == b;
    let pre = if cond { 100 } else { 200 };
    let j = unsafe { __jcvt(x) } as i64;
    let post = if cond { 1000 } else { 2000 };
    if cond {
        pre + post + j + 10_000
    } else {
        pre + post + j + 20_000
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "jsconv")]
#[inline(never)]
unsafe fn lt_select_and_branch_across_jcvt(a: i64, b: i64, x: f64) -> i64 {
    use std::arch::aarch64::__jcvt;
    let cond = a < b;
    let pre = if cond { 100 } else { 200 };
    let j = unsafe { __jcvt(x) } as i64;
    let post = if cond { 1000 } else { 2000 };
    if cond {
        pre + post + j + 10_000
    } else {
        pre + post + j + 20_000
    }
}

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
    for (a, b) in [(5, 5), (5, 6), (6, 5), (-3, 2), (2, -3)] {
        for (x, j) in [(42.0, 42), (42.5, 42), (-0.0, 0), (2_147_483_648.0, i32::MIN as i64), (f64::NAN, 0)] {
            let eq_want = if a == b { 11_100 } else { 22_200 } + j;
            let lt_want = if a < b { 11_100 } else { 22_200 } + j;
            assert_eq!(
                unsafe { eq_select_and_branch_across_jcvt(black_box(a), black_box(b), black_box(x)) },
                eq_want,
                "eq a={a} b={b} x={x}"
            );
            assert_eq!(
                unsafe { lt_select_and_branch_across_jcvt(black_box(a), black_box(b), black_box(x)) },
                lt_want,
                "lt a={a} b={b} x={x}"
            );
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {}
