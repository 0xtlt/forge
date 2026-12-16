// Exact pointer differences with power-of-two, odd and composite strides.
use std::hint::black_box;

#[inline(never)]
fn distances<const N: usize>(a: *const [u8; N], b: *const [u8; N]) -> (isize, isize, usize) {
    unsafe { (a.offset_from(b), b.offset_from(a), b.offset_from_unsigned(a)) }
}

fn check<const N: usize>() {
    let xs = [[0; N]; 9];
    for n in 0..=xs.len() {
        let start = black_box(xs.as_ptr());
        let end = black_box(start.wrapping_add(n));
        let got = distances(start, end);
        assert_eq!(got, (-(n as isize), n as isize, n));
        println!("{N} {n} {got:?}");
    }
}

fn main() {
    check::<1>();
    check::<3>();
    check::<8>();
    check::<14>();
    check::<72>();
    check::<255>();
}
