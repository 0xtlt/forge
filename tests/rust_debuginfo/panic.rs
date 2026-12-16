#[inline(never)]
fn pick(v: &[u32], i: usize) -> u32 {
    let k = i + 0;
    v[k]
}

#[inline(never)]
fn level1(n: usize) -> u32 {
    let v = vec![1u32, 2, 3];
    let a = pick(&v, 1);
    println!("a = {a}");
    pick(&v, n) + a
}

fn main() {
    let n = std::env::args().count() + 6;
    let r = level1(n);
    println!("r = {r}");
}
