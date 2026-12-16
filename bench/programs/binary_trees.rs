// Binary trees: allocation-heavy recursion with Box.
struct Tree { l: Option<Box<Tree>>, r: Option<Box<Tree>> }
fn bottom_up(d: u32) -> Box<Tree> { if d == 0 { Box::new(Tree { l: None, r: None }) } else { Box::new(Tree { l: Some(bottom_up(d - 1)), r: Some(bottom_up(d - 1)) }) } }
fn check(t: &Tree) -> u32 { 1 + t.l.as_ref().map_or(0, |l| check(l)) + t.r.as_ref().map_or(0, |r| check(r)) }
fn main() {
    let n: u32 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(18);
    let max_depth = n.max(6);
    println!("stretch tree of depth {}\t check: {}", max_depth + 1, check(&bottom_up(max_depth + 1)));
    let long_lived = bottom_up(max_depth);
    let mut d = 4;
    while d <= max_depth {
        let iters = 1 << (max_depth - d + 4);
        let mut c = 0;
        for _ in 0..iters { c += check(&bottom_up(d)); }
        println!("{}\t trees of depth {}\t check: {}", iters, d, c);
        d += 2;
    }
    println!("long lived tree of depth {}\t check: {}", max_depth, check(&long_lived));
}
