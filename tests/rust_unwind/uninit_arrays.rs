// Arrays of uninitialized elements (`[MaybeUninit::uninit(); N]`): nothing is
// written when they are made, and what is written afterwards is read back.
use std::mem::MaybeUninit;

#[inline(never)]
fn fill(n: usize) -> u64 {
    let mut buf = [MaybeUninit::<u8>::uninit(); 4096];
    let mut words = [const { MaybeUninit::<u64>::uninit() }; 64];
    for i in 0..n.min(4096) {
        buf[i].write((i * 7) as u8);
    }
    for i in 0..n.min(64) {
        words[i].write(i as u64 * 3);
    }
    let mut s = 0u64;
    for i in 0..n.min(4096) {
        s += unsafe { buf[i].assume_init() } as u64;
    }
    for i in 0..n.min(64) {
        s += unsafe { words[i].assume_init() };
    }
    s
}

fn main() {
    // A stable sort of more than 20 elements takes its scratch from such an array.
    let mut v: Vec<(u32, u32)> = (0..500u32).map(|i| ((i * 7919) % 101, i)).collect();
    v.sort_by_key(|p| p.0);
    println!("{} {} {:?} {:?}", fill(10), fill(5000), v[0], v[499]);
    let zeros = [0u8; 300];
    let ones = [1u16; 40];
    let pairs = [(3u8, 4u32); 12];
    println!(
        "{} {} {}",
        zeros.iter().map(|&b| b as u32).sum::<u32>(),
        ones.iter().map(|&b| b as u32).sum::<u32>(),
        pairs.iter().map(|p| p.0 as u32 + p.1).sum::<u32>()
    );
}
