// Constants with uninitialized bytes: an empty inline vector (a length and
// N uninitialized elements), a buffer of `MaybeUninit`, a constant whose
// initialized parts hold a pointer. Writing one copies its initialized
// bytes only (tests/run_uninit_const.sh also checks that no `memcpy` call
// is left in this file's object at -O3).
#![allow(dead_code)]
use std::hint::black_box;
use std::mem::MaybeUninit;

#[derive(Clone, Copy)]
struct Inline<const N: usize> {
    len: usize,
    data: [MaybeUninit<[u64; 3]>; N],
    tag: u32,
}

impl<const N: usize> Inline<N> {
    const EMPTY: Self = Inline { len: 0, data: [MaybeUninit::uninit(); N], tag: 0xfeed };

    fn push(&mut self, v: [u64; 3]) {
        self.data[self.len] = MaybeUninit::new(v);
        self.len += 1;
    }

    fn sum(&self) -> u64 {
        self.data[..self.len].iter().map(|e| unsafe { e.assume_init_ref() }.iter().sum::<u64>()).sum::<u64>() + self.tag as u64
    }
}

struct Holder {
    head: u64,
    items: Inline<14>,
    tail: u64,
}

#[inline(never)]
fn hold(slots: &mut Vec<Holder>, h: u64) {
    slots.push(Holder { head: h, items: Inline::EMPTY, tail: !h });
}

#[inline(never)]
fn boxed(h: u64) -> Box<Holder> {
    let mut v = Holder { head: h, items: Inline::EMPTY, tail: h ^ 5 };
    if h & 1 == 1 {
        v.items.push([h, 2, 3]);
    }
    Box::new(v)
}

const SCRATCH: MaybeUninit<[u64; 40]> = MaybeUninit::uninit();

#[inline(never)]
fn scratch(n: usize) -> u64 {
    let mut b = SCRATCH;
    let p = b.as_mut_ptr() as *mut u64;
    for i in 0..n.min(40) {
        unsafe { p.add(i).write(i as u64 * 3) };
    }
    (0..n.min(40)).map(|i| unsafe { p.add(i).read() }).sum()
}

struct Named {
    name: &'static str,
    pad: [MaybeUninit<u64>; 12],
    id: u16,
}

const NAMED: Named = Named { name: "forge", pad: [MaybeUninit::uninit(); 12], id: 77 };

#[inline(never)]
fn named(out: &mut Vec<Named>) {
    out.push(NAMED);
}

fn main() {
    let mut slots = Vec::new();
    for h in 0..5u64 {
        hold(&mut slots, black_box(h * 1000 + 7));
    }
    slots[3].items.push([1, 2, 3]);
    for s in &slots {
        print!("{}/{}/{}/{} ", s.head, s.items.len, s.items.sum(), s.tail);
    }
    println!();
    for h in [4u64, 9] {
        let b = boxed(black_box(h));
        print!("{}/{}/{}/{} ", b.head, b.items.len, b.items.sum(), b.tail);
    }
    println!();
    println!("{} {}", scratch(black_box(0)), scratch(black_box(33)));
    let mut names = Vec::new();
    named(&mut names);
    named(&mut names);
    println!("{} {} {}", names[1].name, names[0].id, names.len());
}
