// A cold invoke must preserve changes to a promoted field on both edges.
use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};

struct Buf {
    len: usize,
    heap: Vec<u64>,
}

impl Buf {
    #[cold]
    #[inline(never)]
    fn push_slow(&mut self, v: u64) {
        self.heap.push(v);
        self.len += 1;
    }
}

struct Node {
    val: u64,
    next: Option<Box<Node>>,
}

#[inline(never)]
fn collect(mut cur: Option<&Node>) -> usize {
    let mut b = Buf { len: 0, heap: Vec::new() };
    while let Some(n) = cur {
        if b.len < 2 {
            b.len += 1;
        } else {
            b.push_slow(n.val);
        }
        cur = n.next.as_deref();
    }
    b.len
}

struct Observed<'a> {
    len: usize,
    dropped: &'a Cell<usize>,
}

impl Drop for Observed<'_> {
    fn drop(&mut self) {
        self.dropped.set(self.len);
    }
}

#[cold]
#[inline(never)]
fn slow(b: &mut Observed<'_>, when: u64) {
    if when == 1 {
        panic!("before increment");
    }
    b.len += 1;
    if when == 2 {
        panic!("after increment");
    }
}

#[inline(never)]
fn collect_observed(mut cur: Option<&Node>, dropped: &Cell<usize>, when: u64) {
    let mut b = Observed { len: 0, dropped };
    while let Some(n) = cur {
        if b.len < 2 {
            b.len += 1;
        } else {
            slow(&mut b, when);
        }
        cur = n.next.as_deref();
    }
}

fn main() {
    let mut head = None;
    for i in 0..3u64 {
        head = Some(Box::new(Node { val: i, next: head }));
    }
    assert_eq!(collect(std::hint::black_box(head.as_deref())), 3);

    std::panic::set_hook(Box::new(|_| {}));
    for (when, expected) in [(0, 3), (1, 2), (2, 3)] {
        let dropped = Cell::new(0);
        let result = catch_unwind(AssertUnwindSafe(|| {
            collect_observed(std::hint::black_box(head.as_deref()), &dropped, when);
        }));
        assert_eq!(result.is_err(), when != 0);
        assert_eq!(dropped.get(), expected);
        println!("when={when} dropped={}", dropped.get());
    }
}
