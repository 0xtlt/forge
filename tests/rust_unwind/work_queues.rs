// Loops over a queue with a loop inside: the fields of the queue stay in
// registers, whatever `grow`, a message behind a flag and an unwinding call
// see of them. The order of the elements, the messages and the drops must
// not show it.
use std::cell::RefCell;
use std::collections::VecDeque;
use std::hint::black_box;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Each `u` of the queue pushes `u + 1` to `u + width`, below `n`. The
/// flag is a constant of every call: one prints, the others do not.
#[inline(never)]
fn spread(n: usize, width: usize, trace: bool) -> (usize, u64) {
    let mut seen = vec![false; n];
    let mut queue = VecDeque::new();
    let (mut count, mut order) = (0, 0u64);
    seen[0] = true;
    queue.push_back(0usize);
    while let Some(u) = queue.pop_front() {
        if trace {
            println!("take {u}, {} wait", queue.len());
        }
        count += 1;
        order = order.wrapping_mul(1_000_003).wrapping_add(u as u64);
        for v in u + 1..=u + width {
            if v < n && !seen[v] {
                seen[v] = true;
                if trace {
                    println!("add {v}");
                }
                queue.push_back(v);
            }
        }
    }
    (count, order)
}

/// Pops `pop` elements for each `push` pushed: the ring wraps around, and
/// grows while it does.
#[inline(never)]
fn ring(rounds: usize, push: usize, pop: usize, capacity: usize) -> Vec<usize> {
    let mut queue = VecDeque::with_capacity(capacity);
    let mut out = Vec::new();
    let mut next = 0;
    for _ in 0..rounds {
        for _ in 0..push {
            queue.push_back(next);
            next += 1;
        }
        for _ in 0..pop {
            match queue.pop_front() {
                Some(x) => out.push(x),
                None => break,
            }
        }
    }
    while let Some(x) = queue.pop_front() {
        out.push(x);
    }
    out
}

/// The last element first.
#[inline(never)]
fn stack(n: usize, verbose: bool) -> u64 {
    let mut stack = vec![1usize];
    let mut sum = 0u64;
    while let Some(u) = stack.pop() {
        if verbose {
            println!("pop {u:?} of {:?}", stack);
        }
        sum = sum.wrapping_mul(31).wrapping_add(u as u64);
        for v in [2 * u, 2 * u + 1] {
            if v <= n {
                stack.push(v);
            }
        }
    }
    sum
}

/// No bytes: only the length of the queue moves.
#[inline(never)]
fn units(n: usize) -> usize {
    let mut queue = VecDeque::new();
    let mut taken = 0;
    queue.push_back(());
    while let Some(()) = queue.pop_front() {
        taken += 1;
        for _ in 0..2 {
            if taken + queue.len() < n {
                queue.push_back(());
            }
        }
    }
    taken
}

thread_local!(static DROPS: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) });

struct Tracked(u32);

impl Drop for Tracked {
    fn drop(&mut self) {
        DROPS.with_borrow_mut(|d| d.push(self.0));
    }
}

/// Fails on element `at`: what the queue holds then is dropped, in order.
#[inline(never)]
fn failing(n: u32, at: u32, trace: bool) -> u32 {
    let mut queue = VecDeque::new();
    let mut last = 0;
    queue.push_back(Tracked(1));
    while let Some(u) = queue.pop_front() {
        if trace {
            println!("at {}", u.0);
        }
        last = u.0;
        for v in [2 * u.0, 2 * u.0 + 1] {
            if v == at {
                panic!("{} elements wait", queue.len());
            }
            if v <= n {
                queue.push_back(Tracked(v));
            }
        }
    }
    last
}

/// The queue behind a reference: its caller sees it after the panic too.
struct Work {
    queue: VecDeque<u32>,
    done: u64,
}

impl Work {
    #[inline(never)]
    fn run(&mut self, n: u32, stop: u32) {
        while let Some(u) = self.queue.pop_front() {
            self.done += 1;
            assert!(u != stop, "stopped at {u}");
            for v in [3 * u + 1, 3 * u + 2, 3 * u + 3] {
                if v < n {
                    self.queue.push_back(v);
                }
            }
        }
    }
}

/// Recursive, with the flag: no copies of copies.
#[inline(never)]
fn descend(n: u32, trace: bool) -> u32 {
    let mut sum = 0;
    for k in 0..n {
        if trace {
            println!("{n}: {k}");
        }
        sum += descend(k, trace) + 1;
    }
    sum
}

fn main() {
    println!("{:?}", spread(7, 3, true));
    for (n, width) in [(1, 1), (2, 1), (5, 4), (100, 3), (1000, 70), (5000, 1500)] {
        println!("{n} {width}: {:?}", spread(black_box(n), black_box(width), false));
    }
    // Through a pointer, with a flag only known here.
    let f: fn(usize, usize, bool) -> (usize, u64) = black_box(spread);
    println!("{:?} {:?}", f(4, 2, black_box(true)), f(300, 2, black_box(false)));

    for (rounds, push, pop, capacity) in [(0, 3, 1, 0), (1, 1, 1, 0), (50, 3, 2, 4), (200, 5, 4, 7), (40, 2, 3, 3), (300, 7, 6, 0)] {
        let out = ring(black_box(rounds), black_box(push), black_box(pop), black_box(capacity));
        assert!(out.iter().copied().eq(0..rounds * push), "first in, first out");
        println!("{rounds} {push} {pop} {capacity}: {}", out.len());
    }

    println!("{} {}", stack(5, true), stack(black_box(10_000), false));
    println!("{} {}", units(black_box(1)), units(black_box(100_000)));
    println!("{} {}", descend(3, true), descend(black_box(10), false));

    std::panic::set_hook(Box::new(|_| {}));
    for (n, at) in [(0, 0), (1, 2), (20, 0), (20, 13), (100, 64), (100, 101)] {
        for trace in [false, true] {
            let r = if trace && n < 30 {
                catch_unwind(|| failing(black_box(n), black_box(at), true))
            } else {
                catch_unwind(|| failing(black_box(n), black_box(at), false))
            };
            let r = r.map_err(|e| e.downcast_ref::<String>().cloned());
            println!("{n} {at}: {r:?}, dropped {:?}", DROPS.take());
        }
    }
    for stop in [0, 5, 39, 1000] {
        let mut work = Work { queue: VecDeque::from([0]), done: 0 };
        let r = catch_unwind(AssertUnwindSafe(|| work.run(black_box(60), black_box(stop))));
        println!("{stop}: {} done {} left {:?}", r.is_err(), work.done, work.queue);
    }
}
