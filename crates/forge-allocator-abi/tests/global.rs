//! A real program on top of `ForgeAlloc`: the test harness and every collection here use it.

use forge_allocator_abi::ForgeAlloc;
use std::alloc::{Layout, alloc, dealloc, realloc};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::hint::black_box;
use std::sync::mpsc;
use std::thread;

#[global_allocator]
static GLOBAL: ForgeAlloc = ForgeAlloc::new();

#[test]
fn collections_keep_their_contents() {
    let mut numbers = Vec::new();
    let mut queue = VecDeque::new();
    let mut words = HashMap::new();
    let mut sorted = BTreeMap::new();
    let mut text = String::new();
    for i in 0..200_000u64 {
        numbers.push(i * i);
        queue.push_back(i);
        if i % 3 == 0 {
            assert_eq!(queue.pop_front(), Some(i / 3));
        }
        if i % 10 == 0 {
            words.insert(format!("word {i}"), vec![i; (i % 100) as usize]);
            sorted.insert(i.reverse_bits(), i.to_string());
            text.push_str(&i.to_string());
        }
    }
    assert!(
        numbers
            .iter()
            .enumerate()
            .all(|(i, n)| *n == (i * i) as u64)
    );
    assert!(queue.iter().copied().eq(200_000 / 3 + 1..200_000));
    for i in (0..200_000u64).step_by(10) {
        assert_eq!(words[&format!("word {i}")], vec![i; (i % 100) as usize]);
        assert_eq!(sorted[&i.reverse_bits()], i.to_string());
    }
    words.retain(|word, _| word.ends_with("00"));
    words.shrink_to_fit();
    assert_eq!(words.len(), 1999);
    let expected: usize = (0..200_000usize)
        .step_by(10)
        .map(|i| i.to_string().len())
        .sum();
    assert_eq!(text.len(), expected);
    numbers.truncate(10);
    numbers.shrink_to_fit();
    assert_eq!(numbers, [0, 1, 4, 9, 16, 25, 36, 49, 64, 81]);
}

#[test]
fn channels_move_blocks_between_threads() {
    let (sender, receiver) = mpsc::channel::<(usize, Vec<String>)>();
    let producers: Vec<_> = (0..4)
        .map(|producer| {
            let sender = sender.clone();
            thread::spawn(move || {
                for i in 0..5000 {
                    let text = (0..i % 7).map(|n| format!("{producer}-{i}-{n}")).collect();
                    sender.send((producer * 5000 + i, text)).unwrap();
                }
            })
        })
        .collect();
    drop(sender);
    let mut seen = vec![false; 20_000];
    for (id, text) in receiver {
        let (producer, i) = (id / 5000, id % 5000);
        assert_eq!(text.len(), i % 7);
        for (n, word) in text.iter().enumerate() {
            assert_eq!(*word, format!("{producer}-{i}-{n}"));
        }
        assert!(!std::mem::replace(&mut seen[id], true));
    }
    assert!(seen.into_iter().all(|seen| seen));
    producers
        .into_iter()
        .for_each(|thread| thread.join().unwrap());
}

#[test]
fn thread_variables_allocate_while_the_thread_ends() {
    struct Last(Vec<String>);
    impl Drop for Last {
        fn drop(&mut self) {
            self.0.extend((0..100).map(|i| i.to_string()));
            assert_eq!(self.0.len(), 101);
        }
    }
    thread_local!(static LAST: Last = Last(vec!["first".to_owned()]));
    for _ in 0..50 {
        thread::spawn(|| LAST.with(|last| assert_eq!(last.0[0], "first")))
            .join()
            .unwrap();
    }
}

#[test]
fn types_without_size_need_no_memory() {
    #[repr(align(65536))]
    struct Aligned;
    let units: Vec<()> = (0..1000).map(|_| ()).collect();
    let aligned: Vec<Aligned> = (0..1000).map(|_| Aligned).collect();
    assert_eq!((units.len(), aligned.len()), (1000, 1000));
    assert_eq!(aligned.as_ptr().addr() % 65536, 0);
    let empty: Box<[u8]> = Box::new([]);
    assert_eq!(empty.len(), 0);
}

#[test]
fn impossible_sizes_fail_without_a_panic() {
    let huge = Layout::from_size_align(isize::MAX as usize - 4095, 4096).unwrap();
    let small = Layout::new::<[u64; 4]>();
    unsafe {
        // Without `black_box`, the compiler can remove the request and assume that it works.
        assert!(black_box(alloc(huge)).is_null());
        let block = alloc(small).cast::<u64>();
        block.write(7);
        assert!(black_box(realloc(block.cast(), small, isize::MAX as usize - 7)).is_null());
        assert_eq!(block.read(), 7);
        dealloc(block.cast(), small);
    }
    assert!(Vec::<u8>::new().try_reserve(isize::MAX as usize).is_err());
}
