use std::collections::{BTreeMap, HashMap, HashSet, VecDeque, BinaryHeap};
use std::rc::Rc;
use std::sync::{Arc, Mutex, atomic::{AtomicUsize, Ordering}};
use std::cell::RefCell;

fn main() {
    let mut m: HashMap<String, usize> = HashMap::new();
    for w in "a b c a b a".split_whitespace() { *m.entry(w.to_string()).or_insert(0) += 1; }
    let mut kv: Vec<_> = m.iter().collect(); kv.sort();
    println!("{:?}", kv);
    let s: HashSet<u64> = (0..1000u64).map(|x| x * x % 97).collect();
    println!("{}", s.len());
    let mut b = BTreeMap::new();
    for i in 0..50 { b.insert(i * 7 % 13, i); }
    println!("{:?}", b.iter().take(5).collect::<Vec<_>>());
    let mut dq: VecDeque<i32> = VecDeque::new();
    for i in 0..10 { if i % 2 == 0 { dq.push_back(i) } else { dq.push_front(i) } }
    println!("{:?}", dq);
    let mut h = BinaryHeap::from(vec![5, 1, 8, 3, 9, 2]);
    let mut out = vec![]; while let Some(x) = h.pop() { out.push(x); }
    println!("{:?}", out);
    let shared = Rc::new(RefCell::new(vec![1, 2, 3]));
    let s2 = Rc::clone(&shared); s2.borrow_mut().push(4);
    println!("{:?} rc={}", shared.borrow(), Rc::strong_count(&shared));
    let counter = Arc::new(AtomicUsize::new(0));
    let data = Arc::new(Mutex::new(Vec::new()));
    let handles: Vec<_> = (0..4).map(|t| { let c = Arc::clone(&counter); let d = Arc::clone(&data);
        std::thread::spawn(move || { for _ in 0..100 { c.fetch_add(1, Ordering::SeqCst); } d.lock().unwrap().push(t); }) }).collect();
    for h in handles { h.join().unwrap(); }
    let mut d = data.lock().unwrap().clone(); d.sort();
    println!("{} {:?}", counter.load(Ordering::SeqCst), d);
    let mut v: Vec<u64> = (0..10000).map(|i| (i * 2654435761u64) % 1000003).collect();
    v.sort_unstable(); println!("{} {} {}", v[0], v[5000], v[9999]);
    let text = String::from("Hello, Wörld! ") .repeat(3);
    println!("{} {} {}", text.to_uppercase(), text.chars().rev().count(), text.find(|c: char| c == 'ö').is_some());
    let parsed: Result<Vec<i32>, _> = "1,2,x".split(',').map(|s| s.parse::<i32>()).collect();
    println!("{:?}", parsed.is_err());
}
