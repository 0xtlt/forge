//! deps: tokio = { version = "1", features = ["rt", "macros", "sync", "time"] }
//! deps: futures = "0.3"
//! deps: async-trait = "0.1"
//! deps: bytes = "1"
use bytes::{Buf, BufMut, Bytes, BytesMut};
use futures::stream::{self, StreamExt};

#[async_trait::async_trait]
trait Store {
    async fn get(&self, k: u32) -> Option<String>;
}

struct Mem(Vec<String>);

#[async_trait::async_trait]
impl Store for Mem {
    async fn get(&self, k: u32) -> Option<String> {
        tokio::task::yield_now().await;
        self.0.get(k as usize).cloned()
    }
}

async fn fib(n: u32) -> u64 {
    if n < 2 {
        return n as u64;
    }
    let (a, b) = futures::join!(Box::pin(fib(n - 1)), Box::pin(fib(n - 2)));
    a + b
}

#[tokio::main(flavor = "current_thread")]
async fn main() {
    println!("fib {}", fib(18).await);
    let (tx, mut rx) = tokio::sync::mpsc::channel::<(usize, u64)>(4);
    let mut handles = Vec::new();
    for w in 0..5usize {
        let tx = tx.clone();
        handles.push(tokio::spawn(async move {
            let mut acc = 0u64;
            for i in 0..50u64 {
                acc = acc.wrapping_mul(31).wrapping_add(i * w as u64);
                if i % 10 == 0 {
                    tx.send((w, acc)).await.unwrap();
                }
            }
            acc
        }));
    }
    drop(tx);
    let mut got = Vec::new();
    while let Some(m) = rx.recv().await {
        got.push(m);
    }
    got.sort();
    let mut sums = Vec::new();
    for h in handles {
        sums.push(h.await.unwrap());
    }
    println!("{} {:?} {:?}", got.len(), &got[..3], sums);

    let store: Box<dyn Store + Send + Sync> = Box::new(Mem((0..10).map(|i| format!("v{i}")).collect()));
    let found: Vec<Option<String>> = stream::iter([1u32, 5, 12, 9]).then(|k| store.get(k)).collect().await;
    println!("{found:?}");
    let total: u64 = stream::iter(0..100u64).map(|x| async move { x * x }).buffered(8).fold(0, |a, b| async move { a + b }).await;
    let evens: Vec<u64> = stream::unfold(0u64, |s| async move { if s < 20 { Some((s, s + 2)) } else { None } }).collect().await;
    println!("{total} {evens:?}");

    let sem = std::sync::Arc::new(tokio::sync::Semaphore::new(2));
    let shared = std::sync::Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let (otx, orx) = tokio::sync::oneshot::channel::<u32>();
    let tasks: Vec<_> = (0..6u32)
        .map(|i| {
            let (sem, shared) = (sem.clone(), shared.clone());
            tokio::spawn(async move {
                let _p = sem.acquire().await.unwrap();
                tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                shared.lock().await.push(i);
            })
        })
        .collect();
    tokio::spawn(async move {
        let _ = otx.send(77);
    });
    for t in tasks {
        t.await.unwrap();
    }
    let mut s = shared.lock().await.clone();
    s.sort();
    println!("{s:?} {:?}", orx.await);
    let r = tokio::time::timeout(std::time::Duration::from_millis(5), std::future::pending::<()>()).await;
    println!("timeout {}", r.is_err());

    let mut b = BytesMut::with_capacity(8);
    b.put_u32(0xdead_beef);
    b.put_slice(b"hello world");
    b.put_u16_le(513);
    b.put_f64(1.5);
    let mut frozen: Bytes = b.freeze();
    let tail = frozen.split_off(15);
    println!("{:x} {:?} {} {:?}", frozen.get_u32(), &frozen[..5], frozen.remaining(), &tail[..]);
    let mut t = tail.clone();
    println!("{} {}", t.get_u16_le(), t.get_f64());
}
