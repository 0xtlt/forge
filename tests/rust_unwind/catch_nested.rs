// catch_unwind: nesting, payload types, resume_unwind, panic_any, rethrow,
// catching in loops, state that survives a caught panic, threads.
use std::any::Any;
use std::panic::{self, AssertUnwindSafe};

#[derive(Debug, PartialEq)]
struct Custom(u32, &'static str);

fn describe(e: &(dyn Any + Send)) -> String {
    if let Some(s) = e.downcast_ref::<&str>() {
        format!("str:{s}")
    } else if let Some(s) = e.downcast_ref::<String>() {
        format!("string:{s}")
    } else if let Some(c) = e.downcast_ref::<Custom>() {
        format!("custom:{c:?}")
    } else if let Some(n) = e.downcast_ref::<i32>() {
        format!("i32:{n}")
    } else {
        "unknown".to_string()
    }
}

#[inline(never)]
fn thrower(kind: u32) -> u32 {
    match kind {
        0 => 7,
        1 => panic!("static message"),
        2 => panic!("formatted {}", kind * 21),
        3 => panic::panic_any(Custom(3, "three")),
        4 => panic::panic_any(-4i32),
        5 => {
            let v: Vec<u32> = Vec::new();
            v[kind as usize]
        }
        6 => {
            let o: Option<u32> = None;
            o.unwrap()
        }
        7 => {
            let r: Result<u32, String> = Err("bad".into());
            r.expect("expected")
        }
        8 => "12x".parse::<u32>().unwrap(),
        _ => unreachable!("kind {kind}"),
    }
}

#[inline(never)]
fn nested(depth: u32, kind: u32) -> String {
    if depth == 0 {
        return format!("v{}", thrower(kind));
    }
    match panic::catch_unwind(|| nested(depth - 1, kind)) {
        Ok(s) => format!("ok{depth}({s})"),
        Err(e) => {
            if depth % 2 == 0 {
                // Rethrow every other level.
                panic::resume_unwind(e)
            } else {
                format!("caught{depth}({})", describe(&*e))
            }
        }
    }
}

struct Counter<'a>(&'a mut u32);
impl Drop for Counter<'_> {
    fn drop(&mut self) {
        *self.0 += 100;
    }
}

struct Catches;
impl Drop for Catches {
    fn drop(&mut self) {
        let r = panic::catch_unwind(|| thrower(2));
        println!("in drop: {}", describe(&*r.unwrap_err()));
    }
}

fn main() {
    panic::set_hook(Box::new(|info| {
        let loc = info.location().map(|l| l.line()).unwrap_or(0);
        println!("  [hook line {loc}]");
    }));
    for kind in 0..10 {
        let r = panic::catch_unwind(|| thrower(kind));
        println!("kind {kind}: {}", match &r {
            Ok(v) => format!("ok {v}"),
            Err(e) => describe(&**e),
        });
    }
    for depth in 0..5 {
        for kind in [0, 1, 3] {
            let r = panic::catch_unwind(|| nested(depth, kind));
            println!("nested({depth},{kind}): {}", match &r {
                Ok(v) => v.clone(),
                Err(e) => format!("escaped {}", describe(&**e)),
            });
        }
    }
    // State mutated before the panic stays; drops run exactly once.
    let mut total = 0u32;
    let mut drops = 0u32;
    for i in 0..10u32 {
        let r = panic::catch_unwind(AssertUnwindSafe(|| {
            let _c = Counter(&mut drops);
            total += i;
            if i % 3 == 1 {
                panic!("i={i}");
            }
            total += 1000;
            i
        }));
        if let Err(e) = r {
            total += describe(&*e).len() as u32;
        }
    }
    println!("total {total} drops {drops}");
    // resume_unwind with a fresh payload does not call the hook.
    let r = panic::catch_unwind(|| -> u32 { panic::resume_unwind(Box::new(Custom(9, "resumed"))) });
    println!("resume: {}", describe(&*r.unwrap_err()));
    // A caught panic inside a Drop impl that runs during normal execution...
    drop(Catches);
    // ... and during unwinding (a nested panic that is caught is fine).
    let r = panic::catch_unwind(|| {
        let _c = Catches;
        thrower(1)
    });
    println!("outer: {}", describe(&*r.unwrap_err()));
    // Threads: a panic ends the thread, join reports it; mutex poisoning.
    let m = std::sync::Arc::new(std::sync::Mutex::new(5u32));
    let m2 = m.clone();
    let h = std::thread::spawn(move || {
        let mut g = m2.lock().unwrap();
        *g += 1;
        panic!("in thread");
    });
    println!("join: {}", describe(&*h.join().unwrap_err()));
    println!("poisoned: {} value {}", m.is_poisoned(), *m.lock().unwrap_or_else(|e| e.into_inner()));
    println!("done");
}
