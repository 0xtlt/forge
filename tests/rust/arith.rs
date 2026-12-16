#[inline(never)]
fn fib(n: u64) -> u64 { if n < 2 { n } else { fib(n - 1) + fib(n - 2) } }

#[inline(never)]
fn sum_slice(v: &[i32]) -> i64 { v.iter().map(|&x| x as i64).sum() }

#[derive(Debug, Clone, Copy, PartialEq)]
enum Shape { Circle(f64), Rect { w: f64, h: f64 }, Empty }

#[inline(never)]
fn area(s: Shape) -> f64 {
    match s { Shape::Circle(r) => 3.14159 * r * r, Shape::Rect { w, h } => w * h, Shape::Empty => 0.0 }
}

trait Animal { fn speak(&self) -> String; fn legs(&self) -> u32 { 4 } }
struct Dog; struct Bird(u8);
impl Animal for Dog { fn speak(&self) -> String { "woof".to_string() } }
impl Animal for Bird { fn speak(&self) -> String { format!("tweet{}", self.0) } fn legs(&self) -> u32 { 2 } }

fn main() {
    let v: Vec<i32> = (1..=100).collect();
    println!("fib(20) = {}", fib(20));
    println!("sum = {}", sum_slice(&v));
    let shapes = [Shape::Circle(1.0), Shape::Rect { w: 2.0, h: 3.5 }, Shape::Empty];
    for s in shapes.iter() { println!("{:?} -> {:.3}", s, area(*s)); }
    let zoo: Vec<Box<dyn Animal>> = vec![Box::new(Dog), Box::new(Bird(7))];
    for a in &zoo { println!("{} {}", a.speak(), a.legs()); }
    let mut words: Vec<String> = "the quick brown fox jumps over the lazy dog".split(' ').map(String::from).collect();
    words.sort();
    words.dedup();
    println!("{}", words.join(","));
    let opt: Option<u32> = v.iter().position(|&x| x == 42).map(|i| i as u32);
    println!("{:?} {}", opt, u8::MAX.wrapping_add(3));
    let x: i128 = 1 << 100; println!("{}", (x >> 90) as u64);
}
