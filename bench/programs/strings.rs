// String processing: UTF-8 iteration, splitting, parsing, formatting.
fn main() {
    let n: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(300_000);
    let mut text = String::new();
    for i in 0..n { text.push_str(&format!("{} élément-{} {:.2};", i, i % 97, i as f64 / 7.0)); }
    let mut total = 0u64; let mut words = 0usize; let mut nonascii = 0usize;
    for part in text.split(';') {
        for w in part.split_whitespace() { words += 1; if let Ok(v) = w.parse::<u64>() { total += v; } }
        nonascii += part.chars().filter(|c| !c.is_ascii()).count();
    }
    let upper = text[..1000].to_uppercase();
    println!("{} {} {} {}", total, words, nonascii, upper.len());
}
