//! deps: regex = "1"
//! deps: aho-corasick = "1"
//! deps: memchr = "2"
//! deps: bstr = "1"
use bstr::ByteSlice;
use regex::Regex;

fn text() -> String {
    let words = [
        "alpha", "beta", "gamma", "delta", "2024-01-15", "foo@example.com", "x=42", "y=-7", "The", "quick", "brown", "fox",
        "1999-12-31", "bar.baz@test.org",
    ];
    let mut s = String::new();
    let mut x = 12345u32;
    for i in 0..4000 {
        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        s.push_str(words[(x >> 16) as usize % words.len()]);
        s.push(if i % 17 == 16 { '\n' } else { ' ' });
    }
    s
}

fn main() {
    let t = text();
    let date = Regex::new(r"(\d{4})-(\d{2})-(\d{2})").unwrap();
    let mail = Regex::new(r"(?i)\b[a-z.]+@[a-z]+\.(com|org)\b").unwrap();
    let kv = Regex::new(r"(?P<k>[xy])=(?P<v>-?\d+)").unwrap();
    println!("dates {} mails {} kv {}", date.find_iter(&t).count(), mail.find_iter(&t).count(), kv.find_iter(&t).count());
    let sum: i64 = kv.captures_iter(&t).map(|c| c["v"].parse::<i64>().unwrap()).sum();
    println!("sum {sum}");
    let years: std::collections::BTreeMap<String, usize> = date.captures_iter(&t).fold(Default::default(), |mut m, c| {
        *m.entry(c[1].to_string()).or_default() += 1;
        m
    });
    println!("{years:?}");
    let r = date.replace_all(&t[..300], "$3/$2/$1");
    println!("{r}");
    let set = regex::RegexSet::new([r"^The", r"fox$", r"\d+", r"z{3}"]).unwrap();
    for line in t.lines().take(5) {
        println!("{:?}", set.matches(line).into_iter().collect::<Vec<_>>());
    }
    let words = Regex::new(r"\b\w+\b").unwrap();
    println!("words {}", words.find_iter(&t).count());
    println!("split {:?}", Regex::new(r"[ ,;]+").unwrap().split("a, b;c  d").collect::<Vec<_>>());

    let ac = aho_corasick::AhoCorasick::new(["quick", "fox", "gamma", "ta"]).unwrap();
    let mut counts = [0usize; 4];
    for m in ac.find_iter(&t) {
        counts[m.pattern().as_usize()] += 1;
    }
    println!("ac {counts:?}");
    let b = t.as_bytes();
    println!("memchr {:?} {:?} {}", memchr::memchr(b'@', b), memchr::memrchr(b'=', b), memchr::memchr_iter(b'\n', b).count());
    println!("memmem {} {:?}", memchr::memmem::find_iter(b, b"brown fox").count(), memchr::memmem::rfind(b, b"delta alpha"));
    println!("bstr {} {} {:?}", b.find_iter("beta").count(), b.fields().count(), b.lines().nth(3).map(|l| l.to_str_lossy().len()));
}
