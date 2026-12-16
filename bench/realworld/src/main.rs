use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Debug, PartialEq)]
struct Record { id: u64, name: String, tags: Vec<String>, score: f64, active: bool }

fn main() {
    let re = regex::Regex::new(r"(\w+)@(\w+)\.com").unwrap();
    let text = "alice@example.com, bob@test.com; carol@foo.com".repeat(2000);
    let n = re.captures_iter(&text).count();
    let recs: Vec<Record> = (0..20000).map(|i| Record { id: i, name: format!("user{i}"), tags: vec!["a".into(), format!("t{}", i % 7)], score: i as f64 * 0.5, active: i % 3 == 0 }).collect();
    let json = serde_json::to_string(&recs).unwrap();
    let back: Vec<Record> = serde_json::from_str(&json).unwrap();
    println!("{} {} {} {}", n, json.len(), back.len(), back == recs);
}
