//! One JSON string per request. Keep framing separate from each tested format.
use forge_std::{json, toml, yaml, Value};
use std::io::{self, BufRead};

fn main() {
    let format = std::env::args().nth(1).unwrap();
    for line in io::stdin().lock().lines() {
        let text: String = json::from_str(&line.unwrap()).unwrap();
        let reply = match format.as_str() {
            "toml" => toml::from_str::<Value>(&text).and_then(|v| toml::to_string(&v)),
            "yaml" => yaml::from_str::<Value>(&text).and_then(|v| yaml::to_string(&v)),
            "yaml-json" => yaml::from_str::<Value>(&text).and_then(|v| json::to_string(&v)),
            _ => panic!("expected toml, yaml or yaml-json"),
        };
        let row = match reply {
            Ok(s) => (true, s),
            Err(e) => (false, e.to_string()),
        };
        println!("{}", json::to_string(&row).unwrap());
    }
}
