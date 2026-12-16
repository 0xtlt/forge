//! deps: serde = { version = "1", features = ["derive"] }
//! deps: serde_json = "1"
//! deps: toml = "0.8"
//! deps: bincode = "1"
//! deps: csv = "1"
//! deps: ron = "0.12"
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Serialize, Deserialize, Debug, PartialEq, Clone)]
struct Point {
    x: f64,
    y: f64,
}

#[derive(Serialize, Deserialize, Debug, PartialEq, Clone)]
enum Shape {
    Circle { center: Point, radius: f64 },
    Poly(Vec<Point>),
    Empty,
}

#[derive(Serialize, Deserialize, Debug, PartialEq, Clone)]
struct Doc {
    name: String,
    id: u64,
    tags: Vec<String>,
    opt: Option<bool>,
    shapes: Vec<Shape>,
    meta: BTreeMap<String, i32>,
}

#[derive(Serialize, Deserialize, Debug, PartialEq)]
struct Row {
    city: String,
    pop: u32,
    area: f32,
}

fn doc(i: u64) -> Doc {
    Doc {
        name: format!("doc-{i}"),
        id: i * 7919,
        tags: (0..i % 4).map(|k| format!("t{k}")).collect(),
        opt: if i % 2 == 0 { Some(i % 3 == 0) } else { None },
        shapes: vec![
            Shape::Circle { center: Point { x: i as f64 * 0.5, y: -1.25 }, radius: 3.0 + i as f64 },
            Shape::Poly((0..3).map(|k| Point { x: k as f64, y: (k * k) as f64 / 3.0 }).collect()),
            Shape::Empty,
        ],
        meta: (0..3).map(|k| (format!("k{k}"), (i as i32 - 2) * k)).collect(),
    }
}

fn main() {
    let docs: Vec<Doc> = (0..6).map(doc).collect();
    let json = serde_json::to_string(&docs).unwrap();
    println!("json {} {}", json.len(), &json[..120]);
    let back: Vec<Doc> = serde_json::from_str(&json).unwrap();
    assert_eq!(back, docs);
    println!("{}", serde_json::to_string_pretty(&docs[1]).unwrap());
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    println!("value {} {:?}", v[3]["shapes"][0]["Circle"]["radius"], v[2]["tags"]);
    let bad: Result<Doc, _> = serde_json::from_str("{\"name\": 3}");
    println!("err {}", bad.unwrap_err());

    let t = toml::to_string(&docs[2]).unwrap();
    println!("toml:\n{t}");
    let tb: Doc = toml::from_str(&t).unwrap();
    assert_eq!(tb, docs[2]);

    let b = bincode::serialize(&docs).unwrap();
    println!("bincode {} sum {}", b.len(), b.iter().map(|&x| x as u64).sum::<u64>());
    let bb: Vec<Doc> = bincode::deserialize(&b).unwrap();
    assert_eq!(bb, docs);

    let r = ron::to_string(&docs[3]).unwrap();
    println!("ron {r}");
    let rb: Doc = ron::from_str(&r).unwrap();
    assert_eq!(rb, docs[3]);

    let mut w = csv::Writer::from_writer(Vec::new());
    for i in 0..5u32 {
        w.serialize(Row { city: format!("City, \"{i}\""), pop: i * 1000 + 17, area: i as f32 * 1.5 }).unwrap();
    }
    let data = String::from_utf8(w.into_inner().unwrap()).unwrap();
    print!("csv:\n{data}");
    let mut rd = csv::Reader::from_reader(data.as_bytes());
    let rows: Vec<Row> = rd.deserialize().map(|r| r.unwrap()).collect();
    println!("{:?}", rows.last());
}
