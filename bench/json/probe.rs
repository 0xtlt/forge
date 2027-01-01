mod model;
use std::io::{Read, Write};

fn main() {
    let mut bytes = Vec::new();
    std::io::stdin().read_to_end(&mut bytes).unwrap();
    let rows = model::decode(&mut bytes, "slice", "");
    std::io::stdout().write_all(&model::encode(&rows)).unwrap();
}
