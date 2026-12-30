mod model;
use model::*;
use std::io::{self, Read};

fn main() {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input).unwrap();
    let doc: Manifest = codec::from_str(&input).unwrap();
    print!("{}", codec::to_string(&doc).unwrap());
}
