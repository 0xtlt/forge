// Parses Rust source with syn and prints a summary (exercises syn's parser and printer).
use quote::ToTokens;
fn main() {
    let src = std::fs::read_to_string(std::env::args().nth(1).unwrap_or_else(|| file!().to_string())).unwrap();
    let file: syn::File = syn::parse_file(&src).expect("parse");
    let mut fns = 0;
    for item in &file.items { if let syn::Item::Fn(_) = item { fns += 1; } }
    let printed = file.to_token_stream().to_string();
    println!("items={} fns={} tokens_len={}", file.items.len(), fns, printed.len());
}
