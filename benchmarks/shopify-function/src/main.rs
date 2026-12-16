//! Realistic Shopify Discount Function: volume tiers (integer cents), VIP bonus,
//! excluded tags and an order-wide cap. Reads the function input JSON on stdin and
//! writes the function result JSON on stdout (WASI), like a real Shopify Function.

use serde::{Deserialize, Serialize};
use std::io::{Read, Write};

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Input { cart: Cart, discount: DiscountCfg }

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct DiscountCfg { metafield: Option<Metafield> }
#[derive(Deserialize)]
struct Metafield { value: String }

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Config {
    tiers: Vec<Tier>,
    vip_tag: String,
    vip_bonus_bp: u32,
    excluded_tags: Vec<String>,
    max_discount_cents: u64,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Tier { min_qty: u32, percent_bp: u32 }

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Cart { lines: Vec<Line>, buyer_identity: Option<BuyerIdentity> }
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct BuyerIdentity { customer: Option<Customer> }
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Customer { has_tags: Vec<HasTag> }
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct HasTag { tag: String, has_tag: bool }

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Line { id: String, quantity: u32, cost: Cost, merchandise: Merchandise }
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Cost { amount_per_quantity: Money }
#[derive(Deserialize)]
struct Money { amount: String }
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Merchandise { id: String, product: Product }
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Product { id: String, vendor: String, tags: Vec<String> }

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Output { discounts: Vec<Discount>, discount_application_strategy: &'static str }
#[derive(Serialize)]
struct Discount { message: String, targets: Vec<Target>, value: Value }
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Target { cart_line: CartLineTarget }
#[derive(Serialize)]
struct CartLineTarget { id: String }
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Value { fixed_amount: FixedAmount }
#[derive(Serialize)]
struct FixedAmount { amount: String }

fn parse_cents(s: &str) -> u64 {
    let (whole, frac) = match s.find('.') { Some(i) => (&s[..i], &s[i + 1..]), None => (s, "") };
    let w: u64 = whole.parse().unwrap_or(0);
    let mut f = 0u64;
    let mut n = 0;
    for c in frac.bytes().take(2) { f = f * 10 + (c - b'0') as u64; n += 1; }
    if n == 1 { f *= 10; }
    w * 100 + f
}
fn fmt_cents(c: u64) -> String { format!("{}.{:02}", c / 100, c % 100) }

fn main() {
    let mut buf = String::new();
    std::io::stdin().read_to_string(&mut buf).unwrap();
    let input: Input = serde_json::from_str(&buf).unwrap();
    let empty = Output { discounts: vec![], discount_application_strategy: "FIRST" };
    let cfg: Config = match input.discount.metafield.as_ref().and_then(|m| serde_json::from_str(&m.value).ok()) {
        Some(c) => c,
        None => return emit(&empty),
    };
    let vip = input.cart.buyer_identity.as_ref().and_then(|b| b.customer.as_ref())
        .map(|c| c.has_tags.iter().any(|t| t.has_tag && t.tag == cfg.vip_tag)).unwrap_or(false);

    let mut remaining = cfg.max_discount_cents;
    let mut discounts = Vec::new();
    for line in &input.cart.lines {
        if line.merchandise.product.tags.iter().any(|t| cfg.excluded_tags.iter().any(|e| e == t)) { continue; }
        let mut bp = 0u32;
        for t in &cfg.tiers { if line.quantity >= t.min_qty && t.percent_bp > bp { bp = t.percent_bp; } }
        if bp == 0 { continue; }
        if vip { bp += cfg.vip_bonus_bp; }
        let unit = parse_cents(&line.cost.amount_per_quantity.amount);
        let subtotal = unit * line.quantity as u64;
        let mut off = subtotal * bp as u64 / 10_000;
        if off > remaining { off = remaining; }
        if off == 0 { continue; }
        remaining -= off;
        discounts.push(Discount {
            message: format!("{}% off {} ({}){}", bp / 100, line.merchandise.product.vendor,
                line.merchandise.id.rsplit('/').next().unwrap_or(""), if vip { " VIP" } else { "" }),
            targets: vec![Target { cart_line: CartLineTarget { id: line.id.clone() } }],
            value: Value { fixed_amount: FixedAmount { amount: fmt_cents(off) } },
        });
        let _ = &line.merchandise.product.id;
    }
    emit(&Output { discounts, discount_application_strategy: "ALL" });
}

fn emit(o: &Output) {
    let s = serde_json::to_string(o).unwrap();
    std::io::stdout().write_all(s.as_bytes()).unwrap();
}
