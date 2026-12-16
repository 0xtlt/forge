//! deps: pulldown-cmark = "0.13"
//! deps: roxmltree = "0.20"
//! deps: httparse = "1"
//! deps: encoding_rs = "0.8"
//! deps: unicode-normalization = "0.1"
//! deps: nom = "7"
//! deps: chrono = "0.4"
//! deps: uuid = { version = "1", features = ["v5", "v3"] }
//! deps: syn = { version = "2", features = ["full", "extra-traits", "visit"] }
//! deps: quote = "1"
//! deps: proc-macro2 = "1"
use chrono::{Datelike, Duration, NaiveDate, NaiveDateTime, TimeZone, Timelike, Utc};
use nom::{
    branch::alt,
    bytes::complete::{tag, take_while1},
    character::complete::{char, digit1, multispace0},
    combinator::{map, map_res, opt, recognize},
    multi::{fold_many0, separated_list0},
    sequence::{delimited, pair, preceded, tuple},
    IResult,
};
use unicode_normalization::UnicodeNormalization;

fn number(i: &str) -> IResult<&str, i64> {
    map_res(recognize(pair(opt(char('-')), digit1)), str::parse)(i)
}
fn factor(i: &str) -> IResult<&str, i64> {
    delimited(multispace0, alt((number, delimited(char('('), expr, char(')')))), multispace0)(i)
}
fn term(i: &str) -> IResult<&str, i64> {
    let (i, init) = factor(i)?;
    fold_many0(pair(alt((char('*'), char('/'))), factor), move || init, |acc, (op, v)| if op == '*' { acc * v } else { acc / v })(i)
}
fn expr(i: &str) -> IResult<&str, i64> {
    let (i, init) = term(i)?;
    fold_many0(pair(alt((char('+'), char('-'))), term), move || init, |acc, (op, v)| if op == '+' { acc + v } else { acc - v })(i)
}
fn kv(i: &str) -> IResult<&str, (&str, Vec<i64>)> {
    tuple((
        take_while1(|c: char| c.is_ascii_alphabetic()),
        preceded(tag("="), delimited(char('['), separated_list0(char(','), map(factor, |v| v * 2)), char(']'))),
    ))(i)
    .map(|(r, (k, v))| (r, (k, v)))
}

fn main() {
    let md = "# Title\n\nSome *emphasis* and **strong** `code`.\n\n- one\n- two [link](http://x.y/z?a=1&b=2)\n\n```rust\nfn main() {}\n```\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n> quote <b>html</b>\n";
    let mut html = String::new();
    let mut opts = pulldown_cmark::Options::empty();
    opts.insert(pulldown_cmark::Options::ENABLE_TABLES);
    pulldown_cmark::html::push_html(&mut html, pulldown_cmark::Parser::new_ext(md, opts));
    println!("{html}");
    println!("{}", pulldown_cmark::Parser::new(md).count());

    let xml = r#"<?xml version="1.0"?><root a="1"><item id="x">text &amp; more<sub k="v"/></item><item id="y"><![CDATA[raw <data>]]></item><!-- c --></root>"#;
    let doc = roxmltree::Document::parse(xml).unwrap();
    for n in doc.descendants().filter(|n| n.is_element()) {
        println!("{} {:?} {:?} {}", n.tag_name().name(), n.attributes().map(|a| (a.name(), a.value())).collect::<Vec<_>>(), n.text(), n.children().count());
    }
    println!("{:?}", roxmltree::Document::parse("<a><b></a>").is_err());

    let req = b"POST /submit?x=1 HTTP/1.1\r\nHost: example.com\r\nContent-Length: 12\r\nX-Thing: a, b\r\n\r\nhello world!";
    let mut headers = [httparse::EMPTY_HEADER; 16];
    let mut r = httparse::Request::new(&mut headers);
    let st = r.parse(req).unwrap();
    println!("{st:?} {:?} {:?} {:?}", r.method, r.path, r.version);
    for h in r.headers.iter() {
        println!(" {}: {}", h.name, String::from_utf8_lossy(h.value));
    }
    let mut h2 = [httparse::EMPTY_HEADER; 2];
    println!("{:?} {:?}", httparse::Request::new(&mut h2).parse(req).is_err(), httparse::Response::new(&mut [httparse::EMPTY_HEADER; 4]).parse(b"HTTP/1.1 404 Not Found\r\n\r\n"));

    let (s, _, bad) = encoding_rs::WINDOWS_1252.decode(b"caf\xe9 \x80 na\xefve");
    let (b, _, _) = encoding_rs::SHIFT_JIS.encode("こんにちは abc");
    let (u, _, _) = encoding_rs::UTF_16LE.decode(b"h\x00i\x00\x3d\xd8\x00\xde");
    println!("{s} {bad} {:x?} {u}", &b[..]);
    let t = "e\u{301}cole ﬁ Å \u{1100}\u{1161}";
    println!("{:?} {:?} {}", t.nfc().collect::<String>(), t.nfkd().collect::<String>().len(), unicode_normalization::is_nfc(t));

    for e in ["1 + 2 * 3", "(4 + 5) * (2 - 7) / 3", "2 * (3 + (4 - 1)) * -2", "7 +"] {
        println!("{e:?} => {:?}", expr(e));
    }
    println!("{:?} {:?}", kv("abc=[1, 2,3]rest"), kv("=[1]").is_err());

    let d = NaiveDate::from_ymd_opt(2024, 2, 28).unwrap();
    for k in [0, 1, 2, 366, -60] {
        let e = d + Duration::days(k);
        println!("{e} {:?} {} {}", e.weekday(), e.ordinal(), e.iso_week().week());
    }
    let dt = Utc.with_ymd_and_hms(2023, 12, 31, 23, 59, 58).unwrap() + Duration::milliseconds(2500);
    println!("{} {} {} {}", dt.to_rfc3339(), dt.timestamp(), dt.format("%A %d %B %Y %H:%M:%S%.3f"), dt.hour());
    let p = NaiveDateTime::parse_from_str("2021-03-04 05:06:07", "%Y-%m-%d %H:%M:%S").unwrap();
    let q = chrono::DateTime::parse_from_rfc3339("1999-12-31T23:00:00+05:30").unwrap();
    println!("{p} {} {} {:?}", (dt.naive_utc() - p).num_seconds(), q.with_timezone(&Utc), NaiveDate::from_ymd_opt(2023, 2, 29));

    let u5 = uuid::Uuid::new_v5(&uuid::Uuid::NAMESPACE_DNS, b"example.org");
    let u3 = uuid::Uuid::new_v3(&uuid::Uuid::NAMESPACE_URL, b"http://example.org/");
    println!("{u5} {u3} {:?} {}", uuid::Uuid::parse_str("67e55044-10b1-426f-9247-bb680e5fe0c8").map(|u| u.get_version_num()), u5.as_u128() % 1000);

    let src = "pub struct S<T: Clone> { a: Vec<T>, b: u32 }\nimpl<T: Clone> S<T> { pub fn get(&self, i: usize) -> Option<&T> { self.a.get(i) } fn n(&self) -> u32 { self.b * 2 + 1 } }\nfn main() { let x = [1, 2, 3].iter().map(|v| v * 2).sum::<i32>(); println!(\"{}\", x); }";
    let file: syn::File = syn::parse_str(src).unwrap();
    struct Count(usize, usize, usize);
    impl<'ast> syn::visit::Visit<'ast> for Count {
        fn visit_expr(&mut self, e: &'ast syn::Expr) {
            self.0 += 1;
            syn::visit::visit_expr(self, e);
        }
        fn visit_ident(&mut self, _: &'ast proc_macro2::Ident) {
            self.1 += 1;
        }
        fn visit_item_fn(&mut self, f: &'ast syn::ItemFn) {
            self.2 += 1;
            syn::visit::visit_item_fn(self, f);
        }
    }
    let mut c = Count(0, 0, 0);
    syn::visit::visit_file(&mut c, &file);
    let name = quote::format_ident!("gen_{}", 3usize);
    let tokens = quote::quote! { fn #name(x: u32) -> u32 { x + 1 } };
    println!("{} {} {} {} | {}", file.items.len(), c.0, c.1, c.2, tokens);
    println!("{}", quote::ToTokens::to_token_stream(&file).to_string().len());
    println!("{:?}", syn::parse_str::<syn::Expr>("a + * b").map(|_| ()).map_err(|e| e.to_string()));
}
