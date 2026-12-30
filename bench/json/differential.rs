//! Independent, deterministic checks. Only this test client needs serde_json.
use forge_json::{from_slice, to_vec, validate, CompactStr, ForgeJson};
use serde_json::Value;

#[derive(ForgeJson, Debug)]
struct Event {
    id: CompactStr,
    r#type: CompactStr,
    created_at: CompactStr,
}

struct Samples(u64);
impl Samples {
    fn index(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 as usize) % n
    }

    fn text(&mut self) -> String {
        const PARTS: &[&str] = &[
            "a",
            "Z",
            "3",
            " ",
            "\\",
            "\"",
            "\n",
            "\t",
            "\0",
            "é",
            "€",
            "四",
            "🦀",
            "\u{7f}",
            "\u{1b}",
            "\u{2028}",
            "\u{10ffff}",
        ];
        let mut s = "x".repeat(self.index(40));
        for _ in 0..self.index(8) {
            s.push_str(PARTS[self.index(PARTS.len())]);
        }
        let reference = serde_json::to_vec(&s).unwrap();
        assert_eq!(to_vec(&s).unwrap(), reference);
        assert_eq!(from_slice::<CompactStr>(&reference).unwrap(), s);
        String::from_utf8(reference).unwrap()
    }

    fn fragment(&mut self, depth: u8) -> String {
        match self.index(if depth == 0 { 6 } else { 9 }) {
            0 => "null".into(),
            1 => "true".into(),
            2 => "false".into(),
            3 => format!("-{}.25e+1", self.index(10000)),
            4 => self.0.to_string(),
            5 => self.text(),
            6 => format!(
                "[{}, {}]",
                self.fragment(depth - 1),
                self.fragment(depth - 1)
            ),
            7 => format!(
                "{{{}: {},{}:{}}}",
                self.text(),
                self.fragment(depth - 1),
                self.text(),
                self.fragment(depth - 1)
            ),
            _ => format!(
                r#"{{"a":{},"b":"ok","c":"\uD83C\uDF0D","d":{}}}"#,
                self.text(),
                self.fragment(depth - 1)
            ),
        }
    }
}

fn check(bytes: &[u8]) {
    let reference = serde_json::from_slice::<Value>(bytes);
    let ours = validate(bytes);
    assert_eq!(
        ours.is_ok(),
        reference.is_ok(),
        "input={bytes:?}, native={ours:?}, reference={reference:?}"
    );
    if let Ok(row) = from_slice::<Event>(bytes) {
        let v = reference.unwrap();
        for (k, value) in [
            ("id", row.id),
            ("type", row.r#type),
            ("created_at", row.created_at),
        ] {
            assert_eq!(v[k].as_str().unwrap(), value);
        }
    }
}

fn main() {
    let mut samples = Samples(0x0153_cafe_0192_807a);
    let mut checked = 0;
    for i in 0..25_000 {
        let id = samples.text();
        let kind = samples.text();
        let time = samples.text();
        let meta = samples.fragment(5);
        let mut text = match i % 4 {
            0 => format!(r#"{{"id":{id},"type":{kind},"metadata":{meta},"created_at":{time}}}"#),
            1 => format!(r#"{{"type":{kind}, "created_at":{time}, "meta":{meta},"id":{id}}}"#),
            2 => format!(r#"{{"id":"123","type":"short","data":{meta},"created_at":"today"}}"#),
            _ => format!(r#"{{"id":"123","type":"short","created_at":"today","data":{meta}}}"#),
        }
        .into_bytes();
        let event = from_slice::<Event>(&text).unwrap();
        let output = to_vec(&event).unwrap();
        let reference: Value = serde_json::from_slice(&text).unwrap();
        let encoded: Value = serde_json::from_slice(&output).unwrap();
        for k in ["id", "type", "created_at"] {
            assert_eq!(reference[k], encoded[k]);
        }
        check(&text);
        checked += 1;
        for _ in 0..4 {
            let at = samples.index(text.len());
            let old = text[at];
            text[at] = samples.index(256) as u8;
            check(&text);
            checked += 1;
            text[at] = old;
        }
        let end = samples.index(text.len());
        check(&text[..end]);
        checked += 1;
    }
    println!("25000 typed projections, {checked} syntax comparisons");
}
