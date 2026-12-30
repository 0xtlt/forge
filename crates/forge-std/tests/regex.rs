#![cfg(feature = "regex")]

use forge_std::{regex, CompactStr, Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
struct Record {
    text: CompactStr,
}

#[test]
fn regex_and_shared_types_do_not_require_a_format() -> Result<(), regex::Error> {
    let line = Record {
        text: "name=demo retries=3".into(),
    };
    let re = regex::Regex::new(r"(?<key>\w+)=(?<value>\w+)")?;
    let fields = re.captures(line.text.as_str()).unwrap();
    assert_eq!(&fields["key"], "name");
    assert_eq!(&fields["value"], "demo");
    assert_eq!(
        re.replace_all(line.text.as_str(), "$key:$value"),
        "name:demo retries:3"
    );
    let set = regex::RegexSet::new(["^name=", "missing", r"retries=\d+"])?;
    assert_eq!(
        set.matches(line.text.as_str()).iter().collect::<Vec<_>>(),
        [0, 2]
    );
    Ok(())
}
