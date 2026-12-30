use forge_regex::{escape, Captures, NoExpand, Regex, RegexSet};
use std::borrow::Cow;

#[test]
fn matches_and_captures_borrow_only_the_haystack() {
    let line = "🚀 GET /café HTTP/1.1 200";
    let pattern = r"(?P<method>[A-Z]+) (?<path>\S+)(?: HTTP/(\d+\.\d+))? (\d{3})";
    let (m, caps) = {
        let re = Regex::new(pattern).unwrap();
        assert_eq!(re.as_str(), pattern);
        assert_eq!(re.to_string(), pattern);
        assert_eq!(re.captures_len(), 5);
        assert_eq!(
            re.capture_names().collect::<Vec<_>>(),
            [None, Some("method"), Some("path"), None, None]
        );
        (re.find(line).unwrap(), re.captures(line).unwrap())
    };
    assert_eq!(m.start(), 5);
    assert_eq!(m.end(), line.len());
    assert_eq!(m.range(), 5..line.len());
    assert_eq!(m.as_str(), &line[5..]);
    assert_eq!(m.len(), line.len() - 5);
    assert_eq!(caps.get(0), Some(m));
    assert_eq!(&caps["method"], "GET");
    assert_eq!(caps.name("path").unwrap().range(), 9..15);
    assert_eq!(&caps[3], "1.1");
    assert_eq!(&caps[4], "200");
    assert_eq!(caps.iter().len(), 5);
    assert_eq!(caps.name("unknown"), None);
    assert_eq!(caps.get(usize::MAX), None);
}

#[test]
fn optional_and_repeated_groups() {
    let re = Regex::new(r"(?<key>\w+)(?:=(\d+))?").unwrap();
    let mut groups = re.captures_iter("port=443 debug").collect::<Vec<_>>();
    assert_eq!(groups.len(), 2);
    assert_eq!(&groups[0][2], "443");
    let last = groups.pop().unwrap();
    assert_eq!(&last["key"], "debug");
    assert!(last.get(2).is_none());
    let re = Regex::new(r"(?:(a)|(b))+").unwrap();
    let c = re.captures("aba").unwrap();
    assert_eq!(c.get(1).unwrap().range(), 2..3);
    assert_eq!(c.get(2).unwrap().range(), 1..2);
    let re = Regex::new(r"(?<gone>x){0}(?<live>y)(z){0}").unwrap();
    assert_eq!(
        re.capture_names().collect::<Vec<_>>(),
        [None, None, Some("live")]
    );
    let c = re.captures("y").unwrap();
    assert_eq!(c.len(), 3);
    assert!(c.get(1).is_none());
    assert_eq!(&c["live"], "y");
}

#[test]
fn template_expansion_and_callbacks() {
    let re = Regex::new(r"(?<key>[a-z]+)=(\d+)?").unwrap();
    let text = "a=12 b= c=7";
    assert_eq!(re.replace(text, "$key:$2"), "a:12 b= c=7");
    assert_eq!(
        re.replace_all(text, "$$[$0]($1/$2)$missing"),
        "$[a=12](a/12) $[b=](b/) $[c=7](c/7)"
    );
    assert_eq!(re.replace_all(text, "${key}_${2}"), "a_12 b_ c_7");
    assert_eq!(re.replace_all("a=1", "$1_bad$99$$ $"), "$ $");
    assert_eq!(re.replace_all(text, NoExpand("$0")), "$0 $0 $0");
    assert_eq!(re.replacen(text, 2, "!"), "! ! c=7");
    let mut n = 0;
    let result = re.replace_all(text, |c: &Captures<'_>| {
        n += 1;
        format!("{}({n})", &c["key"])
    });
    assert_eq!(result, "a(1) b(2) c(3)");
    assert!(matches!(
        re.replace_all("no matches", "x"),
        Cow::Borrowed(_)
    ));
    let mut out = "prefix ".to_string();
    re.captures(text).unwrap().expand("$key $2", &mut out);
    assert_eq!(out, "prefix a 12");
}

#[test]
fn nonoverlapping_utf8_and_empty_matches() {
    let re = Regex::new("").unwrap();
    let text = "aé🚀";
    assert_eq!(
        re.find_iter(text).map(|m| m.range()).collect::<Vec<_>>(),
        [0..0, 1..1, 3..3, 7..7]
    );
    assert_eq!(re.split(text).collect::<Vec<_>>(), ["", "a", "é", "🚀", ""]);
    assert_eq!(re.replace_all(text, "-"), "-a-é-🚀-");
    let re = Regex::new("a*").unwrap();
    assert_eq!(
        re.find_iter("aaXaa").map(|m| m.range()).collect::<Vec<_>>(),
        [0..2, 3..5]
    );
    assert_eq!(re.split("aaXaa").collect::<Vec<_>>(), ["", "X", ""]);
    let mut iter = re.find_iter("");
    assert!(iter.next().unwrap().is_empty());
    assert!(iter.next().is_none());
    assert!(iter.next().is_none());
    assert_eq!(
        Regex::new(",").unwrap().split(",a,,b,").collect::<Vec<_>>(),
        ["", "a", "", "b", ""]
    );
}

#[test]
fn ordered_sets_and_escaped_literals() {
    let set = RegexSet::new(["bar", "foo", r"\d+", "foo"]).unwrap();
    assert_eq!(set.len(), 4);
    assert!(set.is_match("foo"));
    let hits = set.matches("foo bar");
    assert!(hits.matched_any());
    assert!(hits.matched(3));
    assert!(!hits.matched(2));
    assert_eq!(hits.iter().collect::<Vec<_>>(), [0, 1, 3]);
    assert_eq!(hits.into_iter().collect::<Vec<_>>(), [0, 1, 3]);
    assert!(RegexSet::new(Vec::<String>::new()).unwrap().is_empty());
    assert!(RegexSet::new(["ok", "("]).is_err());
    let literal = r"λ.^$*+?()[]{}|\#-&~";
    let re = Regex::new(&format!(r"\A{}\z", escape(literal))).unwrap();
    assert!(re.is_match(literal));
    assert!(!re.is_match("λ"));
}

#[test]
fn concurrent_search_and_independent_clones() {
    let re = Regex::new(r"(?P<id>\d+)(?:-(a|ab)+b)?").unwrap();
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                let clone = re.clone();
                for _ in 0..100 {
                    assert_eq!(&re.captures("x42-aabb").unwrap()["id"], "42");
                    assert_eq!(clone.find("x42-aabb").unwrap().as_str(), "42-aab");
                }
            });
        }
    });
}

#[test]
fn template_names_use_ascii_runs_unless_braced() {
    let re = Regex::new("(?<user>ab)(?<user.id>cd)(?<n\u{f8}>ef)").unwrap();
    let text = "abcdef";
    assert_eq!(re.replace(text, "$user.id"), "ab.id");
    assert_eq!(re.replace(text, "$user_id"), "");
    assert_eq!(re.replace(text, "${user}_id"), "ab_id");
    assert_eq!(re.replace(text, "${user.id}/${n\u{f8}}"), "cd/ef");
}
