use forge_regex::Regex;

fn first<'h>(pattern: &str, text: &'h str) -> Option<&'h str> {
    let re = Regex::new(pattern).unwrap();
    let m = re.find(text);
    assert_eq!(re.is_match(text), m.is_some(), "{pattern}");
    assert_eq!(re.captures(text).map(|c| c.get(0).unwrap()), m, "{pattern}");
    m.map(|m| m.as_str())
}

#[test]
fn branch_priority_and_exact_start() {
    for (pattern, text, expected) in [
        ("a|ab", "xab", "a"),
        ("ab|a", "xab", "ab"),
        ("ab|bc|c", "zzabc", "ab"),
        ("a.*z|b", "xxabcz", "abcz"),
        ("a.*z|b", "xxabc", "b"),
        ("a|aa", "aaa", "a"),
        ("(?:a|aa)+b", "ccaaaab", "aaaab"),
        ("ab+?|a", "abba", "ab"),
        ("a(?:b|bc)*c", "abcbc", "abc"),
        ("a.*?b|a.*c", "axxcbyb", "axxcb"),
        ("(a*?)*b", "xaaab", "aaab"),
        ("(a|b)+|a", "cabba", "abba"),
        ("(é|🙂)*?c", "aé🙂c", "é🙂c"),
        (r"^abc|abc$", "xyzabc", "abc"),
        (r"(?m)^[^:]+?:.*?$", "a:b\nc:d", "a:b"),
        ("|abc", "abc", ""),
        ("(?:|a)*", "a", ""),
    ] {
        assert_eq!(first(pattern, text), Some(expected), "{pattern}");
    }
}

#[test]
fn greedy_and_lazy_bounds() {
    for (pattern, expected) in [
        ("a*", "aaaa"),
        ("a*?", ""),
        ("a+", "aaaa"),
        ("a+?", "a"),
        ("a?", "a"),
        ("a??", ""),
        ("a{2}", "aa"),
        ("a{2,}", "aaaa"),
        ("a{2,}?", "aa"),
        ("a{2,3}", "aaa"),
        ("a{2,3}?", "aa"),
        ("a{ 1, 2 }?", "a"),
        ("(?U)a+", "a"),
        ("(?U)a+?", "aaaa"),
        ("a{0}", ""),
        ("a{0,0}", ""),
        ("a{1,2}a", "aaa"),
    ] {
        assert_eq!(first(pattern, "aaaab"), Some(expected), "{pattern}");
    }
    assert_eq!(
        first(r"([a-z]+?)=(.*?);", "name=data;next=value;"),
        Some("name=data;")
    );
    assert_eq!(
        first(r"\d{4}-\d\d-\d\d", "a१२३४-０９-٢٧"),
        Some("१२३४-０９-٢٧")
    );
}

#[test]
fn nullable_loops_keep_capture_priority() {
    for (pattern, text, group) in [
        ("(a?)*", "", Some("")),
        ("(a?)*", "aaa", Some("a")),
        ("(a?)*?", "aaa", None),
        ("(a?){2,}", "a", Some("")),
        ("((?:a|b)*?)+c", "abc", Some("ab")),
        ("((?:a|b)*?)*$", "ab", Some("ab")),
        ("(a*)*", "aaa", Some("aaa")),
    ] {
        let c = Regex::new(pattern).unwrap().captures(text).unwrap();
        assert_eq!(c.get(1).map(|m| m.as_str()), group, "{pattern}");
    }
    assert_eq!(first(r"((é|a|(\w)*?)*)*", "abba"), Some("ab"));
}

#[test]
fn inline_flags_restore_across_groups() {
    assert_eq!(first("(?i)abc(?-i:DEF)", "Abcdef ABCDEF"), Some("ABCDEF"));
    assert_eq!(first("(a(?i)b)c", "aBC aBc"), Some("aBc"));
    assert_eq!(first("(?i:ab|cd)X", "CDx AbX"), Some("AbX"));
    assert_eq!(first("(?s:.)x.", "\nx\n"), None);
    assert_eq!(first("(?s)a.+b", "a\nb"), Some("a\nb"));
    assert_eq!(
        first("(?x) a # skip\n [ b c ] + \\# \\ ", "acc# "),
        Some("acc# ")
    );
    assert_eq!(first(r"(?x) \x 4 1 \u{ 42 }", "AB"), Some("AB"));
    assert_eq!(first(r"(?mR)^two$", "one\r\ntwo\r\nthree"), Some("two"));
    assert_eq!(first(r"(?m)^two$", "one\ntwo\nthree"), Some("two"));
    assert_eq!(first(r"\Atwo\z", "two\n"), None);
    assert_eq!(first(r"(?m)\Atwo\z", "two"), Some("two"));
}

#[test]
fn utf8_classes_case_folding_and_boundaries() {
    for (pattern, text, expected) in [
        (r"\w+", "☃café_3", "café_3"),
        (r"\d+", "½Ⅷ१२٣4", "१२٣4"),
        (r"\D+", "½Ⅷ१२٣4", "½Ⅷ"),
        (r"\s+", "a\u{a0}\t\u{3000}b", "\u{a0}\t\u{3000}"),
        (r"\S+", "\t\u{a0}α", "α"),
        (r"\W+", "e\u{301}\u{200d}☃!", "☃!"),
        (r"\b\w+\b", "🌍e\u{301}\u{200d}foo", "e\u{301}\u{200d}foo"),
        (r"\B\w+\B", "🙂αβγ🌍", "β"),
        (r"(?-u:\b\w+\b)", "éABCé", "ABC"),
        (r"(?i)k+s+", "KkſS", "KkſS"),
        (r"(?i)σ+", "Σσς", "Σσς"),
        (r"(?i)ß", "ẞ", "ẞ"),
        (r"(?i)[^a-z]+", "aKbß", "ß"),
        (r"[^\s\d]+", "0 1abc", "abc"),
        (r"\p{Greek}+\p{Han}+", "abcΩΩ漢字", "ΩΩ漢字"),
        (r"\pL[\p{M}\p{L}]+", "1e\u{301}é", "e\u{301}é"),
        (r"[\u{1F300}-\u{1FAFF}]+", "α🚀🙂", "🚀🙂"),
        (r"\n\r\t\x41\u{1F680}", "\n\r\tA🚀", "\n\r\tA🚀"),
        (r"\xFF\u00E9\U000003A9", "ÿéΩ", "ÿéΩ"),
        (r"[[:xdigit:]_]+", "xyzF0_9", "F0_9"),
        (r"[a-z&&[^aeiou]]+", "abccde", "bccd"),
        (r"[\w--[0-9_]]+", "1_abc22", "abc"),
        (r"[ab~~bc]+", "bacbc", "ac"),
        (r"[]-]+", "]-", "]-"),
        (r"[\[\]\\]+", "[]\\", "[]\\"),
    ] {
        assert_eq!(first(pattern, text), Some(expected), "{pattern}");
    }
    assert_eq!(first(r"\babc\b", "Ωabc_"), None);
    assert_eq!(first(r"\b(?:🌍|fn)\b", " 🌍 "), None);
    assert_eq!(first(r"\b(?:foo|bar|abc)\b", "λfoo bar"), Some("bar"));
    assert_eq!(first(r"(?i)i", "ıİ"), None);
    assert_eq!(first(r"\B", ""), Some(""));
}

#[test]
fn prefilters_are_only_hints() {
    let input = "a@a.org.x another@valid.dev";
    assert_eq!(first(r"[\w.]+@[\w.]+\.[a-z]{2,}", input), Some("a@a.org"));
    assert_eq!(first(r"(\w+)\.(\w+)\.?$", "foo.bar.baz"), Some("bar.baz"));
    assert_eq!(first(r"([^a]+)a.*\b", " bxa++c!"), Some(" bxa++c"));
    assert_eq!(first(r"[\d]{1,3}\.[\d]{1,3}", "12345.6"), Some("345.6"));
    assert_eq!(first(r"\b\d{1,3}\.\d{1,3}\b", "12345.6 7.8"), Some("7.8"));
    assert_eq!(first(r"(?m)^x[a-z]+", "foo\nxx\nxy"), Some("xx"));
    assert_eq!(first(r"xx.*z|a", "xxaaaz"), Some("xxaaaz"));
    let needle = "ab".repeat(80);
    let text = format!("{}c{needle}", "a".repeat(200));
    assert_eq!(first(&needle, &text), Some(needle.as_str()));
}

#[test]
fn verified_class_runs_preserve_boundaries_and_capture_offsets() {
    let line = "x=0 αβγδε=12 key=99";
    let re = Regex::new(r"(?<word>\w{2,4})=(\d+)").unwrap();
    let groups = re.captures(line).unwrap();
    assert_eq!(&groups["word"], "βγδε");
    assert_eq!(&groups[2], "12");
    assert_eq!(groups.get(1).unwrap().range(), 6..14);
    assert_eq!(re.find_iter(line).count(), 2);
    assert_eq!(first(r"\b\w{2,4}=\d+", line), Some("key=99"));
    assert_eq!(first(r"[^@]+@\d+", "x@no@y@42"), Some("y@42"));
}

#[test]
fn vector_word_filters_cover_every_lane_and_tail() {
    let words = [
        "fn", "let", "mut", "pub", "struct", "enum", "impl", "match", "use", "return", "λ", "漢字",
        "𐐀",
    ];
    let re = Regex::new(&format!(r"\b({})\b", words.join("|"))).unwrap();
    for word in words {
        for at in 0..100 {
            for tail in [0, 1, 2, 31, 32, 63] {
                let text = format!("{}{}{}", " ".repeat(at), word, " ".repeat(tail));
                assert_eq!(re.find(&text).unwrap().range(), at..at + word.len());
            }
        }
    }
}

#[test]
fn rejects_malformed_unsupported_and_oversized_patterns() {
    for pattern in [
        "(",
        ")",
        "(?",
        "(?)",
        "(?q)",
        "(?i-i)",
        "(?-:x)",
        "(?i)*",
        "[",
        "[]",
        "[^]",
        "[z-a]",
        r"[\d-a]",
        r"[a-\d]",
        r"[\b]",
        r"\",
        r"\q",
        r"\x",
        r"\xGG",
        r"\u{}",
        r"\u{110000}",
        r"\u{D800}",
        r"\p{Missing}",
        "*a",
        "+",
        "?",
        "{3}",
        "a{",
        "a{,2}",
        "a{2,1}",
        "a{2x}",
        "(?<>a)",
        "(?<1>x)",
        "(?P<x>x)(?<x>y)",
        "(?=x)",
        "(?!x)",
        "(?<=x)",
        "(?<!x)",
        r"(a)\1",
        r"(?P<x>.)\k<x>",
        r"(?P<x>a)(?P=x)",
        r"\0",
        "(?-u:.)",
        "x{999999999999999999999999999}",
        "(a{1000}){1000}",
        "(?:(?:){1000}){1000}",
    ] {
        let e = Regex::new(pattern).unwrap_err();
        assert!(pattern.is_char_boundary(e.offset()), "{pattern}");
        assert!(!e.message().is_empty());
        assert!(e.to_string().contains("byte"));
    }
    for p in [
        "(".repeat(20000),
        "[".repeat(20000),
        "a".repeat(65537),
        "a?".repeat(17000),
        format!("a{}", "*".repeat(2000)),
        "()".repeat(300),
    ] {
        assert!(Regex::new(&p).is_err());
    }
    assert!(Regex::new(r"(a)\1")
        .unwrap_err()
        .message()
        .contains("backreference"));
    assert!(Regex::new("x(?=y)")
        .unwrap_err()
        .message()
        .contains("lookaround"));
}

#[test]
fn adversarial_failures_and_overlapping_iterator_scans() {
    let long = "a".repeat(100_000);
    for p in ["(a+)+b", "(a|aa)+b", "(a|a?)*b", "(?:(?:a?)+)*[bc]"] {
        let re = Regex::new(p).unwrap();
        assert!(!re.is_match(&long));
        assert!(re.find(&long).is_none());
    }
    let re = Regex::new(&format!("{}{}", "a?".repeat(30), "a".repeat(30))).unwrap();
    assert_eq!(re.find(&long).unwrap().range(), 0..60);
    assert_eq!(re.find(&long[..30]).unwrap().range(), 0..30);
    assert!(!re.is_match(&long[..29]));
    let text = "é".repeat(20_000);
    let re = Regex::new(r"(?s)(.*z)|(é)").unwrap();
    assert_eq!(re.find_iter(&text).count(), 20_000);
    assert!(re
        .captures_iter(&text)
        .all(|c| c.get(1).is_none() && &c[2] == "é"));
    assert_eq!(re.replace_all(&text, "$2"), text);
}

#[test]
fn unicode_identifiers_and_general_categories() {
    assert_eq!(
        first(r"\p{XID_Start}\p{XID_Continue}*", "2!Δοκιμή_1"),
        Some("Δοκιμή_1")
    );
    assert_eq!(first(r"\p{Lu}\p{Ll}+", "éÉcole"), Some("École"));
    assert_eq!(first(r"\p{Sc}\d+", "€42"), Some("€42"));
    assert_eq!(first(r"\pP+", "abc!?"), Some("!?"));
    assert_eq!(first(r"(?i)\p{Greek}", "µ"), Some("µ"));
}

#[test]
fn extended_counts_and_nested_brackets() {
    assert_eq!(
        first(r"(?x) a { 1 2 }", "aaaaaaaaaaaaa"),
        Some("aaaaaaaaaaaa")
    );
    assert_eq!(first(r"(?x) a { 1, }", "aaaa"), Some("aaaa"));
    assert!(Regex::new("a{1, }").is_err());
    assert!(Regex::new(r"[\<]").is_err());
    assert!(Regex::new(r"[\>]").is_err());
    assert_eq!(first("[[a]-z]+", "a-zy"), Some("a-z"));
    assert_eq!(first("[[:unknown:]]+", ":unknown:"), Some(":unknown:"));
}
