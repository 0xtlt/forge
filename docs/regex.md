# Forge Std regular expressions

Use `forge_std::regex` to search UTF-8 strings, extract fields, split input
and replace matches. The standalone `forge-regex` crate has no dependencies
and works on Rust 1.85 and newer.

## Add the module

```sh
forge std warm --release regex
forge std add regex
```

Warming is optional. Omit `--release` for development builds. The warm command
uses a temporary project and leaves your package untouched. The add command
writes the sources to `forge-libs/` and updates the manifest and lockfile.
Commit those files so the project also builds with ordinary Cargo.

For a new package, the path dependency looks like this.

```toml
[dependencies]
forge-std = { path = "forge-libs/forge-std", default-features = false, features = ["regex"] }
```

For a registry dependency, add `"regex"` to the `forge-std` feature list.
For bundled sources, run `forge std add regex`. It preserves earlier module
selections and checks for local edits before upgrading an older bundle.
The default features remain `json`, `yaml` and `toml`. Use `full` for all
eight modules. `CompactStr`, `Serialize` and `Deserialize` also work with
all default features disabled.

## Extract named fields

Compile once and reuse the expression. Match offsets are half-open byte
ranges into the original string and always lie on UTF-8 boundaries.

```rust
use forge_std::regex::Regex;

fn main() -> Result<(), forge_std::regex::Error> {
    let re = Regex::new(r"(?<key>[a-z_]+)=(?P<value>\d+)")?;
    let text = "port=443 retries=3";
    let first = re.find(text).unwrap();
    assert_eq!(first.range(), 0..8);
    assert_eq!(first.as_str(), "port=443");

    let fields = re.captures(text).unwrap();
    assert_eq!(&fields[0], "port=443");
    assert_eq!(&fields["key"], "port");
    assert_eq!(fields.name("value").unwrap().range(), 5..8);
    assert_eq!(re.captures_len(), 3);
    assert_eq!(re.captures_iter(text).count(), 2);
    assert_eq!(re.replace_all(text, "$key:$value"), "port:443 retries:3");
    Ok(())
}
```

Group zero is the whole match. Other groups follow the opening parentheses
from left to right. `capture_names()` yields `None` for unnamed groups.
Use `get(index)` or `name(key)` for optional groups. Indexing a missing or
unmatched group panics. `as_str()` on the regex returns the original pattern.

Search is leftmost-first. At the earliest possible start, the first
successful alternative wins. For example, `cat|cats` matches `cat` in
`cats`. Greedy quantifiers prefer more repetitions and lazy ones prefer
fewer, subject to the rest of the expression matching.

## Split, replace and classify

```rust
use forge_std::regex::{escape, Captures, NoExpand, Regex, RegexSet};

fn main() -> Result<(), forge_std::regex::Error> {
    let separator = Regex::new(r"\s*[,;]\s*")?;
    let fields: Vec<_> = separator.split("alpha, beta;gamma").collect();
    assert_eq!(fields, ["alpha", "beta", "gamma"]);

    let number = Regex::new(r"\d+")?;
    assert_eq!(number.replace("a1 b2", NoExpand("$0")), "a$0 b2");
    let output = number.replace_all("a1 b2", |g: &Captures<'_>| format!("[{}]", &g[0]));
    assert_eq!(output, "a[1] b[2]");

    let words = RegexSet::new([r"\bWARN\b", r"\bERROR\b", r"status=5\d\d"])?;
    let hits = words.matches("ERROR status=503");
    assert_eq!(hits.iter().collect::<Vec<_>>(), [1, 2]);
    assert!(Regex::new(&escape("a+b"))?.is_match("a+b"));
    Ok(())
}
```

`find_iter` and `captures_iter` yield non-overlapping matches. An empty
match advances by a Unicode scalar and is suppressed immediately after a
nonempty match ending at the same offset. `split` preserves empty fields.

`replace` changes the first match, `replace_all` changes every match and
`replacen` accepts a limit. They return a borrowed `Cow<str>` when there is
no match. In a template, `$0` means the whole match and `$1` the first
capture. An unbraced `$name` reads the longest run of `[A-Za-z0-9_]+`.
Use `${name}` for capture names containing Unicode characters outside that
set or punctuation, as in `${user.id}`. Braces also separate a name from
an adjacent letter, digit or underscore, as in `${user}_id`. A missing
group expands to an empty string. Write `$$` for a literal dollar sign or
pass `NoExpand` to disable template expansion.

`RegexSet::is_match` short-circuits on the first hit. `matches` tests each
pattern and returns matching indices in insertion order, including duplicates.
Use `matched(index)` for membership and `iter().count()` for the hit count.
The result's `len()` is the number of patterns tested.

## Syntax

| Construct | Meaning |
| --- | --- |
| `abc`, `\.`, `\\` | Literals and escaped punctuation |
| `\n`, `\r`, `\t`, `\x41`, `\u{1F680}` | Control characters, hexadecimal and Unicode scalars |
| `.` | One scalar except LF, or any scalar with `s` |
| `[a-z0-9_]`, `[^"]`, `[[:alpha:]]` | Ranges, negation and ASCII classes |
| `[a-z&&[^aeiou]]`, `[ab--b]`, `[ab~~bc]` | Intersection, difference and symmetric difference |
| `\d`, `\w`, `\s` | Unicode decimal digit, word character or whitespace. Uppercase negates |
| `^`, `$`, `\A`, `\z` | Start or end. The last two always refer to the whole input |
| `\b`, `\B`, `\<`, `\>` | Word boundary, non-boundary, word start and word end |
| `a\|b` | Ordered alternation |
| `*`, `+`, `?`, `{n}`, `{n,}`, `{n,m}` | Repetition. Append `?` for a lazy match |
| `(x)`, `(?P<key>x)`, `(?<key>x)`, `(?:x)` | Numbered, named and noncapturing groups |
| `(?i)`, `(?m)`, `(?s)`, `(?x)` | Ignore case, multiline anchors, dot matches LF, ignore whitespace and line comments |
| `(?im:x)`, `(?-i:x)` | Set or clear flags inside a group |
| `(?U)`, `(?R)`, `(?-u:\w+)` | Swap greediness, CRLF mode and ASCII word characters |

In extended mode `#` starts a comment up to the next LF. Escape spaces and
`#` for literal matches. The Unicode 16.0.0 tables implement simple case
folding, without normalization or multi-character expansion. A Unicode word
character has the Alphabetic property, belongs to a mark, decimal digit or
connector punctuation category, or has the Join_Control property.

Use `\p{...}` for Unicode properties and `\P{...}` for their complements.
The engine recognizes the short general category names of Unicode scalars
(such as `L`, `Lu`, `M`, `Nd`, `Sc` and `Zs`), the scripts Greek, Latin,
Cyrillic and Han, and the properties `Alphabetic`, `Lowercase`, `Uppercase`,
`White_Space`, `XID_Start`, `XID_Continue`, `ASCII` and `Any`. Other scripts
and properties may be rejected. Disabling Unicode mode is limited to UTF-8
safe expressions.

## Execution and limits

- A literal filter skips impossible starts. Short substring searches check
  two bytes in parallel. Small ordered alternatives use prefix masks.
  The byte scanners use AVX2 or SSE2 on x86-64, NEON on little-endian
  AArch64 and portable scalar code elsewhere.
- Simple sequences can take a direct path when their priorities are known.
  Ambiguous failures resume in the ordered automaton. The forward lazy DFA
  selects an end. A reverse DFA recovers the earliest start when the width
  is variable. Each cache holds at most 1,024 states and 65,536 instruction
  indices. A full cache is cleared and the current search uses the VM.
- The PikeVM visits each instruction at most once per input boundary. It
  records captures over the winning span and handles Unicode word assertions
  outside the ASCII DFA. There is no recursive backtracking over the input.
- For a fixed expression, search takes linear time in input length.
  With input length `n` and program size `m`, a VM search takes `O(n * m)`
  instruction visits. `is_match` and `find` use the preallocated scratch
  space even on their first call. Clones have independent caches.
- An iterator can encounter a long failing branch at every match, as with
  `.*z|a` on a string of `a` characters. Once rescans exceed the larger of
  the input length and 4 KiB, it computes remaining match ends in a reverse
  pass. This uses `O(n + m)` extra space and keeps iteration linear in `n`
  for a fixed pattern.
- Compilation limits include 64 KiB of pattern text, 64 levels of nesting,
  256 capture groups, a budget of 262,144 class ranges and fewer than
  32,768 program units after expanding counted repetitions. Empty expressions
  also consume budget. Invalid syntax, excessive size, backreferences and
  lookaround return an `Error` with a byte offset and a diagnostic.
