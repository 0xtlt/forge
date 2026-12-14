//! On x86 GNU as treats '/' as division even in a '//' comment.
//! GNU as also separates macro arguments at blanks. LLVM ignores blanks
//! next to certain operators (#1318). Removing those blanks preserves
//! precedence after substitution.

use rustc_hash::FxHashMap;

/// Preserve the original spelling, including comments and indentation.
#[derive(Clone, Copy)]
struct Token<'a> {
    gap: &'a str,
    // LLVM counts each run of whitespace in the gap as one blank.
    blanks: usize,
    text: &'a str,
    // Commas and blanks inside parentheses or brackets do not separate arguments.
    depth: usize,
}

// LLVM's macro argument parser treats a standalone dot as an operator,
// but not '%' (even between two numbers) or the dot in a name like .Lfoo.
fn is_operator(text: &str) -> bool {
    matches!(
        text,
        "+" | "-" | "~" | "*" | "/" | "." | "=" | "==" | "!=" | "<" | "<=" | "<<" | "<>"
        | ">" | ">=" | ">>" | "&" | "&&" | "|" | "||" | "^" | "!"
    )
}

fn next_token<'a>(input: &mut &'a str, alternate: bool, depth: usize) -> Token<'a> {
    let start = *input;
    let mut blanks = 0;
    loop {
        let trimmed = input.trim_start_matches([' ', '\t']);
        blanks += usize::from(trimmed.len() != input.len());
        *input = trimmed;
        let Some(comment) = input.strip_prefix("/*") else { break };
        *input = comment.split_once("*/").map_or("", |(_, rest)| rest);
    }
    let gap = &start[..start.len() - input.len()];
    let s = *input;
    let len = if s.starts_with('#') || s.starts_with("//") {
        s.find(['\r', '\n']).unwrap_or(s.len())
    } else if s.starts_with("\r\n") {
        2
    } else if !alternate && let Some(literal) = s.strip_prefix('\'') {
        // Outside .altmacro, a single quote introduces one character or
        // escape. GAS allows the closing quote to be omitted (AT&T's $'").
        let mut chars = literal.strip_prefix('\\').unwrap_or(literal).chars();
        if !chars.as_str().starts_with(['\r', '\n']) {
            chars.next();
        }
        let rest = chars.as_str();
        s.len() - rest.strip_prefix('\'').unwrap_or(rest).len()
    } else if s.starts_with(['"', '\'']) || (alternate && s.starts_with('<') && !s.starts_with("<<")) {
        let (quote, escape) = if s.starts_with('<') { ('>', '!') } else { (s.as_bytes()[0] as char, '\\') };
        let mut chars = s[1..].char_indices();
        let mut end = s.len();
        while let Some((i, c)) = chars.next() {
            if quote != '"' && matches!(c, '\r' | '\n') {
                end = i + 1;
                break;
            }
            if c == quote {
                end = i + 2;
                break;
            }
            if c == escape {
                chars.next();
            }
        }
        end
    } else if s.get(..2).is_some_and(is_operator) {
        2
    } else {
        let name = |c: char| c.is_alphanumeric() || matches!(c, '_' | '.' | '$' | '\\' | '@');
        let word = s.find(|c| !name(c)).unwrap_or(s.len());
        if word == 0 { s.chars().next().map_or(0, char::len_utf8) } else { word }
    };
    *input = &s[len..];
    Token { gap, blanks, text: &s[..len], depth }
}

/// Write the gap before this token and count the argument boundaries it emits.
fn write_gap(out: &mut String, prev: &str, t: &Token) -> usize {
    if t.gap.is_empty() || prev == "," || t.text == "," {
        out.push_str(t.gap);
        return 0;
    }
    let left = is_operator(prev);
    let right = is_operator(t.text);
    if !left && !right {
        out.push_str(t.gap);
        return usize::from(t.depth == 0);
    }
    if t.depth != 0 { return 0; }

    // Each adjacent operator consumes one blank. A comment attached to
    // the left operator comes between that operator and the first blank.
    let consumed = usize::from(left && !t.gap.starts_with("/*")) + usize::from(right);
    let separators = t.blanks.saturating_sub(consumed);
    if separators == 0 { return 0; }

    // GAS preserves a space next to '-', '*' or '.', but drops it next
    // to operators such as '+'. Commas also preserve empty arguments.
    let op = if left { prev } else { t.text };
    if separators == 1 && !(left && right) && matches!(op, "-" | "*" | ".") {
        out.push(' ');
    } else {
        out.extend(std::iter::repeat_n(',', separators));
    }
    separators
}

#[derive(Clone, Copy, Default)]
struct Parameters {
    count: usize,
    vararg: bool,
}

impl Parameters {
    fn parse(tokens: &[Token]) -> Self {
        let mut params = Self::default();
        let mut prev = ",";
        for t in tokens.iter().filter(|t| t.depth == 0) {
            // Formals may be comma or space separated, qualified with
            // :req or :vararg and followed by a default (name=value).
            if prev == ":" && t.text.eq_ignore_ascii_case("vararg") {
                params.vararg = true;
            }
            if !matches!(t.text, "," | ":" | "=") && (prev == "," || (!t.gap.is_empty() && !matches!(prev, ":" | "="))) {
                params.count += 1;
            }
            prev = t.text;
        }
        params
    }

    fn write_args(self, out: &mut String, args: &[Token]) {
        let mut index = 0;
        for (i, t) in args.iter().enumerate() {
            // A :vararg tail receives the literal remainder, including spaces.
            if self.vararg && index + 1 >= self.count {
                write_tokens(out, &args[i..]);
                break;
            }
            let prev = if i == 0 { "," } else { args[i - 1].text };
            index += write_gap(out, prev, t);
            out.push_str(t.text);
            if t.depth == 0 && t.text == "," {
                index += 1;
            }
        }
    }
}

fn write_tokens(out: &mut String, tokens: &[Token]) {
    for t in tokens {
        out.push_str(t.gap);
        out.push_str(t.text);
    }
}

/// Visit a statement as its prefix (labels and mnemonic), lowercased
/// mnemonic, operands and terminator. Strings can contain ';', '#' or '//'.
fn statements(text: &str, mut visit: impl FnMut(&[Token], &str, &[Token], Token)) {
    let mut tokens: Vec<Token> = Vec::new();
    let mut alternate = false;
    let mut depth = 0;
    let mut rest = text;
    loop {
        let end = next_token(&mut rest, alternate, depth);
        if !matches!(end.text, "" | "\n" | "\r" | "\r\n" | ";") && !end.text.starts_with('#') && !end.text.starts_with("//") {
            match end.text {
                "(" | "[" => depth += 1,
                ")" | "]" => depth = depth.saturating_sub(1),
                _ => {}
            }
            tokens.push(end);
            continue;
        }
        let mut pos = 0;
        while tokens.get(pos + 1).is_some_and(|t| t.text == ":") {
            pos += 2;
        }
        let name = tokens.get(pos).map_or("", |t| t.text).to_ascii_lowercase();
        let (prefix, args) = tokens.split_at((pos + 1).min(tokens.len()));
        visit(prefix, &name, args, end);
        if name == ".altmacro" { alternate = true; }
        if name == ".noaltmacro" { alternate = false; }
        if end.text.is_empty() { break; }
        tokens.clear();
        depth = 0;
    }
}

/// Use the macro parser or the comment-only path, never both. Only changed
/// sources need the driver's assembler probe.
pub(crate) fn adapt(text: &str) -> Option<String> {
    let mut comments = false;
    for (i, _) in text.match_indices(['.', '/']) {
        let rest = &text.as_bytes()[i..];
        if rest.get(..6).is_some_and(|s| s.eq_ignore_ascii_case(b".macro")) {
            return macro_arguments(text);
        }
        comments |= rest.starts_with(b"//");
    }
    if !comments { return None; }
    let out = strip_line_comments(text);
    (out != text).then_some(out)
}

fn write_end(out: &mut String, end: Token, macro_call: bool) {
    out.push_str(end.gap);
    if let Some(comment) = end.text.strip_prefix("//") {
        // Keep trailing macro comments. At the start of a line, changing
        // // to # could turn a comment into a GAS line directive.
        if macro_call {
            out.push('#');
            out.push_str(comment);
        }
    } else {
        // LLVM ends a statement at a lone carriage return, GAS does not.
        out.push_str(if end.text == "\r" { "\n" } else { end.text });
    }
}

/// Strip LLVM-style line comments (e.g. in compiler_builtins' __rust_probestack)
/// without touching strings, character literals, block comments or # comments.
fn strip_line_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    statements(text, |prefix, _, args, end| {
        write_tokens(&mut out, prefix);
        write_tokens(&mut out, args);
        write_end(&mut out, end, false);
    });
    out
}

fn macro_arguments(text: &str) -> Option<String> {
    // A call in a macro body is resolved at expansion time. Its callee
    // may be defined later in the file, before the outer macro is used.
    let mut definitions = FxHashMap::default();
    statements(text, |_, name, args, _| {
        if name == ".macro" && let Some((id, params)) = args.split_first() {
            definitions.insert(id.text.to_ascii_lowercase(), Parameters::parse(params));
        }
    });
    let mut active = FxHashMap::default();
    let mut deferred = 0usize;
    let mut out = String::with_capacity(text.len());
    statements(text, |prefix, name, args, end| {
        write_tokens(&mut out, prefix);
        match name {
            ".macro" => {
                if let Some((id, params)) = args.split_first() {
                    active.insert(id.text.to_ascii_lowercase(), Parameters::parse(params));
                }
                deferred += 1;
            }
            ".irp" | ".irpc" | ".rept" => deferred += 1,
            _ if name.starts_with(".if") => deferred += 1,
            ".endm" | ".endr" | ".endif" => deferred = deferred.saturating_sub(1),
            // A purge in a conditional or unexpanded body need not execute.
            ".purgem" if deferred == 0 => {
                if let Some(id) = args.first() {
                    active.remove(&id.text.to_ascii_lowercase());
                }
            }
            _ => {}
        }
        let params = active.get(name).or_else(|| if deferred > 0 { definitions.get(name) } else { None });
        if let Some(params) = params {
            params.write_args(&mut out, args);
        } else {
            write_tokens(&mut out, args);
        }
        write_end(&mut out, end, params.is_some());
    });
    (out != text).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::{adapt, macro_arguments, strip_line_comments};

    #[test]
    fn line_comments_go_but_strings_and_block_comments_stay() {
        assert_eq!(strip_line_comments("mov r11, rax // copy\ncmp r11, 0x1000\n"), "mov r11, rax \ncmp r11, 0x1000\n");
        assert_eq!(strip_line_comments("// whole line\nret"), "\nret");
        assert_eq!(strip_line_comments(".ascii \"http://a\" // c"), ".ascii \"http://a\" ");
        assert_eq!(strip_line_comments(".ascii \"q\\\"//\" // c"), ".ascii \"q\\\"//\" ");
        assert_eq!(strip_line_comments("/* a // b */ nop // c\nnop"), "/* a // b */ nop \nnop");
        assert_eq!(strip_line_comments("/* a\n// b */ nop"), "/* a\n// b */ nop");
        assert_eq!(strip_line_comments("div rcx\n"), "div rcx\n");
        // `#` comments are GNU as's own: nothing in them opens a block or a string.
        assert_eq!(strip_line_comments("# /* glob path/*\nnop // c"), "# /* glob path/*\nnop ");
        assert_eq!(strip_line_comments("# \"path\\\nnop // c"), "# \"path\\\nnop ");
        // Character literals, closed or not (AT&T).
        assert_eq!(strip_line_comments("mov al, '\"' // quote"), "mov al, '\"' ");
        assert_eq!(strip_line_comments("mov $'\", %al // quote"), "mov $'\", %al ");
        assert_eq!(strip_line_comments("mov $'a, %al // c"), "mov $'a, %al ");
        assert_eq!(strip_line_comments("mov $'#, %al // c"), "mov $'#, %al ");
        assert_eq!(strip_line_comments("mov al, '\\'' // c"), "mov al, '\\'' ");
        // A string over several lines keeps what its later lines hold.
        let multiline = ".ascii \"line1\nhttp://a\"\n.text // c\nmy_fn:";
        assert_eq!(strip_line_comments(multiline), ".ascii \"line1\nhttp://a\"\n.text \nmy_fn:");
        let multiline = ".ascii \"line1\n/* not a comment\"\nnop // c";
        assert_eq!(strip_line_comments(multiline), ".ascii \"line1\n/* not a comment\"\nnop ");
        // Text that ends inside a string or after a lone backslash stays whole.
        assert_eq!(strip_line_comments(".ascii \"a//b"), ".ascii \"a//b");
        assert_eq!(strip_line_comments(".ascii \"a\\"), ".ascii \"a\\");
        assert_eq!(strip_line_comments("mov al, '"), "mov al, '");
        assert_eq!(strip_line_comments("mov al, '\\"), "mov al, '\\");
        assert_eq!(strip_line_comments("nop /* open // c"), "nop /* open // c");
        // A lone `\r` ends a line, as in LLVM; `\r\n` stays as it is.
        assert_eq!(strip_line_comments("nop // c\rnop"), "nop \nnop");
        assert_eq!(strip_line_comments(".byte 1\r.byte 2"), ".byte 1\n.byte 2");
        assert_eq!(strip_line_comments("# c\r.byte 2"), "# c\n.byte 2");
        assert_eq!(strip_line_comments("nop // c\r\nnop"), "nop \r\nnop");
        assert_eq!(strip_line_comments(".ascii \"a\rb\" /* \r */"), ".ascii \"a\rb\" /* \r */");
    }

    #[test]
    fn comments_with_and_without_macro_calls() {
        let unchanged = ".ascii \"http://x\"\n.quad 8/2 /* // */ # //\n";
        assert_eq!(adapt(unchanged), None);
        assert_eq!(adapt(".quad 8/2\n"), None);
        let text = format!("// 12 \"x.c\"\n{unchanged}mov $'\", %al // quote\n");
        let expected = format!("\n{unchanged}mov $'\", %al \n");
        assert_eq!(adapt(&text).unwrap(), expected);
        let def = ".macro m n\n.endm\n";
        let src = format!("{def}{text}m 6 * 7 // product\n");
        assert_eq!(adapt(&src).unwrap(), format!("{def}{expected}m 6*7 # product\n"));
        assert_eq!(adapt(&format!("{def}{unchanged}")), None);
        assert_eq!(adapt(&format!("{def}.altmacro\nm <http://x>\nm 'a//b'\n.noaltmacro\n")), None);
    }

    #[test]
    fn only_macro_calls_change() {
        let text = r#".MaCrO Add_Round offset:req
pxor xmm0, xmmword ptr [rax + \offset]
.endm
.if 1
.irp round, 1, 2
nop; .Lfoo: 2: ADD_round 16 + 16 * \round # ; add_round 1 * 2
.endr
.endif
.purgem ADD_ROUND
add_round 1 * 2
"#;
        assert_eq!(macro_arguments(text).unwrap(), text.replace(r"16 + 16 * \round", r"16+16*\round"));
        assert_eq!(macro_arguments("mov eax, [rcx + 4 * rax]"), None);
        assert_eq!(macro_arguments("/* .macro m x */ m 1 * 2\n.ascii \".macro m; m 3 * 4\""), None);
    }

    #[test]
    fn calls_in_deferred_bodies() {
        let text = r#".macro outer n
inner \n * 3
.endm
.macro inner a
mov eax, \a
.endm
.if 0
.purgem inner
.endif
.irpc n,12
.rept 2
inner 3 * \n
.endr
.endr
"#;
        assert_eq!(macro_arguments(text).unwrap(), text.replace(" * ", "*"));
    }

    #[test]
    fn operands_and_separators() {
        let def = ".macro m a:req b=0\n.endm\n";
        let cases = [
            ("m eax ebx", "m eax ebx"),
            ("m eax -1", "m eax-1"),
            ("m y -x", "m y-x"),
            ("m y .Lfoo", "m y .Lfoo"),
            ("m 16 -4, 8 * 2", "m 16-4, 8*2"),
            ("m 4(%rax,%rcx,2) -1", "m 4(%rax,%rcx,2)-1"),
            ("m eax 16 - 4", "m eax 16-4"),
            ("m a + 1, b * 2 - 3", "m a+1, b*2-3"),
            ("m 2 + -1, 4 * -1", "m 2+-1, 4*-1"),
            ("m a=1 << 2, b=9 % 4", "m a=1<<2, b=9 % 4"),
            ("m 3 & 4 | 5, 6 ^ 7 >> 1 / 2", "m 3&4|5, 6^7>>1/2"),
            (r#"m "a + b; # c", 2 * 3"#, r#"m "a + b; # c", 2*3"#),
            (r"m eax, [rax + 16 * \i]", r"m eax, [rax+16*\i]"),
            ("m xmm0, xmmword ptr [rax + 16]", "m xmm0, xmmword ptr [rax+16]"),
            ("m 1 * 3, 5 // m 2 * 3", "m 1*3, 5 # m 2 * 3"),
        ];
        for (src, expected) in cases {
            let input = format!("{def}{src}");
            assert_eq!(macro_arguments(&input).unwrap_or(input), format!("{def}{expected}"));
        }
    }

    #[test]
    fn block_comments_split_runs_of_blanks() {
        let def = ".macro m a, b=0\n.endm\n";
        for (src, expected) in [
            ("8 /* note */ - 2", "8 -2"),
            ("1 /* x */ * 3", "1 *3"),
            ("1 * /* x */ 3", "1* 3"),
            ("1 /* ignored */ * 3, 5", "1 *3, 5"),
            ("1 /* x */* 3", "1*3"),
            ("1/* x */ * 3", "1*3"),
            ("1 * /* x */3", "1*3"),
            ("1 */* x */ 3", "1* 3"),
            ("1  \t * 3", "1*3"),
            ("1\t/* x *//* y */  * 3", "1 *3"),
            ("1 /* x */ /* y */ * 3", "1,,*3"),
            ("1 * /* x */ - 3", "1*-3"),
            ("8 /* note */ + 2", "8,+2"),
        ] {
            assert_eq!(macro_arguments(&format!("{def}m {src}")).unwrap(), format!("{def}m {expected}"), "{src}");
        }
    }

    #[test]
    fn operators_join_even_when_attached_to_the_next_operand() {
        let src = ".macro pair a, b=0\n.endm\npair 6 * 7\npair 16 -4\n";
        assert_eq!(macro_arguments(src).unwrap(), ".macro pair a, b=0\n.endm\npair 6*7\npair 16-4\n");
        let def = ".macro m a, b=0\n.endm\n";
        for op in "+ - ~ * / . = == != < <= << <> > >= >> & && | || ^ !".split_whitespace() {
            let src = format!("{def}m y {op} x");
            assert_eq!(macro_arguments(&src).unwrap(), format!("{def}m y{op}x"));
        }
    }

    #[test]
    fn percent_does_not_join_macro_arguments() {
        let src = ".macro trip a, b=0, c=0\n.endm\ntrip 34 % 5\ntrip 34% 5\ntrip 34 %5\n";
        assert_eq!(macro_arguments(src), None);
        let def = ".macro m a, b\n.endm\n";
        assert_eq!(macro_arguments(&format!("{def}m %eax %ebx")), None);
        assert_eq!(macro_arguments(&format!("{def}m 9 % -4")), Some(format!("{def}m 9 %-4")));
        assert_eq!(macro_arguments(&format!("{def}m 9 + % 4")), Some(format!("{def}m 9+% 4")));
        assert_eq!(macro_arguments(&format!("{def}m %eax + %ebx")), Some(format!("{def}m %eax+%ebx")));
    }

    #[test]
    fn quoted_and_variadic_arguments_keep_their_contents() {
        let src = r#".macro m a=(1 + 2), rest:vararg
.endm
m "a + b", 1 * 2, 3 - 4
m eax, -1
m eax 1 * 2
.altmacro
m <a + b>, 1 * 2
.noaltmacro
"#;
        assert_eq!(macro_arguments(src), None);
        let input = format!("{src}m 2 * 3, 4 * 5");
        assert_eq!(macro_arguments(&input).unwrap(), format!("{src}m 2*3, 4 * 5"));
        let input = format!("{src}m 1 /* x */ - 2 * 3");
        assert_eq!(macro_arguments(&input).unwrap(), format!("{src}m 1 - 2 * 3"));
    }
}
