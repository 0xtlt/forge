use crate::{scalar, Data, Line, Map, Parser, Result, Segment, Select, Value, LIMIT};
use std::borrow::Cow;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    Block,
    AfterDash,
    AfterKey,
    AfterMarker,
}

fn indicator(s: &str, marker: &str) -> bool {
    s.strip_prefix(marker)
        .is_some_and(|s| s.is_empty() || s.starts_with([' ', '\t']))
}

fn boundary(s: &str) -> bool {
    indicator(s, "---") || indicator(s, "...")
}

fn trim_comment(s: &str) -> &str {
    let bytes = s.as_bytes();
    let end = bytes
        .iter()
        .enumerate()
        .find(|&(i, b)| *b == b'#' && (i == 0 || matches!(bytes[i - 1], b' ' | b'\t')))
        .map_or(s.len(), |(i, _)| i);
    s[..end].trim_end_matches([' ', '\t'])
}

// A mapping separator is followed by separation space or the end of a
// line. A colon in a URL or inside a quoted key is part of the key.
fn colon(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = 0;
    if let Some(&q @ (b'\'' | b'"')) = bytes.first() {
        i = 1;
        loop {
            let c = *bytes.get(i)?;
            i += 1;
            if c == b'\\' && q == b'"' {
                i += 1;
            } else if c == q {
                if q == b'\'' && bytes.get(i) == Some(&q) {
                    i += 1;
                } else {
                    break;
                }
            }
        }
        while matches!(bytes.get(i), Some(b' ' | b'\t')) {
            i += 1
        }
        if bytes.get(i) != Some(&b':') {
            return None;
        }
    } else if matches!(bytes.first(), Some(b'{' | b'[' | b'|' | b'>')) {
        return None;
    }
    while let Some(&c) = bytes.get(i) {
        if c == b'#' && (i == 0 || matches!(bytes[i - 1], b' ' | b'\t')) {
            return None;
        }
        if c == b':' && bytes.get(i + 1).is_none_or(|b| matches!(b, b' ' | b'\t')) {
            return Some(i);
        }
        i += 1;
    }
    None
}

impl<'a> Parser<'a> {
    fn tail(&self, pos: usize) -> &'a str {
        &self.text[pos..self.lines[self.line].end]
    }
    fn head(&mut self) -> Result<Option<usize>> {
        while let Some(line) = self.lines.get(self.line) {
            let start = line.start + line.indent;
            let pos = self.spaces(start);
            if pos == line.end || self.byte(pos) == Some(b'#') {
                self.line += 1;
                continue;
            }
            if pos != start && (indicator(self.tail(pos), "-") || colon(self.tail(pos)).is_some()) {
                return Err(self.error(start, "tabs cannot indent a block"));
            }
            return Ok(Some(pos));
        }
        Ok(None)
    }
    fn marker(&self, pos: usize) -> bool {
        pos == self.lines[self.line].start && boundary(self.tail(pos))
    }
    fn finish_line(&mut self, pos: usize) -> Result<()> {
        while self.line < self.lines.len() && self.lines[self.line].end < pos {
            self.line += 1;
        }
        if self.line == self.lines.len() {
            return Err(self.error(pos, "unterminated scalar"));
        }
        let end = self.lines[self.line].end;
        let next = self.spaces(pos);
        if next != end && (pos == next || self.byte(next) != Some(b'#')) {
            return Err(self.error(next, "unexpected text after value"));
        }
        self.line += 1;
        Ok(())
    }

    pub(super) fn document(&mut self, select: impl Select) -> Result<Value<'a>> {
        let Some(mut pos) = self.head()? else {
            return Ok(Value::new(0, Data::Null));
        };
        let mut version = false;
        let mut directives = false;
        while self.tail(pos).starts_with('%') {
            self.directive(pos, trim_comment(self.tail(pos)), &mut version)?;
            directives = true;
            self.line += 1;
            pos = self
                .head()?
                .ok_or_else(|| self.error(pos, "expected document start"))?;
        }
        if directives && !(self.marker(pos) && indicator(self.tail(pos), "---")) {
            return Err(self.error(pos, "expected document start"));
        }
        let value = if self.marker(pos) && indicator(self.tail(pos), "---") {
            self.node(pos + 3, -1, 0, Place::AfterMarker, select)?
        } else if self.marker(pos) {
            Value::new(pos, Data::Null)
        } else {
            self.node(pos, -1, 0, Place::Block, select)?
        };
        if let Some(next) = self.head()? {
            if !self.marker(next) || !indicator(self.tail(next), "...") {
                return Err(self.error(next, "trailing data or multiple documents"));
            }
            self.finish_line(next + 3)?;
            if let Some(extra) = self.head()? {
                return Err(self.error(extra, "multiple documents are not supported"));
            }
        }
        Ok(value)
    }

    fn node<S: Select>(
        &mut self,
        mut pos: usize,
        parent: isize,
        depth: usize,
        place: Place,
        select: S,
    ) -> Result<Value<'a>> {
        if depth > LIMIT {
            return Err(self.error(pos, "nesting limit exceeded"));
        }
        let after_indicator = pos;
        pos = self.spaces(pos);
        let initial = pos;
        if place == Place::AfterDash
            && self.text[after_indicator..pos].contains('\t')
            && (indicator(self.tail(pos), "-") || colon(self.tail(pos)).is_some())
        {
            return Err(self.error(pos, "tabs cannot indent a compact collection"));
        }
        let mut anchor = None;
        let mut tag = None;
        loop {
            if self.byte(pos) == Some(b'&') && anchor.is_none() {
                anchor = Some(self.reserve_anchor(&mut pos)?);
            } else if self.byte(pos) == Some(b'!') && tag.is_none() {
                tag = Some(self.tag(&mut pos, false)?);
            } else {
                break;
            }
            pos = self.spaces(pos);
        }
        let s = self.tail(pos);
        let column = pos - self.lines[self.line].start;
        let alias = s.starts_with('*');
        let is_entry =
            indicator(s, "?") || (colon(s).is_some() && (!alias || s.contains([' ', '\t'])));
        if alias && (anchor.is_some() || tag.is_some()) {
            return Err(self.error(pos, "aliases cannot have node properties"));
        }
        let branch = if anchor.is_some() { S::ALL } else { select };
        let mut value = if s.is_empty() || s.starts_with('#') {
            self.line += 1;
            if let Some(next) = self.head()? {
                let indent = self.lines[self.line].indent as isize;
                let indentless =
                    place == Place::AfterKey && indent == parent && indicator(self.tail(next), "-");
                let anchor_sequence =
                    anchor.is_some() && indent == parent && indicator(self.tail(next), "-");
                if !self.marker(next) && (indent > parent || indentless || anchor_sequence) {
                    if anchor.is_some()
                        && self.byte(next) == Some(b'&')
                        && colon(self.tail(next)).is_none()
                    {
                        return Err(self.error(next, "duplicate node anchor"));
                    }
                    self.node(
                        next,
                        parent,
                        depth + usize::from(anchor.is_some() || tag.is_some()),
                        Place::Block,
                        branch,
                    )?
                } else {
                    Value::new(pos, Data::Null)
                }
            } else {
                Value::new(pos, Data::Null)
            }
        } else if s.starts_with(['|', '>']) {
            self.block_scalar(pos, parent)?
        } else if indicator(s, "-") || is_entry {
            if place == Place::AfterKey || place == Place::AfterMarker {
                return Err(self.error(pos, "a block collection must start on a new line"));
            }
            if indicator(s, "-") {
                if anchor.is_some() || tag.is_some() {
                    return Err(self.error(pos, "properties cannot precede a sequence indicator"));
                }
                self.sequence(pos, column, depth, branch)?
            } else {
                // Initial properties on this line belong to the first key.
                return self.mapping(
                    initial,
                    initial - self.lines[self.line].start,
                    depth,
                    select,
                );
            }
        } else if s.starts_with(['[', '{', '"', '\'', '*']) {
            let mut end = pos;
            let value = self.flow(&mut end, depth, branch)?;
            for line in &self.lines[self.line + 1..] {
                if line.start >= end {
                    break;
                }
                let content = &self.text[line.start + line.indent..line.end];
                if line.indent == 0 && boundary(content) {
                    return Err(self.error(
                        line.start,
                        "document marker inside scalar or flow collection",
                    ));
                }
                if line.indent as isize <= parent
                    && !content.trim_matches('\t').is_empty()
                    && !content.starts_with('#')
                {
                    return Err(self.error(line.start, "insufficient indentation in continuation"));
                }
            }
            self.finish_line(end)?;
            value
        } else {
            let plain = self.plain(pos, parent)?;
            Value::new(
                pos,
                if matches!(tag, Some("!" | "str")) {
                    Data::String(plain)
                } else {
                    scalar::resolve(plain)
                },
            )
        };
        if let Some(kind) = tag {
            self.apply_tag(kind, &mut value)?;
        }
        if let Some(name) = anchor {
            self.remember(name, &value)?;
            select.narrow(&mut value);
        }
        Ok(value)
    }

    fn sequence(
        &mut self,
        pos: usize,
        indent: usize,
        depth: usize,
        select: impl Select,
    ) -> Result<Value<'a>> {
        let mut values = Vec::new();
        let mut item = pos;
        let mut index = 0;
        loop {
            let child = select.child(Segment::Index(index));
            let value = self.node(
                item + 1,
                indent as isize,
                depth + 1,
                Place::AfterDash,
                child,
            )?;
            if child.keep() {
                values.push(value);
            }
            index += 1;
            let Some(next) = self.head()? else { break };
            let col = self.lines[self.line].indent;
            if self.marker(next) || col < indent {
                break;
            }
            if col > indent {
                return Err(self.error(next, "unexpected sequence indentation"));
            }
            if !indicator(self.tail(next), "-") {
                break;
            }
            item = next;
        }
        Ok(Value::new(pos, Data::Seq(values)))
    }

    fn mapping<S: Select>(
        &mut self,
        pos: usize,
        indent: usize,
        depth: usize,
        select: S,
    ) -> Result<Value<'a>> {
        let mut entries = Map::default();
        let mut start = pos;
        loop {
            let (key, value) = if indicator(self.tail(start), "?") {
                let key_node = self.node(
                    start + 1,
                    indent as isize,
                    depth + 1,
                    Place::AfterKey,
                    S::ALL,
                )?;
                let key = match key_node.data {
                    Data::String(key) | Data::Number(key) => key,
                    Data::Bool(v) => Cow::Borrowed(if v { "true" } else { "false" }),
                    Data::Null => Cow::Borrowed(""),
                    _ => return Err(self.error(start, "expected scalar mapping key")),
                };
                let value = if let Some(next) = self.head()? {
                    if self.lines[self.line].indent == indent && indicator(self.tail(next), ":") {
                        self.node(
                            next + 1,
                            indent as isize,
                            depth + 1,
                            Place::AfterDash,
                            select.child(Segment::Key(&key)),
                        )?
                    } else {
                        Value::new(start, Data::Null)
                    }
                } else {
                    Value::new(start, Data::Null)
                };
                (key, value)
            } else {
                let mut key_start = start;
                let mut anchor = None;
                let mut tagged = false;
                loop {
                    if self.byte(key_start) == Some(b'&') && anchor.is_none() {
                        anchor = Some(self.reserve_anchor(&mut key_start)?);
                    } else if self.byte(key_start) == Some(b'!') && !tagged {
                        self.tag(&mut key_start, false)?;
                        tagged = true;
                    } else {
                        break;
                    }
                    key_start = self.spaces(key_start);
                }
                let Some(len) = colon(self.tail(key_start)) else {
                    break;
                };
                let end = key_start + len;
                let key = self.text[key_start..end].trim_end_matches([' ', '\t']);
                let key = if key.starts_with(['"', '\'']) {
                    let mut i = key_start;
                    let key = self.quoted(&mut i)?;
                    if self.spaces(i) != end {
                        return Err(self.error(i, "invalid quoted key"));
                    }
                    key
                } else if key.starts_with('*') {
                    if anchor.is_some() || tagged {
                        return Err(self.error(start, "aliases cannot have node properties"));
                    }
                    let mut i = key_start;
                    let key = self.alias_key(&mut i, depth + 1)?;
                    if self.spaces(i) != end {
                        return Err(self.error(i, "invalid alias key"));
                    }
                    key
                } else {
                    if key.starts_with(['@', '\x60', '%', '!', ',', ']', '}', '&'])
                        || indicator(key, "-")
                        || indicator(key, "?")
                    {
                        return Err(self.error(start, "expected scalar mapping key"));
                    }
                    Cow::Borrowed(key)
                };
                if let Some(name) = anchor {
                    self.remember(name, &Value::new(start, Data::String(key.clone())))?;
                }
                let value = self.node(
                    end + 1,
                    indent as isize,
                    depth + 1,
                    Place::AfterKey,
                    select.child(Segment::Key(&key)),
                )?;
                (key, value)
            };
            entries.push(key, value, self.text, start, select)?;
            let Some(next) = self.head()? else { break };
            let col = self.lines[self.line].indent;
            if self.marker(next) || col < indent {
                break;
            }
            if col > indent {
                return Err(self.error(next, "unexpected mapping indentation"));
            }
            if indicator(self.tail(next), "-") {
                break;
            }
            start = next;
        }
        Ok(Value::new(pos, Data::Map(entries.fields)))
    }

    fn plain(&mut self, pos: usize, parent: isize) -> Result<Cow<'a, str>> {
        let initial = self.tail(pos);
        if initial.starts_with(['@', '`', '%', ',', ']', '}', '&', '!'])
            || indicator(initial, "?")
            || indicator(initial, ":")
        {
            return Err(self.error(pos, "invalid plain scalar indicator"));
        }
        let first = trim_comment(initial);
        let mut out = Cow::Borrowed(first);
        self.line += 1;
        if first.len() < initial.trim_end_matches([' ', '\t']).len() {
            return Ok(out);
        }
        loop {
            let mut next = self.line;
            while self
                .lines
                .get(next)
                .is_some_and(|line| self.spaces(line.start + line.indent) == line.end)
            {
                next += 1;
            }
            let Some(line) = self.lines.get(next) else {
                break;
            };
            let start = self.spaces(line.start + line.indent);
            if line.indent as isize <= parent
                || self.byte(start) == Some(b'#')
                || line.indent == 0 && boundary(&self.text[start..line.end])
            {
                break;
            }
            let raw = &self.text[start..line.end];
            if colon(raw).is_some() {
                return Err(self.error(start, "unexpected indentation after plain scalar"));
            }
            let tail = trim_comment(raw);
            let buf = out.to_mut();
            if next == self.line {
                buf.push(' ')
            } else {
                for _ in self.line..next {
                    buf.push('\n');
                }
            }
            buf.push_str(tail);
            self.line = next + 1;
            if tail.len() < raw.trim_end_matches([' ', '\t']).len() {
                break;
            }
        }
        Ok(out)
    }

    fn block_scalar(&mut self, pos: usize, parent: isize) -> Result<Value<'a>> {
        let header = trim_comment(self.tail(pos)).as_bytes();
        let folded = header[0] == b'>';
        let (mut indent, mut chomp) = (None, 0);
        for &c in &header[1..] {
            match c {
                b'+' | b'-' if chomp == 0 => chomp = c,
                b'1'..=b'9' if indent.is_none() => {
                    indent = Some(parent.max(0) as usize + usize::from(c - b'0'))
                }
                _ => return Err(self.error(pos, "invalid block scalar header")),
            }
        }
        self.line += 1;
        let mut lead = 0;
        if indent.is_none() {
            for &Line {
                start,
                end,
                indent: n,
                ..
            } in &self.lines[self.line..]
            {
                if start + n == end {
                    lead = lead.max(n);
                    continue;
                }
                if n as isize > parent && !(n == 0 && boundary(&self.text[start..end])) {
                    if n < lead {
                        return Err(self.error(start, "over-indented leading blank line"));
                    }
                    indent = Some(n);
                }
                break;
            }
        }
        let indent = indent.unwrap_or_else(|| lead.max((parent + 1) as usize));
        let mut out = String::new();
        let mut previous = None;
        let mut breaks = 0;
        while let Some(&line) = self.lines.get(self.line) {
            let Line {
                start,
                end,
                indent: n,
                newline,
            } = line;
            if start + n == end && n <= indent {
                breaks += usize::from(newline || n != 0);
                self.line += 1;
                continue;
            }
            if n < indent && self.byte(start + n) == Some(b'\t') {
                return Err(self.error(start + n, "tab before required indentation"));
            }
            if n < indent || n == 0 && boundary(&self.text[start..end]) {
                break;
            }
            let content = &self.text[start + indent..end];
            let more = content.starts_with([' ', '\t']);
            let fold = folded && previous == Some(false) && !more;
            if fold && breaks == 1 {
                out.push(' ')
            } else {
                for _ in usize::from(fold)..breaks {
                    out.push('\n');
                }
            }
            out.push_str(content);
            previous = Some(more);
            breaks = usize::from(newline || start + n == end);
            self.line += 1;
        }
        match chomp {
            b'+' => {
                for _ in 0..breaks {
                    out.push('\n')
                }
            }
            b'-' => {}
            _ if previous.is_some() && breaks > 0 => out.push('\n'),
            _ => {}
        }
        Ok(Value::new(pos, Data::String(out.into())))
    }
}
