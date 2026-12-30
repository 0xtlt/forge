use crate::{Format, Level, Value};
use std::fmt::{self, Write as _};
use std::io::{self, Write};
use std::sync::Mutex;

pub(crate) type Sink = Mutex<Box<dyn Write + Send>>;

// Finish every user formatter before taking the writer lock. Even after an
// overflow a Display or Debug implementation may acquire an application lock.
pub(crate) struct Line<'a> {
    buf: [u8; 1024],
    used: usize,
    overflow: &'a mut Vec<u8>,
    sink: &'a Sink,
}

impl<'a> Line<'a> {
    pub(crate) fn new(overflow: &'a mut Vec<u8>, sink: &'a Sink) -> Self {
        overflow.clear();
        Self {
            buf: [0; 1024],
            used: 0,
            overflow,
            sink,
        }
    }

    #[cold]
    fn spill(&mut self, bytes: &[u8]) {
        if self.overflow.is_empty() {
            self.overflow.reserve(self.used + bytes.len());
            self.overflow.extend_from_slice(&self.buf[..self.used]);
        }
        self.overflow.extend_from_slice(bytes);
    }

    pub(crate) fn record(
        &mut self,
        format: Format,
        color: bool,
        level: Level,
        target: &str,
        message: fmt::Arguments<'_>,
        fields: &[(&str, Value<'_>)],
    ) -> io::Result<()> {
        match format {
            Format::Json => self.json(level, target, message, fields),
            Format::Text => self.text(color, level, target, message, fields),
        }
        .map_err(|_| io::Error::other("log formatting failed"))?;
        let bytes = if self.overflow.is_empty() {
            &self.buf[..self.used]
        } else {
            self.overflow.as_slice()
        };
        self.sink
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .write_all(bytes)
    }

    fn json(
        &mut self,
        level: Level,
        target: &str,
        message: fmt::Arguments<'_>,
        fields: &[(&str, Value<'_>)],
    ) -> fmt::Result {
        self.write_char('{')?;
        #[cfg(feature = "time")]
        if let Ok(timestamp) = forge_time::Timestamp::now().try_format_rfc3339() {
            write!(self, "\"timestamp\":\"{timestamp}\",")?;
        }
        self.write_str("\"level\":\"")?;
        self.write_str(level.as_str())?;
        self.write_str("\",\"target\":")?;
        self.quoted(target)?;
        self.write_str(",\"message\":\"")?;
        Escaped(self).write_fmt(message)?;
        self.write_char('"')?;
        if !fields.is_empty() {
            self.write_str(",\"fields\":{")?;
            for (i, &(key, value)) in fields.iter().enumerate() {
                if i != 0 {
                    self.write_char(',')?;
                }
                self.quoted(key)?;
                self.write_char(':')?;
                self.value(value)?;
            }
            self.write_char('}')?;
        }
        self.write_str("}\n")
    }

    fn text(
        &mut self,
        color: bool,
        level: Level,
        target: &str,
        message: fmt::Arguments<'_>,
        fields: &[(&str, Value<'_>)],
    ) -> fmt::Result {
        #[cfg(feature = "time")]
        if let Ok(timestamp) = forge_time::Timestamp::now().try_format_rfc3339() {
            write!(self, "{timestamp} ")?;
        }
        if color {
            self.write_str(match level {
                Level::Error => "\x1b[31m",
                Level::Warn => "\x1b[33m",
                Level::Info => "\x1b[32m",
                Level::Debug => "\x1b[34m",
                Level::Trace => "\x1b[90m",
            })?;
        }
        self.write_str(level.as_str())?;
        if color {
            self.write_str("\x1b[0m")?;
        }
        self.write_char(' ')?;
        Escaped(self).write_str(target)?;
        self.write_str(": ")?;
        Escaped(self).write_fmt(message)?;
        for &(key, value) in fields {
            self.write_char(' ')?;
            Escaped(self).write_str(key)?;
            self.write_char('=')?;
            self.value(value)?;
        }
        self.write_char('\n')
    }

    fn quoted(&mut self, text: &str) -> fmt::Result {
        self.write_char('"')?;
        Escaped(self).write_str(text)?;
        self.write_char('"')
    }

    fn value(&mut self, value: Value<'_>) -> fmt::Result {
        match value {
            Value::Bool(v) => self.write_str(if v { "true" } else { "false" }),
            Value::Signed(v) => write!(self, "{v}"),
            Value::Unsigned(v) => write!(self, "{v}"),
            Value::F32(v) if v.is_finite() => write!(self, "{v}"),
            Value::F64(v) if v.is_finite() => write!(self, "{v}"),
            Value::F32(_) | Value::F64(_) | Value::Null => self.write_str("null"),
            Value::Str(s) => self.quoted(s),
            Value::Display(v) => {
                self.write_char('"')?;
                write!(Escaped(self), "{v}")?;
                self.write_char('"')
            }
        }
    }
}

impl fmt::Write for Line<'_> {
    #[inline]
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let n = s.len();
        if self.overflow.is_empty() && n <= self.buf.len() - self.used {
            self.buf[self.used..self.used + n].copy_from_slice(s.as_bytes());
            self.used += n;
        } else {
            self.spill(s.as_bytes());
        }
        Ok(())
    }
}

// Split only at ASCII bytes, so each unchanged run is a complete UTF-8 string.
struct Escaped<'a, 'b>(&'a mut Line<'b>);

impl fmt::Write for Escaped<'_, '_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let mut start = 0;
        for (i, byte) in s.bytes().enumerate() {
            let escape = match byte {
                b'"' => "\\\"",
                b'\\' => "\\\\",
                b'\n' => "\\n",
                b'\r' => "\\r",
                b'\t' => "\\t",
                8 => "\\b",
                12 => "\\f",
                0..=31 => {
                    self.0.write_str(&s[start..i])?;
                    write!(self.0, "\\u{byte:04x}")?;
                    start = i + 1;
                    continue;
                }
                _ => continue,
            };
            self.0.write_str(&s[start..i])?;
            self.0.write_str(escape)?;
            start = i + 1;
        }
        self.0.write_str(&s[start..])
    }
}
