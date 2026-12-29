//! Error and unsupported-construct types for `forge-llvm-ir`.

use std::fmt;

/// Categorized constructs deliberately rejected by the parser or flagged as
/// unsupported for Forge lowering.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum UnsupportedKind {
    /// Typed pointer syntax (`<ty>*`, e.g. `i8*`, `%struct.T*`) from LLVM <= 14.
    TypedPointers,
    /// Unknown or unsupported instruction opcode.
    UnknownInstruction(String),
    /// Unknown or unsupported type syntax.
    UnknownType(String),
    /// Unknown or unsupported constant expression opcode.
    UnknownConstExpr(String),
    /// Unsupported top-level declaration or directive.
    UnknownTopLevel(String),
    /// Input exceeded maximum nesting depth.
    NestingLimit,
}

impl fmt::Display for UnsupportedKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TypedPointers => write!(f, "typed pointers (LLVM <= 14) are not supported"),
            Self::UnknownInstruction(op) => write!(f, "unsupported instruction `{op}`"),
            Self::UnknownType(ty) => write!(f, "unsupported type `{ty}`"),
            Self::UnknownConstExpr(op) => write!(f, "unsupported constant expression `{op}`"),
            Self::UnknownTopLevel(tok) => write!(f, "unsupported top-level construct `{tok}`"),
            Self::NestingLimit => write!(f, "maximum nesting depth exceeded"),
        }
    }
}

/// Structured record for a construct deliberately rejected by the parser.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unsupported {
    pub kind: UnsupportedKind,
    pub detail: String,
    pub function: Option<String>,
    pub line: usize,
    pub col: usize,
}

impl fmt::Display for Unsupported {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}: {}", self.line, self.col, self.kind)?;
        if !self.detail.is_empty() {
            write!(f, " ({})", self.detail)?;
        }
        if let Some(func) = &self.function {
            write!(f, " in @{func}")?;
        }
        Ok(())
    }
}

impl std::error::Error for Unsupported {}

/// Error returned when parsing LLVM text IR fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseError {
    /// Syntax error at a specific 1-based line and column.
    Syntax {
        message: String,
        line: usize,
        col: usize,
    },
    /// Deliberately rejected construct (triggers per-TU fallback).
    Unsupported(Unsupported),
}

impl ParseError {
    pub fn syntax(src: &str, byte_offset: usize, message: impl Into<String>) -> Self {
        let (line, col) = line_col_at(src, byte_offset);
        Self::Syntax {
            message: message.into(),
            line,
            col,
        }
    }

    pub fn unsupported(
        src: &str,
        byte_offset: usize,
        kind: UnsupportedKind,
        detail: impl Into<String>,
        function: Option<String>,
    ) -> Self {
        let (line, col) = line_col_at(src, byte_offset);
        Self::Unsupported(Unsupported {
            kind,
            detail: detail.into(),
            function,
            line,
            col,
        })
    }

    pub fn line_col(&self) -> (usize, usize) {
        match self {
            Self::Syntax { line, col, .. } => (*line, *col),
            Self::Unsupported(u) => (u.line, u.col),
        }
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Syntax { message, line, col } => write!(f, "{line}:{col}: syntax error: {message}"),
            Self::Unsupported(u) => write!(f, "unsupported: {u}"),
        }
    }
}

impl std::error::Error for ParseError {}

/// Computes 1-based `(line, col)` for a byte offset into `src`.
/// Only invoked on error paths so the happy path pays zero line-tracking cost.
pub fn line_col_at(src: &str, byte_offset: usize) -> (usize, usize) {
    let clamped = byte_offset.min(src.len());
    let prefix = &src.as_bytes()[..clamped];
    let mut line = 1usize;
    let mut last_nl = 0usize;
    for (i, &b) in prefix.iter().enumerate() {
        if b == b'\n' {
            line += 1;
            last_nl = i + 1;
        }
    }
    let col = clamped - last_nl + 1;
    (line, col)
}
