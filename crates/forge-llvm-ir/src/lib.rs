//! Pure-Rust LLVM text IR parser, target datalayout engine, construct census, and
//! lowering to `forge_ir::Module`.
//!
//! Designed to parse opaque-pointer LLVM text IR (`.ll`) emitted by Clang 15+
//! (tested against Clang 17-21 and Apple Clang) with zero `libLLVM` dependency.

pub mod ast;
pub mod census;
pub mod layout;
pub mod lex;
pub mod lower;
pub mod parse;
#[cfg(test)]
mod stream_tests;
pub mod unsupported;

pub use ast::Module;
pub use census::Census;
pub use layout::{DataLayout, Endianness, LayoutError, Mangling, StructLayout, TypeLayouts};
pub use lower::{LowerError, LowerOptions, LowerStats, Lowered, Reason, ReasonKind, lower_module};
pub use parse::{parse, parse as parse_module};
pub use unsupported::{ParseError, Unsupported, UnsupportedKind};

/// Failure while reading text directly into a lowered module.
#[derive(Debug)]
pub enum TextError {
    Parse(ParseError),
    Lower(LowerError),
}

impl std::fmt::Display for TextError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Parse(e) => e.fmt(f),
            Self::Lower(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for TextError {}

/// Parse and lower a translation unit without retaining its syntax tree.
pub fn lower_text(src: &str, opts: &LowerOptions) -> Result<Lowered, TextError> {
    // Reserve the extra scan for large inputs. On a diagnostic, use the
    // ordinary reader so that the first parse error still takes precedence
    // over any lowering error, with the original location and context.
    if src.len() >= 1 << 20 && let Some(lowered) = lower::streamed(src, opts) {
        return Ok(lowered);
    }
    let module = parse_module(src).map_err(TextError::Parse)?;
    lower_module(&module, opts).map_err(TextError::Lower)
}
