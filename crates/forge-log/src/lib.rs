//! Synchronous structured logging with per-module [`Filter`] directives.
//! Macros evaluate their arguments only for enabled records.
//!
//! ```
//! use forge_log::{info, Format, Logger};
//!
//! Logger::builder().format(Format::Json).filter("info").writer(std::io::sink()).init()?;
//! let port = 8080;
//! info!("started on port {}", port);
//! info!("request", method = "GET", status = 200u16, latency_ms = 12);
//! # Ok::<_, forge_log::InitError>(())
//! ```
#![forbid(unsafe_code)]

mod filter;
mod format;
mod macros;
mod value;

pub use filter::{Filter, InvalidFilter, Level};
pub use value::{ToValue, Value};

use std::cell::RefCell;
use std::fmt;
use std::io::{self, IsTerminal, Write};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};

static LOGGER: OnceLock<Logger> = OnceLock::new();
static MAX_LEVEL: AtomicU8 = AtomicU8::new(0);

thread_local! {
    static OVERFLOW: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

// A formatter, writer or flush implementation can log recursively. Reject
// the nested operation before trying to re-lock the same sink.
fn with_buffer(f: impl FnOnce(&mut Vec<u8>) -> io::Result<()>) -> io::Result<()> {
    OVERFLOW
        .try_with(|buf| {
            let mut buf = buf
                .try_borrow_mut()
                .map_err(|_| io::ErrorKind::WouldBlock)?;
            f(&mut buf)
        })
        .map_err(|_| io::ErrorKind::WouldBlock)?
}

/// The highest level admitted by the global logger, or None when disabled.
#[inline]
pub fn max_level() -> Option<Level> {
    Level::from_u8(MAX_LEVEL.load(Ordering::Relaxed))
}

/// Test a module path without constructing the message or its fields.
#[inline]
pub fn enabled(level: Level, target: &str) -> bool {
    __logger(level, target).is_some()
}

/// The atomic is just a fast rejection test. OnceLock publishes the logger.
#[doc(hidden)]
#[inline]
pub fn __logger(level: Level, target: &str) -> Option<&'static Logger> {
    if level as u8 > MAX_LEVEL.load(Ordering::Relaxed) {
        return None;
    }
    LOGGER.get().filter(|logger| logger.enabled(level, target))
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Format {
    /// A readable line, colored only when writing directly to a stderr terminal.
    #[default]
    Text,
    /// One UTF-8 JSON object per line, with structured data in `fields`.
    Json,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InitError {
    InvalidFilter,
    AlreadyInitialized,
}

impl fmt::Display for InitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidFilter => InvalidFilter.fmt(f),
            Self::AlreadyInitialized => f.write_str("the global logger is already installed"),
        }
    }
}

impl std::error::Error for InitError {}

/// A logger can be installed once globally, or used independently with [`Logger::log`].
pub struct Logger {
    format: Format,
    filter: Filter,
    writer: format::Sink,
    color: bool,
}

impl Logger {
    pub fn builder() -> Builder {
        Builder::default()
    }

    pub fn enabled(&self, level: Level, target: &str) -> bool {
        self.filter.enabled(level, target)
    }

    /// Write a record directly, applying this logger's filter and propagating I/O errors.
    pub fn log(
        &self,
        level: Level,
        target: &str,
        message: fmt::Arguments<'_>,
        fields: &[(&str, Value<'_>)],
    ) -> io::Result<()> {
        if self.enabled(level, target) {
            self.__write(level, target, message, fields)?;
        }
        Ok(())
    }

    /// Flush a buffered writer.
    pub fn flush(&self) -> io::Result<()> {
        with_buffer(|_| {
            self.writer
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .flush()
        })
    }

    #[doc(hidden)]
    pub fn __write(
        &self,
        level: Level,
        target: &str,
        message: fmt::Arguments<'_>,
        fields: &[(&str, Value<'_>)],
    ) -> io::Result<()> {
        with_buffer(|buf| {
            format::Line::new(buf, &self.writer).record(
                self.format,
                self.color,
                level,
                target,
                message,
                fields,
            )
        })
    }
}

/// Configure output before installing or constructing a logger.
#[derive(Default)]
pub struct Builder {
    format: Format,
    filter: Option<Result<Filter, InvalidFilter>>,
    writer: Option<Box<dyn Write + Send>>,
}

impl Builder {
    pub fn format(mut self, format: Format) -> Self {
        self.format = format;
        self
    }

    /// Override RUST_LOG with explicit directives, e.g. `"info,app::db=debug"`.
    pub fn filter(mut self, directives: impl AsRef<str>) -> Self {
        self.filter = Some(directives.as_ref().parse());
        self
    }

    /// Use a custom sink. ANSI colors are disabled for custom writers.
    pub fn writer(mut self, writer: impl Write + Send + 'static) -> Self {
        self.writer = Some(Box::new(writer));
        self
    }

    /// Build a local logger. Without an explicit filter, read RUST_LOG once
    /// and use info when it is absent or empty. Non-Unicode values are invalid.
    pub fn build(self) -> Result<Logger, InitError> {
        let filter = self
            .filter
            .unwrap_or_else(|| match std::env::var("RUST_LOG") {
                Ok(value) => value.parse(),
                Err(std::env::VarError::NotPresent) => "".parse(),
                Err(std::env::VarError::NotUnicode(_)) => Err(InvalidFilter),
            })
            .map_err(|_| InitError::InvalidFilter)?;
        let color = self.format == Format::Text
            && self.writer.is_none()
            && io::stderr().is_terminal()
            && std::env::var_os("NO_COLOR").is_none();
        let writer = Mutex::new(self.writer.unwrap_or_else(|| Box::new(io::stderr())));
        // Apple targets allocate the pthread mutex on first lock. Keep
        // that allocation in setup, outside the first record.
        #[cfg(target_vendor = "apple")]
        drop(writer.lock().unwrap());
        Ok(Logger {
            format: self.format,
            filter,
            writer,
            color,
        })
    }

    /// Install the process-wide logger. A second call leaves it unchanged.
    pub fn init(self) -> Result<(), InitError> {
        let logger = self.build()?;
        let limit = logger.filter.max_level().map_or(0, |level| level as u8);
        LOGGER
            .set(logger)
            .map_err(|_| InitError::AlreadyInitialized)?;
        MAX_LEVEL.store(limit, Ordering::Relaxed);
        Ok(())
    }
}

/// Install a text logger on stderr, using RUST_LOG or info.
pub fn init() -> Result<(), InitError> {
    Logger::builder().init()
}

/// Flush the global writer, if installed.
pub fn flush() -> io::Result<()> {
    LOGGER.get().map_or(Ok(()), Logger::flush)
}
