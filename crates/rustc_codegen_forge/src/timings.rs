//! `forge timings` (`FORGE_TIMINGS_LOG=<file>`): the backend's phases of
//! this crate, one tab-separated line each, appended to the file (see
//! `forge-tool/src/timings.rs` for the format).

use std::io::Write;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

/// The crate being compiled, and when its code generation started (µs).
static BACKEND: Mutex<Option<(String, u64)>> = Mutex::new(None);

fn log_path() -> Option<std::ffi::OsString> {
    std::env::var_os("FORGE_TIMINGS_LOG").filter(|v| !v.is_empty())
}

pub(crate) fn now_us() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_micros() as u64)
}

fn append(fields: &[&str]) {
    let Some(path) = log_path() else { return };
    let line = fields.iter().map(|f| f.replace(['\t', '\n'], " ")).collect::<Vec<_>>().join("\t") + "\n";
    if let Ok(mut f) = std::fs::File::options().append(true).create(true).open(path) {
        let _ = f.write_all(line.as_bytes());
    }
}

/// `codegen_crate` begins: the frontend (parsing to MIR) is done.
pub(crate) fn backend_started(krate: &str) {
    if log_path().is_some()
        && let Ok(mut b) = BACKEND.lock()
    {
        *b = Some((krate.to_string(), now_us()));
    }
}

/// `join_codegen` is done: every codegen unit is an object file.
pub(crate) fn backend_done() {
    let Some((krate, start)) = BACKEND.lock().ok().and_then(|b| b.clone()) else { return };
    let end = now_us();
    append(&["phase", &krate, "backend", &start.to_string(), &end.to_string()]);
    let (opt, codegen) = crate::backend::phase_times();
    for (name, d) in [("opt", opt), ("codegen", codegen)] {
        if !d.is_zero() {
            append(&["work", &krate, name, &d.as_micros().to_string(), &end.to_string()]);
        }
    }
}

/// The link of `krate` ran from `start` until now.
pub(crate) fn linked(krate: &str, start: u64) {
    append(&["phase", krate, "link", &start.to_string(), &now_us().to_string()]);
}

pub(crate) fn enabled() -> bool {
    log_path().is_some()
}
