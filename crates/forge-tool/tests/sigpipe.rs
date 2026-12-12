//! A reader that goes away first (`forge ... | head`): forge ends like a
//! Unix program, quietly, instead of panicking on the failed write.
#![cfg(unix)]

use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::os::unix::process::ExitStatusExt;
use std::process::{Command, Stdio};

const FORGE: &str = env!("CARGO_BIN_EXE_forge");

/// `SIGPIPE`.
const SIGPIPE: i32 = 13;

#[test]
fn a_closed_reader_ends_forge_without_a_panic() {
    // A socket whose other end is already closed: the first write to it
    // fails, as one to `head` does once it has exited.
    let (stdout, reader) = UnixStream::pair().unwrap();
    drop(reader);
    let out = Command::new(FORGE)
        .arg("--forge-version")
        .stdout(Stdio::from(OwnedFd::from(stdout)))
        .stderr(Stdio::piped())
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!stderr.contains("panicked"), "forge panicked on a closed stdout:\n{stderr}");
    assert_eq!(out.status.signal(), Some(SIGPIPE), "expected death by SIGPIPE, got {:?}", out.status);
}
