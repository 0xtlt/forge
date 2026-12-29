use forge_log::{Filter, InitError, Level, Logger};
use std::process::Command;

#[test]
fn levels_and_overrides_follow_longest_prefix() {
    use Level::*;
    for (name, level) in [
        ("error", Error),
        ("WARN", Warn),
        ("Info", Info),
        ("deBug", Debug),
        ("TRACE", Trace),
    ] {
        let filter: Filter = name.parse().unwrap();
        assert_eq!(filter.max_level(), Some(level));
        for candidate in [Error, Warn, Info, Debug, Trace] {
            assert_eq!(filter.enabled(candidate, "app"), candidate <= level);
        }
    }

    let spec = "info, my_crate::noisy=warn, my_crate=debug, my_crate::noisy::io=off, other=trace";
    let filter: Filter = spec.parse().unwrap();
    assert_eq!(filter.max_level(), Some(Trace));
    for (target, max) in [
        ("foreign", Some(Info)),
        ("my_crate", Some(Debug)),
        ("my_crate_extra", Some(Debug)),
        ("my_crate::noisy::db", Some(Warn)),
        ("my_crate::noisy::io", None),
        ("other::inner", Some(Trace)),
    ] {
        for level in [Error, Warn, Info, Debug, Trace] {
            assert_eq!(
                filter.enabled(level, target),
                Some(level) <= max,
                "{target} {level}"
            );
        }
    }
}

#[test]
fn bare_targets_and_duplicate_directives() {
    use Level::*;
    let filter: Filter = "my_crate=debug,my_crate::noisy=warn".parse().unwrap();
    assert!(!filter.enabled(Error, "other"));
    assert!(filter.enabled(Debug, "my_crate::module"));
    assert!(!filter.enabled(Info, "my_crate::noisy"));
    let filter: Filter = " trace, app=trace,app = info , off, ,, ".parse().unwrap();
    assert_eq!(filter.max_level(), Some(Info));
    assert!(!filter.enabled(Error, "other"));
    assert!(filter.enabled(Info, "app"));
    assert_eq!("off".parse::<Filter>().unwrap().max_level(), None);
    assert_eq!(" , ".parse::<Filter>().unwrap().max_level(), Some(Info));
    for spec in ["app", "app="] {
        let filter: Filter = spec.parse().unwrap();
        assert!(filter.enabled(Trace, "app::nested"));
        assert!(!filter.enabled(Error, "elsewhere"));
    }
    for spec in [
        "=info",
        "a=unknown",
        "a=debug=info",
        "a b=trace",
        "a=info/b",
    ] {
        assert!(spec.parse::<Filter>().is_err());
        assert_eq!(
            Logger::builder().filter(spec).build().err(),
            Some(InitError::InvalidFilter)
        );
    }
}

#[test]
fn rust_log_environment_and_explicit_override() {
    // Set the environment in a fresh process, without racing parallel tests.
    if std::env::var_os("FORGE_LOG_FILTER_TEST").is_none() {
        let status = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "rust_log_environment_and_explicit_override"])
            .env("FORGE_LOG_FILTER_TEST", "1")
            .env("RUST_LOG", "error,app=debug,app::io=off")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let logger = Logger::builder().build().unwrap();
    assert!(logger.enabled(Level::Debug, "app::http"));
    assert!(!logger.enabled(Level::Error, "app::io"));
    assert!(!logger.enabled(Level::Info, "other"));
    let logger = Logger::builder().filter("trace").build().unwrap();
    assert!(logger.enabled(Level::Trace, "app::io"));
}

#[cfg(unix)]
#[test]
fn non_unicode_rust_log_requires_an_explicit_filter() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    let invalid = OsStr::from_bytes(b"off,app=\xff");
    if std::env::var_os("RUST_LOG").as_deref() != Some(invalid) {
        let status = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "non_unicode_rust_log_requires_an_explicit_filter",
            ])
            .env("RUST_LOG", invalid)
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    assert_eq!(
        Logger::builder().build().err(),
        Some(InitError::InvalidFilter)
    );
    let logger = Logger::builder().filter("off").build().unwrap();
    assert!(!logger.enabled(Level::Info, "app"));
}
