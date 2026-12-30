use forge_log::{
    debug, enabled, error, flush, info, max_level, trace, warn, Format, InitError, Level, Logger,
    Value,
};
use std::io::{self, Write};
use std::sync::{Arc, Mutex};

#[derive(Clone, Default)]
struct Capture(Arc<Mutex<Vec<u8>>>);
impl Write for Capture {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Capture {
    fn text(&self) -> String {
        String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
    }
}

// Check the timestamp, when enabled, and compare the rest byte for byte.
fn body(line: &str) -> &str {
    #[cfg(feature = "time")]
    {
        let (timestamp, rest) = line
            .strip_prefix("{\"timestamp\":\"")
            .unwrap()
            .split_once("\",")
            .unwrap();
        assert!(timestamp.ends_with('Z'));
        forge_time::Timestamp::parse_rfc3339(timestamp).unwrap();
        rest
    }
    #[cfg(not(feature = "time"))]
    {
        line.strip_prefix('{').unwrap()
    }
}

mod quiet {
    pub fn hidden(counter: &mut usize) {
        forge_log::debug!(
            "ignored",
            value = {
                *counter += 1;
                *counter
            }
        );
        forge_log::info!("ignored {}", {
            *counter += 1;
            *counter
        });
    }
}

#[test]
fn global_macros_are_lazy_and_preserve_json_types() {
    assert_eq!(max_level(), None);
    let mut counter = 0;
    error!("uninitialized {}", {
        counter += 1;
        counter
    });
    assert_eq!(counter, 0);
    let capture = Capture::default();
    Logger::builder()
        .format(Format::Json)
        .filter("debug,records::quiet=warn")
        .writer(capture.clone())
        .init()
        .unwrap();
    assert_eq!(
        Logger::builder().filter("off").init(),
        Err(InitError::AlreadyInitialized)
    );
    assert_eq!(max_level(), Some(Level::Debug));
    assert!(enabled(Level::Debug, module_path!()));
    assert!(!enabled(Level::Info, "records::quiet"));
    trace!(
        "disabled",
        count = {
            counter += 1;
            counter
        }
    );
    quiet::hidden(&mut counter);
    assert_eq!(counter, 0);

    let port = 8080;
    info!("started on port {}", port);
    info!("request", method = "GET", status = 200u16, latency_ms = 12,);
    warn!("unicode \u{1f680} {}", "\"\n\\",);
    debug!(
        "number types",
        flag = true,
        signed = -12i16,
        big = u128::MAX,
        x = 1.25f32,
        y = 2.5f64,
        missing = None::<u8>,
        infinite = f64::INFINITY,
        nan = f32::NAN
    );
    let s = String::from("a\\b\t\n\"");
    error!(
        "failed",
        text = s,
        c = '\r',
        opt = Some("x"),
        user = format_args!("a{port}\""),
        count = {
            counter += 1;
            counter
        }
    );
    assert_eq!(counter, 1);
    assert!(!s.is_empty());
    flush().unwrap();

    let data = capture.text();
    let lines: Vec<_> = data.lines().map(body).collect();
    assert_eq!(lines, [
        r#""level":"INFO","target":"records","message":"started on port 8080"}"#,
        r#""level":"INFO","target":"records","message":"request","fields":{"method":"GET","status":200,"latency_ms":12}}"#,
        "\"level\":\"WARN\",\"target\":\"records\",\"message\":\"unicode \u{1f680} \\\"\\n\\\\\"}",
        r#""level":"DEBUG","target":"records","message":"number types","fields":{"flag":true,"signed":-12,"big":340282366920938463463374607431768211455,"x":1.25,"y":2.5,"missing":null,"infinite":null,"nan":null}}"#,
        r#""level":"ERROR","target":"records","message":"failed","fields":{"text":"a\\b\t\n\"","c":"\r","opt":"x","user":"a8080\"","count":1}}"#,
    ]);
    assert!(data.ends_with('\n'));
    assert!(!data.contains('\x1b'));
}

#[test]
fn all_ascii_controls_quotes_backslashes_and_unicode() {
    let capture = Capture::default();
    let logger = Logger::builder()
        .format(Format::Json)
        .filter("trace")
        .writer(capture.clone())
        .build()
        .unwrap();
    let controls: String = (0u8..32).map(char::from).collect();
    let text = format!("{controls}\"\\\u{03bb}\u{1f4a1}");
    logger
        .log(
            Level::Info,
            "t\"\n",
            format_args!("{text}"),
            &[("k\\\t", Value::Str(&text))],
        )
        .unwrap();
    let expected = concat!(
        r#"\u0000\u0001\u0002\u0003\u0004\u0005\u0006\u0007\b\t\n\u000b\f\r\u000e\u000f"#,
        r#"\u0010\u0011\u0012\u0013\u0014\u0015\u0016\u0017\u0018\u0019\u001a\u001b\u001c\u001d\u001e\u001f"#,
        "\\\"\\\\\u{03bb}\u{1f4a1}"
    );
    let data = capture.text();
    assert_eq!(data.lines().count(), 1);
    assert_eq!(
        body(data.trim_end()),
        format!(
            r#""level":"INFO","target":"t\"\n","message":"{expected}","fields":{{"k\\\t":"{expected}"}}}}"#
        )
    );
}

#[test]
fn concurrent_records_larger_than_the_buffer_remain_whole() {
    let capture = Capture::default();
    let logger = Logger::builder()
        .format(Format::Json)
        .filter("info")
        .writer(capture.clone())
        .build()
        .unwrap();
    let message = "\u{1f680}".repeat(900);
    std::thread::scope(|scope| {
        for worker in 0..4 {
            let logger = &logger;
            let message = &message;
            scope.spawn(move || {
                for n in 0..128 {
                    logger
                        .log(
                            Level::Info,
                            "thread",
                            format_args!("{worker}/{n}"),
                            &[("text", Value::Str(message))],
                        )
                        .unwrap();
                }
            });
        }
    });
    let text = capture.text();
    let mut actual: Vec<_> = text.lines().map(body).collect();
    let mut expected = Vec::new();
    for worker in 0..4 {
        for n in 0..128 {
            expected.push(format!(r#""level":"INFO","target":"thread","message":"{worker}/{n}","fields":{{"text":"{message}"}}}}"#));
        }
    }
    actual.sort_unstable();
    expected.sort_unstable();
    assert_eq!(actual.len(), 512);
    assert!(actual.iter().zip(&expected).all(|(a, b)| a == b));
}

#[test]
fn text_is_one_line_and_custom_writers_have_no_ansi() {
    let capture = Capture::default();
    let logger = Logger::builder()
        .filter("warn")
        .writer(capture.clone())
        .build()
        .unwrap();
    logger
        .log(Level::Info, "cli", format_args!("hidden"), &[])
        .unwrap();
    logger
        .log(
            Level::Warn,
            "cli",
            format_args!("retry\nnow"),
            &[("path", Value::Str("a b"))],
        )
        .unwrap();
    logger.flush().unwrap();
    let text = capture.text();
    assert!(!text.contains('\x1b'));
    assert_eq!(text.lines().count(), 1);
    assert!(text.ends_with("WARN cli: retry\\nnow path=\"a b\"\n"));
}

#[test]
fn io_errors_propagate_for_short_and_long_records() {
    struct Broken;
    impl Write for Broken {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::ErrorKind::BrokenPipe.into())
        }
        fn flush(&mut self) -> io::Result<()> {
            Err(io::ErrorKind::BrokenPipe.into())
        }
    }
    let logger = Logger::builder()
        .filter("info")
        .writer(Broken)
        .build()
        .unwrap();
    for n in [1, 2000] {
        let text = "x".repeat(n);
        let err = logger
            .log(Level::Info, "app", format_args!("{text}"), &[])
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::BrokenPipe);
    }
    assert_eq!(
        logger.flush().unwrap_err().kind(),
        io::ErrorKind::BrokenPipe
    );
}

#[test]
fn user_formatters_run_before_the_writer_lock() {
    use std::{fmt, sync::mpsc, thread, time::Duration};

    const TIMEOUT: Duration = Duration::from_secs(10);
    struct Guarded {
        application: Arc<Mutex<()>>,
        entered: mpsc::Sender<()>,
    }
    impl fmt::Display for Guarded {
        fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
            self.entered.send(()).unwrap();
            let _guard = self.application.lock().unwrap();
            out.write_str("guarded")
        }
    }
    impl fmt::Debug for Guarded {
        fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
            fmt::Display::fmt(self, out)
        }
    }

    for format in [Format::Json, Format::Text] {
        let capture = Capture::default();
        let logger = Arc::new(
            Logger::builder()
                .format(format)
                .filter("info")
                .writer(capture.clone())
                .build()
                .unwrap(),
        );
        let application = Arc::new(Mutex::new(()));
        let (locked, ready) = mpsc::channel();
        let (entered, formatting) = mpsc::channel();
        let (done, completed) = mpsc::channel();
        let short = {
            let logger = logger.clone();
            let application = application.clone();
            let done = done.clone();
            thread::spawn(move || {
                let _guard = application.lock().unwrap();
                locked.send(()).unwrap();
                formatting.recv_timeout(TIMEOUT).unwrap();
                logger
                    .log(Level::Info, "t", format_args!("short"), &[])
                    .unwrap();
                done.send(()).unwrap();
            })
        };
        ready.recv_timeout(TIMEOUT).unwrap();
        let long = thread::spawn(move || {
            let value = Guarded {
                application,
                entered,
            };
            let prefix = "x".repeat(2048);
            match format {
                Format::Json => logger.log(
                    Level::Info,
                    "t",
                    format_args!("{prefix}"),
                    &[("field", Value::Display(&value))],
                ),
                Format::Text => {
                    logger.log(Level::Info, "t", format_args!("{prefix}{value:?}"), &[])
                }
            }
            .unwrap();
            done.send(()).unwrap();
        });
        // Do not join either thread until both have finished logging. With
        // the old lock order this timeout fails instead of hanging the suite.
        for _ in 0..2 {
            completed.recv_timeout(TIMEOUT).expect("logging deadlocked");
        }
        short.join().unwrap();
        long.join().unwrap();
        let output = capture.text();
        let lines: Vec<_> = output.lines().collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("short"));
        assert!(lines[1].contains("guarded"));
        assert!(lines[1].contains(&"x".repeat(2048)));
    }
}

#[test]
fn failed_formatting_never_writes_a_partial_line() {
    struct Fails;
    impl std::fmt::Display for Fails {
        fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            Err(std::fmt::Error)
        }
    }
    let capture = Capture::default();
    let logger = Logger::builder()
        .writer(capture.clone())
        .filter("info")
        .build()
        .unwrap();
    let text = "x".repeat(2048);
    assert!(logger
        .log(Level::Info, "t", format_args!("{text}{Fails}"), &[])
        .is_err());
    assert!(capture.text().is_empty());
    logger
        .log(Level::Info, "t", format_args!("ok"), &[])
        .unwrap();
    assert!(capture.text().ends_with("INFO t: ok\n"));
}
