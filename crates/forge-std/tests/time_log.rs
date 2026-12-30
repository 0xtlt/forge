#[cfg(feature = "time")]
#[test]
fn utc_instant_through_the_facade() {
    use forge_std::time::{parse_rfc3339, Timestamp};
    let instant = parse_rfc3339("1970-01-01T01:00:00+01:00")
        .unwrap()
        .to_timestamp();
    assert_eq!(instant, Timestamp::UNIX_EPOCH);
}

#[cfg(feature = "log")]
#[test]
fn timestamped_records_through_the_facade() {
    use forge_std::log::{self, debug, error, info, trace, warn, Format, Level, Logger};
    use std::io::{self, Write};
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Default)]
    struct Capture(Arc<Mutex<Vec<u8>>>);
    impl Write for Capture {
        fn write(&mut self, data: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(data);
            Ok(data.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let capture = Capture::default();
    Logger::builder()
        .format(Format::Json)
        .filter("trace")
        .writer(capture.clone())
        .init()
        .unwrap();
    let controls: String = (0u8..32).map(char::from).collect();
    log::info!("quoted \"message\" with a backslash {}", "\\",);
    log::info!(
        "request",
        method = "GET",
        status = 200u16,
        text = controls,
        symbol = '\u{1f680}'
    );
    assert!(log::enabled(Level::Trace, module_path!()));
    forge_std::log::info!("qualified");
    info!("imported");
    warn!("warning");
    error!("error");
    debug!("debug");
    trace!("trace");
    let data = String::from_utf8(capture.0.lock().unwrap().clone()).unwrap();
    let lines: Vec<_> = data.lines().collect();
    assert_eq!(lines.len(), 8);
    for (line, level) in lines[2..]
        .iter()
        .zip(["INFO", "INFO", "WARN", "ERROR", "DEBUG", "TRACE"])
    {
        assert!(line.contains(&format!(r#""level":"{level}""#)), "{line}");
    }
    assert!(data
        .lines()
        .all(|line| line.starts_with("{\"timestamp\":\"")));
    #[cfg(feature = "json")]
    {
        use forge_std::json::{self, Value};
        let mut lines = data
            .lines()
            .map(|line| json::from_str::<Value>(line).unwrap());
        let first = lines.next().unwrap();
        assert_eq!(
            first["message"].as_str(),
            Some("quoted \"message\" with a backslash \\")
        );
        let second = lines.next().unwrap();
        assert_eq!(second["fields"]["status"].as_u64(), Some(200));
        assert_eq!(second["fields"]["text"].as_str(), Some(controls.as_str()));
        assert_eq!(second["fields"]["symbol"].as_str(), Some("\u{1f680}"));
        #[cfg(feature = "time")]
        forge_std::time::Timestamp::parse_rfc3339(second["timestamp"].as_str().unwrap()).unwrap();
    }
}
