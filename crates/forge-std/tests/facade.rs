//! Exercise the public paths without importing an implementation crate.
use forge_std::{str, CompactStr, Deserialize, Serialize, Value};

#[derive(Serialize, Deserialize)]
struct Record {
    label: CompactStr,
}

#[test]
fn shared_types_and_derives_need_no_features() {
    let label: str::CompactStr = "example".into();
    let record = Record { label };
    assert_eq!(record.label.as_str(), "example");
    assert!(Value::Null.is_null());
}

#[cfg(feature = "full")]
#[test]
fn full_exposes_all_eight_modules() {
    use forge_std::hash::{
        blake3, constant_time_eq, hmac_sha256, sha256, Blake3, FastHasher, HashMap, HashSet, Sha256,
    };
    use forge_std::regex::{escape, Captures, Match, Regex, RegexSet};
    use forge_std::time::{
        parse_rfc3339, Date, DateTime, Duration, Instant, SignedDuration, Time, Timestamp,
        UtcOffset,
    };
    use forge_std::{alloc::ForgeAlloc, json, log, toml, yaml};

    let _allocator = ForgeAlloc::new();
    let row: Record = toml::from_str("label = 'build.7'").unwrap();
    let row: Record = yaml::from_str(&yaml::to_string(&row).unwrap()).unwrap();
    let text = json::to_string(&row).unwrap();
    let label = row.label.as_str();
    assert_eq!(
        json::from_str::<Value>(&text).unwrap()["label"].as_str(),
        Some(label)
    );

    let re = Regex::new(&escape(label)).unwrap();
    let captures: Captures<'_> = re.captures(&text).unwrap();
    let hit: Match<'_> = captures.get(0).unwrap();
    assert_eq!(hit.as_str(), label);
    assert!(RegexSet::new(["build", "deploy"]).unwrap().is_match(label));

    let bytes = text.as_bytes();
    let mut map = HashMap::default();
    map.insert(label, sha256(bytes));
    assert_eq!(map[label], Sha256::new().update(bytes).finalize());
    let mut seen = HashSet::default();
    assert!(seen.insert(label));
    let _hasher = FastHasher::new();
    assert_eq!(blake3(bytes), Blake3::new().update(bytes).finalize());
    let tag = hmac_sha256(b"example", bytes);
    assert!(constant_time_eq(tag.as_bytes(), tag.as_bytes()));

    let start = Instant::now();
    let epoch = DateTime::new(
        Date::new(1970, 1, 1).unwrap(),
        Time::from_hms(0, 0, 0).unwrap(),
        UtcOffset::UTC,
    );
    assert_eq!(epoch, parse_rfc3339("1970-01-01T00:00:00Z").unwrap());
    assert_eq!(epoch.to_timestamp(), Timestamp::UNIX_EPOCH);
    assert_eq!(
        Timestamp::UNIX_EPOCH.checked_add(SignedDuration::from_secs(1)),
        Some(Timestamp::from_unix_secs(1))
    );
    let elapsed: Duration = start.elapsed();
    let logger = log::Logger::builder()
        .format(log::Format::Json)
        .filter("info")
        .writer(std::io::sink())
        .build()
        .unwrap();
    logger
        .log(
            log::Level::Info,
            "app",
            format_args!("{label}: {elapsed:?}"),
            &[],
        )
        .unwrap();
}
