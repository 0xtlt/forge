//! deps: clap = { version = "4", features = ["derive"] }
//! deps: anyhow = "1"
//! deps: thiserror = "1"
//! deps: log = "0.4"
//! deps: semver = "1"
//! deps: url = "2"
//! deps: percent-encoding = "2"
//! deps: heck = "0.5"
//! deps: unicode-width = "0.2"
//! deps: unicode-segmentation = "1"
//! deps: textwrap = "0.16"
//! deps: strsim = "0.11"
use anyhow::Context;
use clap::{Parser, Subcommand, ValueEnum};
use heck::{ToKebabCase, ToSnakeCase, ToUpperCamelCase};
use unicode_segmentation::UnicodeSegmentation;

#[derive(Parser, Debug)]
#[command(name = "tool", version = "1.2.3", about = "A test tool")]
struct Cli {
    #[arg(short, long, action = clap::ArgAction::Count)]
    verbose: u8,
    #[arg(long, default_value_t = 4)]
    jobs: usize,
    #[arg(long, value_enum, default_value = "fast")]
    mode: Mode,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(ValueEnum, Clone, Debug)]
enum Mode {
    Fast,
    Small,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    Build {
        #[arg(long)]
        release: bool,
        targets: Vec<String>,
    },
    Clean,
}

#[derive(thiserror::Error, Debug)]
enum AppError {
    #[error("bad number `{0}`")]
    BadNumber(String, #[source] std::num::ParseIntError),
    #[error("out of range: {value} not in {lo}..{hi}")]
    Range { value: i64, lo: i64, hi: i64 },
}

fn parse(s: &str) -> Result<i64, AppError> {
    let v: i64 = s.parse().map_err(|e| AppError::BadNumber(s.to_string(), e))?;
    if !(0..100).contains(&v) {
        return Err(AppError::Range { value: v, lo: 0, hi: 100 });
    }
    Ok(v)
}

fn total(items: &[&str]) -> anyhow::Result<i64> {
    let mut t = 0;
    for (i, s) in items.iter().enumerate() {
        t += parse(s).with_context(|| format!("item {i}"))?;
    }
    anyhow::ensure!(t < 150, "total {t} too large");
    Ok(t)
}

struct Collect(std::sync::Mutex<Vec<String>>);
impl log::Log for Collect {
    fn enabled(&self, m: &log::Metadata) -> bool {
        m.level() <= log::Level::Info
    }
    fn log(&self, r: &log::Record) {
        if self.enabled(r.metadata()) {
            self.0.lock().unwrap().push(format!("[{}] {}", r.level(), r.args()));
        }
    }
    fn flush(&self) {}
}
static LOGGER: Collect = Collect(std::sync::Mutex::new(Vec::new()));

fn main() {
    let cli = Cli::parse_from(["tool", "-vv", "--jobs", "8", "--mode", "small", "build", "--release", "a", "b"]);
    println!("{cli:?}");
    for args in [&["tool", "clean"][..], &["tool", "--jobs", "x", "clean"], &["tool", "frobnicate"], &["tool", "--help"]] {
        match Cli::try_parse_from(args) {
            Ok(c) => println!("ok {:?} {}", c.cmd, c.jobs),
            Err(e) => println!("err {:?}: {}", e.kind(), e.to_string().lines().next().unwrap_or("")),
        }
    }
    for items in [&["1", "2", "3"][..], &["4", "x"], &["5", "500"], &["99", "98"]] {
        match total(items) {
            Ok(t) => println!("total {t}"),
            Err(e) => println!("error: {e:#} / root: {}", e.root_cause()),
        }
    }
    log::set_logger(&LOGGER).unwrap();
    log::set_max_level(log::LevelFilter::Debug);
    log::info!("starting {}", 1);
    log::debug!("hidden");
    log::warn!("careful: {:?}", (1, "two"));
    println!("{:?}", LOGGER.0.lock().unwrap());

    let req = semver::VersionReq::parse(">=1.2.3, <2.0.0").unwrap();
    for v in ["1.2.3", "1.9.0-beta.1", "2.0.0", "1.10.7+build5"] {
        let ver = semver::Version::parse(v).unwrap();
        println!("{v} {} {:?}", req.matches(&ver), ver.cmp(&semver::Version::new(1, 9, 0)));
    }
    let u = url::Url::parse("https://user:pw@example.com:8443/a/b%20c/../d?x=1&y=two%2Fthree#frag").unwrap();
    println!("{} {:?} {:?} {} {:?}", u.scheme(), u.host_str(), u.port(), u.path(), u.fragment());
    println!("{:?}", u.query_pairs().collect::<Vec<_>>());
    println!("{}", u.join("../z/q.html?k=v").unwrap());
    println!("{}", percent_encoding::utf8_percent_encode("a b/ç?&=", percent_encoding::NON_ALPHANUMERIC));
    println!("{}", percent_encoding::percent_decode_str("%E4%BD%A0%E5%A5%BD%20x").decode_utf8().unwrap());
    let name = "someHTTPRequest handler_v2";
    println!("{} {} {}", name.to_snake_case(), name.to_kebab_case(), name.to_upper_camel_case());
    let s = "héllo wörld 你好 e\u{301} 👩‍👩‍👧 ok";
    println!("{} {} {}", unicode_width::UnicodeWidthStr::width(s), s.graphemes(true).count(), s.unicode_words().count());
    println!("{}", textwrap::fill("The quick brown fox jumps over the lazy dog and keeps running through the forest until night.", 28));
    println!("{} {:.4} {}", strsim::levenshtein("kitten", "sitting"), strsim::jaro_winkler("martha", "marhta"), strsim::damerau_levenshtein("ca", "abc"));
}
