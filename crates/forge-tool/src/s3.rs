//! Native S3-compatible remote build cache (L2 store).
//!
//! Uses Apache Arrow's [`object_store`] (`aws` feature, `rustls` TLS backed by
//! `aws-lc-rs`) and statically linked `zstd` over a lazily initialized `tokio`
//! runtime so there is zero startup or runtime overhead when S3 remote caching
//! is not configured and no system `curl` or `openssl-sys` runtime dependency.
//!
//! Bucket layout (under optional `<prefix>/`):
//! - Unit manifests: `<prefix>/v2/units/<aa>/<unit_key>.json.zst`
//! - Content-addressed blobs: `<prefix>/v2/blobs/<aa>/<blob_blake3>.zst`

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::{self, Write as _};
use std::fs;
use std::io::{self, Read, Write as _};
use std::net::Ipv6Addr;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use futures_util::StreamExt;
use object_store::aws::{AmazonS3, AmazonS3Builder, AmazonS3ConfigKey};
use object_store::path::Path as ObjectPath;
use object_store::{BackoffConfig, ClientOptions, ObjectStore, ObjectStoreExt, PutPayload, RetryConfig};
use serde_json::{Value, json};

use crate::store::{self, Manifest, Output};

/// Default request stall timeout for S3 operations (seconds).
pub const DEFAULT_TIMEOUT_SECS: u64 = 30;
/// Upper bound for configured S3 request timeout (seconds).
pub const MAX_TIMEOUT_SECS: u64 = 600;
/// Minimum assumed transfer throughput (256 KiB/s) used to compute size-aware
/// total operation timeout budgets on top of `timeout_secs`.
const MIN_TRANSFER_BYTES_PER_SEC: u64 = 256 * 1024;
/// Default AWS region when neither config nor environment specifies one.
pub const DEFAULT_REGION: &str = "us-east-1";
/// Zstandard compression level used for remote unit manifests and blobs.
pub const ZSTD_LEVEL: i32 = 3;
/// Maximum Zstandard decoder window log for remote unit manifests (`2^23` = 8 MiB).
pub const MAX_MANIFEST_ZSTD_WINDOW_LOG: u32 = 23;
/// Maximum Zstandard decoder window log for remote blobs (`2^25` = 32 MiB;
/// standard zstd level 3 uses a window log <= 23 while bounding decoder RAM).
pub const MAX_BLOB_ZSTD_WINDOW_LOG: u32 = 25;

/// Hard upper bound on decompressed unit manifest JSON size (8 MiB).
pub const MAX_MANIFEST_DECOMPRESSED: usize = 8 << 20;
/// Hard upper bound on compressed unit manifest download size (16 MiB).
pub const MAX_MANIFEST_COMPRESSED: u64 = 16 << 20;
/// Hard upper bound on decompressed blob size (512 MiB).
pub const MAX_BLOB_DECOMPRESSED: usize = 512 << 20;
/// Hard upper bound on compressed blob download size (520 MiB).
pub const MAX_BLOB_COMPRESSED: u64 = 520 << 20;

/// Compressed payload size above which uploads switch to S3 multipart upload.
const MULTIPART_THRESHOLD: usize = 16 << 20;
/// Part size for S3 multipart uploads (8 MiB, above S3's 5 MiB minimum).
const MULTIPART_CHUNK_SIZE: usize = 8 << 20;

/// Schema identifier embedded in remote v2 unit manifest JSON payloads.
const REMOTE_MANIFEST_SCHEMA: &str = "forge-unit-manifest";
/// Version number embedded in remote v2 unit manifest JSON payloads.
const REMOTE_MANIFEST_VERSION: u64 = 2;

/// Keys that must never appear in `$FORGE_HOME/config.toml` under `[store.s3]`.
const FORBIDDEN_SECRET_KEYS: &[&str] = &[
    "access_key_id",
    "secret_access_key",
    "session_token",
    "aws_access_key_id",
    "aws_secret_access_key",
    "aws_session_token",
    "access_key",
    "secret_key",
    "token",
    "credentials",
];

/// Persistent `[store.s3]` configuration stored in `$FORGE_HOME/config.toml`.
///
/// Credentials are intentionally excluded from this struct and are rejected if
/// present in `config.toml`; supply them via environment variables or the
/// standard AWS credential chain.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct S3StoreConfig {
    pub bucket: Option<String>,
    pub region: Option<String>,
    pub endpoint: Option<String>,
    pub prefix: Option<String>,
    pub path_style: Option<bool>,
    pub read_only: Option<bool>,
    pub allow_http: Option<bool>,
    pub timeout_secs: Option<u64>,
}

impl S3StoreConfig {
    pub fn is_empty(&self) -> bool {
        self.bucket.is_none()
            && self.region.is_none()
            && self.endpoint.is_none()
            && self.prefix.is_none()
            && self.path_style.is_none()
            && self.read_only.is_none()
            && self.allow_http.is_none()
            && self.timeout_secs.is_none()
    }

    pub fn parse_table(table: &dyn toml_edit::TableLike) -> Result<S3StoreConfig, String> {
        let mut cfg = S3StoreConfig::default();
        for (key, item) in table.iter() {
            if FORBIDDEN_SECRET_KEYS.iter().any(|k| key.eq_ignore_ascii_case(k)) {
                return Err(format!(
                    "`store.s3.{key}` is not allowed in config.toml; pass credentials via FORGE_STORE_S3_ACCESS_KEY_ID/FORGE_STORE_S3_SECRET_ACCESS_KEY (or the standard AWS credential chain)"
                ));
            }
            match key {
                "bucket" => {
                    let s = item.as_str().ok_or("`store.s3.bucket` must be a string")?;
                    let trimmed = s.trim();
                    if !trimmed.is_empty() {
                        validate_bucket_name(trimmed)?;
                        cfg.bucket = Some(trimmed.to_string());
                    }
                }
                "region" => {
                    let s = item.as_str().ok_or("`store.s3.region` must be a string")?;
                    let trimmed = s.trim();
                    if !trimmed.is_empty() {
                        validate_region(trimmed)?;
                        cfg.region = Some(trimmed.to_string());
                    }
                }
                "endpoint" => {
                    let s = item.as_str().ok_or("`store.s3.endpoint` must be a string")?;
                    let trimmed = s.trim();
                    if !trimmed.is_empty() {
                        parse_endpoint(trimmed, true)?;
                        cfg.endpoint = Some(trimmed.to_string());
                    }
                }
                "prefix" => {
                    let s = item.as_str().ok_or("`store.s3.prefix` must be a string")?;
                    let normalized = normalize_prefix(s)?;
                    if !normalized.is_empty() {
                        cfg.prefix = Some(normalized);
                    }
                }
                "path_style" => {
                    let b = item.as_bool().ok_or("`store.s3.path_style` must be a boolean")?;
                    cfg.path_style = Some(b);
                }
                "read_only" => {
                    let b = item.as_bool().ok_or("`store.s3.read_only` must be a boolean")?;
                    cfg.read_only = Some(b);
                }
                "allow_http" => {
                    let b = item.as_bool().ok_or("`store.s3.allow_http` must be a boolean")?;
                    cfg.allow_http = Some(b);
                }
                "timeout_secs" => {
                    let n = item.as_integer().and_then(|v| u64::try_from(v).ok());
                    match n {
                        Some(secs) if (1..=MAX_TIMEOUT_SECS).contains(&secs) => cfg.timeout_secs = Some(secs),
                        _ => {
                            return Err(format!(
                                "`store.s3.timeout_secs` must be an integer between 1 and {MAX_TIMEOUT_SECS}"
                            ));
                        }
                    }
                }
                other => {
                    return Err(format!("unknown key `store.s3.{other}` in config.toml"));
                }
            }
        }
        Ok(cfg)
    }

    pub fn write_toml(&self, out: &mut String, escape: impl Fn(&str) -> String) {
        if self.is_empty() {
            return;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str("[store.s3]\n");
        if let Some(bucket) = &self.bucket {
            let _ = writeln!(out, "bucket = {}", escape(bucket));
        }
        if let Some(region) = &self.region {
            let _ = writeln!(out, "region = {}", escape(region));
        }
        if let Some(endpoint) = &self.endpoint {
            let _ = writeln!(out, "endpoint = {}", escape(endpoint));
        }
        if let Some(prefix) = &self.prefix {
            let _ = writeln!(out, "prefix = {}", escape(prefix));
        }
        if let Some(path_style) = self.path_style {
            let _ = writeln!(out, "path_style = {path_style}");
        }
        if let Some(read_only) = self.read_only {
            let _ = writeln!(out, "read_only = {read_only}");
        }
        if let Some(allow_http) = self.allow_http {
            let _ = writeln!(out, "allow_http = {allow_http}");
        }
        if let Some(timeout_secs) = self.timeout_secs {
            let _ = writeln!(out, "timeout_secs = {timeout_secs}");
        }
    }
}

/// Source of resolved S3 credentials (for non-secret diagnostics).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CredentialSource {
    ForgeEnv,
    AwsEnv,
    AwsSharedFile,
    AwsWebIdentity,
    AwsContainer,
    AwsImds,
}

impl CredentialSource {
    pub fn label(self) -> &'static str {
        match self {
            CredentialSource::ForgeEnv => "FORGE_STORE_S3_*",
            CredentialSource::AwsEnv => "AWS_*",
            CredentialSource::AwsSharedFile => "~/.aws/credentials",
            CredentialSource::AwsWebIdentity => "AWS WebIdentity OIDC",
            CredentialSource::AwsContainer => "AWS container credentials",
            CredentialSource::AwsImds => "AWS EC2 IMDS",
        }
    }
}

/// Resolved static S3 credentials. Custom [`fmt::Debug`] redacts all secret material.
#[derive(Clone, PartialEq, Eq)]
pub struct S3Credentials {
    pub access_key_id: String,
    pub secret_access_key: String,
    pub session_token: Option<String>,
    pub source: CredentialSource,
}

impl fmt::Debug for S3Credentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("S3Credentials")
            .field("access_key_id", &"[REDACTED]")
            .field("secret_access_key", &"[REDACTED]")
            .field("session_token", &self.session_token.as_ref().map(|_| "[REDACTED]"))
            .field("source", &self.source)
            .finish()
    }
}

/// Authentication strategy resolved for the S3 client.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum S3Auth {
    /// Static access key / secret key (+ optional STS session token).
    Static(S3Credentials),
    /// Ambient AWS credential provider resolved by `object_store` (WebIdentity
    /// OIDC, ECS/EKS container credentials, or EC2 IMDSv2).
    Ambient(CredentialSource),
    /// Unsigned public-read requests (`with_skip_signature(true)`).
    Anonymous,
}

impl S3Auth {
    pub fn has_credentials(&self) -> bool {
        !matches!(self, S3Auth::Anonymous)
    }

    pub fn describe(&self) -> String {
        match self {
            S3Auth::Static(c) if c.session_token.is_some() => {
                format!("yes ({}, with session token)", c.source.label())
            }
            S3Auth::Static(c) => format!("yes ({})", c.source.label()),
            S3Auth::Ambient(src) => format!("yes ({})", src.label()),
            S3Auth::Anonymous => "no (unsigned / public-read)".to_string(),
        }
    }
}

/// Parsed custom endpoint URL.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedEndpoint {
    pub is_https: bool,
    pub host: String,
    pub port: Option<u16>,
    /// Normalized base path: either `""` or starting with `/` and not ending with `/`.
    pub base_path: String,
}

impl ParsedEndpoint {
    fn scheme(&self) -> &'static str {
        if self.is_https { "https" } else { "http" }
    }

    fn authority(&self) -> String {
        match (self.is_https, self.port) {
            (true, Some(443)) | (false, Some(80)) | (_, None) => self.host.clone(),
            (_, Some(port)) => format!("{}:{port}", self.host),
        }
    }
}

/// Fully resolved runtime S3 cache settings.
#[derive(Clone, Debug)]
pub struct ResolvedS3Config {
    pub bucket: String,
    pub region: String,
    pub endpoint: Option<ParsedEndpoint>,
    pub endpoint_raw: Option<String>,
    /// Normalized prefix without leading/trailing `/`, or `None`.
    pub prefix: Option<String>,
    pub path_style: bool,
    /// Explicitly configured `read_only` (writes are also disabled when anonymous).
    pub read_only_configured: bool,
    pub timeout_secs: u64,
    pub auth: S3Auth,
}

impl ResolvedS3Config {
    /// Effective read-only mode: `true` if explicitly configured OR anonymous.
    pub fn is_read_only(&self) -> bool {
        self.read_only_configured || !self.auth.has_credentials()
    }

    pub fn has_credentials(&self) -> bool {
        self.auth.has_credentials()
    }

    pub fn display_uri(&self) -> String {
        match &self.prefix {
            Some(p) => format!("s3://{}/{p}", self.bucket),
            None => format!("s3://{}", self.bucket),
        }
    }

    pub fn unit_object_key(&self, unit_key: &str) -> String {
        let shard = unit_key.get(..2).unwrap_or("00");
        self.prefixed_key(&format!("v2/units/{shard}/{unit_key}.json.zst"))
    }

    pub fn blob_object_key(&self, blob_sha: &str) -> String {
        let shard = blob_sha.get(..2).unwrap_or("00");
        self.prefixed_key(&format!("v2/blobs/{shard}/{blob_sha}.zst"))
    }

    pub fn prefixed_key(&self, rel: &str) -> String {
        match &self.prefix {
            Some(p) if !p.is_empty() => format!("{p}/{rel}"),
            _ => rel.to_string(),
        }
    }

    /// Computes the endpoint URL passed to [`AmazonS3Builder::with_endpoint`],
    /// if a custom endpoint is configured.
    ///
    /// For custom endpoints with `path_style == false`, `object_store` expects
    /// the bucket subdomain to be part of the endpoint host itself.
    pub(crate) fn effective_endpoint(&self) -> Option<String> {
        let ep = self.endpoint.as_ref()?;
        if self.path_style {
            Some(format!("{}://{}{}", ep.scheme(), ep.authority(), ep.base_path))
        } else {
            Some(format!(
                "{}://{}.{}{}",
                ep.scheme(),
                self.bucket,
                ep.authority(),
                ep.base_path
            ))
        }
    }

    /// Whether plain HTTP transport is permitted for this resolved endpoint
    /// (already validated by [`parse_endpoint`] to be loopback or explicit `allow_http`).
    pub(crate) fn allow_http_transport(&self) -> bool {
        self.endpoint.as_ref().is_some_and(|ep| !ep.is_https)
    }
}

/// Validates an S3 bucket name (3..=63 chars, lowercase ASCII alphanumeric, `-`, `.`).
pub fn validate_bucket_name(bucket: &str) -> Result<(), String> {
    let bytes = bucket.as_bytes();
    if !(3..=63).contains(&bytes.len()) {
        return Err(format!("invalid S3 bucket name `{bucket}`: length must be 3..=63"));
    }
    let is_alnum = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit();
    if !is_alnum(bytes[0]) || !is_alnum(bytes[bytes.len() - 1]) {
        return Err(format!(
            "invalid S3 bucket name `{bucket}`: must start and end with a lowercase letter or digit"
        ));
    }
    if !bytes.iter().all(|&b| is_alnum(b) || b == b'-' || b == b'.') || bucket.contains("..") {
        return Err(format!(
            "invalid S3 bucket name `{bucket}`: only lowercase letters, digits, `-`, and `.` are allowed (no `..`)"
        ));
    }
    Ok(())
}

/// Validates an S3 region string (e.g. `us-east-1`, `eu-central-1`, `auto`).
pub fn validate_region(region: &str) -> Result<(), String> {
    if region.is_empty()
        || region.len() > 64
        || !region.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return Err(format!("invalid S3 region `{region}`"));
    }
    Ok(())
}

/// Normalizes an optional key prefix by stripping leading/trailing `/`.
pub fn normalize_prefix(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim().trim_matches('/');
    if trimmed.is_empty() {
        return Ok(String::new());
    }
    if trimmed.contains('\\')
        || trimmed.contains("//")
        || trimmed.contains(['?', '#', '\0'])
        || trimmed.bytes().any(|b| b < 0x20 || b == 0x7f)
    {
        return Err(format!("invalid S3 prefix `{raw}`"));
    }
    for seg in trimmed.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(format!("invalid S3 prefix `{raw}`: dot segments are not allowed"));
        }
    }
    Ok(trimmed.to_string())
}

fn is_loopback_host(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" {
        return true;
    }
    if let Some(inner) = host.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        return inner.parse::<Ipv6Addr>().is_ok_and(|ip| ip.is_loopback());
    }
    false
}

/// Parses and validates a custom S3 endpoint URL.
///
/// `http://` is permitted only for loopback hosts (`localhost`, `127.0.0.1`,
/// `[::1]`) or when `allow_http` is `true`.
pub fn parse_endpoint(raw: &str, allow_http: bool) -> Result<ParsedEndpoint, String> {
    let raw = raw.trim();
    if raw.is_empty() || raw.bytes().any(|b| b <= 0x20 || b == 0x7f) {
        return Err(format!("invalid S3 endpoint `{raw}`: whitespace and control characters are not allowed"));
    }
    if raw.contains(['?', '#']) {
        return Err(format!("invalid S3 endpoint `{raw}`: query and fragment are not allowed"));
    }
    let (is_https, rest) = if let Some(r) = raw.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = raw.strip_prefix("http://") {
        (false, r)
    } else {
        return Err(format!("invalid S3 endpoint `{raw}`: must start with https:// or http://"));
    };
    let (authority, raw_path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    if authority.is_empty() || authority.contains('@') {
        return Err(format!("invalid S3 endpoint `{raw}`: missing host or disallowed userinfo"));
    }
    let (host, port) = if let Some(rest_v6) = authority.strip_prefix('[') {
        let Some(end) = rest_v6.find(']') else {
            return Err(format!("invalid S3 endpoint `{raw}`: unclosed IPv6 literal"));
        };
        let v6_inner = &rest_v6[..end];
        if v6_inner.parse::<Ipv6Addr>().is_err() {
            return Err(format!("invalid S3 endpoint `{raw}`: invalid IPv6 literal `[{v6_inner}]`"));
        }
        let host = &authority[..end + 2];
        let after = &rest_v6[end + 1..];
        let port = if after.is_empty() {
            None
        } else if let Some(p) = after.strip_prefix(':') {
            let n: u16 = p.parse().map_err(|_| format!("invalid port in S3 endpoint `{raw}`"))?;
            if n == 0 {
                return Err(format!("invalid port 0 in S3 endpoint `{raw}`"));
            }
            Some(n)
        } else {
            return Err(format!("invalid S3 endpoint `{raw}`: unexpected trailing characters in host"));
        };
        (host.to_string(), port)
    } else if let Some((h, p)) = authority.rsplit_once(':') {
        let n: u16 = p.parse().map_err(|_| format!("invalid port in S3 endpoint `{raw}`"))?;
        if n == 0 || h.is_empty() || h.contains(':') {
            return Err(format!("invalid S3 endpoint `{raw}`"));
        }
        (h.to_string(), Some(n))
    } else {
        (authority.to_string(), None)
    };
    if host.is_empty()
        || (!host.starts_with('[') && !host.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.')))
    {
        return Err(format!("invalid host `{host}` in S3 endpoint `{raw}`"));
    }
    if !is_https && !allow_http && !is_loopback_host(&host) {
        return Err(format!(
            "S3 endpoint `{raw}` uses plain HTTP; use https:// or set `allow_http = true` (`FORGE_STORE_S3_ALLOW_HTTP=1`)"
        ));
    }
    let trimmed_path = raw_path.trim_end_matches('/');
    if trimmed_path.contains("//")
        || trimmed_path.contains('\\')
        || trimmed_path.split('/').any(|s| s == "." || s == "..")
    {
        return Err(format!("invalid path in S3 endpoint `{raw}`"));
    }
    Ok(ParsedEndpoint {
        is_https,
        host,
        port,
        base_path: trimmed_path.to_string(),
    })
}

fn parse_env_bool(name: &str, raw: &str) -> Result<bool, String> {
    let v = raw.trim();
    if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes") || v.eq_ignore_ascii_case("on") {
        Ok(true)
    } else if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("no") || v.eq_ignore_ascii_case("off") {
        Ok(false)
    } else {
        Err(format!("invalid boolean `{raw}` for {name} (expected 1/0 or true/false)"))
    }
}

fn is_offline_with_env(env: &impl Fn(&str) -> Option<String>) -> bool {
    for key in ["FORGE_OFFLINE", "__FORGE_OFFLINE", "CARGO_NET_OFFLINE"] {
        if let Some(val) = env(key).map(|v| v.trim().to_string()).filter(|v| !v.is_empty()) {
            if key == "FORGE_OFFLINE" {
                if !matches!(val.to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off") {
                    return true;
                }
            } else if parse_env_bool(key, &val).unwrap_or(false) {
                return true;
            }
        }
    }
    false
}

/// Returns `true` when `FORGE_OFFLINE`, `--offline`/`--frozen` (`__FORGE_OFFLINE`),
/// or `CARGO_NET_OFFLINE` disables S3 remote cache access.
pub fn is_offline() -> bool {
    is_offline_with_env(&|k| std::env::var(k).ok())
}

/// Parses an AWS shared credentials INI file (`~/.aws/credentials`) for `profile`.
fn load_aws_shared_credentials(path: &Path, profile: &str) -> Option<S3Credentials> {
    const MAX_CREDS_FILE_BYTES: u64 = 256 << 10;
    let md = fs::metadata(path).ok()?;
    if !md.is_file() || md.len() > MAX_CREDS_FILE_BYTES {
        return None;
    }
    let text = fs::read_to_string(path).ok()?;
    let mut in_section = false;
    let mut access_key_id: Option<String> = None;
    let mut secret_access_key: Option<String> = None;
    let mut session_token: Option<String> = None;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if let Some(section) = line.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            in_section = section.trim() == profile;
            continue;
        }
        if !in_section {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else { continue };
        let key = k.trim();
        let val = v.trim();
        if val.is_empty() {
            continue;
        }
        if key.eq_ignore_ascii_case("aws_access_key_id") {
            access_key_id = Some(val.to_string());
        } else if key.eq_ignore_ascii_case("aws_secret_access_key") {
            secret_access_key = Some(val.to_string());
        } else if key.eq_ignore_ascii_case("aws_session_token") {
            session_token = Some(val.to_string());
        }
    }

    match (access_key_id, secret_access_key) {
        (Some(ak), Some(sk)) => Some(S3Credentials {
            access_key_id: ak,
            secret_access_key: sk,
            session_token,
            source: CredentialSource::AwsSharedFile,
        }),
        _ => None,
    }
}

/// Resolves the active S3 configuration from optional `[store.s3]` config and an
/// environment lookup function. Returns `Ok(None)` when S3 is not configured
/// (no bucket in config or env) or when offline mode is active (`FORGE_OFFLINE`,
/// `--offline`/`--frozen`, or `CARGO_NET_OFFLINE`).
pub fn resolve_config_with_env(
    file_cfg: Option<&S3StoreConfig>,
    env: impl Fn(&str) -> Option<String>,
) -> Result<Option<ResolvedS3Config>, String> {
    let nonempty = |k: &str| env(k).map(|v| v.trim().to_string()).filter(|v| !v.is_empty());

    if is_offline_with_env(&env) {
        return Ok(None);
    }

    let bucket = match nonempty("FORGE_STORE_S3_BUCKET").or_else(|| file_cfg.and_then(|c| c.bucket.clone())) {
        Some(b) => {
            validate_bucket_name(&b)?;
            b
        }
        None => return Ok(None),
    };

    let region = nonempty("FORGE_STORE_S3_REGION")
        .or_else(|| file_cfg.and_then(|c| c.region.clone()))
        .or_else(|| nonempty("AWS_REGION"))
        .or_else(|| nonempty("AWS_DEFAULT_REGION"))
        .unwrap_or_else(|| DEFAULT_REGION.to_string());
    validate_region(&region)?;

    let allow_http = match nonempty("FORGE_STORE_S3_ALLOW_HTTP") {
        Some(v) => parse_env_bool("FORGE_STORE_S3_ALLOW_HTTP", &v)?,
        None => file_cfg.and_then(|c| c.allow_http).unwrap_or(false),
    };

    let endpoint_raw = nonempty("FORGE_STORE_S3_ENDPOINT").or_else(|| file_cfg.and_then(|c| c.endpoint.clone()));
    let endpoint = match &endpoint_raw {
        Some(ep) => Some(parse_endpoint(ep, allow_http)?),
        None => None,
    };

    let prefix = match nonempty("FORGE_STORE_S3_PREFIX") {
        Some(p) => {
            let n = normalize_prefix(&p)?;
            (!n.is_empty()).then_some(n)
        }
        None => match file_cfg.and_then(|c| c.prefix.as_deref()) {
            Some(p) => {
                let n = normalize_prefix(p)?;
                (!n.is_empty()).then_some(n)
            }
            None => None,
        },
    };

    let path_style = match nonempty("FORGE_STORE_S3_PATH_STYLE") {
        Some(v) => parse_env_bool("FORGE_STORE_S3_PATH_STYLE", &v)?,
        None => file_cfg.and_then(|c| c.path_style).unwrap_or(endpoint.is_some()),
    } || (endpoint.is_none() && bucket.contains('.'));

    let read_only_configured = match nonempty("FORGE_STORE_S3_READ_ONLY") {
        Some(v) => parse_env_bool("FORGE_STORE_S3_READ_ONLY", &v)?,
        None => file_cfg.and_then(|c| c.read_only).unwrap_or(false),
    };

    let timeout_secs = match nonempty("FORGE_STORE_S3_TIMEOUT_SECS") {
        Some(v) => match v.parse::<u64>() {
            Ok(secs) if (1..=MAX_TIMEOUT_SECS).contains(&secs) => secs,
            _ => {
                return Err(format!(
                    "invalid FORGE_STORE_S3_TIMEOUT_SECS `{v}`: expected integer between 1 and {MAX_TIMEOUT_SECS}"
                ));
            }
        },
        None => match file_cfg.and_then(|c| c.timeout_secs) {
            Some(secs) if (1..=MAX_TIMEOUT_SECS).contains(&secs) => secs,
            Some(secs) => {
                return Err(format!(
                    "invalid `store.s3.timeout_secs` `{secs}`: expected integer between 1 and {MAX_TIMEOUT_SECS}"
                ));
            }
            None => DEFAULT_TIMEOUT_SECS,
        },
    };

    // Resolve credentials with strict isolation: FORGE_STORE_S3_* keys take
    // precedence and NEVER inherit an unrelated AWS_SESSION_TOKEN.
    let forge_ak = nonempty("FORGE_STORE_S3_ACCESS_KEY_ID");
    let forge_sk = nonempty("FORGE_STORE_S3_SECRET_ACCESS_KEY");
    let forge_st = nonempty("FORGE_STORE_S3_SESSION_TOKEN");
    let skip_sig = nonempty("AWS_SKIP_SIGNATURE")
        .is_some_and(|v| parse_env_bool("AWS_SKIP_SIGNATURE", &v).unwrap_or(false));

    let auth = if forge_ak.is_some() || forge_sk.is_some() {
        match (forge_ak, forge_sk) {
            (Some(ak), Some(sk)) => S3Auth::Static(S3Credentials {
                access_key_id: ak,
                secret_access_key: sk,
                session_token: forge_st,
                source: CredentialSource::ForgeEnv,
            }),
            (Some(_), None) => {
                return Err("FORGE_STORE_S3_ACCESS_KEY_ID is set without FORGE_STORE_S3_SECRET_ACCESS_KEY".into());
            }
            (None, Some(_)) => {
                return Err("FORGE_STORE_S3_SECRET_ACCESS_KEY is set without FORGE_STORE_S3_ACCESS_KEY_ID".into());
            }
            (None, None) => unreachable!(),
        }
    } else if skip_sig {
        S3Auth::Anonymous
    } else {
        let aws_ak = nonempty("AWS_ACCESS_KEY_ID");
        let aws_sk = nonempty("AWS_SECRET_ACCESS_KEY");
        let aws_st = nonempty("AWS_SESSION_TOKEN");
        if aws_ak.is_some() || aws_sk.is_some() {
            match (aws_ak, aws_sk) {
                (Some(ak), Some(sk)) => S3Auth::Static(S3Credentials {
                    access_key_id: ak,
                    secret_access_key: sk,
                    session_token: aws_st,
                    source: CredentialSource::AwsEnv,
                }),
                (Some(_), None) => {
                    return Err("AWS_ACCESS_KEY_ID is set without AWS_SECRET_ACCESS_KEY".into());
                }
                (None, Some(_)) => {
                    return Err("AWS_SECRET_ACCESS_KEY is set without AWS_ACCESS_KEY_ID".into());
                }
                (None, None) => unreachable!(),
            }
        } else if nonempty("AWS_WEB_IDENTITY_TOKEN_FILE").is_some() && nonempty("AWS_ROLE_ARN").is_some() {
            S3Auth::Ambient(CredentialSource::AwsWebIdentity)
        } else if nonempty("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI").is_some()
            || (nonempty("AWS_CONTAINER_CREDENTIALS_FULL_URI").is_some()
                && nonempty("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE").is_some())
        {
            S3Auth::Ambient(CredentialSource::AwsContainer)
        } else {
            let shared_path = nonempty("AWS_SHARED_CREDENTIALS_FILE")
                .map(PathBuf::from)
                .or_else(|| {
                    let home = if cfg!(windows) {
                        nonempty("USERPROFILE").or_else(|| nonempty("HOME"))
                    } else {
                        nonempty("HOME")
                    };
                    home.map(|h| PathBuf::from(h).join(".aws").join("credentials"))
                });
            let profile = nonempty("AWS_PROFILE")
                .or_else(|| nonempty("AWS_DEFAULT_PROFILE"))
                .unwrap_or_else(|| "default".to_string());
            if let Some(creds) = shared_path.as_deref().and_then(|p| load_aws_shared_credentials(p, &profile)) {
                S3Auth::Static(creds)
            } else {
                let imds_disabled = nonempty("AWS_EC2_METADATA_DISABLED")
                    .and_then(|v| parse_env_bool("AWS_EC2_METADATA_DISABLED", &v).ok());
                let imds_requested = imds_disabled == Some(false)
                    || nonempty("AWS_METADATA_ENDPOINT").is_some()
                    || nonempty("AWS_EXECUTION_ENV").is_some();
                if imds_requested && imds_disabled != Some(true) {
                    S3Auth::Ambient(CredentialSource::AwsImds)
                } else {
                    S3Auth::Anonymous
                }
            }
        }
    };

    Ok(Some(ResolvedS3Config {
        bucket,
        region,
        endpoint,
        endpoint_raw,
        prefix,
        path_style,
        read_only_configured,
        timeout_secs,
        auth,
    }))
}

/// Resolves the active S3 configuration from `$FORGE_HOME/config.toml` and an
/// environment lookup function.
///
/// Unrelated `[store]` config failures, untrusted permissions, or relative
/// `FORGE_HOME` values do NOT produce false S3 errors when `[store.s3]` is not
/// defined and `FORGE_STORE_S3_BUCKET` is unset.
pub fn resolve_active_config_with_env(
    home: &Path,
    env: impl Fn(&str) -> Option<String>,
) -> Result<Option<ResolvedS3Config>, String> {
    let file_cfg = store::load_trusted_s3_config(home)?;
    resolve_config_with_env(file_cfg.as_ref(), env)
}

/// Resolves the active S3 configuration from `$FORGE_HOME/config.toml` and the
/// current process environment.
pub fn resolve_active_config(home: &Path) -> Result<Option<ResolvedS3Config>, String> {
    resolve_active_config_with_env(home, |k| std::env::var(k).ok())
}

// ---------------------------------------------------------------------------
// Size-capped Zstandard (level 3) & Remote Unit Manifest JSON
// ---------------------------------------------------------------------------

/// Compresses `data` with Zstandard at level [`ZSTD_LEVEL`] (3).
pub fn compress_zstd(data: &[u8]) -> Result<Vec<u8>, String> {
    zstd::bulk::compress(data, ZSTD_LEVEL).map_err(|e| format!("failed to zstd-compress payload: {e}"))
}

/// Decompresses a Zstandard frame via a streaming decoder while enforcing
/// `max_uncompressed` bytes and `window_log_max` (prevents OOM / zip bombs on
/// untrusted remote data).
pub fn decompress_zstd_capped(
    compressed: &[u8],
    max_uncompressed: usize,
    window_log_max: u32,
) -> Result<Vec<u8>, String> {
    if compressed.is_empty() {
        return Err("empty zstd payload".into());
    }
    let mut decoder = zstd::stream::read::Decoder::with_buffer(compressed)
        .map_err(|e| format!("corrupt zstd payload: {e}"))?;
    decoder
        .window_log_max(window_log_max)
        .map_err(|e| format!("failed to configure zstd window_log_max: {e}"))?;
    let limit = (max_uncompressed as u64).saturating_add(1);
    let mut out = Vec::new();
    decoder
        .take(limit)
        .read_to_end(&mut out)
        .map_err(|e| format!("corrupt zstd payload: {e}"))?;
    if out.len() > max_uncompressed {
        return Err(format!(
            "zstd uncompressed size exceeds cap ({max_uncompressed} bytes)"
        ));
    }
    Ok(out)
}

/// Failure when streaming a remote blob to local disk, separating S3/integrity
/// errors from local filesystem I/O failures.
#[derive(Debug)]
pub enum BlobWriteError {
    S3(S3Error),
    LocalIo,
}

/// Decompresses a Zstandard frame via a streaming decoder directly into
/// `writer` in 64 KiB chunks while enforcing `max_uncompressed` bytes and
/// `window_log_max`, returning `(uncompressed_bytes, blake3_hex_digest)`.
fn decompress_zstd_to_writer(
    compressed: &[u8],
    max_uncompressed: usize,
    window_log_max: u32,
    writer: &mut impl io::Write,
) -> Result<(u64, String), BlobWriteError> {
    if compressed.is_empty() {
        return Err(BlobWriteError::S3(S3Error::Integrity("empty zstd payload".into())));
    }
    let mut decoder = zstd::stream::read::Decoder::with_buffer(compressed)
        .map_err(|e| BlobWriteError::S3(S3Error::Integrity(format!("corrupt zstd payload: {e}"))))?;
    decoder
        .window_log_max(window_log_max)
        .map_err(|e| BlobWriteError::S3(S3Error::Integrity(format!("failed to configure zstd window_log_max: {e}"))))?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total: u64 = 0;
    let max_u64 = max_uncompressed as u64;
    loop {
        let n = decoder
            .read(&mut buf)
            .map_err(|e| BlobWriteError::S3(S3Error::Integrity(format!("corrupt zstd payload: {e}"))))?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if total > max_u64 {
            return Err(BlobWriteError::S3(S3Error::Integrity(format!(
                "zstd uncompressed size exceeds cap ({max_uncompressed} bytes)"
            ))));
        }
        hasher.update(&buf[..n]);
        writer.write_all(&buf[..n]).map_err(|_| BlobWriteError::LocalIo)?;
    }
    writer.flush().map_err(|_| BlobWriteError::LocalIo)?;
    Ok((total, hasher.finalize().to_hex().to_string()))
}

/// Returns whether `rel` is a safe relative path for a unit output or dep-info
/// file: non-empty, no NUL bytes, no backslashes, no leading `/`, no `.` or
/// `..` components.
fn valid_safe_rel_path(rel: &str) -> bool {
    if rel.is_empty() || rel.contains('\0') || rel.contains('\\') || rel.starts_with('/') {
        return false;
    }
    let mut any = false;
    for comp in Path::new(rel).components() {
        if !matches!(comp, Component::Normal(_)) {
            return false;
        }
        any = true;
    }
    any
}

/// Encodes `(k2, manifest)` into the remote v2 unit manifest JSON format.
pub fn encode_manifest_json(k2: &str, m: &Manifest) -> Result<Vec<u8>, String> {
    if !store::valid_blob_id(k2) {
        return Err("invalid k2 digest".into());
    }
    let inputs: Vec<Value> = m.inputs.iter().map(|(p, sha)| json!([p, sha])).collect();
    let env: Vec<Value> = m
        .env
        .iter()
        .map(|(k, v)| match v {
            Some(val) => json!([k, val]),
            None => json!([k, Value::Null]),
        })
        .collect();
    let outputs: Vec<Value> = m
        .outputs
        .iter()
        .map(|o| {
            json!({
                "rel": o.rel,
                "sha": o.sha,
                "size": o.size,
                "exec": o.exec,
            })
        })
        .collect();
    let depinfo = match &m.depinfo {
        Some((name, sha)) => json!([name, sha]),
        None => Value::Null,
    };
    let doc = json!({
        "schema": REMOTE_MANIFEST_SCHEMA,
        "version": REMOTE_MANIFEST_VERSION,
        "k2": k2,
        "crate_name": m.crate_name,
        "created": m.created,
        "compile_ms": m.compile_ms,
        "inputs": inputs,
        "env": env,
        "outputs": outputs,
        "depinfo": depinfo,
        "stderr": m.stderr,
        "stdout": m.stdout,
    });
    serde_json::to_vec(&doc).map_err(|e| format!("failed to encode unit manifest JSON: {e}"))
}

/// Decodes and strictly validates a remote v2 unit manifest JSON payload.
pub fn decode_manifest_json(bytes: &[u8]) -> Result<(String, Manifest), String> {
    let val: Value = serde_json::from_slice(bytes).map_err(|e| format!("invalid unit manifest JSON: {e}"))?;
    let obj = val.as_object().ok_or("unit manifest JSON must be an object")?;

    const ALLOWED_KEYS: &[&str] = &[
        "schema",
        "version",
        "k2",
        "crate_name",
        "created",
        "compile_ms",
        "inputs",
        "env",
        "outputs",
        "depinfo",
        "stderr",
        "stdout",
    ];
    for k in obj.keys() {
        if !ALLOWED_KEYS.contains(&k.as_str()) {
            return Err(format!("unexpected field `{k}` in unit manifest JSON"));
        }
    }

    let schema = obj.get("schema").and_then(Value::as_str).ok_or("missing `schema`")?;
    if schema != REMOTE_MANIFEST_SCHEMA {
        return Err(format!("unsupported unit manifest schema `{schema}`"));
    }
    let version = obj.get("version").and_then(Value::as_u64).ok_or("missing `version`")?;
    if version != REMOTE_MANIFEST_VERSION {
        return Err(format!("unsupported unit manifest version `{version}`"));
    }
    let k2 = obj.get("k2").and_then(Value::as_str).ok_or("missing `k2`")?;
    if !store::valid_blob_id(k2) {
        return Err("invalid `k2` BLAKE3 digest in unit manifest".into());
    }
    let crate_name = obj.get("crate_name").and_then(Value::as_str).ok_or("missing `crate_name`")?;
    if crate_name.is_empty() || crate_name.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err("invalid `crate_name` in unit manifest".into());
    }
    let created = obj.get("created").and_then(Value::as_u64).ok_or("missing `created`")?;
    let compile_ms = obj.get("compile_ms").and_then(Value::as_u64).ok_or("missing `compile_ms`")?;

    let raw_inputs = obj.get("inputs").and_then(Value::as_array).ok_or("missing `inputs`")?;
    let mut inputs = Vec::with_capacity(raw_inputs.len());
    for entry in raw_inputs {
        let pair = entry.as_array().filter(|a| a.len() == 2).ok_or("invalid `inputs` entry")?;
        let path = pair[0].as_str().ok_or("invalid input path")?;
        let sha = pair[1].as_str().ok_or("invalid input sha")?;
        if path.is_empty() || path.contains('\0') || !store::valid_blob_id(sha) {
            return Err("invalid input path or BLAKE3 digest in unit manifest".into());
        }
        inputs.push((path.to_string(), sha.to_string()));
    }

    let raw_env = obj.get("env").and_then(Value::as_array).ok_or("missing `env`")?;
    let mut env = Vec::with_capacity(raw_env.len());
    for entry in raw_env {
        let pair = entry.as_array().filter(|a| a.len() == 2).ok_or("invalid `env` entry")?;
        let name = pair[0].as_str().ok_or("invalid env name")?;
        if name.is_empty() || name.contains('\0') {
            return Err("invalid env variable name in unit manifest".into());
        }
        let val = match &pair[1] {
            Value::Null => None,
            Value::String(s) if !s.contains('\0') => Some(s.clone()),
            _ => return Err("invalid env variable value in unit manifest".into()),
        };
        env.push((name.to_string(), val));
    }

    let raw_outputs = obj.get("outputs").and_then(Value::as_array).ok_or("missing `outputs`")?;
    let mut outputs = Vec::with_capacity(raw_outputs.len());
    let mut seen_rel = HashSet::with_capacity(raw_outputs.len());
    for entry in raw_outputs {
        let o = entry.as_object().ok_or("invalid output entry")?;
        let rel = o.get("rel").and_then(Value::as_str).ok_or("missing output `rel`")?;
        let sha = o.get("sha").and_then(Value::as_str).ok_or("missing output `sha`")?;
        let size = o.get("size").and_then(Value::as_u64).ok_or("missing output `size`")?;
        let exec = o.get("exec").and_then(Value::as_bool).ok_or("missing output `exec`")?;
        if !valid_safe_rel_path(rel) {
            return Err(format!("unsafe output path `{rel}` in unit manifest"));
        }
        if !seen_rel.insert(rel) {
            return Err(format!("duplicate output path `{rel}` in unit manifest"));
        }
        if !store::valid_blob_id(sha) {
            return Err("invalid output BLAKE3 digest in unit manifest".into());
        }
        if size > MAX_BLOB_DECOMPRESSED as u64 {
            return Err(format!("output `{rel}` size ({size}) exceeds maximum allowed blob size"));
        }
        outputs.push(Output {
            rel: rel.to_string(),
            sha: sha.to_string(),
            size,
            exec,
        });
    }

    let validate_replay_field = |field: &str, r: &str, allow_empty: bool| -> Result<(), String> {
        if allow_empty && r.is_empty() {
            return Ok(());
        }
        if !store::valid_replay(r) {
            return Err(format!("invalid `{field}` replay reference in unit manifest"));
        }
        if let Some((sha, hex)) = store::inline_parts(r) {
            store::decode_inline(sha, hex)
                .map_err(|e| format!("corrupt inline `{field}` replay in unit manifest: {e}"))?;
        }
        Ok(())
    };

    let depinfo = match obj.get("depinfo") {
        Some(Value::Null) | None => None,
        Some(Value::Array(pair)) if pair.len() == 2 => {
            let name = pair[0].as_str().ok_or("invalid depinfo filename")?;
            let sha = pair[1].as_str().ok_or("invalid depinfo reference")?;
            if !valid_safe_rel_path(name) {
                return Err(format!("unsafe depinfo filename `{name}` in unit manifest"));
            }
            validate_replay_field("depinfo", sha, false)?;
            Some((name.to_string(), sha.to_string()))
        }
        _ => return Err("invalid `depinfo` in unit manifest".into()),
    };

    let stderr = obj.get("stderr").and_then(Value::as_str).ok_or("missing `stderr`")?;
    validate_replay_field("stderr", stderr, false)?;

    let stdout = obj.get("stdout").and_then(Value::as_str).ok_or("missing `stdout`")?;
    validate_replay_field("stdout", stdout, true)?;

    let manifest = Manifest {
        crate_name: crate_name.to_string(),
        created,
        compile_ms,
        inputs,
        env,
        outputs,
        depinfo,
        stderr: stderr.to_string(),
        stdout: stdout.to_string(),
        final_link: false,
    };
    Ok((k2.to_string(), manifest))
}

/// Collects every unique non-inline blob `(sha, expected_size)` referenced by `m`.
pub fn manifest_referenced_blobs(m: &Manifest) -> Vec<(String, Option<u64>)> {
    let mut map: BTreeMap<String, Option<u64>> = BTreeMap::new();
    for o in &m.outputs {
        map.insert(o.sha.clone(), Some(o.size));
    }
    if let Some((_, ref r)) = m.depinfo
        && store::valid_blob_id(r)
    {
        map.entry(r.clone()).or_insert(None);
    }
    if store::valid_blob_id(&m.stderr) {
        map.entry(m.stderr.clone()).or_insert(None);
    }
    if store::valid_blob_id(&m.stdout) {
        map.entry(m.stdout.clone()).or_insert(None);
    }
    map.into_iter().collect()
}

// ---------------------------------------------------------------------------
// ObjectStore Client (lazy Tokio current-thread runtime + AmazonS3)
// ---------------------------------------------------------------------------

/// Classification of an S3 failure so callers know whether to trip the
/// per-build circuit breaker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum S3Error {
    /// Network, DNS, TLS, timeout, auth (401/403), or 5xx error.
    /// Trips the per-build circuit breaker so remaining crates fail open fast.
    TransportOrRemote(String),
    /// Data integrity / schema / size-cap failure on a specific object.
    /// Rejects that entry without disabling S3 for unrelated healthy crates.
    Integrity(String),
}

impl S3Error {
    pub fn should_trip_breaker(&self) -> bool {
        matches!(self, S3Error::TransportOrRemote(_))
    }

    pub fn message(&self) -> &str {
        match self {
            S3Error::TransportOrRemote(m) | S3Error::Integrity(m) => m,
        }
    }
}

impl fmt::Display for S3Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

/// Lazily initialized single-threaded Tokio runtime shared across S3 calls in
/// this process. Never constructed when S3 is not active.
fn s3_runtime() -> Result<&'static tokio::runtime::Runtime, S3Error> {
    static RUNTIME: OnceLock<Result<tokio::runtime::Runtime, String>> = OnceLock::new();
    match RUNTIME.get_or_init(|| {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| format!("failed to initialize async runtime for S3: {e}"))
    }) {
        Ok(rt) => Ok(rt),
        Err(e) => Err(S3Error::TransportOrRemote(e.clone())),
    }
}

/// Extracts a short `<Code>...</Code>` hint from an S3 XML error body, if any.
fn extract_s3_error_code(text: &str) -> Option<String> {
    let start = text.find("<Code>")? + "<Code>".len();
    let end = text[start..].find("</Code>")?;
    let code = text[start..start + end].trim();
    (!code.is_empty() && code.len() <= 64 && code.bytes().all(|b| b.is_ascii_graphic())).then(|| code.to_string())
}

/// Extracts an HTTP status code from an [`object_store::Error`], if present.
fn extract_http_status(err: &object_store::Error) -> Option<u16> {
    match err {
        object_store::Error::NotFound { .. } => return Some(404),
        object_store::Error::PermissionDenied { .. } => return Some(403),
        object_store::Error::Unauthenticated { .. } => return Some(401),
        object_store::Error::NotModified { .. } => return Some(304),
        object_store::Error::Precondition { .. } => return Some(412),
        object_store::Error::AlreadyExists { .. } => return Some(409),
        _ => {}
    }
    let msg = err.to_string();
    let after = msg.split("status code: ").nth(1)?;
    after.get(..3)?.parse::<u16>().ok()
}

fn format_object_store_error(method: &str, err: object_store::Error) -> S3Error {
    let msg = err.to_string();
    if let Some(status) = extract_http_status(&err) {
        let hint = if status == 403 && matches!(method, "HEAD" | "GET" | "LIST") {
            "; check credentials and ensure s3:ListBucket is granted so missing keys return 404"
        } else {
            ""
        };
        let detail = match extract_s3_error_code(&msg) {
            Some(code) => format!("S3 {method} failed with HTTP {status} ({code}{hint})"),
            None if !hint.is_empty() => format!("S3 {method} failed with HTTP {status} ({})", &hint[2..]),
            None => format!("S3 {method} failed with HTTP {status}"),
        };
        S3Error::TransportOrRemote(detail)
    } else {
        S3Error::TransportOrRemote(format!("S3 {method} failed: {msg}"))
    }
}

/// Ambient AWS environment keys forwarded to `AmazonS3Builder` when using OIDC,
/// container credentials, or EC2 IMDS (intentionally excludes endpoint/allow_http
/// overrides so Forge's validated `[store.s3]` settings stay authoritative).
const AWS_AMBIENT_CREDENTIAL_KEYS: &[(&str, AmazonS3ConfigKey)] = &[
    ("AWS_WEB_IDENTITY_TOKEN_FILE", AmazonS3ConfigKey::WebIdentityTokenFile),
    ("AWS_ROLE_ARN", AmazonS3ConfigKey::RoleArn),
    ("AWS_ROLE_SESSION_NAME", AmazonS3ConfigKey::RoleSessionName),
    ("AWS_ENDPOINT_URL_STS", AmazonS3ConfigKey::StsEndpoint),
    ("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", AmazonS3ConfigKey::ContainerCredentialsRelativeUri),
    ("AWS_CONTAINER_CREDENTIALS_FULL_URI", AmazonS3ConfigKey::ContainerCredentialsFullUri),
    ("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE", AmazonS3ConfigKey::ContainerAuthorizationTokenFile),
    ("AWS_METADATA_ENDPOINT", AmazonS3ConfigKey::MetadataEndpoint),
    ("AWS_IMDSV1_FALLBACK", AmazonS3ConfigKey::ImdsV1Fallback),
    ("AWS_REQUEST_PAYER", AmazonS3ConfigKey::RequestPayer),
];

fn build_amazon_s3(cfg: &ResolvedS3Config) -> Result<AmazonS3, String> {
    let connect_timeout = Duration::from_secs(cfg.timeout_secs.clamp(1, 15));
    let stall_timeout = Duration::from_secs(cfg.timeout_secs);

    let client_options = ClientOptions::new()
        .with_allow_http(cfg.allow_http_transport())
        .with_connect_timeout(connect_timeout)
        .with_read_timeout(stall_timeout)
        .with_timeout_disabled()
        .with_http2_keep_alive_interval(Duration::from_secs(30))
        .with_http2_keep_alive_timeout(Duration::from_secs(10))
        .with_default_content_type("application/octet-stream");

    let retry_config = RetryConfig {
        backoff: BackoffConfig {
            init_backoff: Duration::from_millis(100),
            max_backoff: Duration::from_secs(2),
            base: 2.0,
        },
        max_retries: 2,
        retry_timeout: Duration::from_secs(cfg.timeout_secs.min(10)),
    };

    let mut builder = AmazonS3Builder::new()
        .with_bucket_name(&cfg.bucket)
        .with_region(&cfg.region)
        .with_virtual_hosted_style_request(!cfg.path_style)
        .with_client_options(client_options)
        .with_retry(retry_config);

    if let Some(ep) = cfg.effective_endpoint() {
        builder = builder.with_endpoint(ep);
    }

    match &cfg.auth {
        S3Auth::Static(creds) => {
            builder = builder
                .with_access_key_id(&creds.access_key_id)
                .with_secret_access_key(&creds.secret_access_key);
            if let Some(tok) = &creds.session_token {
                builder = builder.with_token(tok);
            }
        }
        S3Auth::Ambient(_) => {
            for &(env_name, key) in AWS_AMBIENT_CREDENTIAL_KEYS {
                if let Ok(val) = std::env::var(env_name)
                    && !val.trim().is_empty()
                {
                    builder = builder.with_config(key, val);
                }
            }
        }
        S3Auth::Anonymous => {
            builder = builder.with_skip_signature(true);
        }
    }

    builder
        .build()
        .map_err(|e| format!("failed to construct S3 client: {e}"))
}

/// Computes the total wall-clock timeout budget for an S3 operation carrying
/// `expected_bytes`: base `timeout_secs` plus 1 second per 256 KiB of payload.
///
/// Paired with the HTTP client's per-chunk `read_timeout` (`timeout_secs`),
/// this prevents slow-drip responses from hanging indefinitely while granting
/// large blobs proportional transfer time on slower uplinks.
pub(crate) fn operation_timeout(timeout_secs: u64, expected_bytes: u64) -> Duration {
    Duration::from_secs(timeout_secs.saturating_add(expected_bytes / MIN_TRANSFER_BYTES_PER_SEC))
}

/// Native S3-compatible remote cache client backed by [`object_store::aws::AmazonS3`].
#[derive(Debug)]
pub struct S3Client {
    config: ResolvedS3Config,
    store: OnceLock<Result<AmazonS3, String>>,
}

impl S3Client {
    pub fn new(config: ResolvedS3Config) -> Self {
        Self {
            config,
            store: OnceLock::new(),
        }
    }

    fn store(&self) -> Result<&AmazonS3, S3Error> {
        match self.store.get_or_init(|| build_amazon_s3(&self.config)) {
            Ok(s) => Ok(s),
            Err(e) => Err(S3Error::TransportOrRemote(e.clone())),
        }
    }

    pub fn is_read_only(&self) -> bool {
        self.config.is_read_only()
    }

    pub fn has_credentials(&self) -> bool {
        self.config.has_credentials()
    }

    /// Probes bucket connectivity and `s3:ListBucket` permission using a
    /// narrow `ListObjectsV2` call on `<prefix>/v2/.forge-s3-check-missing`.
    pub fn check_bucket(&self) -> Result<u16, S3Error> {
        let store = self.store()?;
        let rt = s3_runtime()?;
        let probe = ObjectPath::from(self.config.prefixed_key("v2/.forge-s3-check-missing"));
        let budget = operation_timeout(self.config.timeout_secs, 0);
        match rt.block_on(async {
            tokio::time::timeout(budget, store.list_with_delimiter(Some(&probe))).await
        }) {
            Ok(Ok(_)) => Ok(200),
            Ok(Err(e)) => match extract_http_status(&e) {
                Some(code) => Ok(code),
                None => Err(format_object_store_error("LIST", e)),
            },
            Err(_) => Err(S3Error::TransportOrRemote(format!(
                "S3 LIST timed out after {}s",
                budget.as_secs()
            ))),
        }
    }

    /// Probes a synthetic missing key (`<prefix>/v2/.forge-s3-check-missing`)
    /// via `HEAD` to confirm S3 returns HTTP 404 rather than 403 (which occurs
    /// when `s3:ListBucket` is missing on the IAM policy).
    pub fn head_missing_probe(&self) -> Result<u16, S3Error> {
        let store = self.store()?;
        let rt = s3_runtime()?;
        let key = ObjectPath::from(self.config.prefixed_key("v2/.forge-s3-check-missing"));
        let budget = operation_timeout(self.config.timeout_secs, 0);
        match rt.block_on(async { tokio::time::timeout(budget, store.head(&key)).await }) {
            Ok(Ok(_)) => Ok(200),
            Ok(Err(object_store::Error::NotFound { .. })) => Ok(404),
            Ok(Err(e)) => match extract_http_status(&e) {
                Some(code) => Ok(code),
                None => Err(format_object_store_error("HEAD", e)),
            },
            Err(_) => Err(S3Error::TransportOrRemote(format!(
                "S3 HEAD timed out after {}s",
                budget.as_secs()
            ))),
        }
    }

    /// Checks whether a blob object already exists in S3 (`HEAD`).
    pub fn head_blob(&self, blob_sha: &str) -> Result<bool, S3Error> {
        if !store::valid_blob_id(blob_sha) {
            return Err(S3Error::Integrity("invalid blob digest".into()));
        }
        let store = self.store()?;
        let rt = s3_runtime()?;
        let key = ObjectPath::from(self.config.blob_object_key(blob_sha));
        let budget = operation_timeout(self.config.timeout_secs, 0);
        match rt.block_on(async { tokio::time::timeout(budget, store.head(&key)).await }) {
            Ok(Ok(_)) => Ok(true),
            Ok(Err(object_store::Error::NotFound { .. })) => Ok(false),
            Ok(Err(e)) => Err(format_object_store_error("HEAD", e)),
            Err(_) => Err(S3Error::TransportOrRemote(format!(
                "S3 HEAD timed out after {}s",
                budget.as_secs()
            ))),
        }
    }

    /// Downloads, Zstandard-decompresses (with strict streaming size cap and
    /// bounded decoder window), and strictly validates a unit manifest from S3.
    /// Returns `Ok(None)` on 404.
    pub fn get_unit_manifest(&self, unit_key: &str) -> Result<Option<(String, Manifest, u64)>, S3Error> {
        if !store::valid_blob_id(unit_key) {
            return Err(S3Error::Integrity("invalid unit key".into()));
        }
        let key = self.config.unit_object_key(unit_key);
        let Some(compressed) = self.get_object_capped(&key, MAX_MANIFEST_COMPRESSED, None)? else {
            return Ok(None);
        };
        let wire_bytes = compressed.len() as u64;
        let json_bytes = decompress_zstd_capped(&compressed, MAX_MANIFEST_DECOMPRESSED, MAX_MANIFEST_ZSTD_WINDOW_LOG)
            .map_err(S3Error::Integrity)?;
        let (k2, manifest) = decode_manifest_json(&json_bytes).map_err(S3Error::Integrity)?;
        Ok(Some((k2, manifest, wire_bytes)))
    }

    /// Uploads a Zstandard-compressed v2 unit manifest JSON to S3 (`PUT`).
    pub fn put_unit_manifest(&self, unit_key: &str, k2: &str, manifest: &Manifest) -> Result<u64, S3Error> {
        if self.is_read_only() {
            return Err(S3Error::TransportOrRemote("S3 remote cache is read-only".into()));
        }
        if !store::valid_blob_id(unit_key) || !store::valid_blob_id(k2) {
            return Err(S3Error::Integrity("invalid unit key or k2".into()));
        }
        let json_bytes = encode_manifest_json(k2, manifest).map_err(S3Error::Integrity)?;
        let compressed = prepare_payload_for_upload(
            "unit manifest",
            &json_bytes,
            MAX_MANIFEST_DECOMPRESSED,
            MAX_MANIFEST_COMPRESSED,
        )?;
        let wire_bytes = compressed.len() as u64;
        let key = self.config.unit_object_key(unit_key);
        self.put_object(&key, compressed)?;
        Ok(wire_bytes)
    }

    /// Downloads, streams Zstandard decompression directly into `writer` (with
    /// strict size cap and bounded decoder window), and verifies the BLAKE3
    /// digest of a blob from S3. Returns `Ok(None)` on 404, or `Ok(Some(wire_bytes))`.
    pub fn get_blob_to_writer(
        &self,
        blob_sha: &str,
        expected_size: Option<u64>,
        mut writer: impl io::Write,
    ) -> Result<Option<u64>, BlobWriteError> {
        if !store::valid_blob_id(blob_sha) {
            return Err(BlobWriteError::S3(S3Error::Integrity("invalid blob digest".into())));
        }
        let max_decompressed = match expected_size {
            Some(sz) if sz > MAX_BLOB_DECOMPRESSED as u64 => {
                return Err(BlobWriteError::S3(S3Error::Integrity(format!(
                    "expected blob size {sz} exceeds limit {MAX_BLOB_DECOMPRESSED}"
                ))));
            }
            Some(sz) => sz as usize,
            None => MAX_BLOB_DECOMPRESSED,
        };
        let key = self.config.blob_object_key(blob_sha);
        let Some(compressed) = self
            .get_object_capped(&key, MAX_BLOB_COMPRESSED, expected_size)
            .map_err(BlobWriteError::S3)?
        else {
            return Ok(None);
        };
        let wire_bytes = compressed.len() as u64;
        let (written, actual_sha) =
            decompress_zstd_to_writer(&compressed, max_decompressed, MAX_BLOB_ZSTD_WINDOW_LOG, &mut writer)?;
        if let Some(sz) = expected_size
            && written != sz
        {
            return Err(BlobWriteError::S3(S3Error::Integrity(format!(
                "blob {blob_sha} size mismatch: expected {sz}, got {written}"
            ))));
        }
        if actual_sha != blob_sha {
            return Err(BlobWriteError::S3(S3Error::Integrity(format!(
                "blob {blob_sha} failed BLAKE3 verification after download"
            ))));
        }
        Ok(Some(wire_bytes))
    }

    /// Compresses `raw_bytes` with Zstandard (level 3) and uploads them to S3
    /// under `blob_sha` (using multipart upload for large payloads). Refuses
    /// blobs exceeding [`MAX_BLOB_DECOMPRESSED`] / [`MAX_BLOB_COMPRESSED`].
    pub fn put_blob(&self, blob_sha: &str, raw_bytes: &[u8]) -> Result<u64, S3Error> {
        if self.is_read_only() {
            return Err(S3Error::TransportOrRemote("S3 remote cache is read-only".into()));
        }
        if !store::valid_blob_id(blob_sha) {
            return Err(S3Error::Integrity("invalid blob digest".into()));
        }
        let compressed = prepare_payload_for_upload(
            "blob",
            raw_bytes,
            MAX_BLOB_DECOMPRESSED,
            MAX_BLOB_COMPRESSED,
        )?;
        let wire_bytes = compressed.len() as u64;
        let key = self.config.blob_object_key(blob_sha);
        self.put_object(&key, compressed)?;
        Ok(wire_bytes)
    }

    /// Uploads already Zstandard-compressed, locally BLAKE3-verified blob bytes
    /// to S3 under `blob_sha` without re-compressing. Refuses empty payloads or
    /// payloads exceeding [`MAX_BLOB_COMPRESSED`].
    pub fn put_compressed_blob(&self, blob_sha: &str, compressed: Vec<u8>) -> Result<u64, S3Error> {
        if self.is_read_only() {
            return Err(S3Error::TransportOrRemote("S3 remote cache is read-only".into()));
        }
        if !store::valid_blob_id(blob_sha) {
            return Err(S3Error::Integrity("invalid blob digest".into()));
        }
        let wire_bytes = compressed.len() as u64;
        if wire_bytes == 0 || wire_bytes > MAX_BLOB_COMPRESSED {
            return Err(S3Error::Integrity(format!(
                "compressed blob size ({wire_bytes} bytes) exceeds remote upload cap ({MAX_BLOB_COMPRESSED} bytes)"
            )));
        }
        let key = self.config.blob_object_key(blob_sha);
        self.put_object(&key, compressed)?;
        Ok(wire_bytes)
    }

    /// Streams an object from S3 while strictly enforcing `max_bytes` and a
    /// size-aware wall-clock timeout budget, pre-sizing the receive buffer to
    /// `res.meta.size.min(max_bytes)` to avoid repeated doubling reallocations.
    fn get_object_capped(
        &self,
        key: &str,
        max_bytes: u64,
        expected_hint: Option<u64>,
    ) -> Result<Option<Vec<u8>>, S3Error> {
        let store = self.store()?;
        let rt = s3_runtime()?;
        let path = ObjectPath::from(key);
        let timeout_secs = self.config.timeout_secs;
        rt.block_on(async {
            let header_budget = operation_timeout(timeout_secs, 0);
            let res = match tokio::time::timeout(header_budget, store.get(&path)).await {
                Ok(Ok(res)) => res,
                Ok(Err(object_store::Error::NotFound { .. })) => return Ok(None),
                Ok(Err(e)) => return Err(format_object_store_error("GET", e)),
                Err(_) => {
                    return Err(S3Error::TransportOrRemote(format!(
                        "S3 GET timed out after {}s",
                        header_budget.as_secs()
                    )));
                }
            };
            if res.meta.size > max_bytes {
                return Err(S3Error::Integrity(format!(
                    "remote object exceeds download size cap ({max_bytes} bytes)"
                )));
            }
            let expected_wire = if res.meta.size > 0 {
                res.meta.size
            } else {
                expected_hint.unwrap_or(0).min(max_bytes)
            };
            let body_budget = operation_timeout(timeout_secs, expected_wire);
            let initial_cap = usize::try_from(res.meta.size.min(max_bytes)).unwrap_or(0);
            let mut buf = Vec::with_capacity(initial_cap);
            let mut stream = res.into_stream();
            tokio::time::timeout(body_budget, async {
                while let Some(chunk) = stream.next().await {
                    let chunk = chunk.map_err(|e| format_object_store_error("GET", e))?;
                    if (buf.len() as u64).saturating_add(chunk.len() as u64) > max_bytes {
                        return Err(S3Error::Integrity(format!(
                            "remote object exceeds download size cap ({max_bytes} bytes)"
                        )));
                    }
                    buf.extend_from_slice(&chunk);
                }
                Ok(())
            })
            .await
            .map_err(|_| {
                S3Error::TransportOrRemote(format!("S3 GET timed out after {}s", body_budget.as_secs()))
            })??;
            Ok(Some(buf))
        })
    }

    fn put_object(&self, key: &str, compressed: Vec<u8>) -> Result<(), S3Error> {
        let store = self.store()?;
        let rt = s3_runtime()?;
        let path = ObjectPath::from(key);
        let payload = Bytes::from(compressed);
        let budget = operation_timeout(self.config.timeout_secs, payload.len() as u64);
        let timeout_secs = self.config.timeout_secs;
        rt.block_on(async {
            if payload.len() > MULTIPART_THRESHOLD {
                let init_budget = operation_timeout(timeout_secs, 0);
                let mut upload = tokio::time::timeout(init_budget, store.put_multipart(&path))
                    .await
                    .map_err(|_| {
                        S3Error::TransportOrRemote(format!(
                            "S3 PUT timed out after {}s",
                            init_budget.as_secs()
                        ))
                    })?
                    .map_err(|e| format_object_store_error("PUT", e))?;

                let deadline = tokio::time::Instant::now() + budget;
                let mut upload_err: Option<S3Error> = None;
                let mut offset = 0;
                while offset < payload.len() {
                    let end = (offset + MULTIPART_CHUNK_SIZE).min(payload.len());
                    let part = PutPayload::from_bytes(payload.slice(offset..end));
                    match tokio::time::timeout_at(deadline, upload.put_part(part)).await {
                        Ok(Ok(())) => offset = end,
                        Ok(Err(e)) => {
                            upload_err = Some(format_object_store_error("PUT", e));
                            break;
                        }
                        Err(_) => {
                            upload_err = Some(S3Error::TransportOrRemote(format!(
                                "S3 PUT timed out after {}s",
                                budget.as_secs()
                            )));
                            break;
                        }
                    }
                }
                if upload_err.is_none() {
                    match tokio::time::timeout_at(deadline, upload.complete()).await {
                        Ok(Ok(_)) => return Ok(()),
                        Ok(Err(e)) => {
                            upload_err = Some(format_object_store_error("PUT", e));
                        }
                        Err(_) => {
                            upload_err = Some(S3Error::TransportOrRemote(format!(
                                "S3 PUT timed out after {}s",
                                budget.as_secs()
                            )));
                        }
                    }
                }
                if let Some(err) = upload_err {
                    // Best-effort abort so failed/timed-out multipart uploads
                    // do not leave orphaned parts in the bucket.
                    let abort_budget = Duration::from_secs(timeout_secs.min(10));
                    let _ = tokio::time::timeout(abort_budget, upload.abort()).await;
                    return Err(err);
                }
            } else {
                tokio::time::timeout(budget, store.put(&path, PutPayload::from_bytes(payload)))
                    .await
                    .map_err(|_| {
                        S3Error::TransportOrRemote(format!("S3 PUT timed out after {}s", budget.as_secs()))
                    })?
                    .map_err(|e| format_object_store_error("PUT", e))?;
            }
            Ok(())
        })
    }
}

fn prepare_payload_for_upload(
    label: &str,
    raw_bytes: &[u8],
    max_decompressed: usize,
    max_compressed: u64,
) -> Result<Vec<u8>, S3Error> {
    if raw_bytes.len() > max_decompressed {
        return Err(S3Error::Integrity(format!(
            "{label} size ({} bytes) exceeds remote upload cap ({max_decompressed} bytes)",
            raw_bytes.len()
        )));
    }
    let compressed = compress_zstd(raw_bytes).map_err(S3Error::Integrity)?;
    if compressed.len() as u64 > max_compressed {
        return Err(S3Error::Integrity(format!(
            "compressed {label} size ({} bytes) exceeds remote upload cap ({max_compressed} bytes)",
            compressed.len()
        )));
    }
    Ok(compressed)
}

// ---------------------------------------------------------------------------
// Per-build Circuit Breaker (shared across wrapper subprocesses via session dir)
// ---------------------------------------------------------------------------

/// Sibling marker next to `__FORGE_SESSION` indicating that S3 remote caching
/// tripped its circuit breaker for this build.
pub fn breaker_file(session: &Path) -> PathBuf {
    session.with_extension("s3-disabled")
}

/// Returns `true` if the per-build S3 circuit breaker is already tripped.
pub fn is_breaker_tripped(session: Option<&Path>) -> bool {
    session.is_some_and(|s| breaker_file(s).exists())
}

/// Trips the per-build circuit breaker. Returns `true` if this call was the
/// first to trip it (so only one concise error note is logged per build).
pub fn trip_breaker(session: Option<&Path>, reason: &str) -> bool {
    let Some(s) = session else { return true };
    let path = breaker_file(s);
    let mut opts = fs::File::options();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o600);
    match opts.open(&path) {
        Ok(mut f) => {
            let _ = f.write_all(reason.as_bytes());
            true
        }
        Err(_) => false,
    }
}

/// Stripped from child `rustc` / `rustdoc` processes and excluded from the
/// ordinary environment hash. Only test links explicitly key their scope.
pub const S3_ENV_PREFIX: &str = "FORGE_STORE_S3_";

/// Internal directory where `wrapper` enqueues finished local units for the
/// build's background S3 uploader so `Unit::put` returns immediately without
/// stalling Cargo's dependency graph on network I/O.
pub const UPLOAD_QUEUE_ENV: &str = "__FORGE_S3_UPLOAD_QUEUE";

/// Deterministic synchronous S3 upload mode (disables the background uploader
/// so each `Unit::put` completes its remote upload before exiting).
pub const SYNC_UPLOAD_ENV: &str = "FORGE_STORE_S3_SYNC_UPLOAD";

/// Returns `true` if `name` is an S3 remote-cache configuration variable.
pub fn is_s3_env(name: &str) -> bool {
    name.starts_with(S3_ENV_PREFIX)
}

/// Returns `true` when `FORGE_STORE_S3_SYNC_UPLOAD` requests synchronous
/// per-unit uploads instead of background uploading.
pub fn sync_upload_requested() -> bool {
    sync_upload_requested_with_env(|k| std::env::var(k).ok())
}

fn sync_upload_requested_with_env(env: impl Fn(&str) -> Option<String>) -> bool {
    env(SYNC_UPLOAD_ENV)
        .as_deref()
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .and_then(|v| parse_env_bool(SYNC_UPLOAD_ENV, v).ok())
        .unwrap_or(false)
}

/// Removes `FORGE_STORE_S3_*` settings and credentials (plus internal upload
/// queue wiring) from a child `Command` (e.g. `rustc`, `rustdoc`) without
/// mutating the wrapper's own environment.
///
/// `AWS_*` variables are intentionally NOT stripped so crates reading
/// `option_env!("AWS_*")` and `rustdoc` doctests behave identically to `cargo`.
pub fn strip_child_env(cmd: &mut Command) {
    cmd.env_remove(UPLOAD_QUEUE_ENV);
    for (key, _) in std::env::vars_os() {
        if key.to_str().is_some_and(is_s3_env) {
            cmd.env_remove(key);
        }
    }
}

// ---------------------------------------------------------------------------
// Shared Unit Upload & Non-blocking Build-Scoped Background Uploader
// ---------------------------------------------------------------------------

/// One completion per digest for the lifetime of a build. A waiter must see
/// the result of the PUT before publishing its own manifest. A failed or
/// skipped upload prevents all dependent manifests from being published.
#[derive(Default)]
pub struct BlobUploads(Mutex<HashMap<String, Arc<OnceLock<bool>>>>);

impl BlobUploads {
    fn ensure(&self, sha: &str, upload: impl FnOnce() -> Result<Option<u64>, S3Error>) -> Result<Option<u64>, S3Error> {
        let ready = {
            let mut blobs = self.0.lock().unwrap_or_else(|e| e.into_inner());
            Arc::clone(blobs.entry(sha.to_owned()).or_default())
        };
        // Neither the network nor waiting on another worker holds the map
        // lock. Only the worker doing the upload counts its bytes or error.
        let mut own_result = None;
        let present = ready.get_or_init(|| {
            let result = upload();
            let success = matches!(result, Ok(Some(_)));
            own_result = Some(result);
            success
        });
        own_result.unwrap_or(Ok(present.then_some(0)))
    }
}

fn upload_blob(client: &S3Client, store: &store::Store, sha: &str) -> Result<Option<u64>, S3Error> {
    if client.head_blob(sha)? {
        return Ok(Some(0));
    }
    // A cold blob can be uploaded directly after verifying its decompressed
    // BLAKE3, without re-compressing it.
    match store.read_verified_compressed_blob(sha, MAX_BLOB_DECOMPRESSED, MAX_BLOB_COMPRESSED) {
        Ok(Some(bytes)) => return client.put_compressed_blob(sha, bytes).map(Some),
        Ok(None) => {}
        Err(_) => return Ok(None),
    }
    let Ok(raw) = store.read_blob(sha) else {
        return Ok(None);
    };
    if raw.len() > MAX_BLOB_DECOMPRESSED {
        return Ok(None);
    }
    client.put_blob(sha, &raw).map(Some)
}

/// Uploads a cached local L1 unit to S3 (blobs FIRST, unit manifest LAST).
/// Background workers share `blobs` so each digest is probed once per build.
///
/// Returns `Ok(Some(wire_bytes))` on upload, `Ok(None)` when skipped
/// (read-only, missing credentials, missing/corrupt/oversized local blob),
/// or `Err` on S3/integrity errors.
pub fn upload_unit(
    client: &S3Client,
    store: &store::Store,
    key: &str,
    k2: &str,
    m: &Manifest,
    blobs: Option<&BlobUploads>,
) -> Result<Option<u64>, S3Error> {
    if client.is_read_only() || !client.has_credentials() {
        return Ok(None);
    }
    let referenced = manifest_referenced_blobs(m);
    // Skip the entire unit cleanly if any referenced blob exceeds the remote
    // download cap so unreadable blobs or dangling manifests are never uploaded.
    for (sha, expected_size) in &referenced {
        let size = expected_size.or_else(|| store.blob_size(sha));
        if size.is_some_and(|sz| sz > MAX_BLOB_DECOMPRESSED as u64) {
            return Ok(None);
        }
    }
    let mut total_wire_bytes = 0u64;

    // Upload every missing blob BEFORE uploading the unit manifest so no
    // concurrent reader can observe a manifest referencing missing blobs.
    for (sha, _) in &referenced {
        let upload = || upload_blob(client, store, sha);
        let result = match blobs {
            Some(blobs) => blobs.ensure(sha, upload),
            None => upload(),
        };
        let Some(wire_bytes) = result? else { return Ok(None) };
        total_wire_bytes = total_wire_bytes.saturating_add(wire_bytes);
    }

    let manifest_wire = client.put_unit_manifest(key, k2, m)?;
    Ok(Some(total_wire_bytes.saturating_add(manifest_wire)))
}

static QUEUE_SEQ: AtomicU64 = AtomicU64::new(0);

fn encode_upload_ticket(key: &str, k2: &str, m: &Manifest) -> Result<Vec<u8>, String> {
    if !store::valid_blob_id(key) {
        return Err("invalid unit key".into());
    }
    let json = encode_manifest_json(k2, m)?;
    let mut out = Vec::with_capacity(key.len() + 1 + json.len());
    out.extend_from_slice(key.as_bytes());
    out.push(b'\n');
    out.extend_from_slice(&json);
    Ok(out)
}

fn decode_upload_ticket(bytes: &[u8]) -> Result<(String, String, Manifest), String> {
    let Some(nl) = bytes.iter().position(|&b| b == b'\n') else {
        return Err("malformed upload ticket".into());
    };
    let key = std::str::from_utf8(&bytes[..nl]).map_err(|_| "non-UTF-8 upload ticket key")?;
    if !store::valid_blob_id(key) {
        return Err("invalid upload ticket unit key".into());
    }
    let (k2, manifest) = decode_manifest_json(&bytes[nl + 1..])?;
    Ok((key.to_owned(), k2, manifest))
}

/// Atomically enqueues a locally cached unit for asynchronous S3 upload so
/// `Unit::put` returns immediately and Cargo schedules downstream units without
/// waiting on remote network I/O.
pub fn enqueue_upload(queue_dir: &Path, key: &str, k2: &str, m: &Manifest) -> io::Result<()> {
    let payload = encode_upload_ticket(key, k2, m).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos());
    let pid = std::process::id();
    let seq = QUEUE_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
    let stem = format!("{nanos:020}-{pid}-{seq}");
    let tmp = queue_dir.join(format!("{stem}.tmp"));
    let job = queue_dir.join(format!("{stem}.job"));
    if let Err(e) = fs::write(&tmp, &payload) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = fs::rename(&tmp, &job) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

#[derive(Default)]
struct UploaderSignal {
    finish: bool,
    abort: bool,
}

fn append_session_event(session: &Path, kind: &str, crate_name: &str, bytes: u64, detail: &str) {
    if let Ok(mut f) = fs::File::options().create(!cfg!(windows)).append(true).open(session) {
        let _ = f.write_all(format!("{kind}\t{crate_name}\t{bytes}\t0\t{detail}\n").as_bytes());
    }
}

/// Limit simultaneous unit uploads independently of Cargo's CPU budget.
const UPLOAD_WORKERS: usize = 8;

/// Build-scoped background S3 uploader owned by the `forge` front-end.
///
/// Wrappers enqueue local units atomically into `queue_dir`. One dispatcher
/// feeds a bounded pool sharing an [`S3Client`] and drains it before the
/// build summary. Tickets belong to this session only. A hard kill can lose
/// pending uploads. Use `FORGE_STORE_S3_SYNC_UPLOAD=1` to wait in each wrapper.
pub struct BackgroundUploader {
    queue_dir: PathBuf,
    signal: Arc<(Mutex<UploaderSignal>, Condvar)>,
    handle: Option<thread::JoinHandle<()>>,
}

impl BackgroundUploader {
    pub fn start(
        cfg: ResolvedS3Config,
        store_root: PathBuf,
        queue_dir: PathBuf,
        session: PathBuf,
    ) -> io::Result<Self> {
        store::create_private_dir_all(&queue_dir)?;
        let signal = Arc::new((Mutex::new(UploaderSignal::default()), Condvar::new()));
        let worker_signal = Arc::clone(&signal);
        let worker_queue = queue_dir.clone();
        let handle = thread::Builder::new()
            .name("forge-s3-upload".into())
            .spawn(move || {
                run_background_uploader(cfg, store_root, worker_queue, session, worker_signal);
            })?;
        Ok(Self {
            queue_dir,
            signal,
            handle: Some(handle),
        })
    }

    pub fn queue_dir(&self) -> &Path {
        &self.queue_dir
    }

    /// Signals that Cargo has exited, drains any remaining queued uploads
    /// and joins the dispatcher and its workers.
    pub fn finish(mut self) {
        {
            let (lock, cvar) = &*self.signal;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.finish = true;
            cvar.notify_one();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        let _ = fs::remove_dir_all(&self.queue_dir);
    }
}

impl Drop for BackgroundUploader {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            {
                let (lock, cvar) = &*self.signal;
                let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                st.abort = true;
                cvar.notify_one();
            }
            let _ = handle.join();
            let _ = fs::remove_dir_all(&self.queue_dir);
        }
    }
}

fn collect_pending_jobs(queue_dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = fs::read_dir(queue_dir) else {
        return Vec::new();
    };
    let mut jobs: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "job"))
        .collect();
    jobs.sort();
    jobs
}

fn run_background_uploader(
    cfg: ResolvedS3Config,
    store_root: PathBuf,
    queue_dir: PathBuf,
    session: PathBuf,
    signal: Arc<(Mutex<UploaderSignal>, Condvar)>,
) {
    let client = S3Client::new(cfg);
    let store = store::Store::new(&store_root);
    let blobs = BlobUploads::default();
    let upload = |bytes: &[u8]| {
        if signal.0.lock().unwrap_or_else(|e| e.into_inner()).abort || is_breaker_tripped(Some(&session)) {
            return;
        }
        let Ok((key, k2, manifest)) = decode_upload_ticket(bytes) else {
            return;
        };
        match upload_unit(&client, &store, &key, &k2, &manifest, Some(&blobs)) {
            Ok(Some(wire_bytes)) => {
                store.log_stat("s3-put", wire_bytes, 0, store::Method::Copy);
                append_session_event(&session, "s3-put", &manifest.crate_name, wire_bytes, "s3");
            }
            Ok(None) | Err(S3Error::Integrity(_)) => {}
            Err(err) => {
                store.log_stat("s3-err", 0, 0, store::Method::Copy);
                let detail = err.message().replace(['\t', '\r', '\n'], " ");
                if trip_breaker(Some(&session), &detail) {
                    append_session_event(&session, "s3-err", &manifest.crate_name, 0, &detail);
                }
            }
        }
    };

    // Keep the backlog on disk. A rendezvous hands each ticket to exactly
    // one worker, which releases the receiver lock before doing any I/O.
    thread::scope(|scope| {
        // A build consisting entirely of cache hits needs no worker threads.
        let sender = std::cell::LazyCell::new(|| {
            let (send, receive) = std::sync::mpsc::sync_channel::<Vec<u8>>(0);
            let receive = Arc::new(Mutex::new(receive));
            for _ in 0..UPLOAD_WORKERS {
                let receive = Arc::clone(&receive);
                let worker = thread::Builder::new().name("forge-s3-worker".into()).spawn_scoped(scope, move || loop {
                    let ticket = receive.lock().unwrap_or_else(|e| e.into_inner()).recv();
                    let Ok(bytes) = ticket else { break };
                    upload(&bytes);
                });
                if worker.is_err() {
                    break;
                }
            }
            send
        });
        drain_upload_queue(&queue_dir, &signal, |bytes| {
            if let Err(ticket) = sender.send(bytes) {
                // Thread creation failed for every worker. Use the dispatcher.
                upload(&ticket.0);
            }
        });
        // Dropping the sender stops the workers. The scope joins them all.
    });
}

fn drain_upload_queue(
    queue_dir: &Path,
    (lock, cvar): &(Mutex<UploaderSignal>, Condvar),
    mut submit: impl FnMut(Vec<u8>),
) {
    loop {
        // Only a scan started after Cargo's exit can be the final one.
        let finishing = {
            let st = lock.lock().unwrap_or_else(|e| e.into_inner());
            if st.abort {
                return;
            }
            st.finish
        };
        let jobs = collect_pending_jobs(queue_dir);
        if jobs.is_empty() && !finishing {
            let st = lock.lock().unwrap_or_else(|e| e.into_inner());
            if !st.abort && !st.finish {
                let _ = cvar.wait_timeout(st, Duration::from_millis(15));
            }
            continue;
        }
        for job_path in jobs {
            if lock.lock().unwrap_or_else(|e| e.into_inner()).abort {
                return;
            }
            let raw = fs::read(&job_path);
            let _ = fs::remove_file(&job_path);
            if let Ok(bytes) = raw {
                submit(bytes);
            }
        }
        if finishing {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash;
    use crate::store::StoreConfig;
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;

    #[test]
    fn endpoint_key_layout_and_path_style_resolution() {
        let resolve = |cfg: S3StoreConfig| resolve_config_with_env(Some(&cfg), |_| None).unwrap().unwrap();

        // Standard AWS virtual-hosted (default when no custom endpoint).
        let aws = resolve(S3StoreConfig {
            bucket: Some("my-cache".into()),
            region: Some("eu-west-1".into()),
            prefix: Some("/ci/rust/".into()),
            ..Default::default()
        });
        assert!(!aws.path_style);
        assert!(!aws.allow_http_transport());
        assert_eq!(aws.effective_endpoint(), None);
        let key = aws.unit_object_key(&"a".repeat(64));
        assert_eq!(key, format!("ci/rust/v2/units/aa/{}.json.zst", "a".repeat(64)));
        let blob_key = aws.blob_object_key(&"b".repeat(64));
        assert_eq!(blob_key, format!("ci/rust/v2/blobs/bb/{}.zst", "b".repeat(64)));
        assert!(build_amazon_s3(&aws).is_ok());

        // Standard AWS explicit path-style.
        let aws_ps = resolve(S3StoreConfig {
            bucket: Some("my-cache".into()),
            region: Some("us-east-1".into()),
            path_style: Some(true),
            ..Default::default()
        });
        assert!(aws_ps.path_style);
        assert_eq!(aws_ps.effective_endpoint(), None);
        assert!(build_amazon_s3(&aws_ps).is_ok());

        // AWS S3 bucket with dots auto-switches to path-style to avoid TLS wildcard mismatch.
        let aws_dotted = resolve(S3StoreConfig {
            bucket: Some("my.dotted.cache".into()),
            region: Some("us-east-1".into()),
            ..Default::default()
        });
        assert!(aws_dotted.path_style);
        assert!(build_amazon_s3(&aws_dotted).is_ok());

        // Cloudflare R2 custom endpoint defaults to path-style.
        let r2 = resolve(S3StoreConfig {
            bucket: Some("forge-builds".into()),
            region: Some("auto".into()),
            endpoint: Some("https://acct123.r2.cloudflarestorage.com/".into()),
            ..Default::default()
        });
        assert!(r2.path_style);
        assert!(!r2.allow_http_transport());
        assert_eq!(
            r2.effective_endpoint().as_deref(),
            Some("https://acct123.r2.cloudflarestorage.com")
        );
        assert!(build_amazon_s3(&r2).is_ok());

        // Local MinIO on 127.0.0.1 HTTP allowed without explicit allow_http.
        let minio = resolve(S3StoreConfig {
            bucket: Some("dev-cache".into()),
            endpoint: Some("http://127.0.0.1:9000".into()),
            ..Default::default()
        });
        assert!(minio.path_style);
        assert!(minio.allow_http_transport());
        assert_eq!(minio.effective_endpoint().as_deref(), Some("http://127.0.0.1:9000"));
        assert!(build_amazon_s3(&minio).is_ok());

        // Custom endpoint with explicit path_style = false (virtual-hosted).
        let vh = resolve(S3StoreConfig {
            bucket: Some("team-cache".into()),
            endpoint: Some("https://s3.us-west-004.backblazeb2.com:443".into()),
            path_style: Some(false),
            ..Default::default()
        });
        assert!(!vh.path_style);
        assert_eq!(
            vh.effective_endpoint().as_deref(),
            Some("https://team-cache.s3.us-west-004.backblazeb2.com")
        );
        assert!(build_amazon_s3(&vh).is_ok());
    }

    #[test]
    fn credential_precedence_isolation_and_chain_resolution() {
        let base = S3StoreConfig {
            bucket: Some("my-cache".into()),
            ..Default::default()
        };

        // 1. FORGE_STORE_S3_* takes precedence over AWS_* and NEVER inherits AWS_SESSION_TOKEN.
        let resolved = resolve_config_with_env(Some(&base), |k| match k {
            "FORGE_STORE_S3_ACCESS_KEY_ID" => Some("FORGE_AK".into()),
            "FORGE_STORE_S3_SECRET_ACCESS_KEY" => Some("FORGE_SK".into()),
            "AWS_ACCESS_KEY_ID" => Some("AWS_AK".into()),
            "AWS_SECRET_ACCESS_KEY" => Some("AWS_SK".into()),
            "AWS_SESSION_TOKEN" => Some("UNRELATED_AWS_TOK".into()),
            _ => None,
        })
        .unwrap()
        .unwrap();
        match &resolved.auth {
            S3Auth::Static(c) => {
                assert_eq!(c.source, CredentialSource::ForgeEnv);
                assert_eq!(c.access_key_id, "FORGE_AK");
                assert_eq!(c.secret_access_key, "FORGE_SK");
                assert_eq!(c.session_token, None, "must never inherit unrelated AWS_SESSION_TOKEN");
            }
            other => panic!("expected ForgeEnv static credentials, got {other:?}"),
        }
        assert!(!resolved.is_read_only());

        // 2. Partial FORGE_STORE_S3_* or AWS_* credentials fail loudly.
        assert!(
            resolve_config_with_env(Some(&base), |k| (k == "FORGE_STORE_S3_ACCESS_KEY_ID").then(|| "AK".into()))
                .is_err()
        );
        assert!(
            resolve_config_with_env(Some(&base), |k| (k == "AWS_SECRET_ACCESS_KEY").then(|| "SK".into())).is_err()
        );

        // 3. AWS WebIdentity OIDC (GitHub Actions / EKS IRSA).
        let oidc = resolve_config_with_env(Some(&base), |k| match k {
            "AWS_WEB_IDENTITY_TOKEN_FILE" => Some("/var/run/secrets/token".into()),
            "AWS_ROLE_ARN" => Some("arn:aws:iam::123456789012:role/ci".into()),
            _ => None,
        })
        .unwrap()
        .unwrap();
        assert_eq!(oidc.auth, S3Auth::Ambient(CredentialSource::AwsWebIdentity));
        assert!(oidc.has_credentials());
        assert!(!oidc.is_read_only());

        // 4. Shared ~/.aws/credentials file respecting AWS_PROFILE.
        let tmp = std::env::temp_dir().join(format!("forge-s3-creds-test-{}", std::process::id()));
        fs::write(
            &tmp,
            "# comment\n[default]\naws_access_key_id = DEF_AK\naws_secret_access_key = DEF_SK\n\n[ci]\naws_access_key_id = CI_AK\naws_secret_access_key = CI_SK\naws_session_token = CI_TOK\n",
        )
        .unwrap();
        let tmp_str = tmp.to_string_lossy().into_owned();
        let from_file = resolve_config_with_env(Some(&base), |k| match k {
            "AWS_SHARED_CREDENTIALS_FILE" => Some(tmp_str.clone()),
            "AWS_PROFILE" => Some("ci".into()),
            _ => None,
        })
        .unwrap()
        .unwrap();
        let _ = fs::remove_file(&tmp);
        match &from_file.auth {
            S3Auth::Static(c) => {
                assert_eq!(c.source, CredentialSource::AwsSharedFile);
                assert_eq!(c.access_key_id, "CI_AK");
                assert_eq!(c.secret_access_key, "CI_SK");
                assert_eq!(c.session_token.as_deref(), Some("CI_TOK"));
            }
            other => panic!("expected AwsSharedFile credentials, got {other:?}"),
        }

        // 5. No credentials -> Anonymous (unsigned public-read, effective read-only).
        let anon = resolve_config_with_env(Some(&base), |_| None).unwrap().unwrap();
        assert_eq!(anon.auth, S3Auth::Anonymous);
        assert!(!anon.has_credentials());
        assert!(anon.is_read_only());
    }

    #[test]
    fn config_parse_roundtrip_env_overrides_and_security_rejections() {
        let toml = "\
[store]
path = \"/tmp/local-store\"
max_size = \"10G\"

[store.s3]
bucket = \"forge-cache-prod\"
region = \"auto\"
endpoint = \"https://acct.r2.cloudflarestorage.com\"
prefix = \"/ci/main/\"
path_style = true
read_only = false
allow_http = false
timeout_secs = 45
";
        let parsed = StoreConfig::parse(toml).unwrap();
        let s3 = parsed.s3.as_ref().unwrap();
        assert_eq!(s3.bucket.as_deref(), Some("forge-cache-prod"));
        assert_eq!(s3.region.as_deref(), Some("auto"));
        assert_eq!(s3.prefix.as_deref(), Some("ci/main"));
        assert_eq!(s3.timeout_secs, Some(45));
        assert_eq!(StoreConfig::parse(&parsed.to_toml()).unwrap(), parsed);

        // Env overrides take priority over config.toml.
        let mut env_map = BTreeMap::new();
        env_map.insert("FORGE_STORE_S3_BUCKET", "override-bucket");
        env_map.insert("FORGE_STORE_S3_REGION", "eu-central-1");
        env_map.insert("FORGE_STORE_S3_READ_ONLY", "true");
        env_map.insert("FORGE_STORE_S3_ACCESS_KEY_ID", "AKIA_TEST");
        env_map.insert("FORGE_STORE_S3_SECRET_ACCESS_KEY", "SUPER_SECRET_VALUE");
        let resolved = resolve_config_with_env(parsed.s3.as_ref(), |k| env_map.get(k).map(|v| (*v).to_string()))
            .unwrap()
            .unwrap();
        assert_eq!(resolved.bucket, "override-bucket");
        assert_eq!(resolved.region, "eu-central-1");
        assert!(resolved.is_read_only());
        // Debug representation must never leak secret keys.
        let dbg = format!("{resolved:?}");
        assert!(!dbg.contains("SUPER_SECRET_VALUE"), "{dbg}");
        assert!(!dbg.contains("AKIA_TEST"), "{dbg}");

        // Plain HTTP to non-localhost parses cleanly into StoreConfig (without dropping [store]),
        // is rejected at resolution time when allow_http is false, and succeeds when
        // FORGE_STORE_S3_ALLOW_HTTP=1 is provided in the environment.
        let http_cfg = StoreConfig::parse(
            "[store]\npath = \"/keep-me\"\nmax_size = \"4G\"\n\n[store.s3]\nbucket = \"my-cache\"\nendpoint = \"http://minio.internal:9000\"\n",
        )
        .unwrap();
        assert_eq!(http_cfg.path.as_deref(), Some("/keep-me"));
        assert_eq!(http_cfg.max_size, Some(4_000_000_000));
        assert!(http_cfg.s3_error.is_none());
        assert!(http_cfg.s3.is_some());
        assert!(resolve_config_with_env(http_cfg.s3.as_ref(), |_| None).is_err());
        let http_with_env = resolve_config_with_env(http_cfg.s3.as_ref(), |k| {
            (k == "FORGE_STORE_S3_ALLOW_HTTP").then(|| "1".to_string())
        })
        .unwrap()
        .unwrap();
        assert_eq!(http_with_env.endpoint_raw.as_deref(), Some("http://minio.internal:9000"));
        assert!(
            StoreConfig::parse(
                "[store.s3]\nbucket = \"my-cache\"\nendpoint = \"http://minio.internal:9000\"\nallow_http = true\n"
            )
            .is_ok()
        );
        // Plain HTTP to localhost / 127.0.0.1 / [::1] / [0:0:0:0:0:0:0:1] is allowed for local dev/testing.
        for local in [
            "http://localhost:9000",
            "http://127.0.0.1:9000",
            "http://[::1]:9000",
            "http://[0:0:0:0:0:0:0:1]:9000",
        ] {
            let parsed = StoreConfig::parse(&format!("[store.s3]\nbucket = \"my-cache\"\nendpoint = \"{local}\"\n")).unwrap();
            assert!(parsed.s3_error.is_none(), "{local}");
            assert!(resolve_config_with_env(parsed.s3.as_ref(), |_| None).is_ok(), "{local}");
        }

        // Embedded secrets and invalid [store.s3] fields are isolated into `s3_error`
        // without dropping `[store]` (`path`, `projects`, `max_size`).
        for key in ["access_key_id", "secret_access_key", "session_token", "aws_secret_access_key"] {
            let bad = format!(
                "[store]\npath = \"/my-store\"\nmax_size = \"2G\"\n\n[store.projects]\n\"/proj\" = \"/proj-store\"\n\n[store.s3]\nbucket = \"my-cache\"\n{key} = \"nope\"\n"
            );
            let parsed = StoreConfig::parse(&bad).unwrap();
            assert_eq!(parsed.path.as_deref(), Some("/my-store"));
            assert_eq!(parsed.max_size, Some(2_000_000_000));
            assert_eq!(parsed.projects.get("/proj").map(String::as_str), Some("/proj-store"));
            assert!(parsed.s3.is_none());
            let err = parsed.s3_error.as_deref().expect("s3_error should be set");
            assert!(err.contains("not allowed in config.toml"), "{key}: {err}");
        }
        let non_table_s3 = StoreConfig::parse("[store]\npath = \"/ok\"\ns3 = \"bad\"\n").unwrap();
        assert_eq!(non_table_s3.path.as_deref(), Some("/ok"));
        assert!(non_table_s3.s3.is_none());
        assert!(non_table_s3.s3_error.as_deref().unwrap().contains("must be a table"));

        // Endpoint validation: reject `/./`, `/.`, `/../`, and invalid IPv6 literals.
        for bad_ep in [
            "https://example.com/./bucket",
            "https://example.com/.",
            "https://example.com/a/./b",
            "https://example.com/a/../b",
            "http://[not-ipv6]:9000",
            "http://[]:9000",
            "http://[::1::2]:9000",
            "http://[::1%25eth0]:9000",
            "http://[2001:db8::1]:9000", // non-loopback IPv6 HTTP without allow_http
        ] {
            assert!(parse_endpoint(bad_ep, false).is_err(), "expected rejection for `{bad_ep}`");
        }
        assert!(parse_endpoint("https://[2001:db8::1]:9000/s3", false).is_ok());

        // timeout_secs: reject 0 and > 600 instead of silently clamping; accept 1 and 600.
        for bad_timeout in ["0", "601", "-5"] {
            let parsed = StoreConfig::parse(&format!(
                "[store.s3]\nbucket = \"my-cache\"\ntimeout_secs = {bad_timeout}\n"
            ))
            .unwrap();
            assert!(parsed.s3.is_none(), "{bad_timeout}");
            assert!(parsed.s3_error.is_some(), "{bad_timeout}");
        }
        for bad_env_timeout in ["0", "601", "abc"] {
            let err = resolve_config_with_env(None, |k| match k {
                "FORGE_STORE_S3_BUCKET" => Some("my-cache".into()),
                "FORGE_STORE_S3_TIMEOUT_SECS" => Some(bad_env_timeout.into()),
                _ => None,
            })
            .unwrap_err();
            assert!(err.contains("FORGE_STORE_S3_TIMEOUT_SECS"), "{bad_env_timeout}: {err}");
        }
        for ok_timeout in [1u64, 600] {
            let resolved = resolve_config_with_env(None, |k| match k {
                "FORGE_STORE_S3_BUCKET" => Some("my-cache".into()),
                "FORGE_STORE_S3_TIMEOUT_SECS" => Some(ok_timeout.to_string()),
                _ => None,
            })
            .unwrap()
            .unwrap();
            assert_eq!(resolved.timeout_secs, ok_timeout);
        }

        // Offline env vars (FORGE_OFFLINE, __FORGE_OFFLINE, CARGO_NET_OFFLINE) disable S3 cleanly.
        let valid_s3 = S3StoreConfig { bucket: Some("my-cache".into()), ..Default::default() };
        for (var, val) in [
            ("FORGE_OFFLINE", "1"),
            ("__FORGE_OFFLINE", "1"),
            ("CARGO_NET_OFFLINE", "true"),
            ("CARGO_NET_OFFLINE", "1"),
        ] {
            assert!(
                resolve_config_with_env(Some(&valid_s3), |k| (k == var).then(|| val.to_string()))
                    .unwrap()
                    .is_none(),
                "{var}={val} must disable S3"
            );
        }
        assert!(
            resolve_config_with_env(Some(&valid_s3), |k| (k == "CARGO_NET_OFFLINE").then(|| "false".to_string()))
                .unwrap()
                .is_some()
        );

        // Oversized upload payloads are rejected before reaching S3.
        assert!(prepare_payload_for_upload("blob", &[0u8; 65], 64, 1024).is_err());
        assert!(prepare_payload_for_upload("blob", b"0123456789abcdef", 64, 8).is_err());
        assert!(prepare_payload_for_upload("blob", b"hello", 64, 64).is_ok());

        // Invalid bucket names are rejected.
        for bad_bucket in ["ab", "UPPER", "has/slash", "has..dots", "-leading", "trailing-"] {
            assert!(validate_bucket_name(bad_bucket).is_err(), "{bad_bucket}");
        }
    }

    #[test]
    fn zstd_cap_zip_bomb_and_manifest_validation_reject_malicious_payloads() {
        // Real zstd zip bomb: 2 MiB of zeros compresses to < 200 bytes; streaming cap
        // of 1024 bytes rejects it without allocating 2 MiB.
        let bomb = compress_zstd(&vec![0u8; 2 << 20]).unwrap();
        assert!(bomb.len() < 1024, "expected tiny compressed bomb, got {} bytes", bomb.len());
        let err = decompress_zstd_capped(&bomb, 1024, MAX_MANIFEST_ZSTD_WINDOW_LOG).unwrap_err();
        assert!(err.contains("exceeds cap"), "{err}");

        // Empty and corrupt zstd payloads are rejected.
        assert!(decompress_zstd_capped(&[], 1024, MAX_MANIFEST_ZSTD_WINDOW_LOG).is_err());
        assert!(decompress_zstd_capped(&[0xff, 0xff, 0xff, 0xff], 1024, MAX_MANIFEST_ZSTD_WINDOW_LOG).is_err());

        // Empty slice compresses and round-trips cleanly.
        let empty_zst = compress_zstd(&[]).unwrap();
        assert_eq!(
            decompress_zstd_capped(&empty_zst, 1024, MAX_MANIFEST_ZSTD_WINDOW_LOG).unwrap(),
            Vec::<u8>::new()
        );

        // zstd window_log_max is strictly enforced on streaming decoders.
        let mut enc = zstd::stream::write::Encoder::new(Vec::new(), ZSTD_LEVEL).unwrap();
        enc.window_log(24).unwrap();
        enc.write_all(b"window-log-test").unwrap();
        let big_win = enc.finish().unwrap();
        assert!(
            decompress_zstd_capped(&big_win, 1024, MAX_MANIFEST_ZSTD_WINDOW_LOG).is_err(),
            "frame with window_log=24 must be rejected by window_log_max=23"
        );
        assert_eq!(
            decompress_zstd_capped(&big_win, 1024, MAX_BLOB_ZSTD_WINDOW_LOG).unwrap(),
            b"window-log-test"
        );

        // Streaming writer enforces cap and returns exact BLAKE3 digest.
        let mut sink = Vec::new();
        let (written, digest) =
            decompress_zstd_to_writer(&big_win, 1024, MAX_BLOB_ZSTD_WINDOW_LOG, &mut sink).unwrap();
        assert_eq!(written, 15);
        assert_eq!(sink, b"window-log-test");
        assert_eq!(digest, hash::hex_of(b"window-log-test"));
        let mut bomb_sink = Vec::new();
        assert!(matches!(
            decompress_zstd_to_writer(&bomb, 1024, MAX_BLOB_ZSTD_WINDOW_LOG, &mut bomb_sink),
            Err(BlobWriteError::S3(S3Error::Integrity(ref msg))) if msg.contains("exceeds cap")
        ));

        // Valid round-trip manifest JSON + zstd level 3.
        let blob_sha = hash::hex_of(b"hello world");
        let k2 = "b".repeat(64);
        let m = Manifest {
            crate_name: "demo".into(),
            created: 1_700_000_000,
            compile_ms: 42,
            inputs: vec![("src/lib.rs".into(), blob_sha.clone())],
            env: vec![("FOO".into(), Some("bar".into())), ("UNSET".into(), None)],
            outputs: vec![Output {
                rel: "libdemo.rlib".into(),
                sha: blob_sha.clone(),
                size: 11,
                exec: false,
            }],
            depinfo: Some(("demo.d".into(), blob_sha.clone())),
            stderr: blob_sha.clone(),
            stdout: String::new(),
            final_link: false,
        };
        let encoded = encode_manifest_json(&k2, &m).unwrap();
        let packed = compress_zstd(&encoded).unwrap();
        let unpacked =
            decompress_zstd_capped(&packed, MAX_MANIFEST_DECOMPRESSED, MAX_MANIFEST_ZSTD_WINDOW_LOG).unwrap();
        let (dec_k2, dec_m) = decode_manifest_json(&unpacked).unwrap();
        assert_eq!(dec_k2, k2);
        assert_eq!(dec_m, m);

        // Reject unsafe output paths (`..`, absolute, backslash, NUL).
        for bad_rel in ["../escape.rlib", "/etc/passwd", "sub\\file.rlib", "a\0b.rlib", ""] {
            let mut bad_m = m.clone();
            bad_m.outputs[0].rel = bad_rel.into();
            let raw = encode_manifest_json(&k2, &bad_m).unwrap();
            assert!(decode_manifest_json(&raw).is_err(), "expected rejection for `{bad_rel}`");
        }

        // Reject bad BLAKE3 digest in outputs.
        let mut bad_sha_m = m.clone();
        bad_sha_m.outputs[0].sha = "not-a-valid-blake3".into();
        let raw = encode_manifest_json(&k2, &bad_sha_m).unwrap();
        assert!(decode_manifest_json(&raw).is_err());

        // Reject wrong version or schema.
        let wrong_ver = serde_json::to_vec(&json!({
            "schema": "forge-unit-manifest",
            "version": 99,
            "k2": k2,
            "crate_name": "demo",
            "created": 0,
            "compile_ms": 0,
            "inputs": [],
            "env": [],
            "outputs": [],
            "depinfo": null,
            "stderr": blob_sha,
            "stdout": ""
        }))
        .unwrap();
        assert!(decode_manifest_json(&wrong_ver).is_err());
    }

    #[test]
    fn compressed_download_stream_enforces_byte_cap() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut req = [0u8; 2048];
                let _ = stream.read(&mut req);
                let body = vec![b'x'; 2048];
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.write_all(&body);
                let _ = stream.flush();
            }
        });

        let cfg = resolve_config_with_env(
            Some(&S3StoreConfig {
                bucket: Some("cap-test".into()),
                endpoint: Some(format!("http://{addr}")),
                ..Default::default()
            }),
            |_| None,
        )
        .unwrap()
        .unwrap();
        let client = S3Client::new(cfg);
        let err = client.get_object_capped("v2/blobs/aa/oversized.zst", 512, None).unwrap_err();
        assert!(
            matches!(err, S3Error::Integrity(ref msg) if msg.contains("download size cap")),
            "expected Integrity download size cap error, got {err:?}"
        );
        let _ = handle.join();
    }

    #[test]
    fn operation_timeout_budget_and_slow_drip_timeout() {
        assert_eq!(operation_timeout(30, 0), Duration::from_secs(30));
        assert_eq!(operation_timeout(30, 256 * 1024 - 1), Duration::from_secs(30));
        assert_eq!(operation_timeout(30, 256 * 1024), Duration::from_secs(31));
        assert_eq!(operation_timeout(30, 64 << 20), Duration::from_secs(30 + 256));
        assert_eq!(operation_timeout(1, 2048), Duration::from_secs(1));

        // Slow-drip server sends 1 byte every 150ms (never triggering the 1s
        // per-chunk read_timeout); the outer size-aware tokio::time::timeout
        // must still abort the GET after ~1s instead of hanging for 5 minutes.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_srv = Arc::clone(&stop);
        let handle = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut req = [0u8; 2048];
                let _ = stream.read(&mut req);
                let resp = "HTTP/1.1 200 OK\r\nContent-Length: 2048\r\nConnection: close\r\n\r\n";
                if stream.write_all(resp.as_bytes()).is_ok() {
                    let _ = stream.flush();
                    for _ in 0..2048 {
                        if stop_srv.load(Ordering::Relaxed) {
                            break;
                        }
                        if stream.write_all(b"a").is_err() || stream.flush().is_err() {
                            break;
                        }
                        thread::sleep(Duration::from_millis(150));
                    }
                }
            }
        });

        let cfg = resolve_config_with_env(
            Some(&S3StoreConfig {
                bucket: Some("drip-test".into()),
                endpoint: Some(format!("http://{addr}")),
                timeout_secs: Some(1),
                ..Default::default()
            }),
            |_| None,
        )
        .unwrap()
        .unwrap();
        let client = S3Client::new(cfg);
        let err = client.get_object_capped("v2/blobs/aa/drip.zst", 4096, None).unwrap_err();
        stop.store(true, Ordering::Relaxed);
        let _ = handle.join();
        assert!(
            matches!(err, S3Error::TransportOrRemote(ref msg) if msg.contains("timed out")),
            "expected TransportOrRemote timeout error on slow-drip stream, got {err:?}"
        );
    }

    #[test]
    fn resolve_active_config_ignores_non_s3_config_errors() {
        let dir = std::env::temp_dir().join(format!("forge-s3-active-cfg-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
        }
        let cfg_path = dir.join("config.toml");

        let write_cfg = |content: &str, mode: u32| {
            fs::write(&cfg_path, content).unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&cfg_path, fs::Permissions::from_mode(mode)).unwrap();
            }
            let _ = mode;
        };

        // 1. Bad `[store] max_size` with NO `[store.s3]` and no env bucket -> Ok(None).
        write_cfg("[store]\nmax_size = \"not-a-size\"\n", 0o600);
        assert!(resolve_active_config_with_env(&dir, |_| None).unwrap().is_none());

        // 2. Relative FORGE_HOME with no env bucket -> Ok(None).
        assert!(
            resolve_active_config_with_env(Path::new("relative-forge-home"), |_| None)
                .unwrap()
                .is_none()
        );

        // 3. Untrusted config.toml permissions (0666 on Unix) with no env bucket -> Ok(None).
        #[cfg(unix)]
        {
            write_cfg("[store]\npath = \"/tmp/store\"\n", 0o666);
            assert!(resolve_active_config_with_env(&dir, |_| None).unwrap().is_none());
        }

        // 4. Present AND invalid `[store.s3]` still returns Err (even alongside bad `[store]`).
        write_cfg(
            "[store]\nmax_size = \"not-a-size\"\n\n[store.s3]\nbucket = \"my-cache\"\naccess_key_id = \"nope\"\n",
            0o600,
        );
        let err = resolve_active_config_with_env(&dir, |_| None).unwrap_err();
        assert!(err.contains("not allowed in config.toml"), "{err}");

        // 5. No `[store.s3]`, but invalid `FORGE_STORE_S3_BUCKET` env var still returns Err.
        write_cfg("[store]\nmax_size = \"not-a-size\"\n", 0o600);
        let env_err = resolve_active_config_with_env(&dir, |k| {
            (k == "FORGE_STORE_S3_BUCKET").then(|| "INVALID_UPPER".to_string())
        })
        .unwrap_err();
        assert!(env_err.contains("invalid S3 bucket name"), "{env_err}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sync_upload_env_toggle_and_child_stripping() {
        assert!(is_s3_env(SYNC_UPLOAD_ENV));
        assert!(!sync_upload_requested_with_env(|_| None));
        assert!(!sync_upload_requested_with_env(|k| (k == SYNC_UPLOAD_ENV).then(|| "0".into())));
        assert!(!sync_upload_requested_with_env(|k| (k == SYNC_UPLOAD_ENV).then(|| "false".into())));
        assert!(sync_upload_requested_with_env(|k| (k == SYNC_UPLOAD_ENV).then(|| "1".into())));
        assert!(sync_upload_requested_with_env(|k| (k == SYNC_UPLOAD_ENV).then(|| "true".into())));
    }

    #[test]
    fn background_uploader_drains_concurrently_and_dedups_in_flight_blobs() {
        check_background_drain(false);
    }

    #[test]
    fn background_uploader_never_publishes_manifests_for_a_failed_shared_blob() {
        check_background_drain(true);
    }

    fn check_background_drain(fail_blob: bool) {
        use std::io::{BufRead, BufReader};
        use std::time::Instant;

        const UNITS: u32 = 24;
        const LATENCY: Duration = Duration::from_millis(200);
        #[derive(Default)]
        struct Requests {
            heads: usize,
            blobs: usize,
            blob_ready: bool,
            early_manifest: bool,
            manifests: u32,
            wire_bytes: u64,
            active: usize,
            peak: usize,
        }

        let dir = crate::store::test_dir(if fail_blob { "s3-bg-failed" } else { "s3-bg-upload" });
        let store_root = dir.join("store");
        let queue_dir = dir.join("queue");
        let session = dir.join("session.log");
        fs::write(&session, "").unwrap();
        let store = store::Store::new(&store_root);

        let payload = b"compiled library payload for background uploader";
        let blob_sha = store.ingest_bytes(payload).unwrap();
        let stderr_replay = store.ingest_replay(b"").unwrap();
        let dep_replay = store.ingest_replay(b"liba.rlib: src/lib.rs\n").unwrap();

        let make_manifest = |name: &str| Manifest {
            crate_name: name.into(),
            created: 1_700_000_000,
            compile_ms: 12,
            inputs: vec![("src/lib.rs".into(), blob_sha.clone())],
            env: vec![],
            outputs: vec![Output {
                rel: format!("lib{name}.rlib"),
                sha: blob_sha.clone(),
                size: payload.len() as u64,
                exec: false,
            }],
            depinfo: Some((format!("{name}.d"), dep_replay.clone())),
            stderr: stderr_replay.clone(),
            stdout: String::new(),
            final_link: false,
        };

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_srv = Arc::clone(&stop);
        let srv = thread::spawn(move || {
            let requests = Mutex::new(Requests::default());
            thread::scope(|scope| {
                while !stop_srv.load(Ordering::Relaxed) {
                    let Ok((mut stream, _)) = listener.accept() else {
                        thread::sleep(Duration::from_millis(2));
                        continue;
                    };
                    let requests = &requests;
                    scope.spawn(move || {
                        stream.set_nonblocking(false).unwrap();
                        stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                        let mut reader = BufReader::new(&stream);
                        let mut request = String::new();
                        reader.read_line(&mut request).unwrap();
                        let mut len = 0;
                        for line in reader.by_ref().lines() {
                            let line = line.unwrap();
                            if line.is_empty() {
                                break;
                            }
                            if let Some((name, value)) = line.split_once(':')
                                && name.eq_ignore_ascii_case("content-length")
                            {
                                len = value.trim().parse().unwrap();
                            }
                        }
                        assert_eq!(io::copy(&mut reader.take(len), &mut io::sink()).unwrap(), len);
                        let status = if request.starts_with("HEAD ") {
                            requests.lock().unwrap().heads += 1;
                            "404 Not Found"
                        } else {
                            assert!(request.starts_with("PUT "), "{request}");
                            let blob = request.contains("/v2/blobs/");
                            {
                                let mut req = requests.lock().unwrap();
                                req.active += 1;
                                req.peak = req.peak.max(req.active);
                                if blob {
                                    req.blobs += 1;
                                } else {
                                    assert!(request.contains("/v2/units/"), "{request}");
                                    req.manifests += 1;
                                    req.early_manifest |= !req.blob_ready;
                                }
                            }
                            thread::sleep(LATENCY);
                            let mut req = requests.lock().unwrap();
                            req.active -= 1;
                            if blob && fail_blob {
                                "403 Forbidden"
                            } else {
                                req.blob_ready |= blob;
                                req.wire_bytes += len;
                                "200 OK"
                            }
                        };
                        write!(stream, "HTTP/1.1 {status}\r\nETag: \"ok\"\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
                    });
                }
            });
            requests.into_inner().unwrap()
        });

        let cfg = resolve_config_with_env(
            Some(&S3StoreConfig {
                bucket: Some("bg-test".into()),
                endpoint: Some(format!("http://{addr}")),
                ..Default::default()
            }),
            |k| match k {
                "FORGE_STORE_S3_ACCESS_KEY_ID" => Some("AKTEST".into()),
                "FORGE_STORE_S3_SECRET_ACCESS_KEY" => Some("SKTEST".into()),
                _ => None,
            },
        )
        .unwrap()
        .unwrap();

        // Preload the whole backlog so timing covers only startup and drain,
        // including the race between the last ticket and the finish signal.
        store::create_private_dir_all(&queue_dir).unwrap();
        for i in 0..UNITS {
            let manifest = make_manifest(&format!("crate_{i}"));
            enqueue_upload(&queue_dir, &format!("{i:064x}"), &format!("{:064x}", i + 1), &manifest).unwrap();
        }
        let start = Instant::now();
        BackgroundUploader::start(cfg, store_root, queue_dir.clone(), session.clone()).unwrap().finish();
        let elapsed = start.elapsed();
        stop.store(true, Ordering::Relaxed);
        let req = srv.join().unwrap();

        assert_eq!(req.heads, 1, "one HEAD per shared blob");
        assert_eq!(req.blobs, 1, "one PUT per shared blob");
        assert!(!req.early_manifest, "manifest sent before the shared blob was available");
        let log = fs::read_to_string(&session).unwrap();
        if fail_blob {
            assert_eq!(req.manifests, 0);
            assert_eq!(log.matches("s3-err\t").count(), 1, "{log}");
            assert!(is_breaker_tripped(Some(&session)));
        } else {
            assert_eq!(req.manifests, UNITS);
            let logged: u64 = log.lines().map(|line| line.split('\t').nth(2).unwrap().parse::<u64>().unwrap()).sum();
            assert_eq!(logged, req.wire_bytes, "only the uploader should count the shared blob");
            assert!((2..=UPLOAD_WORKERS).contains(&req.peak), "peak concurrent PUTs: {}", req.peak);
            let serial = LATENCY * UNITS;
            assert!(elapsed < serial / 2, "drain took {elapsed:?}, serial manifests alone take {serial:?}");
            for i in 0..UNITS {
                assert!(log.contains(&format!("s3-put\tcrate_{i}\t")), "{log}");
            }
        }
        assert!(!queue_dir.exists(), "queue dir should be cleaned on finish");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn background_uploader_skips_queued_jobs_once_breaker_is_tripped() {
        use std::sync::atomic::AtomicUsize;

        let dir = crate::store::test_dir("s3-bg-breaker");
        let store_root = dir.join("store");
        let queue_dir = dir.join("queue");
        let session = dir.join("session.log");
        fs::write(&session, "").unwrap();
        let store = store::Store::new(&store_root);

        let blob_sha = store.ingest_bytes(b"payload").unwrap();
        let stderr_replay = store.ingest_replay(b"").unwrap();
        let manifest = Manifest {
            crate_name: "demo".into(),
            created: 1_700_000_000,
            compile_ms: 5,
            inputs: vec![],
            env: vec![],
            outputs: vec![Output {
                rel: "libdemo.rlib".into(),
                sha: blob_sha,
                size: 7,
                exec: false,
            }],
            depinfo: None,
            stderr: stderr_replay,
            stdout: String::new(),
            final_link: false,
        };

        // Pre-trip the circuit breaker before enqueueing: zero HTTP requests should occur.
        assert!(trip_breaker(Some(&session), "simulated outage"));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_srv = Arc::clone(&stop);
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = Arc::clone(&hits);
        let srv = thread::spawn(move || {
            while !stop_srv.load(Ordering::Relaxed) {
                if listener.accept().is_ok() {
                    hits_srv.fetch_add(1, Ordering::Relaxed);
                } else {
                    thread::sleep(Duration::from_millis(5));
                }
            }
        });

        let cfg = resolve_config_with_env(
            Some(&S3StoreConfig {
                bucket: Some("bg-breaker".into()),
                endpoint: Some(format!("http://{addr}")),
                ..Default::default()
            }),
            |k| match k {
                "FORGE_STORE_S3_ACCESS_KEY_ID" => Some("AKTEST".into()),
                "FORGE_STORE_S3_SECRET_ACCESS_KEY" => Some("SKTEST".into()),
                _ => None,
            },
        )
        .unwrap()
        .unwrap();

        let uploader = BackgroundUploader::start(cfg, store_root, queue_dir, session).unwrap();
        enqueue_upload(uploader.queue_dir(), &"a".repeat(64), &"b".repeat(64), &manifest).unwrap();
        uploader.finish();
        stop.store(true, Ordering::Relaxed);
        let _ = srv.join();

        assert_eq!(hits.load(Ordering::Relaxed), 0, "tripped breaker must prevent network traffic");
        let _ = fs::remove_dir_all(&dir);
    }
}
