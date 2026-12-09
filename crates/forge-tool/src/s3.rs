//! Native S3-compatible remote build cache (L2 store).
//!
//! Uses Forge's own SHA-256 implementation (`crate::sha256`) for HMAC-SHA256
//! and AWS Signature Version 4 (`AWS4-HMAC-SHA256`), and invokes the system
//! `curl` (`curl.exe` on Windows) with `--config -` over stdin so credentials,
//! `Authorization` headers, and session tokens never appear in process `argv`.
//!
//! Bucket layout (under optional `<prefix>/`):
//! - Unit manifests: `<prefix>/v2/units/<aa>/<unit_key>.json.lz4`
//! - Content-addressed blobs: `<prefix>/v2/blobs/<aa>/<blob_blake3>.lz4`

use std::collections::{BTreeMap, HashSet};
use std::fmt::{self, Write as _};
use std::fs;
use std::io::{Read, Write as _};
use std::net::Ipv6Addr;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use crate::private_tmp::PrivateDir;
use crate::store::{self, Manifest, Output};
use crate::{hash, sha256};

/// Default request timeout for S3 operations (seconds).
pub const DEFAULT_TIMEOUT_SECS: u64 = 30;
/// Upper bound for configured S3 request timeout (seconds).
pub const MAX_TIMEOUT_SECS: u64 = 600;
/// Default AWS region when neither config nor environment specifies one.
pub const DEFAULT_REGION: &str = "us-east-1";

/// Hard upper bound on decompressed unit manifest JSON size (8 MiB).
pub const MAX_MANIFEST_DECOMPRESSED: usize = 8 << 20;
/// Hard upper bound on compressed unit manifest download size (16 MiB).
pub const MAX_MANIFEST_COMPRESSED: u64 = 16 << 20;
/// Hard upper bound on decompressed blob size (512 MiB).
pub const MAX_BLOB_DECOMPRESSED: usize = 512 << 20;
/// Hard upper bound on compressed blob download size (520 MiB).
pub const MAX_BLOB_COMPRESSED: u64 = 520 << 20;

/// Schema identifier embedded in remote v2 unit manifest JSON payloads.
const REMOTE_MANIFEST_SCHEMA: &str = "forge-unit-manifest";
/// Version number embedded in remote v2 unit manifest JSON payloads.
const REMOTE_MANIFEST_VERSION: u64 = 2;

/// SHA-256 hex digest of an empty payload (`""`).
const EMPTY_PAYLOAD_SHA256: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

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
/// present in `config.toml`; pass them via environment variables only.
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
                    "`store.s3.{key}` is not allowed in config.toml; pass credentials via FORGE_STORE_S3_ACCESS_KEY_ID/FORGE_STORE_S3_SECRET_ACCESS_KEY (or AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY) environment variables"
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
}

impl CredentialSource {
    pub fn label(self) -> &'static str {
        match self {
            CredentialSource::ForgeEnv => "FORGE_STORE_S3_*",
            CredentialSource::AwsEnv => "AWS_*",
        }
    }
}

/// Resolved S3 credentials. Custom [`fmt::Debug`] redacts all secret material.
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
    /// Explicitly configured `read_only` (note: writes are also disabled when `credentials.is_none()`).
    pub read_only_configured: bool,
    pub timeout_secs: u64,
    pub credentials: Option<S3Credentials>,
}

impl ResolvedS3Config {
    /// Effective read-only mode: `true` if explicitly configured OR if no credentials exist.
    pub fn is_read_only(&self) -> bool {
        self.read_only_configured || self.credentials.is_none()
    }

    pub fn display_uri(&self) -> String {
        match &self.prefix {
            Some(p) => format!("s3://{}/{p}", self.bucket),
            None => format!("s3://{}", self.bucket),
        }
    }

    pub fn unit_object_key(&self, unit_key: &str) -> String {
        let shard = unit_key.get(..2).unwrap_or("00");
        self.prefixed_key(&format!("v2/units/{shard}/{unit_key}.json.lz4"))
    }

    pub fn blob_object_key(&self, blob_sha: &str) -> String {
        let shard = blob_sha.get(..2).unwrap_or("00");
        self.prefixed_key(&format!("v2/blobs/{shard}/{blob_sha}.lz4"))
    }

    fn prefixed_key(&self, rel: &str) -> String {
        match &self.prefix {
            Some(p) if !p.is_empty() => format!("{p}/{rel}"),
            _ => rel.to_string(),
        }
    }

    /// Builds `(is_https, host_header, canonical_uri, full_url)` for an object
    /// key, or for the bucket root when `object_key` is empty.
    pub fn target_for_key(&self, object_key: &str) -> (bool, String, String, String) {
        match &self.endpoint {
            None => {
                // Dotted bucket names cannot match AWS's single-label wildcard TLS
                // cert (`*.s3.<region>.amazonaws.com`), so auto-switch to path-style.
                let use_path_style = self.path_style || self.bucket.contains('.');
                let (host, raw_path) = if use_path_style {
                    let host = format!("s3.{}.amazonaws.com", self.region);
                    let path = if object_key.is_empty() {
                        format!("/{}", self.bucket)
                    } else {
                        format!("/{}/{object_key}", self.bucket)
                    };
                    (host, path)
                } else {
                    let host = format!("{}.s3.{}.amazonaws.com", self.bucket, self.region);
                    let path = if object_key.is_empty() {
                        "/".to_string()
                    } else {
                        format!("/{object_key}")
                    };
                    (host, path)
                };
                let canonical_uri = uri_encode_path(&raw_path);
                let url = format!("https://{host}{canonical_uri}");
                (true, host, canonical_uri, url)
            }
            Some(ep) => {
                let scheme = if ep.is_https { "https" } else { "http" };
                let (host, raw_path) = if self.path_style {
                    let host = ep.authority();
                    let path = if object_key.is_empty() {
                        format!("{}/{}", ep.base_path, self.bucket)
                    } else {
                        format!("{}/{}/{object_key}", ep.base_path, self.bucket)
                    };
                    (host, path)
                } else {
                    let host = format!("{}.{}", self.bucket, ep.authority());
                    let path = if object_key.is_empty() {
                        if ep.base_path.is_empty() { "/".to_string() } else { ep.base_path.clone() }
                    } else {
                        format!("{}/{object_key}", ep.base_path)
                    };
                    (host, path)
                };
                let canonical_uri = uri_encode_path(&raw_path);
                let url = format!("{scheme}://{host}{canonical_uri}");
                (ep.is_https, host, canonical_uri, url)
            }
        }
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

    // Resolve credentials without mixing FORGE_STORE_S3_* keys with an unrelated AWS_SESSION_TOKEN.
    let forge_ak = nonempty("FORGE_STORE_S3_ACCESS_KEY_ID");
    let forge_sk = nonempty("FORGE_STORE_S3_SECRET_ACCESS_KEY");
    let forge_st = nonempty("FORGE_STORE_S3_SESSION_TOKEN");
    let aws_ak = nonempty("AWS_ACCESS_KEY_ID");
    let aws_sk = nonempty("AWS_SECRET_ACCESS_KEY");
    let aws_st = nonempty("AWS_SESSION_TOKEN");

    let credentials = if forge_ak.is_some() || forge_sk.is_some() {
        match (forge_ak, forge_sk) {
            (Some(ak), Some(sk)) => Some(S3Credentials {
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
    } else if aws_ak.is_some() || aws_sk.is_some() {
        match (aws_ak, aws_sk) {
            (Some(ak), Some(sk)) => Some(S3Credentials {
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
    } else {
        None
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
        credentials,
    }))
}

/// Resolves the active S3 configuration from `$FORGE_HOME/config.toml` and the
/// current process environment.
pub fn resolve_active_config(home: &Path) -> Result<Option<ResolvedS3Config>, String> {
    let file_cfg = match store::load_trusted_config_strict(home) {
        Ok(Some((_, cfg))) => {
            if let Some(why) = cfg.s3_error {
                return Err(why);
            }
            cfg.s3
        }
        Ok(None) => None,
        Err(why) => return Err(why),
    };
    resolve_config_with_env(file_cfg.as_ref(), |k| std::env::var(k).ok())
}

// ---------------------------------------------------------------------------
// HMAC-SHA256 & AWS Signature Version 4 (AWS4-HMAC-SHA256)
// ---------------------------------------------------------------------------

/// Computes HMAC-SHA256 (RFC 2104) using `crate::sha256::Sha256`.
pub(crate) fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    let mut key_block = [0u8; 64];
    if key.len() > 64 {
        let mut h = sha256::Sha256::new();
        h.update(key);
        key_block[..32].copy_from_slice(&h.finish());
    } else {
        key_block[..key.len()].copy_from_slice(key);
    }

    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= key_block[i];
        opad[i] ^= key_block[i];
    }

    let mut inner = sha256::Sha256::new();
    inner.update(&ipad);
    inner.update(data);
    let inner_digest = inner.finish();

    let mut outer = sha256::Sha256::new();
    outer.update(&opad);
    outer.update(&inner_digest);
    outer.finish()
}

const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";

/// AWS SigV4 `UriEncode`: preserves `A-Z`, `a-z`, `0-9`, `-`, `_`, `.`, `~`
/// (and `/` when `encode_slash` is `false`), percent-encoding everything else
/// with uppercase hex digits.
pub(crate) fn uri_encode(input: &str, encode_slash: bool) -> String {
    let mut out = String::with_capacity(input.len());
    for &b in input.as_bytes() {
        let unreserved = b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~');
        if unreserved || (!encode_slash && b == b'/') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX_UPPER[(b >> 4) as usize] as char);
            out.push(HEX_UPPER[(b & 0x0f) as usize] as char);
        }
    }
    out
}

/// Encodes a URI path for AWS SigV4 (ensures leading `/`, preserves `/`).
pub(crate) fn uri_encode_path(path: &str) -> String {
    let encoded = uri_encode(path, false);
    if encoded.starts_with('/') { encoded } else { format!("/{encoded}") }
}

/// Builds the SigV4 canonical query string from `(key, value)` pairs.
pub(crate) fn canonical_query_string(params: &[(&str, &str)]) -> String {
    if params.is_empty() {
        return String::new();
    }
    let mut encoded: Vec<(String, String)> = params
        .iter()
        .map(|(k, v)| (uri_encode(k, true), uri_encode(v, true)))
        .collect();
    encoded.sort();
    encoded
        .into_iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join("&")
}

/// Formats a Unix timestamp (seconds since 1970-01-01T00:00:00Z) as an AWS
/// ISO-8601 basic UTC timestamp (`YYYYMMDDTHHMMSSZ`).
pub(crate) fn format_amz_date(unix_secs: u64) -> String {
    let days = (unix_secs / 86_400) as i64;
    let rem = unix_secs % 86_400;
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let second = rem % 60;

    // Howard Hinnant's civil-from-days algorithm (Gregorian proleptic calendar).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let year = y + i64::from(m <= 2);

    format!("{year:04}{m:02}{d:02}T{hour:02}{minute:02}{second:02}Z")
}

fn normalize_header_value(v: &str) -> String {
    let mut out = String::with_capacity(v.len());
    let mut prev_space = false;
    for ch in v.trim().chars() {
        if ch == ' ' || ch == '\t' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out
}

/// Output of AWS SigV4 signing (all parts exposed for verification in tests).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SigV4Output {
    pub canonical_request: String,
    pub string_to_sign: String,
    pub signed_headers: String,
    pub signature: String,
    pub authorization: String,
}

/// Computes an AWS Signature Version 4 (`AWS4-HMAC-SHA256`) signature for a
/// request with explicit headers, payload SHA-256 hex digest, and timestamp.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sign_v4(
    method: &str,
    canonical_uri: &str,
    query_params: &[(&str, &str)],
    headers: &[(&str, &str)],
    payload_sha256: &str,
    amz_date: &str,
    region: &str,
    service: &str,
    access_key_id: &str,
    secret_access_key: &str,
) -> SigV4Output {
    let date_stamp = &amz_date[..8];
    let canonical_query = canonical_query_string(query_params);

    let mut hdr_map: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for &(name, val) in headers {
        hdr_map
            .entry(name.to_ascii_lowercase())
            .or_default()
            .push(normalize_header_value(val));
    }

    let mut canonical_headers = String::new();
    let mut signed_names = Vec::with_capacity(hdr_map.len());
    for (name, vals) in &hdr_map {
        canonical_headers.push_str(name);
        canonical_headers.push(':');
        canonical_headers.push_str(&vals.join(","));
        canonical_headers.push('\n');
        signed_names.push(name.as_str());
    }
    let signed_headers = signed_names.join(";");

    let canonical_request = format!(
        "{method}\n{canonical_uri}\n{canonical_query}\n{canonical_headers}\n{signed_headers}\n{payload_sha256}"
    );
    let canonical_request_hash = sha256::hex_of(canonical_request.as_bytes());
    let credential_scope = format!("{date_stamp}/{region}/{service}/aws4_request");
    let string_to_sign =
        format!("AWS4-HMAC-SHA256\n{amz_date}\n{credential_scope}\n{canonical_request_hash}");

    let mut secret_prefixed = Vec::with_capacity(4 + secret_access_key.len());
    secret_prefixed.extend_from_slice(b"AWS4");
    secret_prefixed.extend_from_slice(secret_access_key.as_bytes());
    let k_date = hmac_sha256(&secret_prefixed, date_stamp.as_bytes());
    let k_region = hmac_sha256(&k_date, region.as_bytes());
    let k_service = hmac_sha256(&k_region, service.as_bytes());
    let k_signing = hmac_sha256(&k_service, b"aws4_request");
    let signature = sha256::hex(&hmac_sha256(&k_signing, string_to_sign.as_bytes()));

    let authorization = format!(
        "AWS4-HMAC-SHA256 Credential={access_key_id}/{credential_scope}, SignedHeaders={signed_headers}, Signature={signature}"
    );

    SigV4Output {
        canonical_request,
        string_to_sign,
        signed_headers,
        signature,
        authorization,
    }
}

// ---------------------------------------------------------------------------
// Size-capped LZ4 & Remote Unit Manifest JSON
// ---------------------------------------------------------------------------

/// Compresses `data` with a 4-byte little-endian uncompressed length prefix.
pub fn compress_lz4(data: &[u8]) -> Result<Vec<u8>, String> {
    if data.len() > u32::MAX as usize {
        return Err("payload exceeds LZ4 32-bit size prefix limit".into());
    }
    Ok(lz4_flex::block::compress_prepend_size(data))
}

/// Decompresses an LZ4 size-prepended payload while enforcing `max_uncompressed`
/// BEFORE allocating the output buffer (prevents OOM on malicious size prefixes).
pub fn decompress_lz4_capped(compressed: &[u8], max_uncompressed: usize) -> Result<Vec<u8>, String> {
    if compressed.len() < 4 {
        return Err("truncated LZ4 payload".into());
    }
    let declared_len = u32::from_le_bytes(compressed[..4].try_into().unwrap()) as usize;
    if declared_len > max_uncompressed {
        return Err(format!(
            "LZ4 uncompressed size ({declared_len} bytes) exceeds cap ({max_uncompressed} bytes)"
        ));
    }
    let out = lz4_flex::block::decompress(&compressed[4..], declared_len)
        .map_err(|e| format!("corrupt LZ4 payload: {e}"))?;
    if out.len() != declared_len {
        return Err(format!(
            "LZ4 decompressed length mismatch: expected {declared_len}, got {}",
            out.len()
        ));
    }
    Ok(out)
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
// Curl Transport (`--config -` over stdin — zero secrets in argv)
// ---------------------------------------------------------------------------

/// Escapes a value for a double-quoted parameter in curl's `--config -` input.
fn curl_quote(s: &str) -> Result<String, String> {
    if s.contains(['\r', '\n', '\0']) {
        return Err("curl config parameter contains forbidden control character".into());
    }
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            c => out.push(c),
        }
    }
    out.push('"');
    Ok(out)
}

/// Locates `curl` (on Windows prefers `%SystemRoot%\System32\curl.exe`, then `curl.exe` on `PATH`).
fn curl_binary() -> PathBuf {
    #[cfg(windows)]
    {
        if let Some(root) = std::env::var_os("SystemRoot") {
            let sys_curl = PathBuf::from(root).join("System32").join("curl.exe");
            if sys_curl.is_file() {
                return sys_curl;
            }
        }
        PathBuf::from("curl.exe")
    }
    #[cfg(not(windows))]
    {
        PathBuf::from("curl")
    }
}

/// Builds the non-sensitive `curl` CLI arguments. `-q` is always first so
/// `~/.curlrc` is ignored; `--proto` enforces HTTPS (+ TLS 1.2+) by default.
pub(crate) fn curl_cli_args(is_https: bool) -> &'static [&'static str] {
    if is_https {
        &["-q", "--proto", "=https", "--tlsv1.2", "--config", "-"]
    } else {
        &["-q", "--proto", "=http", "--config", "-"]
    }
}

/// Classification of an S3 failure so callers know whether to trip the
/// per-build circuit breaker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum S3Error {
    /// Network, DNS, TLS, timeout, auth (401/403), 5xx, or missing curl.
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

/// Raw HTTP response returned by [`S3Client::request`].
#[derive(Debug)]
struct HttpResponse {
    status: u16,
    body: Vec<u8>,
}

/// Extracts a short `<Code>...</Code>` hint from an S3 XML error body, if any.
fn extract_s3_error_code(body: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(&body[..body.len().min(2048)]).ok()?;
    let start = text.find("<Code>")? + "<Code>".len();
    let end = text[start..].find("</Code>")?;
    let code = text[start..start + end].trim();
    (!code.is_empty() && code.len() <= 64 && code.bytes().all(|b| b.is_ascii_graphic())).then(|| code.to_string())
}

/// Native S3-compatible remote cache client.
#[derive(Clone, Debug)]
pub struct S3Client {
    config: ResolvedS3Config,
    curl_bin: PathBuf,
}

impl S3Client {
    pub fn new(config: ResolvedS3Config) -> Self {
        Self {
            config,
            curl_bin: curl_binary(),
        }
    }

    pub fn is_read_only(&self) -> bool {
        self.config.is_read_only()
    }

    pub fn has_credentials(&self) -> bool {
        self.config.credentials.is_some()
    }

    /// Executes a signed (or unsigned, when anonymous) `HEAD` against the bucket root.
    pub fn head_bucket(&self) -> Result<u16, S3Error> {
        let resp = self.request("HEAD", "", None, 4096)?;
        Ok(resp.status)
    }

    /// Probes a synthetic missing key (`<prefix>/v2/.forge-s3-check-missing`)
    /// via `HEAD` to confirm S3 returns HTTP 404 rather than 403 (which occurs
    /// when `s3:ListBucket` is missing on the IAM policy).
    pub fn head_missing_probe(&self) -> Result<u16, S3Error> {
        let key = self.config.prefixed_key("v2/.forge-s3-check-missing");
        let resp = self.request("HEAD", &key, None, 4096)?;
        Ok(resp.status)
    }

    /// Checks whether a blob object already exists in S3 (`HEAD`).
    pub fn head_blob(&self, blob_sha: &str) -> Result<bool, S3Error> {
        if !store::valid_blob_id(blob_sha) {
            return Err(S3Error::Integrity("invalid blob digest".into()));
        }
        let key = self.config.blob_object_key(blob_sha);
        let resp = self.request("HEAD", &key, None, 4096)?;
        match resp.status {
            200..=299 => Ok(true),
            404 => Ok(false),
            code => Err(S3Error::TransportOrRemote(format_http_error("HEAD", code, &resp.body))),
        }
    }

    /// Downloads, LZ4-decompresses (with size cap), and strictly validates a
    /// unit manifest from S3. Returns `Ok(None)` on HTTP 404.
    pub fn get_unit_manifest(&self, unit_key: &str) -> Result<Option<(String, Manifest, u64)>, S3Error> {
        if !store::valid_blob_id(unit_key) {
            return Err(S3Error::Integrity("invalid unit key".into()));
        }
        let key = self.config.unit_object_key(unit_key);
        let resp = self.request("GET", &key, None, MAX_MANIFEST_COMPRESSED)?;
        match resp.status {
            200 => {
                let wire_bytes = resp.body.len() as u64;
                let json_bytes = decompress_lz4_capped(&resp.body, MAX_MANIFEST_DECOMPRESSED)
                    .map_err(S3Error::Integrity)?;
                let (k2, manifest) = decode_manifest_json(&json_bytes).map_err(S3Error::Integrity)?;
                Ok(Some((k2, manifest, wire_bytes)))
            }
            404 => Ok(None),
            code => Err(S3Error::TransportOrRemote(format_http_error("GET", code, &resp.body))),
        }
    }

    /// Uploads an LZ4-compressed v2 unit manifest JSON to S3 (`PUT`).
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
        let resp = self.request("PUT", &key, Some(&compressed), 4096)?;
        match resp.status {
            200..=299 => Ok(wire_bytes),
            code => Err(S3Error::TransportOrRemote(format_http_error("PUT", code, &resp.body))),
        }
    }

    /// Downloads, LZ4-decompresses (with size cap), and verifies the BLAKE3
    /// digest of a blob from S3. Returns `Ok(None)` on HTTP 404.
    pub fn get_blob(&self, blob_sha: &str, expected_size: Option<u64>) -> Result<Option<(Vec<u8>, u64)>, S3Error> {
        if !store::valid_blob_id(blob_sha) {
            return Err(S3Error::Integrity("invalid blob digest".into()));
        }
        let max_decompressed = match expected_size {
            Some(sz) if sz > MAX_BLOB_DECOMPRESSED as u64 => {
                return Err(S3Error::Integrity(format!(
                    "expected blob size {sz} exceeds limit {MAX_BLOB_DECOMPRESSED}"
                )));
            }
            Some(sz) => sz as usize,
            None => MAX_BLOB_DECOMPRESSED,
        };
        let key = self.config.blob_object_key(blob_sha);
        let resp = self.request("GET", &key, None, MAX_BLOB_COMPRESSED)?;
        match resp.status {
            200 => {
                let wire_bytes = resp.body.len() as u64;
                let bytes = decompress_lz4_capped(&resp.body, max_decompressed)
                    .map_err(S3Error::Integrity)?;
                if let Some(sz) = expected_size
                    && bytes.len() as u64 != sz
                {
                    return Err(S3Error::Integrity(format!(
                        "blob {blob_sha} size mismatch: expected {sz}, got {}",
                        bytes.len()
                    )));
                }
                if !hash::matches(&bytes, blob_sha) {
                    return Err(S3Error::Integrity(format!(
                        "blob {blob_sha} failed BLAKE3 verification after download"
                    )));
                }
                Ok(Some((bytes, wire_bytes)))
            }
            404 => Ok(None),
            code => Err(S3Error::TransportOrRemote(format_http_error("GET", code, &resp.body))),
        }
    }

    /// Compresses `raw_bytes` with LZ4 and uploads them to S3 under `blob_sha`.
    /// Refuses blobs exceeding [`MAX_BLOB_DECOMPRESSED`] / [`MAX_BLOB_COMPRESSED`]
    /// so unreadable objects are never uploaded to the bucket.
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
        let resp = self.request("PUT", &key, Some(&compressed), 4096)?;
        match resp.status {
            200..=299 => Ok(wire_bytes),
            code => Err(S3Error::TransportOrRemote(format_http_error("PUT", code, &resp.body))),
        }
    }

    fn request(
        &self,
        method: &str,
        object_key: &str,
        body: Option<&[u8]>,
        max_response_bytes: u64,
    ) -> Result<HttpResponse, S3Error> {
        let (is_https, host_header, canonical_uri, full_url) = self.config.target_for_key(object_key);
        let payload_sha256 = match body {
            Some(bytes) if !bytes.is_empty() => sha256::hex_of(bytes),
            _ => EMPTY_PAYLOAD_SHA256.to_string(),
        };

        let now_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let amz_date = format_amz_date(now_secs);

        // Headers sent via curl `--config -` stdin (never in process argv).
        let mut send_headers: Vec<(String, String)> = Vec::new();
        send_headers.push(("x-amz-content-sha256".into(), payload_sha256.clone()));
        send_headers.push(("x-amz-date".into(), amz_date.clone()));
        if body.is_some() {
            send_headers.push(("content-type".into(), "application/octet-stream".into()));
        }
        if let Some(creds) = &self.config.credentials {
            if let Some(token) = &creds.session_token {
                send_headers.push(("x-amz-security-token".into(), token.clone()));
            }
            let mut sig_headers: Vec<(&str, &str)> = Vec::with_capacity(send_headers.len() + 1);
            sig_headers.push(("host", &host_header));
            for (k, v) in &send_headers {
                sig_headers.push((k.as_str(), v.as_str()));
            }
            let sig = sign_v4(
                method,
                &canonical_uri,
                &[],
                &sig_headers,
                &payload_sha256,
                &amz_date,
                &self.config.region,
                "s3",
                &creds.access_key_id,
                &creds.secret_access_key,
            );
            send_headers.push(("authorization".into(), sig.authorization));
        }

        let dir = PrivateDir::new("s3")
            .map_err(|e| S3Error::TransportOrRemote(format!("cannot create private temp dir: {e}")))?;
        let resp_path = dir.path().join("resp.bin");
        // Pre-create private 0600 output file so curl writes into our owned file.
        drop(
            dir.create_file("resp.bin")
                .map_err(|e| S3Error::TransportOrRemote(format!("cannot create response file: {e}")))?,
        );

        let upload_path = if let Some(bytes) = body {
            let mut f = dir
                .create_file("req.bin")
                .map_err(|e| S3Error::TransportOrRemote(format!("cannot create upload file: {e}")))?;
            f.write_all(bytes)
                .map_err(|e| S3Error::TransportOrRemote(format!("cannot write upload file: {e}")))?;
            Some(dir.path().join("req.bin"))
        } else {
            None
        };

        let config_text = build_curl_config(
            method,
            &full_url,
            &send_headers,
            &resp_path,
            upload_path.as_deref(),
            self.config.timeout_secs,
            max_response_bytes,
        )
        .map_err(S3Error::TransportOrRemote)?;

        let mut child = Command::new(&self.curl_bin)
            .args(curl_cli_args(is_https))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| S3Error::TransportOrRemote(format!("cannot spawn curl: {e}")))?;

        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(config_text.as_bytes());
        }
        let out = child
            .wait_with_output()
            .map_err(|e| S3Error::TransportOrRemote(format!("curl failed: {e}")))?;

        if !out.status.success() {
            // Exit code 63 is CURLE_FILESIZE_EXCEEDED (`max-filesize`).
            if out.status.code() == Some(63) {
                return Err(S3Error::Integrity(format!(
                    "remote object exceeds download size cap ({max_response_bytes} bytes)"
                )));
            }
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            return Err(S3Error::TransportOrRemote(if stderr.is_empty() {
                format!("curl exited with status {}", out.status)
            } else {
                format!("curl: {stderr}")
            }));
        }

        let status_str = String::from_utf8_lossy(&out.stdout);
        let status: u16 = status_str
            .trim()
            .parse()
            .map_err(|_| S3Error::TransportOrRemote(format!("unexpected curl HTTP status `{}`", status_str.trim())))?;
        if status == 0 {
            return Err(S3Error::TransportOrRemote("no HTTP response received from S3 endpoint".into()));
        }

        let resp_body = if method == "HEAD" {
            Vec::new()
        } else {
            let f = fs::File::open(&resp_path)
                .map_err(|e| S3Error::TransportOrRemote(format!("cannot read S3 response: {e}")))?;
            let mut buf = Vec::new();
            f.take(max_response_bytes.saturating_add(1))
                .read_to_end(&mut buf)
                .map_err(|e| S3Error::TransportOrRemote(format!("cannot read S3 response: {e}")))?;
            if buf.len() as u64 > max_response_bytes {
                return Err(S3Error::Integrity(format!(
                    "remote object exceeds download size cap ({max_response_bytes} bytes)"
                )));
            }
            buf
        };

        Ok(HttpResponse { status, body: resp_body })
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
    let compressed = compress_lz4(raw_bytes).map_err(S3Error::Integrity)?;
    if compressed.len() as u64 > max_compressed {
        return Err(S3Error::Integrity(format!(
            "compressed {label} size ({} bytes) exceeds remote upload cap ({max_compressed} bytes)",
            compressed.len()
        )));
    }
    Ok(compressed)
}

fn format_http_error(method: &str, status: u16, body: &[u8]) -> String {
    let hint = if status == 403 && matches!(method, "HEAD" | "GET") {
        "; check credentials and ensure s3:ListBucket is granted so missing keys return 404"
    } else {
        ""
    };
    match extract_s3_error_code(body) {
        Some(code) => format!("S3 {method} failed with HTTP {status} ({code}{hint})"),
        None if !hint.is_empty() => format!("S3 {method} failed with HTTP {status} ({})", &hint[2..]),
        None => format!("S3 {method} failed with HTTP {status}"),
    }
}

/// Builds curl `--config -` text delivered over stdin.
pub(crate) fn build_curl_config(
    method: &str,
    url: &str,
    headers: &[(String, String)],
    output_path: &Path,
    upload_path: Option<&Path>,
    timeout_secs: u64,
    max_filesize: u64,
) -> Result<String, String> {
    let connect_timeout = timeout_secs.clamp(1, 15);
    let out_str = output_path
        .to_str()
        .ok_or("temporary response path is not valid UTF-8")?;

    let mut cfg = String::with_capacity(512);
    cfg.push_str("silent\n");
    cfg.push_str("show-error\n");
    let _ = writeln!(cfg, "connect-timeout = {connect_timeout}");
    cfg.push_str("speed-limit = 1024\n");
    let _ = writeln!(cfg, "speed-time = {timeout_secs}");
    cfg.push_str("max-redirs = 0\n");
    if method == "HEAD" {
        cfg.push_str("head\n");
    } else {
        let _ = writeln!(cfg, "request = {}", curl_quote(method)?);
    }
    if method == "GET" && max_filesize > 0 {
        let _ = writeln!(cfg, "max-filesize = {max_filesize}");
    }
    if let Some(up) = upload_path {
        let up_str = up.to_str().ok_or("temporary upload path is not valid UTF-8")?;
        let _ = writeln!(cfg, "upload-file = {}", curl_quote(up_str)?);
        // Disable `Expect: 100-continue` so PUT never stalls 1s on servers that skip 100.
        cfg.push_str("header = \"Expect:\"\n");
    }
    let _ = writeln!(cfg, "output = {}", curl_quote(out_str)?);
    cfg.push_str("write-out = \"%{http_code}\"\n");
    for (k, v) in headers {
        let line = format!("{k}: {v}");
        let _ = writeln!(cfg, "header = {}", curl_quote(&line)?);
    }
    let _ = writeln!(cfg, "url = {}", curl_quote(url)?);
    Ok(cfg)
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

/// Environment variables owned by the S3 remote cache (never hashed into unit
/// cache keys and stripped from child `rustc` / `rustdoc` processes).
pub const S3_ENV_PREFIX: &str = "FORGE_STORE_S3_";

/// Returns `true` if `name` is an S3 remote-cache configuration variable.
pub fn is_s3_env(name: &str) -> bool {
    name.starts_with(S3_ENV_PREFIX)
}

/// Removes `FORGE_STORE_S3_*` settings and credentials from a child `Command`
/// (e.g. `rustc`, `rustdoc`) without mutating the wrapper's own environment.
///
/// `AWS_*` variables are intentionally NOT stripped so crates reading
/// `option_env!("AWS_*")` and `rustdoc` doctests behave identically to `cargo`.
pub fn strip_child_env(cmd: &mut Command) {
    for (key, _) in std::env::vars_os() {
        if key.to_str().is_some_and(is_s3_env) {
            cmd.env_remove(key);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::StoreConfig;

    #[test]
    fn hmac_sha256_rfc4231_vectors() {
        // RFC 4231 Test Case 1
        assert_eq!(
            sha256::hex(&hmac_sha256(&[0x0b; 20], b"Hi There")),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );
        // RFC 4231 Test Case 2
        assert_eq!(
            sha256::hex(&hmac_sha256(b"Jefe", b"what do ya want for nothing?")),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        // RFC 4231 Test Case 3
        assert_eq!(
            sha256::hex(&hmac_sha256(&[0xaa; 20], &[0xdd; 50])),
            "773ea91e36800e46854db8ebd09181a72959098b3ef8c122d9635514ced565fe"
        );
        // RFC 4231 Test Case 6 (key longer than 64-byte block size)
        assert_eq!(
            sha256::hex(&hmac_sha256(&[0xaa; 131], b"Test Using Larger Than Block-Size Key - Hash Key First")),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );
        // RFC 4231 Test Case 7 (long key + long message)
        assert_eq!(
            sha256::hex(&hmac_sha256(
                &[0xaa; 131],
                b"This is a test using a larger than block-size key and a larger than block-size data. The key needs to be hashed before being used by the HMAC algorithm."
            )),
            "9b09ffa71b942fcb27635fbcd5b0e944bfdc63644f0713938a7f51535c3a35e2"
        );
    }

    #[test]
    fn aws_sigv4_official_s3_get_object_vector() {
        // Official AWS S3 SigV4 "Example: GET Object" vector.
        let out = sign_v4(
            "GET",
            "/test.txt",
            &[],
            &[
                ("Host", "examplebucket.s3.amazonaws.com"),
                ("Range", "bytes=0-9"),
                ("x-amz-content-sha256", EMPTY_PAYLOAD_SHA256),
                ("x-amz-date", "20130524T000000Z"),
            ],
            EMPTY_PAYLOAD_SHA256,
            "20130524T000000Z",
            "us-east-1",
            "s3",
            "AKIAIOSFODNN7EXAMPLE",
            "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        );
        assert_eq!(out.signed_headers, "host;range;x-amz-content-sha256;x-amz-date");
        assert_eq!(
            out.signature,
            "f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41"
        );
        assert_eq!(
            out.authorization,
            "AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request, SignedHeaders=host;range;x-amz-content-sha256;x-amz-date, Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41"
        );
    }

    #[test]
    fn aws_sigv4_official_s3_put_object_vector() {
        // Official AWS S3 SigV4 "Example: PUT Object" vector (tests URI encoding of `$` and payload hash).
        let payload = b"Welcome to Amazon S3.";
        let payload_hash = sha256::hex_of(payload);
        assert_eq!(
            payload_hash,
            "44ce7dd67c959e0d3524ffac1771dfbba87d2b6b4b4e99e42034a8b803f8b072"
        );
        let uri = uri_encode_path("/test$file.text");
        assert_eq!(uri, "/test%24file.text");
        let out = sign_v4(
            "PUT",
            &uri,
            &[],
            &[
                ("Host", "examplebucket.s3.amazonaws.com"),
                ("Date", "Fri, 24 May 2013 00:00:00 GMT"),
                ("x-amz-content-sha256", &payload_hash),
                ("x-amz-date", "20130524T000000Z"),
                ("x-amz-storage-class", "REDUCED_REDUNDANCY"),
            ],
            &payload_hash,
            "20130524T000000Z",
            "us-east-1",
            "s3",
            "AKIAIOSFODNN7EXAMPLE",
            "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        );
        assert_eq!(
            out.signed_headers,
            "date;host;x-amz-content-sha256;x-amz-date;x-amz-storage-class"
        );
        assert_eq!(
            out.signature,
            "98ad721746da40c64f1a55b78f14c238d841ea1380cd77a1b5971af0ece108bd"
        );
    }

    #[test]
    fn aws_sigv4_official_query_and_sts_token_vectors() {
        // Official AWS SigV4 General Reference example (canonical query string).
        let out = sign_v4(
            "GET",
            "/",
            &[("Version", "2010-05-08"), ("Action", "ListUsers")],
            &[
                ("Content-Type", "application/x-www-form-urlencoded; charset=utf-8"),
                ("Host", "iam.amazonaws.com"),
                ("X-Amz-Date", "20150830T123600Z"),
            ],
            EMPTY_PAYLOAD_SHA256,
            "20150830T123600Z",
            "us-east-1",
            "iam",
            "AKIDEXAMPLE",
            "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
        );
        assert_eq!(
            out.signature,
            "5d672d79c15b13162d9279b0855cfba6789a8edb4c82c400e06b5924a6f2b5d7"
        );

        // Verify STS session token is included in signed headers and changes signature.
        let without_tok = sign_v4(
            "GET",
            "/v2/blobs/aa/bb",
            &[],
            &[
                ("host", "cache.s3.us-east-1.amazonaws.com"),
                ("x-amz-content-sha256", EMPTY_PAYLOAD_SHA256),
                ("x-amz-date", "20260101T000000Z"),
            ],
            EMPTY_PAYLOAD_SHA256,
            "20260101T000000Z",
            "us-east-1",
            "s3",
            "AKIAEXAMPLE",
            "SECRETEXAMPLE",
        );
        let with_tok = sign_v4(
            "GET",
            "/v2/blobs/aa/bb",
            &[],
            &[
                ("host", "cache.s3.us-east-1.amazonaws.com"),
                ("x-amz-content-sha256", EMPTY_PAYLOAD_SHA256),
                ("x-amz-date", "20260101T000000Z"),
                ("x-amz-security-token", "FwoGZXIvYXdzEBYaDTestToken"),
            ],
            EMPTY_PAYLOAD_SHA256,
            "20260101T000000Z",
            "us-east-1",
            "s3",
            "AKIAEXAMPLE",
            "SECRETEXAMPLE",
        );
        assert!(with_tok.signed_headers.contains("x-amz-security-token"));
        assert_ne!(without_tok.signature, with_tok.signature);
    }

    #[test]
    fn utc_date_formatting_matches_known_timestamps() {
        assert_eq!(format_amz_date(0), "19700101T000000Z");
        assert_eq!(format_amz_date(1_369_353_600), "20130524T000000Z");
        assert_eq!(format_amz_date(1_440_938_160), "20150830T123600Z");
        assert_eq!(format_amz_date(1_709_210_096), "20240229T123456Z"); // leap day
    }

    #[test]
    fn url_construction_virtual_hosted_path_style_and_custom_endpoints() {
        let resolve = |cfg: S3StoreConfig| resolve_config_with_env(Some(&cfg), |_| None).unwrap().unwrap();

        // Standard AWS virtual-hosted (default when no custom endpoint).
        let aws = resolve(S3StoreConfig {
            bucket: Some("my-cache".into()),
            region: Some("eu-west-1".into()),
            prefix: Some("/ci/rust/".into()),
            ..Default::default()
        });
        assert!(!aws.path_style);
        let key = aws.unit_object_key(&"a".repeat(64));
        assert_eq!(key, format!("ci/rust/v2/units/aa/{}.json.lz4", "a".repeat(64)));
        let (https, host, uri, url) = aws.target_for_key(&key);
        assert!(https);
        assert_eq!(host, "my-cache.s3.eu-west-1.amazonaws.com");
        assert_eq!(uri, format!("/{key}"));
        assert_eq!(url, format!("https://my-cache.s3.eu-west-1.amazonaws.com/{key}"));

        // Standard AWS explicit path-style.
        let aws_ps = resolve(S3StoreConfig {
            bucket: Some("my-cache".into()),
            region: Some("us-east-1".into()),
            path_style: Some(true),
            ..Default::default()
        });
        let (_, host, uri, url) = aws_ps.target_for_key("v2/blobs/ab/deadbeef.lz4");
        assert_eq!(host, "s3.us-east-1.amazonaws.com");
        assert_eq!(uri, "/my-cache/v2/blobs/ab/deadbeef.lz4");
        assert_eq!(url, "https://s3.us-east-1.amazonaws.com/my-cache/v2/blobs/ab/deadbeef.lz4");

        // AWS S3 bucket with dots auto-switches to path-style to avoid TLS wildcard mismatch.
        let aws_dotted = resolve(S3StoreConfig {
            bucket: Some("my.dotted.cache".into()),
            region: Some("us-east-1".into()),
            ..Default::default()
        });
        assert!(aws_dotted.path_style);
        let (https, host, uri, url) = aws_dotted.target_for_key("v2/blobs/ab/deadbeef.lz4");
        assert!(https);
        assert_eq!(host, "s3.us-east-1.amazonaws.com");
        assert_eq!(uri, "/my.dotted.cache/v2/blobs/ab/deadbeef.lz4");
        assert_eq!(url, "https://s3.us-east-1.amazonaws.com/my.dotted.cache/v2/blobs/ab/deadbeef.lz4");

        // Cloudflare R2 custom endpoint defaults to path-style.
        let r2 = resolve(S3StoreConfig {
            bucket: Some("forge-builds".into()),
            region: Some("auto".into()),
            endpoint: Some("https://acct123.r2.cloudflarestorage.com/".into()),
            ..Default::default()
        });
        assert!(r2.path_style);
        let (https, host, uri, url) = r2.target_for_key("v2/blobs/00/abc.lz4");
        assert!(https);
        assert_eq!(host, "acct123.r2.cloudflarestorage.com");
        assert_eq!(uri, "/forge-builds/v2/blobs/00/abc.lz4");
        assert_eq!(url, "https://acct123.r2.cloudflarestorage.com/forge-builds/v2/blobs/00/abc.lz4");

        // Local MinIO on 127.0.0.1 HTTP allowed without explicit allow_http.
        let minio = resolve(S3StoreConfig {
            bucket: Some("dev-cache".into()),
            endpoint: Some("http://127.0.0.1:9000".into()),
            ..Default::default()
        });
        assert!(minio.path_style);
        let (https, host, uri, url) = minio.target_for_key("");
        assert!(!https);
        assert_eq!(host, "127.0.0.1:9000");
        assert_eq!(uri, "/dev-cache");
        assert_eq!(url, "http://127.0.0.1:9000/dev-cache");

        // Custom endpoint with explicit path_style = false (virtual-hosted).
        let vh = resolve(S3StoreConfig {
            bucket: Some("team-cache".into()),
            endpoint: Some("https://s3.us-west-004.backblazeb2.com:443".into()),
            path_style: Some(false),
            ..Default::default()
        });
        let (https, host, uri, url) = vh.target_for_key("v2/units/aa/key.json.lz4");
        assert!(https);
        assert_eq!(host, "team-cache.s3.us-west-004.backblazeb2.com");
        assert_eq!(uri, "/v2/units/aa/key.json.lz4");
        assert_eq!(url, "https://team-cache.s3.us-west-004.backblazeb2.com/v2/units/aa/key.json.lz4");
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
    fn curl_args_and_config_keep_secrets_off_argv() {
        let https_args = curl_cli_args(true);
        assert_eq!(https_args[0], "-q");
        assert!(https_args.contains(&"--proto"));
        assert!(https_args.contains(&"=https"));
        assert!(https_args.contains(&"--tlsv1.2"));
        assert!(https_args.ends_with(&["--config", "-"]));

        let http_args = curl_cli_args(false);
        assert_eq!(http_args[0], "-q");
        assert!(http_args.contains(&"=http"));
        assert!(http_args.ends_with(&["--config", "-"]));

        let cfg = build_curl_config(
            "PUT",
            "https://cache.s3.us-east-1.amazonaws.com/v2/blobs/aa/bb.lz4",
            &[("authorization".into(), "AWS4-HMAC-SHA256 SecretSig".into())],
            Path::new("/tmp/resp.bin"),
            Some(Path::new("/tmp/req.bin")),
            30,
            4096,
        )
        .unwrap();
        assert!(cfg.contains("connect-timeout = 15"), "{cfg}");
        assert!(cfg.contains("speed-limit = 1024"), "{cfg}");
        assert!(cfg.contains("speed-time = 30"), "{cfg}");
        assert!(!cfg.contains("max-time"), "{cfg}");
        assert!(cfg.contains("header = \"Expect:\""));
        assert!(cfg.contains("max-redirs = 0"));
        assert!(cfg.contains("authorization: AWS4-HMAC-SHA256 SecretSig"));
        let short_cfg = build_curl_config(
            "GET",
            "https://example.com/x",
            &[],
            Path::new("/tmp/resp.bin"),
            None,
            5,
            4096,
        )
        .unwrap();
        assert!(short_cfg.contains("connect-timeout = 5"), "{short_cfg}");
        assert!(short_cfg.contains("speed-time = 5"), "{short_cfg}");
        // Reject CRLF injection into headers.
        assert!(
            build_curl_config(
                "GET",
                "https://example.com/x",
                &[("x-test".into(), "a\r\nb".into())],
                Path::new("/tmp/resp.bin"),
                None,
                30,
                4096,
            )
            .is_err()
        );
    }

    #[test]
    fn lz4_cap_and_manifest_validation_reject_malicious_payloads() {
        // Oversized size prefix (e.g. 500 MiB claimed in a 10-byte payload) is rejected before allocation.
        let mut fake = (500u32 << 20).to_le_bytes().to_vec();
        fake.extend_from_slice(&[0u8; 16]);
        let err = decompress_lz4_capped(&fake, MAX_MANIFEST_DECOMPRESSED).unwrap_err();
        assert!(err.contains("exceeds cap"), "{err}");

        // Truncated / corrupt LZ4 rejected.
        assert!(decompress_lz4_capped(&[1, 2], 1024).is_err());
        let mut corrupt = 100u32.to_le_bytes().to_vec();
        corrupt.extend_from_slice(&[0xff, 0xff, 0xff]);
        assert!(decompress_lz4_capped(&corrupt, 1024).is_err());

        // Valid round-trip manifest JSON + LZ4.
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
        };
        let encoded = encode_manifest_json(&k2, &m).unwrap();
        let packed = compress_lz4(&encoded).unwrap();
        let unpacked = decompress_lz4_capped(&packed, MAX_MANIFEST_DECOMPRESSED).unwrap();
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
}
