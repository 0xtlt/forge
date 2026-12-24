//! Native S3-compatible remote build cache (`object_store` + zstd over a lazy Tokio runtime).
//! Layout: `<prefix>/v2/units/<aa>/<unit_key>.json.zst` and `<prefix>/v2/blobs/<aa>/<blob_blake3>.zst`.

use std::collections::{BTreeMap, HashSet};
use std::fmt::{self, Write as _};
use std::fs;
use std::io::{self, Read, Write as _};
use std::net::Ipv6Addr;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::Duration;

use bytes::Bytes;
use futures_util::StreamExt;
use object_store::aws::{AmazonS3, AmazonS3Builder, AmazonS3ConfigKey};
use object_store::path::Path as ObjectPath;
use object_store::{BackoffConfig, ClientOptions, ObjectStore, ObjectStoreExt, PutPayload, RetryConfig};
use serde_json::{Value, json};

use crate::store::{self, Manifest, Output};

pub const DEFAULT_TIMEOUT_SECS: u64 = 30;
pub const MAX_TIMEOUT_SECS: u64 = 600;
/// Assumed minimum transfer rate (256 KiB/s) for size-aware total timeout budgets.
const MIN_TRANSFER_BYTES_PER_SEC: u64 = 256 * 1024;
pub const DEFAULT_REGION: &str = "us-east-1";
pub const ZSTD_LEVEL: i32 = 3;
pub const MAX_MANIFEST_ZSTD_WINDOW_LOG: u32 = 23;
pub const MAX_BLOB_ZSTD_WINDOW_LOG: u32 = 25;

pub const MAX_MANIFEST_DECOMPRESSED: usize = 8 << 20;
pub const MAX_MANIFEST_COMPRESSED: u64 = 16 << 20;
pub const MAX_BLOB_DECOMPRESSED: usize = 512 << 20;
pub const MAX_BLOB_COMPRESSED: u64 = 520 << 20;

const MULTIPART_THRESHOLD: usize = 16 << 20;
const MULTIPART_CHUNK_SIZE: usize = 8 << 20;
const REMOTE_MANIFEST_SCHEMA: &str = "forge-unit-manifest";
const REMOTE_MANIFEST_VERSION: u64 = 2;

/// Keys rejected in `$FORGE_HOME/config.toml` under `[store.s3]` (credentials belong in env/AWS chain).
const FORBIDDEN_SECRET_KEYS: &[&str] = &[
    "access_key_id", "secret_access_key", "session_token",
    "aws_access_key_id", "aws_secret_access_key", "aws_session_token",
    "access_key", "secret_key", "token", "credentials",
];

/// Persistent `[store.s3]` settings in `$FORGE_HOME/config.toml` (credentials are intentionally excluded).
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
        self.bucket.is_none() && self.region.is_none() && self.endpoint.is_none() && self.prefix.is_none()
            && self.path_style.is_none() && self.read_only.is_none() && self.allow_http.is_none() && self.timeout_secs.is_none()
    }

    pub fn parse_table(table: &dyn toml_edit::TableLike) -> Result<S3StoreConfig, String> {
        let mut cfg = S3StoreConfig::default();
        for (key, item) in table.iter() {
            if FORBIDDEN_SECRET_KEYS.iter().any(|k| key.eq_ignore_ascii_case(k)) {
                return Err(format!(
                    "`store.s3.{key}` is not allowed in config.toml; pass credentials via FORGE_STORE_S3_ACCESS_KEY_ID/FORGE_STORE_S3_SECRET_ACCESS_KEY (or the standard AWS credential chain)"
                ));
            }
            let req_str = || item.as_str().ok_or_else(|| format!("`store.s3.{key}` must be a string"));
            let req_bool = || item.as_bool().ok_or_else(|| format!("`store.s3.{key}` must be a boolean"));
            match key {
                "bucket" => {
                    let t = req_str()?.trim();
                    if !t.is_empty() { validate_bucket_name(t)?; cfg.bucket = Some(t.to_string()); }
                }
                "region" => {
                    let t = req_str()?.trim();
                    if !t.is_empty() { validate_region(t)?; cfg.region = Some(t.to_string()); }
                }
                "endpoint" => {
                    let t = req_str()?.trim();
                    if !t.is_empty() { parse_endpoint(t, true)?; cfg.endpoint = Some(t.to_string()); }
                }
                "prefix" => {
                    let n = normalize_prefix(req_str()?)?;
                    if !n.is_empty() { cfg.prefix = Some(n); }
                }
                "path_style" => cfg.path_style = Some(req_bool()?),
                "read_only" => cfg.read_only = Some(req_bool()?),
                "allow_http" => cfg.allow_http = Some(req_bool()?),
                "timeout_secs" => match item.as_integer().and_then(|v| u64::try_from(v).ok()) {
                    Some(secs) if (1..=MAX_TIMEOUT_SECS).contains(&secs) => cfg.timeout_secs = Some(secs),
                    _ => return Err(format!("`store.s3.timeout_secs` must be an integer between 1 and {MAX_TIMEOUT_SECS}")),
                },
                other => return Err(format!("unknown key `store.s3.{other}` in config.toml")),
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
        for (k, v) in [("bucket", &self.bucket), ("region", &self.region), ("endpoint", &self.endpoint), ("prefix", &self.prefix)] {
            if let Some(v) = v {
                let _ = writeln!(out, "{k} = {}", escape(v));
            }
        }
        for (k, v) in [("path_style", self.path_style), ("read_only", self.read_only), ("allow_http", self.allow_http)] {
            if let Some(v) = v {
                let _ = writeln!(out, "{k} = {v}");
            }
        }
        if let Some(secs) = self.timeout_secs {
            let _ = writeln!(out, "timeout_secs = {secs}");
        }
    }
}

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

/// Static S3 credentials; custom `Debug` redacts all secret material.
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum S3Auth {
    Static(S3Credentials),
    Ambient(CredentialSource),
    Anonymous,
}

impl S3Auth {
    pub fn has_credentials(&self) -> bool { !matches!(self, S3Auth::Anonymous) }

    pub fn describe(&self) -> String {
        match self {
            S3Auth::Static(c) if c.session_token.is_some() => format!("yes ({}, with session token)", c.source.label()),
            S3Auth::Static(c) => format!("yes ({})", c.source.label()),
            S3Auth::Ambient(src) => format!("yes ({})", src.label()),
            S3Auth::Anonymous => "no (unsigned / public-read)".to_string(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedEndpoint {
    pub is_https: bool,
    pub host: String,
    pub port: Option<u16>,
    pub base_path: String,
}

impl ParsedEndpoint {
    fn scheme(&self) -> &'static str { if self.is_https { "https" } else { "http" } }

    fn authority(&self) -> String {
        match (self.is_https, self.port) {
            (true, Some(443)) | (false, Some(80)) | (_, None) => self.host.clone(),
            (_, Some(port)) => format!("{}:{port}", self.host),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ResolvedS3Config {
    pub bucket: String,
    pub region: String,
    pub endpoint: Option<ParsedEndpoint>,
    pub endpoint_raw: Option<String>,
    pub prefix: Option<String>,
    pub path_style: bool,
    pub read_only_configured: bool,
    pub timeout_secs: u64,
    pub auth: S3Auth,
}

impl ResolvedS3Config {
    pub fn is_read_only(&self) -> bool { self.read_only_configured || !self.auth.has_credentials() }
    pub fn has_credentials(&self) -> bool { self.auth.has_credentials() }

    pub fn display_uri(&self) -> String {
        match &self.prefix {
            Some(p) => format!("s3://{}/{p}", self.bucket),
            None => format!("s3://{}", self.bucket),
        }
    }

    pub fn unit_object_key(&self, unit_key: &str) -> String {
        self.prefixed_key(&format!("v2/units/{}/{unit_key}.json.zst", unit_key.get(..2).unwrap_or("00")))
    }

    pub fn blob_object_key(&self, blob_sha: &str) -> String {
        self.prefixed_key(&format!("v2/blobs/{}/{blob_sha}.zst", blob_sha.get(..2).unwrap_or("00")))
    }

    pub fn prefixed_key(&self, rel: &str) -> String {
        match &self.prefix {
            Some(p) if !p.is_empty() => format!("{p}/{rel}"),
            _ => rel.to_string(),
        }
    }

    /// For custom endpoints with virtual-hosted style, `object_store` expects `<bucket>.<host>` in the endpoint URL.
    pub(crate) fn effective_endpoint(&self) -> Option<String> {
        let ep = self.endpoint.as_ref()?;
        if self.path_style {
            Some(format!("{}://{}{}", ep.scheme(), ep.authority(), ep.base_path))
        } else {
            Some(format!("{}://{}.{}{}", ep.scheme(), self.bucket, ep.authority(), ep.base_path))
        }
    }

    pub(crate) fn allow_http_transport(&self) -> bool {
        self.endpoint.as_ref().is_some_and(|ep| !ep.is_https)
    }
}

pub fn validate_bucket_name(bucket: &str) -> Result<(), String> {
    let bytes = bucket.as_bytes();
    if !(3..=63).contains(&bytes.len()) {
        return Err(format!("invalid S3 bucket name `{bucket}`: length must be 3..=63"));
    }
    let is_alnum = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit();
    if !is_alnum(bytes[0]) || !is_alnum(bytes[bytes.len() - 1]) {
        return Err(format!("invalid S3 bucket name `{bucket}`: must start and end with a lowercase letter or digit"));
    }
    if !bytes.iter().all(|&b| is_alnum(b) || b == b'-' || b == b'.') || bucket.contains("..") {
        return Err(format!(
            "invalid S3 bucket name `{bucket}`: only lowercase letters, digits, `-`, and `.` are allowed (no `..`)"
        ));
    }
    Ok(())
}

pub fn validate_region(region: &str) -> Result<(), String> {
    if region.is_empty() || region.len() > 64 || !region.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_')) {
        return Err(format!("invalid S3 region `{region}`"));
    }
    Ok(())
}

pub fn normalize_prefix(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim().trim_matches('/');
    if trimmed.is_empty() {
        return Ok(String::new());
    }
    if trimmed.contains('\\') || trimmed.contains("//") || trimmed.contains(['?', '#', '\0']) || trimmed.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(format!("invalid S3 prefix `{raw}`"));
    }
    if trimmed.split('/').any(|seg| seg.is_empty() || seg == "." || seg == "..") {
        return Err(format!("invalid S3 prefix `{raw}`: dot segments are not allowed"));
    }
    Ok(trimmed.to_string())
}

fn is_loopback_host(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" {
        return true;
    }
    host.strip_prefix('[').and_then(|s| s.strip_suffix(']')).is_some_and(|inner| inner.parse::<Ipv6Addr>().is_ok_and(|ip| ip.is_loopback()))
}

/// Validates a custom S3 endpoint URL; `http://` requires a loopback host or `allow_http = true`.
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
    let (authority, raw_path) = rest.find('/').map_or((rest, ""), |i| (&rest[..i], &rest[i..]));
    if authority.is_empty() || authority.contains('@') {
        return Err(format!("invalid S3 endpoint `{raw}`: missing host or disallowed userinfo"));
    }
    let (host, port) = if let Some(rest_v6) = authority.strip_prefix('[') {
        let end = rest_v6.find(']').ok_or_else(|| format!("invalid S3 endpoint `{raw}`: unclosed IPv6 literal"))?;
        let v6_inner = &rest_v6[..end];
        if v6_inner.parse::<Ipv6Addr>().is_err() {
            return Err(format!("invalid S3 endpoint `{raw}`: invalid IPv6 literal `[{v6_inner}]`"));
        }
        let after = &rest_v6[end + 1..];
        let port = if after.is_empty() {
            None
        } else if let Some(p) = after.strip_prefix(':') {
            let n: u16 = p.parse().map_err(|_| format!("invalid port in S3 endpoint `{raw}`"))?;
            if n == 0 { return Err(format!("invalid port 0 in S3 endpoint `{raw}`")); }
            Some(n)
        } else {
            return Err(format!("invalid S3 endpoint `{raw}`: unexpected trailing characters in host"));
        };
        (authority[..end + 2].to_string(), port)
    } else if let Some((h, p)) = authority.rsplit_once(':') {
        let n: u16 = p.parse().map_err(|_| format!("invalid port in S3 endpoint `{raw}`"))?;
        if n == 0 || h.is_empty() || h.contains(':') {
            return Err(format!("invalid S3 endpoint `{raw}`"));
        }
        (h.to_string(), Some(n))
    } else {
        (authority.to_string(), None)
    };
    if host.is_empty() || (!host.starts_with('[') && !host.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.'))) {
        return Err(format!("invalid host `{host}` in S3 endpoint `{raw}`"));
    }
    if !is_https && !allow_http && !is_loopback_host(&host) {
        return Err(format!(
            "S3 endpoint `{raw}` uses plain HTTP; use https:// or set `allow_http = true` (`FORGE_STORE_S3_ALLOW_HTTP=1`)"
        ));
    }
    let trimmed_path = raw_path.trim_end_matches('/');
    if trimmed_path.contains("//") || trimmed_path.contains('\\') || trimmed_path.split('/').any(|s| s == "." || s == "..") {
        return Err(format!("invalid path in S3 endpoint `{raw}`"));
    }
    Ok(ParsedEndpoint { is_https, host, port, base_path: trimmed_path.to_string() })
}

fn parse_env_bool(name: &str, raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(format!("invalid boolean `{raw}` for {name} (expected 1/0 or true/false)")),
    }
}

fn is_offline_with_env(env: &impl Fn(&str) -> Option<String>) -> bool {
    for key in ["FORGE_OFFLINE", "__FORGE_OFFLINE", "CARGO_NET_OFFLINE"] {
        if let Some(val) = env(key).map(|v| v.trim().to_string()).filter(|v| !v.is_empty()) {
            let enabled = if key == "FORGE_OFFLINE" {
                !matches!(val.to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off")
            } else {
                parse_env_bool(key, &val).unwrap_or(false)
            };
            if enabled {
                return true;
            }
        }
    }
    false
}

pub fn is_offline() -> bool { is_offline_with_env(&|k| std::env::var(k).ok()) }

fn load_aws_shared_credentials(path: &Path, profile: &str) -> Option<S3Credentials> {
    const MAX_CREDS_FILE_BYTES: u64 = 256 << 10;
    let md = fs::metadata(path).ok()?;
    if !md.is_file() || md.len() > MAX_CREDS_FILE_BYTES {
        return None;
    }
    let (mut in_section, mut ak, mut sk, mut st) = (false, None, None, None);
    for raw_line in fs::read_to_string(path).ok()?.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with(['#', ';']) {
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
        let (key, val) = (k.trim(), v.trim());
        if val.is_empty() {
            continue;
        }
        if key.eq_ignore_ascii_case("aws_access_key_id") {
            ak = Some(val.to_string());
        } else if key.eq_ignore_ascii_case("aws_secret_access_key") {
            sk = Some(val.to_string());
        } else if key.eq_ignore_ascii_case("aws_session_token") {
            st = Some(val.to_string());
        }
    }
    Some(S3Credentials { access_key_id: ak?, secret_access_key: sk?, session_token: st, source: CredentialSource::AwsSharedFile })
}

/// Resolves active S3 settings from `[store.s3]` + env; returns `Ok(None)` if unconfigured or offline.
pub fn resolve_config_with_env(
    file_cfg: Option<&S3StoreConfig>,
    env: impl Fn(&str) -> Option<String>,
) -> Result<Option<ResolvedS3Config>, String> {
    let nonempty = |k: &str| env(k).map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
    if is_offline_with_env(&env) {
        return Ok(None);
    }
    let Some(bucket) = nonempty("FORGE_STORE_S3_BUCKET").or_else(|| file_cfg.and_then(|c| c.bucket.clone())) else {
        return Ok(None);
    };
    validate_bucket_name(&bucket)?;

    let region = nonempty("FORGE_STORE_S3_REGION")
        .or_else(|| file_cfg.and_then(|c| c.region.clone()))
        .or_else(|| nonempty("AWS_REGION"))
        .or_else(|| nonempty("AWS_DEFAULT_REGION"))
        .unwrap_or_else(|| DEFAULT_REGION.to_string());
    validate_region(&region)?;

    let opt_bool = |var: &str, cfg_val: Option<bool>, default: bool| -> Result<bool, String> {
        match nonempty(var) {
            Some(v) => parse_env_bool(var, &v),
            None => Ok(cfg_val.unwrap_or(default)),
        }
    };
    let allow_http = opt_bool("FORGE_STORE_S3_ALLOW_HTTP", file_cfg.and_then(|c| c.allow_http), false)?;
    let endpoint_raw = nonempty("FORGE_STORE_S3_ENDPOINT").or_else(|| file_cfg.and_then(|c| c.endpoint.clone()));
    let endpoint = endpoint_raw.as_deref().map(|ep| parse_endpoint(ep, allow_http)).transpose()?;
    let prefix = match nonempty("FORGE_STORE_S3_PREFIX").or_else(|| file_cfg.and_then(|c| c.prefix.clone())) {
        Some(p) => { let n = normalize_prefix(&p)?; (!n.is_empty()).then_some(n) }
        None => None,
    };
    let path_style = opt_bool("FORGE_STORE_S3_PATH_STYLE", file_cfg.and_then(|c| c.path_style), endpoint.is_some())?
        || (endpoint.is_none() && bucket.contains('.'));
    let read_only_configured = opt_bool("FORGE_STORE_S3_READ_ONLY", file_cfg.and_then(|c| c.read_only), false)?;
    let timeout_secs = match nonempty("FORGE_STORE_S3_TIMEOUT_SECS") {
        Some(v) => match v.parse::<u64>() {
            Ok(secs) if (1..=MAX_TIMEOUT_SECS).contains(&secs) => secs,
            _ => return Err(format!("invalid FORGE_STORE_S3_TIMEOUT_SECS `{v}`: expected integer between 1 and {MAX_TIMEOUT_SECS}")),
        },
        None => match file_cfg.and_then(|c| c.timeout_secs) {
            Some(secs) if (1..=MAX_TIMEOUT_SECS).contains(&secs) => secs,
            Some(secs) => return Err(format!("invalid `store.s3.timeout_secs` `{secs}`: expected integer between 1 and {MAX_TIMEOUT_SECS}")),
            None => DEFAULT_TIMEOUT_SECS,
        },
    };

    // Strict credential isolation: FORGE_STORE_S3_* never inherits an unrelated AWS_SESSION_TOKEN.
    let static_pair = |ak_k: &str, sk_k: &str, st_k: &str, source: CredentialSource| -> Result<Option<S3Auth>, String> {
        match (nonempty(ak_k), nonempty(sk_k)) {
            (Some(ak), Some(sk)) => Ok(Some(S3Auth::Static(S3Credentials {
                access_key_id: ak, secret_access_key: sk, session_token: nonempty(st_k), source,
            }))),
            (Some(_), None) => Err(format!("{ak_k} is set without {sk_k}")),
            (None, Some(_)) => Err(format!("{sk_k} is set without {ak_k}")),
            (None, None) => Ok(None),
        }
    };
    let skip_sig = nonempty("AWS_SKIP_SIGNATURE").is_some_and(|v| parse_env_bool("AWS_SKIP_SIGNATURE", &v).unwrap_or(false));
    let auth = if let Some(a) = static_pair("FORGE_STORE_S3_ACCESS_KEY_ID", "FORGE_STORE_S3_SECRET_ACCESS_KEY", "FORGE_STORE_S3_SESSION_TOKEN", CredentialSource::ForgeEnv)? {
        a
    } else if skip_sig {
        S3Auth::Anonymous
    } else if let Some(a) = static_pair("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", CredentialSource::AwsEnv)? {
        a
    } else if nonempty("AWS_WEB_IDENTITY_TOKEN_FILE").is_some() && nonempty("AWS_ROLE_ARN").is_some() {
        S3Auth::Ambient(CredentialSource::AwsWebIdentity)
    } else if nonempty("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI").is_some()
        || (nonempty("AWS_CONTAINER_CREDENTIALS_FULL_URI").is_some() && nonempty("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE").is_some())
    {
        S3Auth::Ambient(CredentialSource::AwsContainer)
    } else {
        let shared_path = nonempty("AWS_SHARED_CREDENTIALS_FILE").map(PathBuf::from).or_else(|| {
            let home = if cfg!(windows) { nonempty("USERPROFILE").or_else(|| nonempty("HOME")) } else { nonempty("HOME") };
            home.map(|h| PathBuf::from(h).join(".aws").join("credentials"))
        });
        let profile = nonempty("AWS_PROFILE").or_else(|| nonempty("AWS_DEFAULT_PROFILE")).unwrap_or_else(|| "default".into());
        if let Some(creds) = shared_path.as_deref().and_then(|p| load_aws_shared_credentials(p, &profile)) {
            S3Auth::Static(creds)
        } else {
            let imds_disabled = nonempty("AWS_EC2_METADATA_DISABLED").and_then(|v| parse_env_bool("AWS_EC2_METADATA_DISABLED", &v).ok());
            let imds_requested = imds_disabled == Some(false) || nonempty("AWS_METADATA_ENDPOINT").is_some() || nonempty("AWS_EXECUTION_ENV").is_some();
            if imds_requested && imds_disabled != Some(true) { S3Auth::Ambient(CredentialSource::AwsImds) } else { S3Auth::Anonymous }
        }
    };

    Ok(Some(ResolvedS3Config { bucket, region, endpoint, endpoint_raw, prefix, path_style, read_only_configured, timeout_secs, auth }))
}

pub fn resolve_active_config_with_env(home: &Path, env: impl Fn(&str) -> Option<String>) -> Result<Option<ResolvedS3Config>, String> {
    let file_cfg = store::load_trusted_s3_config(home)?;
    resolve_config_with_env(file_cfg.as_ref(), env)
}

pub fn resolve_active_config(home: &Path) -> Result<Option<ResolvedS3Config>, String> {
    resolve_active_config_with_env(home, |k| std::env::var(k).ok())
}

// ---------------------------------------------------------------------------
// Size-capped Zstandard (level 3) & Remote Unit Manifest JSON
// ---------------------------------------------------------------------------

pub fn compress_zstd(data: &[u8]) -> Result<Vec<u8>, String> {
    zstd::bulk::compress(data, ZSTD_LEVEL).map_err(|e| format!("failed to zstd-compress payload: {e}"))
}

fn zstd_decoder<'a>(compressed: &'a [u8], window_log_max: u32) -> Result<impl io::Read + 'a, String> {
    if compressed.is_empty() {
        return Err("empty zstd payload".into());
    }
    let mut decoder = zstd::stream::read::Decoder::with_buffer(compressed).map_err(|e| format!("corrupt zstd payload: {e}"))?;
    decoder.window_log_max(window_log_max).map_err(|e| format!("failed to configure zstd window_log_max: {e}"))?;
    Ok(decoder)
}

/// Decompresses a Zstandard frame while enforcing `max_uncompressed` and `window_log_max` (zip-bomb protection).
pub fn decompress_zstd_capped(compressed: &[u8], max_uncompressed: usize, window_log_max: u32) -> Result<Vec<u8>, String> {
    let decoder = zstd_decoder(compressed, window_log_max)?;
    let mut out = Vec::new();
    decoder.take((max_uncompressed as u64).saturating_add(1)).read_to_end(&mut out).map_err(|e| format!("corrupt zstd payload: {e}"))?;
    if out.len() > max_uncompressed {
        return Err(format!("zstd uncompressed size exceeds cap ({max_uncompressed} bytes)"));
    }
    Ok(out)
}

#[derive(Debug)]
pub enum BlobWriteError {
    S3(S3Error),
    LocalIo,
}

fn decompress_zstd_to_writer(
    compressed: &[u8],
    max_uncompressed: usize,
    window_log_max: u32,
    writer: &mut impl io::Write,
) -> Result<(u64, String), BlobWriteError> {
    let mut decoder = zstd_decoder(compressed, window_log_max).map_err(|e| BlobWriteError::S3(S3Error::Integrity(e)))?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    let (mut total, max_u64) = (0u64, max_uncompressed as u64);
    loop {
        let n = decoder.read(&mut buf).map_err(|e| BlobWriteError::S3(S3Error::Integrity(format!("corrupt zstd payload: {e}"))))?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if total > max_u64 {
            return Err(BlobWriteError::S3(S3Error::Integrity(format!("zstd uncompressed size exceeds cap ({max_uncompressed} bytes)"))));
        }
        hasher.update(&buf[..n]);
        writer.write_all(&buf[..n]).map_err(|_| BlobWriteError::LocalIo)?;
    }
    writer.flush().map_err(|_| BlobWriteError::LocalIo)?;
    Ok((total, hasher.finalize().to_hex().to_string()))
}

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

pub fn encode_manifest_json(k2: &str, m: &Manifest) -> Result<Vec<u8>, String> {
    if !store::valid_blob_id(k2) {
        return Err("invalid k2 digest".into());
    }
    let doc = json!({
        "schema": REMOTE_MANIFEST_SCHEMA, "version": REMOTE_MANIFEST_VERSION, "k2": k2,
        "crate_name": m.crate_name, "created": m.created, "compile_ms": m.compile_ms,
        "inputs": m.inputs, "env": m.env,
        "outputs": m.outputs.iter().map(|o| json!({ "rel": o.rel, "sha": o.sha, "size": o.size, "exec": o.exec })).collect::<Vec<_>>(),
        "depinfo": m.depinfo, "stderr": m.stderr, "stdout": m.stdout,
    });
    serde_json::to_vec(&doc).map_err(|e| format!("failed to encode unit manifest JSON: {e}"))
}

pub fn decode_manifest_json(bytes: &[u8]) -> Result<(String, Manifest), String> {
    let val: Value = serde_json::from_slice(bytes).map_err(|e| format!("invalid unit manifest JSON: {e}"))?;
    let obj = val.as_object().ok_or("unit manifest JSON must be an object")?;
    const ALLOWED_KEYS: &[&str] = &[
        "schema", "version", "k2", "crate_name", "created", "compile_ms",
        "inputs", "env", "outputs", "depinfo", "stderr", "stdout",
    ];
    if let Some(k) = obj.keys().find(|k| !ALLOWED_KEYS.contains(&k.as_str())) {
        return Err(format!("unexpected field `{k}` in unit manifest JSON"));
    }
    fn req_str<'a>(m: &'a serde_json::Map<String, Value>, k: &str) -> Result<&'a str, String> {
        m.get(k).and_then(Value::as_str).ok_or_else(|| format!("missing `{k}`"))
    }
    fn req_u64(m: &serde_json::Map<String, Value>, k: &str) -> Result<u64, String> {
        m.get(k).and_then(Value::as_u64).ok_or_else(|| format!("missing `{k}`"))
    }
    fn req_arr<'a>(m: &'a serde_json::Map<String, Value>, k: &str) -> Result<&'a Vec<Value>, String> {
        m.get(k).and_then(Value::as_array).ok_or_else(|| format!("missing `{k}`"))
    }

    let schema = req_str(obj, "schema")?;
    if schema != REMOTE_MANIFEST_SCHEMA {
        return Err(format!("unsupported unit manifest schema `{schema}`"));
    }
    let version = req_u64(obj, "version")?;
    if version != REMOTE_MANIFEST_VERSION {
        return Err(format!("unsupported unit manifest version `{version}`"));
    }
    let k2 = req_str(obj, "k2")?;
    if !store::valid_blob_id(k2) {
        return Err("invalid `k2` BLAKE3 digest in unit manifest".into());
    }
    let crate_name = req_str(obj, "crate_name")?;
    if crate_name.is_empty() || crate_name.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err("invalid `crate_name` in unit manifest".into());
    }
    let (created, compile_ms) = (req_u64(obj, "created")?, req_u64(obj, "compile_ms")?);

    let inputs = req_arr(obj, "inputs")?.iter().map(|entry| {
        let pair = entry.as_array().filter(|a| a.len() == 2).ok_or("invalid `inputs` entry")?;
        let (path, sha) = (pair[0].as_str().ok_or("invalid input path")?, pair[1].as_str().ok_or("invalid input sha")?);
        if path.is_empty() || path.contains('\0') || !store::valid_blob_id(sha) {
            return Err("invalid input path or BLAKE3 digest in unit manifest".to_string());
        }
        Ok((path.to_string(), sha.to_string()))
    }).collect::<Result<Vec<_>, String>>()?;

    let env = req_arr(obj, "env")?.iter().map(|entry| {
        let pair = entry.as_array().filter(|a| a.len() == 2).ok_or("invalid `env` entry")?;
        let name = pair[0].as_str().ok_or("invalid env name")?;
        if name.is_empty() || name.contains('\0') {
            return Err("invalid env variable name in unit manifest".to_string());
        }
        let val = match &pair[1] {
            Value::Null => None,
            Value::String(s) if !s.contains('\0') => Some(s.clone()),
            _ => return Err("invalid env variable value in unit manifest".to_string()),
        };
        Ok((name.to_string(), val))
    }).collect::<Result<Vec<_>, String>>()?;

    let raw_outputs = req_arr(obj, "outputs")?;
    let mut seen_rel = HashSet::with_capacity(raw_outputs.len());
    let outputs = raw_outputs.iter().map(|entry| {
        let o = entry.as_object().ok_or("invalid output entry")?;
        let (rel, sha, size) = (req_str(o, "rel")?, req_str(o, "sha")?, req_u64(o, "size")?);
        let exec = o.get("exec").and_then(Value::as_bool).ok_or("missing output `exec`")?;
        if !valid_safe_rel_path(rel) { return Err(format!("unsafe output path `{rel}` in unit manifest")); }
        if !seen_rel.insert(rel) { return Err(format!("duplicate output path `{rel}` in unit manifest")); }
        if !store::valid_blob_id(sha) { return Err("invalid output BLAKE3 digest in unit manifest".into()); }
        if size > MAX_BLOB_DECOMPRESSED as u64 { return Err(format!("output `{rel}` size ({size}) exceeds maximum allowed blob size")); }
        Ok(Output { rel: rel.to_string(), sha: sha.to_string(), size, exec })
    }).collect::<Result<Vec<_>, String>>()?;

    let validate_replay = |field: &str, r: &str, allow_empty: bool| -> Result<(), String> {
        if allow_empty && r.is_empty() { return Ok(()); }
        if !store::valid_replay(r) { return Err(format!("invalid `{field}` replay reference in unit manifest")); }
        if let Some((sha, hex)) = store::inline_parts(r) {
            store::decode_inline(sha, hex).map_err(|e| format!("corrupt inline `{field}` replay in unit manifest: {e}"))?;
        }
        Ok(())
    };
    let depinfo = match obj.get("depinfo") {
        Some(Value::Null) | None => None,
        Some(Value::Array(pair)) if pair.len() == 2 => {
            let (name, sha) = (pair[0].as_str().ok_or("invalid depinfo filename")?, pair[1].as_str().ok_or("invalid depinfo reference")?);
            if !valid_safe_rel_path(name) { return Err(format!("unsafe depinfo filename `{name}` in unit manifest")); }
            validate_replay("depinfo", sha, false)?;
            Some((name.to_string(), sha.to_string()))
        }
        _ => return Err("invalid `depinfo` in unit manifest".into()),
    };
    let (stderr, stdout) = (req_str(obj, "stderr")?, req_str(obj, "stdout")?);
    validate_replay("stderr", stderr, false)?;
    validate_replay("stdout", stdout, true)?;

    Ok((
        k2.to_string(),
        Manifest {
            crate_name: crate_name.to_string(), created, compile_ms, inputs, env, outputs, depinfo,
            stderr: stderr.to_string(), stdout: stdout.to_string(), final_link: false,
        },
    ))
}

pub fn manifest_referenced_blobs(m: &Manifest) -> Vec<(String, Option<u64>)> {
    let mut map: BTreeMap<String, Option<u64>> = m.outputs.iter().map(|o| (o.sha.clone(), Some(o.size))).collect();
    for r in [m.depinfo.as_ref().map(|(_, r)| r.as_str()), Some(m.stderr.as_str()), Some(m.stdout.as_str())].into_iter().flatten() {
        if store::valid_blob_id(r) {
            map.entry(r.to_string()).or_insert(None);
        }
    }
    map.into_iter().collect()
}

// ---------------------------------------------------------------------------
// ObjectStore Client (lazy Tokio current-thread runtime + AmazonS3)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum S3Error {
    /// Network/DNS/TLS/timeout/auth/5xx failure; trips the per-build circuit breaker.
    TransportOrRemote(String),
    /// Per-object integrity/schema/size-cap failure; does not trip the circuit breaker.
    Integrity(String),
}

impl S3Error {
    pub fn should_trip_breaker(&self) -> bool { matches!(self, S3Error::TransportOrRemote(_)) }
    pub fn message(&self) -> &str { match self { S3Error::TransportOrRemote(m) | S3Error::Integrity(m) => m } }
}

impl fmt::Display for S3Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str(self.message()) }
}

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

fn extract_s3_error_code(text: &str) -> Option<String> {
    let start = text.find("<Code>")? + "<Code>".len();
    let end = text[start..].find("</Code>")?;
    let code = text[start..start + end].trim();
    (!code.is_empty() && code.len() <= 64 && code.bytes().all(|b| b.is_ascii_graphic())).then(|| code.to_string())
}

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
    err.to_string().split("status code: ").nth(1)?.get(..3)?.parse::<u16>().ok()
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

fn timeout_err(method: &str, budget: Duration) -> S3Error {
    S3Error::TransportOrRemote(format!("S3 {method} timed out after {}s", budget.as_secs()))
}

fn probe_result<T>(method: &str, res: object_store::Result<T>) -> Result<u16, S3Error> {
    match res {
        Ok(_) => Ok(200),
        Err(e) => extract_http_status(&e).map_or_else(|| Err(format_object_store_error(method, e)), Ok),
    }
}

/// Ambient AWS credential keys forwarded to `AmazonS3Builder` (excludes endpoint/allow_http so `[store.s3]` stays authoritative).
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
    let client_options = ClientOptions::new()
        .with_allow_http(cfg.allow_http_transport())
        .with_connect_timeout(Duration::from_secs(cfg.timeout_secs.clamp(1, 15)))
        .with_read_timeout(Duration::from_secs(cfg.timeout_secs))
        .with_timeout_disabled()
        .with_http2_keep_alive_interval(Duration::from_secs(30))
        .with_http2_keep_alive_timeout(Duration::from_secs(10))
        .with_default_content_type("application/octet-stream");

    let retry_config = RetryConfig {
        backoff: BackoffConfig { init_backoff: Duration::from_millis(100), max_backoff: Duration::from_secs(2), base: 2.0 },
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
            builder = builder.with_access_key_id(&creds.access_key_id).with_secret_access_key(&creds.secret_access_key);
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
        S3Auth::Anonymous => builder = builder.with_skip_signature(true),
    }
    builder.build().map_err(|e| format!("failed to construct S3 client: {e}"))
}

/// Wall-clock timeout budget: `timeout_secs` + 1s per 256 KiB (paired with per-chunk `read_timeout` to defeat slow-drip stalls).
pub(crate) fn operation_timeout(timeout_secs: u64, expected_bytes: u64) -> Duration {
    Duration::from_secs(timeout_secs.saturating_add(expected_bytes / MIN_TRANSFER_BYTES_PER_SEC))
}

#[derive(Debug)]
pub struct S3Client {
    config: ResolvedS3Config,
    store: OnceLock<Result<AmazonS3, String>>,
}

impl S3Client {
    pub fn new(config: ResolvedS3Config) -> Self { Self { config, store: OnceLock::new() } }
    pub fn is_read_only(&self) -> bool { self.config.is_read_only() }
    pub fn has_credentials(&self) -> bool { self.config.has_credentials() }

    fn store(&self) -> Result<&AmazonS3, S3Error> {
        self.store.get_or_init(|| build_amazon_s3(&self.config)).as_ref().map_err(|e| S3Error::TransportOrRemote(e.clone()))
    }

    fn ensure_writable(&self) -> Result<(), S3Error> {
        if self.is_read_only() {
            return Err(S3Error::TransportOrRemote("S3 remote cache is read-only".into()));
        }
        Ok(())
    }

    fn run_timed<T>(
        &self,
        method: &str,
        expected_bytes: u64,
        fut: impl std::future::Future<Output = object_store::Result<T>>,
    ) -> Result<object_store::Result<T>, S3Error> {
        let budget = operation_timeout(self.config.timeout_secs, expected_bytes);
        s3_runtime()?.block_on(async { tokio::time::timeout(budget, fut).await }).map_err(|_| timeout_err(method, budget))
    }

    pub fn check_bucket(&self) -> Result<u16, S3Error> {
        let probe = ObjectPath::from(self.config.prefixed_key("v2/.forge-s3-check-missing"));
        probe_result("LIST", self.run_timed("LIST", 0, self.store()?.list_with_delimiter(Some(&probe)))?)
    }

    pub fn head_missing_probe(&self) -> Result<u16, S3Error> {
        let key = ObjectPath::from(self.config.prefixed_key("v2/.forge-s3-check-missing"));
        probe_result("HEAD", self.run_timed("HEAD", 0, self.store()?.head(&key))?)
    }

    pub fn head_blob(&self, blob_sha: &str) -> Result<bool, S3Error> {
        if !store::valid_blob_id(blob_sha) {
            return Err(S3Error::Integrity("invalid blob digest".into()));
        }
        let key = ObjectPath::from(self.config.blob_object_key(blob_sha));
        match self.run_timed("HEAD", 0, self.store()?.head(&key))? {
            Ok(_) => Ok(true),
            Err(object_store::Error::NotFound { .. }) => Ok(false),
            Err(e) => Err(format_object_store_error("HEAD", e)),
        }
    }

    pub fn get_unit_manifest(&self, unit_key: &str) -> Result<Option<(String, Manifest, u64)>, S3Error> {
        if !store::valid_blob_id(unit_key) {
            return Err(S3Error::Integrity("invalid unit key".into()));
        }
        let Some(compressed) = self.get_object_capped(&self.config.unit_object_key(unit_key), MAX_MANIFEST_COMPRESSED, None)? else {
            return Ok(None);
        };
        let wire_bytes = compressed.len() as u64;
        let json_bytes = decompress_zstd_capped(&compressed, MAX_MANIFEST_DECOMPRESSED, MAX_MANIFEST_ZSTD_WINDOW_LOG).map_err(S3Error::Integrity)?;
        let (k2, manifest) = decode_manifest_json(&json_bytes).map_err(S3Error::Integrity)?;
        Ok(Some((k2, manifest, wire_bytes)))
    }

    pub fn put_unit_manifest(&self, unit_key: &str, k2: &str, manifest: &Manifest) -> Result<u64, S3Error> {
        self.ensure_writable()?;
        if !store::valid_blob_id(unit_key) || !store::valid_blob_id(k2) {
            return Err(S3Error::Integrity("invalid unit key or k2".into()));
        }
        let json_bytes = encode_manifest_json(k2, manifest).map_err(S3Error::Integrity)?;
        let compressed = prepare_payload_for_upload("unit manifest", &json_bytes, MAX_MANIFEST_DECOMPRESSED, MAX_MANIFEST_COMPRESSED)?;
        let wire_bytes = compressed.len() as u64;
        self.put_object(&self.config.unit_object_key(unit_key), compressed)?;
        Ok(wire_bytes)
    }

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
                return Err(BlobWriteError::S3(S3Error::Integrity(format!("expected blob size {sz} exceeds limit {MAX_BLOB_DECOMPRESSED}"))));
            }
            Some(sz) => sz as usize,
            None => MAX_BLOB_DECOMPRESSED,
        };
        let Some(compressed) = self.get_object_capped(&self.config.blob_object_key(blob_sha), MAX_BLOB_COMPRESSED, expected_size).map_err(BlobWriteError::S3)? else {
            return Ok(None);
        };
        let wire_bytes = compressed.len() as u64;
        let (written, actual_sha) = decompress_zstd_to_writer(&compressed, max_decompressed, MAX_BLOB_ZSTD_WINDOW_LOG, &mut writer)?;
        if let Some(sz) = expected_size
            && written != sz
        {
            return Err(BlobWriteError::S3(S3Error::Integrity(format!("blob {blob_sha} size mismatch: expected {sz}, got {written}"))));
        }
        if actual_sha != blob_sha {
            return Err(BlobWriteError::S3(S3Error::Integrity(format!("blob {blob_sha} failed BLAKE3 verification after download"))));
        }
        Ok(Some(wire_bytes))
    }

    pub fn put_blob(&self, blob_sha: &str, raw_bytes: &[u8]) -> Result<u64, S3Error> {
        self.ensure_writable()?;
        if !store::valid_blob_id(blob_sha) {
            return Err(S3Error::Integrity("invalid blob digest".into()));
        }
        let compressed = prepare_payload_for_upload("blob", raw_bytes, MAX_BLOB_DECOMPRESSED, MAX_BLOB_COMPRESSED)?;
        let wire_bytes = compressed.len() as u64;
        self.put_object(&self.config.blob_object_key(blob_sha), compressed)?;
        Ok(wire_bytes)
    }

    pub fn put_compressed_blob(&self, blob_sha: &str, compressed: Vec<u8>) -> Result<u64, S3Error> {
        self.ensure_writable()?;
        if !store::valid_blob_id(blob_sha) {
            return Err(S3Error::Integrity("invalid blob digest".into()));
        }
        let wire_bytes = compressed.len() as u64;
        if wire_bytes == 0 || wire_bytes > MAX_BLOB_COMPRESSED {
            return Err(S3Error::Integrity(format!(
                "compressed blob size ({wire_bytes} bytes) exceeds remote upload cap ({MAX_BLOB_COMPRESSED} bytes)"
            )));
        }
        self.put_object(&self.config.blob_object_key(blob_sha), compressed)?;
        Ok(wire_bytes)
    }

    fn get_object_capped(&self, key: &str, max_bytes: u64, expected_hint: Option<u64>) -> Result<Option<Vec<u8>>, S3Error> {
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
                Err(_) => return Err(timeout_err("GET", header_budget)),
            };
            if res.meta.size > max_bytes {
                return Err(S3Error::Integrity(format!("remote object exceeds download size cap ({max_bytes} bytes)")));
            }
            let expected_wire = if res.meta.size > 0 { res.meta.size } else { expected_hint.unwrap_or(0).min(max_bytes) };
            let body_budget = operation_timeout(timeout_secs, expected_wire);
            let mut buf = Vec::with_capacity(usize::try_from(res.meta.size.min(max_bytes)).unwrap_or(0));
            let mut stream = res.into_stream();
            tokio::time::timeout(body_budget, async {
                while let Some(chunk) = stream.next().await {
                    let chunk = chunk.map_err(|e| format_object_store_error("GET", e))?;
                    if (buf.len() as u64).saturating_add(chunk.len() as u64) > max_bytes {
                        return Err(S3Error::Integrity(format!("remote object exceeds download size cap ({max_bytes} bytes)")));
                    }
                    buf.extend_from_slice(&chunk);
                }
                Ok(())
            })
            .await
            .map_err(|_| timeout_err("GET", body_budget))??;
            Ok(Some(buf))
        })
    }

    fn put_object(&self, key: &str, compressed: Vec<u8>) -> Result<(), S3Error> {
        let store = self.store()?;
        let rt = s3_runtime()?;
        let path = ObjectPath::from(key);
        let payload = Bytes::from(compressed);
        let timeout_secs = self.config.timeout_secs;
        let budget = operation_timeout(timeout_secs, payload.len() as u64);
        rt.block_on(async {
            if payload.len() > MULTIPART_THRESHOLD {
                let init_budget = operation_timeout(timeout_secs, 0);
                let mut upload = tokio::time::timeout(init_budget, store.put_multipart(&path))
                    .await
                    .map_err(|_| timeout_err("PUT", init_budget))?
                    .map_err(|e| format_object_store_error("PUT", e))?;
                let deadline = tokio::time::Instant::now() + budget;
                let res: Result<(), S3Error> = async {
                    let mut offset = 0;
                    while offset < payload.len() {
                        let end = (offset + MULTIPART_CHUNK_SIZE).min(payload.len());
                        tokio::time::timeout_at(deadline, upload.put_part(PutPayload::from_bytes(payload.slice(offset..end))))
                            .await
                            .map_err(|_| timeout_err("PUT", budget))?
                            .map_err(|e| format_object_store_error("PUT", e))?;
                        offset = end;
                    }
                    tokio::time::timeout_at(deadline, upload.complete())
                        .await
                        .map_err(|_| timeout_err("PUT", budget))?
                        .map_err(|e| format_object_store_error("PUT", e))?;
                    Ok(())
                }
                .await;
                if let Err(err) = res {
                    // Best-effort abort so failed/timed-out multipart uploads do not orphan parts.
                    let _ = tokio::time::timeout(Duration::from_secs(timeout_secs.min(10)), upload.abort()).await;
                    return Err(err);
                }
            } else {
                tokio::time::timeout(budget, store.put(&path, PutPayload::from_bytes(payload)))
                    .await
                    .map_err(|_| timeout_err("PUT", budget))?
                    .map_err(|e| format_object_store_error("PUT", e))?;
            }
            Ok(())
        })
    }
}

fn prepare_payload_for_upload(label: &str, raw_bytes: &[u8], max_decompressed: usize, max_compressed: u64) -> Result<Vec<u8>, S3Error> {
    if raw_bytes.len() > max_decompressed {
        return Err(S3Error::Integrity(format!("{label} size ({} bytes) exceeds remote upload cap ({max_decompressed} bytes)", raw_bytes.len())));
    }
    let compressed = compress_zstd(raw_bytes).map_err(S3Error::Integrity)?;
    if compressed.len() as u64 > max_compressed {
        return Err(S3Error::Integrity(format!("compressed {label} size ({} bytes) exceeds remote upload cap ({max_compressed} bytes)", compressed.len())));
    }
    Ok(compressed)
}

// ---------------------------------------------------------------------------
// Per-build Circuit Breaker & Child Env Stripping
// ---------------------------------------------------------------------------

pub fn breaker_file(session: &Path) -> PathBuf { session.with_extension("s3-disabled") }

pub fn is_breaker_tripped(session: Option<&Path>) -> bool { session.is_some_and(|s| breaker_file(s).exists()) }

/// Trips the per-build circuit breaker; returns `true` only on the first call that creates the marker.
pub fn trip_breaker(session: Option<&Path>, reason: &str) -> bool {
    let Some(s) = session else { return true };
    let mut opts = fs::File::options();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o600);
    match opts.open(breaker_file(s)) {
        Ok(mut f) => { let _ = f.write_all(reason.as_bytes()); true }
        Err(_) => false,
    }
}

pub const S3_ENV_PREFIX: &str = "FORGE_STORE_S3_";

pub fn is_s3_env(name: &str) -> bool { name.starts_with(S3_ENV_PREFIX) }

/// Strips `FORGE_STORE_S3_*` (not `AWS_*`) from child `rustc`/`rustdoc` processes.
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
    use crate::hash;
    use crate::store::StoreConfig;
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;

    #[test]
    fn endpoint_key_layout_and_path_style_resolution() {
        let cases = [
            (S3StoreConfig { bucket: Some("my-cache".into()), region: Some("eu-west-1".into()), prefix: Some("/ci/rust/".into()), ..Default::default() }, false, false, None),
            (S3StoreConfig { bucket: Some("my-cache".into()), region: Some("us-east-1".into()), path_style: Some(true), ..Default::default() }, true, false, None),
            (S3StoreConfig { bucket: Some("my.dotted.cache".into()), region: Some("us-east-1".into()), ..Default::default() }, true, false, None),
            (S3StoreConfig { bucket: Some("forge-builds".into()), region: Some("auto".into()), endpoint: Some("https://acct123.r2.cloudflarestorage.com/".into()), ..Default::default() }, true, false, Some("https://acct123.r2.cloudflarestorage.com")),
            (S3StoreConfig { bucket: Some("dev-cache".into()), endpoint: Some("http://127.0.0.1:9000".into()), ..Default::default() }, true, true, Some("http://127.0.0.1:9000")),
            (S3StoreConfig { bucket: Some("team-cache".into()), endpoint: Some("https://s3.us-west-004.backblazeb2.com:443".into()), path_style: Some(false), ..Default::default() }, false, false, Some("https://team-cache.s3.us-west-004.backblazeb2.com")),
        ];
        for (idx, (cfg, want_ps, want_http, want_ep)) in cases.into_iter().enumerate() {
            let r = resolve_config_with_env(Some(&cfg), |_| None).unwrap().unwrap();
            assert_eq!((r.path_style, r.allow_http_transport(), r.effective_endpoint().as_deref()), (want_ps, want_http, want_ep), "case {idx}");
            assert!(build_amazon_s3(&r).is_ok(), "case {idx}");
            if idx == 0 {
                assert_eq!(r.unit_object_key(&"a".repeat(64)), format!("ci/rust/v2/units/aa/{}.json.zst", "a".repeat(64)));
                assert_eq!(r.blob_object_key(&"b".repeat(64)), format!("ci/rust/v2/blobs/bb/{}.zst", "b".repeat(64)));
            }
        }
    }

    #[test]
    fn credential_precedence_isolation_and_chain_resolution() {
        let base = S3StoreConfig { bucket: Some("my-cache".into()), ..Default::default() };
        let resolve = |pairs: &[(&str, &str)]| {
            resolve_config_with_env(Some(&base), |k| pairs.iter().find(|&&(pk, _)| pk == k).map(|&(_, v)| v.to_string()))
        };
        // FORGE_STORE_S3_* beats AWS_* and never inherits AWS_SESSION_TOKEN.
        let r = resolve(&[
            ("FORGE_STORE_S3_ACCESS_KEY_ID", "FORGE_AK"), ("FORGE_STORE_S3_SECRET_ACCESS_KEY", "FORGE_SK"),
            ("AWS_ACCESS_KEY_ID", "AWS_AK"), ("AWS_SECRET_ACCESS_KEY", "AWS_SK"), ("AWS_SESSION_TOKEN", "UNRELATED_AWS_TOK"),
        ]).unwrap().unwrap();
        assert_eq!(r.auth, S3Auth::Static(S3Credentials {
            access_key_id: "FORGE_AK".into(), secret_access_key: "FORGE_SK".into(),
            session_token: None, source: CredentialSource::ForgeEnv,
        }));
        assert!(!r.is_read_only());

        for var in ["FORGE_STORE_S3_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"] {
            assert!(resolve(&[(var, "PARTIAL")]).is_err(), "{var}");
        }
        let oidc = resolve(&[("AWS_WEB_IDENTITY_TOKEN_FILE", "/var/run/secrets/token"), ("AWS_ROLE_ARN", "arn:aws:iam::123456789012:role/ci")]).unwrap().unwrap();
        assert!(oidc.auth == S3Auth::Ambient(CredentialSource::AwsWebIdentity) && oidc.has_credentials() && !oidc.is_read_only());

        let tmp = std::env::temp_dir().join(format!("forge-s3-creds-test-{}", std::process::id()));
        fs::write(&tmp, "# comment\n[default]\naws_access_key_id = DEF_AK\naws_secret_access_key = DEF_SK\n\n[ci]\naws_access_key_id = CI_AK\naws_secret_access_key = CI_SK\naws_session_token = CI_TOK\n").unwrap();
        let tmp_str = tmp.to_string_lossy().into_owned();
        let from_file = resolve(&[("AWS_SHARED_CREDENTIALS_FILE", tmp_str.as_str()), ("AWS_PROFILE", "ci")]).unwrap().unwrap();
        let _ = fs::remove_file(&tmp);
        assert_eq!(from_file.auth, S3Auth::Static(S3Credentials {
            access_key_id: "CI_AK".into(), secret_access_key: "CI_SK".into(),
            session_token: Some("CI_TOK".into()), source: CredentialSource::AwsSharedFile,
        }));

        let anon = resolve(&[]).unwrap().unwrap();
        assert!(anon.auth == S3Auth::Anonymous && !anon.has_credentials() && anon.is_read_only());
    }

    #[test]
    fn config_parse_roundtrip_env_overrides_and_security_rejections() {
        let toml = "[store]\npath = \"/tmp/local-store\"\nmax_size = \"10G\"\n\n[store.s3]\nbucket = \"forge-cache-prod\"\nregion = \"auto\"\nendpoint = \"https://acct.r2.cloudflarestorage.com\"\nprefix = \"/ci/main/\"\npath_style = true\nread_only = false\nallow_http = false\ntimeout_secs = 45\n";
        let parsed = StoreConfig::parse(toml).unwrap();
        let s3 = parsed.s3.as_ref().unwrap();
        assert_eq!((s3.bucket.as_deref(), s3.region.as_deref(), s3.prefix.as_deref(), s3.timeout_secs), (Some("forge-cache-prod"), Some("auto"), Some("ci/main"), Some(45)));
        assert_eq!(StoreConfig::parse(&parsed.to_toml()).unwrap(), parsed);

        let env_pairs = [
            ("FORGE_STORE_S3_BUCKET", "override-bucket"), ("FORGE_STORE_S3_REGION", "eu-central-1"),
            ("FORGE_STORE_S3_READ_ONLY", "true"), ("FORGE_STORE_S3_ACCESS_KEY_ID", "AKIA_TEST"),
            ("FORGE_STORE_S3_SECRET_ACCESS_KEY", "SUPER_SECRET_VALUE"),
        ];
        let r = resolve_config_with_env(parsed.s3.as_ref(), |k| env_pairs.iter().find(|&&(pk, _)| pk == k).map(|&(_, v)| v.into())).unwrap().unwrap();
        assert_eq!((r.bucket.as_str(), r.region.as_str(), r.is_read_only()), ("override-bucket", "eu-central-1", true));
        let dbg = format!("{r:?}");
        assert!(!dbg.contains("SUPER_SECRET_VALUE") && !dbg.contains("AKIA_TEST"), "{dbg}");

        let http_cfg = StoreConfig::parse("[store]\npath = \"/keep-me\"\nmax_size = \"4G\"\n\n[store.s3]\nbucket = \"my-cache\"\nendpoint = \"http://minio.internal:9000\"\n").unwrap();
        assert_eq!((http_cfg.path.as_deref(), http_cfg.max_size, http_cfg.s3_error.is_none()), (Some("/keep-me"), Some(4_000_000_000), true));
        assert!(resolve_config_with_env(http_cfg.s3.as_ref(), |_| None).is_err());
        assert_eq!(resolve_config_with_env(http_cfg.s3.as_ref(), |k| (k == "FORGE_STORE_S3_ALLOW_HTTP").then(|| "1".into())).unwrap().unwrap().endpoint_raw.as_deref(), Some("http://minio.internal:9000"));
        assert!(StoreConfig::parse("[store.s3]\nbucket = \"my-cache\"\nendpoint = \"http://minio.internal:9000\"\nallow_http = true\n").is_ok());
        for local in ["http://localhost:9000", "http://127.0.0.1:9000", "http://[::1]:9000", "http://[0:0:0:0:0:0:0:1]:9000"] {
            let p = StoreConfig::parse(&format!("[store.s3]\nbucket = \"my-cache\"\nendpoint = \"{local}\"\n")).unwrap();
            assert!(p.s3_error.is_none() && resolve_config_with_env(p.s3.as_ref(), |_| None).is_ok(), "{local}");
        }

        for key in ["access_key_id", "secret_access_key", "session_token", "aws_secret_access_key"] {
            let p = StoreConfig::parse(&format!("[store]\npath = \"/my-store\"\nmax_size = \"2G\"\n\n[store.projects]\n\"/proj\" = \"/proj-store\"\n\n[store.s3]\nbucket = \"my-cache\"\n{key} = \"nope\"\n")).unwrap();
            assert_eq!((p.path.as_deref(), p.max_size, p.projects.get("/proj").map(String::as_str)), (Some("/my-store"), Some(2_000_000_000), Some("/proj-store")));
            assert!(p.s3.is_none() && p.s3_error.as_deref().unwrap().contains("not allowed in config.toml"));
        }
        let non_table = StoreConfig::parse("[store]\npath = \"/ok\"\ns3 = \"bad\"\n").unwrap();
        assert!(non_table.path.as_deref() == Some("/ok") && non_table.s3.is_none() && non_table.s3_error.as_deref().unwrap().contains("must be a table"));

        for bad_ep in [
            "https://example.com/./bucket", "https://example.com/.", "https://example.com/a/./b", "https://example.com/a/../b",
            "http://[not-ipv6]:9000", "http://[]:9000", "http://[::1::2]:9000", "http://[::1%25eth0]:9000", "http://[2001:db8::1]:9000",
        ] {
            assert!(parse_endpoint(bad_ep, false).is_err(), "{bad_ep}");
        }
        assert!(parse_endpoint("https://[2001:db8::1]:9000/s3", false).is_ok());

        for bad in ["0", "601", "-5"] {
            let p = StoreConfig::parse(&format!("[store.s3]\nbucket = \"my-cache\"\ntimeout_secs = {bad}\n")).unwrap();
            assert!(p.s3.is_none() && p.s3_error.is_some(), "{bad}");
        }
        let with_timeout = |v: &str| resolve_config_with_env(None, |k| match k { "FORGE_STORE_S3_BUCKET" => Some("my-cache".into()), "FORGE_STORE_S3_TIMEOUT_SECS" => Some(v.into()), _ => None });
        for bad in ["0", "601", "abc"] { assert!(with_timeout(bad).unwrap_err().contains("FORGE_STORE_S3_TIMEOUT_SECS"), "{bad}"); }
        for ok in [1u64, 600] { assert_eq!(with_timeout(&ok.to_string()).unwrap().unwrap().timeout_secs, ok); }

        let valid_s3 = S3StoreConfig { bucket: Some("my-cache".into()), ..Default::default() };
        for (var, val, want_some) in [("FORGE_OFFLINE", "1", false), ("__FORGE_OFFLINE", "1", false), ("CARGO_NET_OFFLINE", "true", false), ("CARGO_NET_OFFLINE", "1", false), ("CARGO_NET_OFFLINE", "false", true)] {
            assert_eq!(resolve_config_with_env(Some(&valid_s3), |k| (k == var).then(|| val.into())).unwrap().is_some(), want_some, "{var}={val}");
        }
        assert!(prepare_payload_for_upload("blob", &[0u8; 65], 64, 1024).is_err() && prepare_payload_for_upload("blob", b"0123456789abcdef", 64, 8).is_err() && prepare_payload_for_upload("blob", b"hello", 64, 64).is_ok());
        for bad_bucket in ["ab", "UPPER", "has/slash", "has..dots", "-leading", "trailing-"] {
            assert!(validate_bucket_name(bad_bucket).is_err(), "{bad_bucket}");
        }
    }

    #[test]
    fn zstd_cap_zip_bomb_and_manifest_validation_reject_malicious_payloads() {
        let bomb = compress_zstd(&vec![0u8; 2 << 20]).unwrap();
        assert!(bomb.len() < 1024);
        assert!(decompress_zstd_capped(&bomb, 1024, MAX_MANIFEST_ZSTD_WINDOW_LOG).unwrap_err().contains("exceeds cap"));
        assert!(decompress_zstd_capped(&[], 1024, MAX_MANIFEST_ZSTD_WINDOW_LOG).is_err());
        assert!(decompress_zstd_capped(&[0xff; 4], 1024, MAX_MANIFEST_ZSTD_WINDOW_LOG).is_err());
        assert_eq!(decompress_zstd_capped(&compress_zstd(&[]).unwrap(), 1024, MAX_MANIFEST_ZSTD_WINDOW_LOG).unwrap(), Vec::<u8>::new());

        let mut enc = zstd::stream::write::Encoder::new(Vec::new(), ZSTD_LEVEL).unwrap();
        enc.window_log(24).unwrap();
        enc.write_all(b"window-log-test").unwrap();
        let big_win = enc.finish().unwrap();
        assert!(decompress_zstd_capped(&big_win, 1024, MAX_MANIFEST_ZSTD_WINDOW_LOG).is_err());
        assert_eq!(decompress_zstd_capped(&big_win, 1024, MAX_BLOB_ZSTD_WINDOW_LOG).unwrap(), b"window-log-test");

        let mut sink = Vec::new();
        let (written, digest) = decompress_zstd_to_writer(&big_win, 1024, MAX_BLOB_ZSTD_WINDOW_LOG, &mut sink).unwrap();
        assert_eq!((written, sink.as_slice(), digest), (15, &b"window-log-test"[..], hash::hex_of(b"window-log-test")));
        assert!(matches!(
            decompress_zstd_to_writer(&bomb, 1024, MAX_BLOB_ZSTD_WINDOW_LOG, &mut Vec::new()),
            Err(BlobWriteError::S3(S3Error::Integrity(ref msg))) if msg.contains("exceeds cap")
        ));

        let (blob_sha, k2) = (hash::hex_of(b"hello world"), "b".repeat(64));
        let m = Manifest {
            crate_name: "demo".into(), created: 1_700_000_000, compile_ms: 42,
            inputs: vec![("src/lib.rs".into(), blob_sha.clone())],
            env: vec![("FOO".into(), Some("bar".into())), ("UNSET".into(), None)],
            outputs: vec![Output { rel: "libdemo.rlib".into(), sha: blob_sha.clone(), size: 11, exec: false }],
            depinfo: Some(("demo.d".into(), blob_sha.clone())), stderr: blob_sha.clone(), stdout: String::new(), final_link: false,
        };
        let packed = compress_zstd(&encode_manifest_json(&k2, &m).unwrap()).unwrap();
        let (dec_k2, dec_m) = decode_manifest_json(&decompress_zstd_capped(&packed, MAX_MANIFEST_DECOMPRESSED, MAX_MANIFEST_ZSTD_WINDOW_LOG).unwrap()).unwrap();
        assert_eq!((dec_k2, dec_m), (k2.clone(), m.clone()));

        for bad_rel in ["../escape.rlib", "/etc/passwd", "sub\\file.rlib", "a\0b.rlib", ""] {
            let mut bad = m.clone();
            bad.outputs[0].rel = bad_rel.into();
            assert!(decode_manifest_json(&encode_manifest_json(&k2, &bad).unwrap()).is_err(), "{bad_rel}");
        }
        let mut bad_sha = m.clone();
        bad_sha.outputs[0].sha = "not-a-valid-blake3".into();
        assert!(decode_manifest_json(&encode_manifest_json(&k2, &bad_sha).unwrap()).is_err());
        let wrong_ver = serde_json::to_vec(&json!({
            "schema": "forge-unit-manifest", "version": 99, "k2": k2, "crate_name": "demo",
            "created": 0, "compile_ms": 0, "inputs": [], "env": [], "outputs": [], "depinfo": null, "stderr": blob_sha, "stdout": ""
        })).unwrap();
        assert!(decode_manifest_json(&wrong_ver).is_err());
    }

    fn mock_client(bucket: &str, timeout_secs: Option<u64>, serve: impl FnOnce(std::net::TcpStream) + Send + 'static) -> (S3Client, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut req = [0u8; 2048];
                let _ = stream.read(&mut req);
                serve(stream);
            }
        });
        let cfg = resolve_config_with_env(
            Some(&S3StoreConfig { bucket: Some(bucket.into()), endpoint: Some(format!("http://{addr}")), timeout_secs, ..Default::default() }),
            |_| None,
        ).unwrap().unwrap();
        (S3Client::new(cfg), handle)
    }

    #[test]
    fn download_byte_cap_and_slow_drip_timeout() {
        for (base, bytes, want) in [(30, 0, 30), (30, 256 * 1024 - 1, 30), (30, 256 * 1024, 31), (30, 64 << 20, 286), (1, 2048, 1)] {
            assert_eq!(operation_timeout(base, bytes), Duration::from_secs(want));
        }

        let (cap_client, cap_srv) = mock_client("cap-test", None, |mut s| {
            let body = vec![b'x'; 2048];
            let _ = s.write_all(format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).as_bytes());
            let _ = s.write_all(&body);
            let _ = s.flush();
        });
        let err = cap_client.get_object_capped("v2/blobs/aa/oversized.zst", 512, None).unwrap_err();
        let _ = cap_srv.join();
        assert!(matches!(err, S3Error::Integrity(ref msg) if msg.contains("download size cap")), "{err:?}");

        let stop = Arc::new(AtomicBool::new(false));
        let stop_srv = Arc::clone(&stop);
        let (drip_client, drip_srv) = mock_client("drip-test", Some(1), move |mut s| {
            if s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2048\r\nConnection: close\r\n\r\n").is_ok() {
                let _ = s.flush();
                for _ in 0..2048 {
                    if stop_srv.load(Ordering::Relaxed) || s.write_all(b"a").is_err() || s.flush().is_err() {
                        break;
                    }
                    thread::sleep(Duration::from_millis(150));
                }
            }
        });
        let err = drip_client.get_object_capped("v2/blobs/aa/drip.zst", 4096, None).unwrap_err();
        stop.store(true, Ordering::Relaxed);
        let _ = drip_srv.join();
        assert!(matches!(err, S3Error::TransportOrRemote(ref msg) if msg.contains("timed out")), "{err:?}");
    }

    #[test]
    fn resolve_active_config_ignores_non_s3_config_errors() {
        let dir = std::env::temp_dir().join(format!("forge-s3-active-cfg-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        #[cfg(unix)]
        fs::set_permissions(&dir, std::os::unix::fs::PermissionsExt::from_mode(0o700)).unwrap();
        let cfg_path = dir.join("config.toml");
        let write_cfg = |content: &str, mode: u32| {
            fs::write(&cfg_path, content).unwrap();
            #[cfg(unix)]
            fs::set_permissions(&cfg_path, std::os::unix::fs::PermissionsExt::from_mode(mode)).unwrap();
            let _ = mode;
        };

        write_cfg("[store]\nmax_size = \"not-a-size\"\n", 0o600);
        assert!(resolve_active_config_with_env(&dir, |_| None).unwrap().is_none());
        assert!(resolve_active_config_with_env(Path::new("relative-forge-home"), |_| None).unwrap().is_none());
        #[cfg(unix)]
        {
            write_cfg("[store]\npath = \"/tmp/store\"\n", 0o666);
            assert!(resolve_active_config_with_env(&dir, |_| None).unwrap().is_none());
        }
        write_cfg("[store]\nmax_size = \"not-a-size\"\n\n[store.s3]\nbucket = \"my-cache\"\naccess_key_id = \"nope\"\n", 0o600);
        assert!(resolve_active_config_with_env(&dir, |_| None).unwrap_err().contains("not allowed in config.toml"));
        write_cfg("[store]\nmax_size = \"not-a-size\"\n", 0o600);
        assert!(resolve_active_config_with_env(&dir, |k| (k == "FORGE_STORE_S3_BUCKET").then(|| "INVALID_UPPER".into())).unwrap_err().contains("invalid S3 bucket name"));
        let _ = fs::remove_dir_all(&dir);
    }
}
