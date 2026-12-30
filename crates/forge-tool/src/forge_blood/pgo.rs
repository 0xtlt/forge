//! Strict builds use Forge's native counters and profile format. Keep the
//! original compiler arguments for cache/off and for run's program arguments.

#[cfg(unix)]
use forge::ir::pgo::PgoProfile;
use serde::{Deserialize, Serialize};
#[cfg(unix)]
use std::{io, path::Path};

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum Pgo {
    #[default]
    Off,
    Generate(String),
    Use(String),
}

impl Pgo {
    pub(super) fn parse(text: &str) -> Result<Self, String> {
        match text {
            "off" => Ok(Self::Off),
            "generate" => Ok(Self::Generate(".".into())),
            _ => {
                let Some((kind, path)) = text.split_once('=') else {
                    return Err("expected --pgo off, generate[=DIR] or use=PATH".into());
                };
                if path.trim().is_empty() || path.chars().any(char::is_control) {
                    return Err("invalid --pgo path".into());
                }
                match kind {
                    "generate" => Ok(Self::Generate(path.into())),
                    "use" => Ok(Self::Use(path.into())),
                    _ => Err("expected --pgo off, generate[=DIR] or use=PATH".into()),
                }
            }
        }
    }

    pub(super) fn environment() -> Result<Self, String> {
        for key in ["BLOOD_PGO_USE", "BLOOD_PGO_GENERATE"] {
            let Some(value) = std::env::var_os(key) else {
                continue;
            };
            let value = value
                .to_str()
                .ok_or_else(|| format!("non-UTF-8 {key}"))?
                .trim();
            let lower = value.to_ascii_lowercase();
            if matches!(lower.as_str(), "" | "0" | "false" | "off" | "no") {
                continue;
            }
            if value.chars().any(char::is_control) {
                return Err(format!("invalid path in {key}"));
            }
            return Ok(if key == "BLOOD_PGO_USE" {
                Self::Use(value.into())
            } else if matches!(lower.as_str(), "1" | "yes" | "true" | "on") {
                Self::Generate(".".into())
            } else {
                Self::Generate(value.into())
            });
        }
        Ok(Self::Off)
    }
}

#[cfg(unix)]
impl Pgo {
    // Snapshot once. Every shard, including a cache hit, uses the digest
    // of exactly the counters read here even if training continues.
    pub(super) fn prepare(self, dir: &Path) -> io::Result<Self> {
        match self {
            Self::Off => Ok(Self::Off),
            Self::Generate(path) => {
                let out = std::path::absolute(path)?;
                let text = out
                    .to_str()
                    .filter(|s| s.len() < 900)
                    .ok_or_else(|| io::Error::other("invalid or too long Blood PGO directory"))?;
                std::fs::create_dir_all(&out)?;
                Ok(Self::Generate(text.into()))
            }
            Self::Use(path) => {
                let profile = PgoProfile::load(Path::new(&path)).map_err(io::Error::other)?;
                if profile.is_empty() || profile.files_ignored() != 0 {
                    return Err(io::Error::other("empty or corrupt Forge PGO profile"));
                }
                let bytes = profile.write_bytes();
                std::fs::write(dir.join("input.fprof"), &bytes)?;
                Ok(Self::Use(crate::hash::hex_of(&bytes)))
            }
        }
    }

    pub(super) fn mode(&self, dir: &Path) -> io::Result<forge::PgoMode> {
        Ok(match self {
            Self::Off => forge::PgoMode::Off,
            Self::Generate(path) => forge::PgoMode::Gen {
                output_path: path.clone(),
                atomic: true,
            },
            Self::Use(digest) => {
                let bytes = std::fs::read(dir.join("input.fprof"))?;
                if crate::hash::hex_of(&bytes) != *digest {
                    return Err(io::Error::other("Blood PGO snapshot changed"));
                }
                forge::PgoMode::Use(
                    PgoProfile::read_bytes(&bytes)
                        .map_err(io::Error::other)?
                        .into(),
                )
            }
        })
    }

    pub(super) fn report(&self, stats: &forge::CompileStats) -> io::Result<String> {
        match self {
            Self::Off => Ok(String::new()),
            Self::Generate(_) => {
                let Some(s) = stats.instrumented.as_ref().filter(|s| s.total_counters > 0) else {
                    return Err(io::Error::other("Blood PGO emitted no counters"));
                };
                Ok(format!(
                    ", PGO instrumented {} functions with {} counters",
                    s.instrumented_funcs, s.total_counters
                ))
            }
            Self::Use(digest) => {
                let Some(s) = stats.applied.as_ref() else {
                    return Err(io::Error::other("Blood PGO did not run"));
                };
                if s.matched == 0 || s.matched != s.total {
                    return Err(io::Error::other(format!(
                        "Blood PGO matched {}/{} functions ({} missing, {} mismatched)",
                        s.matched, s.total, s.missing, s.mismatched
                    )));
                }
                Ok(format!(
                    ", PGO matched {}/{} functions ({} hot, {} cold) profile={digest}",
                    s.matched, s.total, s.hot, s.cold
                ))
            }
        }
    }
}
