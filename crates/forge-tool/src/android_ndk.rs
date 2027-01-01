//! Android NDK discovery for Cargo and the C build scripts it runs.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;

use forge_aarch64::ANDROID_MIN_API as MIN_API;

pub const ANDROID_TARGET: &str = "aarch64-linux-android";
pub const API_ENV: &str = "FORGE_ANDROID_API";
pub const LINKER: &str = "CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER";
const CC: &str = "CC_aarch64_linux_android";
const AR: &str = "AR_aarch64_linux_android";

/// Prefer a native prebuilt when available. Apple Silicon also runs the
/// darwin-x86_64 distribution, as Windows on ARM does windows-x86_64.
fn ndk_host_tags() -> &'static [&'static str] {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("windows", "aarch64") => &["windows-aarch64", "windows-x86_64"],
        ("windows", _) => &["windows-x86_64"],
        ("macos", "aarch64") => &["darwin-aarch64", "darwin-x86_64"],
        ("macos", _) => &["darwin-x86_64"],
        ("linux", "aarch64") => &["linux-aarch64", "linux-x86_64"],
        _ => &["linux-x86_64"],
    }
}

fn prebuilt_bin(ndk: &Path) -> Option<PathBuf> {
    let prebuilt = ndk.join("toolchains/llvm/prebuilt");
    ndk_host_tags().iter().map(|tag| prebuilt.join(tag).join("bin")).find(|bin| bin.is_dir())
}

/// Android Studio installs NDKs side by side. Compare revisions numerically
/// and ignore incomplete installations without a prebuilt for this host.
fn sdk_bin(sdk: &Path) -> Option<PathBuf> {
    std::fs::read_dir(sdk.join("ndk")).ok()?.flatten().filter_map(|entry| {
        let name = entry.file_name();
        let version = name.to_str()?.split('.').map(str::parse::<u32>).collect::<Result<Vec<_>, _>>().ok()?;
        Some((version, prebuilt_bin(&entry.path())?))
    }).max().map(|(_, bin)| bin)
}

fn ndk_bin(env: &impl Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    // Cargo runs build scripts in each package's directory. Keep an NDK
    // path given relative to the invocation directory usable there too.
    let path = |key| std::path::absolute(env(key).filter(|v| !v.is_empty())?).ok();
    if let Some(bin) = path("ANDROID_NDK_BIN").filter(|p| p.is_dir()) {
        return Some(bin);
    }
    for key in ["ANDROID_NDK_HOME", "ANDROID_NDK_ROOT"] {
        if let Some(bin) = path(key).and_then(|ndk| prebuilt_bin(&ndk)) {
            return Some(bin);
        }
    }
    let default = if cfg!(windows) {
        path("LOCALAPPDATA").map(|dir| dir.join("Android/Sdk"))
    } else if cfg!(target_os = "macos") {
        path("HOME").map(|dir| dir.join("Library/Android/sdk"))
    } else {
        path("HOME").map(|dir| dir.join("Android/Sdk"))
    };
    [path("ANDROID_HOME"), path("ANDROID_SDK_ROOT"), default].into_iter().flatten().find_map(|sdk| sdk_bin(&sdk))
}

fn requested_api(value: Option<OsString>) -> Result<Option<u32>, String> {
    let Some(value) = value else { return Ok(None) };
    let api = value.to_str().and_then(|s| s.parse::<u32>().ok())
        .ok_or_else(|| format!("{API_ENV}={value:?} must be an Android API level of {MIN_API} or later"))?;
    if api < MIN_API {
        return Err(format!("{API_ENV}={api} is too low. Forge's TLSDESC thread-locals require Android API {MIN_API} or later"));
    }
    Ok(Some(api))
}

/// Only a versioned C wrapper sets a known API level. Windows NDKs also
/// ship a shell script with the same stem as the executable batch file.
fn clang_wrapper(bin: &Path, api: Option<u32>) -> Result<(u32, PathBuf), String> {
    let suffixes = if cfg!(windows) { ["-clang.cmd", "-clang.exe"] } else { ["-clang", "-clang.sh"] };
    let wrappers = std::fs::read_dir(bin).map_err(|e| format!("cannot read {}: {e}", bin.display()))?;
    wrappers.flatten().filter_map(|entry| {
        let name = entry.file_name();
        let rest = name.to_str()?.strip_prefix(ANDROID_TARGET)?;
        let (rank, digits) = suffixes.iter().enumerate().find_map(|(i, suffix)| Some((i, rest.strip_suffix(suffix)?)))?;
        if !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let level = digits.parse::<u32>().ok()?;
        if level < MIN_API || api.is_some_and(|want| want != level) || !entry.path().is_file() {
            return None;
        }
        Some((level, rank, entry.path()))
    }).min().map(|(level, _, path)| (level, path)).ok_or_else(|| {
        let level = api.map_or_else(|| format!("{MIN_API}+"), |n| n.to_string());
        format!("no Android ARM64 clang wrapper for API {level} in {}", bin.display())
    })
}

pub struct AndroidNdk {
    pub api: u32,
    pub clang: PathBuf,
}

impl AndroidNdk {
    pub fn discover() -> Result<Self, String> {
        Self::find(&|k| std::env::var_os(k), requested_api(std::env::var_os(API_ENV))?)
    }

    fn find(env: &impl Fn(&str) -> Option<OsString>, api: Option<u32>) -> Result<Self, String> {
        let bin = ndk_bin(env).ok_or("Android NDK not found (set ANDROID_NDK_HOME or ANDROID_NDK_BIN)")?;
        let (api, clang) = clang_wrapper(&bin, api)?;
        Ok(Self { api, clang })
    }

    pub fn tool(&self, name: &str) -> Option<PathBuf> {
        let path = self.clang.with_file_name(format!("{name}{}", std::env::consts::EXE_SUFFIX));
        path.is_file().then_some(path)
    }
}

/// A target-specific variable would shadow even an explicit TARGET_CC or
/// CC. Check all of cc's spellings before setting any defaults. The note
/// describes the linker only when Forge actually selects it.
pub fn inject_cargo_env(
    cmd: &mut Command,
    env: impl Fn(&str) -> Option<OsString>,
    configured: impl Fn(&str) -> bool,
) -> Result<Option<String>, String> {
    let api = requested_api(env(API_ENV))?;
    let set = |key: &str| env(key).is_some() || configured(key);
    let linker = !set(LINKER);
    let cc = ![CC, "CC_aarch64-linux-android", "TARGET_CC", "CC"].into_iter().any(set);
    let ar = ![AR, "AR_aarch64-linux-android", "TARGET_AR", "AR"].into_iter().any(set);
    if !linker && !cc && !ar {
        return Ok(None);
    }
    let ndk = match AndroidNdk::find(&env, api) {
        Ok(ndk) => ndk,
        Err(why) => return Ok(linker.then(|| format!("{why}. Set {LINKER} to choose a linker manually"))),
    };
    if cc {
        cmd.env(CC, &ndk.clang);
    }
    if ar && let Some(tool) = ndk.tool("llvm-ar") {
        cmd.env(AR, tool);
    }
    Ok(linker.then(|| {
        cmd.env(LINKER, &ndk.clang);
        format!("Android NDK: using {} as the API {} linker", ndk.clang.display(), ndk.api)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::private_tmp::PrivateDir;
    use std::fs;

    fn wrapper_name(api: u32) -> String {
        let suffix = if cfg!(windows) { ".cmd" } else { "" };
        format!("{ANDROID_TARGET}{api}-clang{suffix}")
    }

    fn tools(bin: &Path) {
        fs::create_dir_all(bin).unwrap();
        for api in [21, 29, 35] {
            fs::write(bin.join(wrapper_name(api)), []).unwrap();
        }
        fs::write(bin.join(format!("llvm-ar{}", std::env::consts::EXE_SUFFIX)), []).unwrap();
    }

    #[test]
    fn lowest_compatible_api_or_exact_override() {
        let temp = PrivateDir::new("android-api").unwrap();
        let bin = temp.path();
        for name in [
            "aarch64-linux-android28-clang", "aarch64-linux-android28-clang.cmd",
            "aarch64-linux-android29-clang++", "aarch64-linux-android29-clang++.cmd",
            "aarch64-linux-android+29-clang", "aarch64-linux-android+29-clang.cmd",
            "aarch64-linux-android29-clang.cmd.bak", "aarch64-linux-android-clang",
        ] {
            fs::write(bin.join(name), []).unwrap();
        }
        assert!(clang_wrapper(bin, None).unwrap_err().contains("API 29+"));
        for level in [35, 31] {
            fs::write(bin.join(wrapper_name(level)), []).unwrap();
        }
        assert_eq!(clang_wrapper(bin, None).unwrap().0, 31);
        for name in ["aarch64-linux-android29-clang", "aarch64-linux-android29-clang.cmd"] {
            fs::write(bin.join(name), []).unwrap();
        }
        assert_eq!(clang_wrapper(bin, None).unwrap(), (29, bin.join(wrapper_name(29))));
        assert_eq!(clang_wrapper(bin, Some(35)).unwrap().0, 35);
        assert!(clang_wrapper(bin, Some(30)).is_err());
    }

    #[test]
    fn explicit_ndk_and_side_by_side_sdks() {
        let temp = PrivateDir::new("android-sdk").unwrap();
        let sdk = temp.path();
        let ndk = sdk.join("ndk/28.1.1");
        let suffix = Path::new("toolchains/llvm/prebuilt").join(ndk_host_tags()[0]).join("bin");
        let bin = ndk.join(&suffix);
        tools(&bin);
        let older = sdk.join("ndk/9.2.0");
        tools(&older.join(&suffix));
        fs::create_dir_all(sdk.join("ndk/30.0.0")).unwrap();
        for (key, path) in [
            ("ANDROID_NDK_BIN", bin.as_path()), ("ANDROID_NDK_HOME", &ndk), ("ANDROID_NDK_ROOT", &ndk),
            ("ANDROID_HOME", sdk), ("ANDROID_SDK_ROOT", sdk),
        ] {
            let env = |name: &str| (name == key).then(|| path.as_os_str().to_owned());
            let found = AndroidNdk::find(&env, None).unwrap();
            assert_eq!(found.clang, bin.join(wrapper_name(29)), "{key}");
            assert!(found.tool("llvm-ar").is_some());
            assert!(found.tool("llvm-strip").is_none());
        }
        let env = |key: &str| match key {
            "ANDROID_NDK_HOME" => Some(older.clone().into_os_string()),
            "ANDROID_HOME" => Some(sdk.as_os_str().to_owned()),
            _ => None,
        };
        assert_eq!(ndk_bin(&env), Some(older.join(suffix)));
    }

    #[test]
    fn defaults_only_fill_unset_tools_without_requiring_strip() {
        let temp = PrivateDir::new("android-env").unwrap();
        let bin = temp.path();
        tools(bin);
        let configure = |user: &[&str]| {
            let mut cmd = Command::new("cargo");
            let env = |key: &str| match key {
                "ANDROID_NDK_BIN" => Some(bin.as_os_str().to_owned()),
                API_ENV => Some("35".into()),
                _ => user.contains(&key).then(|| "mine".into()),
            };
            let note = inject_cargo_env(&mut cmd, env, |_| false).unwrap();
            let vars: std::collections::BTreeMap<_, _> = cmd.get_envs()
                .map(|(key, value)| (key.to_str().unwrap().to_owned(), PathBuf::from(value.unwrap()))).collect();
            (vars, note)
        };
        let (vars, note) = configure(&[]);
        assert!(note.unwrap().contains("API 35"));
        assert_eq!(vars[LINKER], bin.join(wrapper_name(35)));
        assert_eq!(vars[CC], vars[LINKER]);
        assert_eq!(vars[AR], bin.join(format!("llvm-ar{}", std::env::consts::EXE_SUFFIX)));
        for (cc, ar) in [(CC, AR), ("CC_aarch64-linux-android", "AR_aarch64-linux-android"), ("TARGET_CC", "TARGET_AR"), ("CC", "AR")] {
            let (vars, note) = configure(&[cc, ar, LINKER]);
            assert!(vars.is_empty(), "{cc}, {ar}");
            assert!(note.is_none());
            let (vars, _) = configure(&[cc]);
            assert!(!vars.contains_key(CC) && vars.contains_key(AR) && vars.contains_key(LINKER));
        }
    }

    #[test]
    fn diagnostics_require_an_unconfigured_linker() {
        let mut cmd = Command::new("cargo");
        let missing = inject_cargo_env(&mut cmd, |_| None, |_| false).unwrap().unwrap();
        assert!(missing.contains(LINKER));
        let env = |key: &str| (key == LINKER).then(|| "mine".into());
        assert_eq!(inject_cargo_env(&mut cmd, env, |_| false).unwrap(), None);
        for invalid in ["28", "wrong"] {
            let env = |key: &str| (key == API_ENV).then(|| invalid.into());
            let err = inject_cargo_env(&mut cmd, env, |_| false).unwrap_err();
            assert!(err.contains(API_ENV) && err.contains("29"), "{err}");
        }
        assert_eq!(cmd.get_envs().count(), 0);
    }
}
