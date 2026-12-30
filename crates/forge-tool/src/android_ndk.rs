//! Android NDK discovery and link configuration for `aarch64-linux-android`.
//!
//! Forge's AArch64 backend emits ELF TLSDESC (`R_AARCH64_TLSDESC`)
//! thread-locals, which Bionic's dynamic linker resolves only on API 29
//! (Android 10) and later, so the NDK clang wrapper must target
//! [`MIN_API`] or newer. Android 15+ devices may use 16 KiB pages, so a
//! `cdylib` packed into an APK needs `-Wl,-z,max-page-size=16384` to keep
//! its `LOAD` segments aligned for direct mmap ([`PAGE_ALIGN_LINK_ARG`]).
//!
//! Discovery needs no configuration: `ANDROID_HOME` / `ANDROID_SDK_ROOT`,
//! then the standard Android Studio SDK install location for the host OS
//! (`%LOCALAPPDATA%\Android\Sdk` on Windows, `~/Library/Android/sdk` on
//! macOS, `~/Android/Sdk` on Linux). On Windows the NDK ships each clang
//! wrapper twice, as an extension-less shell script and as a `.cmd` batch
//! file; only the batch file is a program a Windows process can execute,
//! so it is the one picked there.

use std::path::{Path, PathBuf};
use std::process::Command;

/// The Rust target triple of 64-bit Android.
pub const ANDROID_TARGET: &str = "aarch64-linux-android";

/// Oldest API level the NDK clang wrapper may target: Forge emits TLSDESC
/// thread-locals, which Bionic resolves only on API 29+. Keep in sync with
/// `forge_aarch64::ANDROID_MIN_API`.
pub const MIN_API: u32 = 29;

/// ELF `LOAD` segment alignment Android 15+ 16 KiB-page devices require for
/// direct APK mmap of a native library. Keep in sync with
/// `forge_aarch64::ANDROID_MAX_PAGE_SIZE`.
pub const MAX_PAGE_SIZE: u32 = 16384;

/// The linker flag that keeps `LOAD` segments [`MAX_PAGE_SIZE`]-aligned, as
/// one `-C link-arg=` value: the NDK clang wrapper forwards `-Wl,` arguments
/// to LLD.
pub const PAGE_ALIGN_LINK_ARG: &str = "-Wl,-z,max-page-size=16384";

/// The environment variable that pins the API level discovery picks,
/// overriding the newest installed level that is at least [`MIN_API`].
pub const API_ENV: &str = "FORGE_ANDROID_API";

/// Whether `target` is the Android triple Forge compiles for.
pub fn is_android_target(target: &str) -> bool {
    target == ANDROID_TARGET
}

/// Numeric sort key for a versioned directory name (`34.0.0` -> `[34, 0, 0]`).
fn version_key(name: &str) -> Vec<u64> {
    let mut key = Vec::new();
    let mut current = String::new();
    for ch in name.chars().chain(std::iter::once(' ')) {
        if ch.is_ascii_digit() {
            current.push(ch);
        } else if !current.is_empty() {
            key.push(current.parse().unwrap_or(0));
            current.clear();
        }
    }
    key
}

/// Newest version-numbered directory under `parent` (`ndk/26.1.1`,
/// `build-tools/34.0.0`).
fn newest_versioned_dir(parent: &Path) -> Option<PathBuf> {
    let mut best: Option<(Vec<u64>, PathBuf)> = None;
    for entry in std::fs::read_dir(parent).ok()?.flatten() {
        if !entry.path().is_dir() {
            continue;
        }
        let key = version_key(&entry.file_name().to_string_lossy());
        if key.is_empty() {
            continue;
        }
        let better = match &best {
            Some((best_key, _)) => key > *best_key,
            None => true,
        };
        if better {
            best = Some((key, entry.path()));
        }
    }
    best.map(|(_, path)| path)
}

/// The SDK locations searched, in order. Pure over the environment so tests
/// can drive the selection with their own directories.
fn sdk_candidates() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    for var in ["ANDROID_HOME", "ANDROID_SDK_ROOT"] {
        if let Ok(home) = std::env::var(var) {
            if !home.is_empty() {
                candidates.push(PathBuf::from(home));
            }
        }
    }
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        candidates.push(PathBuf::from(local).join("Android").join("Sdk"));
    }
    if let Ok(home) = std::env::var("HOME") {
        #[cfg(target_os = "macos")]
        candidates.push(PathBuf::from(&home).join("Library").join("Android").join("sdk"));
        #[cfg(not(target_os = "macos"))]
        candidates.push(PathBuf::from(&home).join("Android").join("Sdk"));
    }
    candidates
}

/// The first existing directory among `candidates`.
fn pick_sdk(candidates: &[PathBuf]) -> Option<PathBuf> {
    candidates.iter().find(|dir| dir.is_dir()).cloned()
}

/// The Android SDK: `ANDROID_HOME` / `ANDROID_SDK_ROOT`, then the standard
/// Android Studio install location for the host OS.
pub fn sdk_dir() -> Result<PathBuf, String> {
    pick_sdk(&sdk_candidates())
        .ok_or("Android SDK not found (set ANDROID_HOME or ANDROID_SDK_ROOT)".into())
}

/// The prebuilt host tags of the NDK's LLVM toolchain, most native first.
/// 64-bit Windows on ARM and Apple Silicon Macs can run the x86_64 prebuilt
/// under emulation, so it stays as a fallback.
fn ndk_host_tags() -> &'static [&'static str] {
    #[cfg(all(windows, target_arch = "aarch64"))]
    return &["windows-aarch64", "windows-x86_64"];
    #[cfg(all(windows, target_arch = "x86_64"))]
    return &["windows-x86_64"];
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    return &["darwin-aarch64", "darwin-x86_64"];
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    return &["darwin-x86_64"];
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    return &["linux-aarch64", "linux-x86_64"];
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    return &["linux-x86_64"];
    #[allow(unreachable_code)]
    &["linux-x86_64"]
}

/// `<sdk>/ndk/<newest>/toolchains/llvm/prebuilt/<host-tag>/bin`.
pub fn ndk_bin_dir(sdk: &Path) -> Result<PathBuf, String> {
    let ndk = newest_versioned_dir(&sdk.join("ndk"))
        .ok_or("no NDK under <sdk>/ndk/* (install the NDK side by side with the SDK)")?;
    let prebuilt = ndk.join("toolchains").join("llvm").join("prebuilt");
    for tag in ndk_host_tags() {
        let bin = prebuilt.join(tag).join("bin");
        if bin.is_dir() {
            return Ok(bin);
        }
    }
    Err(format!(
        "no NDK LLVM prebuilt bin under {} (looked for host tags: {})",
        prebuilt.display(),
        ndk_host_tags().join(", ")
    ))
}

/// The API level encoded in an NDK clang wrapper name:
/// `aarch64-linux-android29-clang.cmd` -> `Some(29)`. The C++ driver
/// (`-clang++`), the unversioned wrapper, and backup files are refused: a
/// Rust link drives the C compiler, and only a versioned wrapper guarantees
/// the API floor.
fn clang_api(file_name: &str) -> Option<u32> {
    let rest = file_name.strip_prefix("aarch64-linux-android")?;
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return None;
    }
    let rest = rest[digits.len()..].strip_prefix("-clang")?;
    // Only an optional single extension may follow (`-clang`, `-clang.cmd`).
    if rest.is_empty() || (rest.starts_with('.') && rest.len() > 1 && rest[1..].chars().all(|c| c.is_ascii_alphanumeric())) {
        digits.parse().ok()
    } else {
        None
    }
}

/// Whether `path` is a wrapper this host can execute, and its preference
/// rank: the `.cmd` batch file on Windows, the extension-less shell script
/// elsewhere. A Windows process cannot execute the shell script, and a
/// Unix one has no use for the batch file, so the other form is refused.
fn wrapper_rank(path: &Path) -> Option<u8> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    match (cfg!(windows), ext.as_str()) {
        (true, "cmd") => Some(0),
        (true, "exe") => Some(1),
        (true, _) => None,
        (false, "") => Some(0),
        (false, "sh") => Some(1),
        (false, _) => None,
    }
}

/// Every executable `aarch64-linux-android<API>-clang` wrapper in the NDK's
/// bin directory, as `(api, path)`, newest API first. On Windows the `.cmd`
/// batch wrapper wins over the extension-less shell script of the same API
/// level: a Windows process cannot execute the shell script.
pub fn clang_wrappers(bin: &Path) -> Vec<(u32, PathBuf)> {
    let mut by_api: std::collections::BTreeMap<u32, Vec<PathBuf>> = std::collections::BTreeMap::new();
    for entry in std::fs::read_dir(bin).ok().into_iter().flatten().flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if let Some(api) = clang_api(&name) {
            by_api.entry(api).or_default().push(path);
        }
    }
    by_api
        .into_iter()
        .rev()
        .filter_map(|(api, mut paths)| {
            paths.retain(|p| wrapper_rank(p).is_some());
            paths.sort_by_key(|p| wrapper_rank(p).unwrap_or(u8::MAX));
            paths.into_iter().next().map(|path| (api, path))
        })
        .collect()
}

/// A short human-readable list of `(api, file name)` pairs for error messages.
fn describe(wrappers: &[(u32, PathBuf)]) -> String {
    let names: Vec<String> = wrappers
        .iter()
        .map(|(api, path)| format!("{api} ({})", path.file_name().unwrap_or_default().to_string_lossy()))
        .collect();
    if names.is_empty() {
        "none".into()
    } else {
        names.join(", ")
    }
}

/// The clang wrapper for `api` — the newest installed level that is at least
/// [`MIN_API`] when `api` is `None` — or why none qualifies.
pub fn clang_wrapper(bin: &Path, api: Option<u32>) -> Result<(u32, PathBuf), String> {
    let wrappers = clang_wrappers(bin);
    let found = match api {
        Some(want) => wrappers.iter().find(|(level, _)| *level == want),
        None => wrappers.iter().find(|(level, _)| *level >= MIN_API),
    };
    found
        .map(|(level, path)| (*level, path.clone()))
        .ok_or_else(|| {
            let requirement = match api {
                Some(want) => format!("aarch64-linux-android{want}-clang"),
                None => format!("aarch64-linux-android{MIN_API}+-clang (Forge's TLSDESC thread-locals need API {MIN_API}+)"),
            };
            format!("no {requirement} wrapper in {} (found: {})", bin.display(), describe(&wrappers))
        })
}

/// `llvm-ar` / `llvm-strip` next to the clang wrappers: the `.exe` first on
/// Windows, the bare name first elsewhere.
fn llvm_tool(bin: &Path, name: &str) -> Result<PathBuf, String> {
    let exe = format!("{name}.exe");
    let (first, second) = if cfg!(windows) { (exe.as_str(), name) } else { (name, exe.as_str()) };
    for candidate in [bin.join(first), bin.join(second)] {
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    Err(format!("NDK {name} not found in {}", bin.display()))
}

/// A discovered NDK: the tools linking `aarch64-linux-android` needs.
#[derive(Debug, Clone)]
pub struct AndroidNdk {
    /// The API level of the clang wrapper found.
    pub api: u32,
    /// The clang wrapper rustc links with (`-C linker=`).
    pub clang: PathBuf,
    /// `llvm-ar`, for the `cc` crate's C sources.
    pub ar: PathBuf,
    /// `llvm-strip`, for dropping everything the loader never reads while
    /// keeping `.dynsym` (where `JNI_OnLoad` lives).
    pub strip: PathBuf,
}

impl AndroidNdk {
    /// Discover the newest installed NDK, honoring [`API_ENV`] for an
    /// explicit API level.
    pub fn discover() -> Result<Self, String> {
        let api = std::env::var(API_ENV)
            .ok()
            .map(|v| v.parse::<u32>().map_err(|_| format!("{API_ENV}={v:?} is not an API level number")))
            .transpose()?;
        Self::discover_in(&sdk_dir()?, api)
    }

    /// Discover the NDK under an explicit SDK directory — the testable core
    /// of [`Self::discover`].
    pub fn discover_in(sdk: &Path, api: Option<u32>) -> Result<Self, String> {
        let bin = ndk_bin_dir(sdk)?;
        let (api, clang) = clang_wrapper(&bin, api)?;
        Ok(Self {
            api,
            clang,
            ar: llvm_tool(&bin, "llvm-ar")?,
            strip: llvm_tool(&bin, "llvm-strip")?,
        })
    }

    /// The environment Cargo reads for this target: the linker (which
    /// becomes rustc's `-C linker=`, an explicit linker Forge's wrapper
    /// respects), and the C compiler and archiver of the `cc` crate for
    /// crates with C sources.
    pub fn cargo_env(&self) -> [(&'static str, String); 3] {
        let clang = self.clang.to_string_lossy().into_owned();
        [
            ("CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER", clang.clone()),
            ("CC_aarch64_linux_android", clang),
            ("AR_aarch64_linux_android", self.ar.to_string_lossy().into_owned()),
        ]
    }

    /// The `cargo_env()` entries the process environment does not already
    /// define: an explicit environment always wins over discovery.
    fn envs_to_set(&self, is_set: impl Fn(&str) -> bool) -> Vec<(&'static str, String)> {
        self.cargo_env().into_iter().filter(|(key, _)| !is_set(key)).collect()
    }
}

/// The rustflags that keep a linked `cdylib` loadable on 16 KiB-page
/// devices: the page-alignment flag as `-C link-arg=` pairs, ready for
/// `RUSTFLAGS` or a cargo config `rustflags` array.
pub fn page_align_rustflags() -> Vec<String> {
    vec!["-C".into(), format!("link-arg={PAGE_ALIGN_LINK_ARG}")]
}

/// Set the discovered NDK's environment on a cargo `Command` for every
/// variable the user did not already set. Returns the API level discovered,
/// or why discovery failed (the caller decides whether that is fatal; the
/// build itself fails at link time either way when no linker is configured).
pub fn inject_cargo_env(cmd: &mut Command) -> Result<u32, String> {
    let ndk = AndroidNdk::discover()?;
    for (key, value) in ndk.envs_to_set(|key| std::env::var_os(key).is_some()) {
        cmd.env(key, value);
    }
    Ok(ndk.api)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A temporary directory tree that removes itself on drop.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("forge-android-ndk-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// The host tag `ndk_bin_dir` will find first on this machine.
    fn host_tag() -> &'static str {
        ndk_host_tags()[0]
    }

    /// A fake SDK with one NDK whose bin directory holds `files`.
    fn fake_sdk(root: &Path, ndk_version: &str, files: &[String]) -> PathBuf {
        let sdk = root.join("sdk");
        let bin = sdk
            .join("ndk")
            .join(ndk_version)
            .join("toolchains")
            .join("llvm")
            .join("prebuilt")
            .join(host_tag())
            .join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        for file in files {
            std::fs::write(bin.join(file), b"").unwrap();
        }
        sdk
    }

    /// The wrapper file name this host executes for `api`.
    fn wrapper_name(api: u32) -> String {
        if cfg!(windows) {
            format!("aarch64-linux-android{api}-clang.cmd")
        } else {
            format!("aarch64-linux-android{api}-clang")
        }
    }

    /// The `llvm-ar` file name on this host.
    fn ar_name() -> &'static str {
        if cfg!(windows) { "llvm-ar.exe" } else { "llvm-ar" }
    }

    /// The tool files of a complete fake NDK bin directory.
    fn tool_files(api: u32) -> Vec<String> {
        let mut files = vec![wrapper_name(api), ar_name().to_string(), "llvm-strip".to_string()];
        if cfg!(windows) {
            files.push("llvm-strip.exe".to_string());
        }
        files
    }

    #[test]
    fn version_key_orders_numerically() {
        assert!(version_key("9.0") < version_key("10.0"));
        assert_eq!(version_key("34.0.0"), vec![34, 0, 0]);
        assert_eq!(version_key("26.1.10909125"), vec![26, 1, 10909125]);
        assert!(version_key("ndk").is_empty());
    }

    #[test]
    fn newest_versioned_dir_picks_the_highest_version() {
        let temp = TempDir::new("versions");
        for name in ["7.0.1", "12.4.0", "9.9.9"] {
            std::fs::create_dir_all(temp.path().join(name)).unwrap();
        }
        let newest = newest_versioned_dir(temp.path()).unwrap();
        assert_eq!(newest.file_name().unwrap().to_string_lossy(), "12.4.0");
        assert!(newest_versioned_dir(&temp.path().join("missing")).is_none());
    }

    #[test]
    fn pick_sdk_takes_the_first_existing_directory() {
        let temp = TempDir::new("sdk-pick");
        let existing = temp.path().join("real");
        std::fs::create_dir_all(&existing).unwrap();
        let missing = temp.path().join("missing");
        assert_eq!(pick_sdk(&[missing.clone(), existing.clone()]), Some(existing.clone()));
        assert_eq!(pick_sdk(&[missing]), None);
    }

    #[test]
    fn clang_api_parses_only_versioned_c_wrappers() {
        assert_eq!(clang_api("aarch64-linux-android29-clang.cmd"), Some(29));
        assert_eq!(clang_api("aarch64-linux-android35-clang"), Some(35));
        assert_eq!(clang_api("aarch64-linux-android29-clang.exe"), Some(29));
        // The C++ driver, the unversioned wrapper, and lookalikes are refused.
        assert_eq!(clang_api("aarch64-linux-android29-clang++.cmd"), None);
        assert_eq!(clang_api("aarch64-linux-android-clang.cmd"), None);
        assert_eq!(clang_api("aarch64-linux-android29-clang.cmd.bak"), None);
        assert_eq!(clang_api("x86_64-linux-android29-clang.cmd"), None);
        assert_eq!(clang_api("llvm-ar.exe"), None);
    }

    #[test]
    fn clang_wrappers_prefers_the_executable_form_and_newest_api() {
        let temp = TempDir::new("wrappers");
        let bin = temp.path();
        // Both forms of three API levels, plus decoys that must be ignored.
        for name in [
            "aarch64-linux-android21-clang",
            "aarch64-linux-android21-clang.cmd",
            "aarch64-linux-android29-clang",
            "aarch64-linux-android29-clang.cmd",
            "aarch64-linux-android35-clang",
            "aarch64-linux-android35-clang.cmd",
            "aarch64-linux-android29-clang++.cmd",
        ] {
            std::fs::write(bin.join(name), b"").unwrap();
        }
        let wrappers = clang_wrappers(bin);
        let apis: Vec<u32> = wrappers.iter().map(|(api, _)| *api).collect();
        // Newest first; the API 21 wrapper is listed too (the floor is
        // enforced by clang_wrapper, not by the scan).
        assert_eq!(apis, [35, 29, 21], "{wrappers:?}");
        for (_, path) in &wrappers {
            let name = path.file_name().unwrap().to_string_lossy();
            if cfg!(windows) {
                assert!(name.ends_with(".cmd"), "Windows must pick the .cmd batch wrapper, got {name}");
            } else {
                assert!(!name.contains('.'), "Unix must pick the extension-less script, got {name}");
            }
        }
    }

    #[test]
    fn clang_wrapper_enforces_the_api_floor() {
        let temp = TempDir::new("floor");
        let bin = temp.path();
        std::fs::write(bin.join(wrapper_name(21)), b"").unwrap();
        // Only an API below the TLSDESC floor: refused with a clear reason.
        let err = clang_wrapper(bin, None).unwrap_err();
        assert!(err.contains("API 29+"), "{err}");
        // An explicit request for the old level is honored all the same.
        assert_eq!(clang_wrapper(bin, Some(21)).unwrap().0, 21);
        // With qualifying wrappers present, the newest qualifying level wins.
        std::fs::write(bin.join(wrapper_name(29)), b"").unwrap();
        std::fs::write(bin.join(wrapper_name(34)), b"").unwrap();
        assert_eq!(clang_wrapper(bin, None).unwrap().0, 34);
        assert_eq!(clang_wrapper(bin, Some(29)).unwrap().0, 29);
        assert!(clang_wrapper(bin, Some(30)).is_err());
    }

    #[test]
    fn discover_in_finds_the_whole_tool_set() {
        let temp = TempDir::new("discover");
        let sdk = fake_sdk(temp.path(), "27.0.12077973", &tool_files(29));
        let ndk = AndroidNdk::discover_in(&sdk, None).unwrap();
        assert_eq!(ndk.api, 29);
        assert!(ndk.clang.ends_with(&wrapper_name(29)));
        assert!(ndk.ar.ends_with(ar_name()));
        assert!(ndk.strip.file_name().unwrap().to_string_lossy().starts_with("llvm-strip"));
        // The newest NDK version wins when several are installed side by side.
        fake_sdk(temp.path(), "28.0.13004108", &tool_files(35));
        assert_eq!(AndroidNdk::discover_in(&sdk, None).unwrap().api, 35);
        // A missing archiver is a discovery error, not a silent surprise.
        let bare_root = temp.path().join("bare");
        let bare = fake_sdk(&bare_root, "27.0.0", &[wrapper_name(29)]);
        assert!(AndroidNdk::discover_in(&bare, None).is_err());
        // No NDK at all.
        assert!(AndroidNdk::discover_in(temp.path(), None).is_err());
    }

    #[test]
    fn cargo_env_uses_cargo_and_cc_conventions() {
        let temp = TempDir::new("env");
        let sdk = fake_sdk(temp.path(), "27.0.0", &tool_files(29));
        let ndk = AndroidNdk::discover_in(&sdk, None).unwrap();
        let env = ndk.cargo_env();
        let keys: Vec<&str> = env.iter().map(|(k, _)| *k).collect();
        assert_eq!(
            keys,
            ["CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER", "CC_aarch64_linux_android", "AR_aarch64_linux_android"]
        );
        // The linker and the C compiler are the same clang wrapper.
        assert_eq!(env[0].1, env[1].1);
        assert!(env[0].1.ends_with(&wrapper_name(29)));
        // An explicit environment wins: only unset variables are injected.
        let set = ndk.envs_to_set(|key| key == "CC_aarch64_linux_android");
        let set_keys: Vec<&str> = set.iter().map(|(k, _)| *k).collect();
        assert_eq!(set_keys, ["CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER", "AR_aarch64_linux_android"]);
        assert!(ndk.envs_to_set(|_| true).is_empty());
    }

    #[test]
    fn page_align_rustflags_are_link_arg_pairs() {
        assert_eq!(page_align_rustflags(), ["-C", "link-arg=-Wl,-z,max-page-size=16384"]);
        assert_eq!(MAX_PAGE_SIZE, 16384);
        assert_eq!(MIN_API, 29);
        assert!(is_android_target(ANDROID_TARGET));
        assert!(!is_android_target("aarch64-unknown-linux-gnu"));
    }
}
