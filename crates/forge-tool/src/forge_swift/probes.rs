//! SwiftPM asks for the host compiler's version and options even for a
//! no-op rebuild. Keep the two streams of successful queries together.
//! The program invoked for actual driver jobs stays the selected swiftc.

use std::ffi::OsString;
use std::io::{self, IsTerminal, Write};
use std::path::Path;
use std::process::Command;

use super::mirror::Mirror;
use super::replay::{driver_override, probe_key};
use crate::hash::Hasher;
use crate::ir_front_end::{exit_code, run as exec};
use crate::store::Store;

pub(super) fn is_driver(path: &Path) -> bool {
    path.ends_with("usr/bin/forge-swiftc")
        && Mirror::of(path)
            .is_some_and(|m| m.root().file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("forge-") && n.ends_with(".xctoolchain")))
}

pub(super) fn eligible(args: &[String]) -> bool {
    args.first().is_some_and(|arg| matches!(arg.as_str(), "build" | "test" | "run"))
        && ["SWIFT_EXEC", "SWIFT_EXEC_MANIFEST", "SWIFTPM_CUSTOM_BIN_DIR", "SWIFT_DRIVER_SWIFT_FRONTEND_EXEC"].iter().all(|k| std::env::var_os(k).is_none())
        && !args.iter().any(|arg| {
            let arg = arg.strip_prefix("-Xswiftc=").unwrap_or(arg);
            matches!(
                arg.split('=').next().unwrap_or(arg),
                "--toolchain"
                    | "--toolset"
                    | "--swift-sdk"
                    | "--experimental-swift-sdk"
                    | "--destination"
                    | "--triple"
                    | "--sdk"
                    | "-driver-use-frontend-path"
                    | "-v"
                    | "--verbose"
                    | "--very-verbose"
                    | "--help"
                    | "-h"
                    | "--version"
                    | "--show-bin-path"
                    | "--print-manifest-job-graph"
            )
        })
}

fn seal(key: &str, record: &str) -> String {
    let mut h = Hasher::derive_key("forge swiftpm validated query v1");
    h.field(key);
    h.field(record);
    h.hex()
}

fn load(store: &Store, key: &str) -> Option<(String, String)> {
    let data = store.read_direct(key, 128 << 10)?;
    let (digest, json) = data.split_once('\n')?;
    if seal(key, json) != digest {
        return None;
    }
    serde_json::from_str(json).ok()
}

fn write(stdout: &[u8], stderr: &[u8], code: i32) -> i32 {
    if io::stderr().write_all(stderr).and_then(|()| io::stdout().write_all(stdout)).is_err() { 1 } else { code }
}

/// SwiftPM derives the runtime and plugin paths from the compiler location.
/// A binary must keep working after the probe directory is removed. Only
/// translate paths under this mirror's symlink to the selected library tree.
fn driver(mirror: &Mirror, real: &Path, args: &[OsString]) -> Command {
    let mut command = Command::new(real.with_file_name("swiftc"));
    let alias = mirror.root().join("usr/lib");
    let actual = real.ancestors().nth(2).map(|usr| usr.join("lib"));
    let installed = |path: &Path| {
        let relative = path.strip_prefix(&alias).ok()?;
        if !relative.components().all(|c| matches!(c, std::path::Component::Normal(_))) {
            return None;
        }
        Some(actual.as_ref()?.join(relative))
    };
    let mut rest = args;
    while let Some((arg, next)) = rest.split_first() {
        let rpath = |args: &[OsString]| args.len() >= 4 && args[0] == "-Xlinker" && args[1] == "-rpath" && args[2] == "-Xlinker";
        if rpath(rest)
            && let Some(path) = installed(Path::new(&rest[3]))
        {
            // Swift Build adds both the custom and default toolchains.
            // Keep the installed one in place, without a duplicate warning.
            rest = &rest[4..];
            if !(rpath(rest) && Path::new(&rest[3]) == path) {
                command.args(["-Xlinker", "-rpath", "-Xlinker"]).arg(path);
            }
        } else if (arg == "-plugin-path" || arg == "-L")
            && let Some(path) = next.first().and_then(|v| installed(Path::new(v)))
        {
            command.arg(arg).arg(path);
            rest = &next[1..];
        } else if let Some(path) = arg.to_str().and_then(|s| s.strip_prefix("-L")).and_then(|s| installed(Path::new(s))) {
            let mut search = OsString::from("-L");
            search.push(path);
            command.arg(search);
            rest = next;
        } else {
            command.arg(arg);
            rest = next;
        }
    }
    command
}

pub(super) fn run(mirror: &Mirror, real: &Path, args: &[OsString]) -> i32 {
    let mut command = driver(mirror, real, args);
    let [flag] = args else { return exec(command) };
    let flag = flag.to_str().unwrap_or("");
    if !matches!(flag, "-version" | "--version" | "-h" | "-print-target-info")
        || driver_override(|name| std::env::var_os(name))
        || io::stdout().is_terminal()
        || io::stderr().is_terminal()
        || !real.ends_with("XcodeDefault.xctoolchain/usr/bin/swift-frontend")
    {
        return exec(command);
    }
    // Query the live host and SDK each time. The driver also diagnoses
    // invalid SDK selectors, so let it handle any nonstandard SDK.
    if flag == "-print-target-info" {
        if std::env::var_os("SDKROOT").is_none_or(|sdk| {
            let path = Path::new(&sdk);
            path.is_absolute() && path.join("SDKSettings.json").is_file() && path.parent().is_some_and(|p| p.ends_with("MacOSX.platform/Developer/SDKs"))
        }) {
            let mut query = Command::new(real);
            query.arg(flag);
            return exec(query);
        }
        return exec(command);
    }
    let Some(key) = probe_key(real, flag) else { return exec(command) };
    let Ok(store) = Store::open(&Store::default_root()) else { return exec(command) };
    if let Some((stdout, stderr)) = load(&store, &key) {
        return write(stdout.as_bytes(), stderr.as_bytes(), 0);
    }
    let Ok(output) = command.output() else { return exec(command) };
    if output.status.success()
        && let (Ok(stdout), Ok(stderr)) = (str::from_utf8(&output.stdout), str::from_utf8(&output.stderr))
        && (stderr.is_empty() || (stderr.starts_with("swift-driver version: ") && !stderr.contains('\n')))
        && let Ok(json) = serde_json::to_string(&(stdout, stderr))
        && json.len() < 127 << 10
        && probe_key(real, flag).as_ref() == Some(&key)
    {
        let _ = store.write_direct(&key, &format!("{}\n{json}", seal(&key, &json)));
    }
    write(&output.stdout, &output.stderr, exit_code(output.status))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::private_tmp::PrivateDir;

    #[test]
    fn only_a_compiler_mirror_handles_swiftpm_queries() {
        assert!(is_driver(Path::new("/cache/swift-tools/forge-1234.xctoolchain/usr/bin/forge-swiftc")));
        for name in ["/usr/bin/swiftc", "/usr/bin/forge-swiftc", "/app/XcodeDefault.xctoolchain/usr/bin/forge-swiftc", "forge-swiftc"] {
            assert!(!is_driver(Path::new(name)), "{name}");
        }
        for options in [
            "build --sdk /",
            "build --toolchain=/x",
            "test --triple=x",
            "package resolve",
            "run --swift-sdk linux",
            "test -v",
            "build -Xswiftc=-driver-use-frontend-path -Xswiftc=/usr/bin/swift-frontend",
            "build --show-bin-path",
        ] {
            assert!(!eligible(&options.split_whitespace().map(String::from).collect::<Vec<_>>()), "{options}");
        }
    }

    #[test]
    fn only_a_mirror_path_can_be_removed_from_a_pair_of_runtime_paths() {
        let mirror = Mirror::of(Path::new("/mirror/usr/bin/forge-swiftc")).unwrap();
        let real = Path::new("/selected/usr/bin/swift-frontend");
        let run = |options: &str| {
            let args = options.split_whitespace().map(OsString::from).collect::<Vec<_>>();
            let cmd = driver(&mirror, real, &args);
            cmd.get_args().map(|x| x.to_str().unwrap()).collect::<Vec<_>>().join(" ")
        };
        let flag = "-Xlinker -rpath -Xlinker";
        let installed = format!("{flag} /selected/usr/lib/swift");
        let custom = format!("{flag} /mirror/usr/lib/swift");
        let other = format!("{flag} /additional");
        assert_eq!(run(&format!("{custom} {installed} {other}")), format!("{installed} {other}"));
        assert_eq!(run(&format!("{installed} {installed}")), format!("{installed} {installed}"));
        assert_eq!(run(&format!("{custom} {other}")), format!("{installed} {other}"));
        for option in ["-L", "-L ", "-plugin-path "] {
            assert_eq!(run(&format!("{option}/mirror/usr/lib/swift")), format!("{option}/selected/usr/lib/swift"));
        }
        for options in ["-L/mirror/usr/lib/../moved", "-L/other/usr/lib/swift", "-Xlinker -rpath -Xlinker", "-plugin-path", "/mirror/usr/lib/a"] {
            assert_eq!(run(options), options);
        }
    }

    #[test]
    fn swiftpm_help_and_version_records_check_both_streams_and_the_key() {
        let dir = PrivateDir::new("swiftpm-probes").unwrap();
        let store = Store::open(dir.path()).unwrap();
        let key = crate::hash::hex_of(b"version");
        let text = ("version 6.4.4\n".to_string(), "swift-driver version: 1.2 ".to_string());
        let json = serde_json::to_string(&text).unwrap();
        let record = format!("{}\n{json}", seal(&key, &json));
        store.write_direct(&key, &record).unwrap();
        assert_eq!(load(&store, &key), Some(text));
        let other = crate::hash::hex_of(b"other");
        store.write_direct(&other, &record).unwrap();
        assert_eq!(load(&store, &other), None);
        for bad in [record.replace("6.4.4", "6.4.5"), record.replace("1.2", "1.3"), String::new(), "a".repeat(129 << 10)] {
            store.write_direct(&key, &bad).unwrap();
            assert!(load(&store, &key).is_none());
        }
    }
}
