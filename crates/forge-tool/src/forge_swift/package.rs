//! `forge swift`: the `swift` command, with Forge's store and code generation
//! for the packages SwiftPM builds.
//!
//! SwiftPM plans the build. The swiftc driver plans each module and calls
//! Forge through `-driver-use-frontend-path` ([`super::frontend`]). With
//! Apple's swiftc, SwiftPM can also query
//! compiler capabilities through the toolchain mirror.

use std::path::{Path, PathBuf};
use std::process::Command;

use super::{BIN_ENV, MODE_ENV, parse_args, past_wrappers};
use crate::ir_front_end::{Mode, Say, env_var, mode_from_env, run};

fn usage() -> &'static str {
    "usage: forge swift [--forge-mode=off|cache|forge] [--forge-explain] [--forge-frontend=SWIFT]
                   [--forge-no-embed-ir] <swift command and arguments>

Runs swift. For `build`, `test` and `run` with `-c release`, the modules SwiftPM
compiles go through Forge's build store, and its code generation when asked:
`forge swift build -c release`. Everything after the Forge options goes to swift
unchanged, and any other swift command runs untouched.

  --forge-mode=MODE        cache: swiftc compiles, and the store keeps the modules
                           (the default); forge: swiftc writes the LLVM IR and the
                           modules, Forge compiles the objects, and the store keeps
                           both; off: swift alone, untouched. Default: FORGE_SWIFT,
                           or cache
  --forge-explain          say on stderr, once swift is done, what Forge compiled,
                           what the store had, and what swiftc compiled, and why
  --forge-frontend=SWIFT   the swift to run. Default: the one next to
                           FORGE_SWIFT_BIN, or swift on PATH
  --forge-no-embed-ir      leave Forge's IR out of the objects (`__DWARF,__forge_ir`,
                           which link-time optimization reads)
  --forge-help             this text

Help on swift: forge swift --help."
}

/// `forge swift`.
pub(crate) fn cmd(args: &[String]) -> i32 {
    #[cfg(target_os = "macos")]
    if let [flag, pid, frontend] = args
        && flag == "--forge-run-lease"
        && let Ok(pid) = pid.parse()
    {
        return wait_for_run(pid, frontend);
    }
    if args.first().is_some_and(|a| a == "--forge-help") {
        println!("{}", usage());
        return 0;
    }
    let parsed = match parse_args(args) {
        Ok(parsed) => parsed,
        Err(e) => {
            eprintln!("forge: {e}\n{}", usage());
            return 2;
        }
    };
    let (from_env, note) = mode_from_env(MODE_ENV, Mode::Cache, std::env::var_os(MODE_ENV).as_deref());
    if let Some(note) = note {
        eprintln!("forge: note: {note}");
    }
    let mode = parsed.mode.unwrap_or(from_env);
    let say = Say { on: parsed.explain, command: "swift" };
    let swift = match (&parsed.frontend, env_var(BIN_ENV)) {
        (Some(swift), _) => PathBuf::from(swift),
        (None, Some(swiftc)) if Path::new(&swiftc).components().count() > 1 => Path::new(&swiftc).with_file_name("swift"),
        _ => PathBuf::from("swift"),
    };
    let swift = match past_wrappers("swift", Some(swift)) {
        Ok(swift) => swift,
        Err(e) => {
            eprintln!("forge: {e}");
            return 127;
        }
    };
    if let Some(status) = super::raw_invocation("swift", &swift, &parsed.rest) {
        return status;
    }
    let request = Request::read(&parsed.rest);
    let hooked = match (mode, request) {
        (Mode::Off, _) => Err("mode off".into()),
        (_, Err(why)) => Err(why),
        (_, Ok(request)) => hooked(&swift, mode, !parsed.no_embed_ir, say, &parsed.rest, &request),
    };
    match hooked {
        Ok(code) => code,
        Err(why) => {
            say.line(format_args!("swift runs alone: {why}"));
            let Some((_, rest)) = parsed.rest.split_first() else { return run(Command::new(&swift)) };
            let mut launch = dispatch(&swift, mode, say, None, &parsed.rest);
            launch.command.args(rest);
            #[cfg(target_os = "macos")]
            if launch.cache.is_some() {
                let status = launch.wait(say);
                return match status {
                    Ok(status) => crate::ir_front_end::exit_code(status),
                    Err(e) => crate::ir_front_end::not_run(&launch.command, &e),
                };
            }
            run(launch.command)
        }
    }
}

struct Launch {
    command: Command,
    #[cfg_attr(not(unix), allow(dead_code))]
    driver: Option<String>,
    #[cfg(target_os = "macos")]
    cache: Option<super::sdk_cache::Cache>,
}

#[cfg(unix)]
impl Launch {
    fn wait(&mut self, say: Say) -> std::io::Result<std::process::ExitStatus> {
        let _signals = crate::ir_front_end::Signals::catch();
        #[cfg(target_os = "macos")]
        if let Some(cache) = self.cache.take() {
            return cache.run(&mut self.command, say);
        }
        let _ = say;
        crate::ir_front_end::spawn_and_wait(&mut self.command)
    }
}

/// The system swift launcher sets the SDK and header search environment
/// through xcrun before redispatching to SwiftPM. Go through the same
/// launcher for a known SwiftPM entry point in the selected toolchain.
/// Other toolchains, wrappers and commands keep their own dispatch.
fn dispatch(swift: &Path, mode: Mode, say: Say, hook: Option<&Path>, args: &[String]) -> Launch {
    let action = args[0].as_str();
    #[cfg(target_os = "macos")]
    if mode != Mode::Off
        && swift == Path::new("/usr/bin/swift")
        && matches!(action, "build" | "test" | "run" | "package")
        && !super::replay::driver_override(|key| std::env::var_os(key))
        && let Some(real) = hook.map(Path::to_owned).or_else(|| super::adjacent_frontend(swift))
        && real.ends_with("XcodeDefault.xctoolchain/usr/bin/swift-frontend")
    {
        let tool = format!("swift-{action}");
        let package = real.with_file_name("swift-package");
        if package.is_file() && real.with_file_name(&tool).canonicalize().ok().as_ref() == Some(&package) {
            let mut command = Command::new("/usr/bin/xcrun");
            let options = Request::options(args).ok();
            // SwiftPM finds both its host and target compiler beside the
            // entry point. Keep the selected program and xcrun environment.
            // The mirror caches only driver probes. Actual object jobs
            // still follow the requested compiler mode.
            let mut deferred = None;
            let driver = if options.is_some()
                && super::probes::eligible(args)
                && real.with_file_name("swiftc").canonicalize().as_ref().ok() == Some(&real)
                && let Some(sdk) = super::sdk_cache::default_sdk(&real)
                && let Ok(driver) = super::mirror::Mirror::driver(&real)
                && let entry = driver.root().join("usr/bin").join(&tool)
                && entry.canonicalize().ok().as_ref() == Some(&package)
            {
                // A hooked build with no work has a single, stable explanation.
                // Run replaces this process, so report its dispatch now.
                if hook.is_some() && action != "run" {
                    deferred = Some(tool);
                } else {
                    say.line(format_args!("xcrun {tool} through the compiler mirror"));
                }
                // Keep CPATH and LIBRARY_PATH from the default launcher.
                // An explicit xcrun --sdk would drop both.
                let mut root = std::ffi::OsString::from("SDKROOT=");
                root.push(sdk);
                command.arg("/usr/bin/env").arg(root).arg(entry);
                Some(driver)
            } else {
                if hook.is_none() {
                    say.line(format_args!("xcrun {tool}"));
                }
                command.arg(tool);
                None
            };
            let cache = options.and_then(|(request, _)| {
                let scratch = scratch(&request).ok()?;
                super::sdk_cache::Cache::plan(args, &real, &scratch, driver.as_ref())
            });
            return Launch { command, driver: deferred, cache };
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = (mode, say, hook);
    let mut command = Command::new(swift);
    command.arg(action);
    Launch {
        command,
        driver: None,
        #[cfg(target_os = "macos")]
        cache: None,
    }
}

/// What `forge swift` reads in the arguments of `swift build`, `test` or `run`.
#[derive(Debug, Default, PartialEq, Eq)]
struct Request {
    package: Option<String>,
    scratch: Option<String>,
    /// Whether the debug information is asked for, rather than SwiftPM's
    /// default for a release build.
    debug_info: bool,
}

/// SwiftPM's options followed by a value, to tell its own from the arguments
/// of the program `swift run` runs. (One that is not here ends what is read.)
const WITH_VALUE: &[&str] = &[
    "--package-path", "--cache-path", "--config-path", "--security-path", "--scratch-path", "--build-path", "--swift-sdks-path", "--pkg-config-path",
    "--manifest-cache", "--default-registry-url", "--resolver-fingerprint-checking", "--resolver-signing-entity-checking", "--netrc-file", "-c",
    "--configuration", "-Xcc", "-Xswiftc", "-Xlinker", "-Xcxx", "-Xxcbuild", "-Xbuild-tools-swiftc", "--triple", "--sdk", "--arch", "--sanitize", "-j",
    "--jobs", "--build-system", "-debug-info-format", "--debug-info-format", "--traits", "--explicit-target-dependency-import-check", "--product",
    "--target", "--filter", "--skip", "--num-workers", "--xunit-output", "-s", "--specifier",
];

impl Request {
    /// Reads them, or says why swift runs alone.
    fn read(args: &[String]) -> Result<Request, String> {
        let (request, optimized) = Self::options(args)?;
        if !optimized {
            return Err("a debug build (no `-c release`)".into());
        }
        Ok(request)
    }

    fn options(args: &[String]) -> Result<(Request, bool), String> {
        let command = args.first().map_or("", String::as_str);
        if !matches!(command, "build" | "test" | "run") {
            return Err(if command.is_empty() { "no command".into() } else { format!("`{command}` is not build, test or run") });
        }
        let (mut request, mut optimized) = (Request::default(), false);
        let mut i = 1;
        while let Some(arg) = args.get(i) {
            i += 1;
            if arg == "--" || (command == "run" && !arg.starts_with('-')) {
                break;
            }
            let (name, value) = match arg.split_once('=') {
                Some((name, value)) if WITH_VALUE.contains(&name) => (name, Some(value)),
                _ if WITH_VALUE.contains(&arg.as_str()) => {
                    i += 1;
                    (arg.as_str(), args.get(i - 1).map(String::as_str))
                }
                _ => (arg.split('=').next().unwrap_or(arg), None),
            };
            match (name, value) {
                ("--build-system", Some(system)) if !matches!(system, "native" | "swiftbuild") => {
                    return Err(format!("the {system} build system selects its own tools"));
                }
                ("-v" | "-vv" | "--verbose" | "--very-verbose" | "--print-manifest-job-graph", _) => {
                    return Err(format!("{name} reports the original jobs"));
                }
                ("-Xswiftc", Some(flag)) if super::reports_jobs(flag) => return Err(format!("{flag} reports the original jobs")),
                ("-c" | "--configuration", Some(value)) => optimized = value == "release",
                ("-Xswiftc", Some("-O" | "-Osize" | "-Ounchecked")) => optimized = true,
                ("-Xswiftc", Some(flag)) if flag == "-driver-use-frontend-path" => return Err(format!("{flag} names the frontend")),
                ("-Xswiftc", Some(flag)) if flag.starts_with("-g") && flag != "-gnone" => request.debug_info = true,
                ("-debug-info-format" | "--debug-info-format", Some(_)) => request.debug_info = true,
                ("--package-path", Some(path)) => request.package = Some(path.into()),
                ("--scratch-path" | "--build-path", Some(path)) => request.scratch = Some(path.into()),
                ("--toolchain" | "--toolset" | "--swift-sdk" | "--experimental-swift-sdk" | "--destination", _) => {
                    return Err(format!("{name} can name another compiler"));
                }
                _ => {}
            }
        }
        Ok((request, optimized))
    }
}

/// Runs swift with forge for the frontend of its compiler.
#[cfg(unix)]
fn hooked(swift: &Path, mode: Mode, embed_ir: bool, say: Say, args: &[String], request: &Request) -> Result<i32, String> {
    use super::mirror::{DRIVER_OPTION, Mirror, Settings};
    use super::{FRONTEND_ENV, toolchain_frontend};
    use crate::ir_front_end::{exit_code, not_run};

    if !cfg!(any(target_os = "macos", target_os = "linux")) {
        return Err("no Swift frontend for this host".into());
    }
    if let Some(name) = ["SWIFT_EXEC", FRONTEND_ENV].iter().find(|name| std::env::var_os(name).is_some()) {
        return Err(format!("{name} names the compiler"));
    }
    let scratch = scratch(request)?;
    let real = toolchain_frontend(swift)?;
    let mut settings = Settings::new(mode, embed_ir);
    settings.line_tables = !request.debug_info;
    settings.log = say.on;
    settings.keep_env();
    let mirror = Mirror::make(&scratch.join("forge-swift"), &real, &settings).map_err(|e| format!("{}: {e}", scratch.display()))?;
    let frontend = mirror.frontend();
    let frontend = frontend.to_str().ok_or("a path that is not UTF-8")?;
    let mut launch = dispatch(swift, mode, say, Some(&real), args);
    launch.command.args(["-Xswiftc", DRIVER_OPTION, "-Xswiftc", frontend]).args(&args[1..]);
    let lease = super::module_lease()?;
    #[cfg(target_os = "macos")]
    if args[0] == "run" {
        // SwiftPM execs the product but closes nonstandard descriptors. Keep
        // the lock outside its process group and leave signal delivery to it.
        hold_for_run(lease, if say.on { frontend } else { "" }).map_err(|e| format!("Swift module lease: {e}"))?;
        return Ok(run(launch.command));
    }
    #[cfg(target_os = "linux")]
    if args[0] == "run" {
        // Keep SwiftPM's exec semantics, including its PID and signals.
        return Ok(run(launch.command));
    }
    let status = launch.wait(say);
    drop(lease);
    explain(&mirror, say, launch.driver.as_deref());
    Ok(match status {
        Ok(status) => exit_code(status),
        Err(e) => not_run(&launch.command, &e),
    })
}

#[cfg(unix)]
fn explain(mirror: &super::mirror::Mirror, say: Say, driver: Option<&str>) {
    let said = mirror.said();
    if let Some(tool) = driver.filter(|_| !said.is_empty()) {
        say.line(format_args!("xcrun {tool} through the compiler mirror"));
    }
    for line in said.lines() {
        say.line(format_args!("{line}"));
    }
    if say.on && said.is_empty() {
        say.line(format_args!("SwiftPM compiled no module"));
    }
}

/// Pass the locked directory as stdin. Wait for registration before exec,
/// and detach so the program can wait for its own children with waitpid(-1).
#[cfg(target_os = "macos")]
fn hold_for_run(lease: std::fs::File, frontend: &str) -> std::io::Result<()> {
    use std::io::{self, Read};
    use std::os::unix::process::CommandExt;
    use std::process::Stdio;

    let mut guard = Command::new(std::env::current_exe()?);
    guard.args(["swift", "--forge-run-lease", &std::process::id().to_string(), frontend])
        .current_dir("/").process_group(0).stdin(lease).stdout(Stdio::piped());
    if frontend.is_empty() {
        guard.stderr(Stdio::null());
    }
    // SAFETY: only async-signal-safe calls between fork and exec.
    unsafe {
        guard.pre_exec(|| match libc::fork() {
            -1 => Err(io::Error::last_os_error()),
            0 => Ok(()),
            _ => libc::_exit(0),
        });
    }
    let mut child = guard.spawn()?;
    child.wait()?;
    child.stdout.unwrap().read_exact(&mut [0])
}

/// NOTE_EXIT follows the same PID through both execs, including SIGKILL.
#[cfg(target_os = "macos")]
fn wait_for_run(pid: usize, frontend: &str) -> i32 {
    use std::io::{self, Write};
    use std::ptr::{null, null_mut};

    // The guard must not prolong any pipes or locks the caller passed to
    // Swift. Finish reading /dev/fd before closing any of its entries.
    let Ok(fds) = std::fs::read_dir("/dev/fd") else { return 1 };
    let inherited: Vec<i32> = fds.filter_map(|e| e.ok()?.file_name().to_str()?.parse().ok()).collect();
    let mut event = libc::kevent {
        ident: pid, filter: libc::EVFILT_PROC, flags: libc::EV_ADD | libc::EV_ONESHOT,
        fflags: libc::NOTE_EXIT, data: 0, udata: null_mut(),
    };
    // SAFETY: this dedicated process owns its inherited descriptors. Each
    // kevent call supplies one event for the indicated input or output.
    unsafe {
        for fd in inherited.into_iter().filter(|&fd| fd > libc::STDERR_FILENO) {
            libc::close(fd);
        }
        let queue = libc::kqueue();
        if queue < 0 || libc::kevent(queue, &event, 1, null_mut(), 0, null()) < 0 {
            return 1;
        }
        if io::stdout().write_all(b"\n").is_err() {
            return 1;
        }
        libc::close(libc::STDOUT_FILENO);
        while libc::kevent(queue, null(), 0, &mut event, 1, null()) < 0 {
            if io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
                return 1;
            }
        }
        libc::close(libc::STDIN_FILENO);
    }
    if let Some(mirror) = super::mirror::Mirror::of(Path::new(frontend)) {
        explain(&mirror, Say { on: true, command: "swift" }, None);
    }
    0
}

#[cfg(not(unix))]
fn hooked(_: &Path, _: Mode, _: bool, _: Say, _: &[String], _: &Request) -> Result<i32, String> {
    Err("no Swift frontend for this host".into())
}

/// Where SwiftPM builds the package.
#[cfg(unix)]
fn scratch(request: &Request) -> Result<PathBuf, String> {
    let cwd = std::env::current_dir().map_err(|e| format!("the working directory: {e}"))?;
    if let Some(scratch) = request.scratch.clone().or_else(|| env_var("SWIFTPM_BUILD_DIR")) {
        return Ok(cwd.join(scratch));
    }
    let start = cwd.join(request.package.as_deref().unwrap_or("."));
    let start = start.canonicalize().map_err(|e| format!("{}: {e}", start.display()))?;
    let package = start.ancestors().find(|dir| dir.join("Package.swift").is_file());
    Ok(package.ok_or_else(|| format!("no Package.swift in {} or above it", start.display()))?.join(".build"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_of_swift_commands() {
        let read = |args: &str| Request::read(&args.split_whitespace().map(String::from).collect::<Vec<_>>());
        let plain = Request::default();
        for args in [
            "build -c release --build-system=native",
            "test --build-system swiftbuild -c release",
            "run -c release app --build-system other",
            "run -c release app --verbose",
            "run -c release -- -v",
            "build -c release -Xswiftc --build-system -Xswiftc other",
        ] {
            assert_eq!(read(args), Ok(Request::default()), "{args}");
        }
        for args in ["build -c release", "test --configuration release", "run -c=release app", "build --configuration=release", "build -Xswiftc -O", "run -c release app -c debug"] {
            assert_eq!(read(args), Ok(Request::default()), "{args}");
        }
        assert_eq!(read("build --package-path p -c release --scratch-path s"), Ok(Request { package: Some("p".into()), scratch: Some("s".into()), ..plain }));
        for args in ["build -c release -Xswiftc -g", "build -c release --debug-info-format dwarf", "build -c release -debug-info-format=dwarf"] {
            assert!(read(args).unwrap().debug_info, "{args}");
        }
        assert!(!read("build -c release -Xswiftc -gnone").unwrap().debug_info);
        for (args, why) in [
            ("", "no command"),
            ("package clean", "`package` is not"),
            ("--version", "`--version` is not"),
            ("build", "a debug build"),
            ("test", "a debug build"),
            ("build -c debug", "a debug build"),
            ("build -c release -c debug", "a debug build"),
            // The program's.
            ("run app -c release", "a debug build"),
            ("run -- -c release", "a debug build"),
            ("build -c release -v", "original jobs"),
            ("test -c release -vv", "original jobs"),
            ("run -c release --very-verbose app", "original jobs"),
            ("build -c release -Xswiftc -v", "original jobs"),
            ("test -c release -Xswiftc=-driver-print-actions", "original jobs"),
            ("build -c release --toolchain t", "--toolchain can name"),
            ("build -c release --build-system=other", "selects its own tools"),
            ("build -c release --swift-sdk=wasm", "--swift-sdk can name"),
            ("build -c release -Xswiftc -driver-use-frontend-path -Xswiftc x", "names the frontend"),
        ] {
            let got = read(args).unwrap_err();
            assert!(got.contains(why), "{args}: {got}");
        }
    }
}
