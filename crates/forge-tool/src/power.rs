//! Concurrency and QoS budgets (`--power`, `FORGE_POWER`: `auto`, `eco`, `max`) for Cargo `-j` and `-Zthreads`.
//! Shares the machine budget with `scheduler.rs` and per-unit thread capping with `wrapper.rs`.

use std::ffi::OsString;
use std::path::Path;
use std::process::Command;

const RESERVED_CORES: usize = 4;
const TASKPOLICY: &str = "/usr/sbin/taskpolicy";
pub const SMALL_CRATE_SOURCE: u64 = 150_000;
pub const LOW_CORE_LIMIT: usize = 4;
pub const LARGE_WORKSPACE_PACKAGES: usize = 40;

pub fn adaptive_threads_env(cores: usize, packages: usize, apple_release: bool) -> String {
    if cores <= LOW_CORE_LIMIT && packages >= LARGE_WORKSPACE_PACKAGES {
        format!("final:{SMALL_CRATE_SOURCE}")
    } else if apple_release && (2..=LOW_CORE_LIMIT).contains(&cores) && packages >= 3 * cores {
        format!("early:{SMALL_CRATE_SOURCE}")
    } else {
        SMALL_CRATE_SOURCE.to_string()
    }
}

pub fn lockfile_packages(lockfile: &Path) -> usize {
    use std::io::{BufRead, BufReader};
    let Ok(file) = std::fs::File::open(lockfile) else { return 0 };
    let (mut reader, mut line, mut count) = (BufReader::new(file), String::new(), 0);
    while count < LARGE_WORKSPACE_PACKAGES && reader.read_line(&mut line).is_ok_and(|n| n > 0) {
        if line.trim() == "[[package]]" {
            count += 1;
        }
        line.clear();
    }
    count
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Auto,
    Eco,
    Max,
}

impl Mode {
    pub fn choose(flag: Option<&str>, env: Option<&str>) -> Result<Mode, String> {
        let (name, value) = match (flag, env.filter(|v| !v.is_empty())) {
            (Some(v), _) => ("--power", v),
            (None, Some(v)) => ("FORGE_POWER", v),
            (None, None) => return Ok(Mode::Auto),
        };
        match value {
            "auto" => Ok(Mode::Auto),
            "eco" => Ok(Mode::Eco),
            "max" => Ok(Mode::Max),
            _ => Err(format!("{name}: `{value}` is not `auto`, `eco` or `max`")),
        }
    }
}

pub trait Machine {
    fn on_battery(&self) -> bool;
    fn in_ci(&self) -> bool {
        false
    }
    fn headless(&self) -> bool {
        false
    }
    fn cores(&self) -> usize;
    fn p_cores(&self) -> usize;
}

const CI_VARS: &[&str] = &[
    "CI", "GITHUB_ACTIONS", "GITLAB_CI", "BUILDKITE", "CIRCLECI",
    "JENKINS_URL", "TF_BUILD", "TRAVIS", "BITBUCKET_BUILD_NUMBER",
];

pub(crate) fn ci_env(var: impl Fn(&str) -> Option<String>) -> bool {
    CI_VARS.iter().any(|name| {
        var(name).is_some_and(|v| {
            let v = v.trim();
            !v.is_empty() && !v.eq_ignore_ascii_case("false") && v != "0"
        })
    })
}

pub(crate) fn in_ci() -> bool {
    ci_env(|name| std::env::var(name).ok())
}

/// Headless Linux (no X11/Wayland display and outside WSL) does not reserve interactive cores.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn linux_headless(var: impl Fn(&str) -> Option<String>) -> bool {
    !["DISPLAY", "WAYLAND_DISPLAY", "WSL_DISTRO_NAME", "WSL_INTEROP"]
        .iter()
        .any(|name| var(name).is_some_and(|v| !v.trim().is_empty()))
}

pub struct Host;

impl Machine for Host {
    fn in_ci(&self) -> bool {
        in_ci()
    }

    fn headless(&self) -> bool {
        #[cfg(target_os = "linux")]
        { linux_headless(|name| std::env::var(name).ok()) }
        #[cfg(not(target_os = "linux"))]
        { false }
    }

    fn on_battery(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            if let Some(on_batt) = macos_on_battery() {
                return on_batt;
            }
            Command::new("/usr/bin/pmset")
                .args(["-g", "batt"])
                .output()
                .is_ok_and(|out| out.status.success() && draws_from_battery(&String::from_utf8_lossy(&out.stdout)))
        }
        #[cfg(target_os = "linux")]
        { linux_on_battery(Path::new("/sys/class/power_supply")) }
        #[cfg(windows)]
        { windows_on_battery() }
        #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
        { false }
    }

    fn cores(&self) -> usize {
        std::thread::available_parallelism().map_or(1, |n| n.get())
    }

    fn p_cores(&self) -> usize {
        #[cfg(target_os = "linux")]
        let p_cores = std::fs::read_to_string("/sys/devices/cpu_core/cpus").ok().and_then(|list| cpu_list_len(&list));
        #[cfg(windows)]
        let p_cores = windows_processor_cores().and_then(|records| windows_p_cores(&records));
        #[cfg(not(any(target_os = "linux", windows)))]
        let p_cores = sysctl_int(c"hw.perflevel0.physicalcpu");
        p_cores.map_or(self.cores(), |n| n.min(self.cores()))
    }
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn linux_on_battery(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else { return false };
    let read = |dir: &Path, name: &str| std::fs::read_to_string(dir.join(name)).map(|v| v.trim().to_owned()).unwrap_or_default();
    let (mut external, mut discharging) = (false, false);
    for entry in entries.flatten() {
        let supply = entry.path();
        match read(&supply, "type").as_str() {
            "Battery" if read(&supply, "scope") != "Device" => discharging |= read(&supply, "status") == "Discharging",
            "Mains" | "USB" | "USB_C" | "USB_PD" | "Wireless" => external |= read(&supply, "online") == "1",
            _ => {}
        }
    }
    discharging && !external
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn cpu_list_len(list: &str) -> Option<usize> {
    let list = list.trim();
    if list.is_empty() {
        return None;
    }
    list.split(',')
        .try_fold(0usize, |n, range| {
            let (first, last) = range.split_once('-').unwrap_or((range, range));
            let (first, last): (usize, usize) = (first.trim().parse().ok()?, last.trim().parse().ok()?);
            n.checked_add(last.checked_sub(first)?)?.checked_add(1)
        })
        .filter(|&n| n > 0)
}

#[cfg(windows)]
fn windows_on_battery() -> bool {
    #[repr(C)]
    #[derive(Default)]
    struct SystemPowerStatus {
        ac_line_status: u8,
        battery_flag: u8,
        battery_life_percent: u8,
        system_status_flag: u8,
        battery_life_time: u32,
        battery_full_life_time: u32,
    }
    unsafe extern "system" {
        fn GetSystemPowerStatus(status: *mut SystemPowerStatus) -> i32;
    }
    let mut status = SystemPowerStatus::default();
    // SAFETY: the call fills the structure it is given, nothing else.
    let known = unsafe { GetSystemPowerStatus(&mut status) } != 0;
    known && windows_battery_status(status.ac_line_status, status.battery_flag)
}

#[cfg_attr(not(windows), allow(dead_code))]
fn windows_battery_status(ac_line_status: u8, battery_flag: u8) -> bool {
    ac_line_status == 0 && battery_flag != 255 && battery_flag & 128 == 0
}

#[cfg(windows)]
fn windows_processor_cores() -> Option<Vec<u8>> {
    unsafe extern "system" {
        fn GetLogicalProcessorInformationEx(relationship: u32, buffer: *mut u8, length: *mut u32) -> i32;
    }
    const RELATION_PROCESSOR_CORE: u32 = 0;
    let mut len = 0u32;
    // SAFETY: a null buffer of length 0 only asks for the size needed.
    unsafe { GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, std::ptr::null_mut(), &mut len) };
    let mut buffer = vec![0u64; (len as usize).div_ceil(8)];
    // SAFETY: `buffer` holds at least `len` bytes; the call writes at most `len`.
    if len == 0 || unsafe { GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buffer.as_mut_ptr().cast(), &mut len) } == 0 {
        return None;
    }
    Some(buffer.iter().flat_map(|w| w.to_ne_bytes()).take(len as usize).collect())
}

#[cfg_attr(not(windows), allow(dead_code))]
fn windows_p_cores(records: &[u8]) -> Option<usize> {
    let cores = windows_cores(records)?;
    let top = cores.iter().map(|&(class, _)| class).max()?;
    if cores.iter().all(|&(class, _)| class == top) {
        return None;
    }
    Some(cores.iter().filter(|&&(class, _)| class == top).map(|&(_, n)| n).sum()).filter(|&n| n > 0)
}

#[cfg_attr(not(windows), allow(dead_code))]
fn windows_cores(mut records: &[u8]) -> Option<Vec<(u8, usize)>> {
    const RELATION_PROCESSOR_CORE: u32 = 0;
    const MASK: usize = size_of::<usize>();
    const GROUP_AFFINITY: usize = MASK + 8;
    let u32_at = |b: &[u8], at: usize| Some(u32::from_ne_bytes(b.get(at..at + 4)?.try_into().ok()?));
    let mut cores = Vec::new();
    while !records.is_empty() {
        let size = u32_at(records, 4)? as usize;
        let record = records.get(..size).filter(|_| size >= 32)?;
        if u32_at(record, 0)? == RELATION_PROCESSOR_CORE {
            let class = record[9];
            let groups = u16::from_ne_bytes([record[30], record[31]]) as usize;
            let masks = record.get(32..32 + groups * GROUP_AFFINITY)?;
            let logical: u32 = masks
                .as_chunks::<GROUP_AFFINITY>()
                .0
                .iter()
                .map(|g| usize::from_ne_bytes(g[..MASK].try_into().unwrap()).count_ones())
                .sum();
            cores.push((class, logical as usize));
        }
        records = &records[size..];
    }
    Some(cores)
}

/// Query macOS battery status via dlopen'd IOKit/CoreFoundation to avoid spawning `pmset`.
#[cfg(target_os = "macos")]
fn macos_on_battery() -> Option<bool> {
    use crate::framework::Framework;
    use std::ffi::{CStr, c_char, c_void};
    type CopyPowerSourcesInfo = unsafe extern "C" fn() -> *const c_void;
    type GetProvidingPowerSourceType = unsafe extern "C" fn(snapshot: *const c_void) -> *const c_void;
    type Release = unsafe extern "C" fn(cf: *const c_void);
    type StringGetCString = unsafe extern "C" fn(the_string: *const c_void, buffer: *mut c_char, buffer_size: isize, encoding: u32) -> u8;
    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
    let iokit = Framework::open(c"/System/Library/Frameworks/IOKit.framework/IOKit")?;
    let core_foundation = Framework::open(c"/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")?;
    // SAFETY: IOKit / CoreFoundation C API, each symbol with its documented
    // signature, with null checks and matching CFRelease.
    unsafe {
        let copy_power_sources_info: CopyPowerSourcesInfo = iokit.symbol(c"IOPSCopyPowerSourcesInfo")?;
        let get_providing_power_source_type: GetProvidingPowerSourceType = iokit.symbol(c"IOPSGetProvidingPowerSourceType")?;
        let release: Release = core_foundation.symbol(c"CFRelease")?;
        let string_get_c_string: StringGetCString = core_foundation.symbol(c"CFStringGetCString")?;
        let info = copy_power_sources_info();
        if info.is_null() {
            return None;
        }
        let kind = get_providing_power_source_type(info);
        let mut buf = [0 as c_char; 64];
        let on_batt = if !kind.is_null()
            && string_get_c_string(kind, buf.as_mut_ptr(), buf.len() as isize, K_CF_STRING_ENCODING_UTF8) != 0
        {
            Some(CStr::from_ptr(buf.as_ptr()).to_bytes() == b"Battery Power")
        } else {
            None
        };
        release(info);
        on_batt
    }
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn draws_from_battery(pmset: &str) -> bool {
    pmset.lines().any(|l| l.starts_with("Now drawing from") && l.contains("'Battery Power'"))
}

#[cfg(target_os = "macos")]
fn sysctl_int(name: &std::ffi::CStr) -> Option<usize> {
    use std::ffi::{c_char, c_int, c_void};
    unsafe extern "C" {
        fn sysctlbyname(name: *const c_char, old: *mut c_void, old_len: *mut usize, new: *mut c_void, new_len: usize) -> c_int;
    }
    let mut value: c_int = 0;
    let mut len = size_of::<c_int>();
    // SAFETY: `value` is `len` bytes, and nothing is set.
    let failed = unsafe { sysctlbyname(name.as_ptr(), (&raw mut value).cast(), &mut len, std::ptr::null_mut(), 0) };
    (failed == 0 && len == size_of::<c_int>() && value > 0).then_some(value as usize)
}

#[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
fn sysctl_int(_: &std::ffi::CStr) -> Option<usize> {
    None
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    pub jobs: usize,
    pub threads: usize,
    pub llvm_threads: usize,
    pub background: bool,
}

impl Budget {
    fn max_budget(cores: usize) -> Budget {
        let threads = cores.min(4);
        Budget { jobs: cores, threads, llvm_threads: threads, background: false }
    }

    pub fn of_for(mode: Mode, frontend_check: bool, machine: &impl Machine) -> Budget {
        let cores = machine.cores().max(1);
        match mode {
            Mode::Max => Self::max_budget(cores),
            Mode::Auto if machine.in_ci() => Self::max_budget(cores),
            Mode::Auto if !machine.on_battery() => {
                if machine.headless() {
                    Self::max_budget(cores)
                } else if frontend_check {
                    // Keep llvm_threads = 1 so proc-macros/build scripts share K1 store keys with `build`.
                    Budget { jobs: cores, threads: cores.min(4), llvm_threads: 1, background: false }
                } else {
                    let reserved = if cores <= 4 { 0 } else { (cores / 4).min(RESERVED_CORES) };
                    let jobs = cores.saturating_sub(reserved).max(1);
                    Budget { jobs, threads: jobs.min(2), llvm_threads: 1, background: false }
                }
            }
            Mode::Auto | Mode::Eco => Budget { jobs: (machine.p_cores() / 2).max(1), threads: 1, llvm_threads: 1, background: true },
        }
    }

    pub fn with_threads(mut self, threads: Option<&str>) -> Result<Budget, String> {
        if let Some(v) = threads.filter(|v| !v.is_empty()) {
            let n: usize = v.trim().parse().map_err(|_| format!("FORGE_THREADS: `{v}` is not a number"))?;
            (self.threads, self.llvm_threads) = (n.max(1), n.max(1));
        }
        Ok(self)
    }
}

#[derive(Default)]
pub struct JobSettings<'a> {
    pub flag: Option<&'a str>,
    pub forge: Option<&'a str>,
    pub cargo: Option<&'a str>,
    pub jobserver: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Jobs {
    pub count: usize,
    pub forward: bool,
    pub explicit: bool,
}

impl Jobs {
    pub fn choose(s: &JobSettings, budget: &Budget, cores: usize) -> Result<Jobs, String> {
        let explicit = |count, forward| Ok(Jobs { count, forward: forward && !s.jobserver, explicit: true });
        let mode = |forward| Ok(Jobs { count: budget.jobs, forward: forward && !s.jobserver, explicit: false });
        fn given(v: Option<&str>) -> Option<&str> {
            v.map(str::trim).filter(|v| !v.is_empty())
        }
        if let Some(v) = given(s.flag) {
            return jobs(v, cores).map_or(mode(false), |n| explicit(n, false));
        }
        if let Some(v) = given(s.forge) {
            let n = jobs(v, cores).ok_or_else(|| format!("FORGE_JOBS: `{v}` is not a number of jobs"))?;
            return explicit(n, true);
        }
        match given(s.cargo) {
            Some(v) => jobs(v, cores).map_or(mode(false), |n| explicit(n, false)),
            None => mode(true),
        }
    }
}

fn jobs(v: &str, cores: usize) -> Option<usize> {
    if v == "default" {
        return Some(cores);
    }
    match v.parse::<i32>().ok()? {
        0 => None,
        n if n > 0 => Some(n as usize),
        n => Some(cores.saturating_sub(n.unsigned_abs() as usize).max(1)),
    }
}

pub fn inherited_jobserver(var: impl Fn(&str) -> Option<String>) -> bool {
    let Some(flags) = ["CARGO_MAKEFLAGS", "MAKEFLAGS", "MFLAGS"].iter().find_map(|v| var(v)) else { return false };
    let auth = flags.split_whitespace().rev().find_map(|f| f.strip_prefix("--jobserver-auth=").or_else(|| f.strip_prefix("--jobserver-fds=")));
    auth.is_some_and(|auth| match auth.split_once(',') {
        Some((read, write)) if !auth.starts_with("fifo:") => [read, write].iter().all(|fd| fd.parse().is_ok_and(is_inherited_pipe)),
        _ => true,
    })
}

#[cfg(unix)]
fn is_inherited_pipe(fd: i32) -> bool {
    // SAFETY: both only ask about the descriptor, which may be closed, and
    // `stat` is plain data.
    unsafe {
        let flags = libc::fcntl(fd, libc::F_GETFD);
        let mut stat: libc::stat = std::mem::zeroed();
        flags >= 0 && flags & libc::FD_CLOEXEC == 0 && libc::fstat(fd, &mut stat) == 0 && stat.st_mode & libc::S_IFMT == libc::S_IFIFO
    }
}

#[cfg(not(unix))]
fn is_inherited_pipe(_: i32) -> bool {
    true
}

pub fn can_clamp() -> bool {
    cfg!(target_os = "macos") && Path::new(TASKPOLICY).exists()
}

/// Wrap `cmd` with `taskpolicy -c utility /usr/bin/env`, re-injecting `DYLD_*` stripped by SIP.
pub fn clamped(cmd: &Command) -> Command {
    let mut vars: std::collections::BTreeMap<OsString, OsString> = std::env::vars_os().collect();
    let mut out = Command::new(TASKPOLICY);
    for (name, value) in cmd.get_envs() {
        match value {
            Some(v) => {
                out.env(name, v);
                vars.insert(name.into(), v.into());
            }
            None => {
                out.env_remove(name);
                vars.remove(name);
            }
        }
    }
    if let Some(dir) = cmd.get_current_dir() {
        out.current_dir(dir);
    }
    out.args(["-c", "utility", "/usr/bin/env"]);
    for (mut name, value) in vars {
        if name.to_str().is_some_and(|n| n.starts_with("DYLD_")) {
            name.push("=");
            name.push(value);
            out.arg(name);
        }
    }
    out.arg(cmd.get_program()).args(cmd.get_args());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy)]
    struct Fake { battery: bool, ci: bool, headless: bool, cores: usize, p_cores: usize }
    impl Machine for Fake {
        fn on_battery(&self) -> bool { self.battery }
        fn in_ci(&self) -> bool { self.ci }
        fn headless(&self) -> bool { self.headless }
        fn cores(&self) -> usize { self.cores }
        fn p_cores(&self) -> usize { self.p_cores }
    }
    const M4: Fake = Fake { battery: false, ci: false, headless: false, cores: 14, p_cores: 10 };

    #[test]
    fn platform_cpu_and_battery_parsers() {
        for (s, exp) in [("0-7\n", Some(8)), ("0-3,8,10-11", Some(7)), ("5", Some(1)), ("", None), ("\n", None), ("x", None), ("3-1", None), ("0-", None), ("1,,2", None)] { assert_eq!(cpu_list_len(s), exp, "{s:?}"); }
        assert_eq!((cpu_list_len(&format!("0-{}", usize::MAX)), cpu_list_len(&format!("0-{},0-{}", usize::MAX / 2, usize::MAX / 2))), (None, None));

        let dir = crate::store::test_dir("power-supply");
        let set = |name: &str, kvs: &[(&str, &str)]| {
            let d = dir.join(name);
            std::fs::create_dir_all(&d).unwrap();
            for (k, v) in kvs { std::fs::write(d.join(k), format!("{v}\n")).unwrap(); }
        };
        assert!(!linux_on_battery(&dir) && !linux_on_battery(&dir.join("missing")));
        let cases: &[(&str, &[(&str, &str)], bool)] = &[
            ("BAT0", &[("type", "Battery"), ("status", "Discharging"), ("scope", "System")], true),
            ("AC", &[("type", "Mains"), ("online", "0")], true), ("AC", &[("type", "Mains"), ("online", "1")], false),
            ("AC", &[("type", "Mains"), ("online", "0")], true), ("ucsi", &[("type", "USB"), ("online", "1")], false),
        ];
        for &(name, kvs, exp) in cases { set(name, kvs); assert_eq!(linux_on_battery(&dir), exp, "{name}"); }
        std::fs::remove_dir_all(dir.join("ucsi")).unwrap();
        set("BAT0", &[("type", "Battery"), ("status", "Charging")]);
        assert!(!linux_on_battery(&dir));
        set("BAT0", &[("type", "Battery"), ("status", "Full")]);
        set("hid-mouse", &[("type", "Battery"), ("status", "Discharging"), ("scope", "Device")]);
        assert!(!linux_on_battery(&dir));
        std::fs::remove_dir_all(dir).unwrap();

        let rec = |rel: u32, class: u8, mask: usize| {
            let sz = 32 + size_of::<usize>() + 8;
            let mut r = vec![0u8; sz];
            let (a, b, c, d) = (rel.to_ne_bytes(), (sz as u32).to_ne_bytes(), 1u16.to_ne_bytes(), mask.to_ne_bytes());
            for (at, s) in [(0, &a[..]), (4, &b[..]), (30, &c[..]), (32, &d[..])] { r[at..at + s.len()].copy_from_slice(s); }
            r[9] = class;
            r
        };
        let mut hybrid: Vec<u8> = (0..6).flat_map(|i| rec(0, 1, 0b11 << (2 * i))).chain((12..20).flat_map(|i| rec(0, 0, 1 << i))).collect();
        let uniform: Vec<u8> = (0..6).flat_map(|i| rec(0, 0, 0b11 << (2 * i))).collect();
        let mut short = rec(0, 1, 1);
        short[4..8].copy_from_slice(&8u32.to_ne_bytes());
        assert_eq!((windows_p_cores(&hybrid), windows_p_cores(&uniform), windows_p_cores(&[]), windows_p_cores(&hybrid[..hybrid.len() - 1]), windows_p_cores(&short)), (Some(12), None, None, None, None));
        hybrid.extend(rec(2, 5, usize::MAX));
        assert!(windows_p_cores(&hybrid) == Some(12) && [(0, 0, true), (0, 10, true), (1, 8, false), (255, 0, false), (0, 128, false), (0, 255, false)].into_iter().all(|(a, f, e)| windows_battery_status(a, f) == e));
    }

    #[cfg(windows)]
    #[test]
    fn windows_host_reports_cores_and_power() {
        let (cores, p_cores) = (Host.cores(), Host.p_cores());
        assert!((1..=cores).contains(&p_cores) && windows_cores(&windows_processor_cores().unwrap()).unwrap().iter().map(|&(_, n)| n).sum::<usize>() >= cores);
        let _ = Host.on_battery();
    }

    #[test]
    fn modes_budgets_threads_and_adaptive_thresholds() {
        for (f, e, exp) in [(None, None, Ok(Mode::Auto)), (None, Some(""), Ok(Mode::Auto)), (None, Some("eco"), Ok(Mode::Eco)), (Some("max"), Some("eco"), Ok(Mode::Max)), (Some("auto"), Some("eco"), Ok(Mode::Auto))] { assert_eq!(Mode::choose(f, e), exp); }
        assert!(Mode::choose(Some("turbo"), None).unwrap_err() == "--power: `turbo` is not `auto`, `eco` or `max`" && Mode::choose(None, Some("ECO")).unwrap_err().starts_with("FORGE_POWER") && Mode::choose(Some(""), None).is_err());

        let (batt, ci, hl) = (Fake { battery: true, ..M4 }, Fake { ci: true, ..M4 }, Fake { headless: true, ..M4 });
        let (eco, max, ac, chk) = (
            Budget { jobs: 5, threads: 1, llvm_threads: 1, background: true }, Budget { jobs: 14, threads: 4, llvm_threads: 4, background: false },
            Budget { jobs: 11, threads: 2, llvm_threads: 1, background: false }, Budget { jobs: 14, threads: 4, llvm_threads: 1, background: false },
        );
        for (mode, check, m, exp) in [
            (Mode::Eco, false, M4, eco), (Mode::Eco, false, batt, eco), (Mode::Eco, false, ci, eco), (Mode::Auto, false, batt, eco),
            (Mode::Auto, false, M4, ac), (Mode::Max, false, M4, max), (Mode::Max, false, batt, max), (Mode::Auto, false, ci, max),
            (Mode::Auto, false, Fake { cores: 24, p_cores: 16, ..M4 }, Budget { jobs: 20, threads: 2, llvm_threads: 1, background: false }),
            (Mode::Auto, true, M4, chk), (Mode::Auto, true, batt, eco), (Mode::Eco, true, M4, eco), (Mode::Max, true, M4, max), (Mode::Auto, true, ci, max), (Mode::Auto, true, hl, max),
        ] { assert_eq!(Budget::of_for(mode, check, &m), exp); }
        for (cores, auto_j) in [(1, 1), (2, 2), (3, 3), (4, 4), (5, 4), (6, 5), (8, 6), (16, 12)] {
            let m = Fake { battery: false, ci: false, headless: false, cores, p_cores: cores };
            assert_eq!(Budget::of_for(Mode::Auto, false, &m), Budget { jobs: auto_j, threads: auto_j.min(2), llvm_threads: 1, background: false });
            assert_eq!(Budget::of_for(Mode::Auto, true, &m), Budget { jobs: cores, threads: cores.min(4), llvm_threads: 1, background: false });
            assert!(Budget::of_for(Mode::Auto, false, &Fake { headless: true, ..m }) == Budget::of_for(Mode::Max, false, &m) && Budget::of_for(Mode::Auto, false, &Fake { ci: true, ..m }) == Budget::of_for(Mode::Max, false, &m) && Budget::of_for(Mode::Auto, false, &Fake { headless: true, battery: true, ..m }).background);
        }
        assert!([(Some("6"), Ok((6, 6))), (Some("0"), Ok((1, 1))), (Some(""), Ok((2, 1))), (None, Ok((2, 1)))].into_iter().all(|(v, e)| ac.with_threads(v).map(|b| (b.threads, b.llvm_threads)) == e) && ac.with_threads(Some("all")).is_err());

        for (c, pkgs, apple, exp) in [(1, 0, true, SMALL_CRATE_SOURCE.to_string()), (4, LARGE_WORKSPACE_PACKAGES, true, format!("final:{SMALL_CRATE_SOURCE}")), (5, LARGE_WORKSPACE_PACKAGES, true, SMALL_CRATE_SOURCE.to_string()), (3, 8, true, SMALL_CRATE_SOURCE.to_string()), (3, 9, false, SMALL_CRATE_SOURCE.to_string()), (3, 9, true, format!("early:{SMALL_CRATE_SOURCE}"))] {
            assert_eq!(adaptive_threads_env(c, pkgs, apple), exp);
        }
        let dir = crate::store::test_dir("lock-count");
        let lock = dir.join("Cargo.lock");
        assert_eq!(lockfile_packages(&lock), 0);
        std::fs::write(&lock, "[[package]]\nname = \"p\"\n".repeat(LARGE_WORKSPACE_PACKAGES)).unwrap();
        assert_eq!(lockfile_packages(&lock), LARGE_WORKSPACE_PACKAGES);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn env_detectors_battery_call_count_and_jobs() {
        let hl = |vars: &[(&str, &str)]| linux_headless(|n| vars.iter().find(|&&(k, _)| k == n).map(|&(_, v)| v.into()));
        assert!([&[][..], &[("DISPLAY", "  ")], &[("WSL_INTEROP", "")], &[("container", "docker")], &[("container", "podman")]].into_iter().all(|v| hl(v)));
        assert!([&[("DISPLAY", ":0")][..], &[("WAYLAND_DISPLAY", "wayland-0")], &[("WSL_DISTRO_NAME", "Ubuntu")], &[("container", "docker"), ("DISPLAY", ":0")], &[("container", "docker"), ("WSL_INTEROP", "/run/WSL/1")]].into_iter().all(|v| !hl(v)));
        let ci = |k: &str, v: &str| ci_env(|n| (n == k).then(|| v.into()));
        assert!(ci("CI", "true") && ci("CI", "1") && ci("GITHUB_ACTIONS", "true") && ci("GITLAB_CI", "true") && !ci("CI", "") && !ci("CI", "false") && !ci("CI", "FALSE") && !ci("CI", "0") && !ci_env(|_| None));
        assert!(draws_from_battery("Now drawing from 'Battery Power'\n") && !draws_from_battery("Now drawing from 'AC Power'\n") && !draws_from_battery("") && !draws_from_battery("'Battery Power'"));
        assert!(Host.cores() >= 1 && (1..=Host.cores()).contains(&Host.p_cores()));
        let _ = Host.on_battery();

        use std::cell::Cell;
        struct Counting(bool, bool, Cell<usize>);
        impl Machine for Counting {
            fn on_battery(&self) -> bool { self.2.set(self.2.get() + 1); self.0 }
            fn headless(&self) -> bool { self.1 }
            fn cores(&self) -> usize { 14 }
            fn p_cores(&self) -> usize { 10 }
        }
        for (b, h) in [(false, false), (false, true), (true, false), (true, true)] {
            let m = Counting(b, h, Cell::new(0));
            let _ = Budget::of_for(Mode::Auto, false, &m);
            assert_eq!(m.2.get(), 1);
        }

        let (b, d) = (Budget::of_for(Mode::Auto, false, &M4), JobSettings::default);
        let ch = |s: JobSettings| Jobs::choose(&s, &b, 14).map(|j| (j.count, j.forward, j.explicit));
        for (s, exp) in [
            (d(), Ok((11, true, false))), (JobSettings { flag: Some("3"), forge: Some("7"), cargo: Some("9"), ..d() }, Ok((3, false, true))),
            (JobSettings { flag: Some("-2"), ..d() }, Ok((12, false, true))), (JobSettings { flag: Some("-99"), ..d() }, Ok((1, false, true))),
            (JobSettings { flag: Some("default"), ..d() }, Ok((14, false, true))), (JobSettings { flag: Some("x"), ..d() }, Ok((11, false, false))),
            (JobSettings { forge: Some("7"), cargo: Some("9"), ..d() }, Ok((7, true, true))), (JobSettings { cargo: Some("9"), ..d() }, Ok((9, false, true))),
            (JobSettings { cargo: Some(""), ..d() }, Ok((11, true, false))), (JobSettings { cargo: Some("?"), ..d() }, Ok((11, false, false))),
            (JobSettings { jobserver: true, ..d() }, Ok((11, false, false))), (JobSettings { jobserver: true, forge: Some("7"), ..d() }, Ok((7, false, true))),
        ] { assert_eq!(ch(s), exp); }
        let js = |k: &str, v: &str| inherited_jobserver(|n| (n == k).then(|| v.into()));
        assert!(ch(JobSettings { forge: Some("0"), ..d() }).is_err() && js("MAKEFLAGS", " -j8 --jobserver-auth=fifo:/tmp/x") && js("MAKEFLAGS", " -j8 --jobserver-auth=fifo:/tmp/x,y") && js("CARGO_MAKEFLAGS", "-j --jobserver-auth=a_semaphore") && !js("MAKEFLAGS", "-k") && !js("PATH", "--jobserver-auth=fifo:/tmp/x"));
    }

    #[cfg(unix)]
    #[test]
    fn a_pipe_jobserver_is_one_that_is_open_and_inherited() {
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
        let inh = |flags: String| inherited_jobserver(|v| (v == "MAKEFLAGS").then(|| flags.clone()));
        let auth = |r: i32, w: i32| format!(" -j8 --jobserver-fds={r},{w} --jobserver-auth={r},{w}");
        let high = |fd: &dyn AsRawFd| {
            // SAFETY: a new descriptor, which is ours.
            let new = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_DUPFD, 150) };
            assert!(new >= 150);
            unsafe { OwnedFd::from_raw_fd(new) }
        };
        let (read, write) = std::io::pipe().unwrap();
        let (r, w) = (high(&read), high(&write));
        let (rn, wn) = (r.as_raw_fd(), w.as_raw_fd());
        assert!(!inh(auth(read.as_raw_fd(), write.as_raw_fd())) && inh(auth(rn, wn)) && inh(format!("--jobserver-fds={rn},{wn}")) && !inh(format!("--jobserver-auth={rn},{wn} --jobserver-auth=-2,-2")));
        let file = high(&std::fs::File::open("/dev/null").unwrap());
        assert!(!inh(auth(file.as_raw_fd(), wn)) && ["-2,-2", "x,y", ",", "99999999999,4"].into_iter().all(|b| !inh(format!("--jobserver-auth={b}"))));
        drop(w);
        assert!(!inh(auth(rn, wn)));
        drop(r);
        assert!(!inh(auth(rn, wn)));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn a_clamped_command_keeps_its_environment_and_its_end() {
        use std::os::unix::process::ExitStatusExt;
        if !can_clamp() { return; }
        let dir = crate::store::test_dir("clamped");
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", "power::tests::clamped_child", "--ignored", "--nocapture", "--test-threads=1", "a b"])
            .env("__FORGE_CLAMPED_CHILD", "1").env("DYLD_FALLBACK_LIBRARY_PATH", "/x y").env("OTHER", "o").env_remove("HOME").current_dir(&dir);
        let out = clamped(&cmd).output().unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success(), "{text}{}", String::from_utf8_lossy(&out.stderr));
        assert_eq!(text.lines().find_map(|l| l.split_once("clamped child: ").map(|(_, r)| r)).unwrap(), format!("a b|/x y|o|unset|{}", dir.file_name().unwrap().to_string_lossy()));
        assert_eq!((clamped(Command::new("/bin/sh").args(["-c", "exit 7"])).status().unwrap().code(), clamped(Command::new("/bin/sh").args(["-c", "kill -9 $$"])).status().unwrap().signal()), (Some(7), Some(9)));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "the child of a_clamped_command_keeps_its_environment_and_its_end"]
    fn clamped_child() {
        if std::env::var_os("__FORGE_CLAMPED_CHILD").is_none() { return; }
        let var = |n| std::env::var(n).unwrap_or_else(|_| "unset".into());
        println!("clamped child: {}|{}|{}|{}|{}", std::env::args().next_back().unwrap(), var("DYLD_FALLBACK_LIBRARY_PATH"), var("OTHER"), var("HOME"), std::env::current_dir().unwrap().file_name().unwrap().to_string_lossy());
    }
}
