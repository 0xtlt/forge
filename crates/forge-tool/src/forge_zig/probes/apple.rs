//! Native Zig on Apple Silicon resolves the CPU from hw.cpufamily
//! and the OS range from SystemVersion.plist (std/zig/system/darwin/macos.zig).
//! Bind this extra disk key to one boot and a standalone distribution.
//! Keep custom launchers, SDK selection and file-valued options out.
use super::{Command, Hasher, Path, Record};
use std::ffi::CStr;
use std::fs;
use std::io::Read;

fn sysctl(name: &CStr) -> Option<Vec<u8>> {
    let mut bytes = vec![0u8; 128];
    let mut len = bytes.len();
    // SAFETY: name is terminated, bytes has len writable bytes and the
    // null new-value pointer requests a read only.
    let rc = unsafe { libc::sysctlbyname(name.as_ptr(), bytes.as_mut_ptr().cast(), &mut len, std::ptr::null_mut(), 0) };
    if rc != 0 || len == 0 || len > bytes.len() {
        return None;
    }
    bytes.truncate(len);
    Some(bytes)
}

fn eligible(cmd: &Command) -> bool {
    let mut args = cmd.get_args();
    while let Some(arg) = args.next() {
        // The build runner specifies the distribution's own library.
        // Never extend this to an arbitrary user-supplied library path.
        if arg == "--zig-lib-dir" {
            let Some(dir) = Path::new(cmd.get_program()).parent() else { return false };
            if args.next().is_none_or(|value| Path::new(value) != dir.join("lib")) {
                return false;
            }
            continue;
        }
        let Some(s) = arg.to_str() else { return false };
        if !matches!(
            s,
            "build-exe"
                | "test"
                | "build-obj"
                | "build-lib"
                | "--show-builtin"
                | "-OReleaseFast"
                | "-OReleaseSmall"
                | "-OReleaseSafe"
                | "-Ofast"
                | "-Osmall"
                | "-Osafe"
                | "-mcpu=generic"
                | "-lc"
                | "-fllvm"
                | "-fno-compiler-rt"
                | "-fstrip"
                | "-fPIC"
                | "-fno-PIC"
        ) && !s.strip_prefix("-j").is_some_and(|n| n.parse::<usize>().is_ok_and(|j| j > 0))
        {
            return false;
        }
    }
    true
}

pub(in crate::forge_zig) fn key(cmd: &Command, query: &str) -> Option<String> {
    let program = Path::new(cmd.get_program());
    if !eligible(cmd) || !program.is_absolute() || program.file_name()? != "zig" {
        return None;
    }
    // Standalone installations can expose bin/zig -> ../zig. The key
    // already includes the resolved compiler identity. Check the real
    // binary and its sibling lib, and recheck the link on every hit.
    let exe = program.canonicalize().ok()?;
    if exe.file_name()? != "zig" {
        return None;
    }
    for name in ["ZIG_LIB_DIR", "ZIG_LIBC", "MACOSX_DEPLOYMENT_TARGET", "SDKROOT", "DEVELOPER_DIR", "ZIG_IS_DETECTING_LIBC_PATHS"] {
        if std::env::var_os(name).is_some() || cmd.get_envs().any(|(k, _)| k == name) {
            return None;
        }
    }
    let mut header = [0; 8];
    fs::File::open(&exe).ok()?.read_exact(&mut header).ok()?;
    // A native, thin Mach-O executable, never a shim script.
    if header != [0xcf, 0xfa, 0xed, 0xfe, 12, 0, 0, 1] {
        return None;
    }
    let lib = exe.parent()?.join("lib");
    if lib.canonicalize().ok()? != lib {
        return None;
    }
    let mut h = Hasher::derive_key("forge zig native macOS arm64 query v2");
    h.field(query);
    h.field(sysctl(c"kern.bootsessionuuid")?);
    h.field(sysctl(c"hw.cpufamily")?);
    h.field(fs::read("/System/Library/CoreServices/SystemVersion.plist").ok()?);
    h.field(fs::read(lib.join("std/std.zig")).ok()?);
    Some(h.hex())
}

pub(in crate::forge_zig) fn supported(version: &str) -> bool {
    matches!(version, "0.16.0" | "0.17.1")
}

pub(super) fn standalone(cmd: &Command, record: &Record) -> bool {
    record.toolchain.as_ref().is_some_and(|t| {
        supported(&t.version)
            && t.direct(cmd)
            && Path::new(&t.zig_exe).parent().is_some_and(|dir| dir.join("lib") == Path::new(&t.lib_dir))
            && (cmd.get_args().len() == 0 && record.value.is_empty()
                || record.value.contains(&format!("pub const zig_version_string = \"{}\";", t.version))
                    && record.value.contains(".arch = .aarch64,")
                    && record.value.contains(".tag = .macos,"))
    })
}

// Only pin the target for LLVM IR, never for the final link: an
// explicit target changes Zig's default SDK selection. Require Zig to
// produce the exact same builtin module with the candidate CPU, features,
// OS range, ABI and backend before remembering the choice for this boot.
pub(super) fn ir_target(cmd: &Command, record: &Record) -> Option<[String; 3]> {
    if !standalone(cmd, record)
        || key(cmd, "ir").is_none()
        || cmd.get_args().next()? != "build-exe"
        || !cmd.get_args().any(|a| a == "-lc")
        || !(record.value.contains("pub const zig_backend = std.builtin.CompilerBackend.stage2_llvm;")
            || record.value.contains("pub const zig_backend = std.lang.CompilerBackend.stage2_llvm;"))
    {
        return None;
    }
    let flags = target(&record.value)?;
    let mut verify = super::command_like(cmd, Path::new(cmd.get_program()));
    verify.args(cmd.get_args()).arg("-fllvm").args(&flags);
    let answer = super::answer(super::query(&mut verify), "--show-builtin").ok()?;
    (answer == record.value).then_some(flags)
}

fn target(builtin: &str) -> Option<[String; 3]> {
    let model = builtin.split_once(".model = &std.Target.aarch64.cpu.")?.1.split_once(',')?.0;
    if !model.starts_with("apple_") || !model.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_') {
        return None;
    }
    let version = |name: &str| {
        let block = builtin.split_once(name)?.1.split_once('}')?.0;
        let part = |field: &str| block.split_once(field)?.1.split_once(',')?.0.parse::<u32>().ok();
        Some(format!("{}.{}.{}", part(".major = ")?, part(".minor = ")?, part(".patch = ")?))
    };
    let min = version(".min = .{")?;
    let max = version(".max = .{")?;
    Some(["-target".into(), format!("aarch64-macos.{min}...{max}-none"), format!("-mcpu={model}")])
}

#[test]
fn standalone_symlinks_must_still_resolve_to_the_probed_compiler() {
    use std::os::unix::fs::symlink;
    let tmp = crate::private_tmp::PrivateDir::new("zig-distro").unwrap();
    let root = tmp.path().canonicalize().unwrap();
    let link = root.join("bin/zig");
    fs::create_dir(root.join("bin")).unwrap();
    fs::write(root.join("zig"), b"").unwrap();
    symlink("../zig", &link).unwrap();
    let cmd = Command::new(&link);
    let mut record = Record {
        toolchain: Some(super::Toolchain {
            version: "0.17.1".into(),
            zig_exe: root.join("zig").to_string_lossy().into(),
            lib_dir: root.join("lib").to_string_lossy().into(),
            identity: String::new(),
            ir_target: None,
            global_cache_dir: None,
        }),
        value: String::new(),
    };
    assert!(standalone(&cmd, &record));
    assert!(key(&cmd, "test").is_none()); // Not a Mach-O executable.
    let wrong = root.join("bin/lib").to_string_lossy().into_owned();
    let original = std::mem::replace(&mut record.toolchain.as_mut().unwrap().lib_dir, wrong);
    assert!(!standalone(&cmd, &record));
    record.toolchain.as_mut().unwrap().lib_dir = original;
    fs::remove_file(link).unwrap();
    fs::write(root.join("bin/zig"), b"").unwrap();
    assert!(!standalone(&cmd, &record));
}

#[test]
fn native_target_requires_a_full_os_range_and_a_plain_apple_model() {
    let text = ".model = &std.Target.aarch64.cpu.apple_m3, .min = .{ .major = 15, .minor = 1, .patch = 0, }, .max = .{ .major = 15, .minor = 2, .patch = 1, }";
    assert_eq!(target(text).unwrap(), ["-target", "aarch64-macos.15.1.0...15.2.1-none", "-mcpu=apple_m3"]);
    for bad in [text.replace("apple_m3", "generic"), text.replace("apple_m3", "apple_m3+crc"), text.replace(".max", ".missing")] {
        assert!(target(&bad).is_none());
    }
}

/// Only one Forge object and libSystem. Darwin Zig scans compiler_rt even
/// when it contributes no symbols. Limit this to ordinary C imports which
/// have no definitions in either supported compiler_rt. In particular, keep the
/// archive for memory operations, math, stack probes and unknown symbols.
pub(in crate::forge_zig) fn libc_only(object: &Path) -> bool {
    use object::{Object, ObjectSymbol};
    let Ok(data) = fs::read(object) else {
        return false;
    };
    let Ok(file) = object::File::parse(&*data) else {
        return false;
    };
    file.format() == object::BinaryFormat::MachO
        && file.architecture() == object::Architecture::Aarch64
        && file.kind() == object::ObjectKind::Relocatable
        && file.symbol_table().is_some()
        && file.symbols().filter(|s| s.is_undefined()).all(|s| s.name().is_ok_and(system_import))
}

fn system_import(name: &str) -> bool {
    matches!(
        name,
        "_abort"
            | "_exit"
            | "_getenv"
            | "_atoi"
            | "_atol"
            | "_atoll"
            | "_strtol"
            | "_strtoul"
            | "_strtoll"
            | "_strtoull"
            | "_malloc"
            | "_calloc"
            | "_realloc"
            | "_free"
            | "_printf"
            | "_fprintf"
            | "_sprintf"
            | "_snprintf"
            | "_putchar"
            | "_puts"
            | "_fputs"
            | "_fflush"
            | "_fopen"
            | "_fclose"
            | "_fread"
            | "_fwrite"
            | "_read"
            | "_write"
            | "_open"
            | "_close"
            | "_clock"
            | "_clock_gettime"
            | "_time"
            | "_gettimeofday"
            | "_getpid"
    )
}

#[test]
fn keep_the_runtime_for_unknown_or_overlapping_imports() {
    for name in ["_memcpy", "_cos", "___divti3", "_strlen", "_user_function", "printf"] {
        assert!(!system_import(name));
    }
    assert!(system_import("_puts"));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_cache_native_options_with_no_external_inputs() {
        let mut cmd = Command::new("zig");
        cmd.args(["build-exe", "-j4", "-OReleaseFast", "-lc", "--show-builtin"]);
        assert!(eligible(&cmd));
        for arg in ["-target", "-mcpu=native", "--libc", "--sysroot", "--zig-lib-dir", "-lcustom", "-j0", "@args"] {
            assert!(!eligible(Command::new("zig").arg(arg)), "{arg}");
        }
    }
}

#[test]
fn the_build_runner_must_name_the_compilers_own_library() {
    let check = |path: &str| eligible(Command::new("/tools/zig").args(["build-exe", "-OReleaseFast", "--zig-lib-dir", path, "--show-builtin"]));
    assert!(check("/tools/lib/"));
    assert!(!check("/other/lib"));
    assert!(!check("/tools/other/../lib"));
    assert!(!eligible(Command::new("/tools/zig").arg("--zig-lib-dir")));
}
