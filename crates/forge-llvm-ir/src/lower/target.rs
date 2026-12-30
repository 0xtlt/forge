//! Target description derived from the module's `target triple`.

use super::error::{LResult, ReasonKind, unsupported};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    X86_64,
    AArch64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Os {
    Darwin,
    Linux,
}

/// How a C-variadic definition reaches its anonymous arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VaListKind {
    /// A pointer walking the argument slots (Darwin AArch64).
    Pointer,
    /// The System V x86-64 `__va_list_tag` (24 bytes).
    SysV64,
    /// The AAPCS64 `__va_list` struct (AArch64 Linux, 32 bytes).
    Aapcs64,
}

/// The parts of a target triple the lowerer depends on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Target {
    /// The triple as given (passed on to Forge's code generator).
    pub triple: String,
    pub arch: Arch,
    pub os: Os,
    /// [`super::LowerOptions::optimized_clang`].
    pub optimized_clang: bool,
}

/// `part` is `name`, optionally followed by a version (`linux5.10.0`, `gnu2.31`).
fn is_versioned(part: &str, name: &str) -> bool {
    part.strip_prefix(name).is_some_and(|v| v.bytes().all(|b| b.is_ascii_digit() || b == b'.'))
}

/// The operating system a triple component names.
fn parse_os(part: &str) -> Option<Os> {
    if ["darwin", "macosx", "macos"].iter().any(|n| is_versioned(part, n)) {
        Some(Os::Darwin)
    } else if is_versioned(part, "linux") {
        Some(Os::Linux)
    } else {
        None
    }
}

impl Target {
    /// Parses an LLVM triple such as `arm64-apple-macosx15.0.0` or `x86_64-unknown-linux-gnu`.
    pub fn parse(triple: &str) -> LResult<Self> {
        let mut parts = triple.split('-');
        let arch = match parts.next().unwrap_or("") {
            "x86_64" | "amd64" => Arch::X86_64,
            "aarch64" | "arm64" => Arch::AArch64,
            other => return unsupported(ReasonKind::Target, format!("architecture `{other}` of `{triple}`")),
        };
        let rest: Vec<&str> = parts.collect();
        // The vendor is optional: `x86_64-linux-gnu`, `x86_64-unknown-linux-gnu`.
        let found = rest.iter().take(2).enumerate().find_map(|(i, p)| Some((i, parse_os(p)?)));
        let Some((at, os)) = found else {
            return unsupported(ReasonKind::Target, format!("operating system of `{triple}`"));
        };
        // Only the environments known to follow the plain platform ABI: others
        // (Android, OpenHarmony, x32, simulators, ...) change it, for example
        // by reserving x18.
        let known = match (os, &rest[at + 1..]) {
            // Zig writes its `none` environment, the plain one, as `unknown`.
            (_, []) | (_, ["unknown"]) => true,
            (Os::Linux, [env]) => is_versioned(env, "gnu") || is_versioned(env, "musl"),
            _ => false,
        };
        if !known {
            return unsupported(ReasonKind::Target, format!("environment of `{triple}`"));
        }
        Ok(Self { triple: triple.to_string(), arch, os, optimized_clang: false })
    }

    pub fn macho(&self) -> bool {
        self.os == Os::Darwin
    }

    /// Whether code for this target may call `objc_claimAutoreleasedReturnValue`
    /// (macOS 13) and need not support anything older: what Clang does on arm64
    /// in place of `objc_retainAutoreleasedReturnValue`.
    pub fn has_claim_autoreleased(&self) -> bool {
        let first = |v: &str| v.split('.').next().and_then(|v| v.parse::<u32>().ok());
        let version = |os: &str, min: u32| {
            let v = self.triple.split('-').find_map(|part| part.strip_prefix(os));
            v.and_then(first).is_some_and(|v| v >= min)
        };
        self.macho() && self.arch == Arch::AArch64 && (version("macosx", 13) || version("macos", 13) || version("darwin", 22))
    }

    pub fn elf(&self) -> bool {
        self.os == Os::Linux
    }

    /// The bytes between two stack probes of a large frame: the smallest
    /// guard page of the system (`STACK_PROBE_PAGE` in the code generators).
    pub fn stack_probe_interval(&self) -> u64 {
        match (self.arch, self.os) {
            (Arch::AArch64, Os::Darwin) => 16384,
            _ => 4096,
        }
    }

    pub fn va_list(&self) -> VaListKind {
        match (self.arch, self.os) {
            (Arch::AArch64, Os::Darwin) => VaListKind::Pointer,
            (Arch::X86_64, _) => VaListKind::SysV64,
            (Arch::AArch64, Os::Linux) => VaListKind::Aapcs64,
        }
    }

    /// Size in bytes of the target's `va_list` object.
    pub fn va_list_size(&self) -> u32 {
        match self.va_list() {
            VaListKind::Pointer => 8,
            VaListKind::SysV64 => 24,
            VaListKind::Aapcs64 => 32,
        }
    }

    /// The triple to hand Forge's code generator: Apple triples keep their
    /// deployment version; Linux ones are normalized (Clang and `zig cc` add
    /// kernel and libc versions Forge does not parse).
    pub fn forge_triple(&self) -> String {
        match self.os {
            Os::Darwin => self.triple.strip_suffix("-unknown").unwrap_or(&self.triple).to_string(),
            Os::Linux => {
                let arch = match self.arch {
                    Arch::X86_64 => "x86_64",
                    Arch::AArch64 => "aarch64",
                };
                let env = if self.triple.contains("musl") { "musl" } else { "gnu" };
                format!("{arch}-unknown-linux-{env}")
            }
        }
    }

    /// True when the two triples name the same architecture and operating system.
    pub fn same_platform(&self, other: &Target) -> bool {
        self.arch == other.arch && self.os == other.os
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_clang_triples() {
        let t = Target::parse("arm64-apple-macosx15.0.0").unwrap();
        assert_eq!((t.arch, t.os), (Arch::AArch64, Os::Darwin));
        assert_eq!(t.va_list(), VaListKind::Pointer);
        let t = Target::parse("x86_64-unknown-linux-gnu").unwrap();
        assert_eq!((t.arch, t.os), (Arch::X86_64, Os::Linux));
        assert_eq!(t.va_list_size(), 24);
        let t = Target::parse("aarch64-unknown-linux-musl").unwrap();
        assert_eq!(t.va_list(), VaListKind::Aapcs64);
        assert!(Target::parse("x86_64-apple-macosx12.0.0").unwrap().macho());
        let zig = Target::parse("x86_64-unknown-linux5.10.0-gnu2.31.0").unwrap();
        assert_eq!(zig.forge_triple(), "x86_64-unknown-linux-gnu");
        assert_eq!(Target::parse("arm64-apple-macosx15.0.0").unwrap().forge_triple(), "arm64-apple-macosx15.0.0");
        // Zig's own LLVM IR (not `zig cc`'s) names the plain environment.
        let zig = Target::parse("aarch64-apple-macosx15.0.0-unknown").unwrap();
        assert_eq!((zig.arch, zig.os, zig.forge_triple().as_str()), (Arch::AArch64, Os::Darwin, "aarch64-apple-macosx15.0.0"));
        assert_eq!(Target::parse("x86_64-unknown-linux6.10.0-unknown").unwrap().forge_triple(), "x86_64-unknown-linux-gnu");
        assert!(Target::parse("arm64e-apple-macosx15.0.0").is_err());
        assert!(Target::parse("x86_64-pc-windows-msvc").is_err());
        assert!(Target::parse("riscv64-unknown-linux-gnu").is_err());
    }

    /// Only known operating systems and environments are accepted.
    #[test]
    fn refuses_unknown_environments() {
        for ok in [
            "x86_64-linux-gnu", "x86_64-pc-linux-gnu", "x86_64-redhat-linux", "aarch64-unknown-linux", "x86_64-alpine-linux-musl",
            "aarch64-unknown-linux5.10.0-musl1.2.5", "arm64-apple-darwin25.0.0", "aarch64-apple-darwin", "x86_64-apple-macos13",
            "aarch64-apple-macosx27.2.1-unknown",
        ] {
            assert!(Target::parse(ok).is_ok(), "{ok}");
        }
        for bad in [
            "aarch64-linux-android", "aarch64-unknown-linux-android21", "aarch64-unknown-linux-android", "x86_64-linux-android34",
            "aarch64-unknown-linux-ohos", "x86_64-unknown-linux-gnux32", "x86_64-unknown-linux-muslx32", "aarch64-unknown-linux-gnu_ilp32",
            "aarch64-unknown-linux-pauthtest", "x86_64-unknown-linux-gnu-macho", "arm64-apple-ios17.0", "arm64-apple-ios17.0-macabi",
            "arm64-apple-ios17.0-simulator", "arm64-apple-xros1.0", "arm64-apple-visionos1.0", "arm64-apple-driverkit", "arm64-apple",
            "aarch64-unknown-none-elf", "aarch64",
        ] {
            let e = Target::parse(bad).expect_err(bad);
            assert_eq!(e.reason().map(|r| r.kind), Some(ReasonKind::Target), "{bad}");
        }
    }
}
