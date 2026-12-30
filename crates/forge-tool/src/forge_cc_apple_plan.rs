//! Start the selected Xcode frontend while /usr/bin/clang preprocesses.
//! The system driver remains the authority for the complete cc1 command.
//! Reject any difference outside the two actions and their private outputs.
use super::{native, only_probe_output, probe};
use std::env;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

pub(super) struct Plan {
    compiler: PathBuf,
    sdk: PathBuf,
    expected: OnceLock<Vec<String>>,
}

pub(super) fn plain(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_graphic() && !matches!(b, b'\'' | b'"' | b'\\'))
}

impl Plan {
    pub(super) fn new(
        compiler: &Path,
        bin: &Path,
        settings: &Path,
        c: &native::Compile,
    ) -> Option<Self> {
        if compiler.parent()? != Path::new("/usr/bin")
            || c.dep.is_some()
            || !plain(&c.source)
            || !plain(env::current_dir().ok()?.to_str()?)
            || c.options.iter().any(|o| {
                !plain(o)
                    || o.starts_with("-W")
                    || o.starts_with("-isysroot")
                    || o.starts_with("--sysroot")
            })
            || native::DIRECT_INCLUDE_ENV
                .iter()
                .chain(&["SDKROOT", "DEVELOPER_DIR"])
                .any(|k| env::var_os(k).is_some())
        {
            return None;
        }
        let compiler = bin.join(compiler.file_name()?);
        let sdk = settings.parent()?.to_owned();
        if !plain(compiler.to_str()?) || !plain(sdk.to_str()?) {
            return None;
        }
        Some(Self {
            compiler,
            sdk,
            expected: OnceLock::new(),
        })
    }

    pub(super) fn frontend(&self, original: &Command) -> Command {
        let mut cmd = Command::new(&self.compiler);
        // Reproduce the standard launcher's search path for this child only.
        // A different launcher policy is caught by the comparison below.
        cmd.args(original.get_args())
            .arg("-v")
            .env("SDKROOT", &self.sdk)
            .env("CPATH", "/usr/local/include")
            .stdin(Stdio::null());
        cmd
    }

    pub(super) fn observe(&self, stderr: &[u8]) {
        if let Some(argv) = normalized(stderr, None) {
            let _ = self
                .expected
                .set(argv.into_iter().map(str::to_owned).collect());
        }
    }

    pub(super) fn verified(
        &self,
        stderr: &[u8],
        deps: &Path,
        level: u8,
        c: &native::Compile,
    ) -> Option<()> {
        if !only_probe_output(stderr) {
            return None;
        }
        probe(stderr, self.compiler.parent()?, &c.options)?;
        let actual = normalized(stderr, Some((deps.to_str()?, level)))?;
        (self.expected.get()?.as_slice() == actual).then_some(())
    }
}

fn remove(args: &mut Vec<&str>, fields: &[&str]) -> Option<()> {
    let mut at = args
        .windows(fields.len())
        .enumerate()
        .filter(|(_, row)| *row == fields);
    let i = at.next()?.0;
    if at.next().is_some() {
        return None;
    }
    args.drain(i..i + fields.len());
    Some(())
}

// -v quotes the program and prints simple cc1 arguments literally. Do
// not infer boundaries inside escaped values or invocation diagnostics.
fn observed(text: &[u8]) -> Option<Vec<&str>> {
    let mut lines = std::str::from_utf8(text).ok()?.lines().filter_map(|line| {
        let (driver, rest) = line.strip_prefix(" \"")?.split_once("\" -cc1 ")?;
        Some((driver, rest))
    });
    let (driver, rest) = lines.next()?;
    if lines.next().is_some() || !plain(driver) {
        return None;
    }
    let args = std::iter::once(driver)
        .chain(rest.split(' '))
        .collect::<Vec<_>>();
    if !args.iter().all(|s| plain(s)) {
        return None;
    }
    Some(args)
}

// Compare the complete argument list, including dependency output, source,
// target and resource directories. Only verbose reporting differs.
pub(super) fn matches_driver(dry: &[u8], verbose: &[u8]) -> Option<()> {
    let dry = std::str::from_utf8(dry).ok()?;
    if !dry.starts_with("Apple clang version ") || dry.contains("Configuration file:") {
        return None;
    }
    let commands = super::super::driver::frontends(dry)?;
    let [cc1] = &commands[..] else { return None };
    let mut actual = observed(verbose)?;
    remove(&mut actual, &["-v"])?;
    actual.insert(1, "-cc1");
    (cc1.as_slice() == actual).then_some(())
}

pub(super) fn normalized<'a>(text: &'a [u8], ir: Option<(&str, u8)>) -> Option<Vec<&'a str>> {
    let mut args = observed(text)?;
    if let Some((deps, level)) = ir {
        let fields = [
            "-dependency-file",
            deps,
            "-skip-unused-modulemap-deps",
            "-MT",
            super::super::DEPS_TARGET,
            "-sys-header-deps",
        ];
        // Only Objective-C's exact module path requests project deps.
        let objc = matches!(
            args.as_slice(),
            [.., "-x", "objective-c" | "objective-c++", _]
        );
        remove(&mut args, if objc { &fields[..5] } else { &fields })?;
        if level == 0 {
            remove(&mut args, &["-disable-O0-optnone", "-disable-llvm-passes"])?;
        } else {
            remove(&mut args, &["-disable-llvm-passes"])?;
        }
    } else {
        remove(&mut args, &["-Wdate-time", "-Wno-error=date-time"])?;
        let pos = args.iter().position(|&s| s == "-E")?;
        args[pos] = "-emit-llvm";
    }
    (args.iter().filter(|&&s| s == "-emit-llvm").count() == 1).then_some(args)
}

#[cfg(test)]
mod tests {
    use super::*;
    const PP: &str = r#" "/x/clang" -cc1 -triple arm64 -E -I inc -Wdate-time -Wno-error=date-time -o - -x c a.c"#;
    const IR: &str = r#" "/x/clang" -cc1 -triple arm64 -emit-llvm -dependency-file tmp.d -skip-unused-modulemap-deps -MT ir -sys-header-deps -I inc -disable-llvm-passes -o - -x c a.c"#;

    #[test]
    fn normalize_only_action_and_private_outputs() {
        let expected = normalized(PP.as_bytes(), None).unwrap();
        let zero = IR.replace(
            "-disable-llvm-passes",
            "-disable-O0-optnone -disable-llvm-passes",
        );
        assert_eq!(
            normalized(zero.as_bytes(), Some(("tmp.d", 0))).unwrap(),
            expected
        );
        for level in [2, 3] {
            assert_eq!(
                normalized(IR.as_bytes(), Some(("tmp.d", level))).unwrap(),
                expected
            );
            assert_ne!(
                normalized(zero.as_bytes(), Some(("tmp.d", level))),
                Some(expected.clone())
            );
        }
        assert!(normalized(IR.as_bytes(), Some(("wrong.d", 2))).is_none());
        assert!(normalized(IR.as_bytes(), Some(("tmp.d", 0))).is_none());
        for actual in [
            IR.replace("arm64", "x86_64"),
            IR.replace("/x/clang", "/other/clang"),
            IR.replace("-I inc", "-I other"),
            IR.replace("-I inc", "-I inc -I other"),
            IR.replace(" -x c ", " -x c++ "),
            IR.replace(" -o -", " -o ignored"),
            IR.replace("a.c", "b.c"),
            IR.replace("-MT ir", "-MT user"),
            IR.replace("-sys-header-deps", ""),
            IR.replace(
                "-disable-llvm-passes",
                "-disable-llvm-passes -disable-llvm-passes",
            ),
            IR.replace("-I inc", "-I \"two words\""),
            format!("{IR}\n{IR}"),
        ] {
            assert_ne!(
                normalized(actual.as_bytes(), Some(("tmp.d", 2))).as_ref(),
                Some(&expected),
                "{actual}"
            );
        }
    }

    #[test]
    fn reject_ambiguous_names_and_hidden_boundaries() {
        for name in ["", "a b", "a\tb", "a\nb", "a\\ b", "a'b", "a\"b"] {
            assert!(!plain(name));
        }
        assert!(plain("/path/to/include/stdc++.h"));
        assert!(normalized(b" /x/clang -cc1 -E a.c", None).is_none());
        assert!(normalized(PP.replace("-Wdate-time", "-Wother").as_bytes(), None).is_none());
    }
    #[test]
    fn verbose_frontend_must_match_every_driver_argument() {
        let dry = r#"Apple clang version 21
 "/x/clang" "-cc1" "-fobjc-arc" "-x" "objective-c" "a.m""#;
        let actual = r#" "/x/clang" -cc1 -v -fobjc-arc -x objective-c a.m"#;
        let same = |q: &str, a: &str| matches_driver(q.as_bytes(), a.as_bytes()).is_some();
        assert!(same(dry, actual));
        assert!(!same(dry, &actual.replace("objective-c", "objective-c++")));
        assert!(!same(dry, &actual.replace("-v", "-v -v")));
        assert!(!same(dry, &actual.replace("a.m", "b.m")));
        assert!(!same(
            &format!("{dry}\nConfiguration file: other.cfg"),
            actual
        ));
        assert!(!same(&format!("{dry}\n{dry}"), actual));
    }
}
