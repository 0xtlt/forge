//! Let Blood cache the native link plan on a standalone release. Clang
//! still computes it, with a private stand-in as the linker. The stand-in
//! checks the actual objects before passing Blood's arguments to LLD.
use super::{Config, gnu_words, link, run};
use crate::native_cache::ensure_alias;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::Command;

pub(in crate::forge_blood) const HELPER: &str = "forge-blood-ld";

#[derive(Serialize, Deserialize)]
pub(super) struct Direct {
    program: PathBuf,
    helper: PathBuf,
}

fn elf(path: &Path) -> bool {
    let mut magic = [0; 4];
    std::fs::File::open(path)
        .and_then(|mut file| file.read_exact(&mut magic))
        .is_ok()
        && magic == *b"\x7fELF"
}

// Large links use one POSIX response file for the object list. Keep
// that file on the command line to avoid the kernel's argument limit,
// but include every object in the same verification as a short link.
fn expand(flags: &[String]) -> io::Result<Cow<'_, [String]>> {
    let Some(at) = flags.iter().position(|a| a.starts_with('@')) else {
        return Ok(Cow::Borrowed(flags));
    };
    if flags.first().is_none_or(|a| a != "--rsp-quoting=posix")
        || flags
            .get(at + 1)
            .is_none_or(|a| a != "--no-dependent-libraries")
    {
        return Err(io::Error::other(format!(
            "unsupported Blood link input {}",
            flags[at]
        )));
    }
    let text = std::fs::read_to_string(&flags[at][1..])?;
    let inputs =
        gnu_words(&text).ok_or_else(|| io::Error::other("invalid Blood link response file"))?;
    for input in &inputs {
        if input.starts_with(['@', '-']) || !input.ends_with(".o") && !input.ends_with(".a") {
            return Err(io::Error::other(format!(
                "unsupported Blood link input {input}"
            )));
        }
    }
    let mut expanded = flags[..at].to_vec();
    expanded.extend(inputs);
    expanded.extend_from_slice(&flags[at + 1..]);
    Ok(Cow::Owned(expanded))
}

impl Direct {
    pub(super) fn prepare(clang: &Path, program: PathBuf, state: &Path) -> Option<Self> {
        // Restrict the replacement to a matched, versioned pair. Scripts
        // and ambiguous search paths must keep their own link commands.
        let version = clang.file_name()?.to_str()?.strip_prefix("clang-")?;
        if !(16..=23).contains(&version.parse::<u8>().ok()?)
            || program != clang.with_file_name(format!("ld.lld-{version}"))
            || !elf(clang)
            || !elf(&program)
        {
            return None;
        }
        let helper = state.join(HELPER);
        if !helper.is_absolute()
            || helper
                .to_str()?
                .contains([' ', '\t', '\n', '\r', '"', '\\'])
        {
            return None;
        }
        let exe = std::env::current_exe().ok()?;
        ensure_alias(&helper, &exe, false).then_some(Self { program, helper })
    }

    /// Blood asks Clang for a plan using /dev/null, then supplies the
    /// actual inputs on each link. Leave all other probes alone.
    pub(super) fn probe(&self, clang: &Path, args: &[String]) -> Option<i32> {
        if !args.iter().any(|a| a == "-###") || args.iter().any(|a| a == "-E") {
            return None;
        }
        // Never give Blood a plan that could bypass the stand-in. If the
        // query changes, declining it selects the normal Clang link.
        let [probe, verbose @ .., target, tool, out, file, null] = args else {
            return Some(1);
        };
        let name = self
            .program
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.strip_prefix("ld."));
        if probe != "-###"
            || !(verbose.is_empty() || verbose == ["-v"])
            || target != "--target=x86_64-unknown-linux-gnu"
            || name.is_none()
            || tool.strip_prefix("-fuse-ld=") != name
            || out != "-o"
            || null != "/dev/null"
        {
            return Some(1);
        }
        let mut command = Command::new(clang);
        command
            .arg(probe)
            .args(verbose)
            .arg(target)
            .arg(format!("--ld-path={}", self.helper.display()))
            .args([out, file, null]);
        Some(run(command))
    }

    pub(super) fn invoke(&self, config: &Config, dir: &Path, args: &[String]) -> io::Result<i32> {
        let [flags @ .., out, dest] = args else {
            return Err(io::Error::other("missing Blood linker output"));
        };
        if out != "-o"
            || flags.iter().any(|a| a == "-o")
            || !flags.iter().any(|a| a == "--no-dependent-libraries")
        {
            return Err(io::Error::other("unrecognized Blood linker command"));
        }
        let mut command = Command::new(&self.program);
        command.args(args);
        link(config, dir, command, dest, None, &expand(flags)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_links_check_the_response_and_reject_nested_inputs() {
        let temp = crate::private_tmp::PrivateDir::new("link-args").unwrap();
        let rsp = temp.path().join("input.rsp");
        let args = [
            "--rsp-quoting=posix".to_owned(),
            "crt1.o".to_owned(),
            format!("@{}", rsp.display()),
            "--no-dependent-libraries".to_owned(),
            "crtn.o".to_owned(),
        ];
        std::fs::write(&rsp, "'application unit.o'\nsupport.o\nstd.a\n").unwrap();
        let inputs = expand(&args).unwrap();
        assert_eq!(
            &inputs[1..5],
            ["crt1.o", "application unit.o", "support.o", "std.a"]
        );
        for entry in [
            "@nested.o",
            "--option.o",
            "input.bc",
            "input.ll",
            "'unterminated.o",
        ] {
            std::fs::write(&rsp, entry).unwrap();
            assert!(expand(&args).is_err(), "{entry}");
        }
        assert!(expand(&args[1..]).is_err());
    }

    #[test]
    fn only_a_matching_link_plan_can_use_the_stand_in() {
        let direct = Direct {
            program: "/bin/ld.lld-19".into(),
            helper: "/tmp/compiler/forge-blood-ld".into(),
        };
        let probe = |args: &[&str]| {
            direct.probe(
                Path::new("/no/compiler"),
                &args.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
            )
        };
        assert_eq!(
            probe(&["-march=native", "-E", "-x", "c", "-", "-###"]),
            None
        );
        assert_eq!(probe(&["-c", "-o", "out.o", "--", "source.ll"]), None);
        assert_eq!(
            probe(&[
                "-###",
                "--target=x86_64-unknown-linux-gnu",
                "-fuse-ld=lld-18",
                "-o",
                "out",
                "/dev/null"
            ]),
            Some(1)
        );
        assert_eq!(
            probe(&[
                "-###",
                "--target=x86_64-unknown-linux-gnu",
                "-fuse-ld=lld-19",
                "--extra",
                "-o",
                "out",
                "/dev/null"
            ]),
            Some(1)
        );
    }
}
