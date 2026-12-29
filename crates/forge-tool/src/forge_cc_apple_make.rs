//! Apple Make jobs have no spare token for a second frontend. Learn
//! the cc1 command from an ordinary system invocation and compare the
//! selected Xcode driver's own command before accepting any later module.
//! The store supplies a digest only. No cached arguments are executed.
use super::{CompilerInfo, Store, explain, native, only_probe_output, plan, probe};
use crate::hash::Hasher;
use std::path::Path;
use std::process::{Command, Output, Stdio};

const PREFIX: &str = "apple-make-plan-v1 ";

fn key(info: &CompilerInfo, c: &native::Compile, level: u8) -> Option<String> {
    let mut h = Hasher::derive_key("forge cc Apple Make launch group v1");
    h.field(&info.identity);
    h.field([level]);
    h.field(Path::new(&c.source).extension()?.as_encoded_bytes());
    for option in &c.options {
        if ![
            "-D", "-U", "-I", "-O", "-std=", "-mcpu=", "-march=", "-mtune=",
        ]
        .iter()
        .any(|prefix| option.starts_with(prefix) && option.len() > prefix.len())
            && !matches!(
                option.as_str(),
                "-pthread" | "-fpic" | "-fPIC" | "-fno-strict-aliasing" | "-fobjc-arc"
            )
        {
            return None;
        }
        h.field(option);
    }
    Some(h.hex())
}

fn digest(key: &str, text: &[u8], source: &str, deps: &str, level: u8) -> Option<String> {
    let mut words = plan::normalized(text, Some((deps, level)))?;
    let ext = Path::new(source).extension()?.to_str()?;
    if words.pop()? != source {
        return None;
    }
    let lang = *words.last()?;
    match ext {
        "m" if lang == "objective-c" => (),
        "mm" | "M" if lang == "objective-c++" => (),
        "m" | "mm" | "M" => return None,
        _ if matches!(lang, "c" | "c++") => (),
        _ => return None,
    }
    let file = Path::new(source).file_name()?.to_str()?;
    let pos = words.iter().position(|&s| s == "-main-file-name")?;
    if words.get(pos + 1)? != &file
        || words.iter().filter(|&&s| s == "-main-file-name").count() != 1
        || !words.ends_with(&["-o", "-", "-x", lang])
    {
        return None;
    }
    words[pos + 1] = "";
    let mut h = Hasher::derive_key("forge cc Apple Make observed cc1 v1");
    h.field(key);
    for arg in words {
        h.field(arg);
    }
    Some(format!("{PREFIX}{}\n", h.hex()))
}

pub(super) fn run(
    early: &super::super::Ahead<'_>,
    store: &Store,
    info: &CompilerInfo,
    bin: &Path,
    settings: &Path,
    mut cmd: Command,
) -> Option<Output> {
    let c = early.c;
    let level = early.job.level;
    let accepted = |out: &Output| {
        out.status.success()
            && only_probe_output(&out.stderr)
            && probe(&out.stderr, bin, &c.options).is_some()
    };
    let prepare = || {
        let deps = early.deps.to_str()?;
        if !plan::plain(deps) {
            return None;
        }
        let plan = plan::Plan::new(&early.job.clang, bin, settings, c)?;
        Some((plan, key(info, c, level)?, deps))
    };
    let candidate = prepare();
    if let Some((plan, key, deps)) = &candidate
        && let Some(expected) = store.read_direct(key, 128)
        && expected.starts_with(PREFIX)
        && let Ok(out) = crate::child::output(&mut plan.frontend(&cmd))
        && accepted(&out)
        && digest(key, &out.stderr, &c.source, deps, level).as_ref() == Some(&expected)
    {
        explain(&format!("{}: verified Make frontend command", c.source));
        return Some(out);
    }
    // A cold Objective-C job can verify the selected Xcode driver while
    // it parses the SDK. -### prints a plan and never starts another cc1.
    // Always reap the frontend even when the launcher or its probe fails.
    if let Some((plan, key, deps)) = &candidate
        && matches!(Path::new(&c.source).extension()?.to_str()?, "m" | "mm")
        && let Ok(child) = crate::child::spawn(
            plan.frontend(&cmd)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped()),
        )
    {
        let dry = crate::child::output(
            Command::new(cmd.get_program())
                .args(cmd.get_args())
                .arg("-###")
                .stdin(Stdio::null()),
        );
        let _ = early.job.identify();
        let out = child.wait_with_output().ok()?;
        if let Ok(dry) = dry
            && dry.status.success()
            && dry.stdout.is_empty()
            && accepted(&out)
            && plan::matches_driver(&dry.stderr, &out.stderr).is_some()
        {
            if let Some(value) = digest(key, &out.stderr, &c.source, deps, level)
                && let Ok(Some(_lock)) = store.write_lock()
            {
                let _ = store.write_direct(key, &value);
            }
            explain(&format!(
                "{}: verified Objective-C frontend command",
                c.source
            ));
            return Some(out);
        }
    }
    cmd.arg("-v")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let child = crate::child::spawn(&mut cmd).ok()?;
    // Use the existing Make job, without taking a jobserver token or
    // spawning a worker. Always drain and reap the child on hash failure.
    if early.job.salt.get().is_none() && early.job.identify().is_some() {
        explain(&format!(
            "{}: identified Forge during Make frontend",
            c.source
        ));
    }
    let out = child.wait_with_output().ok()?;
    if !accepted(&out) {
        return None;
    }
    if let Some((_, key, deps)) = candidate
        && let Some(value) = digest(&key, &out.stderr, &c.source, deps, level)
        && let Ok(Some(_lock)) = store.write_lock()
    {
        let _ = store.write_direct(&key, &value);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    const CMD: &str = r#" "/x/clang" -cc1 -triple arm64 -emit-llvm -main-file-name a.c -dependency-file tmp.d -skip-unused-modulemap-deps -MT ir -sys-header-deps -I inc -disable-llvm-passes -o - -x c src/a.c"#;

    #[test]
    fn only_source_and_private_output_slots_can_be_rebound() {
        let next = CMD
            .replace("src/a.c", "dir/b.c")
            .replace("a.c", "b.c")
            .replace("tmp.d", "other.d");
        let expected = digest("group", CMD.as_bytes(), "src/a.c", "tmp.d", 2).unwrap();
        let fingerprint = |s: &str| digest("group", s.as_bytes(), "dir/b.c", "other.d", 2);
        assert_eq!(fingerprint(&next).as_ref(), Some(&expected));
        assert_ne!(
            digest("other", CMD.as_bytes(), "src/a.c", "tmp.d", 2).as_ref(),
            Some(&expected)
        );
        for change in [
            next.replace("arm64", "x86_64"),
            next.replace("inc", "elsewhere"),
            next.replace("-x c", "-x c++"),
            next.replace("dir/b.c", "else/b.c"),
            next.replace("-main-file-name b.c", "-main-file-name x.c"),
            next.replace("-main-file-name", "-main-file-name x -main-file-name"),
            next.replace("other.d", "different.d"),
            next.replace("-o -", "-o out"),
            next.replace("-I inc", "-I inc -DOTHER=1"),
            next.replace(" -cc1 ", " -cc1 -fsanitize=address "),
            format!("{next}\n{next}"),
        ] {
            assert_ne!(fingerprint(&change).as_ref(), Some(&expected), "{change}");
        }
    }
    #[test]
    fn arc_and_language_are_part_of_the_observed_plan() {
        for (file, lang) in [("a.m", "objective-c"), ("a.mm", "objective-c++")] {
            let cmd = CMD
                .replace("a.c", file)
                .replace("-sys-header-deps", "-fobjc-arc")
                .replace("-x c", &format!("-x {lang}"));
            let source = format!("src/{file}");
            let key = |s: &str| digest("group", s.as_bytes(), &source, "tmp.d", 2);
            let expected = key(&cmd).unwrap();
            assert_ne!(
                key(&cmd.replace("-fobjc-arc", "-fno-objc-arc")).as_ref(),
                Some(&expected)
            );
            assert!(
                key(&cmd.replace(
                    lang,
                    if file == "a.m" {
                        "objective-c++"
                    } else {
                        "objective-c"
                    }
                ))
                .is_none()
            );
            assert!(key(&cmd.replace(lang, "c")).is_none());
            assert!(key(&cmd.replace("-MT ir", "-MT wrong")).is_none());
        }
    }
}
