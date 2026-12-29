//! Share parsing and type checking across consecutive primary files.
//! Only combine the primary-file markers of otherwise identical jobs.
//! Every file still has its own output, dependency list and store key.

use std::fs;
use std::io;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

use super::{Build, Plan, Ran, Unit, emission, outputs, replay, side_by_side};
use crate::ir_front_end::stopped;

fn common_options<'a>(plan: &Plan, units: &'a [Unit]) -> Option<&'a [String]> {
    if units.len() != plan.sources.len() || plan.bitcode || plan.auxiliary || plan.header.is_some() || !plan.includes.is_empty() || plan.no_store.is_some() {
        return None;
    }
    let first = &units.first()?.argv;
    if !Path::new(&first[0]).ends_with("XcodeDefault.xctoolchain/usr/bin/swift-frontend") {
        return None;
    }
    let end = 4 + units.len();
    let options = first.get(end..)?;
    if options.iter().any(|a| a.starts_with("-g") || a.contains("plugin-library") || a.contains("plugin-executable")) {
        return None;
    }
    for (i, unit) in units.iter().enumerate() {
        let args = &unit.argv;
        if !unit.after.is_empty()
            || args.get(..3) != first.get(..3)
            || args.get(end..) != Some(options)
            || args[3..i + 3] != plan.sources[..i]
            || args[i + 3] != "-primary-file"
            || args[i + 4..end] != plan.sources[i..]
        {
            return None;
        }
    }
    Some(options)
}

pub(super) fn run(build: &Build<'_>, plan: &Plan, units: &[Unit], todo: &[usize], dir: &Path, forge: bool) -> Option<Vec<io::Result<Ran>>> {
    if todo.len() < 4 || todo.len() <= plan.jobs || build.swiftc != Path::new("/usr/bin/swiftc") || replay::driver_override(|key| std::env::var_os(key)) {
        return None;
    }
    let options = common_options(plan, units)?;
    let (emit, extension) = emission(plan, forge);
    // If even one job needs an individual retry, its earlier partial
    // outputs must never be mistaken for files produced by the retry.
    let scratch = dir.join(format!("batch-{extension}"));
    fs::create_dir(&scratch).ok()?;
    let output = |n: usize| scratch.join(format!("{n}.{extension}"));
    let deps = |n: usize| scratch.join(format!("{n}.d"));
    // Balance the groups and bound the number of primary files in memory.
    let count = plan.jobs.max(todo.len().div_ceil(8));
    let group = |i| &todo[i * todo.len() / count..(i + 1) * todo.len() / count];
    let jobs = (0..count).collect::<Vec<_>>();
    let runs = side_by_side(plan.jobs, &jobs, |i| {
        let started = Instant::now();
        let indices = group(i);
        let mut command = Command::new(&units[0].argv[0]);
        command.arg("-frontend").arg(emit);
        for (n, source) in plan.sources.iter().enumerate() {
            if indices.contains(&n) {
                command.arg("-primary-file");
            }
            command.arg(source);
        }
        command.args(options);
        for &n in indices {
            command.arg("-emit-dependencies-path").arg(deps(n)).arg("-o").arg(output(n));
        }
        let out = outputs::run_command(&mut command, &scratch.join(format!("{i}.rsp")))?;
        Ok(Ran { out, took: started.elapsed() })
    });
    let mut result = Vec::with_capacity(todo.len());
    for (i, run) in runs.into_iter().enumerate() {
        // A diagnostic belongs to one primary file, but the batch does not
        // say which. Repeat the driver's original jobs to capture each
        // diagnostic exactly once, in its original position.
        let ran = run.ok()?;
        if stopped(ran.out.status) {
            return Some(vec![Ok(ran)]);
        }
        if !ran.out.status.success() || !ran.out.stdout.is_empty() || !ran.out.stderr.is_empty() {
            return None;
        }
        for &n in group(i) {
            if !output(n).is_file() || !deps(n).is_file() {
                return None;
            }
            result.push(Ok(Ran { out: ran.out.clone(), took: ran.took }));
        }
    }
    for &n in todo {
        for file in [output(n), deps(n)] {
            if let Err(e) = fs::rename(&file, dir.join(file.file_name()?)) {
                return Some(vec![Err(e)]);
            }
        }
    }
    build.say.line(format_args!("batched {} primary files in {count} frontend jobs", todo.len()));
    Some(result)
}
