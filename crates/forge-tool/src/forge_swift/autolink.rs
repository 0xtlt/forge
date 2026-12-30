//! Swift on Linux creates a response file from the newly compiled objects.
//! It is an output of a job, not an input of the driver's dry run.

use super::{End, Kind, Object, Plan, Unit, outputs, stopped};
use std::path::Path;
use std::process::Command;

const RESPONSE: &str = "<swift-autolink-response>";

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Autolink {
    tool: String,
    inputs: Vec<String>,
}

impl Autolink {
    /// Recognize only the standard final pair of jobs. Keep all other
    /// response files subject to the normal expansion and validation.
    pub(super) fn take(jobs: &mut Vec<Vec<String>>, plan: &Plan) -> Result<Option<Self>, String> {
        let [.., extract, link] = &mut jobs[..] else { return Ok(None) };
        if plan.kind != Kind::Image || !extract.first().is_some_and(|s| Path::new(s).ends_with("swift-autolink-extract")) {
            return Ok(None);
        }
        let [tool, inputs @ .., flag, file] = &extract[..] else { return Err("incomplete Swift autolink job".into()) };
        let response = format!("@{file}");
        let mut matches = link.iter().enumerate().filter(|(_, arg)| **arg == response);
        let (Some((at, _)), None) = (matches.next(), matches.next()) else {
            return Err("missing or repeated Swift autolink input".into());
        };
        if flag != "-o"
            || inputs.is_empty()
            || !file.ends_with(".autolink")
            || !link.first().is_some_and(|s| Path::new(s).ends_with("clang"))
            || at == 0
            || link[at - 1] == "-Xlinker"
            || link.iter().any(|a| a == RESPONSE)
        {
            return Err("ambiguous Swift autolink job".into());
        }
        link[at] = RESPONSE.into();
        let job = Self { tool: tool.clone(), inputs: inputs.to_vec() };
        jobs.remove(jobs.len() - 2);
        Ok(Some(job))
    }

    pub(super) fn check(&self, units: &[Unit], link: Option<&[String]>) -> Result<(), String> {
        if units.first().is_none_or(|u| !u.linux())
            || !units.iter().map(|u| &u.planned).eq(&self.inputs)
            || link.is_none_or(|args| args.iter().filter(|s| *s == RESPONSE).count() != 1)
        {
            return Err("Swift autolink does not take exactly the Linux objects".into());
        }
        Ok(())
    }

    /// The original directory may already have disappeared. Supply the
    /// actual objects in the validated order and use a fresh private file.
    pub(super) fn run(&self, objects: &[Object], dir: &Path, link: &mut [String]) -> Result<(), End> {
        let file = dir.join("link.autolink");
        let mut cmd = Command::new(&self.tool);
        cmd.args(objects.iter().map(|o| &o.dest)).arg("-o").arg(&file);
        let out = outputs::run_command(&mut cmd, &dir.join("extract.rsp")).map_err(|_| End::Swiftc)?;
        if stopped(out.status) {
            return Err(End::Status(out.status));
        }
        if !out.status.success() || !out.stdout.is_empty() || !out.stderr.is_empty() || !file.is_file() {
            return Err(End::Swiftc);
        }
        let slot = link.iter_mut().find(|a| *a == RESPONSE).ok_or(End::Swiftc)?;
        *slot = format!("@{}", file.to_str().ok_or(End::Swiftc)?);
        Ok(())
    }
}
