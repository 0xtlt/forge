//! Expand GNU response files before processing switches. Relative names in
//! nested files resolve from the command's working directory.
use super::*;

pub fn expand(args: impl Iterator<Item = String>) -> Res<Vec<String>> {
    fn push(arg: String, stack: &mut Vec<PathBuf>, out: &mut Vec<String>) -> Res<()> {
        let Some(file) = arg.strip_prefix('@').filter(|s| !s.is_empty()) else {
            out.push(arg);
            return Ok(());
        };
        let path = Path::new(file)
            .canonicalize()
            .map_err(|e| format!("response file {file}: {e}"))?;
        if stack.len() >= 32 || stack.contains(&path) {
            fail!("response files nested too deep or cyclic at '{file}'");
        }
        let text = fs::read_to_string(&path).map_err(|e| format!("response file {file}: {e}"))?;
        stack.push(path);
        let mut word = String::new();
        let mut quote = None;
        let mut chars = text.strip_prefix('\u{feff}').unwrap_or(&text).chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                word.push(chars.next().unwrap_or(c));
            } else if quote == Some(c) {
                quote = None;
            } else if quote.is_none() && matches!(c, '\'' | '"') {
                quote = Some(c);
            } else if quote.is_none() && c.is_ascii_whitespace() {
                if !word.is_empty() {
                    push(std::mem::take(&mut word), stack, out)?;
                }
            } else {
                word.push(c);
            }
        }
        if !word.is_empty() {
            push(word, stack, out)?;
        }
        stack.pop();
        Ok(())
    }
    let mut out = vec![];
    let mut stack = vec![];
    for arg in args {
        push(arg, &mut stack, &mut out)?;
    }
    Ok(out)
}

/// Only preprocessor options can be forwarded through -Wp. For -MD and
/// -MMD the next item directly names the dependency file.
pub fn forward(opt: &mut Config, text: &str) -> Res<()> {
    let mut args = text.split(',');
    while let Some(a) = args.next() {
        let mut next = || args.next().ok_or_else(|| format!("{a} needs an argument"));
        match a {
            "-MD" | "-MMD" => {
                opt.deps.enabled = true;
                opt.deps.users_only = a == "-MMD";
                opt.deps.file = Some(next()?.into());
            }
            "-MP" => opt.deps.phony = true,
            "-MT" => opt.deps.targets.push(next()?.into()),
            "-MQ" => opt.deps.targets.push(deps::quote(next()?)),
            "-include" => opt.forced.push(next()?.into()),
            "-iquote" => opt.quotes.push(next()?.into()),
            "-isystem" => opt.user_system.push(next()?.into()),
            "-P" => {}
            _ if a.starts_with("-D") || a.starts_with("-U") || a.starts_with("-I") => {
                let v = if a.len() == 2 { next()? } else { &a[2..] };
                if a.starts_with("-I") {
                    opt.includes.push(v.into());
                } else {
                    opt.defines.push((a.starts_with("-D"), v.into()));
                }
            }
            _ => fail!("unsupported preprocessor option '{a}'"),
        }
    }
    Ok(())
}
