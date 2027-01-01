//! Make prerequisites in discovery order. The preprocessor records both
//! actual includes and successful availability tests.
use super::*;
use rustc_hash::FxHashSet as Set;

#[derive(Default)]
pub struct Options {
    pub enabled: bool,
    pub only: bool,
    pub users_only: bool,
    pub generated: bool,
    pub phony: bool,
    pub file: Option<PathBuf>,
    pub targets: Vec<String>,
    pub output: Option<PathBuf>,
}

pub fn quote(name: &str) -> String {
    let mut result = String::new();
    let mut slashes = 0;
    for c in name.chars() {
        match c {
            '$' => result.push('$'),
            '#' => result.push('\\'),
            ' ' | '\t' => result.extend(std::iter::repeat_n('\\', slashes + 1)),
            _ => {}
        }
        result.push(c);
        slashes = if c == '\\' { slashes + 1 } else { 0 };
    }
    result
}

#[derive(Default)]
pub struct Inputs {
    files: Vec<(PathBuf, bool)>,
    seen: Set<PathBuf>,
}
impl Inputs {
    pub fn record(&mut self, path: &Path, main: bool) {
        let path = path.strip_prefix(".").unwrap_or(path);
        if self.seen.insert(path.to_owned()) {
            self.files.push((path.to_owned(), main));
        }
    }

    pub fn emit(&self, options: &Options, path: &Path) -> Res<()> {
        let default = Path::new(path.file_name().unwrap_or_default()).with_extension("o");
        let obj = options
            .output
            .as_deref()
            .filter(|_| !options.only)
            .unwrap_or(&default);
        let target = [quote(&obj.to_string_lossy())];
        let targets = if options.targets.is_empty() {
            &target[..]
        } else {
            &options.targets
        };
        let mut rule = String::new();
        let mut column = 0;
        for t in targets {
            append(&mut rule, &mut column, t);
        }
        rule.push(':');
        column += 1;
        for (file, _) in &self.files {
            append(&mut rule, &mut column, &quote(&file.to_string_lossy()));
        }
        rule.push('\n');
        if options.phony {
            for (file, main) in &self.files {
                if !*main {
                    rule.push_str(&quote(&file.to_string_lossy()));
                    rule.push_str(":\n");
                }
            }
        }
        let dest = options.file.clone().unwrap_or_else(|| {
            if options.only {
                options.output.clone().unwrap_or_else(|| "-".into())
            } else {
                obj.with_extension("d")
            }
        });
        if dest == Path::new("-") {
            std::io::stdout()
                .lock()
                .write_all(rule.as_bytes())
                .map_err(|e| e.to_string())
        } else {
            if !options.only && dest == obj
                || self.seen.contains(&dest)
                || dest.canonicalize().is_ok_and(|real| {
                    self.files
                        .iter()
                        .any(|(f, _)| f.canonicalize().is_ok_and(|p| p == real))
                })
            {
                fail!("dependency output would overwrite another file");
            }
            fs::write(&dest, rule).map_err(|e| format!("{}: {e}", dest.display()))
        }
    }
}

fn append(rule: &mut String, column: &mut usize, word: &str) {
    if *column > 0 {
        if *column + word.len() + 1 >= 78 {
            rule.push_str(" \\\n  ");
            *column = 2;
        } else {
            rule.push(' ');
            *column += 1;
        }
    }
    rule.push_str(word);
    *column += word.len();
}
