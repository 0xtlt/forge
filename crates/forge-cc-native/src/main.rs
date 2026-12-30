//! Native C driver. Each input becomes one module and one native object.
use forge::{CompileOptions, FramePointers, InlinePolicy, OptLevel, Triple};
use std::{
    env, fs,
    io::Write,
    path::{Path, PathBuf},
    process::Command,
};

type Res<T> = Result<T, String>;
macro_rules! fail {
    ($($arg:tt)*) => { return Err(format!($($arg)*)) };
}
mod abi;
mod deps;
mod elf;
mod headers;
mod lex;
mod lower;
mod options;
mod parse;
mod pp;
mod sema;
mod x86;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Standard {
    C99,
    C11,
    C17,
    C23,
}

struct Config {
    target: String,
    level: OptLevel,
    inline: InlinePolicy,
    quotes: Vec<PathBuf>,
    user_system: Vec<PathBuf>,
    forced: Vec<String>,
    dump_ir: bool,
    includes: Vec<PathBuf>,
    system: Vec<PathBuf>,
    defines: Vec<(bool, String)>,
    nostd: bool,
    no_builtin: bool,
    pthread: bool,
    pic: u8,
    pie: bool,
    deps: deps::Options,
    hosted: bool,
    ld64: bool,
    standard: Standard,
    strict: bool,
    trigraphs: Option<bool>,
    split: bool,
    groups: bool,
    frame: Option<bool>,
    features: x86::Features,
    sdk: PathBuf,
}
fn default_sdk() -> PathBuf {
    if !cfg!(target_os = "macos") {
        return "/".into();
    }
    let xcode = PathBuf::from(
        "/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk",
    );
    if xcode.is_dir() {
        xcode
    } else {
        "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk".into()
    }
}

impl Default for Config {
    fn default() -> Self {
        let sdk = env::var_os("SDKROOT")
            .map(PathBuf::from)
            .unwrap_or_else(default_sdk);
        Self {
            target: Triple::host().text,
            level: OptLevel::O0,
            inline: InlinePolicy::Default,
            quotes: vec![],
            user_system: vec![],
            forced: vec![],
            dump_ir: false,
            includes: vec![],
            system: vec![],
            defines: vec![],
            nostd: false,
            no_builtin: false,
            pthread: false,
            pic: 0,
            pie: false,
            deps: deps::Options::default(),
            hosted: false,
            ld64: false,
            standard: Standard::C11,
            strict: false,
            trigraphs: None,
            split: false,
            groups: true,
            frame: None,
            features: x86::Features::default(),
            sdk,
        }
    }
}
impl Config {
    fn apple(&self) -> bool {
        self.target.contains("apple")
    }
    fn x86(&self) -> bool {
        self.target.starts_with("x86_64")
    }
    fn compile(&self, path: &Path) -> Res<Vec<u8>> {
        let (p, tokens) = pp::preprocess(self, path)?;
        let parse::TranslationUnit {
            module: m,
            visibilities,
            functions,
        } = parse::parse(self, &p, &tokens)?;
        if self.dump_ir {
            eprint!("{}", forge_ir::print::module_to_string(&m));
        }
        let opts = CompileOptions {
            triple: self.target.clone(),
            opt_level: self.level,
            inline_policy: self.inline,
            fast_o0: true,
            verify: true,
            threads: if m.bodies.len() < 8 { 1 } else { 0 },
            fold_identical: false,
            function_sections: self.split,
            section_groups: self.groups,
            // As GCC and Clang, optimized x86-64 ELF code only keeps a frame
            // record on request. The unwinder reads .eh_frame. The arm64
            // targets keep the records of non-leaf functions, as Clang.
            frame_pointers: match self.frame {
                Some(true) => FramePointers::Always,
                None if self.level == OptLevel::O0 || !self.x86() => FramePointers::default(),
                None => FramePointers::MayOmit,
                Some(false) if self.apple() => FramePointers::default(),
                Some(false) => FramePointers::MayOmit,
            },
            ..Default::default()
        };
        let mut object =
            forge::compile_module_with_functions(m, &opts, functions).map_err(|e| e.to_string())?;
        if !visibilities.is_empty() {
            elf::set_visibilities(&mut object, &visibilities).ok_or("invalid ELF symbol table")?;
        }
        Ok(object)
    }
    fn link(&self, args: &[String], out: &Path) -> Res<()> {
        let linker = if self.target == Triple::host().text {
            "ld"
        } else if self.x86() {
            "x86_64-linux-gnu-ld"
        } else {
            "aarch64-linux-gnu-ld"
        };
        let mut ld = Command::new(linker);
        ld.arg("-o").arg(out);
        if self.apple() {
            ld.args([
                "-arch",
                "arm64",
                "-platform_version",
                "macos",
                "11.0",
                "11.0",
                "-syslibroot",
            ])
            .arg(&self.sdk)
            .args(args)
            .arg("-lSystem");
        } else {
            let (arch, loader) = if self.x86() {
                ("x86_64-linux-gnu", "/lib64/ld-linux-x86-64.so.2")
            } else {
                ("aarch64-linux-gnu", "/lib/ld-linux-aarch64.so.1")
            };
            let dir = [
                format!("usr/lib/{arch}"),
                "usr/lib64".into(),
                "usr/lib".into(),
                "lib".into(),
            ]
            .into_iter()
            .map(|x| self.sdk.join(x))
            .find(|dir| dir.join("Scrt1.o").is_file())
            .ok_or("missing glibc startup objects (Scrt1.o)")?;
            // The glibc nonshared implementation of atexit references
            // __dso_handle, provided by the target's PIE startup pair.
            let crt = fs::read_dir(self.sdk.join("usr/lib/gcc").join(arch))
                .ok()
                .into_iter()
                .flatten()
                .filter_map(Result::ok)
                .filter_map(|entry| {
                    let version = entry.file_name().to_str()?.parse::<u32>().ok()?;
                    let dir = entry.path();
                    (dir.join("crtbeginS.o").is_file() && dir.join("crtendS.o").is_file())
                        .then_some((version, dir))
                })
                .max_by_key(|(version, _)| *version)
                .map(|(_, dir)| dir);
            ld.args(["-pie", "-dynamic-linker", loader, "-z", "noexecstack"])
                .arg(dir.join("Scrt1.o"))
                .arg(dir.join("crti.o"))
                .args(crt.iter().map(|d| d.join("crtbeginS.o")))
                .arg("-L")
                .arg(&dir)
                .args(args)
                .args(self.pthread.then_some("-lpthread"))
                .arg("-lc")
                // Division of 128-bit integers. (`-lc` leaves nothing for it to ask back.)
                .args(
                    crt.iter()
                        .map(|d| d.join("libgcc.a"))
                        .filter(|lib| lib.is_file()),
                )
                .args(crt.iter().map(|d| d.join("crtendS.o")))
                .arg(dir.join("crtn.o"));
        }
        let status = ld.status().map_err(|e| format!("ld: {e}"))?;
        if !status.success() {
            fail!("ld failed ({status})");
        }
        Ok(())
    }
}
struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn run() -> Res<()> {
    let mut opt = Config::default();
    let mut args = options::expand(env::args().skip(1))?.into_iter();
    let mut inputs = vec![];
    let mut as_c = false;
    let mut output = None;
    let (mut object, mut preprocess) = (false, false);
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{a} needs an argument"));
        match a.as_str() {
            "--help" | "-h" => {
                println!(
                    "forge-cc-native [-c|-E|-M|-MM] [-MD|-MMD] [-MF file] [-MT target|-MQ target] [-MP] [-O0..3|-Og|-Os|-Oz] [-x c] [-iquote dir] [-isystem dir] [-include file] [-fsystem-headers] [-mlong-double-64] [--dump-ir] [-I dir] [-Dname=value] [-Uname] [--target=triple] [-o output] input.c [objects] [-Ldir -llib]"
                );
                return Ok(());
            }
            "--version" => {
                println!("forge-cc-native {}", env!("CARGO_PKG_VERSION"));
                return Ok(());
            }
            "--dump-ir" => opt.dump_ir = true,
            "-c" => object = true,
            "-E" => preprocess = true,
            "-P" => {}
            "-M" | "-MM" | "-MD" | "-MMD" => {
                opt.deps.enabled = true;
                opt.deps.only = matches!(a.as_str(), "-M" | "-MM");
                opt.deps.users_only = matches!(a.as_str(), "-MM" | "-MMD");
            }
            "-MP" => opt.deps.phony = true,
            "-MG" => opt.deps.generated = true,
            _ if a.starts_with("-MF") || a.starts_with("-MT") || a.starts_with("-MQ") => {
                let v = if a.len() == 3 {
                    value()?
                } else {
                    a[3..].to_string()
                };
                match &a[..3] {
                    "-MF" => opt.deps.file = Some(v.into()),
                    "-MT" => opt.deps.targets.push(v),
                    _ => opt.deps.targets.push(deps::quote(&v)),
                }
            }
            "-o" => output = Some(PathBuf::from(value()?)),
            "-x" | "-xc" | "-xnone" => {
                let lang = if a == "-x" {
                    value()?
                } else {
                    a[2..].to_string()
                };
                as_c = match lang.as_str() {
                    "c" => true,
                    "none" => false,
                    _ => fail!("unsupported language '{lang}'"),
                };
            }
            "-O" | "-O0" | "-O1" | "-O2" | "-O3" | "-Og" | "-Os" | "-Oz" => {
                (opt.level, opt.inline) = match a.as_str() {
                    "-O0" => (OptLevel::O0, InlinePolicy::Default),
                    "-O" | "-O1" | "-Og" => (OptLevel::O1, InlinePolicy::Default),
                    "-Os" => (OptLevel::O2, InlinePolicy::Size),
                    "-Oz" => (OptLevel::O2, InlinePolicy::MinSize),
                    "-O2" => (OptLevel::O2, InlinePolicy::Default),
                    _ => (OptLevel::O3, InlinePolicy::Default),
                };
            }
            "-Wall" | "-Wextra" | "-Werror" | "-pedantic" | "-pipe" | "-fno-strict-aliasing" => {}
            "-fPIC" | "-fPIE" | "-fpic" | "-fpie" => {
                opt.pic = if a.contains('P') { 2 } else { 1 };
                opt.pie = a.eq_ignore_ascii_case("-fpie");
            }
            _ if a.starts_with("-Wp,") => options::forward(&mut opt, &a[4..])?,
            _ if a.starts_with("-Wno-") && a.len() > 5 => {}
            "-pthread" => opt.pthread = true,
            "-Xlinker" => inputs.push((false, value()?)),
            _ if a.starts_with("-Wl,") => {
                inputs.extend(a[4..].split(',').map(|arg| (false, arg.to_string())));
            }
            "-ffunction-sections" | "-fdata-sections" => opt.split = true,
            "-fno-function-sections" | "-fno-data-sections" => {
                (opt.split, opt.groups) = (false, false);
            }
            "-fno-omit-frame-pointer" => opt.frame = Some(true),
            "-fomit-frame-pointer" => opt.frame = Some(false),
            "-trigraphs" | "-ftrigraphs" => opt.trigraphs = Some(true),
            "-fno-trigraphs" => opt.trigraphs = Some(false),
            _ if a.starts_with("-std=") || a.starts_with("--std=") => {
                let (_, std) = a.split_once('=').unwrap();
                opt.strict = !std.starts_with("gnu");
                opt.standard = match std {
                    "c99" | "gnu99" | "c9x" | "gnu9x" | "iso9899:1999" => Standard::C99,
                    "c11" | "gnu11" | "c1x" | "gnu1x" | "iso9899:2011" => Standard::C11,
                    "c17" | "c18" | "gnu17" | "gnu18" | "iso9899:2017" | "iso9899:2018" => {
                        Standard::C17
                    }
                    "c23" | "gnu23" | "c2x" | "gnu2x" | "iso9899:2024" => Standard::C23,
                    _ => fail!("unsupported C standard '{std}'"),
                };
            }
            "-mlong-double-64" => opt.ld64 = true,
            "-fsystem-headers" => opt.hosted = true,
            "-nostdinc" => opt.nostd = true,
            "-fno-builtin" => opt.no_builtin = true,
            "-I" => opt.includes.push(value()?.into()),
            "-iquote" => opt.quotes.push(value()?.into()),
            "-isystem" => opt.user_system.push(value()?.into()),
            "-include" => opt.forced.push(value()?),
            _ if a.starts_with("-iquote") => opt.quotes.push(a[7..].into()),
            _ if a.starts_with("-isystem") => opt.user_system.push(a[8..].into()),
            _ if a.starts_with("-include") && !a.starts_with("-include-") => {
                opt.forced.push(a[8..].into())
            }
            "-isysroot" | "--sysroot" => opt.sdk = value()?.into(),
            "-target" | "--target" => opt.target = value()?,
            "-D" | "-U" => opt.defines.push((a == "-D", value()?)),
            "-l" | "-L" => inputs.push((false, format!("{a}{}", value()?))),
            _ if a.starts_with("--target=") => opt.target = a[9..].into(),
            _ if a.starts_with("--sysroot=") => opt.sdk = a[10..].into(),
            _ if a.starts_with("-I") => opt.includes.push(a[2..].into()),
            _ if a.starts_with("-o") => output = Some(a[2..].into()),
            _ if a.starts_with("-D") || a.starts_with("-U") => {
                opt.defines.push((a.starts_with("-D"), a[2..].into()))
            }
            _ if a.starts_with("-l") || a.starts_with("-L") => inputs.push((false, a)),
            _ if a.starts_with("-m") && x86::Features::named(&a[2..]).is_some() => {
                let more = x86::Features::named(&a[2..]).unwrap();
                opt.features = opt.features.with(more);
            }
            "-" => inputs.push((true, a)),
            _ if a.starts_with('-') => fail!("unsupported option '{a}'"),
            _ if as_c || a.ends_with(".c") => inputs.push((true, a)),
            _ if a.ends_with(".o") || a.ends_with(".a") => inputs.push((false, a)),
            _ => fail!("unsupported input '{a}' (expected C source or object)"),
        }
    }
    if opt.deps.generated && !opt.deps.only {
        fail!("-MG requires -M or -MM");
    }
    if opt.deps.enabled {
        opt.deps.output = output.clone();
        preprocess |= opt.deps.only;
    }
    if inputs.is_empty() || (object || preprocess) && !inputs.iter().any(|(source, _)| *source) {
        fail!("no inputs");
    }
    if (object || preprocess)
        && inputs.iter().filter(|(source, _)| *source).count() > 1
        && output.is_some()
    {
        fail!("multiple inputs with one output");
    }
    if let Some(dst) = &output
        && dst != Path::new("-")
        && inputs.iter().any(|(_, name)| dst == Path::new(name))
    {
        fail!("output path would overwrite an input");
    }
    if !matches!(
        opt.target.as_str(),
        "aarch64-apple-darwin" | "aarch64-unknown-linux-gnu" | "x86_64-unknown-linux-gnu"
    ) {
        fail!("unsupported target {}", opt.target);
    }
    if opt.features != x86::Features::default() && !opt.x86() {
        fail!("x86-64 extensions on target {}", opt.target);
    }
    if !object
        && !preprocess
        && opt.target != Triple::host().text
        && (opt.apple() || !cfg!(target_os = "linux") || opt.sdk == Path::new("/"))
    {
        fail!("cross-linking needs a Linux cross sysroot and target ld, or use -c");
    }
    if !opt.apple() {
        opt.system.push(opt.sdk.join(if opt.x86() {
            "usr/include/x86_64-linux-gnu"
        } else {
            "usr/include/aarch64-linux-gnu"
        }));
    }
    opt.system.push(opt.sdk.join("usr/include"));
    let mut scratch = None;
    let mut link = vec![];
    for (i, (source, input)) in inputs.iter().enumerate() {
        if !source {
            if !object && !preprocess {
                link.push(input.clone());
            }
            continue;
        }
        let path = Path::new(input);
        if preprocess {
            let (p, tokens) = pp::tokens(&opt, path, false)?;
            if opt.deps.only {
                continue;
            }
            let mut s = String::new();
            let mut after_directive = false;
            for t in tokens {
                if t.id == 0 {
                    break;
                }
                if !s.is_empty() {
                    s.push(if t.bol || after_directive { '\n' } else { ' ' });
                }
                after_directive = p.get(t.id).starts_with("#pragma ");
                s.push_str(p.get(t.id));
            }
            if !s.is_empty() {
                s.push('\n');
            }
            if let Some(o) = &output
                && o != Path::new("-")
            {
                fs::write(o, s).map_err(|e| e.to_string())?;
            } else {
                print!("{s}");
            }
            continue;
        }
        let obj = opt.compile(path)?;
        let dst = if object {
            output
                .clone()
                .unwrap_or_else(|| Path::new(path.file_name().unwrap()).with_extension("o"))
        } else {
            if scratch.is_none() {
                let dir = env::temp_dir().join(format!("forge-cc-native-{}", std::process::id()));
                fs::create_dir(&dir).map_err(|e| e.to_string())?;
                scratch = Some(Scratch(dir));
            }
            scratch.as_ref().unwrap().0.join(format!("{i}.o"))
        };
        if object && dst == Path::new("-") {
            std::io::stdout()
                .lock()
                .write_all(&obj)
                .map_err(|e| e.to_string())?;
            continue;
        }
        fs::write(&dst, obj).map_err(|e| format!("{}: {e}", dst.display()))?;
        link.push(dst.to_string_lossy().into_owned());
    }
    if !object && !preprocess {
        opt.link(&link, &output.unwrap_or_else(|| "a.out".into()))?;
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("forge-cc-native: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod unit;
