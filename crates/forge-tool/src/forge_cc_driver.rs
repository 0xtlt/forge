//! `forge cc` and `forge c++` in the place of `cc` and `c++`, for a build
//! system or a person: a command that compiles and links several sources at
//! once is split as the compiler splits it.
//!
//! Each source becomes one compilation `-c <source> -o <object>`, which is a
//! command of the object cache and, when Forge compiles that language, of
//! Forge ([`super::Job`]). Independent misses can share a frontend process
//! ([`batch`]). Other units and retries run in a process of their own,
//! so that a source Forge does not compile goes to the compiler alone, and a
//! timeout stops only its own process. What they say is written in the order
//! of the sources. Then the compiler links their objects with the other inputs,
//! in the order of the command, and the objects are removed.
//!
//! Meanwhile the driver of the compiler resolves, once for all the sources with
//! the same options, Clang's own command for their LLVM IR (`-###`): the
//! toolchain, the SDK, the target and the paths of the headers. A process that
//! finds the command of its source by the time it runs Clang runs it in the
//! place of the driver; the others do not wait for it ([`Resolved`]).
//!
//! Every other command is the compiler's, as it is: the probes of CMake, Meson
//! and Autoconf (`--version`, `-v`, `-dumpmachine`, `-print-*`, `-###`),
//! preprocessing, assembly listings, `-fsyntax-only`, precompiled headers,
//! links without a validated plan, and whatever would put a file of its own
//! next to an object that is only temporary.
//!
//! `-flto` is Forge's when Forge compiles the language and its objects have
//! their IR. Each compilation is then the same one without the option: the
//! object has native code for any linker, and the IR for the link with `-flto`,
//! which optimizes the objects as one program ([`super::lto`]). What that link
//! does not know how to do, it leaves to a link of the objects as they are.
//!
//! The dependency file of each compilation (`-MD`, `-MMD`) has the name and the
//! target the compiler gives it, which `-c <source> -o <object>` would change:
//! they are said explicitly. When several sources would write the same one,
//! that of the last source is the one that stays, as with the compiler.

use std::ffi::OsStr;
use std::io::Write as _;
use std::os::unix::process::{CommandExt as _, ExitStatusExt as _};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, Command, Output, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};

use super::{Lang, link_plan};

#[path = "forge_cc_batch.rs"]
pub(super) mod batch;

/// What a command is, for the compiler.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Plan {
    /// An object-only link, before deciding whether to reuse its linker command.
    Objects,
    /// The compiler gets the command as it is, and why.
    Compiler(String),
    /// `-c`: one object for each source.
    Compile(Vec<Unit>),
    /// An object for each source, in a temporary directory, then `link`: the
    /// command with these objects in the place of the sources. `lto`: Forge's
    /// link-time optimization, which `link` asks for with its own options.
    Link { units: Vec<Unit>, link: Vec<String>, output: String, debug: bool, lto: Option<Lto> },
    /// `-flto` for a link of objects alone: the command, as it is.
    LinkObjects { link: Vec<String>, output: String, debug: bool, lto: Lto },
}

/// The compilation of one source.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Unit {
    pub(super) source: String,
    /// `-c <source> -o <object>`, after the options of the command, without
    /// those of link-time optimization.
    pub(super) args: Vec<String>,
    /// The object is for Forge's link-time optimization.
    pub(super) lto: Option<Lto>,
}

/// Options whose value is in the next argument, and how many there are,
/// besides those of [`LINK_VALUED`]: those of Clang's driver (`-###` says
/// the value is missing without it), and gcc's own.
const VALUED: &[(&str, usize)] = &[
    ("-o", 1), ("--output", 1), ("-x", 1), ("-I", 1), ("-D", 1), ("-U", 1), ("-F", 1), ("-B", 1), ("-A", 1), ("-include", 1),
    ("-include-pch", 1), ("-imacros", 1), ("-isystem", 1), ("-iquote", 1), ("-idirafter", 1), ("-iframework", 1),
    ("-iframeworkwithsysroot", 1), ("-isysroot", 1), ("-iprefix", 1), ("-iwithprefix", 1), ("-iwithprefixbefore", 1),
    ("-iwithsysroot", 1), ("-isystem-after", 1), ("-ivfsoverlay", 1), ("-vfsoverlay", 1), ("-imultilib", 1),
    ("-imultiarch", 1), ("-iapinotes-modules", 1), ("-cxx-isystem", 1), ("-stdlib++-isystem", 1), ("--sysroot", 1),
    ("-target", 1), ("-arch", 1), ("-MF", 1), ("-MT", 1), ("-MQ", 1), ("-MJ", 1), ("-Xclang", 1), ("-Xpreprocessor", 1),
    ("-Xassembler", 1), ("-Xanalyzer", 1), ("-Xclangas", 1), ("-Xcuda-fatbinary", 1), ("-Xcuda-ptxas", 1),
    ("-Xopenmp-target", 1), ("-mllvm", 1), ("-mmlir", 1), ("-serialize-diagnostics", 1), ("--serialize-diagnostics", 1),
    ("-dependency-file", 1), ("-dependency-dot", 1), ("-module-dependency-dir", 1), ("-index-store-path", 1),
    ("-darwin-target-variant", 1), ("-darwin-target-variant-triple", 1), ("-target-variant", 1), ("-working-directory", 1),
    ("-resource-dir", 1), ("--gcc-toolchain", 1), ("-gcc-toolchain", 1), ("-Xarch_device", 1), ("-Xarch_host", 1), ("-G", 1),
    ("--config", 1), ("--param", 1), ("-specs", 1), ("--specs", 1), ("-dumpdir", 1), ("-dumpbase", 1), ("-dumpbase-ext", 1),
    ("-aux-info", 1), ("-fnew-alignment", 1), ("-ftrapv-handler", 1), ("-fdebug-compilation-dir", 1),
    ("-fmodule-implementation-of", 1), ("-fmodules-user-build-path", 1), ("-fexperimental-openacc-macro-override", 1),
    ("-gen-cdb-fragment-path", 1), ("-object-file-name", 1), ("-meabi", 1), ("-mthread-model", 1), ("--mhwdiv", 1),
    ("--analyzer-output", 1), ("--assert", 1), ("--define-macro", 1), ("--undefine-macro", 1), ("--imacros", 1),
    ("--include", 1), ("--include-directory", 1), ("--include-directory-after", 1), ("--include-prefix", 1),
    ("--include-with-prefix", 1), ("--include-with-prefix-after", 1), ("--include-with-prefix-before", 1), ("--prefix", 1),
    ("--resource", 1), ("--std", 1), ("--stdlib", 1), ("--system-header-prefix", 1), ("--no-system-header-prefix", 1),
    ("--vfsoverlay", 1),
];

/// Options for the linker only, whose value is in the next arguments.
const LINK_VALUED: &[(&str, usize)] = &[
    ("-L", 1), ("-l", 1), ("-u", 1), ("-e", 1), ("-b", 1), ("-T", 1), ("-z", 1), ("-Xlinker", 1), ("-Zlinker-input", 1),
    ("--for-linker", 1), ("--force-link", 1), ("--library-directory", 1), ("-framework", 1), ("-weak_framework", 1),
    ("-needed_framework", 1), ("-reexport_framework", 1), ("-lazy_framework", 1), ("-weak_library", 1),
    ("-reexport_library", 1), ("-lazy_library", 1), ("-force_load", 1), ("-install_name", 1), ("-current_version", 1),
    ("-compatibility_version", 1), ("-exported_symbols_list", 1), ("-unexported_symbols_list", 1), ("-alias_list", 1),
    ("-filelist", 1), ("-rpath", 1), ("-dylib_file", 1), ("-bundle_loader", 1), ("-arch_only", 1), ("-dsym-dir", 1),
    ("-seg1addr", 1), ("-segaddr", 2), ("-segcreate", 3), ("-sectcreate", 3), ("-sectorder", 3), ("-segprot", 3),
    ("-sectalign", 3), ("-sectobjectsymbols", 2), ("-segs_read_only_addr", 1), ("-segs_read_write_addr", 1),
    ("-seg_addr_table", 1), ("-seg_addr_table_filename", 1), ("-pagezero_size", 1), ("-image_base", 1), ("-init", 1),
    ("-multiply_defined", 1), ("-multiply_defined_unused", 1), ("-read_only_relocs", 1), ("-umbrella", 1),
    ("-allowable_client", 1), ("-client_name", 1), ("-dylinker_install_name", 1), ("-final_output", 1),
    ("-sub_library", 1), ("-sub_umbrella", 1), ("-undefined", 1), ("-weak_reference_mismatches", 1), ("-headerpad", 1),
];

/// Options for the linker only, in one argument.
const LINK_ONLY: &[&str] = &[
    "-r", "-relocatable", "-shared", "-dynamiclib", "-bundle", "-rdynamic", "-nostdlib", "-nostartfiles", "-nodefaultlibs", "-nolibc", "-s",
    "-pie", "-no-pie", "-static-pie", "-static-libgcc", "-static-libstdc++", "-static-libsan", "-shared-libgcc",
    "-dead_strip", "-headerpad_max_install_names", "-bind_at_load", "-flat_namespace", "-twolevel_namespace",
    "-force_flat_namespace", "-search_paths_first", "-prebind", "-noprebind", "-nofixprebinding", "-noseglinkedit",
    "-whatsloaded", "-whyload", "-single_module", "-multi_module", "-all_load", "-dynamic", "-Mach",
];

/// The same, by what they start with. `-Xoffload-linker<triple> <value>`.
const LINK_PREFIX: &[&str] = &["-Wl,", "-fuse-ld=", "--ld-path=", "-weak-l", "-L", "-l", "-T", "-Xoffload-linker"];

/// Options with their values that only a compilation uses: a link of objects
/// alone says it does not, which `-Werror` makes an error.
const COMPILE_ONLY: &[&str] = &[
    "-mllvm", "-mmlir", "-Xassembler", "-Xanalyzer", "-Xclangas", "-Xcuda-ptxas", "-serialize-diagnostics", "--serialize-diagnostics",
    "-dependency-file", "-dependency-dot", "-module-dependency-dir", "-gen-cdb-fragment-path", "-object-file-name",
    "-darwin-target-variant-triple", "-A",
];

/// Options that name a file each compilation writes in full: with several
/// sources, the compiler writes it once per source, in turn.
const ONE_FILE: &[&str] = &["-serialize-diagnostics", "--serialize-diagnostics", "-dependency-file", "-dependency-dot"];

/// Commands that are the compiler's whatever the rest is.
const COMPILER_ONLY: &[&str] = &[
    "-E", "-S", "-M", "-MM", "-fsyntax-only", "-###", "-v", "-V", "--version", "-dumpmachine", "-dumpversion",
    "-dumpfullversion", "-dumpspecs", "-emit-llvm", "-emit-ast", "-emit-interface-stubs", "--precompile", "-fmodules",
    "-fcxx-modules", "-fmodules-ts", "-ObjC", "-ObjC++", "-help", "--help", "-", "--", "-cc1", "-cc1as", "-MG",
    "--language",
];

/// The same, by what they start with. (`-flto` is Forge's: [`lto_option`].)
const COMPILER_PREFIX: &[&str] = &[
    "-print-", "--print-", "-save-temps", "-fembed-bitcode", "-fmodule-output", "-fmodules-reduced", "--help-",
    "-ccc-", "--language=", "--output=",
];

/// Options that only mean something to the compiler's own link-time
/// optimization, with `-flto`: what the compiler writes is LLVM bitcode, and
/// what links it is LLVM.
const LLVM_LTO_ONLY: &[&str] = &[
    "-fwhole-program-vtables", "-fvirtual-function-elimination", "-fsplit-lto-unit", "-fsanitize-cfi", "-funified-lto",
    "-fthinlto-index=",
];

/// Those of [`LLVM_LTO_ONLY`], and control-flow integrity, alone or among other
/// sanitizers (`-fsanitize=undefined,cfi-icall`).
fn is_llvm_lto_only(arg: &str) -> bool {
    let mut sanitizers = arg.strip_prefix("-fsanitize=").into_iter().flat_map(|list| list.split(','));
    LLVM_LTO_ONLY.iter().any(|p| arg.starts_with(p)) || sanitizers.any(|s| s == "cfi" || s.starts_with("cfi-"))
}

/// Link-time optimization, as `-flto` asks for it: Forge's step merges the
/// modules of the objects whichever it is ([`super::lto`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Lto {
    Full,
    Thin,
}

impl Lto {
    pub(super) fn name(self) -> &'static str {
        match self {
            Lto::Full => "full",
            Lto::Thin => "thin",
        }
    }
}

/// What an option of link-time optimization says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LtoOption {
    On(Lto),
    /// `-fno-lto`.
    Off,
    /// About how the compiler's own step runs (`-flto-jobs=`, fat objects):
    /// Forge's objects always have native code and a module.
    Neutral,
    /// One Forge leaves to the compiler.
    Other,
}

/// `None` for an option that is not about link-time optimization.
fn lto_option(arg: &str) -> Option<LtoOption> {
    let option = match arg {
        "-flto" | "-flto=full" | "-flto=auto" | "-flto=jobserver" => LtoOption::On(Lto::Full),
        "-flto=thin" => LtoOption::On(Lto::Thin),
        "-fno-lto" => LtoOption::Off,
        "-ffat-lto-objects" | "-fno-fat-lto-objects" => LtoOption::Neutral,
        // GCC's number of jobs.
        _ if arg.strip_prefix("-flto=").is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())) => LtoOption::On(Lto::Full),
        _ if arg.starts_with("-flto-jobs=") => LtoOption::Neutral,
        _ if arg.starts_with("-flto") => LtoOption::Other,
        _ => return None,
    };
    Some(option)
}

/// The arguments without those of link-time optimization, for a link of
/// objects that have native code.
pub(super) fn without_lto(args: &[String]) -> Vec<String> {
    args.iter().filter(|a| lto_option(a).is_none_or(|o| o == LtoOption::Other)).cloned().collect()
}

/// The same, with the response files as the user gave them: `args` before their
/// expansion, and after it. One of them can have an option of its own.
fn without_lto_in_files(args: &[String], expanded: &[String]) -> Vec<String> {
    let mut native = without_lto(args);
    if args.len() - native.len() < expanded.len() - without_lto(expanded).len() {
        native.push("-fno-lto".to_string());
    }
    native
}

/// The places of the inputs in the arguments of a link of objects.
pub(super) fn inputs(args: &[String]) -> Vec<usize> {
    let (mut found, mut i) = (Vec::new(), 0);
    while i < args.len() {
        let option = args[i].starts_with('-');
        if !option {
            found.push(i);
        }
        i += 1 + if option { values_of(&args[i]) } else { 0 };
    }
    found
}

/// The arguments of a link with another output.
pub(super) fn with_output(args: &[String], output: &str) -> Vec<String> {
    let (mut out, mut i) = (Vec::with_capacity(args.len() + 2), 0);
    while i < args.len() {
        let values = if args[i].starts_with('-') { values_of(&args[i]) } else { 0 };
        let all = &args[i..(i + 1 + values).min(args.len())];
        i += all.len();
        if !matches!(all[0].as_str(), "-o" | "--output") {
            out.extend(all.iter().cloned());
        }
    }
    out.extend(["-o".to_string(), output.to_string()]);
    out
}

/// What makes a file whose name comes from the object's: a link from objects
/// that are temporary would lose it, unlike the compiler's command.
const NEXT_TO_THE_OBJECT: &[&str] = &[
    "-gsplit-dwarf", "-ftime-trace", "-fsave-optimization-record", "-foptimization-record", "-fstack-usage",
    "-save-stats", "-fdump", "-fcallgraph-info", "-ftest-coverage", "-fprofile-arcs", "--coverage", "-fdiagnostics-add-output",
];

/// Languages of `-x` that are not one source to one object.
fn is_other_kind(lang: &str) -> bool {
    lang.ends_with("-header") || lang.contains("module") || matches!(lang, "precompiled-header" | "ast" | "ir" | "lto-ir" | "lto-bc")
}

/// What the compiler makes of a file by its name: a source (`Some(true)`), a
/// header (`Some(false)`), or an input of the linker (`None`).
fn kind_of(file: &str) -> Option<bool> {
    let ext = Path::new(file).extension()?.to_str()?;
    match ext {
        "c" | "i" | "cc" | "cp" | "cxx" | "cpp" | "CPP" | "c++" | "C" | "ii" | "m" | "mm" | "M" | "mi" | "mii" | "s" | "S" | "sx" => Some(true),
        "h" | "hh" | "hpp" | "hxx" | "H" | "h++" | "hp" | "cppm" | "ccm" | "cxxm" | "c++m" | "ixx" | "pcm" | "pch" | "gch" | "cu" | "hip" | "cl"
        | "clcpp" | "ll" | "bc" | "ast" | "f" | "f90" | "F" | "F90" | "for" | "f95" => Some(false),
        _ => None,
    }
}

/// How many arguments after `arg` are its values.
fn values_of(arg: &str) -> usize {
    let find = |table: &[(&str, usize)]| table.iter().find(|(name, _)| *name == arg).map(|(_, n)| *n);
    // `-Xarch_<arch> <value>`, `-Xopenmp-target=<triple> <value>`, and the
    // same with `-Xoffload-linker`.
    let joined_and_separate = ["-Xarch_", "-Xopenmp-target=", "-Xoffload-linker"].iter().any(|p| arg.starts_with(p));
    find(VALUED).or_else(|| find(LINK_VALUED)).unwrap_or(usize::from(joined_and_separate))
}

/// Whether `arg`, with its values, only counts for a compilation.
fn is_compile_only(arg: &str) -> bool {
    COMPILE_ONLY.contains(&arg) || arg.starts_with("-Wa,") || arg.starts_with("-mllvm=")
}

/// Whether `arg`, with its values, is only for the linker.
fn is_link_only(arg: &str) -> bool {
    LINK_ONLY.contains(&arg) || LINK_VALUED.iter().any(|(name, _)| *name == arg) || LINK_PREFIX.iter().any(|p| arg.starts_with(p))
}

/// `-x` and its value, in one argument or two.
fn language_of<'a>(arg: &'a str, next: Option<&'a str>) -> Option<&'a str> {
    match arg.strip_prefix("-x")? {
        "" => next,
        joined => Some(joined),
    }
}

/// An argument that starts an option of the dependency file.
fn is_dependency_option(arg: &str) -> bool {
    matches!(arg, "-MD" | "-MMD" | "-MP" | "-MF" | "-MT" | "-MQ" | "-MG")
}

/// The name LLVM gives a file whose extension is replaced (`app` becomes
/// `app.d`, `x.o` becomes `x.d`).
fn replace_extension(path: &str, ext: &str) -> String {
    let name_at = path.rfind('/').map_or(0, |at| at + 1);
    let name = &path[name_at..];
    let stem = match name.rfind('.') {
        Some(_) if name == "." || name == ".." => name,
        Some(dot) => &name[..dot],
        None => name,
    };
    format!("{}{stem}.{ext}", &path[..name_at])
}

/// The name of a file without its directory and its extension.
fn stem(path: &str) -> &str {
    let name = Path::new(path).file_name().and_then(OsStr::to_str).unwrap_or(path);
    match name.rfind('.') {
        Some(0) | None => name,
        Some(dot) => &name[..dot],
    }
}

/// The arguments of a command as the compiler reads them: where it compiles,
/// which sources, and what goes to the linker. `scratch`: a directory for
/// the objects of a link and the dependency files nobody keeps.
pub(super) fn plan(args: &[String], scratch: &Path) -> Plan {
    let compiler = |why: &str| Plan::Compiler(why.to_string());
    let (mut compile, mut sources, mut output, mut arches, mut debug) = (false, Vec::new(), None::<String>, 0, false);
    let (mut deps, mut dep_file, mut dep_targets, mut dep_phony) = (None::<&str>, None::<&str>, Vec::new(), false);
    let (mut next_to_object, mut one_file, mut database, mut stray) = (None, None, None, None);
    let mut lang: Option<&str> = None;
    // `-flto` and the like are taken out of each compilation once one asks
    // for it, whatever the last one says.
    let (mut lto, mut lto_asked, mut llvm_lto_only) = (None, false, None);
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if COMPILER_ONLY.contains(&arg) || COMPILER_PREFIX.iter().any(|p| arg.starts_with(p)) {
            return compiler(&format!("`{arg}`"));
        }
        if let Some(option) = lto_option(arg) {
            match option {
                LtoOption::On(mode) => (lto, lto_asked) = (Some(mode), true),
                LtoOption::Off => lto = None,
                LtoOption::Neutral => {}
                LtoOption::Other => return compiler(&format!("`{arg}`")),
            }
            i += 1;
            continue;
        }
        if is_llvm_lto_only(arg) {
            llvm_lto_only = Some(arg);
        }
        // `-ofile`, `-MFfile`: the forms in one argument are the compiler's.
        let joined = |option: &str| arg.len() > option.len() && arg.starts_with(option);
        if (joined("-o") && !arg.starts_with("-obj")) || ["-MF", "-MT", "-MQ"].into_iter().any(joined) {
            return compiler(&format!("`{arg}`"));
        }
        if let Some(x) = language_of(arg, args.get(i + 1).map(String::as_str)) {
            lang = (x != "none").then_some(x);
            i += if arg == "-x" { 2 } else { 1 };
            continue;
        }
        if !arg.starts_with('-') || arg == "-" {
            if arg.starts_with('@') {
                return compiler("a response file that cannot be read");
            }
            match lang {
                Some(x) if is_other_kind(x) => return compiler(&format!("{arg}: -x {x}")),
                Some(x) => sources.push((i, Some(x))),
                None => match kind_of(arg) {
                    Some(true) => sources.push((i, None)),
                    Some(false) => return compiler(&format!("{arg} is not one source for one object")),
                    // An input of the linker, or the value of an option.
                    None => stray = stray.or(Some(arg)),
                },
            }
            i += 1;
            continue;
        }
        match arg {
            "-c" => compile = true,
            "-o" | "--output" => output = args.get(i + 1).cloned(),
            "-arch" => arches += 1,
            "-MD" | "-MMD" => deps = Some(arg),
            "-MP" => dep_phony = true,
            "-MF" => dep_file = args.get(i + 1).map(String::as_str),
            "-MT" | "-MQ" => dep_targets.extend(args.get(i + 1).map(|t| (arg, t.as_str()))),
            _ => {}
        }
        if arg.starts_with("-g") {
            // The last option of the level of debug information counts.
            let level = matches!(arg, "-g" | "-g1" | "-g2" | "-g3" | "-glldb" | "-gsce" | "-gdbx" | "-gfull" | "-gused")
                || ["-ggdb", "-gdwarf", "-gline-"].iter().any(|p| arg.starts_with(p));
            if level || arg == "-g0" || arg == "-gstabs" {
                debug = level;
            }
        }
        if NEXT_TO_THE_OBJECT.iter().any(|p| arg.starts_with(p)) {
            next_to_object = Some(arg);
        }
        // `-Wp,-MD,<file>` names the same dependency file for every source.
        let deps_of_wp = arg.strip_prefix("-Wp,").is_some_and(|wp| wp.split(',').any(|w| matches!(w, "-MD" | "-MMD" | "-MF")));
        if ONE_FILE.contains(&arg) || deps_of_wp {
            one_file = Some(arg);
        }
        if arg.starts_with("-MJ") {
            database = Some(arg);
        }
        let values = values_of(arg);
        if i + values >= args.len() && values > 0 {
            return compiler(&format!("`{arg}` without its value"));
        }
        i += 1 + values;
    }
    if arches > 1 {
        return compiler("more than one -arch");
    }
    if let (Some(_), Some(option)) = (lto, llvm_lto_only) {
        return compiler(&format!("`{option}` is for LLVM's link-time optimization"));
    }
    if sources.is_empty() {
        return match lto {
            Some(lto) if !compile => {
                Plan::LinkObjects { link: args.to_vec(), output: output.unwrap_or_else(|| "a.out".to_string()), debug, lto }
            }
            None if !compile && !lto_asked && cfg!(target_os = "macos") => Plan::Objects,
            _ => compiler(if compile { "no source" } else { "a link of objects alone" }),
        };
    }
    if output.as_deref() == Some("-") {
        return compiler("an output on stdout");
    }
    if compile && output.is_some() && sources.len() > 1 {
        return compiler("-o with several sources");
    }
    // In a link, the linker's; in a compilation, the compiler says what it is.
    if let (true, Some(arg)) = (compile, stray) {
        return compiler(&format!("{arg}: neither a source nor the value of an option"));
    }
    if let (true, Some(option)) = (sources.len() > 1, one_file) {
        return compiler(&format!("`{option}` names one file for several sources"));
    }
    // Its entries name the command that compiles each source.
    if let (false, Some(option)) = (compile && sources.len() == 1, database) {
        return compiler(&format!("`{option}` with several sources or a link"));
    }
    if let (false, Some(option)) = (compile, next_to_object) {
        return compiler(&format!("`{option}` writes files next to the objects"));
    }

    // The options of each compilation: all but the inputs, the output, the
    // dependency file and the linker's.
    let mut options = Vec::with_capacity(args.len());
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        let values = if arg.starts_with('-') { values_of(arg) } else { 0 };
        let all = &args[i..(i + 1 + values).min(args.len())];
        i += all.len();
        // (A compilation keeps the linker's options, of which the compiler
        // says it does not use them, as with the whole command.)
        let skipped = !arg.starts_with('-')
            || matches!(arg, "-c" | "-o" | "--output")
            || is_dependency_option(arg)
            || (!compile && is_link_only(arg))
            || (lto_asked && lto_option(arg).is_some());
        if !skipped && language_of(arg, all.get(1).map(String::as_str)).is_none() {
            options.extend(all.iter().cloned());
        }
    }
    let objects: Vec<String> = sources
        .iter()
        .enumerate()
        .map(|(n, &(at, _))| match (compile, &output) {
            (true, Some(o)) => o.clone(),
            (true, None) => format!("{}.o", stem(&args[at])),
            (false, _) => scratch.join(format!("{n}-{}.o", stem(&args[at]))).display().to_string(),
        })
        .collect();
    // (The compiler writes one after the other.)
    if let Some(object) = objects.iter().enumerate().find_map(|(n, o)| objects[..n].contains(o).then_some(o)) {
        return compiler(&format!("several sources write {object}"));
    }
    // The dependency file and target of each source: those of the compiler.
    let dep_of = |n: usize, at: usize| -> (String, Vec<(&str, String)>) {
        let file = match (dep_file, &output) {
            (Some(file), _) => file.to_string(),
            (None, Some(o)) => replace_extension(o, "d"),
            (None, None) => format!("{}.d", stem(&args[at])),
        };
        let targets = if dep_targets.is_empty() {
            let target = match &output {
                Some(o) => o.clone(),
                None if compile => objects[n].clone(),
                None => format!("{}.o", stem(&args[at])),
            };
            vec![("-MQ", target)]
        } else {
            dep_targets.iter().map(|&(flag, t)| (flag, t.to_string())).collect()
        };
        (file, targets)
    };
    let dep_files: Vec<String> = sources.iter().enumerate().map(|(n, &(at, _))| dep_of(n, at).0).collect();
    let units = sources
        .iter()
        .enumerate()
        .map(|(n, &(at, x))| {
            let source = args[at].clone();
            let mut args = options.clone();
            if let Some(kind) = deps {
                let (mut file, targets) = dep_of(n, at);
                // Another source writes it after this one.
                if dep_files[n + 1..].contains(&file) {
                    file = scratch.join(format!("{n}.d")).display().to_string();
                }
                args.push(kind.to_string());
                if dep_phony {
                    args.push("-MP".into());
                }
                args.extend(["-MF".to_string(), file]);
                for (flag, target) in targets {
                    args.extend([flag.to_string(), target]);
                }
            }
            args.push("-c".into());
            if let Some(x) = x {
                args.extend(["-x".to_string(), x.to_string()]);
            }
            args.extend([source.clone(), "-o".into(), objects[n].clone()]);
            Unit { source, args, lto }
        })
        .collect::<Vec<_>>();
    if compile {
        return Plan::Compile(units);
    }
    // The objects take the places of their sources.
    let mut at_source = sources.iter().map(|&(at, _)| at).zip(&objects).peekable();
    let mut link = Vec::with_capacity(args.len());
    let mut i = 0;
    while i < args.len() {
        let (at, arg) = (i, args[i].as_str());
        let values = if arg.starts_with('-') { values_of(arg) } else { 0 };
        let all = &args[i..(i + 1 + values).min(args.len())];
        i += all.len();
        if language_of(arg, all.get(1).map(String::as_str)).is_some() || is_dependency_option(arg) || is_compile_only(arg) {
            continue;
        }
        match at_source.peek() {
            Some(&(source, object)) if source == at => {
                link.push(object.clone());
                at_source.next();
            }
            _ => link.extend(all.iter().cloned()),
        }
    }
    let output = output.unwrap_or_else(|| "a.out".to_string());
    Plan::Link { units, link, output, debug, lto }
}

// ------------------------------------------------------------ response files

/// The arguments with each `@file` replaced by what the file holds, as Clang
/// reads it on Unix: words apart from spaces and new lines, `\` before a
/// character that is taken as it is, and quotes, after a byte order mark if
/// there is one. A file named in such a file is relative to the current
/// directory, as for Clang, not to the file that names it. An `@file` that
/// cannot be read stays.
pub(super) fn expand_response_files(args: &[String], cwd: &Path) -> Result<Vec<String>, String> {
    fn expand(args: &[String], cwd: &Path, depth: usize, out: &mut Vec<String>) -> Result<(), String> {
        for arg in args {
            let Some(name) = arg.strip_prefix('@').filter(|n| !n.is_empty()) else {
                out.push(arg.clone());
                continue;
            };
            let Ok(text) = std::fs::read_to_string(cwd.join(name)) else {
                out.push(arg.clone());
                continue;
            };
            if depth >= 32 {
                return Err(format!("{name}: response files in each other"));
            }
            let inner = tokenize(text.strip_prefix('\u{feff}').unwrap_or(&text));
            expand(&inner, cwd, depth + 1, out)?;
        }
        Ok(())
    }
    let mut out = Vec::with_capacity(args.len());
    if !args.iter().any(|a| a.starts_with('@')) {
        return Ok(args.to_vec());
    }
    expand(args, cwd, 0, &mut out)?;
    Ok(out)
}

/// The text of a response file with `args`, which [`tokenize`], Clang and GCC
/// read back.
fn quote(args: &[String]) -> String {
    args.iter().map(|a| format!("\"{}\"\n", a.replace('\\', "\\\\").replace('"', "\\\""))).collect()
}

/// The words of a response file, as LLVM's `TokenizeGNUCommandLine` splits them.
fn tokenize(text: &str) -> Vec<String> {
    let (mut words, mut word, mut started) = (Vec::new(), String::new(), false);
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' if chars.peek().is_some() => {
                word.extend(chars.next());
                started = true;
            }
            '"' | '\'' => {
                while let Some(q) = chars.next() {
                    if q == c {
                        break;
                    }
                    match q {
                        '\\' if chars.peek().is_some() => word.extend(chars.next()),
                        q => word.push(q),
                    }
                }
                started = true;
            }
            ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c' => {
                // (LLVM drops an empty word, `""` included.)
                if started && !word.is_empty() {
                    words.push(std::mem::take(&mut word));
                }
                started = false;
            }
            c => {
                word.push(c);
                started = true;
            }
        }
    }
    if !word.is_empty() {
        words.push(word);
    }
    words
}

// ------------------------------------------------------------------- running

/// How this process starts the alias of the compiler, which compiles one
/// source through the object cache.
pub(super) struct Launch<'a> {
    pub(super) command: &'a (dyn Fn(&[String]) -> Command + Sync),
    pub(super) compiler: &'a Path,
    /// The variable that tells a `forge cc` the compiler runs (a script that
    /// runs `forge cc`) that it runs under this one: it takes another.
    pub(super) under: &'a str,
    pub(super) lang: Lang,
    pub(super) explain: bool,
    /// Forge compiles sources: the driver of the compiler resolves Clang's
    /// own commands for them ([`Resolved`]).
    pub(super) resolve: bool,
    pub(super) batch: Option<(&'a super::Settings, &'a Path)>,
    /// The store of Forge's link-time optimization for `-flto`, or why the
    /// compiler's own runs instead.
    pub(super) lto: Result<PathBuf, String>,
}

impl Launch<'_> {
    pub(super) fn say(&self, what: &str) {
        if self.explain {
            eprintln!("{}: {what}", self.lang.command());
        }
    }

    pub(super) fn explaining(&self) -> bool {
        self.explain
    }

    /// The compiler itself, for the link and Clang's own commands.
    pub(super) fn compiler(&self) -> Command {
        let mut cmd = Command::new(self.compiler);
        cmd.env(self.under, self.compiler);
        cmd
    }

    /// The compiler's command `args`, a link. Objects that came in a response
    /// file can be too many for the arguments of a process: they go in another
    /// one, in `scratch`.
    pub(super) fn linking(&self, args: &[String], scratch: &Path) -> Command {
        const LONG: usize = 128 << 10;
        let mut cmd = self.compiler();
        let file = scratch.join("link.rsp");
        if args.iter().map(|a| a.len() + 1).sum::<usize>() > LONG && std::fs::write(&file, quote(args)).is_ok() {
            cmd.arg(format!("@{}", file.display()));
        } else {
            cmd.args(args);
        }
        cmd
    }

    pub(super) fn compiler_path(&self) -> &Path {
        self.compiler
    }

    /// The alias, which compiles `unit`.
    fn unit(&self, unit: &Unit) -> Command {
        let mut cmd = (self.command)(&unit.args);
        if let Some(lto) = unit.lto {
            cmd.env(super::LTO, lto.name());
        }
        cmd
    }

    /// Compile one unit here when possible, or become the alias.
    fn exec(&self, unit: &Unit) -> i32 {
        let mut cmd = self.unit(unit);
        #[cfg(target_os = "linux")]
        if unit.lto.is_none() && let Some(result) = self.in_process(&unit.args) {
            match result {
                Ok(status) => return status.into(),
                // Preserve native-cache fallback, including its original
                // environment. An expired backend dies with this exec.
                Err(crate::native_objects::Fallback::NativeCache) => {
                    cmd.env(super::SKIP, "1");
                }
                Err(crate::native_objects::Fallback::Uncached) => {
                    cmd = self.compiler();
                    cmd.args(&unit.args);
                }
            }
        }
        let error = cmd.exec();
        eprintln!("forge: cannot run {}: {error}", self.compiler.display());
        127
    }

    #[cfg(target_os = "linux")]
    fn standalone(&self) -> bool {
        use crate::native_objects as native;

        let nested = [
            super::MODE, super::FRONTEND, super::EXPLAIN, native::STORE,
            super::SKIP, super::LTO, "__FORGE_SESSION", "OUT_DIR",
        ];
        self.resolve
            && !nested.iter().any(|name| std::env::var_os(name).is_some())
            && !std::env::vars_os().any(|(name, _)| name.as_encoded_bytes().starts_with(super::UNDER.as_bytes()))
            && std::env::current_exe().is_ok_and(|exe| crate::native_cache::is_compiler(self.compiler, &exe))
    }

    /// A single, standalone translation unit needs no second copy of this
    /// process. Nested wrappers and build scripts keep their alias protocol.
    #[cfg(target_os = "linux")]
    fn in_process(&self, args: &[String]) -> Option<Result<u8, crate::native_objects::Fallback>> {
        use super::{CLI_DRIVER, CLI_EXPLAIN, Job};
        use crate::native_objects as native;
        use std::ffi::OsString;

        let (settings, root) = self.batch?;
        if !self.standalone() {
            return None;
        }
        let driver = self.compiler.file_name()?;
        let args: Vec<OsString> = args.iter().map(Into::into).collect();
        CLI_DRIVER.set((self.under.to_owned(), self.compiler.to_owned())).ok()?;
        CLI_EXPLAIN.store(self.explain, std::sync::atomic::Ordering::Relaxed);
        Some(native::try_forge(self.compiler, driver, root, || {
            Job::prepare(self.compiler, driver, &args, settings, false)
        }))
    }

    /// Becomes the compiler's command `args`, as it is.
    fn exec_compiler(&self, args: &[String]) -> i32 {
        // (Nothing more to explain: the cache does not take it either.)
        let mut command = (self.command)(args);
        #[cfg(target_os = "linux")]
        if !args.iter().any(|a| a == "-c" || a.starts_with('@') || a.starts_with("-flto"))
            && self.standalone()
        {
            // A plain link cannot be an object-cache request.
            command = self.compiler();
            command.args(args);
        }
        let error = command.env_remove(super::EXPLAIN).exec();
        eprintln!("forge: cannot run {}: {error}", self.compiler.display());
        127
    }
}

/// `forge cc <args>`: `args` as the user gave them, before the expansion of the
/// response files.
pub(super) fn run(launch: &Launch<'_>, args: &[String]) -> i32 {
    let cwd = std::env::current_dir().unwrap_or_default();
    let expanded = match expand_response_files(args, &cwd) {
        Ok(expanded) => expanded,
        Err(why) => {
            launch.say(&format!("the compiler's command ({why})"));
            return launch.exec_compiler(args);
        }
    };
    let Ok(scratch) = crate::private_tmp::PrivateDir::new("cc") else {
        launch.say("the compiler's command (no temporary directory)");
        return launch.exec_compiler(args);
    };
    let plan = plan(&expanded, scratch.path());
    if let (Some(_), Err(why)) = (plan.lto(), &launch.lto) {
        launch.say(&format!("the compiler's command (-flto, and {why})"));
        drop(scratch);
        return launch.exec_compiler(args);
    }
    match plan {
        Plan::Objects => {
            let interrupts = Interrupts::catch();
            let result = link_plan::plain(launch, &expanded);
            if result.is_some() || ended() {
                return interrupts.end(scratch, result.unwrap_or(1));
            }
            drop(interrupts);
            drop(scratch);
            launch.say("the compiler's command (a link of objects alone)");
            launch.exec_compiler(args)
        }
        Plan::Compiler(why) => {
            launch.say(&format!("the compiler's command ({why})"));
            drop(scratch);
            launch.exec_compiler(args)
        }
        Plan::Compile(units) if units.len() == 1 => {
            drop(scratch);
            #[cfg(target_os = "macos")]
            if units[0].lto.is_none()
                && let Some(status) = super::apple::in_process(launch, &units[0].args)
            {
                return status;
            }
            launch.exec(&units[0])
        }
        Plan::Compile(units) => {
            launch.say(&format!("{} sources, {}", units.len(), side_by_side(units.len())));
            let interrupts = Interrupts::catch();
            let status = compile_all(launch, &units, scratch.path());
            interrupts.end(scratch, status)
        }
        Plan::Link { units, link, output, debug, lto } => {
            let n = units.len();
            let by = if lto.is_some() { "Forge's link-time optimization".to_string() } else { launch.compiler.display().to_string() };
            launch.say(&format!("{n} source{}, {}, then linked by {by}", if n == 1 { "" } else { "s" }, side_by_side(n)));
            let interrupts = Interrupts::catch();
            let status = link_all(launch, &units, &link, &output, debug, lto, scratch.path());
            interrupts.end(scratch, status)
        }
        Plan::LinkObjects { link, output, debug, lto } => {
            launch.say(&format!("a link of objects alone with -flto={}: Forge's link-time optimization", lto.name()));
            let interrupts = Interrupts::catch();
            let status = lto_link(launch, &link, &output, debug, Some(args), scratch.path());
            interrupts.end(scratch, status)
        }
    }
}

impl Plan {
    /// The link-time optimization the command asks for.
    fn lto(&self) -> Option<Lto> {
        match self {
            Plan::Compiler(_) | Plan::Objects => None,
            Plan::Compile(units) => units.iter().find_map(|u| u.lto),
            Plan::Link { lto, .. } => *lto,
            Plan::LinkObjects { lto, .. } => Some(*lto),
        }
    }
}

/// Compiles the sources, then links their objects with the other inputs.
fn link_all(launch: &Launch<'_>, units: &[Unit], link: &[String], output: &str, debug: bool, lto: Option<Lto>, scratch: &Path) -> i32 {
    let status = compile_all(launch, units, scratch);
    if status != 0 || Interrupts::ended() {
        return status;
    }
    if lto.is_some() {
        return lto_link(launch, link, output, debug, None, scratch);
    }
    if !debug && let Some(status) = link_plan::plain(launch, link) {
        return status;
    }
    if ended() {
        return 1;
    }
    let status = run_status(launch.linking(link, scratch).stdin(Stdio::inherit()));
    if status != 0 || !debug || !links_for_darwin(link) || Interrupts::ended() {
        return status;
    }
    dsym(launch, output)
}

/// The compiler keeps the debug information of a link of sources, whose
/// objects it removes, in a `.dSYM` next to the program.
fn dsym(launch: &Launch<'_>, output: &str) -> i32 {
    let dsymutil = dsymutil_of(launch.compiler);
    run_status(Command::new(dsymutil).arg("-o").arg(format!("{output}.dSYM")).arg(output))
}

/// The link of `-flto`: by Forge's link-time optimization if it can, or of the
/// objects as they are, or by the compiler's own for its LLVM bitcode.
/// `given`: the command as the user gave it, with its response files, or `None`
/// if it has sources, whose objects go with the scratch directory.
fn lto_link(launch: &Launch<'_>, link: &[String], output: &str, debug: bool, given: Option<&[String]>, scratch: &Path) -> i32 {
    use super::lto::Outcome;
    let outcome = match &launch.lto {
        Ok(store) => super::lto::link(launch, store, link, output, scratch),
        Err(why) => Outcome::Compiler(why.clone()),
    };
    if Interrupts::ended() {
        return 1;
    }
    let native = |args: &[String]| run_status(launch.linking(args, scratch).stdin(Stdio::inherit()));
    let sources = given.is_none();
    let (status, debug) = match outcome {
        Outcome::Linked { debug: merged } => (0, debug || merged),
        Outcome::Native(why) => {
            launch.say(&format!("link-time optimization: {why}: the objects are linked as they are"));
            (native(&given.map_or_else(|| without_lto(link), |args| without_lto_in_files(args, link))), debug && sources)
        }
        Outcome::Compiler(why) => {
            launch.say(&format!("link-time optimization: {why}: the compiler's own"));
            (native(given.unwrap_or(link)), debug && sources)
        }
    };
    // The debug information of an object that goes with the scratch
    // directory: Forge's, or those of the sources.
    if status != 0 || !debug || !links_for_darwin(link) || Interrupts::ended() {
        return status;
    }
    dsym(launch, output)
}

// --------------------------------------------------------------- interrupts

/// The signal that ends the command while the objects are in the scratch
/// directory ([`Interrupts`]).
static ENDED_BY: AtomicI32 = AtomicI32::new(0);
/// The next one is this process's own, which it passed on to its group.
static ECHO: AtomicBool = AtomicBool::new(false);
const ENDING: [libc::c_int; 3] = [libc::SIGINT, libc::SIGTERM, libc::SIGHUP];

/// Whether a signal ends the command: nothing more starts.
pub(super) fn ended() -> bool {
    Interrupts::ended()
}

/// While it lives, a signal that ends the command (SIGINT, SIGTERM, SIGHUP)
/// lets the processes of the sources and of the link end: they have it from
/// the terminal or the build tool, or from this process when it leads its
/// group. Then the scratch directory goes, and the signal ends this process
/// ([`Interrupts::end`]). A second one ends it at once.
struct Interrupts {
    previous: [libc::sighandler_t; 3],
}

impl Interrupts {
    fn catch() -> Interrupts {
        extern "C" fn on_signal(signal: libc::c_int) {
            if ECHO.swap(false, Ordering::SeqCst) {
                return;
            }
            if ENDED_BY.compare_exchange(0, signal, Ordering::SeqCst, Ordering::SeqCst).is_err() {
                // SAFETY: `signal` and `raise` are async-signal-safe.
                unsafe {
                    libc::signal(signal, libc::SIG_DFL);
                    libc::raise(signal);
                }
                return;
            }
            // SAFETY: `getpgrp`, `getpid` and `kill` are async-signal-safe;
            // the group is this process's own, and its children's.
            unsafe {
                if libc::getpgrp() == libc::getpid() {
                    ECHO.store(true, Ordering::SeqCst);
                    libc::kill(0, signal);
                }
            }
        }
        let handler = on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
        let previous = ENDING.map(|signal| {
            // SAFETY: the handler only touches atomics and calls
            // async-signal-safe functions. A signal that was ignored (`nohup`,
            // a job in the background) stays so.
            unsafe {
                let previous = libc::signal(signal, handler);
                if previous == libc::SIG_IGN {
                    libc::signal(signal, libc::SIG_IGN);
                }
                previous
            }
        });
        Interrupts { previous }
    }

    /// Whether a signal ends the command: nothing more starts.
    fn ended() -> bool {
        ENDED_BY.load(Ordering::SeqCst) != 0
    }

    /// `status`, once the scratch directory is gone, or the end of this
    /// process by the signal that ended the command.
    fn end(self, scratch: crate::private_tmp::PrivateDir, status: i32) -> i32 {
        drop(scratch);
        drop(self);
        let signal = ENDED_BY.load(Ordering::SeqCst);
        if signal == 0 {
            return status;
        }
        let _ = std::io::stderr().flush();
        // SAFETY: the default action, then the signal to this process.
        unsafe {
            libc::signal(signal, libc::SIG_DFL);
            libc::raise(signal);
        }
        128 + signal
    }
}

impl Drop for Interrupts {
    fn drop(&mut self) {
        for (signal, previous) in ENDING.into_iter().zip(self.previous) {
            // SAFETY: puts back what was there.
            unsafe { libc::signal(signal, previous) };
        }
    }
}

fn side_by_side(units: usize) -> String {
    let jobs = jobs(units);
    if jobs == 1 { "one at a time".to_string() } else { format!("{jobs} at a time") }
}

fn jobs(units: usize) -> usize {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let limit = std::env::var("FORGE_JOBS").ok().and_then(|v| v.parse::<usize>().ok()).filter(|n| *n > 0);
    limit.unwrap_or(cores).min(cores).min(units).max(1)
}

/// The exit status of a command, as a shell says it.
fn code(status: std::process::ExitStatus) -> i32 {
    status.code().unwrap_or_else(|| 128 + status.signal().unwrap_or(1))
}

fn run_status(cmd: &mut Command) -> i32 {
    match cmd.status() {
        Ok(status) => code(status),
        Err(e) => {
            eprintln!("forge: cannot run {}: {e}", cmd.get_program().display());
            127
        }
    }
}

/// Compiles each unit in a process of its own, as many at a time as there are
/// processors, and writes what they said in their order. The status of the
/// first that failed.
///
/// Meanwhile, the driver of the compiler resolves Clang's own commands of the
/// sources with the same options, once for all ([`Resolved`]). A process that
/// finds the command of its source when it runs Clang skips the driver; the
/// others do not wait for it.
fn compile_all(launch: &Launch<'_>, units: &[Unit], scratch: &Path) -> i32 {
    if let [unit] = units {
        return run_status(launch.unit(unit).stdin(Stdio::null()));
    }
    let mut groups = if launch.resolve { groups(units) } else { Vec::new() };
    let mut completed: Vec<Option<Output>> = (0..units.len()).map(|_| None).collect();
    for (options, members) in &mut groups {
        if !ended() && batch::compile(launch, units, options, members, scratch, &mut completed).is_some() {
            // Diagnostics, errors and unsupported IR take the original alias
            // path in isolation, including its own driver and cache decisions.
            members.clear();
        }
    }
    groups.retain(|(_, members)| !members.is_empty());
    let mut resolved = vec![false; units.len()];
    for (n, _) in groups.iter().flat_map(|(_, members)| members) {
        resolved[*n] = true;
    }
    let (resolving, said): (Vec<_>, Vec<_>) = groups
        .iter()
        .enumerate()
        .filter_map(|(g, (options, members))| Resolving::start(launch, options, members, scratch, g))
        .unzip();
    let pending = completed.iter().filter(|o| o.is_none()).count();
    let outputs: Vec<_> = completed.into_iter().map(|o| Mutex::new(o.map(Ok))).collect();
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for (resolving, said) in resolving.iter().zip(said) {
            s.spawn(move || resolving.finish(said, launch.compiler, scratch));
        }
        let work = || {
            while !Interrupts::ended() {
                let n = next.fetch_add(1, Ordering::Relaxed);
                let Some(unit) = units.get(n) else { break };
                if outputs[n].lock().unwrap_or_else(|e| e.into_inner()).is_some() { continue; }
                let mut cmd = launch.unit(unit);
                if resolved[n] {
                    cmd.env(super::FRONTEND, resolved_file(scratch, n));
                }
                let out = cmd.stdin(Stdio::null()).output();
                *outputs[n].lock().unwrap_or_else(|e| e.into_inner()) = Some(out);
            }
        };
        let workers: Vec<_> = (0..jobs(pending).min(pending)).map(|_| s.spawn(work)).collect();
        for worker in workers {
            let _ = worker.join();
        }
        for resolving in &resolving {
            resolving.stop();
        }
    });
    let mut status = 0;
    for out in outputs {
        let out = out.into_inner().unwrap_or_else(|e| e.into_inner());
        let this = match out {
            Some(Ok(out)) => {
                let _ = std::io::stdout().write_all(&out.stdout);
                let _ = std::io::stderr().write_all(&out.stderr);
                code(out.status)
            }
            Some(Err(e)) => {
                eprintln!("forge: cannot run {}: {e}", launch.compiler.display());
                127
            }
            None => 127,
        };
        if status == 0 {
            status = this;
        }
    }
    status
}

// ----------------------------------------------------- Clang's own commands

/// Clang's own command (`-cc1`) for the LLVM IR of one source of a command of
/// several, as the driver of the C compiler writes it for all of them at once
/// (`-###`). The process of the source runs it in the place of the driver,
/// which resolves the same command for that source alone: the toolchain,
/// the SDK, the target and the paths of the headers. The LLVM IR is the same.
///
/// In the file, each field ends with a NUL: where the command names the
/// dependency file, how many fields say what it is for (the compiler, its
/// options for the LLVM IR, the source), those fields, then the command.
pub(super) struct Resolved<'a> {
    deps: usize,
    key: &'a [&'a [u8]],
    argv: &'a [&'a [u8]],
}

impl<'a> Resolved<'a> {
    pub(super) fn parse(fields: &'a [&'a [u8]]) -> Option<Resolved<'a>> {
        let number = |field: &[u8]| std::str::from_utf8(field).ok()?.parse::<usize>().ok();
        let (deps, keys) = (number(fields.first()?)?, number(fields.get(1)?)?);
        let key = fields.get(2..2 + keys)?;
        let argv = fields.get(2 + keys..)?;
        (deps > 0 && deps < argv.len()).then_some(Resolved { deps, key, argv })
    }

    /// Whether it is for the compiler, the options and the source of `own`.
    pub(super) fn is_for<'b>(&self, own: impl Iterator<Item = &'b str>) -> bool {
        self.key.iter().copied().eq(own.map(str::as_bytes))
    }

    /// The command, which writes the dependency file `deps`.
    pub(super) fn command(&self, deps: &Path) -> Vec<std::ffi::OsString> {
        use std::os::unix::ffi::OsStrExt as _;
        let mut argv: Vec<_> = self.argv.iter().map(|a| OsStr::from_bytes(a).to_os_string()).collect();
        argv[self.deps] = deps.as_os_str().to_os_string();
        argv
    }
}

/// Options for the LLVM IR, and the units that have them: their numbers and
/// their sources.
type Group = (Vec<String>, Vec<(usize, String)>);

/// The units with the same options for the LLVM IR, by their numbers: those
/// the driver of the C compiler can resolve at once.
fn groups(units: &[Unit]) -> Vec<Group> {
    let mut groups: Vec<Group> = Vec::new();
    for (n, unit) in units.iter().enumerate() {
        let args: Vec<std::ffi::OsString> = unit.args.iter().map(Into::into).collect();
        let Some(c) = super::super::parse(&args) else { continue };
        if c.plain_asm {
            continue;
        }
        let options: Vec<String> = c.options.into_iter().filter(|a| a != super::NOEXECSTACK).collect();
        match groups.iter_mut().find(|(o, _)| *o == options) {
            Some((_, members)) => members.push((n, c.source)),
            None => groups.push((options, vec![(n, c.source)])),
        }
    }
    groups.retain(|(_, members)| members.len() > 1);
    groups
}

/// The file of [`Resolved`] for the unit `n`.
fn resolved_file(scratch: &Path, n: usize) -> PathBuf {
    scratch.join(format!("{n}.cc1"))
}

/// The driver of the compiler writing Clang's command of each source of a
/// group, for [`resolved_file`].
struct Resolving<'a> {
    options: &'a [String],
    members: &'a [(usize, String)],
    /// The dependency file the driver is given, which [`Resolved`] replaces.
    placeholder: String,
    child: Mutex<Child>,
}

impl<'a> Resolving<'a> {
    fn start(launch: &Launch<'_>, options: &'a [String], members: &'a [(usize, String)], scratch: &Path, group: usize) -> Option<(Self, ChildStderr)> {
        let placeholder = scratch.join(format!("deps-{group}")).into_os_string().into_string().ok()?;
        let mut child = launch
            .compiler()
            .arg("-###")
            .args(options)
            .args(members.iter().map(|(_, source)| source))
            .args(["-S", "-emit-llvm", "-Xclang", "-disable-llvm-passes", "-MD", "-MT", super::DEPS_TARGET, "-MF", &placeholder])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .ok()?;
        let said = child.stderr.take()?;
        Some((Resolving { options, members, placeholder, child: Mutex::new(child) }, said))
    }

    /// Writes the files, unless the driver says anything else than these
    /// commands, such as a warning, which Clang's own command would not repeat.
    fn finish(&self, mut said: ChildStderr, compiler: &Path, scratch: &Path) {
        use std::io::Read as _;
        use std::os::unix::ffi::OsStrExt as _;
        let mut text = String::new();
        let read = said.read_to_string(&mut text).is_ok();
        let status = self.child.lock().unwrap_or_else(|e| e.into_inner()).wait();
        if !read || !status.is_ok_and(|s| s.success()) {
            return;
        }
        let Some(commands) = frontends(&text).filter(|c| c.len() == self.members.len()) else { return };
        for ((n, source), mut argv) in self.members.iter().zip(commands) {
            let Some(deps) = rewrite(&mut argv, source, &self.placeholder) else { return };
            let key = [compiler.as_os_str().as_bytes()].into_iter().chain(self.options.iter().map(|o| o.as_bytes())).chain([source.as_bytes()]);
            let mut text = format!("{deps}\0{}\0", self.options.len() + 2).into_bytes();
            for field in key.chain(argv.iter().map(|a| a.as_bytes())) {
                text.extend_from_slice(field);
                text.push(0);
            }
            let file = resolved_file(scratch, *n);
            let part = file.with_extension("part");
            if std::fs::write(&part, text).is_err() || std::fs::rename(&part, &file).is_err() {
                return;
            }
        }
    }

    /// The sources are compiled: the commands are not needed anymore.
    fn stop(&self) {
        let _ = self.child.lock().unwrap_or_else(|e| e.into_inner()).kill();
    }
}

/// The commands of Clang's frontend in what `-###` says, if it says nothing
/// else than its version and configuration.
pub(super) fn frontends(said: &str) -> Option<Vec<Vec<String>>> {
    const ABOUT: [&str; 7] = [
        "Target: ",
        "Thread model: ",
        "InstalledDir: ",
        "Build config: ",
        "Configuration file: ",
        "System configuration file directory: ",
        "User configuration file directory: ",
    ];
    let mut commands = Vec::new();
    for (i, line) in said.lines().enumerate() {
        if line.starts_with(" \"") {
            let argv = quoted(line)?;
            if argv.get(1).map(String::as_str) != Some("-cc1") {
                return None;
            }
            commands.push(argv);
        } else if !(i == 0 && line.contains(" version ") || line == " (in-process)" || ABOUT.iter().any(|a| line.starts_with(a))) {
            return None;
        }
    }
    Some(commands)
}

/// The arguments of a line of `-###`: each between double quotes, with a
/// backslash before `"`, `\` and `$`.
pub(super) fn quoted(line: &str) -> Option<Vec<String>> {
    let mut argv = Vec::new();
    let mut chars = line.chars();
    loop {
        match chars.next() {
            None => return Some(argv),
            Some(' ') => {}
            Some('"') => {
                let mut arg = String::new();
                loop {
                    match chars.next()? {
                        '"' => break,
                        '\\' => arg.push(chars.next()?),
                        c => arg.push(c),
                    }
                }
                argv.push(arg);
            }
            Some(_) => return None,
        }
    }
}

/// Clang's command for `source` writes the LLVM IR on its output, and names
/// the dependency file where [`Resolved::deps`] says. `None` for a command
/// that is not for `source`, or whose output or dependency file is not where
/// it is expected.
fn rewrite(argv: &mut [String], source: &str, placeholder: &str) -> Option<usize> {
    if argv.last().map(String::as_str) != Some(source) {
        return None;
    }
    let only = |name: &str| {
        let mut at = argv.iter().enumerate().filter(|(_, a)| *a == name).map(|(i, _)| i + 1);
        at.next().filter(|_| at.next().is_none())
    };
    let (output, deps) = (only("-o")?, only("-dependency-file")?);
    if argv.get(deps).map(String::as_str) != Some(placeholder) || argv.iter().filter(|a| *a == placeholder).count() != 1 {
        return None;
    }
    *argv.get_mut(output)? = "-".to_string();
    Some(deps)
}

/// Whether the link makes a program for macOS, whose debug information stays
/// in the objects.
pub(super) fn links_for_darwin(link: &[String]) -> bool {
    let mut target = None;
    let mut args = link.iter();
    while let Some(arg) = args.next() {
        if arg == "-target" {
            target = args.next().map(String::as_str);
        } else if let Some(t) = arg.strip_prefix("--target=") {
            target = Some(t);
        }
    }
    match target {
        Some(t) => t.contains("-apple-"),
        None => cfg!(target_os = "macos"),
    }
}

/// The `dsymutil` next to the compiler, or the one on `PATH`.
fn dsymutil_of(compiler: &Path) -> PathBuf {
    let real = compiler.canonicalize().unwrap_or_else(|_| compiler.to_owned());
    let beside = real.parent().map(|dir| dir.join("dsymutil")).filter(|p| p.is_file());
    beside.unwrap_or_else(|| PathBuf::from("dsymutil"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(args: &[&str]) -> Vec<String> {
        args.iter().map(|s| s.to_string()).collect()
    }

    fn plan_of(args: &[&str]) -> Plan {
        plan(&strings(args), Path::new("/scratch"))
    }

    fn units(plan: &Plan) -> Vec<Vec<String>> {
        match plan {
            Plan::Compile(units) | Plan::Link { units, .. } => units.iter().map(|u| u.args.clone()).collect(),
            Plan::Compiler(why) => panic!("the compiler's: {why}"),
            Plan::LinkObjects { .. } | Plan::Objects => Vec::new(),
        }
    }

    #[test]
    fn probes_and_other_stages_are_the_compiler_s() {
        for args in [
            &["--version"][..], &["-v"], &["-V"], &["-dumpmachine"], &["-dumpversion"], &["-print-search-dirs"],
            &["-print-file-name=libc.a"], &["--print-prog-name=ld"], &["-###", "-c", "a.c"], &["-E", "a.c"],
            &["-dM", "-E", "-x", "c", "/dev/null"], &["-S", "-O2", "a.c"], &["-fsyntax-only", "a.c"], &["-M", "a.c"],
            &["-MM", "a.c"], &["-x", "c++-header", "h.hpp", "-o", "h.pch"], &["-c", "common.hpp", "-o", "common.pch"],
            &["-xc-header", "h.h"], &["-c"], &["-flto", "-c"], &["-flto", "-S", "a.c"],
            &["-c", "-o", "x.o", "a.c", "b.c"], &["-arch", "x86_64", "-arch", "arm64", "a.c"], &["-x", "c", "-", "-o", "app"],
            &["a.c", "-o", "-"], &["-gsplit-dwarf", "a.c", "b.c"], &["--coverage", "a.c"], &["-save-temps", "a.c"],
            &["-c", "a.c", "-o"], &["-fmodules", "-c", "a.m"], &["-c", "@missing.rsp"], &["-c", "a.c", "-oa.o"],
            &["-MMD", "-MFa.d", "-c", "a.c"], &["-MD", "-MG", "-c", "a.c"], &["--language", "c", "a.txt", "-c"],
            &["-c", "a.c", "--output=a.o"],
        ] {
            assert!(matches!(plan_of(args), Plan::Compiler(_)), "{args:?}");
        }
        let objects = plan_of(&["a.o", "b.o", "-o", "app"]);
        assert_eq!(matches!(objects, Plan::Objects), cfg!(target_os = "macos"));
        // Writing beside a real object is the cache's business.
        assert!(matches!(plan_of(&["--coverage", "-c", "a.c"]), Plan::Compile(_)));
        assert!(matches!(plan_of(&["-fno-lto", "-c", "a.c"]), Plan::Compile(_)));
        assert_eq!(units(&plan_of(&["-undef", "-objcmt-x", "-c", "a.c"])), [strings(&["-undef", "-objcmt-x", "-c", "a.c", "-o", "a.o"])]);
    }

    #[test]
    fn each_source_has_its_object() {
        let plan = plan_of(&["-O2", "-c", "a.c", "-Iinc", "sub/b.cpp", "-DX=1", "-o"]);
        assert!(matches!(plan, Plan::Compiler(_)));
        let plan = plan_of(&["-O2", "-c", "a.c", "-I", "inc", "sub/b.cpp", "-DX=1"]);
        assert_eq!(
            units(&plan),
            [
                strings(&["-O2", "-I", "inc", "-DX=1", "-c", "a.c", "-o", "a.o"]),
                strings(&["-O2", "-I", "inc", "-DX=1", "-c", "sub/b.cpp", "-o", "b.o"]),
            ]
        );
        assert_eq!(units(&plan_of(&["-c", "x.y.c", "-o", "out/x.o"])), [strings(&["-c", "x.y.c", "-o", "out/x.o"])]);
        assert_eq!(units(&plan_of(&["-c", "x.y.c"])), [strings(&["-c", "x.y.c", "-o", "x.y.o"])]);
        // `-x` is for the files after it, until `-x none`.
        let plan = plan_of(&["-c", "-x", "c++", "a.txt", "b.inc", "-x", "none", "c.c", "-xc", "d.cl"]);
        let sources: Vec<String> = units(&plan).iter().map(|u| u[u.len() - 3..].join(" ")).collect();
        assert_eq!(sources, ["a.txt -o a.o", "b.inc -o b.o", "c.c -o c.o", "d.cl -o d.o"]);
        assert_eq!(units(&plan)[0], strings(&["-c", "-x", "c++", "a.txt", "-o", "a.o"]));
        assert_eq!(units(&plan)[2], strings(&["-c", "c.c", "-o", "c.o"]));
    }

    #[test]
    fn dependency_files_have_the_compiler_s_names_and_targets() {
        // CMake and Ninja.
        let plan = plan_of(&["-O2", "-MD", "-MT", "obj/a.o", "-MF", "obj/a.o.d", "-o", "obj/a.o", "-c", "a.c"]);
        assert_eq!(units(&plan), [strings(&["-O2", "-MD", "-MF", "obj/a.o.d", "-MT", "obj/a.o", "-c", "a.c", "-o", "obj/a.o"])]);
        // Make with `-MMD -MP` and no name: the compiler's.
        let plan = plan_of(&["-MMD", "-MP", "-c", "src/a.c", "-o", "build/a.o"]);
        assert_eq!(units(&plan), [strings(&["-MMD", "-MP", "-MF", "build/a.d", "-MQ", "build/a.o", "-c", "src/a.c", "-o", "build/a.o"])]);
        let plan = plan_of(&["-MMD", "-c", "src/a.c", "b.c"]);
        assert_eq!(
            units(&plan),
            [strings(&["-MMD", "-MF", "a.d", "-MQ", "a.o", "-c", "src/a.c", "-o", "a.o"]), strings(&["-MMD", "-MF", "b.d", "-MQ", "b.o", "-c", "b.c", "-o", "b.o"])]
        );
        // Compiled and linked: the program names them, and the last one stays.
        let plan = plan_of(&["-MMD", "a.c", "b.c", "-o", "app"]);
        let u = units(&plan);
        assert_eq!(&u[0][..5], strings(&["-MMD", "-MF", "/scratch/0.d", "-MQ", "app"]));
        assert_eq!(&u[1][..5], strings(&["-MMD", "-MF", "app.d", "-MQ", "app"]));
        let u = units(&plan_of(&["-MD", "-MQ", "$(OUT)", "-MT", "x", "a.c", "b.c"]));
        assert_eq!(&u[0][..7], strings(&["-MD", "-MF", "a.d", "-MQ", "$(OUT)", "-MT", "x"]));
        assert_eq!(replace_extension("app", "d"), "app.d");
        assert_eq!(replace_extension("out.dir/app.exe", "d"), "out.dir/app.d");
        assert_eq!(replace_extension("x.o.tmp", "d"), "x.o.d");
    }

    #[test]
    fn links_keep_the_order_of_the_command() {
        let plan = plan_of(&[
            "-std=c++20", "-O2", "-Wl,-dead_strip", "main.cpp", "-L", "lib", "-lfoo", "helper.o", "util.cc", "libbar.a", "-framework",
            "Foundation", "-lm", "-o", "app", "-x", "c", "gen.inc",
        ]);
        let Plan::Link { units: u, link, output, debug, lto: None } = &plan else { panic!("{plan:?}") };
        assert_eq!((output.as_str(), *debug, u.len()), ("app", false, 3));
        assert_eq!(u[0].args, strings(&["-std=c++20", "-O2", "-c", "main.cpp", "-o", "/scratch/0-main.o"]));
        assert_eq!(u[2].args, strings(&["-std=c++20", "-O2", "-c", "-x", "c", "gen.inc", "-o", "/scratch/2-gen.o"]));
        assert_eq!(
            *link,
            strings(&[
                "-std=c++20", "-O2", "-Wl,-dead_strip", "/scratch/0-main.o", "-L", "lib", "-lfoo", "helper.o", "/scratch/1-util.o", "libbar.a",
                "-framework", "Foundation", "-lm", "-o", "app", "/scratch/2-gen.o",
            ])
        );
        // No `-o`: `a.out`. Debug information.
        let Plan::Link { output, debug, .. } = plan_of(&["-g", "a.c"]) else { panic!() };
        assert_eq!((output.as_str(), debug), ("a.out", true));
        let Plan::Link { debug, .. } = plan_of(&["-g", "-O2", "-g0", "a.c"]) else { panic!() };
        assert!(!debug);
        // Values that look like sources are values.
        let plan = plan_of(&["-include", "pre.h", "-Xlinker", "x.c", "-sectcreate", "__TEXT", "__info", "a.c", "b.c", "-o", "app"]);
        let Plan::Link { units: u, link, .. } = &plan else { panic!("{plan:?}") };
        assert_eq!(u.len(), 1);
        assert_eq!(u[0].args, strings(&["-include", "pre.h", "-c", "b.c", "-o", "/scratch/0-b.o"]));
        assert_eq!(link[..7], strings(&["-include", "pre.h", "-Xlinker", "x.c", "-sectcreate", "__TEXT", "__info"]));
        assert!(links_for_darwin(&strings(&["--target=arm64-apple-macos14"])));
        assert!(!links_for_darwin(&strings(&["-target", "aarch64-linux-gnu"])));
    }

    #[test]
    fn link_time_optimization_is_taken_out_of_each_compilation() {
        // CMake's options for Clang and for gcc, Meson's, and a plain one.
        for (options, mode) in [
            (&["-flto=thin"][..], Lto::Thin), (&["-flto=auto", "-fno-fat-lto-objects"], Lto::Full), (&["-flto"], Lto::Full),
            (&["-flto=full", "-ffat-lto-objects"], Lto::Full), (&["-flto=4"], Lto::Full), (&["-flto=thin", "-flto"], Lto::Full),
            (&["-flto=thin", "-flto-jobs=0"], Lto::Thin), (&["-fno-lto", "-flto"], Lto::Full),
        ] {
            let Plan::Compile(u) = plan_of(&[&["-O2"], options, &["-c", "a.c"]].concat()) else { panic!("{options:?}") };
            assert_eq!((u[0].args.clone(), u[0].lto), (strings(&["-O2", "-c", "a.c", "-o", "a.o"]), Some(mode)));
            let Plan::Link { units: u, link, lto, .. } = plan_of(&[&["-O2"], options, &["a.c", "b.o", "-o", "app"]].concat()) else { panic!() };
            assert_eq!((u[0].lto, lto), (Some(mode), Some(mode)));
            assert_eq!(link, strings(&[&["-O2"], options, &["/scratch/0-a.o", "b.o", "-o", "app"]].concat()));
            assert_eq!(without_lto(&link), strings(&["-O2", "/scratch/0-a.o", "b.o", "-o", "app"]));
            let args = [&["-O2"], options, &["a.o", "libb.a", "-o", "app"]].concat();
            assert_eq!(plan_of(&args), Plan::LinkObjects { link: strings(&args), output: "app".into(), debug: false, lto: mode });
        }
        // Turned off again: nothing of it is left.
        let Plan::Link { units: u, lto: None, .. } = plan_of(&["-flto", "-fno-lto", "a.c"]) else { panic!() };
        assert_eq!((u[0].args.clone(), u[0].lto), (strings(&["-c", "a.c", "-o", "/scratch/0-a.o"]), None));
        assert!(matches!(plan_of(&["-flto", "-fno-lto", "a.o"]), Plan::Compiler(_)));
        // What only LLVM's has.
        for args in [&["-flto", "-fwhole-program-vtables", "-c", "a.cpp"][..], &["-flto=unknown", "-c", "a.c"], &["-flto-partition=none", "-c", "a.c"], &["-flto=thin", "-fsanitize=cfi", "a.c"]] {
            assert!(matches!(plan_of(args), Plan::Compiler(_)), "{args:?}");
        }
        for (option, llvm) in [
            ("-fsanitize=cfi", true), ("-fsanitize=cfi-icall", true), ("-fsanitize=undefined,cfi", true), ("-fsanitize=undefined,cfi-vcall,bounds", true),
            ("-fsanitize-cfi-cross-dso", true), ("-fsanitize=undefined", false), ("-fsanitize=undefined,kcfi", false), ("-fno-sanitize=cfi", false),
        ] {
            for input in ["a.c", "a.o"] {
                assert_eq!(matches!(plan_of(&["-flto", option, input]), Plan::Compiler(_)), llvm, "{option} {input}");
            }
        }
        assert!(matches!(plan_of(&["-fwhole-program-vtables", "-c", "a.cpp"]), Plan::Compile(_)));
        // `-r` is for the link, which says what it makes of it.
        let Plan::Link { units: u, link, .. } = plan_of(&["-flto", "-r", "a.c", "-o", "x.o"]) else { panic!() };
        assert_eq!(u[0].args, strings(&["-c", "a.c", "-o", "/scratch/0-a.o"]));
        assert_eq!(link, strings(&["-flto", "-r", "/scratch/0-a.o", "-o", "x.o"]));
        assert!(matches!(plan_of(&["-Wl,-rpath,/x", "a.c"]), Plan::Link { .. }));
    }

    #[test]
    fn links_are_rewritten_around_their_inputs() {
        let args = strings(&["-O2", "a.o", "-L", "x.o", "-lm", "-Xlinker", "y.o", "-o", "app", "libb.a", "-framework", "Foundation", "-"]);
        assert_eq!(inputs(&args), [1, 9]);
        let expected = strings(&["-O2", "a.o", "-L", "x.o", "-lm", "-Xlinker", "y.o", "libb.a", "-framework", "Foundation", "-", "-o", "/t/x"]);
        assert_eq!(with_output(&args, "/t/x"), expected);
        assert_eq!(with_output(&strings(&["a.o", "--output", "app"]), "x"), strings(&["a.o", "-o", "x"]));
        assert_eq!(with_output(&strings(&["a.o"]), "x"), strings(&["a.o", "-o", "x"]));
    }

    #[test]
    fn options_keep_their_values() {
        // `-MJ` takes the next argument, wherever it is.
        for args in [&["-MJ", "a.o.json", "-O2", "-c", "a.c", "-o", "a.o"][..], &["-O2", "-MJ", "a.o.json", "-c", "a.c", "-o", "a.o"]] {
            assert_eq!(units(&plan_of(args)), [strings(args)], "{args:?}");
        }
        // So does `-force_load`, which is the linker's.
        for options in [&[][..], &["-O2"]] {
            let args = [options, &["main.c", "-force_load", "libx.a", "-o", "app"]].concat();
            let Plan::Link { units: u, link, .. } = plan_of(&args) else { panic!("{args:?}") };
            assert_eq!(u[0].args, strings(&[options, &["-c", "main.c", "-o", "/scratch/0-main.o"]].concat()));
            assert_eq!(link, strings(&[options, &["/scratch/0-main.o", "-force_load", "libx.a", "-o", "app"]].concat()));
        }
        // An argument that is neither a source nor a known value: the
        // compiler knows what it is.
        for args in [&["-Xunknown", "x.json", "-c", "a.c", "-o", "a.o"][..], &["-c", "a.c", "b.o"], &["-c", "a.c", "lib.a", "b.c"]] {
            assert!(matches!(plan_of(args), Plan::Compiler(_)), "{args:?}");
        }
        assert_eq!(units(&plan_of(&["-c", "a.c", "--output", "out/a.o"])), [strings(&["-c", "a.c", "-o", "out/a.o"])]);
        assert_eq!(values_of("-segcreate"), 3);
        // The entries of `-MJ` name their command: one source compiled alone.
        for args in [&["-MJ", "x.json", "-c", "a.c", "b.c"][..], &["-MJx.json", "a.c", "-o", "app"]] {
            assert!(matches!(plan_of(args), Plan::Compiler(_)), "{args:?}");
        }
    }

    #[test]
    fn a_compilation_keeps_the_linker_s_options_and_a_link_drops_the_compiler_s() {
        // The compiler says it does not use them, as for the whole command
        // (Meson's `has_argument` with `-Werror=unused-command-line-argument`).
        let args = ["-Werror=unused-command-line-argument", "-Wl,--as-needed", "-L", "lib", "-lm", "-c", "a.c", "-o", "a.o"];
        assert_eq!(units(&plan_of(&args)), [strings(&args)]);
        assert_eq!(units(&plan_of(&["-fuse-ld=lld", "-c", "a.c", "b.c"]))[1], strings(&["-fuse-ld=lld", "-c", "b.c", "-o", "b.o"]));
        // A link of objects alone would say it does not use these.
        let compile_only = [
            "-Wa,--noexecstack", "-mllvm", "-inline-threshold=10", "-Xassembler", "--fatal-warnings", "-Xanalyzer", "x", "-mmlir", "x",
            "-module-dependency-dir", "d", "-gen-cdb-fragment-path", "d", "-object-file-name", "x.o", "-Xcuda-ptxas", "x",
            "-darwin-target-variant-triple", "arm64-apple-ios17-macabi", "-A", "x=1",
        ];
        let args = [&["-O2"][..], &compile_only, &["-Wl,-dead_strip", "a.c", "-o", "app"]].concat();
        let Plan::Link { units: u, link, .. } = plan_of(&args) else { panic!("{args:?}") };
        assert_eq!(u[0].args, strings(&[&["-O2"][..], &compile_only, &["-c", "a.c", "-o", "/scratch/0-a.o"]].concat()));
        assert_eq!(link, strings(&["-O2", "-Wl,-dead_strip", "/scratch/0-a.o", "-o", "app"]));
    }

    #[test]
    fn sources_that_write_the_same_file_are_the_compiler_s() {
        for args in [
            &["-c", "a/foo.c", "b/foo.c"][..], &["-c", "foo.c", "foo.cpp"], &["-Wp,-MD,x.d", "-c", "a.c", "b.c"],
            &["-Wp,-MMD,x.d", "a.c", "b.c", "-o", "app"], &["--serialize-diagnostics", "x.dia", "-c", "a.c", "b.c"],
            &["-dependency-file", "x.d", "a.c", "b.c"],
        ] {
            assert!(matches!(plan_of(args), Plan::Compiler(_)), "{args:?}");
        }
        // One source, objects of their own.
        assert!(matches!(plan_of(&["-Wp,-MD,x.d", "-c", "a.c"]), Plan::Compile(_)));
        assert!(matches!(plan_of(&["-c", "a/foo.c", "b/bar.c"]), Plan::Compile(_)));
        assert!(matches!(plan_of(&["a/foo.c", "b/foo.c", "-o", "app"]), Plan::Link { .. }));
    }

    /// A link that is the compiler's after all has the response files of the
    /// command, and one too long for a process has a file of its own.
    #[test]
    fn links_keep_their_response_files() {
        let native = |given: &[&str], expanded: &[&str]| without_lto_in_files(&strings(given), &strings(expanded));
        assert_eq!(native(&["-flto=thin", "@o.rsp", "-o", "app"], &["-flto=thin", "a.o", "b.o", "-o", "app"]), strings(&["@o.rsp", "-o", "app"]));
        assert_eq!(native(&["@o.rsp"], &["-O2", "-flto", "a.o"]), strings(&["@o.rsp", "-fno-lto"]));
        assert_eq!(native(&["-flto", "@o.rsp"], &["-flto", "-flto=thin", "a.o"]), strings(&["@o.rsp", "-fno-lto"]));
        let odd = strings(&["-O2", "a b.o", "-DX=\"1\"", "c\\d.o", "it's.o", "-DY=new\nline"]);
        assert_eq!(tokenize(&quote(&odd)), odd);
    }

    #[test]
    fn response_files_are_read_as_clang_reads_them() {
        assert_eq!(tokenize("-O2 -DX=\"a b\" 'c d' e\\ f\n\t-Ig\\\\h \"\" ''x"), ["-O2", "-DX=a b", "c d", "e f", "-Ig\\h", "x"]);
        assert_eq!(tokenize("'it\\'s' \"q\\\"\""), ["it's", "q\""]);
        let dir = crate::private_tmp::PrivateDir::new("cc-rsp-test").unwrap();
        std::fs::create_dir(dir.path().join("sub")).unwrap();
        // A nested file is relative to the current directory, as for Clang,
        // and a byte order mark is not a character of the first word.
        std::fs::write(dir.path().join("sub/a.rsp"), "-O2 @b.rsp\na.c").unwrap();
        std::fs::write(dir.path().join("sub/b.rsp"), "-DSUB=1").unwrap();
        std::fs::write(dir.path().join("b.rsp"), "\u{feff}-DB=1").unwrap();
        std::fs::write(dir.path().join("loop.rsp"), "@loop.rsp").unwrap();
        let args = strings(&["-c", "@sub/a.rsp", "@absent.rsp", "-o", "a.o"]);
        assert_eq!(expand_response_files(&args, dir.path()).unwrap(), strings(&["-c", "-O2", "-DB=1", "a.c", "@absent.rsp", "-o", "a.o"]));
        assert!(expand_response_files(&strings(&["@loop.rsp"]), dir.path()).is_err());
        let plan = plan(&expand_response_files(&args[..2], dir.path()).unwrap(), Path::new("/s"));
        assert_eq!(units(&plan), [strings(&["-O2", "-DB=1", "-c", "a.c", "-o", "a.o"])]);
    }

    #[test]
    fn sources_with_the_same_options_are_resolved_together() {
        let Plan::Compile(units) = plan_of(&["-O2", "-Wa,--noexecstack", "-c", "a.c", "x.s", "b.c", "-x", "c", "c.inc", "d.c"]) else {
            panic!("not a compilation")
        };
        let numbers = |(options, members): Group| (options, members.into_iter().map(|(n, _)| n).collect());
        let found: Vec<(Vec<String>, Vec<usize>)> = groups(&units).into_iter().map(numbers).collect();
        // (Assembly is not preprocessed: no LLVM IR. `-x c` makes the others
        // a group of their own.)
        assert_eq!(found, [(strings(&["-O2"]), vec![0, 2]), (strings(&["-O2", "-x", "c"]), vec![3, 4])]);
        let Plan::Compile(units) = plan_of(&["-O2", "-c", "a.c", "-x", "c", "c.inc"]) else { panic!("not a compilation") };
        assert!(groups(&units).is_empty());
    }

    #[test]
    fn clang_s_commands_are_read_from_what_the_driver_says() {
        let said = concat!(
            "Apple clang version 21.0.0 (clang-2100.5.3.3)\n",
            "Target: arm64-apple-darwin27.2.0\n",
            "Thread model: posix\n",
            "InstalledDir: /usr/bin\n",
            r#" "/usr/bin/clang" "-cc1" "-D" "A=x\"y\$z\\w" "-dependency-file" "/s/deps-0" "-MT" "ir" "-o" "a.ll" "-x" "c" "a.c""#,
            "\n",
            r#" "/usr/bin/clang" "-cc1" "-dependency-file" "/s/deps-0" "-o" "b.ll" "-x" "c" "sub/b.c""#,
            "\n",
        );
        let mut commands = frontends(said).unwrap();
        assert_eq!(commands[0][3], r#"A=x"y$z\w"#);
        assert_eq!(rewrite(&mut commands[0], "a.c", "/s/deps-0"), Some(5));
        assert_eq!(commands[0][9], "-");
        // Another source, another dependency file.
        assert_eq!(rewrite(&mut commands[1].clone(), "b.c", "/s/deps-0"), None);
        assert_eq!(rewrite(&mut commands[1].clone(), "sub/b.c", "/s/deps-1"), None);
        assert_eq!(rewrite(&mut commands[1], "sub/b.c", "/s/deps-0"), Some(3));
        // A warning of the driver, which Clang's own command would not repeat.
        assert!(frontends(&format!("{said}clang: warning: argument unused during compilation: '-L/x'\n")).is_none());
        assert!(frontends(" \"/usr/libexec/gcc/cc1\" \"-quiet\" \"a.c\"\n").is_none());
        assert!(quoted(r#" "a" b"#).is_none() && quoted(r#" "a"#).is_none());

        // The file of a unit, as its process reads it.
        let fields: [&[u8]; 9] = [b"2", b"3", b"/usr/bin/cc", b"-O2", b"a.c", b"/usr/bin/clang", b"-cc1", b"/s/deps-0", b"a.c"];
        let resolved = Resolved::parse(&fields).unwrap();
        assert!(resolved.is_for(["/usr/bin/cc", "-O2", "a.c"].into_iter()));
        assert!(!resolved.is_for(["/usr/bin/cc", "-O1", "a.c"].into_iter()));
        assert!(!resolved.is_for(["/usr/bin/cc", "-O2"].into_iter()));
        assert_eq!(resolved.command(Path::new("/t/deps")), ["/usr/bin/clang", "-cc1", "/t/deps", "a.c"]);
        assert!(Resolved::parse(&fields[..7]).is_none());
        assert!(Resolved::parse(&fields[..4]).is_none());
    }
}
