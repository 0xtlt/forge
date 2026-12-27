//! Optimized stack locations and source lines, with an optional live GDB check.

use super::{plugin, rustc, scratch};
use object::{Object, ObjectSection};
use std::path::{Path, PathBuf};
use std::process::Command;

fn compile(
    plugin: &Path,
    dir: &Path,
    source: &str,
    opt: &str,
    debug: &str,
    flags: &[&str],
) -> PathBuf {
    let src = dir.join("probe.rs");
    std::fs::write(&src, source).unwrap();
    let exe = dir.join(format!("probe-{opt}-{debug}"));
    let obj = exe.with_extension("o");
    // rustc writes intermediate objects in its working directory. Parallel
    // tests use the same crate name, so keep these objects separate too.
    let plugin = plugin.canonicalize().unwrap();
    let out = rustc()
        .current_dir(dir)
        .env("FORGE_NO_LLVM_FALLBACK", "1")
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["-Ccodegen-units=1", "-Csplit-debuginfo=off"])
        .arg(format!("-Copt-level={opt}"))
        .arg(format!("-Cdebuginfo={debug}"))
        .arg(format!(
            "--emit=obj={},link={}",
            obj.display(),
            exe.display()
        ))
        .args(flags)
        .arg(&src)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    exe
}

fn has_name(file: &object::File<'_>, name: &str) -> bool {
    let strings = file.section_by_name(".debug_str").unwrap().data().unwrap();
    strings.split(|&b| b == 0).any(|s| s == name.as_bytes())
}

fn check_location_lists(locations: &[u8]) {
    // Each list selects a function base and has one nonempty range
    // starting after a store, an fbreg expression and a terminator.
    let mut lists = locations;
    let mut count = 0;
    while !lists.is_empty() {
        let word = |at| u64::from_le_bytes(lists[at..at + 8].try_into().unwrap());
        assert_eq!(word(0), u64::MAX);
        assert!(0 < word(16) && word(16) < word(24));
        let end = 34 + usize::from(u16::from_le_bytes(lists[32..34].try_into().unwrap()));
        assert_eq!(lists[34], 0x91);
        assert_eq!(&lists[end..end + 16], &[0; 16]);
        lists = &lists[end + 16..];
        count += 1;
    }
    assert!(count >= 2);
}

fn gdb(exe: &Path, line: u32, bounds: bool) -> Option<String> {
    if !cfg!(target_os = "linux") || Command::new("gdb").arg("--version").output().is_err() {
        return None;
    }
    let mut cmd = Command::new("gdb");
    cmd.env("LC_ALL", "C").args([
        "-nx",
        "-q",
        "-batch",
        "-ex",
        "set disable-randomization off",
    ]);
    if bounds {
        cmd.args(["-ex", "break *probe", "-ex", "break probe.rs:6"]);
    }
    cmd.arg("-ex").arg(format!("break probe.rs:{line}"));
    for stop in 0..if bounds { 3 } else { 1 } {
        cmd.args(["-ex", if stop == 0 { "run" } else { "continue" }]);
        cmd.args(["-ex", "info args", "-ex", "info locals"]);
    }
    let out = cmd.arg(exe).output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    let err = String::from_utf8_lossy(&out.stderr);
    if err.contains("ptrace: Operation not permitted") {
        return None;
    }
    assert!(
        out.status.success()
            && text
                .lines()
                .any(|s| s.contains(" at ") && s.ends_with(&format!("probe.rs:{line}"))),
        "{text}\n{err}"
    );
    Some(text.into_owned())
}

fn check_values(text: &str) {
    for expected in ["value = 42", "doubled = 84"] {
        assert!(text.lines().any(|line| line == expected), "{text}");
    }
}

// Read the linked image so the linker has resolved section and function
// references. Match by DIE name, since swapping two valid lists is wrong too.
#[cfg(target_os = "linux")]
#[derive(Debug, Default)]
struct Probe {
    lines: Vec<(u64, u64)>,
    vars: std::collections::BTreeMap<String, (i64, std::ops::Range<u64>)>,
}

#[cfg(target_os = "linux")]
fn probe_dwarf(exe: &Path) -> Probe {
    use gimli::{Dwarf, EndianSlice, LittleEndian, Operation};

    let bytes = std::fs::read(exe).unwrap();
    let file = object::File::parse(&*bytes).unwrap();
    let dwarf = Dwarf::load(|id| {
        let data = file
            .section_by_name(id.name())
            .map(|s| s.data().unwrap())
            .unwrap_or_default();
        Ok::<_, gimli::Error>(EndianSlice::new(data, LittleEndian))
    })
    .unwrap();
    let mut units = dwarf.units();
    while let Some(header) = units.next().unwrap() {
        let unit = dwarf.unit(header).unwrap();
        let name = |entry: &gimli::DebuggingInformationEntry<'_, '_, _>| {
            let attr = entry.attr_value(gimli::DW_AT_name).unwrap()?;
            Some(
                dwarf
                    .attr_string(&unit, attr)
                    .unwrap()
                    .to_string()
                    .unwrap()
                    .to_owned(),
            )
        };
        let mut entries = unit.entries();
        while let Some((_, entry)) = entries.next_dfs().unwrap() {
            if entry.tag() != gimli::DW_TAG_subprogram || name(entry).as_deref() != Some("probe") {
                continue;
            }
            let mut probe = Probe::default();
            let code = dwarf
                .die_ranges(&unit, entry)
                .unwrap()
                .next()
                .unwrap()
                .unwrap();
            let mut rows = unit.line_program.clone().unwrap().rows();
            while let Some((header, row)) = rows.next_row().unwrap() {
                if row.end_sequence() || !(code.begin..code.end).contains(&row.address()) {
                    continue;
                }
                let path = dwarf
                    .attr_string(&unit, row.file(header).unwrap().path_name())
                    .unwrap();
                if Path::new(path.to_string().unwrap()).ends_with("probe.rs") {
                    probe
                        .lines
                        .push((row.line().unwrap().get(), row.address() - code.begin));
                }
            }
            if entry.has_children() {
                let frame = entry
                    .attr_value(gimli::DW_AT_frame_base)
                    .unwrap()
                    .unwrap()
                    .exprloc_value()
                    .unwrap();
                assert_eq!(frame.0.slice(), &[gimli::DW_OP_call_frame_cfa.0]);
                while let Some((depth, var)) = entries.next_dfs().unwrap() {
                    if depth < 0 {
                        break;
                    }
                    let attr = var.attr_value(gimli::DW_AT_location).unwrap().unwrap();
                    let mut list = dwarf.attr_locations(&unit, attr).unwrap().unwrap();
                    let loc = list.next().unwrap().unwrap();
                    assert!(list.next().unwrap().is_none());
                    let mut ops = loc.data.operations(unit.encoding());
                    let Some(Operation::FrameOffset { offset }) = ops.next().unwrap() else {
                        panic!("expected DW_OP_fbreg")
                    };
                    assert!(ops.next().unwrap().is_none());
                    assert!(
                        code.begin < loc.range.begin
                            && loc.range.begin < loc.range.end
                            && loc.range.end <= code.end
                    );
                    let pc = loc.range.begin - code.begin..loc.range.end - code.begin;
                    assert!(
                        probe
                            .vars
                            .insert(name(var).unwrap(), (offset, pc))
                            .is_none()
                    );
                }
            }
            return probe;
        }
    }
    panic!("no probe subprogram in {}", exe.display());
}

#[test]
fn addressable_argument_and_local() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("debug-stack-values");
    let source = r#"#[inline(never)]
fn probe(value: u32) -> u32 {
    let doubled = value * 2;
    std::hint::black_box((&value, &doubled));
    doubled
}
fn main() { println!("{}", probe(std::hint::black_box(42))); }
"#;
    for (opt, debug) in [
        ("0", "2"),
        ("1", "2"),
        ("2", "2"),
        ("3", "2"),
        ("s", "2"),
        ("z", "2"),
        ("2", "0"),
        ("2", "1"),
        ("2", "line-tables-only"),
    ] {
        let exe = compile(&plugin, &dir, source, opt, debug, &[]);
        assert_eq!(Command::new(&exe).output().unwrap().stdout, b"84\n");
        let bytes = std::fs::read(exe.with_extension("o")).unwrap();
        let file = object::File::parse(&*bytes).unwrap();
        assert_eq!(file.section_by_name(".debug_line").is_some(), debug != "0");
        assert_eq!(
            file.section_by_name(".debug_loc").is_some(),
            opt != "0" && debug == "2"
        );
        if let Some(locations) = file.section_by_name(".debug_loc") {
            check_location_lists(locations.data().unwrap());
        }
        if debug == "0" {
            continue;
        }
        for name in ["value", "doubled"] {
            assert_eq!(has_name(&file, name), debug == "2", "{opt} {debug}: {name}");
        }
        if debug != "2" {
            continue;
        }
        let bounds = opt == "2" && cfg!(target_arch = "x86_64");
        #[cfg(target_os = "linux")]
        if bounds {
            // The frame is in the red zone: the stores to rbp-16 and rbp-12
            // end at 0x7 and 0xd. CFA is rbp+16. The epilogue begins at 0x25.
            let probe = probe_dwarf(&exe);
            assert_eq!(probe.vars["value"], (-32, 0x7..0x25));
            assert_eq!(probe.vars["doubled"], (-28, 0xd..0x25));
            assert!(probe.lines.contains(&(4, 0xd)), "{probe:?}");
        }
        if let Some(text) = gdb(&exe, 4, bounds) {
            check_values(&text);
            if bounds {
                for name in ["value", "doubled"] {
                    assert_eq!(
                        text.matches(&format!("{name} = <optimized out>")).count(),
                        2,
                        "{text}"
                    );
                }
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn shadowed_argument() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("debug-shadow");
    let source = r#"#[inline(never)]
fn probe(value: u32) -> u32 {
    std::hint::black_box(&value);
    let value = value.wrapping_mul(2);
    std::hint::black_box(value);
    value
}
fn main() { println!("{}", probe(std::hint::black_box(42))); }
"#;
    for opt in ["1", "2", "3"] {
        let exe = compile(&plugin, &dir, source, opt, "2", &[]);
        assert_eq!(Command::new(&exe).output().unwrap().stdout, b"84\n");
        let bytes = std::fs::read(exe.with_extension("o")).unwrap();
        assert!(
            !has_name(&object::File::parse(&*bytes).unwrap(), "value"),
            "O{opt}"
        );
        if let Some(text) = gdb(&exe, 5, false) {
            assert!(!text.contains("value = "), "{text}");
        }
    }
    let constant = source.replace("value.wrapping_mul(2)", "84");
    let exe = compile(&plugin, &dir, &constant, "2", "2", &[]);
    let bytes = std::fs::read(exe.with_extension("o")).unwrap();
    assert!(!has_name(&object::File::parse(&*bytes).unwrap(), "value"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn interior_mutability() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("debug-cell");
    let source = r#"#[inline(never)]
fn probe(value: u32) -> u32 {
    let counter = std::cell::Cell::new(value);
    std::hint::black_box(&counter);
    counter.get()
}
fn main() { println!("{}", probe(std::hint::black_box(42))); }
"#;
    for opt in ["0", "2"] {
        let exe = compile(&plugin, &dir, source, opt, "2", &[]);
        let bytes = std::fs::read(exe.with_extension("o")).unwrap();
        assert_eq!(
            has_name(&object::File::parse(&*bytes).unwrap(), "counter"),
            opt == "0"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(target_os = "linux")]
#[test]
fn inlined_lines_and_caller_variables() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("debug-inlined");
    let source = r#"#[inline(always)]
fn leaf(value: u32) -> u32 {
    let mixed = value ^ 7;
    let more = mixed + 3;
    more ^ 4
}
#[inline(never)]
fn probe(value: u32) -> u32 {
    let doubled = value * 2;
    std::hint::black_box((&value, &doubled));
    leaf(doubled)
}
fn main() { println!("{}", probe(std::hint::black_box(42))); }
"#;
    let plain = source.replace("std::hint::black_box((&value, &doubled));", "");
    // A parameter named value in the callee does not shadow the caller's
    // value. Exercise both the MIR inliner and Forge's IR inliner.
    for (src, debug, flags) in [
        (source, "2", &[][..]),
        (source, "2", &["-Zinline-mir=no"][..]),
        (source, "1", &[][..]),
        (plain.as_str(), "2", &[][..]),
    ] {
        let exe = compile(&plugin, &dir, src, "2", debug, flags);
        let probe = probe_dwarf(&exe);
        let described = debug == "2" && src == source;
        for line in 3..=5 {
            let &(_, pc) = probe
                .lines
                .iter()
                .find(|&&(l, _)| l == line)
                .unwrap_or_else(|| panic!("missing line {line}: {probe:?}"));
            for name in ["value", "doubled"] {
                assert_eq!(
                    probe
                        .vars
                        .get(name)
                        .is_some_and(|(_, range)| range.contains(&pc)),
                    described,
                    "{probe:?}"
                );
            }
        }
        if described && let Some(text) = gdb(&exe, 4, false) {
            check_values(&text);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
