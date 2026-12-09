//! `unique_section_names: false` (rustc's `-Zno-unique-section-names`): the
//! object's sections lose their symbol names but still hold one function or
//! data object each, so a `--gc-sections` link drops what it does not reach.

mod common;

use object::{Object as _, ObjectSection as _, ObjectSymbol as _};

const IR: &str = r#"
data @greeting hidden rodata align 1 = "forge-live-data\00"
data @unused_data hidden rodata align 1 = "forge-dead-data\00"
func @forge_used(i64) -> i64 export {
block0(v0: i64):
  v1 = call @forge_helper(v0)
  return v1
}
func @forge_helper(i64) -> i64 hidden noinline {
block0(v0: i64):
  v1 = iconst.i64 2
  v2 = imul v0, v1
  return v2
}
func @forge_greeting() -> ptr export {
block0:
  v0 = symbol_addr @greeting
  return v0
}
func @forge_unused() -> ptr hidden noinline {
block0:
  v0 = symbol_addr @unused_data
  return v0
}
"#;

const MAIN: &str = r#"
#include <stdio.h>
long forge_used(long);
const char *forge_greeting(void);
int main(void) {
    printf("%ld %s\n", forge_used(21), forge_greeting());
    return 0;
}
"#;

#[test]
fn gc_sections_drops_unreached_code_without_unique_section_names() {
    // The ELF host target: the program is linked by the system `cc`.
    if !cfg!(target_os = "linux") || common::test_triple_override().is_some() {
        eprintln!("skipping: not an ELF host target");
        return;
    }
    require_cc!();
    for unique_section_names in [true, false] {
        let opts = forge::CompileOptions { threads: 1, verify: true, unique_section_names, ..common::options() };
        let object_bytes = common::compile_ir_with(IR, &opts);
        let obj = object::File::parse(&*object_bytes).unwrap();
        let section_of = |sym: &str| {
            let s = obj.symbol_by_name(sym).unwrap_or_else(|| panic!("no {sym} in the object"));
            obj.section_by_index(s.section_index().unwrap()).unwrap()
        };
        let funcs = ["forge_used", "forge_helper", "forge_greeting", "forge_unused"];
        let mut indices: Vec<usize> = funcs.iter().map(|f| section_of(f).index().0).collect();
        indices.sort_unstable();
        indices.dedup();
        assert_eq!(indices.len(), funcs.len(), "one section per function");
        for f in funcs {
            let want = if unique_section_names { format!(".text.{f}") } else { ".text".to_string() };
            assert_eq!(section_of(f).name().unwrap(), want);
        }
        let want = if unique_section_names { ".rodata.unused_data" } else { ".rodata" };
        assert_eq!(section_of("unused_data").name().unwrap(), want);

        let dir = common::tmpdir();
        let tag = format!("section-names-{unique_section_names}-{}", std::process::id());
        let (o, c, exe) = (dir.join(format!("{tag}.o")), dir.join(format!("{tag}.c")), dir.join(format!("{tag}.exe")));
        std::fs::write(&o, &object_bytes).unwrap();
        std::fs::write(&c, MAIN).unwrap();
        let link = std::process::Command::new("cc").args(["-O1", "-w", "-Wl,--gc-sections", "-o"]).arg(&exe).arg(&c).arg(&o).output().unwrap();
        assert!(link.status.success(), "link failed:\n{}", String::from_utf8_lossy(&link.stderr));
        let run = std::process::Command::new(&exe).output().unwrap();
        assert!(run.status.success());
        assert_eq!(String::from_utf8_lossy(&run.stdout), "42 forge-live-data\n");

        let linked = std::fs::read(&exe).unwrap();
        let program = object::File::parse(&*linked).unwrap();
        let defined = |name: &str| program.symbols().any(|s| s.name() == Ok(name));
        assert!(defined("forge_used") && defined("forge_helper") && defined("forge_greeting"));
        assert!(!defined("forge_unused"), "unique_section_names={unique_section_names}: forge_unused survived --gc-sections");
        let contains = |needle: &[u8]| linked.windows(needle.len()).any(|w| w == needle);
        assert!(contains(b"forge-live-data") && !contains(b"forge-dead-data"));
        for path in [o, c, exe] {
            let _ = std::fs::remove_file(path);
        }
    }
}
