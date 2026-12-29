//! Give loop callers the bodies of selected hidden functions from other
//! application objects. The linker still sees every owning object and chooses
//! all weak definitions, including Blood's shared source locations.
use super::{application_symbol, guarded, timeout, write_object};
use crate::forge_blood::checks;
use forge::ir::analysis::{Cfg, DomTree, LoopInfo};
use forge::ir::c_payload::{self, Frames, SourceLang};
use forge::ir::{CallConv, InstData, Linkage, Module, OptSize};
use forge::{CompileOptions, FramePointers, OptLevel, TlsOptions};
use forge_lto::program::{self, Symbols};
use object::{Object, ObjectSection, ObjectSymbol};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;

mod wide;

const MAX_OBJECTS: usize = 128;
const MAX_BYTES: usize = 32 * 1024 * 1024;

#[derive(Debug, PartialEq, Eq)]
enum Imports {
    Leaves(usize),
    Wide,
}

#[derive(Default)]
pub(super) struct Batch {
    objects: Vec<(String, Vec<u8>)>,
    size: usize,
}

impl Batch {
    // Limit both the memory held until verification completes and the
    // number of modules searched for each caller.
    pub(super) fn add(&mut self, path: &str, bytes: Vec<u8>) -> bool {
        self.size += bytes.len();
        if self.size > MAX_BYTES || self.objects.len() >= MAX_OBJECTS {
            return false;
        }
        self.objects.push((path.to_owned(), bytes));
        true
    }

    pub(super) fn stage(self, dir: &Path) -> Option<Changes> {
        if self.objects.len() < 2 {
            return None;
        }
        let made = guarded(timeout(), move || {
            optimize(self.objects).ok_or_else(|| "ineligible application objects".into())
        })
        .ok()?;
        let mut changes = Changes::default();
        for (i, (source, bytes, count)) in made.into_iter().enumerate() {
            let path = dir.join(format!("import-{i}.o"));
            write_object(&path, &bytes).ok()?;
            changes.files.insert(source, path.to_str()?.to_owned());
            let what = match count {
                Imports::Leaves(n) => format!("{n} scalar leaves"),
                Imports::Wide => "a wide loop call".to_owned(),
            };
            changes.report.push_str(&format!(
                "\nimported {what} for this link, linked={}",
                crate::hash::hex_of(&bytes)
            ));
        }
        (!changes.files.is_empty()).then_some(changes)
    }
}

#[derive(Default)]
pub(super) struct Changes {
    pub(super) files: BTreeMap<String, String>,
    pub(super) report: String,
}

impl Changes {
    // Only the two checked ELF recipes reach here. Keep argument order
    // and use the parsed paths, never edit Blood's response or database.
    pub(super) fn command(
        &self,
        original: &Command,
        paths: &[String],
        flags: &[String],
        direct: bool,
        dest: &str,
    ) -> Option<Command> {
        let mut command = Command::new(original.get_program());
        let mut inputs = paths.to_vec();
        for (source, staged) in &self.files {
            *inputs.iter_mut().find(|p| *p == source)? = staged.clone();
        }
        // Keep the original response file for links too large for argv.
        if inputs.iter().map(|p| p.len() + 1).sum::<usize>() > 64 * 1024 {
            return None;
        }
        if direct {
            let end = flags.iter().position(|a| a == "--no-dependent-libraries")?;
            let start = end.checked_sub(paths.len())?;
            if &flags[start..end] != paths {
                return None;
            }
            command
                .args(&flags[..start])
                .args(inputs)
                .args(&flags[end..])
                .args(["-o", dest]);
        } else {
            command.args(inputs).args(["-o", dest]).args(flags);
        }
        Some(command)
    }
}

// A matching set of names alone does not ensure the linker will see the
// same bindings, symbol kinds and visibility after code generation.
type Definitions = BTreeMap<String, (u8, u8)>;

fn definitions(file: &object::File<'_>) -> Option<Definitions> {
    let mut defs = Definitions::new();
    for sym in file
        .symbols()
        .filter(|s| s.is_definition() && !s.is_local())
    {
        let name = sym.name().ok()?;
        let object::SymbolFlags::Elf { st_info, st_other } = sym.flags() else {
            return None;
        };
        if application_symbol(name)
            && (st_info >> 4 != object::elf::STB_GLOBAL
                || st_info & 15 != object::elf::STT_FUNC
                || st_other & 3 != object::elf::STV_HIDDEN)
        {
            return None;
        }
        if defs.insert(name.to_owned(), (st_info, st_other)).is_some() {
            return None;
        }
    }
    Some(defs)
}

struct Unit {
    path: String,
    module: Module,
    symbols: Symbols,
    definitions: Definitions,
    frames: Frames,
    unwind: bool,
}

impl Unit {
    fn read(path: String, bytes: &[u8]) -> Option<Self> {
        let file = object::File::parse(bytes).ok()?;
        if file.format() != object::BinaryFormat::Elf
            || file.architecture() != object::Architecture::X86_64
            || file.kind() != object::ObjectKind::Relocatable
        {
            return None;
        }
        let payload = forge::read_ir_payload(bytes)?;
        let frames = c_payload::frames(payload).ok()?;
        let sides = c_payload::sidecars(payload).ok()?;
        let [(SourceLang::Blood, side)] = sides.as_slice() else {
            return None;
        };
        let module = forge_lto::symbols::read_unit(side).ok()?;
        if program::level(&module) != (3, OptSize::None)
            || module.decls.personality.is_some()
            || module.decls.unwind
            || !module.decls.func_aliases.is_empty()
            || !module.decls.data_aliases.is_empty()
        {
            return None;
        }
        let symbols = Symbols::read(bytes)?;
        program::check_unit(&module, &symbols).ok()?;
        let definitions = definitions(&file)?;
        let unwind = file
            .sections()
            .any(|s| s.size() != 0 && s.name() == Ok(".eh_frame"));
        Some(Self {
            path,
            module,
            symbols,
            definitions,
            frames,
            unwind,
        })
    }

    fn compile(
        &self,
        module: Module,
        imported: &BTreeSet<String>,
        added: &BTreeSet<String>,
    ) -> Option<Vec<u8>> {
        let options = CompileOptions {
            triple: "x86_64-unknown-linux-gnu".into(),
            opt_level: OptLevel::O3,
            verify: true,
            fold_identical: false,
            eager_binding: true,
            tls: TlsOptions::executable(),
            frame_pointers: match self.frames {
                Frames::MayOmit => FramePointers::MayOmit,
                Frames::NonLeaf => FramePointers::NonLeaf,
                Frames::Always => FramePointers::Always,
            },
            ..CompileOptions::default()
        };
        let bytes = if self.unwind {
            forge::compile_module(module, &options)
        } else {
            forge::compile_module_without_unwind_tables(module, &options)
        }
        .ok()?;
        // Require an actual eliminated reference and the same native
        // interface, down to the weak definitions and special sections.
        let file = object::File::parse(&*bytes).ok()?;
        if definitions(&file)? != self.definitions {
            return None;
        }
        let mut after = Symbols::read(&bytes)?;
        let mut before = self.symbols.clone();
        if after
            .used
            .iter()
            .any(|n| imported.contains(n) && !before.used.contains(n))
            || !before
                .used
                .iter()
                .any(|n| imported.contains(n) && !after.used.contains(n))
        {
            return None;
        }
        after
            .used
            .retain(|n| !added.contains(n) || before.used.contains(n));
        for symbols in [&mut before, &mut after] {
            symbols.strong.sort_unstable();
            symbols.weak.sort_unstable();
            symbols.used.retain(|n| !imported.contains(n));
            symbols.used.sort_unstable();
        }
        (before == after).then_some(bytes)
    }
}

// Recompiling a unit costs more than an isolated call. Require a direct
// application call inside a natural loop in the original IR.
#[derive(Default)]
struct Calls {
    leaves: BTreeSet<String>,
    wide: BTreeSet<String>,
}

fn loop_calls(module: &Module, small: bool) -> Calls {
    let mut calls = Calls::default();
    for (id, body) in module.defined_funcs() {
        let caller = module.decls.func(id);
        if caller.cold
            || !application_symbol(&caller.name)
            || body.has_returns_twice
            || body.eh.is_some()
        {
            continue;
        }
        let loops = std::cell::OnceCell::new();
        for (block, inst) in body.layout_insts() {
            let InstData::Call { callee, args } = *body.inst(inst) else {
                continue;
            };
            let decl = module.decls.func(callee);
            if decl.linkage != Linkage::Import
                || decl.sig.call_conv != CallConv::Fast
                || !application_symbol(&decl.name)
            {
                continue;
            }
            // Twice as many integer arguments as SysV argument registers
            // implies substantial stack traffic. Only pay for a larger
            // body in a nested loop, with a constant to specialize.
            let wide = args.len() >= 12
                && caller.linkage == Linkage::Hidden
                && body
                    .list(args)
                    .iter()
                    .any(|&v| body.iconst_value(body.resolve(v)).is_some());
            if !small && !wide {
                continue;
            }
            let info = loops.get_or_init(|| {
                let cfg = Cfg::compute(body);
                LoopInfo::compute(body, &cfg, &DomTree::compute(body, &cfg))
            });
            if wide && info.loop_depth(block) >= 2 {
                calls.wide.insert(decl.name.clone());
            }
            if small && info.loop_depth(block) != 0 {
                calls.leaves.insert(decl.name.clone());
            }
        }
    }
    calls
}

fn optimize(objects: Vec<(String, Vec<u8>)>) -> Option<Vec<(String, Vec<u8>, Imports)>> {
    // Limit the quadratic search for scalar leaves to small links. Wide
    // calls use one indexed lookup per candidate, even for large links.
    let small = objects.len() <= 32
        && objects.iter().map(|(_, b)| b.len()).sum::<usize>() <= 16 * 1024 * 1024;
    let units = checks::collect(&objects, |(path, bytes)| Unit::read(path.clone(), bytes))?;
    drop(objects);
    let mut owners = BTreeMap::new();
    for (i, unit) in units.iter().enumerate() {
        for name in unit.symbols.strong.iter().filter(|n| application_symbol(n)) {
            if owners.insert(name.as_str(), i).is_some() {
                return None;
            }
        }
    }
    let mut made = Vec::new();
    let mut budget = 2;
    for unit in &units {
        if budget == 0 && !small {
            break;
        }
        let calls = loop_calls(&unit.module, small);
        if let Some(bytes) = calls.wide.into_iter().find_map(|name| {
            if budget == 0 {
                return None;
            }
            let provider = &units[*owners.get(name.as_str())?];
            budget -= 1;
            let mut caller = unit.module.clone();
            let added = wide::import(&mut caller, provider, &name)?;
            unit.compile(caller, &BTreeSet::from([name]), &added)
        }) {
            made.push((unit.path.clone(), bytes, Imports::Wide));
            continue;
        }
        if !small {
            continue;
        }
        let calls = calls.leaves;
        let providers: BTreeSet<_> = calls
            .iter()
            .filter_map(|n| owners.get(n.as_str()))
            .copied()
            .collect();
        if providers.is_empty() {
            continue;
        }
        let mut caller = unit.module.clone();
        let mut imported = BTreeSet::new();
        for i in providers {
            let edges =
                forge_lto::import::hidden_fast_leaves(&mut caller, &units[i].module, |name| {
                    calls.contains(name) && owners.get(name) == Some(&i)
                })
                .ok()?;
            imported.extend(
                edges
                    .into_iter()
                    .filter(|e| e.refusal.is_none())
                    .map(|e| e.callee),
            );
        }
        if !imported.is_empty()
            && let Some(bytes) = unit.compile(caller, &imported, &BTreeSet::new())
        {
            made.push((unit.path.clone(), bytes, Imports::Leaves(imported.len())));
        }
    }
    Some(made)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forge_blood::cc::compile_executable;

    const CALLER: &str = r#"
declare hidden fastcc i64 @blood$pkg.score$id(i64) nounwind
declare void @notify(i64) nounwind
define hidden fastcc i64 @blood$pkg.run$id(i64 %n) nounwind {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %v = phi i64 [ %n, %entry ], [ %result, %loop ]
  %result = call fastcc i64 @blood$pkg.score$id(i64 %v)
  call void @notify(i64 %result)
  %next = add i64 %i, 1
  %again = icmp ult i64 %next, %n
  br i1 %again, label %loop, label %done
done:
  ret i64 %result
}
"#;
    const LEAF: &str = r#"
define hidden fastcc i64 @blood$pkg.score$id(i64 %x) inlinehint nounwind {
  %y = xor i64 %x, 7
  ret i64 %y
}
"#;

    fn object(ir: &str, level: u8, embed: bool) -> Vec<u8> {
        let text = format!(
            "target datalayout = \"e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128\"\ntarget triple = \"x86_64-unknown-linux-gnu\"\n{ir}"
        );
        compile_executable(&text, level, OptSize::None, embed, forge::PgoMode::Off)
            .unwrap()
            .0
            .object
    }

    #[test]
    fn only_the_caller_changes_and_the_runtime_call_survives() {
        let caller = object(CALLER, 3, true);
        let provider = object(LEAF, 3, true);
        let inputs = vec![
            ("a.o".into(), caller.clone()),
            ("b.o".into(), provider.clone()),
        ];
        let result = optimize(inputs.clone()).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].0, "a.o");
        assert_eq!(result[0].2, Imports::Leaves(1));
        let symbols = Symbols::read(&result[0].1).unwrap();
        assert_eq!(symbols.used, ["notify"]);
        assert_eq!(symbols.strong, ["blood$pkg.run$id"]);
        assert_eq!(
            Symbols::read(&provider).unwrap().strong,
            ["blood$pkg.score$id"]
        );
        let mut duplicate = inputs;
        duplicate.push(("c.o".into(), provider));
        assert!(optimize(duplicate).is_none());
        for other in [
            object(LEAF, 2, true),
            object(LEAF, 3, false),
            object(&LEAF.replace("hidden ", ""), 3, true),
            object(&LEAF.replace("inlinehint", "noinline"), 3, true),
            object(
                &format!(
                    "@state = external global i64\n{}",
                    LEAF.replace("xor i64 %x, 7", "load i64, ptr @state")
                ),
                3,
                true,
            ),
            vec![1, 2, 3],
        ] {
            let pair = vec![("a.o".into(), caller.clone()), ("b.o".into(), other)];
            assert!(optimize(pair).is_none_or(|v| v.is_empty()));
        }
    }

    #[test]
    fn a_straight_line_call_does_not_trigger_recompilation() {
        let ir = r#"
declare hidden fastcc i64 @blood$pkg.score$id(i64) nounwind
define hidden fastcc i64 @blood$pkg.run$id(i64 %x) nounwind {
  %y = call fastcc i64 @blood$pkg.score$id(i64 %x)
  ret i64 %y
}
"#;
        let caller = Unit::read("a.o".into(), &object(ir, 3, true)).unwrap();
        let calls = loop_calls(&caller.module, true);
        assert!(calls.leaves.is_empty() && calls.wide.is_empty());
    }

    const NESTED: &str = r#"
declare hidden fastcc i64 @blood$pkg.update$id(ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) nounwind
define hidden fastcc i64 @blood$pkg.walk$id(ptr %p, i64 %n) nounwind {
entry:
  br label %outer
outer:
  %i = phi i64 [ 0, %entry ], [ %next, %exit ]
  br label %inner
inner:
  %j = phi i64 [ 0, %outer ], [ %inc, %inner ]
  %value = call fastcc i64 @blood$pkg.update$id(ptr %p, i64 %i, i64 %j, i64 %n, i64 %i, i64 %j, i64 %n, i64 %i, i64 %j, i64 %n, i64 %j, i64 1)
  %inc = add i64 %j, 1
  %again = icmp ult i64 %inc, %n
  br i1 %again, label %inner, label %exit
exit:
  %next = add i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %outer, label %done
done:
  ret i64 %value
}
"#;
    const UPDATE: &str = r#"
@bias = weak hidden constant i64 7
declare void @consume(ptr, i64) nounwind
define hidden fastcc i64 @blood$pkg.update$id(ptr %p, i64 %b, i64 %c, i64 %d, i64 %e, i64 %f, i64 %g, i64 %h, i64 %i, i64 %j, i64 %k, i64 %l) nounwind {
  %v = load i64, ptr %p
  %w = add i64 %v, %c
  %x = add i64 %w, %l
  store i64 %x, ptr %p
  call void @consume(ptr @bias, i64 %x)
  ret i64 %x
}
"#;

    #[test]
    fn nested_loop_import_keeps_the_owners_data_and_runtime_calls() {
        let caller = object(NESTED, 3, true);
        let provider = object(UPDATE, 3, true);
        let link = |a: &[u8], b: &[u8]| {
            optimize(vec![("a.o".into(), a.to_vec()), ("b.o".into(), b.to_vec())])
                .unwrap_or_default()
        };
        let result = link(&caller, &provider);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].0, "a.o");
        assert_eq!(result[0].2, Imports::Wide);
        let mut symbols = Symbols::read(&result[0].1).unwrap();
        symbols.used.sort();
        assert_eq!(symbols.used, ["bias", "consume"]);
        assert_eq!(symbols.strong, ["blood$pkg.walk$id"]);
        assert!(symbols.weak.is_empty());
        assert_eq!(Symbols::read(&provider).unwrap().weak, ["bias"]);
        for rejected in [
            UPDATE.replace(") nounwind {", ") noinline nounwind {"),
            UPDATE.replace("weak hidden constant", "private constant"),
            UPDATE.replace("weak hidden constant", "weak hidden global"),
            UPDATE
                .replace("i64 %l)", "i32 %l)")
                .replace("%w, %l", "%w, 1"),
            UPDATE.replace("define hidden", "define weak hidden"),
            format!("{UPDATE}\n@escape = global ptr @blood$pkg.update$id\n"),
        ] {
            assert!(
                link(&caller, &object(&rejected, 3, true)).is_empty(),
                "{rejected}"
            );
        }
        let dynamic = NESTED.replace("i64 %j, i64 1)", "i64 %j, i64 %i)");
        assert!(link(&object(&dynamic, 3, true), &provider).is_empty());
    }

    #[test]
    fn a_wide_import_cannot_drop_noinline_on_a_nested_call() {
        let provider = UPDATE.replace(
            "@consume(ptr, i64) nounwind",
            "@consume(ptr, i64) noinline nounwind",
        );
        let provider = Unit::read("b.o".into(), &object(&provider, 3, true)).unwrap();
        // walk -> update -> consume. The caller already owns consume.
        for (hint, allowed) in [("", false), ("noinline", true)] {
            let ir = format!(
                "{NESTED}\ndefine hidden void @consume(ptr %p, i64 %v) {hint} nounwind {{\n  store i64 %v, ptr %p\n  ret void\n}}\n"
            );
            let mut caller = Unit::read("a.o".into(), &object(&ir, 3, true)).unwrap();
            assert_eq!(
                wide::import(&mut caller.module, &provider, "blood$pkg.update$id").is_some(),
                allowed
            );
        }
    }

    #[test]
    fn oversized_batches_do_not_attempt_a_partial_import() {
        let mut batch = Batch::default();
        for n in 0..MAX_OBJECTS {
            assert!(batch.add(&format!("{n}.o"), Vec::new()));
        }
        assert!(!batch.add("other.o", Vec::new()));
        let mut batch = Batch {
            size: MAX_BYTES,
            ..Batch::default()
        };
        assert!(!batch.add("large.o", vec![0]));
    }

    #[test]
    fn both_link_drivers_preserve_input_order_and_paths_with_spaces() {
        let changes = Changes {
            files: BTreeMap::from([("caller.o".into(), "new caller.o".into())]),
            report: String::new(),
        };
        let inputs = ["first.o", "caller.o", "library.a"].map(String::from);
        let flags = [
            "-pie",
            "first.o",
            "caller.o",
            "library.a",
            "--no-dependent-libraries",
            "-lc",
        ]
        .map(String::from);
        let cmd = Command::new("ld.lld");
        let direct = changes.command(&cmd, &inputs, &flags, true, "app").unwrap();
        assert!(direct.get_args().eq([
            "-pie",
            "first.o",
            "new caller.o",
            "library.a",
            "--no-dependent-libraries",
            "-lc",
            "-o",
            "app"
        ]));
        let driver = changes
            .command(&cmd, &inputs, &flags[..1], false, "app")
            .unwrap();
        assert!(driver.get_args().eq([
            "first.o",
            "new caller.o",
            "library.a",
            "-o",
            "app",
            "-pie"
        ]));
        assert!(
            changes
                .command(&cmd, &inputs[..2], &flags, true, "app")
                .is_none()
        );
        assert!(
            changes
                .command(&cmd, &inputs[..1], &flags, false, "app")
                .is_none()
        );
    }
}
