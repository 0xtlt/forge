//! `"target-cpu"` and `"target-features"` attributes.

use std::rc::Rc;

use forge_ir::{TargetArch, TargetFeatures, direct_implied_target_features};
use rustc_hash::FxHashMap;

use super::target::{Arch, Os, Target};
use crate::ast::{Attr, Module};

/// Features every x86-64 processor has, and LLVM switches that do not name
/// instructions.
const X86_BASE: &[&str] = &["64bit", "cmov", "cx8", "evex512", "fxsr", "mmx", "sse", "sse2", "x87"];

/// What macOS adds on Intel (Clang compiles for `penryn`).
const X86_MACOS: &[&str] = &["cmpxchg16b", "lahfsahf", "sse3", "sse4.1", "ssse3"];

/// The AArch64 extensions to the base architecture that matter to a caller
/// on another processor. Everything else Clang lists (`v8.2a`, `perfmon`,
/// `outline-atomics`, ...) is either part of every processor, a hint or
/// about system registers.
const A64_OPTIONAL: &[&str] = &[
    "aes", "bf16", "crc", "dotprod", "f32mm", "f64mm", "fcma", "fhm", "flagm", "fp16", "frintts", "i8mm", "jsconv", "lse", "lse2", "mte",
    "paca", "pacg", "pmuv3", "rand", "rcpc", "rcpc2", "rdm", "sha2", "sha3", "sm4", "sve", "sve2",
];

/// Those every Mac with an Apple processor has.
const A64_MACOS: &[&str] = &[
    "aes", "crc", "dotprod", "fcma", "fhm", "flagm", "fp16", "frintts", "jsconv", "lse", "lse2", "paca", "pacg", "rcpc", "rcpc2", "rdm",
    "sha2", "sha3",
];

/// Rust's name of an LLVM feature, which Forge uses.
fn forge_name(arch: Arch, name: &str) -> &str {
    match (arch, name) {
        (Arch::X86_64, "bmi") => "bmi1",
        (Arch::X86_64, "cx16") => "cmpxchg16b",
        (Arch::X86_64, "pclmul") => "pclmulqdq",
        (Arch::X86_64, "rdrnd") => "rdrand",
        (Arch::X86_64, "sahf") => "lahfsahf",
        (Arch::AArch64, "complxnum") => "fcma",
        (Arch::AArch64, "fp16fml") => "fhm",
        (Arch::AArch64, "fptoint") => "frintts",
        (Arch::AArch64, "fullfp16") => "fp16",
        (Arch::AArch64, "rcpc-immo") => "rcpc2",
        _ => name,
    }
}

/// The features of the x86-64 level of a processor, less those they imply.
/// Blood names it and lists none of them, where Clang and Zig list all it
/// has. What a processor has beyond its level counts only if listed, and an
/// unknown one adds nothing: code that needs more is refused.
fn x86_cpu_features(cpu: &str) -> &'static [&'static str] {
    const V4: &[&str] = &[
        "avx512bw",
        "avx512cd",
        "avx512dq",
        "avx512vl",
        "avx2",
        "bmi1",
        "bmi2",
        "f16c",
        "fma",
        "lzcnt",
        "movbe",
        "xsave",
        "cmpxchg16b",
        "lahfsahf",
        "popcnt",
        "sse4.2",
    ];
    match cpu {
        "x86-64-v2" | "corei7" | "nehalem" | "westmere" | "corei7-avx" | "sandybridge" | "core-avx-i" | "ivybridge" | "slm"
        | "silvermont" | "goldmont" | "goldmont-plus" | "tremont" | "bdver1" | "bdver2" | "bdver3" | "btver2" => &V4[12..],
        "x86-64-v3" | "core-avx2" | "haswell" | "broadwell" | "skylake" | "alderlake" | "raptorlake" | "meteorlake" | "gracemont"
        | "arrowlake" | "arrowlake-s" | "lunarlake" | "pantherlake" | "sierraforest" | "grandridge" | "clearwaterforest" | "bdver4"
        | "znver1" | "znver2" | "znver3" => &V4[4..],
        "x86-64-v4" | "skx" | "skylake-avx512" | "cascadelake" | "cooperlake" | "cannonlake" | "icelake-client" | "icelake-server"
        | "tigerlake" | "rocketlake" | "sapphirerapids" | "emeraldrapids" | "graniterapids" | "graniterapids-d" | "znver4" | "znver5" => V4,
        _ => &[],
    }
}

/// Adds `name` to `on`, and what it implies.
fn enable<'a>(on: &mut Vec<&'a str>, name: &'a str) {
    if !on.contains(&name) {
        on.push(name);
        direct_implied_target_features(name, Some(TargetArch::X86_64)).iter().for_each(|f| enable(on, f));
    }
}

/// Removes `name` from `on`, and what implies it.
fn disable(on: &mut Vec<&str>, name: &str) {
    if let Some(at) = on.iter().position(|f| *f == name) {
        on.remove(at);
        while let Some(&f) = on.iter().find(|f| direct_implied_target_features(f, Some(TargetArch::X86_64)).contains(&name)) {
            disable(on, f);
        }
    }
}

/// The features a function enables, under Forge's names: as in LLVM, those of
/// its processor changed by the list in order, where one brings what it
/// implies and leaves with what implies it. On AArch64, Clang spells out
/// implied features, but Blood can supply a processor name alone.
pub fn enabled<'s, 'a: 's>(arch: Arch, attrs: impl Iterator<Item = &'s Attr<'a>>) -> Rc<[&'a str]> {
    let mut on: Vec<&'a str> = Vec::new();
    let mut lists = Vec::new();
    for a in attrs {
        match a {
            Attr::KeyValue("target-cpu", cpu) => match arch {
                Arch::X86_64 => x86_cpu_features(cpu).iter().for_each(|f| enable(&mut on, f)),
                // LLVM 23 AArch64Processors.td, stable names above the Mac baseline.
                // A14/M1 add nothing here. Leave the changing apple-latest to explicit lists.
                Arch::AArch64 => match *cpu {
                    "apple-a15" | "apple-m2" | "apple-a16" | "apple-m3" | "apple-s9" | "apple-s10" | "apple-a17" | "apple-a18"
                    | "apple-m4" => on.extend(["bf16", "i8mm"]),
                    "apple-a19" | "apple-m5" => on.extend(["bf16", "i8mm", "mte"]),
                    _ => {}
                },
            },
            Attr::KeyValue("target-features", list) => lists.push(*list),
            _ => {}
        }
    }
    for feat in lists.into_iter().flat_map(|l| l.split(',')) {
        match (arch, feat.split_at_checked(1)) {
            // The instruction alone, of which SSE4.2 has more.
            (Arch::X86_64, Some(("+", "crc32"))) => on.push("crc32"),
            (Arch::X86_64, Some(("-", "crc32"))) => on.retain(|f| *f != "crc32"),
            (Arch::X86_64, Some(("+", name))) => enable(&mut on, forge_name(arch, name)),
            (Arch::X86_64, Some(("-", name))) => disable(&mut on, forge_name(arch, name)),
            (Arch::AArch64, Some(("+", name))) => on.push(forge_name(arch, name)),
            // In LLVM, bf16 and i8mm require NEON, which requires fp-armv8.
            // Apply this here so a later +bf16 or +i8mm can enable just that extension.
            (Arch::AArch64, Some(("-", name @ ("neon" | "fp-armv8")))) => {
                on.retain(|f| *f != name && !matches!(*f, "neon" | "bf16" | "i8mm"));
            }
            (Arch::AArch64, Some(("-", name))) => on.retain(|f| *f != forge_name(arch, name)),
            _ => {}
        }
    }
    on.iter_mut().filter(|f| **f == "crc32").for_each(|f| *f = "sse4.2");
    on.sort_unstable();
    on.dedup();
    on.into()
}

/// Resolve once per function, before splitting, declaring and lowering.
/// Most functions share one long list through an attribute group. Multiple
/// lists must still be applied in order, including disables across groups.
pub(super) fn for_module<'a>(arch: Arch, m: &Module<'a>) -> Vec<Rc<[&'a str]>> {
    let mut shared = FxHashMap::default();
    let empty: Rc<[&str]> = Rc::default();
    m.functions
        .iter()
        .map(|f| {
            let groups = f.attr_groups.iter().filter_map(|g| m.attr_groups.get(g)).flatten();
            let attrs = f.fn_attrs.iter().chain(groups);
            let mut keys = attrs.clone().filter_map(|attr| match attr {
                Attr::KeyValue(key @ ("target-features" | "target-cpu"), value) => Some((*key, *value)),
                _ => None,
            });
            let Some(first) = keys.next() else { return empty.clone() };
            let second = keys.next();
            if keys.next().is_some() {
                return enabled(arch, attrs);
            }
            shared.entry((first, second)).or_insert_with(|| enabled(arch, attrs)).clone()
        })
        .collect()
}

/// Those of `features` that not every processor the target runs on has:
/// what a caller must enable too before the function is inlined into it.
pub fn beyond_baseline(target: &Target, features: &[&str]) -> Option<Box<TargetFeatures>> {
    let macos = target.os == Os::Darwin;
    let keep = |f: &&&str| match target.arch {
        Arch::X86_64 => !X86_BASE.contains(f) && !(macos && X86_MACOS.contains(f)),
        Arch::AArch64 => A64_OPTIONAL.contains(f) && !(macos && A64_MACOS.contains(f)),
    };
    TargetFeatures::new(features.iter().filter(keep).map(|f| (*f).to_string()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn beyond(triple: &str, list: &'static str) -> Vec<String> {
        beyond_cpu(triple, "generic", list)
    }

    fn beyond_cpu(triple: &str, cpu: &'static str, list: &'static str) -> Vec<String> {
        let target = Target::parse(triple).unwrap();
        // (The processor comes first in LLVM, wherever it is written.)
        let attrs = [Attr::NoInline, Attr::KeyValue("target-features", list), Attr::KeyValue("target-cpu", cpu)];
        let on = enabled(target.arch, attrs.iter());
        beyond_baseline(&target, &on).map(|f| f.as_slice().to_vec()).unwrap_or_default()
    }

    #[test]
    fn shared_lists_preserve_aliases_and_attribute_order() {
        let m = crate::parse(
            r#"
            declare void @one() #0
            declare void @two() "target-features"="+bmi,+cx16"
            declare void @three() "target-features"="-bmi1" #0
            declare void @four() "target-features"="+bmi,+cx16" #1
            declare void @five() #0 #1
            declare void @plain()
            attributes #0 = { nounwind "target-features"="+bmi,+cx16" }
            attributes #1 = { "target-features"="-bmi1,-cmpxchg16b,+avx" }
        "#,
        )
        .unwrap();
        let sets = for_module(Arch::X86_64, &m);
        assert_eq!(&*sets[0], ["bmi1", "cmpxchg16b"]);
        assert!(Rc::ptr_eq(&sets[0], &sets[1]));
        assert_eq!(sets[2], sets[0]);
        assert_eq!(&*sets[3], ["avx", "sse", "sse2", "sse3", "sse4.1", "sse4.2", "ssse3"]);
        assert_eq!(sets[4], sets[3]);
        assert!(sets[5].is_empty());
    }

    #[test]
    fn x86() {
        let linux = "x86_64-unknown-linux-gnu";
        assert!(beyond(linux, "+cx8,+fxsr,+mmx,+sse,+sse2,+x87").is_empty());
        assert_eq!(
            beyond(linux, "+bmi,+cx16,+cx8,+pclmul,+sse2,+sse4.1,-avx"),
            ["bmi1", "cmpxchg16b", "pclmulqdq", "sse3", "sse4.1", "ssse3"]
        );
        assert!(beyond("x86_64-apple-macosx12.0.0", "+cx16,+cx8,+fxsr,+mmx,+sahf,+sse,+sse2,+sse3,+sse4.1,+ssse3,+x87").is_empty());
    }

    /// As LLVM does with the same lists.
    #[test]
    fn x86_implied() {
        let on = |list| beyond("x86_64-unknown-linux-gnu", list).join(" ");
        assert_eq!(on("+avx2"), "avx avx2 sse3 sse4.1 sse4.2 ssse3");
        assert_eq!(on("+avx2,-avx"), "sse3 sse4.1 sse4.2 ssse3");
        assert_eq!(on("+avx512vl,-avx512f"), "avx avx2 f16c fma sse3 sse4.1 sse4.2 ssse3");
        assert_eq!(on("+avx512vl,+aes,-sse4.1"), "aes sse3 ssse3");
        // CRC32 is no reason to have the rest of SSE4.2, nor to lose it.
        assert_eq!(on("+crc32"), "sse4.2");
        assert_eq!(on("+crc32,-crc32"), "");
        assert_eq!(on("+avx,+crc32,-crc32"), "avx sse3 sse4.1 sse4.2 ssse3");
        assert_eq!(on("avx2,+,-,"), "");
    }

    #[test]
    fn x86_levels() {
        let on = |cpu, list| beyond_cpu("x86_64-unknown-linux-gnu", cpu, list).join(" ");
        let v2 = "cmpxchg16b lahfsahf popcnt sse3 sse4.1 sse4.2 ssse3";
        let v3 = "avx avx2 bmi1 bmi2 cmpxchg16b f16c fma lahfsahf lzcnt movbe popcnt sse3 sse4.1 sse4.2 ssse3 xsave";
        assert_eq!(on("x86-64-v2", ""), v2);
        assert_eq!(on("x86-64-v3", ""), v3);
        assert_eq!(on("x86-64-v3", "+avx2,+bmi,+fma"), v3);
        assert_eq!(on("x86-64-v3", "-avx"), "bmi1 bmi2 cmpxchg16b lahfsahf lzcnt movbe popcnt sse3 sse4.1 sse4.2 ssse3 xsave");
        assert_eq!(on("x86-64-v3", "+aes,+sha"), format!("aes {}", v3.replace("popcnt", "popcnt sha")));
        let v4 = v3.replace("avx2", "avx2 avx512bw avx512cd avx512dq avx512f avx512vl");
        assert_eq!(on("x86-64-v4", ""), v4);
        // Processors have their level, and more if a list says so.
        assert_eq!(on("westmere", ""), v2);
        assert_eq!(on("haswell", ""), v3);
        assert_eq!(on("znver4", ""), v4);
        assert_eq!(on("znver4", "-avx512f"), v3);
        // The baseline, and names that say nothing.
        for cpu in ["x86-64", "generic", "k8", "x86-64-v5", ""] {
            assert_eq!(on(cpu, ""), "", "{cpu}");
        }
        assert!(beyond_cpu("aarch64-unknown-linux-gnu", "x86-64-v3", "").is_empty());
    }

    #[test]
    fn apple_cpu_names_supply_features_missing_from_blood_ir() {
        let on = |cpu, list| beyond_cpu("aarch64-apple-darwin", cpu, list);
        assert!(on("apple-m1", "").is_empty());
        for cpu in ["apple-m2", "apple-m3", "apple-m4"] {
            assert_eq!(on(cpu, ""), ["bf16", "i8mm"]);
            assert_eq!(on(cpu, "-bf16,+i8mm"), ["i8mm"]);
            assert!(on(cpu, "-bf16,-i8mm").is_empty());
        }
        assert_eq!(on("apple-m5", ""), ["bf16", "i8mm", "mte"]);
        assert!(beyond_cpu("x86_64-unknown-linux-gnu", "apple-m4", "").is_empty());
    }

    const AARCH64_TARGETS: [&str; 2] = ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu"];

    #[test]
    fn apple_cpu_disabling_neon_clears_dependent_extensions() {
        for triple in AARCH64_TARGETS {
            assert!(beyond_cpu(triple, "apple-m4", "-neon").is_empty(), "{triple}");
            assert!(beyond_cpu(triple, "apple-m4", "+bf16,-neon,+neon").is_empty(), "{triple}");
        }
    }

    #[test]
    fn apple_cpu_disabling_fp_also_disables_neon_extensions() {
        for triple in AARCH64_TARGETS {
            assert!(beyond_cpu(triple, "apple-m4", "-fp-armv8").is_empty(), "{triple}");
            assert_eq!(beyond_cpu(triple, "apple-m4", "+mte,+i8mm,-fp-armv8"), ["mte"]);
        }
    }

    #[test]
    fn apple_cpu_later_features_can_restore_one_extension() {
        for triple in AARCH64_TARGETS {
            assert_eq!(beyond_cpu(triple, "apple-m4", "-neon,+bf16"), ["bf16"]);
            assert_eq!(beyond_cpu(triple, "apple-m4", "-fp-armv8,+i8mm"), ["i8mm"]);
            assert_eq!(beyond_cpu(triple, "apple-m4", "-neon,+bf16,-fp-armv8,+i8mm"), ["i8mm"]);
        }
    }

    #[test]
    fn apple_cpu_mte_is_independent_of_neon() {
        for triple in AARCH64_TARGETS {
            for cpu in ["apple-m5", "apple-a19"] {
                assert_eq!(beyond_cpu(triple, cpu, "-neon"), ["mte"]);
                assert_eq!(beyond_cpu(triple, cpu, "-fp-armv8"), ["mte"]);
                assert!(beyond_cpu(triple, cpu, "-neon,-mte").is_empty());
            }
        }
    }

    #[test]
    fn apple_cpu_stable_names_without_a_feature_list() {
        for triple in AARCH64_TARGETS {
            let target = Target::parse(triple).unwrap();
            let on = |cpu| {
                let attrs = [Attr::KeyValue("target-cpu", cpu)];
                let features = enabled(target.arch, attrs.iter());
                beyond_baseline(&target, &features)
                    .map(|f| f.as_slice().to_vec())
                    .unwrap_or_default()
            };
            for cpu in ["apple-m1", "apple-a14", "apple-latest", "apple-m6"] {
                assert!(on(cpu).is_empty(), "{cpu}");
            }
            for cpu in [
                "apple-a15",
                "apple-a16",
                "apple-a17",
                "apple-a18",
                "apple-m2",
                "apple-m3",
                "apple-m4",
                "apple-s9",
                "apple-s10",
            ] {
                assert_eq!(on(cpu), ["bf16", "i8mm"], "{cpu}");
            }
            for cpu in ["apple-a19", "apple-m5"] {
                assert_eq!(on(cpu), ["bf16", "i8mm", "mte"], "{cpu}");
            }
        }
    }

    #[test]
    fn aarch64() {
        assert!(beyond("aarch64-unknown-linux-gnu", "+fp-armv8,+neon,+outline-atomics,+v8a,-fmv").is_empty());
        assert_eq!(beyond("aarch64-unknown-linux-gnu", "+crc,+fp-armv8,+fullfp16,+lse,+neon,+v8.1a"), ["crc", "fp16", "lse"]);
        assert_eq!(beyond("arm64-apple-macosx15.0.0", "+aes,+crc,+i8mm,+neon,+sha3,+v8.5a,+zcm"), ["i8mm"]);
    }
}
