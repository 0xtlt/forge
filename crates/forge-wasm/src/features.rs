//! The WebAssembly features Forge's wasm32 code needs.
//!
//! Forge targets WebAssembly 2.0, as rustc's wasm32 targets do by default,
//! and has no WebAssembly 1.0 (MVP) code generation: `memory.copy` and
//! `memory.fill`, the sign-extension and saturating conversion operators,
//! multiple results and the relocatable table index of `call_indirect` are
//! used whatever the flags say, and [`crate::object`] declares them in the
//! `target_features` section. A build whose `-C target-cpu` or
//! `-C target-feature` leaves one of [`REQUIRED`] off is therefore not
//! Forge's to compile: the front-end gives it to LLVM, and the codegen
//! backend refuses it.

/// The features Forge's wasm32 code uses or declares unconditionally.
/// `bulk-memory-opt` (`memory.copy`, `memory.fill`) and
/// `call-indirect-overlong` are the parts of `bulk-memory` and
/// `reference-types` that LLVM also names on their own.
pub const REQUIRED: [&str; 8] = [
    "bulk-memory",
    "bulk-memory-opt",
    "call-indirect-overlong",
    "multivalue",
    "mutable-globals",
    "nontrapping-fptoint",
    "reference-types",
    "sign-ext",
];

/// Which of [`REQUIRED`] a build leaves on (see [`resolve`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resolved([bool; REQUIRED.len()]);

impl Resolved {
    /// Is `feature`, one of [`REQUIRED`], on? `false` for any other name.
    pub fn has(&self, feature: &str) -> bool {
        REQUIRED.iter().position(|name| *name == feature).is_some_and(|index| self.0[index])
    }

    /// The first of [`REQUIRED`] that is off, if any: the build asks for
    /// less than WebAssembly 2.0.
    pub fn missing(&self) -> Option<&'static str> {
        REQUIRED.iter().zip(self.0).find_map(|(name, on)| (!on).then_some(*name))
    }

    fn set(&mut self, feature: &str, on: bool) {
        if let Some(index) = REQUIRED.iter().position(|name| *name == feature) {
            self.0[index] = on;
        }
    }
}

/// Resolves [`REQUIRED`] as LLVM does for `-C target-cpu=<cpu>` and the
/// comma-separated `+feature` / `-feature` lists of `feature_lists`, given
/// in the order they apply (the target's own features, then each
/// `-C target-feature`): the last mention of a feature wins.
///
/// Only `generic` and `bleeding-edge` start with all of them on. `lime1`
/// has `bulk-memory-opt` and `call-indirect-overlong` without `bulk-memory`
/// and `reference-types`, so it is missing those two until the lists turn
/// them on. `mvp` starts with all of them off, and so does a name LLVM does
/// not know for WebAssembly (`native`, a typo): LLVM ignores it and enables
/// nothing.
///
/// As in LLVM, `+bulk-memory` turns `bulk-memory-opt` on and
/// `+reference-types` turns `call-indirect-overlong` on. Turning either half
/// off is enough to be missing: what such a build may still use is LLVM's to
/// decide.
pub fn resolve<'a>(cpu: &str, feature_lists: impl IntoIterator<Item = &'a str>) -> Resolved {
    let mut resolved = match cpu {
        // LLVM reads an empty name as `generic`.
        "" | "generic" | "bleeding-edge" => Resolved([true; REQUIRED.len()]),
        "lime1" => {
            let mut lime1 = Resolved([true; REQUIRED.len()]);
            lime1.set("bulk-memory", false);
            lime1.set("reference-types", false);
            lime1
        }
        _ => Resolved([false; REQUIRED.len()]),
    };
    for feature in feature_lists.into_iter().flat_map(|list| list.split(',')) {
        let feature = feature.trim();
        let (on, name) = match feature.as_bytes().first() {
            Some(b'+') => (true, &feature[1..]),
            Some(b'-') => (false, &feature[1..]),
            _ => continue,
        };
        resolved.set(name, on);
        if on {
            match name {
                "bulk-memory" => resolved.set("bulk-memory-opt", true),
                "reference-types" => resolved.set("call-indirect-overlong", true),
                _ => {}
            }
        }
    }
    resolved
}

#[cfg(test)]
mod tests {
    use super::*;

    fn missing(cpu: &str, lists: &[&str]) -> Option<&'static str> {
        resolve(cpu, lists.iter().copied()).missing()
    }

    #[test]
    fn default_cpus_and_unrelated_features_keep_webassembly_2() {
        for cpu in ["generic", "bleeding-edge", ""] {
            assert_eq!(missing(cpu, &[]), None, "{cpu}");
            assert_eq!(missing(cpu, &["", "+simd128"]), None, "{cpu}");
            assert_eq!(missing(cpu, &["-simd128,+relaxed-simd", "+atomics,-tail-call"]), None, "{cpu}");
        }
        let all = resolve("generic", []);
        assert!(REQUIRED.iter().all(|feature| all.has(feature)));
        assert!(!all.has("simd128"));
    }

    #[test]
    fn mvp_needs_every_feature_back() {
        assert_eq!(missing("mvp", &[]), Some("bulk-memory"));
        let none = resolve("mvp", []);
        assert!(REQUIRED.iter().all(|feature| !none.has(feature)));
        // rustc's `wasm32v1-none`: `mvp` and `+mutable-globals`.
        let v1 = resolve("mvp", ["+mutable-globals"]);
        assert!(v1.has("mutable-globals") && !v1.has("sign-ext"));
        assert_eq!(v1.missing(), Some("bulk-memory"));
        // `+bulk-memory` and `+reference-types` bring their halves.
        let back = "+bulk-memory,+multivalue,+mutable-globals,+nontrapping-fptoint,+reference-types,+sign-ext";
        assert_eq!(missing("mvp", &[back]), None);
        assert_eq!(missing("mvp", &["+mutable-globals", back]), None);
        assert_eq!(missing("mvp", &[&back.replace("+sign-ext", "+simd128")]), Some("sign-ext"));
        assert_eq!(missing("mvp", &[&back.replace("+bulk-memory", "+bulk-memory-opt")]), Some("bulk-memory"));
        assert_eq!(missing("mvp", &[&back.replace("+reference-types", "+call-indirect-overlong")]), Some("reference-types"));
    }

    #[test]
    fn lime1_needs_bulk_memory_and_reference_types_back() {
        assert_eq!(missing("lime1", &[]), Some("bulk-memory"));
        assert_eq!(missing("lime1", &["+simd128"]), Some("bulk-memory"));
        let lime1 = resolve("lime1", []);
        for feature in REQUIRED {
            assert_eq!(lime1.has(feature), !matches!(feature, "bulk-memory" | "reference-types"), "{feature}");
        }
        assert_eq!(missing("lime1", &["+bulk-memory"]), Some("reference-types"));
        assert_eq!(missing("lime1", &["+reference-types"]), Some("bulk-memory"));
        assert_eq!(missing("lime1", &["+bulk-memory,+reference-types"]), None);
        assert_eq!(missing("lime1", &["+bulk-memory", "+reference-types"]), None);
        assert_eq!(missing("lime1", &["+bulk-memory,+reference-types,-sign-ext"]), Some("sign-ext"));
    }

    #[test]
    fn unknown_cpus_start_like_mvp() {
        let back = "+bulk-memory,+multivalue,+mutable-globals,+nontrapping-fptoint,+reference-types,+sign-ext";
        for cpu in ["native", "genric", "apple-m1", "MVP", "bleeding_edge"] {
            assert_eq!(missing(cpu, &[]), Some("bulk-memory"), "{cpu}");
            assert_eq!(missing(cpu, &["+simd128"]), Some("bulk-memory"), "{cpu}");
            assert_eq!(resolve(cpu, []), resolve("mvp", []), "{cpu}");
            assert_eq!(missing(cpu, &["+bulk-memory,+reference-types"]), Some("multivalue"), "{cpu}");
            assert_eq!(missing(cpu, &[back]), None, "{cpu}");
        }
    }

    #[test]
    fn each_feature_turned_off_is_missing() {
        for feature in REQUIRED {
            for cpu in ["generic", "bleeding-edge"] {
                assert_eq!(missing(cpu, &[&format!("-{feature}")]), Some(feature), "{cpu}");
                assert_eq!(missing(cpu, &["+simd128", &format!("+simd128, -{feature} ")]), Some(feature), "{cpu}");
            }
            let lime1 = format!("+bulk-memory,+reference-types,-{feature}");
            assert_eq!(missing("lime1", &[&lime1]), Some(feature), "lime1");
        }
        // The issue's own flags.
        assert_eq!(missing("generic", &["-bulk-memory,-bulk-memory-opt"]), Some("bulk-memory"));
    }

    #[test]
    fn the_last_mention_of_a_feature_wins() {
        assert_eq!(missing("generic", &["-bulk-memory,+bulk-memory"]), None);
        assert_eq!(missing("generic", &["+bulk-memory,-bulk-memory"]), Some("bulk-memory"));
        assert_eq!(missing("generic", &["-sign-ext", "+sign-ext"]), None);
        assert_eq!(missing("generic", &["+sign-ext", "-sign-ext"]), Some("sign-ext"));
        // The target's features come first, the command line's after.
        assert_eq!(missing("generic", &["+multivalue", "-multivalue", "+multivalue"]), None);
        // Each half answers for itself once named.
        assert_eq!(missing("generic", &["-bulk-memory-opt,+bulk-memory"]), None);
        assert_eq!(missing("generic", &["+bulk-memory,-bulk-memory-opt"]), Some("bulk-memory-opt"));
        assert_eq!(missing("generic", &["-reference-types,-call-indirect-overlong,+reference-types"]), None);
    }
}
