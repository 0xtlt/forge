//! Caller-only import for Hub images with Swift or Objective-C metadata.
//! Replay the reference command, replacing only validated callers.
use super::*;
use forge_lto::{import, swift};
use object::macho::{ARM64_RELOC_BRANCH26, MH_EXECUTE, MH_TWOLEVEL};
use object::read::macho::{MachOFile64, Nlist};

pub(super) struct Inputs<'a> {
    plan: HubLink<'a>,
    objects: &'a [Object],
    native: &'a [String],
    units: BTreeMap<usize, &'a Body>,
    callers: BTreeMap<usize, ir::Module>,
}

fn decode(o: &Object, language: &str) -> Result<ir::Module, String> {
    let payload = forge::read_ir_payload(&o.bytes).ok_or("missing IR")?;
    let units = c_payload::sidecars(payload).map_err(|e| e.to_string())?;
    let [(lang, sidecar)] = units.as_slice() else { return Err("expected one translation unit".into()) };
    // Swift currently writes the C payload tag. Only the Hub manifest
    // identifies a Swift source. Never infer it from that tag or a section.
    use c_payload::SourceLang;
    if !matches!((language, lang), ("swift" | "c" | "objc", SourceLang::C) | ("cpp" | "objcpp", SourceLang::Cxx) | ("zig", SourceLang::Zig)) {
        return Err("incorrect embedded language".into());
    }
    let m = forge_lto::symbols::read_unit(sidecar)?;
    if m.decls.ptr_32 || !m.decls.home.is_empty() {
        return Err("unsupported translation unit".into());
    }
    Ok(m)
}

fn simplify(mut module: ir::Module, object: &Object) -> Result<ir::Module, String> {
    let triple = Target::of(std::iter::once(object), true)?.triple;
    super::super::hub_codegen(move || {
        forge_opt::optimize_module_hooked_for_target(
            &mut module, forge_opt::OptLevel::O2, None, &triple, forge_opt::InlinePolicy::Default,
        );
        ir::verify::verify_module(&module).map_err(|e| e.to_string())?;
        Ok(module)
    }).map_err(|e| e.reason)?
}

impl<'a> Inputs<'a> {
    pub(super) fn new(plan: HubLink<'a>, objects: &'a [Object], native: &'a [String], has_rust: bool) -> Result<Option<Self>, String> {
        let mut units = BTreeMap::new();
        let mut callers = BTreeMap::new();
        for (i, o) in objects.iter().enumerate() {
            let Some(at) = o.argument else { continue };
            let Some(body) = plan.bodies.iter().find(|b| b.path == Path::new(&native[at]) && b.ir) else { continue };
            units.insert(i, body);
            if body.language == "swift" {
                let special = o.symbols.sections.keys().any(|key| swift::requires_owner(key.rsplit(',').next().unwrap_or(key)));
                let file = MachOFile64::<object::LittleEndian>::parse(&*o.bytes).map_err(|e| e.to_string())?;
                if special || file.macho_symbol_table().iter().any(|s| s.n_desc(file.endian()) & object::macho::N_ALT_ENTRY != 0)
                {
                    callers.insert(i, decode(o, "swift")?);
                }
            }
        }
        // Preserve whole-program fusion whenever at least two ordinary
        // inputs can participate. Swift metadata owners already require
        // caller replacement, independently of any Objective-C leaf.
        let ordinary = units.values().filter(|u| !u.objc()).count();
        if callers.is_empty() && (ordinary == units.len() || ordinary + usize::from(has_rust) >= 2) {
            return Ok(None);
        }
        // Even a plain Objective-C export has a constant NSString for
        // its error domain. Never move or duplicate its metadata graph.
        let owners: HashSet<_> = units.iter().filter(|(_, b)| b.objc())
            .flat_map(|(&i, _)| objects[i].symbols.strong.iter()).collect();
        if !owners.is_empty() {
            for (&i, unit) in &units {
                if matches!(unit.language.as_str(), "swift" | "c" | "zig" | "cpp")
                    && objects[i].symbols.used.iter().any(|name| owners.contains(name))
                {
                    callers.insert(i, decode(&objects[i], &unit.language)?);
                }
            }
        }
        Ok(Some(Self { plan, objects, native, units, callers }))
    }

    pub(super) fn link(self, launch: &Launch<'_>, store: &Store, output: &Path, scratch: &Path, first: &First, visible: &Visible) -> Result<(), String> {
        if visible.exported || first.options.depfile.is_some() || first.options.map.is_some() || self.plan.required && self.plan.index.is_some() {
            return Err("leaf import requires a non-interposable executable without required Rust fusion".into());
        }
        let reference = Dynamic::read(&first.program, true)?;
        let resolution = Resolution::read(&first.program, self.objects).map_err(|e| e.to_string())?;
        let mut link = self.native.to_vec();
        let mut replacements = BTreeMap::new();
        let mut result = Participation::default();
        let mut sources = BTreeSet::new();
        let mut owners = BTreeMap::new();
        let mut messages = vec![];
        let mut providers = vec![];
        for (&i, &unit) in &self.units {
            if self.callers.contains_key(&i) || !unit.provider
                || !matches!(unit.language.as_str(), "c" | "cpp" | "objc" | "objcpp" | "zig")
            {
                continue;
            }
            let o = &self.objects[i];
            let mut provider = decode(o, &unit.language)?;
            if !provider.decls.data_aliases.is_empty() || !provider.decls.func_aliases.is_empty() {
                return Err(format!("{} has unverified aliases", unit.module));
            }
            program::check_unit(&provider, &o.symbols)?;
            if matches!(unit.language.as_str(), "cpp" | "objc" | "objcpp") {
                // Simplify the checked function pointer and generated try
                // locally. Only the resulting closed computation is offered
                // to the importer. The original owner is never rewritten.
                provider = simplify(provider, o)?;
            }
            providers.push((i, unit, provider));
        }
        for (i, mut module) in self.callers {
            let caller = &self.objects[i];
            let unit = self.units[&i];
            swift::check_aliases(&caller.bytes, &module).map_err(|e| e.to_string())?;
            program::check_unit(&module, &caller.symbols)?;
            let level = program::level(&module);
            if unit.language != "swift" {
                // In the unoptimized C payload the static import adapter
                // still owns the call. Resolve it to the real caller before
                // matching the two objects' branch relocations.
                module = simplify(module, caller)?;
            }
            let target = Target::of(std::iter::once(caller), true)?;
            let settings = link_settings(&target, visible).ok_or("unknown LTO settings")?;
            let mut policy = Hasher::derive_key("forge hub leaf import v2");
            policy.field(&settings);
            policy.field(&unit.module);
            policy.field(
                serde_json::to_vec(&(self.plan.target, self.plan.required, self.plan.exports)).map_err(|e| e.to_string())?,
            );
            let settings = policy.hex();
            let mut key = Hasher::derive_key("forge hub leaf caller v2");
            key.field(&unit.language);
            key.field(&settings);
            key.field(&unit.digest);
            let start = result.edges.len();
            for (j, provider, m) in &providers {
                let eligible = |name: &str| {
                    (!provider.objc() || name.starts_with("fh1_"))
                        && resolution.final_names.contains(name)
                        && self.objects[*j].symbols.strong.iter().any(|n| n == name)
                        && !visible.names.contains(name)
                        && !program::is_runtime(name)
                };
                let edges = if provider.objc() {
                    import::objc_leaves(&mut module, m, eligible)?
                } else {
                    import::leaves(&mut module, m, eligible)?
                };
                for edge in edges {
                    if edge.refusal.is_none() {
                        owners.insert(edge.callee.clone(), &provider.path);
                        key.field(&provider.language);
                        key.field(&provider.digest);
                        key.field(&edge.callee);
                    }
                    result.edges.push(Edge {
                        module: unit.module.clone(),
                        caller: edge.caller,
                        provider: provider.module.clone(),
                        callee: edge.callee,
                        status: if edge.refusal.is_none() { "imported" } else { "native" },
                        reason: edge.refusal,
                    });
                }
            }
            let edges = &mut result.edges[start..];
            if !edges.iter().any(|e| e.status == "imported") {
                continue;
            }
            let path = scratch.join(format!("caller-{i}.o"));
            let scope = BodyScope::new(store, &settings, "", Some(self.plan));
            let swift = unit.language == "swift";
            let (after, hit) = emit(store, &key.hex(), &path, &caller.bytes, swift, move || {
                codegen(module, target, level, scope, Codegen::Caller { swift }).map(|(bytes, _)| bytes)
            })?;
            let before = transfers(&caller.bytes).map_err(|e| e.to_string())?;
            for edge in edges.iter_mut().filter(|e| e.status == "imported") {
                if !before.get(&edge.caller).is_some_and(|calls| calls.contains(&edge.callee))
                    || !after.get(&edge.caller).is_some_and(|calls| !calls.contains(&edge.callee))
                {
                    edge.status = "native";
                    edge.reason = Some("call elimination not proven".into());
                } else {
                    sources.insert(owners[&edge.callee]);
                }
            }
            let count = edges.iter().filter(|e| e.status == "imported").count();
            if count == 0 {
                continue;
            }
            link[caller.argument.unwrap()] = text(&path)?;
            replacements.insert(path, caller.loaded.clone());
            result.imported.insert(unit.path.clone());
            messages.push(format!(
                "link-time optimization: {} {} imported {count} direct calls{}",
                unit.language, unit.module,
                if hit { " (cached)" } else { "" }
            ));
        }
        if replacements.is_empty() {
            let why = result.edges.iter().find_map(|e| e.reason.as_deref()).unwrap_or("no direct calls to eligible providers");
            let kind = if self.units.values().any(|u| u.objc()) { "Objective-C" } else { "Swift" };
            let error = format!("no {kind} leaf import: {why}");
            let _ = self.plan.result.set(result);
            return Err(error);
        }
        if self.plan.required
            && let Some(unit) = self.units.values().find(|u| !result.imported.contains(&u.path) && !sources.contains(&u.path))
        {
            return Err(format!("{} did not participate in leaf import", unit.module));
        }
        go_on()?;
        let list = LoadList { darwin: true, map: scratch.join("final.map"), scratch };
        let out = list.optimized(launch, &link, true, first.replay)?;
        go_on()?;
        if !out.status.success() {
            return Err(format!("caller replacement link failed: {}", String::from_utf8_lossy(&out.stderr)));
        }
        let mut loaded = list.read(&out)?;
        for item in &mut loaded {
            if item.member.is_none()
                && let Some(original) = replacements.remove(&item.path)
            {
                *item = original;
            }
        }
        // A one-for-one substitution permits an even stricter check than a
        // merge. Keep every member and constructor at its exact old position.
        if !replacements.is_empty() || loaded != first.loaded {
            return Err("leaf import changed the load order".into());
        }
        let image = Dynamic::read(output, true)?;
        check_dynamic(&image, &reference, self.objects)?;
        if image != reference || imports(output)? != imports(&first.program)? {
            return Err("leaf import changed exports, imports, libraries or image metadata".into());
        }
        for message in messages {
            launch.say(&message);
        }
        let _ = self.plan.result.set(result);
        Ok(())
    }
}

/// A merged pair participated in the same optimization. This records
/// participation only. The linked images provide the inline proof.
pub(super) fn merged_edges(plan: HubLink<'_>, objects: &[Object], native: &[String], merged: &[usize]) -> Vec<Edge> {
    let mut edges = vec![];
    let unit = |o: &Object| {
        let path = Path::new(&native[o.argument?]);
        plan.bodies.iter().find(|b| b.path == path)
    };
    for &i in merged {
        let Some(client) = unit(&objects[i]) else { continue };
        let Ok(calls) = transfers(&objects[i].bytes) else { continue };
        for (caller, targets) in calls {
            for callee in targets.into_iter().filter(|name| name.starts_with("fh1_")) {
                let mut owners = objects.iter().enumerate().filter(|(_, o)| o.symbols.strong.contains(&callee));
                let Some((j, owner)) = owners.next() else { continue };
                if i == j || owners.next().is_some() {
                    continue;
                }
                let Some(provider) = unit(owner) else { continue };
                let joined = merged.contains(&j);
                edges.push(Edge {
                    module: client.module.clone(),
                    caller: caller.clone(),
                    provider: provider.module.clone(),
                    callee,
                    status: if joined { "merged" } else { "native" },
                    reason: (!joined).then(|| "native provider".into()),
                });
            }
        }
    }
    edges
}

/// Bound a call by text symbols in the same section. Omit ambiguous
/// entries. Keeping a provider definition in the image says nothing about
/// whether a particular caller still transfers control to it.
type Transfers = BTreeMap<String, BTreeSet<String>>;

fn transfers(bytes: &[u8]) -> object::Result<Transfers> {
    let file = MachOFile64::<object::LittleEndian>::parse(bytes)?;
    let mut calls = Transfers::new();
    for section in file.sections().filter(|s| s.kind() == object::SectionKind::Text) {
        let mut labels = BTreeMap::new();
        for s in file.symbols().filter(|s| s.section_index() == Some(section.index())) {
            labels.entry(s.address()).and_modify(|l| *l = None).or_insert(Some(canonical_name(s.name()?, true)));
        }
        for name in labels.values().flatten() {
            calls.entry(name.clone()).or_default();
        }
        for &rel in section.macho_relocations()? {
            let r = rel.info(file.endian());
            if !r.r_extern || r.r_type != ARM64_RELOC_BRANCH26 || !r.r_pcrel || r.r_length != 2 {
                continue;
            }
            let at = section.address() + u64::from(r.r_address);
            if let Some((_, Some(name))) = labels.range(..=at).next_back() {
                let target = file.symbol_by_index(object::SymbolIndex(r.r_symbolnum as usize))?;
                calls.entry(name.clone()).or_default().insert(canonical_name(target.name()?, true));
            }
        }
    }
    Ok(calls)
}

// Include the library ordinal and weak-reference bits in n_desc.
fn imports(path: &Path) -> Result<BTreeSet<(String, u16)>, String> {
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    let file = MachOFile64::<object::LittleEndian>::parse(&*bytes).map_err(|e| e.to_string())?;
    file.symbols()
        .filter(|s| s.is_undefined())
        .map(|s| Ok((s.name().map_err(|e| e.to_string())?.to_owned(), s.macho_symbol().n_desc(file.endian()))))
        .collect()
}

struct Resolution {
    final_names: HashSet<String>,
}

impl Resolution {
    fn read(path: &Path, objects: &[Object]) -> Result<Self, Box<dyn std::error::Error>> {
        let bytes = fs::read(path)?;
        let file = MachOFile64::<object::LittleEndian>::parse(&*bytes)?;
        let h = file.macho_header();
        if h.filetype.get(file.endian()) != MH_EXECUTE
            || h.flags.get(file.endian()) & MH_TWOLEVEL == 0
            || file.architecture() != object::Architecture::Aarch64
        {
            return Err("leaf import requires a two-level arm64 executable".into());
        }
        // In a two-level executable a strong definition linked into this
        // image binds locally. Do not rely on external visibility alone.
        let mut final_names = HashSet::new();
        for symbol in
            file.symbols().filter(|s| s.is_definition() && !s.is_local() && !s.is_weak() && s.kind() == object::SymbolKind::Text)
        {
            final_names.insert(canonical_name(symbol.name()?, true));
        }
        let mut unique = HashSet::new();
        for o in objects {
            for name in o.symbols.defined() {
                if !unique.insert(name) {
                    final_names.remove(name);
                }
            }
            let file = MachOFile64::<object::LittleEndian>::parse(&*o.bytes)?;
            for section in file.sections() {
                if matches!(section.segment_name()?, Some("__DWARF" | "__LD")) || section.name()? == "__eh_frame" {
                    continue;
                }
                for &rel in section.macho_relocations()? {
                    let r = rel.info(file.endian());
                    if !r.r_extern || (r.r_type == ARM64_RELOC_BRANCH26 && r.r_pcrel && r.r_length == 2) {
                        continue;
                    }
                    let symbol = file.symbol_by_index(object::SymbolIndex(r.r_symbolnum as usize))?;
                    final_names.remove(&canonical_name(symbol.name()?, true));
                }
            }
        }
        for import in file.imports()? {
            final_names.remove(&canonical_name(std::str::from_utf8(import.name())?, true));
        }
        Ok(Self { final_names })
    }
}

fn emit(
    store: &Store,
    key: &str,
    path: &Path,
    before: &[u8],
    swift: bool,
    compile: impl FnOnce() -> Result<Vec<u8>, String> + Send + 'static,
) -> Result<(Transfers, bool), String> {
    let started = Instant::now();
    let check = |object: &[u8]| {
        swift::validate_caller(before, object, swift).map_err(|e| e.to_string())?;
        transfers(object).map_err(|e| e.to_string())
    };
    // A cached replacement is only a candidate. Its metadata must still
    // match the current owner. On a miss keep the normal guarded compile
    // and validate its result just as strictly before writing anything.
    for (manifest, m) in store.manifests(key) {
        let [output] = m.outputs.as_slice() else { continue };
        if m.crate_name != "native" || output.rel != "object" || output.exec || manifest.file_name() != Some(OsStr::new(&output.sha)) {
            continue;
        }
        let Ok(object) = store.read_blob(&output.sha) else { continue };
        if object.len() as u64 != output.size {
            continue;
        }
        let Ok(after) = check(&object) else { continue };
        write_object(path, &object).map_err(|e| e.to_string())?;
        store.touch(&manifest);
        return Ok((after, true));
    }
    let object = guarded(timeout(), compile).map_err(|f| {
        if f.expired {
            ir::threads::surrender();
        }
        f.reason
    })?;
    let after = check(&object)?;
    write_object(path, &object).map_err(|e| e.to_string())?;
    save(store, key, path, object, "", started.elapsed().as_millis() as u64);
    Ok((after, false))
}

#[cfg(test)]
mod tests {
    use super::*;
    use object::write::Object as Writer;
    use object::{Architecture, BinaryFormat, Endianness, SectionKind};

    fn caller(tag: u8) -> Vec<u8> {
        let mut obj = Writer::new(BinaryFormat::MachO, Architecture::Aarch64, Endianness::Little);
        let section = obj.add_section(b"__TEXT".to_vec(), b"__swift5_types".to_vec(), SectionKind::ReadOnlyData);
        obj.append_section_data(section, &[tag; 4], 4);
        obj.write().unwrap()
    }

    fn cached(label: &str, tag: u8) -> (Store, String, PathBuf) {
        let dir = store::test_dir(label);
        let store = Store::open(&dir.join("store")).unwrap();
        let key = crate::hash::hex_of(label.as_bytes());
        let path = dir.join("caller.o");
        let bytes = caller(tag);
        fs::write(&path, &bytes).unwrap();
        save(&store, &key, &path, bytes, "", 1).unwrap();
        fs::remove_file(&path).unwrap();
        (store, key, path)
    }

    #[test]
    fn cached_swift_caller_refreshes_its_manifest() {
        let (store, key, path) = cached("swift-caller-hit", 1);
        let manifest = store.manifests(&key).next().unwrap().0;
        let old = std::time::UNIX_EPOCH + std::time::Duration::from_secs(86_400);
        fs::File::options().write(true).open(&manifest).unwrap().set_modified(old).unwrap();
        let (_, hit) = emit(&store, &key, &path, &caller(1), true, || Err("unexpected compilation".into())).unwrap();
        assert!(hit);
        assert!(fs::metadata(manifest).unwrap().modified().unwrap() > old);
        assert_eq!(fs::read(path).unwrap(), caller(1));
    }

    #[test]
    fn inconsistent_cached_swift_caller_cannot_hide_a_bad_rebuild() {
        let (store, key, path) = cached("swift-caller-bad", 1);
        let (_, mut manifest) = store.manifests(&key).next().unwrap();
        manifest.outputs[0].size += 1;
        store.write_manifest(&key, &manifest.outputs[0].sha, &manifest).unwrap();
        let err = emit(&store, &key, &path, &caller(1), true, || Ok(caller(2))).unwrap_err();
        assert!(err.contains("Swift metadata"), "{err}");
        assert!(!path.exists());
    }

    #[test]
    fn incompatible_cached_swift_caller_is_recompiled() {
        let (store, key, path) = cached("swift-caller-change", 1);
        let (_, hit) = emit(&store, &key, &path, &caller(2), true, || Ok(caller(2))).unwrap();
        assert!(!hit);
        assert_eq!(fs::read(&path).unwrap(), caller(2));
        let (_, hit) = emit(&store, &key, &path, &caller(2), true, || Err("unexpected compilation".into())).unwrap();
        assert!(hit);
    }
}
