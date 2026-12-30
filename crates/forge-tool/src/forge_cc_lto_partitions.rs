//! Reuse a relocatable object only when its entire optimization domain is
//! unchanged. No facts cross a component boundary: every direct callee is in
//! the key, and a new edge changes the component before any hit is accepted.

use super::*;
use forge_lto::partition::{self, Component, Policy};

enum Work {
    Hit(Vec<u8>),
    Miss(Vec<Input>),
}

impl LinkCache<'_> {
    fn key(&self, objects: &[Object], part: &Component) -> Option<String> {
        let mut h = Hasher::derive_key("forge cc closed LTO component v1");
        h.field(self.settings);
        if let Some(plan) = self.plan {
            h.field(serde_json::to_vec(&(plan.target, plan.exports, plan.required)).ok()?);
        }
        h.field(&part.roots);
        for &i in &part.members {
            // Includes the native ABI and the full framed IR: level and size
            // policy, target features, signatures, attributes and bodies.
            h.field(&objects[i].bytes);
        }
        Some(h.hex())
    }

    fn prepare(&self, objects: &[Object], part: &Component, key: &str) -> Option<(Policy, Work)> {
        if let Some(hit) = self.store.manifests(key).find_map(|(path, m)| {
            let [out] = m.outputs.as_slice() else { return None };
            let record = self.store.read_replay(&m.stderr).ok()?;
            let (identity, digest, policy): (&str, &str, Policy) = serde_json::from_slice(&record).ok()?;
            if identity != key || digest != out.sha {
                return None;
            }
            // read_blob verifies BLAKE3, including for compressed objects.
            let bytes = self.store.read_blob(&out.sha).ok()?;
            if bytes.len() as u64 != out.size { return None; }
            self.store.touch(&path);
            Some((policy, Work::Hit(bytes)))
        }) {
            return Some(hit);
        }

        let mut policy = None;
        let mut inputs = Vec::new();
        for &i in &part.members {
            let o = &objects[i];
            let payload = forge::read_ir_payload(&o.bytes)?;
            if c_payload::sidecars(payload).ok()?.len() != 1 || !ordinary_object(&o.bytes) {
                return None;
            }
            let module = read_member(payload).ok()??;
            let flags = partition::policy(&module, &o.symbols)?;
            if policy.replace(flags).is_some_and(|p| p != flags) {
                return None;
            }
            inputs.push(Input { name: o.name.clone(), symbols: o.symbols.clone(), module: Some(module) });
        }
        Some((policy?, Work::Miss(inputs)))
    }

    pub(super) fn partitions(&self, objects: &[Object], target: &Target, visible: &Visible) -> Result<Option<Optimized>, String> {
        let mut symbols = Vec::with_capacity(objects.len());
        for o in objects {
            let lto = o.ours && forge::read_ir_payload(&o.bytes).is_some();
            // Archive extraction and joined inputs keep the whole-program path.
            if lto && o.argument.is_none() { return Ok(None); }
            symbols.push((&o.symbols, lto));
        }
        if symbols.iter().filter(|(_, lto)| *lto).count() < 2 { return Ok(None); }
        let Some(parts) = partition::components(&symbols, visible) else { return Ok(None) };

        // Validate the entire cut before emitting anything. A cached proof
        // covers exactly one ordered group and its current visibility map.
        let mut common = None;
        let mut jobs = Vec::new();
        for part in parts {
            let Some(key) = self.key(objects, &part) else { return Ok(None) };
            let Some((policy, work)) = self.prepare(objects, &part, &key) else { return Ok(None) };
            if common.replace(policy).is_some_and(|p| p != policy) { return Ok(None); }
            jobs.push((part, key, policy, work));
        }

        let mut report = Report::default();
        let mut replacements = Vec::new();
        let (mut hits, mut restored) = (0, 0);
        for (part, key, policy, work) in jobs {
            go_on()?;
            let first = part.members[0];
            let path = self.scratch.join(format!("forge-lto-{first}.o"));
            let internal = part.roots.iter().filter(|&&b| b == 0).count();
            match work {
                Work::Hit(bytes) => {
                    write_object(&path, &bytes).map_err(|e| e.to_string())?;
                    hits += 1;
                    restored += part.roots.len();
                }
                Work::Miss(inputs) => {
                    let started = Instant::now();
                    let names = inputs.iter().flat_map(|i| &i.symbols.strong).zip(&part.roots)
                        .filter(|&(_, &root)| root != 0).map(|(name, _)| name.clone()).collect();
                    let roots = Visible { names, ..*visible };
                    let bodies = BodyScope::new(self.store, self.settings, self.output, self.plan).map(|mut scope| {
                        scope.key.field("closed component");
                        scope.key.field(&objects[first].symbols.strong[0]);
                        scope.key.field(&part.roots);
                        scope.key.field(policy);
                        scope
                    });
                    let (result, object, _) = guarded_compile(inputs, target.clone(), roots, bodies)?;
                    if result.merged.len() != part.members.len() || result.internalized != internal
                        || result.functions != part.roots.len() || !closed_output(&object, part.roots.len() - internal)
                    {
                        return Ok(None);
                    }
                    write_object(&path, &object).map_err(|e| e.to_string())?;
                    let hashed = HashedBytes::new(object);
                    if let Ok(record) = serde_json::to_string(&(&key, hashed.sha(), policy)) {
                        save_hashed(self.store, &key, &path, hashed, &record, started.elapsed().as_millis() as u64);
                    }
                }
            }
            report.functions += part.roots.len();
            report.internalized += internal;
            report.merged.extend_from_slice(&part.members);
            replacements.push((path, part.members));
        }
        report.merged.sort_unstable();
        Ok(Some(Optimized { report, replacements, hits, restored }))
    }
}

fn ordinary_object(bytes: &[u8]) -> bool {
    let Ok(file) = object::File::parse(bytes) else { return false };
    file.kind() == object::ObjectKind::Relocatable && file.comdats().next().is_none()
        && file.symbols().all(|s| !s.is_weak() && !s.is_common()
            && !(file.format() == object::BinaryFormat::MachO && s.is_undefined() && s.address() != 0)
            && (s.is_local() || s.is_undefined() || s.kind() == object::SymbolKind::Text && s.scope() == object::SymbolScope::Dynamic)
            && !matches!(s.flags(), object::SymbolFlags::MachO { n_desc } if n_desc & object::macho::N_ALT_ENTRY != 0))
}

/// program::link and Program::check verified the names. Also reject any new
/// runtime imports, weak definitions or sections introduced by codegen.
fn closed_output(bytes: &[u8], exports: usize) -> bool {
    Symbols::read(bytes).is_some_and(|s| {
        s.strong.len() == exports && s.weak.is_empty() && s.used.is_empty() && !s.constructors && s.sections.is_empty()
    })
}
