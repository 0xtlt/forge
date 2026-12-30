//! `!dbg` attachments to Forge line tables (`Function::locs`, `DebugFunc`).

use forge_ir::{DebugFunc, DebugInfo, DebugLevel, FuncId, pack_loc};
use rustc_hash::FxHashMap;

use super::consts::decode_cstring;
use crate::ast::{self, Module};

/// Line-table state of one module.
pub(crate) struct DebugCx {
    enabled: bool,
    name: String,
    comp_dir: String,
    files: Vec<String>,
    file_index: FxHashMap<String, u32>,
    /// `DIFile` metadata id to index in `files`.
    difile: FxHashMap<u32, Option<u32>>,
    /// `DILocation` metadata id to packed location.
    locs: FxHashMap<u32, u64>,
    funcs: Vec<DebugFunc>,
}

fn md_string(s: Option<&str>) -> String {
    s.map(|s| String::from_utf8_lossy(&decode_cstring(s)).into_owned()).unwrap_or_default()
}

impl DebugCx {
    pub fn new(m: &Module<'_>) -> Self {
        let enabled = !m.debug.compile_units.is_empty() && m.functions.iter().any(|f| f.dbg.is_some());
        let (mut name, mut comp_dir) = (String::new(), String::new());
        // The module's own unit comes first: swiftc writes one more for each
        // Clang module it uses.
        let own = m.debug.compile_units.iter().filter_map(|(id, cu)| Some((*id, cu.file?))).min();
        if let Some(file) = own.and_then(|(_, f)| m.debug.files.get(&f)) {
            name = md_string(file.filename);
            comp_dir = md_string(file.directory);
        }
        if name.is_empty() {
            name = m.source_filename.map(|s| md_string(Some(s))).unwrap_or_default();
        }
        DebugCx {
            enabled,
            name,
            comp_dir,
            files: Vec::new(),
            file_index: FxHashMap::default(),
            difile: FxHashMap::default(),
            locs: FxHashMap::default(),
            funcs: Vec::new(),
        }
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Where the function entries stand, for [`reset`](Self::reset).
    pub fn mark(&self) -> usize {
        self.funcs.len()
    }

    /// Forgets the function entries added since `mark` (a body that was not
    /// kept). Files and locations stay: they only describe the source.
    pub fn reset(&mut self, mark: usize) {
        self.funcs.truncate(mark);
    }

    fn file(&mut self, m: &Module<'_>, id: u32) -> Option<u32> {
        if let Some(&f) = self.difile.get(&id) {
            return f;
        }
        let idx = m.debug.files.get(&id).map(|f| {
            let name = md_string(f.filename);
            let dir = md_string(f.directory);
            let path = if name.starts_with('/') || dir.is_empty() { name } else { format!("{dir}/{name}") };
            let next = self.files.len() as u32;
            *self.file_index.entry(path.clone()).or_insert_with(|| {
                self.files.push(path);
                next
            })
        });
        self.difile.insert(id, idx);
        idx
    }

    /// The packed location of a `!dbg` attachment (0: none).
    pub fn loc(&mut self, m: &Module<'_>, dbg: Option<u32>) -> u64 {
        let Some(id) = dbg else { return 0 };
        if !self.enabled {
            return 0;
        }
        if let Some(&l) = self.locs.get(&id) {
            return l;
        }
        let l = match m.debug.locations.get(&id) {
            Some(loc) => {
                let file = loc.scope.and_then(|s| m.debug.scope_file(s)).and_then(|f| self.file(m, f));
                match file {
                    Some(file) if loc.line != 0 => pack_loc(file, loc.line, loc.column),
                    _ => 0,
                }
            }
            None => 0,
        };
        self.locs.insert(id, l);
        l
    }

    /// Records the subprogram of a lowered function.
    pub fn add_func(&mut self, m: &Module<'_>, id: FuncId, f: &ast::Function<'_>, linkage_name: &str) {
        if !self.enabled {
            return;
        }
        let Some(sp) = f.dbg.and_then(|d| m.debug.subprograms.get(&d)) else { return };
        let Some(file) = sp.file.and_then(|fid| self.file(m, fid)) else { return };
        let name = md_string(sp.name);
        self.funcs.push(DebugFunc {
            func: id,
            name: if name.is_empty() { linkage_name.to_string() } else { name },
            linkage_name: linkage_name.to_string(),
            file,
            line: sp.line,
        });
    }

    /// Installs the line tables in `out`.
    pub fn finish(&mut self, out: &mut forge_ir::Module) {
        if !self.enabled || self.funcs.is_empty() {
            return;
        }
        let mut funcs = std::mem::take(&mut self.funcs);
        funcs.sort_by_key(|f| f.func);
        out.decls.debug = Some(Box::new(DebugInfo {
            producer: "forge (llvm-ir)".to_string(),
            name: self.name.clone(),
            comp_dir: self.comp_dir.clone(),
            files: std::mem::take(&mut self.files),
            funcs,
            vars: Vec::new(),
            level: DebugLevel::LineTablesOnly,
        }));
    }
}
