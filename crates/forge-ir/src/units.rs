//! Where the definitions of a merged module come from, to write it as one
//! object per codegen unit again.

/// The codegen units that were merged into a module.
///
/// The optimizer wants a crate in one module, and the linker wants it in
/// several objects: it loads an archive member as a whole, so a definition
/// nothing refers to must not be in the object of one that is referred to,
/// unless the codegen unit already put them together. The functions' units
/// are in [`ModuleDecls::home`](crate::ModuleDecls::home), as indices of
/// [`Units::names`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize)]
pub struct Units {
    /// The names of the units, in the order of the merge.
    pub names: Vec<String>,
    /// The unit of each data object, sorted by name. Not in it: anonymous
    /// constants, and names that several units define.
    datas: Vec<(String, u32)>,
    /// What keeps the names of this crate's local symbols apart from other
    /// crates' once several of its objects share them. Upper case
    /// hexadecimal digits: demanglers drop a `.llvm.` suffix made of them.
    pub tag: String,
}

impl Units {
    /// `datas`: every data object that a unit defines under a name of its
    /// own, with the unit.
    pub fn new(names: Vec<String>, mut datas: Vec<(String, u32)>, tag: String) -> Self {
        datas.sort_unstable();
        let mut kept: Vec<(String, u32)> = Vec::with_capacity(datas.len());
        for run in datas.chunk_by(|a, b| a.0 == b.0) {
            if let [one] = run {
                kept.push(one.clone());
            }
        }
        Self { names, datas: kept, tag }
    }

    /// The unit that defines the data object `name`, when it is only one.
    pub fn of_data(&self, name: &str) -> Option<u32> {
        let i = self.datas.binary_search_by(|(n, _)| n.as_str().cmp(name)).ok()?;
        Some(self.datas[i].1)
    }
}
