//! ELF thread-local access models, chosen per symbol as LLVM's `TargetMachine::getTLSModel` does for rustc.

use forge_ir::Linkage;

/// How a thread-local is addressed, most general first (LLVM's `TLSModel` order).
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub enum TlsModel {
    /// `__tls_get_addr` with the variable's own `tls_index` (any object).
    #[default]
    GeneralDynamic,
    /// `__tls_get_addr` of the module's block plus an offset (defined in the same shared object).
    LocalDynamic,
    /// Thread pointer plus a GOT-held offset (static TLS block: executable or start-up library).
    InitialExec,
    /// Thread pointer plus a link-time constant (defined in the executable).
    LocalExec,
}

/// What the output lets thread-local accesses assume: the inputs of LLVM's `getTLSModel`.
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub struct TlsOptions {
    /// The code may end up in a shared object (rustc: PIC and not only `bin` crate types).
    pub shared: bool,
    /// Default-visibility definitions bind locally (rustc's `dso_local`: only `bin`, or PIE).
    pub local_definitions: bool,
    /// Requested model (`-Z tls-model`): used when more specific than the computed one.
    pub model: TlsModel,
}

impl Default for TlsOptions {
    /// Valid in any output: local dynamic for local/hidden symbols, general dynamic otherwise.
    fn default() -> Self {
        TlsOptions { shared: true, local_definitions: false, model: TlsModel::GeneralDynamic }
    }
}

impl TlsOptions {
    /// Code only for an executable: local exec for its own variables, initial exec otherwise.
    pub fn executable() -> Self {
        TlsOptions { shared: false, local_definitions: true, model: TlsModel::GeneralDynamic }
    }

    /// The model of a thread-local variable with this linkage.
    pub fn model_for(&self, linkage: Linkage) -> TlsModel {
        let local = match linkage {
            Linkage::Local | Linkage::Hidden => true,
            Linkage::Export | Linkage::Weak => self.local_definitions,
            Linkage::Import | Linkage::WeakImport => false,
        };
        let computed = match (self.shared, local) {
            (true, true) => TlsModel::LocalDynamic,
            (true, false) => TlsModel::GeneralDynamic,
            (false, true) => TlsModel::LocalExec,
            (false, false) => TlsModel::InitialExec,
        };
        computed.max(self.model)
    }

    /// A compact key for code caches; 0 for the default options.
    pub fn cache_bits(&self) -> u64 {
        u64::from(!self.shared) | u64::from(self.local_definitions) << 1 | (self.model as u64) << 2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn models_follow_llvm() {
        use Linkage::*;
        use TlsModel::*;
        let exe = TlsOptions::executable();
        let lib = TlsOptions::default();
        let static_rlib = TlsOptions { shared: false, local_definitions: false, model: GeneralDynamic };
        for (opts, want) in [
            (exe, [LocalExec, LocalExec, LocalExec, LocalExec, InitialExec, InitialExec]),
            (lib, [LocalDynamic, LocalDynamic, GeneralDynamic, GeneralDynamic, GeneralDynamic, GeneralDynamic]),
            (static_rlib, [LocalExec, LocalExec, InitialExec, InitialExec, InitialExec, InitialExec]),
        ] {
            let have = [Local, Hidden, Export, Weak, Import, WeakImport].map(|l| opts.model_for(l));
            assert_eq!(have, want, "{opts:?}");
        }
        let forced = TlsOptions { model: InitialExec, ..lib };
        assert_eq!(forced.model_for(Import), InitialExec);
        assert_eq!(TlsOptions { model: LocalExec, ..exe }.model_for(Import), LocalExec);
        assert_eq!(TlsOptions { model: LocalDynamic, ..exe }.model_for(Local), LocalExec);
        assert_eq!(lib.cache_bits(), 0);
        assert_ne!(exe.cache_bits(), forced.cache_bits());
    }
}
