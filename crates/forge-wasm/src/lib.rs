//! Native WebAssembly 32-bit backend for Forge (`wasm32-unknown-unknown` and
//! `wasm32-wasip1`).
//!
//! Compiles `forge-ir` directly into relocatable WebAssembly object files
//! (`.o` / Linking Convention v2) understood by `wasm-ld` and `rust-lld -flavor wasm`.

pub mod abi;
pub mod cfg;
pub mod encode;
pub mod features;
mod locals;
pub mod lower;
pub mod object;
pub mod shrink;

#[cfg(test)]
mod tests;

use forge_codegen::{CodegenContext, CodegenError, CompiledFunction, TargetIsa, Triple};
use forge_ir::{Function, ModuleDecls};

/// WebAssembly 32-bit [`TargetIsa`] implementation.
pub struct WasmIsa {
    triple: Triple,
}

impl WasmIsa {
    pub fn new(triple: Triple) -> Self {
        Self { triple }
    }
}

/// Construct a boxed [`TargetIsa`] for a `wasm32-*` triple.
pub fn isa(triple: Triple) -> Box<dyn TargetIsa> {
    Box::new(WasmIsa::new(triple))
}

impl TargetIsa for WasmIsa {
    fn name(&self) -> &'static str {
        "wasm32"
    }

    fn triple(&self) -> &Triple {
        &self.triple
    }

    fn cache_features(&self) -> Option<u64> {
        Some(5)
    }

    fn pointer_bytes(&self) -> u32 {
        4
    }

    fn compile_function(
        &self,
        decls: &ModuleDecls,
        func: &Function,
        _ctx: &mut CodegenContext,
    ) -> Result<CompiledFunction, CodegenError> {
        lower::compile_function(decls, func)
    }
}
