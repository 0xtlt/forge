//! # Forge IR
//!
//! The intermediate representation of the Forge compiler backend: a compact,
//! index-based SSA form with block parameters, designed for fast
//! construction (directly from rustc MIR), cheap cloning (for inlining) and
//! data-parallel compilation (each [`Function`] is independent; a
//! [`ModuleDecls`] is shared read-only).
//!
//! Layering:
//! * `forge-ir` (this crate): data structures, builder, text format, verifier, CFG analyses.
//! * `forge-opt`: target-independent optimization passes.
//! * `forge-codegen`: target-independent machine layer (ISA trait, register allocation).
//! * `forge-aarch64`, ...: instruction selection and encoding per ISA.
//! * `forge-object`: object file emission (Mach-O, ...).

pub mod a64_intrinsic;
pub mod analysis;
pub mod body_cache;
pub mod builder;
pub mod c_payload;
pub mod crc;
mod entity;
mod function;
mod inst;
pub mod llvm_intrinsic;
mod module;
pub mod packed;
pub mod parse;
pub mod pgo;
pub mod print;
pub mod sidecar;
pub mod threads;
pub mod time;
mod types;
pub mod units;
pub mod unwind;
pub mod verify;
mod wasm_features;
pub mod wasm_intrinsic;
pub(crate) mod wire;
pub mod x86_intrinsic;

pub use entity::*;
pub use function::*;
pub use inst::*;
pub use module::*;
pub use types::*;
pub use unwind::{
    ACTION_CATCH_ALL, ACTION_CLEANUP, EH_RESUME, EhAction, EhClause, EhImport, EhLayout, EhTable, FIRST_TABLE_ACTION, Personality,
};
pub use wasm_features::WasmFeatures;

#[cfg(test)]
mod fuzz_tests;
#[cfg(test)]
mod tests;
