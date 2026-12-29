//! # forge-codegen
//!
//! The target-independent machine layer of Forge:
//!
//! * [`TargetIsa`]: the object-safe interface every instruction-set backend
//!   implements (`forge-aarch64`, `forge-x86_64`, and `forge-wasm`). A backend turns
//!   one IR [`forge_ir::Function`] into a [`CompiledFunction`]: machine code
//!   bytes plus symbolic [`Reloc`]ations and unwind information.
//! * [`Triple`]: target triple parsing.
//! * [`regalloc`]: a linear-scan register allocator with live-range
//!   splitting, written against a tiny register description ([`RegEnv`]) so
//!   every ISA can reuse it.
//! * [`legalize`]: target-independent IR-to-IR legalization (splitting
//!   `i128` into 64-bit halves).
//! * [`wineh`]: funclets, handler states and outlined funclets of MSVC C++ exception handling
//!   (`panic=unwind` on Windows MSVC targets).
//!
//! The registry that maps a triple to a concrete ISA lives in the `forge`
//! facade crate (it depends on all backends; this crate must not).

pub mod eh;
pub mod isa;
pub mod legalize;
pub mod lines;
pub mod moves;
pub mod objc;
pub mod reg;
pub mod regalloc;
pub mod stack_protect;
pub mod stack_slots;
pub mod tail_call;
pub mod tls;
pub mod triple;
pub mod wineh;

pub use isa::*;
pub use reg::*;
pub use regalloc::{Edit, Loc, RaBlock, RaFunc, RaInst, RaOutput, RegAllocator, RegEnv};
pub use tls::{TlsModel, TlsOptions};
pub use triple::*;
