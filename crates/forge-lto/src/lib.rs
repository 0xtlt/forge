//! # Link-time optimization without rustc
//!
//! The objects `forge cc` and `forge c++` write carry the Forge module they
//! were compiled from ([`forge_ir::c_payload`]). This crate is what any step
//! that merges them needs, in plain Rust over `forge-ir`:
//!
//! * [`symbols`]: what modules and objects define and use.
//! * [`calls`]: direct calls between modules that describe a function in two
//!   ways.
//! * [`program`]: one module from the objects of a link, for `forge cc -flto`.
//! * [`import`]: closed scalar functions for a single caller.
//! * [`swift`]: validation of Swift Mach-O metadata and address points.
//!
//! `rustc_codegen_forge` shares the first two: its whole-program step also
//! merges the C of a build script with the Rust that calls it.

pub mod calls;
pub mod import;
pub mod partition;
pub mod program;
pub mod swift;
pub mod symbols;
