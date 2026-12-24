//! # forge-codegen

pub mod cfg;
pub mod isa;
pub mod legalize;
pub mod lines;
pub mod moves;
pub mod reg;
pub mod regalloc;
pub mod shrink_wrap;
pub mod stack_protect;
pub mod stack_slots;
pub mod switch;
pub mod tail_call;
pub mod tls;
pub mod triple;
pub mod wineh;

pub use isa::*;
pub use reg::*;
pub use regalloc::{Edit, Loc, RaBlock, RaFunc, RaInst, RaOutput, RegAllocator, RegEnv};
pub use tls::{TlsModel, TlsOptions};
pub use triple::*;
