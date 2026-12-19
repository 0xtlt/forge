//! Shared by the tests that run compiled code without an object file.

use forge_codegen::CompiledFunction;

/// The code of `cf`, then its constants, with the references to them
/// resolved: bytes that run on their own at a 16-byte aligned address.
pub fn image(cf: &CompiledFunction) -> Vec<u8> {
    let mut out = cf.code.clone();
    for c in &cf.constants {
        out.resize(out.len().next_multiple_of(c.align as usize), 0xCC);
        let base = out.len();
        out.extend_from_slice(&c.bytes);
        for &at in &c.refs {
            let at = at as usize;
            assert_eq!(out[at..at + 4], [0; 4], "the displacement is the object writer's to fill in");
            out[at..at + 4].copy_from_slice(&((base - (at + 4)) as i32).to_le_bytes());
        }
    }
    out
}
