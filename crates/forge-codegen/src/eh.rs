//! What code generation turns into plain code before lowering a function
//! with landing pads ([`prepare`]).

use forge_ir::unwind::is_resume_name;
use forge_ir::*;

use crate::CodegenError;

/// Returns `func` with the unwinding constructs that the back ends do not
/// lower themselves rewritten, or `None` when it has none:
///
/// * `eh_typeid ty` is the constant `ty + 1` (an `i32`), the selector the
///   LSDA gives `catch` of that type ([`EhLayout::type_selector`]);
/// * `call @__forge_eh_resume(e, s)` is `call @_Unwind_Resume(e)`: the
///   selector only mattered for a resume into a pad of the same frame,
///   which `forge_opt` turned into a jump.
///
/// Rejects what the unwinder would loop on: with a personality other than
/// Rust's, a resume that unwinds to a pad of the same frame that catches
/// (see `forge_ir::verify`).
pub fn prepare(func: &Function, decls: &ModuleDecls) -> Result<Option<Function>, CodegenError> {
    // By the callee's name, not `func_by_name`: a lookup the cache key of
    // the function does not cover would keep it out of the codegen cache.
    let eh_resume = |callee: FuncId| decls.func(callee).name == EH_RESUME;
    if func.personality() != Personality::Rust {
        for &b in &func.layout {
            if let Some(t) = func.terminator(b)
                && let InstData::Invoke { action, .. } = *func.inst(t)
                && action != ACTION_CLEANUP
                && let Some(c) = func.invoking_call(b)
                && let InstData::Call { callee, .. } = *func.inst(c)
                && is_resume_name(&decls.func(callee).name)
            {
                return Err(CodegenError::Invalid(format!(
                    "{}: {b} resumes unwinding under a landing pad of the same frame that catches (action {action}): \
                     the {} personality routine would enter the same pad again (chain it: forge_opt::cfg_simplify::chain_resumes)",
                    func.name,
                    func.personality().name(),
                )));
            }
        }
    }
    let rewrite = func.layout_insts().any(|(_, i)| match *func.inst(i) {
        InstData::EhTypeId { .. } => true,
        InstData::Call { callee, .. } => eh_resume(callee),
        _ => false,
    });
    if !rewrite {
        return Ok(None);
    }
    let mut g = func.clone();
    let insts: Vec<Inst> = g.layout_insts().map(|(_, i)| i).collect();
    for i in insts {
        match *g.inst(i) {
            InstData::EhTypeId { ty } => {
                g.insts[i.index()] = InstData::Iconst { ty: Type::I32, imm: i64::from(EhLayout::type_selector(ty)) };
            }
            InstData::Call { callee, args } if eh_resume(callee) => {
                // (A name the cache keys cover: `body_cache::LOOKED_UP`.)
                let Some(unwind_resume) = decls.func_by_name("_Unwind_Resume") else {
                    return Err(CodegenError::Invalid(format!(
                        "{}: calls {EH_RESUME} without a declaration of _Unwind_Resume (forge_ir::unwind::declare_unwind_resume)",
                        func.name
                    )));
                };
                let Some(&e) = g.list(args).first() else {
                    return Err(CodegenError::Invalid(format!("{}: {EH_RESUME} without an exception", func.name)));
                };
                let args = g.make_list(&[e]);
                g.insts[i.index()] = InstData::Call { callee: unwind_resume, args };
            }
            _ => {}
        }
    }
    Ok(Some(g))
}
