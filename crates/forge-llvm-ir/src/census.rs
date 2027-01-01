//! Construct census analyzer over a parsed LLVM IR module.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::ast::*;

/// Summary of LLVM IR constructs present in a parsed module.
#[derive(Debug, Clone, Default)]
pub struct Census {
    pub functions_defined: usize,
    pub functions_declared: usize,
    pub basic_blocks: usize,
    pub instructions: usize,
    pub globals: usize,
    pub aliases: usize,
    pub ifuncs: usize,
    pub named_types: usize,
    pub opcodes: BTreeMap<&'static str, usize>,
    pub intrinsics: BTreeMap<String, usize>,
    pub abi_attrs: BTreeMap<&'static str, usize>,
    pub linkages: BTreeMap<&'static str, usize>,
    pub fallback_constructs: BTreeMap<&'static str, usize>,
}

impl Census {
    /// Analyze a parsed `Module` and count instructions, intrinsics, ABI attributes,
    /// linkages, and Phase 1 fallback constructs.
    pub fn analyze(module: &Module<'_>) -> Self {
        let mut c = Self {
            globals: module.globals.len(),
            aliases: module.aliases.len(),
            ifuncs: module.ifuncs.len(),
            named_types: module.named_types.len(),
            ..Default::default()
        };

        if !module.aliases.is_empty() {
            c.inc_fallback("global_alias", module.aliases.len());
        }
        if !module.ifuncs.is_empty() {
            c.inc_fallback("global_ifunc", module.ifuncs.len());
        }

        // Control-flow protection module flags need GNU property notes (x86 CET IBT/SHSTK,
        // arm64 BTI/PAC/GCS) and per-function instructions (`endbr64`, `bti c`, `paciasp`)
        // that Phase 1 lowering does not emit.
        for flag in &module.module_flags {
            let key = match flag.key {
                "cf-protection-branch" => "cf_protection_branch",
                "cf-protection-return" => "cf_protection_return",
                "branch-target-enforcement" => "branch_target_enforcement",
                "sign-return-address" => "sign_return_address",
                "guarded-control-stack" => "guarded_control_stack",
                _ => continue,
            };
            if flag.int_value() != Some(0) {
                c.inc_fallback(key, 1);
            }
        }

        // Named struct bodies, so `x86_fp80` or odd-width integers only reached through a
        // struct definition are still counted.
        for def in module.named_types.values() {
            if let StructDef::Body { fields, .. } = def {
                for f in fields {
                    c.scan_type(f);
                }
            }
        }

        for g in &module.globals {
            *c.linkages.entry(g.linkage.as_str()).or_insert(0) += 1;
            if g.linkage == Linkage::Common {
                c.inc_fallback("common_linkage", 1);
            }
            if g.thread_local.is_some() && g.section.is_some() {
                c.inc_fallback("tls_custom_section", 1);
            }
            c.scan_type(&g.ty);
            if let Some(init) = &g.initializer {
                c.scan_constant(init);
            }
        }

        for func in &module.functions {
            if func.is_declaration {
                c.functions_declared += 1;
            } else {
                c.functions_defined += 1;
            }
            *c.linkages.entry(func.linkage.as_str()).or_insert(0) += 1;

            if !func.is_declaration && func.section.is_some() {
                c.inc_fallback("fn_section", 1);
            }
            if func.personality.as_ref().is_some_and(|(_, p)| !crate::lower::eh::has_tables(p)) {
                c.inc_fallback("personality", 1);
            }
            if func.prefix.is_some() {
                c.inc_fallback("prefix_data", 1);
            }
            if func.prologue.is_some() {
                c.inc_fallback("prologue_data", 1);
            }
            for &name in &func.metadata_attachments {
                match name {
                    "kcfi_type" => c.inc_fallback("kcfi_type", 1),
                    "func_sanitize" => c.inc_fallback("func_sanitize", 1),
                    _ => {}
                }
            }
            // (Any caller can do with a callee that preserves more registers
            // than it counts on. Forge's definitions do not.)
            let local = matches!(func.linkage, Linkage::Internal | Linkage::Private);
            if func.cconv == CallConv::CxxFastTls && !func.is_declaration && !local {
                c.inc_fallback("unsupported_cconv", 1);
            }
            c.scan_cconv(func.cconv);

            c.scan_type(&func.ret_ty);
            c.scan_abi_attrs(&func.ret_attrs);
            for p in &func.params {
                c.scan_type(&p.ty);
                c.scan_abi_attrs(&p.attrs);
            }
            c.scan_fn_attrs(&func.fn_attrs);
            for gid in &func.attr_groups {
                if let Some(group) = module.attr_groups.get(gid) {
                    c.scan_fn_attrs(group);
                }
            }

            for bb in &func.blocks {
                c.basic_blocks += 1;
                for inst in &bb.insts {
                    c.instructions += 1;
                    *c.opcodes.entry(inst.kind.opcode_name()).or_insert(0) += 1;
                    c.scan_inst(&inst.kind);
                }
            }
        }

        c
    }

    fn inc_fallback(&mut self, key: &'static str, count: usize) {
        if count > 0 {
            *self.fallback_constructs.entry(key).or_insert(0) += count;
        }
    }

    fn scan_abi_attrs(&mut self, attrs: &[Attr<'_>]) {
        for a in attrs {
            let key = match a {
                Attr::NoUndef => "noundef",
                Attr::ZeroExt => "zeroext",
                Attr::SignExt => "signext",
                Attr::NoAlias => "noalias",
                Attr::StructRet(_) => "sret",
                Attr::ByVal(_) => "byval",
                Attr::ByRef(_) => "byref",
                Attr::InReg => {
                    self.inc_fallback("inreg", 1);
                    "inreg"
                }
                Attr::InAlloca(_) => {
                    self.inc_fallback("inalloca", 1);
                    "inalloca"
                }
                Attr::Preallocated(_) => {
                    self.inc_fallback("preallocated", 1);
                    "preallocated"
                }
                _ => continue,
            };
            *self.abi_attrs.entry(key).or_insert(0) += 1;
        }
    }

    fn scan_fn_attrs(&mut self, attrs: &[Attr<'_>]) {
        for a in attrs {
            match a {
                Attr::OptNone => self.inc_fallback("optnone", 1),
                Attr::Naked => self.inc_fallback("naked", 1),
                Attr::StrictFp => self.inc_fallback("strictfp", 1),
                Attr::ReturnsTwice => self.inc_fallback("returns_twice", 1),
                Attr::StringFlag("no-builtins") => self.inc_fallback("no_builtins", 1),
                _ => {}
            }
        }
    }

    /// Every convention Forge does not lower natively, `CallConv::Other` included, falls back.
    fn scan_cconv(&mut self, cc: CallConv) {
        if !cc.is_supported() && cc != CallConv::CxxFastTls {
            self.inc_fallback("unsupported_cconv", 1);
        }
    }

    /// Operand bundles: the benign `llvm.assume` hint tags are droppable, and
    /// the lowering knows the runtime calls attached to Objective-C's calls.
    fn scan_operand_bundles(&mut self, callee: &Callee<'_>, tags: &[&str]) {
        let is_assume = matches!(callee, Callee::Global(GlobalRef::Named("llvm.assume")));
        for &tag in tags {
            if is_assume && is_benign_assume_bundle(tag) || tag == crate::ast::ATTACHED_CALL {
                continue;
            }
            self.inc_fallback(operand_bundle_key(tag), 1);
        }
    }

    fn scan_type(&mut self, ty: &Type<'_>) {
        match ty {
            Type::X86Fp80 => self.inc_fallback("x86_fp80", 1),
            Type::PpcFp128 => self.inc_fallback("ppc_fp128", 1),
            Type::BFloat => self.inc_fallback("bfloat", 1),
            Type::Int(bits) if !matches!(bits, 1 | 8 | 16 | 32 | 64 | 128) => {
                self.inc_fallback("odd_width_int", 1);
            }
            Type::Vector {
                count,
                scalable,
                elem,
            } => {
                if *scalable {
                    self.inc_fallback("scalable_vector", 1);
                }
                if **elem == Type::Int(1) {
                    self.inc_fallback("i1_vector", 1);
                }
                let elem_bits = match elem.as_ref() {
                    Type::Int(b) => *b,
                    Type::Half | Type::BFloat => 16,
                    Type::Float => 32,
                    Type::Double => 64,
                    Type::Ptr(_) => 64,
                    _ => 0,
                };
                if u64::from(*count) * u64::from(elem_bits) > 128 {
                    self.inc_fallback("wide_vector", 1);
                }
                self.scan_type(elem);
            }
            Type::Array(_, elem) => self.scan_type(elem),
            Type::Struct { fields, .. } => {
                for f in fields {
                    self.scan_type(f);
                }
            }
            _ => {}
        }
    }

    fn scan_constant(&mut self, c: &Constant<'_>) {
        match c {
            Constant::BlockAddress { .. } => self.inc_fallback("blockaddress", 1),
            Constant::InlineAsm(_) => self.inc_fallback("inline_asm", 1),
            Constant::Array(items) | Constant::Vector(items) | Constant::Struct { fields: items, .. } => {
                for (ty, v) in items {
                    self.scan_type(ty);
                    self.scan_constant(v);
                }
            }
            Constant::IntArray(ints) => self.scan_type(&Type::Int(ints.bits)),
            Constant::Splat { elem_ty, elem } => {
                self.scan_type(elem_ty);
                self.scan_constant(elem);
            }
            Constant::Expr(e) => match e.as_ref() {
                ConstExpr::Cast { val, from_ty, to_ty, .. } => {
                    self.scan_type(from_ty);
                    self.scan_type(to_ty);
                    self.scan_constant(val);
                }
                ConstExpr::GetElementPtr { ptr, indices, .. } => {
                    self.scan_constant(ptr);
                    for (_, idx) in indices {
                        self.scan_constant(idx);
                    }
                }
                ConstExpr::Binary { lhs, rhs, .. }
                | ConstExpr::ICmp { lhs, rhs, .. }
                | ConstExpr::FCmp { lhs, rhs, .. } => {
                    self.scan_constant(lhs);
                    self.scan_constant(rhs);
                }
                ConstExpr::Select {
                    cond,
                    true_val,
                    false_val,
                    ..
                } => {
                    self.scan_constant(cond);
                    self.scan_constant(true_val);
                    self.scan_constant(false_val);
                }
                ConstExpr::ExtractElement { vec, idx, .. } => {
                    self.scan_constant(vec);
                    self.scan_constant(idx);
                }
                ConstExpr::InsertElement { vec, elem, idx, .. } => {
                    self.scan_constant(vec);
                    self.scan_constant(elem);
                    self.scan_constant(idx);
                }
                ConstExpr::ShuffleVector { v1, v2, mask, .. } => {
                    self.scan_constant(v1);
                    self.scan_constant(v2);
                    self.scan_constant(mask);
                }
                ConstExpr::ExtractValue { agg, .. } => self.scan_constant(agg),
                ConstExpr::InsertValue { agg, elem, .. } => {
                    self.scan_constant(agg);
                    self.scan_constant(elem);
                }
            },
            _ => {}
        }
    }

    fn scan_inst(&mut self, kind: &InstKind<'_>) {
        match kind {
            InstKind::Alloca {
                ty, num_elements, ..
            } => {
                self.scan_type(ty);
                if let Some((_, count)) = num_elements
                    && !matches!(count, Operand::Const(Constant::Int(_)))
                {
                    self.inc_fallback("dynamic_alloca", 1);
                }
            }
            InstKind::Load { ty, .. } => self.scan_type(ty),
            InstKind::Store { val_ty, .. } => self.scan_type(val_ty),
            InstKind::Binary { ty, .. } | InstKind::FNeg { ty, .. } => self.scan_type(ty),
            InstKind::Cast { from_ty, to_ty, .. } => {
                self.scan_type(from_ty);
                self.scan_type(to_ty);
            }
            InstKind::ICmp { ty, .. } | InstKind::FCmp { ty, .. } => self.scan_type(ty),
            InstKind::Select {
                cond_ty, true_ty, ..
            } => {
                self.scan_type(cond_ty);
                self.scan_type(true_ty);
            }
            InstKind::Phi { ty, .. } => self.scan_type(ty),
            InstKind::IndirectBr { .. } => self.inc_fallback("indirectbr", 1),
            InstKind::Invoke {
                cconv,
                callee,
                operand_bundles,
                ..
            } => {
                self.scan_cconv(*cconv);
                self.scan_operand_bundles(callee, operand_bundles);
                self.record_callee(callee);
            }
            InstKind::LandingPad { .. } | InstKind::Resume { .. } => {}
            InstKind::CallBr { callee, .. } => {
                self.inc_fallback("callbr", 1);
                self.record_callee(callee);
            }
            InstKind::VaArg { result_ty, .. } => {
                self.scan_type(result_ty);
            }
            InstKind::Call {
                tail,
                cconv,
                ret_attrs,
                ret_ty,
                callee,
                args,
                fn_attrs,
                operand_bundles,
                ..
            } => {
                if *tail == TailCallKind::MustTail && *cconv != CallConv::SwiftTail {
                    self.inc_fallback("musttail", 1);
                }
                self.scan_cconv(*cconv);
                self.scan_operand_bundles(callee, operand_bundles);
                self.scan_type(ret_ty);
                self.scan_abi_attrs(ret_attrs);
                self.scan_fn_attrs(fn_attrs);
                for arg in args {
                    self.scan_type(&arg.ty);
                    self.scan_abi_attrs(&arg.attrs);
                    if let Operand::Const(c) = &arg.val {
                        self.scan_constant(c);
                    }
                }
                self.record_callee(callee);
            }
            InstKind::ExtractElement { vec_ty, .. }
            | InstKind::InsertElement { vec_ty, .. } => self.scan_type(vec_ty),
            InstKind::ShuffleVector { v1_ty, mask_ty, .. } => {
                self.scan_type(v1_ty);
                self.scan_type(mask_ty);
            }
            _ => {}
        }
    }

    fn record_callee(&mut self, callee: &Callee<'_>) {
        match callee {
            Callee::Global(GlobalRef::Named(name)) if name.starts_with("llvm.") => {
                *self.intrinsics.entry((*name).to_string()).or_insert(0) += 1;
            }
            Callee::InlineAsm(_) => {
                self.inc_fallback("inline_asm", 1);
            }
            Callee::Const(c) => self.scan_constant(c),
            _ => {}
        }
    }

    /// Format a human-readable census breakdown for CLI inspection.
    pub fn format_report(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "summary: {} defined fns, {} declared fns, {} globals, {} aliases, {} ifuncs, {} named types, {} blocks, {} insts",
            self.functions_defined,
            self.functions_declared,
            self.globals,
            self.aliases,
            self.ifuncs,
            self.named_types,
            self.basic_blocks,
            self.instructions,
        );

        write_sorted_section(&mut out, "opcodes", &self.opcodes);
        write_sorted_section(&mut out, "intrinsics", &self.intrinsics);
        write_sorted_section(&mut out, "abi_attrs", &self.abi_attrs);
        write_sorted_section(&mut out, "linkages", &self.linkages);
        write_sorted_section(&mut out, "fallback_constructs", &self.fallback_constructs);
        out
    }
}

/// `llvm.assume` operand bundle tags that only state facts the lowering may ignore.
fn is_benign_assume_bundle(tag: &str) -> bool {
    matches!(
        tag,
        "align" | "nonnull" | "dereferenceable" | "noundef" | "separate_storage" | "ignore"
    )
}

fn operand_bundle_key(tag: &str) -> &'static str {
    match tag {
        "deopt" => "operand_bundle_deopt",
        "funclet" => "operand_bundle_funclet",
        "gc-transition" => "operand_bundle_gc_transition",
        "gc-live" => "operand_bundle_gc_live",
        "cfguardtarget" => "operand_bundle_cfguardtarget",
        "preallocated" => "operand_bundle_preallocated",
        "ptrauth" => "operand_bundle_ptrauth",
        "kcfi" => "operand_bundle_kcfi",
        "convergencectrl" => "operand_bundle_convergencectrl",
        _ => "operand_bundle_other",
    }
}

fn write_sorted_section<K: std::fmt::Display>(
    out: &mut String,
    title: &str,
    map: &BTreeMap<K, usize>,
) {
    if map.is_empty() {
        return;
    }
    let _ = writeln!(out, "{title}:");
    let mut entries: Vec<(&K, usize)> = map.iter().map(|(k, &v)| (k, v)).collect();
    entries.sort_by_key(|a| std::cmp::Reverse(a.1));
    for (k, v) in entries {
        let _ = writeln!(out, "  {v:>8}  {k}");
    }
}
