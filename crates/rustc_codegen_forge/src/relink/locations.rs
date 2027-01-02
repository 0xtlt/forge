//! The source locations of code that other crates compile copies of. Copies
//! would contain them as constants, so that moving a generic function to
//! another line changes the object of every crate that calls it. Instead, the
//! crate which has the source defines them, in a table for each function, and
//! the copies refer to the tables.

use super::map::path_hash;
use super::observed::short;
use super::{numbers, reads};
use crate::CrateType;
use crate::backend::ir::{DataKind, DataReloc, Linkage, Symbol as IrSym};
use crate::base::{FunctionCx, ModuleCx};
use crate::constant::data_id_for_alloc_id;
use crate::place::CValue;
use rustc_data_structures::fx::{FxHashMap, FxHashSet, FxIndexMap};
use rustc_hir::def_id::{CrateNum, DefId, LOCAL_CRATE, LocalDefId};
use rustc_middle::middle::exported_symbols::{
    ExportedSymbol, SymbolExportInfo, SymbolExportKind, SymbolExportLevel,
};
use rustc_middle::mir::interpret::{GlobalAlloc, Scalar, read_target_uint};
use rustc_middle::mir::{BasicBlock, Body, ConstValue, Mutability, TerminatorKind};
use rustc_middle::mono::{CodegenUnit, MonoItemPartitions};
use rustc_middle::ty::{self, InstanceKind, SymbolName, TyCtxt};
use rustc_middle::util::Providers;
use rustc_session::config::{DebugInfo, LocationDetail, OptLevel};
use rustc_span::{Span, Symbol};
use std::sync::{Arc, Mutex, OnceLock};

const PREFIX: &str = "__forge_loc_";

struct Table {
    symbol: String,
    /// Where the function needs a location, in the order of the table.
    sites: Vec<BasicBlock>,
}

static DEFAULT: OnceLock<Providers> = OnceLock::new();
static TABLES: OnceLock<FxIndexMap<LocalDefId, Table>> = OnceLock::new();
type Names = Arc<FxHashSet<String>>;
static LISTED: Mutex<Option<FxHashMap<CrateNum, Names>>> = Mutex::new(None);

pub(crate) fn provide(providers: &mut Providers) {
    if std::env::var_os(numbers::PATH).is_none() || DEFAULT.set(*providers).is_err() {
        return;
    }
    // Listed like a static, so that a Rust dylib exports them too.
    providers.queries.exported_non_generic_symbols = |tcx, key| {
        let symbols = (DEFAULT.get().unwrap().queries.exported_non_generic_symbols)(tcx, key);
        let tables = tables(tcx);
        if tables.is_empty() {
            return symbols;
        }
        let info = SymbolExportInfo {
            level: SymbolExportLevel::Rust,
            kind: SymbolExportKind::Data,
            used: false,
            rustc_std_internal_symbol: false,
        };
        let tables = tables.values().map(|table| {
            let name = SymbolName::new(tcx, &table.symbol);
            (ExportedSymbol::NoDefId(name), info)
        });
        let mut symbols: Vec<_> = symbols.iter().copied().chain(tables).collect();
        symbols.sort_by_cached_key(|s| s.0.symbol_name_for_local_instance(tcx));
        tcx.arena.alloc_from_iter(symbols)
    };
}

/// The tables of this crate. Only for a library which is compared item by
/// item, and whose users compile what is in its MIR.
fn tables(tcx: TyCtxt<'_>) -> &'static FxIndexMap<LocalDefId, Table> {
    TABLES.get_or_init(|| {
        let options = &tcx.sess.opts;
        if std::env::var_os(numbers::PATH).is_none()
            || options.incremental.is_some()
            || options.optimize != OptLevel::No
            || options.debuginfo != DebugInfo::None
            || !detailed(tcx)
            || options.unstable_opts.inline_mir == Some(true)
            || tcx.sess.mir_opt_level() > 1
            || tcx.sess.target.is_like_windows
            || tcx.sess.instrument_coverage()
            || tcx.crate_types() != [CrateType::Rlib]
            || !options.output_types.should_codegen()
            || !matches!(crate::driver::lto_role(tcx), crate::lto::Role::None)
        {
            return FxIndexMap::default();
        }
        let reachable = tcx.reachable_set(());
        let mut tables = FxIndexMap::default();
        for &id in tcx.mir_keys(()) {
            if numbers::encoded_mir(tcx, reachable, id).1 {
                let sites = sites(tcx, tcx.optimized_mir(id));
                if !sites.is_empty() {
                    let symbol = symbol(tcx, id.to_def_id(), &sites);
                    tables.insert(id, Table { symbol, sites });
                }
            }
        }
        tables
    })
}

/// Whether locations have all there is to know, unlike in a crate which
/// leaves part of it out with `-Zlocation-detail`.
fn detailed(tcx: TyCtxt<'_>) -> bool {
    let LocationDetail { file, line, column } = tcx.sess.opts.unstable_opts.location_detail;
    file && line && column
}

/// What a copy of the function relies on besides its MIR.
pub(super) fn table(tcx: TyCtxt<'_>, id: LocalDefId) -> Option<&'static str> {
    Some(&tables(tcx).get(&id)?.symbol)
}

pub(super) fn is_table(symbol: &str) -> bool {
    symbol.starts_with(PREFIX)
}

/// The blocks whose terminator may need the location it is at. The same for
/// every instance, and for the crate that has the source and its users.
fn sites<'tcx>(tcx: TyCtxt<'tcx>, body: &Body<'tcx>) -> Vec<BasicBlock> {
    let asks = |ty: ty::Ty<'tcx>| match *ty.kind() {
        // A trait method can be implemented by one that asks.
        ty::FnDef(callee, _) => {
            tcx.trait_of_assoc(callee).is_some()
                || tcx.intrinsic(callee).is_some()
                || InstanceKind::Item(callee).requires_caller_location(tcx)
        }
        _ => false,
    };
    let blocks = body.basic_blocks.iter_enumerated();
    let sites = blocks.filter(|(_, data)| match &data.terminator().kind {
        TerminatorKind::Assert { .. } => true,
        TerminatorKind::Call { func, .. } | TerminatorKind::TailCall { func, .. } => {
            asks(func.ty(body, tcx))
        }
        _ => false,
    });
    sites.map(|(block, _)| block).collect()
}

fn symbol(tcx: TyCtxt<'_>, id: DefId, sites: &[BasicBlock]) -> String {
    let id = u128::from_be_bytes(path_hash(tcx, id));
    let mut hasher = blake3::Hasher::new();
    for site in sites {
        hasher.update(&site.as_u32().to_le_bytes());
    }
    let sites = short(*hasher.finalize().as_bytes());
    format!("{PREFIX}{id:032x}{sites:016x}")
}

fn span<'tcx>(tcx: TyCtxt<'tcx>, body: &Body<'tcx>, site: BasicBlock) -> Span {
    let terminator = body.basic_blocks[site].terminator();
    let mut info = terminator.source_info;
    if let TerminatorKind::Call { fn_span, .. } | TerminatorKind::TailCall { fn_span, .. } =
        terminator.kind
    {
        info.span = fn_span;
    }
    body.caller_location_span(info, None, tcx, |span| span)
}

/// The tables have a unit, and so an object, of their own: the linker takes
/// it out of the library only for who refers to one.
fn unit_name(tcx: TyCtxt<'_>) -> Option<Symbol> {
    static NAME: OnceLock<Option<Symbol>> = OnceLock::new();
    *NAME.get_or_init(|| {
        let id = tcx.stable_crate_id(LOCAL_CRATE).as_u64();
        let name = || format!("{}.{id:016x}-locations", tcx.crate_name(LOCAL_CRATE));
        (!tables(tcx).is_empty()).then(|| Symbol::intern(&name()))
    })
}

pub(crate) fn is_unit(tcx: TyCtxt<'_>, name: Symbol) -> bool {
    unit_name(tcx) == Some(name)
}

pub(crate) fn add_unit<'tcx>(
    tcx: TyCtxt<'tcx>,
    parts: MonoItemPartitions<'tcx>,
) -> MonoItemPartitions<'tcx> {
    let Some(name) = unit_name(tcx) else {
        return parts;
    };
    let copies = parts.codegen_units.iter().map(|unit| {
        let mut copy = CodegenUnit::new(unit.name());
        *copy.items_mut() = unit.items().clone();
        copy.compute_size_estimate();
        if unit.is_primary() {
            copy.make_primary();
        }
        copy
    });
    let units: Vec<_> = copies.chain([CodegenUnit::new(name)]).collect();
    MonoItemPartitions {
        codegen_units: tcx.arena.alloc_from_iter(units),
        all_mono_items: parts.all_mono_items,
    }
}

pub(crate) fn define(mcx: &mut ModuleCx<'_>) {
    let tcx = mcx.tcx;
    let pointer = tcx.data_layout.pointer_size().bytes_usize();
    for (&id, table) in tables(tcx) {
        let body = tcx.optimized_mir(id);
        let (mut bytes, mut relocs, mut align) = (Vec::new(), Vec::new(), 1);
        for &site in &table.sites {
            let location = tcx.span_as_caller_location(span(tcx, body, site));
            let ConstValue::Scalar(Scalar::Ptr(location, _)) = location else {
                unreachable!("a location is a reference");
            };
            let (location, _) = location.prov_and_relative_offset();
            let GlobalAlloc::Memory(location) = tcx.global_alloc(location.alloc_id()) else {
                unreachable!("a location is a constant");
            };
            let location = location.inner();
            align = location.align.bytes() as u32;
            let start = bytes.len();
            bytes.extend(
                location.inspect_with_uninit_and_ptr_outside_interpreter(0..location.len()),
            );
            for &(offset, target) in location.provenance().ptrs().iter() {
                let at = start + offset.bytes_usize();
                let field = &mut bytes[at..][..pointer];
                let addend = read_target_uint(tcx.data_layout.endian, field).unwrap();
                field.fill(0);
                let target = data_id_for_alloc_id(mcx, target.alloc_id(), Mutability::Not);
                relocs.push(DataReloc {
                    offset: at as u32,
                    target: IrSym::Data(target),
                    addend: addend as i64,
                    rel32: false,
                });
            }
        }
        let data = mcx
            .module
            .declare_data(&table.symbol, Linkage::Export, DataKind::ReadOnly);
        mcx.module.decls.define_data(data, align, bytes, relocs);
    }
}

/// Where a function takes its locations from.
#[derive(Default)]
pub(crate) enum Source {
    #[default]
    Unknown,
    Itself,
    Table(crate::backend::ir::DataId, Vec<BasicBlock>),
}

/// The location of the terminator being compiled, which is at `at`, if the
/// crate the function is from has it.
pub(crate) fn find<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, at: Span) -> Option<CValue<'tcx>> {
    let tcx = fx.tcx;
    let InstanceKind::Item(id) = fx.instance.def else {
        return None;
    };
    if id.is_local() {
        return None;
    }
    if let Source::Unknown = fx.locations {
        fx.locations = source(fx.mcx, fx.mir, id);
    }
    if let Source::Table(table, sites) = &fx.locations
        && let Ok(rank) = sites.binary_search(&fx.block)
        && span(tcx, fx.mir, fx.block) == at
    {
        let table = *table;
        let table = fx.symbol_addr(IrSym::Data(table));
        let ty = tcx.caller_location_ty();
        let layout = fx.layout_of(ty);
        let size = fx.layout_of(ty.builtin_deref(true).unwrap()).size.bytes();
        let address = fx.bcx.iadd_imm(table, (rank as u64 * size) as i64);
        return Some(CValue::by_val(address, layout));
    }
    reads::located(id);
    None
}

fn source<'tcx>(mcx: &mut ModuleCx<'tcx>, body: &Body<'tcx>, id: DefId) -> Source {
    let tcx = mcx.tcx;
    let listed = listed(tcx, id.krate);
    if listed.is_empty() || !detailed(tcx) {
        return Source::Itself;
    }
    let sites = sites(tcx, body);
    let symbol = symbol(tcx, id, &sites);
    if !listed.contains(&symbol) {
        return Source::Itself;
    }
    let data = mcx
        .module
        .declare_data(&symbol, Linkage::Import, DataKind::ReadOnly);
    Source::Table(data, sites)
}

fn listed(tcx: TyCtxt<'_>, krate: CrateNum) -> Names {
    if let Some(names) = LISTED.lock().unwrap().get_or_insert_default().get(&krate) {
        return names.clone();
    }
    let symbols = tcx.exported_non_generic_symbols(krate).iter();
    let names = symbols.filter_map(|(symbol, _)| match symbol {
        ExportedSymbol::NoDefId(name) if is_table(name.name) => Some(name.name.to_string()),
        _ => None,
    });
    let names: Names = Arc::new(names.collect());
    let mut listed = LISTED.lock().unwrap();
    listed.get_or_insert_default().insert(krate, names.clone());
    names
}
