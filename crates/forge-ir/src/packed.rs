//! The bodies of a module, compressed while they wait.
//!
//! A crate's codegen units are lowered one after the other and linked into
//! one module once the last one is done. Until then rustc's own tables are
//! in memory too, and that is where a large crate needs the most. The wire
//! encoding of a body and LZ4 make it about 15 times smaller.
//!
//! The declarations stay as they are. So do the bodies that hold something
//! the encoding leaves out ([`encodes`]): packing never loses anything.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::wire::{Reader, Writer, read_function, write_function};
use crate::{BlockData, FuncId, Function, Module, PgoTrust};

/// Encoded bytes compressed at a time: enough for LZ4 to find what bodies
/// have in common, and few enough to share the work of unpacking.
const CHUNK: usize = 256 << 10;

/// The bodies [`Module::pack_bodies`] took out of a module.
#[derive(Default)]
pub struct PackedBodies {
    chunks: Vec<Chunk>,
}

struct Chunk {
    ids: Vec<FuncId>,
    lz4: Box<[u8]>,
}

impl PackedBodies {
    /// Bytes the compressed bodies take.
    pub fn bytes(&self) -> usize {
        self.chunks.iter().map(|c| c.lz4.len()).sum()
    }

    fn push(&mut self, ids: &mut Vec<FuncId>, bytes: &mut Vec<u8>) {
        if !ids.is_empty() {
            let lz4 = lz4_flex::block::compress_prepend_size(bytes).into_boxed_slice();
            self.chunks.push(Chunk { ids: std::mem::take(ids), lz4 });
            bytes.clear();
        }
    }
}

/// Whether [`write_function`] keeps all of `f`. (Every field is named: a new
/// one has to be looked at here.)
fn encodes(f: &Function) -> bool {
    let Function {
        name: _,
        sig: _,
        ptr_32: _,
        aarch64_fp16: _,
        stack_protector: _,
        insts: _,
        results: _,
        values: _,
        pool: _,
        blocks,
        layout: _,
        slots: _,
        debug_slot_map: _,
        eh: _,
        sigs: _,
        switches: _,
        ro_args: _,
        noalias_args: _,
        deref_args: _,
        ro_slices: _,
        ro_slice_loads: _,
        entry_deref_args: _,
        entry_read_args: _,
        has_returns_twice: _,
        emit_order: _,
        heap_promoted: _,
        opt_cap,
        opt_size: _,
        opt_speed: _,
        pre_opt: _,
        locs: _,
        pgo_entry_count,
        pgo_block_counts,
    } = f;
    let exact = |b: &BlockData| {
        let BlockData { params: _, insts: _, cold: _, aside: _, pgo_trust } = b;
        *pgo_trust == PgoTrust::Exact
    };
    *opt_cap <= 3 && pgo_entry_count.is_none() && pgo_block_counts.is_empty() && blocks.iter().all(exact)
}

/// Incrementally packs finished function bodies during MIR->IR lowering so
/// large single-CGU crates never hold every unpacked body alongside rustc's
/// frontend tables.
pub struct BodyPacker {
    packed: PackedBodies,
    ids: Vec<FuncId>,
    bytes: Vec<u8>,
}

impl Default for BodyPacker {
    fn default() -> Self {
        Self::new()
    }
}

impl BodyPacker {
    pub fn new() -> Self {
        Self {
            packed: PackedBodies::default(),
            ids: Vec::new(),
            bytes: Vec::with_capacity(CHUNK + CHUNK / 4),
        }
    }

    /// Packs `module.bodies[id]` into the streaming LZ4 buffer if [`encodes`]
    /// accepts it, clearing the slot immediately.
    pub fn pack_slot(&mut self, module: &mut Module, id: FuncId) {
        let Some(slot) = module.bodies.get_mut(id.index()) else { return };
        let Some(body) = slot.take_if(|f| encodes(f)) else { return };
        write_function(&mut Writer::new(&mut self.bytes), &body, true);
        self.ids.push(id);
        if self.bytes.len() >= CHUNK {
            self.packed.push(&mut self.ids, &mut self.bytes);
        }
    }

    /// Packs any remaining eligible bodies in `module` (such as shims,
    /// aliases, or helper functions emitted outside the main loop) and
    /// returns [`PackedBodies`] if at least one body was packed.
    pub fn finish(mut self, module: &mut Module) -> Option<PackedBodies> {
        for (i, slot) in module.bodies.iter_mut().enumerate() {
            let Some(body) = slot.take_if(|f| encodes(f)) else { continue };
            write_function(&mut Writer::new(&mut self.bytes), &body, true);
            self.ids.push(FuncId::new(i));
            if self.bytes.len() >= CHUNK {
                self.packed.push(&mut self.ids, &mut self.bytes);
            }
        }
        self.packed.push(&mut self.ids, &mut self.bytes);
        (!self.packed.chunks.is_empty()).then_some(self.packed)
    }
}

impl Module {
    /// Takes the bodies out of the module and compresses them, on the
    /// calling thread. [`unpack_modules`] puts them back.
    pub fn pack_bodies(&mut self) -> PackedBodies {
        let packer = BodyPacker::new();
        packer.finish(self).unwrap_or_default()
    }
}

fn unpack(chunk: Chunk) -> Vec<(FuncId, Function)> {
    // What this process packed: anything else is a bug here.
    let bytes = lz4_flex::block::decompress_size_prepended(&chunk.lz4).expect("packed bodies");
    drop(chunk.lz4);
    let mut reader = Reader::with_budget(&bytes, usize::MAX);
    let bodies =
        chunk.ids.into_iter().map(|id| (id, read_function(&mut reader, None).expect("packed body").0)).collect();
    assert!(reader.is_empty(), "packed bodies");
    bodies
}

/// Puts back the bodies [`Module::pack_bodies`] took out of each module, on
/// the threads the process may use.
pub fn unpack_modules(modules: Vec<(&mut Module, PackedBodies)>) {
    let (mut modules, packed): (Vec<_>, Vec<_>) = modules.into_iter().unzip();
    let chunks: Vec<Mutex<Option<(usize, Chunk)>>> = packed
        .into_iter()
        .enumerate()
        .flat_map(|(m, p)| p.chunks.into_iter().map(move |c| Mutex::new(Some((m, c)))))
        .collect();
    let next = AtomicUsize::new(0);
    let modules = Mutex::new(&mut modules);
    crate::threads::run(chunks.len(), || {
        while let Some(chunk) = chunks.get(next.fetch_add(1, Ordering::Relaxed)) {
            let (m, chunk) = chunk.lock().unwrap().take().expect("one thread takes a chunk");
            let bodies = unpack(chunk);
            let mut modules = modules.lock().unwrap();
            for (id, body) in bodies {
                modules[m].bodies[id.index()] = Some(Box::new(body));
            }
        }
    });
}

#[test]
fn packed_bodies_come_back_as_they_were() {
    let text = |k: usize| {
        let mut s = String::from("data @d local rodata align 8 = \"abc\"\ndecl @ext(i64) -> i64 import\n");
        for f in 0..300 {
            s += &format!(
                "func @f{k}_{f}(i64, i64) -> i64 export {{\n  ss0 = slot 16 align 8\n  sig0 = (i64) -> i64\n\
                 block0(v0: i64, v1: i64):\n  v2 = iconst.i64 {f}\n  v3 = symbol_addr @d\n  v4 = call @ext(v2)\n  \
                 v5 = iadd v4, v0\n  switch v5, block1 [0: block2, {}: block1]\n\
                 block1:\n  return v5\nblock2: cold\n  trap 3\n}}\n",
                f + 7
            );
        }
        s
    };
    let mut modules: Vec<Module> = (0..3).map(|k| crate::parse::parse_module(&text(k)).unwrap()).collect();
    for (i, f) in modules.iter_mut().flat_map(|m| m.bodies.iter_mut().flatten()).enumerate() {
        // Facts that only some bodies have, and one the encoding leaves out.
        f.locs = (0..i as u64 % 5).map(|l| l << 40 | i as u64).collect();
        f.opt_speed = i % 2 == 0;
        f.debug_slot_map = if i % 3 == 0 { [crate::StackSlot::new(0)].into() } else { [].into() };
        f.stack_protector = crate::StackProtector::from_bits((i % 4) as u8);
        f.aarch64_fp16 = [None, Some(false), Some(true)][i % 3];
        f.deref_args = vec![(0, i as u32); i % 2];
        f.ro_slices = vec![(0, 1, 1 << (i % 4)); (i / 2) % 2];
        f.ro_slice_loads = vec![(crate::Value(2), crate::Value(4), 1 << (i % 4)); (i / 3) % 2];
        f.blocks[1].aside = i % 7 == 0;
        (f.opt_cap, f.pre_opt, f.heap_promoted) = ((i % 4) as u8, i % 2 == 0, i as u32 % 6);
        match i % 50 {
            10 => f.pgo_entry_count = Some(3),
            20 => f.pgo_block_counts = vec![1, 2, 3],
            30 => f.blocks[0].pgo_trust = PgoTrust::Rounded,
            _ => {}
        }
    }
    // A body need not repeat what its declaration says.
    modules[1].bodies[5].as_mut().unwrap().sig.returns.clear();
    let before = format!("{modules:?}");
    let packed: Vec<PackedBodies> = modules.iter_mut().map(Module::pack_bodies).collect();
    for (m, p) in modules.iter().zip(&packed) {
        assert_eq!(m.bodies.iter().flatten().count(), 18);
        assert!(p.bytes() > 0 && p.chunks.iter().map(|c| c.ids.len()).sum::<usize>() == 282);
    }
    assert_ne!(format!("{modules:?}"), before);
    unpack_modules(modules.iter_mut().zip(packed).collect());
    assert_eq!(format!("{modules:?}"), before);
}
