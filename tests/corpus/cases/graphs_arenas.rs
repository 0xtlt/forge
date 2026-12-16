//! deps: petgraph = "0.6"
//! deps: slab = "0.4"
//! deps: slotmap = "1"
//! deps: bumpalo = { version = "3", features = ["collections"] }
//! deps: typed-arena = "2"
//! deps: fixedbitset = "0.4"
//! deps: bitvec = "1"
//! deps: im = "15"
//! deps: bytemuck = { version = "1", features = ["derive"] }
use petgraph::algo::{dijkstra, kosaraju_scc, min_spanning_tree, toposort};
use petgraph::data::FromElements;
use petgraph::graph::{DiGraph, NodeIndex, UnGraph};
use petgraph::visit::{Bfs, Dfs};

#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Px {
    r: u8,
    g: u8,
    b: u8,
    a: u8,
}

struct Node<'a> {
    val: u32,
    next: Option<&'a Node<'a>>,
}

fn main() {
    let mut g: DiGraph<u32, u32> = DiGraph::new();
    let n: Vec<NodeIndex> = (0..40).map(|i| g.add_node(i)).collect();
    let mut x = 7u32;
    for i in 0..40usize {
        for _ in 0..3 {
            x = x.wrapping_mul(1103515245).wrapping_add(12345);
            let j = (x >> 16) as usize % 40;
            if i != j {
                g.add_edge(n[i], n[j], (x >> 8) % 20 + 1);
            }
        }
    }
    let d = dijkstra(&g, n[0], None, |e| *e.weight());
    let mut dist: Vec<(usize, u32)> = d.into_iter().map(|(k, v)| (k.index(), v)).collect();
    dist.sort();
    println!("{:?}", &dist[..12]);
    let mut scc: Vec<usize> = kosaraju_scc(&g).iter().map(|c| c.len()).collect();
    scc.sort();
    println!("{scc:?} {}", toposort(&g, None).is_err());
    let mut bfs = Bfs::new(&g, n[3]);
    let mut order = Vec::new();
    while let Some(v) = bfs.next(&g) {
        order.push(v.index());
    }
    let mut dfs = Dfs::new(&g, n[3]);
    let mut dsum = 0usize;
    let mut k = 0usize;
    while let Some(v) = dfs.next(&g) {
        k += 1;
        dsum += v.index() * k;
    }
    println!("{:?} {dsum}", &order[..10]);
    let ug: UnGraph<(), u32> = UnGraph::from_edges(g.raw_edges().iter().map(|e| (e.source().index() as u32, e.target().index() as u32, e.weight)));
    let mst: UnGraph<(), u32> = UnGraph::from_elements(min_spanning_tree(&ug));
    println!("{} {}", mst.edge_count(), mst.edge_weights().sum::<u32>());

    let mut slab = slab::Slab::new();
    let keys: Vec<usize> = (0..10).map(|i| slab.insert(i * i)).collect();
    slab.remove(keys[3]);
    slab.remove(keys[7]);
    let k2 = slab.insert(1000);
    println!("{k2} {} {:?}", slab.len(), slab.iter().map(|(k, v)| k + v).sum::<usize>());
    let mut sm = slotmap::SlotMap::new();
    let a = sm.insert("a");
    let b = sm.insert("b");
    sm.remove(a);
    let c = sm.insert("c");
    println!("{:?} {:?} {:?} {}", sm.get(a), sm.get(b), sm[c], sm.len());

    let bump = bumpalo::Bump::new();
    let mut list: Option<&Node> = None;
    for i in 0..1000 {
        list = Some(bump.alloc(Node { val: i, next: list }));
    }
    let (mut sum, mut cur) = (0u64, list);
    while let Some(nd) = cur {
        sum += nd.val as u64;
        cur = nd.next;
    }
    let mut bv = bumpalo::collections::Vec::new_in(&bump);
    bv.extend((0..100u32).map(|i| i * 3));
    let s = bumpalo::format!(in &bump, "{}-{}", sum, bv.len());
    println!("{s} {}", bump.allocated_bytes() >= 16000);
    let arena = typed_arena::Arena::new();
    let strs: Vec<&mut String> = (0..50).map(|i| arena.alloc(format!("s{i}"))).collect();
    println!("{} {}", strs.iter().map(|s| s.len()).sum::<usize>(), arena.len());

    let mut fb = fixedbitset::FixedBitSet::with_capacity(200);
    for i in (0..200).step_by(7) {
        fb.insert(i);
    }
    fb.toggle_range(50..60);
    println!("{} {:?}", fb.count_ones(..), fb.ones().skip(5).take(8).collect::<Vec<_>>());
    use bitvec::prelude::*;
    let mut bits = bitvec![u8, Msb0; 0; 37];
    for i in [1, 5, 8, 21, 36] {
        bits.set(i, true);
    }
    bits[10..14].fill(true);
    println!("{} {:?} {:?} {:?}", bits.count_ones(), bits.first_one(), bits.last_zero(), bits.as_raw_slice());
    let v1: im::Vector<u32> = (0..1000).collect();
    let mut v2 = v1.clone();
    v2.set(500, 9999);
    v2.push_front(7);
    let m1: im::HashMap<u32, u32> = (0..500).map(|i| (i, i * 2)).collect();
    let m2 = m1.update(3, 33).without(&4);
    let om: im::OrdMap<u32, &str> = [(3u32, "c"), (1, "a"), (2, "b")].into_iter().collect();
    println!("{} {} {} {:?} {:?} {:?}", v1[500], v2[501], v2.len(), m1.get(&3), (m2.get(&3), m2.len()), om.keys().collect::<Vec<_>>());

    let px: Vec<Px> = (0..6u8).map(|i| Px { r: i, g: i * 2, b: 255 - i, a: 128 }).collect();
    let raw: &[u8] = bytemuck::cast_slice(&px);
    let words: &[u32] = bytemuck::cast_slice(&px);
    println!("{:?} {:x?} {:?}", &raw[..8], &words[..2], bytemuck::try_cast_slice::<u8, u32>(&raw[1..6]).is_err());
}
