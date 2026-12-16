//! deps: itertools = "0.13"
//! deps: hashbrown = "0.15"
//! deps: indexmap = "2"
//! deps: smallvec = "1"
//! deps: arrayvec = "0.7"
//! deps: tinyvec = { version = "1", features = ["alloc"] }
//! deps: either = "1"
//! deps: bitflags = "2"
use itertools::Itertools;

bitflags::bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct Perm: u32 {
        const R = 1;
        const W = 2;
        const X = 4;
        const RW = Self::R.bits() | Self::W.bits();
    }
}

fn main() {
    let v: Vec<u32> = (1..=30).map(|i| (i * 37) % 23).collect();
    println!("{}", v.iter().join(","));
    println!("{:?}", v.iter().tuple_windows().filter(|(a, b)| a < b).count());
    println!("{:?}", v.iter().copied().unique().sorted().collect_vec());
    println!("{:?}", v.iter().copied().sorted_by_key(|&x| std::cmp::Reverse(x)).dedup().take(5).collect_vec());
    println!("{:?}", (1..5).permutations(2).map(|p| p[0] * 10 + p[1]).sum::<u32>());
    println!("{:?}", (0..6).combinations(3).filter(|c| c.iter().sum::<u32>() == 7).collect_vec());
    println!("{:?}", (0..3).cartesian_product("ab".chars()).collect_vec());
    println!("{:?}", v.iter().copied().counts().into_iter().sorted().take(6).collect_vec());
    println!("{:?}", v.iter().copied().minmax());
    println!("{:?}", v.chunks(7).map(|c| c.iter().sum::<u32>()).collect_vec());
    let groups = v.iter().copied().chunk_by(|x| x % 2 == 0);
    println!("{:?}", groups.into_iter().map(|(k, g)| (k, g.count())).take(8).collect_vec());
    println!("{:?}", (0..4).interleave(10..13).collect_vec());
    let (big, small): (Vec<u32>, Vec<u32>) =
        v.iter().copied().partition_map(|x| if x > 11 { either::Either::Left(x) } else { either::Either::Right(x * 2) });
    println!("{big:?} {small:?}");
    println!("{:?}", itertools::iterate(1u64, |x| x * 3 % 1000).take(10).collect_vec());

    let mut hm: hashbrown::HashMap<String, Vec<u32>> = hashbrown::HashMap::new();
    for (i, x) in v.iter().enumerate() {
        hm.entry(format!("k{}", x % 5)).or_default().push(i as u32);
    }
    hm.retain(|_, l| l.len() > 5);
    let mut keys: Vec<_> = hm.iter().map(|(k, l)| (k.clone(), l.len(), l.iter().sum::<u32>())).collect();
    keys.sort();
    println!("{keys:?}");
    let hs: hashbrown::HashSet<u32> = v.iter().copied().collect();
    println!("{} {}", hs.len(), hs.contains(&22));

    let mut im: indexmap::IndexMap<&str, i32> = indexmap::IndexMap::new();
    for (i, w) in "the quick brown fox jumps over the lazy dog the end".split(' ').enumerate() {
        *im.entry(w).or_insert(0) += i as i32;
    }
    im.sort_by(|_, a, _, b| b.cmp(a));
    println!("{im:?} {:?}", im.get_index_of("fox"));
    im.swap_remove("the");
    println!("{:?}", im.keys().collect_vec());

    let mut sv: smallvec::SmallVec<[u16; 4]> = smallvec::smallvec![1, 2, 3];
    for i in 0..10 {
        sv.insert(1, i * 3);
    }
    sv.retain(|x| *x % 2 == 1);
    println!("{sv:?} {} {}", sv.spilled(), sv.capacity() >= sv.len());
    let mut av: arrayvec::ArrayVec<u8, 6> = arrayvec::ArrayVec::new();
    for i in 0..9 {
        if av.try_push(i).is_err() {
            av.remove(0);
            av.push(i);
        }
    }
    let s: arrayvec::ArrayString<16> = arrayvec::ArrayString::from("héllo").unwrap();
    println!("{av:?} {s} {}", s.len());
    let mut tv: tinyvec::TinyVec<[i32; 3]> = tinyvec::tiny_vec!(7, 8);
    tv.extend([9, 10, 11]);
    println!("{tv:?} {}", tv.is_heap());
    let p = Perm::RW | Perm::X;
    println!("{p:?} {:?} {} {:?}", p - Perm::W, p.contains(Perm::RW), Perm::from_bits(9));
}
