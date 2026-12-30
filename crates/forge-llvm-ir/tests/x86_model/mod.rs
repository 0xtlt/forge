//! What the `__forge_x86_*` pseudo-ops the lowering emits compute, for the
//! interpreter: AVX-512 code can be checked on machines without it.

use forge_interp::{Interpreter, Memory, Trap, Val};
use forge_ir::{Module, Type};

/// The bytes of a vector, lane 0 first.
fn bytes(v: Val) -> Vec<u8> {
    v.words().iter().flat_map(|w| w.to_le_bytes()).take(v.ty.bytes() as usize).collect()
}

fn vector(b: &[u8]) -> Val {
    let mut words = [0u128; 4];
    for (w, c) in words.iter_mut().zip(b.chunks(16)) {
        let mut a = [0; 16];
        a[..c.len()].copy_from_slice(c);
        *w = u128::from_le_bytes(a);
    }
    let ty = match b.len() {
        ..=16 => Type::V128,
        17..=32 => Type::V256,
        _ => Type::V512,
    };
    Val::from_words(ty, words)
}

/// Lanes of `n` bytes as integers.
fn lanes(v: Val, n: usize) -> Vec<u64> {
    bytes(v).chunks(n).map(|c| c.iter().rev().fold(0, |acc, &b| acc << 8 | u64::from(b))).collect()
}

fn from_lanes(l: impl IntoIterator<Item = u64>, n: usize) -> Val {
    vector(&l.into_iter().flat_map(|x| x.to_le_bytes().into_iter().take(n)).collect::<Vec<_>>())
}

fn size_of_letter(c: char) -> usize {
    match c {
        'b' => 1,
        'w' => 2,
        'd' => 4,
        'q' => 8,
        _ => panic!("lane `{c}`"),
    }
}

/// Lane `i` of the result from the lanes of two blocks.
type PickLane<'a> = dyn Fn(&[u64], &[u64], usize) -> u64 + 'a;

/// The result of `name` (without prefix, width and immediate).
fn compute(name: &str, width: usize, imm: Option<u64>, a: &[Val], mem: &mut Memory) -> Result<Option<Val>, Trap> {
    let imm = || imm.unwrap_or_else(|| panic!("{name} without an immediate"));
    let dword = |v: Val| lanes(v, 4);
    // Within each 16-byte block, lane `i` of the result.
    let blocks = |x: Val, y: Val, n: usize, f: &PickLane| {
        let (x, y) = (lanes(x, n), lanes(y, n));
        let k = 16 / n;
        from_lanes(x.chunks(k).zip(y.chunks(k)).flat_map(|(x, y)| (0..k).map(|i| f(x, y, i)).collect::<Vec<_>>()), n)
    };
    let rotate = |x: u64, by: u64, n: usize, left: bool| {
        if n == 4 {
            let (x, by) = (x as u32, by as u32 % 32);
            u64::from(if left { x.rotate_left(by) } else { x.rotate_right(by) })
        } else if left {
            x.rotate_left(by as u32 % 64)
        } else {
            x.rotate_right(by as u32 % 64)
        }
    };
    let letters = |s: &str| -> Vec<usize> { s.chars().map(size_of_letter).collect() };
    Ok(Some(match name {
        _ if name.starts_with("vpunpck") => {
            let high = name.as_bytes()[7] == b'h';
            let n = match &name[8..] {
                "bw" => 1,
                "wd" => 2,
                "dq" => 4,
                _ => 8,
            };
            blocks(a[0], a[1], n, &|x, y, i| if i % 2 == 0 { x } else { y }[i / 2 + if high { x.len() / 2 } else { 0 }])
        }
        "vpshufd" => blocks(a[0], a[0], 4, &|x, _, i| x[(imm() >> (2 * i) & 3) as usize]),
        "vshufps" | "shufps" => blocks(a[0], a[1], 4, &|x, y, i| if i < 2 { x } else { y }[(imm() >> (2 * i) & 3) as usize]),
        "vpalignr" => blocks(a[0], a[1], 1, &|x, y, i| {
            let at = i + imm() as usize;
            if at < 16 { y[at] } else { x[at - 16] }
        }),
        "vpshufb" => blocks(a[0], a[1], 1, &|x, y, i| if y[i] & 0x80 != 0 { 0 } else { x[y[i] as usize & 15] }),
        "vperm2i128" => {
            let all = [bytes(a[0]), bytes(a[1])].concat();
            let half = |sel: u64| if sel & 8 != 0 { vec![0; 16] } else { all[16 * (sel & 3) as usize..][..16].to_vec() };
            vector(&[half(imm()), half(imm() >> 4)].concat())
        }
        "vpermq" => {
            let x = lanes(a[0], 8);
            from_lanes((0..4).map(|i| x[(imm() >> (2 * i) & 3) as usize]), 8)
        }
        _ if name.starts_with("vpermi2") => {
            let n = size_of_letter(name.chars().last().unwrap());
            let all = [lanes(a[0], n), lanes(a[2], n)].concat();
            from_lanes(lanes(a[1], n).iter().map(|&i| all[i as usize % all.len()]), n)
        }
        _ if name.starts_with("vpermvar") => {
            let n = size_of_letter(name.chars().last().unwrap());
            let x = lanes(a[0], n);
            from_lanes(lanes(a[1], n).iter().map(|&i| x[i as usize % x.len()]), n)
        }
        "vpsrlvd" | "vpsrlvq" | "vpsllvd" | "vpsllvq" => {
            let n = size_of_letter(name.chars().last().unwrap());
            let one = |(x, by): (u64, u64)| if by >= 8 * n as u64 { 0 } else if name.contains("srl") { x >> by } else { x << by };
            from_lanes(lanes(a[0], n).into_iter().zip(lanes(a[1], n)).map(one), n)
        }
        _ if name.starts_with("vpblendm") => {
            let n = size_of_letter(name.chars().last().unwrap());
            let (x, y, m) = (lanes(a[1], n), lanes(a[2], n), a[0].as_u64());
            from_lanes((0..x.len()).map(|i| if m >> i & 1 != 0 { y[i] } else { x[i] }), n)
        }
        "vprold" | "vprolq" | "vprord" | "vprorq" => {
            let n = size_of_letter(name.chars().last().unwrap());
            from_lanes(lanes(a[0], n).iter().map(|&x| rotate(x, imm(), n, name.contains("ol"))), n)
        }
        "vprolvd" | "vprolvq" | "vprorvd" | "vprorvq" => {
            let n = size_of_letter(name.chars().last().unwrap());
            from_lanes(lanes(a[0], n).iter().zip(lanes(a[1], n)).map(|(&x, by)| rotate(x, by, n, name.contains("ol"))), n)
        }
        _ if name.starts_with("vpmovsx") || name.starts_with("vpmovzx") => {
            let &[from, to] = &letters(&name[7..])[..] else { panic!("{name}") };
            let sh = 64 - 8 * from as u32;
            let signed = name.as_bytes()[5] == b's';
            let wide = |x: u64| if signed { ((x << sh) as i64 >> sh) as u64 } else { x };
            from_lanes(lanes(a[0], from).into_iter().take(width / to).map(wide), to)
        }
        _ if name.starts_with("vpmov") => {
            let &[from, to] = &letters(&name[5..])[..] else { panic!("{name}") };
            let (x, src, m) = (lanes(a[0], from), lanes(a[1], to), a[2].as_u64());
            from_lanes((0..x.len()).map(|i| if m >> i & 1 != 0 { x[i] } else { src[i] }), to)
        }
        "cvtdq2pd" => from_lanes(dword(a[0]).iter().map(|&x| f64::from(x as u32 as i32).to_bits()), 8),
        "cvtps2pd" => from_lanes(dword(a[0]).iter().map(|&x| f64::from(f32::from_bits(x as u32)).to_bits()), 8),
        "cvtpd2ps" => from_lanes(lanes(a[0], 8).iter().map(|&x| u64::from((f64::from_bits(x) as f32).to_bits())), 4),
        "vfmadd_ps" | "vfmaddps" => {
            let f = |x: u64| f32::from_bits(x as u32);
            let (x, y, z) = (dword(a[0]), dword(a[1]), dword(a[2]));
            from_lanes((0..x.len()).map(|i| u64::from(f(x[i]).mul_add(f(y[i]), f(z[i])).to_bits())), 4)
        }
        "vpternlogd" | "vpternlogq" => {
            let [x, y, z] = [0, 1, 2].map(|i| bytes(a[i]));
            let bit = |i: usize, k: usize| imm() >> ((x[i] >> k & 1) << 2 | (y[i] >> k & 1) << 1 | z[i] >> k & 1) & 1;
            vector(&(0..x.len()).map(|i| (0..8).map(|k| (bit(i, k) as u8) << k).sum()).collect::<Vec<u8>>())
        }
        "vpsrld" | "vpsrlq" | "vpslld" | "vpsllq" => {
            let n = size_of_letter(name.chars().last().unwrap());
            let (by, bits) = (lanes(a[1], 8)[0], 8 * n as u64);
            let one = |x: u64| if by >= bits { 0 } else if name.contains("srl") { x >> by } else { x << by };
            from_lanes(lanes(a[0], n).into_iter().map(one), n)
        }
        _ if name.starts_with("vpcompress") || name.starts_with("vpexpand") => {
            let n = size_of_letter(name.chars().last().unwrap());
            let (x, mut r, m) = (lanes(a[0], n), lanes(a[1], n), a[2].as_u64());
            let selected = (0..x.len()).filter(|i| m >> i & 1 != 0);
            for (low, lane) in selected.enumerate() {
                if name.starts_with("vpcompress") { r[low] = x[lane] } else { r[lane] = x[low] }
            }
            from_lanes(r, n)
        }
        _ if name.starts_with("maskstore_epi") || name.starts_with("maskload_epi") => {
            let load = name.starts_with("maskload");
            let n = name.rsplit("epi").next().unwrap().parse::<usize>().unwrap() / 8;
            let (p, m) = (a[0].as_u64(), a[1].as_u64());
            let mut v = lanes(a[2], n);
            for (i, x) in v.iter_mut().enumerate().filter(|(i, _)| m >> i & 1 != 0) {
                let at = p + (i * n) as u64;
                if load {
                    *x = mem.read_uint(at, n as u32)? as u64;
                } else {
                    mem.write_uint(at, n as u32, u128::from(*x))?;
                }
            }
            if !load {
                return Ok(None);
            }
            from_lanes(v, n)
        }
        _ => panic!("no model of __forge_x86_{name}"),
    }))
}

/// Serves the pseudo-ops `m` calls.
pub fn register(it: &mut Interpreter<'_>, m: &Module) {
    for f in &m.decls.funcs {
        let Some(op) = f.name.strip_prefix("__forge_x86_") else { continue };
        if op == "prefetch" {
            it.register_host(&f.name, |_, _| Ok(Vec::new()));
            continue;
        }
        // `<name>_<width>[_<immediate>]`.
        let parts: Vec<&str> = op.split('_').collect();
        let at = parts.iter().rposition(|p| matches!(*p, "128" | "256" | "512")).unwrap_or_else(|| panic!("width of {op}"));
        // An immediate can look like a width.
        let at = if at + 1 == parts.len() && at > 0 && matches!(parts[at - 1], "128" | "256" | "512") { at - 1 } else { at };
        let (name, width) = (parts[..at].join("_"), parts[at].parse::<usize>().unwrap() / 8);
        let imm = parts.get(at + 1).map(|i| i.parse::<u64>().unwrap());
        it.register_host(&f.name, move |mem, args| Ok(compute(&name, width, imm, args, mem)?.into_iter().collect()));
    }
}
