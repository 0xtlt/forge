//! deps: flate2 = "1"
//! deps: miniz_oxide = "0.8"
//! deps: lz4_flex = "0.11"
//! deps: crc32fast = "1"
use std::io::{Read, Write};

fn data(n: usize) -> Vec<u8> {
    let words = [&b"compress"[..], b"the", b"quick", b"0123456789", b"aaaaaaaaaaaaaaaa", b"\x00\x01\x02\xff"];
    let mut out = Vec::new();
    let mut x = 99u32;
    while out.len() < n {
        x = x.wrapping_mul(1103515245).wrapping_add(12345);
        out.extend_from_slice(words[(x >> 16) as usize % words.len()]);
        if x & 0x700 == 0 {
            out.push((x >> 24) as u8);
        }
    }
    out.truncate(n);
    out
}

fn main() {
    for n in [0usize, 1, 100, 5000, 300_000] {
        let d = data(n);
        for level in [1, 6, 9] {
            let mut e = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::new(level));
            e.write_all(&d).unwrap();
            let z = e.finish().unwrap();
            let mut back = Vec::new();
            flate2::read::ZlibDecoder::new(&z[..]).read_to_end(&mut back).unwrap();
            assert_eq!(back, d);
            println!("zlib n={n} l={level}: {} crc {:08x}", z.len(), crc32fast::hash(&z));
        }
        let mut g = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        g.write_all(&d).unwrap();
        let gz = g.finish().unwrap();
        let mut s = Vec::new();
        flate2::read::GzDecoder::new(&gz[..]).read_to_end(&mut s).unwrap();
        println!("gzip {} {}", gz.len(), s == d);
        let m = miniz_oxide::deflate::compress_to_vec(&d, 7);
        let mb = miniz_oxide::inflate::decompress_to_vec(&m).unwrap();
        println!("miniz {} {}", m.len(), mb == d);
        let l = lz4_flex::compress_prepend_size(&d);
        let lb = lz4_flex::decompress_size_prepended(&l).unwrap();
        println!("lz4 {} {} crc {:08x}", l.len(), lb == d, crc32fast::hash(&l));
    }
    println!("{:?}", miniz_oxide::inflate::decompress_to_vec(b"not deflate data at all").is_err());
}
