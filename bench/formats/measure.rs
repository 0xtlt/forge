//! Isolated client. The benchmark generator supplies imports and storage type.
mod model;
use model::*;
use std::hint::black_box;

#[cfg(feature = "count")]
mod counter;

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let input = std::fs::read_to_string(&args[1]).unwrap();
    let rounds: usize = args[2].parse().unwrap();
    let expected_rows: usize = args[3].parse().unwrap();
    let mut canonical = None;
    for trial in 0..=rounds {
        #[cfg(feature = "count")]
        let start = counter::counts();
        #[cfg(not(feature = "count"))]
        let start = std::time::Instant::now();
        let data: Manifest = black_box(codec::from_str(black_box(&input)).unwrap());
        #[cfg(feature = "count")]
        let read = counter::counts();
        #[cfg(not(feature = "count"))]
        let read = std::time::Instant::now();
        let text = black_box(codec::to_string(black_box(&data)).unwrap());
        #[cfg(feature = "count")]
        let done = counter::counts();
        #[cfg(not(feature = "count"))]
        let done = std::time::Instant::now();

        assert_eq!(data.services.len(), expected_rows);
        if let Some(expected) = &canonical {
            assert_eq!(expected, &text);
        } else {
            let decoded: Manifest = codec::from_str(&text).unwrap();
            assert_eq!(decoded, data);
            std::fs::write(&args[4], &text).unwrap();
            canonical = Some(text.clone());
        }
        #[cfg(feature = "count")]
        println!(
            "{trial},{},{},{},{},{},{}",
            read.0 - start.0,
            read.1 - start.1,
            done.0 - read.0,
            done.1 - read.1,
            read.2 - start.2,
            done.2 - read.2
        );
        #[cfg(not(feature = "count"))]
        println!(
            "{trial},{},{}",
            (read - start).as_nanos(),
            (done - read).as_nanos()
        );
    }
}
