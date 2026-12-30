use forge_log::{flush, info, Logger};
use std::io::{self, Write};
use std::sync::atomic::{AtomicUsize, Ordering};

static WRITES: AtomicUsize = AtomicUsize::new(0);

struct RecursiveWriter;

impl Write for RecursiveWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        WRITES.fetch_add(1, Ordering::Relaxed);
        info!("nested");
        assert_eq!(flush().unwrap_err().kind(), io::ErrorKind::WouldBlock);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        info!("nested flush");
        Ok(())
    }
}

#[test]
fn nested_logging_and_flushing_do_not_relock_the_sink() {
    Logger::builder()
        .filter("info")
        .writer(RecursiveWriter)
        .init()
        .unwrap();
    info!("outer");
    flush().unwrap();
    assert_eq!(WRITES.load(Ordering::Relaxed), 1);
}
