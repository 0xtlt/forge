//! One helper for the lifetime of a single cmd/go invocation. The parent
//! owns the only writer on stdin. Even a killed driver closes that pipe.
//! Each compiler has its own stream, request order and failure boundary.

use super::{Selection, serve_stream};
use std::fs;
use std::io::{self, Write};
use std::os::unix::fs::MetadataExt;
use std::os::unix::net::UnixListener;
use std::path::Path;
use std::sync::Arc;
use std::thread;

fn bind(path: &Path) -> io::Result<UnixListener> {
    let dir = path.parent().ok_or_else(|| io::Error::other("no work directory"))?;
    let md = fs::symlink_metadata(dir)?;
    // SAFETY: geteuid has no arguments or preconditions.
    if !path.is_absolute() || !md.is_dir() || md.mode() & 0o077 != 0 || md.uid() != unsafe { libc::geteuid() } {
        return Err(io::Error::other("expected a private work directory"));
    }
    UnixListener::bind(path)
}

pub(super) fn listen(path: &Path, selection: Selection) -> io::Result<()> {
    let listener = bind(path)?;
    let selection = Arc::new(selection);
    // cmd/go bounds the number of compilers by -p. Do not retain compiler
    // state, large frames or threads when a compilation has finished.
    thread::Builder::new().name("forge-go-listen".into()).spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            let Ok(mut input) = stream.try_clone() else { continue };
            let selection = Arc::clone(&selection);
            let _ = thread::Builder::new().name("forge-go-compile".into()).stack_size(8 << 20).spawn(move || {
                let _ = serve_stream(&mut input, &mut stream, &selection);
            });
        }
    })?;
    let mut ack = io::stdout().lock();
    ack.write_all(b"1")?;
    ack.flush()?;
    drop(ack);
    let status = io::copy(&mut io::stdin().lock(), &mut io::sink());
    let _ = fs::remove_file(path);
    status.map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::private_tmp::PrivateDir;
    use std::os::unix::fs::{PermissionsExt, symlink};
    use std::os::unix::net::UnixStream;

    #[test]
    fn only_listen_inside_a_private_work_directory() {
        let temp = PrivateDir::new("go-listener").unwrap();
        let dir = temp.path().join("work");
        fs::create_dir(&dir).unwrap();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
        let path = dir.join("s");
        assert!(bind(&path).is_err());
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
        let link = temp.path().join("link");
        symlink(&dir, &link).unwrap();
        assert!(bind(&link.join("s")).is_err());
        fs::write(&path, "existing").unwrap();
        assert!(bind(&path).is_err());
        assert_eq!(fs::read(&path).unwrap(), b"existing");
        fs::remove_file(&path).unwrap();
        if path.as_os_str().len() < 104 {
            let _server = bind(&path).unwrap();
            assert!(bind(&path).is_err());
        }
    }

    #[test]
    fn an_interrupted_frame_affects_only_one_connection() {
        let selection = Selection::All;
        for valid in [true, false, true] {
            let (mut client, mut stream) = UnixStream::pair().unwrap();
            client.write_all(&3u32.to_le_bytes()).unwrap();
            if valid {
                client.write_all(b"bad").unwrap();
            }
            client.shutdown(std::net::Shutdown::Write).unwrap();
            let result = serve_stream(&mut stream.try_clone().unwrap(), &mut stream, &selection);
            if valid {
                result.unwrap();
                assert_eq!(super::super::read_frame(&mut client).unwrap().unwrap(), super::super::answer(b"bad", &selection).as_bytes());
            } else {
                assert_eq!(result.unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
            }
        }
    }
}
