//! Darwin returns names and lstat attributes together. Require every
//! requested field, including nanosecond change times. An unsupported
//! filesystem or an incomplete entry disables the no-op check.

use super::FileIdentity;
use std::ffi::OsString;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStringExt;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

const COMMON: u32 = libc::ATTR_CMN_RETURNED_ATTRS
    | libc::ATTR_CMN_NAME
    | libc::ATTR_CMN_DEVID
    | libc::ATTR_CMN_OBJTYPE
    | libc::ATTR_CMN_MODTIME
    | libc::ATTR_CMN_CHGTIME
    | libc::ATTR_CMN_ACCESSMASK
    | libc::ATTR_CMN_FILEID;
// ATTR_CMN_ERROR in sys/attr.h. A per-entry error returns this extra
// field right after the bitmap and fails the exact check below.
const ERROR: u32 = 0x2000_0000;

pub(super) struct Entry {
    pub name: OsString,
    pub id: FileIdentity,
    pub mode: u32,
    pub kind: u16,
}

fn number(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_ne_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

fn entry(bytes: &[u8]) -> Option<Entry> {
    // The kernel packs fields on four-byte boundaries, even off_t and
    // timespec. Decode from bytes to avoid unaligned references.
    if number(bytes, 4)? != COMMON || bytes.get(8..16)? != [0; 8] || number(bytes, 20)? != 0 {
        return None;
    }
    let kind = match number(bytes, 36)? {
        1 => libc::S_IFREG,
        2 => libc::S_IFDIR,
        5 => libc::S_IFLNK,
        _ => return None,
    };
    let wide = |at: usize| Some(u64::from_ne_bytes(bytes.get(at..at + 8)?.try_into().ok()?));
    let (len, end) = match (kind, number(bytes, 16)?) {
        (libc::S_IFDIR, 0) => (0, 84),
        (libc::S_IFREG | libc::S_IFLNK, libc::ATTR_FILE_DATALENGTH) => (wide(84)?, 92),
        _ => return None,
    };
    let start = 24 + number(bytes, 24)? as usize;
    let name = bytes.get(start..start + number(bytes, 28)? as usize)?.strip_suffix(&[0])?;
    if start < end || name.is_empty() || name == b"." || name == b".." || name.contains(&0) || name.contains(&b'/') {
        return None;
    }
    let id = FileIdentity {
        dev: number(bytes, 32)?.into(),
        ino: wide(76)?.into(),
        len,
        mtime: wide(40)? as i64,
        mtime_nsec: wide(48)? as i64,
        ctime: wide(56)? as i64,
        ctime_nsec: wide(64)? as i64,
    };
    let mode = number(bytes, 72)?;
    if id.ino == 0 || !(0..1_000_000_000).contains(&id.ctime_nsec) || !(0..1_000_000_000).contains(&id.mtime_nsec) {
        return None;
    }
    Some(Entry { name: OsString::from_vec(name.to_vec()), id, mode, kind })
}

pub(super) fn read(path: &Path, buffer: &mut [u8], left: &mut usize) -> Option<Vec<Entry>> {
    let dir = File::options().read(true).custom_flags(libc::O_NOFOLLOW | libc::O_DIRECTORY).open(path).ok()?;
    let mut list = libc::attrlist {
        bitmapcount: libc::ATTR_BIT_MAP_COUNT,
        reserved: 0,
        commonattr: COMMON | ERROR,
        volattr: 0,
        dirattr: 0,
        fileattr: libc::ATTR_FILE_DATALENGTH,
        forkattr: 0,
    };
    let mut entries = Vec::new();
    loop {
        // SAFETY: dir stays open. list and the entire writable buffer
        // live through the synchronous syscall; neither pointer escapes.
        let count = unsafe { libc::getattrlistbulk(dir.as_raw_fd(), (&raw mut list).cast(), buffer.as_mut_ptr().cast(), buffer.len(), 0) };
        let count = usize::try_from(count).ok()?;
        if count == 0 {
            entries.sort_unstable_by(|a: &Entry, b| a.name.cmp(&b.name));
            return Some(entries);
        }
        *left = left.checked_sub(count)?;
        let mut batch = &buffer[..];
        for _ in 0..count {
            let (record, rest) = batch.split_at_checked(number(batch, 0)? as usize)?;
            entries.push(entry(record)?);
            batch = rest;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::private_tmp::PrivateDir;
    use std::fs;
    use std::os::unix::fs::{MetadataExt, symlink};

    #[test]
    fn bulk_stamps_match_lstat_across_batches() {
        let tmp = PrivateDir::new("go-stamps").unwrap();
        let root = tmp.path();
        for n in 0..30 {
            fs::write(root.join(format!("src {n}.go")), vec![b'x'; n]).unwrap();
        }
        fs::create_dir(root.join("pkg")).unwrap();
        symlink("missing", root.join("dangling")).unwrap();
        let mut buf = vec![0; 1024];
        let mut left = 32;
        let entries = read(root, &mut buf, &mut left).unwrap();
        assert_eq!(entries.len(), 32);
        assert_eq!(left, 0);
        assert!(entries.windows(2).all(|pair| pair[0].name < pair[1].name));
        for file in entries {
            let md = fs::symlink_metadata(root.join(file.name)).unwrap();
            let mut id = FileIdentity::from_metadata(&md).unwrap();
            if md.is_dir() {
                id.len = 0;
            }
            assert_eq!(file.id, id);
            assert_eq!(file.mode, md.mode());
            assert_eq!(file.kind, md.mode() as u16 & libc::S_IFMT);
        }
        assert!(read(root, &mut buf, &mut left).is_none());
        let n = number(&buf, 0).unwrap() as usize;
        assert!(entry(&buf[..n]).is_some());
        for len in 0..84 {
            assert!(entry(&buf[..len]).is_none());
        }
        buf[4..8].copy_from_slice(&(COMMON | ERROR).to_ne_bytes());
        assert!(entry(&buf[..n]).is_none());
    }
}
