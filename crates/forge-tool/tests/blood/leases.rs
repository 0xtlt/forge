// Probe a regular file in this fixture independently of the receipt code.
// Closing the file drops the lease before the test edits the source.
pub fn supported(path: &std::path::Path) -> bool {
    use std::os::fd::AsRawFd;
    let file = std::fs::File::open(path).unwrap();
    let fd = file.as_raw_fd();
    let mut fs = std::mem::MaybeUninit::<libc::statfs>::uninit();
    const SETSIG: libc::c_int = 10; // F_SETSIG on Linux x86-64.
    // SAFETY: fstatfs initializes fs on success. All fcntl calls use the live fd.
    unsafe {
        assert_eq!(libc::fstatfs(fd, fs.as_mut_ptr()), 0);
        matches!(
            fs.assume_init().f_type,
            libc::TMPFS_MAGIC | libc::EXT4_SUPER_MAGIC | libc::BTRFS_SUPER_MAGIC
        ) && libc::fcntl(fd, SETSIG, libc::SIGURG) == 0
            && libc::fcntl(fd, libc::F_SETLEASE, libc::F_RDLCK) == 0
            && libc::fcntl(fd, libc::F_GETLEASE) == libc::F_RDLCK
    }
}
