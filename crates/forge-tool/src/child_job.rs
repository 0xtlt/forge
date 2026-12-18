//! Windows child processes that end with the process that started them.
//!
//! A job object holds cargo or rustc with kill-on-close; the child is
//! created suspended so it is in the job before its first instruction and
//! resumed through its process handle.

use std::ffi::c_void;
use std::io;
use std::os::windows::io::{AsHandle, AsRawHandle, FromRawHandle, OwnedHandle};
use std::os::windows::process::CommandExt;
use std::process::{Child, Command};

#[repr(C)]
#[derive(Default)]
struct Limits {
    times: [i64; 2],
    flags: u32,
    working_set: [usize; 2],
    active_processes: u32,
    affinity: usize,
    priority_class: u32,
    scheduling_class: u32,
    io: [u64; 6],
    memory: [usize; 4],
}

const EXTENDED_LIMIT_INFORMATION: i32 = 9;
const KILL_ON_JOB_CLOSE: u32 = 0x2000;
const CREATE_SUSPENDED: u32 = 0x4;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateJobObjectW(attributes: *const c_void, name: *const u16) -> *mut c_void;
    fn SetInformationJobObject(job: *mut c_void, class: i32, info: *const c_void, len: u32) -> i32;
    fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
    fn WaitForSingleObject(handle: *mut c_void, milliseconds: u32) -> u32;
}

#[link(name = "ntdll")]
unsafe extern "system" {
    fn NtResumeProcess(process: *mut c_void) -> i32;
}

/// Starts `cmd` in a job of its own, which it is in before it runs: it is
/// suspended until then. It does not run at all when this fails.
pub(crate) fn spawn(cmd: &mut Command) -> io::Result<(Child, Job)> {
    let handle = create()?;
    limit(&handle, KILL_ON_JOB_CLOSE)?;
    let child = cmd.creation_flags(CREATE_SUSPENDED).spawn();
    cmd.creation_flags(0);
    let mut child = child?;
    let process = match assign(&handle, &child).and_then(|process| resume(&process).map(|()| process)) {
        Ok(process) => process,
        Err(e) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(e);
        }
    };
    Ok((child, Job { handle, process }))
}

fn create() -> io::Result<OwnedHandle> {
    // SAFETY: no attributes (no child inherits it), no name.
    let handle = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
    if handle.is_null() {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: a handle that is ours.
    Ok(unsafe { OwnedHandle::from_raw_handle(handle) })
}

fn limit(job: &OwnedHandle, flags: u32) -> io::Result<()> {
    let limits = Limits { flags, ..Limits::default() };
    // SAFETY: a valid handle, and the structure of this class.
    let set = unsafe {
        SetInformationJobObject(
            job.as_raw_handle(),
            EXTENDED_LIMIT_INFORMATION,
            (&raw const limits).cast(),
            size_of::<Limits>() as u32,
        )
    };
    if set == 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
}

fn assign(job: &OwnedHandle, child: &Child) -> io::Result<OwnedHandle> {
    let process = child.as_handle().try_clone_to_owned()?;
    // SAFETY: two valid handles.
    if unsafe { AssignProcessToJobObject(job.as_raw_handle(), process.as_raw_handle()) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(process)
}

/// Resumes a suspended process through its handle. The child has only one
/// thread before it runs.
fn resume(process: &OwnedHandle) -> io::Result<()> {
    // SAFETY: a valid process handle owned by this process.
    let status = unsafe { NtResumeProcess(process.as_raw_handle()) };
    if status >= 0 {
        Ok(())
    } else {
        Err(io::Error::other(format!("cannot resume child process: NTSTATUS {status:#x}")))
    }
}

/// What is in it ends with this process, or when this is dropped while the
/// process it was made for runs.
#[derive(Debug)]
pub(crate) struct Job {
    handle: OwnedHandle,
    process: OwnedHandle,
}

impl Drop for Job {
    fn drop(&mut self) {
        // SAFETY: a valid handle.
        if unsafe { WaitForSingleObject(self.process.as_raw_handle(), 0) } == 0 {
            // It ended. The servers of the linker live on.
            let _ = limit(&self.handle, 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_process_runs_once_it_is_in_its_job_and_ends_with_it() {
        let mut cmd = Command::new("cmd");
        cmd.args(["/c", "exit 7"]);
        let (mut child, job) = spawn(&mut cmd).unwrap();
        assert_eq!(child.wait().unwrap().code(), Some(7));
        drop(job);
        // The command is not left suspending what it starts.
        assert_eq!(cmd.status().unwrap().code(), Some(7));
        let mut cmd = Command::new("ping");
        let cmd = cmd.args(["-n", "60", "127.0.0.1"]);
        cmd.stdout(std::process::Stdio::null());
        let (mut child, job) = spawn(cmd).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert!(child.try_wait().unwrap().is_none());
        let started = std::time::Instant::now();
        drop(job);
        child.wait().unwrap();
        assert!(started.elapsed() < std::time::Duration::from_secs(20));
    }
}
