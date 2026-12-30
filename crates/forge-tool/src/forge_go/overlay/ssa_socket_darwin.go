// The installed driver and compiler share a private, per-build helper on
// Darwin. Keep the portable compiler independent of net and of Unix sockets.
package ssa

import (
	"os"
	"syscall"
)

func init() {
	forgeConnect = func(path string) *os.File {
		syscall.ForkLock.RLock()
		fd, err := syscall.Socket(syscall.AF_UNIX, syscall.SOCK_STREAM, 0)
		if err == nil {
			syscall.CloseOnExec(fd)
		}
		syscall.ForkLock.RUnlock()
		if err != nil {
			return nil
		}
		// If the worker is gone or busy, retain the usual per-compiler
		// helper. A nonblocking descriptor gives os.File deadline support.
		if syscall.SetNonblock(fd, true) != nil || syscall.Connect(fd, &syscall.SockaddrUnix{Name: path}) != nil {
			syscall.Close(fd)
			return nil
		}
		return os.NewFile(uintptr(fd), path)
	}
}
