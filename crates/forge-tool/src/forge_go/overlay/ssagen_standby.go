// The packaged compiler's side of the driver's pool: see driver_compile.go.
package ssagen

import (
	"cmd/compile/internal/base"
	"io"
	"os"
	"strconv"
	"strings"
)

// ForgeStandby runs first in main. A process started ahead of its package
// waits here, initialized, for its directory, environment and arguments,
// then goes on as if it had been started with them. EOF is the end of the
// driver or of its need for compilers. A cut request compiles nothing.
func ForgeStandby() {
	if len(os.Args) != 2 || os.Args[1] != "--forge-standby" {
		return
	}
	data, err := io.ReadAll(os.Stdin)
	if len(data) == 0 {
		os.Exit(0)
	}
	const mark = "forge compile 1"
	f := strings.Split(string(data), "\x00")
	if err != nil || len(f) < 6 || f[0] != mark || f[len(f)-1] != mark || f[1] == "" {
		os.Exit(2)
	}
	n, err := strconv.Atoi(f[3])
	if err != nil || n < 0 || len(f)-6 < n || os.Chdir(f[2]) != nil {
		os.Exit(2)
	}
	for _, e := range f[4 : 4+n] {
		name, value, ok := strings.Cut(e, "=")
		if !ok || os.Setenv(name, value) != nil {
			os.Exit(2)
		}
	}
	os.Args = f[4+n : len(f)-1]
	// The last function to run before the process exits with status zero.
	base.AtExit(func() {
		if forgeFinished {
			os.Stdout.WriteString(f[1])
		}
	})
}

var forgeFinished bool

// ForgeFinished notes that the compilation succeeded and its outputs are
// closed. The driver then goes on while the kernel takes the process down,
// which takes longer the more memory the package needed.
func ForgeFinished() { forgeFinished = true }
