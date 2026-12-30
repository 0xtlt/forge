package work

import (
	"cmd/go/internal/base"
	"encoding/json"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"unicode/utf8"
)

// Reuse cmd/asm for standard sources. The bindings are private pipes:
// no listener or process is left behind after this go command exits.
var forgeASM struct {
	sync.Mutex
	cmd      *exec.Cmd
	request  *json.Encoder
	in       io.WriteCloser
	out      *os.File
	disabled bool
}

func init() {
	base.AtExit(func() {
		forgeASM.Lock()
		defer forgeASM.Unlock()
		forgeStopASM(false)
	})
}

func forgeStopASM(failed bool) {
	forgeASM.disabled = true
	if cmd := forgeASM.cmd; cmd != nil {
		forgeASM.in.Close()
		forgeASM.out.Close()
		if failed {
			cmd.Process.Kill()
		}
		cmd.Wait()
		forgeASM.cmd = nil
	}
}

func forgeStartASM(env []string) bool {
	exe := os.Getenv("__FORGE_GO_ASM")
	if !filepath.IsAbs(exe) {
		return false
	}
	cmd := exec.Command(exe, "--forge-asm-worker")
	cmd.Env = append(cmd.Environ(), env...)
	data, ack, err := os.Pipe()
	if err != nil {
		return false
	}
	defer ack.Close()
	cmd.Stdout, cmd.Stderr = ack, ack
	input, err := cmd.StdinPipe()
	if err != nil {
		data.Close()
		return false
	}
	if err := cmd.Start(); err != nil {
		input.Close()
		data.Close()
		return false
	}
	forgeASM.cmd, forgeASM.in, forgeASM.out = cmd, input, data
	forgeASM.request = json.NewEncoder(input)
	return true
}

// Refuse arbitrary assembler flags, response files, and strings that
// can't be round-tripped losslessly in the pipe protocol. Diagnostics or
// a crashed child fall through to cmd/go's original assembler command.
func (sh *Shell) forgeAssemble(dir string, env, args []string) bool {
	p := sh.action.Package
	if !p.Standard || len(p.Internal.Asmflags) != 0 || !filepath.IsAbs(dir) || !utf8.ValidString(dir) {
		return false
	}
	for _, s := range args {
		if !utf8.ValidString(s) || strings.HasPrefix(s, "@") {
			return false
		}
	}
	for i := 1; i < len(args); i++ {
		switch args[i] {
		case "-p", "-trimpath", "-I", "-D", "-o":
			i++
		case "-std", "-gensymabis", "-shared":
		default:
			if !filepath.IsAbs(args[i]) || !strings.HasSuffix(args[i], ".s") {
				return false
			}
		}
	}
	forgeASM.Lock()
	defer forgeASM.Unlock()
	if forgeASM.disabled {
		return false
	}
	if forgeASM.cmd == nil && !forgeStartASM(env) {
		forgeStopASM(true)
		return false
	}
	if err := forgeASM.request.Encode(append([]string{dir}, args...)); err == nil {
		var ack [1]byte
		if _, err := io.ReadFull(forgeASM.out, ack[:]); err == nil && ack[0] == 0 {
			return true
		}
	}
	forgeStopASM(true)
	return false
}
