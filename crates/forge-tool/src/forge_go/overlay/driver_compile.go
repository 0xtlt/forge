package work

import (
	"bytes"
	"cmd/go/internal/base"
	"cmd/go/internal/cfg"
	"crypto/rand"
	"errors"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

// A compiler process spends its first milliseconds in dyld, the Go
// runtime and package initialization, before it looks at its arguments.
// Start the next process while the current packages compile. Each process
// still compiles exactly one package and exits: it reads its directory,
// environment additions and arguments from a private pipe, then runs the
// compiler's ordinary main. EOF without a request ends it, so none is left
// behind when this command exits or dies.
type forgeCompiler struct {
	cmd *exec.Cmd
	in  io.WriteCloser
	out *os.File // its standard output and error
}

var forgeCompilers struct {
	sync.Mutex
	exe      string
	idle     []*forgeCompiler
	starting int
	limit    int
	stopped  bool
	pending  map[*Action]bool // package builds not yet compiled or reused
	busy     sync.WaitGroup   // processes being started or reaped
}

func init() {
	base.AtExit(forgeStopCompilers)
}

// Keep the small per-process target for concurrent package builds. The
// runtime is a single large prerequisite of the rest of the library, so
// give just that compiler more room before collecting its short-lived heap.
// Explicit runtime settings always win.
func forgeCompilerEnv(buildingRuntime bool) []string {
	if os.Getenv("GOGC") != "" || os.Getenv("GOMEMLIMIT") != "" {
		return nil
	}
	if buildingRuntime {
		return []string{"GOGC=off", "GOMEMLIMIT=768MiB"}
	}
	return []string{"GOGC=off", "GOMEMLIMIT=240MiB"}
}

func forgeStartCompiler(exe string) *forgeCompiler {
	out, to, err := os.Pipe()
	if err != nil {
		return nil
	}
	defer to.Close()
	c := &forgeCompiler{cmd: exec.Command(exe, "--forge-standby"), out: out}
	c.cmd.Stdout, c.cmd.Stderr = to, to
	c.cmd.Env = append(c.cmd.Environ(), forgeCompilerEnv(false)...)
	if c.in, err = c.cmd.StdinPipe(); err != nil {
		out.Close()
		return nil
	}
	if c.cmd.Start() != nil {
		c.in.Close()
		out.Close()
		return nil
	}
	return c
}

// wait returns the output of c and its result. A compiler that has closed
// its outputs says so with token. Its process then ends on its own, unless
// the caller needs its resource usage.
func (c *forgeCompiler) wait(token string, usage bool) ([]byte, error) {
	var out []byte
	buf := make([]byte, 4<<10)
	for {
		n, err := c.out.Read(buf)
		out = append(out, buf[:n]...)
		if data, ok := bytes.CutSuffix(out, []byte(token)); ok && !usage {
			c.reap()
			return data, nil
		}
		if err != nil {
			break
		}
	}
	c.out.Close()
	err := c.cmd.Wait()
	return bytes.TrimSuffix(out, []byte(token)), err
}

// reap waits for a finished process without holding an execution slot.
func (c *forgeCompiler) reap() {
	c.out.Close()
	p := &forgeCompilers
	p.Lock()
	defer p.Unlock()
	if !p.stopped {
		p.busy.Add(1)
		go func() {
			defer p.busy.Done()
			c.cmd.Wait()
		}()
	}
}

func forgeStopCompilers() {
	p := &forgeCompilers
	p.Lock()
	p.stopped = true
	p.Unlock()
	p.busy.Wait()
	p.Lock()
	idle := p.idle
	p.idle = nil
	p.Unlock()
	for _, c := range idle {
		c.in.Close()
		c.out.Close()
	}
	for _, c := range idle {
		c.cmd.Wait()
	}
}

// forgePool prepares the pool for a build's actions. Nothing starts until
// the first package has to be compiled.
func forgePool(all []*Action) {
	exe := os.Getenv("__FORGE_GO_COMPILE")
	if !forgeWrapper() || !filepath.IsAbs(exe) || os.Getenv("__FORGE_GO_DRIVER") == "" {
		return
	}
	p := &forgeCompilers
	p.Lock()
	defer p.Unlock()
	p.exe = exe
	p.limit = min(cfg.BuildP, runtime.GOMAXPROCS(0), 4)
	p.pending = make(map[*Action]bool)
	for _, a := range all {
		if a.Mode == "build" && a.Package != nil && len(a.Package.GoFiles) != 0 && a.Package.ImportPath != "unsafe" {
			p.pending[a] = true
		}
	}
}

// forgeDone notes that a needs no compiler anymore.
func forgeDone(a *Action) {
	p := &forgeCompilers
	p.Lock()
	defer p.Unlock()
	delete(p.pending, a)
}

// forgeTake returns a started compiler and replaces it when more packages
// may need one.
func forgeTake(a *Action) *forgeCompiler {
	p := &forgeCompilers
	p.Lock()
	if p.stopped || p.exe == "" {
		p.Unlock()
		return nil
	}
	delete(p.pending, a)
	var c *forgeCompiler
	if n := len(p.idle); n != 0 {
		c, p.idle = p.idle[0], slices.Delete(p.idle, 0, 1)
	}
	for len(p.idle)+p.starting < min(p.limit, len(p.pending)) {
		p.starting++
		p.busy.Add(1)
		go func() {
			defer p.busy.Done()
			next := forgeStartCompiler(p.exe)
			p.Lock()
			defer p.Unlock()
			p.starting--
			if next != nil {
				p.idle = append(p.idle, next)
			}
		}()
	}
	p.Unlock()
	if c == nil {
		c = forgeStartCompiler(p.exe)
	}
	return c
}

// forgeCompile is runOut for the packaged compiler. It reports false when
// the compiler never got the whole request, and the caller runs its own.
func (sh *Shell) forgeCompile(dir string, env, args []string) ([]byte, error, bool) {
	if !filepath.IsAbs(dir) || args[0] != forgeCompilers.exe || slices.ContainsFunc(args, func(s string) bool { return strings.HasPrefix(s, "@") }) {
		return nil, nil, false
	}
	env = append([]string{"PWD=" + dir, "TOOLEXEC_IMPORTPATH=" + sh.action.Package.Desc()}, env...)
	token := "\nforge compiled " + rand.Text() + "\n"
	fields := append([]string{forgeRequest, token, dir, strconv.Itoa(len(env))}, env...)
	fields = append(append(fields, args...), forgeRequest)
	if slices.ContainsFunc(fields, func(s string) bool { return strings.Contains(s, "\x00") }) {
		return nil, nil, false
	}
	c := forgeTake(sh.action)
	if c == nil {
		return nil, nil, false
	}
	start := time.Now()
	_, sent := io.WriteString(c.in, strings.Join(fields, "\x00"))
	c.in.Close()
	aj := sh.action.json
	out, err := c.wait(token, aj != nil)
	if sent != nil {
		return nil, nil, false
	}
	if aj != nil {
		aj.Cmd = append(aj.Cmd, joinUnambiguously(args))
		aj.CmdReal += time.Since(start)
		if ps := c.cmd.ProcessState; ps != nil {
			aj.CmdUser += ps.UserTime()
			aj.CmdSys += ps.SystemTime()
		}
	}
	if err != nil {
		err = errors.New(args[0] + ": " + err.Error())
	}
	return out, err, true
}

const forgeRequest = "forge compile 1"

// forgeStandard reports whether the packaged compiler can stand in for the
// release's own on a package of the standard library. Without a helper it
// is the same compiler for the same host and target, so its archives are the
// same. Anything but the default flags keeps the original executable.
func forgeStandard(a *Action, env, args []string) bool {
	p := a.Package
	if len(env) != 0 || !p.Standard || !p.Goroot || len(p.Internal.Gcflags) != 0 || p.Internal.FuzzInstrument ||
		p.Internal.Cover.Cfg != "" || p.Internal.PGOProfile != "" || p.Internal.OmitDebug || cfg.BuildRace || cfg.BuildMSan || cfg.BuildASan ||
		len(forcedGcflags) != 0 && !slices.Equal(forcedGcflags, []string{"-shared"}) ||
		cfg.Goos != runtime.GOOS || cfg.Goarch != runtime.GOARCH || !slices.Contains(args, "-std") {
		return false
	}
	for _, name := range []string{"GOCOMPILEDEBUG", "GOSSAFUNC", "GOSSADIR", "GOARM64"} {
		if os.Getenv(name) != "" {
			return false
		}
	}
	return true
}
