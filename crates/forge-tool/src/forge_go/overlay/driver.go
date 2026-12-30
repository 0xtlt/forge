// Forge's optional addition to cmd/go/internal/work. cmd/go still builds the
// graph, computes the action IDs, supplies the arguments and runs every tool.
// Dispatch ordinary compiles and assemblies in the parent instead of starting
// a second copy of the Forge executable to launch each child.
package work

import (
	"cmd/go/internal/base"
	"cmd/go/internal/cache"
	"cmd/go/internal/cfg"
	"fmt"
	"internal/buildcfg"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"time"
)

func forgeNote(file, format string, args ...any) {
	if dir := os.Getenv("__FORGE_GO_STATS"); dir != "" {
		if f, err := os.OpenFile(filepath.Join(dir, file), os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0600); err == nil {
			fmt.Fprintf(f, format, args...)
			f.Close()
		}
	}
}

// Start the worker after cmd/go has created its private work
// directory. The sole writer on its lifetime pipe belongs to this process.
// If the driver is killed, the worker sees EOF without needing a signal.
var forgeWorker struct {
	sync.Mutex
	started bool
	address string
	stop    func()
}

func init() {
	base.AtExit(func() {
		forgeWorker.Lock()
		defer forgeWorker.Unlock()
		forgeWorker.started = true // no late start during shutdown
		if forgeWorker.stop != nil {
			forgeWorker.stop()
			forgeWorker.stop = nil
		}
	})
}

func (sh *Shell) forgeHelper(exe string) string {
	forgeWorker.Lock()
	defer forgeWorker.Unlock()
	if forgeWorker.started {
		return forgeWorker.address
	}
	forgeWorker.started = true
	forgeWorker.address = exe
	path := filepath.Join(sh.workDir, "forge.sock")
	if !filepath.IsAbs(path) || len(path) >= 104 || strings.ContainsAny(path, "\n\r") || os.Getenv("__FORGE_GO_PROFILE") != "" {
		return exe
	}
	ready, ack, err := os.Pipe()
	if err != nil {
		return exe
	}
	defer ready.Close()
	cmd := exec.Command(exe, "go", "--forge-internal-codegen")
	cmd.Env = append(os.Environ(), "__FORGE_GO_CODEGEN=listen:"+path)
	cmd.Stdout = ack
	lifetime, err := cmd.StdinPipe()
	if err != nil {
		ack.Close()
		return exe
	}
	err = cmd.Start()
	ack.Close()
	if err != nil {
		lifetime.Close()
		return exe
	}
	stop := func() {
		lifetime.Close()
		cmd.Wait()
	}
	var b [1]byte
	err = ready.SetReadDeadline(time.Now().Add(5 * time.Second))
	if err == nil {
		_, err = io.ReadFull(ready, b[:])
	}
	if err != nil || b[0] != '1' {
		cmd.Process.Kill()
		stop()
		return exe
	}
	forgeWorker.stop = stop
	forgeWorker.address = "unix:" + path + "\n" + exe
	return forgeWorker.address
}

func forgeWrapper() bool {
	cmd := cfg.BuildToolexec
	return len(cmd) == 3 && cmd[1] == "go" && cmd[2] == "--forge-internal-toolexec" &&
		!cfg.BuildX && !cfg.BuildN && os.Getenv("__FORGE_GO_TOOLEXEC_NEXT") == "" &&
		cmd[0] == os.Getenv("__FORGE_GO_DRIVER")
}

// Release tool IDs are exactly the trimmed -V=full output recorded when
// packaging. Reuse them only with identical tools and default experiments.
func forgeToolID(name, path string) string {
	switch name {
	case "compile", "asm", "link":
		if forgeWrapper() && path == base.Tool(name) && buildcfg.Experiment.String() == "" &&
			runtime.Version() == os.Getenv("__FORGE_GO_OVERLAY_VERSION") {
			return name + " version " + runtime.Version()
		}
	}
	return ""
}

// Return false to run the ordinary -toolexec chain. This path is only
// installed for native, uninstrumented builds with Forge's own wrapper.
func (sh *Shell) forgeDispatch(dir string, env, line []string) ([]byte, error, bool) {
	if len(line) < 5 || !forgeWrapper() || !slices.Equal(line[:3], cfg.BuildToolexec) || sh.action == nil || sh.action.Package == nil {
		return nil, nil, false
	}
	name := filepath.Base(line[3])
	if (name != "compile" && name != "asm") || line[3] != base.Tool(name) || slices.Contains(line[4:], "-V=full") {
		return nil, nil, false
	}
	start := time.Now()
	args := line[3:]
	stock := os.Getenv("__FORGE_GO_RELINK") == "stock"
	if !stock && name == "asm" && sh.forgeAssemble(dir, env, args) {
		forgeNote("actions.log", "asm\t%d\n", time.Since(start).Milliseconds())
		return nil, nil, true
	}
	if name == "compile" {
		changed := env
		// Prefer the distribution's profile-optimized compiler for the
		// largest runtime build. A standby process already has its
		// per-package heap settings before it receives the arguments.
		p := sh.action.Package
		buildingRuntime := p.Standard && p.Goroot && p.ImportPath == "runtime"
		if !stock || (p.Standard && p.Goroot) {
			env = append(slices.Clone(env), forgeCompilerEnv(buildingRuntime)...)
		}
		mark := os.Getenv("__FORGE_GO_MARK")
		compiler := os.Getenv("__FORGE_GO_COMPILE")
		at := slices.IndexFunc(args, func(s string) bool { return strings.HasPrefix(s, "-forge=") })
		if at != -1 {
			if mark == "" || args[at] != "-forge="+mark || !filepath.IsAbs(compiler) || sh.action.Package.Standard || sh.action.Objdir == "" ||
				slices.Contains(args, "-std") || slices.Contains(args, "-+") || slices.Contains(args, "-compiling-runtime") ||
				slices.ContainsFunc(args[at+1:], func(s string) bool { return strings.HasPrefix(s, "-forge=") }) {
				return nil, nil, false
			}
			for i, a := range args {
				switch a {
				case "-race", "-asan", "-msan", "-N", "-dynlink", "-linkshared":
					return nil, nil, false
				}
				if strings.HasPrefix(a, "-coveragecfg") || strings.HasPrefix(a, "-d=") ||
					strings.HasPrefix(a, "-goversion=") || strings.HasPrefix(a, "--") {
					return nil, nil, false
				}
				if a == "-goversion" && (i+1 >= len(args) || args[i+1] != os.Getenv("__FORGE_GO_OVERLAY_VERSION")) {
					return nil, nil, false
				}
			}
			failed := filepath.Join(sh.action.Objdir, "forge-failed")
			compileEnv := append(slices.Clone(env), "__FORGE_GO_CODEGEN="+sh.forgeHelper(line[0]), "__FORGE_GO_FAILED="+failed)
			helper := compileEnv[len(env):]
			args = slices.Delete(slices.Clone(args), at, at+1)
			args[0] = compiler
			var out []byte
			var err error
			ok := false
			if len(changed) == 0 {
				out, err, ok = sh.forgeCompile(dir, helper, args)
			}
			if !ok {
				out, err = sh.runOut(dir, compileEnv, args)
			}
			if _, failure := os.Lstat(failed); err != nil || !os.IsNotExist(failure) {
				select {
				case <-base.Interrupted:
					return out, err, true
				default:
				}
				// A partial compilation must never depend on the exact point
				// at which the helper failed. Recompile the entire package.
				args[0] = line[3]
				out, err = sh.runOut(dir, env, args)
				if err != nil {
					forgeNote("compiles.log", "stock\tcompile error\t%s\n", sh.action.Package.ImportPath)
				} else {
					forgeNote("compiles.log", "fallback\tcompiler or helper failed\t%s\n", sh.action.Package.ImportPath)
				}
				forgeNote("actions.log", "compile\t%d\n", time.Since(start).Milliseconds())
				return out, err, true
			}
			forgeNote("compiles.log", "forge\t%s\n", sh.action.Package.ImportPath)
			forgeNote("actions.log", "compile\t%d\n", time.Since(start).Milliseconds())
			return out, nil, true
		}
		if !stock && !buildingRuntime && forgeStandard(sh.action, changed, args) {
			packaged := slices.Clone(args)
			packaged[0] = compiler
			// The release's compiler decides about any error.
			if out, err, ok := sh.forgeCompile(dir, nil, packaged); ok && err == nil {
				forgeNote("actions.log", "compile\t%d\n", time.Since(start).Milliseconds())
				return out, nil, true
			}
		}
	}
	out, err := sh.runOut(dir, env, args)
	forgeNote("actions.log", "%s\t%d\n", name, time.Since(start).Milliseconds())
	return out, err, true
}

// During a normal build the compiler consumes the archive in $WORK. The
// caller neither exports a cache path nor uses the result of Put. Retain
// its open descriptor until the write completes. Backpressure bounds the
// number of descriptors, and Do waits before closing the original cache.
var forgeWrites = make(chan struct{}, 2)

func (b *Builder) forgePut(c cache.Cache, key cache.ActionID, file *os.File) bool {
	p, ok := c.(*cache.ProgCache)
	if !ok || b.NeedExport || b.IsCmdList || cfg.BuildX || os.Getenv("__FORGE_GO_DRIVER") == "" {
		return false
	}
	forgeWrites <- struct{}{}
	b.forgePuts.Add(1)
	go func() {
		defer b.forgePuts.Done()
		defer func() { <-forgeWrites }()
		defer file.Close()
		if !p.ForgePutFile(key, file.Name()) {
			p.Put(key, file)
		}
	}()
	return true
}

// Prefer ready actions with the longest chain of dependents. Go's list is
// already in dependency order. Walking it backwards propagates a cost to
// each prerequisite once per edge. Break ties in the original order.
// This changes neither dependencies nor the number of execution slots.
func (b *Builder) forgePrepare(all []*Action) {
	if !forgeWrapper() {
		return
	}
	forgePool(all)
	// The driver can check the action cache while the worker starts.
	// The first compiler still waits for the worker's readiness byte.
	if os.Getenv("__FORGE_GO_MARK") != "" && os.Getenv("__FORGE_GO_PROFILE") == "" {
		for _, a := range all {
			if a.Mode == "build" && a.Package != nil && !a.Package.Standard {
				go b.backgroundSh.forgeHelper(cfg.BuildToolexec[0])
				break
			}
		}
	}
	if cfg.BuildP < 2 {
		return
	}
	tail := make([]int, len(all))
	// Keep the initial indices until every edge has been processed.
	for i := len(all) - 1; i >= 0; i-- {
		a := all[i]
		cost := tail[i] + 1
		if p := a.Package; p != nil && a.Mode == "build" {
			// A fixed cost per action plus roughly one unit per 16 KiB
			// of Go source. Only an estimate, never an input to a build ID.
			var size int64
			for _, name := range p.GoFiles {
				if info, err := os.Stat(filepath.Join(p.Dir, name)); err == nil {
					size += min(info.Size(), 1<<30)
				}
			}
			cost += int(size >> 14)
		}
		for _, dep := range a.Deps {
			tail[dep.priority] = max(tail[dep.priority], cost)
		}
		tail[i] = cost
	}
	for i, a := range all {
		a.priority = i - tail[i]*len(all)
	}
}

// Hash the files of a large standard package in parallel within its
// action. Use cmd/go's own fileHash (including overlay resolution and
// error handling), and feed the results to the action in source order.
func (b *Builder) forgeHashFiles(h *cache.Hash, dir string, files []string) {
	sums := make([]string, len(files))
	workers := min(4, runtime.GOMAXPROCS(0), (len(files)+7)/8)
	hash := func(i int) {
		for ; i < len(files); i += workers {
			sums[i] = b.fileHash(filepath.Join(dir, files[i]))
		}
	}
	var wg sync.WaitGroup
	for i := 1; i < workers; i++ {
		wg.Go(func() { hash(i) })
	}
	hash(0)
	wg.Wait()
	for i, file := range files {
		fmt.Fprintf(h, "file %s %s\n", file, sums[i])
	}
}
