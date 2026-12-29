// Forge's optional entry point in cmd/asm. The driver serializes only
// standard library requests with the regular ARM64 assembler flags.
package main

import (
	"cmd/asm/internal/flags"
	"cmd/internal/telemetry/counter"
	"encoding/json"
	"os"
)

func main() {
	counter.Open()
	if len(os.Args) != 2 || os.Args[1] != "--forge-asm-worker" {
		forgeAssemble()
		return
	}
	input := json.NewDecoder(os.Stdin)
	for {
		var req []string
		if input.Decode(&req) != nil || len(req) < 3 || os.Chdir(req[0]) != nil {
			return
		}
		// The driver supplies -p, -o and -trimpath every time. Reset
		// those too so that no value survives a change in cmd/go.
		flags.D, flags.I = nil, nil
		*flags.OutputFile, *flags.Importpath, *flags.TrimPath = "", "", ""
		*flags.Std, *flags.SymABIs, *flags.Shared = false, false, false
		os.Args = req[1:]
		forgeAssemble()
		// Deferred flushes and closes run before the acknowledgement.
		if _, err := os.Stdout.Write([]byte{0}); err != nil {
			return
		}
	}
}
