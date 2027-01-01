// Forge's addition to cmd/compile/internal/liveness, added by the compiler
// overlay that `forge go --forge-mode=forge` builds from the local GOROOT.
// It is not part of the Go distribution.

package liveness

import (
	"cmd/compile/internal/base"
	"cmd/compile/internal/bitvec"
	"cmd/compile/internal/ir"
	"cmd/compile/internal/ssa"
)

// forgeMaps gives each call in Forge's code a stack map, when v is the
// operation that stands for that code (forge_whole.go): what is live in Go's
// frame while the code runs, the variables the code has the addresses of, and the
// pointer slots the call names. index has the bit of each variable, and add makes
// a map of its bits.
func forgeMaps(f *ssa.Func, v *ssa.Value, live bitvec.BitVec, index map[*ir.Name]int32, add func(bitvec.BitVec) (int, bool)) {
	fast := f.ForgeFast
	if fast == nil || fast.Op != v {
		return
	}
	for _, it := range fast.Items {
		if it.Call == nil || !it.Call.Safepoint {
			continue
		}
		bits := bitvec.New(live.N)
		bits.Copy(live)
		for _, n := range fast.Kept {
			at, ok := index[n]
			if !ok {
				base.Fatalf("forge: %v has no place in the stack maps of %s", n, f.Name)
			}
			bits.Set(at)
		}
		for i, n := range fast.Slots {
			at, ok := index[n]
			if !ok {
				base.Fatalf("forge: %s has a pointer slot without a place in its stack maps", f.Name)
			}
			if it.Call.Slots>>i&1 == 1 {
				bits.Set(at)
			} else if bits.Get(at) {
				base.Fatalf("forge: a pointer slot of %s is live without a pointer", f.Name)
			}
		}
		it.Call.Map, _ = add(bits)
	}
}
