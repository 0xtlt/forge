// Additional lowering for the known Go 1.27.5 interface layout.
package walk

import (
	"internal/abi"
	"os"
	"sync"

	"cmd/compile/internal/base"
	"cmd/compile/internal/ir"
	"cmd/compile/internal/rttype"
	"cmd/compile/internal/typecheck"
	"cmd/compile/internal/types"
)

// PGO and function filters must keep the original compiler's decisions
// outside the requested set. No transformation is needed in debug builds.
// Read on first use: a standby compiler gets its settings after its start.
var forgeUnfiltered = sync.OnceValue(func() bool {
	return os.Getenv("__FORGE_GO_CODEGEN") != "" &&
		os.Getenv("__FORGE_GO_ONLY") == "" && os.Getenv("__FORGE_GO_PROFILE") == ""
})

func forgeOptimizeInterfaces() bool {
	return forgeUnfiltered() && base.Flag.N == 0 && base.Flag.PgoProfile == "" && !base.Flag.Cfg.Instrumenting
}

// Each clause already performs an exact type assertion and branches only
// on success. For short runs of concrete types, skip the hash prefilter.
// Preserve source order and the enclosing nil and interface cases.
func forgeShortSwitch(cc []typeClause, out *ir.Nodes) bool {
	if len(cc) > 2 || !forgeOptimizeInterfaces() {
		return false
	}
	for _, c := range cc {
		out.Append(c.body.Take()...)
	}
	return true
}

// Called after cheapExpr has evaluated both operands, on the RHS of the
// existing itab comparison. The itabs are equal here. As in runtime.ifaceeq,
// a nil itab succeeds, and a direct, comparable type with identical data
// words succeeds. A direct map or function must still panic. Indirect types
// (including floating-point NaNs) always use the runtime's equality routine.
func forgeDirectCompare(tab ir.Node, call *ir.CallExpr) ir.Node {
	pos := base.Pos
	typ := itabType(tab)
	flags := boundedDotPtr(pos, typ, runtimeField("TFlag", rttype.Type.OffsetOf("TFlag"), types.Types[types.TUINT8]))
	equal := boundedDotPtr(pos, typ, runtimeField("Equal", rttype.Type.OffsetOf("Equal"), types.NewPtr(types.Types[types.TUINT8])))
	eqnil := ir.NewBinaryExpr(pos, ir.OEQ, tab, typecheck.NodNil())
	mask := ir.NewBinaryExpr(pos, ir.OAND, flags, ir.NewInt(pos, int64(abi.TFlagDirectIface)))
	direct := ir.NewBinaryExpr(pos, ir.ONE, mask, ir.NewInt(pos, 0))
	comparable := ir.NewBinaryExpr(pos, ir.ONE, equal, typecheck.NodNil())
	same := ir.NewBinaryExpr(pos, ir.OEQ, call.Args[1], call.Args[2])
	fast := ir.NewLogicalExpr(pos, ir.OANDAND, same, ir.NewLogicalExpr(pos, ir.OANDAND, direct, comparable))
	return ir.NewLogicalExpr(pos, ir.OOROR, eqnil, ir.NewLogicalExpr(pos, ir.OOROR, fast, call))
}
