@inline(never)
func probe(_ x: UInt32) -> UInt32 {
    dspGain(x) &+ 1
}

@inline(never)
func chain(_ x: UInt32) -> UInt32 {
    coreScore(x)
}

let x = UInt32(truncatingIfNeeded: CommandLine.arguments.count)
print(probe(x) &+ chain(x))
