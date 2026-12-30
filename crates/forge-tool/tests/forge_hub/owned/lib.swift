func make_bytes() -> DspOwnedBytes { .init(copying:[42],capacity:4)! }
func pass_bytes(_ x:DspOwnedBytes) -> DspOwnedBytes { x }
func make_text() -> DspOwnedString { .init(copying:"A\0B",capacity:12)! }
func pass_text(_ x:DspOwnedString) -> DspOwnedString { x }
typealias Vec = DspOwnedVec<DspAlignedRecord>
func make_vec() -> Vec { .init(copying:[DspAlignedRecord(value:42)],capacity:4)! }
func pass_vec(_ x:Vec) -> Vec { x }
func create_meter() -> DspMeter {
    let p = UnsafeMutablePointer<UInt64>.allocate(capacity:1)
    p.initialize(to:42)
    return DspMeter(context:p,drop:{ $0!.deallocate() })!
}
func relay_meter(_ m:DspMeter) -> DspMeter { m }
func read_meter(_ m:DspMeterBorrow) -> UInt64 { m.context!.load(as:UInt64.self) }
func fail_after(_ b:DspOwnedBytes,_ h:DspMeter) throws(DspFault) -> DspOwnedBytes { throw .invalid }
func domain_address() -> UInt { UInt(bitPattern:fh1_domain()) }
