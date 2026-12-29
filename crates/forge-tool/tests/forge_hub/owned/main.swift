precondition(dspDomainAddress()==UInt(bitPattern:fh1_domain()))
let b=dspPassBytes(dspMakeBytes())
b.withBuffer { precondition($0[0]==42); b.close(); precondition($0[0]==42) }
b.close()
let text=dspPassText(dspMakeText())
precondition(text.string()=="A\0B")
text.close()
let v=dspPassVec(dspMakeVec())
v.withBuffer { precondition($0[0].value==42) }
v.close()
let m=dspRelayMeter(dspCreateMeter())
precondition(dspReadMeter(m)==42)
m.close()
m.close()
do { _ = try dspFailAfter(dspMakeBytes(),dspCreateMeter()); fatalError() }
catch { precondition(error == .invalid) }
precondition(fh1_live()==0)
