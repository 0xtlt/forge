dsp::OwnedBytes make_bytes() {
    uint8_t b[] = {42};
    return *dsp::OwnedBytes::copy_from(b, 4);
}
dsp::OwnedBytes pass_bytes(dsp::OwnedBytes b) { return b; }
dsp::OwnedString make_text() {
    uint8_t b[] = {65, 0, 66};
    return *dsp::OwnedString::copy_from(b, 12);
}
dsp::OwnedString pass_text(dsp::OwnedString b) { return b; }
using Vec = dsp::OwnedVec<dsp::AlignedRecord>;
Vec make_vec() {
    dsp::AlignedRecord v[] = {{42}};
    return *Vec::copy_from(v, 4);
}
Vec pass_vec(Vec v) { return v; }
static uint64_t sample = 42;
dsp::Meter create_meter() {
    return *dsp::Meter::create(&sample, [](void *) {});
}
dsp::Meter relay_meter(dsp::Meter m) { return m; }
uint64_t read_meter(dsp_Meter m) { return *static_cast<uint64_t *>(dsp_Meter_context(m)); }
std::expected<dsp::OwnedBytes, dsp::Fault> fail_after(dsp::OwnedBytes, dsp::Meter) {
    return std::unexpected(9);
}
uintptr_t domain_address() { return (uintptr_t)fh1_domain(); }
