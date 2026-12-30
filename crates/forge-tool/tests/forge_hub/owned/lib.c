#include <string.h>
static fa_buffer_v1 make(const void *src, size_t n, size_t a) {
    fa_buffer_v1 b;
    if (!fh1_alloc(&b, n, 4 * n, a))
        abort();
    memcpy(b.data, src, n);
    return b;
}
static OwnedBytes make_bytes(void) { return make("*", 1, 1); }
static OwnedBytes pass_bytes(OwnedBytes *b) { return fh1_move(b); }
static OwnedString make_text(void) { return make("A\0B", 3, 1); }
static OwnedString pass_text(OwnedString *b) { return fh1_move(b); }
static OwnedVec make_vec(void) {
    dsp_AlignedRecord r = {42};
    return make(&r, sizeof(r), 64);
}
static OwnedVec pass_vec(OwnedVec *b) { return fh1_move(b); }
static uint64_t sample = 42;
static void dispose(void *p) {
    if (p != &sample)
        abort();
}
static dsp_Meter create_meter(void) { return dsp_Meter_create(&sample, dispose); }
static dsp_Meter relay_meter(dsp_Meter *m) { return fh1_take(m); }
static uint64_t read_meter(dsp_Meter m) { return *(uint64_t *)dsp_Meter_context(m); }
static uint32_t fail_after(OwnedBytes *b, dsp_Meter *m, OwnedBytes *out) { return 9; }
static uintptr_t domain_address(void) { return (uintptr_t)fh1_domain(); }
