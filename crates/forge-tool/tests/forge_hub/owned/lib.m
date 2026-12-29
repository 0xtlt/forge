static FH1Owner *make(const void *src, size_t len, size_t a) {
    fa_buffer_v1 b;
    if (!fh1_alloc(&b, len, len * 4, a))
        abort();
    memcpy(b.data, src, len);
    return [[FH1Owner alloc] initWithBuffer:b];
}
static FH1Owner *make_bytes(void) { return make("*", 1, 1); }
static FH1Owner *pass_bytes(FH1Owner *b) { return b; }
static FH1Owner *make_text(void) { return make("A\0B", 3, 1); }
static FH1Owner *pass_text(FH1Owner *b) { return b; }
static FH1Owner *make_vec(void) {
    dsp_AlignedRecord r = {42};
    return make(&r, sizeof(r), 8);
}
static FH1Owner *pass_vec(FH1Owner *b) { return b; }
static uint64_t sample = 42;
static void dispose(void *p) {}
static FH1Owner *create_meter(void) {
    return [[FH1Owner alloc] initWithHandle:dsp_Meter_create(&sample, dispose)];
}
static FH1Owner *relay_meter(FH1Owner *m) { return m; }
static uint64_t read_meter(dsp_Meter m) { return *(uint64_t *)dsp_Meter_context(m); }
static BOOL fail_after(FH1Owner *b, FH1Owner *h, FH1Owner **out, NSError **err) {
    *err = [NSError errorWithDomain:FHDspErrorDomain code:9 userInfo:nil];
    return NO;
}
static uintptr_t domain_address(void) { return (uintptr_t)fh1_domain(); }
