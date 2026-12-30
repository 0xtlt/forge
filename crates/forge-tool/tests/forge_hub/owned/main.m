#include <assert.h>
int main(void) {
    @autoreleasepool {
        assert(FHDspDomainAddress() == (uintptr_t)fh1_domain());
        FH1Owner *b = FHDspPassBytes(FHDspMakeBytes());
        const fh1_cell *c = [b beginBorrow];
        [b close];
        assert(*(unsigned char *)c->buffer.data == 42);
        [b endBorrow];
        [b close];
        b = FHDspPassText(FHDspMakeText());
        c = [b beginBorrow];
        assert(!memcmp(c->buffer.data, "A\0B", 3));
        [b endBorrow];
        [b close];
        b = FHDspPassVec(FHDspMakeVec());
        c = [b beginBorrow];
        assert(((dsp_AlignedRecord *)c->buffer.data)->value == 42);
        [b endBorrow];
        [b close];
        FH1Owner *m = FHDspRelayMeter(FHDspCreateMeter());
        assert(FHDspReadMeter(m) == 42);
        [m close];
        [m close];
        NSError *error = nil;
        assert(!FHDspFailAfter(FHDspMakeBytes(), FHDspCreateMeter(), &b, &error) && error.code == 9);
        assert(!fh1_live());
    }
}
