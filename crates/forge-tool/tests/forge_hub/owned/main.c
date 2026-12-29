#include <assert.h>
#include <string.h>
int main(void) {
    assert(!fh1_live() && dsp_domain_address() == (uintptr_t)fh1_domain());
    OwnedBytes b = dsp_make_bytes(), x = dsp_pass_bytes(&b);
    assert(!b.data && !b.owner && !b.release && b.alignment == 1);
    assert(x.owner == fh1_domain() && x.len == 1 && x.capacity > x.len && *(unsigned char *)x.data == 42);
    fh1_destroy(&x);
    fh1_destroy(&x);
    assert(!fh1_live());
    b = dsp_make_text();
    x = dsp_pass_text(&b);
    assert(x.len == 3 && !memcmp(x.data, "A\0B", 3));
    fh1_destroy(&x);
    assert(!fh1_live());
    b = dsp_make_vec();
    x = dsp_pass_vec(&b);
    assert(((dsp_AlignedRecord *)x.data)->value == 42 && x.alignment >= 8);
    fh1_destroy(&x);
    assert(!fh1_live());
    dsp_Meter m = dsp_create_meter(), h = dsp_relay_meter(&m);
    assert(!m && dsp_read_meter(h) == 42);
    fh1_close(&h);
    fh1_close(&h);
    assert(!fh1_live());
    m = dsp_create_meter();
    b = dsp_make_bytes();
    x.len = 77;
    assert(dsp_fail_after(&b, &m, &x) == 9 && x.len == 77 && !b.data && !m && !fh1_live());
}
