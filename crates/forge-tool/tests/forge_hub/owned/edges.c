#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <string.h>
#include <sched.h>

static atomic_int ready, finish, dropped;
static uint64_t shared;
static void *loan(void *unused) {
    assert(fh1_begin(shared, dsp_Meter_TYPE) == &shared);
    atomic_fetch_add(&ready, 1);
    while (!atomic_load(&finish))
        sched_yield();
    assert(fh1_context(shared, dsp_Meter_TYPE) == &shared);
    fh1_end(shared);
    return NULL;
}
static void reenter(void *p) {
    assert(p == &shared);
    dsp_Meter nested = dsp_create_meter();
    assert(dsp_read_meter(nested) == 42);
    fh1_close(&nested);
    atomic_fetch_add(&dropped, 1);
}
static void *destroy(void *b) {
    fh1_destroy(b);
    return NULL;
}
static fa_buffer_v1 custom;
static int released;
static void check_capacity(void *owner, void *data, size_t cap, size_t a) {
    assert(owner == &custom && !custom.owner && !custom.data && !custom.release && custom.alignment == 1);
    assert(cap == 128 && a == 8);
    fh1_destroy(&custom);
    ++released;
    free(data);
}
static void bad_release(void *o, void *d, size_t c, size_t a) { _Exit(71); }

int main(int argc, char **argv) {
    if (argc > 1) {
        const char *test = argv[1];
        dsp_Meter h = dsp_create_meter(), old = h;
        if (!strcmp(test, "moved")) {
            dsp_relay_meter(&h);
            dsp_read_meter(h);
        }
        if (!strcmp(test, "stale")) {
            fh1_close(&h);
            h = dsp_create_meter();
            dsp_read_meter(old);
        }
        if (!strcmp(test, "closing")) {
            fh1_begin(h, dsp_Meter_TYPE);
            fh1_close(&h);
            dsp_read_meter(old);
        }
        if (!strcmp(test, "wrong-type")) {
            fh1_begin(h, dsp_Meter_TYPE + 1);
        }
        OwnedBytes b = dsp_make_vec();
        if (!strcmp(test, "version"))
            b.version = 2;
        if (!strcmp(test, "size"))
            b.struct_bytes++;
        if (!strcmp(test, "null"))
            b.data = NULL;
        if (!strcmp(test, "unaligned"))
            b.data = (char *)b.data + 1;
        if (!strcmp(test, "wrap"))
            b.data = (void *)(UINTPTR_MAX - 63), b.capacity = 128;
        if (!strcmp(test, "short"))
            b.capacity = 0;
        if (!strcmp(test, "large"))
            b.capacity = SIZE_MAX - 7;
        if (!strcmp(test, "stride"))
            b.len--;
        if (!strcmp(test, "capacity"))
            b.capacity--;
        if (!strcmp(test, "alignment"))
            b.alignment = 3;
        if (!strcmp(test, "natural"))
            b.alignment = 4;
        if (!strcmp(test, "release"))
            b.release = bad_release;
        if (!strcmp(test, "owner"))
            b.owner = (void *)&shared;
        if (!strcmp(test, "forged-cap"))
            b.capacity += 8;
        if (!strcmp(test, "forged-align"))
            b.alignment = 8;
        if (!strcmp(test, "copy")) {
            OwnedBytes copy = b;
            fh1_destroy(&copy);
        }
        if (!strcmp(test, "utf8")) {
            *(unsigned char *)b.data = 0xff;
            dsp_pass_text(&b);
            return 5;
        }
        dsp_pass_vec(&b);
        return 6;
    }
    if (!fh1_domain()) {
        custom = (fa_buffer_v1){1, sizeof(custom), &custom, malloc(128), 0, 128, 8, check_capacity};
        assert(fh1_register(&custom));
        fa_buffer_v1 canonical = dsp_pass_vec(&custom);
        assert(!canonical.capacity && released == 1 && !fh1_live());
        custom = (fa_buffer_v1){1, sizeof(custom), &custom, malloc(128), 8, 128, 8, check_capacity};
        assert(fh1_register(&custom));
        fh1_destroy(&custom);
        assert(released == 2 && !fh1_live());
    }
    fa_buffer_v1 b = fh1_empty();
    assert(fh1_alloc(&b, 0, 0, 8) && !b.data && b.alignment == 1 && !fh1_live());
    assert(fh1_alloc(&b, 0, 256, 64) && b.data && fh1_live() == 1);
    fa_buffer_v1 empty = dsp_pass_vec(&b);
    assert(!empty.data && !empty.owner && !empty.release && empty.alignment == 1);
    assert(!empty.len && !empty.capacity && !fh1_live());
    b = dsp_make_vec();
    assert(b.alignment == 64 && !((uintptr_t)b.data % 64) && b.capacity == 32 && b.len == 8);
    void *base = b.data;
    assert(!fh1_alloc(&b, 1, INTPTR_MAX, 64) && b.data == base && fh1_live() == 1);
    assert(!fh1_alloc(&b, 1, SIZE_MAX, 64) && b.data == base && fh1_live() == 1);
    fa_buffer_v1 x = dsp_pass_vec(&b);
    assert(!b.data && x.data == base);
    pthread_t a, c;
    assert(!pthread_create(&a, NULL, destroy, &x));
    assert(!pthread_join(a, NULL));
    assert(!fh1_live());

    shared = fh1_create(dsp_Meter_TYPE, &shared, reenter, 1);
    assert(shared && (uint32_t)shared && shared >> 32);
    assert(!pthread_create(&a, NULL, loan, NULL));
    assert(!pthread_create(&c, NULL, loan, NULL));
    while (atomic_load(&ready) != 2)
        sched_yield();
    uint64_t cell = shared;
    fh1_close(&cell);
    fh1_close(&cell);
    assert(!cell && !atomic_load(&dropped) && fh1_live() == 1);
    atomic_store(&finish, 1);
    assert(!pthread_join(a, NULL));
    assert(!pthread_join(c, NULL));
    assert(atomic_load(&dropped) == 1 && !fh1_live());

    fh1_cell box = {.buffer = dsp_make_bytes()};
    fh1_cell_begin(&box);
    fh1_cell_begin(&box);
    fh1_cell_close(&box);
    fh1_cell_close(&box);
    fh1_cell_end(&box);
    assert(fh1_live() == 1);
    fh1_cell_end(&box);
    assert(!fh1_live());
}
