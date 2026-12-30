#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>

// Force growth while other threads may still be borrowing and releasing.
// Free in allocation order to exercise lookups far from the newest entry.
enum { workers = 4, batch = 20000 };
static atomic_uint drops;
static void dispose(void *p) {
    assert(p);
    atomic_fetch_add(&drops, 1);
}
static void release(void *owner, void *p, size_t capacity, size_t alignment) {
    free(p);
}
static void *exercise(void *unused) {
    fa_buffer_v1 *buffers = calloc(batch, sizeof(*buffers));
    uint64_t *handles = calloc(batch, sizeof(*handles));
    assert(buffers && handles);
    for (size_t i = 0; i < batch; ++i) {
        handles[i] = fh1_create(42, &buffers[i], dispose, 0);
        assert(handles[i]);
        if (fh1_domain()) {
            assert(fh1_alloc(&buffers[i], 1, 16, 8));
        } else {
            buffers[i] = (fa_buffer_v1){1, sizeof(*buffers), NULL, malloc(16), 1, 16, 8, release};
            assert(fh1_register(&buffers[i]));
        }
    }
    for (size_t i = 0; i < batch; ++i) {
        uint64_t h = handles[i];
        assert(fh1_begin(h, 42) == &buffers[i]);
        fh1_close(&handles[i]);
        assert(fh1_context(h, 42) == &buffers[i]);
        fh1_end(h);
        fh1_destroy(&buffers[i]);
    }
    free(handles);
    free(buffers);
    return NULL;
}
int main(void) {
    pthread_t threads[workers];
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < workers; ++i)
            assert(!pthread_create(&threads[i], NULL, exercise, NULL));
        for (int i = 0; i < workers; ++i)
            assert(!pthread_join(threads[i], NULL));
        assert(!fh1_live());
    }
    assert(atomic_load(&drops) == 2 * workers * batch);
}
