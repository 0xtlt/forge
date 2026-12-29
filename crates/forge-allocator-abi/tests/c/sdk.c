/* Uses every function of forge_alloc.h from C, with the static library. */
#include "forge_alloc.h"

#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition)                                              \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

/* Private functions for generated code. */
void *__forge_v1_alloc(size_t n, size_t a);
void *__forge_v1_zalloc(size_t n, size_t a);
void __forge_v1_free_sized(void *p, size_t n, size_t a);
void *__forge_v1_realloc(void *p, size_t old, size_t a, size_t n);
void *__forge_v1_alloc_class(size_t k);
void *__forge_v1_alloc_zeroed_class(size_t k, size_t bytes);
void __forge_v1_free_class(void *p, size_t k);
void *__forge_v1_realloc_class(void *p, size_t old_k, size_t new_k, size_t copy_bytes);

static int all(const unsigned char *bytes, size_t n, unsigned char value) {
    for (size_t i = 0; i < n; i++) {
        if (bytes[i] != value) return 0;
    }
    return 1;
}

static int releases;

static void release_buffer(void *owner, void *data, size_t capacity, size_t alignment) {
    releases++;
    fa_v1_free_sized(owner, data, capacity, alignment);
    fa_v1_domain_release(owner);
}

static fa_buffer_v1 make_buffer(fa_domain *domain, const char *text, size_t capacity) {
    fa_buffer_v1 buffer = {1, sizeof(fa_buffer_v1), domain, NULL, strlen(text), capacity, 16, release_buffer};
    buffer.data = fa_v1_alloc(domain, capacity, 16);
    CHECK(buffer.data != NULL);
    memcpy(buffer.data, text, buffer.len);
    fa_v1_domain_retain(domain);
    return buffer;
}

/* Frees a buffer on another thread, and leaves one block behind that outlives the thread. */
static void *consumer(void *argument) {
    fa_buffer_v1 *buffer = argument;
    CHECK(memcmp(buffer->data, "from C", buffer->len) == 0);
    CHECK(fa_buffer_v1_destroy(buffer) == 1);
    CHECK(!buffer->owner && !buffer->data && !buffer->release && buffer->alignment == 1);
    CHECK(!buffer->len && !buffer->capacity);
    CHECK(fa_buffer_v1_destroy(buffer) == 1);
    return fa_v1_zalloc(fa_v1_default_domain(), 100, 8);
}

int main(void) {
    fa_domain *domain = fa_v1_default_domain();
    CHECK(domain != NULL && domain == fa_v1_default_domain());
    CHECK(fa_v1_entropy_quality(NULL) == FA_ENTROPY_UNINITIALIZED);
    CHECK(fa_v1_entropy_quality(domain) == FA_ENTROPY_UNINITIALIZED);

    /* First segment creation (including guard mprotect) must preserve errno and report OS entropy. */
    errno = 42;
    void *first = fa_v1_alloc(domain, 32, 8);
    CHECK(first != NULL && errno == 42);
    CHECK(fa_v1_entropy_quality(domain) == FA_ENTROPY_OS);
    fa_v1_free_sized(domain, first, 32, 8);
    CHECK(errno == 42);

    for (size_t a = 1; a <= 65536; a *= 2) {
        for (size_t n = 1; n <= 200000; n = n * 3 + 1) {
            unsigned char *p = fa_v1_alloc(domain, n, a);
            CHECK(p != NULL && (uintptr_t)p % a == 0);
            memset(p, 0xA5, n);
            p = fa_v1_realloc(domain, p, n, a, 2 * n);
            CHECK(p != NULL && (uintptr_t)p % a == 0 && all(p, n, 0xA5));
            memset(p, 0xA5, 2 * n);
            fa_v1_free_sized(domain, p, 2 * n, a);
            p = fa_v1_zalloc(domain, 2 * n, a);
            CHECK(p != NULL && all(p, 2 * n, 0));
            fa_v1_free(domain, p);
        }
    }

    /* 100 bytes have a block of 104. */
    void *p = fa_v1_alloc(domain, 100, 8);
    CHECK(fa_v1_resize_in_place(domain, p, 100, 8, 104) == 1);
    CHECK(fa_v1_resize_in_place(domain, p, 104, 8, 105) == 0);
    CHECK(fa_v1_remap(domain, p, 104, 8, 50) == p);
    CHECK(fa_v1_remap(domain, p, 50, 8, 5000) == NULL);
    fa_v1_free_sized(domain, p, 50, 8);

    /* Bad arguments fail like a lack of memory and never clobber errno. */
    errno = 42;
    CHECK(fa_v1_alloc(domain, 0, 8) == NULL);
    CHECK(fa_v1_alloc(domain, 8, 3) == NULL);
    CHECK(fa_v1_alloc(domain, 8, 0) == NULL);
    CHECK(fa_v1_alloc(NULL, 8, 8) == NULL);
    CHECK(fa_v1_alloc(domain, SIZE_MAX, 8) == NULL);
    CHECK(fa_v1_alloc(domain, SIZE_MAX / 2, 4096) == NULL);
    fa_v1_free(domain, NULL);
    fa_v1_free_sized(domain, NULL, 8, 8);
    CHECK(errno == 42);

    /* Large realloc and remap preserve errno across internal OS calls. */
    errno = 42;
    void *large = fa_v1_alloc(domain, 128 * 1024, 8);
    CHECK(large != NULL && errno == 42);
    void *grown = fa_v1_realloc(domain, large, 128 * 1024, 8, 512 * 1024);
    CHECK(grown != NULL && errno == 42);
    void *remapped = fa_v1_remap(domain, grown, 512 * 1024, 8, 1024 * 1024);
    if (remapped != NULL) grown = remapped;
    CHECK(errno == 42);
    fa_v1_free(domain, grown);
    CHECK(errno == 42);

    fa_buffer_v1 buffer = make_buffer(domain, "from C", 64);
    pthread_t thread;
    void *left = NULL;
    CHECK(pthread_create(&thread, NULL, consumer, &buffer) == 0);
    CHECK(pthread_join(thread, &left) == 0);
    CHECK(releases == 1 && buffer.data == NULL);
    CHECK(left != NULL && all(left, 100, 0));
    fa_v1_free(domain, left);

    fa_buffer_v1 other = make_buffer(domain, "", 8);
    other.version = 2;
    CHECK(fa_buffer_v1_destroy(&other) == 0);
    other.version = 1;
    CHECK(fa_buffer_v1_destroy(&other) == 1 && releases == 2);

    CHECK(fa_v1_layout_id() != 0);
    p = __forge_v1_alloc(32, 8);
    p = __forge_v1_realloc(p, 32, 8, 64);
    __forge_v1_free_sized(p, 64, 8);
    p = __forge_v1_zalloc(64, 8);
    CHECK(all(p, 64, 0));
    __forge_v1_free_sized(p, 64, 8);
    p = __forge_v1_alloc_class(3);
    CHECK(p != NULL);
    __forge_v1_free_class(p, 3);

    /* Class 8 has a 72-byte stride, leaving 64 bytes even with the tail canary. */
    const size_t k64 = 8;
    p = __forge_v1_alloc_zeroed_class(k64, 50);
    CHECK(p != NULL && all(p, 50, 0));
    memset(p, 0xCC, 64);
    __forge_v1_free_class(p, k64);
    p = __forge_v1_alloc_zeroed_class(k64, 50);
    CHECK(p != NULL && all(p, 50, 0));
    memset(p, 0x77, 50);
    p = __forge_v1_realloc_class(p, k64, 11, 50);
    CHECK(p != NULL && all(p, 50, 0x77));
    __forge_v1_free_class(p, 11);

    /* Shrink 128 -> 96 in place, then copy 96 bytes into a 120-byte slot. */
    p = __forge_v1_alloc(128, 8);
    CHECK(p != NULL);
    memset(p, 0x33, 96);
    p = __forge_v1_realloc(p, 128, 8, 96);
    CHECK(p != NULL && all(p, 96, 0x33));
    p = __forge_v1_realloc_class(p, 12, 14, 96);
    CHECK(p != NULL && all(p, 96, 0x33));
    __forge_v1_free_class(p, 14);

    fa_v1_collect_thread(domain, 1);
    fa_v1_collect_domain(domain, 1);
    puts("ok");
    return 0;
}
