#ifndef FH1_OWNERSHIP_H
#define FH1_OWNERSHIP_H
#ifdef __cplusplus
extern "C" {
#endif

#if UINTPTR_MAX == UINT64_MAX
_Static_assert(sizeof(fa_buffer_v1) == 56 && offsetof(fa_buffer_v1, version) == 0 &&
                   offsetof(fa_buffer_v1, struct_bytes) == 4 && offsetof(fa_buffer_v1, owner) == 8 &&
                   offsetof(fa_buffer_v1, data) == 16 && offsetof(fa_buffer_v1, len) == 24 &&
                   offsetof(fa_buffer_v1, capacity) == 32 && offsetof(fa_buffer_v1, alignment) == 40 &&
                   offsetof(fa_buffer_v1, release) == 48,
               "fh1 fa_buffer_v1 layout");
#endif

typedef fa_buffer_v1 OwnedBytes;
typedef fa_buffer_v1 OwnedString;
typedef fa_buffer_v1 OwnedVec;
typedef void (*fh1_drop_fn)(void *);
// Only the contract-specific table is visible outside a shared library.
// Its pointers bind to the local image even when other Hubs are loaded.
typedef struct {
    void *(*domain)(void);
    size_t (*live)(void);
    int (*alloc)(fa_buffer_v1 *, size_t, size_t, size_t);
    int (*register_buffer)(fa_buffer_v1 *);
    void (*destroy)(fa_buffer_v1 *);
    void (*validate)(const fa_buffer_v1 *, size_t, size_t);
    uint64_t (*create)(uint64_t, void *, fh1_drop_fn, int);
    void *(*begin)(uint64_t, uint64_t);
    void (*end)(uint64_t);
    void *(*context)(uint64_t, uint64_t);
    void (*close)(uint64_t *);
} fh1_runtime;
static inline fa_buffer_v1 fh1_empty(void) {
    fa_buffer_v1 b = {1, sizeof(fa_buffer_v1), NULL, NULL, 0, 0, 1, NULL};
    return b;
}
static inline fa_buffer_v1 fh1_move(fa_buffer_v1 *src) {
    fa_buffer_v1 b = *src;
    *src = fh1_empty();
    return b;
}
static inline uint64_t fh1_take(uint64_t *src) {
    uint64_t h = *src;
    *src = 0;
    return h;
}

// ARC owners share a synchronized cell. A successful loan keeps its contents
// live until the matching end, including when close runs inside the callback.
typedef struct fh1_cell {
    fa_buffer_v1 buffer;
    uint64_t handle;
    size_t readers;
    int closed;
} fh1_cell;
#ifdef __cplusplus
}
#endif
#endif
