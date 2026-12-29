/*
 * C interface of the Forge allocator, version 1.
 *
 * Contract of all functions:
 *
 *  - Sizes are in bytes and not zero. Alignments are powers of two.
 *  - A block belongs to the domain that created it. Only that domain can resize or free it, from any
 *    thread. Never mix these functions with malloc and free.
 *  - `old_n` and `n` of a free are the size that the last successful call gave the block.
 *  - Null means that there is not enough memory or that an argument is not valid. The old block is
 *    unchanged then.
 *  - No function throws, calls back or sets errno.
 *  - Signal handlers must not call them, and neither must the child of a process with several threads
 *    between fork and exec.
 */
#ifndef FORGE_ALLOC_H
#define FORGE_ALLOC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* One instance of the allocator. */
typedef struct fa_domain fa_domain;

/* The domain of this module. The reference is borrowed and valid as long as the module is loaded. */
fa_domain *fa_v1_default_domain(void);

/* Balanced pair for references that outlive a call. */
void fa_v1_domain_retain(fa_domain *);
void fa_v1_domain_release(fa_domain *);

void *fa_v1_alloc(fa_domain *, size_t n, size_t a);

/* Like fa_v1_alloc. All `n` bytes are zero. */
void *fa_v1_zalloc(fa_domain *, size_t n, size_t a);

/* Moves the block if necessary. A null `p` is a request for a new block. Added bytes have no defined
 * contents. */
void *fa_v1_realloc(fa_domain *, void *p, size_t old_n, size_t a, size_t new_n);

/* Never moves the block. Returns 1 on success and 0 otherwise. */
int fa_v1_resize_in_place(fa_domain *, void *p, size_t old_n, size_t a, size_t new_n);

/* Can move the block, but never copies it. After null, the caller can allocate and copy. */
void *fa_v1_remap(fa_domain *, void *p, size_t old_n, size_t a, size_t new_n);

/* Both accept null. */
void fa_v1_free_sized(fa_domain *, void *p, size_t n, size_t a);
void fa_v1_free(fa_domain *, void *p);

/* Takes back the blocks that other threads freed in the pages of this thread. Empty pages leave the
 * thread. With `force`, all pages do. */
void fa_v1_collect_thread(fa_domain *, int force);

/* Returns the memory of empty pages that no thread owns. With `force`, all of it goes now. */
void fa_v1_collect_domain(fa_domain *, int force);

/* Identity of the size classes and of the page layout, for generated code. */
uint64_t fa_v1_layout_id(void);

/* Quality of the entropy source recorded when a domain initializes. */
#define FA_ENTROPY_UNINITIALIZED 0
#define FA_ENTROPY_OS 1
#define FA_ENTROPY_WEAK_FALLBACK 2

/* Reports the entropy quality of `domain` (FA_ENTROPY_*). */
int fa_v1_entropy_quality(fa_domain *);

/*
 * Memory that moves between two languages, together with the function that frees it.
 *
 * The producer sets every field, with `len <= capacity`, and stays loaded until the release. The
 * consumer calls `release` once with `capacity`, from any thread, and not with `len`. An empty buffer
 * has a null `data` and can have a null `release`.
 */
typedef struct {
    uint32_t version, struct_bytes;
    void *owner;
    void *data;
    size_t len, capacity, alignment;
    void (*release)(void *owner, void *data, size_t capacity, size_t alignment);
} fa_buffer_v1;

/* Frees the contents and empties the buffer. Returns 0 if it has another version. */
static inline int fa_buffer_v1_destroy(fa_buffer_v1 *buffer) {
    fa_buffer_v1 original;
    if (buffer->version != 1 || buffer->struct_bytes < sizeof(fa_buffer_v1)) {
        return 0;
    }
    original = *buffer;
    buffer->owner = NULL;
    buffer->data = NULL;
    buffer->len = 0;
    buffer->capacity = 0;
    buffer->alignment = 1;
    buffer->release = NULL;
    if (original.data != NULL && original.release != NULL) {
        original.release(original.owner, original.data, original.capacity, original.alignment);
    }
    return 1;
}

#ifdef __cplusplus
}
#endif

#endif
