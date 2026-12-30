// One instance per image. The builder prepends the SDK and ownership headers.
#include <stdatomic.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
static SRWLOCK mutex = SRWLOCK_INIT;
static CONDITION_VARIABLE changed = CONDITION_VARIABLE_INIT;
static void lock(void) { AcquireSRWLockExclusive(&mutex); }
static void unlock(void) { ReleaseSRWLockExclusive(&mutex); }
static void wait_for_release(void) { SleepConditionVariableSRW(&changed, &mutex, INFINITE, 0); }
static void wake(void) { WakeAllConditionVariable(&changed); }
#else
#include <pthread.h>
static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed = PTHREAD_COND_INITIALIZER;
static void lock(void) { pthread_mutex_lock(&mutex); }
static void unlock(void) { pthread_mutex_unlock(&mutex); }
static void wait_for_release(void) { pthread_cond_wait(&changed, &mutex); }
static void wake(void) { pthread_cond_broadcast(&changed); }
#endif

static _Atomic size_t live;
size_t fh1_live(void) { return atomic_load(&live); }
void *fh1_domain(void) {
#ifdef FH1_FORGE
    return fa_v1_default_domain();
#else
    return NULL;
#endif
}

#if defined(FH1_HARDENED) || !defined(FH1_FORGE)
typedef struct transfer {
    fa_buffer_v1 original;
    struct transfer *next;
} transfer;
static transfer **transfers;
static size_t buckets, registered;

// Keep the load at or below one. Mix high bits into the index because
// allocator alignment and page strides can leave many low bits constant.
static size_t bucket(const void *data, size_t n) {
    uintptr_t x = (uintptr_t)data;
    x ^= x >> 16;
    x *= UINT32_C(0x7feb352d);
    return (x ^ (x >> 15)) & (n - 1);
}

static int grow_transfers(void) {
    if (buckets > SIZE_MAX / 2 / sizeof(*transfers))
        return 0;
    size_t n = buckets ? buckets * 2 : 32;
    transfer **table = calloc(n, sizeof(*table));
    if (!table)
        return 0;
    for (size_t i = 0; i < buckets; ++i) {
        while (transfers[i]) {
            transfer *entry = transfers[i];
            transfers[i] = entry->next;
            size_t j = bucket(entry->original.data, n);
            entry->next = table[j];
            table[j] = entry;
        }
    }
    free(transfers);
    transfers = table;
    buckets = n;
    return 1;
}

static int remember(const fa_buffer_v1 *b) {
    transfer *entry = malloc(sizeof(*entry));
    if (!entry)
        return 0;
    entry->original = *b;
    lock();
    if (registered == buckets && !grow_transfers()) {
        unlock();
        free(entry);
        return 0;
    }
    size_t i = bucket(b->data, buckets);
    entry->next = transfers[i];
    transfers[i] = entry;
    ++registered;
    unlock();
    return 1;
}

static fa_buffer_v1 provenance(const fa_buffer_v1 *b, int consume) {
    lock();
    if (!registered)
        abort();
    transfer **link = &transfers[bucket(b->data, buckets)];
    while (*link && (*link)->original.data != b->data)
        link = &(*link)->next;
    transfer *entry = *link;
    if (!entry || entry->original.owner != b->owner || entry->original.capacity != b->capacity ||
        entry->original.alignment != b->alignment)
        abort();
#ifdef FH1_HARDENED
    if (entry->original.release != b->release)
        abort();
#endif
    fa_buffer_v1 original = entry->original;
    if (consume) {
        *link = entry->next;
        --registered;
    }
    unlock();
    if (consume)
        free(entry);
    return original;
}
#ifndef FH1_FORGE
// Retain the producer callback privately and authenticate the transfer
// before invoking it. The callback may itself call back into the Hub.
static void release_registered(void *owner, void *data, size_t capacity, size_t alignment) {
    fa_buffer_v1 b = {1, sizeof(b), owner, data, 0, capacity, alignment, release_registered};
    fa_buffer_v1 original = provenance(&b, 1);
    fa_buffer_v1_destroy(&original);
    atomic_fetch_sub(&live, 1);
}
#endif
#endif

static void release_block(void *owner, void *data, size_t capacity, size_t alignment) {
#ifdef FH1_HARDENED
    fa_buffer_v1 b = {1, sizeof(b), owner, data, 0, capacity, alignment, release_block};
    provenance(&b, 1);
#endif
#ifdef FH1_FORGE
    fa_v1_free_sized(owner, data, capacity, alignment);
    fa_v1_domain_release(owner);
#elif defined(_WIN32)
    _aligned_free(data);
#else
    free(data);
#endif
    atomic_fetch_sub(&live, 1);
}

int fh1_alloc(fa_buffer_v1 *out, size_t len, size_t capacity, size_t alignment) {
    if (len > capacity || capacity > INTPTR_MAX || !alignment || (alignment & (alignment - 1)) ||
        alignment > INTPTR_MAX)
        return 0;
    if (!capacity) {
        *out = fh1_empty();
        return 1;
    }
    fa_buffer_v1 b = {1, sizeof(b), fh1_domain(), NULL, len, capacity, alignment, release_block};
#ifdef FH1_FORGE
    b.data = fa_v1_alloc(b.owner, capacity, alignment);
    if (!b.data)
        return 0;
    fa_v1_domain_retain(b.owner);
#elif defined(_WIN32)
    b.data = _aligned_malloc(capacity, alignment);
    if (!b.data)
        return 0;
#else
    size_t a = alignment < sizeof(void *) ? sizeof(void *) : alignment;
    if (posix_memalign(&b.data, a, capacity))
        return 0;
#endif
#ifdef FH1_HARDENED
    if (!remember(&b)) {
        fa_v1_free_sized(b.owner, b.data, capacity, alignment);
        fa_v1_domain_release(b.owner);
        return 0;
    }
#endif
    atomic_fetch_add(&live, 1);
    *out = b;
    return 1;
}

static void shape(const fa_buffer_v1 *b, size_t stride, size_t alignment) {
    if (!b || b->version != 1 || b->struct_bytes != sizeof(*b) || b->len > b->capacity ||
        b->capacity > INTPTR_MAX)
        abort();
    if (!b->capacity) {
        if (b->owner || b->data || b->release || b->alignment != 1)
            abort();
        return;
    }
    size_t a = b->alignment;
    if (!b->data || !stride || !a || (a & (a - 1)) || a < alignment || (uintptr_t)b->data % a ||
        (uintptr_t)b->data > UINTPTR_MAX - b->capacity || b->len % stride || b->capacity % stride ||
        !b->release)
        abort();
}

int fh1_register(fa_buffer_v1 *b) {
#ifdef FH1_FORGE
    return 0;
#else
    shape(b, 1, 1);
    if (!b->data || b->release == release_block || b->release == release_registered)
        return 0;
    if (!remember(b))
        return 0;
    b->release = release_registered;
    atomic_fetch_add(&live, 1);
    return 1;
#endif
}

void fh1_validate(const fa_buffer_v1 *b, size_t stride, size_t alignment) {
    shape(b, stride, alignment);
    if (!b->data)
        return;
#ifndef FH1_FORGE
    if (b->release == release_registered) {
        provenance(b, 0);
        return;
    }
#endif
    if (b->release != release_block || b->owner != fh1_domain())
        abort();
#ifdef FH1_HARDENED
    provenance(b, 0);
#endif
}

void fh1_destroy(fa_buffer_v1 *src) {
    fh1_validate(src, 1, 1);
    fa_buffer_v1 b = fh1_move(src);
    fa_buffer_v1_destroy(&b);
}

// Slots persist to preserve generation history. Never keep a slot address
// across a wait, a callback or an unlock: the table can grow on another thread.
typedef struct {
    uint32_t generation, next_free;
    uint64_t type;
    void *context;
    fh1_drop_fn drop;
    size_t readers;
    int closing, shared;
    void *thread;
} slot;
static slot *slots;
static size_t count, capacity;
static uint32_t first_free; // One-based indices survive realloc.
static _Thread_local char thread_key;

uint64_t fh1_create(uint64_t type, void *context, fh1_drop_fn drop, int shared) {
    if (!type || !drop)
        return 0;
    lock();
    size_t i;
    if (first_free) {
        i = first_free - 1;
        first_free = slots[i].next_free;
    } else {
        if (count == capacity) {
            size_t limit = SIZE_MAX / sizeof(slot);
            if (limit > UINT32_MAX)
                limit = UINT32_MAX;
            size_t n = count > limit / 2 ? limit : (count ? count * 2 : 32);
            slot *next = n > count ? realloc(slots, n * sizeof(slot)) : NULL;
            if (!next) {
                unlock();
                return 0;
            }
            slots = next;
            capacity = n;
        }
        i = count++;
        slots[i] = (slot){0};
    }
    uint32_t gen = slots[i].generation + 1;
    slots[i] = (slot){.generation = gen, .type = type, .context = context, .drop = drop, .shared = shared};
    atomic_fetch_add(&live, 1);
    unlock();
    return ((uint64_t)gen << 32) | (i + 1);
}

static slot *lookup(uint64_t h, uint64_t type, int pinned) {
    uint32_t index = (uint32_t)h;
    if (!index || index > count)
        abort();
    slot *s = &slots[index - 1];
    if (!s->drop || s->generation != h >> 32 || (type && s->type != type) ||
        (pinned ? !s->readers : s->closing))
        abort();
    if (pinned && !s->shared && s->thread != &thread_key)
        abort();
    return s;
}
void fh1_check_handle(uint64_t h, uint64_t type) {
    lock();
    lookup(h, type, 0);
    unlock();
}
// Reserve an entire argument list together. Opposite argument orders cannot
// cause two callers to wait while each holds the other's second resource.
void fh1_begin_many(const uint64_t *handles, const uint64_t *types, size_t n) {
    lock();
    for (;;) {
        int busy = 0;
        for (size_t i = 0; i < n; ++i) {
            slot *s = lookup(handles[i], types[i], 0);
            if (!s->shared && s->readers && s->thread != &thread_key)
                busy = 1;
        }
        if (!busy)
            break;
        wait_for_release();
    }
    for (size_t i = 0; i < n; ++i) {
        slot *s = lookup(handles[i], types[i], 0);
        if (s->readers == SIZE_MAX)
            abort();
        ++s->readers;
        s->thread = &thread_key;
    }
    unlock();
}
void *fh1_begin(uint64_t h, uint64_t type) {
    fh1_begin_many(&h, &type, 1);
    return fh1_context(h, type);
}
void *fh1_context(uint64_t h, uint64_t type) {
    lock();
    void *context = lookup(h, type, 1)->context;
    unlock();
    return context;
}
static void finish(uint64_t h, int close) {
    lock();
    slot *s = lookup(h, 0, !close);
    if (close)
        s->closing = 1;
    else
        --s->readers;
    if (!s->readers)
        wake();
    if (s->readers || !s->closing) {
        unlock();
        return;
    }
    fh1_drop_fn drop = s->drop;
    void *context = s->context;
    *s = (slot){.generation = s->generation};
    if (s->generation != UINT32_MAX) {
        s->next_free = first_free;
        first_free = (uint32_t)h;
    }
    unlock();
    drop(context);
    atomic_fetch_sub(&live, 1);
}
void fh1_end(uint64_t h) { finish(h, 0); }
void fh1_close(uint64_t *cell) {
    uint64_t h = fh1_take(cell);
    if (h)
        finish(h, 1);
}

void fh1_cell_begin(fh1_cell *c) {
    lock();
    if (c->closed || c->readers == SIZE_MAX)
        abort();
    ++c->readers;
    unlock();
}
static void cell_finish(fh1_cell *c, int close) {
    lock();
    if (close) {
        if (c->closed) {
            unlock();
            return;
        }
        c->closed = 1;
    } else {
        if (!c->readers)
            abort();
        --c->readers;
    }
    if (!c->closed || c->readers) {
        unlock();
        return;
    }
    uint64_t h = fh1_take(&c->handle);
    fa_buffer_v1 b = fh1_move(&c->buffer);
    unlock();
    if (h)
        fh1_close(&h);
    else
        fh1_destroy(&b);
}
void fh1_cell_close(fh1_cell *c) { cell_finish(c, 1); }
void fh1_cell_end(fh1_cell *c) { cell_finish(c, 0); }
void fh1_cell_take(fh1_cell *c, fa_buffer_v1 *buffer, uint64_t *handle) {
    lock();
    if (c->readers || c->closed || (!!handle != !!c->handle))
        abort();
    c->closed = 1;
    if (handle)
        *handle = fh1_take(&c->handle);
    else
        *buffer = fh1_move(&c->buffer);
    unlock();
}
