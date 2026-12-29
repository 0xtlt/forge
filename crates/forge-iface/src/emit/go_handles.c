// The registry owns the box. Only its integer token crosses into Go, and
// the last reader drops it outside the registry mutex.
typedef struct {
    uint64_t id;
    void (*release)(uint64_t);
} go_box;
static void drop_go_box(void *ptr) {
    go_box box = *(go_box *)ptr;
    free(ptr);
    box.release(box.id);
}
uint64_t fh1_go_create(uint64_t type, uint64_t id, void (*release)(uint64_t)) {
    go_box *box = malloc(sizeof(*box));
    if (!box)
        return 0;
    *box = (go_box){id, release};
    uint64_t h = fh1_create(type, box, drop_go_box, 0);
    if (!h)
        free(box);
    return h;
}
uint64_t fh1_go_id(uint64_t h, uint64_t type) {
    lock();
    slot *s = lookup(h, type, 1);
    if (s->drop != drop_go_box)
        abort();
    uint64_t id = ((go_box *)s->context)->id;
    unlock();
    return id;
}
