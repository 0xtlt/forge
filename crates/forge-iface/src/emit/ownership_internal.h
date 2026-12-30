#ifndef FH1_OWNERSHIP_INTERNAL_H
#define FH1_OWNERSHIP_INTERNAL_H
#ifdef __cplusplus
extern "C" {
#endif
void *fh1_domain(void);
size_t fh1_live(void);
int fh1_alloc(fa_buffer_v1 *, size_t len, size_t capacity, size_t alignment);
// System producers can register a custom deallocator before transferring.
// Failure leaves the original descriptor with the producer.
int fh1_register(fa_buffer_v1 *);
void fh1_destroy(fa_buffer_v1 *);
void fh1_validate(const fa_buffer_v1 *, size_t stride, size_t alignment);
uint64_t fh1_create(uint64_t type, void *, fh1_drop_fn, int shared);
void fh1_check_handle(uint64_t, uint64_t type);
void *fh1_begin(uint64_t, uint64_t type);
void fh1_end(uint64_t);
void *fh1_context(uint64_t, uint64_t type);
void fh1_close(uint64_t *);
void fh1_cell_begin(fh1_cell *);
void fh1_cell_end(fh1_cell *);
void fh1_cell_close(fh1_cell *);
void fh1_cell_take(fh1_cell *, fa_buffer_v1 *, uint64_t *);
#ifdef __cplusplus
}
#endif
#endif
