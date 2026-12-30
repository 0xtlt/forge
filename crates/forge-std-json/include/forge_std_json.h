/* Forge native JSON, ABI v1. C11 / C++11. Strings use UTF-8 byte lengths.
 * No slice or error message is NUL terminated. A null slice pointer is valid
 * only at length zero. All nonempty slices must be readable for the call.
 * Writable pointers must be aligned, exclusive and disjoint from inputs.
 * No reference to an input survives a call except the explicit borrowed
 * views returned by forge_rt_str_view and forge_std_json_get.
 */
#ifndef FORGE_STD_JSON_H
#define FORGE_STD_JSON_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#define FORGE_ALIGN8 alignas(8)
#else
#define FORGE_ALIGN8 _Alignas(8)
#endif

#define FORGE_STD_JSON_ABI_VERSION 1u
enum { FORGE_OK = 0, FORGE_INVALID_JSON = 1, FORGE_BAD_ARGUMENT = 2,
       FORGE_NOT_FOUND = 3 };

typedef struct { const uint8_t *ptr; size_t len; } forge_bytes;
/* An opaque, uniquely owned slot. Never copy, move or inspect its bytes.
 * Initialize an empty slot with init, clone, decode or encode. On success
 * call drop exactly once before reusing or releasing the slot. */
typedef struct { FORGE_ALIGN8 uint8_t opaque[24]; } forge_rt_str;
#undef FORGE_ALIGN8

/* Optional output on FORGE_INVALID_JSON only. Static message. Zero-based
 * offset, one-based line and UTF-8 byte column. Other outputs are written
 * only on success. */
typedef struct {
    size_t offset, line, column;
    forge_bytes message;
} forge_json_error;

uint32_t forge_std_json_abi_version(void);
int32_t forge_rt_str_init(forge_bytes text, forge_rt_str *out);
int32_t forge_rt_str_clone(const forge_rt_str *value, forge_rt_str *out);
/* Borrowed until drop. A null value gives an empty view. */
forge_bytes forge_rt_str_view(const forge_rt_str *value);
void forge_rt_str_drop(forge_rt_str *value);

/* Index of quote, backslash or control byte, length if absent, SIZE_MAX on
 * invalid pointer/length. The input starts after any opening quote. */
size_t forge_std_json_scan_string(forge_bytes bytes);
int32_t forge_std_json_validate(forge_bytes json, forge_json_error *error);
/* Borrow a validated raw value from json. Missing and null are distinct.
 * A duplicate requested key is rejected. */
int32_t forge_std_json_get(forge_bytes json, forge_bytes key,
                           forge_bytes *out, forge_json_error *error);
int32_t forge_std_json_decode_string(forge_bytes json, forge_rt_str *out,
                                     forge_json_error *error);
int32_t forge_std_json_encode_string(forge_bytes text, forge_rt_str *out);
#ifdef __cplusplus
}
#endif
#endif
