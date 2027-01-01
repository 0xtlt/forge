// Node-API v8, resolved by the host. No runtime headers or link library.
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct napi_env__ *napi_env;
typedef struct napi_value__ *napi_value;
typedef struct napi_callback_info__ *napi_callback_info;
typedef struct napi_handle_scope__ *napi_handle_scope;
typedef napi_value (*napi_callback)(napi_env, napi_callback_info);
typedef int napi_status;
typedef enum {
    napi_int8_array, napi_uint8_array, napi_uint8_clamped_array, napi_int16_array,
    napi_uint16_array, napi_int32_array, napi_uint32_array, napi_float32_array,
    napi_float64_array, napi_bigint64_array, napi_biguint64_array
} napi_typedarray_type;

extern napi_status napi_get_cb_info(napi_env, napi_callback_info, size_t *, napi_value *, napi_value *, void **);
extern napi_status napi_create_function(napi_env, const char *, size_t, napi_callback, void *, napi_value *);
extern napi_status napi_is_exception_pending(napi_env, bool *);
extern napi_status napi_throw_type_error(napi_env, const char *, const char *);
extern napi_status napi_open_handle_scope(napi_env, napi_handle_scope *);
extern napi_status napi_close_handle_scope(napi_env, napi_handle_scope);
extern napi_status napi_get_undefined(napi_env, napi_value *);
extern napi_status napi_get_null(napi_env, napi_value *);
extern napi_status napi_get_value_double(napi_env, napi_value, double *);
extern napi_status napi_create_double(napi_env, double, napi_value *);
extern napi_status napi_get_value_bool(napi_env, napi_value, bool *);
extern napi_status napi_get_boolean(napi_env, bool, napi_value *);
extern napi_status napi_get_value_bigint_int64(napi_env, napi_value, int64_t *, bool *);
extern napi_status napi_get_value_bigint_uint64(napi_env, napi_value, uint64_t *, bool *);
extern napi_status napi_create_bigint_int64(napi_env, int64_t, napi_value *);
extern napi_status napi_create_bigint_uint64(napi_env, uint64_t, napi_value *);
extern napi_status napi_get_value_string_utf16(napi_env, napi_value, uint16_t *, size_t, size_t *);
extern napi_status napi_get_value_string_utf8(napi_env, napi_value, char *, size_t, size_t *);
typedef enum {
    napi_undefined, napi_null, napi_boolean, napi_number, napi_string, napi_symbol,
    napi_object, napi_function, napi_external, napi_bigint
} napi_valuetype;
extern napi_status napi_typeof(napi_env, napi_value, napi_valuetype *);
extern napi_status napi_create_object(napi_env, napi_value *);
extern napi_status napi_get_named_property(napi_env, napi_value, const char *, napi_value *);
extern napi_status napi_set_named_property(napi_env, napi_value, const char *, napi_value);
extern napi_status napi_is_array(napi_env, napi_value, bool *);
extern napi_status napi_get_array_length(napi_env, napi_value, uint32_t *);
extern napi_status napi_get_element(napi_env, napi_value, uint32_t, napi_value *);
extern napi_status napi_create_array_with_length(napi_env, size_t, napi_value *);
extern napi_status napi_set_element(napi_env, napi_value, uint32_t, napi_value);
extern napi_status napi_is_typedarray(napi_env, napi_value, bool *);
extern napi_status napi_is_arraybuffer(napi_env, napi_value, bool *);
extern napi_status napi_is_detached_arraybuffer(napi_env, napi_value, bool *);
extern napi_status napi_get_typedarray_info(napi_env, napi_value, napi_typedarray_type *, size_t *,
                                            void **, napi_value *, size_t *);

static napi_value fh1_js_fail(napi_env env, const char *why) {
    // Preserve the original exception if a property getter threw.
    bool pending = false;
    if (!napi_is_exception_pending(env, &pending) && !pending)
        napi_throw_type_error(env, NULL, why);
    return NULL;
}

static bool fh1_js_object(napi_env env, napi_value v) {
    napi_valuetype kind;
    return !napi_typeof(env, v, &kind) && kind == napi_object;
}

static bool fh1_js_read_bool(napi_env env, napi_value v, bool *out) {
    return !napi_get_value_bool(env, v, out);
}
static bool fh1_js_write_bool(napi_env env, bool v, napi_value *out) {
    return !napi_get_boolean(env, v, out);
}

#define FH1_JS_INT(name, type, lo, hi) \
static bool fh1_js_read_##name(napi_env env, napi_value v, type *out) { \
    double n; \
    if (napi_get_value_double(env, v, &n) || !(n >= (lo) && n <= (hi)) || (type)n != n) return false; \
    *out = (type)n; \
    return true; \
} \
static bool fh1_js_write_##name(napi_env env, type v, napi_value *out) { \
    return !napi_create_double(env, v, out); \
}
FH1_JS_INT(i8, int8_t, INT8_MIN, INT8_MAX)
FH1_JS_INT(u8, uint8_t, 0, UINT8_MAX)
FH1_JS_INT(i16, int16_t, INT16_MIN, INT16_MAX)
FH1_JS_INT(u16, uint16_t, 0, UINT16_MAX)
FH1_JS_INT(i32, int32_t, INT32_MIN, INT32_MAX)
FH1_JS_INT(u32, uint32_t, 0, UINT32_MAX)

#define FH1_JS_BIGINT(name, type, abi, lo, hi) \
static bool fh1_js_read_##name(napi_env env, napi_value v, type *out) { \
    abi##_t n; \
    bool exact; \
    if (napi_get_value_bigint_##abi(env, v, &n, &exact) || !exact || n < (lo) || n > (hi)) return false; \
    *out = (type)n; \
    return true; \
} \
static bool fh1_js_write_##name(napi_env env, type v, napi_value *out) { \
    return !napi_create_bigint_##abi(env, v, out); \
}
FH1_JS_BIGINT(i64, int64_t, int64, INT64_MIN, INT64_MAX)
FH1_JS_BIGINT(u64, uint64_t, uint64, 0, UINT64_MAX)
FH1_JS_BIGINT(isize, intptr_t, int64, INTPTR_MIN, INTPTR_MAX)
FH1_JS_BIGINT(usize, uintptr_t, uint64, 0, UINTPTR_MAX)

static bool fh1_js_read_f32(napi_env env, napi_value v, float *out) {
    double n;
    if (napi_get_value_double(env, v, &n) || !(n >= -FLT_MAX && n <= FLT_MAX)) return false;
    *out = (float)n;
    return true;
}
static bool fh1_js_write_f32(napi_env env, float v, napi_value *out) {
    return !napi_create_double(env, v, out);
}
static bool fh1_js_read_f64(napi_env env, napi_value v, double *out) {
    return !napi_get_value_double(env, v, out) && *out >= -DBL_MAX && *out <= DBL_MAX;
}
static bool fh1_js_write_f64(napi_env env, double v, napi_value *out) {
    return !napi_create_double(env, v, out);
}

// Reject unpaired UTF-16 surrogates instead of silently turning them into
// replacement characters. Both lengths exclude the terminator, including
// when the input contains an embedded zero.
static bool fh1_js_str(napi_env env, napi_value v, void **data, size_t *len) {
    size_t units, used;
    if (napi_get_value_string_utf16(env, v, NULL, 0, &units) || units >= PTRDIFF_MAX / 2) return false;
    if (!units) return true;
    uint16_t *s = malloc((units + 1) * sizeof(*s));
    if (!s) return false;
    bool valid = !napi_get_value_string_utf16(env, v, s, units + 1, &used) && used == units;
    for (size_t j = 0; valid && j < units; j++) {
        if (s[j] >= 0xd800 && s[j] <= 0xdfff)
            valid = s[j] < 0xdc00 && ++j < units && s[j] >= 0xdc00 && s[j] <= 0xdfff;
    }
    free(s);
    if (!valid || napi_get_value_string_utf8(env, v, NULL, 0, len) || *len >= PTRDIFF_MAX) return false;
    *data = malloc(*len + 1);
    return *data && !napi_get_value_string_utf8(env, v, *data, *len + 1, &used) && used == *len;
}

// Take a snapshot before reading the next argument. A later getter can
// detach, resize or overwrite an earlier view during this very callback.
static bool fh1_js_slice(napi_env env, napi_value v, napi_typedarray_type expected, size_t stride,
                         void **data, size_t *len) {
    bool typed, buffer, detached;
    // Some runtimes return napi_ok without writing an array kind they do not
    // know, such as Float16Array. Start from a kind no contract expects.
    napi_typedarray_type kind = napi_uint8_clamped_array;
    napi_value owner;
    void *p;
    if (napi_is_typedarray(env, v, &typed) || !typed ||
        napi_get_typedarray_info(env, v, &kind, len, &p, &owner, NULL) || kind != expected ||
        napi_is_arraybuffer(env, owner, &buffer) || !buffer ||
        napi_is_detached_arraybuffer(env, owner, &detached) || detached ||
        *len > PTRDIFF_MAX / stride) return false;
    if (!*len) return true;
    if (!p || !(*data = malloc(*len * stride))) return false;
    memcpy(*data, p, *len * stride);
    return true;
}

// The only array result on the private addon surface is a failed Result.
// The ESM facade turns it into the module's typed exception.
static bool fh1_js_error(napi_env env, uint32_t code, napi_value *out) {
    napi_value value;
    return !napi_create_array_with_length(env, 1, out) &&
           fh1_js_write_u32(env, code, &value) && !napi_set_element(env, *out, 0, value);
}

static bool fh1_js_bind(napi_env env, napi_value module, const char *name, napi_callback fn) {
    napi_value value;
    return !napi_create_function(env, name, strlen(name), fn, NULL, &value) &&
           !napi_set_named_property(env, module, name, value);
}

int32_t node_api_module_get_api_version_v1(void) { return 8; }
