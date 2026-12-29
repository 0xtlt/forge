/* Blood slices cross the boundary as two separate arguments.
 * Pack them explicitly. A struct passed by value can follow different ABI rules. */
#include "forge_std_json.h"
#include <string.h>

int32_t check_member(const uint8_t *input, size_t size, const uint8_t *key,
                     size_t length, const uint8_t *expected, size_t bytes) {
    forge_bytes raw;
    int32_t rc = forge_std_json_get((forge_bytes){input, size}, (forge_bytes){key, length},
                                    &raw, NULL);
    if (rc != FORGE_OK) return rc;
    forge_rt_str slot;
    rc = forge_std_json_decode_string(raw, &slot, NULL);
    if (rc != FORGE_OK) return rc;
    forge_bytes view = forge_rt_str_view(&slot);
    int equal = view.len == bytes && (bytes == 0 || !memcmp(view.ptr, expected, bytes));
    forge_rt_str_drop(&slot);
    return equal ? FORGE_OK : -1;
}
