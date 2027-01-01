#include "forge_std_json.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

#ifdef __cplusplus
static_assert(alignof(forge_rt_str) == 8 && sizeof(forge_rt_str) == 24, "ABI");
#else
_Static_assert(_Alignof(forge_rt_str) == 8 && sizeof(forge_rt_str) == 24, "ABI");
#endif

static forge_bytes bytes(const char *text) {
    forge_bytes b = {(const uint8_t *)text, strlen(text)};
    return b;
}

static int equal(forge_bytes b, const char *text) {
    return b.len == strlen(text) && memcmp(b.ptr, text, b.len) == 0;
}

int main(void) {
    assert(forge_std_json_abi_version() == FORGE_STD_JSON_ABI_VERSION);
    const forge_bytes doc = bytes("{\"type\":\"PullRequestReviewCommentEvent\",\"extra\":[1,null]}");
    forge_json_error err;
    forge_bytes raw;
    assert(forge_std_json_validate(doc, &err) == FORGE_OK);
    assert(forge_std_json_get(doc, bytes("id"), &raw, &err) == FORGE_NOT_FOUND);
    assert(forge_std_json_get(doc, bytes("type"), &raw, &err) == FORGE_OK);
    assert(raw.ptr >= doc.ptr && raw.ptr + raw.len <= doc.ptr + doc.len);
    assert(forge_std_json_scan_string(bytes("abc\\n")) == 3);

    forge_rt_str type, copy, encoded;
    assert(forge_std_json_decode_string(raw, &type, &err) == FORGE_OK);
    assert(forge_rt_str_clone(&type, &copy) == FORGE_OK);
    forge_rt_str_drop(&type);
    assert(equal(forge_rt_str_view(&copy), "PullRequestReviewCommentEvent"));
    assert(forge_std_json_encode_string(forge_rt_str_view(&copy), &encoded) == FORGE_OK);
    forge_rt_str_drop(&copy);
    assert(equal(forge_rt_str_view(&encoded), "\"PullRequestReviewCommentEvent\""));
    forge_rt_str_drop(&encoded);

    assert(forge_std_json_decode_string(bytes("\"\\uD83D\\uDE80\""), &type, &err) == FORGE_OK);
    assert(equal(forge_rt_str_view(&type), "\xf0\x9f\x9a\x80"));
    forge_rt_str_drop(&type);
    assert(forge_std_json_decode_string(bytes("\"\\uD800\""), &type, &err) == FORGE_INVALID_JSON);
    assert(err.offset == 7 && err.column == 8);
    assert(forge_std_json_validate(bytes("[\n  0,]"), &err) == FORGE_INVALID_JSON);
    assert(err.line == 2 && err.column == 5);
    puts("forge_std_json ABI v1 OK");
    return 0;
}
