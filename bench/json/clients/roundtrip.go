package main

/*
#include <stdlib.h>
#include "forge_std_json.h"
*/
import "C"

import (
	"fmt"
	"unsafe"
)

// Keep the input and both opaque slots in C memory so no Go pointer escapes.
func input(text string) C.forge_bytes {
	return C.forge_bytes{ptr: (*C.uint8_t)(C.CBytes([]byte(text))), len: C.size_t(len(text))}
}

func check(ok bool) {
	if !ok {
		panic("unexpected result")
	}
}

func read(s C.forge_bytes) string {
	return C.GoStringN((*C.char)(unsafe.Pointer(s.ptr)), C.int(s.len))
}

func main() {
	check(C.forge_std_json_abi_version() == C.FORGE_STD_JSON_ABI_VERSION)
	check(C.sizeof_forge_rt_str == 24)
	doc := input(`{"type":"PullRequestReviewCommentEvent","id":"7"}`)
	defer C.free(unsafe.Pointer(doc.ptr))
	key := input("type")
	defer C.free(unsafe.Pointer(key.ptr))
	var raw C.forge_bytes
	var e C.forge_json_error
	check(C.forge_std_json_get(doc, key, &raw, &e) == C.FORGE_OK)
	original := (*C.forge_rt_str)(C.malloc(C.sizeof_forge_rt_str))
	defer C.free(unsafe.Pointer(original))
	copySlot := (*C.forge_rt_str)(C.malloc(C.sizeof_forge_rt_str))
	defer C.free(unsafe.Pointer(copySlot))
	check(C.forge_std_json_decode_string(raw, original, &e) == C.FORGE_OK)
	check(C.forge_rt_str_clone(original, copySlot) == C.FORGE_OK)
	C.forge_rt_str_drop(original)
	defer C.forge_rt_str_drop(copySlot)
	check(read(C.forge_rt_str_view(copySlot)) == "PullRequestReviewCommentEvent")
	check(C.forge_std_json_validate(key, &e) == C.FORGE_INVALID_JSON && e.offset == 0)
	fmt.Println("Go OK")
}
