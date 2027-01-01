func withInput<R>(_ text: String, _ body: (forge_bytes) -> R) -> R {
    Array(text.utf8).withUnsafeBufferPointer {
        body(forge_bytes(ptr: $0.baseAddress, len: $0.count))
    }
}

func string(_ bytes: forge_bytes) -> String {
    String(decoding: UnsafeBufferPointer(start: bytes.ptr, count: bytes.len), as: UTF8.self)
}

precondition(forge_std_json_abi_version() == FORGE_STD_JSON_ABI_VERSION)
precondition(MemoryLayout<forge_rt_str>.size == 24 && MemoryLayout<forge_rt_str>.alignment == 8)
withInput(#"{"type":"A\uD83C\uDF0D","unknown":[null]}"#) { input in
    var raw = forge_bytes()
    var error = forge_json_error()
    withInput("type") { key in
        precondition(forge_std_json_get(input, key, &raw, &error) == FORGE_OK)
    }
    let slot = UnsafeMutablePointer<forge_rt_str>.allocate(capacity: 1)
    defer { slot.deallocate() }
    precondition(forge_std_json_decode_string(raw, slot, &error) == FORGE_OK)
    defer { forge_rt_str_drop(slot) }
    precondition(string(forge_rt_str_view(slot)) == "A🌍")
    withInput("[0,]") { invalid in
        precondition(forge_std_json_validate(invalid, &error) == FORGE_INVALID_JSON)
        precondition(error.offset == 3 && error.column == 4)
    }
}
print("Swift OK")
