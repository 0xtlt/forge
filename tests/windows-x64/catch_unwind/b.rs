pub fn b() -> bool {
    std::panic::catch_unwind(|| 2).is_ok()
}
