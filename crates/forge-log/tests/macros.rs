use forge_log::info;

#[test]
fn caller_can_shadow_some_in_both_macro_forms() {
    enum Choice {
        Some(u8),
    }
    use Choice::Some;
    let Some(value) = Some(42);
    info!("number {}", value);
    info!("number", answer = value);
}
