// Compiled with `--test`: the libtest harness catches the panics of failing
// tests and of `#[should_panic]` tests.
#[cfg(test)]
mod tests {
    struct D<'a>(&'a std::cell::Cell<u32>);
    impl Drop for D<'_> {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }

    #[test]
    fn passes() {
        assert_eq!(2 + 2, 4);
    }

    #[test]
    #[should_panic]
    fn panics_as_expected() {
        let v: Vec<u8> = vec![1, 2, 3];
        let i = v.len() + 2;
        let _ = v[i];
    }

    #[test]
    #[should_panic(expected = "divide by zero")]
    fn expected_message() {
        let d = std::hint::black_box(0u32);
        let _ = 10 / d;
    }

    #[test]
    #[should_panic(expected = "other message")]
    fn wrong_message_fails() {
        panic!("this message");
    }

    #[test]
    #[should_panic]
    fn does_not_panic_fails() {}

    #[test]
    fn assertion_fails() {
        let c = std::cell::Cell::new(0);
        let _d = D(&c);
        assert_eq!(c.get(), 1, "counter");
    }

    #[test]
    fn result_err_fails() -> Result<(), String> {
        Err("nope".into())
    }

    #[test]
    fn catches_inside() {
        let c = std::cell::Cell::new(0);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _a = D(&c);
            let _b = D(&c);
            panic!("inner");
        }));
        assert!(r.is_err());
        assert_eq!(c.get(), 2);
    }

    #[test]
    #[ignore]
    fn ignored() {
        panic!("never runs");
    }
}
