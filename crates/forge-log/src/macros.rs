/// Log at a chosen [`Level`](crate::Level), targeting the caller's module path.
/// Use either format arguments or a message followed by named fields.
#[macro_export]
macro_rules! log {
    ($level:expr, $message:literal, $($key:ident = $value:expr),+ $(,)?) => {{
        let level = $level;
        if let ::core::option::Option::Some(logger) = $crate::__logger(level, ::core::module_path!()) {
            let _ = logger.__write(
                level, ::core::module_path!(), ::core::format_args!($message),
                &[$((::core::stringify!($key), $crate::ToValue::to_value(&$value))),+],
            );
        }
    }};
    ($level:expr, $($args:tt)+) => {{
        let level = $level;
        if let ::core::option::Option::Some(logger) = $crate::__logger(level, ::core::module_path!()) {
            let _ = logger.__write(level, ::core::module_path!(), ::core::format_args!($($args)+), &[]);
        }
    }};
}

/// Log an error.
#[macro_export]
macro_rules! error {
    ($($args:tt)+) => { $crate::log!($crate::Level::Error, $($args)+) };
}

/// Log a warning.
#[macro_export]
macro_rules! warn {
    ($($args:tt)+) => { $crate::log!($crate::Level::Warn, $($args)+) };
}

/// Log an informational message.
#[macro_export]
macro_rules! info {
    ($($args:tt)+) => { $crate::log!($crate::Level::Info, $($args)+) };
}

/// Log a debugging message.
#[macro_export]
macro_rules! debug {
    ($($args:tt)+) => { $crate::log!($crate::Level::Debug, $($args)+) };
}

/// Log a trace message.
#[macro_export]
macro_rules! trace {
    ($($args:tt)+) => { $crate::log!($crate::Level::Trace, $($args)+) };
}
