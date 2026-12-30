//! Opt-in libraries for ordinary Cargo projects. Each module is a feature.
//! JSON, YAML and TOML are on by default. The derives are always available.
//! Enable `full` for all eight modules, including `alloc` and UTF-8 `regex`.
//! Use `alloc-hardened` for extra allocator checks.
//! Use `time` for fixed offsets and RFC 3339, or `log` for timestamped records.
//! Enable `hash` separately for fast hash tables, SHA-256, HMAC-SHA256 and BLAKE3.
//!
//! ```
//! # #[cfg(feature = "hash")] {
//! use forge_std::hash::{sha256, Sha256};
//! assert_eq!(Sha256::new().update(b"ab").update(b"c").finalize(), sha256(b"abc"));
//! # }
//! ```
//!
//! ```
//! # #[cfg(feature="json")] {
//! use forge_std::{json, CompactStr, Serialize, Deserialize};
//!
//! #[derive(Serialize, Deserialize)]
//! #[forge(rename_all = "camelCase")]
//! struct Event { id: CompactStr, event_type: String }
//! let event: Event = json::from_str(r#"{"id":"7","eventType":"push"}"#)?;
//! assert_eq!(json::to_string(&event)?, r#"{"id":"7","eventType":"push"}"#);
//! # }
//! # Ok::<_, forge_std::Error>(())
//! ```
//!
//! All formats expose [`Value`] for dynamic navigation and [`Segment`]
//! for targeted lookups. JSON can also relay a borrowed token unchanged.
//!
//! ```
//! # #[cfg(feature = "json")] {
//! use forge_std::{json, Deserialize, Serialize};
//!
//! #[derive(Serialize, Deserialize)]
//! struct Event<'a> { payload: json::RawValue<'a> }
//!
//! let text = r#"{"payload":{"ids":[1, 2]}}"#;
//! let doc = json::from_str::<json::Value>(text)?;
//! assert_eq!(doc["payload"]["ids"][1].as_u64(), Some(2));
//! assert!(doc["absent"][0].is_null());
//! let event: Event = json::from_str(text)?;
//! assert_eq!(json::get(text, "payload")?, Some(event.payload));
//! assert_eq!(json::to_string(&event)?, text);
//! # }
//! # Ok::<_, forge_std::Error>(())
//! ```
//!
//! Unknown Forge options fail at compile time.
//!
//! ```compile_fail
//! use forge_std::Deserialize;
//! #[derive(Deserialize)]
//! struct Request { #[forge(aliass = "id")] number: u64 }
//! ```
//!
//! ```compile_fail
//! use forge_std::Serialize;
//! #[derive(Serialize)]
//! #[forge(rename_all = "camelcase")]
//! struct Invalid { id: u64 }
//! ```
//!
//! An internally tagged newtype shares its map with the tag. A custom
//! value serializer needs a separate payload key such as `content = "data"`.
//!
//! ```compile_fail
//! use forge_std::{Serialize, Serializer, Result};
//! #[derive(Serialize)]
//! struct Payload { note: u8 }
//! fn encode<S: Serializer>(value: &Payload, s: &mut S) -> Result<()> { value.serialize(s) }
//! #[derive(Serialize)]
//! #[forge(tag = "kind")]
//! enum Event { Send(#[forge(serialize_with = "encode")] Payload) }
//! ```

/// Format-independent UTF-8 storage.
pub mod str {
    pub use forge_rt::CompactStr;
}
pub use str::CompactStr;

pub use forge_serde::{
    Data, Deserialize, Deserializer, Error, Kind, Result, Segment, Serialize, Serializer, Value,
};
pub use forge_serde_derive::{Deserialize, Serialize};

#[doc(hidden)]
pub use forge_serde as __private;

#[cfg(feature = "hash")]
pub use forge_hash as hash;
#[cfg(feature = "json")]
pub mod json {
    pub use forge_json::*;
    pub use forge_serde_derive::StdJson as ForgeJson;
}
#[cfg(feature = "log")]
pub use forge_log as log;
#[cfg(feature = "regex")]
pub use forge_regex as regex;
#[cfg(feature = "time")]
pub use forge_time as time;
#[cfg(feature = "toml")]
pub use forge_toml as toml;
#[cfg(feature = "yaml")]
pub use forge_yaml as yaml;

/// Forge Alloc for applications that opt in with `alloc` or `alloc-hardened`.
/// Only the application selects the global allocator.
///
/// ```
/// use forge_std::alloc::ForgeAlloc;
///
/// #[global_allocator]
/// static GLOBAL: ForgeAlloc = ForgeAlloc::new();
///
/// let data: Vec<u64> = (0..1000).collect();
/// assert_eq!(data.iter().sum::<u64>(), 499_500);
/// ```
#[cfg(feature = "alloc")]
pub mod alloc {
    pub use forge_allocator_abi::ForgeAlloc;
}
