//! Direct, typed JSON decoding and encoding. The optional derive uses only
//! `proc_macro`. No intermediate value tree or registration step is needed.
//!
//! ```
//! # #[cfg(feature="derive")] {
//! use forge_json::{from_str, to_string, CompactStr, ForgeJson};
//!
//! #[derive(ForgeJson)]
//! struct Event<'a> { id: CompactStr, r#type: &'a str }
//!
//! let event: Event = from_str(r#"{"type":"push","id":"7","extra":true}"#)?;
//! assert_eq!(to_string(&event)?, r#"{"id":"7","type":"push"}"#);
//! # }
//! # Ok::<_, forge_json::Error>(())
//! ```

mod codec;
mod decode;
mod encode;
mod raw;
mod reader;
mod scan;
mod stream;

pub use decode::{from_slice, from_str, from_stream, get_raw, validate, Decoder};
pub use encode::{to_string, to_string_pretty, to_vec, Encoder};
pub use forge_rt::CompactStr;
#[cfg(feature = "derive")]
pub use forge_serde_derive::ForgeJson;
pub use raw::{get, get_path, get_slice, get_str, RawValue};
pub use reader::{stream_array_reader, stream_reader, JsonReaderStream};
pub use scan::string_boundary;
pub use stream::{
    stream, stream_array, stream_array_slice, stream_slice, JsonArrayStream, JsonStream,
};

#[doc(hidden)]
pub use forge_serde as __private;
pub use forge_serde::{
    Data, Deserialize, Deserializer, Error, Result, Segment, Serialize, Serializer, Value,
};
pub use forge_serde::{Deserialize as Decode, Serialize as Encode};
