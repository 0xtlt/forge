#[cfg(feature = "json")]
use forge_json::{self as json, ForgeJson};
#[cfg(feature = "std")]
use forge_std::{json, Deserialize, Serialize};
#[cfg(any(feature = "serde", feature = "simd"))]
use serde::{Deserialize, Serialize};
#[cfg(feature = "serde")]
use serde_json as json;
#[cfg(feature = "simd")]
use simd_json::serde as json;

#[cfg(all(feature = "compact", feature = "std"))]
type Field = forge_std::CompactStr;
#[cfg(all(feature = "compact", feature = "json"))]
type Field = json::CompactStr;
#[cfg(feature = "owned")]
type Field = String;

#[cfg(not(feature = "borrow"))]
#[cfg_attr(
    any(feature = "std", feature = "serde", feature = "simd"),
    derive(Serialize, Deserialize)
)]
#[cfg_attr(feature = "json", derive(ForgeJson))]
pub struct Event {
    id: Field,
    r#type: Field,
    created_at: Field,
}

#[cfg(feature = "borrow")]
#[cfg_attr(
    any(feature = "std", feature = "serde", feature = "simd"),
    derive(Serialize, Deserialize)
)]
#[cfg_attr(feature = "json", derive(ForgeJson))]
pub struct Event<'a> {
    id: &'a str,
    r#type: &'a str,
    created_at: &'a str,
}

#[cfg(feature = "borrow")]
pub type Rows<'a> = Vec<Event<'a>>;
#[cfg(not(feature = "borrow"))]
pub type Rows<'a> = Vec<Event>;

#[inline]
pub fn decode<'a>(input: &'a mut [u8], mode: &str, text: &'a str) -> Rows<'a> {
    #[cfg(feature = "simd")]
    {
        let _ = text;
        assert_eq!(mode, "slice");
        json::from_slice(input).unwrap()
    }
    #[cfg(not(feature = "simd"))]
    match mode {
        "slice" => json::from_slice(input).unwrap(),
        // The benchmark validates UTF-8 once before timing this API.
        "str" => json::from_str(text).unwrap(),
        "stream" => {
            #[cfg(feature = "serde")]
            {
                json::Deserializer::from_str(text)
                    .into_iter()
                    .map(Result::unwrap)
                    .collect()
            }
            #[cfg(not(feature = "serde"))]
            {
                json::from_stream(text).unwrap()
            }
        }
        _ => panic!("invalid input mode"),
    }
}

pub fn encode(events: &Rows<'_>) -> Vec<u8> {
    json::to_vec(events).unwrap()
}
