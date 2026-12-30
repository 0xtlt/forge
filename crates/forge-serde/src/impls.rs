use crate::{
    CompactStr, Deserialize, Deserializer, FieldKeys, Kind, Result, Serialize, Serializer,
};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::hash::{BuildHasher, Hash};

#[inline]
fn plain_text<'de>(d: &impl Deserializer<'de>, bytes: &'de [u8], n: usize) -> Result<&'de str> {
    bytes
        .get(..n)
        .and_then(|b| std::str::from_utf8(b).ok())
        .ok_or_else(|| d.error("invalid string"))
}

impl<'de> Deserialize<'de> for CompactStr {
    const PLAIN_STRING: bool = true;
    #[inline(always)]
    fn plain<D: Deserializer<'de>>(d: &mut D, (text, len): (&'de [u8], usize)) -> Result<Self> {
        if let Some(value) = CompactStr::try_inline_ascii(text, len) {
            Ok(value)
        } else {
            Ok(d.compact_text(plain_text(d, text, len)?))
        }
    }
    #[inline]
    fn deserialize<D: Deserializer<'de>>(d: &mut D) -> Result<Self> {
        d.compact()
    }
}
impl<'de> Deserialize<'de> for String {
    const PLAIN_STRING: bool = true;
    #[inline(always)]
    fn plain<D: Deserializer<'de>>(d: &mut D, (text, len): (&'de [u8], usize)) -> Result<Self> {
        Ok(plain_text(d, text, len)?.to_owned())
    }
    #[inline]
    fn deserialize<D: Deserializer<'de>>(d: &mut D) -> Result<Self> {
        d.string().map(Cow::into_owned)
    }
}
impl<'de: 'a, 'a> Deserialize<'de> for &'a str {
    const PLAIN_STRING: bool = true;
    #[inline(always)]
    fn plain<D: Deserializer<'de>>(d: &mut D, (text, len): (&'de [u8], usize)) -> Result<Self> {
        plain_text(d, text, len)
    }
    #[inline]
    fn deserialize<D: Deserializer<'de>>(d: &mut D) -> Result<Self> {
        match d.string()? {
            Cow::Borrowed(s) => Ok(s),
            Cow::Owned(_) => Err(d.error("escaped text cannot be borrowed")),
        }
    }
}
impl<'de: 'a, 'a> Deserialize<'de> for Cow<'a, str> {
    fn deserialize<D: Deserializer<'de>>(d: &mut D) -> Result<Self> {
        d.string()
    }
}
macro_rules! strings {
    ($($t:ty),*) => {$(
        impl Serialize for $t {
            #[inline]
            fn serialize<S: Serializer>(&self,out:&mut S) -> Result<()> { out.string(self) }
        }
    )*};
}
strings!(str, String, CompactStr, Cow<'_, str>);

macro_rules! pointer {
    ($t:ty) => {
        impl<T: Serialize + ?Sized> Serialize for $t {
            #[inline]
            fn serialize<S: Serializer>(&self, out: &mut S) -> Result<()> {
                (**self).serialize(out)
            }
            fn serialize_fields<S: Serializer>(
                &self,
                out: &mut S,
                first: &mut impl FieldKeys,
            ) -> Result<()> {
                (**self).serialize_fields(out, first)
            }
            fn is_none(&self) -> bool {
                (**self).is_none()
            }
        }
    };
}
pointer!(&T);
pointer!(Box<T>);
impl<'de, T: Deserialize<'de>> Deserialize<'de> for Box<T> {
    fn deserialize<D: Deserializer<'de>>(d: &mut D) -> Result<Self> {
        T::deserialize(d).map(Box::new)
    }
    const CATCH_ALL: bool = T::CATCH_ALL;
    fn accepts_field(key: &str) -> bool {
        T::accepts_field(key)
    }
}
impl<'de> Deserialize<'de> for bool {
    fn deserialize<D: Deserializer<'de>>(d: &mut D) -> Result<Self> {
        d.boolean()
    }
}
impl Serialize for bool {
    fn serialize<S: Serializer>(&self, out: &mut S) -> Result<()> {
        out.boolean(*self)
    }
}
impl<'de> Deserialize<'de> for () {
    fn deserialize<D: Deserializer<'de>>(d: &mut D) -> Result<Self> {
        d.null()
    }
}
impl Serialize for () {
    fn serialize<S: Serializer>(&self, out: &mut S) -> Result<()> {
        out.null()
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Option<T> {
    fn deserialize<D: Deserializer<'de>>(d: &mut D) -> Result<Self> {
        if d.kind()? == Kind::Null {
            d.null()?;
            Ok(None)
        } else {
            T::deserialize(d).map(Some)
        }
    }
    fn missing() -> Option<Self> {
        Some(None)
    }
    const CATCH_ALL: bool = T::CATCH_ALL;
    fn accepts_field(key: &str) -> bool {
        T::accepts_field(key)
    }
}
impl<T: Serialize> Serialize for Option<T> {
    fn serialize<S: Serializer>(&self, out: &mut S) -> Result<()> {
        match self {
            Some(x) => x.serialize(out),
            None => out.null(),
        }
    }
    fn is_none(&self) -> bool {
        Option::is_none(self)
    }
    fn serialize_fields<S: Serializer>(
        &self,
        out: &mut S,
        first: &mut impl FieldKeys,
    ) -> Result<()> {
        if let Some(value) = self {
            value.serialize_fields(out, first)?;
        }
        Ok(())
    }
}
impl<'de, T: Deserialize<'de>> Deserialize<'de> for Vec<T> {
    #[inline]
    fn deserialize<D: Deserializer<'de>>(d: &mut D) -> Result<Self> {
        d.sequence()
    }
}
impl<T: Serialize> Serialize for [T] {
    #[inline]
    fn serialize<S: Serializer>(&self, out: &mut S) -> Result<()> {
        out.sequence(self)
    }
}
impl<T: Serialize> Serialize for Vec<T> {
    #[inline]
    fn serialize<S: Serializer>(&self, out: &mut S) -> Result<()> {
        self.as_slice().serialize(out)
    }
}
impl<T: Serialize, const N: usize> Serialize for [T; N] {
    #[inline]
    fn serialize<S: Serializer>(&self, out: &mut S) -> Result<()> {
        self.as_slice().serialize(out)
    }
}
impl<'de, T: Deserialize<'de>, const N: usize> Deserialize<'de> for [T; N] {
    fn deserialize<D: Deserializer<'de>>(d: &mut D) -> Result<Self> {
        d.sequence()?
            .try_into()
            .map_err(|_| d.error("wrong array length"))
    }
}
impl Serialize for char {
    fn serialize<S: Serializer>(&self, out: &mut S) -> Result<()> {
        out.string(self.encode_utf8(&mut [0; 4]))
    }
}
impl<'de> Deserialize<'de> for char {
    fn deserialize<D: Deserializer<'de>>(d: &mut D) -> Result<Self> {
        d.string()?
            .parse()
            .map_err(|_| d.error("expected a single character"))
    }
}

macro_rules! integers {
    ($method:ident; $($t:ty),*) => {$(
        impl<'de> Deserialize<'de> for $t {
            fn deserialize<D:Deserializer<'de>>(d:&mut D) -> Result<Self> {
                d.number()?.parse().map_err(|_| d.error(concat!("expected ", stringify!($t))))
            }
        }
        impl Serialize for $t {
            fn serialize<S:Serializer>(&self,out:&mut S) -> Result<()> { out.$method(*self as _) }
        }
        impl<'de> DecodeKey<'de> for $t {
            fn decode_key(key:Cow<'de,str>,d:&impl Deserializer<'de>) -> Result<Self> {
                key.parse().map_err(|_| d.error("invalid integer map key"))
            }
        }
        impl EncodeKey for $t {
            fn encode_key(&self,out:&mut impl Serializer,first:&mut impl FieldKeys)->Result<()> {
                let name = self.to_string();
                out.key(&name, first.insert_key(&name, out)?)
            }
        }
    )*};
}
integers!(signed; i8,i16,i32,i64,i128,isize);
integers!(unsigned; u8,u16,u32,u64,u128,usize);

macro_rules! floats {
    ($($t:ty),*) => {$(
        impl<'de> Deserialize<'de> for $t {
            fn deserialize<D:Deserializer<'de>>(d:&mut D) -> Result<Self> {
                let token = d.number()?;
                token.parse::<Self>().ok().filter(|n| n.is_finite() || d.non_finite(&token))
                    .ok_or_else(|| d.error("float out of range"))
            }
        }
        impl Serialize for $t {
            fn serialize<S:Serializer>(&self,out:&mut S) -> Result<()> {
                out.float(f64::from(*self),format_args!("{self:?}"))
            }
        }
    )*};
}
floats!(f32, f64);

macro_rules! tuple {
    ($head:ident $(,$tail:ident $index:tt)*) => {
        impl<'de, $head: Deserialize<'de> $(, $tail: Deserialize<'de>)*> Deserialize<'de> for ($head, $($tail,)*) {
            fn deserialize<__D:Deserializer<'de>>(d:&mut __D) -> Result<Self> {
                d.begin_seq()?;
                let mut first = true;
                let result = (read_item::<$head,_>(d,&mut first)?, $(read_item::<$tail,_>(d,&mut first)?,)*);
                if d.element(&mut first)? { return Err(d.error("too many tuple elements")); }
                Ok(result)
            }
        }
        impl<$head: Serialize $(,$tail: Serialize)*> Serialize for ($head, $($tail,)*) {
            fn serialize<__S:Serializer>(&self,out:&mut __S) -> Result<()> {
                out.begin_seq()?;
                out.element(true)?;
                self.0.serialize(out)?;
                $(out.element(false)?; self.$index.serialize(out)?;)*
                out.end_seq()
            }
        }
    }
}
fn read_item<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
    d: &mut D,
    first: &mut bool,
) -> Result<T> {
    if !d.element(first)? {
        return Err(d.error("missing tuple element"));
    }
    T::deserialize(d)
}

trait DecodeKey<'de>: Sized {
    fn decode_key(key: Cow<'de, str>, d: &impl Deserializer<'de>) -> Result<Self>;
}
trait EncodeKey {
    fn encode_key(&self, out: &mut impl Serializer, first: &mut impl FieldKeys) -> Result<()>;
}
impl<'de> DecodeKey<'de> for bool {
    fn decode_key(key: Cow<'de, str>, d: &impl Deserializer<'de>) -> Result<Self> {
        key.parse().map_err(|_| d.error("invalid boolean map key"))
    }
}
impl EncodeKey for bool {
    fn encode_key(&self, out: &mut impl Serializer, first: &mut impl FieldKeys) -> Result<()> {
        let name = if *self { "true" } else { "false" };
        out.key(name, first.insert_key(name, out)?)
    }
}
impl<'de> DecodeKey<'de> for String {
    fn decode_key(key: Cow<'de, str>, _: &impl Deserializer<'de>) -> Result<Self> {
        Ok(key.into_owned())
    }
}
impl<'de> DecodeKey<'de> for CompactStr {
    fn decode_key(key: Cow<'de, str>, _: &impl Deserializer<'de>) -> Result<Self> {
        Ok(key.as_ref().into())
    }
}
impl<'de: 'a, 'a> DecodeKey<'de> for &'a str {
    fn decode_key(key: Cow<'de, str>, d: &impl Deserializer<'de>) -> Result<Self> {
        match key {
            Cow::Borrowed(s) => Ok(s),
            Cow::Owned(_) => Err(d.error("escaped key cannot be borrowed")),
        }
    }
}
impl<'de: 'a, 'a> DecodeKey<'de> for Cow<'a, str> {
    fn decode_key(key: Cow<'de, str>, _: &impl Deserializer<'de>) -> Result<Self> {
        Ok(key)
    }
}
macro_rules! text_keys {
    ($($t:ty),*) => {$(
        impl EncodeKey for $t {
            fn encode_key(&self,out:&mut impl Serializer,first:&mut impl FieldKeys)->Result<()> { out.key(self,first.insert_key(self,out)?) }
        }
    )*};
}
text_keys!(String, &str, Cow<'_, str>, CompactStr);

macro_rules! map {
    ($name:ident, $bound:path $(, $extra:path)? $(; $s:ident)?) => {
        impl<'de, K: DecodeKey<'de> + $bound $(+ $extra)?, V: Deserialize<'de> $(, $s: Default + BuildHasher)?> Deserialize<'de>
            for $name<K,V $(, $s)?> {
            const CATCH_ALL: bool = true;
            fn deserialize<D:Deserializer<'de>>(d:&mut D) -> Result<Self> {
                let mut out = Self::default();
                d.begin_map()?;
                let mut first = true;
                while let Some(key) = d.next_key(&mut first)? {
                    let k = K::decode_key(key,d)?;
                    if out.insert(k,V::deserialize(d)?).is_some() { return Err(d.error("duplicate map key")); }
                }
                Ok(out)
            }
        }
        impl<K:EncodeKey,V:Serialize $(,$s)?> Serialize for $name<K,V $(,$s)?> {
            fn serialize<__S:Serializer>(&self,out:&mut __S) -> Result<()> {
                out.begin_map()?;
                self.serialize_fields(out,&mut true)?;
                out.end_map()
            }
            fn serialize_fields<__S:Serializer>(&self,out:&mut __S,first:&mut impl FieldKeys) -> Result<()> {
                for (key,value) in self {
                    if __S::OMIT_NONE && value.is_none() { continue; }
                    key.encode_key(out,first)?;
                    value.serialize(out)?;
                }
                Ok(())
            }
        }
    }
}
map!(HashMap, Hash, Eq; S);
map!(BTreeMap, Ord);
tuple!(A);
tuple!(A, B 1);
tuple!(A, B 1, C 2);
tuple!(A, B 1, C 2, D 3);
tuple!(A, B 1, C 2, D 3, E 4);
tuple!(A, B 1, C 2, D 3, E 4, F 5);
tuple!(A, B 1, C 2, D 3, E 4, F 5, G 6);
tuple!(A, B 1, C 2, D 3, E 4, F 5, G 6, H 7);
tuple!(A, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8);
tuple!(A, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9);
tuple!(A, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10);
tuple!(A, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11);
