use std::fmt;

/// A borrowed structured field. Numbers and booleans retain their JSON types.
/// Display values are always escaped as strings, including user-defined types.
#[derive(Clone, Copy)]
pub enum Value<'a> {
    Null,
    Bool(bool),
    Signed(i128),
    Unsigned(u128),
    F32(f32),
    F64(f64),
    Str(&'a str),
    Display(&'a dyn fmt::Display),
}

/// Converts a field to a value without taking ownership or allocating.
pub trait ToValue {
    fn to_value(&self) -> Value<'_>;
}

impl<T: ToValue + ?Sized> ToValue for &T {
    fn to_value(&self) -> Value<'_> {
        (**self).to_value()
    }
}

impl<T: ToValue> ToValue for Option<T> {
    fn to_value(&self) -> Value<'_> {
        self.as_ref().map_or(Value::Null, ToValue::to_value)
    }
}

impl ToValue for Value<'_> {
    fn to_value(&self) -> Value<'_> {
        *self
    }
}

impl ToValue for str {
    fn to_value(&self) -> Value<'_> {
        Value::Str(self)
    }
}

impl ToValue for String {
    fn to_value(&self) -> Value<'_> {
        Value::Str(self)
    }
}

#[cfg(feature = "time")]
impl ToValue for forge_time::Rfc3339 {
    fn to_value(&self) -> Value<'_> {
        Value::Str(self.as_str())
    }
}

impl ToValue for char {
    fn to_value(&self) -> Value<'_> {
        Value::Display(self)
    }
}

impl ToValue for fmt::Arguments<'_> {
    fn to_value(&self) -> Value<'_> {
        Value::Display(self)
    }
}

macro_rules! scalars {
    ($variant:ident: $($ty:ty),+) => {
        $(impl ToValue for $ty {
            fn to_value(&self) -> Value<'_> { Value::$variant((*self).into()) }
        })+
    };
}

scalars!(Bool: bool);
scalars!(Signed: i8, i16, i32, i64, i128);
scalars!(Unsigned: u8, u16, u32, u64, u128);
scalars!(F32: f32);
scalars!(F64: f64);

impl ToValue for isize {
    fn to_value(&self) -> Value<'_> {
        Value::Signed(*self as i128)
    }
}

impl ToValue for usize {
    fn to_value(&self) -> Value<'_> {
        Value::Unsigned(*self as u128)
    }
}
