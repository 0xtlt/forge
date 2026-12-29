# forge-serde

Shared serialization traits and the borrowed document model for the Forge
codecs. Implement `Serialize::serialize` and `Deserialize::deserialize` for
custom scalar types. Each method takes a mutable generic `Serializer` or
`Deserializer<'de>`. Use `forge-std` for derives and format entry points.

`Value<'de>` preserves input offsets and borrows unescaped text. `Tree`
consumes a document without letting references escape temporary storage.
JSON reads ordinary typed records directly from the input cursor.

Dual-licensed under MIT or Apache-2.0.
