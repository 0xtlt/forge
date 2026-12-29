# forge-serde-derive

Token-based `Serialize` and `Deserialize` macros for `forge-std`. Import the
traits and derive macros together with `use forge_std::{Serialize, Deserialize};`.
Apply either derive independently. The macros recognize `#[forge(...)]` and
the corresponding subset of `#[serde(...)]`. A renamed dependency can use
`#[forge(crate = "my_std")]`. See the
[attribute guide](https://github.com/0xtlt/forge/blob/main/docs/serialization.md).

Dual-licensed under MIT or Apache-2.0.
