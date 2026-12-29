# forge-yaml

YAML 1.2 Core for ordinary configuration documents. Use `from_str` for one
document or `stream` to iterate over documents separated by `---` or `...`.
The reader supports scalar mapping keys, flow and block collections, quoted
and block strings, anchors and backward aliases. It caps parser nesting at
64, anchors at 4,096 and the combined estimated cost of copying anchors and
expanding aliases at 8 MiB. Custom tag constructors, complex keys and YAML
merge semantics are outside the supported subset.

```rust
let ports: Vec<u16> = forge_yaml::from_str("- 80\n- 443\n").unwrap();
assert_eq!(ports, [80, 443]);
```

Use `forge-std` for typed record derives. The writer emits block collections
and quotes string values. Dual-licensed under MIT or Apache-2.0.
