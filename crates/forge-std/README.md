# forge-std

Read and write JSON, YAML and TOML with one Rust schema. All three formats
are default features. The two derives use the compiler's `proc_macro` API.
No compiler plugin, build script or Forge installation is required.

```toml
[dependencies]
forge-std = "0.3.0"
```

```rust
use forge_std::{json, toml, yaml, CompactStr, Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
#[forge(rename_all = "camelCase")]
struct Service {
    service_name: CompactStr,
    #[forge(default)]
    ports: Vec<u16>,
}

fn main() -> forge_std::Result<()> {
    let service: Service = yaml::from_str("serviceName: api\nports: [443]\n")?;
    println!("{}", json::to_string(&service)?);
    println!("{}", toml::to_string(&service)?);
    Ok(())
}
```

To select one format, set `default-features = false` and
`features = ["json"]`, `["yaml"]` or `["toml"]`. `CompactStr`, the traits and
their derives are always available. `#[serde(...)]` is accepted for supported
field and container options. Hooks use Forge's own statically dispatched
traits. See the [schema and format guide](https://github.com/0xtlt/forge/blob/main/docs/serialization.md).

Dual-licensed under MIT or Apache-2.0.
