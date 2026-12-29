# Plugin API v2 (in-process Rust contract)

Hayashi 0.3 introduces a neutral plugin contract in the `hay-plugin-api`
crate (`PLUGIN_API_VERSION = 2`). First-party Rust plugins (Greeners,
Frenchrs, etc.) implement `hay_plugin_api::Plugin` and are registered
in-process; they do not depend on Hayashi internals, Greeners result types, or
JSON/Arrow C ABI marshalling.

The existing `.so`/`.wasm` plugin loader remains supported at the outer
boundary for external plugins. Native plugins may export:

```c
uint32_t plugin_api_version(void); // must return 2
```

Legacy native plugins without the symbol are treated as ABI v1 for
compatibility.

## Contract

```rust
use hay_plugin_api::{Plugin, PluginError, PluginValue};

struct MyPlugin;

impl Plugin for MyPlugin {
    fn name(&self) -> &str { "myplugin" }
    fn version(&self) -> &str { "1.0.0" }
    fn call(
        &mut self,
        func: &str,
        args: &[PluginValue],
    ) -> Result<PluginValue, PluginError> {
        match func {
            "double" => {
                let x = args[0].as_f64().unwrap_or(f64::NAN);
                Ok(PluginValue::Float(2.0 * x))
            }
            other => Err(PluginError::new(format!("unknown function '{other}'"))),
        }
    }
}
```

Neutral values cover scalars, homogeneous Arrow arrays (`PluginValue::Array`),
named Arrow tables (`PluginTable`), lists, dicts and generic models
(`PluginModel`). Model results are converted by the host into `ModelView` /
`GenericModel`, so `tidy()`, `glance()` and field access work generically.

## Registering from a host

```rust
use hayashi_lang::Interpreter;
use hayashi_lang::plugin_api::Plugin;

let mut interp = Interpreter::new();
interp.register_plugin("myplugin", Box::new(MyPlugin))?;
```

Scripts import registered namespaces as usual:

```hayashi
import("myplugin")
let x = myplugin::double(21)
```

`import("myplugin", as=mp)` aliases the registered namespace. Hosts embedding
Hayashi through `Session` can call `Session::register_plugin`; metadata is
available through `Interpreter::plugin_metadata`, and version mismatches are
rejected at registration.

## Design rules

- Plugin crates depend on `hay-plugin-api`, not on `hayashi-lang`.
- The host owns all conversions; plugins never see Hayashi `Value` or Greeners
  `DataFrame`/result structs.
- Large numeric data uses Arrow arrays/tables (no JSON per element on the
  in-process path).
- Bump `PLUGIN_API_VERSION` on any breaking change to the contract.
