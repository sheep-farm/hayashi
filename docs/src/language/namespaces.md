# Namespaces & Modules

## import

`import("module")` loads a `.hay` file once per session. Exported names are namespaced automatically.

Imported modules are executable Hayashi code. Import only files, packages, and URLs you trust; see the [Trust Model](../trust-model.md#packages-and-imports).

```
import("finance")
let m = finance::fmb(ret ~ beta + size, df, time=month)
```

The module name becomes the namespace. Functions defined in `finance.hay` are accessed via `finance::`.

## Alias

Rename the namespace with `as=`:

```
import("statistics/advanced", as=adv)
adv::bootstrap(ols, Y ~ X, df, n=1000)
```

## Selective import

Import only specific names with `only=`:

```
import("utils", only=["clean", "winsorize"])
// clean() and winsorize() are available without namespace prefix
// other functions from utils.hay are discarded
```

## using namespace

For plugins and namespaces that do not bind global builtins, a statement can
bring the namespace's functions into unqualified call resolution for the
current lexical scope (block, function or top-level session):

```
import("frenchrs", as=fr)
using namespace fr

let cm = capm(asset_returns, market_returns, 0.0)
```

`using namespace` only affects unqualified **function calls**; explicit
`ns::func(...)` calls always work. Resolution preserves compatibility:

1. user-defined functions/local scope;
2. core/extension/global plugin builtins;
3. functions from active `using namespace` entries.

A missing namespace is an error. If two active namespaces both expose the
same name and no earlier rule resolves it, the call fails as ambiguous instead
of silently choosing one. The directive is lexical: `using namespace` inside a
block or function does not leak out of it.

## Search order

When you call `import("module")`, Hayashi searches:

1. Current directory (`./module.hay`)
2. `~/.hay/plugins/`
3. Installed packages (`~/.hay/packages/`)
4. Directories registered with `plugin_path()`
5. `$HAYASHI_PATH` environment variable

## Plugin system

### Auto-load

All `.hay` files in `~/.hay/plugins/` are loaded automatically at startup. Place utility functions there to make them available in every session.

### Installing packages

```bash
hay install user/repo        # download script/plugin from GitHub (-y to bypass overwrite prompt)
hay remove  user/repo        # uninstall package (deletes script dirs, native files, and metadata)
hay list                     # show installed packages and plugins
hay check-plugin [user/repo] # check integrity/version with remote repository
hay update [user/repo] [-y]  # update package(s) to latest version (-y to bypass prompt)
```

After installing:

```
import("repo_name/module")
repo_name::func()
```

### Custom search paths

```
plugin_path("/shared/plugins", "/team/lib")
plugin_path()    // list registered paths
```

## source vs import

| | `source("file.hay")` | `import("module")` |
|---|---|---|
| Execution | Always re-runs | Runs once per session |
| Namespace | Injects into current scope | Creates `module::` namespace |
| Use case | Scripts, one-off includes | Libraries, reusable modules |

```
source("setup.hay")       // runs every time, names go into current scope
import("finance")         // runs once, names go into finance::
```

## Remote modules

`import` supports URLs. The file is downloaded and cached:

```
import("https://example.com/utils.hay")
utils::clean(df)
```

Remote modules execute after download. Review the source before importing code into sessions that handle confidential data, credentials, production databases, or published analyses.
