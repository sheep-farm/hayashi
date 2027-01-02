#!/usr/bin/env bash
#
# check_core_neutrality.sh - guard the neutral core data types.
#
# Core language/runtime code must not reference Greeners DataFrame, Column,
# Formula, ColumnType or TypeInferenceConfig directly. Estimators and
# post-estimation consume neutral hay-data/PluginTable/ModelView types.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PATTERN='(^|[^A-Za-z0-9_])greeners::|use[[:space:]]+greeners::'
if grep -rnE "$PATTERN" "$ROOT/src" --include='*.rs'; then
    echo "error: core references Greeners directly (use the hay-greeners plugin)" >&2
    exit 1
fi
if grep -rnE 'feature = "greeners-|greeners-(ols|glm|panel|timeseries|bayesian|causal|ml|spatial|survival|imputation|diagnostics)' "$ROOT/src" "$ROOT/Cargo.toml" --include='*.rs' --include='Cargo.toml'; then
    echo "error: core still uses Greeners-branded feature flags" >&2
    exit 1
fi
if grep -qE '^greeners[[:space:]]*=' "$ROOT/Cargo.toml"; then
    echo "error: core Cargo.toml declares a direct Greeners dependency" >&2
    exit 1
fi
if grep -qE '^\[patch\.crates-io\]' "$ROOT/Cargo.toml"; then
    echo "error: core Cargo.toml still patches Greeners globally" >&2
    exit 1
fi
if command -v cargo >/dev/null 2>&1; then
    if (cd "$ROOT" && cargo tree -p hayashi-lang --edges normal --prefix none 2>/dev/null) | grep -qE '^(greeners|frenchrs|hay-greeners|hay-frenchrs|hay-ml|hay-optim|hay-graphs|hay-geo|hay-num) '; then
        echo "error: core library dependency tree includes first-party plugin/domain crates" >&2
        exit 1
    fi
fi
echo "ok: core has no direct Greeners references, dependency, patch, feature flags or plugin crates"
