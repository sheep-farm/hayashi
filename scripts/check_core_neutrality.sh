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
echo "ok: core has no direct Greeners references"
