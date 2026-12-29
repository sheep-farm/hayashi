#!/usr/bin/env bash
#
# check_core_neutrality.sh - guard the neutral core data types.
#
# Core language/runtime code must not reference Greeners DataFrame, Column,
# Formula, ColumnType or TypeInferenceConfig directly. The only allowed user is
# the temporary src/lang/greeners_bridge.rs adapter until legacy estimators are
# migrated to the plugin API.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PATTERN='greeners::(DataFrame|Column|Formula|ColumnType|TypeInferenceConfig|dataframe)'
if grep -rnE "$PATTERN" "$ROOT/src" --include='*.rs' \
    | grep -v "$ROOT/src/lang/greeners_bridge.rs"; then
    echo "error: core references Greeners data/formula types outside greeners_bridge.rs" >&2
    exit 1
fi
echo "ok: core data/formula types are neutral"
