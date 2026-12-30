#!/usr/bin/env bash
#
# check_core_neutrality.sh - guard the neutral core data types.
#
# Core language/runtime code must not reference Greeners DataFrame, Column,
# Formula, ColumnType or TypeInferenceConfig directly. Estimators and
# post-estimation consume neutral hay-data/PluginTable/ModelView types.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PATTERN='greeners::(DataFrame|Column|Formula|ColumnType|TypeInferenceConfig|dataframe)'
if grep -rnE "$PATTERN" "$ROOT/src" --include='*.rs'; then
    echo "error: core references Greeners data/formula types directly" >&2
    exit 1
fi
echo "ok: core data/formula types are neutral"
