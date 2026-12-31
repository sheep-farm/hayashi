#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

if [ ! -f examples/ml_local/data/train.csv ] || [ ! -f examples/ml_local/data/test.csv ]; then
  python3 examples/ml_local/data/gen.py
fi

HAY="${HAY:-}"
if [ -z "$HAY" ]; then
  if [ -x target/debug/hay ]; then
    HAY=target/debug/hay
  elif [ -x target/release/hay ]; then
    HAY=target/release/hay
  else
    echo "building hay..." >&2
    cargo build --locked --bin hay
    HAY=target/debug/hay
  fi
fi

exec "$HAY" examples/ml_local/main.hay
