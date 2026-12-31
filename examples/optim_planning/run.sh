#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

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

exec "$HAY" examples/optim_planning/main.hay
