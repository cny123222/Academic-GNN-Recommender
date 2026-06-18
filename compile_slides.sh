#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SLIDES_DIR="$ROOT_DIR/slides"

cd "$SLIDES_DIR"

corepack enable

if [ ! -d node_modules ]; then
  pnpm install --frozen-lockfile
fi

pnpm run compile
