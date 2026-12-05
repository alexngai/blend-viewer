#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "==> Building blend-wasm (wasm32-unknown-unknown --release)"
cargo build -p blend-wasm --target wasm32-unknown-unknown --release

mkdir -p packages/blend-viewer/wasm
RAW_WASM="target/wasm32-unknown-unknown/release/blend_wasm.wasm"
OUT_WASM="packages/blend-viewer/wasm/blend_wasm.wasm"

if command -v wasm-opt >/dev/null 2>&1; then
  echo "==> Optimizing with wasm-opt -Oz"
  wasm-opt -Oz --strip-debug \
    --enable-bulk-memory \
    --enable-sign-ext \
    --enable-nontrapping-float-to-int \
    --enable-mutable-globals \
    "$RAW_WASM" -o "$OUT_WASM"
else
  echo "==> wasm-opt not found; copying raw release wasm"
  cp "$RAW_WASM" "$OUT_WASM"
fi

RAW_BYTES=$(wc -c < "$OUT_WASM")
GZ_BYTES=$(gzip -9 -c "$OUT_WASM" | wc -c)
printf "WASM raw:     %d bytes (%.1f KB)\n" "$RAW_BYTES" "$(awk "BEGIN{print $RAW_BYTES/1024}")"
printf "WASM gzipped: %d bytes (%.1f KB)\n" "$GZ_BYTES" "$(awk "BEGIN{print $GZ_BYTES/1024}")"

# Enforce zero-import invariant and <= 600 KB gzipped WASM budget
node -e '
const fs = require("fs");
const bytes = fs.readFileSync("packages/blend-viewer/wasm/blend_wasm.wasm");
const mod = new WebAssembly.Module(bytes);
const imports = WebAssembly.Module.imports(mod);
if (imports.length !== 0) {
  console.error("ERROR: expected 0 WASM imports, got:", imports);
  process.exit(1);
}
console.log("WASM imports: 0 (verified)");
'

MAX_GZ=$((600 * 1024))
if [ "$GZ_BYTES" -gt "$MAX_GZ" ]; then
  echo "ERROR: Gzipped WASM ($GZ_BYTES bytes) exceeds 600 KB budget ($MAX_GZ bytes)"
  exit 1
fi
