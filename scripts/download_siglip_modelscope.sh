#!/usr/bin/env bash
set -euo pipefail

# Download google/siglip-base-patch16-224 from ModelScope without the SDK.
# Usage: bash scripts/download_siglip_modelscope.sh [destination]
MODEL_ID="google/siglip-base-patch16-224"
DEST="${1:-models/siglip-base-patch16-224}"
BASE="https://modelscope.cn/models/${MODEL_ID}/resolve/master"

mkdir -p "$DEST"
for file in \
  config.json \
  preprocessor_config.json \
  special_tokens_map.json \
  spiece.model \
  tokenizer.json \
  tokenizer_config.json; do
  echo "Downloading $file"
  curl -L --retry 5 --retry-delay 5 -sS "$BASE/$file" -o "$DEST/$file"
done

echo "Downloading model.safetensors (about 813 MB)"
curl -L --retry 5 --retry-delay 5 --continue-at - -sS \
  "$BASE/model.safetensors" -o "$DEST/model.safetensors"

echo "Done: $DEST"
ls -lh "$DEST"
