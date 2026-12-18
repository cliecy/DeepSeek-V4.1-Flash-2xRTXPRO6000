#!/usr/bin/env bash
# End-to-end reproducible builder for LM Studio-ready mainline GGUF quantizations of
# deepseek-ai/DeepSeek-V4.1-Flash-1214 (UD-IQ2_S + UD-IQ2_XS + mmproj-BF16 + dspark-Q8_0).
#
# Runs completely on CPU + RAM (no GPU required). Produces 100% stock mainline llama.cpp /
# LM Studio compatible GGUF files (native deepseek41 + automatic lazy CPU/mmap PLE Engram).
#
# Usage:
#   WORK_DIR=/fast/disk/dsv41-1214-gguf THREADS=32 bash 1214/gguf/build_1214_gguf.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${WORK_DIR:-$PWD/dsv41-1214-gguf-work}"
PYTHON="${PYTHON:-python3}"
THREADS="${THREADS:-$(nproc)}"
LLAMA_COMMIT="${LLAMA_COMMIT:-e13eac1}"
MODEL_REV="${MODEL_REV:-1589ebaad349c28fa53ee02584ff0b48c1728522}"

LLAMA="$WORK_DIR/llama.cpp"
BIN="$LLAMA/build/bin"
SRC="$WORK_DIR/official-1214"
BASE_GGUF="$WORK_DIR/base-bf16.gguf"
IMATRIX="$WORK_DIR/imatrix/imatrix_unsloth.gguf_file"
OUT="$WORK_DIR/release"
RECIPES="$WORK_DIR/recipes"

mkdir -p "$OUT/UD-IQ2_S" "$OUT/UD-IQ2_XS" "$WORK_DIR/imatrix" "$RECIPES"
log() { echo "[$(date -Is)] $*"; }

# 1. Clone mainline llama.cpp @ pinned commit, apply quantizer-only zero-dither patch, build CPU tools
if [[ ! -x "$BIN/llama-quantize" ]]; then
  log "=== Cloning ggml-org/llama.cpp @ $LLAMA_COMMIT and applying dither-zeros patch ==="
  if [[ ! -d "$LLAMA/.git" ]]; then
    git clone https://github.com/ggml-org/llama.cpp "$LLAMA"
  fi
  git -C "$LLAMA" fetch origin
  git -C "$LLAMA" checkout "$LLAMA_COMMIT"
  git -C "$LLAMA" apply --check "$SCRIPT_DIR/llama-quant-dither-zeros.patch" && \
    git -C "$LLAMA" apply "$SCRIPT_DIR/llama-quant-dither-zeros.patch"
  cmake -S "$LLAMA" -B "$LLAMA/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON
  cmake --build "$LLAMA/build" --target llama-quantize llama-gguf-split llama-cli llama-server -j "$THREADS"
fi

# 2. Generate Smart-YAQA sensitivity-guided tensor-type recipes (all 1,043 tensors audited)
"$PYTHON" "$SCRIPT_DIR/make_tensor_types.py" --out-dir "$RECIPES"

# 3. Fetch MIT-licensed 1214 calibration imatrix (590 entries / 792 chunks)
if [[ ! -f "$IMATRIX" ]]; then
  log "=== Downloading MIT calibration imatrix from unsloth/DeepSeek-V4.1-Flash-1214-GGUF ==="
  "$PYTHON" - "$WORK_DIR/imatrix" <<'PY'
import sys
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id="unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
    filename="imatrix_unsloth.gguf_file",
    local_dir=sys.argv[1],
)
PY
fi

# 4. Fetch official DeepSeek-V4.1-Flash-1214 safetensors (476 GB)
if [[ ! -f "$BASE_GGUF" ]]; then
  log "=== Downloading deepseek-ai/DeepSeek-V4.1-Flash-1214 @ $MODEL_REV ==="
  "$PYTHON" - "$SRC" "$MODEL_REV" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="deepseek-ai/DeepSeek-V4.1-Flash-1214",
    revision=sys.argv[2],
    local_dir=sys.argv[1],
    max_workers=8,
)
PY

  log "=== Converting mmproj-BF16.gguf, dspark-Q8_0.gguf, and lossless base-bf16.gguf ==="
  "$PYTHON" "$LLAMA/convert_hf_to_gguf.py" "$SRC" --mmproj --outtype bf16 --outfile "$OUT/mmproj-BF16.gguf"
  "$PYTHON" "$LLAMA/convert_hf_to_gguf.py" "$SRC" --dspark --outtype q8_0 --outfile "$OUT/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"
  "$PYTHON" "$LLAMA/convert_hf_to_gguf.py" "$SRC" --outtype bf16 --outfile "$BASE_GGUF"
  cp -a "$SRC/LICENSE" "$OUT/LICENSE-DeepSeek"
  [[ -f "$SRC/chat_template.jinja" ]] && cp -a "$SRC/chat_template.jinja" "$OUT/chat_template.jinja" || true
  rm -rf "$SRC"
fi

# 5. Quantize with LLAMA_QUANT_DITHER_ZEROS=1 and split with tiny metadata-only 00001 header shard
quant_profile() {
  local prof="$1"
  local base_q="$2"
  local recipe="$RECIPES/tensor_types_${prof}.txt"
  local single="$WORK_DIR/DeepSeek-V4.1-Flash-1214-${prof}.gguf"
  local out_dir="$OUT/$prof"
  local prefix="$out_dir/DeepSeek-V4.1-Flash-1214-${prof}"

  log "=== Quantizing $prof ($base_q, $THREADS threads, LLAMA_QUANT_DITHER_ZEROS=1) ==="
  rm -f "$single"
  # blk.*.attn_output_a.weight is quantized to Q8_0 (does not use imatrix) and has a different shape
  # in unsloth's imatrix export; exclude it cleanly while all 120/120 routed MoE tensors use imatrix.
  LLAMA_QUANT_DITHER_ZEROS=1 "$BIN/llama-quantize" \
    --allow-requantize --imatrix "$IMATRIX" \
    --exclude-weights attn_output_a.weight \
    --tensor-type-file "$recipe" \
    "$BASE_GGUF" "$single" "$base_q" "$THREADS"

  rm -f "$out_dir"/DeepSeek-V4.1-Flash-1214-*.gguf
  "$BIN/llama-gguf-split" --no-tensor-first-split --split-max-size 45G "$single" "$prefix"
  rm -f "$single"
}

quant_profile "UD-IQ2_XS" "IQ2_XS"
quant_profile "UD-IQ2_S" "IQ2_S"
rm -f "$BASE_GGUF"

# 6. Smoke-test both builds with stock mainline llama-cli (zero runtime patches)
for prof in UD-IQ2_XS UD-IQ2_S; do
  first_shard=$(ls "$OUT/$prof"/DeepSeek-V4.1-Flash-1214-"$prof"-00001-of-*.gguf | head -n 1)
  log "=== Verifying $prof ($first_shard) ==="
  "$BIN/llama-cli" -m "$first_shard" \
    -t "$THREADS" -c 4096 -n 96 --temp 0.0 --reasoning off --no-display-prompt --single-turn \
    -p "Compute 17 * 23 + 19, give the exact number, then explain in one Chinese sentence what MoE is."
done

cp -a "$SCRIPT_DIR/llama-quant-dither-zeros.patch" "$OUT/llama-quant-dither-zeros.patch"
cp -a "$IMATRIX" "$OUT/imatrix_1214.gguf"
(
  cd "$OUT"
  sha256sum mmproj-BF16.gguf dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf UD-IQ2_XS/*.gguf UD-IQ2_S/*.gguf > SHA256SUMS
)
log "=== Done! Ready-to-publish LM Studio GGUF directory: $OUT ==="
