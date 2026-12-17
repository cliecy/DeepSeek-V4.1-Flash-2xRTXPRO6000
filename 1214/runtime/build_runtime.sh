#!/usr/bin/env bash
# Rootless build of the sm_120 vLLM + vllm-exl3 + ExLlamaV3 + all 8 custom kernels + cpuexp
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"
chmod +x "$SCRIPT_DIR/ctr.sh"

JOBS="${MAX_JOBS:-16}"
VP=/usr/local/lib/python3.12/dist-packages
CRANE="${CRANE:-$(command -v crane || echo "$RUNTIME_DIR/bin/crane")}"

step_fetch() {
  mkdir -p "$RUNTIME_DIR/bin" "$SRC"
  if [[ ! -x "$CRANE" ]]; then
    curl -sL "https://github.com/google/go-containerregistry/releases/download/$CRANE_VERSION/go-containerregistry_Linux_x86_64.tar.gz" \
      | tar -xz -C "$RUNTIME_DIR/bin" crane
    CRANE="$RUNTIME_DIR/bin/crane"
  fi
  if [[ ! -d "$RECIPE/serve" ]]; then
    mkdir -p "$(dirname "$RECIPE")"
    cp -a "$PROJ_ROOT/upstream-diffbot-1214/recipe" "$RECIPE"
  fi
  if [[ ! -f "$ROOTFS/.export-done" ]]; then
    echo "[fetch] Exporting $VLLM_IMAGE to $ROOTFS ..."
    mkdir -p "$ROOTFS"
    "$CRANE" export --platform linux/amd64 "$VLLM_IMAGE" - \
      | tar -x --no-same-owner --no-same-permissions -C "$ROOTFS" --exclude='dev/*'
    touch "$ROOTFS/.export-done"
  fi
  # Fix sitecustomize symlink for bwrap bind-mount
  S="$ROOTFS/usr/lib/python3.12/sitecustomize.py"
  if [[ -L "$S" || ! -e "$S" ]]; then
    rm -f "$S"
    cp "$ROOTFS/etc/python3.12/sitecustomize.py" "$S"
  fi
  mkdir -p "$ROOTFS/usr/local/nvidia/lib64" "$ROOTFS/usr/local/nvidia/bin" \
           "$ROOTFS/opt/recipe" "$ROOTFS/root/.cache" "$ROOTFS/out" \
           "$ROOTFS/cpuexp" "$ROOTFS/n197hook" "$ROOTFS/k"
  touch "$ROOTFS/usr/local/nvidia/bin/nvidia-smi"
  touch "$ROOTFS$VP/zz_n197.pth"

  clone_ref() {
    local url="$1" dir="$2" ref="$3"
    if [[ ! -d "$dir/.git" ]]; then
      git clone -q "$url" "$dir"
    fi
    git -C "$dir" checkout -q "$ref"
  }
  clone_ref https://github.com/sfxnz/DeepSeek-V4.1-Flash-EXL3-vLLM-2x-DGX-Spark "$SRC/sfxnz-recipe" "$SFXNZ_REF"
  clone_ref https://github.com/vcruz305/vllm-exl3.git "$SRC/vllm-exl3" "$VLLM_EXL3_REF"
  clone_ref https://github.com/turboderp-org/exllamav3.git "$SRC/exllamav3" "$EXLLAMAV3_REF"
  # Copy sfxnz-recipe into recipe/third_party for quantize_mtp_exl3.py
  mkdir -p "$RECIPE/third_party"
  [[ -d "$RECIPE/third_party/sfxnz-recipe" ]] || cp -a "$SRC/sfxnz-recipe" "$RECIPE/third_party/sfxnz-recipe"
  echo "[fetch] Done."
}

run_ctr() {
  nice -n 10 "$SCRIPT_DIR/ctr.sh" \
    -r "$RECIPE/patches:/mnt/patches" \
    -r "$SRC/sfxnz-recipe/docker/patch:/mnt/patch" \
    -r "$SRC/vllm-exl3:/mnt/vllm-exl3" \
    -r "$SRC/exllamav3:/mnt/exllamav3" \
    -b "$RECIPE/kernels:/k" \
    -e "MAX_JOBS=$JOBS" \
    -e "TORCH_CUDA_ARCH_LIST=12.0a" \
    -e "VLLM_NO_USAGE_STATS=1" \
    -e "DO_NOT_TRACK=1" \
    -- bash -c "set -euxo pipefail; $1"
}

step_apt() {
  if [[ -f "$ROOTFS/.step-apt-done" ]]; then echo "[apt] already done"; return; fi
  run_ctr '
    rm -rf /opt/dsv41-patch && cp -r /mnt/patch /opt/dsv41-patch
    apt-get -o APT::Sandbox::User=root update
    apt-get -o APT::Sandbox::User=root install -y --no-install-recommends git patch libcusparse-dev-13-0 libcusolver-dev-13-0 clang-18
    clang++-18 --version | head -1
    rm -rf /var/lib/apt/lists/*
  '
  touch "$ROOTFS/.step-apt-done"
}

step_vllm() {
  if [[ -f "$ROOTFS/.step-vllm-done" ]]; then echo "[vllm] already done"; return; fi
  run_ctr "
    cd $VP
    for p in sm120-fixes v41-engram-post-lifetime pr59585-dsml-finite-args pr61039-length-aware-candidate-blocks \
        pr61142-dsml-drifted-openers pr60792-v41-image-order pr62196-v41-1017-encoder v41-replay-final-window \
        v41-encoder-api v41-parser-strict-dsml v41-indexer-chunked-decode v41-namespaces-thinking; do
      patch -p1 --forward --no-backup-if-mismatch < /mnt/patches/vllm/\$p.diff
    done
    # Also apply 1214 grounding token fix directly so encoder matches 1214 everywhere
    cp /mnt/patches/vllm/deepseek_v41_encoding.py $VP/vllm/tokenizers/deepseek_v41_encoding.py
    find $VP/vllm -name __pycache__ -prune -exec rm -rf {} +
    python3 -c 'import vllm.models.deepseek_v41.decoder_replay_layers, vllm.models.deepseek_v41.attention, vllm.models.deepseek_v41.common.engram, vllm.models.deepseek_v41.nvidia.model, vllm.models.deepseek_v41.nvidia.flashinfer_sparse, vllm.models.deepseek_v41.nvidia.model_state, vllm.parser.deepseek_v4, vllm.parser.deepseek_v41, vllm.renderers.deepseek_v4, vllm.tokenizers.deepseek_v41, vllm.tokenizers.deepseek_v41_encoding, vllm.model_executor.layers.sparse_attn_indexer, vllm.tool_parsers.utils, vllm.entrypoints.openai.chat_completion.protocol; print(\"vllm 1214 patches ok\")'
  "
  touch "$ROOTFS/.step-vllm-done"
}

step_plugin() {
  if [[ -f "$ROOTFS/.step-plugin-done" ]]; then echo "[plugin] already done"; return; fi
  run_ctr '
    rm -rf /opt/vllm-exl3 && cp -r /mnt/vllm-exl3 /opt/vllm-exl3 && cd /opt/vllm-exl3
    patch -p1 --forward --no-backup-if-mismatch < /mnt/patches/vllm-exl3/exl3-sm120.patch
    python3 /opt/dsv41-patch/fix_vllm_exl3_setup.py /opt/vllm-exl3/setup.py
    VLLM_EXL3_NO_CUDA=1 python3 -m pip install --no-build-isolation --no-deps /opt/vllm-exl3
    python3 -c "import vllm_exl3; print(\"vllm_exl3 ok\")"
    rm -rf /opt/vllm-exl3
  '
  touch "$ROOTFS/.step-plugin-done"
}

step_exllamav3() {
  if [[ -f "$ROOTFS/.step-exllamav3-done" ]]; then echo "[exllamav3] already done"; return; fi
  run_ctr '
    rm -rf /opt/exllamav3 && cp -r /mnt/exllamav3 /opt/exllamav3
    python3 -m pip install --no-build-isolation --no-deps /opt/exllamav3
    python3 -c "import torch, exllamav3, exllamav3_ext; assert hasattr(exllamav3_ext, \"exl3_moe\"); print(\"exllamav3 ok\")"
    rm -rf /opt/exllamav3
  '
  touch "$ROOTFS/.step-exllamav3-done"
}

step_kernels() {
  mkdir -p "$RECIPE/kernels/build/sparse_mla_epilogue/src"
  nice -n 10 "$SCRIPT_DIR/ctr.sh" \
    -b "$RECIPE/kernels:/k" \
    -b "$RECIPE/kernels/build/sparse_mla_epilogue/src:/out" \
    -w /k \
    -e "MAX_JOBS=$JOBS" \
    -e "TORCH_CUDA_ARCH_LIST=12.0a" \
    -e "VLLM_NO_USAGE_STATS=1" \
    -e "DO_NOT_TRACK=1" \
    -- bash -c 'set -euxo pipefail
      python3 build_xmoe.py xmoe xmoe
      python3 build_xmoe.py xmoe_bulk xmoe_bulk -DN40_COMPUTE_THREADS=256 -DN40_CTA_MULT=1 -DN40_PRODUCER_WARPS=1
      python3 build_xmoe_do.py
      python3 build_xmoe_do_i8.py
      python3 build_fp8ar.py
      python3 build_rowtopk.py
      python3 build_sparse_mla_epilogue.py
      python3 build_mxfp8_pingpong.py
    '
  touch "$ROOTFS/.step-kernels-done"
}

step_cpuexp() {
  mkdir -p "$RECIPE/cpuexp/build"
  nice -n 10 "$SCRIPT_DIR/ctr.sh" \
    -b "$RECIPE/cpuexp:/cpuexp" \
    -w /cpuexp \
    -e "VLLM_NO_USAGE_STATS=1" \
    -e "DO_NOT_TRACK=1" \
    -- bash /cpuexp/build_inner.sh
  bash "$RECIPE/cpuexp/check_host.sh" || true
  touch "$ROOTFS/.step-cpuexp-done"
}

for s in ${@:-fetch apt vllm plugin exllamav3 kernels cpuexp}; do
  echo "================ STEP: $s ================"
  "step_$s"
done
echo "build_runtime.sh: ALL DONE!"
