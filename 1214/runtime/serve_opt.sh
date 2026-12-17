#!/usr/bin/env bash
# Upgraded rootless (bubblewrap) serving script for DeepSeek-V4.1-Flash-1214 on 2x RTX PRO 6000 Blackwell (sm_120).
# Key improvements over stock diffbot serve.sh:
#   1. Decouples all pure-GPU & memory speedups (GPU_SPEEDUPS=3: xmoe_bulk, sparse_mla_epilogue, mxfp8_pingpong,
#      EXL3_N108=19, dense_table_v3, DSpark N219, compact 2.81 GiB 1M KV N197_F=3, exact Engram -41 GiB RAM)
#      from CPU_EXPERTS=1, so GPU-only hosts (e.g. 9950X / standard workstations) get the full +18% boost & RAM savings.
#   2. Enables EXL3_HOST_THP=1 (2 MiB HugePages) & native PCIe P2P (NCCL_P2P_DISABLE=0) by default.
#   3. Supports single-stream & high-concurrency presets (PRESET=balanced|latency|throughput|kl),
#      All-VRAM mixed-bit mode (EXL3_COLD_ON_GPU=1 / PLAN=none.json), and separate DRAFT_PACK for fast startup.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

REPO="${REPO:-$RECIPE}"
CTR="${CTR:-$SCRIPT_DIR/ctr.sh}"
PACK="$(readlink -f "${PACK:?set PACK=/path/to/model}")"
API_KEY="${API_KEY-dsv41-local-test}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
SERVED="${SERVED:-deepseek/DeepSeek-V4.1-Flash-1214-EXL3}"
WARM_HOST=$([[ $HOST == 0.0.0.0 ]] && echo 127.0.0.1 || echo "$HOST")

# Presets for single-stream vs concurrency optimization
PRESET="${PRESET:-balanced}"
case "$PRESET" in
  balanced)
    MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
    MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
    MAX_BATCHED="${MAX_BATCHED:-16384}"
    SPEC="${SPEC:-dspark}"
    SPEC_K="${SPEC_K:-5}"
    KV_MEM_DEFAULT="3020405760"   # 2.81 GiB compact KV = 1.07M tokens
    ;;
  latency)
    MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
    MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"
    MAX_BATCHED="${MAX_BATCHED:-16384}"
    SPEC="${SPEC:-dspark}"
    SPEC_K="${SPEC_K:-5}"
    KV_MEM_DEFAULT="3020405760"
    ;;
  throughput)
    MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
    MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
    MAX_BATCHED="${MAX_BATCHED:-16384}"
    SPEC="${SPEC:-dspark}"
    SPEC_K="${SPEC_K:-3}"
    KV_MEM_DEFAULT="4563402752"   # 4.25 GiB compact KV = ~1.6M tokens pool for high concurrency
    ;;
  kl)
    MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
    MAX_NUM_SEQS="${MAX_NUM_SEQS:-2}"
    MAX_BATCHED="${MAX_BATCHED:-8192}"
    SPEC="${SPEC:-none}"
    SPEC_K="${SPEC_K:-0}"
    KV_MEM_DEFAULT="1073741824"
    WARMUP="${WARMUP:-0}"
    EXTRA_ARGS="${EXTRA_ARGS:-} --max-logprobs 512 --no-enable-prefix-caching"
    ;;
  *)
    echo "Unknown PRESET=$PRESET (use balanced|latency|throughput|kl)" >&2; exit 2 ;;
esac

GPU_SPEEDUPS="${GPU_SPEEDUPS:-3}"
CPU_EXPERTS="${CPU_EXPERTS:-0}"
CPU_EXPERTS_PREFILL="${CPU_EXPERTS_PREFILL:-1}"
ENGRAM_INT4="${ENGRAM_INT4:-1}"
VISION="${VISION:-1}"
THINKING="${THINKING:-default}"
UTIL="${UTIL:-0.94}"
EAGER="${EAGER:-0}"
CG_REPLAY="${CG_REPLAY:-false}"
WARMUP="${WARMUP:-1}"
FI_ARCH="${FI_ARCH:-12.0f}"
NO_CUSTOM_AR="${NO_CUSTOM_AR:-1}"
LINEAR_BACKEND="${LINEAR_BACKEND:-marlin}"
EXL3_DO="${EXL3_DO:-1}"
DO_INT8="${DO_INT8:-1}"
DS41_FP8AR="${DS41_FP8AR:-1}"
DS41_ROWTOPK="${DS41_ROWTOPK:-1}"
PLAN="${PLAN:-plan-1214-agent30-c512.json}"
HOST_CACHE="${HOST_CACHE:-512}"
DRAFT_PACK="${DRAFT_PACK:-}"
COLD_PACK="${EXL3_HOST_COLD_PACK:-}"
COLD_ON_GPU="${EXL3_COLD_ON_GPU:-0}"

KV_SET="${KV_MEM:+1}"
if (( GPU_SPEEDUPS >= 3 )); then
  KV_MEM="${KV_MEM:-$KV_MEM_DEFAULT}"
else
  KV_MEM="${KV_MEM:-4563402752}"
fi

DO_MOD="${EXL3_DO_MOD:-$([[ $DO_INT8 == 1 ]] && echo xmoe_do_i8 || echo xmoe_do)}"
XMOE_SET="${XMOE_EXT+1}"
XMOE_EXT="${XMOE_EXT:-xmoe}"

# Resolve PLAN path (absolute or relative to $REPO/plans)
if [[ "$PLAN" == "none" || "$PLAN" == "none.json" ]]; then
  PLAN_HOST="$REPO/plans/none.json"
  PLAN_CTR="/opt/recipe/plans/none.json"
  HOST_CACHE="${HOST_CACHE_OVERRIDE:-0}"
elif [[ -f "$PLAN" ]]; then
  PLAN_HOST="$(readlink -f "$PLAN")"
  PLAN_CTR="$PLAN_HOST"
else
  PLAN_HOST="$REPO/plans/$PLAN"
  PLAN_CTR="/opt/recipe/plans/$PLAN"
fi
[[ -f "$PLAN_HOST" ]] || { echo "Missing plan: $PLAN_HOST" >&2; exit 1; }

VP=/usr/local/lib/python3.12/dist-packages
DS="$VP/vllm/v1/worker/gpu/spec_decode/dspark"
FI="$VP/flashinfer_jit_cache/providers/sm120f/jit_cache"

BINDS=(
  -r "$PACK:$PACK"
  -b "$CACHE_DIR:/root/.cache"
  -r "$REPO:/opt/recipe"
  -r "$REPO/patches/vllm/sitecustomize.py:/usr/lib/python3.12/sitecustomize.py"
  -r "$REPO/patches/vllm/deepseek_v41_encoding.py:$VP/vllm/tokenizers/deepseek_v41_encoding.py"
)
[[ "$PLAN_CTR" == "$PLAN_HOST" ]] && BINDS+=(-r "$PLAN_HOST:$PLAN_HOST")
if [[ -n "$DRAFT_PACK" ]]; then
  DRAFT_PACK="$(readlink -f "$DRAFT_PACK")"
  BINDS+=(-r "$DRAFT_PACK:$DRAFT_PACK")
fi
if [[ -n "$COLD_PACK" ]]; then
  COLD_PACK="$(readlink -f "$COLD_PACK")"
  BINDS+=(-r "$COLD_PACK:$COLD_PACK")
  export EXL3_HOST_COLD_PACK="$COLD_PACK"
fi

# Decoupled pure-GPU & memory speedups (independent of CPU_EXPERTS!)
if (( GPU_SPEEDUPS >= 1 )); then
  export DS41_MXFP8_TACTIC="${DS41_MXFP8_TACTIC:-*=4}"
  BINDS+=(
    -r "$REPO/patches/vllm/decoder_replay_layers_skip.py:$VP/vllm/models/deepseek_v41/decoder_replay_layers.py"
    -r "$REPO/patches/vllm/model_state_skip.py:$VP/vllm/models/deepseek_v41/nvidia/model_state.py"
    -r "$REPO/patches/vllm/deepseek_v41_memo.py:$VP/vllm/tokenizers/deepseek_v41.py"
  )
fi
if (( GPU_SPEEDUPS >= 2 )); then
  export EXL3_DO_MIN_TOKENS="${EXL3_DO_MIN_TOKENS:-128}"
  export EXL3_FAT_SKIP_DEAD="${EXL3_FAT_SKIP_DEAD:-1}"
  export DS41_WKV_REPLICATE="${DS41_WKV_REPLICATE:-1}"
  export DS41_WKV_MIN_ROWS="${DS41_WKV_MIN_ROWS:-1024}"
  export DS41_MHC_OVERLAP="${DS41_MHC_OVERLAP:-3}"
  export DS41_ACTQ_STRIDED="${DS41_ACTQ_STRIDED:-1}"
  [[ -n "$XMOE_SET" ]] || XMOE_EXT=xmoe_bulk
  EXL3_SPEEDUPS_PY="exl3_cpu_speedups.py"
  (( GPU_SPEEDUPS >= 3 )) && EXL3_SPEEDUPS_PY="exl3_cpu_speedups3.py"
  BINDS+=(-r "$REPO/patches/vllm-exl3/$EXL3_SPEEDUPS_PY:$VP/vllm_exl3/exl3.py")
fi
if (( GPU_SPEEDUPS >= 3 )); then
  export DS41_SPARSE_MLA_EPILOGUE="${DS41_SPARSE_MLA_EPILOGUE:-1}"
  export DS41_N154_FORMS="${DS41_N154_FORMS-pp}"
  export EXL3_N108="${EXL3_N108:-19}"
  export DS41_DENSE_TABLE="${DS41_DENSE_TABLE:-/opt/recipe/kernels/sm120_dense_table_v3.json}"
  export DS41_N219="${DS41_N219-forms}"
  export DS41_N219_FORMS="${DS41_N219_FORMS:-P,V,M}"
  export DS41_N197_F="${DS41_N197_F:-3}"
  export DS41_ENGRAM_EXACT="${DS41_ENGRAM_EXACT:-1}"
  # DS41_N216 (lossy draft dead-row skip) stays OFF by default unless caller opts in
  export DS41_N216="${DS41_N216-}"
  BINDS+=(
    -r "$REPO/patches/vllm/moe_runner_glue.py:$VP/vllm/model_executor/layers/fused_moe/runner/moe_runner.py"
    -r "$REPO/kernels/build/sparse_mla_epilogue/sparse_mla_sm120.so:$FI/sparse_mla_sm120/sparse_mla_sm120.so"
    -r "$REPO/patches/vllm/dspark/speculator.py:$DS/speculator.py"
    -r "$REPO/patches/vllm/dspark/n219_hooks.py:$DS/n219_hooks.py"
    -r "$REPO/patches/vllm/dspark/n219_kernels.py:$DS/n219_kernels.py"
    -r "$REPO/patches/vllm/dspark/n207_kernels.py:$DS/n207_kernels.py"
    -r "$REPO/patches/vllm/dspark/n216_hooks.py:$DS/n216_hooks.py"
    -r "$REPO/patches/vllm/kv_layout:/n197hook"
    -r "$REPO/patches/vllm/kv_layout/zz_n197.pth:$VP/zz_n197.pth"
    -r "$REPO/patches/vllm/sparse_attn_indexer_early_release.py:$VP/vllm/model_executor/layers/sparse_attn_indexer.py"
  )
fi

# Optional CPU host experts (independent A/B toggle!)
if [[ "$CPU_EXPERTS" == "1" ]]; then
  export EXL3_CPU_EXPERTS=1
  export EXL3_CPU_EXPERTS_LIB="${EXL3_CPU_EXPERTS_LIB:-/opt/recipe/cpuexp/build}"
  export EXL3_CPU_EXPERTS_ISOLATE="${EXL3_CPU_EXPERTS_ISOLATE:-1}"
  if [[ "$CPU_EXPERTS_PREFILL" == "1" ]]; then
    export EXL3_CPU_EXPERTS_PREFILL=1
    export EXL3_CPU_PF_STREAM_M="${EXL3_CPU_PF_STREAM_M:-16}"
    export EXL3_CPU_PF_TOP_SMALL="${EXL3_CPU_PF_TOP_SMALL:-10}"
    export EXL3_CPU_PF_TOP_SMALL_MIN="${EXL3_CPU_PF_TOP_SMALL_MIN:-257}"
    export EXL3_CPU_PF_TOP_SMALL_MAX="${EXL3_CPU_PF_TOP_SMALL_MAX:-4096}"
    export EXL3_CPU_PF_TOP_HI="${EXL3_CPU_PF_TOP_HI:-20}"
    export EXL3_CPU_PF_TOP_HI_MIN="${EXL3_CPU_PF_TOP_HI_MIN:-1025}"
  fi
fi

# Core runtime knobs
export EXL3_DO EXL3_DO_MOD="$DO_MOD"
export EXL3_HOST_EXPERTS="${EXL3_HOST_EXPERTS:-$PLAN_CTR}"
export EXL3_HOST_CACHE="${EXL3_HOST_CACHE:-$HOST_CACHE}"
export EXL3_HOST_CACHE_HOT="${EXL3_HOST_CACHE_HOT:-1}"
export EXL3_HOST_THP="${EXL3_HOST_THP:-1}"
export EXL3_COLD_ON_GPU="$COLD_ON_GPU"
export EXL3_HOST_OVERLAP_SMS="${EXL3_HOST_OVERLAP_SMS:-32}"
export EXL3_HOST_OVERLAP_SMS_PREFILL="${EXL3_HOST_OVERLAP_SMS_PREFILL:-64}"
export EXL3_HOST_OVERLAP_GROUP="${EXL3_HOST_OVERLAP_GROUP:-16}"
export EXL3_FAT_SLICE="${EXL3_FAT_SLICE:-0}"
export EXL3_LEAN_PREP="${EXL3_LEAN_PREP:-1}"
export EXL3_FUSED_PREP="${EXL3_FUSED_PREP:-1}"
export EXL3_PREP_IO="${EXL3_PREP_IO:-1}"

export DS41_MHC_SPLITS="${DS41_MHC_SPLITS:-80}"
export DS41_DENSE_GEMV="${DS41_DENSE_GEMV:-1}"
export DS41_ROUTER_SPLITK="${DS41_ROUTER_SPLITK:-1}"
export DS41_DENSE_ONE_COPY="${DS41_DENSE_ONE_COPY:-1}"
export DS41_DENSE_GEMV_MAX="${DS41_DENSE_GEMV_MAX:-64}"
export DS41_DENSE_MBLOCK="${DS41_DENSE_MBLOCK:-64}"
export DS41_DENSE_PY="${DS41_DENSE_PY:-/opt/recipe/kernels/sm120_dense2.py}"
export DS41_DENSE_TABLE="${DS41_DENSE_TABLE:-/opt/recipe/kernels/sm120_dense_table_v2.json}"
export DS41_WOA_FP8="${DS41_WOA_FP8:-1}"
export DS41_WOA_ACTQ="${DS41_WOA_ACTQ:-32}"
export DS41_WOA_ACTQ_TRITON="${DS41_WOA_ACTQ_TRITON:-1}"
export DS41_EMBED_HOST="${DS41_EMBED_HOST:-1}"
export DS41_INDEXER_BUF_MULT="${DS41_INDEXER_BUF_MULT:-8}"
export DS41_INDEXER_EXPAND_CAP="${DS41_INDEXER_EXPAND_CAP:-1}"
export DS41_ROPE_CAP="${DS41_ROPE_CAP:-1}"
export DS41_FP8_LMHEAD="${DS41_FP8_LMHEAD:-1}"
export DS41_FUSE_ROUTER="${DS41_FUSE_ROUTER:-1}"
export DS41_FUSE_HCPREP="${DS41_FUSE_HCPREP:-1}"
export DS41_FUSE_IDX="${DS41_FUSE_IDX:-1}"
export DS41_FUSE_OPROJ="${DS41_FUSE_OPROJ:-1}"
export DS41_CAR="${DS41_CAR:-1}"
export DS41_CAR_PCIE_IPC="${DS41_CAR_PCIE_IPC:-1}"
export DS41_FP8AR DS41_ROWTOPK
export DENSE_HYBRID_M="${DENSE_HYBRID_M:-128}"

export VLLM_DS41_REPLAY_FINAL_WINDOW="${VLLM_DS41_REPLAY_FINAL_WINDOW:-1}"
export VLLM_DS41_SEGMENT_ENCODE="${VLLM_DS41_SEGMENT_ENCODE:-1}"
export VLLM_DS41_EFFORT_ALIASES="${VLLM_DS41_EFFORT_ALIASES:-1}"
export VLLM_DS41_API_TOOLS="${VLLM_DS41_API_TOOLS:-1}"
export VLLM_DS41_API_SYSTEM="${VLLM_DS41_API_SYSTEM:-1}"
export VLLM_DS41_API_SYSTEM_CLEAN="${VLLM_DS41_API_SYSTEM_CLEAN:-1}"
export VLLM_DS41_DEVELOPER_AS_SYSTEM="${VLLM_DS41_DEVELOPER_AS_SYSTEM:-1}"
export VLLM_DS41_RESPONSE_FORMAT="${VLLM_DS41_RESPONSE_FORMAT:-1}"
export VLLM_DS41_TOOL_CHOICE_NONE="${VLLM_DS41_TOOL_CHOICE_NONE:-1}"
export VLLM_DS41_SYSTEM_TURN="${VLLM_DS41_SYSTEM_TURN:-1}"
export VLLM_DS41_DSML_STRICT="${VLLM_DS41_DSML_STRICT:-1}"
export VLLM_DS41_NAMESPACES="${VLLM_DS41_NAMESPACES:-1}"
export VLLM_DS41_THINKING_PRECEDENCE="${VLLM_DS41_THINKING_PRECEDENCE:-1}"

extra=()
if [[ -z "${CAPTURE_SIZES:-}" ]]; then
  cmax=$(( MAX_NUM_SEQS * (1 + $([[ $SPEC == dspark ]] && echo "$SPEC_K" || echo 0)) ))
  CAPTURE_SIZES=""
  for c in 1 2 4 6 8 12 16 24 32 48 64 96 128 192 256 384 512; do
    (( c < cmax )) && CAPTURE_SIZES+="$c "
  done
  CAPTURE_SIZES+="$cmax"
fi

if [[ "$EAGER" == "1" ]]; then
  extra+=(--enforce-eager)
else
  extra+=(--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","custom_ops":["all"],"cudagraph_decoder_replay":'"$CG_REPLAY"'}' --cudagraph-capture-sizes $CAPTURE_SIZES)
fi
[[ -n "${NO_CUSTOM_AR:-}" ]] && extra+=(--disable-custom-all-reduce)
[[ -n "${LINEAR_BACKEND:-}" ]] && extra+=(--linear-backend "$LINEAR_BACKEND")
[[ "$THINKING" == "off" ]] && extra+=(--default-chat-template-kwargs '{"thinking":false,"reasoning_effort":"low"}')
if [[ "$SPEC" == "dspark" ]]; then
  extra+=(--speculative-config '{"method":"dspark",'"${DRAFT_PACK:+\"model\":\"$DRAFT_PACK\",}"'"num_speculative_tokens":'"$SPEC_K"',"draft_sample_method":"probabilistic"}')
fi

PASS_ENV=()
while IFS= read -r line; do
  [[ -n "$line" ]] && PASS_ENV+=(-e "$line")
done < <(env | grep -E "^(VLLM_EXL3_[A-Z0-9_]+|EXL3_[A-Z0-9_]+|DS41_[A-Z0-9_]+|VLLM_DS41_[A-Z0-9_]+|XMOE_[A-Z_]+|NCCL_PROTO|NCCL_ALGO|DENSE_HYBRID_M)=")

PIN_ROUND_MB="${PIN_ROUND_MB:-1024}"
ALLOC_CONF="${NO_CUSTOM_AR:+expandable_segments:True,}pinned_max_round_threshold_mb:$PIN_ROUND_MB"

echo "[serve_opt] preset=$PRESET pack=$PACK plan=$PLAN_HOST host_cache=$EXL3_HOST_CACHE cold_on_gpu=$COLD_ON_GPU"
echo "[serve_opt] gpu_speedups=$GPU_SPEEDUPS cpu_experts=$CPU_EXPERTS xmoe=$XMOE_EXT do=$DO_MOD spec=$SPEC(k=$SPEC_K) max_seqs=$MAX_NUM_SEQS max_len=$MAX_MODEL_LEN kv_mem=$KV_MEM"

CMD=(
  "$CTR"
  "${BINDS[@]}"
  ${XMOE_EXT:+-e "XMOE_EXT=$XMOE_EXT"}
  -e "TORCH_CUDA_ARCH_LIST=12.0a"
  -e "FLASHINFER_CUDA_ARCH_LIST=$FI_ARCH"
  -e "FLASHINFER_DISABLE_VERSION_CHECK=1"
  -e "VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-7200}"
  -e "NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-0}"
  -e "PYTORCH_CUDA_ALLOC_CONF=$ALLOC_CONF"
  -e "VLLM_PLUGINS=vllm_exl3"
  -e "DSV41_ENGRAM_DISK=0"
  -e "DSV41_ENGRAM_INT4=$ENGRAM_INT4"
  -e "VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD=0"
  -e "VLLM_NO_USAGE_STATS=1"
  -e "DO_NOT_TRACK=1"
  -e "CUDA_CACHE_PATH=/root/.cache/nv"
  -e "XDG_CONFIG_HOME=/root/.cache/config"
  -e "NCCL_CUMEM_ENABLE=0"
  -e "NCCL_DEBUG=WARN"
  -e "TILELANG_CACHE_DIR=/root/.cache/tilelang"
  -e "TRITON_CACHE_DIR=/root/.cache/triton"
  ${CUDA_VISIBLE_DEVICES:+-e "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"}
  "${PASS_ENV[@]}"
  -- vllm serve "$PACK"
  --tensor-parallel-size "${TP:-2}" --host "$HOST" --port "$PORT" ${API_KEY:+--api-key "$API_KEY"}
  --max-model-len "$MAX_MODEL_LEN" --kv-cache-dtype fp8 --kv-cache-memory "$KV_MEM"
  --gpu-memory-utilization "$UTIL" --max-num-seqs "$MAX_NUM_SEQS" --max-num-batched-tokens "$MAX_BATCHED"
  --kernel-config '{"enable_flashinfer_autotune":false,"enable_jit_warmup":false}'
  --block-size 64 --quantization exl3 $([[ $VISION == 1 ]] || echo --language-model-only)
  --tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice
  --reasoning-parser deepseek_v41
  --served-model-name "$SERVED" --trust-remote-code "${extra[@]}" ${EXTRA_ARGS:-}
)

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf '%q ' "${CMD[@]}" | sed "s/--api-key [^ ]*/--api-key '***'/"; echo
  exit 0
fi

WPID=""
CPID=""
cleanup() {
  [[ -n "$WPID" ]] && kill "$WPID" 2>/dev/null || true
}
on_term() {
  cleanup
  [[ -n "$CPID" ]] && kill -TERM "$CPID" 2>/dev/null || true
  [[ -n "$CPID" ]] && wait "$CPID" 2>/dev/null || true
  exit 143
}
trap on_term INT TERM

if [[ "$WARMUP" == "1" ]]; then
  (
    AUTH_HDR=()
    [[ -n "$API_KEY" ]] && AUTH_HDR=(-H "Authorization: Bearer $API_KEY")
    t0=$(date +%s)
    until curl -sf -o /dev/null "${AUTH_HDR[@]}" "http://$WARM_HOST:$PORT/v1/models"; do
      sleep 3
      (( $(date +%s) - t0 > 7200 )) && exit 0
    done
    echo "[warmup] start"; w0=$(date +%s)
    req() {
      curl -s -o /dev/null "${AUTH_HDR[@]}" -H 'Content-Type: application/json' \
        "http://$WARM_HOST:$PORT/v1/completions" \
        -d "{\"model\":\"$SERVED\",\"prompt\":\"$(python3 -c "print(('warm up the kernels with some text. ' * $1).strip())")\",\"max_tokens\":$2,\"temperature\":0}"
    }
    req 400 24; req 1600 24
    for i in 1 2 3 4; do req 300 48 & done; wait
    req 12 64
    echo "[warmup] done in $(( $(date +%s) - w0 ))s"
    echo "[ready] http://$WARM_HOST:$PORT/v1 model=$SERVED"
  ) &
  WPID=$!
  "${CMD[@]}" &
  CPID=$!
  set +e
  wait "$CPID"
  rc=$?
  cleanup
  exit $rc
else
  exec "${CMD[@]}"
fi
