#!/usr/bin/env bash
# Shared environment for DeepSeek-V4.1-Flash-1214 on 2x RTX PRO 6000 Blackwell (sm_120)
export PROJ_ROOT="${PROJ_ROOT:-$HOME/dsv41-1214}"
export SCRATCH_ROOT="${SCRATCH_ROOT:-$PROJ_ROOT/tmp}"
export RUNTIME_DIR="${RUNTIME_DIR:-$PROJ_ROOT/runtime}"
export ROOTFS="${ROOTFS:-$RUNTIME_DIR/rootfs}"
export DRV="${DRV:-$RUNTIME_DIR/nvidia-driver}"
export SRC="${SRC:-$RUNTIME_DIR/src}"
export RECIPE="${RECIPE:-$PROJ_ROOT/work/recipe}"
export CACHE_DIR="${CACHE_DIR:-$RUNTIME_DIR/cache}"
export LOGS="${LOGS:-$PROJ_ROOT/work/logs}"

export VLLM_IMAGE="${VLLM_IMAGE:-vllm/vllm-openai@sha256:8896fd7b29fc4ee7ce839f146cb4757984c476ec79d0234ffa8c995dee6e339a}"
export DIFFBOT_1214_REF="${DIFFBOT_1214_REF:-f39eeeba84861e62350d19ed7f9152e7db93fd4a}"
export OFFICIAL_1214_REF="${OFFICIAL_1214_REF:-1589ebaad349c28fa53ee02584ff0b48c1728522}"
export VLLM_EXL3_REF="${VLLM_EXL3_REF:-d3cfd394920360d69f820d2dc96f8292a9e10283}"
export EXLLAMAV3_REF="${EXLLAMAV3_REF:-5be886578ec80324c2c715269387be2058724b6e}"
export SFXNZ_REF="${SFXNZ_REF:-460ac89c7df1eea4db8a731f1feb807f1584f359}"
export CRANE_VERSION="${CRANE_VERSION:-v0.22.1}"

mkdir -p "$RUNTIME_DIR" "$SRC" "$CACHE_DIR" "$LOGS" "$SCRATCH_ROOT" 2>/dev/null || true
