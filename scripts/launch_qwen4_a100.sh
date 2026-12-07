#!/usr/bin/env bash
# Cloud High-VRAM A100 / H100 Launcher for `Qwen4-35B-A3B` Director & Semantic Video QA Service.
# Co-resides safely alongside ComfyUI (`MiniMax-H3-Ref2VA` ~24 GB VRAM) by auto-detecting GPU VRAM:
#   - >= 70 GB VRAM (A100-80GB / H100): runs `vllm serve Qwen/Qwen4-35B-A3B-FP8` capped at 42% VRAM
#     with the 20.5B PLE N-gram table offloaded to the VM's 167 GB host RAM.
#   - 38..69 GB VRAM (A100-40GB + 89 GB host RAM): runs `llama-server` with `unsloth/Qwen4-35B-A3B-GGUF`
#     (`Q4_K_M` + vision `mmproj`) using `--mmap` so the 20.5B PLE lookup table lives in host RAM while
#     active 3B MoE layers occupy <= 11.5 GB VRAM alongside ComfyUI!

set -euo pipefail

HOST="${QWEN4_HOST:-127.0.0.1}"
PORT="${QWEN4_PORT:-18895}"
MODE="${1:-auto}"  # auto | vllm-fp8 | llama-gguf

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "[ERROR] launch_qwen4_a100.sh is intended for Linux CUDA cloud GPUs (A100/H100)." >&2
  exit 1
fi

VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
echo "[Qwen4-Director] Detected GPU VRAM: ${VRAM_MIB} MiB"

if [[ "${MODE}" == "auto" ]]; then
  if (( VRAM_MIB >= 70000 )); then
    MODE="vllm-fp8"
  else
    MODE="llama-gguf"
  fi
fi

echo "[Qwen4-Director] Selected co-residency serving mode: ${MODE} on http://${HOST}:${PORT}/v1"

if [[ "${MODE}" == "vllm-fp8" ]]; then
  MODEL_ID="${HYDRA_DIRECTOR_VLM_MODEL:-Qwen/Qwen4-35B-A3B-FP8}"
  exec python3 -m vllm.entrypoints.openai.api_server \
    --model "${MODEL_ID}" \
    --served-model-name "${MODEL_ID}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --trust-remote-code \
    --gpu-memory-utilization "${QWEN4_GPU_MEM_UTIL:-0.42}" \
    --cpu-offload-gb "${QWEN4_PLE_CPU_OFFLOAD_GB:-22}" \
    --max-model-len "${QWEN4_MAX_LEN:-32768}" \
    --enable-prefix-caching
elif [[ "${MODE}" == "llama-gguf" ]]; then
  GGUF_DIR="${QWEN4_GGUF_DIR:-/content/models/qwen4_35b_a3b_gguf}"
  mkdir -p "${GGUF_DIR}"
  GGUF_REPO="${QWEN4_GGUF_REPO:-unsloth/Qwen4-35B-A3B-GGUF}"
  GGUF_FILE="${QWEN4_GGUF_FILE:-Qwen4-35B-A3B-Q4_K_M.gguf}"
  MMPROJ_FILE="${QWEN4_MMPROJ_FILE:-mmproj-F16.gguf}"

  if [[ ! -s "${GGUF_DIR}/${GGUF_FILE}" ]]; then
    echo "[Qwen4-Director] Pulling ${GGUF_REPO}/${GGUF_FILE} + ${MMPROJ_FILE} ..."
    huggingface-cli download "${GGUF_REPO}" "${GGUF_FILE}" "${MMPROJ_FILE}" --local-dir "${GGUF_DIR}"
  fi

  exec llama-server \
    --model "${GGUF_DIR}/${GGUF_FILE}" \
    --mmproj "${GGUF_DIR}/${MMPROJ_FILE}" \
    --alias "Qwen/Qwen4-35B-A3B-FP8" \
    --host "${HOST}" \
    --port "${PORT}" \
    --ctx-size "${QWEN4_MAX_LEN:-32768}" \
    --n-gpu-layers "${QWEN4_NGL:-99}" \
    --mmap \
    --flash-attn
else
  echo "[ERROR] Unknown mode '${MODE}'. Expected auto | vllm-fp8 | llama-gguf." >&2
  exit 1
fi
