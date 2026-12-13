#!/usr/bin/env bash
# Turnkey A100 Colab Bootstrap for Bilibili IndexTTS-2 Dramatic Acting Server (Option A).
#
# Runs standalone (`HYDRA_SKIP_QWEN_VD=1`, ~4GB VRAM) using our locked character voiceprints
# (`assets/voices/*_ref.wav`) + IndexTTS-2 disentangled 8-dim `emo_vector` & `emo_audio_prompt`!
#
# Usage on Colab A100:
#   bash scripts/setup_indextts2_a100.sh
#
# Optional env vars:
#   INDEXTTS_ROOT=/content/index-tts
#   HYDRA_EMO_REFS_DIR=/content/hydra-studio/assets/emo_refs
#   PORT=18890

set -euo pipefail

INDEXTTS_ROOT="${INDEXTTS_ROOT:-/content/index-tts}"
CKPT_DIR="${INDEXTTS_ROOT}/checkpoints"
PORT="${PORT:-18890}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "[IndexTTS-2 Setup] Repo: ${REPO_ROOT} | IndexTTS dir: ${INDEXTTS_ROOT}"

if [[ ! -d "${INDEXTTS_ROOT}" ]]; then
  git clone --depth 1 https://github.com/index-tts/index-tts.git "${INDEXTTS_ROOT}"
fi

# Install lightweight runtime deps into current Python / uv env
if command -v uv >/dev/null 2>&1; then
  (cd "${INDEXTTS_ROOT}" && uv pip install --system -e . fastapi uvicorn soundfile huggingface_hub)
else
  pip install -q -e "${INDEXTTS_ROOT}" fastapi uvicorn soundfile huggingface_hub
fi

if [[ ! -f "${CKPT_DIR}/config.yaml" ]]; then
  echo "[IndexTTS-2 Setup] Downloading IndexTeam/IndexTTS-2 checkpoints to ${CKPT_DIR} ..."
  python3 - <<PY
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="IndexTeam/IndexTTS-2",
    local_dir="${CKPT_DIR}",
    local_dir_use_symlinks=False,
)
print("Download complete.")
PY
fi

export PYTHONPATH="${INDEXTTS_ROOT}:${PYTHONPATH:-}"
export HYDRA_INDEXTTS2_DIR="${CKPT_DIR}"
export HYDRA_SKIP_QWEN_VD="${HYDRA_SKIP_QWEN_VD:-1}"
export HYDRA_EMO_REFS_DIR="${HYDRA_EMO_REFS_DIR:-${REPO_ROOT}/assets/emo_refs}"

echo "[IndexTTS-2 Setup] Launching Hydra Dramatic Acting Server on 0.0.0.0:${PORT} ..."
exec python3 "${REPO_ROOT}/scripts/dramatic_tts_server.py" \
  --engine cuda \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --cache-dir "${REPO_ROOT}/assets/dramatic_tts_cache"
