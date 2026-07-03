#!/usr/bin/env bash
###############################################################################
# deployment/vllm/start_vllm.sh
#
# Non-interactive vLLM launcher intended to be run BY SYSTEMD
# (see deployment/systemd/vedaz.service), not directly by a human.
#
# Differences from deployment/vllm/serve.sh:
#   - No `tee`/terminal-friendly output: stdout/stderr are left as plain
#     streams so journald (via systemd) captures them cleanly.
#   - Reads configuration from an env file (/etc/vedaz/vllm.env by default)
#     instead of relying on a human exporting vars in a shell session.
#   - Uses `exec` for every replaced process so systemd's PID tracking,
#     restart policy, and `systemctl stop` (SIGTERM -> graceful shutdown)
#     work correctly -- there is exactly one live process image, this one.
#   - Fails loudly and immediately (set -euo pipefail) so systemd's
#     Restart=on-failure policy can kick in rather than the unit silently
#     "succeeding" after a misconfiguration.
#
# This script does NOT merge the LoRA adapter for you. Run once, ahead of
# deployment:
#   python inference.py --base_model <base> --adapter_dir <adapter> \
#       --merge_and_save /opt/vedaz/models/<name>-merged
###############################################################################
set -euo pipefail

# --------------------------------------------------------------------------
# Load environment overrides, if present. This is the primary way to
# configure this script in production -- edit /etc/vedaz/vllm.env instead
# of this file, so upgrades to this script don't clobber your config.
# --------------------------------------------------------------------------
ENV_FILE="${VEDAZ_ENV_FILE:-/etc/vedaz/vllm.env}"
if [ -f "${ENV_FILE}" ]; then
    echo "[INFO] Loading environment from ${ENV_FILE}"
    # shellcheck disable=SC1090
    set -a
    source "${ENV_FILE}"
    set +a
else
    echo "[WARN] Env file ${ENV_FILE} not found -- using script defaults / "
    echo "       whatever the caller (systemd unit) has already exported."
fi

# --------------------------------------------------------------------------
# Configuration (env-file values above win; these are the fallback defaults)
# --------------------------------------------------------------------------
MODEL_PATH="${MODEL_PATH:-/opt/vedaz/models/qwen2.5-7b-merged}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-vedaz-astrologer}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

# See deployment/vllm/serve.sh for full tensor-parallel-size guidance:
#   TP_SIZE=1 -> single GPU (3B/4B always; 7B/8B on a 40-80GB GPU)
#   TP_SIZE=2 -> two GPUs (7B/8B split across 2x 16-24GB GPUs)
#   TP_SIZE=4 -> four GPUs (headroom for larger batches / longer context)
TP_SIZE="${TP_SIZE:-1}"

GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
DTYPE="${DTYPE:-bfloat16}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"
VLLM_API_KEY="${VLLM_API_KEY:-}"

# Which physical GPUs this instance is allowed to use. Set to e.g. "0,1"
# in the env file when running multiple vLLM instances on one box (one
# per model / one per GPU pair). Leave unset to use all visible GPUs.
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    export CUDA_VISIBLE_DEVICES
    echo "[INFO] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
fi

# --------------------------------------------------------------------------
# Sanity checks -- fail fast with a clear message rather than letting
# systemd loop on a cryptic vLLM stack trace.
# --------------------------------------------------------------------------
if ! command -v vllm >/dev/null 2>&1; then
    echo "[FATAL] 'vllm' CLI not found on PATH. Check that the systemd unit's "
    echo "        User/WorkingDirectory/Environment activate the correct " >&2
    echo "        venv (see deployment/systemd/vedaz.service)." >&2
    exit 1
fi

if [ ! -d "${MODEL_PATH}" ]; then
    echo "[FATAL] MODEL_PATH does not exist: ${MODEL_PATH}" >&2
    echo "        Merge the LoRA adapter into a standalone model first (see" >&2
    echo "        inference.py --merge_and_save) and update ${ENV_FILE}." >&2
    exit 1
fi

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader \
        | while IFS= read -r line; do echo "[INFO] GPU: ${line}"; done
else
    echo "[WARN] nvidia-smi not found -- no NVIDIA driver visible."
fi

# --------------------------------------------------------------------------
# Build and exec the vLLM command. `exec` is important: it replaces this
# shell's PID with vLLM's, so systemd tracks/kills/restarts the actual
# server process rather than a wrapper shell.
# --------------------------------------------------------------------------
CMD=(
    vllm serve "${MODEL_PATH}"
    --served-model-name "${SERVED_MODEL_NAME}"
    --host "${HOST}"
    --port "${PORT}"
    --tensor-parallel-size "${TP_SIZE}"
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
    --max-model-len "${MAX_MODEL_LEN}"
    --max-num-seqs "${MAX_NUM_SEQS}"
    --dtype "${DTYPE}"
    --enable-prefix-caching
    --disable-log-requests
)

if [ -n "${VLLM_API_KEY}" ]; then
    CMD+=(--api-key "${VLLM_API_KEY}")
fi

echo "[INFO] Starting vLLM OpenAI-compatible server"
echo "[INFO]   model:       ${MODEL_PATH}"
echo "[INFO]   served as:   ${SERVED_MODEL_NAME}"
echo "[INFO]   listening:   ${HOST}:${PORT}"
echo "[INFO]   TP size:     ${TP_SIZE}"
echo "[INFO]   max-model-len: ${MAX_MODEL_LEN}"
echo "[INFO] Command: ${CMD[*]}"

exec "${CMD[@]}"