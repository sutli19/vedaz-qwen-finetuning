#!/usr/bin/env bash
###############################################################################
# deployment/vllm/serve.sh
#
# Manual / foreground launcher for the Vedaz merged model on vLLM.
#
# This script is meant for interactive use: local smoke-testing, debugging
# a bad launch, or watching logs live in a terminal before handing things
# off to systemd (see deployment/systemd/vedaz.service, which calls
# deployment/vllm/start_vllm.sh -- the non-interactive counterpart of this
# script).
#
# Requirements assumed:
#   - Ubuntu 22.04, NVIDIA driver + CUDA installed and working (`nvidia-smi`)
#   - A Python venv/conda env with vLLM (latest stable) installed and
#     activated, OR run this from inside the Docker image built from
#     deployment/vllm/Dockerfile.
#   - MODEL_PATH points at a *merged* model directory, i.e. the output of:
#       python inference.py --base_model <base> --adapter_dir <adapter> \
#           --merge_and_save <MODEL_PATH>
#     vLLM does not need PEFT/adapter files -- merge first.
#
# USAGE
#   ./serve.sh                     # use defaults / env vars below
#   MODEL_PATH=/models/qwen2.5-7b-merged TP_SIZE=2 ./serve.sh
###############################################################################
set -euo pipefail

# --------------------------------------------------------------------------
# Configuration (override any of these via environment variables)
# --------------------------------------------------------------------------

# Path to the merged Qwen model directory (see header comment above).
MODEL_PATH="${MODEL_PATH:-/opt/vedaz/models/qwen2.5-7b-merged}"

# Name exposed in the OpenAI-compatible API responses (model="...").
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-vedaz-astrologer}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

# --- Tensor parallel size -------------------------------------------------
# Set this to the number of GPUs you want a single model replica sharded
# across. Must evenly divide the model's attention head count.
#   TP_SIZE=1  -> single GPU (e.g. one A100-80GB / H100-80GB, 7B-8B model)
#   TP_SIZE=2  -> two GPUs, e.g. 2x L40S (48GB) or 2x A100-40GB for 7B-8B
#   TP_SIZE=4  -> four GPUs, e.g. 4x A100-40GB / 4x L40S for larger batch
#                 sizes or longer max-model-len headroom
# Examples for this project's models:
#   Qwen2.5-3B-Instruct / Qwen3-4B  -> TP_SIZE=1 comfortably fits 1x 24GB GPU
#   Qwen2.5-7B-Instruct / Qwen3-8B  -> TP_SIZE=1 on a 40-80GB GPU,
#                                      TP_SIZE=2 on 2x 16-24GB GPUs
TP_SIZE="${TP_SIZE:-1}"

# Fraction of each GPU's memory vLLM is allowed to reserve for weights +
# KV cache. 0.90 is a safe default that leaves headroom for CUDA context /
# other processes; raise toward 0.95 on dedicated inference boxes.
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"

# Max context length (prompt + generation) vLLM will serve. Keep aligned
# with training's max_seq_length (2048) unless you've since validated the
# base model's native context window and want more headroom for long
# multi-turn chats.
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"

# Compute dtype. bf16 matches how the model was trained/merged.
DTYPE="${DTYPE:-bfloat16}"

# Max number of sequences batched together per forward pass. Lower this
# on smaller GPUs if you hit OOM under concurrent load.
MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"

# Optional bearer token required by clients (Authorization: Bearer <key>).
# Leave empty to disable API-key auth (fine behind a trusted internal
# nginx proxy that adds its own auth layer).
VLLM_API_KEY="${VLLM_API_KEY:-}"

# Where to write logs when running this script directly (systemd/journald
# handles logging separately for start_vllm.sh).
LOG_DIR="${LOG_DIR:-/var/log/vedaz}"
LOG_FILE="${LOG_DIR}/vllm_serve_$(date +%Y%m%d_%H%M%S).log"

# --------------------------------------------------------------------------
# Sanity checks
# --------------------------------------------------------------------------
if ! command -v vllm >/dev/null 2>&1; then
    echo "[ERROR] 'vllm' CLI not found on PATH. Activate the environment "
    echo "        that has vLLM installed (pip install vllm) and re-run." >&2
    exit 1
fi

if [ ! -d "${MODEL_PATH}" ]; then
    echo "[ERROR] MODEL_PATH does not exist: ${MODEL_PATH}" >&2
    echo "        Merge your LoRA adapter into a standalone model first:" >&2
    echo "        python inference.py --base_model <base> --adapter_dir <adapter> --merge_and_save ${MODEL_PATH}" >&2
    exit 1
fi

if command -v nvidia-smi >/dev/null 2>&1; then
    echo "[INFO] GPU(s) visible to this process:"
    nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
else
    echo "[WARN] nvidia-smi not found -- continuing, but this likely means "
    echo "       no NVIDIA driver is visible in this environment." >&2
fi

mkdir -p "${LOG_DIR}"

# --------------------------------------------------------------------------
# Build the vLLM command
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

echo "[INFO] Serving model:        ${MODEL_PATH}"
echo "[INFO] Served model name:    ${SERVED_MODEL_NAME}"
echo "[INFO] Listening on:         ${HOST}:${PORT}"
echo "[INFO] Tensor parallel size: ${TP_SIZE}"
echo "[INFO] Max model len:        ${MAX_MODEL_LEN}"
echo "[INFO] Logging to:           ${LOG_FILE}"
echo "[INFO] Command: ${CMD[*]}"
echo

# tee so you see live output in the terminal AND keep a log file
exec "${CMD[@]}" 2>&1 | tee -a "${LOG_FILE}"