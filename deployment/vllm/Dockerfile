# deployment/vllm/Dockerfile
#
# Ubuntu 22.04 + CUDA runtime image that installs vLLM (latest stable) and
# serves a merged Qwen2.5 / Qwen3 Vedaz model via an OpenAI-compatible
# endpoint on port 8000.
#
# The image does NOT bake in model weights -- mount your merged model
# directory (the output of `inference.py --merge_and_save ...`) as a
# volume at runtime. This keeps the image small and lets you swap models
# (3B/7B, Qwen2.5/Qwen3) without rebuilding.
#
# BUILD
#   docker build -t vedaz-vllm:latest -f deployment/vllm/Dockerfile .
#
# RUN (single GPU)
#   docker run -d --name vedaz-vllm \
#       --gpus '"device=0"' \
#       -p 8000:8000 \
#       -v /opt/vedaz/models/qwen2.5-7b-merged:/opt/vedaz/models/qwen2.5-7b-merged:ro \
#       -v /var/log/vedaz:/var/log/vedaz \
#       -e MODEL_PATH=/opt/vedaz/models/qwen2.5-7b-merged \
#       -e TP_SIZE=1 \
#       vedaz-vllm:latest
#
# RUN (2-GPU tensor parallel)
#   docker run -d --name vedaz-vllm \
#       --gpus '"device=0,1"' \
#       -p 8000:8000 \
#       -v /opt/vedaz/models/qwen2.5-7b-merged:/opt/vedaz/models/qwen2.5-7b-merged:ro \
#       -e MODEL_PATH=/opt/vedaz/models/qwen2.5-7b-merged \
#       -e TP_SIZE=2 \
#       vedaz-vllm:latest
#
# Requires the NVIDIA Container Toolkit (nvidia-docker2) on the host so
# `--gpus` is available to the Docker daemon.

# --- Base image -------------------------------------------------------------
# CUDA 12.1 runtime (not "devel" -- vLLM ships prebuilt CUDA kernels, so we
# don't need the full toolkit/compiler, which keeps the image much smaller).
# Matches the CUDA band vLLM's published wheels target as of this writing;
# check https://docs.vllm.ai for the currently recommended CUDA version and
# bump the tag below if it has moved on.
FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# --- OS packages -------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 \
        python3.10-venv \
        python3-pip \
        git \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1

# --- Python environment -------------------------------------------------------
RUN python3 -m pip install --upgrade pip

# Install vLLM (latest stable from PyPI). Pin a floor version so a
# `docker build` today doesn't silently jump onto a breaking major release
# tomorrow; bump deliberately after testing.
RUN python3 -m pip install "vllm>=0.6.0"

# --- App files -----------------------------------------------------------
WORKDIR /opt/vedaz
RUN mkdir -p /var/log/vedaz /opt/vedaz/models

COPY deployment/vllm/start_vllm.sh /opt/vedaz/start_vllm.sh
COPY deployment/vllm/serve.sh      /opt/vedaz/serve.sh
RUN chmod +x /opt/vedaz/start_vllm.sh /opt/vedaz/serve.sh

# --- Runtime configuration defaults (override with `docker run -e ...`) -----
ENV MODEL_PATH=/opt/vedaz/models/qwen2.5-7b-merged \
    SERVED_MODEL_NAME=vedaz-astrologer \
    HOST=0.0.0.0 \
    PORT=8000 \
    TP_SIZE=1 \
    GPU_MEMORY_UTILIZATION=0.90 \
    MAX_MODEL_LEN=4096 \
    DTYPE=bfloat16 \
    MAX_NUM_SEQS=256 \
    VEDAZ_ENV_FILE=/etc/vedaz/vllm.env

EXPOSE 8000

# vLLM exposes a /health endpoint once the server is up; use it so
# `docker ps` / orchestrators (Swarm, k8s liveness/readiness probes) can
# detect a wedged or still-loading container.
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
    CMD curl -fs http://localhost:${PORT}/health || exit 1

# Run as non-root where possible. Model/log volumes must be writable by
# this UID when mounted (e.g. `chown -R 1000:1000 /opt/vedaz/models`).
RUN useradd -u 1000 -m vedaz && chown -R vedaz:vedaz /opt/vedaz /var/log/vedaz
USER vedaz

ENTRYPOINT ["/opt/vedaz/start_vllm.sh"]