# Qwen3-TTS Voice Clone — RunPod Serverless worker (vLLM-Omni, OpenAI-style API)
#
# Bases on the official vLLM image (vllm/vllm-openai:v0.22.0), which already ships
# the correct CUDA build of PyTorch + vLLM 0.22.0. We then install vLLM-Omni from
# source on top (matching the project's own docker/Dockerfile.cuda), which keeps
# vLLM and vLLM-Omni version-aligned. This avoids the CPU-torch fallback you get
# from building torch on a GPU-less machine.
FROM vllm/vllm-openai:v0.22.0

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

# git: needed by --trust-remote-code model code; ffmpeg/libsndfile: audio I/O.
RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl jq ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Install vLLM-Omni from source (main targets vLLM 0.22.0) + RunPod SDK + proxy deps.
# --no-deps-style conflicts are avoided because the base image already satisfies vLLM/torch.
RUN git clone --depth 1 https://github.com/vllm-project/vllm-omni.git /opt/vllm-omni \
    && cd /opt/vllm-omni \
    && pip install --no-cache-dir . \
    && pip install --no-cache-dir "runpod>=1.6.0" requests \
    && rm -rf /opt/vllm-omni/.git

# HF cache lives on the attached RunPod network volume so weights persist across
# cold starts and are shared by all workers.
ENV HF_HOME=/runpod-volume/hf \
    MODEL_NAME=Qwen/Qwen3-TTS-12Hz-1.7B-Base \
    VLLM_PORT=8091 \
    STARTUP_TIMEOUT=1800

WORKDIR /app
COPY handler.py /app/handler.py

# The vllm-openai base sets an ENTRYPOINT (the API server); clear it so our CMD runs.
ENTRYPOINT []
CMD ["python3", "-u", "handler.py"]
