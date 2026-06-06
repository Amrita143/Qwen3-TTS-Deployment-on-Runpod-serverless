#!/usr/bin/env bash
# Run this ONCE on a temporary RunPod Pod that has the network volume mounted
# at /runpod-volume, to pre-download the Qwen3-TTS weights onto the volume.
# After this completes you can terminate the Pod; the serverless endpoint will
# reuse the cached weights (no re-download on cold start).
set -euo pipefail

export HF_HOME=/runpod-volume/hf
mkdir -p "$HF_HOME"

# Newer huggingface_hub ships the `hf` CLI; `huggingface-cli` is deprecated and
# no longer works. `hf-xet` (already bundled) handles fast transfers.
pip install -U huggingface_hub

MODEL="${MODEL_NAME:-Qwen/Qwen3-TTS-12Hz-1.7B-Base}"
echo "Downloading $MODEL into $HF_HOME ..."
hf download "$MODEL"

echo "Done. Volume contents:"
du -sh "$HF_HOME"
