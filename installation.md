# Installation Guide — Qwen3-TTS Voice Clone on RunPod Serverless (vLLM-Omni)

Everything you need to install, across all environments, with versions and the
**one critical gotcha** (never `pip install vllm` on a GPU-less machine — it pulls a
CPU-only PyTorch build that fails on the GPU; vLLM must come from the CUDA base image).

---

## 0. The three environments

| # | Environment | Where it runs | What you install there |
|---|-------------|---------------|------------------------|
| **A** | **Local client** | your Windows machine | Python + `requests`, ffmpeg, Docker, git |
| **B** | **Worker image** | the RunPod GPU worker | base image (vLLM+CUDA) + vllm-omni + runpod + requests (via Dockerfile) |
| **C** | **Model download** | a temporary RunPod pod | `huggingface_hub` (the `hf` CLI) |

---

## A. Local machine (your laptop)

### A.1 Prerequisites (one-time)
| Tool | Version (used here) | Install (Windows) |
|------|--------------------|-------------------|
| **Python** | 3.10+ (you have 3.13) | https://python.org or `winget install Python.Python.3.12` |
| **Docker Desktop** | 29.x | https://www.docker.com/products/docker-desktop |
| **Git** | 2.5x | `winget install Git.Git` |
| **ffmpeg** | any recent | `winget install Gyan.FFmpeg` (or `choco install ffmpeg`) |

Accounts: a **Docker Hub** account (`amrit2026`) and a **RunPod** account with credits.

### A.2 Python packages for the client
From the project folder:
```powershell
cd "C:\Users\amrita.mandal\Downloads\Qwen3-TTS Voice Clone"
pip install -r requirements.txt
```
That installs **`requests`** — the only third-party package the client scripts
(`test_client.py`, `test_matrix.py`, `measure.py`) need. Everything else they use is
Python stdlib (`base64`, `json`, `argparse`, `asyncio`, `mimetypes`, `os`, `sys`, `time`).

### A.3 Verify local setup
```powershell
python --version
docker --version
git --version
ffmpeg -version
python -c "import requests; print('requests', requests.__version__)"
```

---

## B. Worker / Docker image (installed automatically by the Dockerfile)

You do **not** hand-install these — `docker build` does. Listed here so you know what's inside.

### B.1 Base image (provides vLLM + correct CUDA PyTorch)
```dockerfile
FROM vllm/vllm-openai:v0.22.0
```
- Ships **vLLM 0.22.0** and **PyTorch built for CUDA** (verified: `torch 2.11.0+cu130`).
- ⚠️ **Never** add `pip install vllm` — on a GPU-less build host it installs `torch+cpu`,
  which fails at runtime with `libcudart.so... cannot open shared object file`.

### B.2 Packages added on top (in the Dockerfile)
| Package | Install line in Dockerfile | Purpose |
|---------|---------------------------|---------|
| **vllm-omni** | `pip install "git+https://github.com/vllm-project/vllm-omni.git"` | omni-modal support (TTS); git main is aligned to vLLM 0.22.0 |
| **runpod** (>=1.6.0) | `pip install "runpod>=1.6.0"` | RunPod Serverless SDK (`runpod.serverless.start`) |
| **requests** | `pip install requests` | handler proxies jobs to the local vLLM-Omni server |

> The concurrent handler (`handler_concurrent.py`) needs **no extra package** — it uses
> `asyncio.to_thread` + `requests`.

### B.3 System packages (apt, in the Dockerfile)
```dockerfile
apt-get install -y git curl jq ffmpeg libsndfile1
```
- `ffmpeg` + `libsndfile1`: audio decode/encode inside the worker
- `git`: needed by `--trust-remote-code` model code
- `curl`, `jq`: utilities

### B.4 Build & push the image
```powershell
cd "C:\Users\amrita.mandal\Downloads\Qwen3-TTS Voice Clone"
docker login -u amrit2026                                   # paste your PAT when prompted
docker build --platform linux/amd64 -t amrit2026/qwen3-tts-runpod:latest .
docker push amrit2026/qwen3-tts-runpod:latest
```
(For the concurrency variant, see `CONCURRENCY_SETUP.md` — same steps, tag `:concurrent`.)

### B.5 Verify the image is correct (CUDA, not CPU)
```powershell
docker run --rm amrit2026/qwen3-tts-runpod:latest python3 -c "import torch, vllm, vllm_omni; print(torch.__version__, torch.version.cuda, vllm.__version__)"
# expect e.g.:  2.11.0+cu130 13.0 0.22.0   <-- torch.version.cuda must NOT be None
```
(`libcuda.so.1 ... cannot open` printed here is normal when running without `--gpus` on a
GPU-less machine; what matters is the `+cuXXX` torch build.)

---

## C. Model download (once, on a temporary RunPod pod)

Run on a cheap pod that has the network volume mounted at `/runpod-volume`:
```bash
export HF_HOME=/runpod-volume/hf
mkdir -p "$HF_HOME"
pip install -U huggingface_hub          # provides the `hf` CLI
hf download Qwen/Qwen3-TTS-12Hz-1.7B-Base
du -sh /runpod-volume/hf && ls /runpod-volume/hf/hub   # expect ~4.3 GB + the model folder
```
- **`huggingface_hub`** is the only package needed here.
- Use **`hf download`** — the old `huggingface-cli download` is deprecated and no longer works.
- `hf-xet` (bundled with huggingface_hub) handles fast transfers automatically.

---

## D. Version reference (what this project was validated with)

| Component | Version |
|-----------|---------|
| Base image | `vllm/vllm-openai:v0.22.0` |
| vLLM | 0.22.0 |
| PyTorch | 2.11.0 **+cu130** (CUDA 13.0) |
| vllm-omni | git `main` (reports `0.1.dev1+…`; the version-string warning is cosmetic) |
| Python (image) | 3.12 |
| runpod SDK | 1.9.x (>=1.6.0) |
| requests | >=2.31 |
| huggingface_hub | latest (provides `hf`) |
| Model | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (~4.3 GB) |
| Final image size | ~36 GB |

---

## E. Quick install checklist

```
[ ] Local: pip install -r requirements.txt        (requests)
[ ] Local: ffmpeg / docker / git present
[ ] Image: docker build + push  (vLLM from base image, vllm-omni from git, runpod, requests)
[ ] Image: verify torch.version.cuda is NOT None
[ ] Model: on pod -> pip install -U huggingface_hub ; hf download <model> to /runpod-volume/hf
[ ] Endpoint: image attached + network volume (US-CA-2) + env vars
```

> Golden rule: **vLLM + PyTorch come from the CUDA base image only.** vllm-omni from git,
> runpod + requests via pip, huggingface_hub on the pod, requests locally. Nothing else required.
