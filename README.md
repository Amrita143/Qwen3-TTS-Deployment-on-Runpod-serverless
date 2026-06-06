# Qwen3-TTS Voice Clone on RunPod Serverless (vLLM-Omni, OpenAI-style API)

Deploy the open-source **Qwen/Qwen3-TTS-12Hz-1.7B-Base** voice-cloning model on
**RunPod Serverless**, served by **vLLM-Omni**'s OpenAI-compatible
`/v1/audio/speech` API, wrapped in a RunPod worker.

- **Model:** `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (Apache-2.0, voice cloning via `ref_audio` + `ref_text`)
- **Engine:** vLLM-Omni (`vllm serve … --omni`), exposes `POST /v1/audio/speech`
- **Hosting:** RunPod Serverless custom worker (`handler.py` proxies jobs to the local vLLM-Omni server)
- **Weights delivery:** RunPod **Network Volume** (downloaded once, reused across cold starts)
- **Registry:** Docker Hub `amrit2026/qwen3-tts-runpod`

---

## Architecture

```
client ──POST /v2/{ENDPOINT_ID}/runsync──▶ RunPod Serverless
                                              │  event["input"] = {input, ref_audio, ...}
                                              ▼
                                          handler.py
                                              │  POST http://127.0.0.1:8091/v1/audio/speech
                                              ▼
                                   vLLM-Omni (vllm serve --omni)  ◀── weights from /runpod-volume/hf
                                              │  returns WAV bytes
                                              ▼
                                   handler returns { audio_base64 }
```

The genuine OpenAI-style TTS API (`/v1/audio/speech` with `input`, `voice`,
`task_type`, `ref_audio`, `ref_text`, `response_format`, `speed`,
`instructions`, `language`) runs *inside* the worker; RunPod's job interface
(`/run`, `/runsync`) is the outer transport.

---

## Files

| File | Purpose |
|------|---------|
| `Dockerfile` | CUDA 12.4 image: uv + Python 3.12 + vLLM 0.22.0 + vLLM-Omni + RunPod SDK |
| `handler.py` | Boots `vllm serve --omni`, proxies each job to `/v1/audio/speech` |
| `populate_volume.sh` | Run once on a temp Pod to cache weights onto the network volume |
| `test_client.py` | Local client to call the deployed endpoint (incl. voice cloning) |
| `.dockerignore` | Keeps the build context lean |

---

## Step 1 — Build & push the image

> The build downloads PyTorch + vLLM CUDA wheels (multi-GB) and produces a
> ~10 GB image. No GPU is required to *build*. Use `linux/amd64` (RunPod runs x86).

```powershell
# From this folder:
cd "C:\Users\amrita.mandal\Downloads\Qwen3-TTS Voice Clone"

# Log in (paste your Docker Hub PAT when prompted — do NOT hardcode it)
docker login -u amrit2026

# Build for the RunPod (x86_64) architecture
docker build --platform linux/amd64 -t amrit2026/qwen3-tts-runpod:latest .

# Push
docker push amrit2026/qwen3-tts-runpod:latest
```

## Step 2 — Create a Network Volume (RunPod console)

1. RunPod console → **Storage** → **Network Volumes** → **New Volume**.
2. Pick a **data center** that has the GPU you want (e.g. a region with L4 / L40S / A5000).
3. Size: **30 GB** is plenty for the 1.7B model + HF cache. Name it e.g. `qwen3-tts-vol`.
   *(The endpoint must be created in the **same data center** as the volume.)*

## Step 3 — Pre-populate the volume with the model weights

Cheapest path: launch a temporary **CPU/GPU Pod** with the volume attached, then download.

1. RunPod console → **Pods** → **Deploy** → choose a cheap pod, and under
   **Network Volume** attach `qwen3-tts-vol` (it mounts at `/runpod-volume`).
2. Open the pod's web terminal and run:

   ```bash
   export MODEL_NAME=Qwen/Qwen3-TTS-12Hz-1.7B-Base
   export HF_HOME=/runpod-volume/hf
   mkdir -p "$HF_HOME"
   pip install -U huggingface_hub          # provides the `hf` CLI
   hf download "$MODEL_NAME"                # `huggingface-cli` is deprecated/non-functional
   du -sh "$HF_HOME"
   ls "$HF_HOME/hub"                        # expect: models--Qwen--Qwen3-TTS-12Hz-1.7B-Base
   ```

   (This is exactly what `populate_volume.sh` does.)
3. **Terminate the pod** when the download finishes. The weights persist on the volume.

## Step 4 — Create the Serverless endpoint

1. RunPod console → **Serverless** → **New Endpoint**.
2. **Container image:** `amrit2026/qwen3-tts-runpod:latest`
3. **GPU:** 16–24 GB class is comfortable (e.g. **L4 24GB**, **A5000 24GB**, or **L40S**).
   The 1.7B model needs ~8 GB VRAM; pick ≥16 GB for headroom.
4. **Network Volume:** attach `qwen3-tts-vol` (mounts at `/runpod-volume`).
5. **Workers:** Min 0 (scale-to-zero) / Max as you like. Set **Idle timeout** ~30–60s.
6. **Container start / request timeouts:** raise the **execution timeout** (e.g. 600s)
   to absorb the first cold start while the model loads.
7. *(Optional)* **Environment variables** (defaults already baked into the image):
   - `MODEL_NAME=Qwen/Qwen3-TTS-12Hz-1.7B-Base`
   - `HF_HOME=/runpod-volume/hf`
   - `VLLM_EXTRA_ARGS=--gpu-memory-utilization 0.9 --max-model-len 4096` (tune as needed)
8. Create the endpoint and copy the **Endpoint ID**.

## Step 5 — Call it

```powershell
$env:RUNPOD_API_KEY = "your_runpod_api_key"          # RunPod console → Settings → API Keys
$env:RUNPOD_ENDPOINT_ID = "your_endpoint_id"

# Plain TTS
python test_client.py --text "Hello from Qwen3-TTS on RunPod!" --out hello.wav

# Voice cloning from a reference URL
python test_client.py `
  --text "This sentence is spoken in the cloned voice." `
  --task-type Base `
  --ref-audio "https://your-bucket/reference.wav" `
  --ref-text "Exact transcript of the reference audio." `
  --out cloned.wav

# Voice cloning from a LOCAL reference file (auto base64)
python test_client.py `
  --text "Cloned from my local sample." `
  --task-type Base `
  --ref-file ".\my_reference.wav" `
  --ref-text "Exact transcript of my_reference.wav" `
  --out cloned_local.wav
```

### Raw HTTP (no client script)

```bash
curl -X POST https://api.runpod.ai/v2/$RUNPOD_ENDPOINT_ID/runsync \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "input": {
      "input": "This is a cloned voice.",
      "task_type": "Base",
      "ref_audio": "https://your-bucket/reference.wav",
      "ref_text": "Exact transcript of the reference audio.",
      "response_format": "wav"
    }
  }'
# -> {"output": {"audio_base64": "...", "response_format": "wav", ...}}
```

---

## Voice-cloning request fields

| Field | Notes |
|-------|-------|
| `input` | **Required.** Text to speak. |
| `task_type` | `Base` for cloning (auto-set when `ref_audio` is provided). |
| `ref_audio` | Reference clip: **URL**, **base64**, or container file path. Use a clean 10–20s single-speaker clip. |
| `ref_text` | Exact transcript of `ref_audio` (improves clone fidelity). |
| `response_format` | `wav` (default), `mp3`, `flac`, `opus`, `aac`, `pcm`. |
| `language` | `Auto` (default) or `English`, `Chinese`, … (10 languages). |
| `speed` | 0.25–4.0 (default 1.0). |
| `instructions` | Style/emotion directives. |

> RunPod `/runsync` payloads have a size limit (~10–20 MB). For large reference
> clips, host them and pass a **URL** in `ref_audio` rather than base64.

---

## Cost / scaling notes

- **Scale to zero** (Min workers = 0) so you only pay while synthesizing.
- **Cold start** = container pull + `vllm serve` load (~30–90s once weights are
  on the volume; longer the very first time / if weights aren't cached).
- For lower cold-start latency keep **Min workers = 1** (always-warm, costs more).
- 0.6B Base is a cheaper alternative if quality allows (set `MODEL_NAME` + repopulate volume).

## Troubleshooting

- **Worker stuck "IN_PROGRESS" for minutes on first call:** cold start loading the
  model. Raise execution timeout; confirm the volume actually has `…/hf/hub/models--Qwen--Qwen3-TTS-12Hz-1.7B-Base`.
- **`vLLM-Omni server exited early`** in logs: usually OOM (pick a bigger GPU) or a
  bad `VLLM_EXTRA_ARGS`. Check the worker logs in the RunPod console.
- **Image won't run / arch error:** rebuild with `--platform linux/amd64`.
- **Audio quality poor on clone:** use a cleaner, single-speaker 10–20s reference and an accurate `ref_text`.

## Sources

- Qwen3-TTS (Apache-2.0): https://github.com/QwenLM/Qwen3-TTS · https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base
- vLLM-Omni: https://github.com/vllm-project/vllm-omni · https://docs.vllm.ai/projects/vllm-omni/en/latest/serving/speech_api/
- vLLM-Omni install: https://docs.vllm.ai/projects/vllm-omni/en/latest/getting_started/installation/gpu/
- RunPod custom worker: https://docs.runpod.io/serverless/workers/custom-worker
