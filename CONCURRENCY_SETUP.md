# Enabling In-Worker Concurrency / Batching (higher throughput per GPU)

By default each RunPod worker processes **one** TTS job at a time, so vLLM's batching
engine has nothing to batch — you scale only by adding workers. This guide switches on
**in-worker concurrency** so a single worker handles several requests at once and vLLM
**batches them on the GPU**, raising throughput per worker and lowering cost per request.

Files involved:
- `handler_concurrent.py` — async handler + `concurrency_modifier` (already created)
- `Dockerfile` — one line changes to ship the concurrent handler
- Endpoint env vars — `CONCURRENCY` + `VLLM_EXTRA_ARGS`

---

## 1. How it works (two dials that must agree)

```
                 CONCURRENCY (RunPod)                 --max-num-seqs (vLLM)
client ──jobs──▶ worker accepts N jobs at once ──▶ vLLM batches N sequences on the GPU
                 (handler_concurrent.py)            (continuous batching)
```

- **`CONCURRENCY`** (RunPod handler): how many jobs one worker pulls from the queue simultaneously.
- **`--max-num-seqs`** (vLLM engine): how many sequences vLLM batches on the GPU at once.
- **Keep them equal** (e.g. both 4). If `CONCURRENCY` > `--max-num-seqs`, the extra jobs
  just queue inside vLLM (still fine, only `max-num-seqs` run truly in parallel).

---

## 2. Build the concurrent image

Edit **one line** in `Dockerfile` — change the handler that gets copied in:

```dockerfile
# from:
COPY handler.py /app/handler.py
# to:
COPY handler_concurrent.py /app/handler.py
```

(No new pip dependency is needed — the handler uses `asyncio.to_thread` + the `requests`
that's already in the image.)

Then build and push under a **new tag** (so you can roll back to the simple one):

```powershell
cd "C:\Users\amrita.mandal\Downloads\Qwen3-TTS Voice Clone"
docker build --platform linux/amd64 -t amrit2026/qwen3-tts-runpod:concurrent .
docker push amrit2026/qwen3-tts-runpod:concurrent
```

---

## 3. Deploy / update the endpoint

On your endpoint (or a new one), set:
- **Container image:** `amrit2026/qwen3-tts-runpod:concurrent`
- **Environment variables:**
  | Name | Value |
  |------|-------|
  | `CONCURRENCY` | `4` |
  | `VLLM_EXTRA_ARGS` | `--max-num-seqs 4 --max-model-len 4096 --gpu-memory-utilization 0.92` |
- Keep the **network volume** attached and the data center the same (US-CA-2).

Save → the worker restarts and now accepts 4 concurrent jobs, batched on one GPU.

> The vLLM-Omni server only loads once per worker; all concurrent jobs share it.

---

## 4. ⭐ What if I use a 16 GB GPU?

16 GB is perfectly usable for batching this 1.7B TTS model — **because TTS sequences are
short** (audio codes at 12 Hz; even ~60 s of speech ≈ ~720 codes, far smaller than a 32k
chat context). The trick is to cap the KV-cache size so several sequences fit.

**Rough VRAM budget on 16 GB** (at `--gpu-memory-utilization 0.92` ≈ 14.7 GB usable):
- Model weights (1.7B, bf16): ~3.4 GB
- Code2Wav stage + activations: ~1–2 GB
- Remaining ~9–10 GB → KV cache shared across concurrent sequences

So a batch of **4–8** is realistic on 16 GB.

### Recommended starting settings (16 GB)
| Env var | Value |
|---------|-------|
| `CONCURRENCY` | `4` |
| `VLLM_EXTRA_ARGS` | `--max-num-seqs 4 --max-model-len 4096 --gpu-memory-utilization 0.92` |

### Tuning ladder (16 GB)
1. Start at `4 / 4` (above). Confirm it serves without errors.
2. If stable and you want more throughput → try `CONCURRENCY=6`, `--max-num-seqs 6`.
3. Push to `8 / 8` only if VRAM allows (watch logs).
4. **If you see OOM / `CUDA out of memory` / worker crashes:**
   - Lower `--max-num-seqs` (e.g. 6 → 4 → 3), and set `CONCURRENCY` to match, **or**
   - Lower `--max-model-len` (4096 → 2048) to shrink each sequence's KV cache, **or**
   - Lower `--gpu-memory-utilization` (0.92 → 0.88) if other allocations collide.
5. For comfortably larger batches (12–16), use a **20–24 GB** GPU instead — same image,
   just bump `--max-num-seqs` and `CONCURRENCY`.

### What to expect on 16 GB
- **Short texts** (a few seconds of audio): biggest win — batching can roughly **2–3×**
  per-worker throughput, because the GPU was underused per single request.
- **Long texts** (~48 s like the legal scripts): smaller win (~**1.3–2×**), because one long
  request already keeps the GPU fairly busy.
- Per-request *latency* may rise slightly under a full batch (requests share the GPU), but
  *throughput per dollar* improves. Measure both for your text length.

---

## 5. Verify batching actually helps

Send several requests **at the same time** and compare throughput vs the single-job image.

```python
# quick concurrent load test (run from the project folder, .env loaded)
import os, time, base64, threading, requests
API=os.environ["RUNPOD_API_KEY"]; EP=os.environ["RUNPOD_ENDPOINT_ID"]
BASE=f"https://api.runpod.ai/v2/{EP}"; H={"Authorization":f"Bearer {API}","Content-Type":"application/json"}
ref="data:audio/wav;base64,"+base64.b64encode(open("reference_mickey.wav","rb").read()).decode()
job={"input":{"input":"Hello, this is a concurrency test for Astra.","task_type":"Base",
     "ref_audio":ref,"ref_text":"Hello John, this is Mickey from Astra ...","response_format":"wav"}}

def one():
    jid=requests.post(f"{BASE}/run",headers=H,json=job).json()["id"]
    while True:
        s=requests.get(f"{BASE}/status/{jid}",headers=H).json()
        if s["status"] in ("COMPLETED","FAILED"): return s["status"], s.get("executionTime")
        time.sleep(1)

N=8; t=time.time(); res=[None]*N
ths=[threading.Thread(target=lambda i: res.__setitem__(i, one())) for i in range(N)]
[x.start() for x in ths]; [x.join() for x in ths]
print(f"{N} concurrent jobs finished in {time.time()-t:.1f}s -> {res}")
```

- Fire `N=8` concurrent jobs. With `CONCURRENCY=4`, two waves of 4 batch on one worker.
- Compare total wall-time vs the same N against the `:latest` (single-job) image.
- Watch RunPod **Metrics**: a concurrent worker shows `running` handling multiple jobs.

---

## 6. Cost intuition

Batching lets one GPU-second serve multiple requests, so **cost per request drops** when
batches are full. Example: if a worker that cost the same per second now finishes 2× the
requests, your effective **$/request roughly halves** — at the price of slightly higher
per-request latency under load. Tune `--max-num-seqs`/`CONCURRENCY` to the sweet spot for
your traffic and GPU.

---

## 7. Rollback (instant)

Point the endpoint's **Container image** back to `amrit2026/qwen3-tts-runpod:latest`
(the one-job handler) and remove `CONCURRENCY`. No volume or data changes.

---

## 8. Cheat-sheet

```
Both dials together:   CONCURRENCY == --max-num-seqs
16 GB start:           CONCURRENCY=4   VLLM_EXTRA_ARGS="--max-num-seqs 4 --max-model-len 4096 --gpu-memory-utilization 0.92"
16 GB push:            6/6 then 8/8 (watch VRAM)
OOM fix:               lower --max-num-seqs, or --max-model-len 2048, or --gpu-memory-utilization 0.88
Bigger batches (12-16): use a 20-24 GB GPU, same image
Throughput win:        ~2-3x short texts, ~1.3-2x long texts (measure!)
Rollback:              switch image back to :latest
```
