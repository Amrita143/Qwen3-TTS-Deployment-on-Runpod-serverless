# Qwen3-TTS Voice Clone on RunPod Serverless — API & Scaling Guide

A practical reference for **calling** the endpoint and for **estimating + sizing**
everything (GPU, workers, network volume, cost) for low → high volume operation.

- **Model:** `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (voice cloning + voice design)
- **Engine:** vLLM-Omni, OpenAI-style `/v1/audio/speech`, wrapped in a RunPod queue worker
- **Endpoint ID:** `t2oa3i27tm4q6x` (US-CA-2)
- **Transport:** RunPod Serverless job API (`/run`, `/runsync`, `/status`)

---

## 1. What a voice-cloning API request looks like

### 1.1 Two layers
You don't call vLLM-Omni directly — you call **RunPod's job API**, and our `handler.py`
forwards your `input` object to vLLM-Omni's `/v1/audio/speech`. So the request has an
outer RunPod envelope and an inner TTS payload.

```
POST https://api.runpod.ai/v2/<ENDPOINT_ID>/run        ← async (returns a job id, you poll)
POST https://api.runpod.ai/v2/<ENDPOINT_ID>/runsync    ← sync  (waits, returns result inline)
Headers:
  Authorization: Bearer <RUNPOD_API_KEY>
  Content-Type: application/json
Body:
  { "input": { ...TTS payload... } }
```

### 1.2 The TTS payload (inside `"input"`)

| Field | Required | Example | Notes |
|-------|----------|---------|-------|
| `input` | ✅ | `"Hello Michael, ..."` | Text to speak |
| `task_type` | ✅ for clone | `"Base"` | `Base` = clone, `VoiceDesign` = describe a voice |
| `ref_audio` | ✅ for clone | `"data:audio/wav;base64,UklGR..."` | **URL**, **base64 *data URL***, or `file://`. Raw base64 is rejected — must be `data:audio/wav;base64,...` |
| `ref_text` | ✅ for clone | `"Hello John, this is Mickey..."` | Exact transcript of `ref_audio` |
| `response_format` | optional | `"wav"` | `wav` (default), `mp3`, `flac`, `opus`, `aac`, `pcm` |
| `language` | optional | `"English"` | `Auto` default; 10 languages supported |
| `speed` | optional | `1.0` | 0.25–4.0 |
| `instructions` | optional | `"calm, warm tone"` | Style directives (used by VoiceDesign) |

> **The #1 gotcha:** `ref_audio` as base64 must be a **data URL** (`data:audio/wav;base64,<b64>`),
> not bare base64. For big clips, host the file and pass an **https URL** instead — it keeps
> the JSON payload small (RunPod request bodies are capped around 10 MB for `/runsync`, ~20 MB for `/run`).

### 1.3 Canonical example — your Mickey → James clone

**curl (async + poll):**
```bash
# submit
curl -s -X POST https://api.runpod.ai/v2/t2oa3i27tm4q6x/run \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "input": {
      "input": "Hello Michael, this is James from Astra Business Services Private Limited. Please return my call at 844-883-2027. Thank you.",
      "task_type": "Base",
      "ref_audio": "https://your-bucket.example.com/original_mickey.wav",
      "ref_text": "Hello John, this is Mickey from Astra Business Services Private Limited. Please return my call at 844-883-2027. Thank you.",
      "response_format": "wav"
    }
  }'
# -> {"id":"<JOB_ID>","status":"IN_QUEUE"}

# poll
curl -s https://api.runpod.ai/v2/t2oa3i27tm4q6x/status/<JOB_ID> \
  -H "Authorization: Bearer $RUNPOD_API_KEY"
```

**Python (production pattern, base64 a local file as a data URL):**
```python
import base64, requests, time, os

API = os.environ["RUNPOD_API_KEY"]; EP = "t2oa3i27tm4q6x"
H = {"Authorization": f"Bearer {API}", "Content-Type": "application/json"}

with open("Original Mickey.wav", "rb") as f:
    ref = "data:audio/wav;base64," + base64.b64encode(f.read()).decode()

payload = {"input": {
    "input": "Hello Michael, this is James from Astra ...",
    "task_type": "Base",
    "ref_audio": ref,
    "ref_text": "Hello John, this is Mickey from Astra ...",
    "response_format": "wav",
}}

job = requests.post(f"https://api.runpod.ai/v2/{EP}/run", headers=H, json=payload).json()
jid = job["id"]
while True:
    s = requests.get(f"https://api.runpod.ai/v2/{EP}/status/{jid}", headers=H).json()
    if s["status"] == "COMPLETED": break
    if s["status"] in ("FAILED","CANCELLED","TIMED_OUT"): raise RuntimeError(s)
    time.sleep(2)

audio = base64.b64decode(s["output"]["audio_base64"])
open("cloned.wav","wb").write(audio)
```

### 1.4 The response

```json
{
  "id": "9c40...-e2",
  "status": "COMPLETED",
  "delayTime": 1014,        // ms spent in queue / waiting for a worker (incl. cold start)
  "executionTime": 5300,    // ms the worker actually spent generating  ← drives cost
  "output": {
    "audio_base64": "UklGRiQ...",
    "response_format": "wav",
    "content_type": "audio/wav",
    "bytes": 506924
  }
}
```

`delayTime` and `executionTime` are the two numbers you use for **all** estimation below.

### 1.5 Voice-design variant (no reference needed)
```json
{ "input": {
    "input": "Welcome to Astra Business Services.",
    "task_type": "VoiceDesign",
    "instructions": "A calm, warm, professional female voice."
}}
```

---

## 2. The cost model (how RunPod bills you)

RunPod Serverless bills **per second of worker time**, GPU-type dependent. You pay for:

1. **Execution time** — `executionTime` per request (only while generating).
2. **Cold start** — when a request wakes a cold worker, you also pay for the seconds it
   spends pulling/initializing before it runs (part of `delayTime` is billable boot).
3. **Active (min) workers** — any worker you keep "always on" is billed continuously,
   even idle. Trade money for zero cold starts.
4. **Idle timeout** — after a request, a flex worker stays warm for `idleTimeout` seconds
   (billed) before scaling down, so back-to-back requests don't re-pay cold start.

**Network volume storage** is billed separately (~**$0.07/GB/month** — verify current rate).

### 2.1 GPU per-second prices (US-CA-2, from your console)

| GPU (VRAM) | $/sec | $/hour | Good for 1.7B? |
|------------|-------|--------|----------------|
| RTX 2000 Ada / A4000 (16 GB) | $0.00016 | ~$0.58 | ✅ plenty (model ~3.4 GB) |
| RTX 4000 Ada / A4500 (20–24 GB) | $0.00019 | ~$0.68 | ✅ headroom for batching |
| 24 GB PRO | $0.00031 | ~$1.12 | overkill unless batching hard |
| 48 GB | $0.00034 | ~$1.22 | overkill for 1.7B |
| 80 GB | $0.00076 | ~$2.74 | unnecessary for 1.7B |

> 1.7B in bf16 ≈ 3.4 GB weights; with KV cache + Code2Wav it fits comfortably on **16 GB**.
> Pick 16 GB for cost, 20–24 GB if you enable in-worker batching (Section 6.4).

### 2.2 Cost-per-request formula

```
cost_per_request ≈ executionTime_seconds × gpu_$persec        (warm worker)
```
Cold starts add a one-time boot cost amortized across the requests that follow.

**Worked example** (16 GB @ $0.00016/s, warm):
- A ~10 s clip that takes **executionTime ≈ 6 s** → `6 × 0.00016 = $0.00096` ≈ **$0.001 / request**
- 1,000 requests ≈ **$0.96**; 100,000 requests ≈ **$96** (plus storage + any active-worker time)

👉 **Measure your real `executionTime`** for your typical text length and plug it in. Everything scales from that one number.

---

## 3. Estimating latency & throughput

### 3.1 Latency = queue + cold start + generation
```
total_latency ≈ delayTime + executionTime
              ≈ (cold_start_if_any) + (RTF × audio_seconds + fixed_overhead)
```
- **RTF** (real-time factor) = `generation_seconds / audio_seconds`. Qwen3-TTS is
  autoregressive at 12 Hz, so generation time grows ~linearly with output length.
  Measure RTF once on your GPU (e.g. if a 10 s clip generates in 5 s, RTF ≈ 0.5).
- **Cold start** (this image): worker image pull is one-time per worker host; model load
  from the network volume is ~30–90 s. Mitigations in Section 7.

### 3.2 Throughput (requests/sec)
Our RunPod handler processes **one job per worker at a time** (default queue worker).
So:
```
throughput (req/s) ≈ num_running_workers / avg_executionTime_seconds
requests_per_hour  ≈ throughput × 3600
```
**Example:** exec = 6 s/req, 5 workers → `5 / 6 = 0.83 req/s ≈ 3,000 req/hour`.

To go faster you either **add workers** (linear, simple) or enable **in-worker batching**
(vLLM handles concurrent requests per worker — Section 6.4), which raises per-worker
throughput at the cost of a bit more VRAM.

### 3.3 Workers needed for a target rate
```
workers_needed ≈ ceil( target_req_per_sec × avg_executionTime_seconds )   (+ headroom)
```
**Example:** want 10 req/s, exec = 6 s → `10 × 6 = 60 workers` (without batching).
With batching at, say, 8 concurrent/worker → ~8 workers. (Measure your batch capacity.)

---

## 4. Volume scenarios → recommended configuration

Assume **executionTime ≈ 6 s** per request (replace with your measured value).

| Scenario | Peak load | Max workers | Active (min) | Scaling | Notes |
|----------|-----------|-------------|--------------|---------|-------|
| **Dev / low** | < 100 req/day, bursty | 1–2 | 0 | Request count | Scale-to-zero; accept occasional cold start |
| **Steady / medium** | ~1–2 req/s sustained | 8–15 | 1 | Request count = 1–2 | 1 warm worker kills cold starts; flex handles peaks |
| **High** | ~10 req/s sustained | 60+ (or fewer with batching) | 3–10 | Queue delay (low) | Keep enough active workers for baseline; flex for spikes |
| **Bursty high** | spikes to 20+ req/s | 80–150 | 2–5 | Queue delay ~2–4 s | Cap max workers to your GPU availability in the region |

**Per-day cost sketch (16 GB, exec 6 s, $0.00016/s):**
- 10,000 req/day → 10,000 × 6 s × $0.00016 ≈ **$9.6/day** compute (+ warm/active worker time + storage).
- Add active workers: 1 always-on 16 GB ≈ $0.58/hr ≈ **$13.8/day** each — only if you need zero cold start.

---

## 5. Network volume sizing & cost

### 5.1 How big for a 1.7B model?
| Contents | Size |
|----------|------|
| `Qwen3-TTS-12Hz-1.7B-Base` weights + code | **~4.5 GB** |
| HF cache overhead (snapshots, blobs) | ~0.5 GB |
| **Recommended volume for this one model** | **20 GB** (lots of headroom) |
| If you also host **CustomVoice + VoiceDesign** checkpoints | ~13–15 GB total → **30 GB** |
| If you host the **1.7B + 0.6B** families and extras | **40–50 GB** |

> The Docker **image** (36 GB) is **not** on the volume — RunPod caches it on the worker
> host separately. The volume only holds model weights/cache (`/runpod-volume/hf`).

### 5.2 Volume cost
```
volume_cost_per_month ≈ size_GB × $0.07     (verify current RunPod rate)
```
- 20 GB → ~**$1.4/mo**; 30 GB → ~**$2.1/mo**; 50 GB → ~**$3.5/mo**. Negligible vs compute.

### 5.3 Volume vs. baking weights into the image (high-volume note)
- **Network volume (current setup):** small image flexibility, one shared copy. Under
  very high concurrent **cold-start storms**, many workers reading the volume at once can
  bottleneck model-load. Fine for most workloads.
- **Bake weights into the image** (alternative for extreme scale): each worker loads from
  its local image layer (no shared-volume read contention) → more consistent cold starts,
  but a ~41 GB image and you rebuild to change models. Consider this only if you see
  volume-read slowness during mass scale-up.

### 5.4 Data-center constraint
Attaching a network volume **pins the endpoint to the volume's data center (US-CA-2)**.
That caps which/how many GPUs you can scale onto. For very high `max_workers`, confirm the
region has enough supply of your chosen GPU — or replicate the volume + endpoint in a second
region and load-balance at your app layer.

---

## 6. High-volume configuration cheat-sheet

### 6.1 Endpoint settings
| Setting | Low | Medium | High |
|---------|-----|--------|------|
| **GPU** | 16 GB | 16–24 GB | 16–24 GB (batching) |
| **Max workers** | 1–2 | 8–15 | 60–150 (region supply permitting) |
| **Active (min) workers** | 0 | 1 | 3–10 |
| **Idle timeout** | 5–10 s | 30–60 s | 60–120 s (fewer re-cold-starts) |
| **Execution timeout** | 600 s | 300 s | 120–300 s (fail fast, retry) |
| **Scaling strategy** | Request count | Request count = 1–2 | Queue delay = 2–4 s |
| **FlashBoot** | on | on | on |
| **Container disk** | 20 GB | 20 GB | 20 GB |

### 6.2 Scaling strategy — which to pick
- **Request count:** add a worker per N in-flight requests. Predictable; good general default.
- **Queue delay:** add workers when jobs wait longer than X s. Best for **latency SLAs** under
  bursty high load — keeps wait time bounded.

### 6.3 Active vs flex workers
- **Active (min) workers** are billed 24/7 but eliminate cold starts for your baseline traffic.
- Size active workers to your **steady-state** load; let **flex** (scale-to-zero) absorb spikes.
- Rule of thumb: `active_workers ≈ ceil(baseline_req_per_sec × executionTime)`.

### 6.4 In-worker batching (raise per-worker throughput)
By default each worker does 1 request at a time. For high volume, let one worker serve
several concurrent requests so vLLM batches them on the GPU:
- Add env var **`VLLM_EXTRA_ARGS`** = `--max-num-seqs 8 --gpu-memory-utilization 0.9 --max-model-len 4096`
  (raises batch capacity; needs the 20–24 GB GPU for comfortable VRAM).
- Increase the handler's concurrency so RunPod sends multiple jobs to one worker
  (set a `concurrency_modifier` in `handler.py` returning e.g. 4–8). *(Code change + image rebuild.)*
- Net effect: fewer workers for the same throughput → lower cost, but tune VRAM carefully.

### 6.5 vLLM tuning knobs (via `VLLM_EXTRA_ARGS`)
| Flag | Purpose |
|------|---------|
| `--max-model-len 4096` | Cap context → smaller KV cache, more room for batching |
| `--gpu-memory-utilization 0.9` | Use more VRAM for KV/batch (lower if OOM) |
| `--max-num-seqs 8` | Max concurrent sequences (batch size) per worker |

---

## 7. Cold-start mitigation (matters most at scale)

1. **Keep ≥1 active worker** for baseline traffic (zero cold start on the warm path).
2. **Enable FlashBoot** (RunPod snapshots the warm state → faster subsequent boots).
3. **Longer idle timeout** so workers stay warm between bursts.
4. **Pre-warm before known spikes** by sending a few dummy requests to scale workers up.
5. **Weights already on the volume** (done) so cold start is model-load only, not download.

---

## 8. Monitoring & the tuning loop

Watch these (RunPod console → your endpoint → Metrics, and each job's result fields):

| Metric | Where | React when… |
|--------|-------|-------------|
| `executionTime` | job result | rises → text too long / GPU too small / batching saturated |
| `delayTime` | job result | high → cold starts or not enough workers (add active/max) |
| Queue depth | Metrics | grows → raise max workers or switch to Queue-delay scaling |
| Worker utilization | Metrics | always 100% → add workers; always idle → cut active workers |
| Failed jobs | Metrics | spikes → check logs (OOM → bigger GPU or lower `--gpu-memory-utilization`) |
| Spend | Billing | optimize active-worker count + GPU tier |

**The loop:** measure `executionTime` for your real text → compute `workers_needed` (§3.3)
→ set max/active workers (§4) → load-test → watch queue depth & cost → adjust.

---

## 9. Quick reference

```
cost_per_request   ≈ executionTime_s × gpu_$per_s
throughput_req_s   ≈ running_workers / executionTime_s
workers_needed     ≈ ceil(target_req_s × executionTime_s)            # +headroom; ÷batch if batching
active_workers     ≈ ceil(baseline_req_s × executionTime_s)
volume_GB          = 20 (Base only) | 30 (3 variants) | 50 (multi-family)
volume_$_month     ≈ volume_GB × $0.07
GPU                = 16 GB (cost) | 20–24 GB (batching)
scaling            = Request-count (general) | Queue-delay (latency SLA, bursty)
```

**Always start by measuring your own `executionTime`** for a representative request —
every estimate above is just that number times a worker count.

> Pricing figures are the US-CA-2 per-second rates from your console and RunPod's ~$0.07/GB-mo
> storage rate; re-check current pricing before budgeting, as RunPod rates change.
