"""
RunPod Serverless handler for Qwen3-TTS WITH IN-WORKER CONCURRENCY / BATCHING.

How this differs from handler.py
--------------------------------
- The handler is ASYNC, and we register a `concurrency_modifier`, so ONE worker
  accepts several jobs at the same time (instead of one-at-a-time).
- Each concurrent job is proxied to the local vLLM-Omni server simultaneously
  (the blocking HTTP call runs in a thread via asyncio.to_thread, so the event
  loop is never blocked — no extra pip dependency needed).
- vLLM-Omni then BATCHES those concurrent requests on the GPU (continuous
  batching) up to `--max-num-seqs`. That is the throughput win.

Tuning is 100% via env vars (no code changes needed):
  CONCURRENCY      = max simultaneous jobs this worker accepts (align with --max-num-seqs)
  VLLM_EXTRA_ARGS  = "--max-num-seqs 4 --max-model-len 4096 --gpu-memory-utilization 0.92"
  MODEL_NAME       = Qwen/Qwen3-TTS-12Hz-1.7B-Base (default)

Rule of thumb: keep CONCURRENCY == the --max-num-seqs you pass in VLLM_EXTRA_ARGS.
"""

import asyncio
import base64
import os
import subprocess
import sys
import time

import requests
import runpod

MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
PORT = int(os.environ.get("VLLM_PORT", "8091"))
BASE_URL = f"http://127.0.0.1:{PORT}"
STARTUP_TIMEOUT = int(os.environ.get("STARTUP_TIMEOUT", "1800"))
REQUEST_TIMEOUT = float(os.environ.get("REQUEST_TIMEOUT", "600"))
CONCURRENCY = int(os.environ.get("CONCURRENCY", "4"))

_server_proc = None


def _log(msg):
    print(f"[worker] {msg}", flush=True)


def start_vllm_server():
    """Launch `vllm serve --omni` and block until /health is ready."""
    global _server_proc
    cmd = [
        "vllm", "serve", MODEL_NAME, "--omni",
        "--host", "127.0.0.1", "--port", str(PORT), "--trust-remote-code",
    ]
    extra = os.environ.get("VLLM_EXTRA_ARGS", "").strip()
    if extra:
        cmd += extra.split()
    _log("starting: " + " ".join(cmd))
    _server_proc = subprocess.Popen(cmd, stdout=sys.stdout, stderr=sys.stderr)

    deadline = time.time() + STARTUP_TIMEOUT
    while time.time() < deadline:
        if _server_proc.poll() is not None:
            raise RuntimeError(f"vLLM-Omni exited early (code {_server_proc.returncode})")
        try:
            if requests.get(f"{BASE_URL}/health", timeout=5).status_code == 200:
                _log(f"vLLM-Omni ready; worker concurrency = {CONCURRENCY}")
                return
        except requests.exceptions.RequestException:
            pass
        time.sleep(3)
    raise TimeoutError("vLLM-Omni not ready in time")


def _build_payload(ji: dict) -> dict:
    text = ji.get("input") or ji.get("text")
    if not text:
        raise ValueError("Missing required field 'input' (text to synthesize).")
    has_ref = bool(ji.get("ref_audio"))
    payload = {
        "model": ji.get("model", MODEL_NAME),
        "input": text,
        "voice": ji.get("voice", "default"),
        "response_format": ji.get("response_format", "wav"),
        "task_type": ji.get("task_type", "Base" if has_ref else "CustomVoice"),
    }
    for k in ("ref_audio", "ref_text", "language", "instructions", "speed", "x_vector_only_mode"):
        if ji.get(k) is not None:
            payload[k] = ji[k]
    return payload


async def handler(event):
    """Async handler — multiple of these run concurrently per worker."""
    ji = event.get("input") or {}
    try:
        payload = _build_payload(ji)
    except ValueError as e:
        return {"error": str(e)}

    def _call():
        return requests.post(f"{BASE_URL}/v1/audio/speech", json=payload, timeout=REQUEST_TIMEOUT)

    try:
        r = await asyncio.to_thread(_call)   # blocking POST off the event loop
    except requests.exceptions.RequestException as e:
        return {"error": f"request to vLLM-Omni failed: {e}"}

    if r.status_code != 200:
        return {"error": "vLLM-Omni returned an error",
                "status_code": r.status_code, "detail": r.text[:2000]}

    return {
        "audio_base64": base64.b64encode(r.content).decode("utf-8"),
        "content_type": r.headers.get("Content-Type", "audio/wav"),
        "response_format": payload["response_format"],
        "bytes": len(r.content),
    }


def concurrency_modifier(current_concurrency):
    """Tell RunPod how many jobs this worker may run at once."""
    return CONCURRENCY


# cold start: boot the model server once, then serve jobs concurrently
start_vllm_server()
runpod.serverless.start({
    "handler": handler,
    "concurrency_modifier": concurrency_modifier,
})
