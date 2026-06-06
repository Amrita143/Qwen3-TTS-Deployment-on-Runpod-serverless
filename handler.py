"""
RunPod Serverless handler for Qwen3-TTS Voice Clone, served by vLLM-Omni.

Architecture
------------
On container start we launch the real vLLM-Omni OpenAI-compatible server
(`vllm serve <model> --omni`) as a background subprocess. Each RunPod job is
then proxied to that server's POST /v1/audio/speech endpoint, so the worker
exposes the genuine OpenAI-style TTS API surface (input / voice / task_type /
ref_audio / ref_text / response_format / speed / instructions / language).

The synthesized audio (binary) is returned to the RunPod caller as a base64
string under `audio_base64`, because RunPod job results are JSON.

Job input schema (event["input"])
----------------------------------
{
  "input":        "<text to speak>",                # required
  "task_type":    "Base" | "CustomVoice" | "VoiceDesign",  # default: Base if ref_audio present, else CustomVoice
  "ref_audio":    "<url | base64 | /path>",         # voice-clone reference (Base)
  "ref_text":     "<transcript of ref_audio>",      # voice-clone reference (Base)
  "voice":        "default",
  "language":     "Auto" | "English" | ...,
  "instructions": "<style/emotion directives>",
  "speed":        1.0,
  "response_format": "wav" | "mp3" | "flac" | "opus" | "aac" | "pcm"
}
"""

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
STARTUP_TIMEOUT = int(os.environ.get("STARTUP_TIMEOUT", "1800"))  # seconds
REQUEST_TIMEOUT = int(os.environ.get("REQUEST_TIMEOUT", "600"))   # seconds

_server_proc = None


def _log(msg: str) -> None:
    print(f"[worker] {msg}", flush=True)


def start_vllm_server() -> None:
    """Launch `vllm serve <model> --omni` and block until /health is ready."""
    global _server_proc

    cmd = [
        "vllm", "serve", MODEL_NAME,
        "--omni",
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--trust-remote-code",
    ]
    # Any extra engine flags, e.g. "--gpu-memory-utilization 0.9 --max-model-len 4096"
    extra = os.environ.get("VLLM_EXTRA_ARGS", "").strip()
    if extra:
        cmd += extra.split()

    _log(f"starting vLLM-Omni: {' '.join(cmd)}")
    _server_proc = subprocess.Popen(cmd, stdout=sys.stdout, stderr=sys.stderr)

    deadline = time.time() + STARTUP_TIMEOUT
    while time.time() < deadline:
        if _server_proc.poll() is not None:
            raise RuntimeError(
                f"vLLM-Omni server exited early with code {_server_proc.returncode}"
            )
        try:
            r = requests.get(f"{BASE_URL}/health", timeout=5)
            if r.status_code == 200:
                _log("vLLM-Omni server is healthy and ready.")
                return
        except requests.exceptions.RequestException:
            pass
        time.sleep(3)

    raise TimeoutError(f"vLLM-Omni server not ready within {STARTUP_TIMEOUT}s")


def _build_payload(job_input: dict) -> dict:
    text = job_input.get("input") or job_input.get("text")
    if not text:
        raise ValueError("Missing required field 'input' (text to synthesize).")

    has_ref = bool(job_input.get("ref_audio"))
    default_task = "Base" if has_ref else "CustomVoice"

    payload = {
        "model": job_input.get("model", MODEL_NAME),
        "input": text,
        "voice": job_input.get("voice", "default"),
        "response_format": job_input.get("response_format", "wav"),
        "task_type": job_input.get("task_type", default_task),
    }

    # Pass-through optional fields only when provided.
    for key in (
        "ref_audio", "ref_text", "language",
        "instructions", "speed", "x_vector_only_mode",
    ):
        if job_input.get(key) is not None:
            payload[key] = job_input[key]

    return payload


def handler(event):
    job_input = event.get("input") or {}
    try:
        payload = _build_payload(job_input)
    except ValueError as e:
        return {"error": str(e)}

    _log(f"synthesizing (task_type={payload['task_type']}, "
         f"format={payload['response_format']}, chars={len(payload['input'])})")

    try:
        resp = requests.post(
            f"{BASE_URL}/v1/audio/speech",
            json=payload,
            timeout=REQUEST_TIMEOUT,
        )
    except requests.exceptions.RequestException as e:
        return {"error": f"Request to vLLM-Omni failed: {e}"}

    if resp.status_code != 200:
        return {
            "error": "vLLM-Omni returned an error",
            "status_code": resp.status_code,
            "detail": resp.text[:2000],
        }

    audio_b64 = base64.b64encode(resp.content).decode("utf-8")
    return {
        "audio_base64": audio_b64,
        "content_type": resp.headers.get("Content-Type", "audio/wav"),
        "response_format": payload["response_format"],
        "bytes": len(resp.content),
    }


# --- cold start: boot the model server once, then serve jobs ---
start_vllm_server()
runpod.serverless.start({"handler": handler})
