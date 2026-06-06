"""
Test client for the Qwen3-TTS Voice Clone RunPod Serverless endpoint.

Usage (PowerShell):
    $env:RUNPOD_API_KEY = "your_runpod_api_key"
    $env:RUNPOD_ENDPOINT_ID = "your_endpoint_id"

    # 1) Plain TTS (preset voice)
    python test_client.py --text "Hello from Qwen3-TTS on RunPod!" --out hello.wav

    # 2) Voice cloning from a reference clip (URL)
    python test_client.py \
        --text "This sentence is spoken in the cloned voice." \
        --task-type Base \
        --ref-audio "https://example.com/reference.wav" \
        --ref-text "Exact transcript of the reference audio." \
        --out cloned.wav

    # 3) Voice cloning from a LOCAL reference file (auto base64-encoded)
    python test_client.py \
        --text "Cloned from my local sample." \
        --task-type Base \
        --ref-file "./my_reference.wav" \
        --ref-text "Exact transcript of my_reference.wav" \
        --out cloned_local.wav
"""

import argparse
import base64
import os
import sys
import time

import requests

API_KEY = os.environ.get("RUNPOD_API_KEY")
ENDPOINT_ID = os.environ.get("RUNPOD_ENDPOINT_ID")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--text", required=True, help="Text to synthesize")
    p.add_argument("--out", default="output.wav", help="Output audio file path")
    p.add_argument("--task-type", default=None,
                   choices=["Base", "CustomVoice", "VoiceDesign"])
    p.add_argument("--voice", default=None)
    p.add_argument("--language", default=None)
    p.add_argument("--instructions", default=None)
    p.add_argument("--response-format", default="wav")
    p.add_argument("--ref-audio", default=None, help="URL or base64 of reference audio")
    p.add_argument("--ref-file", default=None, help="Local reference audio file to base64-encode")
    p.add_argument("--ref-text", default=None, help="Transcript of the reference audio")
    p.add_argument("--sync", action="store_true",
                   help="Use /runsync (blocking). Default polls /run.")
    args = p.parse_args()

    if not API_KEY or not ENDPOINT_ID:
        sys.exit("Set RUNPOD_API_KEY and RUNPOD_ENDPOINT_ID environment variables.")

    job_input = {"input": args.text, "response_format": args.response_format}
    for k_arg, k_in in [
        ("task_type", "task_type"), ("voice", "voice"),
        ("language", "language"), ("instructions", "instructions"),
        ("ref_text", "ref_text"),
    ]:
        v = getattr(args, k_arg.replace("-", "_"))
        if v is not None:
            job_input[k_in] = v

    if args.ref_file:
        import mimetypes
        mime = mimetypes.guess_type(args.ref_file)[0] or "audio/wav"
        with open(args.ref_file, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        # vLLM-Omni requires a base64 *data URL*, not raw base64.
        job_input["ref_audio"] = f"data:{mime};base64,{b64}"
        job_input.setdefault("task_type", "Base")
    elif args.ref_audio:
        job_input["ref_audio"] = args.ref_audio
        job_input.setdefault("task_type", "Base")

    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    base = f"https://api.runpod.ai/v2/{ENDPOINT_ID}"

    if args.sync:
        r = requests.post(f"{base}/runsync", headers=headers,
                          json={"input": job_input}, timeout=900)
        r.raise_for_status()
        result = r.json()
    else:
        r = requests.post(f"{base}/run", headers=headers,
                          json={"input": job_input}, timeout=60)
        r.raise_for_status()
        job_id = r.json()["id"]
        print(f"Job submitted: {job_id}; polling...")
        while True:
            s = requests.get(f"{base}/status/{job_id}", headers=headers, timeout=60).json()
            status = s.get("status")
            print(f"  status={status}")
            if status == "COMPLETED":
                result = s
                break
            if status in ("FAILED", "CANCELLED", "TIMED_OUT"):
                sys.exit(f"Job {status}: {s}")
            time.sleep(3)

    out = result.get("output") or {}
    if "error" in out:
        sys.exit(f"Worker error: {out}")
    audio_b64 = out.get("audio_base64")
    if not audio_b64:
        sys.exit(f"No audio in response: {result}")

    with open(args.out, "wb") as f:
        f.write(base64.b64decode(audio_b64))
    print(f"Saved {out.get('bytes', '?')} bytes -> {args.out}")


if __name__ == "__main__":
    main()
