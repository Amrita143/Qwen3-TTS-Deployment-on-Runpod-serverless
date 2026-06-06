"""
Functionality matrix test for the deployed Qwen3-TTS (Base) RunPod endpoint.

Reads RUNPOD_API_KEY / RUNPOD_ENDPOINT_ID from environment (.env loaded by caller),
runs several request types against the worker via /runsync, and prints PASS/FAIL.
"""

import base64
import json
import os
import sys
import time

import requests

API_KEY = os.environ["RUNPOD_API_KEY"]
ENDPOINT_ID = os.environ["RUNPOD_ENDPOINT_ID"]
BASE = f"https://api.runpod.ai/v2/{ENDPOINT_ID}"
HEADERS = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}

REF_WAV = "reference_mickey.wav"
with open(REF_WAV, "rb") as f:
    REF_DATAURL = "data:audio/wav;base64," + base64.b64encode(f.read()).decode()

SHORT = "Hello, this is a test of the Astra voice service."


def run(job_input, timeout=300):
    """Submit via /run, poll /status until terminal. Returns (status, output)."""
    r = requests.post(f"{BASE}/run", headers=HEADERS, json={"input": job_input}, timeout=60)
    r.raise_for_status()
    jid = r.json()["id"]
    deadline = time.time() + timeout
    while time.time() < deadline:
        s = requests.get(f"{BASE}/status/{jid}", headers=HEADERS, timeout=60).json()
        st = s.get("status")
        if st == "COMPLETED":
            return st, s.get("output")
        if st in ("FAILED", "CANCELLED", "TIMED_OUT"):
            return st, s.get("output") or s.get("error")
        time.sleep(3)
    return "CLIENT_TIMEOUT", None


CASES = [
    ("1. Voice clone -> WAV", {
        "input": SHORT, "task_type": "Base",
        "ref_audio": REF_DATAURL, "ref_text": "Hello John, this is Mickey from Astra Business Services Private Limited. Please return my call at 844-883-2027. Thank you.",
        "response_format": "wav",
    }, "clone_wav.wav"),

    ("2. Voice clone -> MP3", {
        "input": SHORT, "task_type": "Base",
        "ref_audio": REF_DATAURL, "ref_text": "Hello John, this is Mickey from Astra Business Services Private Limited. Please return my call at 844-883-2027. Thank you.",
        "response_format": "mp3",
    }, "clone_mp3.mp3"),

    ("3. Plain TTS, no reference (task_type=Base)", {
        "input": SHORT, "task_type": "Base", "response_format": "wav",
    }, "plain_base.wav"),

    ("4. CustomVoice preset voice (voice=vivian)", {
        "input": SHORT, "task_type": "CustomVoice", "voice": "vivian", "response_format": "wav",
    }, "customvoice.wav"),

    ("5. VoiceDesign (instructions)", {
        "input": SHORT, "task_type": "VoiceDesign",
        "instructions": "A calm, warm female voice.", "response_format": "wav",
    }, "voicedesign.wav"),
]


def main():
    # Health check
    try:
        h = requests.get(f"{BASE}/health", headers=HEADERS, timeout=30).json()
        print(f"[/health] {json.dumps(h)}\n")
    except Exception as e:
        print(f"[/health] error: {e}\n")

    results = []
    for name, job, outfile in CASES:
        print(f"--- {name} ---")
        try:
            status, output = run(job)
        except Exception as e:
            print(f"   ERROR: {e}")
            results.append((name, "ERROR"))
            continue

        if status == "COMPLETED" and isinstance(output, dict) and output.get("audio_base64"):
            data = base64.b64decode(output["audio_base64"])
            with open(outfile, "wb") as f:
                f.write(data)
            print(f"   PASS -> {outfile} ({len(data)} bytes, fmt={output.get('response_format')})")
            results.append((name, "PASS"))
        else:
            detail = ""
            if isinstance(output, dict):
                detail = output.get("detail") or output.get("error") or json.dumps(output)[:300]
            print(f"   {status}: {str(detail)[:300]}")
            results.append((name, status))
        print()

    print("================ SUMMARY ================")
    for name, res in results:
        print(f"  {res:14s} {name}")


if __name__ == "__main__":
    main()
