"""
Measure RTF / generation time / latency for a voice-clone request.

Captures RunPod's delayTime (queue + cold start) and executionTime (pure generation),
saves the WAV, reads its true duration, and computes RTF = executionTime / audio_seconds.

Usage:
  python measure.py --text-file text1.txt --out gen1.wav
"""
import argparse, base64, os, time, wave, contextlib, requests

API = os.environ["RUNPOD_API_KEY"]; EP = os.environ["RUNPOD_ENDPOINT_ID"]
BASE = f"https://api.runpod.ai/v2/{EP}"
H = {"Authorization": f"Bearer {API}", "Content-Type": "application/json"}

REF_WAV  = "reference_mickey.wav"
REF_TEXT = ("Hello John, this is Mickey from Astra Business Services Private Limited. "
            "Please return my call at 844-883-2027. Thank you.")

def wav_seconds(path):
    with contextlib.closing(wave.open(path, 'r')) as w:
        return w.getnframes() / float(w.getframerate())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-file", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    text = open(a.text_file, encoding="utf-8").read().strip()
    with open(REF_WAV, "rb") as f:
        ref = "data:audio/wav;base64," + base64.b64encode(f.read()).decode()

    payload = {"input": {
        "input": text, "task_type": "Base",
        "ref_audio": ref, "ref_text": REF_TEXT,
        "response_format": "wav",
    }}

    t0 = time.time()
    r = requests.post(f"{BASE}/run", headers=H, json=payload, timeout=60)
    r.raise_for_status()
    jid = r.json()["id"]
    print(f"submitted job {jid} at {time.strftime('%H:%M:%S')}")

    while True:
        s = requests.get(f"{BASE}/status/{jid}", headers=H, timeout=60).json()
        st = s.get("status")
        if st == "COMPLETED": break
        if st in ("FAILED","CANCELLED","TIMED_OUT"):
            print("JOB", st, s); return
        time.sleep(2)
    wall = time.time() - t0

    out = s["output"]
    audio = base64.b64decode(out["audio_base64"])
    with open(a.out, "wb") as f: f.write(audio)

    delay_ms = s.get("delayTime", 0)
    exec_ms  = s.get("executionTime", 0)
    dur = wav_seconds(a.out)
    rtf = (exec_ms/1000.0)/dur if dur else float("nan")
    cold = "LIKELY COLD START" if delay_ms > 8000 else "warm"

    print("\n================ RESULT ================")
    print(f"  text chars              : {len(text)}")
    print(f"  audio produced          : {dur:.2f} s   ({len(audio)} bytes)")
    print(f"  delayTime (queue+boot)  : {delay_ms/1000:.2f} s   [{cold}]")
    print(f"  executionTime (gen)     : {exec_ms/1000:.2f} s")
    print(f"  RTF (gen / audio)       : {rtf:.3f}")
    print(f"  total latency (delay+exec): {(delay_ms+exec_ms)/1000:.2f} s")
    print(f"  client wall-clock       : {wall:.2f} s")
    print(f"  saved                   : {a.out}")

if __name__ == "__main__":
    main()
