"""用錄好的音檔以真實速度重播，量測字幕延遲（不需要播放聲音）。

  python replay.py clip.wav --seconds 120 --translator off
"""
import argparse
import json
import subprocess
import sys
import threading
import time

import numpy as np

from engine import SR, Recognizer, Segmenter
from translate import TranslateWorker, make_backend

ap = argparse.ArgumentParser()
ap.add_argument("file")
ap.add_argument("--start", type=float, default=0)
ap.add_argument("--seconds", type=float, default=120)
ap.add_argument("--translator", default="off")
ap.add_argument("--topic", default="")
ap.add_argument("--stable", action="store_true", help="整句模式")
ap.add_argument("--asr-device", default="auto")
a = ap.parse_args()
sys.stdout.reconfigure(encoding="utf-8")

pcm = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(a.start), "-t", str(a.seconds),
                      "-i", a.file, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                     capture_output=True, check=True).stdout
audio = np.frombuffer(pcm, np.float32)
rec = Recognizer(a.asr_device)
lock, t0 = threading.Lock(), None
first, finals, zh, lag = {}, [], {}, []


def emit(kind, d):
    now = time.monotonic() - t0 if t0 else 0
    with lock:
        if kind == "partial":
            first.setdefault(d["id"], now)
        elif kind == "final":
            finals.append((now, d))
            lag.append(now - d["t"])
        elif kind == "final_zh":
            zh[d["id"]] = (now, d)
        elif kind in ("error", "status"):
            print(kind, d)


backend = make_backend(a.translator, "zh-TW", emit)
tr = TranslateWorker(backend, a.topic, emit)
tr.start()
seg = Segmenter(rec, emit, tr.partial, tr.final)
seg.stable = a.stable
seg.start()
t0 = time.monotonic()
step = SR // 50
for i in range(0, len(audio), step):
    time.sleep(max(0, t0 + (i + step) / SR - time.monotonic()))
    seg.feed(audio[i:i + step])
seg.stop(); seg.join(); time.sleep(2); tr.stop(); tr.join()
for now, d in finals:
    z = zh.get(d["id"])
    print(f"{now:6.1f}s {d['en']}" + (f"\n        {z[1]['zh']}  (+{(z[0]-now)*1000:.0f}ms)" if z and z[1]['zh'] else ""))
q = lambda v: f"中位 {np.median(v)*1000:.0f} ms, p95 {np.percentile(v,95)*1000:.0f} ms" if len(v) else "-"
print(json.dumps({"句數": len(finals), "辨識裝置": rec.device, "定稿運算延遲": q(lag),
                  "定稿翻譯": q([zh[d['id']][0] - n for n, d in finals if d['id'] in zh])}, ensure_ascii=False))
