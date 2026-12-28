#!/usr/bin/env python3
"""Whisper baseline on the same audio files the tinyasr client runs on.
Usage: bench_whisper.py <model_size> <audio_dir> <out.json>
<audio_dir> holds raw 16 kHz mono float32 files (*.f32); en_/uk_ name prefixes set the language.
"""
import glob
import json
import os
import sys
import time

import numpy as np
from faster_whisper import WhisperModel

model_size, audio_dir, out_json = sys.argv[1], sys.argv[2], sys.argv[3]
lang_map = {"en": "en", "uk": "uk"}

files = sorted(glob.glob(os.path.join(audio_dir, "*.f32")))
model = WhisperModel(model_size, device="cpu", compute_type="int8")
t0 = time.perf_counter()
results = []
for path in files:
    name = os.path.basename(path)
    lang = "en" if name.startswith("en_") else "uk" if name.startswith("uk_") else "ru"
    pcm = np.fromfile(path, dtype="<f4")
    t = time.perf_counter()
    segments, _ = model.transcribe(pcm, language=lang_map.get(lang, lang), beam_size=5, vad_filter=True)
    text = " ".join(s.text for s in segments).strip()
    wall = time.perf_counter() - t
    dur = len(pcm) / 16000.0
    results.append({"lang": lang, "file": name, "dur": round(dur, 2), "wall": round(wall, 3),
                    "rtf": round(wall / dur, 3), "text": text})
    print(f"{lang} {name}: {wall:.2f}s / {dur:.2f}s = RTF {wall / dur:.3f}", file=sys.stderr)
json.dump({"model_load_s": round(time.perf_counter() - t0, 2), "results": results},
          open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("saved", out_json)
